"""Unified Opset-17 ONNX Exporter + Split Raw-ONNX & Production-Runtime Parity Verifier for V5 / V5.1 / V6.

Auto-detects checkpoint architecture via `arch_config`:
  - Route A / Route A+ (V5 / V5.1 `ConformerHybridHNM24k`):
      ONNX inputs:  m33_norm (B,T,33), f0_hz (B,T), voiced (B,T), spk_emb (B,512), exc_log_mag (B,513,2T+1)
      ONNX outputs: log_mag, delta_cos, delta_sin, free_cos, free_sin, noise_log_mag (all B,513,2T+1)
      Sidecar JSON: `"v5_td_fir_hnm": true`, plus backward-compatible `asp_tilt_in_harm`,
                    `valley_guard_scale`, `runtime_lh_vtln_scale` fields.
  - Route B (V6 `M27StyleHiFiGAN24k`, legacy reference only):
      ONNX inputs:  m33_norm (B,T,33), f0_hz (B,T), voiced (B,T), spk_emb (B,512), exc_har (B,L)
      ONNX outputs: wav_har_24k (B,L), noise_log_mag (B,513,2T+1)
      Sidecar JSON: `"v6_m27_hifigan_td_fir": true`

Exports both FP32 and FP16-storage (`fp16s`, weights >= 256 elems cast to float16 with Cast-to-FP32),
verifies:
  1. Dynamic shapes (T = 40, 100, 150) **raw ONNX vs PyTorch** head + pure-DSP parity (no runtime VTLN/spike guard)
  2. V5.1 structural `ASP_G` harmonic invariance check on the exported FP16s ONNX graph (when `decouple_asp_noise=True`)
  3. Full production runtime (`engine/m33_onnx_runtime.py::synthesize_tract2vox_m33_24k_session`) parity for
     both random-LH (`parity_by_T`) and zero-LH (`runtime_lh0_parity_by_T`)
  4. ModelContract validation via `engine/model_registry_runtime.py` (`Tract2Vox-Lite` slot!)
  5. End-to-end 3.0 s CPU inference latency (ONNX + Glottis-NSF + TD-MinPhase-FIR)
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys

# VoxFigura-Core-Training self-contained path bootstrap
from voxfigura_train.config import bootstrap_paths as _vf_bootstrap_paths
_vf_bootstrap_paths()
import time
from typing import Any, Dict

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent
REPO_ROOT = ROOT.parents[1]
ENGINE_DIR = REPO_ROOT / "engine"
ONNX_TOOLS = ROOT / "__unused_onnx_tools__"
for p in (str(ROOT), str(ENGINE_DIR), str(ONNX_TOOLS)):
    if Path(p).is_dir() and p not in sys.path:
        sys.path.insert(0, p)

from tract2vox_hybrid_hnm_24k import (  # noqa: E402
    ConformerHybridHNM24k,
    HybridHNMOnnxWrapper,
    td_minphase_fir_noise_filter_np,
    td_minphase_fir_noise_filter_torch,
)
# V6 HiFiGAN retired in Core 2.3; only V5/V5.1 ConformerHybridHNM24k is supported.
from m33_onnx_runtime import (  # noqa: E402
    HOP_STFT_24K,
    N_FFT_24K,
    _istft_100hz_center,
    synthesize_tract2vox_m33_24k_session,
)
from model_registry_runtime import MODEL_SLOTS, validate_onnx_session_contract  # noqa: E402


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest().upper()


def _convert_fp32_to_fp16s(fp32_path: Path, fp16s_path: Path) -> None:
    import onnx
    from onnx import TensorProto, helper, numpy_helper

    mp = onnx.load(str(fp32_path))
    g = mp.graph
    casts = []
    for init in g.initializer:
        if init.data_type == TensorProto.FLOAT and int(np.prod(init.dims)) >= 256:
            arr = numpy_helper.to_array(init).astype(np.float16)
            fp16_name = init.name + "__fp16"
            orig = init.name
            init.name = fp16_name
            init.data_type = TensorProto.FLOAT16
            init.raw_data = arr.tobytes()
            init.ClearField("float_data")
            casts.append(helper.make_node("Cast", [fp16_name], [orig], to=TensorProto.FLOAT))
    for cn in reversed(casts):
        g.node.insert(0, cn)
    onnx.save(mp, str(fp16s_path))


def export_vocoder(
    ckpt_path: Path,
    out_dir: Path,
    *,
    use_ema: bool = True,
    valley_guard_scale_override: float | None = None,
    runtime_lh_vtln_scale_override: float | None = None,
) -> Dict[str, Any]:
    import onnxruntime as ort

    out_dir.mkdir(parents=True, exist_ok=True)
    ck = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
    sd = ck["gen_ema"] if (use_ema and "gen_ema" in ck) else ck["gen"]
    arch_cfg = dict(ck.get("arch_config") or {})
    arch = str(arch_cfg.get("arch", ""))
    is_v6 = (arch == "M27StyleHiFiGAN24k") or ("ups.0.weight" in sd) or ("ups.0.parametrizations.weight.original0" in sd)
    if (not is_v6) and ("decouple_asp_noise" not in arch_cfg) and any(k.startswith("noi_glottis_film.") for k in sd):
        arch_cfg["decouple_asp_noise"] = True
        arch_cfg.setdefault("asp_tilt_in_harm", False)
    if (not is_v6) and ("upsample_mode" not in arch_cfg) and ("up_2x.conv_up.weight" in sd):
        arch_cfg["upsample_mode"] = "linear_conv"

    fp32_p = out_dir / "tract2vox_m33_24k_fp32.onnx"
    fp16s_p = out_dir / "tract2vox_m33_24k_fp16s.onnx"
    sidecar_p = out_dir / "tract2vox_m33_24k_nsf_params.json"

    T_exp = 150
    torch.manual_seed(20261204)
    m33_exp = torch.randn(1, T_exp, 33).clamp(-0.9, 0.9)
    m33_exp[..., 20] = 0.2   # PR ~ 960 Pa
    m33_exp[..., 25] = 0.8   # RA voiced
    f0_exp = torch.full((1, T_exp), 175.0)
    v_exp = torch.ones(1, T_exp)
    v_exp[:, 95:125] = 0.0   # mixed voiced + unvoiced segment!
    m33_exp[:, 95:125, 25] = -1.0
    spk_exp = F.normalize(torch.randn(1, 512), p=2, dim=-1)

    if is_v6:
        raise ValueError('V6 HiFiGAN is retired in Core 2.3; export requires V5/V5.1 ConformerHybridHNM24k.')
    else:
        gen = ConformerHybridHNM24k.from_arch_config(arch_cfg).eval().cpu().float()
        gen.load_state_dict(sd, strict=True)
        n_params = sum(p.numel() for p in gen.parameters())
        nsf_meta = dict(gen.glottis_nsf.get_nsf_params())
        if valley_guard_scale_override is not None:
            nsf_meta["valley_guard_scale"] = float(valley_guard_scale_override)
        if runtime_lh_vtln_scale_override is not None:
            nsf_meta["runtime_lh_vtln_scale"] = float(runtime_lh_vtln_scale_override)
        nsf_meta.update({
            "v5_td_fir_hnm": True,
            "v6_m27_hifigan_td_fir": False,
            "decouple_asp_noise": bool(gen.decouple_asp_noise),
            "upsample_mode": str(gen.upsample_mode),
            "f0_norm_max_hz": float(gen.f0_norm_max_hz),
            "exc_mag_gate": float(gen.exc_mag_gate.detach().clamp(0.15, 0.85)),
            "arch": "ConformerHybridHNM24k",
            "step": int(ck.get("step", 0)),
            "n_params": int(n_params),
        })
        sidecar_p.write_text(json.dumps(nsf_meta, indent=2), encoding="utf-8")

        wrap = HybridHNMOnnxWrapper(gen).eval()
        exc_lm_exp = torch.randn(1, 513, 2 * T_exp + 1)
        out_names = ["log_mag", "delta_cos", "delta_sin", "free_cos", "free_sin", "noise_log_mag"]
        dyn_axes = {
            "m33_norm": {0: "batch", 1: "frames"},
            "f0_hz": {0: "batch", 1: "frames"},
            "voiced": {0: "batch", 1: "frames"},
            "spk_emb": {0: "batch"},
            "exc_log_mag": {0: "batch", 2: "stft_frames"},
        }
        for nm in out_names:
            dyn_axes[nm] = {0: "batch", 2: "stft_frames"}
        torch.onnx.export(
            wrap,
            (m33_exp, f0_exp, v_exp, spk_exp, exc_lm_exp),
            str(fp32_p),
            input_names=["m33_norm", "f0_hz", "voiced", "spk_emb", "exc_log_mag"],
            output_names=out_names,
            dynamic_axes=dyn_axes,
            opset_version=17,
            do_constant_folding=True,
            dynamo=False,
        )
        _convert_fp32_to_fp16s(fp32_p, fp16s_p)
        arch_label = "V5.1-ConformerHybridHNM24k-Decoupled" if gen.decouple_asp_noise else "V5-ConformerHybridHNM24k"

    # 1. Verify ModelRegistry IO contract + split Raw-ONNX vs Production-Runtime parity!
    so = ort.SessionOptions()
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    so.intra_op_num_threads = 4
    so.inter_op_num_threads = 1
    sess = ort.InferenceSession(str(fp16s_p), sess_options=so, providers=["CPUExecutionProvider"])
    slot_t2v = next(s for s in MODEL_SLOTS if s.name == "Tract2Vox-Lite")
    validate_onnx_session_contract(sess, slot_t2v)
    contract_info = True

    def _run_pt_reference(
        tm: np.ndarray,
        tf: np.ndarray,
        tv: np.ndarray,
        tspk: np.ndarray,
        jit_r: np.ndarray,
        shim_r: np.ndarray,
        w_n: np.ndarray,
    ) -> Dict[str, Any]:
        T_chk = tm.shape[0]
        with torch.inference_mode():
            tm_t = torch.from_numpy(tm)[None]
            tf_t = torch.from_numpy(tf)[None]
            tv_t = torch.from_numpy(tv)[None]
            ts_t = torch.from_numpy(tspk)[None]
            exc_pt, nwb_pt = gen.glottis_nsf(
                tm_t, tf_t, tv_t,
                jit_rand_100hz=torch.from_numpy(jit_r).view(1, 1, -1),
                shim_rand_table=torch.from_numpy(shim_r),
                w_noise=torch.from_numpy(w_n).view(1, -1),
                init_phase=torch.zeros(1, 1, 1, dtype=torch.float64),
            )
            if is_v6:
                wh_pt, nlm_pt = gen.decode_core(tm_t, tf_t, tv_t, ts_t, exc_pt)
                wn_pt = td_minphase_fir_noise_filter_torch(
                    nlm_pt, nwb_pt, hop=gen.hop_stft, n_fft=gen.n_fft, fir_len=gen.fir_len, tail=gen.fir_tail,
                    mp_w=gen.fir_mp_w, taper=gen.fir_taper, fade=gen.fir_fade,
                )
                wav_pt = (wh_pt + wn_pt).clamp(-1.0, 1.0)[0].numpy()
                return {
                    "wav_pt": wav_pt,
                    "exc_pt": exc_pt[0].numpy(),
                    "nlm_pt": nlm_pt[0].numpy(),
                }
            es_pt = torch.stft(
                exc_pt.float(), n_fft=gen.n_fft, hop_length=gen.hop_stft, win_length=gen.n_fft,
                window=gen.stft_win, center=True, return_complex=True,
            )
            em_pt = torch.sqrt(es_pt.real.square() + es_pt.imag.square() + 1e-7)
            elm_pt = torch.log(em_pt.clamp_min(1e-5))
            euc, eus = es_pt.real / em_pt, es_pt.imag / em_pt
            lm, duc, dus, fc, fs, nlm_pt, _ = gen.predict_heads(tm_t, tf_t, tv_t, ts_t, elm_pt)
            rc = euc * duc - eus * dus
            rs = eus * duc + euc * dus
            oc, os_ = rc + fc, rs + fs
            on = torch.sqrt(oc.square() + os_.square() + 1e-7)
            mag = torch.exp(lm)
            sh = torch.complex((mag * (oc / on)).float(), (mag * (os_ / on)).float())
            wh_pt = torch.istft(
                sh, n_fft=gen.n_fft, hop_length=gen.hop_stft, win_length=gen.n_fft,
                window=gen.stft_win, center=True, length=T_chk * 480,
            )
            wn_pt = td_minphase_fir_noise_filter_torch(
                nlm_pt, nwb_pt, hop=gen.hop_stft, n_fft=gen.n_fft, fir_len=gen.fir_len, tail=gen.fir_tail,
                mp_w=gen.fir_mp_w, taper=gen.fir_taper, fade=gen.fir_fade,
            )
            wav_pt = (wh_pt + wn_pt).clamp(-1.0, 1.0)[0].numpy()
            return {
                "wav_pt": wav_pt,
                "elm_pt": elm_pt[0].numpy(),
                "euc_pt": euc[0].numpy(),
                "eus_pt": eus[0].numpy(),
                "lm_pt": lm[0].numpy(),
                "nlm_pt": nlm_pt[0].numpy(),
            }

    raw_onnx_parity_by_T: Dict[str, Any] = {}
    parity_by_T: Dict[str, Any] = {}
    runtime_lh0_parity_by_T: Dict[str, Any] = {}
    for T_chk in (40, 100, 150):
        rng = np.random.default_rng(1000 + T_chk)
        tm = rng.uniform(-0.85, 0.85, size=(T_chk, 33)).astype(np.float32)
        tm[:, 20] = 0.25
        tm[:, 25] = 0.80
        tf = np.full(T_chk, 180.0, dtype=np.float32)
        tv = np.ones(T_chk, dtype=np.float32)
        tv[T_chk // 2 : (T_chk * 3) // 4] = 0.0
        tm[T_chk // 2 : (T_chk * 3) // 4, 25] = -1.0
        tspk = rng.standard_normal(512).astype(np.float32)
        tspk /= float(np.linalg.norm(tspk) + 1e-8)

        jit_r = rng.standard_normal(T_chk * 2).astype(np.float32)
        shim_r = (rng.random(4096, dtype=np.float32) * 2.0 - 1.0).astype(np.float32)
        w_n = rng.standard_normal(T_chk * 480).astype(np.float32)

        # (A) Raw ONNX graph parity (no runtime-only VTLN / noise_spike_guard / silence_gate)
        pt_ref = _run_pt_reference(tm, tf, tv, tspk, jit_r, shim_r, w_n)
        wav_pt = pt_ref["wav_pt"]
        if is_v6:
            wh_o, nlm_o = sess.run(
                ["wav_har_24k", "noise_log_mag"],
                {
                    "m33_norm": np.ascontiguousarray(tm[None], dtype=np.float32),
                    "f0_hz": np.ascontiguousarray(tf[None], dtype=np.float32),
                    "voiced": np.ascontiguousarray(tv[None], dtype=np.float32),
                    "spk_emb": np.ascontiguousarray(tspk[None], dtype=np.float32),
                    "exc_har": np.ascontiguousarray(pt_ref["exc_pt"][None], dtype=np.float32),
                },
            )
            wn_o = td_minphase_fir_noise_filter_np(
                nlm_o[0], w_n, hop=HOP_STFT_24K, n_fft=N_FFT_24K, fir_len=gen.fir_len, tail=gen.fir_tail
            )
            wav_raw_o = np.clip(wh_o[0] + wn_o, -1.0, 1.0)
            lm_head_mae = 0.0
            nlm_head_mae = float(np.mean(np.abs(pt_ref["nlm_pt"] - nlm_o[0])))
        else:
            lm_o, duc_o, dus_o, fc_o, fs_o, nlm_o = sess.run(
                ["log_mag", "delta_cos", "delta_sin", "free_cos", "free_sin", "noise_log_mag"],
                {
                    "m33_norm": np.ascontiguousarray(tm[None], dtype=np.float32),
                    "f0_hz": np.ascontiguousarray(tf[None], dtype=np.float32),
                    "voiced": np.ascontiguousarray(tv[None], dtype=np.float32),
                    "spk_emb": np.ascontiguousarray(tspk[None], dtype=np.float32),
                    "exc_log_mag": np.ascontiguousarray(pt_ref["elm_pt"][None], dtype=np.float32),
                },
            )
            lm_head_mae = float(np.mean(np.abs(pt_ref["lm_pt"] - lm_o[0])))
            nlm_head_mae = float(np.mean(np.abs(pt_ref["nlm_pt"] - nlm_o[0])))
            rc_o = pt_ref["euc_pt"] * duc_o[0] - pt_ref["eus_pt"] * dus_o[0]
            rs_o = pt_ref["eus_pt"] * duc_o[0] + pt_ref["euc_pt"] * dus_o[0]
            oc_o, os_o = rc_o + fc_o[0], rs_o + fs_o[0]
            on_o = np.sqrt(oc_o * oc_o + os_o * os_o + np.float32(1e-7))
            mag_o = np.exp(lm_o[0])
            spec_o = (mag_o * (oc_o / on_o) + 1j * mag_o * (os_o / on_o)).astype(np.complex64)
            wh_o = _istft_100hz_center(spec_o, length=T_chk * 480, n_fft=N_FFT_24K, hop=HOP_STFT_24K)
            wn_o = td_minphase_fir_noise_filter_np(
                nlm_o[0], w_n, hop=HOP_STFT_24K, n_fft=N_FFT_24K, fir_len=gen.fir_len, tail=gen.fir_tail
            )
            wav_raw_o = np.clip(wh_o + wn_o, -1.0, 1.0)

        raw_mae = float(np.mean(np.abs(wav_pt - wav_raw_o)))
        raw_max = float(np.max(np.abs(wav_pt - wav_raw_o)))
        raw_corr = float(np.corrcoef(wav_pt, wav_raw_o)[0, 1]) if float(np.std(wav_pt)) > 1e-6 else 1.0
        raw_onnx_parity_by_T[str(T_chk)] = {
            "head_lm_mae": round(lm_head_mae, 6),
            "head_nlm_mae": round(nlm_head_mae, 6),
            "raw_wav_mae": round(raw_mae, 6),
            "raw_wav_max": round(raw_max, 6),
            "raw_corr": round(raw_corr, 6),
        }

        # (B) Full production runtime E2E (includes runtime VTLN when |LH|>0.15 & noise_spike_guard)
        t0 = time.perf_counter()
        wav_rt = synthesize_tract2vox_m33_24k_session(
            sess, nsf_meta, tm, tf, tv, tspk,
            jit_rand_100hz=jit_r, shim_rand_table=shim_r, w_noise=w_n,
            apply_silence_gate=False,
        )
        e2e_ms = (time.perf_counter() - t0) * 1000.0
        mae = float(np.mean(np.abs(wav_pt - wav_rt)))
        max_abs = float(np.max(np.abs(wav_pt - wav_rt)))
        corr = float(np.corrcoef(wav_pt, wav_rt)[0, 1]) if float(np.std(wav_pt)) > 1e-6 else 1.0
        parity_by_T[str(T_chk)] = {
            "e2e_wav_mae": round(mae, 6),
            "e2e_wav_max": round(max_abs, 6),
            "e2e_corr": round(corr, 6),
            "e2e_cpu_ms": round(e2e_ms, 2),
        }

        # (C) Production runtime E2E with LH=0 (isolates spike_guard vs PyTorch with zero runtime VTLN)
        tm_lh0 = tm.copy()
        tm_lh0[:, 19] = 0.0
        wav_pt_lh0 = _run_pt_reference(tm_lh0, tf, tv, tspk, jit_r, shim_r, w_n)["wav_pt"]
        wav_rt_lh0 = synthesize_tract2vox_m33_24k_session(
            sess, nsf_meta, tm_lh0, tf, tv, tspk,
            jit_rand_100hz=jit_r, shim_rand_table=shim_r, w_noise=w_n,
            apply_silence_gate=False,
        )
        lh0_mae = float(np.mean(np.abs(wav_pt_lh0 - wav_rt_lh0)))
        lh0_max = float(np.max(np.abs(wav_pt_lh0 - wav_rt_lh0)))
        lh0_corr = float(np.corrcoef(wav_pt_lh0, wav_rt_lh0)[0, 1]) if float(np.std(wav_pt_lh0)) > 1e-6 else 1.0
        runtime_lh0_parity_by_T[str(T_chk)] = {
            "e2e_wav_mae": round(lh0_mae, 6),
            "e2e_wav_max": round(lh0_max, 6),
            "e2e_corr": round(lh0_corr, 6),
        }

    # (D) V5.1 structural ASP_G harmonic invariance check on exported FP16s ONNX graph
    asp_invariance: Dict[str, Any] = {}
    if (not is_v6) and gen.decouple_asp_noise:
        tm_a0 = tm.copy()
        tm_a0[:, 30] = -1.0  # ASP_G = 0.0
        tm_a0[:, 31] = 0.0   # ASP_TILT = 0.0
        tm_a1 = tm_a0.copy()
        tm_a1[:, 30] = 0.30  # ASP_G = 0.65
        tm_a1[:, 31] = -0.35
        elm_inv = np.ascontiguousarray(pt_ref["elm_pt"][None], dtype=np.float32)
        out_names_chk = ["log_mag", "delta_cos", "delta_sin", "free_cos", "free_sin", "noise_log_mag"]
        o0 = sess.run(out_names_chk, {
            "m33_norm": np.ascontiguousarray(tm_a0[None], dtype=np.float32),
            "f0_hz": np.ascontiguousarray(tf[None], dtype=np.float32),
            "voiced": np.ascontiguousarray(tv[None], dtype=np.float32),
            "spk_emb": np.ascontiguousarray(tspk[None], dtype=np.float32),
            "exc_log_mag": elm_inv,
        })
        o1 = sess.run(out_names_chk, {
            "m33_norm": np.ascontiguousarray(tm_a1[None], dtype=np.float32),
            "f0_hz": np.ascontiguousarray(tf[None], dtype=np.float32),
            "voiced": np.ascontiguousarray(tv[None], dtype=np.float32),
            "spk_emb": np.ascontiguousarray(tspk[None], dtype=np.float32),
            "exc_log_mag": elm_inv,
        })
        har_max_diff = max(float(np.max(np.abs(o0[i] - o1[i]))) for i in range(5))
        noi_mean_diff_db = float(np.mean(np.abs(o1[5] - o0[5])) * 8.6859)
        asp_invariance = {
            "har_heads_max_abs_diff": round(har_max_diff, 8),
            "noise_head_mean_abs_diff_db": round(noi_mean_diff_db, 3),
            "strictly_zero_harmonic_bleed": bool(har_max_diff < 1e-6),
        }

    # Benchmark steady-state 3.0 s (T=150) end-to-end CPU latency (1 warmup + median of 5 runs)
    synthesize_tract2vox_m33_24k_session(sess, nsf_meta, tm, tf, tv, tspk, seed=12345)
    t_runs = []
    for _ in range(5):
        t0 = time.perf_counter()
        synthesize_tract2vox_m33_24k_session(sess, nsf_meta, tm, tf, tv, tspk, seed=12345)
        t_runs.append((time.perf_counter() - t0) * 1000.0)
    cpu_3s_e2e_ms = float(np.median(t_runs))

    info = {
        "arch": arch_label,
        "ckpt": str(ckpt_path),
        "step": int(ck.get("step", 0)),
        "use_ema": bool(use_ema),
        "n_params": int(n_params),
        "fp32_bytes": int(fp32_p.stat().st_size),
        "fp16s_bytes": int(fp16s_p.stat().st_size),
        "fp32_mb": round(fp32_p.stat().st_size / 1024**2, 2),
        "fp16s_mb": round(fp16s_p.stat().st_size / 1024**2, 2),
        "fp16s_sha256": _sha256_file(fp16s_p),
        "sidecar_sha256": _sha256_file(sidecar_p),
        "cpu_3s_e2e_ms": round(cpu_3s_e2e_ms, 2),
        "rtf_cpu": round(cpu_3s_e2e_ms / 3000.0, 4),
        "nsf_compat_flags": {
            "asp_tilt_in_harm": bool(nsf_meta.get("asp_tilt_in_harm", True)),
            "valley_guard_scale": float(nsf_meta.get("valley_guard_scale", 1.0)),
            "runtime_lh_vtln_scale": float(nsf_meta.get("runtime_lh_vtln_scale", 1.0)),
        },
        "raw_onnx_parity_by_T": raw_onnx_parity_by_T,
        "parity_by_T": parity_by_T,
        "runtime_lh0_parity_by_T": runtime_lh0_parity_by_T,
        "asp_invariance": asp_invariance,
        "registry_contract_valid": bool(contract_info),
    }
    (out_dir / "onnx_verify.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    print(f"[EXPORT {arch_label} DONE] {json.dumps(info, ensure_ascii=False)}", flush=True)
    return info


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", type=str, required=True)
    ap.add_argument("--out-dir", type=str, required=True)
    ap.add_argument("--no-ema", action="store_true")
    ap.add_argument("--valley-guard-scale", type=float, default=None)
    ap.add_argument("--runtime-lh-vtln-scale", type=float, default=None)
    args = ap.parse_args()
    export_vocoder(
        Path(args.ckpt),
        Path(args.out_dir),
        use_ema=not args.no_ema,
        valley_guard_scale_override=args.valley_guard_scale,
        runtime_lh_vtln_scale_override=args.runtime_lh_vtln_scale,
    )


if __name__ == "__main__":
    main()
