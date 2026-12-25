"""Step P2_3A (Core 2.3 V5.1 Route A+): Decoupled V5.1-Hybrid-TD-FIR 24 kHz Vocoder Training & Staging Export.

Preserves 100% identical 5-in / 6-out ONNX tensor contract (`Tract2Vox-Lite` slot) while resolving every
major Core 2.2 / Core 2.3 Exp1 defect in a single unified run:
  1. Structural ASP_G Decoupling (Route A+ V5.1):
     - Harmonic trunk masks ASP_G (30) & ASP_TILT (31) to modal neutral (-1.0, 0.0) and sets `asp_tilt_in_harm=False`.
     - Dedicated lightweight noise branch (`noi_glottis_film + noi_asp_proj + noi_refine + up_2x_noi + up_norm_noi`)
       receives full unmasked controls -> mathematical `∂wav_har / ∂ASP_G == 0.00 dB` across 20..3200 Hz!
     - Monotonic ASP_G noise calibration across `[0.15, 0.90]` fixes `breathy`/`whispery` chasm & `whispery_falsetto`.
  2. Checkerboard-Free Upsampling (`--upsample-mode linear_conv`):
     - Replaces `ConvTranspose1d(stride=2, k=4)` with DC-projected `LinearUpsample2xBlock` to eliminate 50 Hz
       even/odd envelope ripple on low-F0 male bass (`m4_bass_1`) and voiceless frames.
  3. High-F0 Singing Naturalness & 900 Hz Expansion:
     - Exact zero-shock affine reparameterization expands in-graph `log_f0` upper bound from 600 -> 1000 Hz.
     - GT-matched bounded `valley_loss` prevents over-cleaning (`+8.76 dB` over GT in Exp1) and pairs cleanly
       with parameterized `valley_guard_scale` (default `0.45`) in `tract2vox_m33_24k_nsf_params.json`.
     - Adds speaker-disjoint cross-clip singing speaker similarity (`sing_spk_cos_xclip`) alongside self-clip.
  4. Stop Aspiration Clarity (`apʰa / akʰa` & `tɕʰ`, aligned with `IPA2Tract-Lite v4.1`):
     - Erodes strong closure low-band suppression inward by >= 2 frames (20 ms = 1 full 50 Hz frame) from the
       release boundary and removes the right-edge `-7.0` clamp.
     - Lane C stop-aspiration augmentation matches `IPA2Tract v4.1` contract (`PR <= 885 Pa`, `RA <= -0.04`,
       `ASP_G ∈ [0.12, 0.55]`), while keeping unaspirated `p/t/k` clean.
  5. Anti-Whistle Noise Regularizer + Low-Pressure VoQS Dynamic Range + `4-12 kHz` Preservation:
     - Frequency 2nd-difference & soft-knee (`-0.15 neper`) penalty on `noise_log_mag` suppresses narrowband whistles.
     - Soft-phonation RMS loss extends down to `0.004` so `-36..-42 dBFS` breathy/whisper recordings keep natural range.
     - Strengthened `l_hi4_12k_a` protects the `val_t3_hi4_12k_abs_err_db <= 1.80 dB` acceptance gate.
  6. Upstream Phase 1B/1C/2.1 Integration & Clean Eval Hygiene:
     - Supports `--spk-ckpt` (e.g. `Vox2Spk v3.4`, with automatic live GPU speaker-embedding extraction),
       `--t3-ckpt` (e.g. `Vox2Tract v23`), and `--va-c23-onnx` (e.g. `Vox2Align v2.3`).
     - Fixes `CORE1_VA_ONNX` eval bug by explicitly loading true Core 1 `vox2align_m33_v3_robust/vox2align_m33_fp16s.onnx`.
     - Copies final verified ONNX + sidecar JSON ONLY to `outputs/staging_core23/models/Tract2Vox-Lite/`
       (NEVER modifies `engine/model_bundle/`!).
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import copy
import gc
import json
import math
import os
from pathlib import Path
import random
import shutil
import subprocess
import sys

# VoxFigura-Core-Training self-contained path bootstrap
from voxfigura_train.config import bootstrap_paths as _vf_bootstrap_paths
_vf_bootstrap_paths()
import time
from typing import Any

import numpy as np
import onnxruntime as ort
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent
REPO_ROOT = ROOT.parents[1]
ENGINE_DIR = REPO_ROOT / "engine"
TT3_SRC_ROOT = Path(__file__).resolve().parents[1]
TT3_BUNDLE = ENGINE_DIR / "model_bundle" / "src"
KF_PKG_DIR = ENGINE_DIR / "model_bundle" / "packages" / "kf_ipa_synth"
ONNX_TOOLS = ROOT / "__unused_onnx_tools__"
M42_DIR = ROOT / "__unused_m42__"
for p_str in (
    str(ONNX_TOOLS),
    str(M42_DIR),
    str(KF_PKG_DIR),
    str(ROOT),
    str(ENGINE_DIR),
    str(TT3_SRC_ROOT) if (TT3_SRC_ROOT / "tt3" / "models.py").is_file() else str(TT3_BUNDLE),
):
    if Path(p_str).is_dir():
        while p_str in sys.path:
            sys.path.remove(p_str)
        sys.path.insert(0, p_str)

from core23_helpers import (  # noqa: E402
    C22_VA_ONNX,
    DEFAULT_C1_STUDENT_CKPT,
    DEFAULT_C1_TEACHER_CKPT,
    DEFAULT_PHON_PACK,
    DEFAULT_SPK_CKPT,
    DEFAULT_T3_CKPT,
    DEFAULT_VOC_CACHE,
    OUTPUTS_DIR,
    SMOKE_T3_CKPT,
    TorchAcoustic165Core2Frontend,
    _BrowserStudentMasked,
    _T2LiveProbeCtx,
    _append_jsonl_strict,
    _atomic_torch_save,
    _atomic_write_json_strict,
    _build_t3cl_hybrid_batch_core22,
    _build_voqs_morph_batch_core22,
    _compute_frame_ac_peak_100hz,
    _diff_ac165_only,
    _extract_sd,
    _forward_v5_with_exc,
    _huber_pos,
    _measure_hnr_and_peak_f0_24k,
    _read_d2_strict_clean,
    _synth_from_heads_v5,
    assert_clean_isolation_v23 as _assert_clean_isolation,
    audit_7_phonations_demo,
    evaluate_v5_core22_val,
)
from m33_onnx_runtime import (  # noqa: E402
    get_nsf_params,
    synthesize_tract2vox_m33_24k_session,
)
from onnx_inference import load_speaker_profile_embedding  # noqa: E402
from core23_singing_losses import (  # noqa: E402
    _clean_audio,
    _spectral_stats_24k,
    _stft_mag,
    _visible_windows,
    _weighted_mean,
    apply_non_f0_m33_micro_jitter,
    lf_cycle_coherence_loss_24k,
    measure_singing_highf0_metrics_24k,
)
from export_vocoder_v5_v6_onnx import export_vocoder  # noqa: E402
from m33_contract import M33_INDEX as IDX  # noqa: E402
from tract2vox_conformer_24k import (  # noqa: E402
    HOP_16K,
    HOP_24K,
    MultiPeriodDiscriminator24k,
    MultiResLinearSTFTAndEnvLoss,
    MultiResSTFTDiscriminator,
    MultiScaleMelLossBand,
    SR_16K,
    SR_24K,
    feat_match_loss,
    lowpass_16k_matched,
    lsgan_d_loss,
    lsgan_g_loss,
    resample_24k_to_16k_torch,
)
from tract2vox_hybrid_hnm_24k import (  # noqa: E402
    ConformerHybridHNM24k,
    load_warmstart_v51_from_v5,
    td_minphase_fir_noise_filter_torch,
)
from train_m33_inverter import FrozenWavLM25, Vox2TractM33Teacher  # noqa: E402
from train_m33_stage5_student import BrowserLightM33Student  # noqa: E402
from train_tract2vox_conformer_24k import _diff_wavlm25, _extract_speaker_emb_torch  # noqa: E402
from train_tract2vox_core23 import (  # noqa: E402
    Core23T4Prefetcher,
    _build_t4_v23_pools,
    _compute_core23_selection_score,
)
from tt3.browser_m27_models import BrowserLightSpeakerEncoder  # noqa: E402
from wide_f0_frontend import _load_swift_f0_cls, compute_pitch_cues_torch  # noqa: E402

_assert_clean_isolation()

DEFAULT_C22_CKPT = OUTPUTS_DIR / "checkpoints" / "tract2vox_m33_24k_hybrid_v5_core22_r3" / "best.pt"
DEFAULT_CKPT_DIR = OUTPUTS_DIR / "checkpoints" / "tract2vox_m33_24k_hybrid_v51_core23"
DEFAULT_METRICS_PATH = OUTPUTS_DIR / "metrics" / "tract2vox_core23_v51.jsonl"
DEFAULT_STAGING_DIR = OUTPUTS_DIR / "staging_core23" / "models" / "Tract2Vox-Lite"
DEFAULT_GATE_REPORT = OUTPUTS_DIR / "benchmarks" / "t4_v23_v51_gate_report.json"
TRUE_CORE1_VA_ONNX = OUTPUTS_DIR / "checkpoints" / "vox2align_m33_v3_robust" / "vox2align_m33_fp16s.onnx"

# Aligned with `IPA2Tract-Lite v4.1` aspiration boundary contract (#21):
#   PR <= 885 Pa (norm +0.10625), RA <= -0.04 on asp_core, ASP_G in [0.12, 0.55]
ASP_PR_MAX_NORM = 2.0 * (885.0 / 1600.0) - 1.0  # +0.10625


@torch.inference_mode()
def _refresh_val_and_probe_speakers(
    spk_model: BrowserLightSpeakerEncoder,
    val_a: list[dict[str, Any]],
    val_sing_a: list[dict[str, Any]],
    t2_probe: _T2LiveProbeCtx,
    device: torch.device,
) -> dict[str, Any]:
    """Re-extract `spk_emb_f16` for val sets + `t2_probe.spk_male/female` using the active `spk_model` (e.g. Vox2Spk v3.4)."""
    inv_s = np.float32(1.0 / 32767.0)
    male_embs: list[np.ndarray] = []
    female_embs: list[np.ndarray] = []

    def _refresh_list(recs: list[dict[str, Any]], collect_gender: bool) -> int:
        n_done = 0
        # Group by exact trimmed waveform length so zero-padding NEVER perturbs BrowserLightSpeakerEncoder CMN/pooling!
        by_len: dict[int, list[tuple[dict[str, Any], np.ndarray]]] = defaultdict(list)
        for r in recs:
            w = r["wav_i16"][: 150 * HOP_24K].astype(np.float32) * inv_s
            if len(w) < 50 * HOP_24K:
                w = np.pad(w, (0, 50 * HOP_24K - len(w)))
            by_len[len(w)].append((r, w))
        for _wlen, grp in by_len.items():
            for s in range(0, len(grp), 16):
                sub = grp[s : s + 16]
                y24 = torch.from_numpy(np.stack([w for _, w in sub])).to(device)
                y16 = resample_24k_to_16k_torch(y24)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16) if device.type == "cuda" else torch.amp.autocast("cpu", enabled=False):
                    embs = _extract_speaker_emb_torch(spk_model, y16).float().cpu().numpy()
                for (r, _), e in zip(sub, embs):
                    r["spk_emb_f16"] = e.astype(np.float16)
                    n_done += 1
                    if collect_gender:
                        vf = np.asarray(r["vf0"]) > 0.5
                        f0 = np.asarray(r["f0_f16"], dtype=np.float32)
                        if int(vf.sum()) >= 15:
                            med_f0 = float(np.median(f0[vf]))
                            if 85.0 <= med_f0 <= 155.0:
                                male_embs.append(e.astype(np.float32))
                            elif 195.0 <= med_f0 <= 300.0:
                                female_embs.append(e.astype(np.float32))
        return n_done

    n_sp = _refresh_list(val_a, collect_gender=True)
    n_sg = _refresh_list(val_sing_a, collect_gender=False)
    if male_embs:
        m_vec = np.mean(np.stack(male_embs, axis=0), axis=0).astype(np.float32)
        m_vec /= float(np.linalg.norm(m_vec) + 1e-8)
        t2_probe.spk_male = m_vec
    if female_embs:
        f_vec = np.mean(np.stack(female_embs, axis=0), axis=0).astype(np.float32)
        f_vec /= float(np.linalg.norm(f_vec) + 1e-8)
        t2_probe.spk_female = f_vec
    return {
        "refreshed_val_a": n_sp,
        "refreshed_val_sing_a": n_sg,
        "probe_male_clips": len(male_embs),
        "probe_female_clips": len(female_embs),
    }


def _verify_v51_lh0_and_wideband(
    ckpt_path: Path,
    ckpt_dir: Path,
    *,
    spk_female: np.ndarray | None = None,
) -> dict[str, Any]:
    """V5.1-aware ONNX LH=0 parity + wideband 440..1568 Hz HNR + runtime ASP_G harmonic invariance verifier."""
    ck = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
    sd = ck.get("gen_ema", ck["gen"])
    arch_cfg = dict(ck.get("arch_config") or {})
    if ("decouple_asp_noise" not in arch_cfg) and any(k.startswith("noi_glottis_film.") for k in sd):
        arch_cfg["decouple_asp_noise"] = True
        arch_cfg.setdefault("asp_tilt_in_harm", False)
    if ("upsample_mode" not in arch_cfg) and ("up_2x.conv_up.weight" in sd):
        arch_cfg["upsample_mode"] = "linear_conv"
    gen = ConformerHybridHNM24k.from_arch_config(arch_cfg).eval().cpu().float()
    gen.load_state_dict(sd, strict=True)

    fp16s_p = ckpt_dir / "tract2vox_m33_24k_fp16s.onnx"
    nsf_p = ckpt_dir / "tract2vox_m33_24k_nsf_params.json"
    nsf_meta = get_nsf_params(nsf_p)
    so = ort.SessionOptions()
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    so.intra_op_num_threads = 4
    so.inter_op_num_threads = 1
    sess = ort.InferenceSession(str(fp16s_p), sess_options=so, providers=["CPUExecutionProvider"])

    from tract2vox_hybrid_hnm_24k import td_minphase_fir_noise_filter_torch

    parity_lh0: dict[str, Any] = {}
    for t_chk in (40, 100, 150):
        rng = np.random.default_rng(2000 + t_chk)
        tm = rng.uniform(-0.85, 0.85, size=(t_chk, 33)).astype(np.float32)
        tm[:, 19] = 0.0  # LH = 0
        tm[:, 20] = 0.25
        tm[:, 25] = 0.80
        tf = np.full(t_chk, 180.0, dtype=np.float32)
        tv = np.ones(t_chk, dtype=np.float32)
        tv[t_chk // 2 : (t_chk * 3) // 4] = 0.0
        tm[t_chk // 2 : (t_chk * 3) // 4, 25] = -1.0
        tspk = rng.standard_normal(512).astype(np.float32)
        tspk /= float(np.linalg.norm(tspk) + 1e-8)
        jit_r = rng.standard_normal(t_chk * 2).astype(np.float32)
        shim_r = (rng.random(4096, dtype=np.float32) * 2.0 - 1.0).astype(np.float32)
        w_n = rng.standard_normal(t_chk * 480).astype(np.float32)

        with torch.inference_mode():
            tm_t, tf_t, tv_t, ts_t = torch.from_numpy(tm)[None], torch.from_numpy(tf)[None], torch.from_numpy(tv)[None], torch.from_numpy(tspk)[None]
            exc_pt, nwb_pt = gen.glottis_nsf(
                tm_t, tf_t, tv_t,
                jit_rand_100hz=torch.from_numpy(jit_r).view(1, 1, -1),
                shim_rand_table=torch.from_numpy(shim_r),
                w_noise=torch.from_numpy(w_n).view(1, -1),
                init_phase=torch.zeros(1, 1, 1, dtype=torch.float64),
            )
            es_pt = torch.stft(exc_pt.float(), n_fft=gen.n_fft, hop_length=gen.hop_stft, win_length=gen.n_fft, window=gen.stft_win, center=True, return_complex=True)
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
            wh_pt = torch.istft(sh, n_fft=gen.n_fft, hop_length=gen.hop_stft, win_length=gen.n_fft, window=gen.stft_win, center=True, length=t_chk * 480)
            wn_pt = td_minphase_fir_noise_filter_torch(
                nlm_pt, nwb_pt, hop=gen.hop_stft, n_fft=gen.n_fft, fir_len=gen.fir_len, tail=gen.fir_tail,
                mp_w=gen.fir_mp_w, taper=gen.fir_taper, fade=gen.fir_fade,
            )
            wav_pt = (wh_pt + wn_pt).clamp(-1.0, 1.0)[0].numpy()

        wav_rt = synthesize_tract2vox_m33_24k_session(
            sess, nsf_meta, tm, tf, tv, tspk,
            jit_rand_100hz=jit_r, shim_rand_table=shim_r, w_noise=w_n, apply_silence_gate=False,
        )
        parity_lh0[str(t_chk)] = {
            "e2e_wav_mae": round(float(np.mean(np.abs(wav_pt - wav_rt))), 6),
            "e2e_wav_max": round(float(np.max(np.abs(wav_pt - wav_rt))), 6),
            "e2e_corr": round(float(np.corrcoef(wav_pt, wav_rt)[0, 1]) if float(np.std(wav_pt)) > 1e-6 else 1.0, 6),
        }

    # Wideband runtime HNR ladder (440..1568 Hz) + Native LH spectral centroid probe (runtime_lh_vtln_scale=0.0)
    from m33_contract import M33_NEUTRAL, normalize_m33

    base_row = M33_NEUTRAL.copy()
    base_row[IDX["PR"]] = 840.0
    base_row[IDX["RA"]] = 0.92
    base_row[IDX["ASP_G"]] = 0.0
    m_vow = np.tile(normalize_m33(base_row)[None, :], (40, 1)).astype(np.float32)
    v_vow = np.ones(40, dtype=np.float32)
    if spk_female is None:
        rng_s = np.random.default_rng(999)
        spk_f = rng_s.standard_normal(512).astype(np.float32)
        spk_f /= float(np.linalg.norm(spk_f) + 1e-8)
    else:
        spk_f = np.asarray(spk_female, dtype=np.float32).reshape(512)

    wideband_hnr: dict[str, Any] = {}
    for f_hz in (440.0, 550.0, 645.0, 880.0, 1568.0):
        w = synthesize_tract2vox_m33_24k_session(sess, nsf_meta, m_vow, np.full(40, f_hz, dtype=np.float32), v_vow, spk_f, seed=20261226)
        hnr_v, pk_f0, rms_db = _measure_hnr_and_peak_f0_24k(w, f_hz)
        wideband_hnr[f"{int(f_hz)}Hz"] = {
            "hnr_db": round(hnr_v, 2),
            "peak_f0_hz": round(pk_f0, 1),
            "rms_db": round(rms_db, 2),
        }

    # Native neural LH response (strictly disabling runtime VTLN so we measure genuine learned LH shift!)
    def _band_centroid_hz(w_arr: np.ndarray, lo_hz: float = 1500.0, hi_hz: float = 5500.0) -> float:
        seg = np.asarray(w_arr[4 * HOP_24K : -4 * HOP_24K], dtype=np.float64)
        spec = np.abs(np.fft.rfft((seg - seg.mean()) * np.hanning(len(seg)))) ** 2
        fr = np.fft.rfftfreq(len(seg), 1.0 / float(SR_24K))
        msk = (fr >= lo_hz) & (fr <= hi_hz)
        pwr = spec[msk]
        return float(np.sum(fr[msk] * pwr) / max(float(np.sum(pwr)), 1e-18))

    nsf_no_vtln = {**nsf_meta, "runtime_lh_vtln_scale": 0.0}
    m_lh_lo = m_vow.copy(); m_lh_lo[:, IDX["LH"]] = -0.80
    m_lh_hi = m_vow.copy(); m_lh_hi[:, IDX["LH"]] = +0.80
    w_lh_lo = synthesize_tract2vox_m33_24k_session(sess, nsf_no_vtln, m_lh_lo, np.full(40, 220.0, np.float32), v_vow, spk_f, seed=20261226)
    w_lh_hi = synthesize_tract2vox_m33_24k_session(sess, nsf_no_vtln, m_lh_hi, np.full(40, 220.0, np.float32), v_vow, spk_f, seed=20261226)
    native_lh_shift_hz = round(_band_centroid_hz(w_lh_hi) - _band_centroid_hz(w_lh_lo), 1)

    return {
        "parity_lh0": parity_lh0,
        "wideband_hnr": wideband_hnr,
        "native_lh_1500_5500_shift_hz": native_lh_shift_hz,
    }


def _forward_v51_with_exc(
    gen: ConformerHybridHNM24k,
    m33: torch.Tensor,
    f0: torch.Tensor,
    v: torch.Tensor,
    spk: torch.Tensor,
    *,
    use_bf16: bool = False,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Lossless V5.1 forward: FP64 phase + FP32 STFT/iSTFT/TD-FIR, optional bf16 autocast ONLY on neural Conformer heads."""
    B, T, _ = m33.shape
    L = T * gen.hop
    exc_wav, n_wb = gen.glottis_nsf(m33, f0, v)
    exc_spec = torch.stft(
        exc_wav.float(),
        n_fft=gen.n_fft,
        hop_length=gen.hop_stft,
        win_length=gen.n_fft,
        window=gen.stft_win,
        center=True,
        return_complex=True,
    )
    exc_mag = torch.sqrt(exc_spec.real.square() + exc_spec.imag.square() + 1e-7)
    exc_log_mag = torch.log(exc_mag.clamp_min(1e-5))
    exc_u_cos = exc_spec.real / exc_mag
    exc_u_sin = exc_spec.imag / exc_mag

    bf16_on = bool(use_bf16 and m33.device.type == "cuda")
    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=bf16_on):
        log_mag_raw, d_u_cos_raw, d_u_sin_raw, f_cos_raw, f_sin_raw, noise_log_mag_raw, v_gate_100_raw = gen.predict_heads(
            m33, f0, v, spk, exc_log_mag
        )

    # Strictly FP32 from exp/iSTFT/FIR onward for zero numerical degradation
    log_mag = log_mag_raw.float()
    d_u_cos = d_u_cos_raw.float()
    d_u_sin = d_u_sin_raw.float()
    f_cos = f_cos_raw.float()
    f_sin = f_sin_raw.float()
    noise_log_mag = noise_log_mag_raw.float()
    v_gate_100 = v_gate_100_raw.float()

    mag = torch.exp(log_mag)
    rot_cos = exc_u_cos * d_u_cos - exc_u_sin * d_u_sin
    rot_sin = exc_u_sin * d_u_cos + exc_u_cos * d_u_sin
    out_cos = rot_cos + f_cos
    out_sin = rot_sin + f_sin
    out_norm = torch.sqrt(out_cos.square() + out_sin.square() + 1e-7)
    spec_har = torch.complex(mag * (out_cos / out_norm), mag * (out_sin / out_norm))
    wav_har = torch.istft(
        spec_har,
        n_fft=gen.n_fft,
        hop_length=gen.hop_stft,
        win_length=gen.n_fft,
        window=gen.stft_win,
        center=True,
        length=L,
    )
    wav_noi = td_minphase_fir_noise_filter_torch(
        noise_log_mag,
        n_wb,
        hop=gen.hop_stft,
        n_fft=gen.n_fft,
        fir_len=gen.fir_len,
        tail=gen.fir_tail,
        mp_w=gen.fir_mp_w,
        taper=gen.fir_taper,
        fade=gen.fir_fade,
    )
    wav_24k = (wav_har + wav_noi).clamp(-1.0, 1.0)
    return wav_24k, {
        "har_log_mag": log_mag,
        "noise_log_mag": noise_log_mag,
        "v_gate_100": v_gate_100,
        "wav_har": wav_har,
        "wav_noi": wav_noi,
        "exc_log_mag": exc_log_mag,
        "exc_u_cos": exc_u_cos,
        "exc_u_sin": exc_u_sin,
        "n_wb": n_wb,
        "d_u_cos": d_u_cos,
        "d_u_sin": d_u_sin,
        "f_cos": f_cos,
        "f_sin": f_sin,
    }


def _pin_pack_tensors(pack: dict[str, Any], *, enable_pin: bool) -> dict[str, Any]:
    if not enable_pin:
        return pack
    return {
        k: (v.pin_memory() if isinstance(v, torch.Tensor) and v.device.type == "cpu" else v)
        for k, v in pack.items()
    }


def _erode_closure_right_100hz(cl_mask_100: torch.Tensor, margin_frames: int = 2) -> torch.Tensor:
    """Keep ONLY pure closure interior strictly >= `margin_frames` (default 20 ms = 1 full 50 Hz frame) before release."""
    out = (cl_mask_100 > 0.5)
    for k in range(1, max(1, int(margin_frames)) + 1):
        # Pad right with 1.0 so clip-end closures stay valid; any 0 within k frames on the right erodes the edge!
        shifted = F.pad(cl_mask_100[:, :, k:], (0, k), value=1.0) > 0.5
        out = out & shifted
    return out.float()


def _gt_matched_valley_and_tilt_loss_24k(
    pred_wav: torch.Tensor,
    target_wav: torch.Tensor,
    f0_hz: torch.Tensor,
    voiced: torch.Tensor,
    *,
    sample_rate: int = SR_24K,
    hop: int = HOP_24K,
    high_f0_boost: float = 0.5,
    frame_extra_mask: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """GT-matched bounded inter-harmonic valley + glottal-tilt loss (eliminates Exp1 +8.76 dB sterile over-cleaning!).

    Penalizes BOTH under-cleaning (`gt_pvr - pred_pvr > 0.5 dB`, weight 1.0) AND sterile over-cleaning
    (`pred_pvr - gt_pvr > 1.5 dB`, weight 0.65), plus a gentle floor-excess term so natural breathy vocal bloom survives.
    """
    _, n_frames = f0_hz.shape
    f0_det = f0_hz.detach().float()
    active = (voiced.detach() > 0.5) & torch.isfinite(f0_det) & (f0_det >= 65.0) & (f0_det <= 1200.0)
    if frame_extra_mask is not None:
        active = active & (frame_extra_mask.detach() > 0.5)
    fundamental = torch.where(active, f0_det, torch.full_like(f0_det, 220.0))
    sample_mask = active.repeat_interleave(hop, dim=1)

    p_wav = _clean_audio(pred_wav, sample_mask)
    y_wav = _clean_audio(target_wav.detach(), sample_mask)
    f0_w = 1.0 + float(high_f0_boost) * ((fundamental - 280.0) / 140.0).clamp(0.0, 1.0)

    tilt_terms: list[torch.Tensor] = []
    valley_terms: list[torch.Tensor] = []
    for size in (1024, 2048):
        support = _visible_windows(sample_mask, size, hop, n_frames)
        if not bool(support.any()):
            continue
        p_spec = _stft_mag(p_wav, size, hop, n_frames)
        with torch.no_grad():
            y_spec = _stft_mag(y_wav, size, hop, n_frames)
            yp, ybands = _spectral_stats_24k(y_spec, fundamental, support, sample_rate, size)
        pp, pbands = _spectral_stats_24k(p_spec, fundamental, support, sample_rate, size)

        act_tilt = support & yp["valid"]
        if bool(act_tilt.any()):
            diff_h12 = F.smooth_l1_loss(pp["h1_h2_db"] * 0.1, yp["h1_h2_db"] * 0.1, beta=0.3, reduction="none")
            diff_h1a3 = F.smooth_l1_loss(pp["h1_a3_db"] * 0.1, yp["h1_a3_db"] * 0.1, beta=0.3, reduction="none")
            tilt_terms.append(_weighted_mean(0.5 * (diff_h12 + diff_h1a3), act_tilt.float() * f0_w))

        b_losses: list[torch.Tensor] = []
        for (pv, sel, _, pred_pvr), (yv, _, y_valid, gt_pvr) in zip(pbands, ybands):
            v_act = support & y_valid
            if not bool(v_act.any()):
                continue
            # Scale dB margins by 0.1 so loss sits in O(0.1..0.4) range matching mel/tilt losses
            under_clean = F.relu((gt_pvr.detach() - pred_pvr) - 0.5) * 0.1
            over_clean = F.relu((pred_pvr - gt_pvr.detach()) - 1.5) * 0.1
            w_gt = ((gt_pvr.detach() - 10.0) / 14.0).clamp(0.25, 1.0)
            pvr_match = under_clean * w_gt + 0.65 * over_clean
            # Mild spectral-floor excess check (prevents valley fill without crushing below GT)
            cnt = sel.sum(-1).clamp_min(1).to(pv.dtype)
            raw_excess = torch.where(sel, (pv.log() - yv.log()).clamp_min(0.0), torch.zeros_like(pv)).sum(-1) / cnt
            b_losses.append(_weighted_mean(pvr_match + 0.30 * raw_excess * w_gt, v_act.float() * f0_w))
        if b_losses:
            valley_terms.append(sum(b_losses) / float(len(b_losses)))

    zero = pred_wav.new_zeros((), dtype=torch.float32)
    loss_valley = (sum(valley_terms) / float(len(valley_terms))) if valley_terms else zero
    loss_tilt = (sum(tilt_terms) / float(len(tilt_terms))) if tilt_terms else zero
    return loss_valley, loss_tilt


def _compute_noise_whistle_smooth_loss(noise_log_mag: torch.Tensor) -> torch.Tensor:
    """Anti-whistle frequency 2nd-difference + soft-knee (-0.15 neper) regularizer on `noise_log_mag`."""
    # Ignore DC (0) and Nyquist (512) edge pins
    nlm = noise_log_mag[:, 1:-1, :]
    d2_f = nlm[:, 2:, :] - 2.0 * nlm[:, 1:-1, :] + nlm[:, :-2, :]
    # Allow natural vocal-tract formant curvature (<= 0.35 neper/bin^2), penalize narrow 1-bin Q>50 whistles
    l_spike = F.relu(d2_f.abs() - 0.35).square().mean()
    # Soft-ceiling matching runtime `V5_NOISE_SOFT_KNEE = -0.15`
    l_ceil = F.relu(nlm + 0.15).square().mean()
    return l_spike + 0.5 * l_ceil


def _compute_v51_asp_noise_calibration_loss(
    gen: ConformerHybridHNM24k,
    m_base: torch.Tensor,
    f0_base: torch.Tensor,
    v_base: torch.Tensor,
    spk_base: torch.Tensor,
    exc_log_mag_base: torch.Tensor,
    nlm_base: torch.Tensor,
    rng: np.random.Generator,
) -> torch.Tensor:
    """Train V5.1 dedicated noise branch for smooth, monotonic ASP_G breathy->whispery progression across all F0.

    Because V5.1 harmonic outputs are structurally invariant (`∂wav_har/∂ASP_G == 0.00 dB`), this paired loss
    calibrates `noise_log_mag` across two ordered ASP_G levels (`low ∈ [0.22, 0.42]` for `breathy` and
    `high ∈ [0.58, 0.88]` for `whispery`) so:
      1. `breathy` delivers clearly audible mid-high `1.5-8 kHz` air (+7..+13 dB over modal floor, fixing modal/breathy inversion).
      2. `whispery` rises strictly above `breathy` (`nlm_hi > nlm_lo + margin`) with smooth warm `6-12 kHz` roll-off.
      3. High-F0 `whispery_falsetto` (`300-550 Hz`) receives the same calibrated air lift instead of under-firing.
    """
    bsz, t_len, _ = m_base.shape
    device = m_base.device
    pr_pa = 0.5 * (m_base[..., IDX["PR"]].clamp(-1.0, 1.0) + 1.0) * 1600.0
    asp_01 = 0.5 * (m_base[..., IDX["ASP_G"]].clamp(-1.0, 1.0) + 1.0)
    ca_phys = m_base[..., IDX["CA"]].clamp(-1.0, 1.0) * 0.25
    clean_v = (v_base > 0.5) & (pr_pa >= 180.0) & (asp_01 <= 0.12) & (ca_phys <= 0.04)
    if int(clean_v.sum().item()) < 8:
        return m_base.new_zeros((), dtype=torch.float32)

    asp_lo = torch.tensor([float(rng.uniform(0.24, 0.42)) for _ in range(bsz)], device=device, dtype=torch.float32)
    asp_hi = torch.tensor([float(rng.uniform(0.60, 0.86)) for _ in range(bsz)], device=device, dtype=torch.float32)

    m_zero = m_base.detach().clone()
    m_zero[..., IDX["ASP_G"]] = torch.where(clean_v, torch.full_like(m_zero[..., IDX["ASP_G"]], -1.0), m_zero[..., IDX["ASP_G"]])
    m_zero[..., IDX["ASP_TILT"]] = torch.where(clean_v, torch.zeros_like(m_zero[..., IDX["ASP_TILT"]]), m_zero[..., IDX["ASP_TILT"]])

    m_lo = m_zero.clone()
    m_hi = m_zero.clone()
    m_lo[..., IDX["ASP_G"]] = torch.where(clean_v, (2.0 * asp_lo - 1.0).view(bsz, 1).expand(bsz, t_len), m_lo[..., IDX["ASP_G"]])
    m_hi[..., IDX["ASP_G"]] = torch.where(clean_v, (2.0 * asp_hi - 1.0).view(bsz, 1).expand(bsz, t_len), m_hi[..., IDX["ASP_G"]])
    # Keep ASP_TILT smoothly realistic (-0.25..0.05) when testing breathy/whispery air
    tilt_cf = torch.tensor([float(rng.uniform(-0.25, 0.05)) for _ in range(bsz)], device=device, dtype=torch.float32).view(bsz, 1)
    m_lo[..., IDX["ASP_TILT"]] = torch.where(clean_v, tilt_cf.expand(bsz, t_len), m_lo[..., IDX["ASP_TILT"]])
    m_hi[..., IDX["ASP_TILT"]] = torch.where(clean_v, tilt_cf.expand(bsz, t_len), m_hi[..., IDX["ASP_TILT"]])
    # On half of calibration clips, also vary RA/CA into realistic breathy/whispery range so the noise branch
    # fires reliably under BOTH single-slider ASP_G AND full VoQS breathy/whispery presets!
    for bi_c in range(bsz):
        if bi_c % 2 == 1 and bool(clean_v[bi_c].any()):
            cv_b = clean_v[bi_c]
            ra_lo = float(rng.uniform(0.42, 0.68))
            ra_hi = float(rng.uniform(0.24, 0.48))
            ca_lo = float(rng.uniform(0.14, 0.28))  # 0.035..0.070 cm^2
            ca_hi = float(rng.uniform(0.24, 0.44))  # 0.060..0.110 cm^2
            m_lo[bi_c, :, IDX["RA"]] = torch.where(cv_b, m_lo[bi_c, :, IDX["RA"]].new_full((), ra_lo), m_lo[bi_c, :, IDX["RA"]])
            m_hi[bi_c, :, IDX["RA"]] = torch.where(cv_b, m_hi[bi_c, :, IDX["RA"]].new_full((), ra_hi), m_hi[bi_c, :, IDX["RA"]])
            m_lo[bi_c, :, IDX["CA"]] = torch.where(cv_b, m_lo[bi_c, :, IDX["CA"]].new_full((), ca_lo), m_lo[bi_c, :, IDX["CA"]])
            m_hi[bi_c, :, IDX["CA"]] = torch.where(cv_b, m_hi[bi_c, :, IDX["CA"]].new_full((), ca_hi), m_hi[bi_c, :, IDX["CA"]])

    _, _, _, _, _, nlm_zero, _ = gen.predict_heads(m_zero, f0_base.detach(), v_base.detach(), spk_base.detach(), exc_log_mag_base.detach())
    _, _, _, _, _, nlm_lo, _ = gen.predict_heads(m_lo, f0_base.detach(), v_base.detach(), spk_base.detach(), exc_log_mag_base.detach())
    _, _, _, _, _, nlm_hi, _ = gen.predict_heads(m_hi, f0_base.detach(), v_base.detach(), spk_base.detach(), exc_log_mag_base.detach())

    clean_100 = F.pad(
        F.interpolate(clean_v.float().unsqueeze(1), scale_factor=2.0, mode="linear", align_corners=False),
        (0, 1),
        mode="replicate",
    )
    w_m = (clean_100 > 0.7).float()
    w_sum = w_m.sum()
    if float(w_sum.item()) < 2.0:
        return m_base.new_zeros((), dtype=torch.float32)

    # 0) Guard clean modal floor (ASP_G=0) so calibration NEVER lifts modal background noise / lowers HNR!
    l_zero_floor = (F.relu(nlm_zero[:, 64:341, :] - (-5.9)).square() * w_m).sum() / (w_sum.clamp_min(1.0) * 277.0)

    # 1) Breathy band (1.5-8 kHz, bins 64..341): natural lift ~0.75..1.10 neper (~6.5..9.5 dB) over clean modal floor
    tgt_lo = (0.45 + 1.45 * asp_lo).view(bsz, 1, 1)
    lift_lo = nlm_lo[:, 64:341, :] - nlm_zero.detach()[:, 64:341, :]
    l_lo_rise = (F.relu(tgt_lo - lift_lo) * w_m).sum() / (w_sum.clamp_min(1.0) * 277.0)
    l_lo_cap = (F.relu(lift_lo - (tgt_lo + 0.75)) * w_m).sum() / (w_sum.clamp_min(1.0) * 277.0)

    # 2) Whispery band strictly above breathy by >= 0.35..0.85 neper (~3..7.5 dB)
    tgt_gap = (1.25 * (asp_hi - asp_lo)).clamp(0.35, 0.85).view(bsz, 1, 1)
    actual_gap = nlm_hi[:, 64:341, :] - nlm_lo[:, 64:341, :]
    l_mono = (F.relu(tgt_gap - actual_gap) * w_m).sum() / (w_sum.clamp_min(1.0) * 277.0)

    # 3) Natural warm HF roll-off guard (8-12 kHz <= 2-6 kHz + 0.25 neper) + anti-whistle smoothness
    mid_hi = nlm_hi[:, 85:256, :].mean(dim=1, keepdim=True)
    top_hi = nlm_hi[:, 341:512, :].mean(dim=1, keepdim=True)
    l_roll = (F.relu(top_hi - (mid_hi + 0.25)) * w_m).sum() / w_sum.clamp_min(1.0)
    l_sm = 0.5 * (_compute_noise_whistle_smooth_loss(nlm_lo) + _compute_noise_whistle_smooth_loss(nlm_hi))
    return 1.0 * l_zero_floor + 0.85 * l_lo_rise + 0.40 * l_lo_cap + 0.80 * l_mono + 0.45 * l_roll + 0.25 * l_sm


def _inject_aspiration_contract_into_t3cl(
    m_tc: torch.Tensor,
    v_tc: torch.Tensor,
    mask_tc: torch.Tensor,
    rng: np.random.Generator,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Align Lane C stop-closure hybrids with `IPA2Tract-Lite v4.1` aspiration boundary (#21).

    On 50% of closure hybrids that have room after closure end, injects 2-3 frames (40-60 ms) of clean
    aspirated stop release/aspiration with `PR <= 885 Pa`, `RA <= -0.04`, `ASP_G ∈ [0.12, 0.55]`
    (covering `pʰ/tʰ/kʰ` and `tɕʰ`), leaving the other 50% as unaspirated stops (`p/t/k`).
    """
    m_out = m_tc.clone()
    v_out = v_tc.clone()
    bsz, t_len, _ = m_out.shape
    for bi in range(bsz):
        if float(rng.random()) >= 0.50:
            continue
        cl_idx = torch.nonzero(mask_tc[bi], as_tuple=False).squeeze(-1)
        if cl_idx.numel() == 0:
            continue
        t_rel = int(cl_idx[-1].item()) + 1
        n_asp = int(rng.integers(2, 4))  # 2-3 frames (40-60 ms VOT)
        if t_rel + n_asp + 2 >= t_len:
            continue
        asp_phys = float(rng.uniform(0.12, 0.55))
        asp_norm = 2.0 * asp_phys - 1.0
        pr_pa = float(rng.uniform(720.0, 885.0))
        pr_norm = min(ASP_PR_MAX_NORM, 2.0 * (pr_pa / 1600.0) - 1.0)
        for k in range(n_asp):
            tk = t_rel + k
            is_last = (k == n_asp - 1)
            m_out[bi, tk, IDX["PR"]] = pr_norm
            m_out[bi, tk, IDX["VO"]] = -0.95
            m_out[bi, tk, IDX["RA"]] = float(rng.uniform(-0.18, -0.04)) if not is_last else float(rng.uniform(-0.08, 0.12))
            m_out[bi, tk, IDX["ASP_G"]] = asp_norm * (0.85 if is_last else 1.0) + (-0.15 if is_last else 0.0)
            m_out[bi, tk, IDX["CA"]] = float(rng.uniform(0.16, 0.40))  # 0.04..0.10 cm^2 open glottis
            m_out[bi, tk, IDX["DP"]] = -0.98
            v_out[bi, tk] = 0.0
    return m_out.clamp(-1.0, 1.0), v_out


def _write_v51_progress(
    ckpt_dir: Path,
    *,
    status: str,
    step: int,
    total_steps: int,
    lr: float,
    samples_per_sec: float,
    eta_minutes: float,
    best_ckpt: str,
    counters: dict[str, Any],
    metrics: dict[str, Any],
    voqs_audit: dict[str, Any] | None = None,
) -> None:
    payload: dict[str, Any] = {
        "updated_at": round(time.time(), 3),
        "step_id": "P2_3A_tract2vox",
        "model_key": "tract2vox_core23_v51",
        "script": "train_tract2vox_core23_v51.py",
        "status": status,
        "step": int(step),
        "total_steps": int(total_steps),
        "lr": float(lr),
        "samples_per_sec": round(float(samples_per_sec), 1),
        "eta_minutes": round(float(eta_minutes), 1),
        "pct": round(100.0 * step / max(1, total_steps), 1),
        "best_ckpt": str(best_ckpt or "best.pt"),
        "counters": counters,
        "metrics": metrics,
    }
    if voqs_audit is not None:
        payload["voqs_audit"] = voqs_audit
    _atomic_write_json_strict(ckpt_dir / "progress.json", payload)


@torch.inference_mode()
def evaluate_v51_singing_and_asp(
    gen_ema: ConformerHybridHNM24k,
    val_sing_a: list[dict[str, Any]],
    mel24_fn: MultiScaleMelLossBand,
    spk_model: BrowserLightSpeakerEncoder,
    wavlm: FrozenWavLM25,
    ac_fe: TorchAcoustic165Core2Frontend,
    t3_student: _BrowserStudentMasked,
    t2_probe: _T2LiveProbeCtx,
    device: torch.device,
    *,
    recompute_spk_online: bool = False,
    smoke: bool = False,
) -> dict[str, Any]:
    """Evaluate speaker-disjoint 24 kHz singing (with BOTH self-clip & cross-clip spk_cos!) + ASP_G invariance."""
    gen_ema.eval()
    inv_s = np.float32(1.0 / 32767.0)
    t_eval = 100

    by_spk: dict[str, list[int]] = defaultdict(list)
    for i, r in enumerate(val_sing_a):
        by_spk[str(r["spk"])].append(i)
    for spk_k in by_spk:
        by_spk[spk_k].sort(key=lambda idx: float(val_sing_a[idx].get("f0_p95", 0.0)), reverse=True)

    eval_limit = min(4 if smoke else 32, len(val_sing_a))
    eval_idxs: list[int] = []
    spk_keys = sorted(by_spk.keys())
    pos = 0
    while len(eval_idxs) < eval_limit and spk_keys:
        added = False
        for sk in spk_keys:
            if pos < len(by_spk[sk]):
                eval_idxs.append(by_spk[sk][pos])
                added = True
                if len(eval_idxs) >= eval_limit:
                    break
        if not added:
            break
        pos += 1

    def _slice_eval(rec: dict[str, Any]) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, str]:
        t_tot = len(rec["f0_f16"])
        hi_starts = rec.get("hi_starts") or []
        s0 = int(hi_starts[len(hi_starts) // 2]) if hi_starts else max(0, (t_tot - t_eval) // 2)
        s0 = max(0, min(max(0, t_tot - t_eval), s0))
        w = rec["wav_i16"][s0 * HOP_24K : (s0 + t_eval) * HOP_24K].astype(np.float32) * inv_s
        if len(w) < t_eval * HOP_24K:
            w = np.pad(w, (0, t_eval * HOP_24K - len(w)))
        f0 = rec["f0_f16"][s0 : s0 + t_eval].astype(np.float32)
        vf = rec["vf0"][s0 : s0 + t_eval].astype(np.float32)
        if len(f0) < t_eval:
            f0 = np.pad(f0, (0, t_eval - len(f0)), constant_values=220.0)
            vf = np.pad(vf, (0, t_eval - len(vf)), constant_values=0.0)
        return w, f0, vf, rec["spk_emb_f16"].astype(np.float32), str(rec["spk"])

    mels, spks_self, w24s = [], [], []
    all_pred_w, all_gt_w, all_f0, all_vf = [], [], [], []
    fake_embs_by_idx: list[tuple[str, torch.Tensor, torch.Tensor]] = []

    for s in range(0, len(eval_idxs), 8):
        sub = eval_idxs[s : s + 8]
        ws, f0s, vfs, ses, spk_names = zip(*[_slice_eval(val_sing_a[i]) for i in sub])
        y_real = torch.from_numpy(np.stack(ws)).to(device)
        f0 = torch.from_numpy(np.stack(f0s)).to(device)
        vf0 = torch.from_numpy(np.stack(vfs)).to(device)
        vt = torch.ones((len(sub), t_eval), dtype=torch.bool, device=device)

        y16_r = resample_24k_to_16k_torch(y_real)
        ac_r, _ = ac_fe(y16_r, vt)
        p4_r = compute_pitch_cues_torch(y16_r, f0, vf0 > 0.5)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16) if device.type == "cuda" else torch.amp.autocast("cpu", enabled=False):
            m33_s, _ = t3_student(ac_r, p4_r, vt)
            w25_r = wavlm.extract(y16_r)
            e_r = _extract_speaker_emb_torch(spk_model, y16_r)
        spk_norm = e_r.float() if recompute_spk_online else F.normalize(torch.from_numpy(np.stack(ses)).to(device), p=2, dim=-1)
        m33 = m33_s.float().clamp(-1.0, 1.0)
        torch.manual_seed(20261225)
        y_fake = gen_ema(m33, f0, vf0, spk_norm).float()

        mels.append(float(mel24_fn(y_fake, y_real)))
        y16_f = resample_24k_to_16k_torch(y_fake)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16) if device.type == "cuda" else torch.amp.autocast("cpu", enabled=False):
            e_f = _extract_speaker_emb_torch(spk_model, y16_f)
            w25_f = wavlm.extract(y16_f)
        spks_self.append(float((e_f.float() * spk_norm).sum(-1).mean()))
        w24s.append(float(F.cosine_similarity(w25_f[:, 24].float(), w25_r[:, 24].float(), dim=-1).mean()))

        for bi_e, sname in enumerate(spk_names):
            fake_embs_by_idx.append((sname, e_f[bi_e].float().detach().cpu(), e_r[bi_e].float().detach().cpu()))

        all_pred_w.append(y_fake)
        all_gt_w.append(y_real)
        all_f0.append(f0)
        all_vf.append(vf0)

    # Cross-clip singing speaker cosine (compares each synthesized clip against OTHER real clips of same singer!)
    real_by_spk: dict[str, list[tuple[int, torch.Tensor]]] = defaultdict(list)
    for idx_e, (sname, _, er_v) in enumerate(fake_embs_by_idx):
        real_by_spk[sname].append((idx_e, er_v))
    xclip_cos_vals: list[float] = []
    for idx_e, (sname, ef_v, _) in enumerate(fake_embs_by_idx):
        others = [er_v for j, er_v in real_by_spk[sname] if j != idx_e]
        if others:
            ref_mean = F.normalize(torch.stack(others, dim=0).mean(dim=0), p=2, dim=-1)
            xclip_cos_vals.append(float((ef_v * ref_mean).sum().item()))

    sing_stats = measure_singing_highf0_metrics_24k(
        torch.cat(all_pred_w, dim=0),
        torch.cat(all_gt_w, dim=0),
        torch.cat(all_f0, dim=0),
        torch.cat(all_vf, dim=0),
    )

    # Extended high-F0 HNR ladder up to 880 Hz (native PyTorch without runtime patches)
    m_a = torch.from_numpy(t2_probe.m_pose_a[None]).to(device)
    v_a = torch.ones((1, len(t2_probe.m_pose_a)), dtype=torch.float32, device=device)
    spk_f = torch.from_numpy(t2_probe.spk_female[None]).to(device)
    hnr_hi: dict[str, float] = {}
    for f_hz, key in (
        (330.0, "sing_hnr_330_db"),
        (440.0, "sing_hnr_440_db"),
        (550.0, "sing_hnr_550_db"),
        (645.0, "sing_hnr_645_db"),
        (780.0, "sing_hnr_780_db"),
        (880.0, "sing_hnr_880_db"),
    ):
        f_t = torch.full((1, len(t2_probe.m_pose_a)), f_hz, dtype=torch.float32, device=device)
        torch.manual_seed(42)
        w_f = gen_ema(m_a, f_t, v_a, spk_f)[0].float().cpu().numpy()
        hnr_v, _, _ = _measure_hnr_and_peak_f0_24k(w_f, f_hz)
        hnr_hi[key] = round(hnr_v, 2)

    # Single-factor ASP_G crosstalk probe at BOTH speech (240 Hz) and soprano (496 Hz) using FULL own excitation!
    m_asp0 = m_a.clone()
    m_asp0[..., IDX["ASP_G"]] = -1.0
    m_asp0[..., IDX["ASP_TILT"]] = 0.0
    m_asp_hi = m_asp0.clone()
    m_asp_hi[..., IDX["ASP_G"]] = 0.30  # ASP_G = 0.65

    def _probe_asp_at_f0(f_val: float) -> tuple[float, float]:
        f_p = torch.full((1, len(t2_probe.m_pose_a)), f_val, dtype=torch.float32, device=device)
        torch.manual_seed(42)
        _, a0 = _forward_v5_with_exc(gen_ema, m_asp0, f_p, v_a, spk_f)
        torch.manual_seed(42)
        _, a1 = _forward_v5_with_exc(gen_ema, m_asp_hi, f_p, v_a, spk_f)
        lift_db = float((a1["noise_log_mag"][:, 64:341, :] - a0["noise_log_mag"][:, 64:341, :]).mean().item() * 8.6859)
        drift_db = float((a1["har_log_mag"][:, 1:150, :] - a0["har_log_mag"][:, 1:150, :]).abs().mean().item() * 8.6859)
        return round(lift_db, 2), round(drift_db, 4)

    asp_lift_240, asp_drift_240 = _probe_asp_at_f0(240.0)
    asp_lift_496, asp_drift_496 = _probe_asp_at_f0(496.0)

    out: dict[str, Any] = {
        "sing_mel_24k": round(float(np.mean(mels)), 5),
        "sing_spk_cos": round(float(np.mean(spks_self)), 4),
        "sing_spk_cos_xclip": round(float(np.mean(xclip_cos_vals)), 4) if xclip_cos_vals else round(float(np.mean(spks_self)), 4),
        "sing_wavlm_l24": round(float(np.mean(w24s)), 4),
        "asp_single_noi_lift_db": asp_lift_240,
        "asp_single_har_drift_db": asp_drift_240,
        "asp_soprano_noi_lift_db": asp_lift_496,
        "asp_soprano_har_drift_db": asp_drift_496,
        **hnr_hi,
    }
    for k, v in sing_stats.items():
        if math.isfinite(v):
            out[f"sing_{k}"] = v
    return out


def _run_cpu_dry_run(args: argparse.Namespace) -> None:
    """Zero-GPU CPU architectural & training-step self-test (verifies warmstart, losses, VJP grads, ASP_G=0.00 dB)."""
    print("[V5.1 DRY-RUN] Running zero-GPU CPU verification (no GPU allocation)...", flush=True)
    device = torch.device("cpu")
    gen = ConformerHybridHNM24k(
        decouple_asp_noise=bool(args.decouple_asp_noise),
        asp_tilt_in_harm=not bool(args.decouple_asp_noise),
        upsample_mode=args.upsample_mode,
        f0_norm_max_hz=args.f0_norm_max_hz,
        valley_guard_scale=args.valley_guard_scale,
        runtime_lh_vtln_scale=args.runtime_lh_vtln_scale,
    ).to(device)
    if Path(args.warmstart).is_file():
        ws = load_warmstart_v51_from_v5(gen, args.warmstart, use_ema=True)
        print(f"[V5.1 DRY-RUN] Warm-start OK: {ws}", flush=True)
    else:
        print(f"[V5.1 DRY-RUN] Warm-start file not found ({args.warmstart}), using random init.", flush=True)

    # Synthetic batch (B=2, T=24 -> 0.48 s @ 24 kHz)
    rng = np.random.default_rng(args.seed)
    B, T = 2, 24
    m = torch.zeros((B, T, 33), dtype=torch.float32)
    m[:, :, IDX["PR"]] = 0.1
    m[:, :, IDX["RA"]] = 0.85
    m[:, :, IDX["ASP_G"]] = -1.0
    m[:, :, IDX["CA"]] = -0.92
    f0 = torch.tensor([[220.0] * T, [496.0] * T], dtype=torch.float32)
    v = torch.ones((B, T), dtype=torch.float32)
    v[:, 8:13] = 0.0
    m[:, 8:13, IDX["RA"]] = -0.8
    spk = F.normalize(torch.randn(B, 512), p=2, dim=-1)
    y_gt = 0.2 * torch.sin(2.0 * math.pi * 220.0 * torch.arange(T * HOP_24K, dtype=torch.float32) / SR_24K).unsqueeze(0).expand(B, -1)

    gen.train()
    y_pred, aux = _forward_v51_with_exc(gen, m, f0, v, spk, use_bf16=False)
    l_val, l_tilt = _gt_matched_valley_and_tilt_loss_24k(y_pred, y_gt, f0, v)
    l_coh = lf_cycle_coherence_loss_24k(y_pred, y_gt, f0, v)
    l_sm = _compute_noise_whistle_smooth_loss(aux["noise_log_mag"])
    l_asp = _compute_v51_asp_noise_calibration_loss(gen, m, f0, v, spk, aux["exc_log_mag"], aux["noise_log_mag"], rng)
    cl_raw = torch.zeros((B, 1, 2 * T + 1), dtype=torch.float32)
    cl_raw[:, :, 16:26] = 1.0
    cl_center = _erode_closure_right_100hz(cl_raw, margin_frames=args.closure_right_guard)
    assert int(cl_center[0, 0, 24].item()) == 0 and int(cl_center[0, 0, 25].item()) == 0 and int(cl_center[0, 0, 23].item()) == 1

    m_tc_in = m.clone()
    v_tc_in = v.clone()
    mask_tc = torch.zeros((B, T), dtype=torch.bool)
    mask_tc[:, 8:12] = True
    m_tc_out, _ = _inject_aspiration_contract_into_t3cl(m_tc_in, v_tc_in, mask_tc, np.random.default_rng(1))
    assert float(m_tc_out[:, :, IDX["PR"]].max()) <= ASP_PR_MAX_NORM + 1e-5

    tot = l_val + l_tilt + l_coh + l_sm + l_asp
    assert torch.isfinite(tot), f"Non-finite dry-run loss: {tot}"
    tot.backward()
    grad_ok = sum(1 for p in gen.parameters() if p.grad is not None and torch.isfinite(p.grad).all() and float(p.grad.abs().sum()) > 0)
    assert grad_ok > 20, f"Too few parameters received gradient: {grad_ok}"

    # Verify structural ASP_G invariance = 0.000000 on full forward (own excitation!)
    gen.eval()
    with torch.inference_mode():
        m_hi = m.clone()
        m_hi[:, :, IDX["ASP_G"]] = 0.30
        m_hi[:, :, IDX["ASP_TILT"]] = -0.30
        torch.manual_seed(123)
        _, a0 = _forward_v5_with_exc(gen, m, f0, v, spk)
        torch.manual_seed(123)
        _, a1 = _forward_v5_with_exc(gen, m_hi, f0, v, spk)
        har_bleed = float((a0["har_log_mag"] - a1["har_log_mag"]).abs().max())
        exc_bleed = float((a0["exc_log_mag"] - a1["exc_log_mag"]).abs().max())
        noi_diff = float((a0["noise_log_mag"] - a1["noise_log_mag"]).abs().mean())
    if args.decouple_asp_noise:
        assert har_bleed == 0.0 and exc_bleed == 0.0, f"V5.1 harmonic bleed detected: har={har_bleed}, exc={exc_bleed}"

    c1_va_exists = TRUE_CORE1_VA_ONNX.is_file()
    print(
        f"[V5.1 DRY-RUN PASS] params={sum(p.numel() for p in gen.parameters()) / 1e6:.2f}M "
        f"loss={float(tot):.4f} (val={float(l_val):.4f} tilt={float(l_tilt):.4f} coh={float(l_coh):.4f} "
        f"sm={float(l_sm):.4f} asp={float(l_asp):.4f}) grad_tensors={grad_ok} "
        f"har_bleed={har_bleed:.8f} exc_bleed={exc_bleed:.8f} noi_diff={noi_diff:.4f} "
        f"true_core1_va_found={c1_va_exists}",
        flush=True,
    )


def main() -> None:
    _assert_clean_isolation()
    ap = argparse.ArgumentParser(description=__doc__)
    # Architecture (V5.1 Route A+ defaults)
    ap.add_argument("--decouple-asp-noise", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--upsample-mode", type=str, default="linear_conv", choices=("convtranspose", "linear_conv"))
    ap.add_argument("--f0-norm-max-hz", type=float, default=1000.0)
    ap.add_argument("--valley-guard-scale", type=float, default=0.45)
    ap.add_argument("--runtime-lh-vtln-scale", type=float, default=1.0)
    ap.add_argument("--closure-right-guard", type=int, default=2, help="100 Hz frames eroded from closure right edge (2 = 20 ms)")
    # Schedule & batching (48h quality-first + RTX 5090 24GB lossless throughput defaults)
    ap.add_argument("--steps", type=int, default=8000)
    ap.add_argument("--batch-size", type=int, default=14, help="Lane A 24k batch size")
    ap.add_argument("--batch-b", type=int, default=8, help="Lane B 16k batch size")
    ap.add_argument("--batch-c", type=int, default=10, help="Lane C physical M33 batch size")
    ap.add_argument("--gan-subbatch", type=int, default=10)
    ap.add_argument("--bf16-backbone", action=argparse.BooleanOptionalAction, default=True, help="Lossless bf16 autocast ONLY on Conformer heads & discriminators (FP64 phase + FP32 DSP/losses)")
    ap.add_argument("--gan-start", type=int, default=200)
    ap.add_argument("--lane-c-every", type=int, default=1)
    ap.add_argument("--cyc-every", type=int, default=2)
    ap.add_argument("--w-every", type=int, default=2)
    ap.add_argument("--vc-every", type=int, default=3)
    ap.add_argument("--vc-pairs", type=int, default=2)
    ap.add_argument("--eval-every", type=int, default=500)
    ap.add_argument("--phys-pool-clips", type=int, default=4800)
    ap.add_argument("--extra-phys-manifests", type=str, default="", help="Optional comma-separated extra shard manifests (e.g. D2_v23 / wide_f0) mixed into Lane C")
    ap.add_argument("--phon-a-prob", type=float, default=0.15)
    ap.add_argument("--phon-b-prob", type=float, default=0.14)
    ap.add_argument("--sing-a-prob", type=float, default=0.25)
    ap.add_argument("--sing-b-prob", type=float, default=0.20)
    ap.add_argument("--sing-hi-frac", type=float, default=0.65)
    ap.add_argument("--sing-f0-p95-max", type=float, default=900.0)
    ap.add_argument("--voqs-morph-prob", type=float, default=0.25)
    ap.add_argument("--t3-prob", type=float, default=0.80)
    ap.add_argument("--c1-teacher-prob", type=float, default=0.20)
    ap.add_argument("--clean-noise-weight", type=float, default=1.15)
    ap.add_argument("--cycle-weight", type=float, default=1.6)
    # V5.1 loss weights (tuned to eliminate Exp1 over-cleaning & protect hi4_12k <= 1.8 dB & modal HNR >= 25 dB)
    ap.add_argument("--valley-weight", type=float, default=0.65)
    ap.add_argument("--tilt-weight", type=float, default=0.75)
    ap.add_argument("--lf-coh-weight", type=float, default=1.6)
    ap.add_argument("--asp-cal-weight", type=float, default=0.55)
    ap.add_argument("--asp-cal-every", type=int, default=2)
    ap.add_argument("--nlm-smooth-weight", type=float, default=0.25)
    ap.add_argument("--hi4-12k-weight", type=float, default=1.80)
    ap.add_argument("--ref-anchor-scale", type=float, default=0.65, help="Lane C same-speaker gen_ref anchor scale when spk_is_upgraded")
    ap.add_argument("--resume-fresh-lr", action="store_true", help="When resuming, run cosine LR over [start_step, steps] with 100-step warmup and responsive EMA 0.996")
    ap.add_argument("--m33-jitter-min", type=float, default=0.01)
    ap.add_argument("--m33-jitter-max", type=float, default=0.02)
    ap.add_argument("--m33-jitter-prob", type=float, default=0.65)
    # Optimizer
    ap.add_argument("--lr", type=float, default=2.0e-5)
    ap.add_argument("--lr-min", type=float, default=2.0e-6)
    ap.add_argument("--noise-lr-mult", type=float, default=1.2)
    ap.add_argument("--lr-warmup-steps", type=int, default=300)
    # Upstream checkpoints & staging paths
    ap.add_argument("--warmstart", type=Path, default=DEFAULT_C22_CKPT)
    ap.add_argument("--ref-ckpt", type=Path, default=DEFAULT_C22_CKPT)
    ap.add_argument("--t3-ckpt", type=Path, default=DEFAULT_T3_CKPT)
    ap.add_argument("--c1-teacher-ckpt", type=Path, default=DEFAULT_C1_TEACHER_CKPT, help="Teacher ckpt (Core 1 or upgraded stage4_v23)")
    ap.add_argument("--c1-student-ckpt", type=Path, default=DEFAULT_C1_STUDENT_CKPT)
    ap.add_argument("--spk-ckpt", type=Path, default=DEFAULT_SPK_CKPT)
    ap.add_argument("--recompute-spk-online", action="store_true", help="Extract speaker embeddings live from --spk-ckpt (auto on if spk-ckpt != default)")
    ap.add_argument("--va-eval-onnx", type=Path, default=C22_VA_ONNX, help="Primary aligner ONNX for VCV gate (C22 or staging C23)")
    ap.add_argument("--voc-cache", type=Path, default=DEFAULT_VOC_CACHE)
    ap.add_argument("--phonation-pack", type=Path, default=DEFAULT_PHON_PACK)
    ap.add_argument("--ckpt-dir", type=Path, default=DEFAULT_CKPT_DIR)
    ap.add_argument("--metrics-path", type=Path, default=DEFAULT_METRICS_PATH)
    ap.add_argument("--staging-dir", type=Path, default=DEFAULT_STAGING_DIR)
    ap.add_argument("--gate-report-path", type=Path, default=DEFAULT_GATE_REPORT)
    ap.add_argument("--resume", type=Path, default=None)
    ap.add_argument("--seed", type=int, default=20261226)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--dry-run", action="store_true", help="Zero-GPU CPU architecture/loss/grad/invariance self-test")
    args = ap.parse_args()

    if args.dry_run:
        _run_cpu_dry_run(args)
        return

    spk_is_upgraded = Path(args.spk_ckpt).resolve() != DEFAULT_SPK_CKPT.resolve()
    # Auto-detect if Phase 2.2 voc_cache & phon_pack were ALREADY refreshed with args.spk_ckpt!
    cache_spk_matches = False
    if Path(args.voc_cache).is_file() and spk_is_upgraded:
        vc_name_l = Path(args.voc_cache).name.lower()
        pp_name_l = Path(args.phonation_pack).name.lower()
        if ("v23" in vc_name_l) and ("v23" in pp_name_l):
            cache_spk_matches = True
    recompute_spk_online = bool(args.recompute_spk_online) or (spk_is_upgraded and not cache_spk_matches)

    if args.smoke:
        args.steps = 12
        args.gan_start = 4
        args.eval_every = 12
        args.batch_size = 4
        args.batch_b = 2
        args.batch_c = 4
        args.gan_subbatch = 4
        args.vc_pairs = 2
        args.lr_warmup_steps = 4
        if Path(args.ckpt_dir) == DEFAULT_CKPT_DIR:
            args.ckpt_dir = OUTPUTS_DIR / "smoke_core23_v51"
        if Path(args.metrics_path) == DEFAULT_METRICS_PATH:
            args.metrics_path = OUTPUTS_DIR / "smoke_core23_v51" / "metrics.jsonl"
        if Path(args.t3_ckpt) == DEFAULT_T3_CKPT and (not DEFAULT_T3_CKPT.is_file()) and SMOKE_T3_CKPT.is_file():
            args.t3_ckpt = SMOKE_T3_CKPT

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.set_float32_matmul_precision("high")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark = True
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_bf16_bb = bool(args.bf16_backbone and device.type == "cuda")

    for req_name, req_p in (
        ("Warmstart", args.warmstart),
        ("Core 2.2 Ref", args.ref_ckpt),
        ("Vox2Tract T3", args.t3_ckpt),
        ("Core 1.0 Teacher", args.c1_teacher_ckpt),
        ("Core 1.0 Student XL", args.c1_student_ckpt),
        ("Vox2Spk", args.spk_ckpt),
    ):
        if not Path(req_p).is_file():
            raise FileNotFoundError(f"Missing {req_name} checkpoint: {req_p}")

    ckpt_dir = Path(args.ckpt_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = Path(args.metrics_path)
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    if (not args.resume) and metrics_path.is_file():
        metrics_path.unlink()

    lane_a, lane_b, val_a, val_sing_a, phys_pool, d2_stop_spans, pool_audit = _build_t4_v23_pools(
        voc_cache_path=Path(args.voc_cache),
        phon_pack_path=Path(args.phonation_pack),
        phys_pool_clips=args.phys_pool_clips,
        sing_f0_p95_max=args.sing_f0_p95_max,
        smoke=args.smoke,
        seed=args.seed,
    )
    # Optional Phase 2.2 extra physical manifests (e.g. D2_v23 synthetic LH / palatal / retroflex / pharyngeal)
    extra_phys_loaded = 0
    if str(args.extra_phys_manifests or "").strip():
        for raw_mp in str(args.extra_phys_manifests).split(","):
            mp = Path(raw_mp.strip())
            if not mp.is_file():
                continue
            man = json.loads(mp.read_text(encoding="utf-8"))
            shard_entries = man.get("train_shards") or man.get("shards") or []
            for entry in shard_entries:
                if isinstance(entry, dict):
                    if str(entry.get("split", "train")).lower() != "train":
                        continue
                    sh_rel = entry.get("path") or entry.get("file") or ""
                else:
                    sh_rel = str(entry)
                if not sh_rel:
                    continue
                sh_p = Path(sh_rel) if Path(sh_rel).is_absolute() else (mp.parent / sh_rel)
                if not sh_p.is_file():
                    continue
                d2_clips, _, _ = _read_d2_strict_clean(sh_p, None)
                for c in d2_clips:
                    if "m33_f16" in c and len(c["m33_f16"]) >= 100:
                        if "unv_cl" not in c:
                            c["unv_cl"] = np.zeros(len(c["vf0"]), dtype=bool)
                        phys_pool.append(c)
                        extra_phys_loaded += 1
                if args.smoke and extra_phys_loaded >= 24:
                    break
    pool_audit["extra_phys_loaded"] = int(extra_phys_loaded)
    val_a_by_spk: dict[str, list[int]] = defaultdict(list)
    for vi, vrec in enumerate(val_a):
        val_a_by_spk[vrec["spk"]].append(vi)
    val_a_by_spk = dict(val_a_by_spk)

    gen = ConformerHybridHNM24k(
        decouple_asp_noise=bool(args.decouple_asp_noise),
        asp_tilt_in_harm=not bool(args.decouple_asp_noise),
        upsample_mode=args.upsample_mode,
        f0_norm_max_hz=args.f0_norm_max_hz,
        valley_guard_scale=args.valley_guard_scale,
        runtime_lh_vtln_scale=args.runtime_lh_vtln_scale,
    ).to(device)
    mpd_24k = MultiPeriodDiscriminator24k(periods=(2, 3, 5, 7, 11)).to(device)
    mrd_24k = MultiResSTFTDiscriminator(resolutions=((2048, 512, 2048), (1024, 256, 1024), (512, 128, 512))).to(device)
    mrd_16k = MultiResSTFTDiscriminator(resolutions=((1024, 256, 1024), (512, 128, 512), (256, 64, 256))).to(device)

    mel_24k_fn = MultiScaleMelLossBand(
        sr=SR_24K, f_max=11500.0, specs=((2048, 480, 2048, 128), (1024, 240, 1024, 96), (512, 120, 512, 64))
    ).to(device)
    mel_16k_fn = MultiScaleMelLossBand(
        sr=SR_16K, f_max=7400.0, specs=((1024, 256, 1024, 80), (512, 128, 512, 64), (256, 64, 256, 48))
    ).to(device)
    lin_env_24k_fn = MultiResLinearSTFTAndEnvLoss().to(device)
    lin_env_16k_fn = MultiResLinearSTFTAndEnvLoss(resolutions=((1024, 240, 1024), (512, 128, 512), (256, 64, 256))).to(device)
    win_240 = torch.hann_window(240, device=device)
    win_240_norm = win_240 * (512.0 / win_240.sum().clamp_min(1e-6))
    win_160 = torch.hann_window(160, device=device)
    win_160_norm = win_160 * (512.0 / win_160.sum().clamp_min(1e-6))
    win_1024 = torch.hann_window(1024, device=device)
    win_2048 = torch.hann_window(2048, device=device)
    sw_f0 = _load_swift_f0_cls()(fmin=46.875, fmax=1200.0)

    spk_model = BrowserLightSpeakerEncoder(n_mels=80, channels=512, mfa_dim=640, emb_dim=512).to(device).eval()
    spk_model.load_state_dict(_extract_sd(torch.load(str(args.spk_ckpt), map_location=device, weights_only=False)), strict=True)
    spk_model.requires_grad_(False)

    # Frozen legacy v3.1 speaker encoder strictly for calling frozen Core 2.2 `gen_ref` when training in v3.4 space!
    spk_model_v31: BrowserLightSpeakerEncoder | None = None
    if spk_is_upgraded and DEFAULT_SPK_CKPT.is_file():
        spk_model_v31 = BrowserLightSpeakerEncoder(n_mels=80, channels=512, mfa_dim=640, emb_dim=512).to(device).eval()
        spk_model_v31.load_state_dict(_extract_sd(torch.load(str(DEFAULT_SPK_CKPT), map_location=device, weights_only=False)), strict=True)
        spk_model_v31.requires_grad_(False)

    wavlm = FrozenWavLM25()
    ac_fe = TorchAcoustic165Core2Frontend(device)

    t3_student = _BrowserStudentMasked().to(device).eval()
    t3_student.load_state_dict(_extract_sd(torch.load(str(args.t3_ckpt), map_location=device, weights_only=False)), strict=True)
    t3_student.requires_grad_(False)

    c1_teacher = Vox2TractM33Teacher().to(device).eval()
    c1_teacher.load_state_dict(_extract_sd(torch.load(str(args.c1_teacher_ckpt), map_location=device, weights_only=False)), strict=True)
    c1_teacher.requires_grad_(False)

    c1_student = BrowserLightM33Student(hidden=224, blocks=8, heads=4, conv_k=31).to(device).eval()
    c1_student.load_state_dict(_extract_sd(torch.load(str(args.c1_student_ckpt), map_location=device, weights_only=False)), strict=True)
    c1_student.requires_grad_(False)

    # Fix CORE1_VA_ONNX eval hygiene: keep C22 VA22 on t2_probe.s_va_c22 for apples-to-apples Core 2.2 gate_pass,
    # load true Core 1 VA on t2_probe.s_va_c1, and track Core 2.3 VA23 separately (`t2_*_c23_*`)!
    t2_probe = _T2LiveProbeCtx(smoke=args.smoke)
    va_opts = ort.SessionOptions()
    va_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    va_opts.intra_op_num_threads = 4
    if TRUE_CORE1_VA_ONNX.is_file():
        t2_probe.s_va_c1 = ort.InferenceSession(str(TRUE_CORE1_VA_ONNX), sess_options=va_opts, providers=["CPUExecutionProvider"])
    va_v22_sess = t2_probe.s_va_c22
    va_v23_sess = (
        ort.InferenceSession(str(args.va_eval_onnx), sess_options=va_opts, providers=["CPUExecutionProvider"])
        if (Path(args.va_eval_onnx).is_file() and Path(args.va_eval_onnx).resolve() != C22_VA_ONNX.resolve())
        else None
    )

    spk_refresh_info: dict[str, Any] = {}
    if spk_is_upgraded:
        staged_male = OUTPUTS_DIR / "staging_core23" / "speakers" / "default-male.spk.json"
        staged_female = OUTPUTS_DIR / "staging_core23" / "speakers" / "default-female.spk.json"
        if recompute_spk_online:
            spk_refresh_info = _refresh_val_and_probe_speakers(spk_model, val_a, val_sing_a, t2_probe, device)
        else:
            spk_refresh_info = {"cache_spk_matches": True}
        if staged_male.is_file() and staged_female.is_file():
            t2_probe.spk_male = load_speaker_profile_embedding(staged_male)
            t2_probe.spk_female = load_speaker_profile_embedding(staged_female)
            spk_refresh_info["probe_speakers_source"] = "staging_core23/speakers (v3.4)"
        elif not recompute_spk_online:
            m_list, f_list = [], []
            for r in val_a:
                vf = np.asarray(r["vf0"]) > 0.5
                f0 = np.asarray(r["f0_f16"], dtype=np.float32)
                if int(vf.sum()) >= 15:
                    med_f0 = float(np.median(f0[vf]))
                    e = np.asarray(r["spk_emb_f16"], dtype=np.float32)
                    if 85.0 <= med_f0 <= 155.0:
                        m_list.append(e)
                    elif 195.0 <= med_f0 <= 300.0:
                        f_list.append(e)
            if m_list:
                mv = np.mean(np.stack(m_list, axis=0), axis=0).astype(np.float32)
                t2_probe.spk_male = mv / float(np.linalg.norm(mv) + 1e-8)
            if f_list:
                fv = np.mean(np.stack(f_list, axis=0), axis=0).astype(np.float32)
                t2_probe.spk_female = fv / float(np.linalg.norm(fv) + 1e-8)
            spk_refresh_info.update({"probe_male_clips": len(m_list), "probe_female_clips": len(f_list)})
        print(f"[T4_v23_V51] Aligned val/probe speakers with active spk_model: {spk_refresh_info}", flush=True)

    # Frozen Core 2.2 r3 reference generator (V5.0) for anti-forgetting speech/closure anchor
    rck = torch.load(str(args.ref_ckpt), map_location=device, weights_only=False)
    ref_sd = rck.get("gen_ema", rck["gen"])
    gen_ref = ConformerHybridHNM24k.from_arch_config(rck.get("arch_config")).to(device).eval()
    gen_ref.load_state_dict(ref_sd, strict=True)
    gen_ref.requires_grad_(False)
    del rck, ref_sd

    start_step = 0
    best_gate_score = float("inf")
    best_any_score = float("inf")
    best_gate_found = False
    best_metrics: dict[str, Any] = {}
    step0_baseline: dict[str, Any] = {}
    val0_max_cb: float | None = None
    unv_cl_hits_total = 0
    t3cl_hits_total = 0
    lane_a_cl_hits_total = 0
    lane_b_cl_hits_total = 0
    warmstart_info: dict[str, Any] = {}
    ck_res: dict[str, Any] | None = None

    if args.resume and Path(args.resume).is_file():
        ck_res = torch.load(str(args.resume), map_location=device, weights_only=False)
        gen.load_state_dict(ck_res["gen"], strict=True)
        gen_ema = copy.deepcopy(gen).eval()
        if "gen_ema" in ck_res:
            gen_ema.load_state_dict(ck_res["gen_ema"], strict=True)
        for nm, mod in (("mpd_24k", mpd_24k), ("mrd_24k", mrd_24k), ("mrd_16k", mrd_16k)):
            if nm in ck_res:
                mod.load_state_dict(ck_res[nm], strict=True)
        start_step = int(ck_res.get("step", 0))
        best_gate_found = bool(ck_res.get("best_gate_found", False))
        best_gate_score = float(ck_res.get("best_gate_score", float("inf")))
        best_any_score = float(ck_res.get("best_any_score", float("inf")))
        best_metrics = dict(ck_res.get("best_metrics", {}))
        step0_baseline = dict(ck_res.get("step0_baseline", {}))
        val0_max_cb = ck_res.get("val0_max_cb")
        unv_cl_hits_total = int(ck_res.get("unv_cl_hits_total", 0))
        t3cl_hits_total = int(ck_res.get("t3cl_hits_total", 0))
        lane_a_cl_hits_total = int(ck_res.get("lane_a_cl_hits_total", 0))
        lane_b_cl_hits_total = int(ck_res.get("lane_b_cl_hits_total", 0))
        print(f"[T4_v23_V51] Resumed @ step {start_step} (gate_found={best_gate_found})", flush=True)
    else:
        warmstart_info = load_warmstart_v51_from_v5(gen, args.warmstart, use_ema=True)
        gen_ema = copy.deepcopy(gen).eval()
        wck = torch.load(str(args.warmstart), map_location=device, weights_only=False)
        for nm, mod in (("mpd_24k", mpd_24k), ("mrd_24k", mrd_24k), ("mrd_16k", mrd_16k)):
            if nm in wck:
                mod.load_state_dict(wck[nm], strict=False)
        del wck
        print(f"[T4_v23_V51] Warm-started V5.1: {json.dumps(warmstart_info, ensure_ascii=False)}", flush=True)

    for p in gen_ema.parameters():
        p.requires_grad_(False)

    # Separate higher-LR param group for dedicated V5.1 noise branch & freshly projected upsamplers
    noi_prefixes = ("noise_mag_head.", "noi_glottis_film.", "noi_asp_proj.", "noi_refine.", "up_2x_noi.", "up_norm_noi.")
    noise_params, base_params = [], []
    for pname, p in gen.named_parameters():
        if not p.requires_grad:
            continue
        if pname.startswith(noi_prefixes):
            noise_params.append(p)
        else:
            base_params.append(p)
    g_groups = [{"params": base_params, "lr": args.lr, "lr_mult": 1.0}]
    if noise_params:
        g_groups.append({"params": noise_params, "lr": args.lr * float(args.noise_lr_mult), "lr_mult": float(args.noise_lr_mult)})

    disc_params = list(mpd_24k.parameters()) + list(mrd_24k.parameters()) + list(mrd_16k.parameters())
    opt_g = torch.optim.AdamW(g_groups, betas=(0.8, 0.99), weight_decay=1e-4, fused=(device.type == "cuda"))
    opt_d = torch.optim.AdamW(disc_params, lr=args.lr, betas=(0.8, 0.99), weight_decay=1e-4, fused=(device.type == "cuda"))
    if ck_res is not None:
        if "opt_g" in ck_res:
            opt_g.load_state_dict(ck_res["opt_g"])
        if "opt_d" in ck_res:
            opt_d.load_state_dict(ck_res["opt_d"])

    total_steps = max(int(args.steps), start_step)
    bs_a, bs_b, bs_c = int(args.batch_size), int(args.batch_b), int(args.batch_c)
    gan_a = min(bs_a, int(args.gan_subbatch))
    gan_b = min(bs_b, max(2, int(args.gan_subbatch) // 2))

    cyc_w = torch.ones((1, 1, 33), device=device)
    cyc_w[:, :, :20] = 1.6
    for k_art in ("TCX", "TCY", "TTX", "TTY", "TBX", "TBY", "LP", "LD"):
        cyc_w[:, :, IDX[k_art]] = 2.0
    cyc_w[:, :, IDX["LH"]] = 2.4  # Teach native LH response from D2_v23 via Vox2Tract v23 (lh_r=0.98)!
    cyc_w[:, :, 20:] = 0.6
    cyc_w[:, :, IDX["PR"]] = 1.2
    cyc_w[:, :, IDX["VO"]] = 1.4
    cyc_w[:, :, IDX["RA"]] = 1.2
    cyc_w[:, :, IDX["ASP_G"]] = 1.2
    cyc_w[:, :, IDX["DP"]] = 0.3
    cyc_w[:, :, IDX["SHIM"]] = 0.3

    best_ckpt_name = "best.pt"
    last_lr = float(args.lr)

    def _run_full_eval(v0_cb: float | None) -> tuple[dict[str, Any], dict[str, Any]]:
        t2_probe.s_va_c22 = va_v22_sess
        val_sp = evaluate_v5_core22_val(
            gen_ema, val_a, val_a_by_spk, mel_24k_fn, spk_model, wavlm, ac_fe, t3_student, c1_teacher, t2_probe,
            device, smoke=args.smoke, val0_max_cb=v0_cb,
        )
        c23_va_extra: dict[str, Any] = {}
        if va_v23_sess is not None:
            t2_probe.s_va_c22 = va_v23_sess
            t2_c23 = t2_probe.eval_probes(gen_ema, ac_fe, device)
            t2_probe.s_va_c22 = va_v22_sess
            c23_va_extra = {
                "t2_g_c23_p_mean": t2_c23["t2_g_c22_p_mean"],
                "t2_unv_c23_p_mean": t2_c23["t2_unv_c22_p_mean"],
                "t2_ata_c23_p": t2_c23["t2_ata_c22_p"],
                "t2_apha_c23_p": t2_c23["t2_apha_c22_p"],
                "t2_akha_c23_p": t2_c23["t2_akha_c22_p"],
            }
        val_sg = evaluate_v51_singing_and_asp(
            gen_ema, val_sing_a, mel_24k_fn, spk_model, wavlm, ac_fe, t3_student, t2_probe, device,
            recompute_spk_online=recompute_spk_online, smoke=args.smoke,
        )
        merged = {**val_sp, **c23_va_extra, **val_sg}
        merged["val_score_c22"] = val_sp["val_score"]
        merged["val_score_v23"] = _compute_core23_selection_score(val_sp, val_sg)
        voqs_a = audit_7_phonations_demo(gen_ema, t3_student, ac_fe, spk_model, device, sw_f0=sw_f0)
        return merged, voqs_a

    if start_step == 0:
        val0, voqs0 = _run_full_eval(None)
        val0_max_cb = float(val0["val_stu_max_cb_db"])
        step0_baseline = dict(val0)
        best_any_score = float(val0["val_score_v23"])
        if val0.get("gate_pass"):
            best_gate_found = True
            best_gate_score = best_any_score
        best_metrics = dict(val0)
        ck0 = {
            "step": 0,
            "arch_config": gen.get_arch_config(),
            "nsf_params": gen.glottis_nsf.get_nsf_params(),
            "best_gate_found": best_gate_found,
            "best_gate_score": best_gate_score,
            "best_any_score": best_any_score,
            "best_metrics": best_metrics,
            "step0_baseline": step0_baseline,
            "val0_max_cb": val0_max_cb,
            "gen": gen.state_dict(),
            "gen_ema": gen_ema.state_dict(),
            "mpd_24k": mpd_24k.state_dict(),
            "mrd_24k": mrd_24k.state_dict(),
            "mrd_16k": mrd_16k.state_dict(),
            **val0,
            "voqs_audit": voqs0,
        }
        _atomic_torch_save(ckpt_dir / "latest.pt", ck0)
        _atomic_torch_save(ckpt_dir / "best.pt", ck0)
        _append_jsonl_strict(metrics_path, {"step": 0, "lr": args.lr, **val0, "voqs_audit": voqs0, "time": time.time()})
        _write_v51_progress(
            ckpt_dir, status="running", step=0, total_steps=total_steps, lr=args.lr,
            samples_per_sec=0.0, eta_minutes=0.0, best_ckpt=best_ckpt_name,
            counters={"unv_cl_hits": 0, "t3cl_hits": 0, "lane_a_cl_hits": 0, "lane_b_cl_hits": 0},
            metrics=val0, voqs_audit=voqs0,
        )
        print(f"[T4_v23_V51 Step 0 Baseline] {json.dumps(val0, ensure_ascii=False)}", flush=True)

    prefetcher = Core23T4Prefetcher(
        lane_a, lane_b, phys_pool,
        bs_a=bs_a, bs_b=bs_b, bs_c=bs_c,
        phon_a_prob=args.phon_a_prob, phon_b_prob=args.phon_b_prob,
        sing_a_prob=args.sing_a_prob, sing_b_prob=args.sing_b_prob,
        sing_hi_frac=args.sing_hi_frac,
        lane_c_every=args.lane_c_every, gan_start=args.gan_start,
        start_step=start_step, total_steps=total_steps, seed=args.seed + start_step + 19,
    )

    t_start = time.perf_counter()
    acc = {
        k: torch.zeros((), device=device)
        for k in (
            "mel24", "mel16", "lin24", "v32", "hi_a", "unv_cl", "rms_a",
            "valley", "tilt", "lf_coh", "asp_cal", "nlm_sm",
            "w24", "w6", "vc_spk", "vc_l24", "sil", "env24", "cyc", "gang", "d",
        )
    }
    cnt_mel = cnt_w = cnt_vc = cnt_gan = cnt_cyc = cnt_asp = 0
    last_val: dict[str, Any] = dict(best_metrics)
    last_voqs: dict[str, Any] = dict(ck_res.get("voqs_audit", {})) if ck_res is not None else {}
    morph_rng = np.random.default_rng(args.seed + 919 + start_step)
    oom_streak = 0

    gen_params_list = [p for p in gen.parameters() if p.requires_grad]
    ema_params_list = [p for p in gen_ema.parameters()]

    try:
        for _ in range(start_step + 1, total_steps + 1):
            step, pack = prefetcher.next_batch()
            pack = _pin_pack_tensors(pack, enable_pin=(device.type == "cuda"))
            rel_step = step - start_step
            gen.train()
            mpd_24k.train()
            mrd_24k.train()
            mrd_16k.train()

            if args.resume_fresh_lr and start_step > 0:
                stage_len = max(1, total_steps - start_step)
                stage_w = min(100, max(1, stage_len // 10))
                if rel_step <= stage_w:
                    lr_base = float(args.lr) * (0.20 + 0.80 * (float(rel_step) / float(stage_w)))
                else:
                    prog = float(rel_step - stage_w) / float(max(1, stage_len - stage_w))
                    lr_base = float(args.lr_min) + 0.5 * (float(args.lr) - float(args.lr_min)) * (1.0 + math.cos(math.pi * min(1.0, prog)))
            elif args.lr_warmup_steps > 0 and step <= args.lr_warmup_steps:
                w_mult = 0.15 + 0.85 * (float(step) / float(args.lr_warmup_steps))
                lr_base = float(args.lr) * w_mult
            else:
                prog = float(max(0, step - args.lr_warmup_steps)) / float(max(1, total_steps - args.lr_warmup_steps))
                lr_base = float(args.lr_min) + 0.5 * (float(args.lr) - float(args.lr_min)) * (1.0 + math.cos(math.pi * min(1.0, prog)))
            last_lr = lr_base
            for pg in opt_g.param_groups:
                pg["lr"] = lr_base * float(pg.get("lr_mult", 1.0))
            for pg in opt_d.param_groups:
                pg["lr"] = lr_base

            use_c = bool(pack["use_c"])
            use_gan = step >= args.gan_start
            loss_d_val = None
            l_w6 = l_w24 = l_adv_g_step = l_cyc_c_step = l_vc_spk_step = l_vc_l24_step = l_asp_step = None

            try:
                ya_24 = pack["ya"].to(device, non_blocking=True)
                yb_16 = pack["yb"].to(device, non_blocking=True)
                is_phon_a = pack["is_phon_a"].to(device, non_blocking=True)
                is_phon_b = pack["is_phon_b"].to(device, non_blocking=True)
                is_sing_a = pack["is_sing_a"].to(device, non_blocking=True)
                is_sing_b = pack["is_sing_b"].to(device, non_blocking=True)
                f0_all = pack["f0_all"].to(device, non_blocking=True)
                v_all = pack["v_all"].to(device, non_blocking=True)
                spk_all = pack["spk_all"].to(device, non_blocking=True)

                # 1. Live upstream M33 + exact speaker coordinate alignment:
                #    - `spk_all` is ALWAYS in active `args.spk_ckpt` (v3.4) coordinate space for `gen` (V5.1).
                #    - `spk_all_v31` is ALWAYS in legacy v3.1 space strictly for calling frozen Core 2.2 `gen_ref`!
                spk_all_v31 = spk_all
                ya_16_real = resample_24k_to_16k_torch(ya_24)
                real_n = bs_a + bs_b
                with torch.no_grad():
                    w16_real_ab = torch.cat([ya_16_real, yb_16], dim=0)
                    t_ab = w16_real_ab.shape[1] // HOP_16K
                    vt_ab = torch.ones((real_n, t_ab), dtype=torch.bool, device=device)
                    f0_ab = f0_all[:real_n]
                    v_ab_b = v_all[:real_n] > 0.5
                    a165_ab, _ = ac_fe(w16_real_ab, vt_ab)
                    p4_ab = compute_pitch_cues_torch(w16_real_ab, f0_ab, v_ab_b)

                    e_ab_v31: torch.Tensor | None = None
                    if spk_model_v31 is not None:
                        with torch.amp.autocast("cuda", dtype=torch.bfloat16) if device.type == "cuda" else torch.amp.autocast("cpu", enabled=False):
                            e_ab_v31 = _extract_speaker_emb_torch(spk_model_v31, w16_real_ab).float()
                        spk_all_v31 = torch.empty_like(spk_all)
                        spk_all_v31[:real_n] = e_ab_v31

                    if recompute_spk_online:
                        with torch.amp.autocast("cuda", dtype=torch.bfloat16) if device.type == "cuda" else torch.amp.autocast("cpu", enabled=False):
                            e_ab_live = _extract_speaker_emb_torch(spk_model, w16_real_ab).float()
                        spk_all = spk_all.clone()
                        spk_all[:real_n] = e_ab_live

                    # Always pair Lane C physical clips with exact same-speaker (spk_v34, spk_v31) from current real speech batch!
                    # This guarantees 100% speaker identity parity between `gen` (v3.4) and frozen `gen_ref` (v3.1) on Lane C!
                    if use_c and spk_all.shape[0] > real_n and (recompute_spk_online or e_ab_v31 is not None):
                        speech_cand = [
                            bi_s for bi_s in range(real_n)
                            if (bi_s < bs_a and not bool(is_phon_a[bi_s]) and not bool(is_sing_a[bi_s]))
                            or (bi_s >= bs_a and not bool(is_phon_b[bi_s - bs_a]) and not bool(is_sing_b[bi_s - bs_a]))
                        ] or list(range(real_n))
                        cand_f0 = []
                        for bi_s in speech_cand:
                            vm_s = v_ab_b[bi_s]
                            cand_f0.append(float(torch.median(f0_ab[bi_s][vm_s]).item()) if bool(vm_s.any()) else 160.0)
                        cand_f0_arr = np.asarray(cand_f0, dtype=np.float32)
                        spk_all = spk_all.clone()
                        for ci in range(spk_all.shape[0] - real_n):
                            f_ci = f0_all[real_n + ci]
                            v_ci = v_all[real_n + ci] > 0.5
                            med_c = float(torch.median(f_ci[v_ci]).item()) if bool(v_ci.any()) else 160.0
                            best_j = speech_cand[int(np.argmin(np.abs(cand_f0_arr - med_c)))]
                            spk_all[real_n + ci] = spk_all[best_j]
                            if e_ab_v31 is not None:
                                spk_all_v31[real_n + ci] = e_ab_v31[best_j]

                    u_draw = torch.rand(real_n, device=device)
                    use_t3 = u_draw < float(args.t3_prob)
                    use_c1t = (u_draw >= float(args.t3_prob)) & (u_draw < float(args.t3_prob) + float(args.c1_teacher_prob))
                    use_c1s = ~(use_t3 | use_c1t)
                    m_real_ab = torch.empty((real_n, t_ab, 33), dtype=torch.float32, device=device)

                    if bool(use_t3.any()):
                        idx_t3 = torch.nonzero(use_t3, as_tuple=False).squeeze(-1)
                        with torch.amp.autocast("cuda", dtype=torch.bfloat16) if device.type == "cuda" else torch.amp.autocast("cpu", enabled=False):
                            mt3, _ = t3_student(a165_ab.index_select(0, idx_t3), p4_ab.index_select(0, idx_t3), vt_ab.index_select(0, idx_t3))
                        m_real_ab.index_copy_(0, idx_t3, mt3.float().clamp(-1.0, 1.0))
                    if bool(use_c1t.any()):
                        idx_ct = torch.nonzero(use_c1t, as_tuple=False).squeeze(-1)
                        with torch.amp.autocast("cuda", dtype=torch.bfloat16) if device.type == "cuda" else torch.amp.autocast("cpu", enabled=False):
                            wl_ct = wavlm.extract(w16_real_ab.index_select(0, idx_ct))
                            mct, _ = c1_teacher(wl_ct, a165_ab.index_select(0, idx_ct), p4_ab.index_select(0, idx_ct), vt_ab.index_select(0, idx_ct))
                        m_real_ab.index_copy_(0, idx_ct, mct.float().clamp(-1.0, 1.0))
                    if bool(use_c1s.any()):
                        idx_cs = torch.nonzero(use_c1s, as_tuple=False).squeeze(-1)
                        with torch.amp.autocast("cuda", dtype=torch.bfloat16) if device.type == "cuda" else torch.amp.autocast("cpu", enabled=False):
                            mcs, _ = c1_student(a165_ab.index_select(0, idx_cs), p4_ab.index_select(0, idx_cs), vt_ab.index_select(0, idx_cs))
                        m_real_ab.index_copy_(0, idx_cs, mcs.float().clamp(-1.0, 1.0))

                if use_c and pack["mc"] is not None:
                    m_c = pack["mc"].to(device, non_blocking=True)
                    m_all = torch.cat([m_real_ab, m_c], dim=0)
                else:
                    m_all = m_real_ab

                # 2. Lane C VoQS morphs + IPA2Tract-v4.1-aligned stop-closure / aspiration hybrids
                n_morph = 0
                morph_clean_mask = morph_cyc_mask33 = None
                morph_host_idx: torch.Tensor | None = None
                if use_c and args.voqs_morph_prob > 0.0:
                    n_morph = max(1, min(bs_c, bs_a, int(round(bs_c * float(args.voqs_morph_prob)))))
                    mm, fm, vm, sm, morph_clean_mask, _, morph_cyc_mask33, _ = _build_voqs_morph_batch_core22(
                        m_all[:bs_a], f0_all[:bs_a], v_all[:bs_a], spk_all[:bs_a], n_morph, morph_rng
                    )
                    c0 = bs_a + bs_b
                    m_all = m_all.clone(); f0_all = f0_all.clone(); v_all = v_all.clone(); spk_all = spk_all.clone()
                    m_all[c0 : c0 + n_morph] = mm
                    f0_all[c0 : c0 + n_morph] = fm
                    v_all[c0 : c0 + n_morph] = vm
                    spk_all[c0 : c0 + n_morph] = sm
                    morph_host_idx = (F.normalize(sm, dim=-1) @ F.normalize(spk_all[:bs_a], dim=-1).T).argmax(dim=-1)
                    if e_ab_v31 is not None:
                        spk_all_v31[c0 : c0 + n_morph] = e_ab_v31.index_select(0, morph_host_idx)

                n_t3cl = 0
                unv_cl_p_50_mask: torch.Tensor | None = None
                no_cl_phys_idx: torch.Tensor | None = None
                if use_c and bs_c > n_morph:
                    c0_p = real_n + n_morph
                    n_phys = bs_c - n_morph
                    n_t3cl_req = max(1, min(2, n_phys - 1)) if n_phys >= 2 else 0
                    unv_cl_t3cl_mask: torch.Tensor | None = None
                    if n_t3cl_req > 0 and d2_stop_spans:
                        m_tc, f_tc, v_tc, s_tc, mask_tc, n_built = _build_t3cl_hybrid_batch_core22(
                            m_all[:bs_a], f0_all[:bs_a], v_all[:bs_a], spk_all[:bs_a],
                            is_phon_a | is_sing_a, use_t3[:bs_a], d2_stop_spans, n_t3cl_req, morph_rng,
                        )
                        if n_built > 0:
                            m_tc, v_tc = _inject_aspiration_contract_into_t3cl(m_tc, v_tc, mask_tc, morph_rng)
                            n_t3cl = int(n_built)
                            if n_morph == 0:
                                m_all = m_all.clone(); f0_all = f0_all.clone(); v_all = v_all.clone(); spk_all = spk_all.clone()
                            m_all[c0_p : c0_p + n_t3cl] = m_tc
                            f0_all[c0_p : c0_p + n_t3cl] = f_tc
                            v_all[c0_p : c0_p + n_t3cl] = v_tc
                            spk_all[c0_p : c0_p + n_t3cl] = s_tc
                            if e_ab_v31 is not None:
                                tc_host_idx = (F.normalize(s_tc, dim=-1) @ F.normalize(spk_all[:bs_a], dim=-1).T).argmax(dim=-1)
                                spk_all_v31[c0_p : c0_p + n_t3cl] = e_ab_v31.index_select(0, tc_host_idx)
                            unv_cl_t3cl_mask = mask_tc

                    vc_p_pre = v_all[c0_p:]
                    m_p_pre = m_all[c0_p:]
                    pr_p_pa_pre = 0.5 * (m_p_pre[..., IDX["PR"]].clamp(-1.0, 1.0) + 1.0) * 1600.0
                    ra_p_pre = m_p_pre[..., IDX["RA"]]
                    asp_g_p_pre = m_p_pre[..., IDX["ASP_G"]]
                    if pack["unv_cl_c"] is not None:
                        gt_unv_cl_p_50 = pack["unv_cl_c"][n_morph:].to(device, non_blocking=True) > 0.5
                    else:
                        gt_unv_cl_p_50 = torch.zeros_like(vc_p_pre, dtype=torch.bool)

                    unv_cl_p_50_mask = (
                        gt_unv_cl_p_50
                        & (vc_p_pre < 0.5)
                        & (pr_p_pa_pre >= 60.0)
                        & (ra_p_pre <= 0.05)
                        & (asp_g_p_pre <= -0.80)
                    )
                    if n_t3cl > 0 and unv_cl_t3cl_mask is not None:
                        unv_cl_p_50_mask = unv_cl_p_50_mask.clone()
                        unv_cl_p_50_mask[:n_t3cl] = unv_cl_t3cl_mask

                    if n_t3cl > 0:
                        t3cl_hits_total += int(unv_cl_p_50_mask[:n_t3cl].sum().item())
                    phys_has_cl = unv_cl_p_50_mask.any(dim=1).clone()
                    if n_t3cl > 0:
                        phys_has_cl[:n_t3cl] = True
                    no_cl_phys_idx = torch.nonzero(~phys_has_cl, as_tuple=False).squeeze(-1)

                # Non-F0 M33 micro-jitter on voiced real frames
                m_in = m_all.clone()
                if args.m33_jitter_max > 0.0:
                    pr_ab_pa_pre = 0.5 * (m_all[:real_n, :, IDX["PR"]].clamp(-1.0, 1.0) + 1.0) * 1600.0
                    freeze_ab = (v_all[:real_n] < 0.5) | (pr_ab_pa_pre < 100.0)
                    m_in[:real_n] = apply_non_f0_m33_micro_jitter(
                        m_all[:real_n],
                        std_min=args.m33_jitter_min,
                        std_max=args.m33_jitter_max,
                        freeze_mask=freeze_ab,
                        prob=args.m33_jitter_prob,
                    )

                m_cat, f0_cat, v_cat, spk_cat = m_in, f0_all, v_all, spk_all

                # 3. Single fused Generator forward (bf16 Conformer backbone; strictly FP64 phase + FP32 STFT/iSTFT/TD-FIR!)
                y_all_24, aux_all = _forward_v51_with_exc(gen, m_cat, f0_cat, v_cat, spk_cat, use_bf16=use_bf16_bb)
                y_all_24 = y_all_24.float()
                nlm_all = aux_all["noise_log_mag"]
                har_all = aux_all["har_log_mag"]
                vg_all = aux_all["v_gate_100"]

                if use_c:
                    ya_fake, yb_fake_24, yc_fake = y_all_24.split([bs_a, bs_b, bs_c], dim=0)
                    nlm_a, nlm_b, nlm_c = nlm_all.split([bs_a, bs_b, bs_c], dim=0)
                    har_a, har_b, har_c = har_all.split([bs_a, bs_b, bs_c], dim=0)
                else:
                    ya_fake, yb_fake_24 = y_all_24.split([bs_a, bs_b], dim=0)
                    yc_fake = None
                    nlm_a, nlm_b = nlm_all.split([bs_a, bs_b], dim=0)
                    har_a, har_b = har_all.split([bs_a, bs_b], dim=0)
                    nlm_c = har_c = None

                y_all_16 = resample_24k_to_16k_torch(y_all_24)
                if use_c:
                    ya_fake_16, yb_fake_16, yc_fake_16 = y_all_16.split([bs_a, bs_b, bs_c], dim=0)
                else:
                    ya_fake_16, yb_fake_16 = y_all_16.split([bs_a, bs_b], dim=0)
                    yc_fake_16 = None

                def _up100(x_bt: torch.Tensor) -> torch.Tensor:
                    u = F.interpolate(x_bt.unsqueeze(1).float(), scale_factor=2.0, mode="linear", align_corners=False)
                    return F.pad(u, (0, 1), mode="replicate")

                t_cur = m_all.shape[1]
                pr_a_pa = 0.5 * (m_all[:bs_a, :, IDX["PR"]].clamp(-1.0, 1.0) + 1.0) * 1600.0
                ya_fr_rms = ya_24.view(bs_a, t_cur, HOP_24K).pow(2).mean(dim=-1).sqrt()
                ya_fake_fr_rms = ya_fake.view(bs_a, t_cur, HOP_24K).pow(2).mean(dim=-1).sqrt()
                sil_a_50 = (((ya_fr_rms < 0.0015) | ((ya_fr_rms < 0.0045) & (pr_a_pa < 90.0))) & (v_all[:bs_a] < 0.5)).float()
                sil_a_100 = _up100(sil_a_50)

                pr_b_pa = 0.5 * (m_all[bs_a:real_n, :, IDX["PR"]].clamp(-1.0, 1.0) + 1.0) * 1600.0
                yb_fr_rms = yb_16.view(bs_b, t_cur, HOP_16K).pow(2).mean(dim=-1).sqrt()
                yb_fake_fr_rms = yb_fake_16.view(bs_b, t_cur, HOP_16K).pow(2).mean(dim=-1).sqrt()
                sil_b_50 = (((yb_fr_rms < 0.0015) | ((yb_fr_rms < 0.0045) & (pr_b_pa < 90.0))) & (v_all[bs_a:real_n] < 0.5)).float()
                sil_b_100 = _up100(sil_b_50)

                m_a_tr = m_all[:bs_a]
                asp_a_100 = _up100((m_a_tr[..., IDX["ASP_G"]] + 1.0) * 0.5)
                ca_a_phys_100 = _up100(m_a_tr[..., IDX["CA"]] * 0.25)
                dp_a_phys_100 = _up100((m_a_tr[..., IDX["DP"]] + 1.0) * 0.5)

                m_b = m_all[bs_a:real_n]
                asp_b_100 = _up100((m_b[..., IDX["ASP_G"]] + 1.0) * 0.5)
                ca_b_phys_100 = _up100(m_b[..., IDX["CA"]] * 0.25)
                dp_b_phys_100 = _up100((m_b[..., IDX["DP"]] + 1.0) * 0.5)

                with torch.no_grad():
                    v_a = v_all[:bs_a]
                    v_b = v_all[bs_a:real_n]
                    sp_ra_10 = torch.stft(ya_24, n_fft=512, hop_length=240, win_length=240, window=win_240_norm, center=True, return_complex=True)
                    mr_a_10 = torch.log(torch.sqrt(sp_ra_10.real.square() + sp_ra_10.imag.square() + 1e-8).clamp_min(1e-5))
                    sp_rb_10 = torch.stft(yb_16, n_fft=512, hop_length=160, win_length=160, window=win_160_norm, center=True, return_complex=True)
                    mr_b_10 = torch.log(torch.sqrt(sp_rb_10.real.square() + sp_rb_10.imag.square() + 1e-8).clamp_min(1e-5))

                    ac_a_100 = _compute_frame_ac_peak_100hz(ya_24, SR_24K, 240)
                    ac_b_100 = _compute_frame_ac_peak_100hz(yb_16, SR_16K, 160)

                    speech_a_ok = (~is_phon_a) & (~is_sing_a)
                    speech_b_ok = (~is_phon_b) & (~is_sing_b)

                    v_raw_a_100 = F.pad((v_a < 0.5).float().repeat_interleave(2, dim=1).unsqueeze(1), (0, 1), mode="replicate")
                    vp_a = F.pad(v_raw_a_100, (1, 1), value=0.0)
                    unv_eroded_a_100 = (vp_a[:, :, :-2] > 0.5) & (vp_a[:, :, 1:-1] > 0.5) & (vp_a[:, :, 2:] > 0.5)
                    v_pos_a = 1.0 - v_raw_a_100
                    has_left_v_a = F.max_pool1d(F.pad(v_pos_a[:, :, :-1], (12, 0), value=0.0), kernel_size=12, stride=1) > 0.5
                    has_right_v_a = F.max_pool1d(F.pad(v_pos_a[:, :, 1:], (0, 12), value=0.0), kernel_size=12, stride=1) > 0.5
                    flank_v_a = has_left_v_a & has_right_v_a

                    vo_a_phys_100 = _up100(-0.1 + 0.8 * (m_a_tr[..., IDX["VO"]] + 1.0))
                    pr_a_pa_100 = _up100(pr_a_pa)
                    ra_a_100 = _up100(m_a_tr[..., IDX["RA"]])
                    unv_cl_a_raw = (
                        unv_eroded_a_100 & flank_v_a & speech_a_ok.view(bs_a, 1, 1) & (sil_a_100 < 0.5)
                        & (vo_a_phys_100 <= 0.05) & (pr_a_pa_100 >= 100.0) & (ra_a_100 <= 0.08)
                        & (asp_a_100 <= 0.10) & (dp_a_phys_100 <= 0.10) & (ac_a_100 < 0.52)
                        & (mr_a_10[:, 85:256, :].mean(dim=1, keepdim=True) < -4.5)
                        & (mr_a_10[:, 1:11, :].mean(dim=1, keepdim=True) < -0.3)
                    )
                    af = unv_cl_a_raw.float()
                    unv_cl_a_100 = ((af > 0.5) & ((F.pad(af[:, :, :-1], (1, 0), value=0.0) > 0.5) | (F.pad(af[:, :, 1:], (0, 1), value=0.0) > 0.5))).float()
                    # V5.1: Erode closure right edge by >= 2 frames (20 ms) to protect stop release & aspiration!
                    unv_cl_a_main_100 = _erode_closure_right_100hz(unv_cl_a_100, margin_frames=args.closure_right_guard)

                    v_raw_b_100 = F.pad((v_b < 0.5).float().repeat_interleave(2, dim=1).unsqueeze(1), (0, 1), mode="replicate")
                    vp_b = F.pad(v_raw_b_100, (1, 1), value=0.0)
                    unv_eroded_b_100 = (vp_b[:, :, :-2] > 0.5) & (vp_b[:, :, 1:-1] > 0.5) & (vp_b[:, :, 2:] > 0.5)
                    v_pos_b = 1.0 - v_raw_b_100
                    has_left_v_b = F.max_pool1d(F.pad(v_pos_b[:, :, :-1], (12, 0), value=0.0), kernel_size=12, stride=1) > 0.5
                    has_right_v_b = F.max_pool1d(F.pad(v_pos_b[:, :, 1:], (0, 12), value=0.0), kernel_size=12, stride=1) > 0.5
                    flank_v_b = has_left_v_b & has_right_v_b

                    vo_b_phys_100 = _up100(-0.1 + 0.8 * (m_b[..., IDX["VO"]] + 1.0))
                    pr_b_pa_100 = _up100(pr_b_pa)
                    ra_b_100 = _up100(m_b[..., IDX["RA"]])
                    unv_cl_b_raw = (
                        unv_eroded_b_100 & flank_v_b & speech_b_ok.view(bs_b, 1, 1) & (sil_b_100 < 0.5)
                        & (vo_b_phys_100 <= 0.05) & (pr_b_pa_100 >= 100.0) & (ra_b_100 <= 0.08)
                        & (asp_b_100 <= 0.10) & (dp_b_phys_100 <= 0.10) & (ac_b_100 < 0.52)
                        & (mr_b_10[:, 128:231, :].mean(dim=1, keepdim=True) < -4.4)
                        & (mr_b_10[:, 1:16, :].mean(dim=1, keepdim=True) < -0.3)
                    )
                    bf = unv_cl_b_raw.float()
                    unv_cl_b_100 = ((bf > 0.5) & ((F.pad(bf[:, :, :-1], (1, 0), value=0.0) > 0.5) | (F.pad(bf[:, :, 1:], (0, 1), value=0.0) > 0.5))).float()
                    unv_cl_b_main_100 = _erode_closure_right_100hz(unv_cl_b_100, margin_frames=args.closure_right_guard)
                    unv_cl_ab_100 = torch.cat([unv_cl_a_100, unv_cl_b_100], dim=0)

                    m_a_24k_raw = unv_cl_a_main_100[:, 0, :-1].unsqueeze(-1).expand(-1, -1, 240).reshape(bs_a, -1)
                    m_a_24k = F.avg_pool1d(m_a_24k_raw.unsqueeze(1), kernel_size=97, stride=1, padding=48).squeeze(1).clamp(0.0, 1.0)
                    m_b_16k_raw = unv_cl_b_main_100[:, 0, :-1].unsqueeze(-1).expand(-1, -1, 160).reshape(bs_b, -1)
                    m_b_16k = F.avg_pool1d(m_b_16k_raw.unsqueeze(1), kernel_size=65, stride=1, padding=32).squeeze(1).clamp(0.0, 1.0)

                ya_fake_unhook = ya_fake * (1.0 - m_a_24k) + ya_24.detach() * m_a_24k
                yb_fake_16_unhook = yb_fake_16 * (1.0 - m_b_16k) + yb_16.detach() * m_b_16k
                ya_fake_16_unhook = resample_24k_to_16k_torch(ya_fake_unhook)

                # 4. Discriminator step
                if use_gan:
                    yc_gan_det = (
                        yc_fake[n_morph:].index_select(0, no_cl_phys_idx).detach()
                        if (yc_fake is not None and bs_c > n_morph and no_cl_phys_idx is not None and no_cl_phys_idx.numel() > 0)
                        else None
                    )
                    for p in disc_params:
                        p.requires_grad_(True)
                    opt_d.zero_grad(set_to_none=True)
                    ya_24_d = ya_24[:gan_a]
                    yb_16_d = lowpass_16k_matched(yb_16[:gan_b])
                    fake_24_pool = torch.cat([ya_fake_unhook[:gan_a].detach(), yc_gan_det], dim=0) if yc_gan_det is not None else ya_fake_unhook[:gan_a].detach()
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16_bb):
                        r_mpd, f_mpd, _, _ = mpd_24k(ya_24_d, fake_24_pool)
                        r_mrd24, f_mrd24, _, _ = mrd_24k(ya_24_d, fake_24_pool)
                        r_mrd16, f_mrd16, _, _ = mrd_16k(yb_16_d, yb_fake_16_unhook[:gan_b].detach())
                    loss_d = (
                        lsgan_d_loss([t.float() for t in r_mpd], [t.float() for t in f_mpd])
                        + lsgan_d_loss([t.float() for t in r_mrd24], [t.float() for t in f_mrd24])
                        + 0.7 * lsgan_d_loss([t.float() for t in r_mrd16], [t.float() for t in f_mrd16])
                    )
                    if torch.isfinite(loss_d):
                        loss_d.backward()
                        torch.nn.utils.clip_grad_norm_(disc_params, 5.0)
                        opt_d.step()
                        loss_d_val = loss_d.detach()

                # 5. Generator step
                opt_g.zero_grad(set_to_none=True)
                loss_mel24 = mel_24k_fn(ya_fake_unhook, ya_24)
                loss_mel16 = mel_16k_fn(yb_fake_16_unhook, yb_16)

                non_cl_a_50 = (unv_cl_a_main_100[:, 0, :-1].view(bs_a, t_cur, 2).amax(dim=-1) < 0.5) & (sil_a_50 < 0.5)
                l_valley_24, l_tilt_24 = _gt_matched_valley_and_tilt_loss_24k(
                    ya_fake_unhook, ya_24, f0_all[:bs_a], v_all[:bs_a],
                    high_f0_boost=0.55, frame_extra_mask=non_cl_a_50,
                )
                l_lf_coh_24 = lf_cycle_coherence_loss_24k(
                    ya_fake_unhook, ya_24, f0_all[:bs_a], v_all[:bs_a],
                    frame_extra_mask=non_cl_a_50,
                )

                # Anti-whistle spectral smoothness + soft-knee penalty on noise_log_mag
                l_nlm_sm = _compute_noise_whistle_smooth_loss(nlm_all)

                # V5.1 dedicated noise-branch monotonic breathy->whispery calibration
                l_asp_cal = l_valley_24.new_zeros(())
                if args.asp_cal_weight > 0.0 and args.asp_cal_every > 0 and (step % args.asp_cal_every == 0):
                    n_dec = min(2, bs_a)
                    l_asp_cal = _compute_v51_asp_noise_calibration_loss(
                        gen, m_all[:n_dec], f0_all[:n_dec], v_all[:n_dec], spk_all[:n_dec],
                        aux_all["exc_log_mag"][:n_dec], nlm_a[:n_dec], morph_rng,
                    )
                    l_asp_step = l_asp_cal.detach()

                with torch.amp.autocast("cuda", dtype=torch.bfloat16) if device.type == "cuda" else torch.amp.autocast("cpu", enabled=False):
                    e_all = _extract_speaker_emb_torch(spk_model, y_all_16)
                cos_all = (e_all.float() * F.normalize(spk_all, p=2, dim=-1)).sum(-1)
                v_mask_a = (v_all[:bs_a].mean(dim=-1) > 0.25).float()
                v_mask_b = (v_all[bs_a:real_n].mean(dim=-1) > 0.25).float()
                l_spk_a = (((1.0 - cos_all[:bs_a]) * v_mask_a).sum() / v_mask_a.sum().clamp_min(1.0)) * (v_mask_a.sum() > 0.5).float()
                l_spk_b = (((1.0 - cos_all[bs_a:real_n]) * v_mask_b).sum() / v_mask_b.sum().clamp_min(1.0)) * (v_mask_b.sum() > 0.5).float()
                if use_c:
                    cos_c = cos_all[real_n:]
                    v_mask_c = (v_all[real_n:].mean(dim=-1) > 0.15).float()
                    loss_spk_c = (((1.0 - cos_c) * v_mask_c).sum() / v_mask_c.sum().clamp_min(1.0)) * (v_mask_c.sum() > 0.5).float()
                    loss_spk = l_spk_a + 0.80 * l_spk_b + 0.45 * loss_spk_c
                else:
                    loss_spk = l_spk_a + 0.80 * l_spk_b

                l_lin24, l_env24 = lin_env_24k_fn(ya_fake_unhook, ya_24)
                l_lin16, l_env16 = lin_env_16k_fn(yb_fake_16_unhook, yb_16)

                dc_global = ya_fake.mean(dim=-1).abs().mean() + yb_fake_24.mean(dim=-1).abs().mean()
                dc_win = F.avg_pool1d(ya_fake.unsqueeze(1), kernel_size=960, stride=480).abs().mean()
                l_dc = 0.5 * dc_global + 0.5 * dc_win

                sil_a_24k = sil_a_50.unsqueeze(-1).expand(-1, -1, HOP_24K).reshape(bs_a, t_cur * HOP_24K)
                sil_a_cnt = sil_a_24k.sum()
                l_sil_wav = ((ya_fake.abs() * sil_a_24k).sum() / sil_a_cnt.clamp_min(1.0)) * (sil_a_cnt > 32.0).float()

                sil_100_cnt = sil_a_100.sum()
                l_sil_nlm_a = ((F.relu(nlm_a + 9.5) * sil_a_100).sum() / (sil_100_cnt.clamp_min(1.0) * 513.0)) * (sil_100_cnt > 1.0).float()
                sil_b_cnt = sil_b_100.sum()
                l_sil_nlm_b = ((F.relu(nlm_b + 9.5) * sil_b_100).sum() / (sil_b_cnt.clamp_min(1.0) * 513.0)) * (sil_b_cnt > 1.0).float()
                l_sil_nlm = l_sil_nlm_a + 0.5 * l_sil_nlm_b

                # Extend active RMS fidelity down to 0.004 (-48 dBFS) to preserve soft VoQS dynamic range!
                act_rms_a = ((ya_fr_rms > 0.004) & (sil_a_50 < 0.5)).float()
                act_rms_b = ((yb_fr_rms > 0.004) & (sil_b_50 < 0.5)).float()
                l_rms_a = (
                    F.smooth_l1_loss(torch.log(ya_fake_fr_rms.clamp_min(1e-4)), torch.log(ya_fr_rms.clamp_min(1e-4)), beta=0.15, reduction="none") * act_rms_a
                ).sum() / act_rms_a.sum().clamp_min(1.0) * (act_rms_a.sum() > 0.5).float()
                l_rms_b = (
                    F.smooth_l1_loss(torch.log(yb_fake_fr_rms.clamp_min(1e-4)), torch.log(yb_fr_rms.clamp_min(1e-4)), beta=0.15, reduction="none") * act_rms_b
                ).sum() / act_rms_b.sum().clamp_min(1.0) * (act_rms_b.sum() > 0.5).float()
                l_active_rms = 0.85 * l_rms_a + 0.45 * l_rms_b

                l_v32_noise = l_lin24.new_zeros(())
                non_phon_sing_a = ((~is_phon_a) & (~is_sing_a)).float().view(bs_a, 1, 1)
                cln_a_mask = (
                    (vg_all[:bs_a] > 0.45) & (asp_a_100 < 0.025) & (ca_a_phys_100 < 0.025) & (dp_a_phys_100 < 0.15)
                ).float() * non_phon_sing_a
                if float(cln_a_mask.sum()) > 1.0:
                    ceil_a_mid = torch.maximum(har_a[:, 170:256, :].detach() - 1.3, har_a.new_full((), -4.6))
                    ex_a_mid = F.relu(nlm_a[:, 170:256, :] - ceil_a_mid).square()
                    ceil_a_hi = torch.maximum(har_a[:, 256:, :].detach() - 1.5, har_a.new_full((), -4.8))
                    ex_a_hi = F.relu(nlm_a[:, 256:, :] - ceil_a_hi).square()
                    l_v32_noise = l_v32_noise + 0.6 * ((ex_a_mid * cln_a_mask).sum() / (cln_a_mask.sum().clamp_min(1.0) * 86.0))
                    l_v32_noise = l_v32_noise + 0.8 * ((ex_a_hi * cln_a_mask).sum() / (cln_a_mask.sum().clamp_min(1.0) * 257.0))

                non_sing_b = (~is_sing_b).float().view(bs_b, 1, 1)
                cln_b_mask = (
                    (vg_all[bs_a:real_n] > 0.45) & (asp_b_100 < 0.025) & (ca_b_phys_100 < 0.025) & (dp_b_phys_100 < 0.15)
                ).float() * non_sing_b
                if float(cln_b_mask.sum()) > 1.0:
                    ceil_b = torch.maximum(har_b[:, 256:, :].detach() - 1.5, har_b.new_full((), -4.6))
                    ex_b = F.relu(nlm_b[:, 256:, :] - ceil_b).square()
                    l_v32_noise = l_v32_noise + 0.6 * ((ex_b * cln_b_mask).sum() / (cln_b_mask.sum().clamp_min(1.0) * 257.0))

                l_v32_clean_c = l_lin24.new_zeros(())
                if use_c and n_morph > 0 and morph_clean_mask is not None and nlm_c is not None and har_c is not None:
                    c0_n = real_n
                    c1_n = c0_n + n_morph
                    pr_c_100 = _up100((m_all[c0_n:c1_n, :, IDX["PR"]] + 1.0) * 0.5)
                    cm = morph_clean_mask[:, None, None] * (vg_all[c0_n:c1_n] > 0.30).float() * (pr_c_100 > 0.08).float()
                    if float(cm.sum()) > 1.0:
                        ceil_c_mid = torch.maximum(har_c[:n_morph, 150:, :].detach() - 1.7, har_c.new_full((), -4.6))
                        ex_c_mid = F.relu(nlm_c[:n_morph, 150:, :] - ceil_c_mid).square()
                        ceil_c_hi = torch.maximum(har_c[:n_morph, 256:, :].detach() - 1.9, har_c.new_full((), -4.9))
                        ex_c_hi = F.relu(nlm_c[:n_morph, 256:, :] - ceil_c_hi).square()
                        l_v32_clean_c = (
                            0.8 * ((ex_c_mid * cm).sum() / (cm.sum().clamp_min(1.0) * 363.0))
                            + 1.2 * ((ex_c_hi * cm).sum() / (cm.sum().clamp_min(1.0) * 257.0))
                        )

                f_sub_bins = (torch.arange(1, 16, device=device, dtype=torch.float32) * (float(SR_24K) / 1024.0)).view(1, 15, 1)
                f0_ab_100 = _up100(f0_all[:real_n])
                v_ab_100 = _up100(v_all[:real_n])
                dp_ab_100 = _up100((m_all[:real_n, :, IDX["DP"]] + 1.0) * 0.5)
                sf_fr = ((v_ab_100 > 0.70) & (f0_ab_100 >= 105.0) & (dp_ab_100 < 0.15)).float()
                sub_m = torch.sigmoid((0.50 * f0_ab_100 - f_sub_bins) / 6.0) * sf_fr

                sp_fa = torch.stft(ya_fake, n_fft=1024, hop_length=240, win_length=1024, window=win_1024, center=True, return_complex=True)
                sp_fb = torch.stft(yb_fake_16, n_fft=1024, hop_length=160, win_length=1024, window=win_1024, center=True, return_complex=True)
                with torch.no_grad():
                    sp_ra = torch.stft(ya_24, n_fft=1024, hop_length=240, win_length=1024, window=win_1024, center=True, return_complex=True)
                    mr_a = torch.log(torch.sqrt(sp_ra.real.square() + sp_ra.imag.square() + 1e-8).clamp_min(1e-5))
                    pre_on_a = torch.zeros_like(v_a); pre_on_a[:, :-1] = ((v_a[:, :-1] < 0.5) & (v_a[:, 1:] > 0.5)).float()
                    post_off_a = torch.zeros_like(v_a); post_off_a[:, 1:] = ((v_a[:, 1:] < 0.5) & (v_a[:, :-1] > 0.5)).float()
                    unv_50_a = ((v_a < 0.5) & (pre_on_a < 0.5) & (post_off_a < 0.5)).float()
                    unv_a_100 = (F.pad(F.interpolate(unv_50_a.unsqueeze(1), scale_factor=2.0, mode="nearest"), (0, 1), mode="replicate") > 0.5).float()
                    obs_a_mask = ((unv_a_100 > 0.5) & (mr_a[:, 85:341, :].mean(dim=1, keepdim=True) > -5.5)).float()
                    obs_a_cnt = obs_a_mask.sum()
                    obs_a_active = (obs_a_cnt > 1.0).float()

                    sp_rb = torch.stft(yb_16, n_fft=1024, hop_length=160, win_length=1024, window=win_1024, center=True, return_complex=True)
                    mr_b = torch.log(torch.sqrt(sp_rb.real.square() + sp_rb.imag.square() + 1e-8).clamp_min(1e-5))
                    pre_on_b = torch.zeros_like(v_b); pre_on_b[:, :-1] = ((v_b[:, :-1] < 0.5) & (v_b[:, 1:] > 0.5)).float()
                    post_off_b = torch.zeros_like(v_b); post_off_b[:, 1:] = ((v_b[:, 1:] < 0.5) & (v_b[:, :-1] > 0.5)).float()
                    unv_50_b = ((v_b < 0.5) & (pre_on_b < 0.5) & (post_off_b < 0.5)).float()
                    unv_b_100 = (F.pad(F.interpolate(unv_50_b.unsqueeze(1), scale_factor=2.0, mode="nearest"), (0, 1), mode="replicate") > 0.5).float()
                    obs_b_mask = ((unv_b_100 > 0.5) & (mr_b[:, 128:461, :].mean(dim=1, keepdim=True) > -5.5)).float()
                    obs_b_cnt = obs_b_mask.sum()
                    obs_b_active = (obs_b_cnt > 1.0).float()

                    unv_cl_a_sup = ((unv_cl_a_main_100 > 0.5) & (ac_a_100 < 0.45) & (ra_a_100 <= 0.05) & (mr_a_10[:, 1:11, :].mean(dim=1, keepdim=True) < -0.8)).float()
                    unv_cl_b_sup = ((unv_cl_b_main_100 > 0.5) & (ac_b_100 < 0.45) & (ra_b_100 <= 0.05) & (mr_b_10[:, 1:16, :].mean(dim=1, keepdim=True) < -0.8)).float()

                    act_a_50 = (ya_fr_rms > 0.004).float()
                    act_a_100 = _up100(act_a_50).squeeze(1) * (v_ab_100[:bs_a, 0, :] > 0.5).float()
                    act_b_50 = (yb_fr_rms > 0.004).float()
                    act_b_100 = _up100(act_b_50).squeeze(1) * (v_ab_100[bs_a:real_n, 0, :] > 0.5).float()
                    fb_ok_a = (mr_a[:, 341:512, :].mean(dim=(1, 2)) > (mr_a[:, 171:341, :].mean(dim=(1, 2)) - 2.0)).float()

                mf_a = torch.log(torch.sqrt(sp_fa.real.square() + sp_fa.imag.square() + 1e-8).clamp_min(1e-5))
                mf_b = torch.log(torch.sqrt(sp_fb.real.square() + sp_fb.imag.square() + 1e-8).clamp_min(1e-5))

                l_obs_a = (((mf_a[:, 64:384, :] - mr_a[:, 64:384, :]).abs() * obs_a_mask).sum() / (obs_a_cnt.clamp_min(1.0) * 320.0)) * obs_a_active
                l_obs_b = (((mf_b[:, 96:461, :] - mr_b[:, 96:461, :]).abs() * obs_b_mask).sum() / (obs_b_cnt.clamp_min(1.0) * 365.0)) * obs_b_active
                l_obs = l_obs_a + 0.65 * l_obs_b

                cla_cnt = unv_cl_a_sup.sum()
                if float(cla_cnt.item()) > 0.5:
                    sp_fa_10 = torch.stft(ya_fake, n_fft=512, hop_length=240, win_length=240, window=win_240_norm, center=True, return_complex=True)
                    mf_a_10 = torch.log(torch.sqrt(sp_fa_10.real.square() + sp_fa_10.imag.square() + 1e-8).clamp_min(1e-5))
                    l_unv_cl_a = (
                        1.10 * ((_huber_pos(nlm_a[:, :22, :] + 8.4) * unv_cl_a_sup).sum() / (cla_cnt.clamp_min(1.0) * 22.0))
                        + 0.40 * ((_huber_pos(mf_a_10[:, 1:11, :] + 3.55) * unv_cl_a_sup).sum() / (cla_cnt.clamp_min(1.0) * 10.0))
                        + 0.30 * ((_huber_pos(har_a[:, 1:22, :] + 6.5) * unv_cl_a_sup).sum() / (cla_cnt.clamp_min(1.0) * 21.0))
                    )
                else:
                    l_unv_cl_a = l_lin24.new_zeros(())

                clb_cnt = unv_cl_b_sup.sum()
                if float(clb_cnt.item()) > 0.5:
                    sp_fb_10 = torch.stft(yb_fake_16, n_fft=512, hop_length=160, win_length=160, window=win_160_norm, center=True, return_complex=True)
                    mf_b_10 = torch.log(torch.sqrt(sp_fb_10.real.square() + sp_fb_10.imag.square() + 1e-8).clamp_min(1e-5))
                    l_unv_cl_b = (
                        1.10 * ((_huber_pos(nlm_b[:, :22, :] + 8.4) * unv_cl_b_sup).sum() / (clb_cnt.clamp_min(1.0) * 22.0))
                        + 0.40 * ((_huber_pos(mf_b_10[:, 1:16, :] + 3.55) * unv_cl_b_sup).sum() / (clb_cnt.clamp_min(1.0) * 15.0))
                        + 0.30 * ((_huber_pos(har_b[:, 1:22, :] + 6.5) * unv_cl_b_sup).sum() / (clb_cnt.clamp_min(1.0) * 21.0))
                    )
                else:
                    l_unv_cl_b = l_lin24.new_zeros(())
                l_unv_cl_ab = 0.60 * l_unv_cl_a + 0.40 * l_unv_cl_b

                sub_m_a, sub_m_b = sub_m[:bs_a], sub_m[bs_a:real_n]
                ceil_sub_a = torch.maximum(mr_a[:, 1:16, :] + 0.25, mr_a.new_full((), -5.0))
                k_idx = torch.arange(1, 16, device=device)
                b_lo = (k_idx * 3) // 2
                b_hi = (k_idx * 3 + 1) // 2
                mr_b_sub = torch.maximum(mr_b[:, b_lo, :], mr_b[:, b_hi, :])
                ceil_sub_b = torch.maximum(mr_b_sub + 0.35, mr_b.new_full((), -5.0))
                f_ab = aux_all["f_cos"][:real_n, 1:16, :].square() + aux_all["f_sin"][:real_n, 1:16, :].square()
                l_subf0_har = (
                    (F.relu(har_a[:, 1:16, :] - ceil_sub_a).square() * sub_m_a).sum() / sub_m_a.sum().clamp_min(1.0)
                    + (F.relu(har_b[:, 1:16, :] - ceil_sub_b).square() * sub_m_b).sum() / sub_m_b.sum().clamp_min(1.0)
                    + 0.15 * ((f_ab[:bs_a] * sub_m_a).sum() / sub_m_a.sum().clamp_min(1.0))
                )

                v_cont_100 = ((vg_all[:, :, 2:] > 0.70) & (vg_all[:, :, 1:-1] > 0.70) & (vg_all[:, :, :-2] > 0.70)).float()
                d2_nlm = nlm_all[:, :48, 2:] - 2.0 * nlm_all[:, :48, 1:-1] + nlm_all[:, :48, :-2]
                d2_har_sub = har_all[:real_n, 1:16, 2:] - 2.0 * har_all[:real_n, 1:16, 1:-1] + har_all[:real_n, 1:16, :-2]
                sub_m_mid = sub_m[:, :, 1:-1] * v_cont_100[:real_n]
                sub_mid_cnt = sub_m_mid.sum()
                l_d2_nlm = (d2_nlm.square() * v_cont_100).sum() / (v_cont_100.sum().clamp_min(1.0) * 48.0)
                l_d2_sub = ((d2_har_sub.square() * sub_m_mid).sum() / sub_mid_cnt.clamp_min(1.0)) * (sub_mid_cnt > 1.0).float()
                l_d2_100 = l_d2_nlm + 0.5 * l_d2_sub

                sf_loa = torch.stft(ya_fake, n_fft=2048, hop_length=240, win_length=2048, window=win_2048, center=True, return_complex=True)
                sf_lob = torch.stft(yb_fake_16, n_fft=2048, hop_length=160, win_length=2048, window=win_2048, center=True, return_complex=True)
                with torch.no_grad():
                    sr_loa = torch.stft(ya_24, n_fft=2048, hop_length=240, win_length=2048, window=win_2048, center=True, return_complex=True)
                    sr_lob = torch.stft(yb_16, n_fft=2048, hop_length=160, win_length=2048, window=win_2048, center=True, return_complex=True)
                    mr_loa = torch.log(torch.sqrt(sr_loa.real.square() + sr_loa.imag.square() + 1e-8).clamp_min(1e-5))[:, 1:52, :]
                    mr_lob = torch.log(torch.sqrt(sr_lob.real.square() + sr_lob.imag.square() + 1e-8).clamp_min(1e-5))[:, 1:78, :]
                    vg_ok_a = ((vg_all[:bs_a].detach() > 0.70) & (v_ab_100[:bs_a] > 0.70)).float()
                    vg_ok_b = ((vg_all[bs_a:real_n].detach() > 0.70) & (v_ab_100[bs_a:real_n] > 0.70)).float()
                    va_core_201 = (-F.max_pool1d(-vg_ok_a, kernel_size=9, stride=1, padding=4) > 0.5).float()
                    vb_core_201 = (-F.max_pool1d(-vg_ok_b, kernel_size=13, stride=1, padding=6) > 0.5).float()
                    va_core_199 = va_core_201[:, :, 1:-1]
                    vb_core_199 = vb_core_201[:, :, 1:-1]
                mf_loa = torch.log(torch.sqrt(sf_loa.real.square() + sf_loa.imag.square() + 1e-8).clamp_min(1e-5))[:, 1:52, :]
                mf_lob = torch.log(torch.sqrt(sf_lob.real.square() + sf_lob.imag.square() + 1e-8).clamp_min(1e-5))[:, 1:78, :]
                d2_loa = (mf_loa[:, :, 2:] - 2.0 * mf_loa[:, :, 1:-1] + mf_loa[:, :, :-2]) - (mr_loa[:, :, 2:] - 2.0 * mr_loa[:, :, 1:-1] + mr_loa[:, :, :-2])
                d2_lob = (mf_lob[:, :, 2:] - 2.0 * mf_lob[:, :, 1:-1] + mf_lob[:, :, :-2]) - (mr_lob[:, :, 2:] - 2.0 * mr_lob[:, :, 1:-1] + mr_lob[:, :, :-2])
                l_lo_a = (((mf_loa - mr_loa).abs() * va_core_201).sum() / (va_core_201.sum().clamp_min(1.0) * 51.0)) * (va_core_201.sum() > 1.0).float()
                l_lo_b = (((mf_lob - mr_lob).abs() * vb_core_201).sum() / (vb_core_201.sum().clamp_min(1.0) * 77.0)) * (vb_core_201.sum() > 1.0).float()
                l_d2_a = ((d2_loa.abs() * va_core_199).sum() / (va_core_199.sum().clamp_min(1.0) * 51.0)) * (va_core_199.sum() > 1.0).float()
                l_d2_b = ((d2_lob.abs() * vb_core_199).sum() / (vb_core_199.sum().clamp_min(1.0) * 77.0)) * (vb_core_199.sum() > 1.0).float()
                l_lo_comb = l_lo_a + 0.7 * l_lo_b + 0.15 * (l_d2_a + 0.7 * l_d2_b)

                # Guard 4-12 kHz spectral accuracy tightly (include fullband phonation clips at 0.5x + direct total-ratio term matching _band_4_12k_db!)
                ha_w = act_a_100 * (1.0 - 0.5 * is_phon_a.float()).unsqueeze(-1) * fb_ok_a.unsqueeze(-1)
                ha_cnt = ha_w.sum().clamp_min(1.0)
                ha_act = (ha_w.sum() > 1.0).float()
                m48_r, m48_f = mr_a[:, 171:341, :].mean(dim=1), mf_a[:, 171:341, :].mean(dim=1)
                m812_r, m812_f = mr_a[:, 341:512, :].mean(dim=1), mf_a[:, 341:512, :].mean(dim=1)
                l_hi_fr = (0.65 * ((m48_f - m48_r).abs() * ha_w).sum() + 0.35 * ((m812_f - m812_r).abs() * ha_w).sum()) / ha_cnt
                u_den = ha_w.sum(dim=1).clamp_min(1.0)
                l_hi_utt = (0.65 * ((((m48_f - m48_r) * ha_w).sum(dim=1) / u_den).abs() * (ha_w.sum(dim=1) > 1.0).float()).mean()
                            + 0.35 * ((((m812_f - m812_r) * ha_w).sum(dim=1) / u_den).abs() * (ha_w.sum(dim=1) > 1.0).float()).mean())
                # Direct FULL-UTTERANCE 4-12 kHz / total power-ratio alignment matching `val_t3_hi4_12k_abs_err_db` (exact eval formula, includes BOTH voiced & unvoiced fricatives!)
                pow_fa_all = sp_fa.real.square() + sp_fa.imag.square()
                pow_ra_all = sp_ra.real.square() + sp_ra.imag.square()
                rat_f_db = 10.0 * torch.log10((pow_fa_all[:, 171:, :].sum(dim=(1, 2)) + 1e-12) / (pow_fa_all.sum(dim=(1, 2)) + 1e-12))
                rat_r_db = 10.0 * torch.log10((pow_ra_all[:, 171:, :].sum(dim=(1, 2)) + 1e-12) / (pow_ra_all.sum(dim=(1, 2)) + 1e-12))
                utt_hi_w = ((~is_phon_a).float() * 1.0 + is_phon_a.float() * 0.4) * (ya_fr_rms.mean(dim=-1) > 0.006).float()
                l_hi_ratio = (((rat_f_db - rat_r_db).abs() * 0.25) * utt_hi_w).sum() / utt_hi_w.sum().clamp_min(1.0)
                l_hi4_12k_a = (0.35 * l_hi_fr + 0.30 * l_hi_utt) * ha_act + 0.80 * l_hi_ratio

                hb_cnt = act_b_100.sum().clamp_min(1.0)
                hb_act = (act_b_100.sum() > 1.0).float()
                mb_r, mb_f = mr_b[:, 256:474, :].mean(dim=1), mf_b[:, 256:474, :].mean(dim=1)
                l_hi4_7k_b = (((mb_f - mb_r).abs() * act_b_100).sum() / hb_cnt) * hb_act

                # Frozen Core 2.2 r3 anchor with 100% EXACT SAME-SPEAKER pairing (v3.4 on gen <-> v3.1 on gen_ref)!
                # Preserves voiced stops (aga/ogo/ugu), unvoiced releases (ata/apa/aka), and breathy/whispery RMS loudness
                # while keeping |LH|>0.15 free for D2_v23 native LH and #21 aspirated stops free for crisp VOT bursts!
                l_ref_anchor = l_lin24.new_zeros(())
                l_unv_cl_c = l_lin24.new_zeros(())
                elm_all = aux_all["exc_log_mag"]
                trans_50_p: torch.Tensor | None = None
                unv_cl_p_cnt = 0
                ref_anchor_scale = float(args.ref_anchor_scale) if spk_is_upgraded else 1.0

                if use_c and n_morph > 0 and nlm_c is not None and har_c is not None:
                    c0_m = real_n
                    idx_src = morph_host_idx if morph_host_idx is not None else (torch.arange(n_morph, device=device, dtype=torch.long) % bs_a)
                    with torch.no_grad():
                        rlm_s, rduc_s, rdus_s, rfc_s, rfs_s, rnlm_s, _ = gen_ref.predict_heads(
                            m_cat.index_select(0, idx_src), f0_cat.index_select(0, idx_src),
                            v_cat.index_select(0, idx_src), spk_all_v31.index_select(0, idx_src),
                            elm_all.index_select(0, idx_src),
                        )
                        ya_ref_base = _synth_from_heads_v5(
                            gen_ref, rlm_s, rduc_s, rdus_s, rfc_s, rfs_s, rnlm_s,
                            aux_all["exc_u_cos"].index_select(0, idx_src),
                            aux_all["exc_u_sin"].index_select(0, idx_src),
                            aux_all["n_wb"].index_select(0, idx_src),
                            yc_fake.shape[-1],
                        )
                        g_vals = torch.ones((n_morph,), device=device, dtype=torch.float32)
                        valid_g = torch.zeros((n_morph,), device=device, dtype=torch.bool)
                        for bi_g in range(n_morph):
                            si = int(idx_src[bi_g].item())
                            if not bool(is_phon_a[si].item()):
                                act_v = (v_all[si] > 0.5) & (ya_fr_rms[si] > 0.015)
                                if int(act_v.sum().item()) >= 12:
                                    ref_fr_rms = ya_ref_base[bi_g].view(t_cur, HOP_24K).pow(2).mean(dim=-1).sqrt()
                                    r_real = float(ya_fr_rms[si][act_v].pow(2).mean().sqrt().item())
                                    r_ref = float(ref_fr_rms[act_v].pow(2).mean().sqrt().item())
                                    if r_real >= 0.01 and r_ref >= 0.01:
                                        g_vals[bi_g] = max(0.93, min(1.07, r_real / r_ref))
                                        valid_g[bi_g] = True
                        if valid_g.any() and (not bool(valid_g.all())):
                            g_vals[~valid_g] = g_vals[valid_g].mean()

                        # Keep FULL m_cat[c0_m:...] on gen_ref (do NOT strip ASP_G from V5.0 gen_ref, which caused -20 dB breathy/whispery collapse!).
                        # V5.1's own architecture strictly guarantees ∂wav_har/∂ASP_G == 0.00 dB, while gen_ref preserves natural CA/RA/PR loudness!
                        rlm_m, rduc_m, rdus_m, rfc_m, rfs_m, rnlm_m, rvg_m = gen_ref.predict_heads(
                            m_cat[c0_m : c0_m + n_morph], f0_cat[c0_m : c0_m + n_morph],
                            v_cat[c0_m : c0_m + n_morph], spk_all_v31[c0_m : c0_m + n_morph],
                            elm_all[c0_m : c0_m + n_morph],
                        )
                        yc_ref_morph = _synth_from_heads_v5(
                            gen_ref, rlm_m, rduc_m, rdus_m, rfc_m, rfs_m, rnlm_m,
                            aux_all["exc_u_cos"][c0_m : c0_m + n_morph],
                            aux_all["exc_u_sin"][c0_m : c0_m + n_morph],
                            aux_all["n_wb"][c0_m : c0_m + n_morph],
                            yc_fake.shape[-1],
                        )
                        g_eff = torch.where(morph_clean_mask > 0.5, g_vals, torch.ones_like(g_vals))
                        pr_m_pa = 0.5 * (m_cat[c0_m : c0_m + n_morph, :, IDX["PR"]].clamp(-1.0, 1.0) + 1.0) * 1600.0
                        sp_m_100 = (_up100(pr_m_pa) > 64.0).float()
                        log_g = torch.log(g_eff).view(n_morph, 1, 1)
                        rlm_m_cal = (rlm_m + log_g * sp_m_100).clamp(-11.5, 4.5)
                        rnlm_m_cal = (rnlm_m + log_g * sp_m_100).clamp(-11.5, 4.5)
                        yc_ref_morph_cal = (yc_ref_morph * g_eff.view(n_morph, 1)).clamp(-1.0, 1.0)
                    rvg_m_f = (rvg_m > 0.05).float()
                    l_ref_morph = (
                        1.2 * F.smooth_l1_loss(nlm_c[:n_morph], rnlm_m_cal, beta=0.25)
                        + 1.3 * ((F.smooth_l1_loss(har_c[:n_morph], rlm_m_cal, beta=0.25, reduction="none") * rvg_m_f).sum() / (rvg_m_f.sum().clamp_min(1.0) * 513.0))
                        + 2.0 * mel_24k_fn(yc_fake[:n_morph], yc_ref_morph_cal)
                    )
                    l_ref_anchor = l_ref_anchor + ref_anchor_scale * l_ref_morph

                if use_c and bs_c > n_morph and nlm_c is not None and har_c is not None:
                    c0_p = real_n + n_morph
                    vc_p = v_cat[c0_p:]
                    m_p = m_cat[c0_p:]
                    pr_p_pa = 0.5 * (m_p[..., IDX["PR"]].clamp(-1.0, 1.0) + 1.0) * 1600.0
                    oral_vel = torch.zeros_like(vc_p)
                    oral_vel[:, 1:] = (m_p[:, 1:, :16] - m_p[:, :-1, :16]).abs().mean(dim=-1)
                    on_50 = torch.zeros_like(vc_p); on_50[:, 1:] = ((vc_p[:, 1:] > 0.5) & (vc_p[:, :-1] < 0.5)).float()
                    on_p1 = torch.zeros_like(vc_p); on_p1[:, 2:] = on_50[:, 1:-1]
                    off_50 = torch.zeros_like(vc_p); off_50[:, :-1] = ((vc_p[:, :-1] > 0.5) & (vc_p[:, 1:] < 0.5)).float()
                    trans_50_p = ((vc_p < 0.5) | (on_50 > 0.5) | (on_p1 > 0.5) | (off_50 > 0.5)).float()
                    # Detect ALL physical voiced oral constrictions (velar/alveolar/labial stops even when PR is 650-900 Pa, e.g. rounded oɡo/uɡu!)
                    vstop_50_p = (
                        (vc_p >= 0.5) & (trans_50_p < 0.5)
                        & (
                            (pr_p_pa < 650.0)
                            | (oral_vel > 0.08)
                            | (
                                (pr_p_pa < 900.0)
                                & (
                                    (m_p[..., IDX["TCY"]] > 0.05)
                                    | (m_p[..., IDX["TTX"]] > 0.15)
                                    | (m_p[..., IDX["LD"]] < -0.20)
                                )
                            )
                        )
                    ).float()
                    sil_p_50 = ((pr_p_pa < 60.0) & (vc_p < 0.5)).float()
                    on_pair_50 = ((on_50 > 0.5) | (on_p1 > 0.5)).float()

                    unv_cl_p_50 = unv_cl_p_50_mask.float() if unv_cl_p_50_mask is not None else torch.zeros_like(vc_p)
                    unv_cl_p_cnt = int(unv_cl_p_50.sum().item())
                    unv_cl_p_100 = F.pad(unv_cl_p_50.repeat_interleave(2, dim=1).unsqueeze(1), (0, 1), mode="replicate")
                    # V5.1 (#21 aligned): shrink closure interior by >= 2 frames (20 ms) from release edge & drop right-edge -7.0 clamp!
                    unv_cl_main_100 = _erode_closure_right_100hz(unv_cl_p_100, margin_frames=args.closure_right_guard)
                    unv_cl_eroded_100 = (1.0 - F.max_pool1d(1.0 - unv_cl_main_100, kernel_size=3, stride=1, padding=1)).clamp(0.0, 1.0)

                    with torch.no_grad():
                        rlm_p, rduc_p, rdus_p, rfc_p, rfs_p, rnlm_p, rvg_p = gen_ref.predict_heads(
                            m_cat[c0_p:], f0_cat[c0_p:], v_cat[c0_p:], spk_all_v31[c0_p:], elm_all[c0_p:],
                        )
                        rnlm_p_clean = rnlm_p.clone()
                        rnlm_lo = rnlm_p_clean[:, :22, :]
                        rnlm_lo = torch.where(unv_cl_main_100 > 0.5, torch.minimum(rnlm_lo, rnlm_lo.new_full((), -8.6)), rnlm_lo)
                        rnlm_p_clean[:, :22, :] = rnlm_lo
                        yc_ref_phys_clean = _synth_from_heads_v5(
                            gen_ref, rlm_p, rduc_p, rdus_p, rfc_p, rfs_p, rnlm_p_clean,
                            aux_all["exc_u_cos"][c0_p:], aux_all["exc_u_sin"][c0_p:], aux_all["n_wb"][c0_p:],
                            yc_fake.shape[-1],
                        )

                    trans_act_no_cl_50 = ((trans_50_p > 0.5) & (sil_p_50 < 0.5) & (unv_cl_p_50 < 0.5)).float()
                    trans_act_all_50 = ((trans_50_p > 0.5) & (sil_p_50 < 0.5)).float()
                    steady_50_p = ((vc_p >= 0.5) & (trans_50_p < 0.5) & (vstop_50_p < 0.5)).float()
                    trans_no_cl_100 = F.pad(trans_act_no_cl_50.repeat_interleave(2, dim=1).unsqueeze(1), (0, 1), mode="replicate")
                    trans_all_100 = F.pad(trans_act_all_50.repeat_interleave(2, dim=1).unsqueeze(1), (0, 1), mode="replicate")
                    on_pair_100 = F.pad(on_pair_50.repeat_interleave(2, dim=1).unsqueeze(1), (0, 1), mode="replicate")
                    vstop_100 = F.pad(vstop_50_p.repeat_interleave(2, dim=1).unsqueeze(1), (0, 1), mode="replicate")
                    steady_100 = F.pad(steady_50_p.repeat_interleave(2, dim=1).unsqueeze(1), (0, 1), mode="replicate")
                    tv_no_cl_100 = (trans_no_cl_100 + 0.8 * vstop_100).clamp_max(1.0)
                    tv_all_100 = (trans_all_100 + 0.8 * vstop_100).clamp_max(1.0)

                    f0_cp_100 = _up100(f0_cat[c0_p:])
                    v_cp_100 = _up100(vc_p)
                    dp_cp_100 = _up100((m_p[..., IDX["DP"]] + 1.0) * 0.5)
                    sf_cp = ((v_cp_100 > 0.70) & (f0_cp_100 >= 105.0) & (dp_cp_100 < 0.15)).float()
                    sub_m_cp = torch.sigmoid((0.50 * f0_cp_100 - f_sub_bins) / 6.0) * sf_cp
                    rvg_p_f = (rvg_p > 0.05).float()

                    # Do NOT anchor gen_ref on D2_v23 |LH| > 0.15 clips (old Core 2.2 gen_ref has ~0 native LH response!)
                    # Also do NOT anchor nlm on aspirated stop frames (ASP_G_phys > 0.12) so gen_ref never dampens pʰ/tʰ/kʰ bursts!
                    lh_neutral_50 = (m_p[..., IDX["LH"]].abs() <= 0.15).float()
                    lh_neutral_100 = F.pad(lh_neutral_50.repeat_interleave(2, dim=1).unsqueeze(1), (0, 1), mode="replicate")
                    non_asp_50 = (0.5 * (m_p[..., IDX["ASP_G"]].clamp(-1.0, 1.0) + 1.0) <= 0.12).float()
                    non_asp_100 = F.pad(non_asp_50.repeat_interleave(2, dim=1).unsqueeze(1), (0, 1), mode="replicate")
                    wh_tv = (tv_no_cl_100 * rvg_p_f * lh_neutral_100).expand(-1, 513, -1).clone()
                    wh_tv[:, :43, :] *= (1.0 + 2.0 * on_pair_100)
                    wh_tv[:, 21:107, :] *= (1.5 + 1.0 * vstop_100)  # Emphasize 500-2500 Hz stop burst/formant transition clarity (oɡo/uɡu/aɡa/ata/akʰa)
                    wh_tv[:, 1:16, :] *= (1.0 - sub_m_cp)
                    wh_tv_sum = wh_tv.sum()
                    tv_all_lh = tv_all_100 * lh_neutral_100 * non_asp_100
                    tv_all_sum = tv_all_lh.sum()
                    l_ref_trans_har = ((F.smooth_l1_loss(har_c[n_morph:], rlm_p, beta=0.25, reduction="none") * wh_tv).sum() / wh_tv_sum.clamp_min(1.0)) * (wh_tv_sum > 1.0).float()
                    l_ref_trans_nlm = ((F.smooth_l1_loss(nlm_c[n_morph:], rnlm_p_clean, beta=0.25, reduction="none") * tv_all_lh).sum() / (tv_all_sum.clamp_min(1.0) * 513.0)) * (tv_all_sum > 1.0).float()
                    ph_diff = (
                        F.smooth_l1_loss(aux_all["d_u_cos"][c0_p:], rduc_p, beta=0.25, reduction="none")
                        + F.smooth_l1_loss(aux_all["d_u_sin"][c0_p:], rdus_p, beta=0.25, reduction="none")
                        + F.smooth_l1_loss(aux_all["f_cos"][c0_p:], rfc_p, beta=0.25, reduction="none")
                        + F.smooth_l1_loss(aux_all["f_sin"][c0_p:], rfs_p, beta=0.25, reduction="none")
                    )
                    l_ref_trans_phase = ((ph_diff * wh_tv).sum() / wh_tv_sum.clamp_min(1.0)) * (wh_tv_sum > 1.0).float()
                    wh_st = (steady_100 * rvg_p_f * lh_neutral_100).expand(-1, 513, -1).clone()
                    wh_st[:, 1:16, :] *= (1.0 - sub_m_cp)
                    wh_st_sum = wh_st.sum()
                    st_lh = steady_100 * lh_neutral_100 * non_asp_100
                    st_sum = st_lh.sum()
                    l_ref_st_har = ((F.smooth_l1_loss(har_c[n_morph:], rlm_p, beta=0.25, reduction="none") * wh_st).sum() / wh_st_sum.clamp_min(1.0)) * (wh_st_sum > 1.0).float()
                    l_ref_st_nlm = ((F.smooth_l1_loss(nlm_c[n_morph:], rnlm_p_clean, beta=0.25, reduction="none") * st_lh).sum() / (st_sum.clamp_min(1.0) * 513.0)) * (st_sum > 1.0).float()

                    no_lh_clip_mask = (lh_neutral_50.mean(dim=-1) > 0.85) & (non_asp_50.mean(dim=-1) > 0.98)
                    if bool(no_lh_clip_mask.any()):
                        idx_nolh = torch.nonzero(no_lh_clip_mask, as_tuple=False).squeeze(-1)
                        l_ref_phys_mel = mel_24k_fn(yc_fake[n_morph:].index_select(0, idx_nolh), yc_ref_phys_clean.index_select(0, idx_nolh))
                    else:
                        l_ref_phys_mel = l_lin24.new_zeros(())

                    l_ref_anchor = l_ref_anchor + ref_anchor_scale * (
                        4.5 * l_ref_trans_har + 3.0 * l_ref_trans_nlm + 0.8 * l_ref_trans_phase
                        + 0.4 * l_ref_st_har + 0.4 * l_ref_st_nlm + 1.8 * l_ref_phys_mel
                    )

                    cl_main_cnt = unv_cl_main_100.sum()
                    cl_eroded_cnt = unv_cl_eroded_100.sum()
                    if float(cl_main_cnt.item()) > 0.5:
                        sp_fc_10 = torch.stft(yc_fake[n_morph:], n_fft=512, hop_length=240, win_length=240, window=win_240_norm, center=True, return_complex=True)
                        mf_c_10 = torch.log(torch.sqrt(sp_fc_10.real.square() + sp_fc_10.imag.square() + 1e-8).clamp_min(1e-5))
                        l_cl_c_nlm = ((_huber_pos(nlm_c[n_morph:, :22, :] + 8.5) * unv_cl_main_100).sum() / (cl_main_cnt.clamp_min(1.0) * 22.0)) * (cl_main_cnt > 0.5).float()
                        l_cl_c_har = ((_huber_pos(har_c[n_morph:, 1:22, :] + 6.5) * unv_cl_main_100).sum() / (cl_main_cnt.clamp_min(1.0) * 21.0)) * (cl_main_cnt > 0.5).float()
                        l_cl_c_mf = ((_huber_pos(mf_c_10[:, 1:11, :] + 3.55) * unv_cl_eroded_100).sum() / (cl_eroded_cnt.clamp_min(1.0) * 10.0)) * (cl_eroded_cnt > 0.5).float()
                        l_unv_cl_c = 2.2 * l_cl_c_nlm + 0.45 * l_cl_c_mf + 0.30 * l_cl_c_har

                la_hit = int(unv_cl_a_100.sum().item())
                lb_hit = int(unv_cl_b_100.sum().item())
                lane_a_cl_hits_total += la_hit
                lane_b_cl_hits_total += lb_hit
                unv_cl_hits_total += int(unv_cl_p_cnt + la_hit + lb_hit)

                l_unv_cl_all = 0.85 * l_unv_cl_c + l_unv_cl_ab

                loss_g = (
                    45.0 * loss_mel24
                    + 35.0 * loss_mel16
                    + 4.5 * loss_spk
                    + 4.5 * l_lin24
                    + 2.5 * l_lin16
                    + 1.5 * l_env24
                    + 0.75 * l_env16
                    + 8.0 * l_dc
                    + 1.8 * l_obs
                    + 4.0 * l_sil_wav
                    + 2.0 * l_sil_nlm
                    + float(args.clean_noise_weight) * l_v32_noise
                    + l_v32_clean_c
                    + float(args.hi4_12k_weight) * l_hi4_12k_a
                    + 0.55 * l_hi4_7k_b
                    + 1.3 * l_subf0_har
                    + 0.30 * l_d2_100
                    + 1.0 * l_lo_comb
                    + l_active_rms
                    + l_unv_cl_all
                    + l_ref_anchor
                    + float(args.valley_weight) * l_valley_24
                    + float(args.tilt_weight) * l_tilt_24
                    + float(args.lf_coh_weight) * l_lf_coh_24
                    + float(args.asp_cal_weight) * l_asp_cal
                    + float(args.nlm_smooth_weight) * l_nlm_sm
                )

                if args.w_every > 0 and ((step + 1) % args.w_every == 0):
                    nwa = min(4, bs_a)
                    nwb = min(4, bs_b)
                    w_real_mix = torch.cat([ya_16_real[:nwa], yb_16[:nwb]], dim=0)
                    w_fake_mix = torch.cat([ya_fake_16_unhook[:nwa], yb_fake_16_unhook[:nwb]], dim=0)
                    ok_w = w_real_mix.pow(2).mean(dim=-1) > 1e-6
                    if ok_w.any():
                        idx_w = torch.nonzero(ok_w, as_tuple=False).squeeze(-1)
                        with torch.no_grad():
                            w25_r = _diff_wavlm25(wavlm, w_real_mix.index_select(0, idx_w))
                            w6_r = F.layer_norm(w25_r[:, 6].float(), (1024,)) * 0.25
                            w24_r = w25_r[:, 24].float()
                        w25_f = _diff_wavlm25(wavlm, w_fake_mix.index_select(0, idx_w))
                        w6_f = F.layer_norm(w25_f[:, 6].float(), (1024,)) * 0.25
                        w24_f = w25_f[:, 24].float()
                        l_w6 = (1.0 - F.cosine_similarity(w6_f, w6_r, dim=-1)).mean()
                        l_w24 = (1.0 - F.cosine_similarity(w24_f, w24_r, dim=-1)).mean()
                        loss_g = loss_g + 9.5 * l_w6 + 10.0 * l_w24

                if use_gan:
                    for p in disc_params:
                        p.requires_grad_(False)
                    ya_24_g = ya_24[:gan_a]
                    yb_16_g = lowpass_16k_matched(yb_16[:gan_b])
                    yc_gan = (
                        yc_fake[n_morph:].index_select(0, no_cl_phys_idx)
                        if (yc_fake is not None and bs_c > n_morph and no_cl_phys_idx is not None and no_cl_phys_idx.numel() > 0)
                        else None
                    )
                    fake_24_g = torch.cat([ya_fake_unhook[:gan_a], yc_gan], dim=0) if yc_gan is not None else ya_fake_unhook[:gan_a]
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16_bb):
                        with torch.no_grad():
                            rf_mpd_a = [[f.float() for f in d(ya_24_g.unsqueeze(1))[1]] for d in mpd_24k.discs]
                            rf_mrd_a = [[f.float() for f in d(ya_24_g)[1]] for d in mrd_24k.discs]
                            rf_mrd16_b = [[f.float() for f in d(yb_16_g)[1]] for d in mrd_16k.discs]
                        f_mpd_g, ff_mpd_g = zip(*[d(fake_24_g.unsqueeze(1)) for d in mpd_24k.discs])
                        f_mrd24_g, ff_mrd24_g = zip(*[d(fake_24_g) for d in mrd_24k.discs])
                        f_mrd16_b, ff_mrd16_b = zip(*[d(yb_fake_16_unhook[:gan_b]) for d in mrd_16k.discs])

                    l_adv_24 = lsgan_g_loss([t.float() for t in f_mpd_g]) + lsgan_g_loss([t.float() for t in f_mrd24_g])
                    ff_mpd_a = [[t[:gan_a].float() for t in sub] for sub in ff_mpd_g]
                    ff_mrd_a = [[t[:gan_a].float() for t in sub] for sub in ff_mrd24_g]
                    l_fm_a = feat_match_loss(rf_mpd_a, ff_mpd_a) + feat_match_loss(rf_mrd_a, ff_mrd_a)
                    l_adv_b = lsgan_g_loss([t.float() for t in f_mrd16_b])
                    l_fm_b = feat_match_loss(rf_mrd16_b, [[t.float() for t in sub] for sub in ff_mrd16_b])
                    l_adv_g_step = l_adv_24 + 0.7 * l_adv_b
                    loss_g = loss_g + l_adv_24 + 2.0 * l_fm_a + 0.7 * (l_adv_b + 2.0 * l_fm_b)

                    if args.vc_every > 0 and (step % args.vc_every == 0) and bs_a >= 4:
                        n_vc = min(int(args.vc_pairs), bs_a)
                        shift = (step % (bs_a - 1)) + 1
                        src_idx = torch.arange(n_vc, device=device)
                        tgt_idx = (src_idx + shift) % bs_a
                        with torch.no_grad():
                            m_vc = m_all.index_select(0, src_idx)
                            f0_src = f0_all.index_select(0, src_idx)
                            v_vc = v_all.index_select(0, src_idx)
                            f0_tgt = f0_all.index_select(0, tgt_idx)
                            v_tgt = v_all.index_select(0, tgt_idx)
                            spk_vc = spk_all.index_select(0, tgt_idx)
                            f0_vc = f0_src.clone()
                            for vi in range(n_vc):
                                sv = f0_src[vi][v_vc[vi] > 0.5]
                                tv = f0_tgt[vi][v_tgt[vi] > 0.5]
                                if sv.numel() >= 8 and tv.numel() >= 8:
                                    ratio = max(0.62, min(1.65, float(torch.median(tv) / torch.median(sv).clamp_min(40.0))))
                                    f0_vc[vi] = (f0_src[vi] * ratio).clamp(20.0, 1200.0)
                            w24_vc_src = _diff_wavlm25(wavlm, ya_16_real.index_select(0, src_idx))[:, 24].float()

                        y_vc_24, _ = _forward_v51_with_exc(gen, m_vc, f0_vc, v_vc, spk_vc, use_bf16=use_bf16_bb)
                        y_vc_24 = y_vc_24.float()
                        y_vc_16 = resample_24k_to_16k_torch(y_vc_24)
                        with torch.amp.autocast("cuda", dtype=torch.bfloat16) if device.type == "cuda" else torch.amp.autocast("cpu", enabled=False):
                            e_vc = _extract_speaker_emb_torch(spk_model, y_vc_16)
                        v_vc_ok = (v_vc.mean(dim=-1) > 0.15).float()
                        cos_vc_spk = (e_vc.float() * F.normalize(spk_vc, p=2, dim=-1)).sum(-1)
                        l_vc_spk = ((1.0 - cos_vc_spk) * v_vc_ok).sum() / v_vc_ok.sum().clamp_min(1.0)
                        w24_vc_hat = _diff_wavlm25(wavlm, y_vc_16)[:, 24].float()
                        l_vc_l24 = (1.0 - F.cosine_similarity(w24_vc_hat, w24_vc_src, dim=-1)).mean()
                        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16_bb):
                            fp_vc = [d(y_vc_24.unsqueeze(1))[0] for d in mpd_24k.discs]
                            fs_vc = [d(y_vc_24)[0] for d in mrd_24k.discs]
                        l_vc_adv = lsgan_g_loss([t.float() for t in fp_vc]) + lsgan_g_loss([t.float() for t in fs_vc])
                        l_vc_spk_step = l_vc_spk
                        l_vc_l24_step = l_vc_l24
                        loss_g = loss_g + 3.5 * l_vc_spk + 4.5 * l_vc_l24 + 0.25 * l_vc_adv

                if yc_fake_16 is not None and yc_fake is not None:
                    mc = m_all[real_n:]
                    f0c = f0_all[real_n:]
                    vc = v_all[real_n:]
                    vt_c = torch.ones((mc.shape[0], mc.shape[1]), dtype=torch.bool, device=device)
                    pr_c_pa = 0.5 * (mc[..., IDX["PR"]].clamp(-1.0, 1.0) + 1.0) * 1600.0
                    sil_c_50 = ((pr_c_pa < 60.0) & (vc < 0.5)).float()
                    sil_c_24k = sil_c_50.unsqueeze(-1).expand(-1, -1, HOP_24K).reshape(bs_c, t_cur * HOP_24K)
                    sc_cnt = sil_c_24k.sum()
                    l_sil_c = ((yc_fake.abs() * sil_c_24k).sum() / sc_cnt.clamp_min(1.0)) * (sc_cnt > 32.0).float()

                    sil_c_100 = _up100(sil_c_50)
                    sc_100_cnt = sil_c_100.sum()
                    l_sil_c_nlm = (
                        ((F.relu(nlm_c + 9.5) * sil_c_100).sum() / (sc_100_cnt.clamp_min(1.0) * 513.0)) * (sc_100_cnt > 1.0).float()
                        if nlm_c is not None else l_sil_c.new_zeros(())
                    )
                    loss_g = loss_g + 2.0 * l_sil_c + 2.0 * l_sil_c_nlm

                    use_cyc = use_gan and (int(args.cyc_every) > 0) and (step % int(args.cyc_every) == 0)
                    if use_cyc:
                        cyc_mask = (1.0 - sil_c_50).unsqueeze(-1).expand(-1, -1, 33).clone()
                        asp_inactive = mc[..., IDX["ASP_G"]] <= -0.9995
                        cyc_mask[..., IDX["ASP_TILT"]] *= (~asp_inactive).float()
                        if n_morph > 0 and morph_cyc_mask33 is not None:
                            cyc_mask[:n_morph] *= morph_cyc_mask33.unsqueeze(1)
                            if n_morph < bs_c:
                                cyc_mask[n_morph:, :, IDX["DP"]] = 0.0
                                cyc_mask[n_morph:, :, IDX["SHIM"]] = 0.0
                        else:
                            cyc_mask[:, :, IDX["DP"]] = 0.0
                            cyc_mask[:, :, IDX["SHIM"]] = 0.0
                        if n_morph < bs_c:
                            vc_p_cyc = vc[n_morph:]
                            steady_v_p = ((vc_p_cyc > 0.5) & (trans_50_p < 0.5)).float() if (trans_50_p is not None and trans_50_p.shape == vc_p_cyc.shape) else (vc_p_cyc > 0.5).float()
                            if unv_cl_p_50_mask is not None:
                                dil_cl = F.max_pool1d(unv_cl_p_50_mask.float().unsqueeze(1), kernel_size=7, stride=1, padding=3).squeeze(1) > 0.5
                                steady_v_p = steady_v_p * (~dil_cl).float()
                            cyc_mask[n_morph:] *= steady_v_p.unsqueeze(-1)

                        a165_c = _diff_ac165_only(ac_fe, yc_fake_16)
                        p4_c = compute_pitch_cues_torch(yc_fake_16.detach(), f0c, vc > 0.5)
                        with torch.amp.autocast("cuda", dtype=torch.bfloat16) if device.type == "cuda" else torch.amp.autocast("cpu", enabled=False):
                            m33_rec_c, _ = t3_student(a165_c, p4_c, vt_c)
                        w_cyc_eff = cyc_w * cyc_mask
                        l_cyc_c = (F.smooth_l1_loss(m33_rec_c.float(), mc, beta=0.1, reduction="none") * w_cyc_eff).sum() / w_cyc_eff.sum().clamp_min(1.0)
                        l_cyc_c_step = l_cyc_c
                        loss_g = loss_g + float(args.cycle_weight) * l_cyc_c

                if bool(torch.isfinite(loss_g)):
                    loss_g.backward()
                    torch.nn.utils.clip_grad_norm_(gen_params_list, 5.0)
                    opt_g.step()
                    with torch.no_grad():
                        decay = 0.996 if (args.resume_fresh_lr and start_step > 0) else (0.995 if step < 1500 else 0.999)
                        torch._foreach_lerp_(ema_params_list, gen_params_list, 1.0 - decay)
                    acc["mel24"] += loss_mel24.detach()
                    acc["mel16"] += loss_mel16.detach()
                    acc["env24"] += l_env24.detach()
                    acc["sil"] += (l_sil_wav + l_sil_nlm).detach()
                    acc["lin24"] += l_lin24.detach()
                    acc["v32"] += l_v32_noise.detach()
                    acc["hi_a"] += l_hi4_12k_a.detach()
                    acc["unv_cl"] += l_unv_cl_all.detach()
                    acc["rms_a"] += l_active_rms.detach()
                    acc["valley"] += l_valley_24.detach()
                    acc["tilt"] += l_tilt_24.detach()
                    acc["lf_coh"] += l_lf_coh_24.detach()
                    acc["nlm_sm"] += l_nlm_sm.detach()
                    cnt_mel += 1
                    if l_asp_step is not None and torch.isfinite(l_asp_step):
                        acc["asp_cal"] += l_asp_step
                        cnt_asp += 1
                    if l_w6 is not None and l_w24 is not None and torch.isfinite(l_w6) and torch.isfinite(l_w24):
                        acc["w6"] += l_w6.detach(); acc["w24"] += l_w24.detach(); cnt_w += 1
                    if l_adv_g_step is not None and torch.isfinite(l_adv_g_step):
                        acc["gang"] += l_adv_g_step.detach()
                        if loss_d_val is not None:
                            acc["d"] += loss_d_val
                        cnt_gan += 1
                    if l_cyc_c_step is not None and torch.isfinite(l_cyc_c_step):
                        acc["cyc"] += l_cyc_c_step.detach(); cnt_cyc += 1
                    if l_vc_spk_step is not None and l_vc_l24_step is not None and torch.isfinite(l_vc_spk_step) and torch.isfinite(l_vc_l24_step):
                        acc["vc_spk"] += l_vc_spk_step.detach(); acc["vc_l24"] += l_vc_l24_step.detach(); cnt_vc += 1
                    oom_streak = 0
                else:
                    opt_g.zero_grad(set_to_none=True)
                    if step < total_steps and (step % (4 if args.smoke else 50) != 0) and (step % args.eval_every != 0):
                        continue
            except torch.cuda.OutOfMemoryError:
                oom_streak += 1
                opt_g.zero_grad(set_to_none=True)
                opt_d.zero_grad(set_to_none=True)
                if device.type == "cuda":
                    torch.cuda.empty_cache()
                print(f"[T4_v23_V51 WARN] CUDA OOM at step {step} (streak={oom_streak}), skipped.", flush=True)
                if oom_streak > 5:
                    raise
                if step < total_steps and (step % (4 if args.smoke else 50) != 0) and (step % args.eval_every != 0):
                    continue

            log_every = 4 if args.smoke else 50
            wavs_per_step = bs_a + bs_b + (bs_c / max(1, args.lane_c_every)) + (args.vc_pairs / max(1, args.vc_every) if use_gan else 0.0)
            if step % log_every == 0 or step == total_steps:
                elapsed = max(1e-3, time.perf_counter() - t_start)
                steps_per_sec = rel_step / elapsed
                eta_min = ((total_steps - step) / max(steps_per_sec, 1e-6)) / 60.0
                vram_gb = round(torch.cuda.max_memory_allocated(device) / (1024**3), 2) if device.type == "cuda" else 0.0
                row: dict[str, Any] = {
                    "step": step,
                    "lr": lr_base,
                    "mel_24k": round(float(acc["mel24"] / max(1, cnt_mel)), 5),
                    "mel_16k": round(float(acc["mel16"] / max(1, cnt_mel)), 5),
                    "valley_24k": round(float(acc["valley"] / max(1, cnt_mel)), 5),
                    "tilt_24k": round(float(acc["tilt"] / max(1, cnt_mel)), 5),
                    "lf_coh_24k": round(float(acc["lf_coh"] / max(1, cnt_mel)), 5),
                    "nlm_sm": round(float(acc["nlm_sm"] / max(1, cnt_mel)), 5),
                    "unv_cl_loss": round(float(acc["unv_cl"] / max(1, cnt_mel)), 5),
                    "v32_noise": round(float(acc["v32"] / max(1, cnt_mel)), 5),
                    "steps_per_sec": round(steps_per_sec, 3),
                    "samples_per_sec": round(steps_per_sec * wavs_per_step, 2),
                    "vram_gb": vram_gb,
                    "time": time.time(),
                }
                if cnt_asp > 0:
                    row["asp_cal_loss"] = round(float(acc["asp_cal"] / cnt_asp), 4)
                if cnt_w > 0:
                    row["w24_loss"] = round(float(acc["w24"] / cnt_w), 4)
                    row["w6_loss"] = round(float(acc["w6"] / cnt_w), 4)
                if cnt_gan > 0:
                    row["gan_g"] = round(float(acc["gang"] / cnt_gan), 4)
                    row["gan_d"] = round(float(acc["d"] / cnt_gan), 4)
                if cnt_cyc > 0:
                    row["cycle_m33"] = round(float(acc["cyc"] / cnt_cyc), 4)

                eval_row_written = False
                if step % args.eval_every == 0 or step == total_steps:
                    val_m, voqs_m = _run_full_eval(val0_max_cb)
                    last_val = val_m
                    last_voqs = voqs_m
                    v_sc = float(val_m["val_score_v23"])
                    is_best = False
                    if val_m.get("gate_pass"):
                        if (not best_gate_found) or (v_sc < best_gate_score):
                            best_gate_found = True
                            best_gate_score = v_sc
                            best_any_score = min(best_any_score, v_sc)
                            is_best = True
                    elif (not best_gate_found) and (v_sc < best_any_score):
                        best_any_score = v_sc
                        is_best = True
                    if is_best:
                        best_metrics = dict(val_m)

                    ck_payload = {
                        "step": step,
                        "arch_config": gen.get_arch_config(),
                        "nsf_params": gen.glottis_nsf.get_nsf_params(),
                        "best_gate_found": best_gate_found,
                        "best_gate_score": best_gate_score,
                        "best_any_score": best_any_score,
                        "best_metrics": best_metrics,
                        "step0_baseline": step0_baseline,
                        "val0_max_cb": val0_max_cb,
                        "unv_cl_hits_total": int(unv_cl_hits_total),
                        "t3cl_hits_total": int(t3cl_hits_total),
                        "lane_a_cl_hits_total": int(lane_a_cl_hits_total),
                        "lane_b_cl_hits_total": int(lane_b_cl_hits_total),
                        "gen": gen.state_dict(),
                        "gen_ema": gen_ema.state_dict(),
                        "mpd_24k": mpd_24k.state_dict(),
                        "mrd_24k": mrd_24k.state_dict(),
                        "mrd_16k": mrd_16k.state_dict(),
                        "opt_g": opt_g.state_dict(),
                        "opt_d": opt_d.state_dict(),
                        **val_m,
                        "voqs_audit": voqs_m,
                    }
                    _atomic_torch_save(ckpt_dir / "latest.pt", ck_payload)
                    if is_best:
                        _atomic_torch_save(ckpt_dir / "best.pt", ck_payload)
                    _append_jsonl_strict(metrics_path, {**row, **val_m, "voqs_audit": voqs_m})
                    eval_row_written = True
                    print(
                        f"[T4_v23_V51 step {step}/{total_steps}] sp_mel={val_m['val_stu_mel_24k']:.4f} "
                        f"hi4={val_m.get('val_t3_hi4_12k_abs_err_db', 0):.2f}dB "
                        f"| sing_mel={val_m['sing_mel_24k']:.4f} xclip={val_m['sing_spk_cos_xclip']:.3f} "
                        f"pvr410={val_m.get('sing_hi300_pvr_4p5_10k_pred', 0):.1f}/{val_m.get('sing_hi300_pvr_4p5_10k_gt', 0):.1f} "
                        f"| asp_drift240={val_m['asp_single_har_drift_db']:.4f}dB asp_drift496={val_m['asp_soprano_har_drift_db']:.4f}dB "
                        f"| apha={val_m.get('t2_apha_c22_p', 0):.3f} cl_v={val_m['t2_closure_voicing_db']:.1f}dB gate={val_m['gate_pass']} best={is_best}",
                        flush=True,
                    )
                else:
                    print(
                        f"[T4_v23_V51 step {step}/{total_steps}] mel24={row['mel_24k']:.4f} valy={row['valley_24k']:.4f} "
                        f"sm={row['nlm_sm']:.4f} asp={row.get('asp_cal_loss', 0):.4f} "
                        f"| {steps_per_sec:.2f} it/s vram={vram_gb:.2f}GB eta={eta_min:.1f}m",
                        flush=True,
                    )

                if not eval_row_written:
                    _append_jsonl_strict(metrics_path, row)

                _write_v51_progress(
                    ckpt_dir, status="running", step=step, total_steps=total_steps, lr=lr_base,
                    samples_per_sec=steps_per_sec * wavs_per_step, eta_minutes=0.0 if step == total_steps else eta_min,
                    best_ckpt=best_ckpt_name,
                    counters={
                        "unv_cl_hits": int(unv_cl_hits_total),
                        "t3cl_hits": int(t3cl_hits_total),
                        "lane_a_cl_hits": int(lane_a_cl_hits_total),
                        "lane_b_cl_hits": int(lane_b_cl_hits_total),
                    },
                    metrics={**row, **last_val},
                    voqs_audit=last_voqs or None,
                )
                for k in acc:
                    acc[k].zero_()
                cnt_mel = cnt_w = cnt_vc = cnt_gan = cnt_cyc = cnt_asp = 0
    finally:
        prefetcher.close()

    best_pt_p = ckpt_dir / "best.pt"
    if not best_pt_p.is_file():
        raise FileNotFoundError(f"Missing best.pt checkpoint before ONNX export: {best_pt_p}")

    spk_female_for_verify = t2_probe.spk_female.copy()
    del (
        gen, gen_ema, gen_ref, mpd_24k, mrd_24k, mrd_16k,
        wavlm, t3_student, c1_teacher, c1_student, spk_model,
        opt_g, opt_d, lane_a, lane_b, val_a, val_sing_a, phys_pool,
        gen_params_list, ema_params_list, disc_params, t2_probe,
    )
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    onnx_info = export_vocoder(best_pt_p, ckpt_dir, use_ema=True)
    lh0_info = _verify_v51_lh0_and_wideband(best_pt_p, ckpt_dir, spk_female=spk_female_for_verify)
    _assert_clean_isolation()

    # Copy verified staging ONNX + sidecar JSON ONLY to staging_core23 (never engine/model_bundle/)
    staging_dir = Path(args.staging_dir)
    staging_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(ckpt_dir / "tract2vox_m33_24k_fp16s.onnx", staging_dir / "tract2vox_lite.onnx")
    shutil.copy2(ckpt_dir / "tract2vox_m33_24k_nsf_params.json", staging_dir / "tract2vox_m33_24k_nsf_params.json")

    summary_doc = {
        "step_id": "P2_3A_tract2vox",
        "warmstart_info": warmstart_info,
        "recompute_spk_online": bool(recompute_spk_online),
        "spk_refresh_info": spk_refresh_info,
        "pool_audit": pool_audit,
        "best_gate_found": best_gate_found,
        "best_gate_score": best_gate_score if math.isfinite(best_gate_score) else None,
        "best_any_score": best_any_score,
        "step0_baseline": step0_baseline,
        "best_metrics": best_metrics,
        "total_unv_cl_hits": int(unv_cl_hits_total),
        "total_t3cl_hits": int(t3cl_hits_total),
        "lane_a_cl_hits": int(lane_a_cl_hits_total),
        "lane_b_cl_hits": int(lane_b_cl_hits_total),
        "onnx": onnx_info,
        "onnx_verify_lh0": lh0_info,
        "staging_files": {
            "onnx": str(staging_dir / "tract2vox_lite.onnx"),
            "nsf_params": str(staging_dir / "tract2vox_m33_24k_nsf_params.json"),
        },
    }
    _atomic_write_json_strict(ckpt_dir / "summary.json", summary_doc)
    _atomic_write_json_strict(Path(args.gate_report_path), {
        "step_id": "P2_3A_tract2vox",
        "overall_pass": bool(best_gate_found and onnx_info.get("registry_contract_valid") and onnx_info.get("asp_invariance", {}).get("strictly_zero_harmonic_bleed", False)),
        "step0_baseline": step0_baseline,
        "best_metrics": best_metrics,
        "onnx": onnx_info,
        "onnx_verify_lh0": lh0_info,
        "staging_files": summary_doc["staging_files"],
    })
    _write_v51_progress(
        ckpt_dir, status="completed", step=total_steps, total_steps=total_steps, lr=last_lr,
        samples_per_sec=0.0, eta_minutes=0.0, best_ckpt=best_ckpt_name,
        counters={
            "unv_cl_hits": int(unv_cl_hits_total),
            "t3cl_hits": int(t3cl_hits_total),
            "lane_a_cl_hits": int(lane_a_cl_hits_total),
            "lane_b_cl_hits": int(lane_b_cl_hits_total),
        },
        metrics=dict(last_val or best_metrics),
        voqs_audit=last_voqs or None,
    )
    print(json.dumps(summary_doc, ensure_ascii=False, indent=2, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
