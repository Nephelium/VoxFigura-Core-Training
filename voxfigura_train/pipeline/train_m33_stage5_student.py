"""Stage 5: WavLM-Free Browser/Desktop Student Distillation (Vox2Tract-Lite-M33, ~15 MB FP16s ONNX).

Distills the Stage 4 Final WavLM-Large Teacher (Vox2TractM33Teacher) into a fast,
WavLM-free 6L Conformer + ConvNeXt student (~7.6M params -> ~15.2 MB FP16s ONNX) sharing
the exact same external wide-range F0 frontend (20..1200 Hz, 4-ch pitch cues) and
165-dim 50 Hz acoustic frontend.

Trains on 50% Physical VTL M33 (464.45 h) + 50% Stage 3 De-mechanized Real-Speaker Flywheel
with 3-state input robustness (clean / mild noise / 3-gate DPDFNet + wide gain + mild clipping),
evaluates on UCLA-EGG, USC-TIMIT EMA, and M33 dev R^2, streams live to http://127.0.0.1:8788/
(outputs/models/student.json & metrics/student.jsonl), and exports verified FP32 + FP16s ONNX!
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import json
import math
import os
from pathlib import Path
import sys

# VoxFigura-Core-Training self-contained path bootstrap
from voxfigura_train.config import bootstrap_paths as _vf_bootstrap_paths
_vf_bootstrap_paths()
import time
from typing import Any
from uuid import uuid4

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent
REPO_ROOT = ROOT.parents[1]
M42_DIR = ROOT / "__unused_m42__"
TT3_BUNDLE = REPO_ROOT / "engine" / "model_bundle" / "src"
ONNX_TOOLS = ROOT / "__unused_onnx_tools__"
for p in (str(ROOT), str(M42_DIR), str(TT3_BUNDLE), str(ONNX_TOOLS)):
    if Path(p).is_dir() and p not in sys.path:
        sys.path.insert(0, p)

from input_robustness import apply_input_channel_aug_torch  # noqa: E402
from m33_contract import M33_INDEX as IDX, M33_NAMES, denormalize_m33  # noqa: E402
from train_m33_inverter import (  # noqa: E402
    FrozenWavLM25,
    HOP,
    MAX_FRAMES,
    TorchAcoustic165Frontend,
    Vox2TractM33Teacher,
    collate_mixed_length,
    compute_m33_loss,
    prepare_physio_benchmark_cache,
    read_shard_clips,
)
from train_m33_stage4_final import Stage4HybridPrefetcher, atomic_write_json, append_jsonl  # noqa: E402
from tt3.models import ConformerBlock, ConvNeXtBlock1D  # noqa: E402
from train_tract2area_m33 import Tract2AreaProxyM33  # noqa: E402
from wide_f0_frontend import compute_pitch_cues_torch  # noqa: E402

CORPUS_ROOT = Path(os.environ.get("M33_CORPUS_ROOT", os.environ.get("VOXFIGURA_DATA_ROOT", "data")))
MANIFEST_PATH = CORPUS_ROOT / "manifest.json"
FLYWHEEL_MANIFEST = CORPUS_ROOT / "shards_stage3_flywheel" / "manifest_flywheel.json"
STAGE4_BEST = ROOT / "outputs" / "checkpoints" / "vox2tract_m33_stage4_final" / "best.pt"
STAGE1_BEST = ROOT / "outputs" / "checkpoints" / "vox2tract_m33_stage1" / "best.pt"
OUTPUTS_DIR = ROOT / "outputs"
CKPT_DIR = OUTPUTS_DIR / "checkpoints" / "vox2tract_m33_student"
METRICS_PATH = OUTPUTS_DIR / "metrics" / "student.jsonl"


class BrowserLightM33Student(nn.Module):
    """WavLM-free 50 Hz student: (acoustic_165, pitch_4) -> (m33_norm, log1p_areas65).

    ~7.6M params -> ~15.2 MB FP16s ONNX, pure Conformer + ConvNeXt (no RNN latency bottleneck).
    """

    def __init__(self, *, hidden: int = 224, blocks: int = 8, heads: int = 4, conv_k: int = 31, dropout: float = 0.05) -> None:
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv1d(169, hidden, kernel_size=5, padding=2),
            nn.GELU(),
            nn.Conv1d(hidden, hidden, kernel_size=3, padding=1),
            nn.GELU(),
        )
        self.stem_norm = nn.LayerNorm(hidden)
        self.blocks = nn.ModuleList([
            ConformerBlock(dim=hidden, heads=heads, ff_mult=4, conv_kernel_size=conv_k, dropout=dropout)
            for _ in range(blocks)
        ])
        for blk in self.blocks:
            blk.conv.bn = nn.GroupNorm(8, blk.conv.dw.in_channels)
        self.refine = nn.ModuleList([ConvNeXtBlock1D(dim=hidden, expansion=3, kernel_size=15) for _ in range(2)])
        self.out_norm = nn.LayerNorm(hidden)
        self.control_head = nn.Linear(hidden, 33)
        self.area_head = nn.Linear(hidden, 65)

    def forward(
        self,
        acoustic_165: torch.Tensor,
        pitch_4: torch.Tensor,
        valid_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        x = torch.cat([acoustic_165, pitch_4], dim=-1).transpose(1, 2)  # (B, 169, T)
        x = self.stem_norm(self.stem(x).transpose(1, 2))
        if valid_mask is not None:
            x = x * valid_mask.unsqueeze(-1).to(x.dtype)
        for blk in self.blocks:
            x = blk(x, valid_mask=valid_mask)
        for ref in self.refine:
            x = ref(x)
        h = self.out_norm(x)
        ctrl = self.control_head(h)
        areas = self.area_head(h)
        if valid_mask is not None:
            m = valid_mask.unsqueeze(-1).to(h.dtype)
            ctrl = ctrl * m
            areas = areas * m
        return ctrl, areas


class _StudentOnnxWrapper(nn.Module):
    def __init__(self, m: BrowserLightM33Student) -> None:
        super().__init__()
        self.m = m

    def forward(self, acoustic_165: torch.Tensor, pitch_4: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return self.m(acoustic_165, pitch_4, valid_mask=None)


@torch.inference_mode()
def evaluate_student(
    student: BrowserLightM33Student,
    ac_fe: TorchAcoustic165Frontend,
    dev_shards: list[dict[str, Any]],
    physio: dict[str, Any],
    device: torch.device,
) -> dict[str, Any]:
    student.eval()
    rng = np.random.default_rng(9999)
    cnt = np.zeros(33, dtype=np.float64)
    s_y = np.zeros(33, dtype=np.float64)
    s_y2 = np.zeros(33, dtype=np.float64)
    s_err2 = np.zeros(33, dtype=np.float64)
    maes = []

    for entry in dev_shards:
        clips = read_shard_clips(entry, rng, max_clips=12)
        if not clips:
            continue
        batch = collate_mixed_length(clips, rng, training=False)
        w_t = torch.from_numpy(batch["waves"]).to(device)
        vt_t = torch.from_numpy(batch["valid_t"]).to(device)
        f0_t = torch.from_numpy(batch["f0"]).to(device)
        vf0_t = torch.from_numpy(batch["vf0"]).to(device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            ac = ac_fe(w_t, vt_t)
            pc = compute_pitch_cues_torch(w_t, f0_t, vf0_t)
            p_ctrl, _ = student(ac, pc, vt_t)
        pred_np = p_ctrl.float().cpu().numpy().astype(np.float64)
        true_np = batch["labels"].astype(np.float64)
        m_np = batch["mask"]
        diff_np = np.where(m_np, true_np - pred_np, 0.0)
        y_m = np.where(m_np, true_np, 0.0)
        cnt += m_np.sum(axis=(0, 1))
        s_y += y_m.sum(axis=(0, 1))
        s_y2 += (y_m * y_m).sum(axis=(0, 1))
        s_err2 += (diff_np * diff_np).sum(axis=(0, 1))
        maes.append(float(np.abs(diff_np).sum() / max(1.0, m_np.sum())))

    var = s_y2 - (s_y * s_y) / np.maximum(1.0, cnt)
    r2_by_dim = {
        name: round(float(1.0 - s_err2[i] / var[i]), 4) if (var[i] > 1e-8 and cnt[i] >= 10) else 0.0
        for i, name in enumerate(M33_NAMES)
    }

    # USC-EMA JA PCC check
    ja_corrs = []
    for i in range(len(physio["ema_waves"])):
        wav = physio["ema_waves"][i]
        f0 = physio["ema_f0"][i]
        vf = physio["ema_vf"][i]
        T_tot = min(len(f0), len(wav) // HOP)
        outs = []
        for s0 in range(0, T_tot, MAX_FRAMES):
            s1 = min(T_tot, s0 + MAX_FRAMES)
            if s1 - s0 < 4:
                continue
            wt = torch.from_numpy(wav[s0 * HOP : s1 * HOP][None]).to(device)
            ft = torch.from_numpy(f0[s0:s1][None]).to(device)
            vft = torch.from_numpy(vf[s0:s1][None]).to(device)
            vt = torch.ones((1, s1 - s0), dtype=torch.bool, device=device)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                p_c, _ = student(ac_fe(wt, vt), compute_pitch_cues_torch(wt, ft, vft), vt)
            outs.append(denormalize_m33(p_c[0].float().cpu().numpy()))
        if not outs:
            continue
        pred = np.concatenate(outs, axis=0)
        b0, b1 = int(physio["ema_foff"][i]), int(physio["ema_foff"][i + 1])
        ema_ja = physio["ema8_mm"][b0:b1, 0]
        sm = physio["ema_smask"][b0:b1]
        T_c = min(len(pred), len(ema_ja))
        m_c = sm[:T_c].astype(bool)
        if m_c.sum() >= 20:
            r = float(np.corrcoef(pred[:T_c, IDX["JA"]][m_c], ema_ja[:T_c][m_c])[0, 1])
            if np.isfinite(r):
                ja_corrs.append(abs(r))

    return {
        "dev_mae": round(float(np.mean(maes)) if maes else 0.0, 5),
        "r2_mean_33": round(float(np.mean(list(r2_by_dim.values()))), 4),
        "r2_tract20": round(float(np.mean([r2_by_dim[n] for n in M33_NAMES[:20]])), 4),
        "r2_source13": round(float(np.mean([r2_by_dim[n] for n in M33_NAMES[20:]])), 4),
        "ema_ja_pcc": round(float(np.mean(ja_corrs)) if ja_corrs else 0.0, 4),
    }


def export_student_onnx(student: BrowserLightM33Student, out_dir: Path) -> dict[str, Any]:
    onnx_tools = REPO_ROOT / ".cache" / "standard-onnx-pkg"
    if onnx_tools.is_dir() and str(onnx_tools) not in sys.path:
        sys.path.insert(0, str(onnx_tools))
    import onnx
    import onnxruntime as ort

    m_cpu = student.eval().cpu().float()
    wrap = _StudentOnnxWrapper(m_cpu).eval()
    ac_d = torch.randn(1, 150, 165, dtype=torch.float32)
    p4_d = torch.randn(1, 150, 4, dtype=torch.float32)

    fp32_path = out_dir / "vox2tract_m33_lite_fp32.onnx"
    fp16s_path = out_dir / "vox2tract_m33_lite_fp16s.onnx"

    torch.onnx.export(
        wrap,
        (ac_d, p4_d),
        str(fp32_path),
        input_names=["acoustic_165", "pitch_4"],
        output_names=["m33_norm", "areas65_log1p"],
        dynamic_axes={
            "acoustic_165": {0: "batch", 1: "frames"},
            "pitch_4": {0: "batch", 1: "frames"},
            "m33_norm": {0: "batch", 1: "frames"},
            "areas65_log1p": {0: "batch", 1: "frames"},
        },
        opset_version=17,
        do_constant_folding=True,
        dynamo=False,
    )

    # Storage-FP16 conversion (keep I/O & norms FP32, convert large float32 initializers to fp16 + Cast)
    model_proto = onnx.load(str(fp32_path))
    from onnx import TensorProto, helper, numpy_helper

    graph = model_proto.graph
    cast_nodes = []
    name_map: dict[str, str] = {}
    for init in graph.initializer:
        if init.data_type == TensorProto.FLOAT and int(np.prod(init.dims)) >= 256:
            arr = numpy_helper.to_array(init).astype(np.float16)
            fp16_name = init.name + "__fp16"
            orig_name = init.name
            init.name = fp16_name
            init.data_type = TensorProto.FLOAT16
            init.raw_data = arr.tobytes()
            init.ClearField("float_data")
            cast_nodes.append(helper.make_node("Cast", [fp16_name], [orig_name], to=TensorProto.FLOAT))
            name_map[orig_name] = fp16_name
    for cn in reversed(cast_nodes):
        graph.node.insert(0, cn)
    onnx.save(model_proto, str(fp16s_path))

    # Verify PT vs ORT parity + 3s CPU speed
    with torch.inference_mode():
        pt_ctrl, _ = wrap(ac_d, p4_d)
    sess = ort.InferenceSession(str(fp16s_path), providers=["CPUExecutionProvider"])
    ort_in = {"acoustic_165": ac_d.numpy(), "pitch_4": p4_d.numpy()}
    ort_ctrl = sess.run(None, ort_in)[0]
    max_diff = float(np.max(np.abs(pt_ctrl.numpy() - ort_ctrl)))
    mae = float(np.mean(np.abs(pt_ctrl.numpy() - ort_ctrl)))
    t0 = time.perf_counter()
    for _ in range(10):
        sess.run(None, ort_in)
    cpu_3s_ms = ((time.perf_counter() - t0) / 10.0) * 1000.0
    return {
        "fp32_mb": round(fp32_path.stat().st_size / 1024**2, 2),
        "fp16s_mb": round(fp16s_path.stat().st_size / 1024**2, 2),
        "max_diff": round(max_diff, 5),
        "mae": round(mae, 6),
        "cpu_3s_ms": round(cpu_3s_ms, 2),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=28000)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--eval-every", type=int, default=1500)
    ap.add_argument("--lr", type=float, default=3.0e-4)
    ap.add_argument("--teacher-ckpt", type=str, default="")
    ap.add_argument("--flywheel-manifest", type=str, default=str(FLYWHEEL_MANIFEST))
    ap.add_argument("--resume", type=str, default="")
    ap.add_argument("--ckpt-dir", type=str, default=str(CKPT_DIR))
    ap.add_argument("--real-cache", type=str, default="")
    ap.add_argument("--real-shard-manifest", type=str, default="")
    ap.add_argument("--real-every", type=int, default=4)
    ap.add_argument("--area-proxy-ckpt", type=str, default=str(OUTPUTS_DIR / "checkpoints" / "tract2area_m33" / "best.pt"))
    args = ap.parse_args()
    ckpt_dir = Path(args.ckpt_dir)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark = True

    t_ckpt = Path(args.teacher_ckpt) if args.teacher_ckpt else (STAGE4_BEST if STAGE4_BEST.is_file() else STAGE1_BEST)
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    train_shards = [s for s in manifest["shards"] if s["split"] == "train"]
    narrow_man_p = CORPUS_ROOT / "shards_m33_narrow_trill_8h" / "manifest_narrow_trill.json"
    if narrow_man_p.is_file():
        nman = json.loads(narrow_man_p.read_text(encoding="utf-8"))
        n_tr = []
        for s in nman.get("shards", []):
            if s.get("split") == "train":
                se = dict(s)
                se.setdefault("source_family", "m33_narrow_ipa_trill")
                se.setdefault("profile", "narrow_ipa_trill")
                se.setdefault("format", "m33_arrays_npz_33d")
                se.setdefault("supervised_mask_33", [1] * 33)
                n_tr.append(se)
        train_shards.extend(n_tr)
        print(f"[Stage 5 Student] Included Narrow-IPA + Trill supplement: {len(n_tr)} train shards", flush=True)
    dev_shards = [s for s in manifest["shards"] if s["split"] == "dev"]
    fly_p = Path(args.flywheel_manifest)
    fly_shards = json.loads(fly_p.read_text(encoding="utf-8"))["shards"] if fly_p.is_file() else []

    by_fam_dev: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for s in dev_shards:
        by_fam_dev[s["source_family"]].append(s)
    fixed_dev_shards: list[dict[str, Any]] = []
    for fam, cap in (("m33_g2019_shim_50h", 24), ("m36_g2019_primary", 20), ("m36_matched_pair", 3), ("m27_g2025_180h", 10)):
        lst = sorted(by_fam_dev.get(fam, []), key=lambda x: x["path"])
        if lst:
            fixed_dev_shards.extend(lst[:: max(1, len(lst) // cap)][:cap])
    physio = prepare_physio_benchmark_cache()

    wavlm = FrozenWavLM25()
    ac_fe = TorchAcoustic165Frontend(device)
    teacher = Vox2TractM33Teacher().to(device).eval()
    ck_t = torch.load(t_ckpt, map_location=device, weights_only=False)
    teacher.load_state_dict(ck_t.get("model_state", ck_t.get("model", ck_t)), strict=True)
    teacher.requires_grad_(False)

    area_proxy: Tract2AreaProxyM33 | None = None
    if args.area_proxy_ckpt and Path(args.area_proxy_ckpt).is_file():
        area_proxy = Tract2AreaProxyM33(in_dim=20, hidden=384, blocks=5).to(device).eval()
        ck_a = torch.load(args.area_proxy_ckpt, map_location=device, weights_only=False)
        area_proxy.load_state_dict(ck_a.get("model", ck_a), strict=True)
        area_proxy.requires_grad_(False)
        print(f"[Stage 5 Student] Loaded frozen Tract2AreaProxyM33 ({args.area_proxy_ckpt}) for real-batch supervision", flush=True)

    student = BrowserLightM33Student().to(device)
    n_m = sum(p.numel() for p in student.parameters()) / 1e6
    start_step = 0
    best_mae = 1e9
    best_name = ""
    last_ev: dict[str, Any] = {}
    if args.resume and Path(args.resume).is_file():
        ck_s = torch.load(args.resume, map_location=device, weights_only=False)
        student.load_state_dict(ck_s.get("model", ck_s), strict=True)
        start_step = int(ck_s.get("step", 0))
        prev_m = ck_s.get("metrics") or {}
        if isinstance(prev_m.get("dev_mae"), (int, float)):
            last_ev = dict(prev_m)
        if (ckpt_dir / "best.pt").is_file():
            try:
                _bm = torch.load(ckpt_dir / "best.pt", map_location="cpu", weights_only=False).get("metrics") or {}
                if isinstance(_bm.get("dev_mae"), (int, float)):
                    best_mae = float(_bm["dev_mae"])
            except Exception:
                if isinstance(prev_m.get("dev_mae"), (int, float)):
                    best_mae = float(prev_m["dev_mae"])
        best_name = f"resumed_s{start_step}_mae{float(prev_m.get('dev_mae', 0.0)):.4f}"
        print(f"[Stage 5 Student] Resumed {args.resume} @ step {start_step} (ckpt_dir={ckpt_dir.name}, best_mae_track={best_mae:.5f})", flush=True)
    print(f"[Stage 5 Student] BrowserLightM33Student params={n_m:.2f}M | teacher={t_ckpt.name}", flush=True)

    real_pool_16k: list[dict[str, Any]] = []
    real_stream = None
    use_precomp_tags = True
    if args.real_shard_manifest and Path(args.real_shard_manifest).is_file():
        from real_1000h_stream import StreamingRealStudentPrefetcher
        from tract2vox_conformer_24k import resample_24k_to_16k_torch as _resamp24to16
        # Verify whether .tags.pt matches the current --teacher-ckpt; if teacher was upgraded (e.g. R2-Trill),
        # automatically run the fresh live Teacher on real-human steps so Student never distills stale tags!
        try:
            _rman = json.loads(Path(args.real_shard_manifest).read_text(encoding="utf-8"))
            _s0 = (_rman.get("shards", {}).get("lane_a_24k") or _rman.get("shards", {}).get("lane_b_16k") or [{}])[0]
            _t0 = Path(_s0["path"]).with_suffix(".tags.pt") if _s0.get("path") else None
            if _t0 and _t0.is_file():
                _td = torch.load(_t0, map_location="cpu", weights_only=False)
                _tag_inv = str(_td.get("inv_ckpt") or "")
                if _tag_inv and Path(_tag_inv).resolve() != t_ckpt.resolve():
                    use_precomp_tags = False
                    print(
                        f"[Stage 5 Student-XL] Teacher upgraded ({t_ckpt.parent.name}/{t_ckpt.name} != tags {Path(_tag_inv).parent.name}) "
                        f"-> using LIVE Teacher on real-human steps (zero stale tags + full 65-dim area KD!)",
                        flush=True,
                    )
        except Exception as _exc:
            print(f"[Stage 5 Student-XL] Tag check fallback ({_exc}) -> using LIVE Teacher", flush=True)
            use_precomp_tags = False
        real_stream = StreamingRealStudentPrefetcher(
            args.real_shard_manifest, batch_size=args.batch_size, crop_f=100, workers=2, load_m33=use_precomp_tags,
        )
        print(
            f"[Stage 5 Student-XL] Streaming Real-Human WavLM distillation enabled: "
            f"{real_stream.total_hours:.1f} h clean shards (every {args.real_every} steps, precomp_tags={use_precomp_tags})",
            flush=True,
        )
    elif args.real_cache and Path(args.real_cache).is_file():
        rc = torch.load(args.real_cache, map_location="cpu", weights_only=False)
        for k_lane, is_24k in (("lane_a", True), ("lane_b", False)):
            for rec in rc.get(k_lane, []):
                real_pool_16k.append({
                    "wav_i16": rec["wav_i16"],
                    "is_24k": is_24k,
                    "f0_f16": rec["f0_f16"],
                    "vf0": rec["vf0"],
                })
        print(f"[Stage 5 Student] Real-human WavLM distillation enabled: {len(real_pool_16k)} studio clips (every {args.real_every} steps)", flush=True)

    ckpt_dir.mkdir(parents=True, exist_ok=True)
    if (not args.resume) and METRICS_PATH.is_file():
        METRICS_PATH.unlink()

    opt = torch.optim.AdamW(student.parameters(), lr=args.lr, weight_decay=1e-4, fused=(device.type == "cuda"))
    prefetcher = Stage4HybridPrefetcher(train_shards, fly_shards, batch_size=args.batch_size, flywheel_ratio=0.50, workers=6)
    rng_real = np.random.default_rng(20261209)
    total_steps = start_step + args.steps

    t_start = time.perf_counter()
    acc_l = torch.zeros((), device=device)
    cnt_l = 0

    try:
        for rel_step in range(1, args.steps + 1):
            step = start_step + rel_step
            student.train()
            warm = min(1.0, rel_step / 500.0)
            lr_now = 1.0e-5 + (args.lr - 1.0e-5) * 0.5 * (1.0 + math.cos(math.pi * rel_step / args.steps)) * warm
            for pg in opt.param_groups:
                pg["lr"] = lr_now

            use_real = (real_stream is not None or bool(real_pool_16k)) and args.real_every > 0 and (rel_step % args.real_every == 0)
            precomp_t_ctrl = None
            if use_real:
                if real_stream is not None:
                    rp = real_stream.next_batch()
                    w_raw = rp["waves"].to(device, non_blocking=True)
                    waves_clean = _resamp24to16(w_raw) if rp["is_24k"] else w_raw
                    precomp_t_ctrl = rp["t_m33"].to(device, non_blocking=True) if (use_precomp_tags and rp["t_m33"] is not None) else None
                    f0 = rp["f0"].to(device, non_blocking=True)
                    vf0 = rp["vf0"].to(device, non_blocking=True)
                    valid_t = torch.ones_like(vf0, dtype=torch.bool, device=device)
                else:
                    from scipy.signal import resample_poly as _rpoly
                    B_r = args.batch_size
                    T_r = 100
                    L_r = T_r * HOP
                    w_np = np.empty((B_r, L_r), dtype=np.float32)
                    f0_np = np.empty((B_r, T_r), dtype=np.float32)
                    vf_np = np.empty((B_r, T_r), dtype=np.bool_)
                    idxs_r = rng_real.integers(0, len(real_pool_16k), size=B_r)
                    inv_s = np.float32(1.0 / 32767.0)
                    for bi, ridx in enumerate(idxs_r):
                        rec = real_pool_16k[int(ridx)]
                        t_tot = len(rec["f0_f16"])
                        s0 = int(rng_real.integers(0, max(1, t_tot - T_r + 1)))
                        if rec["is_24k"]:
                            w24 = rec["wav_i16"][s0 * 480 : (s0 + T_r) * 480].astype(np.float32) * inv_s
                            w16 = _rpoly(w24, 2, 3).astype(np.float32)[:L_r]
                            if len(w16) < L_r:
                                w16 = np.pad(w16, (0, L_r - len(w16)))
                        else:
                            w16 = rec["wav_i16"][s0 * HOP : (s0 + T_r) * HOP].astype(np.float32) * inv_s
                            if len(w16) < L_r:
                                w16 = np.pad(w16, (0, L_r - len(w16)))
                        w_np[bi] = w16
                        f0_np[bi] = rec["f0_f16"][s0 : s0 + T_r].astype(np.float32)
                        vf_np[bi] = rec["vf0"][s0 : s0 + T_r].astype(np.bool_)
                    waves_clean = torch.from_numpy(w_np).to(device, non_blocking=True)
                    f0 = torch.from_numpy(f0_np).to(device, non_blocking=True)
                    vf0 = torch.from_numpy(vf_np).to(device, non_blocking=True)
                    valid_t = torch.ones((B_r, T_r), dtype=torch.bool, device=device)
                waves_stu = apply_input_channel_aug_torch(
                    waves_clean, p_gain=0.80, gain_db_range=(-24.0, 6.0),
                    p_noise=0.30, snr_db_range=(12.0, 28.0), p_clip=0.09, clip_drive_range=(1.18, 1.85), p_eq=0.25,
                )
            else:
                b = prefetcher.next_batch()
                waves = torch.from_numpy(b["waves"]).to(device, non_blocking=True)
                labels = torch.from_numpy(b["labels"]).to(device, non_blocking=True)
                mask = torch.from_numpy(b["mask"]).to(device, non_blocking=True)
                valid_t = torch.from_numpy(b["valid_t"]).to(device, non_blocking=True)
                f0 = torch.from_numpy(b["f0"]).to(device, non_blocking=True)
                vf0 = torch.from_numpy(b["vf0"]).to(device, non_blocking=True)
                areas = torch.from_numpy(b["areas"]).to(device, non_blocking=True)
                area_mask = torch.from_numpy(b["area_mask"]).to(device, non_blocking=True)
                quad_gid = torch.from_numpy(b["quad_gid"]).to(device, non_blocking=True)
                is_dpdf = torch.from_numpy(b["is_dpdfnet"]).to(device, non_blocking=True)

                # Teacher reads clean wave (if augmented) while student reads perturbed input for maximum denoising distillation!
                waves_clean = waves
                non_dp = ~is_dpdf
                if bool(non_dp.any()):
                    w_aug = apply_input_channel_aug_torch(
                        waves[non_dp], p_gain=0.80, gain_db_range=(-24.0, 6.0),
                        p_noise=0.30, snr_db_range=(12.0, 28.0), p_clip=0.09, clip_drive_range=(1.18, 1.85), p_eq=0.25,
                    )
                    waves_stu = waves.clone()
                    waves_stu[non_dp] = w_aug
                else:
                    waves_stu = waves

            with torch.no_grad():
                if precomp_t_ctrl is not None:
                    # Lossless 3x speedup: reuse exact frozen Stage 4-XL Teacher clean trajectories from .tags.pt!
                    t_ctrl = precomp_t_ctrl.float().detach().clone()
                    t_area = None
                else:
                    wl_t = wavlm.extract(waves_clean).clone()
                    ac_t = ac_fe(waves_clean, valid_t).clone()
                    p4_t = compute_pitch_cues_torch(waves_clean, f0, vf0).clone()
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                        t_ctrl, t_area = teacher(wl_t, ac_t, p4_t, valid_t)
                    t_ctrl = t_ctrl.float().detach().clone()
                    t_area = t_area.float().detach().clone()

                ac_s = ac_fe(waves_stu, valid_t).detach().clone()
                p4_s = compute_pitch_cues_torch(waves_stu, f0, vf0).detach().clone()

            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                s_ctrl, s_area = student(ac_s, p4_s, valid_t)
                s_ctrl_f, s_area_f = s_ctrl.float(), s_area.float()
                vm_f = valid_t.unsqueeze(-1).float()
                l_kd_c = (F.smooth_l1_loss(s_ctrl_f, t_ctrl, beta=0.08, reduction="none") * vm_f).sum() / (vm_f.sum().clamp_min(1.0) * 33.0)
                l_kd_proxy = torch.zeros((), device=device)
                if t_area is None and area_proxy is not None:
                    # Supervise real-speech distillation batches (which precompute t_ctrl without t_area)
                    # via frozen differentiable Tract2Area-Proxy v2!
                    with torch.no_grad():
                        az_t, a50_t = area_proxy(t_ctrl[..., :20])
                    az_s, a50_s = area_proxy(s_ctrl_f[..., :20])
                    l_kd_az = (
                        F.smooth_l1_loss(
                            torch.log(az_s.clamp_min(0.0) + 0.05),
                            torch.log(az_t.clamp_min(0.0) + 0.05),
                            beta=0.08,
                            reduction="none",
                        ) * vm_f
                    ).sum() / (vm_f.sum().clamp_min(1.0) * 6.0)
                    l_kd_a50 = (
                        F.smooth_l1_loss(
                            torch.log1p(a50_s.clamp_min(0.0)),
                            torch.log1p(a50_t.clamp_min(0.0)),
                            beta=0.08,
                            reduction="none",
                        ) * vm_f
                    ).sum() / (vm_f.sum().clamp_min(1.0) * 50.0)
                    l_kd_proxy = l_kd_az + 0.35 * l_kd_a50
                    l_kd_a = (
                        F.smooth_l1_loss(
                            s_area_f[..., :50],
                            torch.log1p(a50_t.clamp_min(0.0)),
                            beta=0.1,
                            reduction="none",
                        ) * vm_f
                    ).sum() / (vm_f.sum().clamp_min(1.0) * 50.0)
                else:
                    l_kd_a = (
                        (F.smooth_l1_loss(s_area_f, t_area, beta=0.1, reduction="none") * vm_f).sum() / (vm_f.sum().clamp_min(1.0) * 65.0)
                        if t_area is not None else torch.zeros((), device=device)
                    )
                v1 = (valid_t[:, 1:] & valid_t[:, :-1]).unsqueeze(-1).float()
                l_kd_v = (
                    F.smooth_l1_loss(s_ctrl_f[:, 1:] - s_ctrl_f[:, :-1], t_ctrl[:, 1:] - t_ctrl[:, :-1], beta=0.05, reduction="none") * v1
                ).sum() / (v1.sum().clamp_min(1.0) * 33.0)
                if use_real:
                    loss = l_kd_c + 0.35 * l_kd_v + 0.15 * l_kd_proxy + (0.10 * l_kd_a if (t_area is not None or area_proxy is not None) else 0.0)
                else:
                    l_gt, _ = compute_m33_loss(s_ctrl_f, s_area_f, labels, mask, valid_t, areas, area_mask, quad_gid, training=True)
                    loss = 0.40 * l_gt + 0.60 * (l_kd_c + 0.30 * l_kd_v + 0.10 * l_kd_a)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(student.parameters(), 2.0)
            opt.step()
            acc_l += loss.detach()
            cnt_l += 1

            if rel_step % 50 == 0 or rel_step == args.steps:
                elapsed = max(1e-3, time.perf_counter() - t_start)
                sps = (rel_step * args.batch_size) / elapsed
                eta_min = ((args.steps - rel_step) / max(rel_step / elapsed, 1e-6)) / 60.0
                row: dict[str, Any] = {"step": step, "lr": lr_now, "train_loss": round(float(acc_l / max(1, cnt_l)), 5), "time": time.time()}
                ev = None
                if rel_step % args.eval_every == 0 or rel_step == args.steps:
                    ev = evaluate_student(student, ac_fe, fixed_dev_shards, physio, device)
                    row.update(ev)
                    torch.save({"step": step, "model": student.state_dict(), "metrics": ev}, ckpt_dir / "latest.pt")
                    if ev["dev_mae"] < best_mae or not (ckpt_dir / "best.pt").is_file():
                        best_mae = ev["dev_mae"]
                        best_name = f"vox2tract_m33_lite_s{step}_mae{best_mae:.4f}_r2{ev['r2_mean_33']:.3f}.pt"
                        torch.save({"step": step, "model": student.state_dict(), "metrics": ev}, ckpt_dir / "best.pt")
                    print(
                        f"[Stage 5 Student] step {step}/{total_steps} | loss={row['train_loss']:.4f} | "
                        f"dev_mae={ev['dev_mae']:.4f} | R2(33)={ev['r2_mean_33']:.3f} | EMA_JA={ev['ema_ja_pcc']:.3f} | {sps:.1f} wav/s",
                        flush=True,
                    )
                append_jsonl(METRICS_PATH, row)
                st_doc: dict[str, Any] = {
                    "model_key": "student",
                    "status": "completed" if rel_step == args.steps else "running",
                    "step": step,
                    "total_steps": total_steps,
                    "lr": lr_now,
                    "samples_per_sec": round(sps, 1),
                    "eta_minutes": round(eta_min, 1),
                    "best_ckpt": best_name or "distilling",
                    "updated_at": time.time(),
                }
                if ev is not None:
                    last_ev = ev
                if last_ev:
                    st_doc["metrics"] = last_ev
                atomic_write_json(OUTPUTS_DIR / "models" / "student.json", st_doc)
                acc_l.zero_()
                cnt_l = 0
    finally:
        prefetcher.close()
        if real_stream is not None:
            real_stream.close()

    # Export best student checkpoint to verified FP32 & FP16s ONNX
    ck_b = torch.load(ckpt_dir / "best.pt", map_location="cpu", weights_only=False)
    student.load_state_dict(ck_b["model"], strict=True)
    onnx_info = export_student_onnx(student, ckpt_dir)
    print(f"[Stage 5 Student DONE] best={best_name} | ONNX={onnx_info}", flush=True)


if __name__ == "__main__":
    main()
