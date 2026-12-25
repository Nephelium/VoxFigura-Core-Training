"""Phase 2.4 Blind Full-Stack E1 Acceptance Benchmark: Frozen Core 2.2 vs Staged Core 2.3.

Strictly read-only on `engine/model_bundle/**`, `assets/web-synthesis/**`,
`scripts/portable/inputs.lock.json`, `.cache/local-model-registry.json`, `.env.local`,
and external corpora (`${VOXFIGURA_USC_TIMIT_DIR}`, `${VOXFIGURA_DATA_ROOT}`, `${VOXFIGURA_DATA_ROOT}`).
NEVER imports `verify_m33_native`.

Speaker-Space Isolation Guarantee:
  - Core 2.2 ALWAYS uses `Vox2Spk-Lite v3.1` + `engine/model_bundle/speakers/*.spk.json`.
  - Core 2.3 ALWAYS uses `Vox2Spk-Lite v3.4` + `outputs/staging_core23/speakers/*.spk.json`.
  - Cross-system speaker similarity is additionally reported using `v3.4` as an external judge.

Outputs (Full Mode):
  - `experiments/m33_v2/outputs/benchmarks/core23_eval_results.json`
  - `experiments/m33_v2/outputs/benchmarks/core23_acceptance_report.json`
  - `experiments/m33_v2/outputs/audio/core23_vs_core22_ab/{manifest.json, *.wav}`
Outputs (`--smoke`):
  - Writes ONLY under `experiments/m33_v2/outputs/smoke_core23_e1/`
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import json
import math
from math import gcd
from pathlib import Path
import re
import sys

# VoxFigura-Core-Training self-contained path bootstrap
from voxfigura_train.config import bootstrap_paths as _vf_bootstrap_paths
_vf_bootstrap_paths()
import time
from typing import Any
from uuid import uuid4

import numpy as np
import onnxruntime as ort
import scipy.io as sio
from scipy.signal import resample_poly
from scipy.spatial.distance import cdist
from scipy.stats import spearmanr
import soundfile as sf
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent
REPO_ROOT = ROOT.parents[1]
ENGINE_DIR = REPO_ROOT / "engine"
BUNDLE_ROOT = ENGINE_DIR / "model_bundle"
BUNDLE_SRC = BUNDLE_ROOT / "src"
EVAL_TOOLS = REPO_ROOT / ".cache" / "eval-tools"
KF_PKG = BUNDLE_ROOT / "packages" / "kf_ipa_synth"

for p in reversed((str(EVAL_TOOLS), str(KF_PKG), str(ROOT), str(ENGINE_DIR), str(BUNDLE_SRC))):
    if Path(p).is_dir():
        while p in sys.path:
            sys.path.remove(p)
        sys.path.insert(0, p)

if "verify_m33_native" in sys.modules:
    raise RuntimeError("Forbidden verify_m33_native imported in eval_core23_e1!")

from pesq import pesq as pesq_fn  # type: ignore[import-not-found]  # noqa: E402
from pystoi import stoi as stoi_fn  # type: ignore[import-not-found]  # noqa: E402

import ipa_reference_library as irl  # noqa: E402
from core23_helpers import (  # noqa: E402
    _band_4_12k_db,
    _classify_vocab_meta_v22,
    _load_pose_bank_json,
)
from core23_singing_losses import measure_singing_highf0_metrics_24k  # noqa: E402
from m33_contract import M33_INDEX as IDX, denormalize_m33, normalize_m33  # noqa: E402
from m33_onnx_runtime import (  # noqa: E402
    HOP_16K,
    HOP_24K,
    SR_16K,
    SR_24K,
    extract_m33_wide_f0_np,
    get_nsf_params,
    load_vox2align_m33_vocab,
    run_vox2align_m33_session,
    synthesize_glottis_nsf_v4_24k_np,
    synthesize_tract2vox_m33_24k_session,
)
from m33_voice_morph import (  # noqa: E402
    M33PresetMorphConfig,
    apply_m33_preset_phonation_morph,
    load_m33_builtin_presets,
)
import onnx_frontends as ofr  # noqa: E402
from onnx_inference import denoise_channel_dpdfnet, load_speaker_profile_embedding  # noqa: E402
from train_ipa2tract_m33_v4 import (  # noqa: E402
    BIT_ASPIRATION,
    BIT_CLOSURE,
    BIT_RELEASE,
    BIT_VOICED,
    _build_v4_frame_conditioning,
)
from train_m33_inverter import FrozenWavLM25  # noqa: E402
from train_m33_inverter_core2 import TorchAcoustic165Core2Frontend  # noqa: E402
from vox2align_m33_vocab import ALIGN_M33_VOCAB, SIL_ID, build_vocab_feat32_matrix  # noqa: E402
from wide_f0_frontend import compute_pitch_cues_torch  # noqa: E402

MODELS_PROD = BUNDLE_ROOT / "models"
SPEAKERS_PROD = BUNDLE_ROOT / "speakers"
STAGING_23 = ROOT / "outputs" / "staging_core23"
BENCH_DIR = ROOT / "outputs" / "benchmarks"
MRI_ROOT = Path(os.environ.get("VOXFIGURA_USC_TIMIT_DIR", "data/external_corpora/USC-TIMIT")) / "MRI" / "Data"
CORPUS_ROOT = Path(os.environ.get("VOXFIGURA_DATA_ROOT", "data"))
VOC_CACHE_V23 = CORPUS_ROOT / "core23_clean_cache" / "vocoder24k_full_cond_cache_v23.pt"
VOC_CACHE_V22 = CORPUS_ROOT / "vocoder24k_full_cond_cache.pt"
KO_VAL_SHARD = CORPUS_ROOT / "vox2align_m33_shards_v2_strict" / "val_00018.pt"

SYS_TAGS: tuple[str, ...] = ("core22", "core23")
TRACK_LABEL = {"gt": "GT Reference", "core22": "Core 2.2 (Frozen)", "core23": "Core 2.3 (Staging)"}
SAFE_STEM_RE = re.compile(r"^[A-Za-z0-9_-]+$")
FORTIS_REMAP = {"p͈": "p", "t͈": "t", "k͈": "k", "s͈": "s", "ɕ͈": "ɕ", "tɕ͈": "tɕ"}
VAL_SING_SPKS_A = (
    "gtsinger:en-alto-2",
    "m4singer:m4_soprano_1",
    "m4singer:m4_alto_1",
    "m4singer:m4_bass_1",
)


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False)
    tmp = path.parent / f".{path.name}.{uuid4().hex[:8]}.tmp"
    try:
        tmp.write_text(text, encoding="utf-8")
        tmp.replace(path)
    finally:
        if tmp.exists():
            try:
                tmp.unlink()
            except OSError:
                pass


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest().lower()


def _rel_repo(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(REPO_ROOT.resolve())).replace("\\", "/")
    except ValueError:
        return str(path.resolve()).replace("\\", "/")


def _ort_cpu(path: Path) -> ort.InferenceSession:
    opts = ort.SessionOptions()
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    opts.intra_op_num_threads = 4
    opts.inter_op_num_threads = 1
    return ort.InferenceSession(str(path), sess_options=opts, providers=["CPUExecutionProvider"])


def _pearson(a: np.ndarray, b: np.ndarray) -> float:
    x = np.asarray(a, dtype=np.float64)
    y = np.asarray(b, dtype=np.float64)
    m = np.isfinite(x) & np.isfinite(y)
    if int(np.sum(m)) < 5:
        return 0.0
    x, y = x[m], y[m]
    if float(np.std(x)) < 1e-8 or float(np.std(y)) < 1e-8:
        return 0.0
    return float(np.corrcoef(x, y)[0, 1])


def _roc_auc(pos_scores: np.ndarray, neg_scores: np.ndarray) -> float:
    pos = np.asarray(pos_scores, dtype=np.float64)
    neg = np.asarray(neg_scores, dtype=np.float64)
    pos, neg = pos[np.isfinite(pos)], neg[np.isfinite(neg)]
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    all_s = np.concatenate([pos, neg])
    order = np.argsort(all_s)
    ranks = np.empty_like(order, dtype=np.float64)
    sorted_s = all_s[order]
    n = len(all_s)
    i = 0
    while i < n:
        j = i + 1
        while j < n and sorted_s[j] == sorted_s[i]:
            j += 1
        ranks[order[i:j]] = 0.5 * (i + j - 1) + 1.0
        i = j
    r_pos = ranks[: len(pos)].sum()
    return float((r_pos - len(pos) * (len(pos) + 1) / 2.0) / (len(pos) * len(neg)))


def _linear_cv_r(X: np.ndarray, Y: np.ndarray, k_folds: int = 5, alpha: float = 2.0) -> tuple[float, list[float]]:
    n = len(X)
    if n < 50:
        return 0.0, [0.0] * Y.shape[1]
    preds = np.zeros_like(Y, dtype=np.float64)
    edges = np.linspace(0, n, k_folds + 1, dtype=int)
    for fi in range(k_folds):
        s, e = int(edges[fi]), int(edges[fi + 1])
        m = np.ones(n, dtype=bool)
        m[s:e] = False
        Xt, Yt, Xv = X[m], Y[m], X[~m]
        mx, my = Xt.mean(0, keepdims=True), Yt.mean(0, keepdims=True)
        xc, yc = Xt - mx, Yt - my
        W = np.linalg.solve(xc.T @ xc + alpha * np.eye(xc.shape[1]), xc.T @ yc)
        preds[~m] = (Xv - mx) @ W + my
    per_ch = [round(_pearson(preds[:, d], Y[:, d]), 4) for d in range(Y.shape[1])]
    return round(float(np.mean(per_ch)), 4), per_ch


def _compute_lsd_24k_db(ref_24: np.ndarray, deg_24: np.ndarray) -> float:
    n = min(len(ref_24), len(deg_24))
    n_fft, hop = 1024, 240
    if n < n_fft:
        return 0.0
    win = np.hanning(n_fft).astype(np.float32)
    n_fr = (n - n_fft) // hop + 1
    idx = np.arange(n_fft)[None, :] + (np.arange(n_fr) * hop)[:, None]
    sr = np.abs(np.fft.rfft(ref_24[idx] * win[None, :], axis=-1)) ** 2
    sd = np.abs(np.fft.rfft(deg_24[idx] * win[None, :], axis=-1)) ** 2
    lr = 10.0 * np.log10(np.maximum(sr, 1e-10))
    ld = 10.0 * np.log10(np.maximum(sd, 1e-10))
    return float(np.mean(np.sqrt(np.mean((lr - ld) ** 2, axis=-1))))


def _compute_active_lsd_24k_db(ref_24: np.ndarray, deg_24: np.ndarray, *, shape_norm: bool = False) -> float:
    n = min(len(ref_24), len(deg_24))
    n_fft, hop = 1024, 240
    if n < n_fft:
        return 0.0
    win = np.hanning(n_fft).astype(np.float32)
    n_fr = (n - n_fft) // hop + 1
    idx = np.arange(n_fft)[None, :] + (np.arange(n_fr) * hop)[:, None]
    r_win = ref_24[idx] * win[None, :]
    d_win = deg_24[idx] * win[None, :]
    sr = np.abs(np.fft.rfft(r_win, axis=-1)) ** 2
    r_pow = sr.mean(axis=-1)
    act = r_pow > (0.01 * np.percentile(r_pow, 95))
    if not np.any(act):
        act = np.ones(n_fr, dtype=bool)
    if shape_norm:
        r_rms = float(np.sqrt(np.mean(r_win[act] ** 2) + 1e-12))
        d_rms = float(np.sqrt(np.mean(d_win[act] ** 2) + 1e-12))
        d_win = d_win * (r_rms / max(d_rms, 1e-9))
    sd = np.abs(np.fft.rfft(d_win, axis=-1)) ** 2
    lr = 10.0 * np.log10(np.maximum(sr[act], 1e-10))
    ld = 10.0 * np.log10(np.maximum(sd[act], 1e-10))
    return float(np.mean(np.sqrt(np.mean((lr - ld) ** 2, axis=-1))))


def _mel24_l1_np(pred_24k: np.ndarray, gt_24k: np.ndarray) -> float:
    n = min(len(pred_24k), len(gt_24k))
    a = torch.from_numpy(np.asarray(pred_24k[:n], dtype=np.float32)[None])
    b = torch.from_numpy(np.asarray(gt_24k[:n], dtype=np.float32)[None])
    win = torch.hann_window(1024)
    sa = torch.stft(a, n_fft=1024, hop_length=240, win_length=1024, window=win, center=True, return_complex=True)
    sb = torch.stft(b, n_fft=1024, hop_length=240, win_length=1024, window=win, center=True, return_complex=True)
    ma = torch.log(torch.sqrt(sa.real.square() + sa.imag.square() + 1e-8).clamp_min(1e-5))
    mb = torch.log(torch.sqrt(sb.real.square() + sb.imag.square() + 1e-8).clamp_min(1e-5))
    return float((ma - mb).abs().mean().item())


def _compute_50hz_cb_db(wav_24k: np.ndarray) -> float:
    w = np.asarray(wav_24k, dtype=np.float64)
    if len(w) < 2048:
        return 0.0
    env = np.abs(w)
    win = np.ones(48, dtype=np.float64) / 48.0
    env_sm = np.convolve(env, win, mode="valid")[::24]
    if len(env_sm) < 128:
        return 0.0
    env_sm = env_sm - np.mean(env_sm)
    n_fft = 1 << int(np.ceil(np.log2(max(256, len(env_sm)))))
    spec = np.abs(np.fft.rfft(env_sm * np.hanning(len(env_sm)), n=n_fft)) ** 2
    freqs = np.fft.rfftfreq(n_fft, 24.0 / float(SR_24K))
    pk = float(np.max(spec[(freqs >= 47.0) & (freqs <= 53.0)])) if np.any((freqs >= 47.0) & (freqs <= 53.0)) else 1e-18
    bg_m = ((freqs >= 30.0) & (freqs <= 44.0)) | ((freqs >= 56.0) & (freqs <= 70.0))
    bg = float(np.median(spec[bg_m])) if np.any(bg_m) else 1e-18
    return float(10.0 * np.log10(max(pk, 1e-18) / max(bg, 1e-18)))


def _max_sliding_50hz_cb_db(wav_24k: np.ndarray) -> float:
    w = np.asarray(wav_24k, dtype=np.float64)
    win_n = int(0.8 * SR_24K)
    hop_n = int(0.4 * SR_24K)
    if len(w) <= win_n:
        return _compute_50hz_cb_db(w)
    best = 0.0
    for s0 in range(0, len(w) - win_n + 1, hop_n):
        seg = w[s0 : s0 + win_n]
        if float(np.sqrt(np.mean(seg * seg))) < 1e-4:
            continue
        best = max(best, _compute_50hz_cb_db(seg))
    return best


def _pause_snr_db(ref_24k: np.ndarray, hyp_24k: np.ndarray) -> float:
    n = min(len(ref_24k), len(hyp_24k))
    t = n // HOP_24K
    if t < 8:
        return 30.0
    r_fr = np.sqrt(np.mean(ref_24k[: t * HOP_24K].reshape(t, HOP_24K) ** 2, axis=1) + 1e-12)
    h_fr = np.sqrt(np.mean(hyp_24k[: t * HOP_24K].reshape(t, HOP_24K) ** 2, axis=1) + 1e-12)
    act = r_fr > (0.10 * np.percentile(r_fr, 95))
    sil = r_fr < (0.02 * np.percentile(r_fr, 95))
    if int(np.sum(act)) < 3 or int(np.sum(sil)) < 3:
        return 30.0
    return float(20.0 * math.log10(max(float(np.median(h_fr[act])), 1e-8) / max(float(np.median(h_fr[sil])), 1e-8)))


def _band_audit_24k(
    wav_24k: np.ndarray,
    act_mask: np.ndarray | None = None,
    *,
    ref_w24: np.ndarray | None = None,
    unv_mask: np.ndarray | None = None,
) -> dict[str, float]:
    w = np.asarray(wav_24k, dtype=np.float32)
    t_tot = len(w) // HOP_24K
    if t_tot < 4:
        return {"nh_db": 0.0, "cb_db": 0.0, "max_sliding_50hz_cb_db": 0.0, "b_4_6k": -60.0, "b_6_8k": -60.0, "b_8_12k": -60.0}
    fr_r = np.sqrt(np.mean(w[: t_tot * HOP_24K].reshape(t_tot, HOP_24K) ** 2, axis=1) + 1e-12)
    if act_mask is None:
        act_mask = fr_r > (0.08 * np.percentile(fr_r, 95))
    else:
        act_mask = np.asarray(act_mask[:t_tot], dtype=bool)
    if not np.any(act_mask):
        act_mask = np.ones(t_tot, dtype=bool)

    n_fft = 1024
    win = np.hanning(n_fft).astype(np.float64)
    freqs = np.fft.rfftfreq(n_fft, 1.0 / float(SR_24K))

    def _bands(sig: np.ndarray, mask: np.ndarray) -> tuple[dict[str, float], float]:
        n_fr = min(len(mask), max(0, (len(sig) - n_fft) // HOP_24K + 1))
        sel = [t for t in range(n_fr) if mask[t]]
        if not sel:
            return {"b_4_6k": -60.0, "b_6_8k": -60.0, "b_8_12k": -60.0}, 0.0
        ps = np.mean([np.abs(np.fft.rfft(sig[t * HOP_24K : t * HOP_24K + n_fft].astype(np.float64) * win)) ** 2 for t in sel], axis=0) + 1e-18
        tot = float(ps.sum())
        out_b = {}
        for k, lo, hi in (("b_4_6k", 4000.0, 6000.0), ("b_6_8k", 6000.0, 8000.0), ("b_8_12k", 8000.0, 12000.0)):
            m = (freqs >= lo) & (freqs < hi)
            out_b[k] = round(10.0 * math.log10(float(ps[m].sum()) / tot), 2)
        m_hi = (freqs >= 4000.0) & (freqs <= 12000.0)
        hi_ps = np.maximum(ps[m_hi], 1e-18)
        flat = float(np.exp(np.mean(np.log(hi_ps))) / max(float(np.mean(hi_ps)), 1e-18))
        return out_b, round(flat, 4)

    hb, hflat = _bands(w, act_mask)
    res: dict[str, float] = {**hb, "flatness_4_12k": hflat}
    if ref_w24 is not None:
        rb, rflat = _bands(ref_w24, act_mask)
        for k in ("b_4_6k", "b_6_8k", "b_8_12k"):
            res[f"{k}_delta_db"] = round(hb[k] - rb[k], 2)
        res["flatness_4_12k_delta"] = round(hflat - rflat, 4)

    if unv_mask is not None:
        um = np.asarray(unv_mask[:t_tot], dtype=bool)
        if int(np.sum(um)) >= 4:
            u_wav = np.concatenate([w[t * HOP_24K : (t + 1) * HOP_24K] for t in np.flatnonzero(um)])
            res["unvoiced_50hz_cb_db"] = round(_max_sliding_50hz_cb_db(u_wav), 2)

    ac_vals = []
    for t in np.flatnonzero(act_mask):
        blk = w[t * HOP_24K : (t + 2) * HOP_24K]
        if len(blk) < 800:
            continue
        blk = blk - blk.mean()
        e = float(np.dot(blk, blk))
        if e < 1e-7:
            continue
        ac = np.correlate(blk, blk, mode="full")[len(blk) - 1 :]
        if len(ac) > 400:
            ac_vals.append(float(np.max(ac[60:400]) / e))
    ac_med = float(np.median(ac_vals)) if ac_vals else 0.0
    res["ac_peak"] = round(ac_med, 3)
    res["nh_db"] = round(10.0 * math.log10(max(1e-5, 1.0 - min(0.9999, max(0.0, ac_med))) / max(1e-4, ac_med)), 2)
    res["cb_db"] = round(_compute_50hz_cb_db(w), 2)
    res["max_sliding_50hz_cb_db"] = round(_max_sliding_50hz_cb_db(w), 2)
    return res


def _dft_hnr_wideband(wav_24k: np.ndarray, target_f0: float) -> tuple[float, float, float]:
    seg = np.asarray(wav_24k[int(0.14 * SR_24K) : int(0.46 * SR_24K)], dtype=np.float64)
    n_fft = 16384
    spec = np.abs(np.fft.rfft((seg - seg.mean()) * np.hanning(len(seg)), n=n_fft)) ** 2
    freqs = np.fft.rfftfreq(n_fft, 1.0 / float(SR_24K))
    f_mask = (freqs >= target_f0 * 0.85) & (freqs <= target_f0 * 1.15)
    f_idx = int(np.flatnonzero(f_mask)[np.argmax(spec[f_mask])])
    peak_f0 = float(freqs[f_idx])
    h_mask = np.zeros_like(spec, dtype=bool)
    k = 1
    while k * target_f0 < 10500.0:
        h_mask |= np.abs(freqs - k * peak_f0) <= max(24.0, 0.06 * k * target_f0)
        k += 1
    band = (freqs >= max(30.0, 0.45 * target_f0)) & (freqs <= 10500.0)
    h_pow = float(spec[band & h_mask].sum())
    n_pow = float(spec[band & (~h_mask)].sum()) + 1e-15
    hnr_db = 10.0 * math.log10(max(h_pow, 1e-15) / n_pow)
    sub_m = (freqs >= 0.35 * target_f0) & (freqs <= 0.65 * target_f0)
    f0_sub = 10.0 * math.log10(max(float(spec[f_idx]), 1e-15) / max(float(np.max(spec[sub_m])) if np.any(sub_m) else 1e-15, 1e-15))
    return round(hnr_db, 2), round(peak_f0, 2), round(f0_sub, 2)


def _measure_stop_acoustics(w24: np.ndarray, c0: int, cl_f: int, rel_f: int, *, vowel_after: bool = False) -> dict[str, float]:
    s_cl0 = c0 * HOP_24K
    s_cl1 = min(len(w24), (c0 + max(1, cl_f)) * HOP_24K)
    if vowel_after:
        s_vw0 = min(len(w24) - 2, (c0 + cl_f + rel_f + 1) * HOP_24K)
        s_vw1 = min(len(w24), (c0 + cl_f + rel_f + 5) * HOP_24K)
    else:
        s_vw0 = max(0, (c0 - 5) * HOP_24K)
        s_vw1 = max(s_vw0 + 1, (c0 - 1) * HOP_24K)
    seg_cl = np.asarray(w24[s_cl0:s_cl1], dtype=np.float64)
    seg_vw = np.asarray(w24[s_vw0:s_vw1], dtype=np.float64)
    vw_rms = float(np.sqrt(np.mean(seg_vw * seg_vw) + 1e-12))
    sp_cl = np.abs(np.fft.rfft(seg_cl * np.hanning(len(seg_cl)), n=4096)) ** 2 if len(seg_cl) >= 64 else np.zeros(2049)
    fq = np.fft.rfftfreq(4096, 1.0 / float(SR_24K))
    lo_rms = float(np.sqrt(np.mean(sp_cl[(fq >= 60.0) & (fq <= 400.0)]) / max(len(seg_cl), 1) + 1e-14))
    cl_voicing_db = 20.0 * math.log10(max(lo_rms, 1e-9) / max(vw_rms, 1e-9))

    s_rel0 = min(len(w24) - 1, (c0 + cl_f) * HOP_24K)
    s_rel1 = min(len(w24), (c0 + cl_f + max(1, rel_f)) * HOP_24K)
    seg_rel = np.asarray(w24[s_rel0:s_rel1], dtype=np.float64)
    rel_rms = float(np.sqrt(np.mean(seg_rel * seg_rel) + 1e-12)) if len(seg_rel) > 0 else 1e-9
    rel_pk = float(np.max(np.abs(seg_rel)) + 1e-9) if len(seg_rel) > 0 else 1e-9
    return {
        "closure_voicing_db": round(cl_voicing_db, 2),
        "release_crest_db": round(20.0 * math.log10(rel_pk / max(rel_rms, 1e-9)), 2),
        "rel_asp_db": round(20.0 * math.log10(max(rel_rms, 1e-9) / max(vw_rms, 1e-9)), 2),
    }


def _measure_asp_pair_np(w_base: np.ndarray, w_asp: np.ndarray, v_50: np.ndarray) -> dict[str, float]:
    n = min(len(w_base), len(w_asp))
    wb = np.asarray(w_base[:n], dtype=np.float64)
    wa = np.asarray(w_asp[:n], dtype=np.float64)
    win = np.hanning(1024)
    hop = 240
    n_fr = max(1, (n - 1024) // hop + 1)
    freqs = np.fft.rfftfreq(1024, 1.0 / SR_24K)
    har_m = (freqs >= 300.0) & (freqs <= 3500.0)
    noi_m = (freqs >= 4500.0) & (freqs <= 10000.0)
    v_100 = np.repeat(np.asarray(v_50, dtype=np.float32) > 0.5, 2)
    har_diffs, noi_lifts = [], []
    for t in range(n_fr):
        if t < len(v_100) and not v_100[t]:
            continue
        s0 = t * hop
        sb = np.abs(np.fft.rfft(wb[s0 : s0 + 1024] * win)) ** 2
        sa = np.abs(np.fft.rfft(wa[s0 : s0 + 1024] * win)) ** 2
        lb = 10.0 * np.log10(sb + 1e-12)
        la = 10.0 * np.log10(sa + 1e-12)
        har_diffs.append(float(np.mean(np.abs(la[har_m] - lb[har_m]))))
        noi_lifts.append(float(np.mean(la[noi_m] - lb[noi_m])))
    rms_b = 20.0 * math.log10(float(np.sqrt(np.mean(wb * wb) + 1e-12)))
    rms_a = 20.0 * math.log10(float(np.sqrt(np.mean(wa * wa) + 1e-12)))
    return {
        "noi_lift_4p5_10k_db": round(float(np.mean(noi_lifts)) if noi_lifts else 0.0, 2),
        "har_drift_0p3_3p5k_db": round(float(np.mean(har_diffs)) if har_diffs else 0.0, 2),
        "rms_shift_db": round(rms_a - rms_b, 2),
    }


class _AuditionRegistry:
    """Writes 24 kHz PCM_16 audition WAVs compatible with `core23_monitor.py`."""

    def __init__(self, out_dir: Path) -> None:
        self.out_dir = out_dir
        self.cards: dict[str, dict[str, Any]] = {}

    def save(self, stem: str, title: str, group: str, role: str, wav_24k: np.ndarray, *, normalize_lufs: bool = True) -> Path:
        if not SAFE_STEM_RE.fullmatch(stem):
            raise ValueError(f"Unsafe audition stem: {stem}")
        self.out_dir.mkdir(parents=True, exist_ok=True)
        w = np.asarray(wav_24k, dtype=np.float32).reshape(-1)
        if not np.all(np.isfinite(w)):
            raise ValueError(f"Non-finite audio for {stem}_{role}")
        if normalize_lufs:
            rms = float(np.sqrt(np.mean(w * w) + 1e-12))
            pk = float(np.max(np.abs(w)) + 1e-8)
            gain = min((10.0 ** (-16.5 / 20.0)) / max(rms, 1e-6), 0.90 / pk, 12.6)
            w_out = np.clip(w * gain, -0.95, 0.95).astype(np.float32)
        else:
            pk = float(np.max(np.abs(w)) + 1e-8)
            w_out = (w * (0.95 / pk) if pk > 0.95 else w).astype(np.float32)
        fname = f"{stem}_{role}.wav"
        wp = self.out_dir / fname
        sf.write(str(wp), w_out, SR_24K, subtype="PCM_16")
        card = self.cards.setdefault(
            stem,
            {
                "id": stem,
                "title": title,
                "group": group,
                "seconds": round(len(w_out) / float(SR_24K), 2),
                "sr_label": "24 kHz",
                "tracks": {},
            },
        )
        card["tracks"][role] = {"label": TRACK_LABEL[role], "file": fname}
        return wp

    def manifest(self) -> dict[str, Any]:
        items = []
        for stem, card in self.cards.items():
            tracks = [card["tracks"][r] for r in ("gt", "core22", "core23") if r in card["tracks"]]
            items.append({**card, "tracks": tracks})
        return {"schema": "core23_e1_audition_manifest_v1", "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"), "items": items}


class _Core23EvalCtx:
    """Strictly isolated Core 2.2 (frozen) vs Core 2.3 (staging) inference context."""

    def __init__(self, staging_root: Path, device_str: str = "cpu") -> None:
        stg_m = staging_root / "models"
        stg_s = staging_root / "speakers"
        self.paths_by_tag: dict[str, dict[str, Path]] = {
            "core22": {
                "v2t": MODELS_PROD / "Vox2Tract-Lite" / "vox2tract_lite.onnx",
                "va": MODELS_PROD / "Vox2Align-Lite" / "vox2align_lite_v2.onnx",
                "va_vocab": MODELS_PROD / "Vox2Align-Lite" / "vox2align_m33_vocab.json",
                "i2t": MODELS_PROD / "IPA2Tract-Lite" / "ipa2tract_lite.onnx",
                "i2t_poses": MODELS_PROD / "IPA2Tract-Lite" / "canonical_m33_poses_narrow.json",
                "t2v": MODELS_PROD / "Tract2Vox-Lite" / "tract2vox_lite.onnx",
                "t2v_nsf": MODELS_PROD / "Tract2Vox-Lite" / "tract2vox_m33_24k_nsf_params.json",
                "spk": MODELS_PROD / "Vox2Spk-Lite" / "vox2spk_lite.onnx",
                "t2p": MODELS_PROD / "Text2Prosody-Lite" / "text2prosody_lite.onnx",
                "spk_male": SPEAKERS_PROD / "default-male.spk.json",
                "spk_female": SPEAKERS_PROD / "default-female.spk.json",
            },
            "core23": {
                "v2t": stg_m / "Vox2Tract-Lite" / "vox2tract_lite.onnx",
                "va": stg_m / "Vox2Align-Lite" / "vox2align_lite_v2.onnx",
                "va_vocab": stg_m / "Vox2Align-Lite" / "vox2align_m33_vocab.json",
                "i2t": stg_m / "IPA2Tract-Lite" / "ipa2tract_lite.onnx",
                "i2t_poses": stg_m / "IPA2Tract-Lite" / "canonical_m33_poses_narrow.json",
                "t2v": stg_m / "Tract2Vox-Lite" / "tract2vox_lite.onnx",
                "t2v_nsf": stg_m / "Tract2Vox-Lite" / "tract2vox_m33_24k_nsf_params.json",
                "spk": stg_m / "Vox2Spk-Lite" / "vox2spk_lite.onnx",
                "t2p": stg_m / "Text2Prosody-Lite" / "text2prosody_lite.onnx",
                "spk_male": stg_s / "default-male.spk.json",
                "spk_female": stg_s / "default-female.spk.json",
            },
        }
        self.area_path = MODELS_PROD / "IPA2Tract-Lite" / "tract2area_proxy.onnx"
        missing = []
        for tag, mp in self.paths_by_tag.items():
            for k, p in mp.items():
                if not p.is_file():
                    missing.append(f"{tag}.{k}: {p}")
        if not self.area_path.is_file():
            missing.append(f"area: {self.area_path}")
        if missing:
            raise FileNotFoundError("Missing model/sidecar files for E1 benchmark:\n  " + "\n  ".join(missing))

        self.device = torch.device("cuda" if (device_str == "cuda" and torch.cuda.is_available()) else "cpu")
        self.ac_fe = TorchAcoustic165Core2Frontend(self.device)
        self.sess: dict[str, dict[str, ort.InferenceSession]] = {}
        self.nsf: dict[str, dict[str, Any]] = {}
        self.preset_spk: dict[str, dict[str, np.ndarray]] = {}
        self.pose_banks: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
        for tag in SYS_TAGS:
            pm = self.paths_by_tag[tag]
            self.sess[tag] = {
                "v2t": _ort_cpu(pm["v2t"]),
                "va": _ort_cpu(pm["va"]),
                "i2t": _ort_cpu(pm["i2t"]),
                "t2v": _ort_cpu(pm["t2v"]),
                "spk": _ort_cpu(pm["spk"]),
                "t2p": _ort_cpu(pm["t2p"]),
            }
            self.nsf[tag] = get_nsf_params(pm["t2v_nsf"])
            self.preset_spk[tag] = {
                "male": load_speaker_profile_embedding(pm["spk_male"]),
                "female": load_speaker_profile_embedding(pm["spk_female"]),
            }
            self.pose_banks[tag] = _load_pose_bank_json(pm["i2t_poses"])
        self.s_area = _ort_cpu(self.area_path)

    def resolve_audit(self) -> dict[str, Any]:
        out: dict[str, Any] = {}
        for tag in SYS_TAGS:
            out[tag] = {
                k: {"path": _rel_repo(p), "bytes": int(p.stat().st_size), "sha256": _sha256_file(p)}
                for k, p in self.paths_by_tag[tag].items()
            }
        return out

    def extract_spk(self, tag: str, w16: np.ndarray) -> np.ndarray:
        lm = ofr.extract_cmn_logmel_spk(np.asarray(w16, dtype=np.float32))
        emb = self.sess[tag]["spk"].run(["spk_emb"], {"log_mel": np.ascontiguousarray(lm, dtype=np.float32)})[0][0]
        emb = np.asarray(emb, dtype=np.float32).reshape(-1)
        return (emb / max(float(np.linalg.norm(emb)), 1e-8)).astype(np.float32)

    def fe_np(self, w16: np.ndarray, f0: np.ndarray, v: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        t = len(w16) // HOP_16K
        wt = torch.from_numpy(w16[: t * HOP_16K][None]).to(self.device)
        vt = torch.ones((1, t), dtype=torch.bool, device=self.device)
        ft = torch.from_numpy(np.where(v[:t], f0[:t], 125.0).astype(np.float32)[None]).to(self.device)
        vft = torch.from_numpy(v[:t].astype(bool)[None]).to(self.device)
        with torch.no_grad():
            ac, _ = self.ac_fe(wt, vt)
            p4 = compute_pitch_cues_torch(wt, ft, vft)
            return ac.cpu().numpy().astype(np.float32), p4.cpu().numpy().astype(np.float32)

    def infer_v2t(self, tag: str, w16: np.ndarray, f0: np.ndarray, v: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        ac, p4 = self.fe_np(w16, f0, v)
        m33_n, a65_l = self.sess[tag]["v2t"].run(["m33_norm", "areas65_log1p"], {"acoustic_165": ac, "pitch_4": p4})
        return np.clip(m33_n[0].astype(np.float32), -1.0, 1.0), np.expm1(np.clip(a65_l[0].astype(np.float32), 0.0, 5.0))

    def synth_24k(self, tag: str, m33_n: np.ndarray, f0_hz: np.ndarray, voiced: np.ndarray, spk_emb: np.ndarray, *, seed: int = 20261212) -> np.ndarray:
        return synthesize_tract2vox_m33_24k_session(self.sess[tag]["t2v"], self.nsf[tag], m33_n, f0_hz, voiced, spk_emb, seed=seed)

    def area6_50(self, m33_n: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        a6, a50 = self.s_area.run(["area_cm2", "areas50_cm2"], {"tract20_norm": np.ascontiguousarray(m33_n[None, :, :20], dtype=np.float32)})
        return a6[0].astype(np.float32), a50[0].astype(np.float32)


def _load16_24(p: Path) -> tuple[np.ndarray, np.ndarray]:
    y, sr = sf.read(str(p), dtype="float32")
    if y.ndim > 1:
        y = y.mean(axis=1)
    g16, g24 = gcd(int(sr), SR_16K), gcd(int(sr), SR_24K)
    return resample_poly(y, SR_16K // g16, int(sr) // g16).astype(np.float32), resample_poly(y, SR_24K // g24, int(sr) // g24).astype(np.float32)


def _synth_ipa_seq(
    ctx: _Core23EvalCtx,
    tag: str,
    ph_syms: list[str],
    frames_per_phone: list[int],
    rel_frames_map: dict[int, int],
    feat32_mat: np.ndarray,
    stop_meta: dict[int, dict[str, Any]],
    spk_emb: np.ndarray,
    *,
    f0_hz: float = 135.0,
    seed: int = 20261212,
    pad_head: int = 4,
    pad_tail: int = 4,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[tuple[int, int, str]]]:
    sym2id = {s: i for i, s in enumerate(ALIGN_M33_VOCAB)}
    pose_b, cl_b, asp_b = ctx.pose_banks[tag]
    ph_list: list[int] = [SIL_ID] * pad_head
    ph_u8_list: list[int] = [0] * pad_head
    spans: list[tuple[int, int, str]] = []
    for idx_p, (s_raw, nf) in enumerate(zip(ph_syms, frames_per_phone)):
        s = FORTIS_REMAP.get(s_raw, s_raw)
        pid = sym2id[s]
        mc = stop_meta[pid]
        t0 = len(ph_list)
        ph_list.extend([pid] * nf)
        flags = [BIT_VOICED if mc["is_voiced"] else 0] * nf
        if mc["is_stop"]:
            rf = min(nf - 1, rel_frames_map.get(idx_p, 2))
            cf = nf - rf
            for k in range(cf):
                flags[k] |= BIT_CLOSURE
            for k in range(cf, nf):
                flags[k] |= (BIT_ASPIRATION if mc["is_aspirated"] else BIT_RELEASE)
        ph_u8_list.extend(flags)
        spans.append((t0, t0 + nf, s))
    ph_list.extend([SIL_ID] * pad_tail)
    ph_u8_list.extend([0] * pad_tail)

    ph = np.array(ph_list, dtype=np.uint8)
    ph_u8 = np.array(ph_u8_list, dtype=np.uint8)
    is_v = np.array([pid != SIL_ID and bool(stop_meta[int(pid)]["is_voiced"]) for pid in ph], dtype=bool)
    f0_q = np.where(is_v, np.round(f0_hz * 16.0), 0.0).astype(np.int16)
    c108, xb, pm, _, _ = _build_v4_frame_conditioning(ph, ph_u8, f0_q, np.zeros((len(ph), 33), np.float32), feat32_mat, pose_b, cl_b, asp_b, None)
    m_hat = np.clip(ctx.sess[tag]["i2t"].run(["m33_norm"], {"cond_108": c108[None], "x_base_33": xb[None], "pin_mask_33": pm[None]})[0][0].astype(np.float32), -1.0, 1.0)
    w24 = ctx.synth_24k(tag, m_hat, np.full(len(m_hat), f0_hz, np.float32), is_v.astype(np.float32), spk_emb, seed=seed)
    return w24, m_hat, ph, spans


# ── Pillar 1: USC-TIMIT 4-Spk EMA + 10-Spk rtMRI ─────────────────────────────
def run_pillar1_ema_and_mri(ctx: _Core23EvalCtx, *, smoke: bool = False) -> tuple[dict[str, Any], dict[str, Any]]:
    print("\n=== [Pillar 1a] USC-TIMIT 4-Spk EMA ===", flush=True)
    meta = json.loads((BENCH_DIR / "usc_ema_bench.json").read_text(encoding="utf-8"))
    npz = np.load(str(BENCH_DIR / "usc_ema_bench.npz"), allow_pickle=False)
    a_off, f_off = npz["audio_offsets"], npz["frame_offsets"]
    audio_i16, ema8_all, smask_all = npz["audio_i16"], npz["ema8_mm"].astype(np.float32), npz["speech_mask"].astype(bool)
    m33_pair_idx = [IDX[k] for k in ("JA", "LD", "TCX", "TCY", "TBX", "TBY", "TTX", "TTY")]

    if smoke:
        spk_cnt: Counter[str] = Counter()
        indexed = []
        for idx_i, it in enumerate(meta["items"]):
            sp = str(it["speaker"])
            if (len(spk_cnt) < 2 or sp in spk_cnt) and spk_cnt[sp] < 2:
                indexed.append((idx_i, it))
                spk_cnt[sp] += 1
            if len(indexed) >= 4:
                break
    else:
        indexed = list(enumerate(meta["items"]))

    sys_data: dict[str, list[dict[str, Any]]] = {t: [] for t in SYS_TAGS}
    for idx_i, it in indexed:
        w16 = audio_i16[int(a_off[idx_i]) : int(a_off[idx_i + 1])].astype(np.float32) / 32767.0
        ema8 = ema8_all[int(f_off[idx_i]) : int(f_off[idx_i + 1])]
        sm = smask_all[int(f_off[idx_i]) : int(f_off[idx_i + 1])]
        t_n = min(len(ema8), len(w16) // HOP_16K)
        w16, ema8, sm = w16[: t_n * HOP_16K], ema8[:t_n], sm[:t_n]
        f0, v = extract_m33_wide_f0_np(w16)
        for tag in SYS_TAGS:
            mn, _ = ctx.infer_v2t(tag, w16, f0, v)
            sys_data[tag].append({"speaker": it["speaker"], "m33_8": denormalize_m33(mn)[:, m33_pair_idx], "ema_8": ema8, "smask": sm})

    ema_out: dict[str, Any] = {}
    for tag in SYS_TAGS:
        ja_rs = []
        by_sp = defaultdict(list)
        for d in sys_data[tag]:
            sm = d["smask"]
            if int(np.sum(sm)) >= 10:
                ja_rs.append(_pearson(d["m33_8"][sm, 0], d["ema_8"][sm, 0]))
                by_sp[d["speaker"]].append((d["m33_8"][sm], d["ema_8"][sm]))
        loso_rs = []
        sp_keys = sorted(by_sp.keys())
        if len(sp_keys) >= 2:
            for sp_t in sp_keys:
                X_tr = np.concatenate([x for s in sp_keys if s != sp_t for x, _ in by_sp[s]], 0)
                Y_tr = np.concatenate([y for s in sp_keys if s != sp_t for _, y in by_sp[s]], 0)
                X_te = np.concatenate([x for x, _ in by_sp[sp_t]], 0)
                Y_te = np.concatenate([y for _, y in by_sp[sp_t]], 0)
                mx, my = X_tr.mean(0, keepdims=True), Y_tr.mean(0, keepdims=True)
                xc, yc = X_tr - mx, Y_tr - my
                W = np.linalg.solve(xc.T @ xc + 2.0 * np.eye(xc.shape[1]), xc.T @ yc)
                pred = (X_te - mx) @ W + my
                loso_rs.append(float(np.mean([_pearson(pred[:, c], Y_te[:, c]) for c in range(8)])))
        ema_out[tag] = {
            "ema_ja_pcc": round(float(np.mean(ja_rs)) if ja_rs else 0.0, 4),
            "loso_0dof_8ch_pcc": round(float(np.mean(loso_rs)) if loso_rs else 0.0, 4),
            "n_items": len(sys_data[tag]),
        }
    print("  EMA:", ema_out, flush=True)

    print("\n=== [Pillar 1b] 10-Speaker USC-TIMIT rtMRI Contours & Vowel Triangle ===", flush=True)
    va_vocab = load_vox2align_m33_vocab(ctx.paths_by_tag["core22"]["va"])
    sym2id = va_vocab["sym_to_id"]
    spks = ["F1", "M1"] if smoke else ["F1", "F2", "F3", "F4", "F5", "M1", "M2", "M3", "M4", "M5"]

    def _extract_mri_contour(trk_path: Path) -> tuple[np.ndarray, np.ndarray] | None:
        mat = sio.loadmat(str(trk_path), squeeze_me=True, struct_as_record=False)
        td = mat["trackdata"]
        fps = float(mat["videostruct"].framerate) if ("videostruct" in mat and hasattr(mat["videostruct"], "framerate")) else 23.18
        if not np.ndim(td):
            td = [td]
        n_f = len(td)
        if n_f < 20:
            return None
        times = np.zeros(n_f, dtype=np.float64)
        feats = np.zeros((n_f, 8), dtype=np.float64)
        for i in range(n_f):
            times[i] = (float(td[i].frameNo) - 1.0) / fps
            segs = td[i].contours.segment
            s0 = np.asarray(segs[0].v, dtype=np.float64)
            upper = np.concatenate([np.asarray(segs[1].v, dtype=np.float64), np.asarray(segs[2].v, dtype=np.float64)], axis=0)
            cx, cy = float(np.mean(s0[:, 0])), float(np.mean(s0[:, 1]))
            x_lo, x_hi = float(np.percentile(s0[:, 0], 5)), float(np.percentile(s0[:, 0], 95))
            t1, t2 = x_lo + (x_hi - x_lo) / 3.0, x_lo + 2.0 * (x_hi - x_lo) / 3.0
            dmin = cdist(s0, upper).min(axis=1)
            ma, mm, mp = s0[:, 0] <= t1, (s0[:, 0] > t1) & (s0[:, 0] <= t2), s0[:, 0] > t2
            tip = s0[s0[:, 0] <= np.percentile(s0[:, 0], 15)]
            feats[i] = [
                cx, cy, float(np.mean(tip[:, 0])), float(np.mean(tip[:, 1])), float(np.min(dmin)),
                float(np.min(dmin[ma])) if np.any(ma) else float(np.min(dmin)),
                float(np.min(dmin[mm])) if np.any(mm) else float(np.min(dmin)),
                float(np.min(dmin[mp])) if np.any(mp) else float(np.min(dmin)),
            ]
        return times, feats

    def _tri_metrics(M: np.ndarray, pids: np.ndarray) -> dict[str, float]:
        pts = {}
        for k, syms in (("i", ("i", "ɪ")), ("a", ("a", "ɑ", "æ")), ("u", ("u", "ʊ"))):
            ids = [sym2id[s] for s in syms if s in sym2id]
            m = np.isin(pids, ids)
            if int(np.sum(m)) < 10:
                return {"triangle_area": 0.0, "fisher_ratio": 0.0}
            pts[k] = M[m][:, [IDX["TCX"], IDX["TCY"]]]
        ci, ca, cu = pts["i"].mean(0), pts["a"].mean(0), pts["u"].mean(0)
        area = 0.5 * abs((ca[0] - ci[0]) * (cu[1] - ci[1]) - (cu[0] - ci[0]) * (ca[1] - ci[1]))
        grand = (ci + ca + cu) / 3.0
        sb = np.mean([np.sum((c - grand) ** 2) for c in (ci, ca, cu)])
        sw = np.mean([np.mean(np.sum((pts[k] - pts[k].mean(0)) ** 2, axis=1)) for k in ("i", "a", "u")])
        return {"triangle_area": round(float(area), 4), "fisher_ratio": round(float(sb / max(sw, 1e-6)), 4)}

    mri_modes = (("raw_audio", False),) if smoke else (("raw_audio", False), ("dpdfnet_audio", True))
    mri_out: dict[str, Any] = {}
    for audio_tag, use_dpdf in mri_modes:
        spk_stats: dict[str, dict[str, Any]] = {t: {} for t in SYS_TAGS}
        contours: dict[str, dict[str, Any]] = {}
        for spk in spks:
            wavs = sorted((MRI_ROOT / spk / "wav").glob("*.wav"))[: (2 if smoke else 10)]
            trk_dir = MRI_ROOT / spk / "tracks"
            loaded = []
            for wp in wavs:
                sig, sr = sf.read(str(wp), dtype="float32")
                if sig.ndim > 1:
                    sig = sig[:, 0]
                if use_dpdf:
                    sig = denoise_channel_dpdfnet(sig, sr).astype(np.float32)
                sig = sig / max(float(np.max(np.abs(sig))), 1e-6) * 0.9
                g = gcd(16000, int(sr))
                w16 = resample_poly(sig, 16000 // g, int(sr) // g).astype(np.float32)
                nf = len(w16) // HOP_16K
                w16 = w16[: nf * HOP_16K]
                f0, v = extract_m33_wide_f0_np(w16)
                ac0, p4 = ctx.fe_np(w16, f0, v)
                al = run_vox2align_m33_session(ctx.sess["core22"]["va"], ac0, p4, lang="en")
                sm = (1.0 / (1.0 + np.exp(-np.clip(al["speech_logit"], -20, 20)))) > 0.50
                lg = al["phone_frame_logits"].copy()
                lg[:, :2] = -1e9
                pids = np.argmax(lg, axis=1)
                trk_p = trk_dir / f"{wp.stem}_track.mat"
                trk = _extract_mri_contour(trk_p) if trk_p.is_file() else None
                loaded.append((w16, f0, v, sm, pids, trk))

            for tag in SYS_TAGS:
                Ms, Pids, mri_X, mri_Y = [], [], [], []
                for w16, f0, v, sm, pids, trk in loaded:
                    mn, _ = ctx.infer_v2t(tag, w16, f0, v)
                    mp = denormalize_m33(mn)
                    Ms.append(mp[sm]); Pids.append(pids[sm])
                    if trk is not None:
                        tmri, fmri = trk
                        idx50 = np.round(tmri * 50.0 - 0.5).astype(np.int64)
                        ok = (idx50 >= 0) & (idx50 < len(mp))
                        if int(np.sum(ok)) >= 20:
                            idx50 = idx50[ok]
                            sp_ok = sm[idx50]
                            if int(np.sum(sp_ok)) >= 15:
                                mri_X.append(mp[idx50[sp_ok], :20])
                                mri_Y.append(fmri[ok][sp_ok])
                spk_stats[tag][spk] = {"tri": _tri_metrics(np.concatenate(Ms, 0), np.concatenate(Pids, 0))}
                if mri_X:
                    lin_r, _ = _linear_cv_r(np.concatenate(mri_X, 0).astype(np.float64), np.concatenate(mri_Y, 0).astype(np.float64))
                    contours.setdefault(spk, {})[tag] = {"lin20_mri8_r": lin_r, "n_frames": int(sum(len(x) for x in mri_X))}

        summary_modes = {}
        f_keys = [s for s in ("F1", "F2", "F3", "F4", "F5") if s in spk_stats["core22"]]
        m_keys = [s for s in ("M1", "M2", "M3", "M4", "M5") if s in spk_stats["core22"]]
        for tag in SYS_TAGS:
            f5 = [spk_stats[tag][s] for s in f_keys]
            m5 = [spk_stats[tag][s] for s in m_keys]
            summary_modes[tag] = {
                "F5_tri_area": round(float(np.mean([x["tri"]["triangle_area"] for x in f5])), 4) if f5 else 0.0,
                "M5_tri_area": round(float(np.mean([x["tri"]["triangle_area"] for x in m5])), 4) if m5 else 0.0,
                "F5_fisher": round(float(np.mean([x["tri"]["fisher_ratio"] for x in f5])), 3) if f5 else 0.0,
                "M5_fisher": round(float(np.mean([x["tri"]["fisher_ratio"] for x in m5])), 3) if m5 else 0.0,
                "mean_contour_r": round(float(np.mean([contours[s][tag]["lin20_mri8_r"] for s in contours if tag in contours[s]])), 4) if contours else 0.0,
            }
        mri_out[audio_tag] = {"summary": summary_modes, "contours_by_spk": contours}
        print(f"  MRI [{audio_tag}]:", summary_modes, flush=True)
    return ema_out, mri_out


# ── Pillar 2: Held-Out UCLA EGG ──────────────────────────────────────────────
def run_pillar2_ucla_egg(ctx: _Core23EvalCtx, *, smoke: bool = False) -> dict[str, Any]:
    print("\n=== [Pillar 2] Held-Out UCLA EGG Phonation ===", flush=True)
    meta = json.loads((BENCH_DIR / "ucla_egg_bench.json").read_text(encoding="utf-8"))
    npz = np.load(str(BENCH_DIR / "ucla_egg_bench.npz"), allow_pickle=False)
    a_off, f_off = npz["audio_offsets"], npz["frame_offsets"]
    audio_i16, egg_shim, egg_v = npz["audio_i16"], npz["egg_shim_pct"], npz["egg_voiced"].astype(bool)
    items = meta["items"]
    indices = (
        [i for i, it in enumerate(items) if it["bucket"] == "modal_negative"][:12]
        + [i for i, it in enumerate(items) if it["bucket"] == "true_dp_creaky"][:12]
    ) if smoke else list(range(len(items)))

    res_sys: dict[str, dict[str, list[float]]] = {t: defaultdict(list) for t in SYS_TAGS}
    egg_shim_all: list[float] = []
    shim_by_tag: dict[str, list[float]] = {t: [] for t in SYS_TAGS}
    for idx_i in indices:
        it = items[idx_i]
        w16 = audio_i16[int(a_off[idx_i]) : int(a_off[idx_i + 1])].astype(np.float32) / 32767.0
        ev = egg_v[int(f_off[idx_i]) : int(f_off[idx_i + 1])]
        esh = egg_shim[int(f_off[idx_i]) : int(f_off[idx_i + 1])]
        t_n = min(len(ev), len(w16) // HOP_16K)
        if t_n < 6 or int(np.sum(ev[:t_n])) < 4:
            continue
        w16, ev, esh = w16[: t_n * HOP_16K], ev[:t_n], esh[:t_n]
        f0, v = extract_m33_wide_f0_np(w16)
        bkt = it["bucket"]
        egg_shim_all.append(float(np.median(esh[ev])))
        for tag in SYS_TAGS:
            mn, _ = ctx.infer_v2t(tag, w16, f0, v)
            mp = denormalize_m33(mn)
            dp_clip = float(np.percentile(mp[ev, IDX["DP"]], 85))
            if bkt == "modal_negative":
                res_sys[tag]["modal_dp"].append(dp_clip)
                res_sys[tag]["modal_fp"].append(1.0 if dp_clip > 0.25 else 0.0)
            elif bkt == "true_dp_creaky":
                res_sys[tag]["creak_dp"].append(dp_clip)
            shim_by_tag[tag].append(float(np.median(mp[ev, IDX["SHIM"]])))

    out = {}
    for tag in SYS_TAGS:
        d = res_sys[tag]
        sp_r, _ = spearmanr(egg_shim_all, shim_by_tag[tag])
        auc_v = _roc_auc(np.array(d["creak_dp"]), np.array(d["modal_dp"]))
        out[tag] = {
            "dp_roc_auc": round(0.0 if not math.isfinite(auc_v) else auc_v, 4),
            "modal_dp_fp_rate_gt025": round(float(np.mean(d["modal_fp"])), 4) if d["modal_fp"] else 0.0,
            "modal_dp_median": round(float(np.median(d["modal_dp"])), 4) if d["modal_dp"] else 0.0,
            "creak_dp_median": round(float(np.median(d["creak_dp"])), 4) if d["creak_dp"] else 0.0,
            "egg_shim_spearman_r": round(float(sp_r) if np.isfinite(sp_r) else 0.0, 4),
        }
    print("  UCLA EGG:", out, flush=True)
    return out


# ── Pillar 3: Blind IPA-213 Dual-Rubric ([22:34] + [22:36]) & Aligner ────────
def run_pillar3_ipa213_and_aligner(ctx: _Core23EvalCtx, *, smoke: bool = False) -> dict[str, Any]:
    print("\n=== [Pillar 3] Blind IPA-213 Dual-Rubric ([22:34] & [22:36]) + Aligner Audit ===", flush=True)
    entries = [e for e in irl.index() if e.get("exists") and not e.get("excluded") and not e.get("voqs")]

    def _place_e14(prompt: str, group: str) -> str:
        if "元音" in group:
            return "vowel"
        desc = prompt.split("|")[-1] if "|" in prompt else prompt
        if "双唇" in desc or "唇齿" in desc or "齿唇" in desc:
            return "labial"
        if "龈后" in desc or "卷舌" in desc or "齿龈" in desc or "齿间" in desc or "齿" in desc:
            return "coronal"
        if "龈腭" in desc or "硬腭" in desc or "软腭" in desc or "小舌" in desc:
            return "dorsal"
        return "other"

    def _place_9(prompt: str, group: str) -> str:
        if "元音" in group:
            return "vowel"
        desc = prompt.split("|")[-1] if "|" in prompt else prompt
        for kw, lbl in (
            ("双唇", "双唇"), ("唇齿", "双唇"), ("齿唇", "双唇"),
            ("卷舌", "卷舌"), ("龈后", "龈后"), ("龈腭", "龈腭"),
            ("硬腭", "硬腭"), ("软腭", "软腭"), ("小舌", "小舌"),
        ):
            if kw in desc:
                return lbl
        if "舌唇" in desc or "齿龈" in desc or "齿间" in desc or "齿" in desc:
            return "齿及齿龈"
        if "咽" in desc or "会厌" in desc or "声门" in desc or "喉" in desc:
            return "咽及喉"
        return "其他"

    def _velar_strict(prompt: str) -> bool:
        desc = prompt.split("|")[-1] if "|" in prompt else prompt
        return "软腭" in desc and "小舌" not in desc

    def _tube_place(a50_row: np.ndarray, *, velar_hi: int) -> str:
        scores = {
            "labial": float(np.min(a50_row[46:50])),
            "coronal": float(np.min(a50_row[36:46])),
            "velar": float(np.min(a50_row[22:velar_hi])),
        }
        return min(scores, key=lambda k: scores[k])

    if smoke:
        picked = []
        seen: Counter[str] = Counter()
        for e in entries:
            if "元音" in e["group"]:
                continue
            p9 = _place_9(e["prompt"], e["group"])
            if seen[p9] < 3:
                picked.append(e)
                seen[p9] += 1
        entries_use = picked[:28]
    else:
        entries_use = entries

    def _empty_rubric() -> dict[str, Any]:
        return {
            "all_c_ok": [], "stop_ok": [], "velar_ok": [], "velar_to_labial": [],
            "p9_ok": defaultdict(int), "p9_n": defaultdict(int),
        }

    stats: dict[str, dict[str, dict[str, Any]]] = {
        tag: {"legacy_22_34": _empty_rubric(), "wide_22_36": _empty_rubric()}
        for tag in SYS_TAGS
    }

    for e in entries_use:
        w16 = ofr.load_audio_16k(irl.recording_path(e), max_duration_sec=30.0)
        nf = len(w16) // HOP_16K
        w16 = w16[: nf * HOP_16K]
        f0, v = extract_m33_wide_f0_np(w16)
        grp, pr = e["group"], e["prompt"]
        exp_z = _place_e14(pr, grp)
        sub_p9 = _place_9(pr, grp)
        is_vel = _velar_strict(pr)
        is_stop = ("塞音" in grp) or ("塞擦" in grp)
        is_cons = "元音" not in grp
        if not is_cons or exp_z not in ("labial", "coronal", "dorsal"):
            continue
        exp_tube = "velar" if exp_z == "dorsal" else exp_z

        a_by_tag: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        for tag in SYS_TAGS:
            mn, _ = ctx.infer_v2t(tag, w16, f0, v)
            a_by_tag[tag] = ctx.area6_50(mn)

        for ph in e.get("phones", []):
            if str(ph["label"]).strip() == "a":
                continue
            i0 = max(0, min(nf - 1, int(round(float(ph["start_s"]) * 50.0))))
            i1 = max(i0 + 1, min(nf, int(round(float(ph["end_s"]) * 50.0))))
            for tag in SYS_TAGS:
                a6, a50 = a_by_tag[tag]
                t_min = i0 + int(np.argmin(a6[i0:i1, 0]))
                row50 = a50[t_min]
                for rname, vhi in (("legacy_22_34", 34), ("wide_22_36", 36)):
                    st = stats[tag][rname]
                    pred_t = _tube_place(row50, velar_hi=vhi)
                    ok = int(pred_t == exp_tube)
                    st["all_c_ok"].append(ok)
                    if is_stop:
                        st["stop_ok"].append(ok)
                    if is_vel:
                        st["velar_ok"].append(ok)
                        st["velar_to_labial"].append(int(pred_t == "labial"))
                    st["p9_n"][sub_p9] += 1
                    st["p9_ok"][sub_p9] += ok

    ipa_res: dict[str, Any] = {t: {} for t in SYS_TAGS}
    for tag in SYS_TAGS:
        for rname in ("legacy_22_34", "wide_22_36"):
            st = stats[tag][rname]
            by_p9 = {
                p9: {"n": int(st["p9_n"][p9]), "acc": round(st["p9_ok"][p9] / max(1, st["p9_n"][p9]), 4)}
                for p9 in sorted(st["p9_n"].keys())
            }
            ipa_res[tag][rname] = {
                "tube_all_c_place_acc": round(float(np.mean(st["all_c_ok"])) if st["all_c_ok"] else 0.0, 4),
                "tube_stop_place_acc": round(float(np.mean(st["stop_ok"])) if st["stop_ok"] else 0.0, 4),
                "tube_velar_place_acc": round(float(np.mean(st["velar_ok"])) if st["velar_ok"] else 0.0, 4),
                "tube_velar_to_labial": round(float(np.mean(st["velar_to_labial"])) if st["velar_to_labial"] else 0.0, 4),
                "palatal_acc": by_p9.get("硬腭", {}).get("acc", 0.0),
                "by_place_9": by_p9,
            }

    # Aligner zero-fortis & -36 dB noise FP audit
    va_vocab = load_vox2align_m33_vocab(ctx.paths_by_tag["core23"]["va"])
    fortis_ids = sorted(va_vocab["sym_to_id"][s] for s in va_vocab["vocab"] if "\u0348" in s)
    fortis_audit: dict[str, Any] = {"val_items_checked": 0, "core22_fortis_frames": 0, "core23_fortis_frames": 0, "core23_max_fortis_logit": -999.0}
    if KO_VAL_SHARD.is_file():
        sh = torch.load(str(KO_VAL_SHARD), map_location="cpu", weights_only=False)
        raw_items = sh.get("items", sh) if isinstance(sh, dict) else sh
        ko_items = list(raw_items)[: (6 if smoke else 48)]
        del sh
        for r in ko_items:
            w16_k = np.asarray(r["wav_i16"], dtype=np.float32) / 32767.0
            nf_k = len(w16_k) // HOP_16K
            if nf_k < 20:
                continue
            w16_k = w16_k[: nf_k * HOP_16K]
            f0_k, v_k = extract_m33_wide_f0_np(w16_k)
            ac_np, p4_np = ctx.fe_np(w16_k, f0_k, v_k)
            fortis_audit["val_items_checked"] += 1
            for tag in SYS_TAGS:
                raw_lg = run_vox2align_m33_session(ctx.sess[tag]["va"], ac_np, p4_np, lang="ko")["phone_frame_logits"]
                if tag == "core23":
                    fortis_audit["core23_max_fortis_logit"] = round(max(fortis_audit["core23_max_fortis_logit"], float(np.max(raw_lg[:, fortis_ids]))), 3)
                lg = raw_lg.copy()
                lg[:, :2] = -1e9
                fortis_audit[f"{tag}_fortis_frames"] += int(sum(1 for p in np.argmax(lg, axis=1) if int(p) in fortis_ids))

    rng = np.random.default_rng(20261225)
    noise_fp = {t: [] for t in SYS_TAGS}
    for _ in range(3 if smoke else 8):
        wn = (rng.standard_normal(SR_16K * 2).astype(np.float32)) * (10.0 ** (-36.0 / 20.0))
        f0_n, v_n = extract_m33_wide_f0_np(wn)
        ac_n, p4_n = ctx.fe_np(wn, f0_n, v_n)
        for tag in SYS_TAGS:
            sl = run_vox2align_m33_session(ctx.sess[tag]["va"], ac_n, p4_n, lang="auto")["speech_logit"]
            noise_fp[tag].append(float(np.mean((1.0 / (1.0 + np.exp(-np.clip(sl, -20, 20)))) > 0.50)))

    print("  IPA-213 C23 legacy[22:34]:", ipa_res["core23"]["legacy_22_34"]["tube_all_c_place_acc"], "palatal:", ipa_res["core23"]["legacy_22_34"]["palatal_acc"], flush=True)
    return {
        "ipa213_dual_rubric": ipa_res,
        "aligner_korean_zero_fortis": fortis_audit,
        "aligner_noise_36db_fp": {k: round(float(np.mean(v)), 5) for k, v in noise_fp.items()},
    }


# ── Pillar 4: Full-Stack Demos, Singing, ASP_G, VoQS, VCV, Prosody, WideF0 ──
def run_pillar4_fullstack(ctx: _Core23EvalCtx, aud: _AuditionRegistry, wavlm: FrozenWavLM25, *, smoke: bool = False) -> dict[str, Any]:
    print("\n=== [Pillar 4] Full-Stack Demos, VCV, Singing, ASP_G, VoQS, §6.9 Sentence, Prosody & WideF0 ===", flush=True)
    feat32_mat = build_vocab_feat32_matrix()
    stop_meta = _classify_vocab_meta_v22(feat32_mat)
    sym2id = {s: i for i, s in enumerate(ALIGN_M33_VOCAB)}

    # 4a. 5-Demo Closed-Loop Resynthesis (strictly isolated v3.1 vs v3.4 speakers)
    demo_specs = (
        ("chunjiang_spkA", REPO_ROOT / "public" / "onboarding" / "demo_zh_spkA.mp3"),
        ("english_demo", REPO_ROOT / "public" / "onboarding" / "demo_en.mp3"),
    ) if smoke else (
        ("chunjiang_spkA", REPO_ROOT / "public" / "onboarding" / "demo_zh_spkA.mp3"),
        ("male_spkB", REPO_ROOT / "public" / "onboarding" / "demo_zh_spkB.mp3"),
        ("english_demo", REPO_ROOT / "public" / "onboarding" / "demo_en.mp3"),
    )
    demo_data: dict[str, dict[str, Any]] = {}
    for cid, p in demo_specs:
        w16, w24 = _load16_24(p)
        if smoke:
            w16, w24 = w16[: 3 * SR_16K], w24[: 3 * SR_24K]
        demo_data[cid] = {"w16": w16, "w24": w24}
    if not smoke:
        ema_m = json.loads((BENCH_DIR / "usc_ema_bench.json").read_text(encoding="utf-8"))
        ema_npz = np.load(str(BENCH_DIR / "usc_ema_bench.npz"), allow_pickle=False)
        for idx_i, it in enumerate(ema_m["items"]):
            ck = f"ema_{it['speaker']}"
            if it["speaker"] in ("f1", "f5") and ck not in demo_data:
                w16_f = (ema_npz["audio_i16"][int(ema_npz["audio_offsets"][idx_i]) : int(ema_npz["audio_offsets"][idx_i + 1])].astype(np.float32) / 32767.0)[: 6 * SR_16K]
                demo_data[ck] = {"w16": w16_f, "w24": resample_poly(w16_f, 3, 2).astype(np.float32)[: 6 * SR_24K]}

    demos_res: dict[str, dict[str, Any]] = {t: {} for t in SYS_TAGS}
    for cid, d in demo_data.items():
        f0, v = extract_m33_wide_f0_np(d["w16"])
        d["f0"], d["v"] = f0, v.astype(np.float32)
        spk_judge_v34_gt = ctx.extract_spk("core23", d["w16"])
        aud.save(f"demo_{cid}", f"闭环重合成 {cid}", "5-Demo 闭环重合成", "gt", d["w24"])
        for tag in SYS_TAGS:
            d[f"spk_{tag}"] = ctx.extract_spk(tag, d["w16"])
            d[f"m33_{tag}"] = ctx.infer_v2t(tag, d["w16"], f0, v)[0]
            w24_h = ctx.synth_24k(tag, d[f"m33_{tag}"], f0, d["v"], d[f"spk_{tag}"], seed=20261212)
            w16_h = resample_poly(w24_h, 2, 3).astype(np.float32)
            n16 = min(len(d["w16"]), len(w16_h))
            with torch.inference_mode():
                feats = wavlm.extract(torch.from_numpy(np.stack([d["w16"][:n16], w16_h[:n16]])).to(ctx.device))
                w6 = F.layer_norm(feats[:, 6].float(), (1024,)) * 0.25
                w24f = feats[:, 24].float()
                l24_v = float(F.cosine_similarity(w24f[1:2], w24f[0:1], dim=-1).mean())
                l6_v = float(F.cosine_similarity(w6[1:2], w6[0:1], dim=-1).mean())
            ba = _band_audit_24k(w24_h, ref_w24=d["w24"], unv_mask=(~(v > 0.5)))
            demos_res[tag][cid] = {
                "pesq": round(float(pesq_fn(16000, d["w16"][:n16], w16_h[:n16], "wb")), 3),
                "stoi": round(float(stoi_fn(d["w16"][:n16], w16_h[:n16], 16000, extended=False)), 4),
                "lsd_db": round(_compute_lsd_24k_db(d["w24"], w24_h), 2),
                "active_lsd_db": round(_compute_active_lsd_24k_db(d["w24"], w24_h), 2),
                "wavlm_l24": round(l24_v, 4),
                "wavlm_l6": round(l6_v, 4),
                "spk_cos_own": round(float(np.dot(ctx.extract_spk(tag, w16_h), d[f"spk_{tag}"])), 4),
                "spk_cos_v34_judge": round(float(np.dot(ctx.extract_spk("core23", w16_h), spk_judge_v34_gt)), 4),
                "snr_db": round(_pause_snr_db(d["w24"], w24_h), 1),
                **ba,
            }
            aud.save(f"demo_{cid}", f"闭环重合成 {cid}", "5-Demo 闭环重合成", tag, w24_h)

    # 4b. Full-Stack blind_vcv_vl6 + #CV + Voiced Stops + Weak Fricatives + Onset /ŋ/
    vcv_specs = (
        ("apa", ["a", "p", "a"], [9, 6, 9], {1: 2}, "p", False),
        ("apʰa", ["a", "pʰ", "a"], [9, 8, 9], {1: 4}, "pʰ", False),
        ("ata", ["a", "t", "a"], [9, 6, 9], {1: 2}, "t", False),
        ("aka", ["a", "k", "a"], [9, 6, 9], {1: 2}, "k", False),
        ("aɡa", ["a", "ɡ", "a"], [9, 6, 9], {1: 2}, "ɡ", False),
        ("ada", ["a", "d", "a"], [9, 6, 9], {1: 2}, "d", False),
    ) if smoke else (
        ("apa", ["a", "p", "a"], [9, 6, 9], {1: 2}, "p", False),
        ("apʰa", ["a", "pʰ", "a"], [9, 8, 9], {1: 4}, "pʰ", False),
        ("ata", ["a", "t", "a"], [9, 6, 9], {1: 2}, "t", False),
        ("atʰa", ["a", "tʰ", "a"], [9, 8, 9], {1: 4}, "tʰ", False),
        ("aka", ["a", "k", "a"], [9, 6, 9], {1: 2}, "k", False),
        ("akʰa", ["a", "kʰ", "a"], [9, 8, 9], {1: 4}, "kʰ", False),
        ("#pʰa", ["pʰ", "a"], [8, 9], {0: 4}, "pʰ", True),
        ("#tʰa", ["tʰ", "a"], [8, 9], {0: 4}, "tʰ", True),
        ("#kʰa", ["kʰ", "a"], [8, 9], {0: 4}, "kʰ", True),
        ("aɡa", ["a", "ɡ", "a"], [9, 6, 9], {1: 2}, "ɡ", False),
        ("oɡo", ["o", "ɡ", "o"], [9, 6, 9], {1: 2}, "ɡ", False),
        ("uɡu", ["u", "ɡ", "u"], [9, 6, 9], {1: 2}, "ɡ", False),
        ("ada", ["a", "d", "a"], [9, 6, 9], {1: 2}, "d", False),
    )
    vcv_res: dict[str, dict[str, Any]] = {t: {} for t in SYS_TAGS}
    for cname, syms, lens, rmap, tgt, is_init in vcv_specs:
        c_idx = 0 if is_init else 1
        rel_f = rmap.get(c_idx, 2)
        cl_f = lens[c_idx] - rel_f
        for tag in SYS_TAGS:
            w24, m_hat, _, spans = _synth_ipa_seq(ctx, tag, syms, lens, rmap, feat32_mat, stop_meta, ctx.preset_spk[tag]["male"], f0_hz=135.0, seed=20261212)
            a6, _ = ctx.area6_50(m_hat)
            c0, c1 = spans[c_idx][0], spans[c_idx][1]
            ac_m = _measure_stop_acoustics(w24, c0, cl_f, rel_f, vowel_after=is_init)
            w16 = resample_poly(w24, 2, 3).astype(np.float32)
            w16 = w16[: (len(w16) // HOP_16K) * HOP_16K]
            f0_s, v_s = extract_m33_wide_f0_np(w16)
            ac_np, p4_np = ctx.fe_np(w16, f0_s, v_s)
            probs = {}
            for va_tag in SYS_TAGS:
                lgs = run_vox2align_m33_session(ctx.sess[va_tag]["va"], ac_np, p4_np, lang="auto")["phone_frame_logits"]
                sl = lgs[max(0, c0 - 1) : min(len(lgs), c1 + 2)].copy()
                sl[:, :2] = -1e9
                sl -= np.max(sl, axis=1, keepdims=True)
                pr = np.exp(sl) / np.sum(np.exp(sl), axis=1, keepdims=True)
                probs[f"va_{va_tag}_p_target"] = round(float(np.max(pr[:, sym2id[tgt]])), 4)
                if tgt == "ɡ":
                    probs[f"va_{va_tag}_p_ng"] = round(float(np.max(pr[:, sym2id["ŋ"]])), 4)
            vcv_res[tag][cname] = {
                "cl_min_oral_cm2": round(float(np.min(a6[c0 : c0 + cl_f, 0])), 4),
                "cl_min_dorsal_cm2": round(float(np.min(a6[c0 : c0 + cl_f, 3])), 4),
                "cl_nasal_max_cm2": round(float(np.max(a6[c0:c1, 5])), 4),
                **ac_m,
                **probs,
            }
            if cname in ("ata", "apʰa", "akʰa", "aɡa", "ada"):
                safe_c = cname.replace("ʰ", "h").replace("ɡ", "g")
                aud.save(f"ipa_vcv_{safe_c}", f"塞音 VCV [{cname}]", "塞音与协同构音", tag, w24)

    # Weak fricatives & Old Chinese onset /ŋ/
    fric_syms = ("f", "s", "ɕ") if smoke else ("f", "θ", "x", "h", "s", "ʂ", "ɕ")
    fric_res: dict[str, dict[str, Any]] = {t: {} for t in SYS_TAGS}
    for fs in fric_syms:
        for tag in SYS_TAGS:
            w24, m_hat, _, spans = _synth_ipa_seq(ctx, tag, ["a", fs, "a"], [9, 7, 9], {}, feat32_mat, stop_meta, ctx.preset_spk[tag]["male"], f0_hz=135.0, seed=20261212)
            c0, c1 = spans[1][0], spans[1][1]
            fric_res[tag][f"a{fs}a"] = {
                "fric_band_4_12k_db": round(_band_4_12k_db(w24[c0 * HOP_24K : c1 * HOP_24K]), 2),
                "finite": bool(np.all(np.isfinite(w24))),
            }

    nga_res: dict[str, Any] = {}
    for tag in SYS_TAGS:
        w24_ng, m_ng, _, spans_ng = _synth_ipa_seq(ctx, tag, ["ŋ", "a"], [6, 9], {}, feat32_mat, stop_meta, ctx.preset_spk[tag]["male"], f0_hz=135.0, seed=20261212)
        a6_ng, _ = ctx.area6_50(m_ng)
        phys_ng = denormalize_m33(m_ng)
        n0, n1 = spans_ng[0][0], spans_ng[0][1]
        nga_res[tag] = {
            "cl_min_dorsal_cm2": round(float(np.min(a6_ng[n0:n1, 3])), 4),
            "vo_post_nasal_jump": round(float(np.max(np.abs(np.diff(phys_ng[max(0, n1 - 2) : min(len(phys_ng), n1 + 3), IDX["VO"]])))), 4),
        }
        aud.save("ipa_oc_nga", "古汉语声母软腭鼻音 [ŋ a]", "塞音与协同构音", tag, w24_ng)

    # 4c. Held-Out Singing (GTSinger & M4Singer, GT vs C22 vs C23)
    sing_cache_p = VOC_CACHE_V23 if VOC_CACHE_V23.is_file() else VOC_CACHE_V22
    sing_res: dict[str, Any] = {"cache_used": str(sing_cache_p), "n_clips": 0, "core22_mean": {}, "core23_mean": {}, "clips": []}
    soprano_asp_payload: dict[str, Any] | None = None
    if sing_cache_p.is_file():
        vc = torch.load(str(sing_cache_p), map_location="cpu", weights_only=False)
        by_spk: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for rec in vc.get("lane_a", []):
            spk = str(rec.get("spk") or rec.get("spk_id") or "").strip().lower()
            if spk not in VAL_SING_SPKS_A:
                continue
            if len(rec["f0_f16"]) < 100 or len(rec["wav_i16"]) < 100 * HOP_24K:
                continue
            f0 = rec["f0_f16"].astype(np.float32)
            vf = rec["vf0"].astype(bool)
            vf0 = f0[vf & (f0 > 20.0)]
            if len(vf0) < 20:
                continue
            p95 = float(np.percentile(vf0, 95))
            if p95 > 680.0:
                continue
            by_spk[spk].append({**rec, "f0_p95": p95})
        del vc

        agg = {t: defaultdict(list) for t in SYS_TAGS}
        per_spk_cap = 1 if smoke else 4
        for spk in VAL_SING_SPKS_A:
            recs = sorted(by_spk[spk], key=lambda r: float(r["f0_p95"]), reverse=True)
            if not recs:
                continue
            for idx_r, r in enumerate(recs[:per_spk_cap]):
                peer = recs[(idx_r + 1) % len(recs)]
                w_gt = r["wav_i16"].astype(np.float32) / 32767.0
                w_peer = peer["wav_i16"].astype(np.float32) / 32767.0
                f0 = r["f0_f16"].astype(np.float32)
                vf = r["vf0"].astype(np.float32)
                t_len = min(len(f0), len(w_gt) // HOP_24K, 150 if smoke else 200)
                w_gt, f0, vf = w_gt[: t_len * HOP_24K], f0[:t_len], vf[:t_len]
                w16 = resample_poly(w_gt, 2, 3).astype(np.float32)[: t_len * HOP_16K]
                w16_peer = resample_poly(w_peer[: min(len(w_peer), 4 * SR_24K)], 2, 3).astype(np.float32)
                spk_gt_v34 = ctx.extract_spk("core23", w16)

                clip_row: dict[str, Any] = {"spk": spk, "utt_id": str(r.get("utt_id", "")), "f0_p95_hz": round(float(r["f0_p95"]), 1)}
                safe_spk = spk.replace(":", "_")
                if idx_r == 0:
                    aud.save(f"sing_{safe_spk}", f"留出歌唱 {spk}", "歌唱 GTSinger & M4Singer", "gt", w_gt, normalize_lufs=False)

                for tag in SYS_TAGS:
                    spk_peer = ctx.extract_spk(tag, w16_peer)
                    m33_t, _ = ctx.infer_v2t(tag, w16, f0, vf > 0.5)
                    w_hat = ctx.synth_24k(tag, m33_t, f0, vf, spk_peer, seed=20261204)
                    w16_hat = resample_poly(w_hat, 2, 3).astype(np.float32)
                    m_hi = measure_singing_highf0_metrics_24k(
                        torch.from_numpy(w_hat[None]), torch.from_numpy(w_gt[None]),
                        torch.from_numpy(f0[None]), torch.from_numpy(vf[None]),
                    )
                    mel_v = _mel24_l1_np(w_hat, w_gt)
                    cb_v = _max_sliding_50hz_cb_db(w_hat)
                    spk_cos_v34 = float(np.dot(ctx.extract_spk("core23", w16_hat), spk_gt_v34))
                    agg[tag]["mel_24k"].append(mel_v)
                    agg[tag]["max_sliding_50hz_cb_db"].append(cb_v)
                    agg[tag]["sing_spk_cos_xclip_v34"].append(spk_cos_v34)
                    for k, val in m_hi.items():
                        if np.isfinite(val):
                            agg[tag][k].append(float(val))
                    clip_row[tag] = {
                        "mel_24k": round(mel_v, 4),
                        "max_sliding_50hz_cb_db": round(cb_v, 2),
                        "sing_spk_cos_xclip_v34": round(spk_cos_v34, 4),
                        **{k: round(float(v), 3) for k, v in m_hi.items() if np.isfinite(v)},
                    }
                    if idx_r == 0:
                        aud.save(f"sing_{safe_spk}", f"留出歌唱 {spk}", "歌唱 GTSinger & M4Singer", tag, w_hat, normalize_lufs=False)
                        if "soprano" in spk:
                            if soprano_asp_payload is None:
                                soprano_asp_payload = {"f0": f0.copy(), "vf": vf.copy()}
                            soprano_asp_payload[f"m33_{tag}"] = m33_t.copy()
                            soprano_asp_payload[f"spk_{tag}"] = spk_peer.copy()
                if idx_r == 0:
                    sing_res["clips"].append(clip_row)
        sing_res["n_clips"] = len(agg["core23"]["mel_24k"])
        for tag in SYS_TAGS:
            sing_res[f"{tag}_mean"] = {k: round(float(np.mean(v)), 4) for k, v in agg[tag].items() if v}

    # 4d. Single-Slider ASP_G Decoupling Sweep (0.00 -> 0.35 -> 0.65)
    ch = demo_data["chunjiang_spkA"]
    asp_targets = [("speech_zh", ch["f0"], ch["v"], {"core22": (ch["m33_core22"], ch["spk_core22"]), "core23": (ch["m33_core23"], ch["spk_core23"])})]
    if soprano_asp_payload is not None and "m33_core22" in soprano_asp_payload and "m33_core23" in soprano_asp_payload:
        asp_targets.append((
            "sing_soprano",
            soprano_asp_payload["f0"],
            soprano_asp_payload["vf"],
            {
                "core22": (soprano_asp_payload["m33_core22"], soprano_asp_payload["spk_core22"]),
                "core23": (soprano_asp_payload["m33_core23"], soprano_asp_payload["spk_core23"]),
            },
        ))
    asp_res: dict[str, Any] = {}
    for tname, f0_s, v_s, pair_m in asp_targets:
        asp_res[tname] = {}
        w_base: dict[str, np.ndarray] = {}
        for tag in SYS_TAGS:
            m_src, spk_src = pair_m[tag]
            phys0 = denormalize_m33(m_src)
            phys0[:, IDX["ASP_G"]] = 0.0
            m0 = normalize_m33(phys0)
            w_base[tag] = ctx.synth_24k(tag, m0, f0_s, v_s, spk_src, seed=20261204)
            aud.save(f"asp_{tname}_000", f"ASP_G 0.00 ({tname})", "ASP_G 单滑杆解耦", tag, w_base[tag], normalize_lufs=False)
            exc0, _ = synthesize_glottis_nsf_v4_24k_np(m0, f0_s, v_s, nsf_params=ctx.nsf[tag], seed=20261204)
            asp_res[tname][tag] = {}
            for lv in (0.35, 0.65):
                code = f"{int(round(lv * 100)):03d}"
                phys_lv = phys0.copy()
                phys_lv[:, IDX["ASP_G"]] = np.where(v_s > 0.5, lv, phys_lv[:, IDX["ASP_G"]])
                m_lv = normalize_m33(phys_lv)
                w_lv = ctx.synth_24k(tag, m_lv, f0_s, v_s, spk_src, seed=20261204)
                exc_lv, _ = synthesize_glottis_nsf_v4_24k_np(m_lv, f0_s, v_s, nsf_params=ctx.nsf[tag], seed=20261204)
                aud.save(f"asp_{tname}_{code}", f"ASP_G {lv:.2f} ({tname})", "ASP_G 单滑杆解耦", tag, w_lv, normalize_lufs=False)
                asp_res[tname][tag][f"asp_{code}"] = {
                    **_measure_asp_pair_np(w_base[tag], w_lv, v_s),
                    "harmonic_exc_max_abs_diff": round(float(np.max(np.abs(exc0 - exc_lv))), 7),
                }

    # 4e. VoQS 7-Phonation Morph + Real VoQS T249..T260 (incl. T250)
    presets = load_m33_builtin_presets()
    voqs_morph: dict[str, dict[str, Any]] = {t: {} for t in SYS_TAGS}
    voqs_pids = ("modal", "breathy", "whispery", "whisper", "creak") if smoke else ("modal", "breathy", "whispery", "whisper", "voiceless", "creaky", "creak")
    for pid in voqs_pids:
        pr = presets[pid]
        cfg = M33PresetMorphConfig(preset_id=pid, enable_f0_coupling=bool(pr.get("default_f0_coupling", False)))
        for tag in SYS_TAGS:
            md = apply_m33_preset_phonation_morph(ch[f"m33_{tag}"], ch["f0"], ch["v"] > 0.5, cfg, preset_dict=pr)
            wm = ctx.synth_24k(tag, md["m33_norm"], md["f0_hz"], md["voiced"], ch[f"spk_{tag}"], seed=20261212)
            ba = _band_audit_24k(wm, ref_w24=ch["w24"])
            ba["snr_db"] = round(_pause_snr_db(ch["w24"], wm), 1)
            voqs_morph[tag][pid] = ba
            if pid in ("modal", "breathy", "whispery", "whisper", "creak"):
                aud.save(f"voqs_morph_{pid}", f"VoQS 变换 [{pid}]", "VoQS 发声态", tag, wm)

    entries_by_id = {e["id"]: e for e in irl.index() if e.get("exists")}
    voqs_real_ids = ("main-T249", "main-T250", "main-T257") if smoke else ("main-T249", "main-T250", "main-T251", "main-T252", "main-T253", "main-T256", "main-T257", "main-T259", "main-T260")
    real_voqs: dict[str, Any] = {}
    for tag in SYS_TAGS:
        st_l, act_lsd_l, shp_lsd_l, spk_l, t250_l6, t250_l24 = [], [], [], [], None, None
        for rid in voqs_real_ids:
            if rid not in entries_by_id:
                continue
            w16_r, w24_r = _load16_24(irl.recording_path(entries_by_id[rid]))
            f0_r, v_r = extract_m33_wide_f0_np(w16_r)
            sp_r = ctx.extract_spk(tag, w16_r)
            mn_r, _ = ctx.infer_v2t(tag, w16_r, f0_r, v_r)
            wh24 = ctx.synth_24k(tag, mn_r, f0_r, v_r.astype(np.float32), sp_r, seed=20261212)
            wh16 = resample_poly(wh24, 2, 3).astype(np.float32)
            n16 = min(len(w16_r), len(wh16))
            if n16 > 4800:
                st_l.append(float(stoi_fn(w16_r[:n16], wh16[:n16], 16000, extended=False)))
            act_lsd_l.append(_compute_active_lsd_24k_db(w24_r, wh24, shape_norm=False))
            shp_lsd_l.append(_compute_active_lsd_24k_db(w24_r, wh24, shape_norm=True))
            spk_l.append(float(np.dot(ctx.extract_spk(tag, wh16), sp_r)))
            if rid == "main-T250":
                if tag == "core22":
                    aud.save("voqs_real_T250", "真人 VoQS 实录 (main-T250)", "VoQS 发声态", "gt", w24_r)
                aud.save("voqs_real_T250", "真人 VoQS 实录 (main-T250)", "VoQS 发声态", tag, wh24)
                with torch.inference_mode():
                    feats = wavlm.extract(torch.from_numpy(np.stack([w16_r[:n16], wh16[:n16]])).to(ctx.device))
                    w6 = F.layer_norm(feats[:, 6].float(), (1024,)) * 0.25
                    w24f = feats[:, 24].float()
                    t250_l6 = round(float(F.cosine_similarity(w6[1:2], w6[0:1], dim=-1).mean()), 4)
                    t250_l24 = round(float(F.cosine_similarity(w24f[1:2], w24f[0:1], dim=-1).mean()), 4)
        real_voqs[tag] = {
            "n_clips": len(act_lsd_l),
            "stoi": round(float(np.mean(st_l)) if st_l else 0.0, 4),
            "active_lsd_db": round(float(np.mean(act_lsd_l)) if act_lsd_l else 0.0, 2),
            "active_shape_lsd_db": round(float(np.mean(shp_lsd_l)) if shp_lsd_l else 0.0, 2),
            "spk_cos_own": round(float(np.mean(spk_l)) if spk_l else 0.0, 4),
            "t250_wavlm_l6": t250_l6,
            "t250_wavlm_l24": t250_l24,
        }

    # 4f. Mandatory AGENTS.md §6.9 Audition Sentence (Male + Female)
    sent_segs: list[tuple[str, int, float, str | None]] = [
        ("n", 4, 155.0, None), ("ɔ", 8, 175.0, None), ("m", 4, 160.0, None), ("ə", 5, 145.0, None), ("l", 5, 138.0, None),
        ("<sil>", 4, 0.0, None),
        ("v", 4, 150.0, None), ("ɔ", 7, 168.0, None), ("ɪ", 5, 152.0, None), ("s", 7, 0.0, None),
        ("<sil>", 10, 0.0, None),
        ("f", 6, 0.0, "falsetto"), ("ɔ", 6, 260.0, "falsetto"), ("l", 4, 270.0, "falsetto"),
        ("s", 6, 0.0, "falsetto"), ("ɛ", 7, 305.0, "falsetto"), ("t", 5, 0.0, "falsetto"), ("o", 6, 285.0, "falsetto"), ("ʊ", 6, 265.0, "falsetto"),
        ("<sil>", 10, 0.0, None),
        ("w", 4, 145.0, "whispery"), ("ɪ", 6, 155.0, "whispery"), ("s", 6, 0.0, "whispery"),
        ("p", 5, 0.0, "whispery"), ("ə", 5, 142.0, "whispery"), ("ɹ", 5, 138.0, "whispery"), ("i", 8, 132.0, "whispery"),
    ]
    sentence_audit: dict[str, Any] = {t: {} for t in SYS_TAGS}
    for tag in SYS_TAGS:
        pb, cb, ab = ctx.pose_banks[tag]
        ph_l, u8_l, f0_l, vq_l = [SIL_ID] * 6, [0] * 6, [0.0] * 6, [None] * 6
        for sym, nf, f0_hz, vq in sent_segs:
            if sym == "<sil>":
                ph_l.extend([SIL_ID] * nf); u8_l.extend([0] * nf); f0_l.extend([0.0] * nf); vq_l.extend([None] * nf)
                continue
            pid = sym2id[sym]
            mc = stop_meta[pid]
            is_v = bool(mc["is_voiced"]) and (vq != "whisper")
            fl = [BIT_VOICED if is_v else 0] * nf
            if mc["is_stop"]:
                cf = max(1, nf // 2)
                for k in range(cf):
                    fl[k] |= BIT_CLOSURE
                for k in range(cf, nf):
                    fl[k] |= (BIT_ASPIRATION if mc["is_aspirated"] else BIT_RELEASE)
            ph_l.extend([pid] * nf); u8_l.extend(fl); f0_l.extend([f0_hz if is_v else 0.0] * nf); vq_l.extend([vq] * nf)
        ph_l.extend([SIL_ID] * 6); u8_l.extend([0] * 6); f0_l.extend([0.0] * 6); vq_l.extend([None] * 6)
        ph = np.array(ph_l, dtype=np.uint8)
        u8 = np.array(u8_l, dtype=np.uint8)
        f0_a = np.array(f0_l, dtype=np.float32)
        is_v_a = np.array([(f0_a[i] > 0.0) and (ph[i] != SIL_ID) for i in range(len(ph))], dtype=bool)
        f0_q = np.where(is_v_a, np.round(f0_a * 16.0), 0.0).astype(np.int16)
        c108, xb, pm, _, _ = _build_v4_frame_conditioning(ph, u8, f0_q, np.zeros((len(ph), 33), np.float32), feat32_mat, pb, cb, ab, None)
        m_sent = np.clip(ctx.sess[tag]["i2t"].run(["m33_norm"], {"cond_108": c108[None], "x_base_33": xb[None], "pin_mask_33": pm[None]})[0][0].astype(np.float32), -1.0, 1.0)
        f0_o = np.where(is_v_a, f0_a, 140.0).astype(np.float32)
        v_o = is_v_a.astype(np.float32)
        for vtag in ("falsetto", "whispery"):
            msk = np.array([t == vtag for t in vq_l], dtype=bool)
            pr = presets[vtag]
            mr = apply_m33_preset_phonation_morph(m_sent, f0_o, v_o > 0.5, M33PresetMorphConfig(preset_id=vtag, enable_f0_coupling=bool(pr.get("default_f0_coupling", False))), preset_dict=pr)
            m_sent[msk] = np.asarray(mr["m33_norm"], dtype=np.float32)[msk]
            f0_o[msk] = np.asarray(mr["f0_hz"], dtype=np.float32)[msk]
            v_o[msk] = np.asarray(mr["voiced"], dtype=np.float32)[msk]
        for spk_role, mult in (("male", 1.0), ("female", 1.35)):
            w_s = ctx.synth_24k(tag, m_sent, f0_o * mult, v_o, ctx.preset_spk[tag][spk_role], seed=20261204)
            aud.save(f"ipa_voqs_sentence_{spk_role}", f"§6.9 试听句 ({spk_role})", "VoQS 发声态", tag, w_s)
            sentence_audit[tag][spk_role] = {"finite": bool(np.all(np.isfinite(w_s))), "sec": round(len(w_s) / float(SR_24K), 2), "cb_db": round(_max_sliding_50hz_cb_db(w_s), 2)}

    # 4g. Multilingual Prosody A/B (Text2Prosody v22 vs v3.1 + Rendered Audio)
    from kf_ipa_synth.phonetics import ipa_to_phon_features_32
    prosody_ab: dict[str, Any] = {}
    for tag in SYS_TAGS:
        s_t2p = ctx.sess[tag]["t2p"]
        dim = int(s_t2p.get_inputs()[0].shape[2])
        pf = np.zeros((1, 4, dim), dtype=np.float32)
        for i_ph, sym_ph in enumerate(("k", "o", "k", "o")):
            pf[0, i_ph] = ipa_to_phon_features_32(sym_ph)[:dim]
        ps = np.zeros((1, 4, 10), dtype=np.float32)
        ps[0, [1, 3], 1] = 1.0  # is_vowel
        ps[0, :, 2] = np.linspace(0.0, 1.0, 4, dtype=np.float32)
        ps[0, :, 5] = np.linspace(0.0, 1.0, 4, dtype=np.float32)
        ps[0, :, 6] = float(np.log1p(2))
        base = {"pos_struct": ps, "punct_id": np.array([[0, 0, 0, 2]], dtype=np.int64), "role_id": np.zeros((1, 4), dtype=np.int64)}
        pf_ja_l = pf.copy()
        for i_ph in (1, 3):
            pf_ja_l[0, i_ph] = ipa_to_phon_features_32("oː")[:dim]
        ps_ja_l = ps.copy()
        ps_ja_l[0, [1, 3], 0] = 1.0  # is_long_flag (engine/prosody_timeline.py:795)
        ja_s = np.clip(80.0 * np.exp(s_t2p.run(["log_dur"], {**base, "phon_feat": pf, "lang_id": np.array([[4] * 4], np.int64), "tone_stress_id": np.array([[10] * 4], np.int64)})[0][0]), 25.0, 750.0)
        ja_l = np.clip(80.0 * np.exp(s_t2p.run(["log_dur"], {**base, "phon_feat": pf_ja_l, "pos_struct": ps_ja_l, "lang_id": np.array([[4] * 4], np.int64), "tone_stress_id": np.array([[10] * 4], np.int64)})[0][0]), 25.0, 750.0)
        ko_h = s_t2p.run(["f0_st3"], {**base, "phon_feat": pf, "lang_id": np.array([[5] * 4], np.int64), "tone_stress_id": np.array([[13, 13, 15, 15]], np.int64)})[0]
        ko_l = s_t2p.run(["f0_st3"], {**base, "phon_feat": pf, "lang_id": np.array([[5] * 4], np.int64), "tone_stress_id": np.array([[10, 10, 10, 10]], np.int64)})[0]
        zh_q = s_t2p.run(["f0_st3"], {**base, "phon_feat": pf, "punct_id": np.array([[0, 0, 0, 3]], np.int64), "lang_id": np.array([[0] * 4], np.int64), "tone_stress_id": np.array([[1, 1, 1, 1]], np.int64)})[0]
        zh_p = s_t2p.run(["f0_st3"], {**base, "phon_feat": pf, "punct_id": np.array([[0, 0, 0, 2]], np.int64), "lang_id": np.array([[0] * 4], np.int64), "tone_stress_id": np.array([[1, 1, 1, 1]], np.int64)})[0]
        prosody_ab[tag] = {
            "ja_koko_total_ms": round(float(np.sum(ja_s)), 1),
            "ja_koukou_total_ms": round(float(np.sum(ja_l)), 1),
            "ja_long_gt_short": bool(np.sum(ja_l) > np.sum(ja_s)),
            "ko_ap_f0_diff_st": round(float(np.max(np.abs(ko_h - ko_l))), 4),
            "zh_q_vs_period_end_st": round(float(np.mean(zh_q[0, 3]) - np.mean(zh_p[0, 3])), 4),
        }
        # Render JA short+long contrast audition clip using predicted durations
        f_s = [max(2, int(round(ms / 20.0))) for ms in ja_s]
        f_l = [max(2, int(round(ms / 20.0))) for ms in ja_l]
        w_ja, _, _, _ = _synth_ipa_seq(
            ctx, tag, ["k", "o", "k", "o", "sil", "k", "o", "k", "o"],
            f_s + [8] + f_l, {0: 2, 2: 2, 5: 2, 7: 2}, feat32_mat, stop_meta, ctx.preset_spk[tag]["male"], f0_hz=145.0, seed=20261212
        )
        aud.save("prosody_ja_koko_koukou", "日语短长元音对比 [koko] vs [koːkoː]", "韵律 A/B 试听", tag, w_ja)

    # 4h. Wideband F0 Staircase (55..1568 Hz + 580->710 Hz glide)
    wf_specs = ((55.0, "creak_55hz"), (240.0, "modal_240hz"), (880.0, "soprano_880hz")) if smoke else (
        (55.0, "creak_55hz"), (240.0, "modal_240hz"), (440.0, "midhigh_440hz"),
        (645.0, "handoff_645hz"), (880.0, "soprano_880hz"), (1568.0, "whistle_1568hz"),
    )
    wf_out: dict[str, dict[str, Any]] = {t: {} for t in SYS_TAGS}
    for f0_t, desc in wf_specs:
        spk_role = "male" if f0_t < 80.0 else "female"
        for tag in SYS_TAGS:
            pose_a = ctx.pose_banks[tag][0][sym2id["a"]].copy()
            pose_a[IDX["PR"]] = 0.05
            w24 = ctx.synth_24k(tag, np.tile(pose_a[None, :], (35, 1)).astype(np.float32), np.full(35, f0_t, np.float32), np.ones(35, np.float32), ctx.preset_spk[tag][spk_role], seed=42)
            hnr_db, pk, f0_sub = _dft_hnr_wideband(w24, f0_t)
            wf_out[tag][desc] = {"target_hz": f0_t, "peak_f0_hz": pk, "hnr_db": hnr_db, "f0_to_subharm_db": f0_sub, "finite": bool(np.all(np.isfinite(w24)))}
            if desc in ("creak_55hz", "soprano_880hz"):
                aud.save(f"vowel_{desc}", f"宽音域元音 [a] ({desc})", "宽音域高基频", tag, w24)
    for tag in SYS_TAGS:
        pose_a = ctx.pose_banks[tag][0][sym2id["a"]].copy()
        pose_a[IDX["PR"]] = 0.05
        w_gl = ctx.synth_24k(tag, np.tile(pose_a[None, :], (40, 1)).astype(np.float32), np.linspace(580.0, 710.0, 40, dtype=np.float32), np.ones(40, dtype=np.float32), ctx.preset_spk[tag]["female"], seed=42)
        fr_gl = 20.0 * np.log10(np.sqrt(np.mean(w_gl[: 40 * HOP_24K].reshape(40, HOP_24K) ** 2, axis=1) + 1e-12) + 1e-12)
        wf_out[tag]["glide_600_690_rms_jump_db"] = round(float(np.max(np.abs(np.diff(fr_gl[6:34])))), 2)

    return {
        "demos_resynth": demos_res,
        "vcv_stops": vcv_res,
        "weak_fricatives": fric_res,
        "onset_nga": nga_res,
        "heldout_singing": sing_res,
        "asp_g_sweep": asp_res,
        "voqs_morph": voqs_morph,
        "real_voqs": real_voqs,
        "mandatory_6_9_sentence": sentence_audit,
        "prosody_ab": prosody_ab,
        "wideband_f0": wf_out,
    }


# ── Unified G1..G10 Acceptance Audit ─────────────────────────────────────────
def _build_acceptance_report(eval_doc: dict[str, Any], manifest_doc: dict[str, Any], audio_dir: Path, *, smoke: bool = False) -> dict[str, Any]:
    tags: set[str] = set()
    gates: dict[str, Any] = {}

    def _add(lst: list[dict[str, Any]], name: str, obs: Any, rule: str, ok: bool, fail_tag: str) -> None:
        lst.append({"name": name, "observed": obs, "rule": rule, "passed": bool(ok)})
        if not ok:
            tags.add(fail_tag)

    p4 = eval_doc["pillar4_fullstack"]
    d22, d23 = p4["demos_resynth"]["core22"], p4["demos_resynth"]["core23"]
    dkeys = tuple(d23.keys())
    m_avg = lambda d, f: round(float(np.mean([float(d[k][f]) for k in dkeys])), 4)

    # G1: 5-Demo Closed-Loop Resynthesis (PESQ > 1.85 tracked item!)
    g1: list[dict[str, Any]] = []
    pesq22, pesq23 = m_avg(d22, "pesq"), m_avg(d23, "pesq")
    stoi22, stoi23 = m_avg(d22, "stoi"), m_avg(d23, "stoi")
    l24_22, l24_23 = m_avg(d22, "wavlm_l24"), m_avg(d23, "wavlm_l24")
    cb22, cb23 = m_avg(d22, "max_sliding_50hz_cb_db"), m_avg(d23, "max_sliding_50hz_cb_db")
    _add(g1, "demos_pesq_mean", {"core22": pesq22, "core23": pesq23}, "> 1.85 & >= core22 - 0.03", (pesq23 > 1.85 and pesq23 >= pesq22 - 0.03), "FAIL_DEMO_PESQ")
    _add(g1, "demos_stoi_mean", {"core22": stoi22, "core23": stoi23}, ">= core22 - 0.010", (stoi23 >= stoi22 - 0.010), "FAIL_DEMO_QUALITY")
    _add(g1, "demos_wavlm_l24_mean", {"core22": l24_22, "core23": l24_23}, ">= core22 - 0.010", (l24_23 >= l24_22 - 0.010), "FAIL_DEMO_QUALITY")
    _add(g1, "demos_50hz_cb_mean", {"core22": cb22, "core23": cb23}, "<= core22 + 0.8", (cb23 <= cb22 + 0.8), "FAIL_50HZ_BUZZ")
    gates["G1_demos_resynth"] = {"passed": all(c["passed"] for c in g1), "checks": g1}

    # G2: Held-Out Singing (GTSinger & M4Singer)
    g2: list[dict[str, Any]] = []
    sg = p4["heldout_singing"]
    if sg.get("n_clips", 0) > 0:
        s22, s23 = sg["core22_mean"], sg["core23_mean"]
        _add(g2, "sing_mel24_l1", {"core22": s22.get("mel_24k"), "core23": s23.get("mel_24k")}, "core23 <= core22", (s23.get("mel_24k", 9.0) <= s22.get("mel_24k", 0.0) + 0.01), "FAIL_SINGING")
        _add(g2, "sing_spk_cos_xclip_v34", {"core22": s22.get("sing_spk_cos_xclip_v34"), "core23": s23.get("sing_spk_cos_xclip_v34")}, "core23 >= core22", (s23.get("sing_spk_cos_xclip_v34", 0.0) >= s22.get("sing_spk_cos_xclip_v34", 0.0) - 0.01), "FAIL_SINGING")
        _add(g2, "sing_50hz_cb_db", {"core22": s22.get("max_sliding_50hz_cb_db"), "core23": s23.get("max_sliding_50hz_cb_db")}, "<= 7.0 & <= core22 + 0.8", (s23.get("max_sliding_50hz_cb_db", 99.0) <= 7.0 and s23.get("max_sliding_50hz_cb_db", 99.0) <= s22.get("max_sliding_50hz_cb_db", 0.0) + 0.8), "FAIL_50HZ_BUZZ")
    else:
        _add(g2, "sing_cache_present", 0, "> 0 clips", False, "FAIL_SINGING")
    gates["G2_heldout_singing"] = {"passed": all(c["passed"] for c in g2), "checks": g2}

    # G3: Single-Slider ASP_G Decoupling
    g3: list[dict[str, Any]] = []
    asp_sp = p4["asp_g_sweep"]["speech_zh"]["core23"]
    _add(g3, "asp_speech_harmonic_exc_zero_bleed", {"asp_035": asp_sp["asp_035"]["harmonic_exc_max_abs_diff"], "asp_065": asp_sp["asp_065"]["harmonic_exc_max_abs_diff"]}, "<= 1e-5", (asp_sp["asp_035"]["harmonic_exc_max_abs_diff"] <= 1e-5 and asp_sp["asp_065"]["harmonic_exc_max_abs_diff"] <= 1e-5), "FAIL_ASP_DECOUPLE")
    _add(g3, "asp_speech_monotonic_hf_lift", {"asp_035": asp_sp["asp_035"]["noi_lift_4p5_10k_db"], "asp_065": asp_sp["asp_065"]["noi_lift_4p5_10k_db"]}, "0 < lift_035 < lift_065", (0.5 <= asp_sp["asp_035"]["noi_lift_4p5_10k_db"] < asp_sp["asp_065"]["noi_lift_4p5_10k_db"]), "FAIL_ASP_DECOUPLE")
    gates["G3_asp_g_decoupling"] = {"passed": all(c["passed"] for c in g3), "checks": g3}

    # G4: VoQS 7-Phonation + Real VoQS T250
    g4: list[dict[str, Any]] = []
    vm = p4["voqs_morph"]["core23"]
    _add(g4, "voqs_nh_ordering", {k: vm[k]["nh_db"] for k in ("modal", "breathy", "whispery", "whisper")}, "modal/breathy < whispery < whisper & span>=6dB", (vm["modal"]["nh_db"] < vm["whispery"]["nh_db"] < vm["whisper"]["nh_db"] and (vm["whisper"]["nh_db"] - vm["modal"]["nh_db"]) >= 6.0), "FAIL_VOQS")
    rv22, rv23 = p4["real_voqs"]["core22"], p4["real_voqs"]["core23"]
    _add(g4, "real_voqs_t250_wavlm_l6", {"core22": rv22["t250_wavlm_l6"], "core23": rv23["t250_wavlm_l6"]}, ">= core22 - 0.005 & >= 0.73", (rv23["t250_wavlm_l6"] is not None and rv23["t250_wavlm_l6"] >= 0.73 and rv23["t250_wavlm_l6"] >= (rv22["t250_wavlm_l6"] or 0.0) - 0.005), "FAIL_VOQS")
    _add(g4, "real_voqs_active_shape_lsd", {"core22_shape": rv22["active_shape_lsd_db"], "core23_shape": rv23["active_shape_lsd_db"], "core22_raw": rv22["active_lsd_db"], "core23_raw": rv23["active_lsd_db"]}, "shape <= core22_shape + 0.40", (rv23["active_shape_lsd_db"] <= rv22["active_shape_lsd_db"] + 0.40), "FAIL_VOQS")
    gates["G4_voqs_phonation"] = {"passed": all(c["passed"] for c in g4), "checks": g4}

    # G5: Full-Stack Stops VCV (tracked blind_vcv_vl6 + aɡa/ada/apʰa)
    g5: list[dict[str, Any]] = []
    vcv23 = p4["vcv_stops"]["core23"]
    vl6_keys = [k for k in ("apa", "apʰa", "ata", "atʰa", "aka", "akʰa") if k in vcv23]
    vl6_c23 = round(float(np.mean([vcv23[k]["va_core23_p_target"] for k in vl6_keys])), 4)
    vl6_c22 = round(float(np.mean([vcv23[k]["va_core22_p_target"] for k in vl6_keys])), 4)
    _add(g5, "blind_vcv_vl6_mean", {"va_core23": vl6_c23, "va_core22": vl6_c22}, "va_core23 >= 0.60 & va_core22 >= 0.56", (vl6_c23 >= 0.60 and vl6_c22 >= 0.56), "FAIL_STOPS_VCV")
    apha_lift = round(vcv23["apʰa"]["rel_asp_db"] - vcv23["apa"]["rel_asp_db"], 2)
    _add(g5, "apha_release_lift_db", {"lift_db": apha_lift, "apha_cl_v_db": vcv23["apʰa"]["closure_voicing_db"]}, "lift >= 4.0 & cl_v <= -26", (apha_lift >= 4.0 and vcv23["apʰa"]["closure_voicing_db"] <= -26.0), "FAIL_STOPS_VCV")
    if "#pʰa" in vcv23:
        _add(g5, "initial_pha_and_akha", {"init_pha_c23": vcv23["#pʰa"]["va_core23_p_target"], "akha_c23": vcv23["akʰa"]["va_core23_p_target"]}, "init_pha >= 0.55 & akha >= 0.70", (vcv23["#pʰa"]["va_core23_p_target"] >= 0.55 and vcv23["akʰa"]["va_core23_p_target"] >= 0.70), "FAIL_STOPS_VCV")
    _add(g5, "voiced_aga_and_ada", {"aga_p_c23": vcv23["aɡa"]["va_core23_p_target"], "ada_p_c23": vcv23["ada"]["va_core23_p_target"], "aga_dor": vcv23["aɡa"]["cl_min_dorsal_cm2"]}, "aga>=0.72 & dor<=0.05 & ada>=0.45", (vcv23["aɡa"]["va_core23_p_target"] >= 0.72 and vcv23["aɡa"]["cl_min_dorsal_cm2"] <= 0.05 and vcv23["ada"]["va_core23_p_target"] >= 0.45), "FAIL_STOPS_VCV")
    gates["G5_vcv_stops_fullstack"] = {"passed": all(c["passed"] for c in g5), "checks": g5}

    # G6: Articulatory Ground Truth (EMA + 10-Spk rtMRI + UCLA EGG + Dual-Rubric IPA-213)
    g6: list[dict[str, Any]] = []
    e22, e23 = eval_doc["pillar1_ema"]["core22"], eval_doc["pillar1_ema"]["core23"]
    m22, m23 = eval_doc["pillar1_mri"]["raw_audio"]["summary"]["core22"], eval_doc["pillar1_mri"]["raw_audio"]["summary"]["core23"]
    egg23 = eval_doc["pillar2_ucla_egg"]["core23"]
    i22_old, i23_old = eval_doc["pillar3_ipa213_and_aligner"]["ipa213_dual_rubric"]["core22"]["legacy_22_34"], eval_doc["pillar3_ipa213_and_aligner"]["ipa213_dual_rubric"]["core23"]["legacy_22_34"]
    _add(g6, "ema_ja_and_loso", {"c22": e22, "c23": e23}, "ja >= c22 - 0.01 & loso >= c22 - 0.01", (e23["ema_ja_pcc"] >= e22["ema_ja_pcc"] - 0.01 and e23["loso_0dof_8ch_pcc"] >= e22["loso_0dof_8ch_pcc"] - 0.01), "FAIL_ARTIC_GT")
    _add(g6, "mri_10spk_raw_contour_r", {"core22": m22["mean_contour_r"], "core23": m23["mean_contour_r"]}, ">= core22 - 0.015", (m23["mean_contour_r"] >= m22["mean_contour_r"] - 0.015), "FAIL_ARTIC_GT")
    _add(g6, "ucla_egg_dp", egg23, "auc >= 0.72 & modal_fp <= 0.02", (egg23["dp_roc_auc"] >= 0.72 and egg23["modal_dp_fp_rate_gt025"] <= (0.05 if smoke else 0.02)), "FAIL_ARTIC_GT")
    _add(g6, "ipa213_legacy_all_c_and_palatal", {"c22_all": i22_old["tube_all_c_place_acc"], "c23_all": i23_old["tube_all_c_place_acc"], "c22_pal": i22_old["palatal_acc"], "c23_pal": i23_old["palatal_acc"]}, "all_c >= 0.75 & palatal >= 0.45", (i23_old["tube_all_c_place_acc"] >= (0.68 if smoke else 0.75) and i23_old["palatal_acc"] >= (0.30 if smoke else 0.45)), "FAIL_ARTIC_GT")
    gates["G6_articulatory_gt"] = {"passed": all(c["passed"] for c in g6), "checks": g6}

    # G7: Korean Zero-Fortis & Noise FP
    g7: list[dict[str, Any]] = []
    fa = eval_doc["pillar3_ipa213_and_aligner"]["aligner_korean_zero_fortis"]
    nfp = eval_doc["pillar3_ipa213_and_aligner"]["aligner_noise_36db_fp"]
    _add(g7, "korean_zero_fortis_u0348", fa, "checked>=6 & frames == 0 & max_logit <= -20.0", (fa["val_items_checked"] >= (4 if smoke else 20) and fa["core23_fortis_frames"] == 0 and fa["core23_max_fortis_logit"] <= -20.0), "FAIL_KO_FORTIS")
    _add(g7, "noise_36db_fp", nfp, "<= 0.02", (nfp["core23"] <= 0.02), "FAIL_ALIGNER_NOISE")
    gates["G7_aligner_integrity"] = {"passed": all(c["passed"] for c in g7), "checks": g7}

    # G8: Multilingual Prosody (JA long vowel + KO AP + ZH question)
    g8: list[dict[str, Any]] = []
    pr23 = p4["prosody_ab"]["core23"]
    _add(g8, "prosody_v31_ja_ko_zh", pr23, "ja_long_gt_short & ko_ap > 0.01", (pr23["ja_long_gt_short"] and pr23["ko_ap_f0_diff_st"] > 0.01), "FAIL_PROSODY")
    gates["G8_prosody_v31"] = {"passed": all(c["passed"] for c in g8), "checks": g8}

    # G9: Wideband F0 Guard
    g9: list[dict[str, Any]] = []
    wf23 = p4["wideband_f0"]["core23"]
    for k, rc in wf23.items():
        if not isinstance(rc, dict):
            continue
        ok = bool(rc["finite"]) and (abs(rc["peak_f0_hz"] - rc["target_hz"]) / rc["target_hz"] <= 0.03)
        _add(g9, f"wideband_{k}", rc, "finite & peak +-3%", ok, "FAIL_WIDEF0")
    _add(g9, "glide_600_690_rms_jump_db", wf23["glide_600_690_rms_jump_db"], "<= 3.5 dB", (wf23["glide_600_690_rms_jump_db"] <= 3.5), "FAIL_WIDEF0")
    gates["G9_wideband_f0"] = {"passed": all(c["passed"] for c in g9), "checks": g9}

    # G10: Audition WAV Manifest Integrity
    g10: list[dict[str, Any]] = []
    bad_wavs = []
    n_wavs = 0
    for item in manifest_doc.get("items", []):
        for tr in item.get("tracks", []):
            wp = audio_dir / tr["file"]
            if not wp.is_file():
                bad_wavs.append(f"missing:{tr['file']}")
                continue
            y, sr = sf.read(str(wp), dtype="float32")
            n_wavs += 1
            if int(sr) != SR_24K or len(y) == 0 or not bool(np.all(np.isfinite(y))):
                bad_wavs.append(f"invalid:{tr['file']}")
    _add(g10, "audition_wav_integrity", {"n_cards": len(manifest_doc.get("items", [])), "n_wavs": n_wavs, "bad": bad_wavs[:5]}, "all finite 24 kHz WAVs", (len(bad_wavs) == 0 and n_wavs >= 12), "FAIL_AUDITION_WAV")
    gates["G10_audition_wavs"] = {"passed": all(c["passed"] for c in g10), "checks": g10}

    overall = all(g["passed"] for g in gates.values())
    return {
        "schema": "voxfigura_core23_acceptance_report_v1",
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "smoke": bool(smoke),
        "overall_pass": overall,
        "failed_tags": sorted(tags),
        "gates": gates,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--staging-root", type=Path, default=STAGING_23)
    ap.add_argument("--smoke", action="store_true", help="Fast CPU smoke into outputs/smoke_core23_e1/")
    ap.add_argument("--device", choices=("cpu", "cuda"), default=None)
    args = ap.parse_args()

    device_str = args.device or ("cpu" if args.smoke else ("cuda" if torch.cuda.is_available() else "cpu"))
    if args.smoke:
        out_base = ROOT / "outputs" / "smoke_core23_e1"
        eval_out = out_base / "core23_eval_results.json"
        acc_out = out_base / "core23_acceptance_report.json"
        audio_dir = out_base / "audio"
    else:
        eval_out = BENCH_DIR / "core23_eval_results.json"
        acc_out = BENCH_DIR / "core23_acceptance_report.json"
        audio_dir = ROOT / "outputs" / "audio" / "core23_vs_core22_ab"

    t0 = time.perf_counter()
    print(f"=== Core 2.3 Full-Stack Blind E1 Benchmark (smoke={args.smoke}, device={device_str}) ===", flush=True)
    ctx = _Core23EvalCtx(args.staging_root.resolve(), device_str=device_str)
    wavlm = FrozenWavLM25()
    if hasattr(wavlm, "model") and hasattr(wavlm.model, "to"):
        wavlm.model.to(ctx.device)
    if hasattr(wavlm, "device"):
        wavlm.device = ctx.device
    aud = _AuditionRegistry(audio_dir)

    ema_out, mri_out = run_pillar1_ema_and_mri(ctx, smoke=args.smoke)
    egg_out = run_pillar2_ucla_egg(ctx, smoke=args.smoke)
    p3_out = run_pillar3_ipa213_and_aligner(ctx, smoke=args.smoke)
    p4_out = run_pillar4_fullstack(ctx, aud, wavlm, smoke=args.smoke)

    manifest_doc = aud.manifest()
    _atomic_write_json(audio_dir / "manifest.json", manifest_doc)

    eval_doc = {
        "schema": "voxfigura_core23_eval_results_v1",
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "smoke": bool(args.smoke),
        "device": str(ctx.device),
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "resolved_models": ctx.resolve_audit(),
        "pillar1_ema": ema_out,
        "pillar1_mri": mri_out,
        "pillar2_ucla_egg": egg_out,
        "pillar3_ipa213_and_aligner": p3_out,
        "pillar4_fullstack": p4_out,
        "audition_dir": _rel_repo(audio_dir),
    }
    _atomic_write_json(eval_out, eval_doc)

    acc_doc = _build_acceptance_report(eval_doc, manifest_doc, audio_dir, smoke=args.smoke)
    _atomic_write_json(acc_out, acc_doc)

    print(
        f"\n[E1 {'PASS' if acc_doc['overall_pass'] else 'FAIL'}] elapsed={eval_doc['elapsed_sec']}s | "
        f"failed_tags={acc_doc['failed_tags']} -> {_rel_repo(acc_out)}",
        flush=True,
    )
    if not acc_doc["overall_pass"]:
        sys.exit(1)


if __name__ == "__main__":
    main()
