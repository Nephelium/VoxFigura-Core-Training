"""Pre-Release v1.2.0 QA: Core 2.3 Audio-to-Vocal-Tract Inversion & 2D Geometry Collapse Audit.

Pure CPU (CPUExecutionProvider only, zero GPU allocation).
Strictly read-only on `engine/model_bundle/**`, lockfiles, and external corpora.
Uses the full staged Core 2.3 analysis chain in `experiments/m33_v2/outputs/staging_core23/`:
  - `Vox2Tract-Lite v23` (`vox2tract_lite.onnx`)
  - `Tract2Area-Proxy v2` (`engine/model_bundle/models/IPA2Tract-Lite/tract2area_proxy.onnx`, unchanged)
  - `Vox2Align-Lite v2.3` (`vox2align_lite_v2.onnx` + `vox2align_m33_vocab.json`)
  - `Vox2Spk-Lite v3.4` (`vox2spk_lite.onnx`)
  - Real desktop `engine/m33_onnx_runtime.py` inference path + real VTL 2.4 `DenseEngineManager`
    2D mid-sagittal vocal-tract contour reconstruction (`manual_root=True`, native `LH`).

Writes:
  - `experiments/m33_v2/outputs/qa_v120/tract_collapse_report.json`
  - `experiments/m33_v2/outputs/qa_v120/tract_geometry_qa.png`
"""
from __future__ import annotations

import hashlib
import json
import math
import sys

# VoxFigura-Core-Training self-contained path bootstrap
from voxfigura_train.config import bootstrap_paths as _vf_bootstrap_paths
_vf_bootstrap_paths()
import time
from collections import defaultdict
from math import gcd
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import onnxruntime as ort
from scipy.signal import resample_poly
import soundfile as sf
import torch

ROOT = Path(__file__).resolve().parent
REPO_ROOT = ROOT.parents[1]
ENGINE_DIR = REPO_ROOT / "engine"
BUNDLE_SRC = ENGINE_DIR / "model_bundle" / "src"
for _p in (str(BUNDLE_SRC), str(ENGINE_DIR), str(ROOT)):
    if Path(_p).is_dir() and _p not in sys.path:
        sys.path.insert(0, _p)

from dense_channel import DenseEngineManager  # noqa: E402
import ipa_reference_library as irl  # noqa: E402
import m33_onnx_runtime as rt  # noqa: E402
import onnx_frontends as ofr  # noqa: E402
from m33_onnx_runtime import (  # noqa: E402
    HOP_16K,
    M33_INDEX as IDX,
    M33_MAX,
    M33_MIN,
    M33_NAMES,
    M33_TO_VTL19,
    SR_16K,
    _build_symmetric_chunk_spans,
    _chunk_blend_weights,
    compute_m33_pitch_cues_np,
    denormalize_m33,
    extract_m33_acoustic_165_np,
    extract_m33_wide_f0_np,
    run_vox2align_m33_session,
    run_vox2tract_m33_session,
)

STAGING_MODELS = ROOT / "outputs" / "staging_core23" / "models"
BUNDLE_MODELS = ENGINE_DIR / "model_bundle" / "models"
OUT_DIR = ROOT / "outputs" / "qa_v120"
REPORT_PATH = OUT_DIR / "tract_collapse_report.json"
PLOT_PATH = OUT_DIR / "tract_geometry_qa.png"

BENCH_DIR = ROOT / "outputs" / "benchmarks"
CORPUS_ROOT = Path(os.environ.get("VOXFIGURA_DATA_ROOT", "data"))

V2T_C23 = STAGING_MODELS / "Vox2Tract-Lite" / "vox2tract_lite.onnx"
V2T_C22 = BUNDLE_MODELS / "Vox2Tract-Lite" / "vox2tract_lite.onnx"
AREA_PROXY_ONNX = BUNDLE_MODELS / "IPA2Tract-Lite" / "tract2area_proxy.onnx"
V2A_C23 = STAGING_MODELS / "Vox2Align-Lite" / "vox2align_lite_v2.onnx"
V2A_VOCAB_C23 = STAGING_MODELS / "Vox2Align-Lite" / "vox2align_m33_vocab.json"
V2S_C23 = STAGING_MODELS / "Vox2Spk-Lite" / "vox2spk_lite.onnx"


def _sha256(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _ort_cpu(p: Path) -> ort.InferenceSession:
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 4
    opts.inter_op_num_threads = 1
    return ort.InferenceSession(str(p), sess_options=opts, providers=["CPUExecutionProvider"])


def _load_audio_16k(path: Path, max_sec: float = 30.0) -> np.ndarray:
    y, sr = sf.read(str(path), dtype="float32")
    if y.ndim > 1:
        y = y.mean(axis=1)
    if int(sr) != SR_16K:
        g = gcd(int(sr), SR_16K)
        y = resample_poly(y, SR_16K // g, int(sr) // g).astype(np.float32)
    if max_sec > 0:
        y = y[: int(round(max_sec * SR_16K))]
    nf = len(y) // HOP_16K
    return np.ascontiguousarray(y[: nf * HOP_16K], dtype=np.float32)


def _apply_reverb_np(wav: np.ndarray, rt60: float = 0.50, seed: int = 20261225) -> np.ndarray:
    rng = np.random.default_rng(seed)
    rir_len = int(rt60 * SR_16K)
    rir = rng.normal(0.0, 1.0, rir_len).astype(np.float32) * np.exp(-6.907755 * np.arange(rir_len) / float(rt60 * SR_16K)).astype(np.float32)
    rir[:40] = 0.0
    rir = rir / (np.linalg.norm(rir) + 1e-8) * 0.90
    rir[0] = 1.0
    rir /= np.linalg.norm(rir)
    n_fft = 1 << int(math.ceil(math.log2(len(wav) + rir_len)))
    y = np.fft.irfft(np.fft.rfft(wav, n=n_fft) * np.fft.rfft(rir, n=n_fft), n=n_fft)[: len(wav)].astype(np.float32)
    y = y * (float(np.sqrt(np.mean(wav * wav) + 1e-9)) / float(np.sqrt(np.mean(y * y) + 1e-9)))
    return np.clip(y, -0.995, 0.995).astype(np.float32)


def _apply_pink_noise_np(wav: np.ndarray, snr_db: float, seed: int = 20261225) -> np.ndarray:
    rng = np.random.default_rng(seed)
    wn = rng.normal(0.0, 1.0, len(wav)).astype(np.float32)
    pn = 0.5 * wn + 0.3 * np.pad(wn[:-1], (1, 0)) + 0.2 * np.pad(wn[:-2], (2, 0))
    pn = pn / float(np.sqrt(np.mean(pn * pn) + 1e-9))
    sig_rms = float(np.sqrt(np.mean(wav * wav) + 1e-9))
    y = wav + pn * sig_rms * (10.0 ** (-snr_db / 20.0))
    return np.clip(y, -0.995, 0.995).astype(np.float32)


def _apply_tel_bandpass_np(wav: np.ndarray, lo_hz: float = 300.0, hi_hz: float = 3400.0) -> np.ndarray:
    n_fft = 1 << int(math.ceil(math.log2(max(512, len(wav)))))
    fr = np.fft.rfftfreq(n_fft, d=1.0 / float(SR_16K))
    hp = 1.0 / (1.0 + np.exp(-np.clip((fr - lo_hz) / 35.0, -40.0, 40.0)))
    lp = 1.0 / (1.0 + np.exp(-np.clip((hi_hz - fr) / 140.0, -40.0, 40.0)))
    bp = np.clip(hp * lp, 0.005, 1.0)
    y = np.fft.irfft(np.fft.rfft(wav, n=n_fft) * bp, n=n_fft)[: len(wav)].astype(np.float32)
    y = y * (float(np.sqrt(np.mean(wav * wav) + 1e-9)) / float(np.sqrt(np.mean(y * y) + 1e-9)))
    return np.clip(y, -0.995, 0.995).astype(np.float32)


def _run_spk_staging(spk_sess: ort.InferenceSession, wav_16k: np.ndarray) -> np.ndarray:
    mel = ofr.extract_cmn_logmel_spk(wav_16k)
    emb = spk_sess.run(["spk_emb"], {"log_mel": mel.astype(np.float32)})[0][0]
    return emb.astype(np.float32)


def _run_vox2tract_full_with_a65(
    sess: ort.InferenceSession,
    wav_16k: np.ndarray,
    *,
    chunk_frames: int = 200,
) -> dict[str, Any]:
    """Run exact desktop `run_vox2tract_m33_session` AND capture raw pre-clip saturation + `areas65_log1p`."""
    n_frames = len(wav_16k) // HOP_16K
    wav = wav_16k[: n_frames * HOP_16K]
    f0, voiced = extract_m33_wide_f0_np(wav)
    ac_full = extract_m33_acoustic_165_np(wav)
    pc_full = compute_m33_pitch_cues_np(wav, f0, voiced)

    # Run official desktop runtime entrypoint verbatim
    m33_norm, m33_phys, f0_o, v_o, _, _ = run_vox2tract_m33_session(
        sess, wav, f0_hz=f0, voiced=voiced, ac_full=ac_full, pc_full=pc_full, chunk_frames=chunk_frames
    )

    # Also capture raw unclipped m33_norm & areas65_log1p via identical symmetric chunking
    if n_frames <= chunk_frames:
        raw_norm, a65_log = sess.run(["m33_norm", "areas65_log1p"], {"acoustic_165": ac_full, "pitch_4": pc_full})
        raw_norm = raw_norm[0]
        a65_log = a65_log[0]
        seams: list[int] = []
    else:
        ctx = 24
        fade = min(16, max(4, chunk_frames // 4))
        min_tail = min(64, max(16, chunk_frames // 2))
        spans = _build_symmetric_chunk_spans(n_frames, chunk_frames, min_tail)
        seams = [int(sp[1]) for sp in spans[:-1]]
        acc_n = np.zeros((n_frames, 33), dtype=np.float32)
        acc_a = np.zeros((n_frames, 65), dtype=np.float32)
        w_sum = np.zeros(n_frames, dtype=np.float32)
        half_fade = fade // 2
        for s_idx, (s_start, s_end) in enumerate(spans):
            is_first = s_idx == 0
            is_last = s_idx == len(spans) - 1
            k0 = 0 if is_first else max(0, s_start - half_fade)
            k1 = n_frames if is_last else min(n_frames, s_end + half_fade)
            c0 = max(0, k0 - ctx)
            c1 = min(n_frames, k1 + ctx)
            rn_c, a65_c = sess.run(["m33_norm", "areas65_log1p"], {"acoustic_165": ac_full[:, c0:c1, :], "pitch_4": pc_full[:, c0:c1, :]})
            sub_n = rn_c[0][k0 - c0 : k1 - c0]
            sub_a = a65_c[0][k0 - c0 : k1 - c0]
            w = _chunk_blend_weights(k0, k1, fade, is_first, is_last)
            acc_n[k0:k1] += sub_n * w[:, None]
            acc_a[k0:k1] += sub_a * w[:, None]
            w_sum[k0:k1] += w
        raw_norm = acc_n / np.maximum(w_sum[:, None], np.float32(1e-6))
        a65_log = acc_a / np.maximum(w_sum[:, None], np.float32(1e-6))

    a65_cm2 = np.expm1(a65_log.astype(np.float64)).astype(np.float32)
    return {
        "m33_raw_norm": raw_norm.astype(np.float32),
        "m33_norm": m33_norm.astype(np.float32),
        "m33_phys": m33_phys.astype(np.float32),
        "a65_log1p": a65_log.astype(np.float32),
        "a65_cm2": a65_cm2,
        "f0_hz": f0_o.astype(np.float32),
        "voiced": v_o.astype(bool),
        "ac_full": ac_full,
        "pc_full": pc_full,
        "seams": seams,
    }


def _segments_intersect(p1: np.ndarray, p2: np.ndarray, p3: np.ndarray, p4: np.ndarray) -> bool:
    """Strict 2D segment-segment intersection test (excluding shared endpoints)."""
    def _orient(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> float:
        return float((b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]))

    o1 = _orient(p1, p2, p3)
    o2 = _orient(p1, p2, p4)
    o3 = _orient(p3, p4, p1)
    o4 = _orient(p3, p4, p2)
    eps = 1e-6
    return (o1 * o2 < -eps) and (o3 * o4 < -eps)


def _polyline_self_intersections(pts: np.ndarray) -> int:
    n = len(pts)
    if n < 4:
        return 0
    hits = 0
    for i in range(n - 1):
        for j in range(i + 2, n - 1):
            if _segments_intersect(pts[i], pts[i + 1], pts[j], pts[j + 1]):
                hits += 1
    return hits


def _audit_vtl_2d_geometry(
    dm: DenseEngineManager,
    m33_phys: np.ndarray,
    frame_indices: list[int],
) -> dict[str, Any]:
    """Reconstruct real VTL 2.4 2D mid-sagittal contours & 50-tube physical areas at sampled frames."""
    n_self_intersect_frames = 0
    max_tongue_self_hits = 0
    n_nonfinite_frames = 0
    n_oob_bbox_frames = 0
    n_lip_inverted_frames = 0
    n_vtl_limited_frames = 0
    min_vtl_tube_area = float("inf")
    max_vtl_tube_area = 0.0
    max_palate_overshoot_cm = 0.0
    saved_contours: dict[int, dict[str, Any]] = {}

    with dm.lease("JD2", manual_root=True) as eng:
        for fi in frame_indices:
            row = m33_phys[fi]
            t19 = row[M33_TO_VTL19].astype(np.float64)
            t19_clip = np.clip(t19, eng.minimum, eng.maximum)
            lh = float(np.clip(row[IDX["LH"]], -1.0, 1.0))
            contours, npa, limited = eng.inversion_profile(t19_clip, 1.0, lh, None, None)
            tube = eng._current_tube()
            areas = np.asarray(tube["areas"], dtype=np.float64)
            min_a = float(np.min(areas))
            max_a = float(np.max(areas))
            min_vtl_tube_area = min(min_vtl_tube_area, min_a)
            max_vtl_tube_area = max(max_vtl_tube_area, max_a)

            if float(np.max(np.abs(np.asarray(limited, dtype=np.float64) - t19_clip))) > 1e-3:
                n_vtl_limited_frames += 1

            all_pts = np.concatenate([np.asarray(v, dtype=np.float64) for v in contours.values()], axis=0)
            if not np.all(np.isfinite(all_pts)):
                n_nonfinite_frames += 1
                continue
            if float(np.min(all_pts)) < -15.0 or float(np.max(all_pts)) > 15.0:
                n_oob_bbox_frames += 1

            tongue = np.asarray(contours["tongue"], dtype=np.float64)
            hits = _polyline_self_intersections(tongue)
            if hits > 0:
                n_self_intersect_frames += 1
                max_tongue_self_hits = max(max_tongue_self_hits, hits)

            # Check grotesque lip inversion (lower lip center far above upper lip center)
            ul = np.asarray(contours["upper_lip"], dtype=np.float64)
            ll = np.asarray(contours["lower_lip"], dtype=np.float64)
            if float(np.mean(ll[:, 1]) - np.mean(ul[:, 1])) > 1.5:
                n_lip_inverted_frames += 1

            # Check tongue ceiling vs hard palate / upper cover max Y
            uc = np.asarray(contours["upper_cover"], dtype=np.float64)
            # Compare in oral x-range [0.0, 5.5] cm
            uc_oral = uc[(uc[:, 0] >= 0.0) & (uc[:, 0] <= 5.5)]
            tg_oral = tongue[(tongue[:, 0] >= 0.0) & (tongue[:, 0] <= 5.5)]
            if len(uc_oral) >= 2 and len(tg_oral) >= 1:
                order = np.argsort(uc_oral[:, 0])
                pal_y = np.interp(tg_oral[:, 0], uc_oral[order, 0], uc_oral[order, 1])
                overshoot = float(np.max(tg_oral[:, 1] - pal_y))
                max_palate_overshoot_cm = max(max_palate_overshoot_cm, overshoot)

            saved_contours[fi] = {
                "contours": {k: np.asarray(v, dtype=np.float32) for k, v in contours.items()},
                "tube_areas": areas.astype(np.float32),
                "npa": float(npa),
                "lh_cm": lh,
            }

    return {
        "checked_frames": len(frame_indices),
        "nonfinite_frames": n_nonfinite_frames,
        "oob_bbox_frames": n_oob_bbox_frames,
        "tongue_self_intersect_frames": n_self_intersect_frames,
        "max_tongue_self_hits": max_tongue_self_hits,
        "lip_inverted_frames": n_lip_inverted_frames,
        "vtl_limited_frames": n_vtl_limited_frames,
        "min_vtl_tube_area_cm2": round(min_vtl_tube_area if math.isfinite(min_vtl_tube_area) else -1.0, 5),
        "max_vtl_tube_area_cm2": round(max_vtl_tube_area, 3),
        "max_palate_overshoot_cm": round(max_palate_overshoot_cm, 4),
        "saved_contours": saved_contours,
    }


def _collect_test_cases() -> list[dict[str, Any]]:
    """Build 32 real + extreme audio test cases spanning every required v1.2.0 QA domain."""
    cases: list[dict[str, Any]] = []
    irl_by_id = {e["id"]: e for e in irl.index() if e.get("exists")}

    # 1. Multi-lingual real speech (ZH / EN / JA / KO)
    w_zh_f = _load_audio_16k(REPO_ROOT / "public/onboarding/demo_zh_spkA.mp3", max_sec=20.0)
    w_zh_m = _load_audio_16k(REPO_ROOT / "public/onboarding/demo_zh_spkB.mp3", max_sec=20.0)
    w_en = _load_audio_16k(REPO_ROOT / "public/onboarding/demo_en.mp3", max_sec=20.0)
    cases.append({"id": "zh_female_demo", "category": "multilingual", "lang": "zh", "wav": w_zh_f})
    cases.append({"id": "zh_male_demo", "category": "multilingual", "lang": "zh", "wav": w_zh_m})
    cases.append({"id": "en_demo", "category": "multilingual", "lang": "en", "wav": w_en})

    # JA JVS modal real speech
    v31_cache = CORPUS_ROOT / "vox2spk_v3_1_pool_cache.pt"
    if v31_cache.is_file():
        vp = torch.load(str(v31_cache), map_location="cpu", weights_only=False)["val_pool"]
        if "jvs:jvs086" in vp and "modal" in vp["jvs:jvs086"]:
            ja_clips = [a.astype(np.float32) / 32767.0 for a in vp["jvs:jvs086"]["modal"][:2]]
            w_ja = np.concatenate(ja_clips)
            w_ja = w_ja[: (len(w_ja) // HOP_16K) * HOP_16K]
            cases.append({"id": "ja_jvs086_modal", "category": "multilingual", "lang": "ja", "wav": w_ja})

    # KO Seoul Corpus (strictly check ZERO U+0348 fortis!)
    ko_shard = CORPUS_ROOT / "vox2align_m33_shards_v2_strict" / "val_00018.pt"
    if ko_shard.is_file():
        ko_recs = torch.load(str(ko_shard), map_location="cpu", weights_only=False)
        ko_added = 0
        for r in ko_recs:
            w = np.asarray(r["wav_i16"], dtype=np.float32) / 32767.0
            if len(w) >= 2 * SR_16K:
                w = w[: min(len(w), 6 * SR_16K)]
                w = w[: (len(w) // HOP_16K) * HOP_16K]
                ko_added += 1
                cases.append({"id": f"ko_seoul_{ko_added}", "category": "multilingual_ko", "lang": "ko", "wav": w})
                if ko_added >= 2:
                    break

    # 2. Long audio >= 15 s (chunked sliding-window seam audit + short-tail 208f boundary)
    ema_npz = np.load(str(BENCH_DIR / "usc_ema_bench.npz"), allow_pickle=False)
    ema_parts = []
    for i in range(min(6, len(ema_npz["audio_offsets"]) - 1)):
        seg = ema_npz["audio_i16"][int(ema_npz["audio_offsets"][i]) : int(ema_npz["audio_offsets"][i + 1])].astype(np.float32) / 32767.0
        ema_parts.append(seg)
    w_long_ema = np.concatenate(ema_parts)[: 22 * SR_16K]
    w_long_ema = w_long_ema[: (len(w_long_ema) // HOP_16K) * HOP_16K]
    cases.append({"id": "long_ema_22s", "category": "long_seam", "lang": "en", "wav": w_long_ema})

    sil_gap = np.zeros(int(0.25 * SR_16K), dtype=np.float32)
    w_long_multi = np.concatenate([w_zh_f, sil_gap, w_zh_m, sil_gap, w_en, sil_gap, w_zh_f[: 3 * SR_16K]])
    w_long_multi = w_long_multi[: (len(w_long_multi) // HOP_16K) * HOP_16K]
    cases.append({"id": "long_multispk_20s", "category": "long_seam", "lang": "auto", "wav": w_long_multi})

    w_208 = w_long_ema[: 208 * HOP_16K].copy()
    cases.append({"id": "short_tail_208f", "category": "long_seam", "lang": "en", "wav": w_208})

    # 3. High-F0 singing (440-880 Hz) + low-F0 bass control
    rm_path = CORPUS_ROOT / "real_1000h_shards" / "manifest_real_1000h.json"
    if rm_path.is_file():
        rm = json.loads(rm_path.read_text(encoding="utf-8"))
        wanted_sing = {
            "sing_m4_alto_520hz": ("m4_alto_1", 480.0, 700.0),
            "sing_m4_soprano_500hz": ("m4_soprano_1", 460.0, 950.0),
            "sing_gtsinger_en_alto_550hz": ("en-alto-2", 480.0, 900.0),
            "sing_m4_bass_157hz": ("m4_bass_1", 90.0, 260.0),
        }
        found_sing: dict[str, np.ndarray] = {}
        hi_soprano_best: tuple[float, np.ndarray] | None = None
        for lane, sr_l in (("lane_a_24k", 24000), ("lane_b_16k", 16000)):
            for sh in rm["shards"][lane]:
                srcs_l = [str(x).lower() for x in sh.get("sources", [])]
                if not any(any(k in x for k in ("gtsinger", "m4_opencpop", "vocalset")) for x in srcs_l):
                    continue
                ps = Path(sh["path"])
                if not ps.is_file():
                    continue
                recs = torch.load(str(ps), map_location="cpu", weights_only=False)
                for r in recs:
                    sp = str(r.get("spk_id", r.get("speaker", r.get("utt_id", "")))).lower()
                    need_this = any((cid not in found_sing and pat in sp) for cid, (pat, _, _) in wanted_sing.items())
                    need_hi = (hi_soprano_best is None) and ("vocalset" in sp or "soprano" in sp)
                    if not need_this and not need_hi:
                        continue
                    w = np.asarray(r["wav_i16"], dtype=np.float32) / 32767.0
                    if sr_l == 24000:
                        w = resample_poly(w, 2, 3).astype(np.float32)
                    w = w[: 5 * SR_16K]
                    w = w[: (len(w) // HOP_16K) * HOP_16K]
                    if len(w) < 2 * SR_16K:
                        continue
                    f0_c, v_c = extract_m33_wide_f0_np(w)
                    vf = f0_c[v_c]
                    for cid, (pat, f_lo, f_hi) in wanted_sing.items():
                        if cid in found_sing or pat not in sp:
                            continue
                        if len(vf) >= 25 and f_lo <= float(np.median(vf)) <= f_hi:
                            found_sing[cid] = w
                    if need_hi and len(vf) >= 20 and float(np.percentile(vf, 80)) >= 620.0:
                        hi_soprano_best = (float(np.percentile(vf, 80)), w)
                if len(found_sing) == len(wanted_sing) and hi_soprano_best is not None:
                    break
            if len(found_sing) == len(wanted_sing) and hi_soprano_best is not None:
                break
        for cid, w in found_sing.items():
            cat = "singing_bass" if "bass" in cid else "singing_hif0"
            cases.append({"id": cid, "category": cat, "lang": "auto", "wav": w})
        if hi_soprano_best is not None:
            cases.append({"id": "sing_soprano_hi650hz", "category": "singing_hif0", "lang": "auto", "wav": hi_soprano_best[1]})

    # Synthetic clean 880 Hz (A5) sustained harmonic [a] vowel (formants ~750/1200/2600 Hz) to test upper 880 Hz edge
    t880 = np.arange(int(2.4 * SR_16K), dtype=np.float64) / float(SR_16K)
    w_880 = np.zeros_like(t880)
    for h_idx in range(1, 9):
        fh = 880.0 * h_idx
        if fh >= 7400.0:
            break
        # Vowel [a]-like spectral envelope
        env = (
            1.0 / (1.0 + ((fh - 880.0) / 260.0) ** 2)
            + 0.65 / (1.0 + ((fh - 1350.0) / 320.0) ** 2)
            + 0.25 / (1.0 + ((fh - 2800.0) / 450.0) ** 2)
        )
        w_880 += env * np.sin(2.0 * math.pi * fh * t880)
    fade_n = int(0.05 * SR_16K)
    win_e = np.ones_like(w_880)
    win_e[:fade_n] = np.linspace(0.0, 1.0, fade_n)
    win_e[-fade_n:] = np.linspace(1.0, 0.0, fade_n)
    w_880 = (w_880 * win_e / (np.max(np.abs(w_880)) + 1e-8) * 0.65).astype(np.float32)
    cases.append({"id": "sing_synth_880hz_A5", "category": "singing_hif0", "lang": "auto", "wav": w_880})

    # 4. Real Human VoQS recordings (modal / breathy / whisper / falsetto / creak / LH high / LH low)
    for cid, rid in (
        ("voqs_modal_T249", "main-T249"),
        ("voqs_breathy_T250", "main-T250"),
        ("voqs_whisper_T252", "main-T252"),
        ("voqs_falsetto_T253", "main-T253"),
        ("voqs_creak_S020", "supplement-S020"),
        ("voqs_larynx_high_T259", "main-T259"),
        ("voqs_larynx_low_T260", "main-T260"),
    ):
        if rid in irl_by_id:
            cases.append({"id": cid, "category": "voqs_real", "lang": "zh", "wav": _load_audio_16k(irl.recording_path(irl_by_id[rid]))})

    # 5. Adverse channel stress (reverb 0.50s / 5 dB / 0 dB / telephone 300-3400 Hz)
    cases.append({"id": "stress_reverb_0p5s", "category": "stress_channel", "lang": "zh", "wav": _apply_reverb_np(w_zh_m, 0.50), "clean_ref_id": "zh_male_demo"})
    cases.append({"id": "stress_noise_5db", "category": "stress_channel", "lang": "zh", "wav": _apply_pink_noise_np(w_zh_m, 5.0), "clean_ref_id": "zh_male_demo"})
    cases.append({"id": "stress_noise_0db", "category": "stress_channel", "lang": "zh", "wav": _apply_pink_noise_np(w_zh_m, 0.0), "clean_ref_id": "zh_male_demo"})
    cases.append({"id": "stress_tel_300_3400", "category": "stress_channel", "lang": "zh", "wav": _apply_tel_bandpass_np(w_zh_m, 300.0, 3400.0), "clean_ref_id": "zh_male_demo"})

    # 6. IPA-213 Real Human Phonetic Contrasts (open vowels [a, i, u], palatal [c, ɲ, j], velar [k], labial [p])
    for cid, rid, cat in (
        ("ipa_vowel_a_T245", "main-T245", "ipa_vowel"),
        ("ipa_vowel_i_T221", "main-T221", "ipa_vowel"),
        ("ipa_vowel_u_T226", "main-T226", "ipa_vowel"),
        ("ipa_palatal_c_T026", "main-T026", "ipa_palatal"),
        ("ipa_palatal_ny_T055", "main-T055", "ipa_palatal"),
        ("ipa_palatal_j_T136", "main-T136", "ipa_palatal"),
        ("ipa_velar_k_T029", "main-T029", "ipa_stop"),
        ("ipa_labial_p_T002", "main-T002", "ipa_stop"),
    ):
        if rid in irl_by_id:
            ent = irl_by_id[rid]
            cases.append({
                "id": cid,
                "category": cat,
                "lang": "zh",
                "wav": _load_audio_16k(irl.recording_path(ent)),
                "phones": ent.get("phones", []),
            })

    return cases


def _pick_key_contour_frames(n_frames: int, area6: np.ndarray, voiced: np.ndarray, max_frames: int = 20) -> list[int]:
    """Select key frames: min oral constriction, max opening, voiced median, chunk seams, + uniform grid."""
    if n_frames <= max_frames:
        return list(range(n_frames))
    chosen: set[int] = {0, n_frames - 1, int(np.argmin(area6[:, 0])), int(np.argmax(area6[:, 0]))}
    v_idx = np.flatnonzero(voiced)
    if len(v_idx) > 0:
        chosen.add(int(v_idx[len(v_idx) // 2]))
    grid = np.linspace(0, n_frames - 1, max_frames - len(chosen), dtype=int).tolist()
    chosen.update(grid)
    return sorted(chosen)[:max_frames]


def main() -> None:
    t_start = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    for req_p in (V2T_C23, AREA_PROXY_ONNX, V2A_C23, V2A_VOCAB_C23, V2S_C23):
        if not req_p.is_file():
            raise FileNotFoundError(f"Missing required model file: {req_p}")

    v2t_c23 = _ort_cpu(V2T_C23)
    v2t_c22 = _ort_cpu(V2T_C22)
    area_sess = _ort_cpu(AREA_PROXY_ONNX)
    v2a_c23 = _ort_cpu(V2A_C23)
    v2s_c23 = _ort_cpu(V2S_C23)
    vocab_meta = json.loads(V2A_VOCAB_C23.read_text(encoding="utf-8"))
    vocab_list: list[str] = list(vocab_meta["vocab"])
    fortis_ids = [i for i, s in enumerate(vocab_list) if "\u0348" in s]

    dm = DenseEngineManager()
    cases = _collect_test_cases()
    cases_by_id = {c["id"]: c for c in cases}
    print(f"[QA v1.2.0 Tract Collapse] Loaded {len(cases)} real + extreme audio cases (CPU-only, fortis_slots={fortis_ids}).", flush=True)

    case_reports: list[dict[str, Any]] = []
    cached_c23: dict[str, dict[str, Any]] = {}
    cached_contours: dict[str, dict[str, Any]] = {}
    cached_c22: dict[str, dict[str, Any]] = {}

    # Primary articulatory channels for freeze/collapse check
    KEY_ARTIC_DIMS = ("JA", "LD", "LP", "TCX", "TCY", "TTX", "TTY", "VO", "LH", "PR", "RA")
    PRIMARY_MOVE_DIMS = ("JA", "LD", "TCX", "TCY", "TTX", "TTY")

    for ci, item in enumerate(cases):
        cid = item["id"]
        cat = item["category"]
        wav = item["wav"]
        n_frames = len(wav) // HOP_16K
        dur_s = round(len(wav) / float(SR_16K), 2)

        res = _run_vox2tract_full_with_a65(v2t_c23, wav, chunk_frames=200)
        cached_c23[cid] = res
        m33_norm = res["m33_norm"]
        m33_phys = res["m33_phys"]
        raw_norm = res["m33_raw_norm"]
        a65_cm2 = res["a65_cm2"]
        f0 = res["f0_hz"]
        voiced = res["voiced"]

        # Run Tract2Area-Proxy v2
        a6_out, a50_out = area_sess.run(["area_cm2", "areas50_cm2"], {"tract20_norm": m33_norm[None, :, :20].astype(np.float32)})
        area6 = a6_out[0].astype(np.float32)
        area50 = a50_out[0].astype(np.float32)
        res["area6"] = area6
        res["area50"] = area50

        # Run staging Vox2Align-Lite v2.3 (exact desktop chunked entrypoint!)
        al_out = run_vox2align_m33_session(v2a_c23, res["ac_full"], res["pc_full"], lang=item["lang"])
        fr_logits = al_out["phone_frame_logits"]
        ctc_logits = al_out["phone_ctc_logits"]
        top1_ids = np.argmax(fr_logits, axis=-1)
        fortis_fr_hits = int(np.sum(np.isin(top1_ids, fortis_ids))) if fortis_ids else 0
        max_fortis_logit = float(max(np.max(fr_logits[:, fortis_ids]), np.max(ctc_logits[:, fortis_ids]))) if fortis_ids else -99.0
        al_finite = bool(np.all(np.isfinite(fr_logits)) and np.all(np.isfinite(ctc_logits)))

        # Run staging Vox2Spk-Lite v3.4
        spk_emb = _run_spk_staging(v2s_c23, wav)
        spk_norm = float(np.linalg.norm(spk_emb))
        spk_finite = bool(np.all(np.isfinite(spk_emb)))
        res["spk_emb"] = spk_emb

        # 1. Finite & physical bounds check
        finite_ok = bool(
            np.all(np.isfinite(raw_norm))
            and np.all(np.isfinite(m33_phys))
            and np.all(np.isfinite(a65_cm2))
            and np.all(np.isfinite(area6))
            and np.all(np.isfinite(area50))
            and al_finite
            and spk_finite
        )
        phys_oob_count = int(np.sum((m33_phys < M33_MIN - 1e-3) | (m33_phys > M33_MAX + 1e-3)))
        raw_sat_gt105_frac = float(np.mean(np.abs(raw_norm) > 1.05))
        raw_max_abs = float(np.max(np.abs(raw_norm)))

        # 2. Tube area sanity (65-tube + 50-tube)
        min_a65 = float(np.min(a65_cm2))
        neg_a65_frac = float(np.mean(a65_cm2 < -0.02))
        min_a50 = float(np.min(area50))
        neg_a50_frac = float(np.mean(area50 < -0.02))

        # 3. Real VTL 2.4 2D Mid-Sagittal Geometry Check
        key_frames = _pick_key_contour_frames(n_frames, area6, voiced, max_frames=20)
        geom = _audit_vtl_2d_geometry(dm, m33_phys, key_frames)
        cached_contours[cid] = geom["saved_contours"]
        geom_summary = {k: v for k, v in geom.items() if k != "saved_contours"}

        # 4. Frame-to-frame smoothness & chunk-seam jump ratio
        if n_frames >= 2:
            dt_abs = np.abs(np.diff(m33_norm, axis=0))
            max_dt_all = float(np.max(dt_abs))
            max_dt_tract20 = float(np.max(dt_abs[:, :20]))
            p99_dt_tract20 = float(np.percentile(dt_abs[:, :20], 99))
            frame_l1 = np.mean(dt_abs, axis=-1)
        else:
            max_dt_all = max_dt_tract20 = p99_dt_tract20 = 0.0
            frame_l1 = np.zeros(0, dtype=np.float32)

        seam_audit: dict[str, Any] = {}
        if res["seams"] and len(frame_l1) >= 20:
            seam_mean_vals = []
            seam_max_vals = []
            for sm in res["seams"]:
                lo = max(0, sm - 2)
                hi = min(len(frame_l1), sm + 2)
                if hi > lo:
                    seam_mean_vals.append(float(np.mean(frame_l1[lo:hi])))
                    seam_max_vals.append(float(np.max(frame_l1[lo:hi])))
            int_mean = float(np.mean(frame_l1)) + 1e-6
            seam_ratio_mean = float(np.mean(seam_mean_vals) / int_mean) if seam_mean_vals else 1.0
            seam_audit = {
                "n_seams": len(res["seams"]),
                "seams": res["seams"],
                "seam_mean_step": round(float(np.mean(seam_mean_vals)), 5),
                "interior_mean_step": round(int_mean, 5),
                "seam_to_interior_mean_ratio": round(seam_ratio_mean, 3),
                "seam_max_step": round(float(np.max(seam_max_vals)), 5),
            }
            # Direct ground-truth chunking artifact audit vs unchunked single-shot reference
            if cid in ("short_tail_208f", "long_ema_22s", "long_multispk_20s"):
                ref_ss = _run_vox2tract_full_with_a65(v2t_c23, wav, chunk_frames=max(n_frames + 10, 2000))
                diff_ss = np.abs(m33_norm - ref_ss["m33_norm"])
                ss_l1 = np.mean(np.abs(np.diff(ref_ss["m33_norm"], axis=0)), axis=-1)
                ss_seam_vals = [float(np.mean(ss_l1[max(0, sm - 2) : min(len(ss_l1), sm + 2)])) for sm in res["seams"]]
                seam_diff_vals = [float(np.max(diff_ss[max(0, sm - 2) : min(len(diff_ss), sm + 3)])) for sm in res["seams"]]
                seam_audit["singleshot_seam_mean_step"] = round(float(np.mean(ss_seam_vals)), 5)
                seam_audit["chunked_vs_singleshot_seam_excess_ratio"] = round(float(np.mean(seam_mean_vals) / (float(np.mean(ss_seam_vals)) + 1e-6)), 3)
                seam_audit["chunked_vs_singleshot_mae"] = round(float(np.mean(diff_ss)), 6)
                seam_audit["chunked_vs_singleshot_seam_max_diff"] = round(float(np.max(seam_diff_vals)) if seam_diff_vals else 0.0, 6)
                seam_audit["chunked_vs_singleshot_global_max_diff"] = round(float(np.max(diff_ss)), 6)

        # 5. Channel freeze / variance collapse check
        dim_stds = {name: round(float(np.std(m33_norm[:, IDX[name]])), 5) for name in KEY_ARTIC_DIMS}
        frozen_primary = [name for name in PRIMARY_MOVE_DIMS if n_frames >= 40 and dim_stds[name] < 1e-3]

        # 6. Domain-specific acoustic/phonetic collapse checks
        anomalies: list[str] = []
        warnings: list[str] = []
        if not finite_ok:
            anomalies.append("nonfinite_output")
        if phys_oob_count > 0:
            anomalies.append(f"phys_oob_count={phys_oob_count}")
        if neg_a65_frac > 0.01 or neg_a50_frac > 0.01:
            anomalies.append(f"negative_tube_area(a65={neg_a65_frac:.3f},a50={neg_a50_frac:.3f})")
        if geom_summary["nonfinite_frames"] > 0 or geom_summary["oob_bbox_frames"] > 0:
            anomalies.append("vtl_2d_contour_oob_or_nan")
        if geom_summary["tongue_self_intersect_frames"] > 0:
            anomalies.append(f"tongue_self_intersect_frames={geom_summary['tongue_self_intersect_frames']}")
        if geom_summary["lip_inverted_frames"] > 0:
            anomalies.append(f"lip_inverted_frames={geom_summary['lip_inverted_frames']}")
        if fortis_fr_hits > 0 or max_fortis_logit > -15.0:
            anomalies.append(f"fortis_u0348_leak(hits={fortis_fr_hits},max_logit={max_fortis_logit:.2f})")
        if abs(spk_norm - 1.0) > 1e-3:
            anomalies.append(f"vox2spk_norm_drift={spk_norm:.5f}")
        if cat in ("multilingual", "multilingual_ko", "long_seam") and frozen_primary:
            anomalies.append(f"frozen_primary_channels={frozen_primary}")
        if max_dt_tract20 > 1.35:
            warnings.append(f"high_dt_tract20={max_dt_tract20:.3f}")
        if seam_audit and seam_audit.get("chunked_vs_singleshot_seam_excess_ratio", 1.0) > 1.35:
            warnings.append(f"seam_excess_vs_singleshot={seam_audit['chunked_vs_singleshot_seam_excess_ratio']:.2f}")
        if seam_audit and seam_audit.get("chunked_vs_singleshot_seam_max_diff", 0.0) > 0.12:
            warnings.append(f"seam_max_diff_vs_ss={seam_audit['chunked_vs_singleshot_seam_max_diff']:.3f}")
        if raw_sat_gt105_frac > 0.02:
            warnings.append(f"raw_norm_sat_gt105={raw_sat_gt105_frac:.4f}")

        domain_metrics: dict[str, Any] = {}
        # Open vowel [a, i, u] check
        if cat == "ipa_vowel":
            v_core = voiced.copy()
            if int(np.sum(v_core)) >= 10:
                vi = np.flatnonzero(v_core)
                c0, c1 = vi[len(vi) // 5], vi[max(len(vi) // 5 + 1, (4 * len(vi)) // 5)]
                oral_min = np.min(area50[c0:c1, 20:50], axis=1)
                sustained_closed_frac = float(np.mean(oral_min < 0.12))
                domain_metrics = {
                    "core_frames": int(c1 - c0),
                    "oral_min_area_med_cm2": round(float(np.median(oral_min)), 4),
                    "sustained_closure_lt012_frac": round(sustained_closed_frac, 4),
                    "ja_deg_med": round(float(np.median(m33_phys[c0:c1, IDX["JA"]])), 3),
                    "tcx_cm_med": round(float(np.median(m33_phys[c0:c1, IDX["TCX"]])), 3),
                    "tcy_cm_med": round(float(np.median(m33_phys[c0:c1, IDX["TCY"]])), 3),
                    "lp_med": round(float(np.median(m33_phys[c0:c1, IDX["LP"]])), 3),
                    "ld_cm_med": round(float(np.median(m33_phys[c0:c1, IDX["LD"]])), 3),
                }
                if "vowel_a" in cid and sustained_closed_frac > 0.10:
                    anomalies.append(f"open_vowel_a_oral_collapse={sustained_closed_frac:.3f}")
                if sustained_closed_frac > 0.50:
                    anomalies.append(f"vowel_sustained_closure={sustained_closed_frac:.3f}")

        # High-F0 singing glottal sanity
        if cat in ("singing_hif0", "singing_bass"):
            hi_m = voiced & (f0 >= 440.0) if cat == "singing_hif0" else voiced
            if bool(hi_m.any()):
                ra_m = m33_phys[hi_m, IDX["RA"]]
                asp_m = m33_phys[hi_m, IDX["ASP_G"]]
                pr_m = m33_phys[hi_m, IDX["PR"]]
                ca_m = m33_phys[hi_m, IDX["CA"]]
                domain_metrics = {
                    "target_frames": int(np.sum(hi_m)),
                    "f0_med_hz": round(float(np.median(f0[hi_m])), 1),
                    "f0_max_hz": round(float(np.max(f0[hi_m])), 1),
                    "ra_med": round(float(np.median(ra_m)), 4),
                    "ra_collapse_lt04_frac": round(float(np.mean(ra_m < 0.40)), 4),
                    "asp_g_med": round(float(np.median(asp_m)), 4),
                    "asp_g_spike_gt025_frac": round(float(np.mean(asp_m > 0.25)), 4),
                    "ca_med": round(float(np.median(ca_m)), 4),
                    "pr_med_pa": round(float(np.median(pr_m)), 1),
                }
                if cat == "singing_hif0" and float(np.mean(ra_m < 0.40)) > 0.15:
                    warnings.append(f"hif0_ra_collapse={float(np.mean(ra_m < 0.40)):.3f}")

        # VoQS real phonation physiological directionality check
        if cat == "voqs_real":
            act_m = (m33_phys[:, IDX["PR"]] > 150.0)
            if int(np.sum(act_m)) < 5:
                act_m = np.ones(n_frames, dtype=bool)
            domain_metrics = {
                "voiced_frac": round(float(np.mean(voiced)), 3),
                "f0_med_hz": round(float(np.median(f0[voiced])) if voiced.any() else 0.0, 1),
                "ra_med": round(float(np.median(m33_phys[act_m, IDX["RA"]])), 4),
                "asp_g_med": round(float(np.median(m33_phys[act_m, IDX["ASP_G"]])), 4),
                "ca_med": round(float(np.median(m33_phys[act_m, IDX["CA"]])), 4),
                "dp_p85": round(float(np.percentile(m33_phys[act_m, IDX["DP"]], 85)), 4),
                "pr_med_pa": round(float(np.median(m33_phys[act_m, IDX["PR"]])), 1),
                "lh_med_cm": round(float(np.median(m33_phys[act_m, IDX["LH"]])), 4),
            }

        # Palatal / velar / labial place check
        if cat in ("ipa_palatal", "ipa_stop"):
            c_rows = []
            for ph in item.get("phones", []):
                if str(ph.get("label", "")).strip() == "a":
                    continue
                i0 = max(0, min(n_frames - 1, int(round(float(ph["start_s"]) * 50.0))))
                i1 = max(i0 + 1, min(n_frames, int(round(float(ph["end_s"]) * 50.0))))
                t_o = i0 + int(np.argmin(np.min(area50[i0:i1, 20:50], axis=1)))
                r50 = area50[t_o]
                i50_min = 20 + int(np.argmin(r50[20:50]))
                sc = {"labial": float(r50[46:50].min()), "coronal": float(r50[36:46].min()), "velar_pal": float(r50[22:34].min())}
                c_rows.append({"label": ph["label"], "t_frame": t_o, "min_i50": i50_min, "min_area_cm2": round(float(r50[i50_min]), 4), "pred_place": min(sc, key=lambda k: sc[k])})
            domain_metrics = {"consonant_segments": c_rows}

        # Adverse channel drift vs clean reference
        if cat == "stress_channel" and item.get("clean_ref_id") in cached_c23:
            ref = cached_c23[item["clean_ref_id"]]
            T_c = min(len(m33_norm), len(ref["m33_norm"]))
            d_tr = float(np.mean(np.abs(m33_norm[:T_c, :20] - ref["m33_norm"][:T_c, :20])))
            d_sr = float(np.mean(np.abs(m33_norm[:T_c, 20:] - ref["m33_norm"][:T_c, 20:])))
            spk_cos = float(np.dot(spk_emb, ref["spk_emb"]))
            domain_metrics = {
                "tract20_mae_vs_clean": round(d_tr, 5),
                "source13_mae_vs_clean": round(d_sr, 5),
                "vox2spk_v34_cos_vs_clean": round(spk_cos, 4),
            }

        # Direct Core 2.2 side-by-side on key regression-sensitive cases
        c22_cmp: dict[str, Any] = {}
        if cid in ("sing_m4_alto_520hz", "sing_gtsinger_en_alto_550hz", "sing_synth_880hz_A5", "stress_tel_300_3400", "stress_reverb_0p5s", "stress_noise_5db", "voqs_breathy_T250", "voqs_larynx_high_T259", "voqs_larynx_low_T260", "ipa_palatal_c_T026", "ipa_palatal_j_T136"):
            r22 = _run_vox2tract_full_with_a65(v2t_c22, wav, chunk_frames=200)
            cached_c22[cid] = r22
            if cat == "singing_hif0":
                hi_m = r22["voiced"] & (r22["f0_hz"] >= 440.0)
                if hi_m.any():
                    c22_cmp = {
                        "c22_ra_med": round(float(np.median(r22["m33_phys"][hi_m, IDX["RA"]])), 4),
                        "c22_ra_lt04_frac": round(float(np.mean(r22["m33_phys"][hi_m, IDX["RA"]] < 0.40)), 4),
                        "c22_asp_g_med": round(float(np.median(r22["m33_phys"][hi_m, IDX["ASP_G"]])), 4),
                    }
            elif cat == "stress_channel":
                r22_clean = cached_c22.get("zh_male_demo")
                if r22_clean is None:
                    r22_clean = _run_vox2tract_full_with_a65(v2t_c22, cases_by_id["zh_male_demo"]["wav"], chunk_frames=200)
                    cached_c22["zh_male_demo"] = r22_clean
                T_c = min(len(r22["m33_norm"]), len(r22_clean["m33_norm"]))
                c22_cmp = {
                    "c22_tract20_mae_vs_clean": round(float(np.mean(np.abs(r22["m33_norm"][:T_c, :20] - r22_clean["m33_norm"][:T_c, :20]))), 5),
                    "c22_source13_mae_vs_clean": round(float(np.mean(np.abs(r22["m33_norm"][:T_c, 20:] - r22_clean["m33_norm"][:T_c, 20:]))), 5),
                }
            elif cat == "voqs_real":
                act_m = r22["m33_phys"][:, IDX["PR"]] > 150.0
                if int(np.sum(act_m)) < 5:
                    act_m = np.ones(len(r22["m33_phys"]), dtype=bool)
                c22_cmp = {
                    "c22_asp_g_med": round(float(np.median(r22["m33_phys"][act_m, IDX["ASP_G"]])), 4),
                    "c22_lh_med_cm": round(float(np.median(r22["m33_phys"][act_m, IDX["LH"]])), 4),
                }

        status = "FAIL" if anomalies else ("WARN" if warnings else "PASS")
        rec = {
            "id": cid,
            "category": cat,
            "dur_s": dur_s,
            "n_frames": n_frames,
            "status": status,
            "anomalies": anomalies,
            "warnings": warnings,
            "finite_ok": finite_ok,
            "phys_oob_count": phys_oob_count,
            "raw_norm_max_abs": round(raw_max_abs, 4),
            "raw_norm_sat_gt105_frac": round(raw_sat_gt105_frac, 5),
            "min_a65_cm2": round(min_a65, 5),
            "min_a50_cm2": round(min_a50, 5),
            "max_dt_tract20": round(max_dt_tract20, 4),
            "p99_dt_tract20": round(p99_dt_tract20, 4),
            "max_dt_all33": round(max_dt_all, 4),
            "vtl_2d_geometry": geom_summary,
            "seam_audit": seam_audit,
            "dim_stds": dim_stds,
            "frozen_primary": frozen_primary,
            "vox2align_v23": {
                "fortis_u0348_hits": fortis_fr_hits,
                "max_fortis_logit": round(max_fortis_logit, 3),
                "finite": al_finite,
            },
            "vox2spk_v34_norm": round(spk_norm, 6),
            "domain_metrics": domain_metrics,
            "core22_comparison": c22_cmp,
        }
        case_reports.append(rec)
        print(
            f"  [{ci+1:02d}/{len(cases):02d}] {cid:28s} ({dur_s:5.2f}s) | {status:4s} | "
            f"dt20={max_dt_tract20:.3f} | vtl_minA={geom_summary['min_vtl_tube_area_cm2']:.3f} | "
            f"selfInt={geom_summary['tongue_self_intersect_frames']} | fortis={fortis_fr_hits} ({max_fortis_logit:.1f})"
            + (f" | WARN={warnings}" if warnings else "")
            + (f" | ANOM={anomalies}" if anomalies else ""),
            flush=True,
        )

    # Cross-case physiological sanity checks
    cross_checks: dict[str, Any] = {}
    # 1. Cardinal vowels [a] vs [i] vs [u] physical separation
    by_id = {r["id"]: r for r in case_reports}
    if all(k in by_id for k in ("ipa_vowel_a_T245", "ipa_vowel_i_T221", "ipa_vowel_u_T226")):
        da = by_id["ipa_vowel_a_T245"]["domain_metrics"]
        di = by_id["ipa_vowel_i_T221"]["domain_metrics"]
        du = by_id["ipa_vowel_u_T226"]["domain_metrics"]
        cross_checks["cardinal_vowels_geometry"] = {
            "a_ja_more_open_than_i": bool(da["ja_deg_med"] < di["ja_deg_med"]),  # VTL JA is negative when open!
            "i_tongue_higher_front_than_a": bool(di["tcy_cm_med"] > da["tcy_cm_med"] and di["tcx_cm_med"] > da["tcx_cm_med"]),
            "u_lips_more_protruded_than_i": bool(du["lp_med"] > di["lp_med"]),
            "u_tongue_backer_than_i": bool(du["tcx_cm_med"] < di["tcx_cm_med"]),
            "a_oral_open_cm2": da["oral_min_area_med_cm2"],
            "values": {"a": da, "i": di, "u": du},
        }
    # 2. VoQS larynx height directionality (T259 high > T249 modal > T260 low) & whisper/breathy ASP_G > modal
    if all(k in by_id for k in ("voqs_modal_T249", "voqs_breathy_T250", "voqs_whisper_T252", "voqs_larynx_high_T259", "voqs_larynx_low_T260")):
        dm_m = by_id["voqs_modal_T249"]["domain_metrics"]
        dm_b = by_id["voqs_breathy_T250"]["domain_metrics"]
        dm_w = by_id["voqs_whisper_T252"]["domain_metrics"]
        dm_h = by_id["voqs_larynx_high_T259"]["domain_metrics"]
        dm_l = by_id["voqs_larynx_low_T260"]["domain_metrics"]
        cross_checks["voqs_physiology"] = {
            "breathy_asp_g_gt_modal": bool(dm_b["asp_g_med"] > dm_m["asp_g_med"] + 0.15),
            "whisper_asp_g_gt_modal": bool(dm_w["asp_g_med"] > dm_m["asp_g_med"] + 0.25),
            "larynx_high_gt_low": bool(dm_h["lh_med_cm"] > dm_l["lh_med_cm"] + 0.20),
            "lh_high_minus_low_cm": round(dm_h["lh_med_cm"] - dm_l["lh_med_cm"], 4),
            "modal_asp_g": dm_m["asp_g_med"],
            "breathy_asp_g": dm_b["asp_g_med"],
            "whisper_asp_g": dm_w["asp_g_med"],
        }

    # 3. Desktop vs Web symmetric chunking parity check (simulate exact `src/data/browser-vox2tract.ts` chunk loop)
    web_parity: dict[str, Any] = {}
    if "long_ema_22s" in cached_c23:
        ref_d = cached_c23["long_ema_22s"]
        ac = ref_d["ac_full"]
        pc = ref_d["pc_full"]
        nf = ac.shape[1]
        # Exact mirror of browser-vox2tract.ts: TRACT_CHUNK_FRAMES=200, CTX=24, FADE=16, MIN_TAIL=64
        spans = _build_symmetric_chunk_spans(nf, 200, 64)
        acc = np.zeros((nf, 33), dtype=np.float32)
        wsum = np.zeros(nf, dtype=np.float32)
        for s_idx, (s0, s1) in enumerate(spans):
            first, last = (s_idx == 0), (s_idx == len(spans) - 1)
            k0 = 0 if first else max(0, s0 - 8)
            k1 = nf if last else min(nf, s1 + 8)
            c0 = max(0, k0 - 24)
            c1 = min(nf, k1 + 24)
            out_c = v2t_c23.run(["m33_norm"], {"acoustic_165": ac[:, c0:c1, :], "pitch_4": pc[:, c0:c1, :]})[0][0]
            sub = out_c[k0 - c0 : k1 - c0]
            w = _chunk_blend_weights(k0, k1, 16, first, last)
            acc[k0:k1] += sub * w[:, None]
            wsum[k0:k1] += w
        web_m33 = np.clip(acc / np.maximum(wsum[:, None], np.float32(1e-6)), -1.0, 1.0)
        web_parity = {
            "case": "long_ema_22s",
            "n_frames": int(nf),
            "n_spans": len(spans),
            "desktop_vs_web_max_diff": round(float(np.max(np.abs(web_m33 - ref_d["m33_norm"]))), 7),
            "desktop_vs_web_mae": round(float(np.mean(np.abs(web_m33 - ref_d["m33_norm"]))), 7),
        }

    # Build visual QA collage: tract_geometry_qa.png
    _render_qa_collage(dm, cached_c23, cached_c22, cached_contours, case_reports, PLOT_PATH)

    n_fail = sum(1 for r in case_reports if r["status"] == "FAIL")
    n_warn = sum(1 for r in case_reports if r["status"] == "WARN")
    n_pass = sum(1 for r in case_reports if r["status"] == "PASS")

    summary = {
        "schema": "voxfigura_v120_tract_collapse_qa_v1",
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "elapsed_sec": round(time.perf_counter() - t_start, 2),
        "staging_models_sha256": {
            "Vox2Tract-Lite": _sha256(V2T_C23),
            "Tract2Area-Proxy": _sha256(AREA_PROXY_ONNX),
            "Vox2Align-Lite": _sha256(V2A_C23),
            "Vox2Align-Vocab": _sha256(V2A_VOCAB_C23),
            "Vox2Spk-Lite": _sha256(V2S_C23),
        },
        "counts": {"total": len(case_reports), "pass": n_pass, "warn": n_warn, "fail": n_fail},
        "overall_verdict": "FAIL" if n_fail > 0 else ("PASS_WITH_WARNINGS" if n_warn > 0 else "PASS"),
        "aggregate_guards": {
            "zero_nan_or_inf": all(r["finite_ok"] for r in case_reports),
            "zero_phys_oob": all(r["phys_oob_count"] == 0 for r in case_reports),
            "zero_tongue_self_intersection": all(r["vtl_2d_geometry"]["tongue_self_intersect_frames"] == 0 for r in case_reports),
            "zero_lip_inversion": all(r["vtl_2d_geometry"]["lip_inverted_frames"] == 0 for r in case_reports),
            "zero_negative_tube_area": all(r["vtl_2d_geometry"]["min_vtl_tube_area_cm2"] >= 0.0 and r["min_a50_cm2"] >= -0.02 for r in case_reports),
            "zero_fortis_u0348_global": all(r["vox2align_v23"]["fortis_u0348_hits"] == 0 and r["vox2align_v23"]["max_fortis_logit"] <= -20.0 for r in case_reports),
            "zero_frozen_primary_channels": all(len(r["frozen_primary"]) == 0 for r in case_reports if r["category"] in ("multilingual", "multilingual_ko", "long_seam")),
            "max_palate_overshoot_cm_all": round(max(r["vtl_2d_geometry"]["max_palate_overshoot_cm"] for r in case_reports), 4),
            "max_dt_tract20_all": round(max(r["max_dt_tract20"] for r in case_reports), 4),
        },
        "cross_case_checks": cross_checks,
        "desktop_vs_web_chunk_parity": web_parity,
        "plot_path": str(PLOT_PATH),
        "cases": case_reports,
    }
    REPORT_PATH.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"\n[QA DONE] verdict={summary['overall_verdict']} (pass={n_pass}, warn={n_warn}, fail={n_fail}) | report={REPORT_PATH} | plot={PLOT_PATH}", flush=True)


def _draw_2d_tract(ax: plt.Axes, cdict: dict[str, np.ndarray], title: str, overlay: dict[str, np.ndarray] | None = None) -> None:
    ax.set_facecolor("#FFFFFF")
    # Static upper/lower tract wall + teeth + uvula + epiglottis
    for k, col, lw in (
        ("upper_cover", "#1E293B", 1.8),
        ("lower_cover", "#1E293B", 1.8),
        ("upper_teeth", "#64748B", 1.2),
        ("lower_teeth", "#64748B", 1.2),
        ("uvula", "#475569", 1.4),
        ("epiglottis", "#475569", 1.4),
    ):
        pts = cdict[k]
        ax.plot(pts[:, 0], pts[:, 1], color=col, lw=lw)
    # Lips
    for k in ("upper_lip", "lower_lip"):
        pts = cdict[k]
        ax.fill(pts[:, 0], pts[:, 1], color="#F1948A", alpha=0.55, edgecolor="#B03A2E", lw=1.0)
    # Tongue
    tg = cdict["tongue"]
    ax.fill(tg[:, 0], tg[:, 1], color="#3B82F6", alpha=0.28, edgecolor="#1D4ED8", lw=1.8)
    if overlay is not None:
        tg2 = overlay["tongue"]
        ax.plot(tg2[:, 0], tg2[:, 1], color="#DC2626", lw=1.6, ls="--", label="T259 High-LH")
        ep2 = overlay["epiglottis"]
        ax.plot(ep2[:, 0], ep2[:, 1], color="#DC2626", lw=1.5, ls="--")
        lc2 = overlay["lower_cover"]
        ax.plot(lc2[:, 0], lc2[:, 1], color="#DC2626", lw=1.3, ls="--")
        ax.legend(loc="lower left", fontsize=7.5, frameon=False)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlim(-5.2, 6.2)
    ax.set_ylim(-8.5, 3.6)
    ax.set_title(title, fontsize=9.5, fontweight="bold", pad=4)
    ax.tick_params(labelsize=7.5)
    ax.grid(True, color="#E2E8F0", lw=0.5, ls=":")


def _render_qa_collage(
    dm: DenseEngineManager,
    cached_c23: dict[str, dict[str, Any]],
    cached_c22: dict[str, dict[str, Any]],
    cached_contours: dict[str, dict[str, Any]],
    case_reports: list[dict[str, Any]],
    out_path: Path,
) -> None:
    plt.rcParams["font.family"] = "sans-serif"
    plt.rcParams["font.sans-serif"] = ["DejaVu Sans", "SimHei", "Arial"]
    plt.rcParams["axes.unicode_minus"] = False

    fig = plt.figure(figsize=(19.2, 13.8), dpi=180, facecolor="#FFFFFF")
    gs = fig.add_gridspec(3, 6, height_ratios=[1.16, 0.92, 1.0], hspace=0.38, wspace=0.44, left=0.045, right=0.985, top=0.935, bottom=0.05)
    fig.suptitle("VoxFigura v1.2.0 Pre-Release QA: Core 2.3 Audio-to-Tract 2D Geometry, 65-Tube Area & M33 Trajectory Audit", fontsize=13.5, fontweight="bold")

    # Helper to compute single VTL 2.4 contour at exact target frame
    def _get_contour(cid: str, frame_idx: int) -> dict[str, Any]:
        if cid in cached_contours and frame_idx in cached_contours[cid]:
            return cached_contours[cid][frame_idx]
        row = cached_c23[cid]["m33_phys"][frame_idx]
        with dm.lease("JD2", manual_root=True) as eng:
            t19 = np.clip(row[M33_TO_VTL19].astype(np.float64), eng.minimum, eng.maximum)
            lh = float(np.clip(row[IDX["LH"]], -1.0, 1.0))
            c, npa, _ = eng.inversion_profile(t19, 1.0, lh, None, None)
            return {"contours": {k: np.asarray(v, dtype=np.float32) for k, v in c.items()}, "lh_cm": lh}

    # Row 1: 6 real VTL 2.4 2D mid-sagittal contours reconstructed from audio
    row1_specs = [
        ("ipa_vowel_a_T245", "mid_voiced", "(a) Vowel [a] (Open)"),
        ("ipa_vowel_i_T221", "mid_voiced", "(b) Vowel [i] (High-Front)"),
        ("ipa_vowel_u_T226", "mid_voiced", "(c) Vowel [u] (Back-Round)"),
        ("ipa_palatal_c_T026", "min_oral", "(d) Palatal [c] (Constriction)"),
        ("ipa_velar_k_T029", "min_oral", "(e) Velar [k] (Constriction)"),
        ("voqs_larynx_low_T260", "mid_voiced", "(f) LH: T260 Low vs T259 High"),
    ]
    for idx_p, (cid, mode, title) in enumerate(row1_specs):
        ax = fig.add_subplot(gs[0, idx_p])
        if cid not in cached_c23:
            ax.set_title(f"{title}\n(missing)")
            continue
        d = cached_c23[cid]
        if mode == "min_oral":
            fi = int(np.argmin(d["area6"][:, 0]))
        else:
            vi = np.flatnonzero(d["voiced"])
            fi = int(vi[len(vi) // 2]) if len(vi) > 0 else len(d["m33_phys"]) // 2
        cobj = _get_contour(cid, fi)
        ov = None
        if cid == "voqs_larynx_low_T260" and "voqs_larynx_high_T259" in cached_c23:
            d2 = cached_c23["voqs_larynx_high_T259"]
            vi2 = np.flatnonzero(d2["voiced"])
            fi2 = int(vi2[len(vi2) // 2]) if len(vi2) > 0 else len(d2["m33_phys"]) // 2
            ov = _get_contour("voqs_larynx_high_T259", fi2)["contours"]
            title = f"(f) LH Low ({cobj['lh_cm']:+.2f}) vs High ({_get_contour('voqs_larynx_high_T259', fi2)['lh_cm']:+.2f} cm)"
        _draw_2d_tract(ax, cobj["contours"], title, overlay=ov)

    # Row 2: 3 panels of 65-tube area heatmaps (glottis -> lips)
    hm_specs = [
        ("zh_female_demo", "(g) 65-Tube Area Function: Mandarin Female Speech"),
        ("ipa_palatal_c_T026", "(h) 65-Tube Area Function: Palatal [ca] [aca]"),
        ("sing_m4_alto_520hz" if "sing_m4_alto_520hz" in cached_c23 else "sing_synth_880hz_A5", "(i) 65-Tube Area Function: High-F0 >500 Hz Singing"),
    ]
    for hi_i, (cid, title) in enumerate(hm_specs):
        ax = fig.add_subplot(gs[1, hi_i * 2 : (hi_i + 1) * 2])
        if cid in cached_c23:
            a65 = np.clip(cached_c23[cid]["a65_log1p"], 0.0, 2.5).T
            t_s = np.arange(a65.shape[1]) / 50.0
            im = ax.imshow(a65, aspect="auto", origin="lower", extent=[0.0, float(t_s[-1]), 0, 64], cmap="viridis", vmin=0.0, vmax=2.2)
            ax.set_ylabel("Tube Index (0=Glottis, 64=Lips)", fontsize=8.5)
            ax.set_xlabel("Time (s)", fontsize=8.5)
            cbar = plt.colorbar(im, ax=ax, fraction=0.035, pad=0.02)
            cbar.ax.tick_params(labelsize=7.5)
            cbar.set_label("log1p(cm^2)", fontsize=7.5)
        ax.set_title(title, fontsize=9.5, fontweight="bold")
        ax.tick_params(labelsize=8)

    # Row 3 Panel 1: 22s Long Audio M33 Trajectories with Chunk Seams Marked!
    ax1 = fig.add_subplot(gs[2, 0:2])
    if "long_ema_22s" in cached_c23:
        d = cached_c23["long_ema_22s"]
        t = np.arange(len(d["m33_norm"])) / 50.0
        for dim_name, col in (("JA", "#1F4E79"), ("TCY", "#2E7D32"), ("TTX", "#D97706"), ("LD", "#7C3AED"), ("LH", "#DC2626")):
            ax1.plot(t, d["m33_norm"][:, IDX[dim_name]], lw=1.0, label=dim_name, color=col, alpha=0.88)
        for sm in d["seams"]:
            ax1.axvline(sm / 50.0, color="#64748B", ls="--", lw=0.9, alpha=0.8)
        ax1.set_ylim(-1.08, 1.08)
        ax1.legend(loc="upper right", ncol=5, fontsize=7.5, frameon=False)
    ax1.set_title("(j) 22 s Long Audio M33 Norm Trajectory (Dashed = Chunk Seams)", fontsize=9.5, fontweight="bold")
    ax1.set_xlabel("Time (s)", fontsize=8.5)
    ax1.set_ylabel("Normalized M33 [-1, 1]", fontsize=8.5)
    ax1.grid(True, color="#E2E8F0", lw=0.5)
    ax1.tick_params(labelsize=8)

    # Row 3 Panel 2: High-F0 Singing RA & ASP_G (Core 2.2 vs Core 2.3)
    ax2 = fig.add_subplot(gs[2, 2:4])
    scid = "sing_m4_alto_520hz" if "sing_m4_alto_520hz" in cached_c23 else "sing_synth_880hz_A5"
    if scid in cached_c23:
        d23 = cached_c23[scid]
        t = np.arange(len(d23["m33_phys"])) / 50.0
        ax2.plot(t, d23["m33_phys"][:, IDX["RA"]], color="#1F4E79", lw=1.6, label="C23 RA")
        ax2.plot(t, d23["m33_phys"][:, IDX["ASP_G"]], color="#059669", lw=1.4, label="C23 ASP_G")
        if scid in cached_c22:
            d22 = cached_c22[scid]
            ax2.plot(t, d22["m33_phys"][:, IDX["RA"]], color="#94A3B8", lw=1.2, ls="--", label="C22 RA")
            ax2.plot(t, d22["m33_phys"][:, IDX["ASP_G"]], color="#DC2626", lw=1.2, ls=":", label="C22 ASP_G")
        ax2.set_ylim(-0.05, 1.08)
        ax2.legend(loc="lower right", ncol=2, fontsize=7.5, frameon=False)
    ax2.set_title("(k) >500 Hz Singing Glottal Stability: Core 2.3 vs Core 2.2", fontsize=9.5, fontweight="bold")
    ax2.set_xlabel("Time (s)", fontsize=8.5)
    ax2.set_ylabel("Physical Value (RA / ASP_G)", fontsize=8.5)
    ax2.grid(True, color="#E2E8F0", lw=0.5)
    ax2.tick_params(labelsize=8)

    # Row 3 Panel 3: Real VoQS Phonation Controls Summary (ASP_G, DP, LH)
    ax3 = fig.add_subplot(gs[2, 4:6])
    by_id = {r["id"]: r for r in case_reports}
    voqs_order = [
        ("voqs_modal_T249", "Modal"),
        ("voqs_breathy_T250", "Breathy"),
        ("voqs_whisper_T252", "Whisper"),
        ("voqs_falsetto_T253", "Falsetto"),
        ("voqs_creak_S020", "Creak"),
        ("voqs_larynx_high_T259", "LH+"),
        ("voqs_larynx_low_T260", "LH-"),
    ]
    labels, asp_vals, dp_vals, lh_vals = [], [], [], []
    for vid, vlab in voqs_order:
        if vid in by_id:
            dm_v = by_id[vid]["domain_metrics"]
            labels.append(vlab)
            asp_vals.append(dm_v["asp_g_med"])
            dp_vals.append(dm_v["dp_p85"])
            lh_vals.append(dm_v["lh_med_cm"])
    x = np.arange(len(labels))
    w = 0.27
    ax3.bar(x - w, asp_vals, width=w, color="#1F4E79", label="ASP_G (med)")
    ax3.bar(x, dp_vals, width=w, color="#D97706", label="DP (p85)")
    ax3.bar(x + w, lh_vals, width=w, color="#DC2626", label="LH (cm)")
    ax3.axhline(0.0, color="#1E293B", lw=0.8)
    ax3.set_xticks(x)
    ax3.set_xticklabels(labels, fontsize=8)
    ax3.set_title("(l) Real VoQS Recordings: ASP_G, DP & Native LH Separation", fontsize=9.5, fontweight="bold")
    ax3.set_ylabel("Physical Value", fontsize=8.5)
    ax3.legend(loc="upper right", fontsize=7.5, frameon=False)
    ax3.grid(True, axis="y", color="#E2E8F0", lw=0.5)
    ax3.tick_params(labelsize=8)

    fig.savefig(str(out_path), dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    main()
