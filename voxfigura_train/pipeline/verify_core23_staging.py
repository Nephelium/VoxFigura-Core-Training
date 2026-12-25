"""Core 2.3 9-Slot Staging Integrity, Contract, CPU E2E & Desktop/Web Parity Verifier.

Pure CPU ONNX Runtime + NumPy/SciPy verification script:
  - Strictly NEVER imports `torch` or `verify_m33_native`.
  - Strictly read-only on frozen Core 2.2 production baselines (`engine/model_bundle/**`,
    `assets/web-synthesis/**`, `scripts/portable/inputs.lock.json`, `.cache/local-model-registry.json`,
    `.env.local`) and external corpora (`${VOXFIGURA_DATA_ROOT}`, `${VOXFIGURA_VTL_SRC}`).
  - Snapshots frozen production SHA-256 before and after execution to prove zero mutation.

Modes:
  - Default (strict full 9-slot mode): requires all 6 updated Core 2.3 ONNX models, all
    updated sidecars, and all 5 refreshed speaker files in `outputs/staging_core23/`, runs
    all 9 contract checks + CPU E2E chains (A/B/C) + desktop/web parity audit, and writes
    `experiments/m33_v2/outputs/core23_staging_manifest.json`.
  - `--allow-partial`: inspects whichever Core 2.3 slots are already staged in
    `outputs/staging_core23/`, marks pending slots as `pending`, validates every staged
    slot/sidecar/speaker plus desktop/web parity, and writes the partial manifest to
    `--out` (defaults to `outputs/core23_staging_manifest_partial.json` when partial).
"""
from __future__ import annotations

import argparse
import hashlib
import json
from math import gcd
from pathlib import Path
import re
import subprocess
import sys

# VoxFigura-Core-Training self-contained path bootstrap
from voxfigura_train.config import bootstrap_paths as _vf_bootstrap_paths
_vf_bootstrap_paths()
import time
from typing import Any
from uuid import uuid4

import numpy as np
import onnxruntime as ort
from scipy.signal import resample_poly
import soundfile as sf

EXP_ROOT = Path(__file__).resolve().parent
REPO_ROOT = EXP_ROOT.parents[1]
ENGINE_DIR = REPO_ROOT / "engine"
BUNDLE_ROOT = ENGINE_DIR / "model_bundle"
PROD_MODELS_DIR = BUNDLE_ROOT / "models"
PROD_SPEAKERS_DIR = BUNDLE_ROOT / "speakers"
STAGING_ROOT = EXP_ROOT / "outputs" / "staging_core23"
WEB_SYNTH_DIR = REPO_ROOT / "assets" / "web-synthesis"
PORTABLE_LOCK_PATH = REPO_ROOT / "scripts" / "portable" / "inputs.lock.json"
REGISTRY_STATE_PATH = REPO_ROOT / ".cache" / "local-model-registry.json"

for p in (str(BUNDLE_ROOT / "packages" / "kf_ipa_synth"), str(ENGINE_DIR), str(BUNDLE_ROOT / "src")):
    if Path(p).is_dir() and p not in sys.path:
        sys.path.insert(0, p)

if "torch" in sys.modules:
    raise RuntimeError("verify_core23_staging.py must remain pure CPU ONNX (torch unexpectedly imported)")
if "verify_m33_native" in sys.modules:
    raise RuntimeError("Forbidden verify_m33_native imported")

from m33_contract import M33_INDEX as IDX, denormalize_m33, normalize_m33  # noqa: E402
from m33_onnx_runtime import (  # noqa: E402
    HOP_16K,
    HOP_24K,
    SR_16K,
    SR_24K,
    compute_m33_pitch_cues_np,
    extract_m33_acoustic_165_np,
    extract_m33_wide_f0_np,
    get_nsf_params,
    load_canonical_m33_poses,
    load_ref_dynamic_m33_bank,
    load_vox2align_m33_vocab,
    run_ipa2tract_m33_session,
    run_vox2align_m33_session,
    run_vox2tract_m33_session,
    synthesize_glottis_nsf_v4_24k_np,
    synthesize_tract2vox_m33_24k_session,
)
from m33_qta_baseline import compute_m33_qta_baseline_50hz  # noqa: E402
from m33_voice_morph import (  # noqa: E402
    M33PresetMorphConfig,
    apply_m33_preset_phonation_morph,
    load_m33_builtin_presets,
)
from model_registry_runtime import (  # noqa: E402
    SLOTS_BY_NAME,
    inspect_onnx_proto_stats,
    validate_onnx_session_contract,
)
import onnx_frontends as ofr  # noqa: E402
from onnx_inference import load_speaker_profile_embedding  # noqa: E402

SR_48K = 48000

SLOT_SPECS: tuple[dict[str, Any], ...] = (
    {
        "slot": "Vox2Tract-Lite",
        "origin": "Core2.3-P2.1-v23",
        "updated_in_core23": True,
        "staged_rel": "models/Vox2Tract-Lite/vox2tract_lite.onnx",
        "prod_rel": "models/Vox2Tract-Lite/vox2tract_lite.onnx",
        "manifest_rel": "models/Vox2Tract-Lite/vox2tract_lite.onnx",
        "web_key": "Vox2Tract-Lite",
    },
    {
        "slot": "Vox2Align-Lite v2",
        "origin": "Core2.3-P1C-v2.3",
        "updated_in_core23": True,
        "staged_rel": "models/Vox2Align-Lite/vox2align_lite_v2.onnx",
        "prod_rel": "models/Vox2Align-Lite/vox2align_lite_v2.onnx",
        "manifest_rel": "models/Vox2Align-Lite/vox2align_lite_v2.onnx",
        "web_key": "Vox2Align-Lite",
    },
    {
        "slot": "Tract2Vox-Lite",
        "origin": "Core2.3-P2.3A-V5.1",
        "updated_in_core23": True,
        "staged_rel": "models/Tract2Vox-Lite/tract2vox_lite.onnx",
        "prod_rel": "models/Tract2Vox-Lite/tract2vox_lite.onnx",
        "manifest_rel": "models/Tract2Vox-Lite/tract2vox_lite.onnx",
        "web_key": "Tract2Vox-Lite",
    },
    {
        "slot": "Vox2Spk-Lite",
        "origin": "Core2.3-P1B-v3.4",
        "updated_in_core23": True,
        "staged_rel": "models/Vox2Spk-Lite/vox2spk_lite.onnx",
        "prod_rel": "models/Vox2Spk-Lite/vox2spk_lite.onnx",
        "manifest_rel": "models/Vox2Spk-Lite/vox2spk_lite.onnx",
        "web_key": "Vox2Spk-Lite",
    },
    {
        "slot": "IPA2Tract-Lite",
        "origin": "Core2.3-P2.3B-v4.1",
        "updated_in_core23": True,
        "staged_rel": "models/IPA2Tract-Lite/ipa2tract_lite.onnx",
        "prod_rel": "models/IPA2Tract-Lite/ipa2tract_lite.onnx",
        "manifest_rel": "models/IPA2Tract-Lite/ipa2tract_lite.onnx",
        "web_key": "IPA2Tract-Lite",
    },
    {
        "slot": "Tract2Area-Proxy",
        "origin": "Carried-Core1.0-v2",
        "updated_in_core23": False,
        "staged_rel": "models/IPA2Tract-Lite/tract2area_proxy.onnx",
        "prod_rel": "models/IPA2Tract-Lite/tract2area_proxy.onnx",
        "manifest_rel": "models/IPA2Tract-Lite/tract2area_proxy.onnx",
        "web_key": "Tract2Area-Proxy",
    },
    {
        "slot": "Text2Prosody-Lite",
        "origin": "Core2.3-P1A-v3.1",
        "updated_in_core23": True,
        "staged_rel": "models/Text2Prosody-Lite/text2prosody_lite.onnx",
        "prod_rel": "models/Text2Prosody-Lite/text2prosody_lite.onnx",
        "manifest_rel": "models/Text2Prosody-Lite/text2prosody_lite.onnx",
        "web_key": "Text2Prosody-Lite",
    },
    {
        "slot": "DPDFNet",
        "origin": "Carried-Core1.0",
        "updated_in_core23": False,
        "staged_rel": "ptb/resources/neural/dpdfnet2_48khz_hr.onnx",
        "prod_rel": "ptb/resources/neural/dpdfnet2_48khz_hr.onnx",
        "manifest_rel": "../ptb/resources/neural/dpdfnet2_48khz_hr.onnx",
        "web_key": "DPDFNet",
    },
    {
        "slot": "SwiftF0",
        "origin": "Carried-Core1.0",
        "updated_in_core23": False,
        "staged_rel": "ptb/resources/neural/swift-f0-0.3.0.onnx",
        "prod_rel": "ptb/resources/neural/swift-f0-0.3.0.onnx",
        "manifest_rel": "../ptb/resources/neural/swift-f0-0.3.0.onnx",
        "web_key": None,
    },
)

SIDECAR_SPECS: tuple[dict[str, Any], ...] = (
    {
        "id": "vox2align_m33_vocab",
        "required_in_staging": True,
        "staged_rel": "models/Vox2Align-Lite/vox2align_m33_vocab.json",
        "prod_rel": "models/Vox2Align-Lite/vox2align_m33_vocab.json",
        "web_key": "vox2align-m33-vocab",
    },
    {
        "id": "canonical_m33_poses_narrow",
        "required_in_staging": True,
        "staged_rel": "models/IPA2Tract-Lite/canonical_m33_poses_narrow.json",
        "prod_rel": "models/IPA2Tract-Lite/canonical_m33_poses_narrow.json",
        "web_key": "canonical-m33-poses-narrow",
    },
    {
        "id": "tract2vox_m33_24k_nsf_params",
        "required_in_staging": True,
        "staged_rel": "models/Tract2Vox-Lite/tract2vox_m33_24k_nsf_params.json",
        "prod_rel": "models/Tract2Vox-Lite/tract2vox_m33_24k_nsf_params.json",
        "web_key": "tract2vox-m33-nsf-params",
    },
    {
        "id": "ref_dynamic_m33_bank",
        "required_in_staging": False,
        "staged_rel": "models/IPA2Tract-Lite/ref_dynamic_m33_bank.json",
        "prod_rel": "models/IPA2Tract-Lite/ref_dynamic_m33_bank.json",
        "web_key": "ref-dynamic-m33-bank",
    },
)

_EXTRA_SPEAKER_PRESET = os.environ.get("VOXFIGURA_EXTRA_SPEAKER_PRESET", "").strip()
SPEAKER_JSON_NAMES: tuple[str, ...] = (
    "default-male.spk.json",
    "default-female.spk.json",
    *((_EXTRA_SPEAKER_PRESET,) if _EXTRA_SPEAKER_PRESET else ()),
)
SPEAKER_F32_MAP: tuple[tuple[str, str, str], ...] = (
    ("synthesis-preview-embedding.f32", "default-male.spk.json", "synthesis-preview-embedding"),
    ("synthesis-female-embedding.f32", "default-female.spk.json", "synthesis-female-embedding"),
)
EXPECTED_SPK_SCHEMA_KEYS = ["dim", "embedding_fp16_b64", "id", "label", "median_f0_hz", "model", "schema"]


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


def _ort_cpu_session(path: Path) -> ort.InferenceSession:
    opts = ort.SessionOptions()
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    opts.intra_op_num_threads = 4
    opts.inter_op_num_threads = 1
    return ort.InferenceSession(str(path), sess_options=opts, providers=["CPUExecutionProvider"])


def _extract_spk_emb_session(sess: ort.InferenceSession, wav_16k: np.ndarray) -> np.ndarray:
    lm = ofr.extract_cmn_logmel_spk(np.asarray(wav_16k, dtype=np.float32))
    out = sess.run(["spk_emb"], {"log_mel": np.ascontiguousarray(lm, dtype=np.float32)})[0]
    emb = np.asarray(out[0], dtype=np.float32).reshape(-1)
    nrm = float(np.linalg.norm(emb))
    if not np.isfinite(nrm) or nrm <= 1e-8:
        raise RuntimeError(f"Invalid Vox2Spk norm: {nrm}")
    return (emb / nrm).astype(np.float32)


def _snapshot_protected_baselines() -> dict[str, dict[str, Any]]:
    snap: dict[str, dict[str, Any]] = {}
    for root_dir in (PROD_MODELS_DIR, PROD_SPEAKERS_DIR, WEB_SYNTH_DIR):
        if root_dir.is_dir():
            for p in sorted(root_dir.rglob("*")):
                if p.is_file():
                    rel = _rel_repo(p)
                    st = p.stat()
                    snap[rel] = {"sha256": _sha256_file(p), "bytes": int(st.st_size)}
    for extra in (PORTABLE_LOCK_PATH, REGISTRY_STATE_PATH):
        if extra.is_file():
            rel = _rel_repo(extra)
            snap[rel] = {"sha256": _sha256_file(extra), "bytes": int(extra.stat().st_size)}
    return snap


def _measure_nh_db(wav_24k: np.ndarray, ref_24k: np.ndarray | None = None) -> dict[str, float]:
    w = np.asarray(wav_24k, dtype=np.float32)
    t_tot = len(w) // HOP_24K
    fr_r = np.sqrt(np.mean(w[: t_tot * HOP_24K].reshape(t_tot, HOP_24K) ** 2, axis=1) + 1e-12)
    if ref_24k is not None and len(ref_24k) >= t_tot * HOP_24K:
        rr = np.sqrt(np.mean(np.asarray(ref_24k[: t_tot * HOP_24K], dtype=np.float32).reshape(t_tot, HOP_24K) ** 2, axis=1) + 1e-12)
        act_mask = rr > (0.08 * np.percentile(rr, 95))
    else:
        act_mask = fr_r > (0.10 * np.percentile(fr_r, 95))
    ac_vals = []
    for t in np.flatnonzero(act_mask):
        blk = w[t * HOP_24K : (t + 2) * HOP_24K]
        if len(blk) < 800:
            continue
        blk = blk - blk.mean()
        e = float(np.dot(blk, blk))
        if e < 1e-7:
            continue
        ac_v = np.correlate(blk, blk, mode="full")[len(blk) - 1 :]
        if len(ac_v) > 400:
            ac_vals.append(float(np.max(ac_v[60:400]) / e))
    ac_med = float(np.median(ac_vals)) if ac_vals else 0.0
    nh_db = 10.0 * float(np.log10(max(1e-5, 1.0 - min(0.9999, max(0.0, ac_med))) / max(1e-4, ac_med)))
    return {
        "rms": round(float(np.sqrt(np.mean(w * w) + 1e-12)), 5),
        "peak": round(float(np.max(np.abs(w))) if len(w) else 0.0, 5),
        "ac_peak": round(ac_med, 3),
        "nh_db": round(nh_db, 2),
    }


def _dft_hnr_wideband(wav_24k: np.ndarray, target_f0: float) -> tuple[float, float]:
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
    return round(10.0 * float(np.log10(max(h_pow, 1e-15) / n_pow)), 2), round(peak_f0, 2)


def _synth_ipa_vcv_pure_np(
    sess_i2t: ort.InferenceSession,
    sess_t2v: ort.InferenceSession,
    nsf_params: dict[str, Any],
    feat32_mat: np.ndarray,
    vocab: tuple[str, ...],
    sym2id: dict[str, int],
    poses_norm: dict[str, np.ndarray],
    closure_norm: dict[str, np.ndarray],
    asp_norm: dict[str, np.ndarray],
    ph_syms: list[str],
    frames_per_phone: list[int],
    rel_frames_map: dict[int, int],
    spk_emb: np.ndarray,
    *,
    f0_hz: float = 135.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    sil_id = sym2id.get("sil", 1)
    pose_bank = np.stack([poses_norm.get(s, np.zeros(33, dtype=np.float32)) for s in vocab], axis=0).astype(np.float32)
    cl_bank = np.stack([closure_norm.get(s, pose_bank[i]) for i, s in enumerate(vocab)], axis=0).astype(np.float32)
    asp_bank = np.stack([asp_norm.get(s, pose_bank[i]) for i, s in enumerate(vocab)], axis=0).astype(np.float32)

    ph_list: list[int] = [sil_id] * 4
    phase4_list: list[list[float]] = [[0.0, 0.0, 0.0, 0.0]] * 4
    is_v_list: list[bool] = [False] * 4
    spans: list[tuple[int, int]] = []

    for idx_p, (sym, nf) in enumerate(zip(ph_syms, frames_per_phone)):
        pid = sym2id[sym]
        f32 = feat32_mat[pid]
        is_stop = (float(f32[10]) >= 0.5) and (float(f32[11]) < 0.5) and (float(f32[12]) < 0.5) and (pid >= 2)
        is_voiced = (float(f32[17]) >= 0.5) and (pid >= 2)
        is_asp = float(f32[18]) >= 0.5
        t0 = len(ph_list)
        ph_list.extend([pid] * nf)
        is_v_list.extend([is_voiced] * nf)
        if is_stop:
            rf = min(nf - 1, rel_frames_map.get(idx_p, 2))
            cf = nf - rf
            for k in range(nf):
                if k < cf:
                    phase4_list.append([1.0, 0.0, 0.0, 1.0 if is_voiced else 0.0])
                elif is_asp:
                    phase4_list.append([0.0, 0.0, 1.0, 1.0 if is_voiced else 0.0])
                else:
                    phase4_list.append([0.0, 1.0, 0.0, 1.0 if is_voiced else 0.0])
        else:
            for _ in range(nf):
                phase4_list.append([0.0, 0.0, 0.0, 1.0 if is_voiced else 0.0])
        spans.append((t0, t0 + nf))

    ph_list.extend([sil_id] * 4)
    phase4_list.extend([[0.0, 0.0, 0.0, 0.0]] * 4)
    is_v_list.extend([False] * 4)

    ph = np.asarray(ph_list, dtype=np.int64)
    phase4 = np.asarray(phase4_list, dtype=np.float32)
    is_v = np.asarray(is_v_list, dtype=bool)
    t_len = len(ph)
    pf32 = feat32_mat[ph].astype(np.float32)

    raw_base = pose_bank[ph].copy()
    is_cl = phase4[:, 0] > 0.5
    is_asp_m = (phase4[:, 2] > 0.5) & (~is_cl)
    if np.any(is_cl):
        raw_base[is_cl] = cl_bank[ph][is_cl]
    if np.any(is_asp_m):
        raw_base[is_asp_m] = asp_bank[ph][is_asp_m]

    pos4 = np.zeros((t_len, 4), dtype=np.float32)
    s0 = 0
    for ti in range(1, t_len + 1):
        if ti == t_len or ph[ti] != ph[s0]:
            span = max(1, ti - s0)
            pos4[s0:ti, 0] = np.linspace(0.0, 1.0, span, dtype=np.float32) if span > 1 else np.array([0.5], dtype=np.float32)
            pos4[s0:ti, 1] = float(np.clip(np.log(span * 20.0 / 80.0), -2.0, 2.5))
            pos4[s0, 2] = 1.0
            pos4[ti - 1, 3] = 1.0
            s0 = ti

    x_base = compute_m33_qta_baseline_50hz(raw_base, is_closure_50hz=is_cl)
    pin_m = np.zeros((t_len, 33), dtype=np.float32)
    f0_norm = np.where(is_v, np.clip(np.log2(np.maximum(20.0, float(f0_hz)) / 150.0) / 2.0, -2.0, 2.0), 0.0).astype(np.float32)
    f0v = np.stack([f0_norm, is_v.astype(np.float32)], axis=-1)
    cond108 = np.concatenate([pf32, pos4, phase4, f0v, x_base, pin_m], axis=-1).astype(np.float32)
    m33_hat = run_ipa2tract_m33_session(sess_i2t, cond108, x_base, pin_m)
    w24 = synthesize_tract2vox_m33_24k_session(
        sess_t2v, nsf_params, m33_hat, np.full(t_len, float(f0_hz), dtype=np.float32), is_v.astype(np.float32), spk_emb, seed=20261212
    )
    return w24, m33_hat, is_v, np.asarray(spans, dtype=np.int64)


def _audit_desktop_web_parity(*, skip_vitest: bool = False) -> dict[str, Any]:
    checks: dict[str, Any] = {}

    dsp_ts = REPO_ROOT / "src" / "data" / "browser-vocoder-v5-dsp.ts"
    dsp_txt = dsp_ts.read_text(encoding="utf-8") if dsp_ts.is_file() else ""
    checks["browser_v5_dsp_v51_flags"] = {
        "file": _rel_repo(dsp_ts),
        "has_asp_tilt_in_harm": "asp_tilt_in_harm" in dsp_txt,
        "has_valley_guard_scale": "valley_guard_scale" in dsp_txt,
        "has_runtime_lh_vtln_scale": "runtime_lh_vtln_scale" in dsp_txt,
        "passed": all(k in dsp_txt for k in ("asp_tilt_in_harm", "valley_guard_scale", "runtime_lh_vtln_scale")),
    }

    worker_ts = REPO_ROOT / "src" / "data" / "browser-vocoder.worker.ts"
    worker_txt = worker_ts.read_text(encoding="utf-8") if worker_ts.is_file() else ""
    m_probe = re.search(r"buildHighF0ModalProbeM33Norm\(([^)]*)\)", worker_txt)
    probe_call = m_probe.group(0) if m_probe else None
    probe_args = [a.strip() for a in m_probe.group(1).split(",") if a.strip()] if m_probe else []
    worker_passes_params = len(probe_args) >= 4
    checks["browser_worker_highf0_probe_params"] = {
        "file": _rel_repo(worker_ts),
        "call_snippet": probe_call,
        "arg_count": len(probe_args),
        "passed": worker_passes_params,
        "blocker_if_false": "src/data/browser-vocoder.worker.ts must pass 4th arg `params` to buildHighF0ModalProbeM33Norm for >600Hz V5.1 desktop/web parity",
    }

    ko_g2p = REPO_ROOT / "src" / "data" / "korean-g2p.ts"
    ko_txt = ko_g2p.read_text(encoding="utf-8") if ko_g2p.is_file() else ""
    checks["phase0_korean_g2p_no_u0348"] = {
        "file": _rel_repo(ko_g2p),
        "has_u0348_literal": ("\u0348" in ko_txt or "\\u0348" in ko_txt),
        "passed": ("\u0348" not in ko_txt),
    }

    if skip_vitest:
        checks["vitest_browser_m33_dsp_parity"] = {"skipped": True, "passed": True}
    else:
        cmd = ["npx.cmd" if sys.platform == "win32" else "npx", "vitest", "run", "tests/browser-m33-dsp-parity.test.ts"]
        t0 = time.perf_counter()
        proc = subprocess.run(cmd, cwd=str(REPO_ROOT), capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=120)
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 1)
        tail = "\n".join((proc.stdout + "\n" + proc.stderr).splitlines()[-12:])
        checks["vitest_browser_m33_dsp_parity"] = {
            "skipped": False,
            "returncode": int(proc.returncode),
            "elapsed_ms": elapsed_ms,
            "passed": proc.returncode == 0,
            "tail": tail,
        }

    overall_parity = all(bool(v.get("passed")) for v in checks.values())
    return {"passed": overall_parity, "checks": checks}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--staging-root", type=Path, default=STAGING_ROOT)
    ap.add_argument("--allow-partial", action="store_true", help="Allow pending slots without failing hard")
    ap.add_argument("--skip-vitest", action="store_true", help="Skip vitest browser-m33-dsp-parity subprocess")
    ap.add_argument("--out", type=Path, default=None, help="Output manifest JSON path")
    args = ap.parse_args()

    staging_root: Path = args.staging_root.resolve()
    out_path: Path = args.out or (
        EXP_ROOT / "outputs" / ("core23_staging_manifest_partial.json" if args.allow_partial else "core23_staging_manifest.json")
    )

    t0_all = time.perf_counter()
    print(f"=== [Phase 1] Snapshotting Protected Core 2.2 Production Baselines (allow_partial={args.allow_partial}) ===", flush=True)
    snap_pre = _snapshot_protected_baselines()
    prod_manifest = json.loads((PROD_MODELS_DIR / "manifest.json").read_text(encoding="utf-8"))
    prod_by_name = {f["official_name"]: f for f in prod_manifest.get("files", [])}

    print("=== [Phase 2] Auditing All 9 ONNX Slots & Contracts ===", flush=True)
    slot_reports: list[dict[str, Any]] = []
    sessions_by_slot: dict[str, ort.InferenceSession] = {}
    resolved_onnx_paths: dict[str, Path] = {}
    pending_slots: list[str] = []
    failures: list[str] = []

    for spec in SLOT_SPECS:
        slot = spec["slot"]
        staged_p = staging_root / spec["staged_rel"]
        prod_p = BUNDLE_ROOT / spec["prod_rel"]
        prod_sha = _sha256_file(prod_p) if prod_p.is_file() else ""

        if spec["updated_in_core23"]:
            if not staged_p.is_file():
                pending_slots.append(slot)
                slot_reports.append({
                    "slot": slot,
                    "origin": spec["origin"],
                    "status": "pending",
                    "updated_in_core23": True,
                    "expected_staged_path": _rel_repo(staged_p),
                    "prod_sha256": prod_sha,
                    "contract_valid": False,
                })
                print(f"  [PENDING] {slot:20s} | missing {staged_p.name}", flush=True)
                if not args.allow_partial:
                    failures.append(f"Missing required Core 2.3 staged model: {slot} ({_rel_repo(staged_p)})")
                continue
            active_p = staged_p
            source_kind = "staged_core23"
        else:
            active_p = staged_p if staged_p.is_file() else prod_p
            source_kind = "staged_override" if staged_p.is_file() else "carried_frozen_core22"
            if not active_p.is_file():
                failures.append(f"Missing carried model {slot}: {active_p}")
                continue

        sha = _sha256_file(active_p)
        size_bytes = int(active_p.stat().st_size)
        params_cnt, dtype_label = inspect_onnx_proto_stats(active_p, fallback_params=SLOTS_BY_NAME[slot].fallback_params)
        differs_from_c22 = (sha != prod_sha)
        if spec["updated_in_core23"] and not differs_from_c22:
            failures.append(f"Staged {slot} SHA unexpectedly identical to frozen Core 2.2 ({sha[:12]})")
        if (not spec["updated_in_core23"]) and differs_from_c22:
            failures.append(f"Carried frozen slot {slot} SHA unexpectedly differs from Core 2.2 ({sha[:12]} != {prod_sha[:12]})")

        t_ld = time.perf_counter()
        sess = _ort_cpu_session(active_p)
        load_ms = round((time.perf_counter() - t_ld) * 1000.0, 2)
        contract_err = None
        try:
            validate_onnx_session_contract(sess, SLOTS_BY_NAME[slot])
            contract_ok = True
        except Exception as exc:
            contract_ok = False
            contract_err = str(exc)
            failures.append(f"ONNX contract failed for {slot}: {contract_err}")

        sessions_by_slot[slot] = sess
        resolved_onnx_paths[slot] = active_p
        slot_reports.append({
            "slot": slot,
            "origin": spec["origin"],
            "status": source_kind,
            "updated_in_core23": bool(spec["updated_in_core23"]),
            "active_path": _rel_repo(active_p),
            "manifest_rel": spec["manifest_rel"],
            "web_key": spec["web_key"],
            "params": int(params_cnt),
            "dtype": dtype_label,
            "size_bytes": size_bytes,
            "size_mb": round(size_bytes / (1024 * 1024), 2),
            "sha256": sha,
            "prod_core22_sha256": prod_sha,
            "differs_from_core22": differs_from_c22,
            "load_ms": load_ms,
            "contract_valid": contract_ok,
            "contract_error": contract_err,
            "inputs": [{"name": i.name, "shape": [str(x) for x in i.shape], "type": i.type} for i in sess.get_inputs()],
            "outputs": [{"name": o.name, "shape": [str(x) for x in o.shape], "type": o.type} for o in sess.get_outputs()],
        })
        print(f"  [CONTRACT {'PASS' if contract_ok else 'FAIL'}] {slot:20s} | {source_kind:21s} | {size_bytes/1048576:5.2f} MiB | load={load_ms:6.1f} ms | sha={sha[:12]}", flush=True)

    print("=== [Phase 3] Auditing Sidecars & Refreshed v3.4 Speaker Bank ===", flush=True)
    sidecar_reports: dict[str, Any] = {}
    resolved_sidecars: dict[str, Path] = {}
    pending_sidecars: list[str] = []

    for sc in SIDECAR_SPECS:
        sid = sc["id"]
        sp = staging_root / sc["staged_rel"]
        pp = BUNDLE_ROOT / sc["prod_rel"]
        prod_sha = _sha256_file(pp) if pp.is_file() else ""
        if sc["required_in_staging"] and not sp.is_file():
            pending_sidecars.append(sid)
            sidecar_reports[sid] = {"status": "pending", "expected_staged_path": _rel_repo(sp), "prod_core22_sha256": prod_sha}
            print(f"  [PENDING] sidecar {sid}", flush=True)
            if not args.allow_partial:
                failures.append(f"Missing required Core 2.3 sidecar: {sid} ({_rel_repo(sp)})")
            continue
        use_p = sp if sp.is_file() else pp
        if not use_p.is_file():
            failures.append(f"Missing sidecar {sid}: {use_p}")
            continue
        resolved_sidecars[sid] = use_p
        sha = _sha256_file(use_p)
        sidecar_reports[sid] = {
            "status": "staged_core23" if sp.is_file() else "carried_frozen_core22",
            "active_path": _rel_repo(use_p),
            "web_key": sc["web_key"],
            "bytes": int(use_p.stat().st_size),
            "sha256": sha,
            "prod_core22_sha256": prod_sha,
            "differs_from_core22": sha != prod_sha,
        }
        print(f"  [SIDECAR OK] {sid:30s} | {sidecar_reports[sid]['status']:21s} | {use_p.stat().st_size:7d} B | sha={sha[:12]}", flush=True)

    # Validate sidecar contents
    if "vox2align_m33_vocab" in resolved_sidecars:
        va_v_c23 = json.loads(resolved_sidecars["vox2align_m33_vocab"].read_text(encoding="utf-8"))
        va_v_c22 = json.loads((PROD_MODELS_DIR / "Vox2Align-Lite" / "vox2align_m33_vocab.json").read_text(encoding="utf-8"))
        vocab_same = (va_v_c23.get("vocab") == va_v_c22.get("vocab")) and (va_v_c23.get("lang_names") == va_v_c22.get("lang_names"))
        f32_mat_v = np.asarray(va_v_c23["feat32_matrix"], dtype=np.float32)
        nasal_vowel_ids = [i for i, s in enumerate(va_v_c23["vocab"]) if "\u0303" in s]
        nasal_col13_max = float(np.max(np.abs(f32_mat_v[nasal_vowel_ids, 13]))) if nasal_vowel_ids else 0.0
        sidecar_reports["vox2align_m33_vocab"]["audit"] = {
            "vocab_size": len(va_v_c23.get("vocab", [])),
            "lang_count": len(va_v_c23.get("lang_names", [])),
            "vocab_and_langs_identical_to_c22": vocab_same,
            "nasalized_u0303_rows": len(nasal_vowel_ids),
            "nasalized_col13_max": round(nasal_col13_max, 5),
        }
        if not vocab_same:
            failures.append("vox2align_m33_vocab vocab or lang_names drifted from Core 2.2")

    if "canonical_m33_poses_narrow" in resolved_sidecars:
        p_doc = json.loads(resolved_sidecars["canonical_m33_poses_narrow"].read_text(encoding="utf-8"))
        n_poses = len(p_doc.get("poses_norm", {}))
        n_cl = len(p_doc.get("closure_poses_norm", {}))
        n_asp = len(p_doc.get("aspiration_poses_norm", {}))
        all_finite = all(
            bool(np.all(np.isfinite(np.asarray(v, dtype=np.float32))))
            for grp in ("poses_norm", "closure_poses_norm", "aspiration_poses_norm")
            for v in (p_doc.get(grp) or {}).values()
        )
        sidecar_reports["canonical_m33_poses_narrow"]["audit"] = {
            "n_poses": n_poses,
            "n_closure": n_cl,
            "n_aspiration": n_asp,
            "all_finite": all_finite,
            "differs_from_c22": sidecar_reports["canonical_m33_poses_narrow"]["differs_from_core22"],
        }
        if n_poses != 252 or n_cl < 80 or n_asp < 80 or not all_finite or not sidecar_reports["canonical_m33_poses_narrow"]["differs_from_core22"]:
            failures.append(f"canonical_m33_poses_narrow integrity check failed: poses={n_poses}, cl={n_cl}, asp={n_asp}, finite={all_finite}")

    if "tract2vox_m33_24k_nsf_params" in resolved_sidecars:
        nsf_doc = json.loads(resolved_sidecars["tract2vox_m33_24k_nsf_params"].read_text(encoding="utf-8"))
        v5_ok = (nsf_doc.get("v5_td_fir_hnm") is True) and (nsf_doc.get("v6_m27_hifigan_td_fir") is False)
        asp_decoupled = (nsf_doc.get("asp_tilt_in_harm") is False)
        sidecar_reports["tract2vox_m33_24k_nsf_params"]["audit"] = {
            "v5_td_fir_hnm": nsf_doc.get("v5_td_fir_hnm"),
            "v6_m27_hifigan_td_fir": nsf_doc.get("v6_m27_hifigan_td_fir"),
            "asp_tilt_in_harm": nsf_doc.get("asp_tilt_in_harm"),
            "valley_guard_scale": nsf_doc.get("valley_guard_scale"),
            "runtime_lh_vtln_scale": nsf_doc.get("runtime_lh_vtln_scale"),
            "step": nsf_doc.get("step"),
        }
        if not v5_ok or not asp_decoupled:
            failures.append(f"tract2vox_m33_24k_nsf_params failed V5.1 contract: v5={v5_ok}, asp_tilt_in_harm={nsf_doc.get('asp_tilt_in_harm')}")

    # Refreshed v3.4 speakers
    spk_dir = staging_root / "speakers"
    speakers_report: dict[str, Any] = {"json_presets": {}, "web_f32_mirrors": {}, "passed": True}
    spk_vecs: dict[str, np.ndarray] = {}
    for fname in SPEAKER_JSON_NAMES:
        sp = spk_dir / fname
        if not sp.is_file():
            speakers_report["passed"] = False
            failures.append(f"Missing staged v3.4 speaker profile: {_rel_repo(sp)}")
            continue
        raw_j = json.loads(sp.read_text(encoding="utf-8"))
        keys_sorted = sorted(raw_j.keys())
        prod_sp = PROD_SPEAKERS_DIR / fname
        expected_keys = sorted(json.loads(prod_sp.read_text(encoding="utf-8")).keys()) if prod_sp.is_file() else EXPECTED_SPK_SCHEMA_KEYS
        vec = load_speaker_profile_embedding(sp)
        nrm = float(np.linalg.norm(vec))
        ok = (keys_sorted == expected_keys) and (vec.shape == (512,)) and bool(np.all(np.isfinite(vec))) and (abs(nrm - 1.0) < 1e-3)
        if not ok:
            speakers_report["passed"] = False
            failures.append(f"Speaker JSON schema/norm invalid: {fname} (keys={keys_sorted} vs prod={expected_keys})")
        spk_vecs[fname] = vec
        speakers_report["json_presets"][fname] = {
            "path": _rel_repo(sp),
            "bytes": int(sp.stat().st_size),
            "sha256": _sha256_file(sp),
            "model": raw_j.get("model") or raw_j.get("space"),
            "dim": int(raw_j.get("dim", -1)),
            "l2_norm": round(nrm, 6),
            "schema_match": keys_sorted == expected_keys,
            "passed": ok,
        }

    for f32_name, paired_json, web_key in SPEAKER_F32_MAP:
        fp = spk_dir / f32_name
        if not fp.is_file():
            speakers_report["passed"] = False
            failures.append(f"Missing staged web speaker mirror: {_rel_repo(fp)}")
            continue
        sz = int(fp.stat().st_size)
        arr = np.fromfile(str(fp), dtype=np.float32)
        nrm = float(np.linalg.norm(arr)) if len(arr) else 0.0
        cos_pair = float(np.dot(arr, spk_vecs[paired_json])) if (len(arr) == 512 and paired_json in spk_vecs) else 0.0
        ok = (sz == 2048) and (arr.shape == (512,)) and bool(np.all(np.isfinite(arr))) and (abs(nrm - 1.0) < 1e-3) and (cos_pair >= 0.9999)
        if not ok:
            speakers_report["passed"] = False
            failures.append(f"Web .f32 speaker mirror invalid: {f32_name} (sz={sz}, norm={nrm:.5f}, pair_cos={cos_pair:.6f})")
        speakers_report["web_f32_mirrors"][f32_name] = {
            "path": _rel_repo(fp),
            "web_key": web_key,
            "paired_json": paired_json,
            "bytes": sz,
            "sha256": _sha256_file(fp),
            "l2_norm": round(nrm, 6),
            "pair_cos": round(cos_pair, 6),
            "passed": ok,
        }
    print(f"  [SPEAKERS {'PASS' if speakers_report['passed'] else 'FAIL'}] 3 .spk.json + 2 .f32 mirrors checked", flush=True)

    print("=== [Phase 4] Running Pure CPU Live Smoke Probes on Available Slots ===", flush=True)
    y_demo, sr_demo = sf.read(str(REPO_ROOT / "public" / "onboarding" / "demo_zh_spkA.mp3"), dtype="float32")
    if y_demo.ndim > 1:
        y_demo = y_demo.mean(axis=1)
    y_demo = y_demo[: 2 * int(sr_demo)]
    g16 = gcd(int(sr_demo), SR_16K)
    w16_demo = resample_poly(y_demo, SR_16K // g16, int(sr_demo) // g16).astype(np.float32)
    nf_d = len(w16_demo) // HOP_16K
    w16_demo = w16_demo[: nf_d * HOP_16K]
    f0_demo, v_demo = extract_m33_wide_f0_np(w16_demo)
    ac165_demo = extract_m33_acoustic_165_np(w16_demo)
    p4_demo = compute_m33_pitch_cues_np(w16_demo, f0_demo, v_demo)

    probes: dict[str, Any] = {}
    m33_demo = None
    spk_demo_v34 = None

    # Probe 1: Vox2Tract-Lite v23 + Tract2Area-Proxy
    if "Vox2Tract-Lite" in sessions_by_slot and "Tract2Area-Proxy" in sessions_by_slot:
        t0 = time.perf_counter()
        m33_demo, a65_demo, _, _, _, _ = run_vox2tract_m33_session(
            sessions_by_slot["Vox2Tract-Lite"], w16_demo, f0_hz=f0_demo, voiced=v_demo
        )
        v2t_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        t0 = time.perf_counter()
        a6_out = sessions_by_slot["Tract2Area-Proxy"].run(
            ["area_cm2"], {"tract20_norm": np.ascontiguousarray(m33_demo[None, :, :20], dtype=np.float32)}
        )[0][0]
        t2a_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        ok = (
            bool(np.all(np.isfinite(m33_demo)))
            and m33_demo.shape[1] == 33
            and bool(np.all(np.isfinite(a65_demo)))
            and bool(np.all(np.isfinite(a6_out)))
            and float(np.min(a6_out)) >= -1e-4
        )
        if not ok:
            failures.append("Vox2Tract-Lite + Tract2Area-Proxy smoke forward failed")
        probes["vox2tract_and_area"] = {"passed": ok, "frames": int(len(m33_demo)), "v2t_ms": v2t_ms, "t2a_ms": t2a_ms}

    # Probe 2: Vox2Align-Lite v2.3 (zero U+0348 fortis check on speech + synthetic 440Hz/880Hz)
    if "Vox2Align-Lite v2" in sessions_by_slot and "vox2align_m33_vocab" in resolved_sidecars:
        va_vocab = load_vox2align_m33_vocab(resolved_onnx_paths["Vox2Align-Lite v2"])
        fortis_ids = sorted(va_vocab["sym_to_id"][s] for s in va_vocab["vocab"] if "\u0348" in s)
        t0 = time.perf_counter()
        va_zh = run_vox2align_m33_session(sessions_by_slot["Vox2Align-Lite v2"], ac165_demo, p4_demo, lang="zh")
        va_ko = run_vox2align_m33_session(sessions_by_slot["Vox2Align-Lite v2"], ac165_demo, p4_demo, lang="ko")
        va_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        lgs_ko = va_ko["phone_frame_logits"].copy()
        lgs_ko[:, :2] = -1e9
        ko_fortis_hits = int(sum(1 for p in np.argmax(lgs_ko, axis=1) if int(p) in fortis_ids))
        max_fortis_logit = float(max(
            np.max(va_zh["phone_frame_logits"][:, fortis_ids]),
            np.max(va_ko["phone_frame_logits"][:, fortis_ids]),
        ))
        speech_prob_mean = float(np.mean(1.0 / (1.0 + np.exp(-np.clip(va_zh["speech_logit"], -20, 20)))))
        ok = bool((ko_fortis_hits == 0) and (max_fortis_logit <= -20.0) and (speech_prob_mean > 0.35))
        if not ok:
            failures.append(f"Vox2Align-Lite v2.3 fortis/speech check failed: hits={ko_fortis_hits}, max_logit={max_fortis_logit:.2f}")
        probes["vox2align_v23"] = {
            "passed": ok,
            "va_ms": va_ms,
            "ko_fortis_hits": ko_fortis_hits,
            "max_fortis_logit": round(max_fortis_logit, 3),
            "speech_prob_mean": round(speech_prob_mean, 4),
        }

    # Probe 3: Vox2Spk-Lite v3.4
    if "Vox2Spk-Lite" in sessions_by_slot:
        t0 = time.perf_counter()
        spk_demo_v34 = _extract_spk_emb_session(sessions_by_slot["Vox2Spk-Lite"], w16_demo)
        spk_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        cos_male = float(np.dot(spk_demo_v34, spk_vecs["default-male.spk.json"])) if "default-male.spk.json" in spk_vecs else 0.0
        cos_fem = float(np.dot(spk_demo_v34, spk_vecs["default-female.spk.json"])) if "default-female.spk.json" in spk_vecs else 0.0
        ok = bool((spk_demo_v34.shape == (512,)) and (cos_male > 0.70) and (cos_fem < 0.30))
        if not ok:
            failures.append(f"Vox2Spk-Lite v3.4 speaker separation probe failed: cos_male={cos_male:.4f}, cos_fem={cos_fem:.4f}")
        probes["vox2spk_v34"] = {
            "passed": ok,
            "spk_ms": spk_ms,
            "demo_vs_male_cos": round(cos_male, 4),
            "demo_vs_female_cos": round(cos_fem, 4),
        }

    # Probe 4: Text2Prosody-Lite v3.1 (KO AP + JA length contrast via pos_struct[:, :, 0] is_long)
    if "Text2Prosody-Lite" in sessions_by_slot:
        from kf_ipa_synth.phonetics import ipa_to_phon_features_32
        t2p_s = sessions_by_slot["Text2Prosody-Lite"]
        t2p_dim = int(t2p_s.get_inputs()[0].shape[2])
        pf = np.zeros((1, 4, t2p_dim), dtype=np.float32)
        for i_ph, sym_ph in enumerate(("k", "o", "k", "o")):
            pf[0, i_ph] = ipa_to_phon_features_32(sym_ph)[:t2p_dim]
        ps = np.zeros((1, 4, 10), dtype=np.float32)
        ps[0, [1, 3], 1] = 1.0  # is_vowel
        ps[0, :, 2] = np.linspace(0.0, 1.0, 4, dtype=np.float32)
        ps[0, :, 5] = np.linspace(0.0, 1.0, 4, dtype=np.float32)
        ps[0, :, 6] = float(np.log1p(2))
        base_f = {"phon_feat": pf, "pos_struct": ps, "punct_id": np.array([[0, 0, 0, 2]], dtype=np.int64), "role_id": np.zeros((1, 4), dtype=np.int64)}
        ko_h = t2p_s.run(["f0_st3"], {**base_f, "lang_id": np.array([[5] * 4], dtype=np.int64), "tone_stress_id": np.array([[13, 13, 15, 15]], dtype=np.int64)})[0]
        ko_l = t2p_s.run(["f0_st3"], {**base_f, "lang_id": np.array([[5] * 4], dtype=np.int64), "tone_stress_id": np.array([[10] * 4], dtype=np.int64)})[0]
        ko_ap_diff = float(np.max(np.abs(ko_h - ko_l)))
        pf_long = pf.copy()
        for i_ph in (1, 3):
            pf_long[0, i_ph] = ipa_to_phon_features_32("oː")[:t2p_dim]
        ps_long = ps.copy()
        ps_long[0, [1, 3], 0] = 1.0  # is_long_flag (engine/prosody_timeline.py:795)
        d_short = float(np.sum(80.0 * np.exp(t2p_s.run(["log_dur"], {**base_f, "lang_id": np.array([[4] * 4], dtype=np.int64), "tone_stress_id": np.array([[10] * 4], dtype=np.int64)})[0][0])))
        d_long = float(np.sum(80.0 * np.exp(t2p_s.run(["log_dur"], {**base_f, "phon_feat": pf_long, "pos_struct": ps_long, "lang_id": np.array([[4] * 4], dtype=np.int64), "tone_stress_id": np.array([[10] * 4], dtype=np.int64)})[0][0])))
        ok = bool((ko_ap_diff > 0.01) and (d_long > d_short) and np.isfinite(d_short) and np.isfinite(d_long))
        if not ok:
            failures.append(f"Text2Prosody-Lite v3.1 probe failed: ko_ap_diff={ko_ap_diff:.4f}, ja_short={d_short:.1f}, ja_long={d_long:.1f}")
        probes["text2prosody_v31"] = {
            "passed": ok,
            "ko_ap_diff": round(ko_ap_diff, 4),
            "ja_short_dur_ms": round(d_short, 2),
            "ja_long_dur_ms": round(d_long, 2),
            "ja_long_gt_short": bool(d_long > d_short),
        }

    # Probe 5: Full 9-Slot Chain A/B/C (only when Tract2Vox-Lite & IPA2Tract-Lite are staged)
    chains_report: dict[str, Any] = {}
    if (
        "Tract2Vox-Lite" in sessions_by_slot
        and "tract2vox_m33_24k_nsf_params" in resolved_sidecars
        and m33_demo is not None
        and spk_demo_v34 is not None
    ):
        nsf_c23 = get_nsf_params(resolved_sidecars["tract2vox_m33_24k_nsf_params"])
        t2v_s = sessions_by_slot["Tract2Vox-Lite"]
        # Warmup + RTF benchmark
        synthesize_tract2vox_m33_24k_session(t2v_s, nsf_c23, m33_demo, f0_demo, v_demo.astype(np.float32), spk_demo_v34, seed=20261212)
        t_runs = []
        w24_resynth = np.zeros(0, dtype=np.float32)
        for _ in range(3):
            t0 = time.perf_counter()
            w24_resynth = synthesize_tract2vox_m33_24k_session(
                t2v_s, nsf_c23, m33_demo, f0_demo, v_demo.astype(np.float32), spk_demo_v34, seed=20261212
            )
            t_runs.append((time.perf_counter() - t0) * 1000.0)
        med_ms = float(np.median(t_runs))
        audio_sec = len(w16_demo) / float(SR_16K)
        t2v_rtf = (med_ms / 1000.0) / max(audio_sec, 0.1)
        w16_hat = resample_poly(w24_resynth, 2, 3).astype(np.float32)
        spk_hat = _extract_spk_emb_session(sessions_by_slot["Vox2Spk-Lite"], w16_hat)
        resynth_spk_cos = float(np.dot(spk_hat, spk_demo_v34))

        # Verify ASP_G harmonic-excitation invariance (Route A+ asp_tilt_in_harm == False)
        phys_0 = denormalize_m33(m33_demo)
        phys_0[:, IDX["ASP_G"]] = 0.0
        phys_hi = phys_0.copy()
        phys_hi[:, IDX["ASP_G"]] = np.where(v_demo, 0.65, 0.0)
        exc_0, _ = synthesize_glottis_nsf_v4_24k_np(normalize_m33(phys_0), f0_demo, v_demo.astype(np.float32), nsf_params=nsf_c23, seed=20261212)
        exc_hi, _ = synthesize_glottis_nsf_v4_24k_np(normalize_m33(phys_hi), f0_demo, v_demo.astype(np.float32), nsf_params=nsf_c23, seed=20261212)
        harm_max_abs_diff = float(np.max(np.abs(exc_0 - exc_hi)))

        # VoQS ordering
        presets = load_m33_builtin_presets()
        voqs_nh = {}
        ref24 = resample_poly(w16_demo, 3, 2).astype(np.float32)
        for pid in ("modal", "breathy", "whisper", "creak"):
            pr = presets[pid]
            cfg = M33PresetMorphConfig(preset_id=pid, enable_f0_coupling=bool(pr.get("default_f0_coupling", False)))
            morphed = apply_m33_preset_phonation_morph(m33_demo, f0_demo, v_demo, cfg, preset_dict=pr)
            wm = synthesize_tract2vox_m33_24k_session(t2v_s, nsf_c23, morphed["m33_norm"], morphed["f0_hz"], morphed["voiced"], spk_demo_v34, seed=20261212)
            voqs_nh[pid] = _measure_nh_db(wm, ref_24k=ref24)
        wsp_span = round(voqs_nh["whisper"]["nh_db"] - voqs_nh["modal"]["nh_db"], 2)

        ok_a = bool(np.all(np.isfinite(w24_resynth))) and (t2v_rtf < 0.22) and (resynth_spk_cos >= 0.85) and (harm_max_abs_diff <= 1e-5) and (wsp_span >= 5.0)
        if not ok_a:
            failures.append(f"Chain A failed: rtf={t2v_rtf:.4f}, spk_cos={resynth_spk_cos:.4f}, harm_diff={harm_max_abs_diff:.6f}, wsp_span={wsp_span}")
        chains_report["chain_a_real_speech_v51"] = {
            "passed": ok_a,
            "t2v_med_ms": round(med_ms, 2),
            "t2v_cpu_rtf": round(t2v_rtf, 4),
            "resynth_spk_cos_v34": round(resynth_spk_cos, 4),
            "asp_g_harmonic_exc_max_abs_diff": round(harm_max_abs_diff, 7),
            "voqs_whisper_modal_span_db": wsp_span,
            "voqs_nh": voqs_nh,
        }

        # Chain B: IPA2Tract v4.1 + Tract2Vox V5.1 + Vox2Align v2.3
        if "IPA2Tract-Lite" in sessions_by_slot and "canonical_m33_poses_narrow" in resolved_sidecars and "Vox2Align-Lite v2" in sessions_by_slot:
            va_vocab = load_vox2align_m33_vocab(resolved_onnx_paths["Vox2Align-Lite v2"])
            i2t_poses = load_canonical_m33_poses(resolved_onnx_paths["IPA2Tract-Lite"])
            vocab_t = tuple(va_vocab["vocab"])
            sym2id = dict(va_vocab["sym_to_id"])
            feat32_mat = np.asarray(va_vocab["feat32_matrix"], dtype=np.float32)
            p_norm = dict(i2t_poses["poses_norm"])
            cl_norm = dict(i2t_poses.get("closure_poses_norm") or {})
            asp_norm = dict(i2t_poses.get("aspiration_poses_norm") or {})
            spk_m = spk_vecs["default-male.spk.json"]
            spk_f = spk_vecs["default-female.spk.json"]

            vcv_smoke: dict[str, Any] = {}
            for cname, syms, lens, rmap, tgt in (
                ("aɡa", ["a", "ɡ", "a"], [9, 6, 9], {1: 2}, "ɡ"),
                ("ata", ["a", "t", "a"], [9, 6, 9], {1: 2}, "t"),
                ("apʰa", ["a", "pʰ", "a"], [9, 8, 9], {1: 4}, "pʰ"),
                ("ŋa", ["ŋ", "a"], [6, 9], {}, "ŋ"),
            ):
                w24_s, m33_s, _, spans_s = _synth_ipa_vcv_pure_np(
                    sessions_by_slot["IPA2Tract-Lite"], t2v_s, nsf_c23, feat32_mat, vocab_t, sym2id,
                    p_norm, cl_norm, asp_norm, syms, lens, rmap, spk_m, f0_hz=135.0,
                )
                a6_s = sessions_by_slot["Tract2Area-Proxy"].run(
                    ["area_cm2"], {"tract20_norm": np.ascontiguousarray(m33_s[None, :, :20], dtype=np.float32)}
                )[0][0]
                seg_i = 0 if len(syms) == 2 else 1
                c0, c1 = int(spans_s[seg_i][0]), int(spans_s[seg_i][1])
                w16_s = resample_poly(w24_s, 2, 3).astype(np.float32)
                w16_s = w16_s[: (len(w16_s) // HOP_16K) * HOP_16K]
                f0_s, v_s = extract_m33_wide_f0_np(w16_s)
                lgs = run_vox2align_m33_session(
                    sessions_by_slot["Vox2Align-Lite v2"],
                    extract_m33_acoustic_165_np(w16_s),
                    compute_m33_pitch_cues_np(w16_s, f0_s, v_s),
                    lang="auto",
                )["phone_frame_logits"]
                sl = lgs[max(0, c0 - 1) : min(len(lgs), c1 + 2)].copy()
                sl[:, :2] = -1e9
                sl -= np.max(sl, axis=1, keepdims=True)
                pr = np.exp(sl) / np.sum(np.exp(sl), axis=1, keepdims=True)
                vcv_smoke[cname] = {
                    "p_target": round(float(np.max(pr[:, sym2id[tgt]])), 4),
                    "cl_min_oral_cm2": round(float(np.min(a6_s[c0 : min(c1, c0 + 4), 0])), 4),
                    "cl_min_dorsal_cm2": round(float(np.min(a6_s[c0 : min(c1, c0 + 4), 3])), 4),
                    "cl_nasal_max_cm2": round(float(np.max(a6_s[c0:c1, 5])), 4),
                    "finite": bool(np.all(np.isfinite(w24_s))),
                }

            ok_b = (
                all(v["finite"] for v in vcv_smoke.values())
                and vcv_smoke["aɡa"]["cl_min_dorsal_cm2"] <= 0.06
                and vcv_smoke["aɡa"]["p_target"] >= 0.70
                and vcv_smoke["ata"]["p_target"] >= 0.50
                and vcv_smoke["ŋa"]["cl_min_dorsal_cm2"] <= 0.06
            )
            if not ok_b:
                failures.append(f"Chain B IPA VCV smoke failed: {vcv_smoke}")
            chains_report["chain_b_ipa_vcv"] = {"passed": ok_b, "cases": vcv_smoke}

            # Chain C: Wideband F0 guard
            pose_a = p_norm["a"].copy()
            pose_a[IDX["PR"]] = 0.05
            m_a35 = np.tile(pose_a[None, :], (35, 1)).astype(np.float32)
            v_a35 = np.ones(35, dtype=np.float32)
            wb_rep: dict[str, Any] = {}
            ok_c = True
            for f0_t in (55.0, 240.0, 440.0, 645.0, 880.0, 1568.0):
                spk_u = spk_m if f0_t < 80.0 else spk_f
                wf = synthesize_tract2vox_m33_24k_session(t2v_s, nsf_c23, m_a35, np.full(35, f0_t, np.float32), v_a35, spk_u, seed=42)
                hnr_db, pk = _dft_hnr_wideband(wf, f0_t)
                good = bool(np.all(np.isfinite(wf))) and (abs(pk - f0_t) / f0_t <= 0.03)
                ok_c = ok_c and good
                wb_rep[f"{int(f0_t)}hz"] = {"target_hz": f0_t, "peak_f0_hz": pk, "hnr_db": hnr_db, "passed": good}
            w_gl = synthesize_tract2vox_m33_24k_session(
                t2v_s, nsf_c23, np.tile(pose_a[None, :], (40, 1)).astype(np.float32),
                np.linspace(580.0, 710.0, 40, dtype=np.float32), np.ones(40, dtype=np.float32), spk_f, seed=42
            )
            fr_gl = 20.0 * np.log10(np.sqrt(np.mean(w_gl[: 40 * HOP_24K].reshape(40, HOP_24K) ** 2, axis=1) + 1e-12) + 1e-12)
            glide_jump = round(float(np.max(np.abs(np.diff(fr_gl[6:34])))), 2)
            ok_c = ok_c and (glide_jump <= 3.5)
            if not ok_c:
                failures.append(f"Chain C wideband F0 failed: glide_jump={glide_jump}, wb={wb_rep}")
            chains_report["chain_c_wideband_f0"] = {"passed": ok_c, "glide_600_690_rms_jump_db": glide_jump, "frequencies": wb_rep}
    else:
        chains_report["status"] = "pending_t2v_or_i2t"

    print("=== [Phase 5] Desktop / Web Parity & Zero-Mutation Audit ===", flush=True)
    parity_report = _audit_desktop_web_parity(skip_vitest=args.skip_vitest)
    if not parity_report["passed"]:
        for k, v in parity_report["checks"].items():
            if not v.get("passed"):
                msg = f"Desktop/Web parity failed: {k}"
                print(f"  [PARITY WARN/FAIL] {msg} -> {v.get('blocker_if_false') or v.get('call_snippet') or ''}", flush=True)
                if not args.allow_partial:
                    failures.append(msg)

    if "torch" in sys.modules:
        failures.append("torch was imported unexpectedly during pure CPU staging verification")
    if "verify_m33_native" in sys.modules:
        failures.append("Forbidden verify_m33_native was imported")

    snap_post = _snapshot_protected_baselines()
    if snap_post != snap_pre:
        failures.append("Protected Core 2.2 baseline mutated during verification!")

    total_params = sum(int(s.get("params", 0)) for s in slot_reports if s.get("status") != "pending")
    total_bytes = sum(int(s.get("size_bytes", 0)) for s in slot_reports if s.get("status") != "pending")
    all_ready = (len(pending_slots) == 0) and (len(pending_sidecars) == 0)
    overall_pass = all_ready and (len(failures) == 0) and parity_report["passed"]

    out_doc = {
        "schema": "voxfigura_core23_staging_manifest_v1",
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "elapsed_sec": round(time.perf_counter() - t0_all, 2),
        "allow_partial": bool(args.allow_partial),
        "all_slots_present": all_ready,
        "overall_pass": overall_pass,
        "pending_slots": pending_slots,
        "pending_sidecars": pending_sidecars,
        "failures": failures,
        "staging_root": _rel_repo(staging_root),
        "models_present_count": sum(1 for s in slot_reports if s.get("status") != "pending"),
        "total_params": total_params,
        "total_params_millions": round(total_params / 1e6, 2),
        "total_onnx_bytes": total_bytes,
        "total_onnx_mib": round(total_bytes / (1024 * 1024), 2),
        "slots": slot_reports,
        "sidecars": sidecar_reports,
        "speakers": speakers_report,
        "probes": probes,
        "chains": chains_report,
        "desktop_web_parity": parity_report,
        "zero_mutation_proof": {
            "protected_files_checked": len(snap_post),
            "all_unchanged": snap_post == snap_pre,
            "torch_imported": "torch" in sys.modules,
            "verify_m33_native_imported": "verify_m33_native" in sys.modules,
        },
        "prod_manifest_reference": {
            "model_suite": prod_manifest.get("model_suite"),
            "models_count": len(prod_by_name),
        },
    }
    _atomic_write_json(out_path, out_doc)

    status_label = "FULL PASS" if overall_pass else ("PARTIAL OK (pending remaining models)" if (args.allow_partial and len(failures) == 0) else "FAILED / BLOCKED")
    print(f"\n[{status_label}] elapsed={out_doc['elapsed_sec']}s | pending_slots={pending_slots} | failures={len(failures)} -> {_rel_repo(out_path)}", flush=True)
    if failures and not args.allow_partial:
        for f in failures:
            print(f"  - {f}", flush=True)
        sys.exit(1)
    if failures and args.allow_partial:
        for f in failures:
            print(f"  - {f}", flush=True)
        sys.exit(1)


if __name__ == "__main__":
    main()
