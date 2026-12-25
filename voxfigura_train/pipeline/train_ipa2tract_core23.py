"""Phase 2.3B (Core 2.3): IPA2Tract-Lite v4.1 — Purified Pose Bank + High-F0 Singing + V5.1 Aspiration Contract.

Drop-in `cond_108` ONNX upgrade (11.11M Conformer+BiGRU, inputs `cond_108`, `x_base_33`, `pin_mask_33`
-> `m33_norm`) built for the Phase 2.2 `Vox2Tract v23` teacher cache and purified Core 2.3 pose bank:
  1. Purified Pose Bank: consumes `outputs/staging_core23/models/IPA2Tract-Lite/canonical_m33_poses_narrow.json`
     (0/86 stop/affricate closure anomalies, 100% closure & aspiration coverage, clean `ɡʷ/kʷ/qʷ/ʡ/õ/œ̃/dz/dʑ`).
  2. Internalized High-F0 (>330 Hz) Singing Modal Stability: F0-invariance augmentation (`280-900 Hz`) +
     `l_hif0_modal` keeps modal voiced vowels free of breathy/falsetto `ASP_G`/`RA` drift at 440/645/880 Hz.
  3. Aligned `IPA2Tract v4.1 <-> Tract2Vox V5.1` Voiceless Stop/Aspiration Contract (`#21`):
     - Fixes Core 2.2 `unv_cons_m` bug: constrains `RA <= -0.15` on `is_cl`, `RA <= -0.05` on `first_rel`,
       and `RA <= -0.04` on `asp_core` (`is_asp & ~f_last_asp`), while protecting `f_last_asp` natural VOT rise.
     - Raises `asp_core` `ASP_G` floor from `0.09` -> `0.14` phys (`-0.72` norm) for crisp `pʰ/tʰ/kʰ` under V5.1.
     - Adds native `tɕʰ` aspiration supervision (`ASP_G >= 0.30` phys, `XB >= 0.140`, `XT >= 0.135`, `CA >= 0.085`).
     - Adds `PR <= 885 Pa` (`+0.10625` norm) soft ceiling on unpinned voiceless obstruent releases/aspirations
       to stay strictly below V5's female >900 Pa resonance cliff.
  4. Balanced Nasal Closure & Post-Nasal Smoothness: reduces `post_nasal_jump` (`< 0.30`) via 2.5x nasal->oral
     boundary velocity/acceleration smoothing while maintaining `onset_ng_dor_min_cm2 <= 0.04`.
  5. Scarce-Consonant Dynamic Trajectory Augmentation: boosts `ref_dynamic_m33_bank.json` sampling on
     pharyngeal/palatal/lateral/voiced-affricate/weak-fricative segments.

Outputs strictly isolated under:
  - `experiments/m33_v2/outputs/checkpoints/ipa2tract_m33_v23/`
  - `experiments/m33_v2/outputs/metrics/ipa2tract_core23.jsonl`
  - `experiments/m33_v2/outputs/benchmarks/t2_v23_gate_report.json`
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
import queue
import re
import shutil
import sys

# VoxFigura-Core-Training self-contained path bootstrap
from voxfigura_train.config import bootstrap_paths as _vf_bootstrap_paths
_vf_bootstrap_paths()
import threading
import time
from typing import Any
from uuid import uuid4

import numpy as np
import onnxruntime as ort
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent
REPO_ROOT = ROOT.parents[1]
ENGINE_DIR = REPO_ROOT / "engine"
KF_PKG_DIR = ENGINE_DIR / "model_bundle" / "packages" / "kf_ipa_synth"
ONNX_TOOLS = ROOT / "__unused_onnx_tools__"
for p_str in (str(ONNX_TOOLS), str(KF_PKG_DIR), str(ROOT), str(ENGINE_DIR)):
    if Path(p_str).is_dir() and p_str not in sys.path:
        sys.path.insert(0, p_str)

from core23_helpers import (  # noqa: E402
    _T2LiveProbeCtx,
    _append_jsonl_strict,
    _atomic_torch_save,
    _atomic_write_json_strict,
    _classify_vocab_meta_v22,
    _extract_sd,
    _load_pose_bank_json,
    assert_clean_isolation_v23,
)

try:
    import onnx  # noqa: E402
    from onnx import TensorProto, helper, numpy_helper  # noqa: E402
except ImportError:
    onnx = None  # type: ignore[assignment]
    TensorProto = helper = numpy_helper = None  # type: ignore[assignment]

from m33_contract import M33_INDEX as IDX, M33_MAX, M33_MIN, denormalize_m33, normalize_m33  # noqa: E402
from m33_qta_baseline import compute_m33_qta_baseline_50hz  # noqa: E402
from train_ipa2tract_m33 import (  # noqa: E402
    IPA2TractM33,
    _bell_pin_envelope,
    _build_vocab_organ_mask20_matrix,
    _resample_traj_20,
)
from train_ipa2tract_m33_v4 import (  # noqa: E402
    _IPA2TractV4OnnxWrapper,
    _phase_u8_to_float4,
)
from train_tract2area_m33 import Tract2AreaProxyM33  # noqa: E402
from vox2align_m33_vocab import (  # noqa: E402
    ALIGN_M33_VOCAB,
    LANG_EN,
    LANG_JA,
    LANG_KO,
    SIL_ID,
    VOCAB_SIZE,
    build_vocab_feat32_matrix,
)

assert_clean_isolation_v23()

CORPUS_ROOT = Path(os.environ.get("M33_CORPUS_ROOT", os.environ.get("VOXFIGURA_DATA_ROOT", "data")))
DEFAULT_TEACHER_CACHE_V23 = CORPUS_ROOT / "core23_clean_cache" / "ipa2tract_m33_teacher_cache_v23.pt"
FALLBACK_TEACHER_CACHE_V22 = CORPUS_ROOT / "ipa2tract_m33_teacher_cache_v4_strict_narrow.pt"
DEFAULT_C23_CONTRACT_CACHE = CORPUS_ROOT / "core23_clean_cache" / "core23_real_contract_cache.pt"
FALLBACK_C22_CONTRACT_CACHE = CORPUS_ROOT / "core22_clean_cache" / "core22_real_contract_cache.pt"
DEFAULT_RELABELS_V23 = CORPUS_ROOT / "core23_clean_cache" / "core23_t1_soft_relabels.pt"
FALLBACK_RELABELS_V22 = CORPUS_ROOT / "core22_clean_cache" / "core22_t1_soft_relabels.pt"
NARROW_TRILL_MANIFEST = CORPUS_ROOT / "shards_m33_narrow_trill_8h" / "manifest_narrow_trill.json"

OUTPUTS_DIR = ROOT / "outputs"
DEFAULT_OUT_DIR = OUTPUTS_DIR / "checkpoints" / "ipa2tract_m33_v23"
DEFAULT_METRICS_PATH = OUTPUTS_DIR / "metrics" / "ipa2tract_core23.jsonl"
DEFAULT_GATE_JSON = OUTPUTS_DIR / "benchmarks" / "t2_v23_gate_report.json"
SMOKE_OUT_DIR = OUTPUTS_DIR / "smoke_core23_t2"

WARM_CKPT_V22 = OUTPUTS_DIR / "checkpoints" / "ipa2tract_m33_v22" / "best.pt"
WARM_CKPT_V4 = OUTPUTS_DIR / "checkpoints" / "ipa2tract_m33_v4_qta" / "best.pt"
AREA_CKPT = OUTPUTS_DIR / "checkpoints" / "tract2area_m33" / "best.pt"

MODELS_DIR = ENGINE_DIR / "model_bundle" / "models"
DEFAULT_PURIFIED_POSES_JSON = OUTPUTS_DIR / "staging_core23" / "models" / "IPA2Tract-Lite" / "canonical_m33_poses_narrow.json"
DEFAULT_REF_DYN_JSON = MODELS_DIR / "IPA2Tract-Lite" / "ref_dynamic_m33_bank.json"
DEFAULT_T2V_V51_ONNX = OUTPUTS_DIR / "staging_core23" / "models" / "Tract2Vox-Lite" / "tract2vox_lite.onnx"
DEFAULT_T2V_V51_NSF = OUTPUTS_DIR / "staging_core23" / "models" / "Tract2Vox-Lite" / "tract2vox_m33_24k_nsf_params.json"
FALLBACK_T2V_V5_ONNX = MODELS_DIR / "Tract2Vox-Lite" / "tract2vox_lite.onnx"
FALLBACK_T2V_V5_NSF = MODELS_DIR / "Tract2Vox-Lite" / "tract2vox_m33_24k_nsf_params.json"
DEFAULT_V2A_V23_ONNX = OUTPUTS_DIR / "staging_core23" / "models" / "Vox2Align-Lite" / "vox2align_lite_v2.onnx"
FALLBACK_V2A_V22_ONNX = MODELS_DIR / "Vox2Align-Lite" / "vox2align_lite_v2.onnx"
STAGED_MALE_SPK = OUTPUTS_DIR / "staging_core23" / "speakers" / "default-male.spk.json"
STAGED_FEMALE_SPK = OUTPUTS_DIR / "staging_core23" / "speakers" / "default-female.spk.json"
FALLBACK_MALE_SPK = ENGINE_DIR / "model_bundle" / "speakers" / "default-male.spk.json"
FALLBACK_FEMALE_SPK = ENGINE_DIR / "model_bundle" / "speakers" / "default-female.spk.json"

# Physical Contract subphase bits
BIT_CLOSURE = 1
BIT_RELEASE = 2
BIT_ASPIRATION = 4
BIT_VOICED = 8
BIT_UNCLOSED_STOP = 16
BIT_FINE_ANCHOR = 32
BIT_ALLOW_ORAL_OBS_CL = 64
BIT_PASSIVE_VELAR_DEVOICE = 128

COND_DIM_V23 = 32 + 4 + 4 + 2 + 33 + 33  # 108 (drop-in ONNX identical to Core 2.2)
ACTIVE_ORAL_8_INDICES: tuple[int, ...] = tuple(IDX[k] for k in ("LP", "LD", "TCX", "TCY", "TTX", "TTY", "TBX", "TBY"))
DORSAL_POS_INDICES: tuple[int, ...] = tuple(IDX[k] for k in ("TBX", "TBY", "TCX", "TCY"))

# Core 2.3 <-> V5.1 Aligned Aspiration & Aerodynamic Contract (#61/#62 Run 2c)
UNV_CL_RA_MAX = -0.15       # Voiceless closure RA <= -0.15
UNV_FIRST_REL_RA_MAX = -0.05
UNV_ASP_CORE_RA_MAX = -0.04  # Enforced on asp_core (is_asp & ~f_last_asp), fixing Core 2.2 exemption
ASP_FLOOR_NORM_V23 = -0.60  # 0.20 phys ASP_G (V5.1 dual-path zero-crosstalk head -> crisp pʰ/tʰ/kʰ)
UNV_CL_ASPG_MAX_NORM = -0.93  # <= 0.035 phys ASP_G on voiceless closures (prevents silent-closure hiss on #pʰa)
TCH_ASP_G_FLOOR_NORM = -0.38  # 0.31 phys ASP_G for tɕʰ aspiration core
UNV_CL_PR_MAX_NORM = (790.0 - 800.0) / 800.0      # -0.0125 norm = 790 Pa (quiet silent voiceless closure)
UNV_UNASP_REL_PR_MAX_NORM = (865.0 - 800.0) / 800.0  # +0.08125 norm = 865 Pa (keeps apa crisp -> >=+8 dB apʰa lift)
UNV_ASP_PR_MIN_NORM = (1000.0 - 800.0) / 800.0    # +0.250 norm = 1000 Pa (full plateau from first_asp -> #pʰa >= 0.60)
UNV_OBSTR_PR_CAP_NORM = (1048.0 - 800.0) / 800.0  # +0.310 norm = 1048 Pa (strictly within #61 920..1060 Pa gate)

# Physical -> normalized helpers for tɕʰ glottal floors (XB >= 0.140, XT >= 0.135, CA >= 0.085)
def _phys_to_norm_dim(name: str, val_phys: float) -> float:
    i = IDX[name]
    lo, hi = float(M33_MIN[i]), float(M33_MAX[i])
    return float(np.clip(2.0 * (val_phys - lo) / (hi - lo) - 1.0, -1.0, 1.0))

TCH_XB_FLOOR_NORM = _phys_to_norm_dim("XB", 0.140)
TCH_XT_FLOOR_NORM = _phys_to_norm_dim("XT", 0.135)
TCH_CA_FLOOR_NORM = _phys_to_norm_dim("CA", 0.085)
TCH_PR_MIN_NORM = _phys_to_norm_dim("PR", 860.0)
TCH_PR_MAX_NORM = _phys_to_norm_dim("PR", 915.0)

# High-F0 (>330 Hz) modal stability thresholds
HIF0_MODAL_ASP_MAX_NORM = -0.78  # <= 0.11 phys ASP_G on unpinned modal vowels > 330 Hz
HIF0_MODAL_RA_MIN_NORM = 0.55    # >= +0.55 RA on unpinned modal vowels > 330 Hz

# Scarce consonants prioritized for ref_dynamic Mode-B trajectory augmentation
SCARCE_REF_SYMS: frozenset[str] = frozenset({
    "\u0127", "\u0295", "\u02a1", "\u029c",  # pharyngeal/epiglottal: ħ ʕ ʡ ʜ
    "c", "c\u02b0", "\u025f", "\u0272", "\u028e", "\u00e7",  # palatal
    "\u026c", "\u026e", "t\u026c", "d\u026e",  # lateral fricatives/affricates
    "dz", "d\u0291", "d\u0292", "d\u0290",  # voiced affricates
    "\u0278", "\u03b2", "\u03c7", "\u0281", "\u0262", "\u0299", "\u0280",  # weak/uvular/trill
})

FORTIS_PAIR_SYMS: tuple[tuple[str, str], ...] = (
    ("p\u0348", "p"), ("t\u0348", "t"), ("k\u0348", "k"),
    ("s\u0348", "s"), ("\u0255\u0348", "\u0255"), ("t\u0255\u0348", "t\u0255"),
)
SYM2ID: dict[str, int] = {s: i for i, s in enumerate(ALIGN_M33_VOCAB)}
TCH_ASP_PID: int = SYM2ID["t\u0255\u02b0"]
NG_ID: int = SYM2ID["\u014b"]
_PROGRESS_META_KEYS = frozenset({"step", "lr", "time", "oral_obs_hits", "unv_hits", "hif0_hits"})
_JVS_PROMPT_RE = re.compile(r"(parallel100_\d+|basic5000_\d+)", re.IGNORECASE)


def _atomic_copy_file(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.parent / f".{dst.name}.{os.getpid()}.{uuid4().hex[:8]}.tmp"
    try:
        shutil.copy2(src, tmp)
        for attempt in range(30):
            try:
                os.replace(tmp, dst)
                return
            except OSError:
                if attempt == 29:
                    raise
                time.sleep(0.05)
    finally:
        if tmp.exists():
            try:
                tmp.unlink()
            except OSError:
                pass


def _write_t2_v23_progress(
    out_dir: Path,
    *,
    status: str,
    step: int,
    total_steps: int,
    lr: float,
    samples_per_sec: float,
    eta_minutes: float,
    best_ckpt: str,
    metrics: dict[str, Any],
    counters: dict[str, Any],
) -> None:
    clean_metrics = {k: v for k, v in metrics.items() if k not in _PROGRESS_META_KEYS}
    payload = {
        "updated_at": round(time.time(), 3),
        "step_id": "P2_3B_ipa2tract",
        "model_key": "ipa2tract_core23",
        "script": "train_ipa2tract_core23.py",
        "status": "completed" if status == "done" else status,
        "step": int(step),
        "total_steps": int(total_steps),
        "lr": round(float(lr), 8),
        "samples_per_sec": round(float(samples_per_sec), 1),
        "eta_minutes": round(float(eta_minutes), 1),
        "best_ckpt": str(best_ckpt),
        "pct": round(100.0 * step / max(1, total_steps), 1),
        "counters": counters,
        "metrics": clean_metrics,
    }
    _atomic_write_json_strict(out_dir / "progress.json", payload)


def _build_zone_and_obs_luts_v23(stop_meta: dict[int, dict[str, Any]]) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    is_obs = np.zeros(VOCAB_SIZE, dtype=np.bool_)
    is_nas = np.zeros(VOCAB_SIZE, dtype=np.bool_)
    is_vow = np.zeros(VOCAB_SIZE, dtype=np.bool_)
    z_a = np.zeros(VOCAB_SIZE, dtype=np.int64)
    z_b = np.zeros(VOCAB_SIZE, dtype=np.int64)
    for pid in range(2, VOCAB_SIZE):
        m = stop_meta[pid]
        zs = m["zones"]
        za0 = int(zs[0])
        zb0 = int(zs[1] if len(zs) > 1 else zs[0])
        z_a[pid] = za0
        z_b[pid] = zb0
        is_obs[pid] = bool(m["is_oral_obstruent"])
        is_nas[pid] = bool(m["is_nasal"]) and (za0 != 4)
        is_vow[pid] = bool(m["is_vowel"])
    return is_obs, is_nas, is_vow, z_a, z_b


def _load_ref_dynamic_bank(ref_json_path: Path) -> dict[int, list[np.ndarray]]:
    if not ref_json_path.is_file():
        return {}
    d = json.loads(ref_json_path.read_text(encoding="utf-8"))
    bank: dict[int, list[np.ndarray]] = defaultdict(list)
    templates = d.get("templates")
    if isinstance(templates, dict):
        for sym, entry in templates.items():
            if not isinstance(entry, dict):
                continue
            vid = entry.get("vocab_id")
            if vid is None:
                vid = SYM2ID.get(str(sym))
            traj = entry.get("traj_16x33_norm")
            if vid is not None and 1 < int(vid) < VOCAB_SIZE and traj:
                arr = np.asarray(traj, dtype=np.float32)
                if arr.ndim == 2 and arr.shape[1] == 33:
                    bank[int(vid)].append(arr)
    return dict(bank)


def _load_narrow_trill_clips(max_clips: int) -> list[dict[str, Any]]:
    if not NARROW_TRILL_MANIFEST.is_file() or max_clips <= 0:
        return []
    man = json.loads(NARROW_TRILL_MANIFEST.read_text(encoding="utf-8"))
    out: list[dict[str, Any]] = []
    for sh in man.get("shards", ()):
        if str(sh.get("split", "")) != "train":
            continue
        p = Path(sh["path"])
        if not p.is_file():
            continue
        with np.load(p) as z:
            m33_n = normalize_m33(z["m33"]).astype(np.float16)
            f0 = z["f0_hz"].astype(np.float32)
            vf = z["valid_f0"].astype(bool)
            for i in range(len(m33_n)):
                T = int(m33_n.shape[1])
                fq = np.clip(np.round(np.where(vf[i], f0[i], 0.0) * 16.0), 0, 32000).astype(np.int16)
                out.append({
                    "source": "narrow_ipa_trill",
                    "n_frames": T,
                    "m33_f16": m33_n[i],
                    "f0_q16": fq,
                    "phone_ids": np.zeros(T, dtype=np.uint8),
                    "subphase_mask": np.zeros(T, dtype=np.uint8),
                    "is_synth": True,
                    "is_geom_only": False,
                })
                if len(out) >= max_clips:
                    return out
    return out


def _build_clean_feat32_neighbor_table(feat32_mat: np.ndarray, fortis_ids: set[int], top_k: int = 4) -> np.ndarray:
    V = feat32_mat.shape[0]
    unit = feat32_mat / (np.linalg.norm(feat32_mat, axis=1, keepdims=True) + 1e-6)
    sim = unit @ unit.T
    nn_table = np.zeros((V, top_k), dtype=np.int32)
    f_list = sorted(fortis_ids)
    for pid in range(V):
        s = sim[pid].copy()
        s[0] = -2.0; s[SIL_ID] = -2.0; s[pid] = -2.0
        if f_list:
            s[f_list] = -2.0
        nn_table[pid] = np.argsort(s)[::-1][:top_k]
    return nn_table


def _build_frame_conditioning_v23(
    phone_ids: np.ndarray,
    phase_u8: np.ndarray | None,
    f0_q16: np.ndarray,
    m33_tgt: np.ndarray,
    feat32_mat: np.ndarray,
    pose_bank: np.ndarray,
    closure_bank: np.ndarray,
    asp_bank: np.ndarray,
    rng: np.random.Generator | None,
    *,
    is_synth_anchor: bool = False,
    allow_mode_a: bool = True,
    nn_table: np.ndarray | None = None,
    ref_dynamic_bank: dict[int, list[np.ndarray]] | None = None,
    custom_pf32: np.ndarray | None = None,
    organ_mask_table: np.ndarray | None = None,
    scarce_pids: frozenset[int] = frozenset(),
    hif0_aug_prob: float = 0.25,
    cached_qta: tuple[np.ndarray, np.ndarray, np.ndarray, list[tuple[int, int, int]]] | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Build Core 2.3 `(cond_108, x_base_33, pin_mask_33, eff_tgt_33, phase4, f0_hz_eff)` with high-F0 invariance."""
    T = int(m33_tgt.shape[0])
    fq = f0_q16[:T].astype(np.float32) * np.float32(1.0 / 16.0)
    v = (fq > 19.0).astype(np.float32)
    pin_m = np.zeros((T, 33), dtype=np.float32)
    eff_tgt = m33_tgt.copy()

    # Core 2.3 Upgrade A: High-F0 singing invariance augmentation on modal speech utterances
    f0_eff = fq.copy()
    if (rng is not None) and (not is_synth_anchor) and (float(rng.random()) < hif0_aug_prob):
        voiced_idx = np.flatnonzero(v > 0.5)
        if voiced_idx.size >= 8:
            # Check clean modal glottis (low ASP_G, positive RA, low DP) before shifting F0 into 280-900 Hz singing band
            asp_med = float(np.median(m33_tgt[voiced_idx, IDX["ASP_G"]]))
            ra_med = float(np.median(m33_tgt[voiced_idx, IDX["RA"]]))
            dp_med = float(np.median(m33_tgt[voiced_idx, IDX["DP"]]))
            if asp_med <= -0.70 and ra_med >= 0.45 and dp_med <= -0.60:
                cur_med = float(np.median(fq[voiced_idx]))
                target_f0 = float(np.exp(rng.uniform(math.log(280.0), math.log(900.0))))
                scale = target_f0 / max(cur_med, 60.0)
                f0_eff = np.where(v > 0.5, np.clip(fq * scale, 180.0, 1200.0), 0.0).astype(np.float32)

    if is_synth_anchor:
        pf32 = np.zeros((T, 32), dtype=np.float32)
        pos4 = np.zeros((T, 4), dtype=np.float32)
        phase4 = np.zeros((T, 4), dtype=np.float32)
        phase4[:, 3] = v
        step_k = int(rng.integers(5, 11)) if rng is not None else 7
        anc_idx = np.unique(np.concatenate(([0, T - 1], np.arange(0, T, step_k))))
        x_base = np.zeros((T, 33), dtype=np.float32)
        t_grid = np.arange(T, dtype=np.float32)
        for c in range(33):
            x_base[:, c] = np.interp(t_grid, anc_idx.astype(np.float32), m33_tgt[anc_idx, c])
        pin_m[anc_idx, :] = 1.0
    else:
        ph = phone_ids[:T].astype(np.int64)
        safe_ph = np.where(ph < VOCAB_SIZE, ph, SIL_ID)
        pf32 = custom_pf32[:T].astype(np.float32).copy() if custom_pf32 is not None else feat32_mat[safe_ph].copy()
        if cached_qta is not None:
            xb_c, pos4_c, ph4_c, spans = cached_qta
            x_base = xb_c.astype(np.float32).copy()
            pos4 = pos4_c.astype(np.float32)
            phase4 = ph4_c.astype(np.float32)
        else:
            phase4 = _phase_u8_to_float4(phase_u8[:T]) if phase_u8 is not None else np.zeros((T, 4), dtype=np.float32)
            if phase_u8 is None:
                phase4[:, 3] = v

            raw_base = pose_bank[safe_ph].copy()
            if phase_u8 is not None:
                cl_m = phase4[:, 0] > 0.5
                asp_m = phase4[:, 2] > 0.5
                if np.any(cl_m):
                    raw_base[cl_m] = closure_bank[safe_ph[cl_m]]
                if np.any(asp_m):
                    raw_base[asp_m] = asp_bank[safe_ph[asp_m]]

            pos4 = np.zeros((T, 4), dtype=np.float32)
            spans = []
            s0 = 0
            while s0 < T:
                s1 = s0 + 1
                while s1 < T and ph[s1] == ph[s0]:
                    s1 += 1
                dur = s1 - s0
                pos4[s0:s1, 0] = np.linspace(0.0, 1.0, dur, dtype=np.float32) if dur > 1 else 0.5
                pos4[s0:s1, 1] = float(np.clip(math.log(max(1.0, dur * 20.0) / 80.0), -2.0, 2.0))
                pos4[s0, 2] = 1.0
                pos4[s1 - 1, 3] = 1.0
                if int(safe_ph[s0]) > SIL_ID:
                    spans.append((s0, s1, int(safe_ph[s0])))
                s0 = s1

            is_cl_m = (phase4[:, 0] > 0.5) if phase_u8 is not None else np.zeros(T, dtype=bool)
            x_base = compute_m33_qta_baseline_50hz(raw_base, is_closure_50hz=is_cl_m)
        if rng is not None:
            u = float(rng.random())
            # Boost scarce consonant dynamic ref injection (Mode B) when scarce symbols are present
            has_scarce = bool(ref_dynamic_bank) and any(sp_pid in scarce_pids for _, _, sp_pid in spans)
            p_mode_b = 0.28 if has_scarce else 0.14
            if allow_mode_a and u < 0.08:
                src_p = float(rng.uniform(0.50, 0.90))
                pin_m[:, 20:] = src_p
                x_base[:, 20:] = eff_tgt[:, 20:]
            elif u < 0.08 + p_mode_b and ref_dynamic_bank and spans:
                cands = [sp for sp in spans if sp[2] in ref_dynamic_bank]
                if cands:
                    scarce_cands = [sp for sp in cands if sp[2] in scarce_pids]
                    pool_c = scarce_cands if (scarce_cands and float(rng.random()) < 0.70) else cands
                    sa, sb, pid_c = pool_c[int(rng.integers(len(pool_c)))]
                    tlist = ref_dynamic_bank[pid_c]
                    tr = tlist[int(rng.integers(len(tlist)))]
                    w20 = organ_mask_table[pid_c] if organ_mask_table is not None else np.ones(20, dtype=np.float32)
                    res20 = _resample_traj_20(tr, sb - sa)
                    bell = _bell_pin_envelope(sb - sa, peak=0.95, edge=0.28)[:, None]
                    pin_m[sa:sb, :20] = np.maximum(pin_m[sa:sb, :20], bell * w20[None, :])
                    x_base[sa:sb, :20] = np.where(w20[None, :] > 0.05, res20, x_base[sa:sb, :20])
                    eff_tgt[sa:sb, :20] = (1.0 - bell * w20[None, :]) * eff_tgt[sa:sb, :20] + (bell * w20[None, :]) * res20
            elif u < 0.36 and spans and nn_table is not None:
                sa, sb, pid_c = spans[int(rng.integers(len(spans)))]
                k_alt = int(nn_table[pid_c, int(rng.integers(nn_table.shape[1]))])
                if k_alt > SIL_ID:
                    bell = _bell_pin_envelope(sb - sa, peak=0.90, edge=0.25)[:, None]
                    x_base[sa:sb, :20] = pose_bank[k_alt, :20]
                    pin_m[sa:sb, :20] = bell

    f0_norm = np.where(v > 0.5, np.clip(np.log2(np.maximum(20.0, f0_eff) / 150.0) / 2.0, -2.0, 2.0), 0.0).astype(np.float32)
    f0v = np.stack([f0_norm, v], axis=-1)
    cond = np.concatenate([pf32, pos4, phase4, f0v, x_base, pin_m], axis=-1).astype(np.float32)
    return cond, x_base.astype(np.float32), pin_m.astype(np.float32), eff_tgt.astype(np.float32), phase4, f0_eff


def _collate_t2_v23_batch(
    batch_recs: list[dict[str, Any]],
    use_rng: np.random.Generator | None,
    ctx: dict[str, Any],
) -> dict[str, torch.Tensor]:
    B = len(batch_recs)
    T_max = max(int(r["n_frames"]) for r in batch_recs)
    T_max = ((T_max + 15) // 16) * 16
    cond_b = np.zeros((B, T_max, COND_DIM_V23), dtype=np.float32)
    xb_b = np.zeros((B, T_max, 33), dtype=np.float32)
    pm_b = np.zeros((B, T_max, 33), dtype=np.float32)
    tgt_b = np.zeros((B, T_max, 33), dtype=np.float32)
    ph4_b = np.zeros((B, T_max, 4), dtype=np.float32)
    f0_hz_b = np.zeros((B, T_max), dtype=np.float32)
    ar6_b = np.zeros((B, T_max, 6), dtype=np.float32)
    has_ar6_b = np.zeros((B,), dtype=np.float32)
    c23_m33_b = np.zeros((B, T_max, 33), dtype=np.float32)
    has_c23_guide_b = np.zeros((B,), dtype=np.float32)
    unclosed_b = np.zeros((B, T_max), dtype=np.float32)
    oral_obs_b = np.zeros((B, T_max), dtype=np.float32)
    nasal_cl_b = np.zeros((B, T_max), dtype=np.float32)
    nasal_all_b = np.zeros((B, T_max), dtype=np.float32)
    weak_coda_ng_b = np.zeros((B, T_max), dtype=np.float32)
    nasal_bnd_w_b = np.ones((B, T_max), dtype=np.float32)
    is_tch_b = np.zeros((B, T_max), dtype=np.float32)
    za_b = np.zeros((B, T_max), dtype=np.int64)
    zb_b = np.zeros((B, T_max), dtype=np.int64)
    geom_only_b = np.zeros((B,), dtype=np.float32)
    vm_b = np.zeros((B, T_max), dtype=np.float32)

    is_obs_lut = ctx["is_obs_lut"]
    is_nas_lut = ctx["is_nas_lut"]
    is_vow_lut = ctx["is_vow_lut"]
    za_lut = ctx["z_a_lut"]
    zb_lut = ctx["z_b_lut"]

    for bi, r in enumerate(batch_recs):
        T = int(r["n_frames"])
        m33_t = r["m33_f16"][:T].astype(np.float32)
        is_syn = bool(r.get("is_synth", False))
        is_geom_only = bool(r.get("is_geom_only", False))
        ph_i = r.get("phone_ids", np.zeros(T, dtype=np.uint8))[:T]
        ph_u8 = r.get("subphase_mask")

        qta_c = r.get("_qta_cache")
        if (not is_syn) and qta_c is None:
            # Lazily compute deterministic static qTA baseline ONCE per utterance (~900 MB RAM total -> 10x speedup!)
            ph_c = ph_i.astype(np.int64)
            safe_c = np.where(ph_c < VOCAB_SIZE, ph_c, SIL_ID)
            ph4_c = _phase_u8_to_float4(ph_u8[:T]) if ph_u8 is not None else np.zeros((T, 4), dtype=np.float32)
            if ph_u8 is None:
                ph4_c[:, 3] = (r["f0_q16"][:T].astype(np.float32) * np.float32(1.0 / 16.0) > 19.0).astype(np.float32)
            raw_b = ctx["pose_bank"][safe_c].copy()
            if ph_u8 is not None:
                cl_mc = ph4_c[:, 0] > 0.5
                asp_mc = ph4_c[:, 2] > 0.5
                if np.any(cl_mc):
                    raw_b[cl_mc] = ctx["closure_bank"][safe_c[cl_mc]]
                if np.any(asp_mc):
                    raw_b[asp_mc] = ctx["asp_bank"][safe_c[asp_mc]]
            pos4_c = np.zeros((T, 4), dtype=np.float32)
            spans_c: list[tuple[int, int, int]] = []
            s0_c = 0
            while s0_c < T:
                s1_c = s0_c + 1
                while s1_c < T and ph_c[s1_c] == ph_c[s0_c]:
                    s1_c += 1
                dur_c = s1_c - s0_c
                pos4_c[s0_c:s1_c, 0] = np.linspace(0.0, 1.0, dur_c, dtype=np.float32) if dur_c > 1 else 0.5
                pos4_c[s0_c:s1_c, 1] = float(np.clip(math.log(max(1.0, dur_c * 20.0) / 80.0), -2.0, 2.0))
                pos4_c[s0_c, 2] = 1.0
                pos4_c[s1_c - 1, 3] = 1.0
                if int(safe_c[s0_c]) > SIL_ID:
                    spans_c.append((s0_c, s1_c, int(safe_c[s0_c])))
                s0_c = s1_c
            is_cl_c = (ph4_c[:, 0] > 0.5) if ph_u8 is not None else np.zeros(T, dtype=bool)
            xb_c = compute_m33_qta_baseline_50hz(raw_b, is_closure_50hz=is_cl_c)
            qta_c = (xb_c.astype(np.float16), pos4_c.astype(np.float16), ph4_c.astype(np.float16), spans_c)
            r["_qta_cache"] = qta_c

        c_i, xb_i, pm_i, tgt_i, p4_i, f0_eff_i = _build_frame_conditioning_v23(
            ph_i, ph_u8, r["f0_q16"][:T], m33_t,
            ctx["feat32_mat"], ctx["pose_bank"], ctx["closure_bank"], ctx["asp_bank"],
            use_rng,
            is_synth_anchor=is_syn,
            allow_mode_a=(not is_geom_only),
            nn_table=ctx["nn_table"],
            ref_dynamic_bank=ctx["ref_dynamic_bank"],
            custom_pf32=r.get("custom_pf32_f16"),
            organ_mask_table=ctx["organ_mask_table"],
            scarce_pids=ctx["scarce_pids"],
            hif0_aug_prob=float(ctx.get("hif0_aug_prob", 0.25)),
            cached_qta=qta_c,
        )
        if use_rng is not None and float(use_rng.random()) < 0.10:
            c_i[:, 33] = 0.0

        cond_b[bi, :T] = c_i
        xb_b[bi, :T] = xb_i
        pm_b[bi, :T] = pm_i
        tgt_b[bi, :T] = tgt_i
        ph4_b[bi, :T] = p4_i
        f0_hz_b[bi, :T] = f0_eff_i
        geom_only_b[bi] = 1.0 if is_geom_only else 0.0
        vm_b[bi, :T] = 1.0

        ar6_r = r.get("ar6_f16")
        if ar6_r is not None:
            ar6_b[bi, :T] = ar6_r[:T].astype(np.float32)
            has_ar6_b[bi] = 1.0
        c23_r = r.get("c23_m33_f16")
        if c23_r is None:
            c23_r = r.get("c22_m33_f16")
        if (not is_syn) and (not is_geom_only) and (c23_r is not None):
            c23_m33_b[bi, :T] = c23_r[:T].astype(np.float32)
            has_c23_guide_b[bi] = 1.0
        if ph_u8 is not None and len(ph_u8) >= T:
            unclosed_b[bi, :T] = ((ph_u8[:T] & BIT_UNCLOSED_STOP) != 0).astype(np.float32)

        if not is_syn:
            safe_p = np.where(ph_i < VOCAB_SIZE, ph_i, SIL_ID)
            oral_obs_b[bi, :T] = is_obs_lut[safe_p].astype(np.float32)
            is_tch_b[bi, :T] = (safe_p == TCH_ASP_PID).astype(np.float32)
            za_i, zb_i = za_lut[safe_p], zb_lut[safe_p]
            za_b[bi, :T] = za_i
            zb_b[bi, :T] = zb_i
            nas_m = is_nas_lut[safe_p]
            nasal_all_b[bi, :T] = nas_m.astype(np.float32)

            is_vow_f = is_vow_lut[safe_p]
            prev_is_vow = np.zeros(T, dtype=bool)
            last_vow_before = False
            s0 = 0
            while s0 < T:
                s1 = s0 + 1
                while s1 < T and safe_p[s1] == safe_p[s0]:
                    s1 += 1
                prev_is_vow[s0:s1] = last_vow_before
                last_vow_before = bool(is_vow_f[s0])
                # Upgrade C: 2.5x smoothness around nasal->oral transitions to pull post_nasal_jump < 0.30
                if s0 > 0 and bool(nas_m[s0 - 1]) and (not bool(nas_m[s0])):
                    nasal_bnd_w_b[bi, max(0, s0 - 2) : min(T, s0 + 3)] = 2.5
                s0 = s1

            if ar6_r is not None:
                ar6_np = ar6_b[bi, :T]
                a_zone_min = np.minimum(
                    np.take_along_axis(ar6_np, za_i[:, None], axis=1)[:, 0],
                    np.take_along_axis(ar6_np, zb_i[:, None], axis=1)[:, 0],
                )
                weak_ng = (safe_p == NG_ID) & prev_is_vow & (ar6_np[:, 3] > 0.30)
                weak_coda_ng_b[bi, :T] = weak_ng.astype(np.float32)
                nasal_cl_b[bi, :T] = (nas_m & ((~prev_is_vow) | (a_zone_min <= 0.18)) & (~weak_ng)).astype(np.float32)
            else:
                nasal_cl_b[bi, :T] = (nas_m & (~prev_is_vow)).astype(np.float32)

    return {
        "cond": torch.from_numpy(cond_b),
        "x_base": torch.from_numpy(xb_b),
        "pin_mask": torch.from_numpy(pm_b),
        "x_tgt": torch.from_numpy(tgt_b),
        "phase4": torch.from_numpy(ph4_b),
        "f0_hz": torch.from_numpy(f0_hz_b),
        "ar6": torch.from_numpy(ar6_b),
        "has_ar6": torch.from_numpy(has_ar6_b),
        "c23_m33": torch.from_numpy(c23_m33_b),
        "has_c23_guide": torch.from_numpy(has_c23_guide_b),
        "unclosed": torch.from_numpy(unclosed_b),
        "oral_obs": torch.from_numpy(oral_obs_b),
        "nasal_cl": torch.from_numpy(nasal_cl_b),
        "nasal_all": torch.from_numpy(nasal_all_b),
        "weak_coda_ng": torch.from_numpy(weak_coda_ng_b),
        "nasal_bnd_w": torch.from_numpy(nasal_bnd_w_b),
        "is_tch": torch.from_numpy(is_tch_b),
        "za": torch.from_numpy(za_b),
        "zb": torch.from_numpy(zb_b),
        "geom_only": torch.from_numpy(geom_only_b),
        "vm": torch.from_numpy(vm_b),
    }


@torch.no_grad()
def evaluate_hif0_and_aspiration_probes(
    model: IPA2TractM33,
    area_proxy: Tract2AreaProxyM33,
    pose_bank: np.ndarray,
    closure_bank: np.ndarray,
    asp_bank: np.ndarray,
    feat32_mat: np.ndarray,
    stop_meta: dict[int, dict[str, Any]],
    device: torch.device,
) -> dict[str, Any]:
    """Direct Core 2.3 trajectory probes: high-F0 (440/645/880 Hz) modal drift, aspiration RA/ASP_G/PR, post-nasal jump."""
    model.eval()

    def _run_seq(ph_syms: list[str], durs: list[int], f0_hz: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        ph_l, u8_l = [SIL_ID] * 4, [0] * 4
        for sym, nf in zip(ph_syms, durs):
            pid = SYM2ID[sym]
            mc = stop_meta[pid]
            ph_l.extend([pid] * nf)
            fl = [BIT_VOICED if mc["is_voiced"] else 0] * nf
            if mc["is_stop"] or mc["is_affricate"]:
                rf = min(nf - 1, 3 if mc["is_aspirated"] else 2)
                for k in range(nf - rf):
                    fl[k] |= BIT_CLOSURE
                for k in range(nf - rf, nf):
                    fl[k] |= (BIT_ASPIRATION if mc["is_aspirated"] else BIT_RELEASE)
            u8_l.extend(fl)
        ph_l.extend([SIL_ID] * 4); u8_l.extend([0] * 4)
        ph_a = np.asarray(ph_l, dtype=np.uint8)
        u8_a = np.asarray(u8_l, dtype=np.uint8)
        is_v = np.asarray([pid != SIL_ID and bool(stop_meta[int(pid)]["is_voiced"]) for pid in ph_a], dtype=bool)
        fq = np.where(is_v, np.round(f0_hz * 16.0), 0.0).astype(np.int16)
        c, xb, pm, _, p4, _ = _build_frame_conditioning_v23(
            ph_a, u8_a, fq, np.zeros((len(ph_a), 33), np.float32),
            feat32_mat, pose_bank, closure_bank, asp_bank, None, hif0_aug_prob=0.0,
        )
        ct = torch.from_numpy(c[None]).to(device)
        xbt = torch.from_numpy(xb[None]).to(device)
        pmt = torch.from_numpy(pm[None]).to(device)
        xh, _ = model(ct, xbt, pmt, torch.ones((1, len(ph_a)), device=device))
        xh_np = xh[0].float().cpu().numpy()
        az_np = area_proxy(xh[..., :20].float())[0][0].cpu().numpy()
        return xh_np, az_np, p4

    # 1. High-F0 modal stability across 200 vs 440 / 645 / 880 Hz on sustained /a, i, u/
    hif0_res: dict[str, Any] = {}
    ref_200 = {}
    for vsym in ("a", "i", "u"):
        xh200, _, _ = _run_seq([vsym], [24], 200.0)
        ref_200[vsym] = xh200[8:24, 20:]
    for hz in (440.0, 645.0, 880.0):
        asps, ras, drifts = [], [], []
        for vsym in ("a", "i", "u"):
            xh, _, _ = _run_seq([vsym], [24], hz)
            mid = xh[8:24]
            phys = denormalize_m33(mid)
            asps.append(float(np.mean(phys[:, IDX["ASP_G"]])))
            ras.append(float(np.mean(mid[:, IDX["RA"]])))
            drifts.append(float(np.mean(np.abs(mid[:, 20:] - ref_200[vsym]))))
        hif0_res[f"f0_{int(hz)}_asp_g"] = round(float(np.mean(asps)), 4)
        hif0_res[f"f0_{int(hz)}_ra"] = round(float(np.mean(ras)), 4)
        hif0_res[f"f0_{int(hz)}_src_drift"] = round(float(np.mean(drifts)), 4)

    # 2. Aspiration & PR contract probe on apʰa, atʰa, akʰa, atɕʰi
    asp_ra_max = -9.0
    asp_g_min = 9.0
    obstr_pr_max = 0.0
    unv_cl_pr_max = 0.0
    unv_stop_cl_pr_max = 0.0
    asp_pr_min = 9999.0
    tch_asp_g = 0.0
    for seq, durs in ((["a", "p\u02b0", "a"], [8, 7, 8]), (["a", "t\u02b0", "a"], [8, 7, 8]), (["a", "k\u02b0", "a"], [8, 7, 8]), (["a", "t\u0255\u02b0", "i"], [8, 7, 8])):
        xh, _, p4 = _run_seq(seq, durs, 160.0)
        phys = denormalize_m33(xh)
        cl_idx = np.flatnonzero(p4[:, 0] > 0.5)
        if cl_idx.size >= 1:
            cl_pk = float(np.max(phys[cl_idx, IDX["PR"]]))
            unv_cl_pr_max = max(unv_cl_pr_max, cl_pk)
            if seq[1] != "t\u0255\u02b0":
                unv_stop_cl_pr_max = max(unv_stop_cl_pr_max, cl_pk)
        asp_idx = np.flatnonzero(p4[:, 2] > 0.5)
        if asp_idx.size >= 2:
            core = asp_idx[:-1]  # Exclude f_last_asp VOT transition
            asp_ra_max = max(asp_ra_max, float(np.max(xh[core, IDX["RA"]])))
            asp_g_min = min(asp_g_min, float(np.min(phys[core, IDX["ASP_G"]])))
            obstr_pr_max = max(obstr_pr_max, float(np.max(phys[asp_idx, IDX["PR"]])))
            asp_pr_min = min(asp_pr_min, float(np.max(phys[core, IDX["PR"]])))
            if seq[1] == "t\u0255\u02b0":
                tch_asp_g = float(np.mean(phys[core, IDX["ASP_G"]]))

    # 3. Stop/nasal closure area & velic seal probes (aɡa, oɡo, uɡu, apa, ata, aka, onset ŋa)
    def _cl_area_probe(seq: list[str], durs: list[int], z_idx: int) -> tuple[float, float, float]:
        xh, az, p4 = _run_seq(seq, durs, 135.0)
        cl_i = np.flatnonzero(p4[:, 0] > 0.5)
        if cl_i.size == 0:
            cl_i = np.arange(4 + durs[0], 4 + durs[0] + durs[1])
        return float(np.min(az[cl_i, z_idx])), float(np.max(az[cl_i, 5])), float(np.min(az[cl_i, 1]))

    aga_dor, aga_nas, _ = _cl_area_probe(["a", "\u0261", "a"], [8, 6, 8], 3)
    ogo_dor, ogo_nas, ogo_lab = _cl_area_probe(["o", "\u0261", "o"], [8, 6, 8], 3)
    ugu_dor, ugu_nas, ugu_lab = _cl_area_probe(["u", "\u0261", "u"], [8, 6, 8], 3)
    _, ugu_az_full, ugu_p4 = _run_seq(["u", "\u0261", "u"], [8, 6, 8], 135.0)
    ugu_rel_i = np.flatnonzero(ugu_p4[:, 1] > 0.5)
    ugu_rel_dor = float(ugu_az_full[int(ugu_rel_i[0]), 3]) if ugu_rel_i.size >= 1 else 0.0
    apa_lab, apa_nas, _ = _cl_area_probe(["a", "p", "a"], [8, 6, 8], 1)
    ata_cor, ata_nas, _ = _cl_area_probe(["a", "t", "a"], [8, 6, 8], 2)
    aka_dor, aka_nas, _ = _cl_area_probe(["a", "k", "a"], [8, 6, 8], 3)
    _, ng_az, _ = _run_seq(["\u014b", "a"], [6, 10], 145.0)
    onset_ng_dor = float(np.min(ng_az[4:10, 3]))

    # 4. Post-nasal jump probe (ama, ana, aŋa)
    jumps = []
    for nsym in ("m", "n", "\u014b"):
        xh, _, _ = _run_seq(["a", nsym, "a"], [8, 6, 8], 150.0)
        diffs = np.linalg.norm(np.diff(xh[16:21, :20], axis=0), axis=1)
        jumps.append(float(np.max(diffs)))

    return {
        **hif0_res,
        "probe_asp_core_ra_max": round(asp_ra_max, 4),
        "probe_asp_core_aspg_min": round(asp_g_min, 4),
        "probe_tch_asp_g_mean": round(tch_asp_g, 4),
        "probe_unv_cl_pr_max_pa": round(unv_cl_pr_max, 1),
        "probe_unv_stop_cl_pr_max_pa": round(unv_stop_cl_pr_max, 1),
        "probe_unv_asp_pr_min_pa": round(0.0 if asp_pr_min > 9000.0 else asp_pr_min, 1),
        "probe_unv_asp_pr_max_pa": round(obstr_pr_max, 1),
        "probe_post_nasal_jump": round(float(np.mean(jumps)), 4),
        "probe_vcv_g_dor_cm2": round(max(aga_dor, ogo_dor, ugu_dor), 4),
        "probe_ogo_lab_cm2": round(ogo_lab, 4),
        "probe_ugu_lab_cm2": round(ugu_lab, 4),
        "probe_ugu_rel_dor_cm2": round(ugu_rel_dor, 4),
        "probe_p_cl_lab_cm2": round(apa_lab, 4),
        "probe_t_cl_cor_cm2": round(ata_cor, 4),
        "probe_k_cl_dor_cm2": round(aka_dor, 4),
        "probe_onset_ng_dor_cm2": round(onset_ng_dor, 4),
        "probe_stop_nasal_max_cm2": round(max(aga_nas, ogo_nas, ugu_nas, apa_nas, ata_nas, aka_nas), 4),
    }


def _apply_t1_soft_relabels_v23(
    records: list[dict[str, Any]],
    relabels: dict[str, dict[str, Any]],
    stop_meta: dict[int, dict[str, Any]],
    feat32_mat: np.ndarray,
    fortis_ids: set[int],
) -> dict[str, int]:
    """Attach scoped T1_v23 soft relabels (zero U+0348 fortis, zero ZH stop voicing)."""
    applied = shifted_frames = blocked = 0
    g_ids = {SYM2ID[s] for s in ("\u0261", "\u0261\u02b2") if s in SYM2ID}
    ja_g_targets = {SYM2ID[s] for s in ("\u0261", "\u0261\u02b2", "\u014b", "\u0263", "\u0270") if s in SYM2ID}
    td_ids = {SYM2ID["t"], SYM2ID["d"]}
    tap_id = SYM2ID["\u027e"]
    ko_devoice_pairs = {(SYM2ID["\u0261"], SYM2ID["k"]), (SYM2ID["d"], SYM2ID["t"])}
    ja_devoice_pairs = {(SYM2ID["d"], SYM2ID["d\u0325"]), (SYM2ID["b"], SYM2ID["b\u0325"])}
    non_stop_strip = np.uint8(~(BIT_CLOSURE | BIT_RELEASE | BIT_ASPIRATION | BIT_UNCLOSED_STOP | BIT_ALLOW_ORAL_OBS_CL | BIT_PASSIVE_VELAR_DEVOICE) & 0xFF)
    ra_idx = IDX["RA"]

    for r in records:
        if bool(r.get("is_synth", False)):
            continue
        rel = relabels.get(str(r.get("utt_id", "")))
        if rel is None:
            continue
        T = int(r["n_frames"])
        lid = int(r.get("lang_id", 0))
        ph = r["phone_ids"][:T].copy()
        sub = r["subphase_mask"][:T].copy()
        m33 = r["m33_f16"][:T].astype(np.float32)
        pf_custom = None
        any_shift = False

        for s0, s1, op, tp, pf35 in zip(rel["starts"], rel["ends"], rel["orig_pids"], rel["top_pids"], rel["pf35_f16"]):
            s0_i, s1_i = max(0, int(s0)), min(T, int(s1))
            op_i, tp_i = int(op), int(tp)
            if s1_i <= s0_i or op_i == tp_i:
                continue
            if op_i in fortis_ids or tp_i in fortis_ids:
                blocked += 1
                continue
            allow = False
            if lid == LANG_EN and op_i in td_ids and tp_i == tap_id:
                allow = True
                ph[s0_i:s1_i] = np.uint8(tap_id)
                sub[s0_i:s1_i] = (sub[s0_i:s1_i] & non_stop_strip) | np.uint8(BIT_VOICED)
            elif lid == LANG_JA and op_i in g_ids and tp_i in ja_g_targets:
                allow = True
                ph[s0_i:s1_i] = np.uint8(tp_i)
                if pf_custom is None:
                    pf_custom = feat32_mat[np.where(ph < VOCAB_SIZE, ph, SIL_ID)].copy()
                pf_custom[s0_i:s1_i] = np.asarray(pf35[:32], dtype=np.float32)
                if not stop_meta[tp_i]["is_stop"]:
                    sub[s0_i:s1_i] = sub[s0_i:s1_i] & non_stop_strip
            elif lid == LANG_KO and (op_i, tp_i) in ko_devoice_pairs and float(np.mean(m33[s0_i:s1_i, ra_idx])) <= 0.12:
                allow = True
                ph[s0_i:s1_i] = np.uint8(tp_i)
                sub[s0_i:s1_i] = sub[s0_i:s1_i] & np.uint8(~BIT_VOICED & 0xFF)
            elif lid == LANG_JA and (op_i, tp_i) in ja_devoice_pairs:
                allow = True
                ph[s0_i:s1_i] = np.uint8(tp_i)
                sub[s0_i:s1_i] = sub[s0_i:s1_i] & np.uint8(~BIT_VOICED & 0xFF)
            if allow:
                any_shift = True
                shifted_frames += (s1_i - s0_i)
            else:
                blocked += 1

        if any_shift:
            r["phone_ids"] = ph
            r["subphase_mask"] = sub
            if pf_custom is not None:
                r["custom_pf32_f16"] = pf_custom.astype(np.float16)
            applied += 1
    return {"utts_relabeled": applied, "shifted_frames": shifted_frames, "blocked_spans": blocked}


class Core23IPA2TractPrefetcher:
    """4-thread RAM async prefetcher overlapping CPU qTA/pinning/high-F0 aug with RTX 5090 compute."""

    def __init__(
        self,
        tr_broad: list[dict[str, Any]],
        tr_gold: list[dict[str, Any]],
        synth_trill: list[dict[str, Any]],
        collate_ctx: dict[str, Any],
        *,
        batch_size: int = 96,
        workers: int = 4,
        pin_memory: bool = True,
        seed: int = 20261225,
        tr_tch: list[dict[str, Any]] | None = None,
    ) -> None:
        self.tr_broad = tr_broad
        self.tr_gold = tr_gold
        self.synth_trill = synth_trill
        self.tr_tch = tr_tch or []
        self.collate_ctx = collate_ctx
        self.batch_size = int(batch_size)
        self.pin_memory = bool(pin_memory)
        self.q: queue.Queue = queue.Queue(maxsize=16)
        self.stop_ev = threading.Event()
        self.threads = [
            threading.Thread(target=self._run, args=(seed + wid * 4099,), daemon=True)
            for wid in range(max(1, int(workers)))
        ]
        for th in self.threads:
            th.start()

    def _run(self, seed: int) -> None:
        wrng = np.random.default_rng(seed)
        while not self.stop_ev.is_set():
            if self.synth_trill and float(wrng.random()) < 0.06:
                recs = [self.synth_trill[int(i)] for i in wrng.integers(0, len(self.synth_trill), size=self.batch_size)]
            else:
                n_g = max(1, int(round(self.batch_size * 0.0625))) if self.tr_gold else 0
                n_tch = min(3, max(1, self.batch_size // 32)) if self.tr_tch else 0
                n_b = max(1, self.batch_size - n_g - n_tch)
                w_span = min(len(self.tr_broad), max(n_b * 4, 256))
                c0 = int(wrng.integers(0, max(1, len(self.tr_broad) - w_span + 1)))
                recs = [self.tr_broad[int(i)] for i in wrng.integers(c0, min(len(self.tr_broad), c0 + w_span), size=n_b)]
                if n_g > 0:
                    recs.extend(self.tr_gold[int(i)] for i in wrng.integers(0, len(self.tr_gold), size=n_g))
                if n_tch > 0:
                    recs.extend(self.tr_tch[int(i)] for i in wrng.integers(0, len(self.tr_tch), size=n_tch))
            pack = _collate_t2_v23_batch(recs, wrng, self.collate_ctx)
            if self.pin_memory:
                pack = {k: v.pin_memory() for k, v in pack.items()}
            while not self.stop_ev.is_set():
                try:
                    self.q.put(pack, timeout=0.5)
                    break
                except queue.Full:
                    continue

    def next_batch(self) -> dict[str, torch.Tensor]:
        return self.q.get()

    def close(self) -> None:
        self.stop_ev.set()


def export_ipa2tract_v23_onnx(model: IPA2TractM33, out_dir: Path) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    m_cpu = IPA2TractM33(cond_dim=COND_DIM_V23, hidden=256, blocks=6, heads=4, conv_k=15, dropout=0.0)
    m_cpu.load_state_dict(model.state_dict(), strict=True)
    m_cpu.eval()
    wrap = _IPA2TractV4OnnxWrapper(m_cpu).eval()
    c_d = torch.randn(2, 150, COND_DIM_V23, dtype=torch.float32)
    xb_d = torch.randn(2, 150, 33, dtype=torch.float32).clamp(-1.0, 1.0)
    pm_d = torch.zeros(2, 150, 33, dtype=torch.float32)

    fp32_p = out_dir / "ipa2tract_m33_fp32.onnx"
    fp16_p = out_dir / "ipa2tract_m33_fp16s.onnx"
    fp32_tmp = out_dir / f".ipa2tract_m33_fp32.{os.getpid()}.{uuid4().hex[:6]}.tmp.onnx"
    fp16_tmp = out_dir / f".ipa2tract_m33_fp16s.{os.getpid()}.{uuid4().hex[:6]}.tmp.onnx"
    try:
        torch.onnx.export(
            wrap, (c_d, xb_d, pm_d), str(fp32_tmp),
            input_names=["cond_108", "x_base_33", "pin_mask_33"],
            output_names=["m33_norm"],
            dynamic_axes={
                "cond_108": {0: "batch", 1: "frames"},
                "x_base_33": {0: "batch", 1: "frames"},
                "pin_mask_33": {0: "batch", 1: "frames"},
                "m33_norm": {0: "batch", 1: "frames"},
            },
            opset_version=17, do_constant_folding=True, dynamo=False,
        )
        os.replace(fp32_tmp, fp32_p)
        proto = onnx.load(str(fp32_p))
        g = proto.graph
        new_inits, casts = [], []
        for init in list(g.initializer):
            arr = numpy_helper.to_array(init)
            if arr.dtype == np.float32 and arr.size >= 512:
                fp16_name = init.name + "_fp16"
                new_inits.append(numpy_helper.from_array(arr.astype(np.float16), name=fp16_name))
                casts.append(helper.make_node("Cast", [fp16_name], [init.name], to=TensorProto.FLOAT))
            else:
                new_inits.append(init)
        del g.initializer[:]
        g.initializer.extend(new_inits)
        for nd in reversed(casts):
            g.node.insert(0, nd)
        onnx.save(proto, str(fp16_tmp))
        os.replace(fp16_tmp, fp16_p)
    finally:
        for tp in (fp32_tmp, fp16_tmp):
            if tp.exists():
                try:
                    tp.unlink()
                except OSError:
                    pass

    opts = ort.SessionOptions()
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    opts.intra_op_num_threads = 4; opts.inter_op_num_threads = 1
    sess = ort.InferenceSession(str(fp16_p), sess_options=opts, providers=["CPUExecutionProvider"])
    with torch.no_grad():
        pt_o2 = wrap(c_d, xb_d, pm_d).numpy()
        pt_o1 = wrap(c_d[:1], xb_d[:1], pm_d[:1]).numpy()
    ort_o2 = sess.run(None, {"cond_108": c_d.numpy(), "x_base_33": xb_d.numpy(), "pin_mask_33": pm_d.numpy()})[0]
    ort_o1 = sess.run(None, {"cond_108": c_d[:1].numpy(), "x_base_33": xb_d[:1].numpy(), "pin_mask_33": pm_d[:1].numpy()})[0]
    mae_b2 = float(np.mean(np.abs(pt_o2 - ort_o2)))
    mae_b1 = float(np.mean(np.abs(pt_o1 - ort_o1)))
    if not (mae_b1 < 5e-4 and mae_b2 < 5e-4):
        raise RuntimeError(f"ORT parity MAE failed: b1={mae_b1}, b2={mae_b2}")
    feeds1 = {"cond_108": c_d[:1].numpy(), "x_base_33": xb_d[:1].numpy(), "pin_mask_33": pm_d[:1].numpy()}
    for _ in range(3):
        sess.run(None, feeds1)
    t0 = time.perf_counter()
    for _ in range(15):
        sess.run(None, feeds1)
    cpu_3s_ms = (time.perf_counter() - t0) * 1000.0 / 15.0
    return {
        "cond_dim": COND_DIM_V23,
        "fp32_mb": round(fp32_p.stat().st_size / 1024**2, 2),
        "fp16s_mb": round(fp16_p.stat().st_size / 1024**2, 2),
        "ort_mae_b1": round(mae_b1, 6),
        "ort_mae_b2": round(mae_b2, 6),
        "cpu_3s_ms": round(cpu_3s_ms, 2),
    }


def main() -> None:
    assert_clean_isolation_v23()
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--teacher-cache-pt", type=Path, default=DEFAULT_TEACHER_CACHE_V23)
    ap.add_argument("--c23-cache-pt", type=Path, default=DEFAULT_C23_CONTRACT_CACHE)
    ap.add_argument("--relabels-pt", type=Path, default=DEFAULT_RELABELS_V23)
    ap.add_argument("--poses-json", type=Path, default=DEFAULT_PURIFIED_POSES_JSON)
    ap.add_argument("--ref-dyn-json", type=Path, default=DEFAULT_REF_DYN_JSON)
    ap.add_argument("--warmstart", type=Path, default=WARM_CKPT_V22 if WARM_CKPT_V22.is_file() else WARM_CKPT_V4)
    ap.add_argument("--area-ckpt", type=Path, default=AREA_CKPT)
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    ap.add_argument("--metrics-path", type=Path, default=DEFAULT_METRICS_PATH)
    ap.add_argument("--gate-json", type=Path, default=DEFAULT_GATE_JSON)
    ap.add_argument("--steps", type=int, default=12000)
    ap.add_argument("--batch-size", type=int, default=96)
    ap.add_argument("--lr", type=float, default=1.1e-4)
    ap.add_argument("--eval-every", type=int, default=1000)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--hif0-aug-prob", type=float, default=0.25)
    ap.add_argument("--resume", type=Path, default=None)
    ap.add_argument("--anchor-ckpt", type=Path, default=None, help="Anchored Run 2b aerodynamic polish from verified Run 2 ckpt (locks non-aspirated frames while lifting aspirated PR plateau & capping >970 Pa vowel PR).")
    ap.add_argument("--seed", type=int, default=20261225)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--check-data", action="store_true", help="CPU-only dry-run verifying purified poses, warm-start, and loss/probe wiring (zero GPU allocation).")
    args = ap.parse_args()

    feat32_mat = build_vocab_feat32_matrix()
    stop_meta = _classify_vocab_meta_v22(feat32_mat)
    is_obs_lut, is_nas_lut, is_vow_lut, z_a_lut, z_b_lut = _build_zone_and_obs_luts_v23(stop_meta)
    fortis_ids = {i for i, s in enumerate(ALIGN_M33_VOCAB) if "\u0348" in s}
    nn_table = _build_clean_feat32_neighbor_table(feat32_mat, fortis_ids, top_k=4)
    organ_mask_table = _build_vocab_organ_mask20_matrix()
    scarce_pids = frozenset(SYM2ID[s] for s in SCARCE_REF_SYMS if s in SYM2ID)

    if not args.poses_json.is_file():
        raise FileNotFoundError(f"Missing purified Core 2.3 poses JSON: {args.poses_json}. Run purify_m33_pose_bank_v23.py first.")
    pose_bank, closure_bank, asp_bank = _load_pose_bank_json(args.poses_json)
    ref_dynamic_bank = _load_ref_dynamic_bank(args.ref_dyn_json)

    if args.check_data:
        t0 = time.perf_counter()
        m_cpu = IPA2TractM33(cond_dim=COND_DIM_V23, hidden=256, blocks=6, heads=4, conv_k=15, dropout=0.0)
        ck_w = torch.load(str(args.warmstart), map_location="cpu", weights_only=False)
        m_cpu.load_state_dict(_extract_sd(ck_w), strict=True)
        area_cpu = Tract2AreaProxyM33(in_dim=20, hidden=384, blocks=5).eval()
        area_cpu.load_state_dict(_extract_sd(torch.load(str(args.area_ckpt), map_location="cpu", weights_only=False)), strict=True)
        probes = evaluate_hif0_and_aspiration_probes(
            m_cpu, area_cpu, pose_bank, closure_bank, asp_bank, feat32_mat, stop_meta, torch.device("cpu"),
        )
        print(json.dumps({
            "check_data_ok": True,
            "elapsed_sec": round(time.perf_counter() - t0, 2),
            "poses_json": str(args.poses_json),
            "warmstart_loaded": str(args.warmstart),
            "ref_dynamic_symbols": len(ref_dynamic_bank),
            "teacher_cache_v23_ready": args.teacher_cache_pt.is_file(),
            "fallback_teacher_cache_v22_exists": FALLBACK_TEACHER_CACHE_V22.is_file(),
            "baseline_warmstart_probes": probes,
        }, ensure_ascii=False, indent=2))
        return

    teacher_p = args.teacher_cache_pt if args.teacher_cache_pt.is_file() else FALLBACK_TEACHER_CACHE_V22
    c23_p = args.c23_cache_pt if args.c23_cache_pt.is_file() else FALLBACK_C22_CONTRACT_CACHE
    if not teacher_p.is_file() or not c23_p.is_file():
        raise FileNotFoundError(f"Missing teacher or contract cache: teacher={teacher_p}, contract={c23_p}")

    out_dir = SMOKE_OUT_DIR if (args.smoke and Path(args.out_dir) == DEFAULT_OUT_DIR) else Path(args.out_dir)
    metrics_path = (SMOKE_OUT_DIR / "metrics.jsonl") if (args.smoke and Path(args.metrics_path) == DEFAULT_METRICS_PATH) else Path(args.metrics_path)
    gate_json = (SMOKE_OUT_DIR / "t2_v23_gate_report.json") if (args.smoke and Path(args.gate_json) == DEFAULT_GATE_JSON) else Path(args.gate_json)
    out_dir.mkdir(parents=True, exist_ok=True)
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    if (args.resume is None) and metrics_path.is_file():
        metrics_path.unlink()
    _atomic_copy_file(args.poses_json, out_dir / "canonical_m33_poses_narrow.json")
    if args.ref_dyn_json.is_file():
        _atomic_copy_file(args.ref_dyn_json, out_dir / "ref_dynamic_m33_bank.json")

    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.set_float32_matmul_precision("high")
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cudnn.benchmark = True

    tc_raw = torch.load(str(teacher_p), map_location="cpu", weights_only=False)
    rc_raw = torch.load(str(c23_p), map_location="cpu", weights_only=False)
    tc_tr_map = {str(r.get("utt_id", "")): r for r in tc_raw["train"]}
    tr_real: list[dict[str, Any]] = []
    for r in rc_raw["train"]:
        uid = str(r.get("utt_id", ""))
        tc_r = tc_tr_map.get(uid)
        T_rc = int(r["n_frames"])
        if tc_r is not None:
            T = min(T_rc, int(tc_r["n_frames"]))
            # Align 13D source 100% to Student_v23 (exact Tract2Vox V5.1 training manifold!) and blend tract20 80% Student + 20% Teacher
            s_m33 = r["m33_f16"][:T].astype(np.float32)
            t_m33 = tc_r["m33_f16"][:T].astype(np.float32)
            blend_m33 = s_m33.copy()
            blend_m33[:, :20] = 0.80 * s_m33[:, :20] + 0.20 * t_m33[:, :20]
            tr_real.append({
                "utt_id": uid, "source": str(r.get("source", "")), "lang_id": int(r.get("lang_id", 0)), "n_frames": T,
                "phone_ids": r["phone_ids"][:T], "subphase_mask": r["subphase_mask"][:T],
                "f0_q16": r["f0_q16"][:T], "m33_f16": blend_m33.astype(np.float16),
                "c23_m33_f16": r["m33_f16"][:T], "ar6_f16": r["ar6_f16"][:T],
                "is_synth": False, "is_geom_only": False,
            })
        else:
            tr_real.append({
                "utt_id": uid, "source": str(r.get("source", "")), "lang_id": int(r.get("lang_id", 0)), "n_frames": T_rc,
                "phone_ids": r["phone_ids"][:T_rc], "subphase_mask": r["subphase_mask"][:T_rc],
                "f0_q16": r["f0_q16"][:T_rc], "m33_f16": r["m33_f16"][:T_rc],
                "ar6_f16": r["ar6_f16"][:T_rc], "is_synth": False, "is_geom_only": True,
            })
    va_eval: list[dict[str, Any]] = [
        {
            "utt_id": str(r.get("utt_id", "")), "source": str(r.get("source", "")), "lang_id": int(r.get("lang_id", 0)),
            "n_frames": int(r["n_frames"]), "phone_ids": r["phone_ids"][: int(r["n_frames"])],
            "subphase_mask": r["subphase_mask"][: int(r["n_frames"])], "f0_q16": r["f0_q16"][: int(r["n_frames"])],
            "m33_f16": r["m33_f16"][: int(r["n_frames"])], "ar6_f16": r["ar6_f16"][: int(r["n_frames"])],
            "is_synth": False, "is_geom_only": False,
        }
        for r in rc_raw["val"][:: max(1, len(rc_raw["val"]) // (120 if args.smoke else 600))][:(120 if args.smoke else 600)]
    ]
    del tc_raw, rc_raw, tc_tr_map
    gc.collect()

    rel_p = args.relabels_pt if args.relabels_pt.is_file() else FALLBACK_RELABELS_V22
    if rel_p.is_file():
        rel_doc = torch.load(str(rel_p), map_location="cpu", weights_only=False)
        rel_map = rel_doc.get("relabels") or {}
        rel_tr_info = _apply_t1_soft_relabels_v23(tr_real, rel_map, stop_meta, feat32_mat, fortis_ids)
        rel_va_info = _apply_t1_soft_relabels_v23(va_eval, rel_map, stop_meta, feat32_mat, fortis_ids)
        del rel_doc, rel_map
        print(f"[IPA2Tract-Core23] Applied T1 soft relabels from {rel_p.name}: tr={rel_tr_info}, va={rel_va_info}", flush=True)

    # Align 60% of training utterances' voiceless aspirated stop subphases (`cl -> rel -> asp` -> runtime `cl -> asp`)
    asp_stop_ids_arr = np.array(
        [pid for pid in range(2, VOCAB_SIZE) if stop_meta[pid]["is_stop"] and stop_meta[pid]["is_aspirated"] and (not stop_meta[pid]["is_voiced"]) and pid != TCH_ASP_PID],
        dtype=np.uint8,
    )
    rng_sub = np.random.default_rng(args.seed + 7717)
    n_sub_aligned = 0
    for r in tr_real:
        if float(rng_sub.random()) >= 0.60:
            continue
        ph_r = r["phone_ids"]
        sub_r = r["subphase_mask"]
        m_rel_asp = np.isin(ph_r, asp_stop_ids_arr) & ((sub_r & BIT_RELEASE) > 0)
        if np.any(m_rel_asp):
            sub_new = sub_r.copy()
            sub_new[m_rel_asp] = (sub_new[m_rel_asp] & np.uint8(~BIT_RELEASE & 0xFF)) | np.uint8(BIT_ASPIRATION)
            r["subphase_mask"] = sub_new
            n_sub_aligned += 1
    print(f"[IPA2Tract-Core23] Runtime cl->asp subphase alignment applied to {n_sub_aligned} train utts", flush=True)

    synth_trill = _load_narrow_trill_clips(400 if args.smoke else 2400)
    tr_gold = [r for r in tr_real if r.get("source") == "timit"]
    tr_broad = sorted([r for r in tr_real if r.get("source") != "timit"], key=lambda x: int(x["n_frames"]))
    del tr_real

    area_proxy = Tract2AreaProxyM33(in_dim=20, hidden=384, blocks=5).to(device).eval()
    area_proxy.load_state_dict(_extract_sd(torch.load(str(args.area_ckpt), map_location="cpu", weights_only=False)), strict=True)
    area_proxy.requires_grad_(False)

    model = IPA2TractM33(cond_dim=COND_DIM_V23, hidden=256, blocks=6, heads=4, conv_k=15, dropout=0.08).to(device)
    start_step = 0
    ref_anchor_model: IPA2TractM33 | None = None
    if args.anchor_ckpt and Path(args.anchor_ckpt).is_file():
        ck_a = torch.load(str(args.anchor_ckpt), map_location="cpu", weights_only=False)
        sd_a = _extract_sd(ck_a)
        model = IPA2TractM33(cond_dim=COND_DIM_V23, hidden=256, blocks=6, heads=4, conv_k=15, dropout=0.0).to(device)
        model.load_state_dict(sd_a, strict=True)
        # Freeze entire Conformer+BiGRU trunk (99.3% frozen) and unfreeze ONLY delta_head (256->256->33, 74k params)
        # with a hard 32-channel non-PR lock (w=45.0, beta=0.002) so the 224 null-space GELU neurons can sculpt
        # nonlinear conditional PR (pʰ/tʰ/kʰ=995Pa, F210Hz unrounded vowels<=965Pa, tɕʰ/voiced/unasp locked 1:1)
        # while keeping all 32 non-PR channels <0.001 MAE from run2_ema035_best!
        for p in model.parameters():
            p.requires_grad_(False)
        for p in model.delta_head.parameters():
            p.requires_grad_(True)
        ref_anchor_model = IPA2TractM33(cond_dim=COND_DIM_V23, hidden=256, blocks=6, heads=4, conv_k=15, dropout=0.0).to(device).eval()
        ref_anchor_model.load_state_dict(sd_a, strict=True)
        ref_anchor_model.requires_grad_(False)
        opt = torch.optim.AdamW(list(model.delta_head.parameters()), lr=args.lr, weight_decay=0.0)
        print(f"[IPA2Tract-Core23] Nonlinear delta_head PR-sculpting initialized from {args.anchor_ckpt} (trunk frozen, 32ch non-PR locked)", flush=True)
    else:
        opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=2e-4, fused=(device.type == "cuda"))
        if args.resume and Path(args.resume).is_file():
            ck_r = torch.load(str(args.resume), map_location=device, weights_only=False)
            model.load_state_dict(_extract_sd(ck_r), strict=True)
            if "optimizer" in ck_r:
                opt.load_state_dict(ck_r["optimizer"])
            start_step = int(ck_r.get("step", 0))
        else:
            ck_w = torch.load(str(args.warmstart), map_location="cpu", weights_only=False)
            model.load_state_dict(_extract_sd(ck_w), strict=True)

    ch_w = torch.ones(33, device=device, dtype=torch.float32)
    for k in ("TTX", "TTY", "TBX", "TBY", "TCX", "TCY", "LP", "LD", "VO", "VS", "PR", "RA", "DP", "ASP_G", "SKEW", "CA"):
        if k in IDX:
            ch_w[IDX[k]] = 1.50
    ch_w = (ch_w / ch_w.mean()).view(1, 1, 33)
    ch_w_tract, ch_w_src = ch_w[..., :20], ch_w[..., 20:]
    stop_src_cols = torch.tensor([IDX["PR"], IDX["RA"], IDX["ASP_G"], IDX["ASP_TILT"]], device=device, dtype=torch.long)
    active_oral_8_t = torch.tensor(ACTIVE_ORAL_8_INDICES, device=device, dtype=torch.long)
    dorsal_pos_t = torch.tensor(DORSAL_POS_INDICES, device=device, dtype=torch.long)
    pr_col, xb_col, xt_col, ca_col, ra_col, asp_g_col = IDX["PR"], IDX["XB"], IDX["XT"], IDX["CA"], IDX["RA"], IDX["ASP_G"]
    non_pr_cols_t = torch.tensor([i for i in range(33) if i != pr_col], device=device, dtype=torch.long)

    collate_ctx = {
        "feat32_mat": feat32_mat, "pose_bank": pose_bank, "closure_bank": closure_bank, "asp_bank": asp_bank,
        "nn_table": nn_table, "ref_dynamic_bank": ref_dynamic_bank, "organ_mask_table": organ_mask_table,
        "is_obs_lut": is_obs_lut, "is_nas_lut": is_nas_lut, "is_vow_lut": is_vow_lut,
        "z_a_lut": z_a_lut, "z_b_lut": z_b_lut, "scarce_pids": scarce_pids,
        "hif0_aug_prob": args.hif0_aug_prob,
    }

    def _compute_core23_loss(xh: torch.Tensor, b: dict[str, torch.Tensor]) -> tuple[torch.Tensor, dict[str, float]]:
        xh_f = xh.float()
        xt = b["x_tgt"].float()
        xb = b["x_base"].float()
        pm = b["pin_mask"].float()
        ph4 = b["phase4"].float()
        cond_in = b["cond"].float()
        f0_hz = b["f0_hz"].float().unsqueeze(-1)
        vm = b["vm"].float()
        unclosed = b["unclosed"].float()
        weak_ng = b["weak_coda_ng"].float()
        nasal_cl = b["nasal_cl"].float()
        nasal_all = b["nasal_all"].float()
        nasal_bnd_w = b["nasal_bnd_w"].float()
        is_tch = b["is_tch"].float().unsqueeze(-1)
        geom_only = b["geom_only"].float().view(-1, 1, 1)
        has_ar6 = b["has_ar6"].float().view(-1, 1, 1)
        has_c23 = b["has_c23_guide"].float().view(-1, 1, 1)
        src_keep = 1.0 - geom_only

        vm3 = vm.unsqueeze(-1)
        valid_stop_m = (1.0 - unclosed).unsqueeze(-1)
        tract_active = vm3 * valid_stop_m
        src_active = tract_active * src_keep

        with torch.no_grad():
            az_t_proxy, _ = area_proxy(xt[..., :20])
            az_ref = torch.where(has_ar6 > 0.5, b["ar6"].float().clamp_min(0.0), az_t_proxy)

        is_cl, is_rel, is_asp, is_v_ph = ph4[..., 0:1], ph4[..., 1:2], ph4[..., 2:3], ph4[..., 3:4]
        is_stop_f = (((is_cl + is_rel + is_asp) > 0.5).float()) * valid_stop_m
        frame_w = (1.0 + 0.65 * is_stop_f) * valid_stop_m

        has_phon = ((cond_in[..., 0:1] < 0.5) & ((cond_in[..., 1:2] + cond_in[..., 2:3]) > 0.25)).float()
        rel_b = is_rel > 0.5
        first_rel = torch.zeros_like(rel_b)
        first_rel[:, 0] = rel_b[:, 0]
        if rel_b.shape[1] > 1:
            first_rel[:, 1:] = rel_b[:, 1:] & (~rel_b[:, :-1])

        # Detect f_last_asp (final voiceless aspiration frame transitioning into a voiced vowel)
        is_asp_unv = (is_asp[..., 0] > 0.5) & (is_v_ph[..., 0] < 0.5)
        next_voiced = torch.zeros_like(is_asp_unv)
        next_not_asp = torch.ones_like(is_asp_unv)
        if xh_f.shape[1] > 1:
            next_voiced[:, :-1] = is_v_ph[:, 1:, 0] > 0.5
            next_not_asp[:, :-1] = ~is_asp_unv[:, 1:]
        f_last_asp = (is_asp_unv & next_not_asp & next_voiced).float().unsqueeze(-1)
        is_asp_phon = (cond_in[..., 18:19] >= 0.5)
        asp_core_m = (
            has_phon * (1.0 - is_v_ph)
            * (((is_asp > 0.5) | (first_rel & is_asp_phon)).float())
            * (1.0 - f_last_asp) * valid_stop_m * vm3 * src_keep
        )

        # Upgrade B: Include asp_core in unv_cons_m (fixing Core 2.2's `(1 - is_asp)` exemption!)
        core_unv_sub = ((is_cl > 0.5) | first_rel | (asp_core_m > 0.5)).float()
        unv_cons_m = (
            has_phon * (1.0 - is_v_ph)
            * torch.maximum((xt[..., ra_col : ra_col + 1] < 0.12).float(), core_unv_sub)
            * (1.0 - f_last_asp) * valid_stop_m * vm3 * src_keep
        )
        teacher_ra_leak = has_phon * (1.0 - is_v_ph) * core_unv_sub * (xt[..., ra_col : ra_col + 1] > 0.0).float() * valid_stop_m * vm3 * src_keep

        # Position losses (tract + source)
        tract_diff = F.smooth_l1_loss(xh_f[..., :20], xt[..., :20], beta=0.05, reduction="none") * ch_w_tract * frame_w * tract_active
        weak_ng_4 = (1.0 - weak_ng).unsqueeze(-1)
        tract_mask = torch.ones_like(tract_diff)
        tract_mask.index_copy_(-1, dorsal_pos_t, weak_ng_4.expand(-1, -1, len(DORSAL_POS_INDICES)))
        l_pos_tract = (tract_diff * tract_mask).sum() / (tract_active.sum() * 20.0).clamp_min(1.0)

        src_diff = F.smooth_l1_loss(xh_f[..., 20:], xt[..., 20:], beta=0.05, reduction="none") * ch_w_src * frame_w * src_active
        src_mask = torch.ones_like(src_diff)
        src_mask[..., ra_col - 20] = 1.0 - teacher_ra_leak[..., 0]
        l_pos_src = (src_diff * src_mask).sum() / (src_active.sum() * 13.0).clamp_min(1.0)
        l_pos = (20.0 * l_pos_tract + 13.0 * l_pos_src) / 33.0

        cons_m = has_phon * (cond_in[..., 1:2] < 0.5).float() * valid_stop_m * vm3 * has_c23 * (1.0 - weak_ng).unsqueeze(-1)
        l_c23_guide = (
            F.smooth_l1_loss(xh_f.index_select(-1, active_oral_8_t), b["c23_m33"].float().index_select(-1, active_oral_8_t), beta=0.05, reduction="none")
            * cons_m
        ).sum() / (cons_m.sum().clamp_min(1.0) * len(ACTIVE_ORAL_8_INDICES))

        # Upgrade C: 2.5x nasal->oral smoothness + direct >0.24 jump damper;
        # Relax src13 velocity/acc ONLY on voiceless aspirated closure->aspiration onset (never on tract20 or voiced stops aɡa!)
        if xh_f.shape[1] >= 2:
            v1_base = (vm[:, 1:] * vm[:, :-1]).unsqueeze(-1) * (valid_stop_m[:, 1:] * valid_stop_m[:, :-1])
            asp_burst_step = ((is_cl[:, :-1] > 0.5) & (is_asp[:, 1:] > 0.5) & (is_v_ph[:, 1:] < 0.5)).float()
            src_relax1 = 1.0 - 0.80 * asp_burst_step
            nw1 = torch.maximum(nasal_bnd_w[:, 1:], nasal_bnd_w[:, :-1]).unsqueeze(-1)
            l_vel_t = (F.smooth_l1_loss(xh_f[:, 1:, :20] - xh_f[:, :-1, :20], xt[:, 1:, :20] - xt[:, :-1, :20], beta=0.03, reduction="none") * v1_base * nw1).sum() / ((v1_base * nw1).sum().clamp_min(1.0) * 20.0)
            l_vel_s = (F.smooth_l1_loss(xh_f[:, 1:, 20:] - xh_f[:, :-1, 20:], xt[:, 1:, 20:] - xt[:, :-1, 20:], beta=0.03, reduction="none") * v1_base * src_keep * src_relax1).sum() / ((v1_base * src_keep * src_relax1).sum().clamp_min(1.0) * 13.0)
            l_vel = (20.0 * l_vel_t + 13.0 * l_vel_s) / 33.0
            nas_trans_m = (nw1.squeeze(-1) > 1.5).float() * v1_base.squeeze(-1)
            step_norm = torch.sqrt(((xh_f[:, 1:, :20] - xh_f[:, :-1, :20]) ** 2).sum(dim=-1) + 1e-8)
            l_nasal_jump = (F.relu(step_norm - 0.24).square() * nas_trans_m).sum() / nas_trans_m.sum().clamp_min(1.0)
        else:
            l_vel = l_pos.new_zeros(())
            l_nasal_jump = l_pos.new_zeros(())

        if xh_f.shape[1] >= 3:
            v2_base = (vm[:, 2:] * vm[:, 1:-1] * vm[:, :-2]).unsqueeze(-1) * (valid_stop_m[:, 2:] * valid_stop_m[:, 1:-1] * valid_stop_m[:, :-2])
            asp_burst_acc = (
                ((is_cl[:, :-2] > 0.5) & (is_asp[:, 1:-1] > 0.5) & (is_v_ph[:, 1:-1] < 0.5))
                | ((is_cl[:, 1:-1] > 0.5) & (is_asp[:, 2:] > 0.5) & (is_v_ph[:, 2:] < 0.5))
            ).float()
            src_relax2 = 1.0 - 0.80 * asp_burst_acc
            nw2 = torch.maximum(nasal_bnd_w[:, 2:], torch.maximum(nasal_bnd_w[:, 1:-1], nasal_bnd_w[:, :-2])).unsqueeze(-1)
            ah = xh_f[:, 2:] - 2.0 * xh_f[:, 1:-1] + xh_f[:, :-2]
            at = xt[:, 2:] - 2.0 * xt[:, 1:-1] + xt[:, :-2]
            l_acc_t = (F.smooth_l1_loss(ah[..., :20], at[..., :20], beta=0.03, reduction="none") * v2_base * nw2).sum() / ((v2_base * nw2).sum().clamp_min(1.0) * 20.0)
            l_acc_s = (F.smooth_l1_loss(ah[..., 20:], at[..., 20:], beta=0.03, reduction="none") * v2_base * src_keep * src_relax2).sum() / ((v2_base * src_keep * src_relax2).sum().clamp_min(1.0) * 13.0)
            l_acc = (20.0 * l_acc_t + 13.0 * l_acc_s) / 33.0
        else:
            l_acc = l_pos.new_zeros(())

        pm_t = pm[..., :20] * vm3
        pm_s = pm[..., 20:] * vm3 * src_keep
        l_pin = (
            20.0 * (F.smooth_l1_loss(xh_f[..., :20], xb[..., :20], beta=0.025, reduction="none") * pm_t).sum() / pm_t.sum().clamp_min(1.0)
            + 13.0 * (F.smooth_l1_loss(xh_f[..., 20:], xb[..., 20:], beta=0.025, reduction="none") * pm_s).sum() / pm_s.sum().clamp_min(1.0)
        ) / 33.0

        # Physical area losses
        az_h, _ = area_proxy(xh_f[..., :20])
        az_t = torch.where((has_ar6 > 0.5) & (cond_in[..., 1:2] < 0.5), az_ref, az_t_proxy).detach()
        a_or = torch.minimum(
            az_h.gather(-1, b["za"].unsqueeze(-1)).squeeze(-1),
            az_h.gather(-1, b["zb"].unsqueeze(-1)).squeeze(-1),
        ).clamp_min(0.0)
        a_nas = az_h[..., 5].clamp_min(0.0)
        sig_or = torch.sigmoid((a_or - 0.14) / 0.03)
        phi_shunt_pred = a_nas / (a_nas + 0.25 * a_or + 0.08 * sig_or + 0.005)
        shunt_m = b["oral_obs"].float() * (1.0 - unclosed) * vm
        l_shunt = (phi_shunt_pred.square() * shunt_m).sum() / shunt_m.sum().clamp_min(1.0)
        cl_oral_m = is_cl.squeeze(-1) * shunt_m * (b["za"] != 4).float()

        az_t_a = az_t.gather(-1, b["za"].clamp(0, 5).unsqueeze(-1)).squeeze(-1)
        az_t_b = az_t.gather(-1, b["zb"].clamp(0, 5).unsqueeze(-1)).squeeze(-1)
        z_cl = torch.where(az_t_a <= az_t_b, b["za"].clamp(0, 5), b["zb"].clamp(0, 5))
        az_t_eff = torch.where(F.one_hot(z_cl, num_classes=6).float() * cl_oral_m.unsqueeze(-1) > 0.5, az_t.clamp_max(0.020), az_t)
        w_tight = 1.0 + 2.5 * torch.exp(-az_t_eff / 0.20) + 5.0 * is_cl * (az_t_eff < 0.25).float()
        area_vm = vm3 * valid_stop_m * (1.0 - weak_ng).unsqueeze(-1)
        l_area = (F.smooth_l1_loss(az_h, az_t_eff, beta=0.035, reduction="none") * w_tight * area_vm).sum() / (area_vm.sum().clamp_min(1.0) * 6.0)

        cl_h_elem = F.smooth_l1_loss(F.relu(a_or - 0.020), torch.zeros_like(a_or), beta=0.015, reduction="none")
        l_cl_hinge = (cl_h_elem * cl_oral_m).sum() / cl_oral_m.sum().clamp_min(1.0)
        l_vcl_hinge = (cl_h_elem * cl_oral_m * is_v_ph.squeeze(-1)).sum() / (cl_oral_m * is_v_ph.squeeze(-1)).sum().clamp_min(1.0)

        nasal_cl_m = nasal_cl * vm * (1.0 - unclosed)
        l_nasal_cl = (F.smooth_l1_loss(F.relu(a_or - 0.030), torch.zeros_like(a_or), beta=0.015, reduction="none") * nasal_cl_m).sum() / nasal_cl_m.sum().clamp_min(1.0)
        nas_vo_m = nasal_all * (az_t[..., 5] >= 0.04).float() * vm
        nas_vo_target = torch.minimum(torch.full_like(az_t[..., 5], 0.08), torch.maximum(torch.full_like(az_t[..., 5], 0.05), az_t[..., 5]))
        l_nasal_vo = (F.relu(nas_vo_target - a_nas).square() * nas_vo_m).sum() / nas_vo_m.sum().clamp_min(1.0)

        is_round = (cond_in[..., 19] >= 0.5).float()
        is_non_lab_cl = cl_oral_m * (b["za"] != 1).float() * (b["zb"] != 1).float() * (1.0 - is_round) * (az_t[..., 1] >= 0.45).float()
        l_lip_open = (F.relu(0.60 - az_h[..., 1]).square() * is_non_lab_cl).sum() / is_non_lab_cl.sum().clamp_min(1.0)
        is_non_cor_cl = cl_oral_m * (b["za"] != 2).float() * (b["zb"] != 2).float() * (az_t[..., 2] >= 0.70).float()
        l_cor_open = (F.relu(0.90 - az_h[..., 2]).square() * is_non_cor_cl).sum() / is_non_cor_cl.sum().clamp_min(1.0)
        is_non_dor_cl = cl_oral_m * (b["za"] != 3).float() * (b["zb"] != 3).float() * (az_t[..., 3] >= 0.55).float()
        l_dor_open = (F.relu(0.75 - az_h[..., 3]).square() * is_non_dor_cl).sum() / is_non_dor_cl.sum().clamp_min(1.0)

        is_clean_v = (cond_in[..., 0] < 0.5).float() * (cond_in[..., 1] >= 0.5).float() * (cond_in[..., 13] < 0.25).float() * (az_t[..., 5] <= 0.025).float() * (1.0 - unclosed) * vm
        l_vowel_vo = (F.relu(a_nas - 0.015).square() * is_clean_v).sum() / is_clean_v.sum().clamp_min(1.0)

        # Upgrade B: Stop source + raised ASP_G floor (-0.72 norm = 0.14 phys) + tɕʰ native floor + PR <= 885 Pa ceiling
        xt_stop_src = xt.index_select(-1, stop_src_cols)
        asp_floored = torch.maximum(xt[..., asp_g_col : asp_g_col + 1], torch.full_like(xt[..., asp_g_col : asp_g_col + 1], ASP_FLOOR_NORM_V23))
        xt_asp_col = torch.where(asp_core_m > 0.5, asp_floored, xt[..., asp_g_col : asp_g_col + 1])
        xt_stop_src = torch.cat([xt_stop_src[..., :2], xt_asp_col, xt_stop_src[..., 3:]], dim=-1)
        st_src_w = torch.ones((xt.shape[0], xt.shape[1], 4), device=device, dtype=torch.float32) * (is_stop_f * vm3 * src_keep)
        st_src_w[..., 1] = st_src_w[..., 1] * (1.0 - teacher_ra_leak[..., 0])
        l_stop_src = (F.smooth_l1_loss(xh_f.index_select(-1, stop_src_cols), xt_stop_src, beta=0.04, reduction="none") * st_src_w).sum() / st_src_w.sum().clamp_min(1.0)

        l_asp_floor = (F.relu(ASP_FLOOR_NORM_V23 - xh_f[..., asp_g_col : asp_g_col + 1]).square() * asp_core_m).sum() / asp_core_m.sum().clamp_min(1.0)

        tch_asp_m = asp_core_m * is_tch
        l_tch_asp = (
            (
                F.relu(TCH_ASP_G_FLOOR_NORM - xh_f[..., asp_g_col : asp_g_col + 1]).square()
                + 0.5 * F.relu(TCH_XB_FLOOR_NORM - xh_f[..., xb_col : xb_col + 1]).square()
                + 0.5 * F.relu(TCH_XT_FLOOR_NORM - xh_f[..., xt_col : xt_col + 1]).square()
                + 0.5 * F.relu(TCH_CA_FLOOR_NORM - xh_f[..., ca_col : ca_col + 1]).square()
                + 0.4 * F.relu(TCH_PR_MIN_NORM - xh_f[..., pr_col : pr_col + 1]).square()
                + 0.8 * F.relu(xh_f[..., pr_col : pr_col + 1] - TCH_PR_MAX_NORM).square()
            ) * tch_asp_m
        ).sum() / tch_asp_m.sum().clamp_min(1.0)

        # Run 2c (#61/#62) aerodynamic pressure plateau:
        # 1) Voiceless closure: PR <= 790 Pa + ASP_G <= 0.035 (dead-silent closure, zero hiss before #pʰa)
        # 2) Voiceless UNASPIRATED stop release: PR <= 865 Pa (keeps apa quiet -> >=+8 dB apʰa lift)
        # 3) Voiceless ASPIRATED stop (excl. tɕʰ): full is_asp PR >= 1000 Pa plateau (2.5x weight on first_asp!), cap <= 1048 Pa
        unpin_pr = (pm[..., pr_col : pr_col + 1] < 0.1).float()
        unv_cl_pr_m = has_phon * (1.0 - is_v_ph) * (is_cl > 0.5).float() * unpin_pr * vm3 * src_keep
        l_unv_cl_pr = (
            (
                F.relu(xh_f[..., pr_col : pr_col + 1] - UNV_CL_PR_MAX_NORM).square()
                + 0.65 * F.relu(xh_f[..., asp_g_col : asp_g_col + 1] - UNV_CL_ASPG_MAX_NORM).square()
            ) * unv_cl_pr_m
        ).sum() / unv_cl_pr_m.sum().clamp_min(1.0)

        first_asp_b = torch.zeros_like(is_asp > 0.5)
        if xh_f.shape[1] > 1:
            first_asp_b[:, 1:] = (is_asp[:, 1:] > 0.5) & (is_cl[:, :-1] > 0.5)
        asp_all_unv = has_phon * (1.0 - is_v_ph) * (is_asp > 0.5).float() * (1.0 - is_tch) * unpin_pr * valid_stop_m * vm3 * src_keep
        asp_pr_w = asp_all_unv * (1.0 + 1.5 * first_asp_b.float())
        l_asp_pr_floor = (F.relu(UNV_ASP_PR_MIN_NORM - xh_f[..., pr_col : pr_col + 1]).square() * asp_pr_w).sum() / asp_pr_w.sum().clamp_min(1.0)

        unv_unasp_rel = has_phon * (1.0 - is_v_ph) * (~is_asp_phon).float() * (is_rel > 0.5).float() * unpin_pr * vm3 * src_keep
        unv_asp_rel = has_phon * (1.0 - is_v_ph) * is_asp_phon.float() * (((is_rel + is_asp) > 0.5).float()) * unpin_pr * vm3 * src_keep
        l_pr_cap = (
            (F.relu(xh_f[..., pr_col : pr_col + 1] - UNV_OBSTR_PR_CAP_NORM).square() * unv_asp_rel).sum() / unv_asp_rel.sum().clamp_min(1.0)
            + 1.15 * (F.relu(xh_f[..., pr_col : pr_col + 1] - UNV_UNASP_REL_PR_MAX_NORM).square() * unv_unasp_rel).sum() / unv_unasp_rel.sum().clamp_min(1.0)
        )

        # Voiceless RA suppression: is_cl <= -0.15, first_rel <= -0.05, asp_core <= -0.04, other <= -0.02
        ra_thresh = torch.where(
            is_cl > 0.5, UNV_CL_RA_MAX,
            torch.where(first_rel, UNV_FIRST_REL_RA_MAX, torch.where(asp_core_m > 0.5, UNV_ASP_CORE_RA_MAX, -0.02)),
        )
        l_unv_leak = (F.relu(xh_f[..., ra_col : ra_col + 1] - ra_thresh).square() * unv_cons_m).sum() / unv_cons_m.sum().clamp_min(1.0)

        # Upgrade A: High-F0 (>330 Hz) modal stability loss on unpinned modal vowels
        hif0_modal_m = (
            (f0_hz > 330.0).float() * is_clean_v.unsqueeze(-1)
            * (pm[..., asp_g_col : asp_g_col + 1] < 0.1).float()
            * (pm[..., ra_col : ra_col + 1] < 0.1).float()
            * (xt[..., asp_g_col : asp_g_col + 1] <= -0.70).float()
            * (xt[..., ra_col : ra_col + 1] >= 0.45).float()
            * src_keep
        )
        l_hif0_modal = (
            (
                F.relu(xh_f[..., asp_g_col : asp_g_col + 1] - HIF0_MODAL_ASP_MAX_NORM).square()
                + F.relu(HIF0_MODAL_RA_MIN_NORM - xh_f[..., ra_col : ra_col + 1]).square()
            ) * hif0_modal_m
        ).sum() / hif0_modal_m.sum().clamp_min(1.0)

        if ref_anchor_model is not None:
            with torch.no_grad():
                xh_ref, _ = ref_anchor_model(b["cond"], b["x_base"], b["pin_mask"], b["vm"])
                xh_ref = xh_ref.float()
            # Nonlinear delta_head PR-sculpting with hard 32-channel non-PR lock (zero-contradiction partition):
            # 0) All 32 non-PR channels locked tightly to Run 2 reference (w=45.0, beta=0.002 -> <0.001 MAE drift!)
            # 1) Non-tɕʰ voiceless aspirated stops (BOTH is_asp & is_rel): flat PR = 995 Pa plateau (4x weight on first_burst)
            # 2) High-F0 unrounded vowels (f0>=165..190 Hz smooth ramp, excl. tɕʰ post-vowel): cap PR <= 965 Pa (F #pʰa >= 0.85)
            # 3) tɕʰ + 4 post-tɕʰ frames (preserves tɕʰ asp 845 Pa AND following /i/ 1084 Pa -> M atɕʰi >= 0.40)
            # 4) Voiced stops + rounded vowels + unasp stops + voiceless closures: locked 1:1 to Run 2 reference PR
            non_pr_w = vm3 * (1.0 + 1.5 * is_stop_f * is_v_ph)
            l_non_pr_lock = (
                F.smooth_l1_loss(
                    xh_f.index_select(-1, non_pr_cols_t),
                    xh_ref.index_select(-1, non_pr_cols_t),
                    beta=0.002,
                    reduction="none",
                ) * non_pr_w
            ).sum() / (non_pr_w.sum().clamp_min(1.0) * 32.0)

            asp_pr_tgt = _phys_to_norm_dim("PR", 995.0)
            vow_pr_cap = _phys_to_norm_dim("PR", 965.0)

            asp_rel_all_unv = (
                has_phon * (1.0 - is_v_ph) * is_asp_phon.float()
                * (((is_asp + is_rel) > 0.5).float()) * (1.0 - is_tch) * unpin_pr * valid_stop_m * vm3
            )
            first_burst_b = torch.zeros_like(is_asp > 0.5)
            if xh_f.shape[1] > 1:
                first_burst_b[:, 1:] = (((is_asp[:, 1:] + is_rel[:, 1:]) > 0.5) & (is_cl[:, :-1] > 0.5))
            asp_burst_w = asp_rel_all_unv * (1.0 + 3.0 * first_burst_b.float())

            # Dilate is_tch forward by 4 frames to protect the vowel right after tɕʰ (e.g. /i/ in atɕʰi),
            # AND apply a dedicated undiluted lock on tɕʰ aspiration frames so first_asp stays ~845-865 Pa!
            tch_near = is_tch.clone()
            for shift_k in (1, 2, 3, 4):
                if xh_f.shape[1] > shift_k:
                    tch_near[:, shift_k:] = torch.maximum(tch_near[:, shift_k:], is_tch[:, :-shift_k])
            tch_near = tch_near * (1.0 - asp_rel_all_unv) * vm3
            tch_asp_only = is_tch * (((is_asp + is_rel) > 0.5).float()) * vm3

            pr_ref = xh_ref[..., pr_col : pr_col + 1]
            pr_hat = xh_f[..., pr_col : pr_col + 1]
            f0_hi_w = torch.clamp((f0_hz - 165.0) / 25.0, 0.0, 1.0)
            f0_lo_w = torch.clamp((160.0 - f0_hz) / 20.0, 0.0, 1.0)
            vow_unround_base = is_clean_v.unsqueeze(-1) * (cond_in[..., 19:20] < 0.5).float() * (1.0 - tch_near) * unpin_pr * vm3
            vow_hi_unround = vow_unround_base * (f0_hi_w > 0.01).float()
            vow_lo_unround = vow_unround_base * (f0_lo_w > 0.01).float()

            pr_tgt = pr_ref.clone()
            pr_tgt = torch.where(asp_rel_all_unv > 0.5, torch.full_like(pr_tgt, asp_pr_tgt), pr_tgt)
            pr_tgt = torch.where(vow_hi_unround > 0.5, pr_tgt - f0_hi_w * F.relu(pr_tgt - vow_pr_cap), pr_tgt)

            non_asp_m = vm3 * (1.0 - asp_rel_all_unv)
            l_pr_lock = (F.smooth_l1_loss(pr_hat, pr_tgt, beta=0.01, reduction="none") * non_asp_m).sum() / non_asp_m.sum().clamp_min(1.0)
            l_asp_exact = (F.smooth_l1_loss(pr_hat, pr_tgt, beta=0.01, reduction="none") * asp_burst_w).sum() / asp_burst_w.sum().clamp_min(1.0)
            l_tch_pr_lock = (F.smooth_l1_loss(pr_hat, pr_ref, beta=0.01, reduction="none") * tch_near).sum() / tch_near.sum().clamp_min(1.0)
            l_tch_asp_lock = (F.smooth_l1_loss(pr_hat, pr_ref, beta=0.005, reduction="none") * tch_asp_only).sum() / tch_asp_only.sum().clamp_min(1.0)
            vd_stop_m = (is_stop_f * is_v_ph * vm3) + (is_clean_v.unsqueeze(-1) * (cond_in[..., 19:20] >= 0.5).float() * vm3)
            l_vd_pr_lock = (F.smooth_l1_loss(pr_hat, pr_ref, beta=0.01, reduction="none") * vd_stop_m).sum() / vd_stop_m.sum().clamp_min(1.0)
            unasp_cl_m = (
                has_phon * (1.0 - is_v_ph)
                * (((~is_asp_phon).float() * is_stop_f) + (is_cl > 0.5).float()).clamp_max(1.0)
                * (1.0 - asp_rel_all_unv) * vm3
            )
            l_unasp_pr_lock = (F.smooth_l1_loss(pr_hat, pr_ref, beta=0.01, reduction="none") * unasp_cl_m).sum() / unasp_cl_m.sum().clamp_min(1.0)
            l_vow_exact = (
                F.smooth_l1_loss(F.relu(pr_hat - vow_pr_cap), torch.zeros_like(pr_hat), beta=0.005, reduction="none")
                * vow_hi_unround * f0_hi_w
            ).sum() / (vow_hi_unround * f0_hi_w).sum().clamp_min(1.0)
            l_vow_lo_lock = (
                F.smooth_l1_loss(pr_hat, pr_ref, beta=0.005, reduction="none") * vow_lo_unround * f0_lo_w
            ).sum() / (vow_lo_unround * f0_lo_w).sum().clamp_min(1.0)

            tot = (
                120.0 * l_non_pr_lock
                + 2.5 * l_pr_lock
                + 10.0 * l_asp_exact
                + 12.0 * l_tch_pr_lock
                + 35.0 * l_tch_asp_lock
                + 5.0 * l_vd_pr_lock
                + 5.0 * l_unasp_pr_lock
                + 9.0 * l_vow_exact
                + 14.0 * l_vow_lo_lock
            )
            return tot, {
                "loss": float(tot.detach()), "pos": float(l_non_pr_lock.detach()), "area": float(l_pr_lock.detach()),
                "nasal_cl": float(l_tch_pr_lock.detach()), "asp_floor": float(l_asp_exact.detach()),
                "tch_asp": float(l_vd_pr_lock.detach()), "pr_cap": float(l_vow_exact.detach()),
                "unv_leak": float(l_unv_leak.detach()), "hif0_modal": float(l_hif0_modal.detach()),
                "hif0_hits": float(hif0_modal_m.sum().detach()),
            }

        tot = (
            l_pos + 0.25 * l_c23_guide + 0.55 * l_vel + 0.32 * l_acc + 0.40 * l_pin + 0.55 * l_nasal_jump
            + 0.30 * l_area + 0.60 * l_cl_hinge + 0.80 * l_vcl_hinge
            + 0.42 * l_nasal_cl + 0.35 * l_nasal_vo + 0.65 * l_lip_open + 0.40 * l_cor_open + 0.40 * l_dor_open + 0.25 * l_vowel_vo
            + 0.45 * l_stop_src + 0.85 * l_asp_floor + 0.65 * l_tch_asp + 1.25 * l_unv_cl_pr + 1.50 * l_asp_pr_floor + 1.40 * l_pr_cap
            + 0.30 * l_shunt + 1.45 * l_unv_leak + 0.60 * l_hif0_modal
        )
        return tot, {
            "loss": float(tot.detach()), "pos": float(l_pos.detach()), "area": float(l_area.detach()),
            "nasal_cl": float(l_nasal_cl.detach()), "asp_floor": float(l_asp_floor.detach()),
            "tch_asp": float(l_tch_asp.detach()), "pr_cap": float(l_pr_cap.detach()),
            "unv_leak": float(l_unv_leak.detach()), "hif0_modal": float(l_hif0_modal.detach()),
            "hif0_hits": float(hif0_modal_m.sum().detach()),
        }

    @torch.no_grad()
    def _eval() -> dict[str, Any]:
        model.eval()
        maes33, areas = [], []
        for i0 in range(0, len(va_eval), 48):
            pack = _collate_t2_v23_batch(va_eval[i0 : i0 + 48], None, {**collate_ctx, "hif0_aug_prob": 0.0})
            b = {k: v.to(device, non_blocking=True) for k, v in pack.items()}
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                xh, _ = model(b["cond"], b["x_base"], b["pin_mask"], b["vm"])
            vm3 = b["vm"].unsqueeze(-1)
            maes33.append(float(((xh.float() - b["x_tgt"]).abs() * vm3).sum() / (vm3.sum().clamp_min(1.0) * 33.0)))
            az_h, _ = area_proxy(xh.float()[..., :20])
            az_t, _ = area_proxy(b["x_tgt"][..., :20])
            areas.append(float(((az_h - az_t).abs() * vm3).sum() / (vm3.sum().clamp_min(1.0) * 6.0)))
        probes = evaluate_hif0_and_aspiration_probes(model, area_proxy, pose_bank, closure_bank, asp_bank, feat32_mat, stop_meta, device)
        return {
            "val_mae33": round(float(np.mean(maes33)) if maes33 else 1.0, 5),
            "val_area_cm2": round(float(np.mean(areas)) if areas else 0.0, 4),
            **probes,
        }

    run_steps = 30 if args.smoke else int(args.steps)
    total_steps = start_step + run_steps
    bs_eff = 16 if args.smoke else int(args.batch_size)
    t_start = time.perf_counter()
    best_score = 1e9
    best_name = ""
    last_ev: dict[str, Any] = {}
    win_m: dict[str, list[float]] = defaultdict(list)

    tr_tch = (
        [r for r in tr_broad if np.any(r["phone_ids"][: int(r["n_frames"])] == TCH_ASP_PID)]
        if ref_anchor_model is not None else []
    )
    if tr_tch:
        print(f"[IPA2Tract-Core23] Dedicated tɕʰ anchor pool: {len(tr_tch)} real utterances (3/batch)", flush=True)

    prefetcher = Core23IPA2TractPrefetcher(
        tr_broad, tr_gold, synth_trill, collate_ctx,
        batch_size=bs_eff, workers=(1 if args.smoke else args.workers),
        pin_memory=(device.type == "cuda"), seed=args.seed + 1009,
        tr_tch=tr_tch,
    )
    try:
        for rel_step in range(1, run_steps + 1):
            step = start_step + rel_step
            model.train()
            warm = min(1.0, rel_step / 400.0)
            lr_now = 6.0e-6 + (args.lr - 6.0e-6) * 0.5 * (1.0 + math.cos(math.pi * rel_step / run_steps)) * warm
            for pg in opt.param_groups:
                pg["lr"] = lr_now

            pack = prefetcher.next_batch()
            b = {k: v.to(device, non_blocking=True) for k, v in pack.items()}
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                xh, _ = model(b["cond"], b["x_base"], b["pin_mask"], b["vm"])
            loss, stats = _compute_core23_loss(xh, b)
            if not torch.isfinite(loss):
                continue
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
            for k, v in stats.items():
                win_m[k].append(v)

            if rel_step % (10 if args.smoke else 50) == 0 or rel_step == run_steps:
                elapsed = max(1e-3, time.perf_counter() - t_start)
                it_per_sec = rel_step / elapsed
                sps = (rel_step * bs_eff) / elapsed
                eta_min = ((run_steps - rel_step) / max(it_per_sec, 1e-6)) / 60.0
                peak_vram_gb = round(torch.cuda.max_memory_allocated(device) / (1024**3), 2) if device.type == "cuda" else 0.0
                row = {
                    "step": step, "lr": round(lr_now, 8), "it_per_sec": round(it_per_sec, 2), "peak_vram_gb": peak_vram_gb,
                    **{k: round(float(np.mean(v)), 5) for k, v in win_m.items()}, "time": time.time(),
                }
                if (not args.smoke) and (rel_step % args.eval_every == 0 or rel_step == run_steps):
                    ev = _eval()
                    row.update(ev)
                    last_ev = ev
                    score = (
                        ev["val_mae33"]
                        + 0.25 * max(0.0, ev["f0_645_src_drift"] - 0.06)
                        + 0.20 * max(0.0, ev["probe_post_nasal_jump"] - 0.30)
                        + 0.50 * max(0.0, ev["probe_asp_core_ra_max"] - (-0.03))
                        + 0.30 * max(0.0, (ev["probe_unv_asp_pr_max_pa"] - 1060.0) / 100.0)
                        + 0.30 * max(0.0, (940.0 - ev["probe_unv_asp_pr_min_pa"]) / 100.0)
                        + 0.40 * max(0.0, ev["probe_vcv_g_dor_cm2"] - 0.04)
                        + 0.40 * max(0.0, ev["probe_onset_ng_dor_cm2"] - 0.04)
                    )
                    _atomic_torch_save(out_dir / "latest.pt", {"step": step, "model": model.state_dict(), "optimizer": opt.state_dict(), "metrics": ev})
                    _atomic_torch_save(out_dir / f"step_{step}.pt", {"step": step, "model": model.state_dict(), "metrics": ev})
                    if score < best_score:
                        best_score = score
                        best_name = f"ipa2tract_core23_s{step}_mae{ev['val_mae33']:.4f}.pt"
                        _atomic_torch_save(out_dir / "best.pt", {"step": step, "model": model.state_dict(), "metrics": ev})
                    print(
                        f"[IPA2Tract-Core23] step {step}/{total_steps} ({it_per_sec:.1f}it/s {peak_vram_gb:.1f}GB) | mae33={ev['val_mae33']:.4f} | "
                        f"hiF0_asp={ev['f0_440_asp_g']:.3f}/{ev['f0_645_asp_g']:.3f}/{ev['f0_880_asp_g']:.3f} | "
                        f"aspRA={ev['probe_asp_core_ra_max']:+.3f} PR(cl/aspMin/aspMax)={ev['probe_unv_cl_pr_max_pa']:.0f}/{ev['probe_unv_asp_pr_min_pa']:.0f}/{ev['probe_unv_asp_pr_max_pa']:.0f}Pa | "
                        f"cl(g/p/t/k/ng)={ev['probe_vcv_g_dor_cm2']:.3f}/{ev['probe_p_cl_lab_cm2']:.3f}/{ev['probe_t_cl_cor_cm2']:.3f}/{ev['probe_k_cl_dor_cm2']:.3f}/{ev['probe_onset_ng_dor_cm2']:.3f} | "
                        f"uguRel={ev['probe_ugu_rel_dor_cm2']:.3f} nasJump={ev['probe_post_nasal_jump']:.3f}",
                        flush=True,
                    )
                _append_jsonl_strict(metrics_path, row)
                _write_t2_v23_progress(
                    out_dir, status="running", step=step, total_steps=total_steps, lr=lr_now,
                    samples_per_sec=sps, eta_minutes=eta_min, best_ckpt=best_name,
                    metrics=last_ev, counters={"hif0_hits_avg": round(float(np.mean(win_m["hif0_hits"])), 1), "it_per_sec": round(it_per_sec, 2), "peak_vram_gb": peak_vram_gb},
                )
                win_m.clear()
    finally:
        prefetcher.close()

    if not (out_dir / "best.pt").is_file():
        ev = _eval()
        last_ev = ev
        best_name = f"ipa2tract_core23_s{total_steps}.pt"
        _atomic_torch_save(out_dir / "best.pt", {"step": total_steps, "model": model.state_dict(), "metrics": ev})

    ck_b = torch.load(out_dir / "best.pt", map_location="cpu", weights_only=False)
    model.load_state_dict(ck_b["model"], strict=True)
    onnx_info = export_ipa2tract_v23_onnx(model, out_dir)
    best_m = dict(ck_b.get("metrics") or last_ev)

    # Live end-to-end acoustic VCV verification (IPA2Tract v4.1 -> Tract2Vox V5.1/V5 -> Vox2Align v2.3)
    live_vcv: dict[str, Any] = {"skipped": True}
    try:
        from scipy.signal import resample_poly
        from core23_helpers import TorchAcoustic165Core2Frontend
        from m33_onnx_runtime import (
            HOP_16K, extract_m33_wide_f0_np, get_nsf_params,
            run_vox2align_m33_session, synthesize_tract2vox_m33_24k_session,
        )
        from onnx_inference import load_speaker_profile_embedding
        from wide_f0_frontend import compute_pitch_cues_torch

        t2v_p = DEFAULT_T2V_V51_ONNX if DEFAULT_T2V_V51_ONNX.is_file() else FALLBACK_T2V_V5_ONNX
        nsf_p = DEFAULT_T2V_V51_NSF if (t2v_p == DEFAULT_T2V_V51_ONNX and DEFAULT_T2V_V51_NSF.is_file()) else FALLBACK_T2V_V5_NSF
        v2a_p = DEFAULT_V2A_V23_ONNX if DEFAULT_V2A_V23_ONNX.is_file() else FALLBACK_V2A_V22_ONNX
        spk_p = STAGED_MALE_SPK if (t2v_p == DEFAULT_T2V_V51_ONNX and STAGED_MALE_SPK.is_file()) else FALLBACK_MALE_SPK
        spk_f_p = STAGED_FEMALE_SPK if (t2v_p == DEFAULT_T2V_V51_ONNX and STAGED_FEMALE_SPK.is_file()) else FALLBACK_FEMALE_SPK
        opts_v = ort.SessionOptions(); opts_v.intra_op_num_threads = 4; opts_v.inter_op_num_threads = 1
        s_i2t_v = ort.InferenceSession(str(out_dir / "ipa2tract_m33_fp16s.onnx"), sess_options=opts_v, providers=["CPUExecutionProvider"])
        s_t2v_v = ort.InferenceSession(str(t2v_p), sess_options=opts_v, providers=["CPUExecutionProvider"])
        s_v2a_v = ort.InferenceSession(str(v2a_p), sess_options=opts_v, providers=["CPUExecutionProvider"])
        nsf_cfg = get_nsf_params(nsf_p)
        spk_emb = load_speaker_profile_embedding(spk_p)
        spk_f_emb = load_speaker_profile_embedding(spk_f_p)
        fe_cpu = TorchAcoustic165Core2Frontend(torch.device("cpu"))

        def _eval_vcv_one(v_s: str, c_s: str, v2_s: str, cl_f: int, rel_f: int, f0_val: float, s_emb: np.ndarray) -> float:
            ph_l, u8_l = [SIL_ID] * 4, [0] * 4
            for idx_p, (s, nf) in enumerate(zip((v_s, c_s, v2_s), (9, cl_f + rel_f, 9))):
                pid = SYM2ID[s]; mc = stop_meta[pid]; ph_l.extend([pid] * nf)
                fl = [BIT_VOICED if mc["is_voiced"] else 0] * nf
                if mc["is_stop"] or mc["is_affricate"]:
                    rf = min(nf - 1, rel_f if idx_p == 1 else 2)
                    for k in range(nf - rf):
                        fl[k] |= BIT_CLOSURE
                    for k in range(nf - rf, nf):
                        fl[k] |= (BIT_ASPIRATION if mc["is_aspirated"] else BIT_RELEASE)
                u8_l.extend(fl)
            ph_l.extend([SIL_ID] * 4); u8_l.extend([0] * 4)
            ph_a, u8_a = np.array(ph_l, dtype=np.uint8), np.array(u8_l, dtype=np.uint8)
            is_v = np.array([pid != SIL_ID and bool(stop_meta[int(pid)]["is_voiced"]) for pid in ph_a], dtype=bool)
            fq = np.where(is_v, np.round(f0_val * 16.0), 0.0).astype(np.int16)
            c108, xb, pm, _, _, _ = _build_frame_conditioning_v23(
                ph_a, u8_a, fq, np.zeros((len(ph_a), 33), np.float32),
                feat32_mat, pose_bank, closure_bank, asp_bank, None, hif0_aug_prob=0.0,
            )
            m_hat = np.clip(s_i2t_v.run(["m33_norm"], {"cond_108": c108[None], "x_base_33": xb[None], "pin_mask_33": pm[None]})[0][0].astype(np.float32), -1.0, 1.0)
            w24 = synthesize_tract2vox_m33_24k_session(s_t2v_v, nsf_cfg, m_hat, np.full(len(m_hat), f0_val, np.float32), is_v.astype(np.float32), s_emb, seed=20261212)
            w16 = resample_poly(w24, 2, 3).astype(np.float32)
            f0_a, v_a = extract_m33_wide_f0_np(w16)
            nt = len(w16) // HOP_16K
            wt = torch.from_numpy(w16[: nt * HOP_16K][None])
            vt_c = torch.ones((1, nt), dtype=torch.bool)
            with torch.no_grad():
                ac_c, _ = fe_cpu(wt, vt_c)
                p4_c = compute_pitch_cues_torch(wt, torch.from_numpy(np.where(v_a[:nt], f0_a[:nt], f0_val).astype(np.float32)[None]), torch.from_numpy(v_a[:nt].astype(bool)[None]))
            lgs = run_vox2align_m33_session(s_v2a_v, ac_c.numpy().astype(np.float32), p4_c.numpy().astype(np.float32), lang="auto")["phone_frame_logits"]
            sl = lgs[12 : min(len(lgs), 13 + cl_f + rel_f + 2)].copy()
            sl[:, :2] = -1e9
            sl -= np.max(sl, axis=1, keepdims=True)
            prb = np.exp(sl) / np.sum(np.exp(sl), axis=1, keepdims=True)
            return float(np.max(prb[:, SYM2ID[c_s]]))

        vl6_specs = (("a", "p", 4, 2), ("a", "p\u02b0", 4, 4), ("a", "t", 4, 2), ("a", "t\u02b0", 4, 4), ("a", "k", 4, 2), ("a", "k\u02b0", 4, 4))
        extra_specs = (("a", "b", 4, 2), ("a", "d", 4, 2), ("a", "\u0261", 4, 2), ("o", "\u0261", 4, 2), ("u", "\u0261", 4, 2), ("a", "t\u0255\u02b0", 4, 4))
        vcv_det: dict[str, dict[str, float]] = {}
        vl6_ps: list[float] = []
        for v_s, c_s, cl_f, rel_f in vl6_specs + extra_specs:
            v2_s = "i" if c_s == "t\u0255\u02b0" else v_s
            p_t = _eval_vcv_one(v_s, c_s, v2_s, cl_f, rel_f, 135.0, spk_emb)
            vcv_det[f"{v_s}{c_s}{v2_s}"] = {"p_target": round(p_t, 4)}
            if (v_s, c_s, cl_f, rel_f) in vl6_specs:
                vl6_ps.append(p_t)

        # #57/#58 mandatory voiced stop matrix across male@125/165Hz & female@125/210Hz
        vd_cases = (("a", "b"), ("a", "d"), ("a", "\u0261"), ("o", "\u0261"), ("u", "\u0261"))
        vd_matrix: dict[str, dict[str, float]] = {}
        for cond_lbl, f0_v, s_e in (
            ("male_125hz", 125.0, spk_emb),
            ("male_165hz", 165.0, spk_emb),
            ("female_125hz", 125.0, spk_f_emb),
            ("female_210hz", 210.0, spk_f_emb),
        ):
            row_m: dict[str, float] = {}
            for vs, cs in vd_cases:
                row_m[f"{vs}{cs}{vs}"] = round(_eval_vcv_one(vs, cs, vs, 4, 2, f0_v, s_e), 4)
            row_m["g_mean"] = round(float(np.mean([row_m["a\u0261a"], row_m["o\u0261o"], row_m["u\u0261u"]])), 4)
            vd_matrix[cond_lbl] = row_m

        live_vcv = {
            "skipped": False,
            "t2v_onnx": str(t2v_p),
            "v2a_onnx": str(v2a_p),
            "spk_json": str(spk_p),
            "spk_female_json": str(spk_f_p),
            "blind_vcv_vl6_mean": round(float(np.mean(vl6_ps)), 4),
            "detail": vcv_det,
            "voiced_stop_matrix": vd_matrix,
        }
    except Exception as exc:
        live_vcv = {"skipped": True, "error": str(exc)}

    gates = {
        "gate1_hif0_modal_asp_le_012": max(best_m.get("f0_440_asp_g", 1.0), best_m.get("f0_645_asp_g", 1.0), best_m.get("f0_880_asp_g", 1.0)) <= 0.12,
        "gate2_hif0_modal_ra_ge_055": min(best_m.get("f0_440_ra", 0.0), best_m.get("f0_645_ra", 0.0), best_m.get("f0_880_ra", 0.0)) >= 0.55,
        "gate3_asp_core_ra_le_neg003": best_m.get("probe_asp_core_ra_max", 1.0) <= -0.03,
        "gate4_unv_pr_920_to_1060pa": (920.0 <= best_m.get("probe_unv_asp_pr_max_pa", 0.0) <= 1060.0),
        "gate5_post_nasal_jump_le_030": best_m.get("probe_post_nasal_jump", 9.0) <= 0.30,
        "gate6_stop_nasal_closure_le_004": max(
            best_m.get("probe_vcv_g_dor_cm2", 9.0),
            best_m.get("probe_p_cl_lab_cm2", 9.0),
            best_m.get("probe_t_cl_cor_cm2", 9.0),
            best_m.get("probe_k_cl_dor_cm2", 9.0),
            best_m.get("probe_onset_ng_dor_cm2", 9.0),
        ) <= 0.04,
    }
    gate_report = {
        "schema_version": "core23_t2_gate_v1",
        "overall_pass": all(gates.values()),
        "gates": gates,
        "metrics": best_m,
        "live_acoustic_vcv": live_vcv,
        "onnx": onnx_info,
    }
    _atomic_write_json_strict(gate_json, gate_report)
    _atomic_write_json_strict(out_dir / "summary.json", {"best_ckpt": best_name, "best_metrics": best_m, "onnx": onnx_info, "gate": gate_report})
    _write_t2_v23_progress(
        out_dir, status="completed", step=total_steps, total_steps=total_steps, lr=6.0e-6,
        samples_per_sec=round((run_steps * bs_eff) / max(1e-3, time.perf_counter() - t_start), 1),
        eta_minutes=0.0, best_ckpt=best_name, metrics=best_m,
        counters={"overall_gate_pass": bool(gate_report["overall_pass"])},
    )
    assert_clean_isolation_v23()
    print(json.dumps(gate_report, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
