"""IPA2Tract-Lite v4.2 Targeted Fine-Tune (Core 2.3 / v1.2.1 Articulation Fix).

Drop-in `cond_108` ONNX upgrade (11.11M Conformer+BiGRU, inputs `cond_108`, `x_base_33`, `pin_mask_33`
-> `m33_norm`), warmstarted from verified Run 2 EMA (`run2_ema035_best.pt`, all 6 T2 gates passing,
without Run 2c's frozen-trunk delta_head PR lock).

Fixes the 3 model-weight hard defects identified in Phase 3 66-sentence ASR & V5.1 causal ablations:
  - Defect A (`tɕ/tʂ/ts` unaspirated affricates heard as `t/d`):
    1) Remaps 100% of mislabeled post-closure `BIT_ASPIRATION` -> `BIT_RELEASE` on unaspirated affricates
       so `x_base` & `phase4=[0,1,0,0]` match runtime 1:1.
    2) Restricts `UNV_UNASP_PLOS_REL_PR_MAX` (`890 Pa`) strictly to plosives (`p/t/k`), NEVER affricates.
    3) Adds `l_unasp_aff_rel` (`PR in [1050, 1160] Pa`, `XB >= 0.105`, `CA >= 0.028`, `ASP_G in [0.03, 0.07]`,
       zone-specific `a_or = min(az[za], az[zb]) <= 0.17 cm²`, `tɕ TTX <= 4.46 & TBX >= 3.06`,
       `tʂ TTY >= -0.05`) + `1.8x` tract boost + dedicated `4/batch` sampling.
  - Defect B (`tʰ` coronal closure drag causing `tʰa -> tʂʰa`, plus weak bare-IPA stops):
    1) Aligns 85% of aspirated plosives to v1.2.1 3-phase (`cl -> 1f rel -> asp`), 15% 2-phase (`cl -> asp`);
       100% of aspirated affricates to 3-phase (`cl -> 2f rel -> asp` when post>=4f).
    2) Restores natural V5.1 `PR in [1070, 1220] Pa` on `pʰ/tʰ/kʰ/tsʰ/tʂʰ/tʃʰ` `rel+asp` (2x onset weight),
       `ASP_G in [0.13, 0.22]` on plosives (`[0.16, 0.28]` on non-`tɕʰ` aspirated affricates), and quiet
       voiceless closures (`PR <= 820 Pa, ASP_G <= 0.035`).
    3) Adds `l_plos_asp_open`: zone-specific `a_or >= 0.14 cm²` on plosive `rel`, `a_or >= 0.36 cm²` on
       plosive `asp`, and rapid coronal release on `tʰ` (`rel TTY <= -0.50`, `asp TTX <= 4.18 & TTY <= -0.60`),
       with target clamping so teacher drag never fights `l_plos_asp_open`.
  - Defect C (`tɕʰ` Run 2c lock + `ɕ` loudness overshoot on `虚/区/居`):
    1) Replaces old `tɕʰ` `845-865 Pa / ASP>=0.31 / CA>=0.085` lock with `l_tch_3phase`:
       `rel PR in [1050, 1140] Pa, ASP_G <= 0.12, CA <= 0.048, a_or in [0.08, 0.18], TTX <= 4.46, TBX >= 3.06`;
       `asp_core PR in [1010, 1090] Pa, ASP_G in [0.18, 0.25], CA <= 0.056`.
    2) Adds `l_x_fric_bal` on `ɕ`: `PR in [960, 1070] Pa, TTY <= -0.52, TTX <= 4.46, TBX >= 3.06`.
  - Zero-regression protection: retains 100% of Run 2 high-F0 modal (`280-900 Hz`), voiceless RA gating,
    nasal closure / post-nasal jump damping, voiced stop closure, and EMA (`decay=0.996`) selection.

Outputs strictly isolated under:
  - `experiments/m33_v2/outputs/checkpoints/ipa2tract_m33_v42/`
  - `experiments/m33_v2/outputs/metrics/ipa2tract_v42.jsonl`
  - `experiments/m33_v2/outputs/benchmarks/t2_v42_gate_report.json`
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import copy
import gc
import hashlib
import json
import math
import os
from pathlib import Path
import queue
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
    _append_jsonl_strict,
    _atomic_torch_save,
    _atomic_write_json_strict,
    _classify_vocab_meta_v22,
    _extract_sd,
    _load_pose_bank_json,
    assert_clean_isolation_v23,
)
from m33_contract import M33_INDEX as IDX, M33_MAX, M33_MIN, denormalize_m33  # noqa: E402
from m33_qta_baseline import compute_m33_qta_baseline_50hz  # noqa: E402
from train_ipa2tract_core23 import (  # noqa: E402
    ACTIVE_ORAL_8_INDICES,
    AREA_CKPT,
    BIT_ASPIRATION,
    BIT_CLOSURE,
    BIT_RELEASE,
    BIT_UNCLOSED_STOP,
    BIT_VOICED,
    COND_DIM_V23,
    DEFAULT_C23_CONTRACT_CACHE,
    DEFAULT_REF_DYN_JSON,
    DEFAULT_RELABELS_V23,
    DEFAULT_TEACHER_CACHE_V23,
    DORSAL_POS_INDICES,
    FALLBACK_C22_CONTRACT_CACHE,
    FALLBACK_FEMALE_SPK,
    FALLBACK_MALE_SPK,
    FALLBACK_RELABELS_V22,
    FALLBACK_T2V_V5_NSF,
    FALLBACK_T2V_V5_ONNX,
    FALLBACK_TEACHER_CACHE_V22,
    FALLBACK_V2A_V22_ONNX,
    HIF0_MODAL_ASP_MAX_NORM,
    HIF0_MODAL_RA_MIN_NORM,
    NG_ID,
    SCARCE_REF_SYMS,
    SYM2ID,
    TCH_ASP_PID,
    UNV_ASP_CORE_RA_MAX,
    UNV_CL_ASPG_MAX_NORM,
    UNV_CL_RA_MAX,
    UNV_FIRST_REL_RA_MAX,
    _apply_t1_soft_relabels_v23,
    _atomic_copy_file,
    _build_clean_feat32_neighbor_table,
    _build_frame_conditioning_v23,
    _build_zone_and_obs_luts_v23,
    _load_narrow_trill_clips,
    _load_ref_dynamic_bank,
    _phys_to_norm_dim,
    export_ipa2tract_v23_onnx,
)
from train_ipa2tract_m33 import (  # noqa: E402
    IPA2TractM33,
    _build_vocab_organ_mask20_matrix,
)
from train_ipa2tract_m33_v4 import _phase_u8_to_float4  # noqa: E402
from train_tract2area_m33 import Tract2AreaProxyM33  # noqa: E402
from vox2align_m33_vocab import (  # noqa: E402
    ALIGN_M33_VOCAB,
    SIL_ID,
    VOCAB_SIZE,
    build_vocab_feat32_matrix,
)

assert_clean_isolation_v23()

OUTPUTS_DIR = ROOT / "outputs"
DEFAULT_OUT_DIR = OUTPUTS_DIR / "checkpoints" / "ipa2tract_m33_v42"
DEFAULT_METRICS_PATH = OUTPUTS_DIR / "metrics" / "ipa2tract_v42.jsonl"
DEFAULT_GATE_JSON = OUTPUTS_DIR / "benchmarks" / "t2_v42_gate_report.json"
SMOKE_OUT_DIR = OUTPUTS_DIR / "smoke_v42_t2"

DEFAULT_WARMSTART = OUTPUTS_DIR / "checkpoints" / "ipa2tract_m33_v23" / "run2_ema035_best.pt"
DEFAULT_V42_POSES_JSON = DEFAULT_OUT_DIR / "canonical_m33_poses_narrow.json"

# Key phoneme IDs for v4.2 targeted supervision
TC_UNASP_PID: int = SYM2ID["t\u0255"]
TR_UNASP_PID: int = SYM2ID["t\u0282"]
TS_UNASP_PID: int = SYM2ID["ts"]
X_FRIC_PID: int = SYM2ID["\u0255"]
TH_ASP_PID: int = SYM2ID["t\u02b0"]

# Normalized physical thresholds (verified via _phys_to_norm_dim against M33_MIN / M33_MAX)
UNV_CL_PR_MAX_V42 = _phys_to_norm_dim("PR", 820.0)            # +0.0250
UNV_UNASP_PLOS_PR_MAX_V42 = _phys_to_norm_dim("PR", 890.0)    # +0.1125 (p/t/k ONLY, never affricates!)
UNV_FIRST_REL_RA_MAX_V42 = -0.07
UNV_ASP_CORE_RA_MAX_V42 = -0.06                               # Guarantees gate3 <= -0.03 with generous margin

# Defect A: Unaspirated voiceless affricate release (tɕ / tʂ / ts / tʃ)
UNAFF_PR_MIN = _phys_to_norm_dim("PR", 1040.0)                # +0.3000
UNAFF_PR_MAX = _phys_to_norm_dim("PR", 1150.0)                # +0.4375
UNAFF_XB_MIN = _phys_to_norm_dim("XB", 0.105)                 # -0.1143
UNAFF_CA_MIN = _phys_to_norm_dim("CA", 0.028)                 # +0.1120 (signed [-0.25, +0.25])
UNAFF_ASPG_MIN = _phys_to_norm_dim("ASP_G", 0.035)            # -0.9300
UNAFF_ASPG_MAX = _phys_to_norm_dim("ASP_G", 0.085)            # -0.8300
TR_REL_TTY_MIN = _phys_to_norm_dim("TTY", -0.05)              # +0.0727

# Defect B: Voiceless aspirated plosives & non-tɕʰ aspirated affricates
ASP_OBSTR_PR_MIN = _phys_to_norm_dim("PR", 1070.0)            # +0.3375
ASP_OBSTR_PR_MAX = _phys_to_norm_dim("PR", 1220.0)            # +0.5250
ASP_PLOS_ASPG_MIN = _phys_to_norm_dim("ASP_G", 0.160)         # -0.6800 (restores crisp #pʰa_M + zero drag w/ l_plos_asp_open)
ASP_PLOS_ASPG_MAX = _phys_to_norm_dim("ASP_G", 0.230)         # -0.5400
ASP_AFF_ASPG_MIN = _phys_to_norm_dim("ASP_G", 0.170)          # -0.6600
ASP_AFF_ASPG_MAX = _phys_to_norm_dim("ASP_G", 0.280)          # -0.4400
TH_REL_TTY_MAX = _phys_to_norm_dim("TTY", -0.50)              # -0.0909
TH_ASP_TTX_MAX = _phys_to_norm_dim("TTX", 4.18)               # -0.1067
TH_ASP_TTY_MAX = _phys_to_norm_dim("TTY", -0.60)              # -0.1273

# Defect C: tɕʰ 3-phase & ɕ balance + unified alveolo-palatal cavity (preserve bright 5.0-5.5k TTX <= 4.54!)
ALVPAL_TTX_MAX = _phys_to_norm_dim("TTX", 4.54)               # +0.0133 (never drag tɕ/tɕʰ back toward tʃʰ/tʂ!)
ALVPAL_TBX_MIN = _phys_to_norm_dim("TBX", 3.10)               # +0.2842
TCH_REL_PR_MIN = _phys_to_norm_dim("PR", 1030.0)              # +0.2875
TCH_REL_PR_MAX = _phys_to_norm_dim("PR", 1120.0)              # +0.4000
TCH_REL_ASPG_MAX = _phys_to_norm_dim("ASP_G", 0.160)          # -0.6800
TCH_REL_CA_MAX = _phys_to_norm_dim("CA", 0.052)               # +0.2080
TCH_ASP_PR_MIN = _phys_to_norm_dim("PR", 990.0)               # +0.2375
TCH_ASP_PR_MAX = _phys_to_norm_dim("PR", 1080.0)              # +0.3500
TCH_ASP_ASPG_MIN = _phys_to_norm_dim("ASP_G", 0.210)          # -0.5800 (preserves v4.1 0.95+ atɕʰi/tɕʰy clarity)
TCH_ASP_ASPG_MAX = _phys_to_norm_dim("ASP_G", 0.280)          # -0.4400
TCH_ASP_CA_MAX = _phys_to_norm_dim("CA", 0.060)               # +0.2400
X_FRIC_PR_MIN = _phys_to_norm_dim("PR", 960.0)                # +0.2000
X_FRIC_PR_MAX = _phys_to_norm_dim("PR", 1070.0)               # +0.3375
X_FRIC_TTY_MAX = _phys_to_norm_dim("TTY", -0.52)              # -0.0982

_PROGRESS_META_KEYS = frozenset({"step", "lr", "time"})


def _build_v42_class_luts(stop_meta: dict[int, dict[str, Any]]) -> dict[str, np.ndarray]:
    """Build exact per-vocab boolean LUTs separating plosives vs affricates & aspirated vs unaspirated."""
    is_unasp_aff = np.zeros(VOCAB_SIZE, dtype=np.bool_)
    is_asp_aff_nontch = np.zeros(VOCAB_SIZE, dtype=np.bool_)
    is_asp_plos = np.zeros(VOCAB_SIZE, dtype=np.bool_)
    is_unasp_plos = np.zeros(VOCAB_SIZE, dtype=np.bool_)
    is_aff_any_unasp = np.zeros(VOCAB_SIZE, dtype=np.bool_)
    is_aff_any_asp_unv = np.zeros(VOCAB_SIZE, dtype=np.bool_)

    for pid in range(2, VOCAB_SIZE):
        m = stop_meta[pid]
        if m["is_glottal_stop"] or m["is_nasal"] or m["is_nasal_release"]:
            continue
        is_aff = bool(m["is_affricate"])
        is_stop = bool(m["is_stop"])
        is_asp = bool(m["is_aspirated"])
        is_vd = bool(m["is_voiced"])
        if is_aff and (not is_asp):
            is_aff_any_unasp[pid] = True
            if not is_vd:
                is_unasp_aff[pid] = True
        elif is_aff and is_asp and (not is_vd):
            is_aff_any_asp_unv[pid] = True
            if pid != TCH_ASP_PID:
                is_asp_aff_nontch[pid] = True
        elif is_stop and (not is_aff) and (not is_vd):
            if is_asp:
                is_asp_plos[pid] = True
            else:
                is_unasp_plos[pid] = True

    return {
        "is_unasp_aff": is_unasp_aff,
        "is_asp_aff_nontch": is_asp_aff_nontch,
        "is_asp_plos": is_asp_plos,
        "is_unasp_plos": is_unasp_plos,
        "is_aff_any_unasp": is_aff_any_unasp,
        "is_aff_any_asp_unv": is_aff_any_asp_unv,
    }


def _align_v42_subphases_inplace(
    records: list[dict[str, Any]],
    luts: dict[str, np.ndarray],
    *,
    plos_2phase_prob: float = 0.15,
    seed: int = 20261226,
) -> dict[str, int]:
    """Align training/val subphases 1:1 with v1.2.1 runtime keyframe_lite.py contract.

    1) Unaspirated affricates (tɕ/tʂ/ts/tʃ/dz/dʑ...): 100% remap post-closure BIT_ASPIRATION -> BIT_RELEASE.
    2) Voiceless aspirated affricates (tɕʰ/tʂʰ/tsʰ/tʃʰ...): 100% clean 3-phase:
       - post >= 4 frames -> 2f BIT_RELEASE (pose_bank) + remaining BIT_ASPIRATION (asp_bank)
       - post in (2, 3) frames -> 1f BIT_RELEASE + remaining BIT_ASPIRATION
       - post == 1 frame -> BIT_ASPIRATION
    3) Voiceless aspirated plosives (pʰ/tʰ/kʰ...):
       - (1 - plos_2phase_prob) = 85%: clean 3-phase (1f BIT_RELEASE + remaining BIT_ASPIRATION)
       - plos_2phase_prob = 15%: 2-phase fallback (all post-closure -> BIT_ASPIRATION)
    """
    is_aff_unasp = luts["is_aff_any_unasp"]
    is_aff_asp = luts["is_aff_any_asp_unv"]
    is_asp_plos = luts["is_asp_plos"]
    rng = np.random.default_rng(seed)

    clear_rel_asp = np.uint8(~(BIT_RELEASE | BIT_ASPIRATION) & 0xFF)
    clear_asp = np.uint8(~BIT_ASPIRATION & 0xFF)
    bit_rel = np.uint8(BIT_RELEASE)
    bit_asp = np.uint8(BIT_ASPIRATION)

    stats = {
        "unasp_aff_frames_fixed": 0,
        "asp_aff_runs_3phase": 0,
        "asp_aff_2f_rel_promoted": 0,
        "asp_plos_runs_3phase": 0,
        "asp_plos_runs_2phase": 0,
        "utts_modified": 0,
    }

    for r in records:
        if bool(r.get("is_synth", False)):
            continue
        T = int(r["n_frames"])
        ph = r["phone_ids"][:T]
        sub = r["subphase_mask"][:T]
        safe_ph = np.where(ph < VOCAB_SIZE, ph, SIL_ID)
        has_any = (
            np.any(is_aff_unasp[safe_ph])
            or np.any(is_aff_asp[safe_ph])
            or np.any(is_asp_plos[safe_ph])
        )
        if not has_any:
            continue

        sub_new = sub.copy()
        modified = False
        use_plos_2phase = float(rng.random()) < plos_2phase_prob

        s0 = 0
        while s0 < T:
            pid = int(safe_ph[s0])
            s1 = s0 + 1
            while s1 < T and int(safe_ph[s1]) == pid:
                s1 += 1

            if is_aff_unasp[pid]:
                seg_sub = sub_new[s0:s1]
                m_fix = ((seg_sub & BIT_ASPIRATION) > 0) & ((seg_sub & BIT_CLOSURE) == 0)
                if np.any(m_fix):
                    seg_sub[m_fix] = (seg_sub[m_fix] & clear_asp) | bit_rel
                    stats["unasp_aff_frames_fixed"] += int(np.sum(m_fix))
                    modified = True
            elif is_aff_asp[pid]:
                post_idx = [t for t in range(s0, s1) if (sub_new[t] & BIT_CLOSURE) == 0]
                if post_idx:
                    n_post = len(post_idx)
                    if n_post >= 4:
                        rel_n = 2
                        if (sub_new[post_idx[1]] & BIT_RELEASE) == 0:
                            stats["asp_aff_2f_rel_promoted"] += 1
                    elif n_post >= 2:
                        rel_n = 1
                    else:
                        rel_n = 0
                    for k_i, t in enumerate(post_idx):
                        old_v = sub_new[t]
                        new_v = (old_v & clear_rel_asp) | (bit_rel if k_i < rel_n else bit_asp)
                        if new_v != old_v:
                            sub_new[t] = new_v
                            modified = True
                    stats["asp_aff_runs_3phase"] += 1
            elif is_asp_plos[pid]:
                post_idx = [t for t in range(s0, s1) if (sub_new[t] & BIT_CLOSURE) == 0]
                if post_idx:
                    if use_plos_2phase or len(post_idx) == 1:
                        for t in post_idx:
                            old_v = sub_new[t]
                            new_v = (old_v & clear_rel_asp) | bit_asp
                            if new_v != old_v:
                                sub_new[t] = new_v
                                modified = True
                        stats["asp_plos_runs_2phase"] += 1
                    else:
                        for k_i, t in enumerate(post_idx):
                            old_v = sub_new[t]
                            new_v = (old_v & clear_rel_asp) | (bit_rel if k_i == 0 else bit_asp)
                            if new_v != old_v:
                                sub_new[t] = new_v
                                modified = True
                        stats["asp_plos_runs_3phase"] += 1
            s0 = s1

        if modified:
            r["subphase_mask"] = sub_new
            r.pop("_qta_cache", None)
            stats["utts_modified"] += 1

    return stats


def _collate_v42_batch(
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

    # v4.2 per-frame class masks
    is_unasp_aff_b = np.zeros((B, T_max), dtype=np.float32)
    is_asp_plos_b = np.zeros((B, T_max), dtype=np.float32)
    is_asp_aff_nontch_b = np.zeros((B, T_max), dtype=np.float32)
    is_unasp_plos_b = np.zeros((B, T_max), dtype=np.float32)
    is_tch_b = np.zeros((B, T_max), dtype=np.float32)
    is_tc_b = np.zeros((B, T_max), dtype=np.float32)
    is_tr_b = np.zeros((B, T_max), dtype=np.float32)
    is_x_fric_b = np.zeros((B, T_max), dtype=np.float32)
    is_th_b = np.zeros((B, T_max), dtype=np.float32)

    za_b = np.zeros((B, T_max), dtype=np.int64)
    zb_b = np.zeros((B, T_max), dtype=np.int64)
    geom_only_b = np.zeros((B,), dtype=np.float32)
    vm_b = np.zeros((B, T_max), dtype=np.float32)

    is_obs_lut = ctx["is_obs_lut"]
    is_nas_lut = ctx["is_nas_lut"]
    is_vow_lut = ctx["is_vow_lut"]
    za_lut = ctx["z_a_lut"]
    zb_lut = ctx["z_b_lut"]
    unasp_aff_lut = ctx["is_unasp_aff_lut"]
    asp_plos_lut = ctx["is_asp_plos_lut"]
    asp_aff_nontch_lut = ctx["is_asp_aff_nontch_lut"]
    unasp_plos_lut = ctx["is_unasp_plos_lut"]

    for bi, r in enumerate(batch_recs):
        T = int(r["n_frames"])
        m33_t = r["m33_f16"][:T].astype(np.float32)
        is_syn = bool(r.get("is_synth", False))
        is_geom_only = bool(r.get("is_geom_only", False))
        ph_i = r.get("phone_ids", np.zeros(T, dtype=np.uint8))[:T]
        ph_u8 = r.get("subphase_mask")

        qta_c = r.get("_qta_cache")
        if (not is_syn) and qta_c is None:
            ph_c = ph_i.astype(np.int64)
            safe_c = np.where(ph_c < VOCAB_SIZE, ph_c, SIL_ID)
            ph4_c = _phase_u8_to_float4(ph_u8[:T]) if ph_u8 is not None else np.zeros((T, 4), dtype=np.float32)
            if ph_u8 is None:
                ph4_c[:, 3] = (r["f0_q16"][:T].astype(np.float32) * np.float32(1.0 / 16.0) > 19.0).astype(np.float32)
            raw_b = ctx["pose_bank"][safe_c].copy()
            if ph_u8 is not None:
                cl_mc = ph4_c[:, 0] > 0.5
                asp_mc = (ph4_c[:, 2] > 0.5) & (ph4_c[:, 1] <= 0.5)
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
            is_unasp_aff_b[bi, :T] = unasp_aff_lut[safe_p].astype(np.float32)
            is_asp_plos_b[bi, :T] = asp_plos_lut[safe_p].astype(np.float32)
            is_asp_aff_nontch_b[bi, :T] = asp_aff_nontch_lut[safe_p].astype(np.float32)
            is_unasp_plos_b[bi, :T] = unasp_plos_lut[safe_p].astype(np.float32)
            is_tch_b[bi, :T] = (safe_p == TCH_ASP_PID).astype(np.float32)
            is_tc_b[bi, :T] = (safe_p == TC_UNASP_PID).astype(np.float32)
            is_tr_b[bi, :T] = (safe_p == TR_UNASP_PID).astype(np.float32)
            is_x_fric_b[bi, :T] = (safe_p == X_FRIC_PID).astype(np.float32)
            is_th_b[bi, :T] = (safe_p == TH_ASP_PID).astype(np.float32)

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
        "is_unasp_aff": torch.from_numpy(is_unasp_aff_b),
        "is_asp_plos": torch.from_numpy(is_asp_plos_b),
        "is_asp_aff_nontch": torch.from_numpy(is_asp_aff_nontch_b),
        "is_unasp_plos": torch.from_numpy(is_unasp_plos_b),
        "is_tch": torch.from_numpy(is_tch_b),
        "is_tc": torch.from_numpy(is_tc_b),
        "is_tr": torch.from_numpy(is_tr_b),
        "is_x_fric": torch.from_numpy(is_x_fric_b),
        "is_th": torch.from_numpy(is_th_b),
        "za": torch.from_numpy(za_b),
        "zb": torch.from_numpy(zb_b),
        "geom_only": torch.from_numpy(geom_only_b),
        "vm": torch.from_numpy(vm_b),
    }


class V42IPA2TractPrefetcher:
    """4-thread RAM async prefetcher with dedicated TIMIT (6), tɕʰ (3), and tɕ/tʂ/ts (4) sampling."""

    def __init__(
        self,
        tr_broad: list[dict[str, Any]],
        tr_gold: list[dict[str, Any]],
        tr_tch: list[dict[str, Any]],
        tr_unasp_aff: list[dict[str, Any]],
        synth_trill: list[dict[str, Any]],
        collate_ctx: dict[str, Any],
        *,
        batch_size: int = 96,
        workers: int = 4,
        pin_memory: bool = True,
        seed: int = 20261226,
    ) -> None:
        self.tr_broad = tr_broad
        self.tr_gold = tr_gold
        self.tr_tch = tr_tch
        self.tr_unasp_aff = tr_unasp_aff
        self.synth_trill = synth_trill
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
                n_g = min(6, max(1, int(round(self.batch_size * 0.0625)))) if self.tr_gold else 0
                n_tch = min(3, max(1, self.batch_size // 32)) if self.tr_tch else 0
                n_uaff = min(4, max(1, self.batch_size // 24)) if self.tr_unasp_aff else 0
                n_b = max(1, self.batch_size - n_g - n_tch - n_uaff)
                w_span = min(len(self.tr_broad), max(n_b * 4, 256))
                c0 = int(wrng.integers(0, max(1, len(self.tr_broad) - w_span + 1)))
                recs = [self.tr_broad[int(i)] for i in wrng.integers(c0, min(len(self.tr_broad), c0 + w_span), size=n_b)]
                if n_g > 0:
                    recs.extend(self.tr_gold[int(i)] for i in wrng.integers(0, len(self.tr_gold), size=n_g))
                if n_tch > 0:
                    recs.extend(self.tr_tch[int(i)] for i in wrng.integers(0, len(self.tr_tch), size=n_tch))
                if n_uaff > 0:
                    recs.extend(self.tr_unasp_aff[int(i)] for i in wrng.integers(0, len(self.tr_unasp_aff), size=n_uaff))
            pack = _collate_v42_batch(recs, wrng, self.collate_ctx)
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


def _build_v121_sequence_inputs(
    ph_specs: list[tuple[str, int, int, int]],
    f0_hz: float,
    feat32_mat: np.ndarray,
    pose_bank: np.ndarray,
    closure_bank: np.ndarray,
    asp_bank: np.ndarray,
    stop_meta: dict[int, dict[str, Any]],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, list[tuple[int, int, str]]]:
    """Build exact v1.2.1 runtime 3-phase conditioning for a phoneme sequence.

    Each item in `ph_specs` is `(sym, cl_f, rel_f, asp_f)` where:
      - vowels/fricatives/nasals: `(sym, 0, total_f, 0)` (plain non-stop frames)
      - unaspirated plosive/affricate: `(sym, cl_f, rel_f, 0)` (`BIT_CLOSURE` -> `BIT_RELEASE` ONLY)
      - aspirated plosive: `(sym, cl_f, 1, asp_f)` (`BIT_CLOSURE` -> 1f `BIT_RELEASE` -> `BIT_ASPIRATION`)
      - aspirated affricate: `(sym, cl_f, 2, asp_f)` (`BIT_CLOSURE` -> 2f `BIT_RELEASE` -> `BIT_ASPIRATION`)
    """
    ph_l: list[int] = [SIL_ID] * 4
    u8_l: list[int] = [0] * 4
    spans_out: list[tuple[int, int, str]] = []

    for sym, cl_f, rel_f, asp_f in ph_specs:
        pid = SYM2ID[sym]
        mc = stop_meta[pid]
        vbit = BIT_VOICED if mc["is_voiced"] else 0
        s0 = len(ph_l)
        if mc["is_stop"] or mc["is_affricate"]:
            for _ in range(cl_f):
                ph_l.append(pid); u8_l.append(vbit | BIT_CLOSURE)
            for _ in range(rel_f):
                ph_l.append(pid); u8_l.append(vbit | BIT_RELEASE)
            for _ in range(asp_f):
                ph_l.append(pid); u8_l.append(vbit | BIT_ASPIRATION)
        else:
            nf = max(1, cl_f + rel_f + asp_f)
            for _ in range(nf):
                ph_l.append(pid); u8_l.append(vbit)
        spans_out.append((s0, len(ph_l), sym))

    ph_l.extend([SIL_ID] * 4)
    u8_l.extend([0] * 4)

    ph_a = np.asarray(ph_l, dtype=np.uint8)
    u8_a = np.asarray(u8_l, dtype=np.uint8)
    is_v = np.asarray([pid != SIL_ID and bool(stop_meta[int(pid)]["is_voiced"]) for pid in ph_a], dtype=bool)
    fq = np.where(is_v, np.round(f0_hz * 16.0), 0.0).astype(np.int16)
    c108, xb, pm, _, p4, _ = _build_frame_conditioning_v23(
        ph_a, u8_a, fq, np.zeros((len(ph_a), 33), np.float32),
        feat32_mat, pose_bank, closure_bank, asp_bank, None, hif0_aug_prob=0.0,
    )
    return c108, xb, pm, p4, is_v, spans_out


@torch.no_grad()
def evaluate_v42_probes(
    model: IPA2TractM33,
    area_proxy: Tract2AreaProxyM33,
    pose_bank: np.ndarray,
    closure_bank: np.ndarray,
    asp_bank: np.ndarray,
    feat32_mat: np.ndarray,
    stop_meta: dict[int, dict[str, Any]],
    device: torch.device,
) -> dict[str, Any]:
    """Comprehensive v4.2 trajectory probes: original 6 T2 gates + Defect A/B/C probes."""
    model.eval()

    def _run(specs: list[tuple[str, int, int, int]], f0_hz: float) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[tuple[int, int, str]]]:
        c108, xb, pm, p4, _, spans = _build_v121_sequence_inputs(
            specs, f0_hz, feat32_mat, pose_bank, closure_bank, asp_bank, stop_meta,
        )
        ct = torch.from_numpy(c108[None]).to(device)
        xbt = torch.from_numpy(xb[None]).to(device)
        pmt = torch.from_numpy(pm[None]).to(device)
        xh, _ = model(ct, xbt, pmt, torch.ones((1, len(c108)), device=device))
        xh_np = xh[0].float().cpu().numpy()
        az_np = area_proxy(xh[..., :20].float())[0][0].cpu().numpy()
        return xh_np, az_np, p4, spans

    # 1. High-F0 modal stability (200 vs 440 / 645 / 880 Hz)
    hif0_res: dict[str, Any] = {}
    ref_200 = {}
    for vsym in ("a", "i", "u"):
        xh200, _, _, _ = _run([(vsym, 0, 24, 0)], 200.0)
        ref_200[vsym] = xh200[8:24, 20:]
    for hz in (440.0, 645.0, 880.0):
        asps, ras, drifts = [], [], []
        for vsym in ("a", "i", "u"):
            xh, _, _, _ = _run([(vsym, 0, 24, 0)], hz)
            mid = xh[8:24]
            phys = denormalize_m33(mid)
            asps.append(float(np.mean(phys[:, IDX["ASP_G"]])))
            ras.append(float(np.mean(mid[:, IDX["RA"]])))
            drifts.append(float(np.mean(np.abs(mid[:, 20:] - ref_200[vsym]))))
        hif0_res[f"f0_{int(hz)}_asp_g"] = round(float(np.mean(asps)), 4)
        hif0_res[f"f0_{int(hz)}_ra"] = round(float(np.mean(ras)), 4)
        hif0_res[f"f0_{int(hz)}_src_drift"] = round(float(np.mean(drifts)), 4)

    # 2. 3-phase Aspirated Stops & tɕʰ Aerodynamic Probes
    asp_ra_max = -9.0
    asp_g_min = 9.0
    obstr_pr_max = 0.0
    unv_cl_pr_max = 0.0
    unv_stop_cl_pr_max = 0.0
    asp_pr_min = 9999.0
    tch_rel_pr = 0.0
    tch_asp_pr = 0.0
    tch_asp_g = 0.0
    tch_asp_ca = 0.0

    for specs in (
        [("a", 0, 8, 0), ("p\u02b0", 3, 1, 3), ("a", 0, 8, 0)],
        [("a", 0, 8, 0), ("t\u02b0", 3, 1, 3), ("a", 0, 8, 0)],
        [("a", 0, 8, 0), ("k\u02b0", 3, 1, 3), ("a", 0, 8, 0)],
        [("a", 0, 8, 0), ("t\u0255\u02b0", 3, 2, 3), ("i", 0, 8, 0)],
    ):
        xh, _, p4, _ = _run(specs, 160.0)
        phys = denormalize_m33(xh)
        cl_idx = np.flatnonzero(p4[:, 0] > 0.5)
        rel_idx = np.flatnonzero(p4[:, 1] > 0.5)
        asp_idx = np.flatnonzero(p4[:, 2] > 0.5)
        if cl_idx.size >= 1:
            cl_pk = float(np.max(phys[cl_idx, IDX["PR"]]))
            unv_cl_pr_max = max(unv_cl_pr_max, cl_pk)
            if specs[1][0] != "t\u0255\u02b0":
                unv_stop_cl_pr_max = max(unv_stop_cl_pr_max, cl_pk)
        if asp_idx.size >= 2:
            core = asp_idx[:-1]
            asp_ra_max = max(asp_ra_max, float(np.max(xh[core, IDX["RA"]])))
            asp_g_min = min(asp_g_min, float(np.min(phys[core, IDX["ASP_G"]])))
            obstr_pr_max = max(obstr_pr_max, float(np.max(phys[np.concatenate([rel_idx, asp_idx]), IDX["PR"]])))
            if specs[1][0] == "t\u0255\u02b0":
                tch_rel_pr = float(np.mean(phys[rel_idx, IDX["PR"]])) if rel_idx.size else 0.0
                tch_asp_pr = float(np.mean(phys[core, IDX["PR"]]))
                tch_asp_g = float(np.mean(phys[core, IDX["ASP_G"]]))
                tch_asp_ca = float(np.mean(phys[core, IDX["CA"]]))
            else:
                asp_pr_min = min(asp_pr_min, float(np.max(phys[core, IDX["PR"]])))

    # 3. Stop/nasal closure area & velic seal probes
    def _cl_probe(specs: list[tuple[str, int, int, int]], z_idx: int) -> tuple[float, float, float]:
        xh, az, p4, _ = _run(specs, 135.0)
        cl_i = np.flatnonzero(p4[:, 0] > 0.5)
        return float(np.min(az[cl_i, z_idx])), float(np.max(az[cl_i, 5])), float(np.min(az[cl_i, 1]))

    aga_dor, aga_nas, _ = _cl_probe([("a", 0, 8, 0), ("\u0261", 4, 2, 0), ("a", 0, 8, 0)], 3)
    ogo_dor, ogo_nas, ogo_lab = _cl_probe([("o", 0, 8, 0), ("\u0261", 4, 2, 0), ("o", 0, 8, 0)], 3)
    ugu_dor, ugu_nas, ugu_lab = _cl_probe([("u", 0, 8, 0), ("\u0261", 4, 2, 0), ("u", 0, 8, 0)], 3)
    _, ugu_az, ugu_p4, _ = _run([("u", 0, 8, 0), ("\u0261", 4, 2, 0), ("u", 0, 8, 0)], 135.0)
    ugu_rel_i = np.flatnonzero(ugu_p4[:, 1] > 0.5)
    ugu_rel_dor = float(ugu_az[int(ugu_rel_i[0]), 3]) if ugu_rel_i.size >= 1 else 0.0
    apa_lab, apa_nas, _ = _cl_probe([("a", 0, 8, 0), ("p", 4, 2, 0), ("a", 0, 8, 0)], 1)
    ata_cor, ata_nas, _ = _cl_probe([("a", 0, 8, 0), ("t", 4, 2, 0), ("a", 0, 8, 0)], 2)
    aka_dor, aka_nas, _ = _cl_probe([("a", 0, 8, 0), ("k", 4, 2, 0), ("a", 0, 8, 0)], 3)
    _, ng_az, _, _ = _run([("\u014b", 0, 6, 0), ("a", 0, 10, 0)], 145.0)
    onset_ng_dor = float(np.min(ng_az[4:10, 3]))

    # 4. Post-nasal jump probe
    jumps = []
    for nsym in ("m", "n", "\u014b"):
        xh, _, _, _ = _run([("a", 0, 8, 0), (nsym, 0, 6, 0), ("a", 0, 8, 0)], 150.0)
        diffs = np.linalg.norm(np.diff(xh[16:21, :20], axis=0), axis=1)
        jumps.append(float(np.max(diffs)))

    # 5. Defect A: Unaspirated Affricate Release Probes (atɕi, atʂa, atsa)
    unaff_metrics: dict[str, Any] = {}
    unaff_prs = []
    for label, v1, cs, v2, z_chk in (
        ("atci", "a", "t\u0255", "i", (2, 3)),
        ("atsha_r", "a", "t\u0282", "a", (2, 2)),
        ("atsa", "a", "ts", "a", (2, 2)),
    ):
        xh, az, p4, _ = _run([(v1, 0, 8, 0), (cs, 3, 3, 0), (v2, 0, 8, 0)], 145.0)
        phys = denormalize_m33(xh)
        ri = np.flatnonzero(p4[:, 1] > 0.5)
        pr_m = float(np.mean(phys[ri, IDX["PR"]]))
        unaff_prs.append(pr_m)
        a_or_r = float(np.mean(np.minimum(az[ri, z_chk[0]], az[ri, z_chk[1]])))
        unaff_metrics[f"probe_{label}_rel_pr"] = round(pr_m, 1)
        unaff_metrics[f"probe_{label}_rel_xb"] = round(float(np.mean(phys[ri, IDX["XB"]])), 3)
        unaff_metrics[f"probe_{label}_rel_aor"] = round(a_or_r, 3)
        if cs == "t\u0282":
            unaff_metrics["probe_tr_rel_tty"] = round(float(np.mean(phys[ri, IDX["TTY"]])), 3)
        if cs == "t\u0255":
            unaff_metrics["probe_tc_rel_ttx"] = round(float(np.mean(phys[ri, IDX["TTX"]])), 3)
            unaff_metrics["probe_tc_rel_tbx"] = round(float(np.mean(phys[ri, IDX["TBX"]])), 3)

    # 6. Defect B: tatʰa Coronal Opening Probe (track rel, first asp frame asp[0], and mean asp)
    xh_th, az_th, p4_th, spans_th = _run([("t", 3, 1, 0), ("a", 0, 7, 0), ("t\u02b0", 3, 1, 3), ("a", 0, 8, 0)], 135.0)
    phys_th = denormalize_m33(xh_th)
    s0_th, s1_th, _ = spans_th[2]
    th_rel_i = [t for t in range(s0_th, s1_th) if p4_th[t, 1] > 0.5]
    th_asp_i = [t for t in range(s0_th, s1_th) if p4_th[t, 2] > 0.5]
    th_rel_acor = float(np.mean(az_th[th_rel_i, 2])) if th_rel_i else 0.0
    th_asp_acor = float(np.mean(az_th[th_asp_i, 2])) if th_asp_i else 0.0
    th_asp0_acor = float(az_th[th_asp_i[0], 2]) if th_asp_i else 0.0
    th_asp_ttx = float(np.mean(phys_th[th_asp_i, IDX["TTX"]])) if th_asp_i else 0.0
    th_asp_tty = float(np.mean(phys_th[th_asp_i, IDX["TTY"]])) if th_asp_i else 0.0
    th_asp0_ttx = float(phys_th[th_asp_i[0], IDX["TTX"]]) if th_asp_i else 0.0
    th_asp0_tty = float(phys_th[th_asp_i[0], IDX["TTY"]]) if th_asp_i else 0.0
    th_rel_tty = float(np.mean(phys_th[th_rel_i, IDX["TTY"]])) if th_rel_i else 0.0

    # 7. Defect C: ɕy vs tɕʰy vs tɕy Probe
    xh_xy, _, _, sp_xy = _run([("\u0255", 0, 6, 0), ("y", 0, 10, 0)], 145.0)
    phys_xy = denormalize_m33(xh_xy)
    sx0, sx1, _ = sp_xy[0]
    xy_pr = float(np.mean(phys_xy[sx0:sx1, IDX["PR"]]))
    xy_tty = float(np.mean(phys_xy[sx0:sx1, IDX["TTY"]]))
    xy_ttx = float(np.mean(phys_xy[sx0:sx1, IDX["TTX"]]))
    xy_tbx = float(np.mean(phys_xy[sx0:sx1, IDX["TBX"]]))

    return {
        **hif0_res,
        "probe_asp_core_ra_max": round(asp_ra_max, 4),
        "probe_asp_core_aspg_min": round(asp_g_min, 4),
        "probe_tch_rel_pr_pa": round(tch_rel_pr, 1),
        "probe_tch_asp_pr_pa": round(tch_asp_pr, 1),
        "probe_tch_asp_g_mean": round(tch_asp_g, 4),
        "probe_tch_asp_ca_mean": round(tch_asp_ca, 4),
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
        "probe_unaff_rel_pr_min_pa": round(min(unaff_prs), 1),
        **unaff_metrics,
        "probe_th_rel_acor_cm2": round(th_rel_acor, 3),
        "probe_th_asp_acor_cm2": round(th_asp_acor, 3),
        "probe_th_asp0_acor_cm2": round(th_asp0_acor, 3),
        "probe_th_rel_tty": round(th_rel_tty, 3),
        "probe_th_asp_ttx": round(th_asp_ttx, 3),
        "probe_th_asp_tty": round(th_asp_tty, 3),
        "probe_th_asp0_ttx": round(th_asp0_ttx, 3),
        "probe_th_asp0_tty": round(th_asp0_tty, 3),
        "probe_xy_pr_pa": round(xy_pr, 1),
        "probe_xy_tty": round(xy_tty, 3),
        "probe_xy_ttx": round(xy_ttx, 3),
        "probe_xy_tbx": round(xy_tbx, 3),
    }


def _measure_seg_spectral_stats(wav_24k: np.ndarray, f0_s: int, f1_s: int) -> dict[str, float]:
    """Compute RMS dB, spectral COG (Hz), and 3-5.5k vs 5.5-9k energy shares on a 24 kHz segment."""
    hop_24k = 480
    s0 = max(0, f0_s * hop_24k)
    s1 = min(len(wav_24k), f1_s * hop_24k)
    seg = np.asarray(wav_24k[s0:s1], dtype=np.float64)
    if len(seg) < 64:
        return {"rms_db": -99.0, "cog_hz": 0.0, "e3_55_pct": 0.0, "e55_9_pct": 0.0}
    rms_db = 20.0 * math.log10(float(np.sqrt(np.mean(seg * seg) + 1e-12)) + 1e-12)
    win = np.hanning(len(seg))
    spec = np.abs(np.fft.rfft((seg - seg.mean()) * win, n=max(4096, 1 << (len(seg) - 1).bit_length()))) ** 2
    fr = np.fft.rfftfreq(len(spec) * 2 - 2, 1.0 / 24000.0)
    m_hi = (fr >= 500.0) & (fr <= 10000.0)
    p_hi = float(spec[m_hi].sum()) + 1e-18
    cog_hz = float((fr[m_hi] * spec[m_hi]).sum() / p_hi)
    p_tot = float(spec.sum()) + 1e-18
    e3_55 = 100.0 * float(spec[(fr >= 3000.0) & (fr < 5500.0)].sum() / p_tot)
    e55_9 = 100.0 * float(spec[(fr >= 5500.0) & (fr <= 9000.0)].sum() / p_tot)
    return {
        "rms_db": round(rms_db, 2),
        "cog_hz": round(cog_hz, 1),
        "e3_55_pct": round(e3_55, 1),
        "e55_9_pct": round(e55_9, 1),
    }


def _run_live_acoustic_v42_suite(
    onnx_path: Path,
    pose_bank: np.ndarray,
    closure_bank: np.ndarray,
    asp_bank: np.ndarray,
    feat32_mat: np.ndarray,
    stop_meta: dict[int, dict[str, Any]],
) -> dict[str, Any]:
    """Run full end-to-end live acoustic verification (IPA2Tract v4.2 ONNX -> Tract2Vox V5.1 -> Vox2Align v2.3)."""
    try:
        from scipy.signal import resample_poly
        from core23_helpers import TorchAcoustic165Core2Frontend
        from m33_onnx_runtime import (
            HOP_16K, extract_m33_wide_f0_np, get_nsf_params,
            run_vox2align_m33_session, synthesize_tract2vox_m33_24k_session,
        )
        from onnx_inference import load_speaker_profile_embedding
        from wide_f0_frontend import compute_pitch_cues_torch

        t2v_p = FALLBACK_T2V_V5_ONNX
        nsf_p = FALLBACK_T2V_V5_NSF
        v2a_p = FALLBACK_V2A_V22_ONNX
        spk_m_p = FALLBACK_MALE_SPK
        spk_f_p = FALLBACK_FEMALE_SPK

        opts_v = ort.SessionOptions()
        opts_v.intra_op_num_threads = 4
        opts_v.inter_op_num_threads = 1
        s_i2t = ort.InferenceSession(str(onnx_path), sess_options=opts_v, providers=["CPUExecutionProvider"])
        s_t2v = ort.InferenceSession(str(t2v_p), sess_options=opts_v, providers=["CPUExecutionProvider"])
        s_v2a = ort.InferenceSession(str(v2a_p), sess_options=opts_v, providers=["CPUExecutionProvider"])
        nsf_cfg = get_nsf_params(nsf_p)
        spk_m = load_speaker_profile_embedding(spk_m_p)
        spk_f = load_speaker_profile_embedding(spk_f_p)
        fe_cpu = TorchAcoustic165Core2Frontend(torch.device("cpu"))

        def _synth_and_align(
            specs: list[tuple[str, int, int, int]],
            f0_val: float,
            s_emb: np.ndarray,
        ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, list[tuple[int, int, str]]]:
            c108, xb, pm, p4, is_v, spans = _build_v121_sequence_inputs(
                specs, f0_val, feat32_mat, pose_bank, closure_bank, asp_bank, stop_meta,
            )
            m_hat = np.clip(
                s_i2t.run(["m33_norm"], {"cond_108": c108[None], "x_base_33": xb[None], "pin_mask_33": pm[None]})[0][0].astype(np.float32),
                -1.0, 1.0,
            )
            w24 = synthesize_tract2vox_m33_24k_session(
                s_t2v, nsf_cfg, m_hat, np.full(len(m_hat), f0_val, np.float32), is_v.astype(np.float32), s_emb, seed=20261212,
            )
            w16 = resample_poly(w24, 2, 3).astype(np.float32)
            f0_a, v_a = extract_m33_wide_f0_np(w16)
            nt = len(w16) // HOP_16K
            wt = torch.from_numpy(w16[: nt * HOP_16K][None])
            vt_c = torch.ones((1, nt), dtype=torch.bool)
            with torch.no_grad():
                ac_c, _ = fe_cpu(wt, vt_c)
                p4_c = compute_pitch_cues_torch(
                    wt,
                    torch.from_numpy(np.where(v_a[:nt], f0_a[:nt], f0_val).astype(np.float32)[None]),
                    torch.from_numpy(v_a[:nt].astype(bool)[None]),
                )
            lgs = run_vox2align_m33_session(s_v2a, ac_c.numpy().astype(np.float32), p4_c.numpy().astype(np.float32), lang="auto")["phone_frame_logits"]
            return m_hat, p4, w24, lgs, spans

        def _max_prob(lgs: np.ndarray, s0: int, s1: int, sym: str) -> float:
            sl = lgs[max(0, s0 - 1) : min(len(lgs), s1 + 2)].copy()
            sl[:, :2] = -1e9
            sl -= np.max(sl, axis=1, keepdims=True)
            prb = np.exp(sl) / np.sum(np.exp(sl), axis=1, keepdims=True)
            return float(np.max(prb[:, SYM2ID[sym]]))

        # 1. Core #61 vl6 (exact v1.2.1 3-phase for aspirated stops)
        vl6_specs = [
            ("apa", [("a", 0, 9, 0), ("p", 4, 2, 0), ("a", 0, 9, 0)], "p"),
            ("ap\u02b0a", [("a", 0, 9, 0), ("p\u02b0", 4, 1, 3), ("a", 0, 9, 0)], "p\u02b0"),
            ("ata", [("a", 0, 9, 0), ("t", 4, 2, 0), ("a", 0, 9, 0)], "t"),
            ("at\u02b0a", [("a", 0, 9, 0), ("t\u02b0", 4, 1, 3), ("a", 0, 9, 0)], "t\u02b0"),
            ("aka", [("a", 0, 9, 0), ("k", 4, 2, 0), ("a", 0, 9, 0)], "k"),
            ("ak\u02b0a", [("a", 0, 9, 0), ("k\u02b0", 4, 1, 3), ("a", 0, 9, 0)], "k\u02b0"),
        ]
        vl6_det: dict[str, float] = {}
        for lbl, sp, cs in vl6_specs:
            _, _, _, lgs, spans = _synth_and_align(sp, 135.0, spk_m)
            vl6_det[lbl] = round(_max_prob(lgs, spans[1][0], spans[1][1], cs), 4)

        # #pʰa Male & Female
        pha_init: dict[str, float] = {}
        for lbl, f0_v, s_e in (("male_135hz", 135.0, spk_m), ("female_210hz", 210.0, spk_f)):
            _, _, _, lgs, spans = _synth_and_align([("p\u02b0", 4, 1, 3), ("a", 0, 10, 0)], f0_v, s_e)
            pha_init[lbl] = round(_max_prob(lgs, spans[0][0], spans[0][1], "p\u02b0"), 4)

        # 2. 4-way voiced stop matrix (aba/ada/aɡa/oɡo/uɡu)
        vd_cases = (("a", "b"), ("a", "d"), ("a", "\u0261"), ("o", "\u0261"), ("u", "\u0261"))
        vd_matrix: dict[str, dict[str, float]] = {}
        for cond_lbl, f0_v, s_e in (
            ("male_125hz", 125.0, spk_m),
            ("male_165hz", 165.0, spk_m),
            ("female_125hz", 125.0, spk_f),
            ("female_210hz", 210.0, spk_f),
        ):
            row_m: dict[str, float] = {}
            for vs, cs in vd_cases:
                _, _, _, lgs, spans = _synth_and_align([(vs, 0, 9, 0), (cs, 4, 2, 0), (vs, 0, 9, 0)], f0_v, s_e)
                row_m[f"{vs}{cs}{vs}"] = round(_max_prob(lgs, spans[1][0], spans[1][1], cs), 4)
            row_m["g_mean"] = round(float(np.mean([row_m["a\u0261a"], row_m["o\u0261o"], row_m["u\u0261u"]])), 4)
            vd_matrix[cond_lbl] = row_m

        # 3. Defect A: Unaspirated affricates (atɕi, atʂa, atsa)
        unaff_live: dict[str, dict[str, Any]] = {}
        for lbl, sp, cs in (
            ("at\u0255i", [("a", 0, 8, 0), ("t\u0255", 3, 3, 0), ("i", 0, 9, 0)], "t\u0255"),
            ("at\u0282a", [("a", 0, 8, 0), ("t\u0282", 3, 3, 0), ("a", 0, 9, 0)], "t\u0282"),
            ("atsa", [("a", 0, 8, 0), ("ts", 3, 3, 0), ("a", 0, 9, 0)], "ts"),
        ):
            m_hat, p4, w24, lgs, spans = _synth_and_align(sp, 135.0, spk_m)
            phys = denormalize_m33(m_hat)
            ri = np.flatnonzero(p4[:, 1] > 0.5)
            spec_st = _measure_seg_spectral_stats(w24, int(ri[0]), int(ri[-1]) + 1)
            unaff_live[lbl] = {
                "p_target": round(_max_prob(lgs, spans[1][0], spans[1][1], cs), 4),
                "rel_pr_pa": round(float(np.mean(phys[ri, IDX["PR"]])), 1),
                **spec_st,
            }

        # 4. Aspirated affricates 3-phase (atɕʰi, atʂʰa, atsʰa)
        asp_aff_live: dict[str, dict[str, Any]] = {}
        for lbl, sp, cs in (
            ("at\u0255\u02b0i", [("a", 0, 8, 0), ("t\u0255\u02b0", 3, 2, 3), ("i", 0, 9, 0)], "t\u0255\u02b0"),
            ("at\u0282\u02b0a", [("a", 0, 8, 0), ("t\u0282\u02b0", 3, 2, 3), ("a", 0, 9, 0)], "t\u0282\u02b0"),
            ("ats\u02b0a", [("a", 0, 8, 0), ("ts\u02b0", 3, 2, 3), ("a", 0, 9, 0)], "ts\u02b0"),
        ):
            m_hat, p4, w24, lgs, spans = _synth_and_align(sp, 135.0, spk_m)
            phys = denormalize_m33(m_hat)
            ri = np.flatnonzero(p4[:, 1] > 0.5)
            ai = np.flatnonzero(p4[:, 2] > 0.5)
            spec_st = _measure_seg_spectral_stats(w24, int(ri[0]), int(ai[-1]) + 1)
            asp_aff_live[lbl] = {
                "p_target": round(_max_prob(lgs, spans[1][0], spans[1][1], cs), 4),
                "rel_pr_pa": round(float(np.mean(phys[ri, IDX["PR"]])), 1),
                "asp_pr_pa": round(float(np.mean(phys[ai, IDX["PR"]])), 1),
                **spec_st,
            }

        # 5. Defect B: tatʰa (male 135 Hz) — check tʰ vs tʂʰ confusion & acoustic COG
        m_th, p4_th, w24_th, lgs_th, spans_th = _synth_and_align(
            [("t", 3, 1, 0), ("a", 0, 7, 0), ("t\u02b0", 3, 1, 3), ("a", 0, 9, 0)], 135.0, spk_m,
        )
        s0_th, s1_th, _ = spans_th[2]
        th_burst_i = [t for t in range(s0_th, s1_th) if (p4_th[t, 1] > 0.5) or (p4_th[t, 2] > 0.5)]
        th_spec = _measure_seg_spectral_stats(w24_th, th_burst_i[0], th_burst_i[-1] + 1)
        tatha_live = {
            "p_th": round(_max_prob(lgs_th, s0_th, s1_th, "t\u02b0"), 4),
            "p_tsha_err": round(_max_prob(lgs_th, s0_th, s1_th, "t\u0282\u02b0"), 4),
            **th_spec,
        }

        # 6. Defect C: tɕy / tɕʰy / ɕy balance (male 135 Hz)
        jqx_y_live: dict[str, dict[str, Any]] = {}
        for lbl, sp, cs in (
            ("t\u0255y", [("t\u0255", 3, 3, 0), ("y", 0, 10, 0)], "t\u0255"),
            ("t\u0255\u02b0y", [("t\u0255\u02b0", 3, 2, 3), ("y", 0, 10, 0)], "t\u0255\u02b0"),
            ("\u0255y", [("\u0255", 0, 6, 0), ("y", 0, 10, 0)], "\u0255"),
        ):
            m_hat, p4, w24, lgs, spans = _synth_and_align(sp, 135.0, spk_m)
            phys = denormalize_m33(m_hat)
            c0, c1, _ = spans[0]
            active_i = [t for t in range(c0, c1) if p4[t, 0] < 0.5]
            spec_st = _measure_seg_spectral_stats(w24, active_i[0], active_i[-1] + 1)
            jqx_y_live[lbl] = {
                "p_target": round(_max_prob(lgs, c0, c1, cs), 4),
                "pr_pa": round(float(np.mean(phys[active_i, IDX["PR"]])), 1),
                **spec_st,
            }

        return {
            "skipped": False,
            "t2v_onnx": str(t2v_p),
            "v2a_onnx": str(v2a_p),
            "blind_vcv_vl6_mean": round(float(np.mean(list(vl6_det.values()))), 4),
            "vl6_detail": vl6_det,
            "pha_init": pha_init,
            "voiced_stop_matrix": vd_matrix,
            "unasp_aff_mean": round(float(np.mean([v["p_target"] for v in unaff_live.values()])), 4),
            "unasp_aff": unaff_live,
            "asp_aff_mean": round(float(np.mean([v["p_target"] for v in asp_aff_live.values()])), 4),
            "asp_aff": asp_aff_live,
            "tatha": tatha_live,
            "jqx_y": jqx_y_live,
        }
    except Exception as exc:
        return {"skipped": True, "error": repr(exc)}


def _write_v42_progress(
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
        "step_id": "v42_ipa2tract",
        "model_key": "ipa2tract_v42",
        "script": "train_ipa2tract_v42.py",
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


def main() -> None:
    assert_clean_isolation_v23()
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--teacher-cache-pt", type=Path, default=DEFAULT_TEACHER_CACHE_V23)
    ap.add_argument("--c23-cache-pt", type=Path, default=DEFAULT_C23_CONTRACT_CACHE)
    ap.add_argument("--relabels-pt", type=Path, default=DEFAULT_RELABELS_V23)
    ap.add_argument("--poses-json", type=Path, default=DEFAULT_V42_POSES_JSON)
    ap.add_argument("--ref-dyn-json", type=Path, default=DEFAULT_REF_DYN_JSON)
    ap.add_argument("--warmstart", type=Path, default=DEFAULT_WARMSTART)
    ap.add_argument("--area-ckpt", type=Path, default=AREA_CKPT)
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    ap.add_argument("--metrics-path", type=Path, default=DEFAULT_METRICS_PATH)
    ap.add_argument("--gate-json", type=Path, default=DEFAULT_GATE_JSON)
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--batch-size", type=int, default=96)
    ap.add_argument("--lr", type=float, default=6.0e-5)
    ap.add_argument("--min-lr", type=float, default=8.0e-6)
    ap.add_argument("--warmup-steps", type=int, default=200)
    ap.add_argument("--ema-decay", type=float, default=0.996)
    ap.add_argument("--eval-every", type=int, default=600)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--hif0-aug-prob", type=float, default=0.25)
    ap.add_argument("--seed", type=int, default=20261226)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    # Safety guard: NEVER allow writing directly into engine/model_bundle
    resolved_out = Path(args.out_dir).resolve()
    if ENGINE_DIR.resolve() in resolved_out.parents or resolved_out == ENGINE_DIR.resolve():
        raise RuntimeError(f"Refusing to write training outputs inside engine/: {resolved_out}")

    feat32_mat = build_vocab_feat32_matrix()
    stop_meta = _classify_vocab_meta_v22(feat32_mat)
    is_obs_lut, is_nas_lut, is_vow_lut, z_a_lut, z_b_lut = _build_zone_and_obs_luts_v23(stop_meta)
    v42_luts = _build_v42_class_luts(stop_meta)
    fortis_ids = {i for i, s in enumerate(ALIGN_M33_VOCAB) if "\u0348" in s}
    nn_table = _build_clean_feat32_neighbor_table(feat32_mat, fortis_ids, top_k=4)
    organ_mask_table = _build_vocab_organ_mask20_matrix()
    scarce_pids = frozenset(SYM2ID[s] for s in SCARCE_REF_SYMS if s in SYM2ID)

    if not args.poses_json.is_file():
        raise FileNotFoundError(f"Missing v4.2 isolated poses JSON: {args.poses_json}")
    if not args.warmstart.is_file():
        raise FileNotFoundError(f"Missing warmstart checkpoint: {args.warmstart}")
    pose_bank, closure_bank, asp_bank = _load_pose_bank_json(args.poses_json)
    ref_dynamic_bank = _load_ref_dynamic_bank(args.ref_dyn_json)

    teacher_p = args.teacher_cache_pt if args.teacher_cache_pt.is_file() else FALLBACK_TEACHER_CACHE_V22
    c23_p = args.c23_cache_pt if args.c23_cache_pt.is_file() else FALLBACK_C22_CONTRACT_CACHE
    if not teacher_p.is_file() or not c23_p.is_file():
        raise FileNotFoundError(f"Missing caches: teacher={teacher_p}, contract={c23_p}")

    out_dir = SMOKE_OUT_DIR if (args.smoke and Path(args.out_dir) == DEFAULT_OUT_DIR) else Path(args.out_dir)
    metrics_path = (SMOKE_OUT_DIR / "metrics.jsonl") if (args.smoke and Path(args.metrics_path) == DEFAULT_METRICS_PATH) else Path(args.metrics_path)
    gate_json = (SMOKE_OUT_DIR / "t2_v42_gate_report.json") if (args.smoke and Path(args.gate_json) == DEFAULT_GATE_JSON) else Path(args.gate_json)
    out_dir.mkdir(parents=True, exist_ok=True)
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    if metrics_path.is_file():
        metrics_path.unlink()
    if args.poses_json.resolve() != (out_dir / "canonical_m33_poses_narrow.json").resolve():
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

    t_load0 = time.perf_counter()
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
        print(f"[IPA2Tract-v4.2] Applied T1 soft relabels: tr={rel_tr_info}, va={rel_va_info}", flush=True)

    # Apply exact v1.2.1 1:1 subphase alignment (100% unasp aff -> BIT_RELEASE, 100% asp aff 3-phase, 85/15 asp plos)
    sub_tr_stats = _align_v42_subphases_inplace(tr_real, v42_luts, plos_2phase_prob=0.15, seed=args.seed + 7717)
    sub_va_stats = _align_v42_subphases_inplace(va_eval, v42_luts, plos_2phase_prob=0.0, seed=args.seed + 7719)
    print(f"[IPA2Tract-v4.2] Cache load + subphase align ({time.perf_counter() - t_load0:.1f}s): tr={sub_tr_stats}, va={sub_va_stats}", flush=True)

    synth_trill = _load_narrow_trill_clips(400 if args.smoke else 2400)
    tr_gold = [r for r in tr_real if r.get("source") == "timit"]
    tr_broad = sorted([r for r in tr_real if r.get("source") != "timit"], key=lambda x: int(x["n_frames"]))
    tr_tch = [r for r in tr_broad if np.any(r["phone_ids"][: int(r["n_frames"])] == TCH_ASP_PID)]
    unasp_aff_target_ids = np.array([TC_UNASP_PID, TR_UNASP_PID, TS_UNASP_PID], dtype=np.uint8)
    tr_unasp_aff = [r for r in tr_broad if np.any(np.isin(r["phone_ids"][: int(r["n_frames"])], unasp_aff_target_ids))]
    print(
        f"[IPA2Tract-v4.2] Pools: broad={len(tr_broad)}, gold={len(tr_gold)}, tch={len(tr_tch)}, "
        f"unasp_aff(tɕ/tʂ/ts)={len(tr_unasp_aff)}, trill={len(synth_trill)}, val={len(va_eval)}",
        flush=True,
    )
    del tr_real

    area_proxy = Tract2AreaProxyM33(in_dim=20, hidden=384, blocks=5).to(device).eval()
    area_proxy.load_state_dict(_extract_sd(torch.load(str(args.area_ckpt), map_location="cpu", weights_only=False)), strict=True)
    area_proxy.requires_grad_(False)

    model = IPA2TractM33(cond_dim=COND_DIM_V23, hidden=256, blocks=6, heads=4, conv_k=15, dropout=0.06).to(device)
    ck_w = torch.load(str(args.warmstart), map_location="cpu", weights_only=False)
    model.load_state_dict(_extract_sd(ck_w), strict=True)
    ema_model = copy.deepcopy(model).eval()
    ema_model.requires_grad_(False)
    ref_model = copy.deepcopy(ema_model).eval()
    ref_model.requires_grad_(False)
    for mod in (model, ema_model, ref_model):
        for sub_m in mod.modules():
            if isinstance(sub_m, nn.GRU):
                sub_m.flatten_parameters()

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4, fused=(device.type == "cuda"))

    ch_w = torch.ones(33, device=device, dtype=torch.float32)
    for k in ("TTX", "TTY", "TBX", "TBY", "TCX", "TCY", "LP", "LD", "VO", "VS", "PR", "RA", "DP", "ASP_G", "SKEW", "CA"):
        if k in IDX:
            ch_w[IDX[k]] = 1.50
    ch_w = (ch_w / ch_w.mean()).view(1, 1, 33)
    ch_w_tract, ch_w_src = ch_w[..., :20], ch_w[..., 20:]

    stop_src_cols = torch.tensor([IDX["PR"], IDX["RA"], IDX["ASP_G"], IDX["ASP_TILT"]], device=device, dtype=torch.long)
    active_oral_8_t = torch.tensor(ACTIVE_ORAL_8_INDICES, device=device, dtype=torch.long)
    dorsal_pos_t = torch.tensor(DORSAL_POS_INDICES, device=device, dtype=torch.long)

    pr_col, xb_col, xt_col, ca_col, ra_col, asp_g_col = (
        IDX["PR"], IDX["XB"], IDX["XT"], IDX["CA"], IDX["RA"], IDX["ASP_G"],
    )
    ttx_col, tty_col, tbx_col = IDX["TTX"], IDX["TTY"], IDX["TBX"]

    collate_ctx = {
        "feat32_mat": feat32_mat, "pose_bank": pose_bank, "closure_bank": closure_bank, "asp_bank": asp_bank,
        "nn_table": nn_table, "ref_dynamic_bank": ref_dynamic_bank, "organ_mask_table": organ_mask_table,
        "is_obs_lut": is_obs_lut, "is_nas_lut": is_nas_lut, "is_vow_lut": is_vow_lut,
        "z_a_lut": z_a_lut, "z_b_lut": z_b_lut, "scarce_pids": scarce_pids,
        "hif0_aug_prob": args.hif0_aug_prob,
        "is_unasp_aff_lut": v42_luts["is_unasp_aff"],
        "is_asp_plos_lut": v42_luts["is_asp_plos"],
        "is_asp_aff_nontch_lut": v42_luts["is_asp_aff_nontch"],
        "is_unasp_plos_lut": v42_luts["is_unasp_plos"],
    }

    def _compute_v42_loss(xh: torch.Tensor, b: dict[str, torch.Tensor]) -> tuple[torch.Tensor, dict[str, float]]:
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

        is_unasp_aff = b["is_unasp_aff"].float().unsqueeze(-1)
        is_asp_plos = b["is_asp_plos"].float().unsqueeze(-1)
        is_asp_aff_nontch = b["is_asp_aff_nontch"].float().unsqueeze(-1)
        is_unasp_plos = b["is_unasp_plos"].float().unsqueeze(-1)
        is_tch = b["is_tch"].float().unsqueeze(-1)
        is_tc = b["is_tc"].float().unsqueeze(-1)
        is_tr = b["is_tr"].float().unsqueeze(-1)
        is_x_fric = b["is_x_fric"].float().unsqueeze(-1)
        is_th = b["is_th"].float().unsqueeze(-1)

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
        has_phon = ((cond_in[..., 0:1] < 0.5) & ((cond_in[..., 1:2] + cond_in[..., 2:3]) > 0.25)).float()
        unpin_pr = (pm[..., pr_col : pr_col + 1] < 0.1).float()
        unpin_tract = (pm[..., ttx_col : ttx_col + 1] < 0.1).float() * (pm[..., tty_col : tty_col + 1] < 0.1).float()

        # Frame weights: boost stops (+0.65) and unaspirated affricate releases (1.8x total!)
        unaff_rel_m = is_unasp_aff * (is_rel > 0.5).float() * valid_stop_m * vm3
        frame_w_tract = ((1.0 + 0.65 * is_stop_f) * (1.0 + 0.80 * unaff_rel_m)) * valid_stop_m
        frame_w_src = (1.0 + 0.65 * is_stop_f) * valid_stop_m

        rel_b = is_rel > 0.5
        first_rel = torch.zeros_like(rel_b)
        first_rel[:, 0] = rel_b[:, 0]
        if rel_b.shape[1] > 1:
            first_rel[:, 1:] = rel_b[:, 1:] & (~rel_b[:, :-1])

        # Detect f_last_rel (final release frame right before a voiced vowel, protects /tɕy/ smooth vowel transition!)
        rel_unv = (is_rel[..., 0] > 0.5) & (is_v_ph[..., 0] < 0.5)
        next_v_rel = torch.zeros_like(rel_unv)
        next_not_rel = torch.ones_like(rel_unv)
        if xh_f.shape[1] > 1:
            next_v_rel[:, :-1] = is_v_ph[:, 1:, 0] > 0.5
            next_not_rel[:, :-1] = ~rel_unv[:, 1:]
        f_last_rel = (rel_unv & next_not_rel & next_v_rel).float().unsqueeze(-1)
        # Keep non-final release frames (or single-frame releases via first_rel) for tight frication geometry
        rel_core_f = ((rel_b & (~(f_last_rel > 0.5))) | (first_rel & rel_b)).float()

        first_burst_b = torch.zeros_like(rel_b)
        if xh_f.shape[1] > 1:
            first_burst_b[:, 1:] = (((is_rel[:, 1:] + is_asp[:, 1:]) > 0.5) & (is_cl[:, :-1] > 0.5))

        is_asp_unv = (is_asp[..., 0] > 0.5) & (is_v_ph[..., 0] < 0.5)
        next_voiced = torch.zeros_like(is_asp_unv)
        next_not_asp = torch.ones_like(is_asp_unv)
        if xh_f.shape[1] > 1:
            next_voiced[:, :-1] = is_v_ph[:, 1:, 0] > 0.5
            next_not_asp[:, :-1] = ~is_asp_unv[:, 1:]
        f_last_asp = (is_asp_unv & next_not_asp & next_voiced).float().unsqueeze(-1)
        is_asp_phon = (cond_in[..., 18:19] >= 0.5)

        # Strictly exclude f_last_asp from asp_core (protects natural VOT voicing ramp)
        asp_core_strict = has_phon * (1.0 - is_v_ph) * (is_asp > 0.5).float() * (1.0 - f_last_asp) * valid_stop_m * vm3 * src_keep
        asp_core_m = (
            has_phon * (1.0 - is_v_ph)
            * (((is_asp > 0.5) | (first_rel & is_asp_phon)).float())
            * (1.0 - f_last_asp) * valid_stop_m * vm3 * src_keep
        )

        # Voiceless RA gating mask (Run 2 zero-regression)
        core_unv_sub = ((is_cl > 0.5) | first_rel | (asp_core_m > 0.5)).float()
        unv_cons_m = (
            has_phon * (1.0 - is_v_ph)
            * torch.maximum((xt[..., ra_col : ra_col + 1] < 0.12).float(), core_unv_sub)
            * (1.0 - f_last_asp) * valid_stop_m * vm3 * src_keep
        )
        teacher_ra_leak = has_phon * (1.0 - is_v_ph) * core_unv_sub * (xt[..., ra_col : ra_col + 1] > 0.0).float() * valid_stop_m * vm3 * src_keep

        # Class-specific active masks for v4.2 defects A, B, C
        unaff_rel_src_m = unaff_rel_m * unpin_pr * src_keep
        asp_plos_rel_m = is_asp_plos * (is_rel > 0.5).float() * valid_stop_m * vm3 * unpin_tract
        asp_plos_asp_m = is_asp_plos * (is_asp > 0.5).float() * (1.0 - (is_cl > 0.5).float()) * valid_stop_m * vm3 * unpin_tract
        th_rel_m = is_th * (is_rel > 0.5).float() * valid_stop_m * vm3 * unpin_tract
        th_asp_m = is_th * (is_asp > 0.5).float() * (1.0 - (is_cl > 0.5).float()) * valid_stop_m * vm3 * unpin_tract
        asp_obstr_burst_m = (
            (is_asp_plos + is_asp_aff_nontch).clamp_max(1.0)
            * (((is_rel + is_asp) > 0.5).float())
            * unpin_pr * valid_stop_m * vm3 * src_keep
        )
        asp_plos_core_m = is_asp_plos * asp_core_strict * unpin_pr
        asp_aff_core_m = is_asp_aff_nontch * asp_core_strict * unpin_pr
        tch_rel_m = is_tch * (is_rel > 0.5).float() * valid_stop_m * vm3 * unpin_pr * src_keep
        tch_asp_m = is_tch * asp_core_strict * unpin_pr
        x_fric_m = is_x_fric * valid_stop_m * vm3 * unpin_pr * src_keep

        # Anti-conflict target alignment so l_pos_tract / l_pos_src / l_c23_guide / l_stop_src
        # NEVER fight our v4.2 aerodynamic or coronal-opening hinges!
        xt_eff = xt.clone()
        # Tract target clamping for tʰ rapid coronal opening, tɕ/tɕʰ/ɕ alveolo-palatal cavity, tʂ retroflex TTY
        xt_eff[..., tty_col : tty_col + 1] = torch.where(
            th_rel_m > 0.5, torch.minimum(xt_eff[..., tty_col : tty_col + 1], torch.full_like(xt_eff[..., tty_col : tty_col + 1], TH_REL_TTY_MAX)),
            xt_eff[..., tty_col : tty_col + 1],
        )
        xt_eff[..., ttx_col : ttx_col + 1] = torch.where(
            th_asp_m > 0.5, torch.minimum(xt_eff[..., ttx_col : ttx_col + 1], torch.full_like(xt_eff[..., ttx_col : ttx_col + 1], TH_ASP_TTX_MAX)),
            xt_eff[..., ttx_col : ttx_col + 1],
        )
        xt_eff[..., tty_col : tty_col + 1] = torch.where(
            th_asp_m > 0.5, torch.minimum(xt_eff[..., tty_col : tty_col + 1], torch.full_like(xt_eff[..., tty_col : tty_col + 1], TH_ASP_TTY_MAX)),
            xt_eff[..., tty_col : tty_col + 1],
        )
        alvpal_m = ((is_tc * (is_rel > 0.5).float()) + (is_tch * (is_rel > 0.5).float()) + is_x_fric).clamp_max(1.0) * valid_stop_m * vm3 * unpin_tract
        xt_eff[..., ttx_col : ttx_col + 1] = torch.where(
            alvpal_m > 0.5, torch.minimum(xt_eff[..., ttx_col : ttx_col + 1], torch.full_like(xt_eff[..., ttx_col : ttx_col + 1], ALVPAL_TTX_MAX)),
            xt_eff[..., ttx_col : ttx_col + 1],
        )
        xt_eff[..., tbx_col : tbx_col + 1] = torch.where(
            alvpal_m > 0.5, torch.maximum(xt_eff[..., tbx_col : tbx_col + 1], torch.full_like(xt_eff[..., tbx_col : tbx_col + 1], ALVPAL_TBX_MIN)),
            xt_eff[..., tbx_col : tbx_col + 1],
        )
        xt_eff[..., tty_col : tty_col + 1] = torch.where(
            (is_x_fric * valid_stop_m * vm3 * unpin_tract) > 0.5,
            torch.minimum(xt_eff[..., tty_col : tty_col + 1], torch.full_like(xt_eff[..., tty_col : tty_col + 1], X_FRIC_TTY_MAX)),
            xt_eff[..., tty_col : tty_col + 1],
        )
        xt_eff[..., tty_col : tty_col + 1] = torch.where(
            (is_tr * (is_rel > 0.5).float() * valid_stop_m * vm3 * unpin_tract) > 0.5,
            torch.maximum(xt_eff[..., tty_col : tty_col + 1], torch.full_like(xt_eff[..., tty_col : tty_col + 1], TR_REL_TTY_MIN)),
            xt_eff[..., tty_col : tty_col + 1],
        )

        # Source target clamping for Defect A/B/C bands
        xt_eff[..., pr_col : pr_col + 1] = torch.where(unaff_rel_src_m > 0.5, xt_eff[..., pr_col : pr_col + 1].clamp(UNAFF_PR_MIN, UNAFF_PR_MAX), xt_eff[..., pr_col : pr_col + 1])
        xt_eff[..., xb_col : xb_col + 1] = torch.where(unaff_rel_src_m > 0.5, xt_eff[..., xb_col : xb_col + 1].clamp_min(UNAFF_XB_MIN), xt_eff[..., xb_col : xb_col + 1])
        xt_eff[..., ca_col : ca_col + 1] = torch.where(unaff_rel_src_m > 0.5, xt_eff[..., ca_col : ca_col + 1].clamp_min(UNAFF_CA_MIN), xt_eff[..., ca_col : ca_col + 1])
        xt_eff[..., asp_g_col : asp_g_col + 1] = torch.where(unaff_rel_src_m > 0.5, xt_eff[..., asp_g_col : asp_g_col + 1].clamp(UNAFF_ASPG_MIN, UNAFF_ASPG_MAX), xt_eff[..., asp_g_col : asp_g_col + 1])

        xt_eff[..., pr_col : pr_col + 1] = torch.where(asp_obstr_burst_m > 0.5, xt_eff[..., pr_col : pr_col + 1].clamp(ASP_OBSTR_PR_MIN, ASP_OBSTR_PR_MAX), xt_eff[..., pr_col : pr_col + 1])
        xt_eff[..., asp_g_col : asp_g_col + 1] = torch.where(asp_plos_core_m > 0.5, xt_eff[..., asp_g_col : asp_g_col + 1].clamp(ASP_PLOS_ASPG_MIN, ASP_PLOS_ASPG_MAX), xt_eff[..., asp_g_col : asp_g_col + 1])
        xt_eff[..., asp_g_col : asp_g_col + 1] = torch.where(asp_aff_core_m > 0.5, xt_eff[..., asp_g_col : asp_g_col + 1].clamp(ASP_AFF_ASPG_MIN, ASP_AFF_ASPG_MAX), xt_eff[..., asp_g_col : asp_g_col + 1])

        xt_eff[..., pr_col : pr_col + 1] = torch.where(tch_rel_m > 0.5, xt_eff[..., pr_col : pr_col + 1].clamp(TCH_REL_PR_MIN, TCH_REL_PR_MAX), xt_eff[..., pr_col : pr_col + 1])
        xt_eff[..., asp_g_col : asp_g_col + 1] = torch.where(tch_rel_m > 0.5, xt_eff[..., asp_g_col : asp_g_col + 1].clamp_max(TCH_REL_ASPG_MAX), xt_eff[..., asp_g_col : asp_g_col + 1])
        xt_eff[..., ca_col : ca_col + 1] = torch.where(tch_rel_m > 0.5, xt_eff[..., ca_col : ca_col + 1].clamp_max(TCH_REL_CA_MAX), xt_eff[..., ca_col : ca_col + 1])

        xt_eff[..., pr_col : pr_col + 1] = torch.where(tch_asp_m > 0.5, xt_eff[..., pr_col : pr_col + 1].clamp(TCH_ASP_PR_MIN, TCH_ASP_PR_MAX), xt_eff[..., pr_col : pr_col + 1])
        xt_eff[..., asp_g_col : asp_g_col + 1] = torch.where(tch_asp_m > 0.5, xt_eff[..., asp_g_col : asp_g_col + 1].clamp(TCH_ASP_ASPG_MIN, TCH_ASP_ASPG_MAX), xt_eff[..., asp_g_col : asp_g_col + 1])
        xt_eff[..., ca_col : ca_col + 1] = torch.where(tch_asp_m > 0.5, xt_eff[..., ca_col : ca_col + 1].clamp_max(TCH_ASP_CA_MAX), xt_eff[..., ca_col : ca_col + 1])

        xt_eff[..., pr_col : pr_col + 1] = torch.where(x_fric_m > 0.5, xt_eff[..., pr_col : pr_col + 1].clamp(X_FRIC_PR_MIN, X_FRIC_PR_MAX), xt_eff[..., pr_col : pr_col + 1])

        # Position losses (tract + source)
        tract_diff = F.smooth_l1_loss(xh_f[..., :20], xt_eff[..., :20], beta=0.05, reduction="none") * ch_w_tract * frame_w_tract * tract_active
        weak_ng_4 = (1.0 - weak_ng).unsqueeze(-1)
        tract_mask = torch.ones_like(tract_diff)
        tract_mask.index_copy_(-1, dorsal_pos_t, weak_ng_4.expand(-1, -1, len(DORSAL_POS_INDICES)))
        l_pos_tract = (tract_diff * tract_mask).sum() / (tract_active.sum() * 20.0).clamp_min(1.0)

        src_diff = F.smooth_l1_loss(xh_f[..., 20:], xt_eff[..., 20:], beta=0.05, reduction="none") * ch_w_src * frame_w_src * src_active
        src_mask = torch.ones_like(src_diff)
        src_mask[..., ra_col - 20] = 1.0 - teacher_ra_leak[..., 0]
        l_pos_src = (src_diff * src_mask).sum() / (src_active.sum() * 13.0).clamp_min(1.0)
        l_pos = (20.0 * l_pos_tract + 13.0 * l_pos_src) / 33.0

        # Active oral 8D guide (mask out tʰ rel/asp & alvpal override frames so Student_v23 drag never fights v4.2)
        c23_guide_tgt = b["c23_m33"].float()
        cons_m = (
            has_phon * (cond_in[..., 1:2] < 0.5).float() * valid_stop_m * vm3 * has_c23
            * (1.0 - weak_ng).unsqueeze(-1)
            * (1.0 - ((th_rel_m + th_asp_m + alvpal_m).clamp_max(1.0)))
        )
        l_c23_guide = (
            F.smooth_l1_loss(xh_f.index_select(-1, active_oral_8_t), c23_guide_tgt.index_select(-1, active_oral_8_t), beta=0.05, reduction="none")
            * cons_m
        ).sum() / (cons_m.sum().clamp_min(1.0) * len(ACTIVE_ORAL_8_INDICES))

        # Velocity & acceleration (relax src13 on BOTH cl->rel & cl->asp voiceless bursts; relax tʰ opening tract vel by 50%)
        if xh_f.shape[1] >= 2:
            v1_base = (vm[:, 1:] * vm[:, :-1]).unsqueeze(-1) * (valid_stop_m[:, 1:] * valid_stop_m[:, :-1])
            unv_burst_step = (
                (is_cl[:, :-1] > 0.5) & (((is_rel[:, 1:] + is_asp[:, 1:]) > 0.5)) & (is_v_ph[:, 1:] < 0.5)
            ).float()
            src_relax1 = 1.0 - 0.80 * unv_burst_step
            th_open_step = (
                (is_th[:, 1:] > 0.5) & (((is_rel[:, 1:] + is_asp[:, 1:]) > 0.5))
            ).float()
            tract_relax1 = 1.0 - 0.50 * th_open_step
            nw1 = torch.maximum(nasal_bnd_w[:, 1:], nasal_bnd_w[:, :-1]).unsqueeze(-1)
            l_vel_t = (F.smooth_l1_loss(xh_f[:, 1:, :20] - xh_f[:, :-1, :20], xt_eff[:, 1:, :20] - xt_eff[:, :-1, :20], beta=0.03, reduction="none") * v1_base * nw1 * tract_relax1).sum() / ((v1_base * nw1 * tract_relax1).sum().clamp_min(1.0) * 20.0)
            l_vel_s = (F.smooth_l1_loss(xh_f[:, 1:, 20:] - xh_f[:, :-1, 20:], xt_eff[:, 1:, 20:] - xt_eff[:, :-1, 20:], beta=0.03, reduction="none") * v1_base * src_keep * src_relax1).sum() / ((v1_base * src_keep * src_relax1).sum().clamp_min(1.0) * 13.0)
            l_vel = (20.0 * l_vel_t + 13.0 * l_vel_s) / 33.0
            nas_trans_m = (nw1.squeeze(-1) > 1.5).float() * v1_base.squeeze(-1)
            step_norm = torch.sqrt(((xh_f[:, 1:, :20] - xh_f[:, :-1, :20]) ** 2).sum(dim=-1) + 1e-8)
            l_nasal_jump = (F.relu(step_norm - 0.24).square() * nas_trans_m).sum() / nas_trans_m.sum().clamp_min(1.0)
        else:
            l_vel = l_pos.new_zeros(())
            l_nasal_jump = l_pos.new_zeros(())

        if xh_f.shape[1] >= 3:
            v2_base = (vm[:, 2:] * vm[:, 1:-1] * vm[:, :-2]).unsqueeze(-1) * (valid_stop_m[:, 2:] * valid_stop_m[:, 1:-1] * valid_stop_m[:, :-2])
            unv_burst_acc = (
                ((is_cl[:, :-2] > 0.5) & (((is_rel[:, 1:-1] + is_asp[:, 1:-1]) > 0.5)) & (is_v_ph[:, 1:-1] < 0.5))
                | ((is_cl[:, 1:-1] > 0.5) & (((is_rel[:, 2:] + is_asp[:, 2:]) > 0.5)) & (is_v_ph[:, 2:] < 0.5))
            ).float()
            src_relax2 = 1.0 - 0.80 * unv_burst_acc
            th_open_acc = (
                ((is_th[:, 1:-1] > 0.5) & (((is_rel[:, 1:-1] + is_asp[:, 1:-1]) > 0.5)))
                | ((is_th[:, 2:] > 0.5) & (((is_rel[:, 2:] + is_asp[:, 2:]) > 0.5)))
            ).float()
            tract_relax2 = 1.0 - 0.50 * th_open_acc
            nw2 = torch.maximum(nasal_bnd_w[:, 2:], torch.maximum(nasal_bnd_w[:, 1:-1], nasal_bnd_w[:, :-2])).unsqueeze(-1)
            ah = xh_f[:, 2:] - 2.0 * xh_f[:, 1:-1] + xh_f[:, :-2]
            at = xt_eff[:, 2:] - 2.0 * xt_eff[:, 1:-1] + xt_eff[:, :-2]
            l_acc_t = (F.smooth_l1_loss(ah[..., :20], at[..., :20], beta=0.03, reduction="none") * v2_base * nw2 * tract_relax2).sum() / ((v2_base * nw2 * tract_relax2).sum().clamp_min(1.0) * 20.0)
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

        # Physical area losses (using zone-specific za/zb LUT -> a_or)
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
        z_oh = F.one_hot(z_cl, num_classes=6).float()
        az_t_eff = torch.where(z_oh * cl_oral_m.unsqueeze(-1) > 0.5, az_t.clamp_max(0.020), az_t)
        # Clamp primary zone area target UP on aspirated plosive rel/asp so l_area never fights l_plos_asp_open!
        az_t_eff = torch.where(z_oh * asp_plos_rel_m > 0.5, az_t_eff.clamp_min(0.14), az_t_eff)
        az_t_eff = torch.where(z_oh * asp_plos_asp_m > 0.5, az_t_eff.clamp_min(0.38), az_t_eff)
        # Clamp primary zone area target DOWN on non-final unaspirated affricate rel (protects smooth /y/ vowel onset!)
        az_t_eff = torch.where(z_oh * (unaff_rel_m * rel_core_f) > 0.5, az_t_eff.clamp_max(0.17), az_t_eff)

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

        # Stop source loss using anti-conflict xt_eff
        st_src_w = torch.ones((xt.shape[0], xt.shape[1], 4), device=device, dtype=torch.float32) * (is_stop_f * vm3 * src_keep)
        st_src_w[..., 1] = st_src_w[..., 1] * (1.0 - teacher_ra_leak[..., 0])
        l_stop_src = (
            F.smooth_l1_loss(xh_f.index_select(-1, stop_src_cols), xt_eff.index_select(-1, stop_src_cols), beta=0.04, reduction="none")
            * st_src_w
        ).sum() / st_src_w.sum().clamp_min(1.0)

        # === v4.2 DEFECT A: Unaspirated Affricate Release (tɕ / tʂ / ts / tʃ) ===
        a_or_3 = a_or.unsqueeze(-1)
        l_unasp_aff_src = (
            (
                1.40 * F.relu(UNAFF_PR_MIN - xh_f[..., pr_col : pr_col + 1]).square()
                + 0.70 * F.relu(xh_f[..., pr_col : pr_col + 1] - UNAFF_PR_MAX).square()
                + 0.65 * F.relu(UNAFF_XB_MIN - xh_f[..., xb_col : xb_col + 1]).square()
                + 0.65 * F.relu(UNAFF_CA_MIN - xh_f[..., ca_col : ca_col + 1]).square()
                + 0.50 * F.relu(UNAFF_ASPG_MIN - xh_f[..., asp_g_col : asp_g_col + 1]).square()
                + 0.50 * F.relu(xh_f[..., asp_g_col : asp_g_col + 1] - UNAFF_ASPG_MAX).square()
            ) * unaff_rel_src_m
        ).sum() / unaff_rel_src_m.sum().clamp_min(1.0)

        unaff_rel_geom_m = unaff_rel_m * rel_core_f * unpin_tract
        tc_rel_m = is_tc * (is_rel > 0.5).float() * valid_stop_m * vm3 * unpin_tract
        tr_rel_m = is_tr * rel_core_f * valid_stop_m * vm3 * unpin_tract
        asp_aff_rel_geom_m = is_asp_aff_nontch * rel_core_f * valid_stop_m * vm3 * unpin_tract
        l_unasp_aff_geom = (
            (F.relu(a_or_3 - 0.17).square() * unaff_rel_geom_m).sum() / unaff_rel_geom_m.sum().clamp_min(1.0)
            + 0.55 * (F.relu(a_or_3 - 0.18).square() * asp_aff_rel_geom_m).sum() / asp_aff_rel_geom_m.sum().clamp_min(1.0)
            + 0.45 * (
                (
                    F.relu(xh_f[..., ttx_col : ttx_col + 1] - ALVPAL_TTX_MAX).square()
                    + F.relu(ALVPAL_TBX_MIN - xh_f[..., tbx_col : tbx_col + 1]).square()
                ) * tc_rel_m
            ).sum() / tc_rel_m.sum().clamp_min(1.0)
            + 0.80 * (F.relu(TR_REL_TTY_MIN - xh_f[..., tty_col : tty_col + 1]).square() * tr_rel_m).sum() / tr_rel_m.sum().clamp_min(1.0)
        )
        l_unasp_aff_rel = l_unasp_aff_src + l_unasp_aff_geom

        # === v4.2 DEFECT B: Natural Plosive/Affricate Aerodynamics & Rapid Plosive Opening ===
        # 1) Quiet voiceless closures (PR <= 820 Pa, ASP_G <= 0.035)
        unv_cl_pr_m = has_phon * (1.0 - is_v_ph) * (is_cl > 0.5).float() * unpin_pr * vm3 * src_keep
        l_unv_cl_pr = (
            (
                F.relu(xh_f[..., pr_col : pr_col + 1] - UNV_CL_PR_MAX_V42).square()
                + 0.65 * F.relu(xh_f[..., asp_g_col : asp_g_col + 1] - UNV_CL_ASPG_MAX_NORM).square()
            ) * unv_cl_pr_m
        ).sum() / unv_cl_pr_m.sum().clamp_min(1.0)

        # 2) Unaspirated PLOSIVE release PR cap (<= 890 Pa; STRICTLY p/t/k ONLY, NEVER affricates!)
        unv_unasp_plos_rel = is_unasp_plos * (is_rel > 0.5).float() * unpin_pr * valid_stop_m * vm3 * src_keep
        l_unasp_plos_pr_cap = (
            F.relu(xh_f[..., pr_col : pr_col + 1] - UNV_UNASP_PLOS_PR_MAX_V42).square() * unv_unasp_plos_rel
        ).sum() / unv_unasp_plos_rel.sum().clamp_min(1.0)

        # 3) Aspirated plosives & non-tɕʰ aspirated affricates PR band [1070, 1220] Pa (2x weight on burst onset)
        asp_burst_w = asp_obstr_burst_m * (1.0 + 1.0 * first_burst_b.float())
        l_asp_pr_band = (
            (
                1.30 * F.relu(ASP_OBSTR_PR_MIN - xh_f[..., pr_col : pr_col + 1]).square()
                + 0.80 * F.relu(xh_f[..., pr_col : pr_col + 1] - ASP_OBSTR_PR_MAX).square()
            ) * asp_burst_w
        ).sum() / asp_burst_w.sum().clamp_min(1.0)

        # 4) Natural ASP_G bands on asp_core (strictly excluding f_last_asp):
        #    plosives [0.13, 0.22], non-tɕʰ aspirated affricates [0.16, 0.28]
        l_asp_g_band = (
            (
                (
                    F.relu(ASP_PLOS_ASPG_MIN - xh_f[..., asp_g_col : asp_g_col + 1]).square()
                    + 0.80 * F.relu(xh_f[..., asp_g_col : asp_g_col + 1] - ASP_PLOS_ASPG_MAX).square()
                ) * asp_plos_core_m
            ).sum() / asp_plos_core_m.sum().clamp_min(1.0)
            + (
                (
                    F.relu(ASP_AFF_ASPG_MIN - xh_f[..., asp_g_col : asp_g_col + 1]).square()
                    + 0.60 * F.relu(xh_f[..., asp_g_col : asp_g_col + 1] - ASP_AFF_ASPG_MAX).square()
                ) * asp_aff_core_m
            ).sum() / asp_aff_core_m.sum().clamp_min(1.0)
        )

        # 5) Rapid plosive tract opening (2x weight on first aspiration frame; eliminates tʰ 60 ms drag!)
        first_asp_b = torch.zeros_like(rel_b)
        if xh_f.shape[1] > 1:
            first_asp_b[:, 1:] = (is_asp[:, 1:] > 0.5) & (is_asp[:, :-1] <= 0.5)
        asp_open_w = asp_plos_asp_m * (1.0 + 1.0 * first_asp_b.float())
        th_asp_open_w = th_asp_m * (1.0 + 1.0 * first_asp_b.float())
        l_plos_asp_open = (
            0.80 * (F.relu(0.14 - a_or_3).square() * asp_plos_rel_m).sum() / asp_plos_rel_m.sum().clamp_min(1.0)
            + 1.30 * (F.relu(0.36 - a_or_3).square() * asp_open_w).sum() / asp_open_w.sum().clamp_min(1.0)
            + 0.90 * (F.relu(xh_f[..., tty_col : tty_col + 1] - TH_REL_TTY_MAX).square() * th_rel_m).sum() / th_rel_m.sum().clamp_min(1.0)
            + 1.40 * (
                (
                    F.relu(xh_f[..., ttx_col : ttx_col + 1] - TH_ASP_TTX_MAX).square()
                    + F.relu(xh_f[..., tty_col : tty_col + 1] - TH_ASP_TTY_MAX).square()
                ) * th_asp_open_w
            ).sum() / th_asp_open_w.sum().clamp_min(1.0)
        )

        # === v4.2 DEFECT C: tɕʰ 3-Phase & ɕ Loudness/Cavity Balance ===
        tch_rel_geom_m = is_tch * (is_rel > 0.5).float() * valid_stop_m * vm3 * unpin_tract
        l_tch_3phase = (
            (
                (
                    1.30 * F.relu(TCH_REL_PR_MIN - xh_f[..., pr_col : pr_col + 1]).square()
                    + 0.90 * F.relu(xh_f[..., pr_col : pr_col + 1] - TCH_REL_PR_MAX).square()
                    + 0.80 * F.relu(xh_f[..., asp_g_col : asp_g_col + 1] - TCH_REL_ASPG_MAX).square()
                    + 0.70 * F.relu(xh_f[..., ca_col : ca_col + 1] - TCH_REL_CA_MAX).square()
                ) * tch_rel_m
            ).sum() / tch_rel_m.sum().clamp_min(1.0)
            + (
                (
                    0.80 * F.relu(0.08 - a_or_3).square()
                    + 0.80 * F.relu(a_or_3 - 0.18).square()
                    + 0.55 * F.relu(xh_f[..., ttx_col : ttx_col + 1] - ALVPAL_TTX_MAX).square()
                    + 0.55 * F.relu(ALVPAL_TBX_MIN - xh_f[..., tbx_col : tbx_col + 1]).square()
                ) * tch_rel_geom_m
            ).sum() / tch_rel_geom_m.sum().clamp_min(1.0)
            + (
                (
                    1.20 * F.relu(TCH_ASP_PR_MIN - xh_f[..., pr_col : pr_col + 1]).square()
                    + 0.90 * F.relu(xh_f[..., pr_col : pr_col + 1] - TCH_ASP_PR_MAX).square()
                    + 1.00 * F.relu(TCH_ASP_ASPG_MIN - xh_f[..., asp_g_col : asp_g_col + 1]).square()
                    + 0.80 * F.relu(xh_f[..., asp_g_col : asp_g_col + 1] - TCH_ASP_ASPG_MAX).square()
                    + 0.70 * F.relu(xh_f[..., ca_col : ca_col + 1] - TCH_ASP_CA_MAX).square()
                ) * tch_asp_m
            ).sum() / tch_asp_m.sum().clamp_min(1.0)
        )

        x_fric_geom_m = is_x_fric * valid_stop_m * vm3 * unpin_tract
        l_x_fric_bal = (
            (
                (
                    1.20 * F.relu(xh_f[..., pr_col : pr_col + 1] - X_FRIC_PR_MAX).square()
                    + 0.60 * F.relu(X_FRIC_PR_MIN - xh_f[..., pr_col : pr_col + 1]).square()
                ) * x_fric_m
            ).sum() / x_fric_m.sum().clamp_min(1.0)
            + (
                (
                    0.70 * F.relu(xh_f[..., tty_col : tty_col + 1] - X_FRIC_TTY_MAX).square()
                    + 0.50 * F.relu(xh_f[..., ttx_col : ttx_col + 1] - ALVPAL_TTX_MAX).square()
                    + 0.50 * F.relu(ALVPAL_TBX_MIN - xh_f[..., tbx_col : tbx_col + 1]).square()
                ) * x_fric_geom_m
            ).sum() / x_fric_geom_m.sum().clamp_min(1.0)
        )

        # Voiceless RA suppression (tightened thresholds -> gate3 <= -0.03 with generous margin!)
        ra_thresh = torch.where(
            is_cl > 0.5, UNV_CL_RA_MAX,
            torch.where(first_rel, UNV_FIRST_REL_RA_MAX_V42, torch.where(asp_core_m > 0.5, UNV_ASP_CORE_RA_MAX_V42, -0.03)),
        )
        l_unv_leak = (F.relu(xh_f[..., ra_col : ra_col + 1] - ra_thresh).square() * unv_cons_m).sum() / unv_cons_m.sum().clamp_min(1.0)

        # Frozen run2_ema035_best Anchor Preservation Loss on UNTOUCHED frames (zero regression on b/d/ɡ, p/t/k, vowels, nasals!)
        with torch.no_grad():
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                xh_ref, _ = ref_model(b["cond"], b["x_base"], b["pin_mask"], b["vm"])
            xh_ref = xh_ref.float()
        is_target_fix = (
            is_unasp_aff + is_asp_plos + is_asp_aff_nontch + is_tch + is_x_fric
            + ((is_cl > 0.5).float() * (1.0 - is_v_ph))
        ).clamp_max(1.0)
        untouched_m = vm3 * (1.0 - is_target_fix)
        is_vd_or_unasp_plos = ((is_stop_f * is_v_ph) + is_unasp_plos).clamp_max(1.0)
        ref_w = untouched_m * (1.0 + 1.5 * is_vd_or_unasp_plos)
        l_ref_preserve = (
            F.smooth_l1_loss(xh_f, xh_ref, beta=0.02, reduction="none") * ref_w
        ).sum() / (ref_w.sum().clamp_min(1.0) * 33.0)

        # High-F0 (>330 Hz) modal stability (zero-regression)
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

        tot = (
            l_pos + 0.25 * l_c23_guide + 0.55 * l_vel + 0.32 * l_acc + 0.40 * l_pin + 0.55 * l_nasal_jump
            + 0.30 * l_area + 0.60 * l_cl_hinge + 0.80 * l_vcl_hinge
            + 0.42 * l_nasal_cl + 0.35 * l_nasal_vo + 0.65 * l_lip_open + 0.40 * l_cor_open + 0.40 * l_dor_open + 0.25 * l_vowel_vo
            + 0.45 * l_stop_src + 0.30 * l_shunt + 2.40 * l_unv_leak + 0.60 * l_hif0_modal + 0.55 * l_ref_preserve
            + 1.30 * l_unv_cl_pr + 1.20 * l_unasp_plos_pr_cap + 1.40 * l_asp_pr_band + 0.90 * l_asp_g_band
            + 1.50 * l_unasp_aff_rel + 1.25 * l_plos_asp_open + 1.15 * l_tch_3phase + 0.95 * l_x_fric_bal
        )
        return tot, {
            "loss": float(tot.detach()),
            "pos": float(l_pos.detach()),
            "area": float(l_area.detach()),
            "unasp_aff": float(l_unasp_aff_rel.detach()),
            "plos_open": float(l_plos_asp_open.detach()),
            "tch_3ph": float(l_tch_3phase.detach()),
            "x_bal": float(l_x_fric_bal.detach()),
            "asp_pr": float(l_asp_pr_band.detach()),
            "unv_leak": float(l_unv_leak.detach()),
            "hif0_modal": float(l_hif0_modal.detach()),
            "hits_unasp_aff": float(unaff_rel_src_m.sum().detach()),
            "hits_asp_plos_rel": float(asp_plos_rel_m.sum().detach()),
            "hits_asp_plos_asp": float(asp_plos_asp_m.sum().detach()),
            "hits_th_open": float((th_rel_m.sum() + th_asp_m.sum()).detach()),
            "hits_tch_rel": float(tch_rel_m.sum().detach()),
            "hits_tch_asp": float(tch_asp_m.sum().detach()),
            "hits_x_fric": float(x_fric_m.sum().detach()),
            "hits_hif0": float(hif0_modal_m.sum().detach()),
        }

    @torch.no_grad()
    def _eval(eval_mod: IPA2TractM33) -> dict[str, Any]:
        eval_mod.eval()
        maes33, areas = [], []
        for i0 in range(0, len(va_eval), 48):
            pack = _collate_v42_batch(va_eval[i0 : i0 + 48], None, {**collate_ctx, "hif0_aug_prob": 0.0})
            b = {k: v.to(device, non_blocking=True) for k, v in pack.items()}
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                xh, _ = eval_mod(b["cond"], b["x_base"], b["pin_mask"], b["vm"])
            vm3 = b["vm"].unsqueeze(-1)
            maes33.append(float(((xh.float() - b["x_tgt"]).abs() * vm3).sum() / (vm3.sum().clamp_min(1.0) * 33.0)))
            az_h, _ = area_proxy(xh.float()[..., :20])
            az_t, _ = area_proxy(b["x_tgt"][..., :20])
            areas.append(float(((az_h - az_t).abs() * vm3).sum() / (vm3.sum().clamp_min(1.0) * 6.0)))
        probes = evaluate_v42_probes(eval_mod, area_proxy, pose_bank, closure_bank, asp_bank, feat32_mat, stop_meta, device)
        return {
            "val_mae33": round(float(np.mean(maes33)) if maes33 else 1.0, 5),
            "val_area_cm2": round(float(np.mean(areas)) if areas else 0.0, 4),
            **probes,
        }

    # Step 0 warmstart baseline on the exact v4.2 probe suite
    ev0 = _eval(ema_model)
    print(
        f"[IPA2Tract-v4.2] step 0 baseline (run2_ema035_best) | mae33={ev0['val_mae33']:.4f} | "
        f"unaffPR(tc/tr/ts)={ev0['probe_atci_rel_pr']:.0f}/{ev0['probe_atsha_r_rel_pr']:.0f}/{ev0['probe_atsa_rel_pr']:.0f}Pa trTTY={ev0['probe_tr_rel_tty']:+.2f} | "
        f"thAsp0(Acor/TTX/TTY)={ev0['probe_th_asp0_acor_cm2']:.2f}/{ev0['probe_th_asp0_ttx']:.2f}/{ev0['probe_th_asp0_tty']:+.2f} | "
        f"tch(relPR/aspPR/aspG)={ev0['probe_tch_rel_pr_pa']:.0f}/{ev0['probe_tch_asp_pr_pa']:.0f}/{ev0['probe_tch_asp_g_mean']:.3f} | "
        f"xyPR={ev0['probe_xy_pr_pa']:.0f}Pa | hiF0={ev0['f0_440_asp_g']:.3f}/{ev0['f0_880_asp_g']:.3f} | "
        f"cl(g/p/t/k/ng)={ev0['probe_vcv_g_dor_cm2']:.3f}/{ev0['probe_p_cl_lab_cm2']:.3f}/{ev0['probe_t_cl_cor_cm2']:.3f}/{ev0['probe_k_cl_dor_cm2']:.3f}/{ev0['probe_onset_ng_dor_cm2']:.3f}",
        flush=True,
    )

    run_steps = 25 if args.smoke else int(args.steps)
    bs_eff = 16 if args.smoke else int(args.batch_size)
    t_start = time.perf_counter()
    best_score = 1e9
    best_name = ""
    last_ev: dict[str, Any] = ev0
    win_m: dict[str, list[float]] = defaultdict(list)

    prefetcher = V42IPA2TractPrefetcher(
        tr_broad, tr_gold, tr_tch, tr_unasp_aff, synth_trill, collate_ctx,
        batch_size=bs_eff, workers=(1 if args.smoke else args.workers),
        pin_memory=(device.type == "cuda"), seed=args.seed + 1009,
    )
    try:
        for step in range(1, run_steps + 1):
            model.train()
            warm = min(1.0, step / max(1.0, float(args.warmup_steps)))
            cos_t = 0.5 * (1.0 + math.cos(math.pi * max(0, step - args.warmup_steps) / max(1, run_steps - args.warmup_steps)))
            lr_now = (args.lr * warm) if step <= args.warmup_steps else (args.min_lr + (args.lr - args.min_lr) * cos_t)
            for pg in opt.param_groups:
                pg["lr"] = lr_now

            pack = prefetcher.next_batch()
            b = {k: v.to(device, non_blocking=True) for k, v in pack.items()}
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                xh, _ = model(b["cond"], b["x_base"], b["pin_mask"], b["vm"])
            loss, stats = _compute_v42_loss(xh, b)
            if not torch.isfinite(loss):
                continue
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()

            # EMA update
            ema_d = min(float(args.ema_decay), 1.0 - 1.0 / (step + 15.0))
            with torch.no_grad():
                for pe, pm_p in zip(ema_model.parameters(), model.parameters()):
                    pe.mul_(ema_d).add_(pm_p, alpha=1.0 - ema_d)
                for be, bm_b in zip(ema_model.buffers(), model.buffers()):
                    be.copy_(bm_b)

            for k, v in stats.items():
                win_m[k].append(v)

            log_iv = 10 if args.smoke else 50
            if step % log_iv == 0 or step == run_steps:
                elapsed = max(1e-3, time.perf_counter() - t_start)
                it_per_sec = step / elapsed
                sps = (step * bs_eff) / elapsed
                eta_min = ((run_steps - step) / max(it_per_sec, 1e-6)) / 60.0
                peak_vram_gb = round(torch.cuda.max_memory_allocated(device) / (1024**3), 2) if device.type == "cuda" else 0.0
                avg_w = {k: round(float(np.mean(v)), 5) for k, v in win_m.items()}
                row: dict[str, Any] = {
                    "step": step, "lr": round(lr_now, 8), "it_per_sec": round(it_per_sec, 2),
                    "peak_vram_gb": peak_vram_gb, **avg_w, "time": time.time(),
                }
                if args.smoke and step == run_steps:
                    print(
                        f"[SMOKE-v4.2] step {step}/{run_steps} ({it_per_sec:.2f}it/s {peak_vram_gb:.1f}GB) | "
                        f"loss={avg_w['loss']:.4f} | hits: unaff={avg_w['hits_unasp_aff']:.1f} plosRel={avg_w['hits_asp_plos_rel']:.1f} "
                        f"plosAsp={avg_w['hits_asp_plos_asp']:.1f} thOpen={avg_w['hits_th_open']:.1f} "
                        f"tchRel={avg_w['hits_tch_rel']:.1f} tchAsp={avg_w['hits_tch_asp']:.1f} "
                        f"xFric={avg_w['hits_x_fric']:.1f} hiF0={avg_w['hits_hif0']:.1f}",
                        flush=True,
                    )
                if (not args.smoke) and (step % args.eval_every == 0 or step == run_steps):
                    ev = _eval(ema_model)
                    row.update(ev)
                    last_ev = ev
                    score = (
                        ev["val_mae33"]
                        + 0.25 * max(0.0, ev["f0_645_src_drift"] - 0.06)
                        + 0.20 * max(0.0, ev["probe_post_nasal_jump"] - 0.30)
                        + 1.00 * max(0.0, ev["probe_asp_core_ra_max"] - (-0.032))
                        + 0.40 * max(0.0, ev["probe_vcv_g_dor_cm2"] - 0.04)
                        + 0.40 * max(0.0, ev["probe_onset_ng_dor_cm2"] - 0.04)
                        + 0.30 * max(0.0, (1040.0 - ev["probe_unaff_rel_pr_min_pa"]) / 100.0)
                        + 0.30 * max(0.0, -0.10 - ev["probe_tr_rel_tty"])
                        + 0.35 * max(0.0, 0.34 - ev["probe_th_asp_acor_cm2"])
                        + 0.25 * max(0.0, ev["probe_th_asp_ttx"] - 4.22)
                        + 0.25 * max(0.0, ev["probe_th_asp_tty"] - (-0.58))
                        + 0.25 * max(0.0, (1030.0 - ev["probe_tch_rel_pr_pa"]) / 100.0)
                        + 0.25 * max(0.0, (ev["probe_xy_pr_pa"] - 1080.0) / 100.0)
                        + 0.25 * max(0.0, (ev["probe_unv_stop_cl_pr_max_pa"] - 840.0) / 100.0)
                        + 0.25 * max(0.0, (1040.0 - ev["probe_unv_asp_pr_min_pa"]) / 100.0)
                    )
                    _atomic_torch_save(out_dir / "latest.pt", {"step": step, "model": model.state_dict(), "ema_model": ema_model.state_dict(), "optimizer": opt.state_dict(), "metrics": ev})
                    _atomic_torch_save(out_dir / f"ema_step_{step}.pt", {"step": step, "model": ema_model.state_dict(), "metrics": ev})
                    if score < best_score:
                        best_score = score
                        best_name = f"ipa2tract_v42_ema_s{step}_mae{ev['val_mae33']:.4f}.pt"
                        _atomic_torch_save(out_dir / "best.pt", {"step": step, "model": ema_model.state_dict(), "metrics": ev})
                    print(
                        f"[IPA2Tract-v4.2] step {step}/{run_steps} ({it_per_sec:.2f}it/s {peak_vram_gb:.1f}GB) | mae33={ev['val_mae33']:.4f} sc={score:.4f} | "
                        f"unaffPR(tc/tr/ts)={ev['probe_atci_rel_pr']:.0f}/{ev['probe_atsha_r_rel_pr']:.0f}/{ev['probe_atsa_rel_pr']:.0f}Pa trTTY={ev['probe_tr_rel_tty']:+.2f} | "
                        f"thAsp0(Acor/TTX/TTY)={ev['probe_th_asp0_acor_cm2']:.2f}/{ev['probe_th_asp0_ttx']:.2f}/{ev['probe_th_asp0_tty']:+.2f} | "
                        f"tch(rel/asp/g)={ev['probe_tch_rel_pr_pa']:.0f}/{ev['probe_tch_asp_pr_pa']:.0f}/{ev['probe_tch_asp_g_mean']:.3f} xyPR={ev['probe_xy_pr_pa']:.0f} | "
                        f"aspRA={ev['probe_asp_core_ra_max']:+.3f} PR(cl/min/max)={ev['probe_unv_stop_cl_pr_max_pa']:.0f}/{ev['probe_unv_asp_pr_min_pa']:.0f}/{ev['probe_unv_asp_pr_max_pa']:.0f} | "
                        f"hiF0={ev['f0_440_asp_g']:.3f}/{ev['f0_880_asp_g']:.3f} cl(g/ng)={ev['probe_vcv_g_dor_cm2']:.3f}/{ev['probe_onset_ng_dor_cm2']:.3f} nasJ={ev['probe_post_nasal_jump']:.3f}",
                        flush=True,
                    )
                _append_jsonl_strict(metrics_path, row)
                _write_v42_progress(
                    out_dir, status="running", step=step, total_steps=run_steps, lr=lr_now,
                    samples_per_sec=sps, eta_minutes=eta_min, best_ckpt=best_name,
                    metrics=last_ev, counters={"it_per_sec": round(it_per_sec, 2), "peak_vram_gb": peak_vram_gb},
                )
                win_m.clear()
    finally:
        prefetcher.close()

    if args.smoke:
        ev_s = _eval(ema_model)
        print("[SMOKE-v4.2] Final smoke eval OK:", json.dumps({
            "val_mae33": ev_s["val_mae33"],
            "unaff_pr": [ev_s["probe_atci_rel_pr"], ev_s["probe_atsha_r_rel_pr"], ev_s["probe_atsa_rel_pr"]],
            "th_asp": [ev_s["probe_th_asp_acor_cm2"], ev_s["probe_th_asp_ttx"], ev_s["probe_th_asp_tty"]],
            "tch": [ev_s["probe_tch_rel_pr_pa"], ev_s["probe_tch_asp_pr_pa"], ev_s["probe_tch_asp_g_mean"]],
            "xy_pr": ev_s["probe_xy_pr_pa"],
        }, ensure_ascii=False), flush=True)
        return

    if not (out_dir / "best.pt").is_file():
        ev = _eval(ema_model)
        last_ev = ev
        best_name = f"ipa2tract_v42_ema_s{run_steps}.pt"
        _atomic_torch_save(out_dir / "best.pt", {"step": run_steps, "model": ema_model.state_dict(), "metrics": ev})

    ck_b = torch.load(out_dir / "best.pt", map_location="cpu", weights_only=False)
    ema_model.load_state_dict(ck_b["model"], strict=True)
    onnx_info = export_ipa2tract_v23_onnx(ema_model, out_dir)
    fp16_path = out_dir / "ipa2tract_m33_fp16s.onnx"
    onnx_info["fp16s_bytes"] = int(fp16_path.stat().st_size)
    onnx_info["fp16s_sha256"] = hashlib.sha256(fp16_path.read_bytes()).hexdigest()
    best_m = dict(ck_b.get("metrics") or last_ev)

    live_vcv = _run_live_acoustic_v42_suite(fp16_path, pose_bank, closure_bank, asp_bank, feat32_mat, stop_meta)

    vd_mat = live_vcv.get("voiced_stop_matrix") or {}
    vd_g_ok = bool(vd_mat) and all(float(row.get("g_mean", 0.0)) >= 0.85 for row in vd_mat.values())
    gates = {
        "gate1_hif0_modal_asp_le_012": max(best_m.get("f0_440_asp_g", 1.0), best_m.get("f0_645_asp_g", 1.0), best_m.get("f0_880_asp_g", 1.0)) <= 0.12,
        "gate2_hif0_modal_ra_ge_055": min(best_m.get("f0_440_ra", 0.0), best_m.get("f0_645_ra", 0.0), best_m.get("f0_880_ra", 0.0)) >= 0.55,
        "gate3_asp_core_ra_le_neg003": best_m.get("probe_asp_core_ra_max", 1.0) <= -0.03,
        "gate4_unv_pr_v51_natural": (
            best_m.get("probe_unv_stop_cl_pr_max_pa", 9999.0) <= 860.0
            and best_m.get("probe_unv_asp_pr_min_pa", 0.0) >= 1020.0
            and best_m.get("probe_unv_asp_pr_max_pa", 9999.0) <= 1260.0
        ),
        "gate5_post_nasal_jump_le_030": best_m.get("probe_post_nasal_jump", 9.0) <= 0.30,
        "gate6_stop_nasal_closure_le_004": max(
            best_m.get("probe_vcv_g_dor_cm2", 9.0),
            best_m.get("probe_p_cl_lab_cm2", 9.0),
            best_m.get("probe_t_cl_cor_cm2", 9.0),
            best_m.get("probe_k_cl_dor_cm2", 9.0),
            best_m.get("probe_onset_ng_dor_cm2", 9.0),
        ) <= 0.04,
        "gate7_unasp_aff_release_fixed": (
            best_m.get("probe_unaff_rel_pr_min_pa", 0.0) >= 1020.0
            and best_m.get("probe_tr_rel_tty", -9.0) >= -0.15
        ),
        "gate8_th_asp_open_fixed": (
            best_m.get("probe_th_asp_acor_cm2", 0.0) >= 0.32
            and best_m.get("probe_th_asp_ttx", 9.0) <= 4.25
            and best_m.get("probe_th_asp_tty", 9.0) <= -0.58
        ),
        "gate9_tch_vs_x_balanced": (
            best_m.get("probe_tch_rel_pr_pa", 0.0) >= 1010.0
            and (0.19 <= best_m.get("probe_tch_asp_g_mean", 0.0) <= 0.29)
            and best_m.get("probe_xy_pr_pa", 9999.0) <= 1090.0
        ),
        "gate10_live_acoustic_pass": (
            (not live_vcv.get("skipped", True))
            and float(live_vcv.get("blind_vcv_vl6_mean", 0.0)) >= 0.78
            and bool(vd_mat)
            and all(
                float(row.get("aba", 0.0)) >= 0.85
                and float(row.get("a\u0261a", 0.0)) >= 0.82
                and float(row.get("g_mean", 0.0)) >= 0.40
                for row in vd_mat.values()
            )
            and float((live_vcv.get("unasp_aff") or {}).get("at\u0282a", {}).get("p_target", 0.0)) >= 0.65
            and float((live_vcv.get("tatha") or {}).get("p_th", 0.0)) >= 0.75
            and float((live_vcv.get("tatha") or {}).get("p_tsha_err", 1.0)) <= 0.05
        ),
    }
    gate_report = {
        "schema_version": "core23_t2_v42_gate_v1",
        "overall_pass": all(gates.values()),
        "gates": gates,
        "step0_baseline": ev0,
        "metrics": best_m,
        "live_acoustic_v42": live_vcv,
        "onnx": onnx_info,
        "subphase_align_stats": {"train": sub_tr_stats, "val": sub_va_stats},
    }
    _atomic_write_json_strict(gate_json, gate_report)
    _atomic_write_json_strict(out_dir / "summary.json", {
        "best_ckpt": best_name,
        "best_step": int(ck_b.get("step", run_steps)),
        "best_metrics": best_m,
        "onnx": onnx_info,
        "gate": gate_report,
    })
    _write_v42_progress(
        out_dir, status="completed", step=run_steps, total_steps=run_steps, lr=args.min_lr,
        samples_per_sec=round((run_steps * bs_eff) / max(1e-3, time.perf_counter() - t_start), 1),
        eta_minutes=0.0, best_ckpt=best_name, metrics=best_m,
        counters={"overall_gate_pass": bool(gate_report["overall_pass"])},
    )
    assert_clean_isolation_v23()
    print(json.dumps(gate_report, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
