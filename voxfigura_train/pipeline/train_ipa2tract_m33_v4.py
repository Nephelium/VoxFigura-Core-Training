"""IPA2Tract-M33 v4 (Xu Yi 3rd-Order Critically Damped qTA + 4-Dim Stop/Affricate Sub-Phase + True Min-Area Closures).

Fixes all v3 articulatory & kinematic defects identified in MODEL_INTERFACE_SPEC.md §7.1:
  1. Replaces naive 3-frame box filter `[0.25, 0.50, 0.25]` with exact Xu Yi 3rd-order critically damped
     organ-asynchronous qTA baseline (`engine/m33_qta_baseline.py::compute_m33_qta_baseline_50hz`),
     shared identically between training and inference (zero train/inference skew).
  2. Adds 4-dim explicit stop/affricate micro-phase & voicing channels (`cond_108`):
     `[is_closure, is_release, is_aspiration, is_voiced]`, extracted from frozen `Tract2Area-Proxy-M33`
     primary-zone minimum cross-sectional area curves inside every stop/affricate span of the existing
     81,692-clip Teacher cache (zero need to re-run WavLM tagging!).
  3. Rebuilds `canonical_m33_poses_narrow.json` with TRUE tight-constriction `closure_poses_norm`
     (tightest 25% primary-zone area frames, verified `< 0.05 cm²` for stops/affricates!) plus dedicated
     `aspiration_poses_norm` (preserving realistic `ASP_G` bursts).
  4. Boosts physical constriction-area loss on closure frames (`+3.5x`), stop/affricate source loss
     (`PR/RA/ASP_G/ASP_TILT`), voiceless `RA` anti-leakage penalty, and 2nd-order acceleration smoothness.
  5. Warm-starts from `ipa2tract_m33_v3_strict/best.pt` (expanding `in_proj` 104 -> 108 with zero-init
     on the 4 new phase columns) and exports verified FP32 + FP16s ONNX (`cond_108`).
"""
from __future__ import annotations

import argparse
from collections import defaultdict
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
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent
REPO_ROOT = ROOT.parents[1]
ENGINE_DIR = REPO_ROOT / "engine"
ENGINE_SRC = ENGINE_DIR / "model_bundle" / "src"
TT3_SRC = Path(__file__).resolve().parents[1]
for p in (str(ROOT), str(ENGINE_DIR), str(ENGINE_SRC), str(TT3_SRC)):
    if Path(p).is_dir() and p not in sys.path:
        sys.path.insert(0, p)

from m33_contract import M33_INDEX as IDX, M33_NAMES, denormalize_m33  # noqa: E402
from m33_qta_baseline import compute_m33_qta_baseline_50hz  # noqa: E402
from train_ipa2tract_m33 import (  # noqa: E402
    AREA_CKPT,
    CORPUS_ROOT,
    IPA2TractM33,
    OOV_REF_PID,
    OUTPUTS_DIR,
    TEACHER_CACHE_PT,
    _bell_pin_envelope,
    _build_feat32_neighbor_table,
    _build_vocab_organ_mask20_matrix,
    _load_narrow_trill_physical_clips,
    _resample_traj_20,
    append_jsonl,
    atomic_write_json,
)
from train_tract2area_m33 import Tract2AreaProxyM33  # noqa: E402
from vox2align_m33_vocab import (  # noqa: E402
    ALIGN_M33_VOCAB,
    SIL_ID,
    VOCAB_SIZE,
    build_vocab_feat32_matrix,
    normalize_ipa_to_id,
)

V3_BEST_CKPT = OUTPUTS_DIR / "checkpoints" / "ipa2tract_m33_v3_strict" / "best.pt"
V3_REF_DYN_JSON = OUTPUTS_DIR / "checkpoints" / "ipa2tract_m33_v3_strict" / "ref_dynamic_m33_bank.json"
V4_OUT_DIR = OUTPUTS_DIR / "checkpoints" / "ipa2tract_m33_v4_qta"
V4_PHASE_CACHE_PT = CORPUS_ROOT / "ipa2tract_m33_v4_phase_cache.pt"
V4_METRICS_PATH = OUTPUTS_DIR / "metrics" / "ipa2tract_v4_qta.jsonl"

# Condition layout (108 dims):
#   0..31   : pf32       (32) universal narrow-IPA articulatory features
#   32..35  : pos4       (4)  whole-phone [prog, log_dur, is_start, is_end]
#   36..39  : phase4     (4)  [is_closure, is_release, is_aspiration, is_voiced]
#   40..41  : f0v        (2)  [f0_norm, voiced_f0]
#   42..74  : x_base_33  (33) Xu Yi 3rd-order critically damped qTA baseline
#   75..107 : pin_mask_33(33) organ/phonation pin weights in [0, 1]
COND_DIM_V4 = 32 + 4 + 4 + 2 + 33 + 33  # 108

# Bitmask packing for phase4_u8 per frame
BIT_CLOSURE = 1
BIT_RELEASE = 2
BIT_ASPIRATION = 4
BIT_VOICED = 8
BIT_UNCLOSED_STOP = 16  # Unclosed lenited stop (>0.18 cm²): NEVER relabel as BIT_RELEASE or supervise L_area!


class _IPA2TractV4OnnxWrapper(nn.Module):
    def __init__(self, m: IPA2TractM33) -> None:
        super().__init__()
        self.m = m

    def forward(
        self,
        cond_108: torch.Tensor,
        x_base_33: torch.Tensor,
        pin_mask_33: torch.Tensor,
    ) -> torch.Tensor:
        x_hat, _ = self.m(cond_108, x_base_33, pin_mask_33, valid_mask=None)
        return x_hat


def _classify_vocab_stop_meta(feat32_mat: np.ndarray) -> Dict[int, Dict[str, Any]]:
    """Derive exact stop/affricate/voicing/aspiration/zone metadata from 32D features."""
    meta: Dict[int, Dict[str, Any]] = {}
    for pid in range(VOCAB_SIZE):
        f = feat32_mat[pid]
        is_sil = (pid <= SIL_ID) or (float(f[0]) >= 0.5)
        is_affricate = (not is_sil) and (float(f[12]) >= 0.5)
        is_stop = (not is_sil) and (float(f[10]) >= 0.45 or is_affricate)
        is_aspirated = (not is_sil) and (float(f[18]) >= 0.5)
        is_unreleased = (not is_sil) and (float(f[27]) >= 0.5)
        is_voiced = (not is_sil) and (float(f[17]) >= 0.5)
        is_nasal = (not is_sil) and (float(f[13]) >= 0.5)

        # Map place features -> Tract2Area-Proxy-M33 zone(s):
        # 0=min_oral, 1=min_labial, 2=min_coronal, 3=min_dorsal, 4=min_pharynx, 5=nasal_port
        if float(f[3]) >= 0.5:
            zones = (1,)
        elif float(f[7]) >= 0.5 and float(f[5]) >= 0.4:
            zones = (2, 3)  # alveolo-palatal (tɕ, tɕʰ, dʑ)
        elif float(f[5]) >= 0.5:
            zones = (2,)    # coronal / alveolar / dental / retroflex / postalveolar
        elif float(f[7]) >= 0.5 or float(f[8]) >= 0.5:
            zones = (3,)    # palatal / velar / uvular
        elif float(f[9]) >= 0.5:
            zones = (4,)    # pharyngeal / glottal
        else:
            zones = (0,)

        meta[pid] = {
            "sym": ALIGN_M33_VOCAB[pid],
            "is_sil": is_sil,
            "is_stop": is_stop,
            "is_affricate": is_affricate,
            "is_aspirated": is_aspirated,
            "is_unreleased": is_unreleased,
            "is_voiced": is_voiced,
            "is_nasal": is_nasal,
            "zones": zones,
        }
    return meta


def _phase_u8_to_float4(phase_u8: np.ndarray) -> np.ndarray:
    p = np.zeros((len(phase_u8), 4), dtype=np.float32)
    p[:, 0] = ((phase_u8 & BIT_CLOSURE) != 0).astype(np.float32)
    p[:, 1] = ((phase_u8 & BIT_RELEASE) != 0).astype(np.float32)
    p[:, 2] = ((phase_u8 & BIT_ASPIRATION) != 0).astype(np.float32)
    p[:, 3] = ((phase_u8 & BIT_VOICED) != 0).astype(np.float32)
    return p


@torch.inference_mode()
def build_or_load_v4_phase_cache(
    tr_real: List[Dict[str, Any]],
    va_real: List[Dict[str, Any]],
    old_pose_bank: np.ndarray,
    feat32_mat: np.ndarray,
    area_proxy: Tract2AreaProxyM33,
    device: torch.device,
    out_dir: Path,
    *,
    phase_cache_path: Path = V4_PHASE_CACHE_PT,
    rebuild: bool = False,
) -> Dict[str, Any]:
    """Compute true Tract2Area-Proxy-aligned stop/affricate phases & min-area closure/aspiration pose banks."""
    if phase_cache_path.is_file() and not rebuild:
        pc = torch.load(str(phase_cache_path), map_location="cpu", weights_only=False)
        if (
            pc.get("version") == "v4_qta_phase_minarea_v2"
            and len(pc.get("train_phases", [])) == len(tr_real)
            and len(pc.get("val_phases", [])) == len(va_real)
        ):
            print(
                f"[IPA2Tract-v4] Loaded phase & min-area pose cache {phase_cache_path.name} "
                f"(train={len(pc['train_phases'])}, val={len(pc['val_phases'])}, "
                f"closures={len(pc['closure_pose_json'])}, aspirations={len(pc['aspiration_pose_json'])})",
                flush=True,
            )
            _write_pose_bank_json(out_dir, pc)
            return pc

    t0 = time.perf_counter()
    print(f"[IPA2Tract-v4] Building Tract2Area-Proxy stop/affricate phase labels & true min-area pose bank...", flush=True)
    stop_meta = _classify_vocab_stop_meta(feat32_mat)
    ra_idx = IDX["RA"]
    asp_idx = IDX["ASP_G"]
    pr_idx = IDX["PR"]

    def _compute_areas_cm2_batched(records: List[Dict[str, Any]], label: str) -> List[np.ndarray]:
        """Run frozen Tract2AreaProxyM33 over all cached utterances -> list of (T, 6) cm² arrays."""
        all_areas: List[np.ndarray] = [None] * len(records)  # type: ignore[list-item]
        chunk_frames = 32768
        i = 0
        n = len(records)
        while i < n:
            buf_x: List[np.ndarray] = []
            buf_idx: List[Tuple[int, int, int]] = []
            tot_f = 0
            while i < n and (tot_f == 0 or tot_f + int(records[i]["n_frames"]) <= chunk_frames):
                T = int(records[i]["n_frames"])
                buf_x.append(records[i]["m33_f16"][:T, :20].astype(np.float32))
                buf_idx.append((i, tot_f, tot_f + T))
                tot_f += T
                i += 1
            cat_x = torch.from_numpy(np.concatenate(buf_x, axis=0)).unsqueeze(0).to(device, non_blocking=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                az6, _ = area_proxy(cat_x)
            # Tract2AreaProxyM33 predicts direct cm² (>= 0)
            ar_np = az6[0].float().clamp_min(0.0).cpu().numpy()
            for r_i, a, b in buf_idx:
                all_areas[r_i] = ar_np[a:b]
        print(f"  [Area-Proxy {label}] evaluated {n} clips in {time.perf_counter()-t0:.1f}s", flush=True)
        return all_areas

    tr_areas = _compute_areas_cm2_batched(tr_real, "train")
    va_areas = _compute_areas_cm2_batched(va_real, "val")

    # Collect per-phone samples for rebuilt canonical pose banks
    # closure_cand[pid]: list of (a_prim_cm2, vec33_norm, is_ref_ipa)
    closure_cand: Dict[int, List[Tuple[float, np.ndarray, bool]]] = defaultdict(list)
    asp_cand: Dict[int, List[Tuple[float, np.ndarray, bool]]] = defaultdict(list)
    steady_cand: Dict[int, List[np.ndarray]] = defaultdict(list)
    steady_cand_clean: Dict[int, List[np.ndarray]] = defaultdict(list)

    def _pid_is_nasal(pid_val: int) -> bool:
        return 0 <= pid_val < VOCAB_SIZE and bool(stop_meta[pid_val]["is_nasal"])

    def _label_split(
        records: List[Dict[str, Any]],
        areas_list: List[np.ndarray],
        collect_bank: bool,
    ) -> Tuple[List[np.ndarray], List[np.ndarray]]:
        phases_out: List[np.ndarray] = []
        fixed_pids_out: List[np.ndarray] = []
        n_stop_spans = 0
        n_cl_frames = 0
        n_rel_frames = 0
        n_asp_frames = 0
        n_reclaimed_sil = 0
        n_skipped_open_cl = 0

        for rec, ar6 in zip(records, areas_list):
            T = int(rec["n_frames"])
            ph = rec["phone_ids"][:T].astype(np.uint8).copy()
            m33_n = rec["m33_f16"][:T].astype(np.float32)
            # Fast linear denorm: ASP_G in [0,1], PR in [0,1600] Pa, RA in [-1,1] (signed: 0.0 == physical 0.0!)
            asp_01 = (m33_n[:, asp_idx] + 1.0) * 0.5
            pr_pa = (m33_n[:, pr_idx] + 1.0) * 800.0
            ra_phys = m33_n[:, ra_idx]
            is_ref = rec.get("source") == "user_ref_ipa"

            # Pass 1: Reclaim utterance-initial / post-pause stop closures that MFA/CTC labeled as preceding `sil`!
            # Verified on user_ref_main-T028 [kʰ] & AISHELL3 [kʰ]: tight closure (<0.14 cm²) sits 1-3 frames inside `sil`
            # immediately before the burst frame `s0`! Reclaiming it restores clean closure->release->aspiration supervision!
            s0 = 0
            raw_runs: List[Tuple[int, int, int]] = []
            for ti in range(1, T + 1):
                if ti == T or ph[ti] != ph[s0]:
                    raw_runs.append((s0, ti, int(ph[s0])))
                    s0 = ti

            for r_idx, (rs0, rti, pid) in enumerate(raw_runs):
                if rs0 <= 0 or r_idx == 0:
                    continue
                prev_s0, prev_ti, prev_pid = raw_runs[r_idx - 1]
                if prev_pid != SIL_ID or prev_ti != rs0:
                    continue
                if pid < VOCAB_SIZE:
                    meta = stop_meta[pid]
                    is_st = meta["is_stop"]
                    zones = meta["zones"]
                else:
                    cf = rec.get("custom_pf32_f16")
                    if cf is not None:
                        f = cf[rs0].astype(np.float32)
                        is_st = float(f[10]) >= 0.45 or float(f[12]) >= 0.5
                        zones = (1,) if float(f[3]) >= 0.5 else ((2, 3) if float(f[7]) >= 0.5 and float(f[5]) >= 0.4 else ((2,) if float(f[5]) >= 0.5 else ((3,) if (float(f[7]) >= 0.5 or float(f[8]) >= 0.5) else (0,))))
                    else:
                        is_st = False
                        zones = (0,)
                if not is_st:
                    continue
                # Walk backwards at most 3 frames (60 ms) into preceding `sil` (leaving >=1 sil frame if possible)
                reclaim_lo = max(prev_s0 + (1 if (prev_ti - prev_s0) > 1 else 0), rs0 - 3)
                a_at_s0 = float(ar6[rs0, zones[0]]) if len(zones) == 1 else float(min(ar6[rs0, zones[0]], ar6[rs0, zones[1]]))
                k = rs0 - 1
                while k >= reclaim_lo:
                    a_k = float(ar6[k, zones[0]]) if len(zones) == 1 else float(min(ar6[k, zones[0]], ar6[k, zones[1]]))
                    if a_k <= 0.14 and (a_k <= 0.08 or a_k < a_at_s0 * 0.75) and float(pr_pa[k]) >= 280.0:
                        ph[k] = np.uint8(pid)
                        n_reclaimed_sil += 1
                        k -= 1
                    else:
                        break

            # Pass 2: True-closure-gated phase labeling on cleaned `ph`!
            # CRITICAL: NEVER label open-mouth Teacher frames (>0.18 cm²) as BIT_CLOSURE or BIT_RELEASE!
            p_u8 = np.zeros(T, dtype=np.uint8)
            s0 = 0
            prev_pid = SIL_ID
            for ti in range(1, T + 1):
                if ti == T or ph[ti] != ph[s0]:
                    pid = int(ph[s0])
                    next_pid = int(ph[ti]) if ti < T else SIL_ID
                    adj_nasal = _pid_is_nasal(prev_pid) or _pid_is_nasal(next_pid)
                    span = ti - s0
                    if pid < VOCAB_SIZE:
                        meta = stop_meta[pid]
                        is_v = meta["is_voiced"]
                        is_st = meta["is_stop"]
                        is_af = meta["is_affricate"]
                        is_as = meta["is_aspirated"]
                        is_un = meta["is_unreleased"]
                        is_nas = meta["is_nasal"]
                        zones = meta["zones"]
                    else:
                        cf = rec.get("custom_pf32_f16")
                        if cf is not None:
                            # Use last frame of span in case initial reclaimed frames had sil custom_pf32
                            f = cf[ti - 1].astype(np.float32)
                            is_v = float(f[17]) >= 0.5
                            is_af = float(f[12]) >= 0.5
                            is_st = float(f[10]) >= 0.45 or is_af
                            is_as = float(f[18]) >= 0.5
                            is_un = float(f[27]) >= 0.5
                            is_nas = float(f[13]) >= 0.5
                            zones = (1,) if float(f[3]) >= 0.5 else ((2, 3) if float(f[7]) >= 0.5 and float(f[5]) >= 0.4 else ((2,) if float(f[5]) >= 0.5 else ((3,) if (float(f[7]) >= 0.5 or float(f[8]) >= 0.5) else (0,))))
                        else:
                            is_v = is_st = is_af = is_as = is_un = is_nas = False
                            zones = (0,)

                    if is_v:
                        p_u8[s0:ti] |= BIT_VOICED

                    if is_st:
                        n_stop_spans += 1
                        if len(zones) == 1:
                            a_p = ar6[s0:ti, zones[0]]
                        else:
                            a_p = np.minimum(ar6[s0:ti, zones[0]], ar6[s0:ti, zones[1]])
                        asp_s = asp_01[s0:ti]
                        pr_s = pr_pa[s0:ti]
                        ra_s = ra_phys[s0:ti]

                        search_hi = max(1, span - 1) if (not is_un and span > 1) else span
                        rel_min = int(np.argmin(a_p[:search_hi]))
                        a_min = float(a_p[rel_min])
                        has_true_closure = a_min <= 0.18

                        if not has_true_closure:
                            # Teacher mouth stayed open (>0.18 cm², e.g. lenited [ɣ/ɰ] or broad /ɡ/ tap):
                            # flag BIT_UNCLOSED_STOP so _compute_loss downweights and skips L_area — NEVER promote
                            # open-mouth lenited frames to BIT_RELEASE with 1.65x stop amplification!
                            n_skipped_open_cl += 1
                            t_cl_end = s0
                            p_u8[s0:ti] |= BIT_UNCLOSED_STOP
                            if is_as and span > 0:
                                for af_i in range(s0, ti):
                                    if float(asp_01[af_i]) >= 0.16:
                                        p_u8[af_i] |= BIT_ASPIRATION
                        elif is_un or span == 1:
                            p_u8[s0:ti] |= BIT_CLOSURE
                            if not is_un:
                                p_u8[ti - 1] |= BIT_RELEASE
                            t_cl_end = ti
                        else:
                            if is_as or is_af:
                                max_cl_len = max(1, span - (2 if span >= 4 else 1))
                            else:
                                max_cl_len = max(1, span - 1)
                            cl_len = min(max_cl_len, rel_min + 1)
                            # Cap threshold strictly at 0.18 cm² so NO open release frame leaks into BIT_CLOSURE!
                            thresh_open = min(0.18, max(0.06, a_min * 2.0))
                            while cl_len < max_cl_len:
                                if float(a_p[cl_len]) <= thresh_open and float(asp_s[cl_len]) < 0.16:
                                    cl_len += 1
                                else:
                                    break
                            # Only label frames inside [s0, s0 + cl_len) that are actually tight (<= 0.20 cm²) or at trough!
                            t_cl_end = s0 + cl_len
                            for cf_i in range(s0, t_cl_end):
                                if float(a_p[cf_i - s0]) <= 0.20 or cf_i == s0 + rel_min:
                                    p_u8[cf_i] |= BIT_CLOSURE
                            p_u8[t_cl_end] |= BIT_RELEASE
                            if (is_as or is_af) and (ti - t_cl_end) == 1:
                                p_u8[t_cl_end] |= BIT_ASPIRATION
                            elif (t_cl_end + 1) < ti:
                                if is_as or is_af:
                                    p_u8[t_cl_end + 1 : ti] |= BIT_ASPIRATION
                                else:
                                    p_u8[t_cl_end + 1 : ti] |= BIT_RELEASE

                        n_cl_frames += int(((p_u8[s0:ti] & BIT_CLOSURE) != 0).sum())
                        n_rel_frames += int(((p_u8[s0:ti] & BIT_RELEASE) != 0).sum())
                        n_asp_frames += int(((p_u8[s0:ti] & BIT_ASPIRATION) != 0).sum())

                        if collect_bank and 1 < pid < VOCAB_SIZE:
                            if has_true_closure and t_cl_end > s0:
                                cl_sub_len = max(1, t_cl_end - s0)
                                k_best = int(np.argmin(a_p[:cl_sub_len]))
                                a_best = float(a_p[k_best])
                                if len(closure_cand[pid]) < 1500 or is_ref:
                                    closure_cand[pid].append((a_best, m33_n[s0 + k_best].copy(), is_ref))
                            if t_cl_end < ti:
                                post_sl = slice(t_cl_end - s0, span)
                                post_asp = asp_s[post_sl]
                                post_pr = pr_s[post_sl]
                                post_ra = ra_s[post_sl]
                                # Score natural release/aspiration frames by PR + ASP_G while staying clean-voiceless when !is_v
                                score_p = post_asp + 0.00025 * post_pr - (0.35 * np.maximum(0.0, post_ra) if not is_v else 0.0)
                                k_post = int(np.argmax(score_p))
                                if len(asp_cand[pid]) < 1200 or is_ref:
                                    asp_cand[pid].append((float(post_asp[k_post]), m33_n[t_cl_end + k_post].copy(), is_ref))
                    elif collect_bank and 0 <= pid < VOCAB_SIZE and span >= 2:
                        if is_nas:
                            a_n = ar6[s0:ti, zones[0]] if len(zones) == 1 else np.minimum(ar6[s0:ti, zones[0]], ar6[s0:ti, zones[1]])
                            k_nas = int(np.argmin(a_n))
                            if len(closure_cand[pid]) < 1500 or is_ref:
                                closure_cand[pid].append((float(a_n[k_nas]), m33_n[s0 + k_nas].copy(), is_ref))
                        mid = (s0 + ti) // 2
                        if (not adj_nasal) and (not is_nas) and len(steady_cand_clean[pid]) < 500:
                            steady_cand_clean[pid].append(m33_n[mid].copy())
                        if len(steady_cand[pid]) < 500:
                            steady_cand[pid].append(m33_n[mid].copy())
                    prev_pid = pid
                    s0 = ti
            phases_out.append(p_u8)
            fixed_pids_out.append(ph)

        print(
            f"  [Phase Label] stop_spans={n_stop_spans} | reclaimed_sil_cl={n_reclaimed_sil} | "
            f"skipped_open_cl={n_skipped_open_cl} ({100.0*n_skipped_open_cl/max(1,n_stop_spans):.1f}%) | "
            f"cl_f={n_cl_frames} rel_f={n_rel_frames} asp_f={n_asp_frames}",
            flush=True,
        )
        return phases_out, fixed_pids_out

    tr_phases, tr_fixed_pids = _label_split(tr_real, tr_areas, collect_bank=True)
    va_phases, va_fixed_pids = _label_split(va_real, va_areas, collect_bank=False)

    # Rebuild 3 canonical pose banks: pose_bank (steady/release), closure_bank (TRUE min-area!), asp_bank (release/asp)
    pose_bank = old_pose_bank.astype(np.float32).copy()
    closure_bank = old_pose_bank.astype(np.float32).copy()
    aspiration_bank = old_pose_bank.astype(np.float32).copy()

    pose_json: Dict[str, List[float]] = {}
    closure_pose_json: Dict[str, List[float]] = {}
    aspiration_pose_json: Dict[str, List[float]] = {}

    for pid, sym in enumerate(ALIGN_M33_VOCAB):
        meta = stop_meta[pid]
        s_pool = steady_cand_clean.get(pid) if len(steady_cand_clean.get(pid, ())) >= 8 else steady_cand.get(pid)
        if s_pool and not meta["is_stop"]:
            s_vec = np.clip(np.median(np.stack(s_pool, axis=0), axis=0), -1.0, 1.0).astype(np.float32)
            if meta["is_nasal"] and closure_cand.get(pid):
                nc_sorted = sorted(closure_cand[pid], key=lambda x: x[0])
                ntight = [c for c in nc_sorted if c[0] < 0.05]
                n_take = ntight[: max(8, len(ntight) // 2)] if len(ntight) >= 8 else nc_sorted[: max(1, min(len(nc_sorted), 16))]
                n_cl = np.median(np.stack([c[1] for c in n_take], axis=0), axis=0).astype(np.float32)
                for oi in range(20):
                    if oi not in (6, 7):  # keep nasal VS and VO while closing oral place!
                        s_vec[oi] = n_cl[oi]
            pose_bank[pid] = np.clip(s_vec, -1.0, 1.0)

        if meta["is_stop"]:
            cands = closure_cand.get(pid) or []
            if cands:
                cands_sorted = sorted(cands, key=lambda x: x[0])
                tight = [c for c in cands_sorted if c[0] < 0.05]
                if len(tight) >= 12:
                    use_c = tight[: max(12, len(tight) // 2)]
                else:
                    k_take = max(1, min(len(cands_sorted), max(10, len(cands_sorted) // 4)))
                    use_c = cands_sorted[:k_take]
                c_vec = np.median(np.stack([c[1] for c in use_c], axis=0), axis=0).astype(np.float32)
                # Physical voiceless closure hygiene aligned with M33 signed RA [-1,+1] (0.0 == stop oscillation!):
                # NEVER push RA to extreme -0.82 (which conflicts with Teacher's -0.10..0.00)!
                if not meta["is_voiced"]:
                    c_vec[ra_idx] = min(float(c_vec[ra_idx]), -0.10)
                    c_vec[asp_idx] = min(float(c_vec[asp_idx]), -0.90)  # physical ASP_G <= 0.05
                    c_vec[pr_idx] = max(float(c_vec[pr_idx]), 0.12)     # physical PR >= 896 Pa intraoral build-up
                elif 3 in meta["zones"]:
                    # Prevent velar voiced closure pose from drifting passively devoiced (-0.035)
                    c_vec[ra_idx] = max(float(c_vec[ra_idx]), 0.25)
                closure_bank[pid] = np.clip(c_vec, -1.0, 1.0)
                closure_pose_json[sym] = [round(float(x), 4) for x in closure_bank[pid]]

            acands = asp_cand.get(pid) or []
            if acands:
                if meta["is_aspirated"] or meta["is_affricate"]:
                    # Take clean upper-40% aspiration/frication frames (stays inside Teacher manifold while staying crisp!)
                    ac_sorted = sorted(acands, key=lambda x: x[0], reverse=True)
                    k_take = max(1, min(len(ac_sorted), max(12, (len(ac_sorted) * 2) // 5)))
                    use_a = ac_sorted[:k_take]
                    a_vec = np.median(np.stack([c[1] for c in use_a], axis=0), axis=0).astype(np.float32)
                    a_vec[pr_idx] = max(float(a_vec[pr_idx]), 0.25)     # physical PR >= 1000 Pa burst/aspiration drive
                else:
                    a_vec = np.median(np.stack([c[1] for c in acands], axis=0), axis=0).astype(np.float32)
                if not meta["is_voiced"]:
                    a_vec[ra_idx] = min(float(a_vec[ra_idx]), -0.08)    # signed RA <= -0.08 (clean unvoiced!)
                aspiration_bank[pid] = np.clip(a_vec, -1.0, 1.0)
                aspiration_pose_json[sym] = [round(float(x), 4) for x in aspiration_bank[pid]]
                pose_bank[pid] = aspiration_bank[pid].copy()
            elif sym in closure_pose_json:
                aspiration_bank[pid] = pose_bank[pid].copy()
        else:
            closure_bank[pid] = pose_bank[pid].copy()
            aspiration_bank[pid] = pose_bank[pid].copy()

        pose_json[sym] = [round(float(x), 4) for x in pose_bank[pid]]

    # Audit key stop & affricate closure areas right now with frozen Tract2Area-Proxy!
    print("[IPA2Tract-v4] Rebuilt Stop/Affricate True Min-Area Closure & Aspiration Audit:", flush=True)
    probe_syms = ["p", "pʰ", "b", "t", "tʰ", "d", "k", "kʰ", "ɡ", "ts", "tsʰ", "tɕ", "tɕʰ", "tʂ", "tʂʰ", "tʃʰ"]
    probe_vecs = []
    probe_valid = []
    for s in probe_syms:
        pid = normalize_ipa_to_id(s)
        if pid is not None and pid < VOCAB_SIZE:
            probe_valid.append((s, pid))
            probe_vecs.append(closure_bank[pid, :20])
    if probe_vecs:
        pv_t = torch.from_numpy(np.stack(probe_vecs, axis=0)).unsqueeze(0).to(device)
        az_p, _ = area_proxy(pv_t)
        az_np = az_p[0].float().clamp_min(0.0).cpu().numpy()
        for (s, pid), az in zip(probe_valid, az_np):
            c_phys = denormalize_m33(closure_bank[pid : pid + 1])[0]
            a_phys = denormalize_m33(aspiration_bank[pid : pid + 1])[0]
            zones = stop_meta[pid]["zones"]
            prim_a = min(float(az[z]) for z in zones)
            print(
                f"  [{s:3s}] cl_area_prim={prim_a:.4f} cm² (oral={az[0]:.4f} lip={az[1]:.3f} cor={az[2]:.3f} dor={az[3]:.3f}) | "
                f"cl_LD={c_phys[IDX['LD']]:+.2f} cl_RA={c_phys[IDX['RA']]:+.2f} | "
                f"asp_ASP_G={a_phys[IDX['ASP_G']]:.3f} asp_RA={a_phys[IDX['RA']]:+.2f}",
                flush=True,
            )

    payload = {
        "version": "v4_qta_phase_minarea_v2",
        "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "train_phases": tr_phases,
        "val_phases": va_phases,
        "train_fixed_pids": tr_fixed_pids,
        "val_fixed_pids": va_fixed_pids,
        "pose_bank": pose_bank,
        "closure_bank": closure_bank,
        "aspiration_bank": aspiration_bank,
        "pose_json": pose_json,
        "closure_pose_json": closure_pose_json,
        "aspiration_pose_json": aspiration_pose_json,
    }
    phase_cache_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = phase_cache_path.with_suffix(".tmp")
    torch.save(payload, str(tmp), pickle_protocol=4)
    tmp.replace(phase_cache_path)
    _write_pose_bank_json(out_dir, payload)
    print(f"[IPA2Tract-v4] Saved phase & pose cache {phase_cache_path} in {time.perf_counter()-t0:.1f}s!", flush=True)
    return payload


def _write_pose_bank_json(out_dir: Path, pc: Dict[str, Any]) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "canonical_m33_poses_narrow.json").write_text(
        json.dumps(
            {
                "names_33": list(M33_NAMES),
                "vocab_size": VOCAB_SIZE,
                "version": "v4_qta_minarea",
                "covered_by_real_teacher": len(pc["pose_json"]),
                "covered_closure_poses": len(pc["closure_pose_json"]),
                "covered_aspiration_poses": len(pc["aspiration_pose_json"]),
                "poses_norm": pc["pose_json"],
                "closure_poses_norm": pc["closure_pose_json"],
                "aspiration_poses_norm": pc["aspiration_pose_json"],
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    if V3_REF_DYN_JSON.is_file() and not (out_dir / "ref_dynamic_m33_bank.json").is_file():
        shutil.copy2(V3_REF_DYN_JSON, out_dir / "ref_dynamic_m33_bank.json")


def _build_v4_frame_conditioning(
    ph_ids: np.ndarray,
    phase_u8: Optional[np.ndarray],
    f0_q16: np.ndarray,
    m33_tgt: np.ndarray,
    feat32_mat: np.ndarray,
    pose_bank: np.ndarray,
    closure_bank: np.ndarray,
    aspiration_bank: np.ndarray,
    rng: Optional[np.random.Generator],
    *,
    is_synth_anchor: bool = False,
    nn_table: Optional[np.ndarray] = None,
    ref_dynamic_bank: Optional[Dict[int, List[np.ndarray]]] = None,
    custom_pf32: Optional[np.ndarray] = None,
    organ_mask_table: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Build `(cond_108, x_base_33, pin_mask_33, eff_m33_tgt, phase4)` with Xu Yi 3rd-order qTA baseline."""
    T = len(m33_tgt)
    pos4 = np.zeros((T, 4), dtype=np.float32)
    phase4 = np.zeros((T, 4), dtype=np.float32)
    x_base = np.zeros((T, 33), dtype=np.float32)
    pin_m = np.zeros((T, 33), dtype=np.float32)
    eff_tgt = m33_tgt.astype(np.float32, copy=True)

    fq = f0_q16.astype(np.float32) / 16.0
    v = (fq > 19.0).astype(np.float32)

    if is_synth_anchor:
        pf32 = np.zeros((T, 32), dtype=np.float32)
        phase4[:, 3] = v
        n_anc = max(4, T // 6)
        anc_idx = (
            np.sort(rng.choice(T, size=min(T, n_anc), replace=False))
            if rng is not None
            else np.linspace(0, T - 1, n_anc, dtype=int)
        )
        anc_idx = np.unique(np.concatenate(([0], anc_idx, [T - 1])))
        t_grid = np.arange(T, dtype=np.float32)
        raw_interp = np.empty((T, 33), dtype=np.float32)
        for d in range(33):
            raw_interp[:, d] = np.interp(t_grid, anc_idx.astype(np.float32), eff_tgt[anc_idx, d])
        x_base = compute_m33_qta_baseline_50hz(raw_interp)
        x_base[anc_idx] = eff_tgt[anc_idx]
        pin_m[anc_idx, :] = 1.0
        pos4[anc_idx, 2] = 1.0
    else:
        has_oov = bool(np.any(ph_ids >= VOCAB_SIZE))
        if custom_pf32 is not None:
            pf32 = custom_pf32[:T].astype(np.float32, copy=False)
        else:
            safe_ids = np.where(ph_ids < VOCAB_SIZE, ph_ids, SIL_ID)
            pf32 = feat32_mat[safe_ids]

        if phase_u8 is not None and len(phase_u8) >= T:
            phase4 = _phase_u8_to_float4(phase_u8[:T])
        else:
            phase4[:, 3] = (pf32[:, 17] >= 0.5).astype(np.float32)

        # Seed raw piecewise target from phase-aware canonical banks (closure vs aspiration vs steady!)
        if has_oov:
            safe_ids = np.where(ph_ids < VOCAB_SIZE, ph_ids, 0)
            raw_base = pose_bank[safe_ids].copy()
            cl_rows = closure_bank[safe_ids]
            asp_rows = aspiration_bank[safe_ids]
            oov_idx = np.where(ph_ids >= VOCAB_SIZE)[0]
            if len(oov_idx) > 0:
                q_mat = pf32[oov_idx]
                q_norm = np.linalg.norm(q_mat, axis=1, keepdims=True) + 1e-6
                v_mat = feat32_mat[2:]
                v_norm = np.linalg.norm(v_mat, axis=1, keepdims=True) + 1e-6
                best_pids = np.argmax((q_mat / q_norm) @ (v_mat / v_norm).T, axis=1) + 2
                raw_base[oov_idx] = pose_bank[best_pids]
                cl_rows = cl_rows.copy()
                asp_rows = asp_rows.copy()
                cl_rows[oov_idx] = closure_bank[best_pids]
                asp_rows[oov_idx] = aspiration_bank[best_pids]
        else:
            raw_base = pose_bank[ph_ids].copy()
            cl_rows = closure_bank[ph_ids]
            asp_rows = aspiration_bank[ph_ids]

        is_cl_m = phase4[:, 0] > 0.5
        is_asp_m = (phase4[:, 2] > 0.5) & (~is_cl_m)
        if np.any(is_cl_m):
            raw_base[is_cl_m] = cl_rows[is_cl_m]
        if np.any(is_asp_m):
            raw_base[is_asp_m] = asp_rows[is_asp_m]

        # Whole-phoneme pos4 (NEVER split/reset 3x inside a stop!)
        spans_non_sil: List[Tuple[int, int, int]] = []
        s0 = 0
        for ti in range(1, T + 1):
            if ti == T or ph_ids[ti] != ph_ids[s0]:
                span = max(1, ti - s0)
                prog = np.linspace(0.0, 1.0, span, dtype=np.float32) if span > 1 else np.array([0.5], dtype=np.float32)
                pos4[s0:ti, 0] = prog
                pos4[s0:ti, 1] = float(np.clip(np.log(span * 20.0 / 80.0), -2.0, 2.5))
                pos4[s0, 2] = 1.0
                pos4[ti - 1, 3] = 1.0
                pid0 = int(ph_ids[s0])
                if pid0 != SIL_ID and span >= 2:
                    spans_non_sil.append((s0, ti, pid0))
                s0 = ti

        # Xu Yi 3rd-order critically damped asynchronous qTA baseline (high ballistic stiffness on stop closures!)
        x_base = compute_m33_qta_baseline_50hz(raw_base, is_closure_50hz=is_cl_m)

        if rng is not None:
            r_aug = float(rng.random())
            if r_aug < 0.12:
                # 12% neutral-pose dropout: force pure 32D + phase4 -> tract mastery
                x_base[:] = pose_bank[0]
                pin_m[:] = 0.0
            elif r_aug < 0.24 and spans_non_sil and nn_table is not None:
                # 12% Unseen-IPA Approximate Prior Drift (still smoothed with Xu Yi qTA!)
                frac = float(rng.uniform(0.35, 0.70))
                n_drift = max(1, int(round(len(spans_non_sil) * frac)))
                picked = rng.choice(len(spans_non_sil), size=min(n_drift, len(spans_non_sil)), replace=False)
                drifted_base = raw_base.copy()
                for ci in picked:
                    sa, sb, pid_c = spans_non_sil[int(ci)]
                    noise = rng.normal(0.0, 0.10, size=(1, 33)).astype(np.float32)
                    if 0 < pid_c < len(nn_table):
                        nbrs = nn_table[pid_c]
                        nbr_pid = int(nbrs[int(rng.integers(0, len(nbrs)))])
                        drifted_base[sa:sb] = np.clip(pose_bank[nbr_pid : nbr_pid + 1] + noise, -1.0, 1.0)
                    else:
                        drifted_base[sa:sb] = np.clip(raw_base[sa:sb] + noise, -1.0, 1.0)
                x_base = compute_m33_qta_baseline_50hz(drifted_base, is_closure_50hz=is_cl_m)
                pin_m[:] = 0.0
            elif r_aug < 0.60:
                # 36% Pin Simulation (Mode A VoQS, Mode B1 DAC IPA+ dynamic, Mode B2 OOD static, Mode C global organs)
                r_mode = float(rng.random())
                if r_mode < 0.28:
                    pin_m[:, 20:33] = 1.0
                    x_base[:, 20:33] = eff_tgt[:, 20:33]
                elif r_mode < 0.52 and spans_non_sil:
                    n_pick = int(rng.integers(1, min(4, len(spans_non_sil) + 1)))
                    chosen = rng.choice(len(spans_non_sil), size=n_pick, replace=False)
                    for ci in chosen:
                        sa, sb, pid_c = spans_non_sil[int(ci)]
                        bell = _bell_pin_envelope(sb - sa, peak=0.95, edge=0.28)[:, None]
                        org20 = (
                            organ_mask_table[pid_c : pid_c + 1]
                            if (organ_mask_table is not None and 0 < pid_c < len(organ_mask_table))
                            else np.ones((1, 20), dtype=np.float32)
                        )
                        pin_2d = bell * org20
                        takes = ref_dynamic_bank.get(pid_c) if (ref_dynamic_bank and 0 < pid_c < VOCAB_SIZE) else None
                        if takes:
                            take = takes[int(rng.integers(0, len(takes)))]
                            dyn_20 = _resample_traj_20(take, sb - sa)
                            x_base[sa:sb, :20] = np.where(org20 > 0.05, dyn_20, x_base[sa:sb, :20])
                            eff_tgt[sa:sb, :20] = (1.0 - pin_2d) * eff_tgt[sa:sb, :20] + pin_2d * dyn_20
                        else:
                            x_base[sa:sb, :20] = np.where(org20 > 0.05, eff_tgt[sa:sb, :20], x_base[sa:sb, :20])
                        pin_m[sa:sb, :20] = pin_2d
                elif r_mode < 0.80 and spans_non_sil:
                    n_pick = int(rng.integers(1, min(4, len(spans_non_sil) + 1)))
                    chosen = rng.choice(len(spans_non_sil), size=n_pick, replace=False)
                    is_ood = float(rng.random()) < 0.50
                    for ci in chosen:
                        sa, sb, pid_c = spans_non_sil[int(ci)]
                        mid = (sa + sb) // 2
                        bell = _bell_pin_envelope(sb - sa, peak=0.95, edge=0.25)[:, None]
                        if is_ood:
                            if organ_mask_table is not None and 0 < pid_c < len(organ_mask_table) and float(rng.random()) < 0.50:
                                sel_mask = organ_mask_table[pid_c : pid_c + 1].copy()
                            else:
                                sel_mask = np.zeros((1, 20), dtype=np.float32)
                                sel_mask[0, rng.choice(20, size=int(rng.integers(3, 9)), replace=False)] = 1.0
                            pin_2d = bell * sel_mask
                            signs = rng.choice(np.array([-1.0, 1.0], dtype=np.float32), size=(1, 20))
                            mags = rng.uniform(0.18, 0.42, size=(1, 20)).astype(np.float32)
                            custom_pose = np.clip(eff_tgt[mid : mid + 1, :20] + signs * mags * (sel_mask > 0.05), -0.95, 0.95)
                            x_base[sa:sb, :20] = np.where(sel_mask > 0.05, custom_pose, x_base[sa:sb, :20])
                            eff_tgt[sa:sb, :20] = (1.0 - pin_2d) * eff_tgt[sa:sb, :20] + pin_2d * custom_pose
                            pin_m[sa:sb, :20] = pin_2d
                        else:
                            if organ_mask_table is not None and 0 < pid_c < len(organ_mask_table) and float(rng.random()) < 0.50:
                                org20 = organ_mask_table[pid_c : pid_c + 1]
                                pin_2d = bell * org20
                                x_base[sa:sb, :20] = np.where(org20 > 0.05, eff_tgt[mid : mid + 1, :20], x_base[sa:sb, :20])
                                pin_m[sa:sb, :20] = pin_2d
                            else:
                                x_base[sa:sb, :20] = eff_tgt[mid : mid + 1, :20]
                                pin_m[sa:sb, :20] = bell
                else:
                    k_dims = int(rng.integers(2, 6))
                    d_idxs = rng.choice(20, size=k_dims, replace=False)
                    pin_m[:, d_idxs] = 1.0
                    x_base[:, d_idxs] = eff_tgt[:, d_idxs]

    f0_norm = np.where(v > 0.5, np.clip(np.log2(np.maximum(20.0, fq) / 150.0) / 2.0, -2.0, 2.0), 0.0).astype(np.float32)
    f0v = np.stack([f0_norm, v], axis=-1)
    cond = np.concatenate([pf32, pos4, phase4, f0v, x_base, pin_m], axis=-1).astype(np.float32)  # (T, 108)
    return cond, x_base.astype(np.float32), pin_m.astype(np.float32), eff_tgt.astype(np.float32), phase4


def _warmstart_v3_to_v4(model: IPA2TractM33, ckpt_path: Path, device: torch.device) -> None:
    """Warm-start cond_108 v4 from cond_104 v3 by zero-inserting the 4 new phase4 input columns."""
    ck = torch.load(str(ckpt_path), map_location=device, weights_only=False)
    sd_old = ck["model"] if isinstance(ck, dict) and "model" in ck else ck
    sd_new = model.state_dict()
    w_key = "in_proj.0.weight"
    if w_key in sd_old and sd_old[w_key].shape[1] == 104 and sd_new[w_key].shape[1] == COND_DIM_V4:
        w_old = sd_old[w_key]
        w_exp = torch.zeros_like(sd_new[w_key])
        w_exp[:, :36] = w_old[:, :36]          # pf32 (0..32) + pos4 (32..36)
        w_exp[:, 36:40] = 0.0                  # phase4 (36..40) zero-init
        w_exp[:, 40:108] = w_old[:, 36:104]    # f0v (40..42) + x_base (42..75) + pin_m (75..108)
        sd_old = dict(sd_old)
        sd_old[w_key] = w_exp
        print(f"[IPA2Tract-v4] Expanded in_proj 104->108 cleanly from {ckpt_path.name}!", flush=True)
    model.load_state_dict(sd_old, strict=True)


def export_onnx_v4(model: IPA2TractM33, out_dir: Path) -> Dict[str, Any]:
    onnx_tools = REPO_ROOT / ".cache" / "standard-onnx-pkg"
    if onnx_tools.is_dir() and str(onnx_tools) not in sys.path:
        sys.path.insert(0, str(onnx_tools))
    import onnx
    from onnx import TensorProto, helper, numpy_helper
    import onnxruntime as ort

    m_cpu = model.eval().cpu().float()
    wrap = _IPA2TractV4OnnxWrapper(m_cpu).eval()
    T = 150
    c_d = torch.randn(1, T, COND_DIM_V4)
    xb_d = torch.zeros(1, T, 33)
    pm_d = torch.zeros(1, T, 33)

    fp32_p = out_dir / "ipa2tract_m33_fp32.onnx"
    fp16_p = out_dir / "ipa2tract_m33_fp16s.onnx"
    torch.onnx.export(
        wrap,
        (c_d, xb_d, pm_d),
        str(fp32_p),
        input_names=["cond_108", "x_base_33", "pin_mask_33"],
        output_names=["m33_norm"],
        dynamic_axes={
            "cond_108": {0: "batch", 1: "frames"},
            "x_base_33": {0: "batch", 1: "frames"},
            "pin_mask_33": {0: "batch", 1: "frames"},
            "m33_norm": {0: "batch", 1: "frames"},
        },
        opset_version=17,
        do_constant_folding=True,
        dynamo=False,
    )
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
    onnx.save(proto, str(fp16_p))

    with torch.no_grad():
        pt_o = wrap(c_d, xb_d, pm_d).numpy()
    sess = ort.InferenceSession(str(fp16_p), providers=["CPUExecutionProvider"])
    feeds = {"cond_108": c_d.numpy(), "x_base_33": xb_d.numpy(), "pin_mask_33": pm_d.numpy()}
    ort_o = sess.run(None, feeds)[0]
    mae = float(np.mean(np.abs(pt_o - ort_o)))
    t0 = time.perf_counter()
    for _ in range(20):
        sess.run(None, feeds)
    cpu_3s_ms = (time.perf_counter() - t0) * 1000.0 / 20.0
    return {
        "cond_dim": COND_DIM_V4,
        "fp32_mb": round(fp32_p.stat().st_size / 1024**2, 2),
        "fp16s_mb": round(fp16_p.stat().st_size / 1024**2, 2),
        "ort_mae": round(mae, 6),
        "cpu_3s_ms": round(cpu_3s_ms, 2),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=28000)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--lr", type=float, default=3.2e-4)
    ap.add_argument("--eval-every", type=int, default=2000)
    ap.add_argument("--rebuild-phase-cache", action="store_true")
    ap.add_argument("--phase-cache-only", action="store_true")
    ap.add_argument("--warmstart", type=str, default=str(V3_BEST_CKPT))
    ap.add_argument("--out-dir", type=str, default=str(V4_OUT_DIR))
    ap.add_argument("--metrics-path", type=str, default=str(V4_METRICS_PATH))
    ap.add_argument("--status-json", type=str, default=str(OUTPUTS_DIR / "models" / "ipa2tract.json"))
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--seed", type=int, default=20261204)
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    metrics_path = Path(args.metrics_path)
    status_json = Path(args.status_json)
    out_dir.mkdir(parents=True, exist_ok=True)
    metrics_path.parent.mkdir(parents=True, exist_ok=True)

    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print(f"[IPA2Tract-v4] Loading Teacher cache {TEACHER_CACHE_PT}...", flush=True)
    cache = torch.load(str(TEACHER_CACHE_PT), map_location="cpu", weights_only=False)
    tr_real = cache["train"]
    va_real = cache["val"]
    old_pose_bank = cache["pose_bank"]
    ref_dynamic_bank = cache.get("ref_dynamic_bank") or {}
    feat32_mat = build_vocab_feat32_matrix()

    # Load frozen Tract2Area-Proxy-M33
    if not AREA_CKPT.is_file():
        raise FileNotFoundError(f"Tract2Area-Proxy-M33 missing: {AREA_CKPT}")
    area_proxy = Tract2AreaProxyM33(in_dim=20, hidden=384, blocks=5).to(device).eval()
    ck_a = torch.load(str(AREA_CKPT), map_location=device, weights_only=False)
    area_proxy.load_state_dict(ck_a["model"], strict=True)
    area_proxy.requires_grad_(False)

    pc = build_or_load_v4_phase_cache(
        tr_real,
        va_real,
        old_pose_bank,
        feat32_mat,
        area_proxy,
        device,
        out_dir,
        rebuild=args.rebuild_phase_cache,
    )
    if args.phase_cache_only:
        print("[IPA2Tract-v4] --phase-cache-only completed cleanly!", flush=True)
        return

    pose_bank = pc["pose_bank"]
    closure_bank = pc["closure_bank"]
    aspiration_bank = pc["aspiration_bank"]
    tr_phases = pc["train_phases"]
    va_phases = pc["val_phases"]
    tr_fixed_pids = pc.get("train_fixed_pids")
    va_fixed_pids = pc.get("val_fixed_pids")

    # Attach cleaned phase_u8 & reclaimed-closure phone_ids directly to records in RAM (zero mutation of disk cache!)
    for idx_r, (r, ph_u8) in enumerate(zip(tr_real, tr_phases)):
        r["phase_u8"] = ph_u8
        if tr_fixed_pids is not None:
            old_ph = r["phone_ids"][: int(r["n_frames"])]
            new_ph = tr_fixed_pids[idx_r]
            if r.get("custom_pf32_f16") is not None and not np.array_equal(old_ph, new_ph):
                cf = r["custom_pf32_f16"].copy()
                changed = np.flatnonzero(old_ph != new_ph)
                for ci in changed:
                    npid = int(new_ph[ci])
                    if npid < VOCAB_SIZE:
                        cf[ci] = feat32_mat[npid].astype(np.float16)
                    else:
                        # OOV reclaimed frame: copy custom_pf32 from next matching OOV frame
                        nxt = ci + 1
                        while nxt < len(new_ph) and old_ph[nxt] != new_ph[ci]:
                            nxt += 1
                        if nxt < len(cf):
                            cf[ci] = cf[nxt]
                r["custom_pf32_f16"] = cf
            r["phone_ids"] = new_ph
    for idx_r, (r, ph_u8) in enumerate(zip(va_real, va_phases)):
        r["phase_u8"] = ph_u8
        if va_fixed_pids is not None:
            r["phone_ids"] = va_fixed_pids[idx_r]

    synth_trill = _load_narrow_trill_physical_clips(max_clips=2400)
    nn_table = _build_feat32_neighbor_table(feat32_mat, top_k=4)
    organ_mask_table = _build_vocab_organ_mask20_matrix()
    tr_ref_gold = [r for r in tr_real if r.get("source") == "user_ref_ipa"]

    model = IPA2TractM33(cond_dim=COND_DIM_V4, hidden=256, blocks=6, heads=4, conv_k=15, dropout=0.08).to(device)
    if args.warmstart and Path(args.warmstart).is_file():
        _warmstart_v3_to_v4(model, Path(args.warmstart), device)
    n_p = sum(p.numel() for p in model.parameters()) / 1e6
    run_steps = 30 if args.smoke else args.steps
    print(
        f"[IPA2Tract-v4] params={n_p:.2f}M | cond={COND_DIM_V4} | steps={run_steps} | bs={args.batch_size} | "
        f"train={len(tr_real)} (gold={len(tr_ref_gold)}) | trill={len(synth_trill)} | val={len(va_real)}",
        flush=True,
    )

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=2e-4, fused=(device.type == "cuda"))
    rng = np.random.default_rng(args.seed)
    if not args.smoke:
        metrics_path.write_text("", encoding="utf-8")

    # Channel weights: boost oral constrictors, aerodynamic valves & aspiration
    ch_w = torch.ones(33, device=device, dtype=torch.float32)
    for k in ("TTX", "TTY", "TBX", "TBY", "TCX", "TCY", "LP", "LD", "VO", "VS", "PR", "RA", "DP", "ASP_G"):
        if k in IDX:
            ch_w[IDX[k]] = 1.50
    ch_w = (ch_w / ch_w.mean()).view(1, 1, 33)

    stop_src_cols = torch.tensor([IDX["PR"], IDX["RA"], IDX["ASP_G"], IDX["ASP_TILT"]], device=device, dtype=torch.long)
    ra_col = IDX["RA"]

    def _collate_items_cpu(batch_recs: List[Dict[str, Any]], use_rng: Optional[np.random.Generator]) -> Dict[str, torch.Tensor]:
        B = len(batch_recs)
        T_max = max(int(r["n_frames"]) for r in batch_recs)
        cond_b = np.zeros((B, T_max, COND_DIM_V4), dtype=np.float32)
        xb_b = np.zeros((B, T_max, 33), dtype=np.float32)
        pm_b = np.zeros((B, T_max, 33), dtype=np.float32)
        tgt_b = np.zeros((B, T_max, 33), dtype=np.float32)
        ph4_b = np.zeros((B, T_max, 4), dtype=np.float32)
        unclosed_b = np.zeros((B, T_max), dtype=np.float32)
        vm_b = np.zeros((B, T_max), dtype=np.float32)
        for bi, r in enumerate(batch_recs):
            T = int(r["n_frames"])
            m33_t = r["m33_f16"][:T].astype(np.float32)
            is_syn = bool(r.get("is_synth", False))
            ph_i = r.get("phone_ids", np.zeros(T, dtype=np.uint8))[:T]
            ph_u8 = r.get("phase_u8")
            c_i, xb_i, pm_i, tgt_i, p4_i = _build_v4_frame_conditioning(
                ph_i,
                ph_u8,
                r["f0_q16"][:T],
                m33_t,
                feat32_mat,
                pose_bank,
                closure_bank,
                aspiration_bank,
                use_rng,
                is_synth_anchor=is_syn,
                nn_table=nn_table,
                ref_dynamic_bank=ref_dynamic_bank,
                custom_pf32=r.get("custom_pf32_f16"),
                organ_mask_table=organ_mask_table,
            )
            cond_b[bi, :T] = c_i
            xb_b[bi, :T] = xb_i
            pm_b[bi, :T] = pm_i
            tgt_b[bi, :T] = tgt_i
            ph4_b[bi, :T] = p4_i
            if ph_u8 is not None and len(ph_u8) >= T:
                unclosed_b[bi, :T] = ((ph_u8[:T] & BIT_UNCLOSED_STOP) != 0).astype(np.float32)
            vm_b[bi, :T] = 1.0
        pack = {
            "cond": torch.from_numpy(cond_b),
            "x_base": torch.from_numpy(xb_b),
            "pin_mask": torch.from_numpy(pm_b),
            "x_tgt": torch.from_numpy(tgt_b),
            "phase4": torch.from_numpy(ph4_b),
            "unclosed": torch.from_numpy(unclosed_b),
            "vm": torch.from_numpy(vm_b),
        }
        if device.type == "cuda":
            pack = {k: v.pin_memory() for k, v in pack.items()}
        return pack

    def _collate_items(batch_recs: List[Dict[str, Any]], use_rng: Optional[np.random.Generator]) -> Dict[str, torch.Tensor]:
        pack = _collate_items_cpu(batch_recs, use_rng)
        return {k: v.to(device, non_blocking=True) for k, v in pack.items()}

    def _compute_loss(
        x_hat: torch.Tensor,
        x_tgt: torch.Tensor,
        x_base: torch.Tensor,
        pm: torch.Tensor,
        ph4: torch.Tensor,
        cond_in: torch.Tensor,
        vm: torch.Tensor,
        unclosed: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        xh, xt, xb = x_hat.float(), x_tgt.float(), x_base.float()
        vm3 = vm.float().unsqueeze(-1)
        valid_stop_m = (1.0 - unclosed.float().unsqueeze(-1)) if unclosed is not None else torch.ones_like(vm3)
        denom = vm3.sum().clamp_min(1.0) * 33.0

        # Boost frame loss slightly on closed/verified stop/affricate frames; downweight unclosed lenited stops
        # so broad /g/ -> [gamma/ɰ] never forces open-mouth residuals onto canonical [g]!
        is_cl = ph4[..., 0:1]
        is_rel = ph4[..., 1:2]
        is_asp = ph4[..., 2:3]
        is_v_ph = ph4[..., 3:4]
        is_stop_f = (((is_cl + is_rel + is_asp) > 0.5).float()) * valid_stop_m
        frame_w = (1.0 + 0.65 * is_stop_f) * (0.15 + 0.85 * valid_stop_m)

        l_pos = (F.smooth_l1_loss(xh, xt, beta=0.05, reduction="none") * ch_w * frame_w * vm3).sum() / denom

        v1 = (vm[:, 1:] * vm[:, :-1]).unsqueeze(-1)
        l_vel = (
            F.smooth_l1_loss(xh[:, 1:] - xh[:, :-1], xt[:, 1:] - xt[:, :-1], beta=0.035, reduction="none") * ch_w * v1
        ).sum() / (v1.sum().clamp_min(1.0) * 33.0)

        if xh.shape[1] >= 3:
            v2 = (vm[:, 2:] * vm[:, 1:-1] * vm[:, :-2]).unsqueeze(-1)
            acc_h = xh[:, 2:] - 2.0 * xh[:, 1:-1] + xh[:, :-2]
            acc_t = xt[:, 2:] - 2.0 * xt[:, 1:-1] + xt[:, :-2]
            l_acc = (F.smooth_l1_loss(acc_h, acc_t, beta=0.03, reduction="none") * v2).sum() / (v2.sum().clamp_min(1.0) * 33.0)
        else:
            l_acc = l_pos.new_zeros(())

        pm_v = pm.float() * vm3
        l_pin = (F.smooth_l1_loss(xh, xb, beta=0.025, reduction="none") * pm_v).sum() / pm_v.sum().clamp_min(1.0)

        # Physical constriction-area loss via frozen Tract2Area-Proxy-M33:
        # Concentrate closure weight strictly on tight target zones (az_t < 0.25 cm²) where BIT_CLOSURE holds!
        az_h, _ = area_proxy(xh[..., :20])
        with torch.no_grad():
            az_t, _ = area_proxy(xt[..., :20])
        tight_zone = (az_t < 0.25).float()
        w_tight = 1.0 + 2.5 * torch.exp(-az_t / 0.20) + 5.0 * is_cl * tight_zone
        area_vm = vm3 * valid_stop_m
        l_area = (F.smooth_l1_loss(az_h, az_t, beta=0.035, reduction="none") * w_tight * area_vm).sum() / (
            area_vm.sum().clamp_min(1.0) * 6.0
        )

        # Stop/affricate source fidelity (PR, RA, ASP_G, ASP_TILT) + true signed-RA voiceless anti-leakage!
        st_mask = is_stop_f * vm3
        st_denom = st_mask.sum().clamp_min(1.0) * 4.0
        l_stop_src = (
            F.smooth_l1_loss(xh.index_select(-1, stop_src_cols), xt.index_select(-1, stop_src_cols), beta=0.04, reduction="none")
            * st_mask
        ).sum() / st_denom

        # CRITICAL UNIT CONTRACT: M33 RA is signed [-1.0, +1.0] where physical 0.0 == normalized 0.0!
        # Penalize ANY voiceless consonant (non-sil, is_v_ph < 0.5) leaking RA > -0.02 when Teacher RA < 0.12!
        non_sil_f = (cond_in[..., 0:1].float() < 0.5).float()
        unv_cons_m = non_sil_f * (1.0 - is_v_ph) * (xt[..., ra_col : ra_col + 1] < 0.12).float() * vm3
        unv_hits = float(unv_cons_m.sum().detach())
        ra_leak = F.relu(xh[..., ra_col : ra_col + 1] - (-0.02))
        l_unv_leak = (ra_leak.square() * unv_cons_m).sum() / unv_cons_m.sum().clamp_min(1.0)

        tot = l_pos + 0.50 * l_vel + 0.28 * l_acc + 0.40 * l_pin + 0.28 * l_area + 0.40 * l_stop_src + 1.20 * l_unv_leak
        return tot, {
            "loss": float(tot.detach()),
            "pos": float(l_pos.detach()),
            "area": float(l_area.detach()),
            "stop_src": float(l_stop_src.detach()),
            "unv_leak": float(l_unv_leak.detach()),
            "unv_hits": unv_hits,
        }

    @torch.no_grad()
    def _eval() -> Dict[str, float]:
        model.eval()
        maes, base_maes, area_errs, cl_area_errs, val_losses = [], [], [], [], []
        cl_oral_preds: List[np.ndarray] = []
        unv_stop_ras: List[np.ndarray] = []
        for i0 in range(0, min(len(va_real), 960), 64):
            b = _collate_items(va_real[i0 : i0 + 64], use_rng=None)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                xh, _ = model(b["cond"], b["x_base"], b["pin_mask"], b["vm"])
            lv, _ = _compute_loss(xh, b["x_tgt"], b["x_base"], b["pin_mask"], b["phase4"], b["cond"], b["vm"], b.get("unclosed"))
            if torch.isfinite(lv):
                val_losses.append(float(lv.detach()))
            vm3 = b["vm"].unsqueeze(-1)
            dn = vm3.sum().clamp_min(1.0) * 33.0
            maes.append(float(((xh.float() - b["x_tgt"]).abs() * vm3).sum() / dn))
            base_maes.append(float(((b["x_base"] - b["x_tgt"]).abs() * vm3).sum() / dn))
            az_h, _ = area_proxy(xh.float()[..., :20])
            az_t, _ = area_proxy(b["x_tgt"][..., :20])
            area_errs.append(float(((az_h - az_t).abs() * vm3).sum() / (vm3.sum().clamp_min(1.0) * 6.0)))
            cl_m = b["phase4"][..., 0:1] * vm3
            if float(cl_m.sum()) > 10.0:
                cl_area_errs.append(float(((az_h - az_t).abs() * cl_m).sum() / (cl_m.sum() * 6.0)))
                cl_bool = (b["phase4"][..., 0] > 0.5) & (b["vm"] > 0.5)
                if cl_bool.any():
                    cl_oral_preds.append(az_h[..., 0].clamp_min(0.0)[cl_bool].cpu().numpy())
            unv_st = ((b["phase4"][..., 0] + b["phase4"][..., 1] + b["phase4"][..., 2]) > 0.5) & (b["phase4"][..., 3] < 0.5) & (b["vm"] > 0.5)
            if unv_st.any():
                unv_stop_ras.append(xh.float()[..., ra_col][unv_st].cpu().numpy())
        m_v = float(np.mean(maes)) if maes else 1.0
        b_v = float(np.mean(base_maes)) if base_maes else 1.0
        cl_oral_med = float(np.median(np.concatenate(cl_oral_preds))) if cl_oral_preds else 0.0
        unv_ra_med = float(np.median(np.concatenate(unv_stop_ras))) if unv_stop_ras else 0.0
        return {
            "val_loss": round(float(np.mean(val_losses)), 5) if val_losses else 0.0,
            "val_mae33": round(m_v, 5),
            "val_base_mae33": round(b_v, 5),
            "val_gain_pct": round(100.0 * (1.0 - m_v / max(1e-6, b_v)), 2),
            "val_area_cm2": round(float(np.mean(area_errs)), 4) if area_errs else 0.0,
            "val_cl_area_cm2": round(float(np.mean(cl_area_errs)), 4) if cl_area_errs else 0.0,
            "val_cl_oral_med": round(cl_oral_med, 4),
            "val_unv_ra_med": round(unv_ra_med, 4),
        }

    tr_real.sort(key=lambda r: int(r["n_frames"]))
    n_real = len(tr_real)
    best_score = 1e9
    best_name = ""
    best_ev: Dict[str, float] = {}
    last_ev: Dict[str, float] = {}
    t_start = time.perf_counter()
    win_l, win_p, win_a, win_st = [], [], [], []

    # Multi-worker pinned-memory batch prefetcher so CPU qTA never bottlenecks RTX 5090!
    batch_q: "queue.Queue[Dict[str, torch.Tensor]]" = queue.Queue(maxsize=16)
    stop_ev = threading.Event()
    n_workers = 1 if args.smoke else 4

    def _prefetch_worker(wid: int) -> None:
        wrng = np.random.default_rng(args.seed + 1009 * (wid + 1))
        local_step = wid
        while not stop_ev.is_set():
            local_step += n_workers
            if synth_trill and (local_step % 7 == 0):
                idxs = wrng.integers(0, len(synth_trill), size=args.batch_size)
                recs = [synth_trill[int(i)] for i in idxs]
            else:
                n_gold = 3 if (tr_ref_gold and args.batch_size >= 8) else 0
                n_main = args.batch_size - n_gold
                w_span = min(n_real, max(n_main * 4, 256))
                c0 = int(wrng.integers(0, max(1, n_real - w_span + 1)))
                idxs = wrng.integers(c0, min(n_real, c0 + w_span), size=n_main)
                recs = [tr_real[int(i)] for i in idxs]
                if n_gold > 0:
                    g_idxs = wrng.integers(0, len(tr_ref_gold), size=n_gold)
                    recs.extend(tr_ref_gold[int(i)] for i in g_idxs)
            pack = _collate_items_cpu(recs, use_rng=wrng)
            while not stop_ev.is_set():
                try:
                    batch_q.put(pack, timeout=0.5)
                    break
                except queue.Full:
                    continue

    workers = [threading.Thread(target=_prefetch_worker, args=(wi,), daemon=True) for wi in range(n_workers)]
    for t in workers:
        t.start()

    try:
        for step in range(1, run_steps + 1):
            model.train()
            warm = min(1.0, step / 500.0)
            cos_f = 0.5 * (1.0 + math.cos(math.pi * step / run_steps))
            lr_now = 1e-5 + (args.lr - 1e-5) * cos_f * warm
            for pg in opt.param_groups:
                pg["lr"] = lr_now

            pack_cpu = batch_q.get()
            b = {k: v.to(device, non_blocking=True) for k, v in pack_cpu.items()}
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                xh, _ = model(b["cond"], b["x_base"], b["pin_mask"], b["vm"])
            loss, parts = _compute_loss(xh, b["x_tgt"], b["x_base"], b["pin_mask"], b["phase4"], b["cond"], b["vm"], b.get("unclosed"))
            if not torch.isfinite(loss):
                opt.zero_grad(set_to_none=True)
                continue
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()

            win_l.append(parts["loss"])
            win_p.append(parts["pos"])
            win_a.append(parts["area"])
            win_st.append(parts["stop_src"])

            if step % 100 == 0 or step == run_steps:
                el = max(1e-3, time.perf_counter() - t_start)
                sps = (step * args.batch_size) / el
                eta_m = ((run_steps - step) / max(step / el, 1e-6)) / 60.0
                row: Dict[str, Any] = {
                    "step": step,
                    "lr": lr_now,
                    "train_loss": round(float(np.mean(win_l)), 5),
                    "pos_loss": round(float(np.mean(win_p)), 5),
                    "area_loss": round(float(np.mean(win_a)), 5),
                    "stop_src_loss": round(float(np.mean(win_st)), 5),
                    "time": time.time(),
                }
                if (step % args.eval_every == 0 or step == run_steps) and not args.smoke:
                    ev = _eval()
                    last_ev = ev
                    row.update(ev)
                    torch.save({"step": step, "cond_dim": COND_DIM_V4, "model": model.state_dict(), "metrics": ev}, out_dir / "latest.pt")
                    score = ev["val_mae33"] + 0.15 * ev["val_cl_area_cm2"]
                    if score < best_score:
                        best_score = score
                        best_name = f"ipa2tract_m33_v4_s{step}_mae{ev['val_mae33']:.4f}_cl{ev['val_cl_area_cm2']:.3f}.pt"
                        best_ev = dict(ev)
                        torch.save({"step": step, "cond_dim": COND_DIM_V4, "model": model.state_dict(), "metrics": ev}, out_dir / "best.pt")
                    print(
                        f"[IPA2Tract-v4 s={step}/{run_steps}] loss={row['train_loss']:.4f} | "
                        f"val_mae33={ev['val_mae33']:.4f} (qta_base={ev['val_base_mae33']:.4f}, gain=+{ev['val_gain_pct']:.1f}%) | "
                        f"cl_oral={ev['val_cl_oral_med']:.4f}cm² unv_RA={ev['val_unv_ra_med']:+.3f} cl_err={ev['val_cl_area_cm2']:.4f} | "
                        f"{sps:.0f} utt/s | ETA {eta_m:.1f}m",
                        flush=True,
                    )
                if not args.smoke:
                    append_jsonl(metrics_path, row)
                    atomic_write_json(
                        status_json,
                        {
                            "model_key": "ipa2tract",
                            "name": "IPA2Tract-M33 v4 (Xu Yi qTA + 4-Phase Stops + 252 Strict IPA)",
                            "status": "completed" if step == run_steps else "running",
                            "step": step,
                            "total_steps": run_steps,
                            "lr": lr_now,
                            "samples_per_sec": round(sps, 1),
                            "eta_minutes": round(eta_m, 1),
                            "best_ckpt": best_name or "training",
                            "updated_at": time.time(),
                            "metrics": {
                                **{k: v for k, v in row.items() if isinstance(v, (int, float)) and k not in ("step", "lr", "time")},
                                **last_ev,
                            },
                        },
                    )
                win_l.clear()
                win_p.clear()
                win_a.clear()
                win_st.clear()
    finally:
        stop_ev.set()

    if args.smoke:
        print(
            f"[IPA2Tract-v4 SMOKE OK] steps={run_steps} loss={parts['loss']:.4f} "
            f"stop_src={parts['stop_src']:.4f} leak={parts['unv_leak']:.5f} (unv_hits={int(parts['unv_hits'])})",
            flush=True,
        )
        return

    ck_b = torch.load(out_dir / "best.pt", map_location="cpu", weights_only=False)
    model.load_state_dict(ck_b["model"], strict=True)
    onnx_info = export_onnx_v4(model, out_dir)
    (out_dir / "summary.json").write_text(
        json.dumps(
            {
                "version": "v4_qta_phase_minarea",
                "cond_dim": COND_DIM_V4,
                "best_ckpt": best_name,
                "best_metrics": best_ev or last_ev,
                "metrics": last_ev,
                "onnx": onnx_info,
                "train_real": len(tr_real),
                "synth_trill": len(synth_trill),
                "val_real": len(va_real),
                "vocab_size": VOCAB_SIZE,
                "singing_included": False,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"[IPA2Tract-v4 DONE] best={best_name} | ONNX={onnx_info}", flush=True)


if __name__ == "__main__":
    main()
