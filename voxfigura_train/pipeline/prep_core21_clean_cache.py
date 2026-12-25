"""Step D4_v21 (Core 2.1): Clean No-Fortis Contract Cache & Pure Real-Human Pose Bank v2.1.

Reads frozen Step D4 outputs (`core2_strict_cache/core2_real_contract_cache.pt` and
`core2_d2_anchors_cache.pt`) strictly READ-ONLY, and writes clean Core 2.1 assets into
`${VOXFIGURA_DATA_ROOT}/core21_clean_cache\\` (or `outputs/smoke_core21_d4/` for `--smoke`):
  1. Remaps all 6 Korean fortis U+0348 symbols (`p͈,t͈,k͈,s͈,ɕ͈,tɕ͈`) -> plain (`p,t,k,s,ɕ,tɕ`)
     across train & val `phone_ids`, asserting 0 remaining U+0348 frames and updating
     `leakage_audit.json`.
  2. Filters `core2_d2_anchors_cache.pt` (for T1 Vox2Align ONLY) to drop ALL `F3` clips
     and ANY clip containing U+0348, asserting 0 U+0348 frames remain.
  3. Rebuilds `canonical_m33_poses_narrow_v21.json` 100% from real human speech (`79,971`
     clean train utterances) via frozen `Tract2AreaProxyM33`, with ZERO D2 VTL merging
     and unbiased plain-stop release sampling, keeping all Core 2.0 anti-nasal-leak
     and voiceless-closure invariants intact, and preserving `feat32` / Core 1.0.0 schema.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import json
import os
from pathlib import Path
import shutil
import sys

# VoxFigura-Core-Training self-contained path bootstrap
from voxfigura_train.config import bootstrap_paths as _vf_bootstrap_paths
_vf_bootstrap_paths()
import time
from typing import Any
from uuid import uuid4

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent
REPO_ROOT = ROOT.parents[1]
ENGINE_DIR = REPO_ROOT / "engine"
ENGINE_SRC = ENGINE_DIR / "model_bundle" / "src"
for p_str in (str(ROOT), str(ENGINE_DIR), str(ENGINE_SRC)):
    if Path(p_str).is_dir() and p_str not in sys.path:
        sys.path.insert(0, p_str)

from m33_contract import M33_INDEX as IDX, M33_NAMES  # noqa: E402
from train_ipa2tract_m33_v4 import (  # noqa: E402
    BIT_ASPIRATION,
    BIT_CLOSURE,
    BIT_RELEASE,
    BIT_VOICED,
)
from train_tract2area_m33 import Tract2AreaProxyM33  # noqa: E402
from vox2align_m33_vocab import ALIGN_M33_VOCAB, SIL_ID, VOCAB_SIZE, build_vocab_feat32_matrix  # noqa: E402

if "verify_m33_native" in sys.modules:
    raise RuntimeError("verify_m33_native must NEVER be imported by prep_core21_clean_cache.py")

CORPUS_ROOT = Path(os.environ.get("M33_CORPUS_ROOT", os.environ.get("VOXFIGURA_DATA_ROOT", "data")))
SRC_CACHE_DIR = CORPUS_ROOT / "core2_strict_cache"
OUT_ROOT = CORPUS_ROOT / "core21_clean_cache"
SMOKE_OUT = ROOT / "outputs" / "smoke_core21_d4"
AREA_CKPT = ROOT / "outputs" / "checkpoints" / "tract2area_m33" / "best.pt"
REF_DYN_BANK_SRC = ENGINE_DIR / "model_bundle" / "models" / "IPA2Tract-Lite" / "ref_dynamic_m33_bank.json"

FORTIS_PAIR_SYMS: tuple[tuple[str, str], ...] = (
    ("p͈", "p"),
    ("t͈", "t"),
    ("k͈", "k"),
    ("s͈", "s"),
    ("ɕ͈", "ɕ"),
    ("tɕ͈", "tɕ"),
)


def _atomic_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False)
    tmp = path.parent / f".{path.name}.{os.getpid()}.{uuid4().hex[:8]}.tmp"
    try:
        tmp.write_text(text, encoding="utf-8")
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            try:
                tmp.unlink()
            except OSError:
                pass


def _atomic_torch_save(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.parent / f".{path.name}.{os.getpid()}.{uuid4().hex[:8]}.tmp"
    try:
        torch.save(payload, tmp)
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            try:
                tmp.unlink()
            except OSError:
                pass


def _classify_vocab_meta_v21(feat32_mat: np.ndarray) -> dict[int, dict[str, Any]]:
    """Derive exact stop/nasal/vowel/zone metadata strictly from 32D phonological matrix."""
    meta: dict[int, dict[str, Any]] = {}
    nasal_bank_syms = frozenset(("m", "n", "ɳ", "ɲ", "ŋ", "ɴ"))
    for pid in range(VOCAB_SIZE):
        sym = ALIGN_M33_VOCAB[pid]
        f = feat32_mat[pid]
        is_sil = (pid <= SIL_ID) or (float(f[0]) >= 0.5)
        is_vowel = (not is_sil) and (float(f[1]) >= 0.5)
        is_affricate = (not is_sil) and (float(f[12]) >= 0.5)
        is_stop = (not is_sil) and (float(f[10]) >= 0.45 or is_affricate)
        is_aspirated = (not is_sil) and (float(f[18]) >= 0.5)
        is_voiced = (not is_sil) and (float(f[17]) >= 0.5)
        is_nasal = (not is_sil) and (float(f[13]) >= 0.5)
        is_nasal_release = (not is_sil) and (is_nasal or ("ⁿ" in sym) or ("\u0303" in sym))
        is_nasal_bank = (not is_sil) and is_nasal and (sym in nasal_bank_syms)
        if float(f[3]) >= 0.5:
            zones: tuple[int, ...] = (1,)
        elif float(f[7]) >= 0.5 and float(f[5]) >= 0.4:
            zones = (2, 3)
        elif float(f[5]) >= 0.5:
            zones = (2,)
        elif float(f[7]) >= 0.5 or float(f[8]) >= 0.5:
            zones = (3,)
        elif float(f[9]) >= 0.5:
            zones = (4,)
        else:
            zones = (0,)
        meta[pid] = {
            "sym": sym,
            "is_sil": is_sil,
            "is_vowel": is_vowel,
            "is_stop": is_stop,
            "is_affricate": is_affricate,
            "is_aspirated": is_aspirated,
            "is_voiced": is_voiced,
            "is_nasal": is_nasal,
            "is_nasal_release": is_nasal_release,
            "is_nasal_bank": is_nasal_bank,
            "zones": zones,
        }
    return meta


def _build_fortis_lut() -> tuple[np.ndarray, set[int]]:
    s2i = {s: i for i, s in enumerate(ALIGN_M33_VOCAB)}
    lut = np.arange(256, dtype=np.uint8)
    f_ids: set[int] = set()
    for src_s, dst_s in FORTIS_PAIR_SYMS:
        sid, did = s2i[src_s], s2i[dst_s]
        lut[sid] = np.uint8(did)
        f_ids.add(sid)
    # Catch any stray U+0348 symbol if present in future vocab
    for i, sym in enumerate(ALIGN_M33_VOCAB):
        if "\u0348" in sym and i not in f_ids:
            base = sym.replace("\u0348", "")
            if base in s2i:
                lut[i] = np.uint8(s2i[base])
                f_ids.add(i)
    return lut, f_ids


def _remap_and_validate_records(
    recs: list[dict[str, Any]],
    lut: np.ndarray,
    fortis_ids: set[int],
    drop_fortis_clips: bool = False,
) -> tuple[list[dict[str, Any]], int, int, int]:
    """Remap U+0348 IDs or drop clips (for D2 F3), verifying finite contract tensors."""
    kept: list[dict[str, Any]] = []
    frames_before = 0
    frames_after = 0
    dropped = 0
    for r in recs:
        T = int(r["n_frames"])
        ph = r["phone_ids"][:T].astype(np.uint8)
        has_f = sum(int(np.sum(ph == fid)) for fid in fortis_ids)
        frames_before += has_f
        is_f3 = str(r.get("family_id", "")).strip().upper() in ("3", "F3") or "_f3_" in str(r.get("utt_id", "")).lower()
        if drop_fortis_clips and (has_f > 0 or is_f3):
            dropped += 1
            continue
        r_new = dict(r)
        if has_f > 0:
            ph = lut[ph]
            r_new["phone_ids"] = ph
        r_new.pop("is_fortis_spillover", None)
        frames_after += sum(int(np.sum(ph == fid)) for fid in fortis_ids)
        for fk in ("m33_f16", "gamma_obs_vo", "phi_shunt"):
            if fk in r_new and not np.all(np.isfinite(r_new[fk][:T].astype(np.float32))):
                raise ValueError(f"Non-finite {fk} in {r_new.get('utt_id')}")
        kept.append(r_new)
    return kept, frames_before, frames_after, dropped


@torch.inference_mode()
def _collect_pure_real_poses(
    tr_recs: list[dict[str, Any]],
    feat32_mat: np.ndarray,
    stop_meta: dict[int, dict[str, Any]],
    area_proxy: Tract2AreaProxyM33,
    device: torch.device,
) -> dict[str, Any]:
    """Collect 100% real-human pose bank v2.1 (zero D2 VTL blending)."""
    ra_idx, asp_idx, pr_idx, vo_idx = IDX["RA"], IDX["ASP_G"], IDX["PR"], IDX["VO"]

    closure_cand: dict[int, list[tuple[float, np.ndarray]]] = defaultdict(list)
    asp_cand: dict[int, list[tuple[float, np.ndarray]]] = defaultdict(list)
    steady_cand: dict[int, list[np.ndarray]] = defaultdict(list)
    steady_cand_clean: dict[int, list[np.ndarray]] = defaultdict(list)
    seen_cl: dict[int, int] = defaultdict(int)
    seen_asp: dict[int, int] = defaultdict(int)
    seen_st: dict[int, int] = defaultdict(int)
    seen_sc: dict[int, int] = defaultdict(int)
    res_rng = np.random.default_rng(20261211)

    def _r_add(bank: dict[int, list[Any]], seen: dict[int, int], pid: int, item: Any, cap: int) -> None:
        seen[pid] += 1
        lst = bank[pid]
        if len(lst) < cap:
            lst.append(item)
        else:
            j = int(res_rng.integers(0, seen[pid]))
            if j < cap:
                lst[j] = item

    def _is_nasal(pid: int) -> bool:
        return (pid < VOCAB_SIZE) and bool(stop_meta[pid]["is_nasal"])

    # Compute areas in length-sorted batches on GPU (fast, ~3-5 s for 80k clips)
    order = sorted(range(len(tr_recs)), key=lambda idx: int(tr_recs[idx]["n_frames"]))
    batch_sz = 256
    for i0 in range(0, len(order), batch_sz):
        idxs = order[i0 : i0 + batch_sz]
        B = len(idxs)
        T_max = max(int(tr_recs[k]["n_frames"]) for k in idxs)
        m20 = np.zeros((B, T_max, 20), dtype=np.float32)
        for bi, ridx in enumerate(idxs):
            T = int(tr_recs[ridx]["n_frames"])
            m20[bi, :T] = tr_recs[ridx]["m33_f16"][:T, :20].astype(np.float32)
        m20_t = torch.from_numpy(m20).to(device, non_blocking=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16) if device.type == "cuda" else torch.amp.autocast("cpu", enabled=False):
            ar6_t, _ = area_proxy(m20_t)
        ar6_b = ar6_t.float().clamp_min(0.0).cpu().numpy()

        for bi, ridx in enumerate(idxs):
            rec = tr_recs[ridx]
            T = int(rec["n_frames"])
            ph = rec["phone_ids"][:T]
            sub = rec["subphase_mask"][:T]
            m33_n = rec["m33_f16"][:T].astype(np.float32)
            ar6 = ar6_b[bi, :T]
            asp_01 = (m33_n[:, asp_idx] + 1.0) * 0.5
            ra_phys = m33_n[:, ra_idx]

            s0 = 0
            prev_pid = SIL_ID
            for ti in range(1, T + 1):
                if ti == T or int(ph[ti]) != int(ph[s0]):
                    pid = int(ph[s0])
                    next_pid = int(ph[ti]) if ti < T else SIL_ID
                    span = ti - s0
                    if 1 < pid < VOCAB_SIZE and span >= 2:
                        m = stop_meta[pid]
                        adj_nasal = _is_nasal(prev_pid) or _is_nasal(next_pid)
                        zs = m["zones"]
                        a_p = ar6[s0:ti, zs[0]] if len(zs) == 1 else np.minimum(ar6[s0:ti, zs[0]], ar6[s0:ti, zs[1]])
                        if m["is_stop"]:
                            cl_mask = (sub[s0:ti] & BIT_CLOSURE) != 0
                            if cl_mask.any():
                                k_cl = int(np.argmin(np.where(cl_mask, a_p, 99.0)))
                                _r_add(closure_cand, seen_cl, pid, (float(a_p[k_cl]), m33_n[s0 + k_cl].copy()), 4000)
                            rel_mask = ((sub[s0:ti] & (BIT_RELEASE | BIT_ASPIRATION)) != 0)
                            if rel_mask.any():
                                rel_idxs = np.flatnonzero(rel_mask)
                                if m["is_aspirated"]:
                                    # Strictly aspirated stops/affricates only: peak aspiration among release/aspiration frames
                                    sc = asp_01[s0:ti][rel_idxs] - (0.35 * np.maximum(0.0, ra_phys[s0:ti][rel_idxs]) if not m["is_voiced"] else 0.0)
                                    k_post = int(rel_idxs[int(np.argmax(sc))])
                                else:
                                    # Plain stops & unaspirated affricates: median release frame without PR high-pressure bias
                                    k_post = int(rel_idxs[len(rel_idxs) // 2])
                                _r_add(asp_cand, seen_asp, pid, (float(asp_01[s0 + k_post]), m33_n[s0 + k_post].copy()), 3000)
                        else:
                            if m["is_nasal"]:
                                k_nas = int(np.argmin(a_p))
                                _r_add(closure_cand, seen_cl, pid, (float(a_p[k_nas]), m33_n[s0 + k_nas].copy()), 4000)
                            mid = (s0 + ti) // 2
                            is_nonnasal_oral = not m["is_nasal"]
                            if (not adj_nasal) and is_nonnasal_oral:
                                _r_add(steady_cand_clean, seen_sc, pid, m33_n[mid].copy(), 1500)
                            if ((not m["is_vowel"]) or (not is_nonnasal_oral) or (not adj_nasal)):
                                _r_add(steady_cand, seen_st, pid, m33_n[mid].copy(), 1500)
                    elif pid == SIL_ID:
                        _r_add(steady_cand, seen_st, SIL_ID, m33_n[(s0 + ti) // 2].copy(), 1500)
                    prev_pid = pid
                    s0 = ti

    pose_bank = np.zeros((VOCAB_SIZE, 33), dtype=np.float32)
    closure_bank = np.zeros((VOCAB_SIZE, 33), dtype=np.float32)
    asp_bank = np.zeros((VOCAB_SIZE, 33), dtype=np.float32)

    all_s = [v for lst in steady_cand.values() for v in lst[:20]]
    global_med = np.median(np.stack(all_s, axis=0), axis=0).astype(np.float32) if all_s else np.zeros(33, dtype=np.float32)
    pose_bank[0] = global_med
    pose_bank[SIL_ID] = np.median(np.stack(steady_cand[SIL_ID], axis=0), axis=0) if steady_cand.get(SIL_ID) else global_med

    closure_pose_json: dict[str, list[float]] = {}
    asp_pose_json: dict[str, list[float]] = {}
    pop_stops: list[int] = []

    # Pass A: real stop closures & aspiration/release poses
    for pid, sym in enumerate(ALIGN_M33_VOCAB):
        if pid <= SIL_ID or not stop_meta[pid]["is_stop"]:
            continue
        m = stop_meta[pid]
        cands = closure_cand.get(pid) or []
        if cands:
            c_sorted = sorted(cands, key=lambda x: x[0])
            tight = [c for c in c_sorted if c[0] < 0.05]
            use_c = tight[: max(12, len(tight) // 2)] if len(tight) >= 12 else c_sorted[: max(1, min(len(c_sorted), max(10, len(c_sorted) // 4)))]
            c_vec = np.median(np.stack([c[1] for c in use_c], axis=0), axis=0).astype(np.float32)
            if not m["is_voiced"]:
                c_vec[ra_idx] = min(float(c_vec[ra_idx]), -0.10)
                c_vec[asp_idx] = min(float(c_vec[asp_idx]), -0.90)
                c_vec[pr_idx] = max(float(c_vec[pr_idx]), 0.10)
            elif sym == "ɡ" or (3 in m["zones"]):
                c_vec[ra_idx] = max(float(c_vec[ra_idx]), 0.3501)
            if not m["is_nasal_release"]:
                c_vec[vo_idx] = min(float(c_vec[vo_idx]), -0.875)
            closure_bank[pid] = np.clip(c_vec, -1.0, 1.0)
            closure_pose_json[sym] = [round(float(x), 4) for x in closure_bank[pid]]
            pop_stops.append(pid)

        acands = asp_cand.get(pid) or []
        if acands:
            if m["is_aspirated"]:
                ac_sorted = sorted(acands, key=lambda x: x[0], reverse=True)
                use_a = ac_sorted[: max(1, min(len(ac_sorted), max(12, (len(ac_sorted) * 2) // 5)))]
                a_vec = np.median(np.stack([c[1] for c in use_a], axis=0), axis=0).astype(np.float32)
                a_vec[pr_idx] = min(0.48, max(float(a_vec[pr_idx]), 0.25))
            else:
                a_vec = np.median(np.stack([c[1] for c in acands], axis=0), axis=0).astype(np.float32)
                a_vec[pr_idx] = min(float(a_vec[pr_idx]), 0.30)
            if not m["is_voiced"]:
                a_vec[ra_idx] = min(float(a_vec[ra_idx]), -0.10)
            if not m["is_nasal_release"]:
                a_vec[vo_idx] = min(float(a_vec[vo_idx]), -0.875)
            asp_bank[pid] = np.clip(a_vec, -1.0, 1.0)
            asp_pose_json[sym] = [round(float(x), 4) for x in asp_bank[pid]]

    # Pass B: steady poses & matched NN fallbacks (no fortis-specific branches)
    for pid, sym in enumerate(ALIGN_M33_VOCAB):
        if pid <= SIL_ID:
            continue
        m = stop_meta[pid]
        if m["is_stop"]:
            if sym not in closure_pose_json:
                q = feat32_mat[pid]
                qn = float(np.linalg.norm(q)) + 1e-6
                best_sim = -1e9
                best_c = global_med.copy()
                for opid in pop_stops:
                    om = stop_meta[opid]
                    if om["is_nasal_release"] != m["is_nasal_release"]:
                        continue
                    bonus = (0.35 if om["is_voiced"] == m["is_voiced"] else 0.0) + (0.25 if om["zones"] == m["zones"] else 0.0)
                    o = feat32_mat[opid]
                    sim = float(np.dot(q, o) / (qn * (float(np.linalg.norm(o)) + 1e-6))) + bonus
                    if sim > best_sim:
                        best_sim = sim
                        best_c = closure_bank[opid].copy()
                if not m["is_voiced"]:
                    best_c[ra_idx] = min(float(best_c[ra_idx]), -0.10)
                    best_c[asp_idx] = min(float(best_c[asp_idx]), -0.90)
                    best_c[pr_idx] = max(float(best_c[pr_idx]), 0.10)
                elif sym == "ɡ" or (3 in m["zones"]):
                    best_c[ra_idx] = max(float(best_c[ra_idx]), 0.3501)
                if not m["is_nasal_release"]:
                    best_c[vo_idx] = min(float(best_c[vo_idx]), -0.875)
                closure_bank[pid] = np.clip(best_c, -1.0, 1.0)
                closure_pose_json[sym] = [round(float(x), 4) for x in closure_bank[pid]]
            s_vec = asp_bank[pid].copy() if sym in asp_pose_json else closure_bank[pid].copy()
            if not m["is_voiced"]:
                s_vec[ra_idx] = min(float(s_vec[ra_idx]), -0.10)
            if not m["is_nasal_release"]:
                s_vec[vo_idx] = min(float(s_vec[vo_idx]), -0.875)
            s_vec[pr_idx] = min(float(s_vec[pr_idx]), 0.48 if m["is_aspirated"] else 0.30)
            pose_bank[pid] = np.clip(s_vec, -1.0, 1.0)
            continue

        s_pool = steady_cand_clean.get(pid) if len(steady_cand_clean.get(pid, ())) >= 2 else steady_cand.get(pid)
        if s_pool:
            s_vec = np.clip(np.median(np.stack(s_pool, axis=0), axis=0), -1.0, 1.0).astype(np.float32)
        else:
            best_sim = -1e9
            s_vec = global_med.copy()
            q = feat32_mat[pid]
            qn = float(np.linalg.norm(q)) + 1e-6
            for opid, olst in steady_cand.items():
                if not olst or opid <= SIL_ID:
                    continue
                if bool(stop_meta[opid]["is_nasal"]) != bool(m["is_nasal"]):
                    continue
                o = feat32_mat[opid]
                sim = float(np.dot(q, o) / (qn * (float(np.linalg.norm(o)) + 1e-6)))
                if sim > best_sim:
                    best_sim = sim
                    s_vec = np.median(np.stack(olst[:60], axis=0), axis=0).astype(np.float32)

        if m["is_nasal_bank"] and closure_cand.get(pid):
            nc_sorted = sorted(closure_cand[pid], key=lambda x: x[0])
            ntight = [c for c in nc_sorted if c[0] < 0.05]
            n_take = ntight[: max(8, len(ntight) // 2)] if len(ntight) >= 8 else nc_sorted[: max(1, min(len(nc_sorted), 16))]
            n_cl = np.median(np.stack([c[1] for c in n_take], axis=0), axis=0).astype(np.float32)
            for oi in range(20):
                if oi not in (6, 7):
                    s_vec[oi] = n_cl[oi]

        if not m["is_voiced"]:
            s_vec[ra_idx] = min(float(s_vec[ra_idx]), -0.10)
        if m["is_nasal"] or float(feat32_mat[pid, 13]) >= 0.5:
            s_vec[vo_idx] = max(float(s_vec[vo_idx]), -0.65)
        elif float(feat32_mat[pid, 13]) < 0.25:
            s_vec[vo_idx] = min(float(s_vec[vo_idx]), -0.875)
        # Keep steady non-aspirated poses within V5 non-clipping register (~1080 Pa ceiling)
        if not m["is_aspirated"]:
            s_vec[pr_idx] = min(float(s_vec[pr_idx]), 0.30)
        pose_bank[pid] = np.clip(s_vec, -1.0, 1.0)

    # Alias deprecated U+0348 slots identically to plain lenis counterparts for 252-vocab index parity
    s2i = {s: i for i, s in enumerate(ALIGN_M33_VOCAB)}
    for src_s, dst_s in FORTIS_PAIR_SYMS:
        sid, did = s2i[src_s], s2i[dst_s]
        pose_bank[sid] = pose_bank[did].copy()
        if dst_s in closure_pose_json:
            closure_pose_json[src_s] = list(closure_pose_json[dst_s])
        if dst_s in asp_pose_json:
            asp_pose_json[src_s] = list(asp_pose_json[dst_s])

    g_pid = s2i["ɡ"]
    assert float(closure_bank[g_pid, ra_idx]) >= 0.35, f"closure['ɡ'].RA={closure_bank[g_pid, ra_idx]} < 0.35"
    assert float(closure_bank[g_pid, vo_idx]) <= -0.875, f"closure['ɡ'].VO={closure_bank[g_pid, vo_idx]} > -0.875"
    for ps in ("p", "t", "k"):
        pid_p = s2i[ps]
        assert float(pose_bank[pid_p, IDX["CA"]]) <= 0.18, f"{ps} CA={pose_bank[pid_p, IDX['CA']]} > 0.18"
        assert float(closure_bank[pid_p, vo_idx]) <= -0.875, f"cl[{ps}].VO={closure_bank[pid_p, vo_idx]}"
    for pl, pa in (("p", "pʰ"), ("t", "tʰ"), ("k", "kʰ"), ("tɕ", "tɕʰ")):
        al, aa = float(pose_bank[s2i[pl], asp_idx]), float(pose_bank[s2i[pa], asp_idx])
        assert aa <= -0.50, f"{pa} ASP={aa} > -0.50"
        assert aa > al + 0.02, f"Aspiration inversion: {pa} ({aa:.4f}) <= {pl} ({al:.4f})"

    pose_json = {sym: [round(float(x), 4) for x in pose_bank[pid]] for pid, sym in enumerate(ALIGN_M33_VOCAB)}
    cov_steady = sum(1 for k in range(2, VOCAB_SIZE) if steady_cand.get(k))
    return {
        "version": "v2.1_clean_real_252",
        "names_33": list(M33_NAMES),
        "vocab_size": VOCAB_SIZE,
        "covered_by_real_teacher": cov_steady,
        "covered_closure_poses": len(closure_pose_json),
        "covered_aspiration_poses": len(asp_pose_json),
        "poses_norm": pose_json,
        "closure_poses_norm": closure_pose_json,
        "aspiration_poses_norm": asp_pose_json,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--src-dir", type=Path, default=SRC_CACHE_DIR)
    parser.add_argument("--out-dir", type=Path, default=OUT_ROOT)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()

    out_dir = SMOKE_OUT if (args.smoke and Path(args.out_dir).resolve() == OUT_ROOT.resolve()) else Path(args.out_dir)
    if Path(args.src_dir).resolve() == out_dir.resolve():
        raise ValueError(f"Refusing to overwrite --src-dir in place: {out_dir}")
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    t0 = time.perf_counter()

    real_src = Path(args.src_dir) / "core2_real_contract_cache.pt"
    d2_src = Path(args.src_dir) / "core2_d2_anchors_cache.pt"
    leak_src = Path(args.src_dir) / "leakage_audit.json"
    if not real_src.is_file() or not d2_src.is_file():
        raise FileNotFoundError(f"Missing source Core 2.0 cache in {args.src_dir}")

    lut, fortis_ids = _build_fortis_lut()
    feat32_mat = build_vocab_feat32_matrix()
    stop_meta = _classify_vocab_meta_v21(feat32_mat)

    rc = torch.load(str(real_src), map_location="cpu", weights_only=False)
    if args.smoke:
        tr_raw = rc["train"][:: max(1, len(rc["train"]) // 2400)][:2400]
        va_raw = rc["val"][:: max(1, len(rc["val"]) // 320)][:320]
    else:
        tr_raw = rc["train"]
        va_raw = rc["val"]

    tr_clean, tr_f_before, tr_f_after, _ = _remap_and_validate_records(tr_raw, lut, fortis_ids, drop_fortis_clips=False)
    va_clean, va_f_before, va_f_after, _ = _remap_and_validate_records(va_raw, lut, fortis_ids, drop_fortis_clips=False)
    assert tr_f_after == 0 and va_f_after == 0, f"Remaining U+0348 frames: train={tr_f_after}, val={va_f_after}"

    d2 = torch.load(str(d2_src), map_location="cpu", weights_only=False)
    if args.smoke:
        d2_tr_raw = d2["train"][:: max(1, len(d2["train"]) // 1500)][:1500]
        d2_va_raw = d2["val"][:: max(1, len(d2["val"]) // 200)][:200]
    else:
        d2_tr_raw = d2["train"]
        d2_va_raw = d2["val"]
    d2_tr_clean, d2_tr_fb, d2_tr_fa, d2_tr_drop = _remap_and_validate_records(d2_tr_raw, lut, fortis_ids, drop_fortis_clips=True)
    d2_va_clean, d2_va_fb, d2_va_fa, d2_va_drop = _remap_and_validate_records(d2_va_raw, lut, fortis_ids, drop_fortis_clips=True)
    assert d2_tr_fa == 0 and d2_va_fa == 0, f"Remaining D2 U+0348 frames: {d2_tr_fa}, {d2_va_fa}"

    area_proxy = Tract2AreaProxyM33().to(device).eval()
    area_proxy.load_state_dict(torch.load(str(AREA_CKPT), map_location="cpu", weights_only=False)["model"], strict=True)
    area_proxy.requires_grad_(False)

    pose_v21 = _collect_pure_real_poses(tr_clean, feat32_mat, stop_meta, area_proxy, device)
    poses_v21_path = out_dir / "canonical_m33_poses_narrow_v21.json"
    _atomic_json(poses_v21_path, pose_v21)
    if REF_DYN_BANK_SRC.is_file():
        ref_dst = out_dir / "ref_dynamic_m33_bank.json"
        ref_tmp = out_dir / f".ref_dynamic_m33_bank.json.{os.getpid()}.tmp"
        try:
            shutil.copy2(REF_DYN_BANK_SRC, ref_tmp)
            os.replace(ref_tmp, ref_dst)
        finally:
            if ref_tmp.exists():
                ref_tmp.unlink()

    leak_prev = json.loads(leak_src.read_text(encoding="utf-8")) if leak_src.is_file() else {}
    leak_v21 = {
        **leak_prev,
        "core21_fortis_remapped_train_frames": tr_f_before,
        "core21_fortis_remapped_val_frames": va_f_before,
        "core21_fortis_remaining_frames": int(tr_f_after + va_f_after),
        "core21_d2_f3_dropped_train": d2_tr_drop,
        "core21_d2_f3_dropped_val": d2_va_drop,
        "core21_d2_kept_train": len(d2_tr_clean),
        "core21_d2_kept_val": len(d2_va_clean),
        "core21_pose_bank_d2_merged": False,
    }
    _atomic_json(out_dir / "leakage_audit.json", leak_v21)

    _atomic_torch_save(out_dir / "core2_real_contract_cache.pt", {
        "version": "core21_clean_real_v1",
        "train": tr_clean,
        "val": va_clean,
        "stats": rc.get("stats", {}),
    })
    _atomic_torch_save(out_dir / "core2_d2_anchors_cache.pt", {
        "version": "core21_d2_no_f3_v1",
        "train": d2_tr_clean,
        "val": d2_va_clean,
    })

    # Print Core 1 vs v2.1 pose parity spot check
    c1_pose_p = ENGINE_DIR / "model_bundle" / "models" / "IPA2Tract-Lite" / "canonical_m33_poses_narrow.json"
    c1_pose = json.loads(c1_pose_p.read_text(encoding="utf-8"))
    summary_cmp = {}
    for sym in ("a", "p", "pʰ", "t", "tʰ", "k", "kʰ", "ɡ", "ŋ"):
        v1 = c1_pose["poses_norm"][sym]
        v21 = pose_v21["poses_norm"][sym]
        summary_cmp[sym] = {
            "c1": {"CA": v1[IDX["CA"]], "ASP": v1[IDX["ASP_G"]], "RA": v1[IDX["RA"]], "VO": v1[IDX["VO"]], "PR": v1[IDX["PR"]]},
            "v21": {"CA": v21[IDX["CA"]], "ASP": v21[IDX["ASP_G"]], "RA": v21[IDX["RA"]], "VO": v21[IDX["VO"]], "PR": v21[IDX["PR"]]},
        }
    dt = round(time.perf_counter() - t0, 2)
    print(json.dumps({
        "status": "ok",
        "smoke": args.smoke,
        "out_dir": str(out_dir),
        "elapsed_sec": dt,
        "real_train": len(tr_clean),
        "real_val": len(va_clean),
        "fortis_remapped": tr_f_before + va_f_before,
        "fortis_remaining": tr_f_after + va_f_after,
        "d2_kept": len(d2_tr_clean),
        "d2_f3_dropped": d2_tr_drop,
        "pose_cmp": summary_cmp,
    }, ensure_ascii=False, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
