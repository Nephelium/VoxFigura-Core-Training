"""Step D3 (Core 2.0): Anti-Collusion Multi-Anatomy Stage 3 Flywheel + 3-Gate DPDFNet.

Fixes legacy `generate_stage3_flywheel.py` cross-gender anatomy/timbre collusion:
  1. Uses frozen Core 1.0.0 V5-Hybrid-TD-FIR (`ConformerHybridHNM24k`) vocoder.
  2. Clean Gendered Speaker Bank built strictly from non-heldout/non-validation real speech speakers
     (excludes `val` speakers, `ucla`, `gtsinger`, `vocalset`, `m4singer`, male tenors/basses,
     `usctimit`, `usc_mri`, `reference_library`, `user_ref`, `miao:f1`, `gujarati:f10/m1`, and
     Korean `seoul:s37..s40`).
  3. Enforces strict same-gender bucket (`M <= 148`, `F >= 175`, `MID 148..175`) AND `+-25 Hz`
     F0 matching (never crosses `M <-> F` boundary).
  4. Anti-collusion data mix (70% Physical + 30% VTLN-debiased Real Fluent Cross-Speaker VC):
     - ~42% D1 nonuniform multi-anatomy (`split == "train"`, non-decoupled, matching `pharynx_morph` & `F0`)
     - ~28% Legacy JD2 SHIM / M36 (`split == "train"`, strictly `M` & `F0 <= 152 Hz`)
     - 30% Real fluent speech from `core2_real_contract_cache.pt` (`train` split, excludes `ucla_voice`,
       `timit`, `user_ref_ipa`, with voiceless obstruent & SIL glottal sanitization)
  5. Keeps module top-level free of heavy `torch` / `tt3` imports so spawned `_dpdf_worker` children
     stay lightweight on Windows, and enforces bounded backpressure on `pending_futs`.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import os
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

ROOT = Path(__file__).resolve().parent
REPO_ROOT = ROOT.parents[1]
TT3_BUNDLE = REPO_ROOT / "engine" / "model_bundle" / "src"
ENGINE_DIR = REPO_ROOT / "engine"

CORPUS_ROOT = Path(os.environ.get("M33_CORPUS_ROOT", os.environ.get("VOXFIGURA_DATA_ROOT", "data")))
MANIFEST_PATH = CORPUS_ROOT / "manifest.json"
D1_DIR = CORPUS_ROOT / "shards_m33_nonuniform_v2"
VOC_CACHE_PATH = CORPUS_ROOT / "vocoder24k_full_cond_cache.pt"
REAL_CACHE_PATH = CORPUS_ROOT / "core2_strict_cache" / "core2_real_contract_cache.pt"
SMOKE_REAL_CACHE_PATH = ROOT / "outputs" / "smoke_core2_d4" / "core2_real_contract_cache.pt"
DEFAULT_VOC_CKPT = ROOT / "outputs" / "checkpoints" / "tract2vox_m33_24k_hybrid_v5" / "best.pt"
DEFAULT_OUT_DIR = CORPUS_ROOT / "shards_stage3_flywheel_v2"

GENDER_M = 0
GENDER_F = 1
GENDER_MID = 2

_SSB_RE = re.compile(r"(ssb\d{4})", re.IGNORECASE)
_JVS_RE = re.compile(r"(jvs\d{3})", re.IGNORECASE)
_LS_RE = re.compile(r"(?:^|[:_])ls[_:](\d+)", re.IGNORECASE)
_KO_HELDOUT_RE = re.compile(r"(?:^|[:_])s(?:37|38|39|40)(?:$|[:_])", re.IGNORECASE)
_MALE_SINGER_RE = re.compile(r"(?:m4_tenor|m4_bass|vocalset:m\d+$|[:_]m\d+$)", re.IGNORECASE)
_FORBIDDEN_SUBSTRS = (
    "ucla",
    "gtsinger",
    "vocalset",
    "m4singer",
    "usctimit",
    "usc_mri",
    "timit",
    "reference_library",
    "user_ref",
    "miao:f1",
    "gujarati:f10",
    "gujarati:m1",
)
_REAL_VC_EXCLUDED_SOURCES = frozenset({"ucla_voice", "timit", "user_ref_ipa"})

_LAZY_DEPS: dict[str, Any] | None = None


def _ensure_sys_path_order() -> None:
    """Guarantee repo `TT3_BUNDLE` leads `sys.path` ahead of external paths."""
    for p in (str(ENGINE_DIR), str(ROOT), str(TT3_BUNDLE)):
        if Path(p).is_dir():
            while p in sys.path:
                sys.path.remove(p)
            sys.path.insert(0, p)


def _get_deps() -> dict[str, Any]:
    """Lazily import torch/repo dependencies ONLY in parent / unit-test callers, never in _dpdf_worker."""
    global _LAZY_DEPS
    if _LAZY_DEPS is not None:
        return _LAZY_DEPS
    _ensure_sys_path_order()
    import tt3.models  # noqa: E402
    import torch  # noqa: E402
    from m33_contract import M33_INDEX as IDX, denormalize_m33, normalize_m33  # noqa: E402
    from prep_core2_strict_cache import (  # noqa: E402
        BIT_VOICED,
        _is_forbidden_external,
        _load_ucla_heldout_speakers,
    )
    from tract2vox_conformer_24k import HOP_16K, resample_24k_to_16k_torch  # noqa: E402
    from tract2vox_hybrid_hnm_24k import ConformerHybridHNM24k  # noqa: E402
    from train_m33_inverter import read_shard_clips  # noqa: E402
    from vox2align_m33_vocab import ALIGN_M33_VOCAB  # noqa: E402

    if "verify_m33_native" in sys.modules:
        raise RuntimeError("Forbidden external verify_m33_native imported into D3!")

    _LAZY_DEPS = {
        "torch": torch,
        "tt3_models": tt3.models,
        "IDX": IDX,
        "denormalize_m33": denormalize_m33,
        "normalize_m33": normalize_m33,
        "BIT_VOICED": BIT_VOICED,
        "_is_forbidden_external": _is_forbidden_external,
        "_load_ucla_heldout_speakers": _load_ucla_heldout_speakers,
        "HOP_16K": HOP_16K,
        "resample_24k_to_16k_torch": resample_24k_to_16k_torch,
        "ConformerHybridHNM24k": ConformerHybridHNM24k,
        "read_shard_clips": read_shard_clips,
        "SIL_ID": ALIGN_M33_VOCAB.index("sil"),
    }
    return _LAZY_DEPS


def _atomic_write_json(path: Path, obj: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.parent / f".{path.name}.{os.getpid()}.{uuid4().hex[:8]}.tmp"
    try:
        tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")
        for _ in range(24):
            try:
                os.replace(tmp, path)
                return
            except OSError:
                time.sleep(0.05)
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            tmp.unlink(missing_ok=True)


def _atomic_savez(path: Path, **arrays: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.parent / f".{path.stem}.{os.getpid()}.{uuid4().hex[:8]}.tmp.npz"
    try:
        np.savez(tmp, **arrays)
        for _ in range(24):
            try:
                os.replace(tmp, path)
                return
            except OSError:
                time.sleep(0.05)
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            tmp.unlink(missing_ok=True)


def _extract_speaker_aliases(spk: str) -> set[str]:
    raw = str(spk or "").strip().lower()
    if not raw:
        return set()
    aliases = {raw}
    tail = raw.split(":")[-1].strip()
    if tail:
        aliases.add(tail)
    for m in _SSB_RE.findall(raw):
        aliases.add(m.lower())
    for m in _JVS_RE.findall(raw):
        aliases.add(m.lower())
    for m in _LS_RE.finditer(raw):
        aliases.add(f"ls:{m.group(1)}")
        aliases.add(f"ls_{m.group(1)}")
    return aliases


def _is_spk_forbidden(spk: str, ucla_heldout: set[str], val_aliases: set[str]) -> tuple[bool, str]:
    deps = _get_deps()
    low = str(spk or "").strip().lower()
    if not low:
        return True, "empty"
    if deps["_is_forbidden_external"]("", low, low, ucla_heldout):
        return True, "external_heldout"
    for tok in _FORBIDDEN_SUBSTRS:
        if tok in low:
            return True, f"substr:{tok}"
    if any(k in low for k in ("seoul", "ko", "kr")) and _KO_HELDOUT_RE.search(low):
        return True, "ko_heldout"
    aliases = _extract_speaker_aliases(low)
    if aliases & val_aliases:
        return True, "val_overlap"
    return False, ""


def _gender_bucket_from_f0(f0_hz: float) -> int:
    if f0_hz <= 148.0:
        return GENDER_M
    if f0_hz >= 175.0:
        return GENDER_F
    return GENDER_MID


def _dpdf_worker(task: tuple[int, np.ndarray, bool, int]) -> tuple[int, np.ndarray | None]:
    """Lightweight spawned child worker (no torch/tt3 import)."""
    idx, wav_16k, add_mild_noise, seed = task
    for p in (str(ROOT), str(ENGINE_DIR)):
        if Path(p).is_dir() and p not in sys.path:
            sys.path.insert(0, p)
    from input_robustness import run_dpdfnet_with_gates

    den, _ = run_dpdfnet_with_gates(
        wav_16k, sr=16000, add_mild_noise=add_mild_noise, snr_range=(12.0, 24.0), seed=seed
    )
    return idx, den


def build_clean_gendered_speaker_bank(
    voc_cache: dict[str, Any],
    val_records: list[dict[str, Any]],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[str], list[set[str]], dict[str, Any]]:
    """Build strictly cleaned M/F/MID speaker bank from lane_a/lane_b only."""
    deps = _get_deps()
    ucla_heldout = deps["_load_ucla_heldout_speakers"]()
    val_aliases: set[str] = set()
    for r in val_records:
        val_aliases.update(_extract_speaker_aliases(str(r.get("spk_id") or "")))

    by_spk_emb: dict[str, list[np.ndarray]] = {}
    by_spk_f0: dict[str, list[float]] = {}
    excluded_reasons: dict[str, int] = {}
    excluded_spks: set[str] = set()

    for lane_key in ("lane_a", "lane_b"):
        for rec in voc_cache.get(lane_key, []):
            spk = str(rec.get("spk") or "").strip()
            forb, reason = _is_spk_forbidden(spk, ucla_heldout, val_aliases)
            if forb:
                excluded_spks.add(spk)
                excluded_reasons[reason] = excluded_reasons.get(reason, 0) + 1
                continue
            v = rec["spk_emb_f16"].astype(np.float32)
            n = float(np.linalg.norm(v))
            if not np.isfinite(n) or n < 1e-6 or not np.all(np.isfinite(v)):
                continue
            by_spk_emb.setdefault(spk, []).append((v / n).astype(np.float32))
            vf = rec["vf0"]
            if np.any(vf):
                f0_vals = rec["f0_f16"].astype(np.float32)[vf]
                f0_vals = f0_vals[(f0_vals >= 50.0) & (f0_vals <= 600.0)]
                if len(f0_vals) > 0:
                    by_spk_f0.setdefault(spk, []).append(float(np.median(f0_vals)))

    embs: list[np.ndarray] = []
    f0s: list[float] = []
    buckets: list[int] = []
    spk_names: list[str] = []
    spk_alias_list: list[set[str]] = []
    bucket_spk_counts = {GENDER_M: 0, GENDER_F: 0, GENDER_MID: 0}

    for spk in sorted(by_spk_emb.keys()):
        if not by_spk_f0.get(spk):
            continue
        med_f0 = float(np.median(by_spk_f0[spk]))
        b = _gender_bucket_from_f0(med_f0)
        # Double-guard biological male tokens out of F / MID even if a custom cache includes one
        if b != GENDER_M and _MALE_SINGER_RE.search(spk.lower()):
            excluded_spks.add(spk)
            excluded_reasons["male_singer_token"] = excluded_reasons.get("male_singer_token", 0) + 1
            continue
        bucket_spk_counts[b] += 1
        aliases = _extract_speaker_aliases(spk)
        for v in by_spk_emb[spk][:6]:
            embs.append(v)
            f0s.append(med_f0)
            buckets.append(b)
            spk_names.append(spk)
            spk_alias_list.append(aliases)

    if not embs:
        raise RuntimeError("Clean gendered speaker bank is empty!")

    emb_arr = np.stack(embs, axis=0)
    f0_arr = np.asarray(f0s, dtype=np.float32)
    bkt_arr = np.asarray(buckets, dtype=np.uint8)
    bank_info = {
        "clean_speakers": sum(bucket_spk_counts.values()),
        "clean_embeddings": int(len(emb_arr)),
        "bucket_speakers": {
            "M": bucket_spk_counts[GENDER_M],
            "F": bucket_spk_counts[GENDER_F],
            "MID": bucket_spk_counts[GENDER_MID],
        },
        "excluded_unique_speakers": len(excluded_spks),
        "excluded_clip_hits": excluded_reasons,
        "val_aliases_count": len(val_aliases),
    }
    print(f"[D3 SpeakerBank] {json.dumps(bank_info, ensure_ascii=False)}", flush=True)
    return emb_arr, f0_arr, bkt_arr, spk_names, spk_alias_list, bank_info


def pick_matched_speaker(
    traj_f0: float,
    traj_bucket: int,
    spk_f0s: np.ndarray,
    spk_buckets: np.ndarray,
    spk_alias_list: list[set[str]],
    rng: np.random.Generator,
    src_aliases: set[str] | None = None,
) -> int:
    """Strictly match same gender bucket + +-25 Hz (fallback top-24 in same bucket ONLY)."""
    same_b = np.flatnonzero(spk_buckets == traj_bucket)
    if len(same_b) == 0:
        return -1
    if src_aliases:
        non_self = np.array([idx for idx in same_b if not (spk_alias_list[idx] & src_aliases)], dtype=np.int64)
        if len(non_self) == 0:
            return -1
        same_b = non_self
    diffs = np.abs(spk_f0s[same_b] - traj_f0)
    tight = same_b[diffs <= 25.0]
    if len(tight) >= 8:
        cands = tight
    else:
        order = np.argsort(diffs)[: min(24, len(same_b))]
        cands = same_b[order]
    return int(cands[int(rng.integers(len(cands)))])


def _gather_d1_nonuniform(
    d1_dir: Path,
    need: int,
    rng: np.random.Generator,
    spk_f0s: np.ndarray,
    spk_buckets: np.ndarray,
    spk_alias_list: list[set[str]],
    *,
    smoke: bool = False,
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    deps = _get_deps()
    IDX = deps["IDX"]
    normalize_m33 = deps["normalize_m33"]
    denormalize_m33 = deps["denormalize_m33"]

    shard_dirs = sorted(d1_dir.glob("shard-*"))
    rng.shuffle(shard_dirs)
    if smoke:
        shard_dirs = shard_dirs[:24]
    out: list[dict[str, Any]] = []
    stats = {"visited_clips": 0, "skipped_non_train": 0, "skipped_decoupled": 0, "skipped_bucket": 0, "accepted": 0}
    for sd in shard_dirs:
        if len(out) >= need:
            break
        npz_p = sd / "arrays.npz"
        meta_p = sd / "meta.json"
        if not npz_p.is_file() or not meta_p.is_file():
            continue
        try:
            meta = json.loads(meta_p.read_text(encoding="utf-8"))
        except Exception:
            continue
        if meta.get("split") != "train":
            stats["skipped_non_train"] += int(meta.get("clips", 0))
            continue
        with np.load(npz_p, allow_pickle=False) as z:
            m33_all = z["m33"]
            f0_all = z["f0_hz"]
            vf0_all = z["valid_f0"]
            ar_all = z["areas65"]
            anat_all = z["anatomy_meta"]
            tags_all = z["tags"] if "tags" in z else None
            n, T, _ = m33_all.shape
            if T < 50 or T > 200:
                continue
            order = rng.permutation(n)
            for ci in order:
                stats["visited_clips"] += 1
                tag_str = str(tags_all[ci]) if tags_all is not None else ""
                if "_decoupled" in tag_str:
                    stats["skipped_decoupled"] += 1
                    continue
                vf0 = vf0_all[ci].astype(bool)
                f0 = f0_all[ci].astype(np.float32)
                anat = anat_all[ci]
                pharynx_morph = float(anat[0])
                default_f0 = float(anat[4])
                if int(np.sum(vf0)) >= 8:
                    traj_f0 = float(np.median(f0[vf0]))
                else:
                    traj_f0 = default_f0
                if pharynx_morph >= 0.55 and traj_f0 >= 165.0:
                    bkt = GENDER_F
                elif pharynx_morph <= 0.35 and traj_f0 <= 155.0:
                    bkt = GENDER_M
                elif 148.0 < traj_f0 < 175.0 and 0.30 < pharynx_morph < 0.65:
                    bkt = GENDER_MID
                else:
                    stats["skipped_bucket"] += 1
                    continue
                if traj_f0 < 50.0 or traj_f0 > 450.0:
                    stats["skipped_bucket"] += 1
                    continue
                spk_idx = pick_matched_speaker(traj_f0, bkt, spk_f0s, spk_buckets, spk_alias_list, rng)
                if spk_idx < 0:
                    stats["skipped_bucket"] += 1
                    continue
                phys = m33_all[ci].astype(np.float32)
                lbl = normalize_m33(phys)
                phys_c = denormalize_m33(lbl)
                mask = np.ones((T, 33), dtype=bool)
                mask[:, IDX["ASP_TILT"]] &= phys_c[:, IDX["ASP_G"]] > 1e-5
                ar_log = np.log1p(np.maximum(ar_all[ci].astype(np.float32), 0.0)).astype(np.float16)
                out.append({
                    "lbl_f16": lbl.astype(np.float16),
                    "phys_f16": phys_c.astype(np.float16),
                    "mask": mask,
                    "f0": f0,
                    "vf0": vf0,
                    "areas": ar_log,
                    "has_area": True,
                    "spk_idx": spk_idx,
                    "bucket": bkt,
                    "src_kind": 0,
                })
                stats["accepted"] += 1
                if len(out) >= need:
                    break
    print(f"  [D3 Gather D1] {stats}", flush=True)
    return out, stats


def _gather_legacy_jd2(
    manifest_path: Path,
    need: int,
    rng: np.random.Generator,
    spk_f0s: np.ndarray,
    spk_buckets: np.ndarray,
    spk_alias_list: list[set[str]],
    *,
    smoke: bool = False,
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    deps = _get_deps()
    denormalize_m33 = deps["denormalize_m33"]
    read_shard_clips = deps["read_shard_clips"]

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    shards = [
        s for s in manifest["shards"]
        if s.get("split") == "train" and s.get("source_family") in ("m33_g2019_shim_50h", "m36_g2019_primary")
    ]
    rng.shuffle(shards)
    if smoke:
        shards = shards[:8]
    out: list[dict[str, Any]] = []
    stats = {"visited": 0, "skipped_f0": 0, "accepted": 0}
    for sh in shards:
        if len(out) >= need:
            break
        clips = read_shard_clips(sh, rng, max_clips=16 if smoke else None)
        for c in clips:
            c.pop("wav", None)
            stats["visited"] += 1
            T = len(c["lbl"])
            if T < 50 or T > 200:
                continue
            f0 = c["f0"].astype(np.float32)
            vf0 = c["vf0"].astype(bool)
            if int(np.sum(vf0)) >= 8:
                traj_f0 = float(np.median(f0[vf0]))
            else:
                v_pos = f0[f0 >= 50.0]
                traj_f0 = float(np.median(v_pos)) if len(v_pos) > 0 else 120.0
            if traj_f0 < 50.0 or traj_f0 > 152.0:
                stats["skipped_f0"] += 1
                continue
            spk_idx = pick_matched_speaker(traj_f0, GENDER_M, spk_f0s, spk_buckets, spk_alias_list, rng)
            if spk_idx < 0:
                stats["skipped_f0"] += 1
                continue
            lbl = c["lbl"].astype(np.float32)
            phys_c = denormalize_m33(lbl)
            out.append({
                "lbl_f16": lbl.astype(np.float16),
                "phys_f16": phys_c.astype(np.float16),
                "mask": c["mask"],
                "f0": f0,
                "vf0": vf0,
                "areas": c["areas"].astype(np.float16),
                "has_area": bool(c["has_area"]),
                "spk_idx": spk_idx,
                "bucket": GENDER_M,
                "src_kind": 1,
            })
            stats["accepted"] += 1
            if len(out) >= need:
                break
    print(f"  [D3 Gather Legacy-JD2] {stats}", flush=True)
    return out, stats


def _gather_real_vc(
    train_records: list[dict[str, Any]],
    need: int,
    rng: np.random.Generator,
    spk_f0s: np.ndarray,
    spk_buckets: np.ndarray,
    spk_alias_list: list[set[str]],
    val_aliases: set[str],
    ucla_heldout: set[str],
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    deps = _get_deps()
    IDX = deps["IDX"]
    SIL_ID = deps["SIL_ID"]
    BIT_VOICED = deps["BIT_VOICED"]
    normalize_m33 = deps["normalize_m33"]
    denormalize_m33 = deps["denormalize_m33"]
    is_forb_ext = deps["_is_forbidden_external"]

    idxs = rng.permutation(len(train_records))
    out: list[dict[str, Any]] = []
    stats = {
        "visited": 0,
        "skipped_excluded_src": 0,
        "skipped_len_or_f0": 0,
        "skipped_self": 0,
        "sanitized_unv_frames": 0,
        "sanitized_sil_frames": 0,
        "accepted": 0,
    }
    for idx in idxs:
        if len(out) >= need:
            break
        stats["visited"] += 1
        r = train_records[int(idx)]
        if r.get("is_synth"):
            stats["skipped_excluded_src"] += 1
            continue
        src = str(r.get("source") or "")
        spk = str(r.get("spk_id") or "")
        uid = str(r.get("utt_id") or "")
        if src in _REAL_VC_EXCLUDED_SOURCES or is_forb_ext(src, spk, uid, ucla_heldout):
            stats["skipped_excluded_src"] += 1
            continue
        spk_low = spk.lower()
        if ("seoul" in spk_low or "ko" in spk_low or "kr" in spk_low) and _KO_HELDOUT_RE.search(spk_low):
            stats["skipped_excluded_src"] += 1
            continue
        src_aliases = _extract_speaker_aliases(spk)
        if src_aliases & val_aliases:
            stats["skipped_excluded_src"] += 1
            continue

        T = int(r["n_frames"])
        if T < 50 or T > 200:
            stats["skipped_len_or_f0"] += 1
            continue
        fq = r["f0_q16"][:T]
        vf0 = (fq > 0)
        if int(np.sum(vf0)) < 10:
            stats["skipped_len_or_f0"] += 1
            continue
        f0 = fq.astype(np.float32) / 16.0
        traj_f0 = float(np.median(f0[vf0]))
        if traj_f0 < 50.0 or traj_f0 > 500.0:
            stats["skipped_len_or_f0"] += 1
            continue
        bkt = _gender_bucket_from_f0(traj_f0)
        spk_idx = pick_matched_speaker(
            traj_f0, bkt, spk_f0s, spk_buckets, spk_alias_list, rng, src_aliases=src_aliases
        )
        if spk_idx < 0:
            stats["skipped_self"] += 1
            continue

        lbl_raw = r["m33_f16"][:T].astype(np.float32)
        phys_c = denormalize_m33(lbl_raw).copy()

        # Sanitize Core 1.0.0 teacher leakage on unvoiced obstruent & SIL frames BEFORE V5 synthesis
        phone_ids = np.asarray(r["phone_ids"][:T], dtype=np.int64)
        sub = np.asarray(r["subphase_mask"][:T], dtype=np.uint32)
        sil_m = (phone_ids == SIL_ID)
        unv_m = (((sub & BIT_VOICED) == 0) & (~sil_m)) | ((~vf0) & (phys_c[:, IDX["DP"]] < 0.08) & (~sil_m))
        if np.any(unv_m):
            phys_c[unv_m, IDX["RA"]] = np.minimum(phys_c[unv_m, IDX["RA"]], -0.05)
            stats["sanitized_unv_frames"] += int(np.sum(unv_m))
        if np.any(sil_m):
            phys_c[sil_m, IDX["PR"]] = np.minimum(phys_c[sil_m, IDX["PR"]], 40.0)
            phys_c[sil_m, IDX["RA"]] = np.minimum(phys_c[sil_m, IDX["RA"]], -0.05)
            phys_c[sil_m, IDX["ASP_G"]] = 0.0
            stats["sanitized_sil_frames"] += int(np.sum(sil_m))

        lbl = normalize_m33(phys_c)
        phys_c = denormalize_m33(lbl)
        mask = np.ones((T, 33), dtype=bool)
        mask[:, IDX["ASP_TILT"]] &= phys_c[:, IDX["ASP_G"]] > 1e-5
        if np.any(sil_m):
            mask[sil_m, :] = False

        out.append({
            "lbl_f16": lbl.astype(np.float16),
            "phys_f16": phys_c.astype(np.float16),
            "mask": mask,
            "f0": f0,
            "vf0": vf0,
            "areas": np.zeros((T, 65), dtype=np.float16),
            "has_area": False,
            "spk_idx": spk_idx,
            "bucket": bkt,
            "src_kind": 2,
        })
        stats["accepted"] += 1
    print(f"  [D3 Gather RealVC] {stats}", flush=True)
    return out, stats


def main() -> None:
    deps = _get_deps()
    torch = deps["torch"]
    tt3_models = deps["tt3_models"]
    HOP_16K = deps["HOP_16K"]
    resample_24k_to_16k_torch = deps["resample_24k_to_16k_torch"]
    ConformerHybridHNM24k = deps["ConformerHybridHNM24k"]
    _load_ucla_heldout_speakers = deps["_load_ucla_heldout_speakers"]

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--target-clips", type=int, default=80000)
    ap.add_argument("--real-vc-ratio", type=float, default=0.30)
    ap.add_argument("--d1-share-of-phys", type=float, default=0.60)
    ap.add_argument("--shard-size", type=int, default=128)
    ap.add_argument("--batch-size", type=int, default=48)
    ap.add_argument("--max-batch-frames", type=int, default=2800)
    ap.add_argument("--dpdf-max-clips", type=int, default=12000)
    ap.add_argument("--dpdf-workers", type=int, default=12)
    ap.add_argument("--voc-ckpt", type=Path, default=DEFAULT_VOC_CKPT)
    ap.add_argument("--voc-cache", type=Path, default=VOC_CACHE_PATH)
    ap.add_argument("--real-cache", type=Path, default=REAL_CACHE_PATH)
    ap.add_argument("--d1-dir", type=Path, default=D1_DIR)
    ap.add_argument("--manifest-path", type=Path, default=MANIFEST_PATH)
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    ap.add_argument("--seed", type=int, default=20261210)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    if args.smoke:
        if args.target_clips == 80000:
            args.target_clips = 64
        if args.shard_size == 128:
            args.shard_size = 16
        if args.batch_size == 48:
            args.batch_size = 16
        if args.dpdf_max_clips == 12000:
            args.dpdf_max_clips = 8
        if args.dpdf_workers == 12:
            args.dpdf_workers = 4
        if Path(args.real_cache) == REAL_CACHE_PATH and SMOKE_REAL_CACHE_PATH.is_file():
            args.real_cache = SMOKE_REAL_CACHE_PATH
        if Path(args.out_dir) == DEFAULT_OUT_DIR:
            args.out_dir = ROOT / "outputs" / "smoke_core2_d3"

    t0 = time.perf_counter()
    rng = np.random.default_rng(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Load real contract cache for clean val exclusion & 30% VTLN-debiased fluent VC
    rc = torch.load(str(args.real_cache), map_location="cpu", weights_only=False)
    tr_real = list(rc["train"])
    va_real = list(rc["val"])
    del rc

    if args.smoke and REAL_CACHE_PATH.is_file() and Path(args.real_cache) != REAL_CACHE_PATH:
        rc_full_val = torch.load(str(REAL_CACHE_PATH), map_location="cpu", weights_only=False)
        va_real = list(rc_full_val["val"])
        del rc_full_val

    vc = torch.load(str(args.voc_cache), map_location="cpu", weights_only=False)
    spk_bank, spk_f0s, spk_buckets, spk_names, spk_alias_list, bank_info = build_clean_gendered_speaker_bank(
        vc, va_real
    )
    ucla_heldout_chk = _load_ucla_heldout_speakers()
    val_aliases_chk: set[str] = set()
    for _vr in va_real:
        val_aliases_chk.update(_extract_speaker_aliases(str(_vr.get("spk_id") or "")))
    del vc, va_real

    # 2. Load frozen Core 1.0.0 V5-Hybrid-TD-FIR Vocoder
    ck = torch.load(str(args.voc_ckpt), map_location=device, weights_only=False)
    arch_cfg = ck.get("arch_config") or {}
    gen = ConformerHybridHNM24k(
        hidden=int(arch_cfg.get("hidden", 320)),
        blocks=int(arch_cfg.get("blocks", 6)),
        heads=int(arch_cfg.get("heads", 8)),
        conv_k=int(arch_cfg.get("conv_k", 15)),
        spk_dim=int(arch_cfg.get("spk_dim", 512)),
    ).to(device).eval()
    gen.load_state_dict(ck.get("gen_ema", ck["gen"]), strict=True)
    gen.requires_grad_(False)
    print(f"[D3 Vocoder] Loaded V5-Hybrid-TD-FIR step={ck.get('step')} | tt3={tt3_models.__file__}", flush=True)
    del ck

    # 3. Gather 70% physical (D1 nonuniform + legacy JD2) + 30% real fluent VC
    real_target = int(round(args.target_clips * args.real_vc_ratio))
    phys_target = args.target_clips - real_target
    d1_target = int(round(phys_target * args.d1_share_of_phys))
    jd2_target = phys_target - d1_target

    d1_clips, d1_stats = _gather_d1_nonuniform(
        Path(args.d1_dir), d1_target, rng, spk_f0s, spk_buckets, spk_alias_list, smoke=args.smoke
    )
    jd2_clips, jd2_stats = _gather_legacy_jd2(
        Path(args.manifest_path), jd2_target, rng, spk_f0s, spk_buckets, spk_alias_list, smoke=args.smoke
    )
    real_clips, real_stats = _gather_real_vc(
        tr_real,
        real_target,
        rng,
        spk_f0s,
        spk_buckets,
        spk_alias_list,
        val_aliases_chk,
        ucla_heldout_chk,
    )
    del tr_real

    collected = d1_clips + jd2_clips + real_clips
    del d1_clips, jd2_clips, real_clips
    rng.shuffle(collected)

    # Audit zero cross-gender matches, zero forbidden speakers, and zero val overlap before synthesis
    cross_gender_mismatch = sum(1 for c in collected if int(spk_buckets[c["spk_idx"]]) != int(c["bucket"]))
    used_spks = {spk_names[c["spk_idx"]] for c in collected}
    forbidden_spk_hits = 0
    val_spk_overlap = 0
    for _sp in used_spks:
        _forb, _rsn = _is_spk_forbidden(_sp, ucla_heldout_chk, val_aliases_chk)
        if _forb:
            if _rsn == "val_overlap":
                val_spk_overlap += 1
            else:
                forbidden_spk_hits += 1
    if cross_gender_mismatch > 0 or forbidden_spk_hits > 0 or val_spk_overlap > 0:
        raise RuntimeError(
            f"Safety audit failed: cross_gender={cross_gender_mismatch}, forbidden={forbidden_spk_hits}, val_overlap={val_spk_overlap}"
        )

    gathered_total = len(collected)
    hours_target_est = sum(len(c["lbl_f16"]) for c in collected) / 50.0 / 3600.0
    shards_target_est = max(1, (gathered_total + args.shard_size - 1) // args.shard_size)
    by_len: dict[int, list[dict[str, Any]]] = {}
    for c in collected:
        by_len.setdefault(len(c["lbl_f16"]), []).append(c)
    del collected  # Free flat list immediately before synthesis

    dpdf_prob = min(0.25, float(args.dpdf_max_clips) / max(1, gathered_total))
    dpdf_submitted = 0
    dpdf_ok = 0
    dpdf_rej = 0
    nan_inf_rej = 0
    low_rms_rej = 0
    tail_dropped_clips = 0
    max_pending_seen = 0
    shard_entries: list[dict[str, Any]] = []
    shard_id = 0
    tot_written = 0
    tot_hours = 0.0
    src_counts = {0: 0, 1: 0, 2: 0}
    gender_counts = {0: 0, 1: 0, 2: 0}
    has_anatomy_gt_true = 0
    min_flush_b = 1 if args.smoke else 4

    def _flush_shard(items: list[dict[str, Any]], T: int) -> None:
        nonlocal shard_id, tot_written, tot_hours, tail_dropped_clips
        B = len(items)
        if B < min_flush_b:
            tail_dropped_clips += B
            return
        L = T * HOP_16K
        pcm = np.empty((B, L), dtype=np.int16)
        pcm_scale = np.empty(B, dtype=np.float32)
        m33 = np.empty((B, T, 33), dtype=np.float32)
        mask = np.empty((B, T, 33), dtype=np.bool_)
        f0 = np.empty((B, T), dtype=np.float32)
        vf0 = np.empty((B, T), dtype=np.bool_)
        areas = np.empty((B, T, 65), dtype=np.float16)
        has_area = np.empty(B, dtype=np.bool_)
        is_dpdf = np.empty(B, dtype=np.bool_)
        has_anat = np.zeros(B, dtype=np.bool_)
        spk_g = np.empty(B, dtype=np.uint8)
        src_k = np.empty(B, dtype=np.uint8)

        for i, c in enumerate(items):
            w = c["wav"][:L]
            pk = max(float(np.max(np.abs(w))), 1e-6)
            pcm[i] = np.clip(np.round((w / pk) * 32767.0), -32767, 32767).astype(np.int16)
            pcm_scale[i] = pk / 32767.0
            m33[i] = c["phys_f16"].astype(np.float32)
            mask[i] = c["mask"]
            f0[i] = c["f0"]
            vf0[i] = c["vf0"]
            areas[i] = c["areas"]
            has_area[i] = c["has_area"]
            is_dpdf[i] = c["is_dpdfnet"]
            spk_g[i] = int(c["bucket"])
            src_k[i] = int(c["src_kind"])
            src_counts[int(c["src_kind"])] += 1
            gender_counts[int(c["bucket"])] += 1

        sp = out_dir / f"flywheel_{shard_id:05d}.npz"
        _atomic_savez(
            sp,
            pcm=pcm,
            pcm_scale=pcm_scale,
            m33=m33,
            mask=mask,
            f0_hz=f0,
            valid_f0=vf0,
            areas65_log1p=areas,
            has_area=has_area,
            is_dpdfnet=is_dpdf,
            has_anatomy_gt=has_anat,
            spk_gender=spk_g,
            src_kind=src_k,
        )
        hrs = (B * T / 50.0) / 3600.0
        shard_entries.append({
            "path": str(sp),
            "clips": B,
            "frames": T,
            "hours": round(hrs, 5),
            "dpdf_clips": int(np.sum(is_dpdf)),
        })
        shard_id += 1
        tot_written += B
        tot_hours += hrs

    t_syn = time.perf_counter()

    def _write_progress(status_str: str) -> None:
        elapsed_s = max(time.perf_counter() - t_syn, 1e-3)
        rate_cps = tot_written / elapsed_s
        rem_clips = max(0, gathered_total - tot_written)
        eta_min = (rem_clips / rate_cps / 60.0) if rate_cps > 0.0 else 0.0
        _atomic_write_json(out_dir / "progress.json", {
            "updated_at": time.time(),
            "step_id": "D3",
            "script": "generate_stage3_flywheel_v2.py",
            "status": status_str,
            "clips_done": tot_written,
            "target_clips": gathered_total,
            "hours_done": round(tot_hours, 4),
            "total_hours": round(tot_hours, 4),
            "hours_target": round(hours_target_est, 4),
            "target_hours": round(hours_target_est, 4),
            "shards_done": shard_id,
            "shards_target": shards_target_est,
            "shards_total": shards_target_est,
            "rate_clips_per_sec": round(rate_cps, 2),
            "eta_minutes": round(eta_min, 1),
            "dpdf_ok": dpdf_ok,
            "dpdf_rejected": dpdf_rej,
            "nan_inf": nan_inf_rej,
        })

    _write_progress("running")
    max_pending_batches = 16
    with ProcessPoolExecutor(max_workers=args.dpdf_workers) as dpdf_ex, torch.inference_mode():
        pending_futs: list[tuple[list[Any], list[dict[str, Any]], int]] = []

        def _finish_batch(futs: list[Any], items: list[dict[str, Any]], T_val: int) -> None:
            nonlocal dpdf_ok, dpdf_rej
            for f in futs:
                ci, den = f.result()
                if den is not None and np.all(np.isfinite(den)):
                    pk = float(np.max(np.abs(den))) + 1e-6
                    items[ci]["wav"] = np.clip((den / pk) * 0.89, -0.99, 0.99).astype(np.float32)
                    items[ci]["is_dpdfnet"] = True
                    dpdf_ok += 1
                else:
                    dpdf_rej += 1
            _flush_shard(items, T_val)

        def _drain_ready(*, force_all: bool = False) -> None:
            keep = []
            for futs, items, T_val in pending_futs:
                if force_all or all(f.done() for f in futs):
                    _finish_batch(futs, items, T_val)
                else:
                    keep.append((futs, items, T_val))
            pending_futs[:] = keep
            # Bounded backpressure: wait for the oldest pending batch so queued wavs stay <= max_pending_batches
            while (not force_all) and len(pending_futs) >= max_pending_batches:
                futs, items, T_val = pending_futs.pop(0)
                _finish_batch(futs, items, T_val)

        def _submit_shard_chunk(chunk: list[dict[str, Any]], T_val: int) -> None:
            nonlocal dpdf_submitted, max_pending_seen
            if len(chunk) < min_flush_b:
                _flush_shard(chunk, T_val)
                return
            futs = []
            for ci, item in enumerate(chunk):
                if dpdf_submitted < args.dpdf_max_clips and float(rng.random()) < dpdf_prob:
                    futs.append(dpdf_ex.submit(
                        _dpdf_worker, (ci, item["wav"], bool(dpdf_submitted % 2 == 1), 400000 + dpdf_submitted)
                    ))
                    dpdf_submitted += 1
            if futs:
                pending_futs.append((futs, chunk, T_val))
                if len(pending_futs) > max_pending_seen:
                    max_pending_seen = len(pending_futs)
            else:
                _flush_shard(chunk, T_val)
            if len(pending_futs) >= max_pending_batches:
                _drain_ready(force_all=False)
                _write_progress("running")

        def _run_vocoder_sub(sub_items: list[dict[str, Any]]) -> np.ndarray:
            try:
                m33_b = torch.from_numpy(np.stack([c["lbl_f16"].astype(np.float32) for c in sub_items], axis=0)).to(device, non_blocking=True)
                f0_b = torch.from_numpy(np.stack([c["f0"] for c in sub_items], axis=0)).to(device, non_blocking=True)
                vf0_b = torch.from_numpy(np.stack([c["vf0"].astype(np.float32) for c in sub_items], axis=0)).to(device, non_blocking=True)
                spk_b = torch.from_numpy(spk_bank[[c["spk_idx"] for c in sub_items]]).to(device, non_blocking=True)

                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    y24 = gen(m33_b, f0_b, vf0_b, spk_b).float()
                y16_np = resample_24k_to_16k_torch(y24).cpu().numpy()
                del m33_b, f0_b, vf0_b, spk_b, y24
                return y16_np
            except RuntimeError as exc:
                msg = str(exc).lower()
                if len(sub_items) > 1 and ("cufft" in msg or "out of memory" in msg):
                    if device.type == "cuda":
                        torch.cuda.empty_cache()
                    mid = len(sub_items) // 2
                    return np.concatenate([
                        _run_vocoder_sub(sub_items[:mid]),
                        _run_vocoder_sub(sub_items[mid:]),
                    ], axis=0)
                raise

        for T in sorted(list(by_len.keys())):
            grp = by_len.pop(T)
            buf: list[dict[str, Any]] = []
            eff_bs = max(
                1,
                min(
                    int(args.batch_size),
                    int(args.max_batch_frames) // max(1, int(T)),
                    480000 // max(1, int(T) * int(T)),
                ),
            )
            for s in range(0, len(grp), eff_bs):
                sub = grp[s : s + eff_bs]
                y16 = _run_vocoder_sub(sub)

                for i, c in enumerate(sub):
                    w = y16[i]
                    if not np.all(np.isfinite(w)):
                        nan_inf_rej += 1
                        continue
                    rms = float(np.sqrt(np.mean(w * w) + 1e-12))
                    if rms < 0.008:
                        low_rms_rej += 1
                        continue
                    pk = float(np.max(np.abs(w))) + 1e-6
                    w = np.clip((w / pk) * 0.89, -0.99, 0.99).astype(np.float32)
                    buf.append({
                        "wav": w,
                        "phys_f16": c["phys_f16"],
                        "mask": c["mask"],
                        "f0": c["f0"],
                        "vf0": c["vf0"],
                        "areas": c["areas"],
                        "has_area": bool(c["has_area"]),
                        "is_dpdfnet": False,
                        "bucket": c["bucket"],
                        "src_kind": c["src_kind"],
                    })

                while len(buf) >= args.shard_size:
                    chunk = buf[: args.shard_size]
                    buf = buf[args.shard_size :]
                    _submit_shard_chunk(chunk, T)

            if len(buf) > 0:
                _submit_shard_chunk(buf, T)
            if device.type == "cuda":
                torch.cuda.empty_cache()
            if shard_id % 25 == 0 and shard_id > 0:
                _write_progress("running")
        _drain_ready(force_all=True)

    accept_rate = float(tot_written) / float(max(1, gathered_total))
    _write_progress("completed")
    meta = {
        "version": "core2_stage3_flywheel_v2",
        "created_at": time.time(),
        "voc_ckpt": str(args.voc_ckpt),
        "tt3_file": tt3_models.__file__,
        "speaker_bank": bank_info,
        "gather_stats": {"d1": d1_stats, "legacy_jd2": jd2_stats, "real_vc": real_stats},
        "target_clips": int(args.target_clips),
        "gathered_clips": gathered_total,
        "total_shards": len(shard_entries),
        "total_clips": tot_written,
        "total_hours": round(tot_hours, 4),
        "accept_rate": round(accept_rate, 5),
        "tail_dropped_clips": int(tail_dropped_clips),
        "max_pending_batches_seen": int(max_pending_seen),
        "cross_gender_mismatch": int(cross_gender_mismatch),
        "forbidden_spk_hits": int(forbidden_spk_hits),
        "val_spk_overlap": int(val_spk_overlap),
        "has_anatomy_gt_true": int(has_anatomy_gt_true),
        "nan_inf": int(nan_inf_rej),
        "low_rms_rejected": int(low_rms_rej),
        "dpdf_submitted": int(dpdf_submitted),
        "dpdf_ok": int(dpdf_ok),
        "dpdf_rejected": int(dpdf_rej),
        "src_kind_counts": {"d1_phys": src_counts[0], "legacy_phys": src_counts[1], "real_vc": src_counts[2]},
        "gender_counts": {"M": gender_counts[0], "F": gender_counts[1], "MID": gender_counts[2]},
        "wall_sec": round(time.perf_counter() - t0, 2),
        "shards": shard_entries,
    }
    _atomic_write_json(out_dir / "manifest_flywheel_v2.json", meta)
    meta_summary = {k: v for k, v in meta.items() if k != "shards"}
    print(f"[D3 DONE] {json.dumps(meta_summary, ensure_ascii=False, indent=2)}", flush=True)


if __name__ == "__main__":
    main()
