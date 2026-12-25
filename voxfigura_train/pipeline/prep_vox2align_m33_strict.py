"""Strict Narrow-IPA, Zero-Singing, 252-Vocab Multi-Process Audio Shard Builder (`vox2align_m33_shards_v2_strict`).

Consumes ONLY the Phase 2 audited & cross-verified strict narrow-IPA tables in:
  `${VOXFIGURA_DATA_ROOT}/strict_narrow_clean_v1\segments\`
    1. `zh_narrow_clean.jsonl.gz`         (aishell3_mfa_narrow, ong_iong, webedit -> LANG_ZH)
    2. `en_narrow_clean.jsonl.gz`         (timit, expresso, librispeech -> LANG_EN; split diphthongs + TIMIT tⁿ/dⁿ/tˡ/dˡ)
    3. `ja_jsut_jvs_l3_clean.tsv.gz`      (JSUT + JVS L3 -> LANG_JA, jvs086..100 val)
    4. `ko_seoul_clean.tsv.gz`            (Seoul Korean -> LANG_KO, s37..s40 val)
    5. `ar_arabic_clean.tsv.gz`           (Arabic -> LANG_AR, test val, 17.9k is_long)
    6. `fa_persian_clean.tsv.gz`          (Persian -> LANG_FA, last 30 val, 11.9k is_long)
    7. `doreco_strict_pulmonic_clean.tsv.gz` (18 strict pulmonic DoReCo langs -> LANG_WORLD, 10% unseen-lang val)
    8. `voxangeles_tierA_pulmonic_clean.tsv.gz` (27 Tier-A pulmonic packs -> LANG_WORLD, 10% unseen-lang val)
    9. `ucla_voice_clean.tsv.gz`          (UCLA creaky/breathy/modal vowels -> LANG_WORLD, heldout speakers excluded,
                                           tightly cropped target vowel + 0.18s true silence pad so unannotated onsets
                                           never masquerade as SIL_ID!)

Guarantees:
  - ZERO singing utterances (`gtsinger_zh`, `gtsinger_en` completely excluded).
  - ZERO non-pulmonic segments (double-checked against `is_non_pulmonic()`).
  - 252-slot `ALIGN_M33_VOCAB` IDs + per-frame `is_long` and `is_closure` uint8 masks.
  - Feeds ALL 3 Phase 3 strict-narrow models: `Vox2Align-Lite v2`, `Text2Prosody-Lite`, `IPA2Tract-Lite`.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
import gzip
import io
import json
from math import gcd
import os
from pathlib import Path
import re
import sys

# VoxFigura-Core-Training self-contained path bootstrap
from voxfigura_train.config import bootstrap_paths as _vf_bootstrap_paths
_vf_bootstrap_paths()
import tarfile
import time
from typing import Any
import zipfile

import numpy as np
from scipy.signal import resample_poly
import soundfile as sf
import torch

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from vox2align_m33_vocab import (  # noqa: E402
    ALIGN_M33_VOCAB,
    LANG_AR,
    LANG_EN,
    LANG_FA,
    LANG_JA,
    LANG_KO,
    LANG_NAMES,
    LANG_WORLD,
    LANG_ZH,
    SIL_ID,
    VOCAB_SIZE,
    is_non_pulmonic,
)

CORPUS_ROOT = Path(os.environ.get("M33_CORPUS_ROOT", os.environ.get("VOXFIGURA_DATA_ROOT", "data")))
STRICT_SEG_DIR = CORPUS_ROOT / "strict_narrow_clean_v1" / "segments"
OUT_DIR = CORPUS_ROOT / "vox2align_m33_shards_v2_strict"
OLD_SEOUL_CACHE = CORPUS_ROOT / "vox2align_m33_shards" / "_seoul_zip_cache" / "sound-flac.zip"
MULTI_ROOT = Path(os.environ.get("VOXFIGURA_MULTILANG_CORPUS_ROOT", "data/external_corpora"))
UCLA_BENCH_JSON = ROOT / "outputs" / "benchmarks" / "ucla_egg_bench.json"

SR = 16000
HOP = 320         # 50 Hz = 20 ms
MIN_FRAMES = 30   # 0.60 s (standard)
SHORT_MIN_FRAMES = 16  # 0.32 s (short isolated words/syllables: webedit/ong_iong/ucla_voice)
MAX_FRAMES = 400  # 8.00 s

_W_SWIFT = None


def _get_worker_swift():
    global _W_SWIFT
    if _W_SWIFT is None:
        os.environ["OMP_NUM_THREADS"] = "1"
        os.environ["MKL_NUM_THREADS"] = "1"
        from wide_f0_frontend import _load_swift_f0_cls
        cls = _load_swift_f0_cls()
        _W_SWIFT = cls(fmin=46.875, fmax=1200.0)
    return _W_SWIFT


def _extract_f0_q16(wav_16k: np.ndarray, n_frames: int) -> np.ndarray:
    sw = _get_worker_swift()
    hz, v = sw.extract_50hz(wav_16k, num_frames=n_frames)
    f0 = np.where(v, hz, 0.0)
    return np.clip(np.round(f0 * 16.0), 0, 32000).astype(np.int16)


def _norm_wav_16k(arr: np.ndarray, sr: int) -> np.ndarray | None:
    x = np.asarray(arr, dtype=np.float32)
    if x.ndim == 2:
        x = x[:, 0]
    if x.size < 800 or not np.all(np.isfinite(x)):
        return None
    if sr != SR:
        g = gcd(int(sr), SR)
        x = resample_poly(x, SR // g, int(sr) // g).astype(np.float32)
    rms = float(np.sqrt(np.mean(x * x) + 1e-12))
    if rms < 0.002 or not np.all(np.isfinite(x)):
        return None
    pk = float(np.max(np.abs(x))) + 1e-6
    return np.clip((x / pk) * 0.89, -0.99, 0.99).astype(np.float32)


def _intervals_to_utt(
    wav_16k: np.ndarray,
    intervals: list[tuple[float, float, int, int, int]],
    *,
    lang_id: int,
    source: str,
    spk_id: str,
    utt_id: str,
    split: str,
    min_frames: int = MIN_FRAMES,
    allow_single_phone: bool = False,
    min_speech_ratio: float = 0.15,
) -> dict[str, Any] | None:
    """Pack `(start_s, end_s, pid, is_long, is_closure)` intervals into a 50 Hz shard utterance."""
    n_frames = len(wav_16k) // HOP
    if n_frames < min_frames or n_frames > MAX_FRAMES:
        return None
    wav = wav_16k[: n_frames * HOP]
    rms = float(np.sqrt(np.mean(wav * wav) + 1e-12))
    if rms < 0.002:
        return None

    phone_ids = np.full(n_frames, SIL_ID, dtype=np.uint8)
    phone_bnd = np.zeros(n_frames, dtype=np.uint8)
    syl_bnd = np.zeros(n_frames, dtype=np.uint8)
    is_long_arr = np.zeros(n_frames, dtype=np.uint8)
    is_closure_arr = np.zeros(n_frames, dtype=np.uint8)
    ctc_seq: list[int] = []

    for s_s, e_s, pid, ilong, icl in intervals:
        if pid < 0 or pid >= VOCAB_SIZE:
            continue
        f0 = max(0, min(n_frames, int(round(s_s * 50.0))))
        f1 = max(f0, min(n_frames, int(round(e_s * 50.0))))
        if f1 <= f0:
            continue
        phone_ids[f0:f1] = pid
        if ilong:
            is_long_arr[f0:f1] = 1
        if icl:
            is_closure_arr[f0:f1] = 1
        if f0 < n_frames:
            phone_bnd[f0] = 1
        if pid != SIL_ID and (not ctc_seq or ctc_seq[-1] != pid):
            ctc_seq.append(pid)

    min_ctc = 1 if allow_single_phone else 2
    if len(ctc_seq) < min_ctc or len(ctc_seq) > max(1, n_frames // 2):
        return None
    speech_mask = (phone_ids != SIL_ID).astype(np.uint8)
    if float(speech_mask.mean()) < min_speech_ratio:
        return None

    syl_bnd[0] = speech_mask[0]
    if n_frames > 1:
        syl_bnd[1:] = ((speech_mask[1:] == 1) & (speech_mask[:-1] == 0)).astype(np.uint8)

    f0_q16 = _extract_f0_q16(wav, n_frames)
    pk = float(np.max(np.abs(wav))) + 1e-6
    wav_i16 = np.clip(np.round((wav / pk) * 0.89 * 32767.0), -32767, 32767).astype(np.int16)

    return {
        "utt_id": utt_id,
        "source": source,
        "split": split,
        "spk_id": spk_id,
        "lang_id": int(lang_id),
        "n_frames": int(n_frames),
        "wav_i16": wav_i16,
        "phone_ids": phone_ids,
        "phone_bnd": phone_bnd,
        "syl_bnd": syl_bnd,
        "speech_mask": speech_mask,
        "ctc_phones": np.asarray(ctc_seq, dtype=np.uint8),
        "f0_q16": f0_q16,
        "is_long": is_long_arr,
        "is_closure": is_closure_arr,
    }


def _slice_intervals_to_records(
    wav_16k: np.ndarray,
    ivs: list[tuple[float, float, int, int, int]],
    *,
    lang_id: int,
    source: str,
    spk_id: str,
    utt_id: str,
    split: str,
    max_sec: float = 7.6,
    short_ok: bool = False,
) -> list[dict[str, Any]]:
    """Slice one utterance's verified strict-IPA intervals (splitting at silence if > 7.6s)."""
    tot_s = len(wav_16k) / float(SR)
    ivs = [(max(0.0, a), min(tot_s, b), p, il, ic) for a, b, p, il, ic in ivs if a < tot_s and b > a]
    if not ivs:
        return []
    non_sil = [x for x in ivs if x[2] != SIL_ID]
    if len(non_sil) < 2:
        return []
    span_s = non_sil[-1][1] - non_sil[0][0]
    min_f = SHORT_MIN_FRAMES if short_ok else MIN_FRAMES
    min_span_s = 0.32 if short_ok else 0.62

    if span_s <= max_sec:
        pad_l = max(0.0, non_sil[0][0] - 0.12)
        pad_r = min(tot_s, non_sil[-1][1] + 0.12)
        if pad_r - pad_l < min_span_s:
            if not short_ok or (pad_r - pad_l) < 0.18:
                return []
            # Pad short studio syllables symmetrically with true silence up to 0.36s
            s0, s1 = int(round(pad_l * SR)), int(round(pad_r * SR))
            seg_w = wav_16k[s0:s1].copy()
            if len(seg_w) < 640:
                return []
            fade = min(80, len(seg_w) // 8)
            if fade > 0:
                ramp = 0.5 * (1.0 - np.cos(np.linspace(0.0, np.pi, fade, dtype=np.float32)))
                seg_w[:fade] *= ramp
                seg_w[-fade:] *= ramp[::-1]
            need_s = max(0.0, (0.38 - len(seg_w) / float(SR)) * 0.5)
            pad_n = int(round(need_s * SR))
            padded = np.concatenate([np.zeros(pad_n, dtype=np.float32), seg_w, np.zeros(pad_n, dtype=np.float32)])
            shift_s = pad_n / float(SR) - pad_l
            rel_ivs = [(a + shift_s, b + shift_s, p, il, ic) for a, b, p, il, ic in ivs if b > pad_l and a < pad_r]
            rec = _intervals_to_utt(
                padded, rel_ivs,
                lang_id=lang_id, source=source, spk_id=spk_id, utt_id=utt_id, split=split,
                min_frames=SHORT_MIN_FRAMES, allow_single_phone=False, min_speech_ratio=0.10,
            )
            return [rec] if rec is not None else []

        s0, s1 = int(round(pad_l * SR)), int(round(pad_r * SR))
        rel_ivs = [(a - pad_l, b - pad_l, p, il, ic) for a, b, p, il, ic in ivs if b > pad_l and a < pad_r]
        rec = _intervals_to_utt(
            wav_16k[s0:s1], rel_ivs,
            lang_id=lang_id, source=source, spk_id=spk_id, utt_id=utt_id, split=split,
            min_frames=min_f,
        )
        return [rec] if rec is not None else []

    # Long utterance (> 7.6s): slice cleanly at silence boundaries
    out: list[dict[str, Any]] = []
    cur: list[tuple[float, float, int, int, int]] = []
    c_start: float | None = None
    seg_i = 0

    def _flush(end_t: float) -> None:
        nonlocal cur, c_start, seg_i
        if c_start is None or not cur:
            cur, c_start = [], None
            return
        if (end_t - c_start) >= 0.70 and sum(1 for x in cur if x[2] != SIL_ID) >= 3:
            pl = max(0.0, c_start - 0.10)
            pr = min(tot_s, end_t + 0.10)
            s0, s1 = int(round(pl * SR)), int(round(pr * SR))
            rel = [(a - pl, b - pl, p, il, ic) for a, b, p, il, ic in cur]
            r = _intervals_to_utt(
                wav_16k[s0:s1], rel,
                lang_id=lang_id, source=source, spk_id=spk_id,
                utt_id=f"{utt_id}_c{seg_i:02d}", split=split,
                min_frames=MIN_FRAMES,
            )
            if r is not None:
                out.append(r)
                seg_i += 1
        cur, c_start = [], None

    for a, b, p, il, ic in ivs:
        if p == SIL_ID:
            if c_start is not None and ((a - c_start) >= 2.5 or (b - a) >= 0.40):
                _flush(a)
            elif c_start is not None:
                cur.append((a, b, SIL_ID, 0, 0))
            continue
        if c_start is None:
            c_start = a
        elif (b - c_start) > 7.2:
            _flush(a)
            c_start = a
        cur.append((a, b, p, il, ic))
    if c_start is not None and cur:
        _flush(cur[-1][1])
    return out


def _ucla_crop_to_record(
    wav_16k: np.ndarray,
    ivs: list[tuple[float, float, int, int, int]],
    *,
    lang_id: int,
    source: str,
    spk_id: str,
    utt_id: str,
    split: str,
) -> list[dict[str, Any]]:
    """Tightly crop annotated UCLA vowel span(s) and pad with 0.18s true silence so unannotated onsets never corrupt SIL."""
    tot_s = len(wav_16k) / float(SR)
    out: list[dict[str, Any]] = []
    valid = [(max(0.0, a), min(tot_s, b), p, il, ic) for a, b, p, il, ic in ivs if p != SIL_ID and b > a + 0.04]
    if not valid:
        return out
    pad_s = 0.18
    pad_n = int(round(pad_s * SR))
    for k, (a, b, p, il, ic) in enumerate(valid):
        s0, s1 = int(round(a * SR)), int(round(b * SR))
        if s1 - s0 < 640:  # < 40 ms
            continue
        seg = wav_16k[s0:s1].copy()
        rms = float(np.sqrt(np.mean(seg * seg) + 1e-12))
        if rms < 0.002:
            continue
        pk = float(np.max(np.abs(seg))) + 1e-6
        seg = np.clip((seg / pk) * 0.89, -0.99, 0.99).astype(np.float32)
        fade = min(80, len(seg) // 6)  # 5 ms smooth raised-cosine edge
        if fade > 0:
            ramp = 0.5 * (1.0 - np.cos(np.linspace(0.0, np.pi, fade, dtype=np.float32)))
            seg[:fade] *= ramp
            seg[-fade:] *= ramp[::-1]
        padded = np.concatenate([np.zeros(pad_n, dtype=np.float32), seg, np.zeros(pad_n, dtype=np.float32)])
        dur_s = len(seg) / float(SR)
        rec = _intervals_to_utt(
            padded,
            [(pad_s, pad_s + dur_s, p, il, ic)],
            lang_id=lang_id,
            source=source,
            spk_id=spk_id,
            utt_id=(utt_id if len(valid) == 1 else f"{utt_id}_v{k}"),
            split=split,
            min_frames=SHORT_MIN_FRAMES,
            allow_single_phone=True,
            min_speech_ratio=0.08,
        )
        if rec is not None:
            out.append(rec)
    return out


# ---------------------------------------------------------------------------
# Parallel Workers
# ---------------------------------------------------------------------------
def _worker_jsonl_chunk(items: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Pack ZH / EN clean JSONL records (`zh_narrow_clean.jsonl.gz`, `en_narrow_clean.jsonl.gz`)."""
    out: list[dict[str, Any]] = []
    for it in items:
        wp = str(it.get("wav_path", ""))
        if not wp or not os.path.isfile(wp):
            continue
        try:
            wav, sr = sf.read(wp, dtype="float32", always_2d=False)
        except Exception:
            continue
        w16 = _norm_wav_16k(wav, sr)
        if w16 is None:
            continue
        segs = it.get("segments") or []
        ivs: list[tuple[float, float, int, int, int]] = []
        has_np = False
        for seg in segs:
            ipa = str(seg.get("ipa", ""))
            if ipa and is_non_pulmonic(ipa):
                has_np = True
                break
            a = float(seg.get("start_sec", 0.0))
            b = float(seg.get("end_sec", 0.0))
            if b <= a:
                continue
            vid = seg.get("vocab_id")
            if seg.get("is_sil") or vid is None or int(vid) == SIL_ID:
                ivs.append((a, b, SIL_ID, 0, 0))
            else:
                pid = int(vid)
                if 0 < pid < VOCAB_SIZE:
                    ivs.append((a, b, pid, int(seg.get("is_long", 0) or 0), 1 if seg.get("is_closure") else 0))
        if has_np or not ivs:
            continue
        src = str(it.get("source", ""))
        short_ok = src in ("webedit", "ong_iong")
        out.extend(_slice_intervals_to_records(
            w16, ivs,
            lang_id=int(it["lang_id"]),
            source=src,
            spk_id=str(it.get("spk_id") or f"{src}:{str(it.get('utt_id', ''))[:12]}"),
            utt_id=str(it["utt_id"]),
            split=str(it.get("split", "train")),
            short_ok=short_ok,
        ))
    return out


def _worker_zip_strict_chunk(
    args_tuple: tuple[str, bool, bool, list[tuple[str, list[dict[str, Any]]]]],
) -> list[dict[str, Any]]:
    zip_path, allow_base_fallback, is_ucla, member_groups = args_tuple
    out: list[dict[str, Any]] = []
    if not os.path.isfile(zip_path):
        return out
    try:
        with zipfile.ZipFile(zip_path, "r") as zf:
            names = set(zf.namelist())
            by_base = {Path(n).name.lower(): n for n in names} if allow_base_fallback else {}
            by_stem = {Path(n).stem.lower(): n for n in names} if allow_base_fallback else {}
            for member, utt_list in member_groups:
                if member in names:
                    real_m = member
                elif allow_base_fallback:
                    real_m = by_base.get(Path(member).name.lower()) or by_stem.get(Path(member).stem.lower())
                else:
                    real_m = None
                if not real_m:
                    continue
                try:
                    wav, sr = sf.read(io.BytesIO(zf.read(real_m)), dtype="float32", always_2d=False)
                except Exception:
                    continue
                w16 = _norm_wav_16k(wav, sr)
                if w16 is None:
                    continue
                for u in utt_list:
                    if is_ucla:
                        out.extend(_ucla_crop_to_record(
                            w16, u["ivs"],
                            lang_id=u["lang_id"], source=u["source"], spk_id=u["spk_id"],
                            utt_id=u["utt_id"], split=u["split"],
                        ))
                    else:
                        out.extend(_slice_intervals_to_records(
                            w16, u["ivs"],
                            lang_id=u["lang_id"], source=u["source"], spk_id=u["spk_id"],
                            utt_id=u["utt_id"], split=u["split"],
                        ))
    except Exception as exc:
        print(f"  [WARN] Zip worker error on {zip_path}: {exc}", flush=True)
    return out


def _worker_file_strict_chunk(file_groups: list[tuple[str, list[dict[str, Any]]]]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for fpath, utt_list in file_groups:
        if not os.path.isfile(fpath):
            continue
        try:
            wav, sr = sf.read(fpath, dtype="float32", always_2d=False)
        except Exception:
            continue
        w16 = _norm_wav_16k(wav, sr)
        if w16 is None:
            continue
        for u in utt_list:
            out.extend(_slice_intervals_to_records(
                w16, u["ivs"],
                lang_id=u["lang_id"], source=u["source"], spk_id=u["spk_id"],
                utt_id=u["utt_id"], split=u["split"],
            ))
    return out


def _expand_vocab_ids(a: float, b: float, vid_str: str, is_long: int) -> list[tuple[float, float, int, int, int]]:
    """Expand single or comma-separated `vocab_ids` (e.g., Korean `37,43` glide+vowel) into timed intervals."""
    parts = [p.strip() for p in vid_str.split(",") if p.strip()]
    if not parts:
        return []
    pids: list[int] = []
    for p in parts:
        try:
            v = int(p)
        except ValueError:
            continue
        if 0 < v < VOCAB_SIZE:
            pids.append(v)
    if not pids:
        return []
    if len(pids) == 1:
        return [(a, b, pids[0], is_long, 0)]
    if len(pids) == 2:
        mid = a + 0.35 * (b - a)
        return [(a, mid, pids[0], 0, 0), (mid, b, pids[1], is_long, 0)]
    dur = (b - a) / float(len(pids))
    return [(a + i * dur, a + (i + 1) * dur, pid, is_long if i == len(pids) - 1 else 0, 0) for i, pid in enumerate(pids)]


def _load_clean_tsv_grouped(
    tsv_gz_path: Path,
    *,
    default_source: str,
    lang_id: int,
    seoul_zip_override: str | None = None,
    ucla_heldout: set[tuple[str, str]] | None = None,
) -> tuple[dict[str, dict[str, list[dict[str, Any]]]], dict[str, list[dict[str, Any]]], dict[str, int]]:
    """Read one Phase 2 cleaned `.tsv.gz` into zip-grouped and file-grouped utterance dicts."""
    stats = {"rows": 0, "skipped_heldout": 0, "skipped_np": 0}
    if not tsv_gz_path.is_file():
        return {}, {}, stats
    utts: dict[tuple[str, str, str], dict[str, Any]] = {}
    with gzip.open(tsv_gz_path, "rt", encoding="utf-8", errors="replace") as f:
        hdr = f.readline().rstrip("\n").split("\t")
        ix = {k: i for i, k in enumerate(hdr)}
        i_corp = ix["corpus"]
        i_sub = ix["subcorpus"]
        i_spk = ix["speaker"]
        i_uid = ix["utterance_id"]
        i_aud = ix["audio"]
        i_s = ix["start_s"]
        i_e = ix["end_s"]
        i_ni = ix["narrow_ipa"]
        i_vid = ix["vocab_ids"]
        i_long = ix["is_long"]
        i_note = ix["rule_note"]
        for line in f:
            cols = line.rstrip("\n").split("\t")
            if len(cols) <= i_note:
                continue
            stats["rows"] += 1
            note = cols[i_note]
            if "eval_heldout_speaker" in note:
                stats["skipped_heldout"] += 1
                continue
            corp = cols[i_corp].strip()
            sub = cols[i_sub].strip()
            spk = cols[i_spk].strip()
            uid = cols[i_uid].strip()
            aud = cols[i_aud].strip()
            if default_source == "ucla_voice" and ucla_heldout:
                if (sub.lower(), spk.lower()) in ucla_heldout:
                    stats["skipped_heldout"] += 1
                    continue
            n_ipa = cols[i_ni].strip()
            if n_ipa and is_non_pulmonic(n_ipa):
                stats["skipped_np"] += 1
                continue
            try:
                s_s = float(cols[i_s])
                e_s = float(cols[i_e])
                ilong = int(cols[i_long])
            except ValueError:
                continue
            if e_s <= s_s:
                continue
            src = default_source
            if default_source == "ja_l3":
                src = "jsut_ja" if corp.upper() == "JSUT" else "jvs_ja"
            key = (src, aud, uid)
            u = utts.get(key)
            if u is None:
                u = {"src": src, "audio": aud, "sub": sub, "spk": spk, "uid": uid, "ivs": []}
                utts[key] = u
            u["ivs"].extend(_expand_vocab_ids(s_s, e_s, cols[i_vid].strip(), ilong))

    sub_list = sorted({u["sub"] for u in utts.values()})
    val_subs = {s for i, s in enumerate(sub_list) if i % 10 == 9}
    ordered_keys = sorted(utts.keys())
    n_tot = len(ordered_keys)

    zip_groups: dict[str, dict[str, list[dict[str, Any]]]] = defaultdict(lambda: defaultdict(list))
    file_groups: dict[str, list[dict[str, Any]]] = defaultdict(list)

    for k_idx, key in enumerate(ordered_keys):
        u = utts[key]
        src, aud, sub, spk, uid = u["src"], u["audio"], u["sub"], u["spk"], u["uid"]
        if src == "jvs_ja":
            m_j = re.match(r"jvs(\d+)", spk.lower())
            split = "val" if (m_j and int(m_j.group(1)) >= 86) else "train"
            spk_id = f"jvs:{spk}"
        elif src == "jsut_ja":
            split = "train"
            spk_id = "jsut:studio01"
        elif src == "seoul_ko":
            m_s = re.match(r"s(\d+)", spk.lower())
            split = "val" if (m_s and int(m_s.group(1)) >= 37) else "train"
            spk_id = f"seoul:{spk}"
        elif src == "arabic_ar":
            split = "val" if sub.lower() == "test" else "train"
            spk_id = "arabic:studio01"
        elif src == "persian_fa":
            split = "val" if k_idx >= max(1, n_tot - 30) else "train"
            spk_id = "persian:studio01"
        elif src in ("voxangeles", "doreco"):
            split = "val" if sub in val_subs else "train"
            spk_id = f"{src}:{sub}:{spk}"
        else:
            split = "train"
            spk_id = f"{src}:{sub}:{spk}"

        rec_meta = {
            "utt_id": f"{src}_{uid.replace('/', '_')}",
            "source": src,
            "spk_id": spk_id,
            "lang_id": lang_id,
            "split": split,
            "ivs": u["ivs"],
        }
        if "::" in aud:
            arc_rel, mem = aud.split("::", 1)
            if seoul_zip_override and arc_rel.lower().endswith(".tgz"):
                zip_groups[seoul_zip_override][mem].append(rec_meta)
            else:
                zip_groups[str(MULTI_ROOT / arc_rel)][mem].append(rec_meta)
        else:
            file_groups[str(MULTI_ROOT / aud)].append(rec_meta)

    return zip_groups, file_groups, stats


class StreamingShardWriter:
    def __init__(self, out_dir: Path, shard_size: int = 512) -> None:
        self.out_dir = out_dir
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.shard_size = shard_size
        self.bufs: dict[str, list[dict[str, Any]]] = {"train": [], "val": []}
        self.shard_idx: dict[str, int] = {"train": 0, "val": 0}
        self.shards: dict[str, list[dict[str, Any]]] = {"train": [], "val": []}
        self.hours_by_source: dict[str, dict[str, float]] = {"train": defaultdict(float), "val": defaultdict(float)}
        self.clips_by_source: dict[str, dict[str, int]] = {"train": defaultdict(int), "val": defaultdict(int)}
        self.hours_by_lang: dict[str, dict[str, float]] = {"train": defaultdict(float), "val": defaultdict(float)}
        self.long_frames_by_lang: dict[str, int] = defaultdict(int)
        self.closure_frames_by_lang: dict[str, int] = defaultdict(int)
        self.audit_samples: dict[str, list[tuple[str, str, str]]] = defaultdict(list)

    def add_many(self, items: list[dict[str, Any]]) -> None:
        for it in items:
            sp = "val" if it.get("split") == "val" else "train"
            hrs = int(it["n_frames"]) / 50.0 / 3600.0
            src = str(it["source"])
            lname = LANG_NAMES[int(it["lang_id"])]
            self.hours_by_source[sp][src] += hrs
            self.clips_by_source[sp][src] += 1
            self.hours_by_lang[sp][lname] += hrs
            if "is_long" in it:
                self.long_frames_by_lang[lname] += int(np.sum(it["is_long"] > 0))
            if "is_closure" in it:
                self.closure_frames_by_lang[lname] += int(np.sum(it["is_closure"] > 0))
            if len(self.audit_samples[lname]) < 20:
                seq = " ".join(ALIGN_M33_VOCAB[int(pid)] for pid in it["ctc_phones"][:48])
                self.audit_samples[lname].append((str(it["utt_id"]), src, seq))
            self.bufs[sp].append(it)
            if len(self.bufs[sp]) >= self.shard_size:
                self._flush(sp)

    def _flush(self, sp: str) -> None:
        items = self.bufs[sp]
        if not items:
            return
        sid = self.shard_idx[sp]
        self.shard_idx[sp] += 1
        path = self.out_dir / f"{sp}_{sid:05d}.pt"
        hrs = sum(int(x["n_frames"]) for x in items) / 50.0 / 3600.0
        torch.save(items, path, pickle_protocol=4)
        self.shards[sp].append({
            "path": str(path),
            "clips": len(items),
            "hours": round(hrs, 5),
            "sources": sorted({str(x["source"]) for x in items}),
        })
        self.bufs[sp] = []

    def finalize(self) -> dict[str, Any]:
        for sp in ("train", "val"):
            self._flush(sp)
        manifest = {
            "created_at": time.time(),
            "narrow_ipa_strict": True,
            "strict_clean_version": "strict_narrow_clean_v1",
            "singing_included": False,
            "vocab_size": VOCAB_SIZE,
            "vocab": list(ALIGN_M33_VOCAB),
            "lang_names": list(LANG_NAMES),
            "train_hours_total": round(sum(self.hours_by_source["train"].values()), 3),
            "val_hours_total": round(sum(self.hours_by_source["val"].values()), 3),
            "hours_by_source": {sp: {k: round(v, 3) for k, v in sorted(d.items())} for sp, d in self.hours_by_source.items()},
            "hours_by_lang": {sp: {k: round(v, 3) for k, v in sorted(d.items())} for sp, d in self.hours_by_lang.items()},
            "clips_by_source": {sp: dict(sorted(d.items())) for sp, d in self.clips_by_source.items()},
            "long_frames_by_lang": dict(sorted(self.long_frames_by_lang.items())),
            "closure_frames_by_lang": dict(sorted(self.closure_frames_by_lang.items())),
            "shards": self.shards,
        }
        mp = self.out_dir / "manifest_align_m33.json"
        mp.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")

        rep_lines = [
            "# VoxFigura M33 Strict Narrow-IPA Shard Audit Report (v2_strict, Zero Singing)",
            "",
            f"- Vocab size: `{VOCAB_SIZE}`",
            f"- Train total: **`{manifest['train_hours_total']:.2f} h`** | Val total: **`{manifest['val_hours_total']:.2f} h`**",
            f"- Train hours by lang: `{manifest['hours_by_lang']['train']}`",
            f"- Val hours by lang: `{manifest['hours_by_lang']['val']}`",
            f"- `is_long` frames by lang: `{manifest['long_frames_by_lang']}`",
            f"- `is_closure` frames by lang: `{manifest['closure_frames_by_lang']}`",
            "",
        ]
        for lname in sorted(self.audit_samples.keys()):
            rep_lines.append(f"## Language: `{lname}` (first 20 packed clips)")
            rep_lines.append("")
            rep_lines.append("| # | Utterance ID | Source | Strict Narrow-IPA Sequence |")
            rep_lines.append("| ---: | --- | --- | --- |")
            for idx_s, (uid, src, seq) in enumerate(self.audit_samples[lname], 1):
                rep_lines.append(f"| {idx_s} | `{uid}` | `{src}` | `{seq}` |")
            rep_lines.append("")
        audit_md = ROOT / "outputs" / "narrow_ipa_audit_report_v2_strict.md"
        audit_md.parent.mkdir(parents=True, exist_ok=True)
        audit_md.write_text("\n".join(rep_lines), encoding="utf-8")
        return manifest


def _ensure_seoul_flac_zip(out_dir: Path) -> str | None:
    if OLD_SEOUL_CACHE.is_file():
        print(f"[Seoul] Reusing existing read-only cache: {OLD_SEOUL_CACHE}", flush=True)
        return str(OLD_SEOUL_CACHE)
    seoul_snd_tgz = MULTI_ROOT / "Seoul_Corpus" / "sound.tgz"
    if not seoul_snd_tgz.is_file():
        return None
    cache_dir = out_dir / "_seoul_zip_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    snd_zip_p = cache_dir / "sound-flac.zip"
    if not snd_zip_p.is_file():
        print("[Seoul] Extracting sound-flac.zip once to local cache...", flush=True)
        with tarfile.open(seoul_snd_tgz, "r:gz") as tf:
            for m in tf.getmembers():
                if m.isfile() and m.name.lower().endswith(".zip"):
                    with tf.extractfile(m) as src_f, open(snd_zip_p, "wb") as dst_f:  # type: ignore[union-attr]
                        while True:
                            buf = src_f.read(4 * 1024 * 1024)
                            if not buf:
                                break
                            dst_f.write(buf)
                    break
    return str(snd_zip_p) if snd_zip_p.is_file() else None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--shard-size", type=int, default=512)
    ap.add_argument("--out-dir", type=str, default=str(OUT_DIR))
    args = ap.parse_args()

    t0 = time.perf_counter()
    out_dir = Path(args.out_dir)
    if out_dir.is_dir():
        for old_pt in out_dir.glob("*.pt"):
            old_pt.unlink(missing_ok=True)
    writer = StreamingShardWriter(out_dir, shard_size=args.shard_size)

    ucla_heldout: set[tuple[str, str]] = set()
    if UCLA_BENCH_JSON.is_file():
        ub = json.loads(UCLA_BENCH_JSON.read_text(encoding="utf-8"))
        raw_ho = ub.get("heldout_speakers_exclude_from_train") or {}
        if isinstance(raw_ho, dict):
            for lang_k, spks in raw_ho.items():
                for spk_v in spks:
                    ucla_heldout.add((str(lang_k).lower(), str(spk_v).lower()))
    print(f"[Prep v2_strict] vocab={VOCAB_SIZE} | UCLA held-out guard={len(ucla_heldout)} speakers | out={out_dir}", flush=True)

    seoul_zip = _ensure_seoul_flac_zip(out_dir)

    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        # 1 & 2: Clean spoken ZH & EN JSONL corpora (ZERO singing!)
        for tag, fname, lid in (
            ("1/9", "zh_narrow_clean.jsonl.gz", LANG_ZH),
            ("2/9", "en_narrow_clean.jsonl.gz", LANG_EN),
        ):
            jp = STRICT_SEG_DIR / fname
            if not jp.is_file():
                raise FileNotFoundError(f"Missing required clean JSONL: {jp}")
            print(f"[{tag}] Packing {fname}...", flush=True)
            recs: list[dict[str, Any]] = []
            with gzip.open(jp, "rt", encoding="utf-8") as fh:
                for line in fh:
                    line = line.strip()
                    if not line:
                        continue
                    r = json.loads(line)
                    r["lang_id"] = int(lid)
                    recs.append(r)
            chunks = [recs[i : i + 256] for i in range(0, len(recs), 256)]
            del recs
            got = 0
            for res in ex.map(_worker_jsonl_chunk, chunks):
                writer.add_many(res)
                got += len(res)
            print(f"  [{fname}] DONE ({got} clips, {time.perf_counter()-t0:.1f}s)", flush=True)

        # 3..9: All 7 Phase 2 cleaned strict narrow-IPA TSV tables!
        tables = [
            ("3/9", "ja_jsut_jvs_l3_clean.tsv.gz", "ja_l3", LANG_JA, None),
            ("4/9", "ko_seoul_clean.tsv.gz", "seoul_ko", LANG_KO, seoul_zip),
            ("5/9", "ar_arabic_clean.tsv.gz", "arabic_ar", LANG_AR, None),
            ("6/9", "fa_persian_clean.tsv.gz", "persian_fa", LANG_FA, None),
            ("7/9", "doreco_strict_pulmonic_clean.tsv.gz", "doreco", LANG_WORLD, None),
            ("8/9", "voxangeles_tierA_pulmonic_clean.tsv.gz", "voxangeles", LANG_WORLD, None),
            ("9/9", "ucla_voice_clean.tsv.gz", "ucla_voice", LANG_WORLD, None),
        ]
        for tag, fname, src_key, lid, sz_ovr in tables:
            tp = STRICT_SEG_DIR / fname
            if not tp.is_file():
                raise FileNotFoundError(f"Missing required clean TSV: {tp}")
            print(f"[{tag}] Loading {fname}...", flush=True)
            zgroups, fgroups, st = _load_clean_tsv_grouped(
                tp,
                default_source=src_key,
                lang_id=lid,
                seoul_zip_override=sz_ovr,
                ucla_heldout=(ucla_heldout if src_key == "ucla_voice" else None),
            )
            got = 0
            allow_fb = src_key in ("seoul_ko", "ucla_voice")
            is_ucla = src_key == "ucla_voice"
            z_tasks = []
            for zp, m_dict in zgroups.items():
                mlist = list(m_dict.items())
                csz = 20 if src_key == "seoul_ko" else 128
                for i in range(0, len(mlist), csz):
                    z_tasks.append((zp, allow_fb, is_ucla, mlist[i : i + csz]))
            if z_tasks:
                for res in ex.map(_worker_zip_strict_chunk, z_tasks):
                    writer.add_many(res)
                    got += len(res)
            if fgroups:
                flist = list(fgroups.items())
                f_tasks = [flist[i : i + 8] for i in range(0, len(flist), 8)]
                for res in ex.map(_worker_file_strict_chunk, f_tasks):
                    writer.add_many(res)
                    got += len(res)
            print(
                f"  [{src_key}] DONE ({got} clips | heldout_skipped={st['skipped_heldout']} | "
                f"np_skipped={st['skipped_np']} | {time.perf_counter()-t0:.1f}s)",
                flush=True,
            )

    manifest = writer.finalize()
    assert "singing_zh" not in manifest["hours_by_lang"]["train"], "Singing leaked into train!"
    assert "singing_en" not in manifest["hours_by_lang"]["train"], "Singing leaked into train!"
    assert manifest["vocab_size"] == 252, f"Expected 252 vocab, got {manifest['vocab_size']}"
    print(
        f"\n[Vox2Align-M33 v2_strict Prep DONE] train={manifest['train_hours_total']:.2f} h | "
        f"val={manifest['val_hours_total']:.2f} h | wall={(time.perf_counter()-t0)/60:.1f} min\n"
        f"  hours_by_lang(train): {manifest['hours_by_lang']['train']}\n"
        f"  hours_by_lang(val)  : {manifest['hours_by_lang']['val']}\n"
        f"  clips_by_source(tr) : {manifest['clips_by_source']['train']}\n"
        f"  long_frames_by_lang : {manifest['long_frames_by_lang']}\n"
        f"  closure_frames_lang : {manifest['closure_frames_by_lang']}",
        flush=True,
    )


if __name__ == "__main__":
    main()
