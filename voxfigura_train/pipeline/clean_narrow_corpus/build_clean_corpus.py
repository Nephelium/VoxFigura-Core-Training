"""Batch Strict Narrow-IPA Cleaning & Fixed-Seed Stratified QC Builder (Phase 2).

Strictly READ-ONLY on all raw corpora (`${VOXFIGURA_MULTILANG_CORPUS_ROOT}`, `${VOXFIGURA_DATA_ROOT}`).
Writes ALL cleaned datasets, non-pulmonic archives, and stratified random-sampling QC reports
exclusively to `${VOXFIGURA_DATA_ROOT}/strict_narrow_clean_v1\\`.

Usage:
    & 'python' -B -X utf8 experiments/m33_v2/clean_narrow_corpus/build_clean_corpus.py
"""
from __future__ import annotations

from collections import Counter, defaultdict
import csv
import gzip
import json
from pathlib import Path
import random
import re
import sys

# VoxFigura-Core-Training self-contained path bootstrap
from voxfigura_train.config import bootstrap_paths as _vf_bootstrap_paths
_vf_bootstrap_paths()
import time
import unicodedata
from typing import Any, Dict, List, Optional, Sequence, Tuple
from zipfile import ZipFile

import torch

THIS_DIR = Path(__file__).resolve().parent
M33_DIR = THIS_DIR.parent
REPO_ROOT = M33_DIR.parents[1]
KF_PKG_DIR = REPO_ROOT / "engine" / "model_bundle" / "packages" / "kf_ipa_synth"
for p in (str(THIS_DIR), str(M33_DIR), str(KF_PKG_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from kf_ipa_synth.phonetics import ipa_to_phon_features_32_checked  # noqa: E402
import rules_clean as rc  # noqa: E402
import vox2align_m33_vocab as mv  # noqa: E402

# ---------------------------------------------------------------------------
# Strict Read-Only Inputs & Isolated New Output Directory
# ---------------------------------------------------------------------------
MULTI_ROOT = Path(os.environ.get("VOXFIGURA_MULTILANG_CORPUS_ROOT", "data/external_corpora"))
MULTI_SEG_DIR = MULTI_ROOT / "_标注核查" / "严式IPA转换" / "segments"
MULTI_TAB_DIR = MULTI_ROOT / "_标注核查" / "严式IPA转换" / "tables"
UCLA_ROOT = MULTI_ROOT / "UCLA_发声态"

KF_V2_ROOT = Path(os.environ.get("VOXFIGURA_DATA_ROOT", "data")) / "kf_dataset_narrow_v2"
ALIGN_V2_PT = Path(os.environ.get("VOXFIGURA_DATA_ROOT", "data")) / "vox2align_v2" / "align_v2_dataset.pt"
BAD_JVS_TSV = MULTI_ROOT / "_标注核查" / "日语时界异常.tsv"
UCLA_BENCH_JSON = M33_DIR / "outputs" / "benchmarks" / "ucla_egg_bench.json"

OUT_ROOT = Path(os.environ.get("VOXFIGURA_DATA_ROOT", "data") + "/strict_narrow_clean_v1")
OUT_SEG_DIR = OUT_ROOT / "segments"
OUT_NP_DIR = OUT_ROOT / "non_pulmonic_archive"
OUT_QC_DIR = OUT_ROOT / "qc_reports"

SAMPLE_SEED = 20261203
SAMPLES_PER_CORPUS = 10

CLEAN_TSV_HEADER = [
    "corpus", "subcorpus", "speaker", "utterance_id", "audio", "annotation",
    "tier", "seg_index", "start_s", "end_s", "source_label",
    "narrow_ipa", "vocab_tokens", "vocab_ids", "is_long", "vf32_known",
    "evidence_tier", "rule_note",
]

# Audited DoReCo exclusions
DORECO_NON_PULMONIC_LANGS = frozenset({
    "nngg1234",  # N||ng (3,680 clicks)
    "goro1270",  # Gorwaa (1,409 ejectives)
    "sanz1248",  # Sanzhi Dargwa (1,157 ejectives)
    "svan1243",  # Svan (1,015 ejectives)
    "taba1259",  # Tabasaran (1,048 ejectives)
    "yuca1254",  # Yucatec Maya (497 implosives + 373 ejectives)
    "kaka1265",  # Kakabe (41 implosives)
})
DORECO_CONFLICT_BROAD_LANGS = frozenset({
    "sout3282",  # Broad Southern England English (0% diacritics, collides with strict EN)
    "jeju1234",  # Jeju Korean (broad/conflicting notation vs Seoul Korean)
})

# Audited VoxAngeles exclusions (all 15 non-pulmonic packs + conflicting duplicates)
VOXANGELES_NON_PULMONIC_PACKS = frozenset({
    "ady", "cji", "abk", "apw", "agx", "lkt",          # ejectives
    "led", "afn", "guj", "fub", "tsw", "ffm", "khm",   # implosives
    "hau",                                              # ejectives + implosives
    "col",                                              # Columbia-Wenatchi ASCII `'` ejectives
})
VOXANGELES_CONFLICT_PACKS = frozenset({
    "pes",  # Iranian Persian (conflicts with persian_narrow_segments)
    "apc",  # North Levantine Arabic (conflicts with arabic_narrow_segments)
    "yue", "nan", "wuu", "hak",  # Sinitic dialects excluded from generic WORLD bucket
})


def _map_token_bundle(narrow_ipa: str) -> Tuple[List[str], List[int], bool, bool]:
    """Map one narrow IPA symbol into (vocab_tokens, vocab_ids, all_vf32_ok, is_non_pulm)."""
    s = unicodedata.normalize("NFC", (narrow_ipa or "").strip())
    if not s or s.lower() in mv._SIL_TOKENS:
        return ["sil"], [mv.SIL_ID], True, False
    if mv.is_non_pulmonic(s):
        return [], [], False, True
    toks = mv.split_narrow_token(s)
    ids: List[int] = []
    vtoks: List[str] = []
    all_ok = True
    for tok in toks:
        if mv.is_non_pulmonic(tok):
            return [], [], False, True
        pid = mv.normalize_ipa_to_id(tok)
        if pid is None:
            return [], [], False, False
        v_sym = mv.ALIGN_M33_VOCAB[pid]
        vtoks.append(v_sym)
        ids.append(pid)
        if pid not in (mv.BLANK_ID, mv.SIL_ID):
            _, ok32 = ipa_to_phon_features_32_checked(v_sym)
            if not ok32:
                all_ok = False
    return vtoks, ids, all_ok, False


def _stream_tsv_by_utterance(tsv_gz: Path):
    """Yield (utterance_id, list_of_row_dicts) sequentially from a gzipped segment table."""
    cur_uid: Optional[str] = None
    buf: List[Dict[str, Any]] = []
    with gzip.open(tsv_gz, "rt", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f, delimiter="\t")
        for row in reader:
            uid = row["utterance_id"]
            if cur_uid is not None and uid != cur_uid:
                yield cur_uid, buf
                buf = []
            cur_uid = uid
            buf.append(row)
    if cur_uid is not None and buf:
        yield cur_uid, buf


def _clean_cell(val: Any) -> str:
    return re.sub(r"[\r\n\t]+", " ", str(val if val is not None else "")).strip()


def _write_clean_tsv_row(writer: csv.writer, row: Dict[str, Any], seg_idx: int) -> Tuple[bool, bool, bool]:
    """Write one cleaned TSV row (single-line sanitized) and return (mapped_ok, is_non_pulm, vf32_ok)."""
    ipa = unicodedata.normalize("NFC", _clean_cell(row.get("narrow_ipa", "")))
    is_long = int(row.get("is_long", int(mv.extract_length_flag(ipa))))
    # Handle rare doubled geminate consonant typo in DoReCo (e.g. Sumi `tt` -> `t` + `is_long=1`)
    if len(ipa) == 2 and ipa[0] == ipa[1] and ipa[0] in "ptkbdɡmnŋlrszfv":
        ipa = ipa[0]
        is_long = 1
    vtoks, vids, vf32_ok, is_np = _map_token_bundle(ipa)
    mapped_ok = len(vids) > 0
    writer.writerow([
        _clean_cell(row.get("corpus", "")),
        _clean_cell(row.get("subcorpus", "")),
        _clean_cell(row.get("speaker", "")),
        _clean_cell(row.get("utterance_id", "")),
        _clean_cell(row.get("audio", "")),
        _clean_cell(row.get("annotation", "")),
        _clean_cell(row.get("tier", "")),
        seg_idx,
        _clean_cell(row.get("start_s", "")),
        _clean_cell(row.get("end_s", "")),
        _clean_cell(row.get("source_label", "")),
        ipa,
        " ".join(vtoks),
        ",".join(str(x) for x in vids),
        is_long,
        int(vf32_ok and mapped_ok),
        _clean_cell(row.get("evidence_tier", "")),
        _clean_cell(row.get("rule_note", "")),
    ])
    return mapped_ok, is_np, vf32_ok


def _reservoir_add(
    reservoir: List[Dict[str, Any]],
    item: Dict[str, Any],
    seen: int,
    k: int,
    rng: random.Random,
) -> None:
    if len(reservoir) < k:
        reservoir.append(item)
    else:
        j = rng.randrange(seen)
        if j < k:
            reservoir[j] = item


# ---------------------------------------------------------------------------
# Corpus 1: Japanese (JSUT L3 + JVS L3)
# ---------------------------------------------------------------------------
def _load_bad_jvs_audio_set() -> set[str]:
    bad: set[str] = set()
    if BAD_JVS_TSV.is_file():
        for line in BAD_JVS_TSV.read_text(encoding="utf-8-sig", errors="replace").splitlines()[1:]:
            cols = line.split("\t")
            if cols and cols[0].strip():
                raw = cols[0].strip()
                bad.add(raw)
                bad.add(raw.split("::", 1)[-1])
    return bad


def clean_japanese(rng: random.Random) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    out_path = OUT_SEG_DIR / "ja_jsut_jvs_l3_clean.tsv.gz"
    stats = Counter()
    samples: List[Dict[str, Any]] = []
    seen = 0
    bad_jvs = _load_bad_jvs_audio_set()

    with gzip.open(out_path, "wt", encoding="utf-8", newline="") as f:
        w = csv.writer(f, delimiter="\t", lineterminator="\n")
        w.writerow(CLEAN_TSV_HEADER)
        for src_name in ("jsut_narrow_segments_L3.tsv.gz", "jvs_narrow_segments_L3.tsv.gz"):
            for uid, rows in _stream_tsv_by_utterance(MULTI_SEG_DIR / src_name):
                aud = str(rows[0].get("audio", "")).strip()
                if bad_jvs and (aud in bad_jvs or aud.split("::", 1)[-1] in bad_jvs):
                    stats["ja_bad_boundary_excluded"] += 1
                    continue
                before_seq = [r["narrow_ipa"] for r in rows if r["narrow_ipa"] != "sil"]
                cleaned, st = rc.clean_japanese_utterance(rows)
                stats.update(st)
                stats["utterances"] += 1
                after_seq, vid_seq, long_cnt = [], [], 0
                for idx, r in enumerate(cleaned, 1):
                    ok, is_np, vf_ok = _write_clean_tsv_row(w, r, idx)
                    stats["rows"] += 1
                    if r["narrow_ipa"] == "sil":
                        stats["sil_rows"] += 1
                    else:
                        stats["speech_rows"] += 1
                        after_seq.append(r["narrow_ipa"])
                        vtoks, vids, _, _ = _map_token_bundle(r["narrow_ipa"])
                        vid_seq.extend(vtoks)
                        if r.get("is_long"):
                            long_cnt += 1
                        if not ok:
                            stats["unmapped_rows"] += 1
                        if is_np:
                            stats["non_pulm_leak"] += 1
                        if not vf_ok:
                            stats["vf32_fail"] += 1
                seen += 1
                _reservoir_add(
                    samples,
                    {
                        "utt_id": f"{rows[0]['corpus']}/{uid}",
                        "before": " ".join(before_seq[:40]),
                        "after": " ".join(after_seq[:40]),
                        "vocab": " ".join(vid_seq[:40]),
                        "long_marks": long_cnt,
                        "changed": before_seq != after_seq,
                    },
                    seen,
                    SAMPLES_PER_CORPUS,
                    rng,
                )
    return dict(stats), samples


# ---------------------------------------------------------------------------
# Corpus 2: Seoul Korean
# ---------------------------------------------------------------------------
def clean_korean(rng: random.Random) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    out_path = OUT_SEG_DIR / "ko_seoul_clean.tsv.gz"
    stats = Counter()
    samples: List[Dict[str, Any]] = []
    seen = 0

    with gzip.open(out_path, "wt", encoding="utf-8", newline="") as f:
        w = csv.writer(f, delimiter="\t", lineterminator="\n")
        w.writerow(CLEAN_TSV_HEADER)
        for uid, rows in _stream_tsv_by_utterance(MULTI_SEG_DIR / "seoul_korean_narrow_segments.tsv.gz"):
            before_seq = [r["narrow_ipa"] for r in rows]
            cleaned, st = rc.clean_korean_utterance(rows)
            stats.update(st)
            stats["utterances"] += 1
            after_seq, vocab_seq = [], []
            for idx, r in enumerate(cleaned, 1):
                ok, is_np, vf_ok = _write_clean_tsv_row(w, r, idx)
                stats["rows"] += 1
                if r["narrow_ipa"] == "sil":
                    stats["sil_rows"] += 1
                else:
                    stats["speech_rows"] += 1
                    after_seq.append(r["narrow_ipa"])
                    vtoks, _, _, _ = _map_token_bundle(r["narrow_ipa"])
                    vocab_seq.extend(vtoks)
                    if not ok:
                        stats["unmapped_rows"] += 1
                    if is_np:
                        stats["non_pulm_leak"] += 1
                    if not vf_ok:
                        stats["vf32_fail"] += 1
            seen += 1
            _reservoir_add(
                samples,
                {
                    "utt_id": uid,
                    "before": " ".join(before_seq[:40]),
                    "after": " ".join(after_seq[:40]),
                    "vocab": " ".join(vocab_seq[:55]),
                    "sil_inserted": st["ko_sil_gaps_inserted"],
                    "changed": before_seq != after_seq or st["ko_sil_gaps_inserted"] > 0,
                },
                seen,
                SAMPLES_PER_CORPUS,
                rng,
            )
    return dict(stats), samples


# ---------------------------------------------------------------------------
# Corpus 3: Tehran Persian
# ---------------------------------------------------------------------------
def clean_persian(rng: random.Random) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    out_path = OUT_SEG_DIR / "fa_persian_clean.tsv.gz"
    stats = Counter()
    samples: List[Dict[str, Any]] = []
    seen = 0

    with gzip.open(out_path, "wt", encoding="utf-8", newline="") as f:
        w = csv.writer(f, delimiter="\t", lineterminator="\n")
        w.writerow(CLEAN_TSV_HEADER)
        for uid, rows in _stream_tsv_by_utterance(MULTI_SEG_DIR / "persian_narrow_segments.tsv.gz"):
            before_seq = [r["narrow_ipa"] for r in rows if r["narrow_ipa"] != "sil"]
            cleaned, st = rc.clean_persian_utterance(rows)
            stats.update(st)
            stats["utterances"] += 1
            after_seq, vocab_seq = [], []
            for idx, r in enumerate(cleaned, 1):
                ok, is_np, vf_ok = _write_clean_tsv_row(w, r, idx)
                stats["rows"] += 1
                if r["narrow_ipa"] == "sil":
                    stats["sil_rows"] += 1
                else:
                    stats["speech_rows"] += 1
                    after_seq.append(r["narrow_ipa"])
                    vtoks, _, _, _ = _map_token_bundle(r["narrow_ipa"])
                    vocab_seq.extend(vtoks)
                    if not ok:
                        stats["unmapped_rows"] += 1
                    if is_np:
                        stats["non_pulm_leak"] += 1
                    if not vf_ok:
                        stats["vf32_fail"] += 1
            seen += 1
            _reservoir_add(
                samples,
                {
                    "utt_id": uid,
                    "before": " ".join(before_seq[:45]),
                    "after": " ".join(after_seq[:45]),
                    "vocab": " ".join(vocab_seq[:45]),
                    "changed": before_seq != after_seq,
                },
                seen,
                SAMPLES_PER_CORPUS,
                rng,
            )
    return dict(stats), samples


# ---------------------------------------------------------------------------
# Corpus 4: Modern Standard Arabic
# ---------------------------------------------------------------------------
def clean_arabic(rng: random.Random) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    out_path = OUT_SEG_DIR / "ar_arabic_clean.tsv.gz"
    stats = Counter()
    samples: List[Dict[str, Any]] = []
    seen = 0

    with gzip.open(out_path, "wt", encoding="utf-8", newline="") as f:
        w = csv.writer(f, delimiter="\t", lineterminator="\n")
        w.writerow(CLEAN_TSV_HEADER)
        for uid, rows in _stream_tsv_by_utterance(MULTI_SEG_DIR / "arabic_narrow_segments.tsv.gz"):
            before_seq = [r["narrow_ipa"] for r in rows if r["narrow_ipa"] != "sil"]
            cleaned, st, dropped = rc.clean_arabic_utterance(rows)
            stats.update(st)
            if dropped:
                continue
            stats["utterances"] += 1
            after_seq, vocab_seq = [], []
            for idx, r in enumerate(cleaned, 1):
                ok, is_np, vf_ok = _write_clean_tsv_row(w, r, idx)
                stats["rows"] += 1
                if r["narrow_ipa"] == "sil":
                    stats["sil_rows"] += 1
                else:
                    stats["speech_rows"] += 1
                    after_seq.append(r["narrow_ipa"])
                    vtoks, _, _, _ = _map_token_bundle(r["narrow_ipa"])
                    vocab_seq.extend(vtoks)
                    if not ok:
                        stats["unmapped_rows"] += 1
                    if is_np:
                        stats["non_pulm_leak"] += 1
                    if not vf_ok:
                        stats["vf32_fail"] += 1
            seen += 1
            _reservoir_add(
                samples,
                {
                    "utt_id": uid,
                    "before": " ".join(before_seq[:45]),
                    "after": " ".join(after_seq[:45]),
                    "vocab": " ".join(vocab_seq[:45]),
                    "changed": before_seq != after_seq,
                },
                seen,
                SAMPLES_PER_CORPUS,
                rng,
            )
    return dict(stats), samples


# ---------------------------------------------------------------------------
# Corpus 5: UCLA Voice Quality (Rebuilt directly from raw TextGrids, fixing `_` & tier names!)
# ---------------------------------------------------------------------------
def _parse_textgrid_tiers(raw: bytes) -> Dict[str, List[Tuple[float, float, str]]]:
    txt = (
        raw.decode("utf-16", errors="replace")
        if raw.startswith((b"\xff\xfe", b"\xfe\xff")) or b"\x00" in raw[:200]
        else raw.decode("utf-8", errors="replace")
    )
    tiers: Dict[str, List[Tuple[float, float, str]]] = {}
    for blk in re.split(r"item\s*\[\d+\]:", txt)[1:]:
        m = re.search(r'name\s*=\s*"([^"]*)"', blk)
        if not m:
            continue
        tn = m.group(1).strip()
        ivs = [
            (float(it.group(1)), float(it.group(2)), it.group(3).strip())
            for it in re.finditer(
                r'xmin\s*=\s*([0-9.eE+-]+)\s+xmax\s*=\s*([0-9.eE+-]+)\s+text\s*=\s*"([^"]*)"',
                blk,
            )
        ]
        tiers[tn] = ivs
    return tiers


def _ucla_tb_vowel_to_ipa(raw_lbl: str, creak_override: str) -> Tuple[str, str]:
    """Parse Luchun / Yi / Bo UCLA label preserving `_` tense/creaky register BEFORE stripping digits!"""
    s = (raw_lbl or "").strip()
    if not s:
        return "", "empty"
    low = s.lower()
    # Skip non-vowel consonant segments in segment tier (keep only vowel targets with tone/register)
    has_digit = any(ch.isdigit() for ch in low)
    if not has_digit and low not in ("a", "ae", "e", "i", "o", "u", "y", "ii", "e=", "e-"):
        return "", "consonant_skip"
    # Detect tense/creaky `_` marker (e.g. a_31, e_33, e=_21, ii_21, e-_33) BEFORE stripping digits!
    is_tense_creaky = ("_" in low) or (creak_override == "creaky")
    is_breathy = (creak_override == "breathy")
    # Extract vowel core (preserve `e=` / `e-` / `ii` / `o+` / `u~` before stripping digits & `_`)
    core = re.sub(r"[0-9_\s]+", "", low)
    tb_vowel_map = {
        "a": "a", "ae": "æ", "e": "e", "eh": "ɛ", "i": "i", "o": "o", "u": "u", "y": "y",
        "e=": "ɤ", "e-": "ɤ", "ii": "ɹ̩", "o+": "ɔ", "w": "ɯ", "u~": "ũ",
        "ə": "ə", "au": "aʊ", "ai": "aɪ",
    }
    base = tb_vowel_map.get(core, "")
    if not base:
        return "", f"unmapped_tb_{core}"
    if is_breathy:
        return unicodedata.normalize("NFC", base + "\u0324"), "ucla_tb_breathy"
    if is_tense_creaky:
        return unicodedata.normalize("NFC", base + "\u0330"), "ucla_tb_tense_creaky_recovered"
    return unicodedata.normalize("NFC", base), "ucla_tb_modal"


def _load_ucla_heldout_speakers() -> set[Tuple[str, str]]:
    ho: set[Tuple[str, str]] = set()
    if UCLA_BENCH_JSON.is_file():
        ub = json.loads(UCLA_BENCH_JSON.read_text(encoding="utf-8"))
        raw_ho = ub.get("heldout_speakers_exclude_from_train") or {}
        if isinstance(raw_ho, dict):
            for lk, spks in raw_ho.items():
                for sv in spks:
                    ho.add((str(lk).lower(), str(sv).lower()))
    return ho


def clean_ucla_voice(rng: random.Random) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    out_path = OUT_SEG_DIR / "ucla_voice_clean.tsv.gz"
    stats = Counter()
    samples: List[Dict[str, Any]] = []
    seen = 0
    heldout = _load_ucla_heldout_speakers()

    maz_base_map = {"a": "a", "ae": "æ", "e": "e", "eh": "ɛ", "i": "i", "o": "o", "u": "u", "y": "y", "ə": "ə"}

    with gzip.open(out_path, "wt", encoding="utf-8", newline="") as f:
        w = csv.writer(f, delimiter="\t", lineterminator="\n")
        w.writerow(CLEAN_TSV_HEADER)

        def _is_ucla_heldout(sub: str, spk: str, ann_rel: str) -> bool:
            sl = sub.lower()
            sp = spk.lower()
            if (sl, sp) in heldout:
                return True
            # Zapotec filenames encode gender suffix (`speaker1M` -> `speaker1`, `speaker2M` -> `speaker2`)
            sp_stripped = re.sub(r"[mf]$", "", sp)
            if (sl, sp_stripped) in heldout:
                return True
            # Also match directory components inside archive path (e.g. `Zapotec_TextGrids/Speaker1/...`)
            for part in re.split(r"[/\\:]+", ann_rel.lower()):
                if (sl, part) in heldout:
                    return True
            return False

        def _emit_ucla_row(row: Dict[str, Any], idx: int, sub: str, spk: str, mode_tag: str) -> None:
            is_ho = _is_ucla_heldout(sub, spk, str(row.get("annotation", "")))
            if is_ho:
                row["rule_note"] = f"{row['rule_note']}|eval_heldout_speaker"
                stats["eval_heldout_rows"] += 1
                stats[f"eval_heldout_{sub.lower()}"] += 1
            ok, is_np, vf_ok = _write_clean_tsv_row(w, row, idx)
            stats["rows"] += 1
            stats[f"{sub.lower()}_{mode_tag}"] += 1
            stats[f"total_{mode_tag}"] += 1
            if not ok:
                stats["unmapped_rows"] += 1
            if is_np:
                stats["non_pulm_leak"] += 1
            if not vf_ok:
                stats["vf32_fail"] += 1

        # 1. Mazatec
        maz_zip = UCLA_ROOT / "Mazatec" / "Mazatec_TextGrids.zip"
        if maz_zip.is_file():
            with ZipFile(maz_zip) as zf:
                for n in sorted(zf.namelist()):
                    if not n.lower().endswith(".textgrid") or "__MACOSX" in n:
                        continue
                    tiers = _parse_textgrid_tiers(zf.read(n))
                    v_tier = [x for x in tiers.get("vowel", []) if x[2].strip()]
                    p_tier = [x for x in tiers.get("phonation", []) if x[2].strip()]
                    stem = Path(n).stem
                    spk = stem.split("_")[-1] if "_" in stem else "mazatec"
                    audio_rel = f"UCLA_发声态/Mazatec/Mazatec_Audio.zip::{stem}.wav"
                    ann_rel = f"UCLA_发声态/Mazatec/Mazatec_TextGrids.zip::{n}"
                    seq = []
                    for idx, (x0, x1, v_txt) in enumerate(v_tier, 1):
                        mid = 0.5 * (x0 + x1)
                        ph_lbl = ""
                        for px0, px1, ptxt in p_tier:
                            if px0 - 1e-3 <= mid <= px1 + 1e-3:
                                ph_lbl = ptxt.strip().lower()
                                break
                        v_core = re.sub(r"[0-9_=\s]+", "", v_txt.strip().lower())
                        base = maz_base_map.get(v_core, "")
                        if not base:
                            continue
                        if ph_lbl in ("creaky", "cr", "c", "laryngealized"):
                            ipa, mode_tag = base + "\u0330", "creaky"
                        elif ph_lbl in ("breathy", "b", "br"):
                            ipa, mode_tag = base + "\u0324", "breathy"
                        else:
                            ipa, mode_tag = base, "modal"
                        row = {
                            "corpus": "UCLA_发声态", "subcorpus": "Mazatec", "speaker": spk,
                            "utterance_id": f"Mazatec/{stem}", "audio": audio_rel, "annotation": ann_rel,
                            "tier": "vowel+phonation", "start_s": f"{x0:.6f}", "end_s": f"{x1:.6f}",
                            "source_label": f"{v_txt}|{ph_lbl}", "narrow_ipa": ipa, "is_long": 0,
                            "evidence_tier": "L1_source_narrow", "rule_note": f"ucla_mazatec_{mode_tag}|allow_single_phone",
                        }
                        _emit_ucla_row(row, idx, "Mazatec", spk, mode_tag)
                        seq.append(f"{_clean_cell(v_txt)}|{_clean_cell(ph_lbl)}->{ipa}")
                    if seq:
                        stats["utterances"] += 1
                        seen += 1
                        _reservoir_add(samples, {"utt_id": f"Mazatec/{stem}", "before": "(raw TG)", "after": " ".join(seq), "vocab": " ".join(seq), "changed": True}, seen, SAMPLES_PER_CORPUS, rng)

        # 2. Zapotec (C=creaky, B=breathy, M=modal encoded in vowel/phonation label)
        zap_zip = UCLA_ROOT / "Zapotec" / "Zapotec_TextGrids.zip"
        if zap_zip.is_file():
            with ZipFile(zap_zip) as zf:
                for n in sorted(zf.namelist()):
                    if not n.lower().endswith(".textgrid") or "__MACOSX" in n:
                        continue
                    tiers = _parse_textgrid_tiers(zf.read(n))
                    v_tier = []
                    for tn in ("phonation", "vowel", "vowels", "Vowels"):
                        cand = [x for x in tiers.get(tn, []) if x[2].strip()]
                        if cand:
                            v_tier = cand
                            break
                    stem = Path(n).stem
                    spk = stem.split("_")[0] if "_" in stem else "zapotec"
                    audio_rel = f"UCLA_发声态/Zapotec/Zapotec_Audio.zip::{stem}.wav"
                    ann_rel = f"UCLA_发声态/Zapotec/Zapotec_TextGrids.zip::{n}"
                    seq = []
                    for idx, (x0, x1, v_txt) in enumerate(v_tier, 1):
                        m_z = re.match(r"^([aeiouæɛə]+)([CBMcbm])", v_txt.strip())
                        if not m_z:
                            continue
                        base = maz_base_map.get(m_z.group(1).lower(), "")
                        code = m_z.group(2).upper()
                        if not base:
                            continue
                        if code == "C":
                            ipa, mode_tag = base + "\u0330", "creaky"
                        elif code == "B":
                            ipa, mode_tag = base + "\u0324", "breathy"
                        else:
                            ipa, mode_tag = base, "modal"
                        row = {
                            "corpus": "UCLA_发声态", "subcorpus": "Zapotec", "speaker": spk,
                            "utterance_id": f"Zapotec/{stem}", "audio": audio_rel, "annotation": ann_rel,
                            "tier": "phonation_vowel", "start_s": f"{x0:.6f}", "end_s": f"{x1:.6f}",
                            "source_label": v_txt, "narrow_ipa": ipa, "is_long": 0,
                            "evidence_tier": "L1_source_narrow", "rule_note": f"ucla_zapotec_{mode_tag}|allow_single_phone",
                        }
                        _emit_ucla_row(row, idx, "Zapotec", spk, mode_tag)
                        seq.append(f"{_clean_cell(v_txt)}->{ipa}")
                    if seq:
                        stats["utterances"] += 1
                        seen += 1
                        _reservoir_add(samples, {"utt_id": f"Zapotec/{stem}", "before": "(raw TG)", "after": " ".join(seq), "vocab": " ".join(seq), "changed": True}, seen, SAMPLES_PER_CORPUS, rng)

        # 3. Luchun / Yi / Bo (fix `_` tense/creaky recovery + `segments`/`creak` tier names + `ii`/`e=`/`o+`/`w`/`u~`)
        for sub in ("Luchun", "Yi", "Bo"):
            tg_zip = UCLA_ROOT / sub / f"{sub}_TextGrids.zip"
            if not tg_zip.is_file():
                continue
            with ZipFile(tg_zip) as zf:
                for n in sorted(zf.namelist()):
                    if not n.lower().endswith(".textgrid") or "__MACOSX" in n:
                        continue
                    tiers = _parse_textgrid_tiers(zf.read(n))
                    seg_tier = [x for x in (tiers.get("segment") or tiers.get("segments") or []) if x[2].strip()]
                    cr_tier = [x for x in (tiers.get("creaky") or tiers.get("creak") or []) if x[2].strip()]
                    stem = Path(n).stem
                    spk = stem.split("_")[0]
                    audio_rel = f"UCLA_发声态/{sub}/{sub}_Audio.zip::{stem}.wav"
                    ann_rel = f"UCLA_发声态/{sub}/{sub}_TextGrids.zip::{n}"
                    seq = []
                    out_idx = 0
                    for x0, x1, txt in seg_tier:
                        cr_ov = "modal"
                        for cx0, cx1, ctxt in cr_tier:
                            if min(x1, cx1) - max(x0, cx0) > 0.005:
                                cl = ctxt.strip().lower()
                                if cl.startswith("cr"):
                                    cr_ov = "creaky"
                                    break
                                if cl.startswith("br"):
                                    cr_ov = "breathy"
                                    break
                        ipa, rnote = _ucla_tb_vowel_to_ipa(txt, cr_ov)
                        if not ipa:
                            continue
                        out_idx += 1
                        mode_tag = "creaky" if "creaky" in rnote else ("breathy" if "breathy" in rnote else "modal")
                        row = {
                            "corpus": "UCLA_发声态", "subcorpus": sub, "speaker": spk,
                            "utterance_id": f"{sub}/{stem}", "audio": audio_rel, "annotation": ann_rel,
                            "tier": "segment+creaky", "start_s": f"{x0:.6f}", "end_s": f"{x1:.6f}",
                            "source_label": f"{txt}|{cr_ov}", "narrow_ipa": ipa, "is_long": 0,
                            "evidence_tier": "L1_source_narrow", "rule_note": f"{rnote}|allow_single_phone",
                        }
                        _emit_ucla_row(row, out_idx, sub, spk, mode_tag)
                        seq.append(f"{_clean_cell(txt)}->{ipa}")
                    if seq:
                        stats["utterances"] += 1
                        seen += 1
                        _reservoir_add(samples, {"utt_id": f"{sub}/{stem}", "before": "(raw TG; old stripped _)", "after": " ".join(seq), "vocab": " ".join(seq), "changed": True}, seen, SAMPLES_PER_CORPUS, rng)

    return dict(stats), samples


# ---------------------------------------------------------------------------
# Corpus 6: DoReCo (Strict Narrow Pulmonic Admission + Non-Pulmonic Archive)
# ---------------------------------------------------------------------------
def _has_non_length_diacritic(sym: str) -> bool:
    s = unicodedata.normalize("NFD", (sym or "").strip())
    for ch in s:
        if ch in ("ː", "ˑ", "ˈ", "ˌ", "͡", "͜"):
            continue
        if unicodedata.category(ch) == "Mn" or ch in "ʰʱʷꟹᵝʲˠˤ˞":
            return True
    return False


def clean_doreco(rng: random.Random) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    src_path = MULTI_SEG_DIR / "doreco_narrow_segments.tsv.gz"
    # Pass 1: per-language narrow-quality & non-pulmonic audit
    lang_tot = Counter()
    lang_diac = Counter()
    lang_np = Counter()
    lang_unmapped = Counter()

    with gzip.open(src_path, "rt", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f, delimiter="\t"):
            lg = row["subcorpus"]
            ipa = unicodedata.normalize("NFC", row["narrow_ipa"].strip())
            if not ipa or ipa.lower() in mv._SIL_TOKENS:
                continue
            lang_tot[lg] += 1
            if _has_non_length_diacritic(ipa):
                lang_diac[lg] += 1
            _, vids, _, is_np = _map_token_bundle(ipa)
            if is_np:
                lang_np[lg] += 1
            elif not vids:
                lang_unmapped[lg] += 1

    admitted_langs = set()
    excluded_broad_langs: Dict[str, Dict[str, Any]] = {}
    archived_np_langs = set(DORECO_NON_PULMONIC_LANGS)
    for lg, tot in sorted(lang_tot.items()):
        if lang_np[lg] > 0:
            archived_np_langs.add(lg)
        if lg in archived_np_langs or lg in DORECO_CONFLICT_BROAD_LANGS:
            continue
        diac_ratio = lang_diac[lg] / max(1, tot)
        unmap_ratio = lang_unmapped[lg] / max(1, tot)
        # Strict narrow gate: require genuine narrow diacritic annotation (>= 2.0%) & clean pulmonic coverage
        if diac_ratio >= 0.02 and unmap_ratio <= 0.05:
            admitted_langs.add(lg)
        else:
            excluded_broad_langs[lg] = {
                "speech_segs": tot,
                "diacritic_ratio": round(diac_ratio, 4),
                "unmapped_ratio": round(unmap_ratio, 4),
            }

    # Pass 2: stream write strict clean vs non-pulmonic archive
    out_clean = OUT_SEG_DIR / "doreco_strict_pulmonic_clean.tsv.gz"
    out_np = OUT_NP_DIR / "doreco_non_pulmonic_archive.tsv.gz"
    stats: Dict[str, Any] = Counter()
    samples: List[Dict[str, Any]] = []
    seen = 0

    with gzip.open(out_clean, "wt", encoding="utf-8", newline="") as fc, \
         gzip.open(out_np, "wt", encoding="utf-8", newline="") as fn:
        wc = csv.writer(fc, delimiter="\t", lineterminator="\n")
        wn = csv.writer(fn, delimiter="\t", lineterminator="\n")
        wc.writerow(CLEAN_TSV_HEADER)
        wn.writerow(CLEAN_TSV_HEADER)

        for uid, rows in _stream_tsv_by_utterance(src_path):
            lg = rows[0]["subcorpus"]
            if lg in archived_np_langs:
                stats["archived_np_utts"] += 1
                for idx, r in enumerate(rows, 1):
                    _write_clean_tsv_row(wn, r, idx)
                    stats["archived_np_rows"] += 1
                continue
            if lg not in admitted_langs:
                stats["excluded_broad_utts"] += 1
                continue

            # Drop individual utterance if any token is non-pulmonic or unmapped rate > 5%
            bad_np = False
            unmapped_in_utt = 0
            speech_in_utt = 0
            for r in rows:
                ipa = unicodedata.normalize("NFC", _clean_cell(r["narrow_ipa"]))
                if not ipa or ipa.lower() in mv._SIL_TOKENS:
                    continue
                if len(ipa) == 2 and ipa[0] == ipa[1] and ipa[0] in "ptkbdɡmnŋlrszfv":
                    ipa = ipa[0]
                speech_in_utt += 1
                _, vids, _, is_np = _map_token_bundle(ipa)
                if is_np:
                    bad_np = True
                    break
                if not vids:
                    unmapped_in_utt += 1
            if bad_np:
                stats["archived_np_utts"] += 1
                for idx, r in enumerate(rows, 1):
                    _write_clean_tsv_row(wn, r, idx)
                    stats["archived_np_rows"] += 1
                continue
            if speech_in_utt == 0 or unmapped_in_utt > 0:
                stats["dropped_unmapped_utts"] += 1
                continue

            stats["utterances"] += 1
            before_seq, vocab_seq = [], []
            for idx, r in enumerate(rows, 1):
                ok, is_np, vf_ok = _write_clean_tsv_row(wc, r, idx)
                stats["rows"] += 1
                ipa = unicodedata.normalize("NFC", r["narrow_ipa"].strip())
                if not ipa or ipa.lower() in mv._SIL_TOKENS:
                    stats["sil_rows"] += 1
                else:
                    stats["speech_rows"] += 1
                    before_seq.append(ipa)
                    vtoks, _, _, _ = _map_token_bundle(ipa)
                    vocab_seq.extend(vtoks if vtoks else [f"DROP({ipa})"])
                    if ipa == "x":
                        stats["doreco_x_recovered"] += 1
                    if not ok:
                        stats["unmapped_rows"] += 1
                    if not vf_ok:
                        stats["vf32_fail"] += 1
            seen += 1
            _reservoir_add(
                samples,
                {
                    "utt_id": f"{lg}/{uid.split('/')[-1]}",
                    "before": " ".join(before_seq[:40]),
                    "after": " ".join(before_seq[:40]),
                    "vocab": " ".join(vocab_seq[:40]),
                    "changed": False,
                },
                seen,
                SAMPLES_PER_CORPUS,
                rng,
            )

    out_stats = dict(stats)
    out_stats["admitted_languages"] = sorted(admitted_langs)
    out_stats["admitted_language_count"] = len(admitted_langs)
    out_stats["archived_non_pulmonic_languages"] = sorted(archived_np_langs)
    out_stats["excluded_conflict_languages"] = sorted(DORECO_CONFLICT_BROAD_LANGS)
    out_stats["excluded_broad_languages"] = excluded_broad_langs
    return out_stats, samples


# ---------------------------------------------------------------------------
# Corpus 7: VoxAngeles (Tier A Pure Pulmonic Only + Non-Pulmonic Archive)
# ---------------------------------------------------------------------------
def clean_voxangeles(rng: random.Random) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    grade_path = MULTI_TAB_DIR / "voxangeles_95packs_narrow_grading.tsv"
    tier_a_packs = set()
    tier_bc_packs = set()
    with grade_path.open(encoding="utf-8-sig") as f:
        for row in csv.DictReader(f, delimiter="\t"):
            lc = row["lang_code"].strip()
            if row["tier_letter"].strip().upper() == "A":
                tier_a_packs.add(lc)
            else:
                tier_bc_packs.add(lc)

    admitted_packs = tier_a_packs - VOXANGELES_NON_PULMONIC_PACKS - VOXANGELES_CONFLICT_PACKS
    src_path = MULTI_SEG_DIR / "voxangeles_narrow_segments.tsv.gz"
    out_clean = OUT_SEG_DIR / "voxangeles_tierA_pulmonic_clean.tsv.gz"
    out_np = OUT_NP_DIR / "voxangeles_non_pulmonic_archive.tsv.gz"

    stats: Dict[str, Any] = Counter()
    samples: List[Dict[str, Any]] = []
    seen = 0

    with gzip.open(out_clean, "wt", encoding="utf-8", newline="") as fc, \
         gzip.open(out_np, "wt", encoding="utf-8", newline="") as fn:
        wc = csv.writer(fc, delimiter="\t", lineterminator="\n")
        wn = csv.writer(fn, delimiter="\t", lineterminator="\n")
        wc.writerow(CLEAN_TSV_HEADER)
        wn.writerow(CLEAN_TSV_HEADER)

        for uid, rows in _stream_tsv_by_utterance(src_path):
            pk = rows[0]["subcorpus"]
            has_np = pk in VOXANGELES_NON_PULMONIC_PACKS or any(
                mv.is_non_pulmonic(r["narrow_ipa"]) for r in rows
            )
            if has_np:
                stats["archived_np_utts"] += 1
                for idx, r in enumerate(rows, 1):
                    _write_clean_tsv_row(wn, r, idx)
                    stats["archived_np_rows"] += 1
                continue
            if pk not in admitted_packs:
                stats["excluded_non_tierA_or_conflict_utts"] += 1
                continue

            # Clean utterance: require zero unmapped tokens on short utterances and <= 5% overall
            unmap_cnt = 0
            speech_cnt = 0
            for r in rows:
                ipa = unicodedata.normalize("NFC", _clean_cell(r["narrow_ipa"]))
                if not ipa or ipa.lower() in mv._SIL_TOKENS:
                    continue
                if len(ipa) == 2 and ipa[0] == ipa[1] and ipa[0] in "ptkbdɡmnŋlrszfv":
                    ipa = ipa[0]
                speech_cnt += 1
                _, vids, _, _ = _map_token_bundle(ipa)
                if not vids:
                    unmap_cnt += 1
            if speech_cnt == 0 or unmap_cnt > 0:
                stats["dropped_unmapped_utts"] += 1
                continue

            stats["utterances"] += 1
            before_seq, vocab_seq = [], []
            for idx, r in enumerate(rows, 1):
                ok, is_np, vf_ok = _write_clean_tsv_row(wc, r, idx)
                stats["rows"] += 1
                ipa = unicodedata.normalize("NFC", r["narrow_ipa"].strip())
                if not ipa or ipa.lower() in mv._SIL_TOKENS:
                    stats["sil_rows"] += 1
                else:
                    stats["speech_rows"] += 1
                    before_seq.append(ipa)
                    vtoks, _, _, _ = _map_token_bundle(ipa)
                    vocab_seq.extend(vtoks if vtoks else [f"DROP({ipa})"])
                    if ipa == "x":
                        stats["va_x_recovered"] += 1
                    if not ok:
                        stats["unmapped_rows"] += 1
                    if not vf_ok:
                        stats["vf32_fail"] += 1
            seen += 1
            _reservoir_add(
                samples,
                {
                    "utt_id": f"{pk}/{uid}",
                    "before": " ".join(before_seq[:40]),
                    "after": " ".join(before_seq[:40]),
                    "vocab": " ".join(vocab_seq[:40]),
                    "changed": False,
                },
                seen,
                SAMPLES_PER_CORPUS,
                rng,
            )

    out_stats = dict(stats)
    out_stats["admitted_packs"] = sorted(admitted_packs)
    out_stats["admitted_pack_count"] = len(admitted_packs)
    out_stats["archived_non_pulmonic_packs"] = sorted(VOXANGELES_NON_PULMONIC_PACKS)
    out_stats["excluded_conflict_packs"] = sorted(VOXANGELES_CONFLICT_PACKS)
    out_stats["excluded_tier_bc_pack_count"] = len(tier_bc_packs)
    return out_stats, samples


# ---------------------------------------------------------------------------
# Corpus 8 & 9: Strict Narrow Mandarin (ZH) & English (EN) — ZERO SINGING!
# ---------------------------------------------------------------------------
def _fmt_seg_preview(s: Dict[str, Any]) -> str:
    ipa = str(s.get("ipa", ""))
    if s.get("is_closure"):
        return f"{ipa}[cl]"
    if s.get("is_release"):
        return f"{ipa}[rel]"
    return ipa


def clean_zh_and_en(
    rng: random.Random,
) -> Tuple[Dict[str, Any], Dict[str, Any], Dict[str, Any], Dict[str, Any], List[Dict[str, Any]], List[Dict[str, Any]]]:
    zh_out = OUT_SEG_DIR / "zh_narrow_clean.jsonl.gz"
    en_out = OUT_SEG_DIR / "en_narrow_clean.jsonl.gz"
    ref_out = OUT_SEG_DIR / "ipa_single_phone_ref_clean.jsonl.gz"
    ref_np_out = OUT_NP_DIR / "user_ref_ipa_non_pulmonic_archive.jsonl.gz"
    zh_stats = Counter()
    en_stats = Counter()
    ref_stats = Counter()
    sing_excluded = Counter()
    zh_samples: List[Dict[str, Any]] = []
    timit_samples: List[Dict[str, Any]] = []
    expresso_samples: List[Dict[str, Any]] = []
    libri_samples: List[Dict[str, Any]] = []
    zh_seen = 0
    timit_seen = 0
    expresso_seen = 0
    libri_seen = 0

    # --- A. Pure Spoken Mandarin from kf_dataset_narrow_v2 (aishell3_mfa_narrow, ong_iong, webedit) ---
    with gzip.open(zh_out, "wt", encoding="utf-8") as fz:
        for sub in ("aishell3_mfa_narrow", "ong_iong", "webedit"):
            mf = KF_V2_ROOT / sub / "manifest.jsonl"
            if not mf.is_file():
                continue
            with mf.open(encoding="utf-8") as f_in:
                for line in f_in:
                    if not line.strip():
                        continue
                    rec = json.loads(line)
                    raw_segs = rec.get("segments") or []
                    before_seq = [_fmt_seg_preview(s) for s in raw_segs if not s.get("is_sil") and s.get("ipa") != "sil"]
                    cleaned_segs, st = rc.clean_mandarin_narrow_segments(raw_segs)
                    zh_stats.update(st)

                    out_segs = []
                    after_seq, vocab_seq = [], []
                    for s in cleaned_segs:
                        ipa = s["ipa"]
                        if s.get("is_sil") or ipa in ("", "sil"):
                            out_segs.append({**s, "vocab_id": mv.SIL_ID, "is_long": 0})
                            continue
                        pid = mv.normalize_ipa_to_id(ipa)
                        if pid is None:
                            zh_stats["unmapped_segs"] += 1
                            continue
                        v_sym = mv.ALIGN_M33_VOCAB[pid]
                        out_segs.append({**s, "ipa": ipa, "vocab_sym": v_sym, "vocab_id": pid, "is_long": int(mv.extract_length_flag(ipa))})
                        after_seq.append(_fmt_seg_preview(s))
                        vocab_seq.append(v_sym)
                        zh_stats["speech_segs"] += 1
                    if not after_seq:
                        continue
                    zh_stats["utterances"] += 1
                    zh_stats[f"src_{sub}"] += 1
                    fz.write(json.dumps({
                        "utt_id": rec.get("utt_id", ""),
                        "source": sub,
                        "split": rec.get("split", "train"),
                        "wav_path": rec.get("wav_path", ""),
                        "npz_path": rec.get("npz_path", ""),
                        "n_frames": rec.get("n_frames", 0),
                        "segments": out_segs,
                    }, ensure_ascii=False) + "\n")
                    zh_seen += 1
                    _reservoir_add(
                        zh_samples,
                        {
                            "utt_id": f"{sub}/{rec.get('utt_id', '')}",
                            "before": " ".join(before_seq[:40]),
                            "after": " ".join(after_seq[:40]),
                            "vocab": " ".join(vocab_seq[:40]),
                            "changed": before_seq != after_seq,
                        },
                        zh_seen,
                        SAMPLES_PER_CORPUS,
                        rng,
                    )

    # --- A2. Single-phone IPA Reference (`user_ref_ipa`): split pulmonic (32D-verified) vs non-pulmonic archive ---
    ref_mf = KF_V2_ROOT / "user_ref_ipa" / "manifest.jsonl"
    if ref_mf.is_file():
        with gzip.open(ref_out, "wt", encoding="utf-8") as fr, gzip.open(ref_np_out, "wt", encoding="utf-8") as fnp:
            for line in ref_mf.open(encoding="utf-8"):
                if not line.strip():
                    continue
                rec = json.loads(line)
                raw_segs = rec.get("segments") or []
                has_np = any(
                    not s.get("is_sil") and mv.is_non_pulmonic(str(s.get("ipa", "")))
                    for s in raw_segs
                )
                if has_np:
                    fnp.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    ref_stats["archived_non_pulmonic_clips"] += 1
                    continue
                out_segs = []
                for s in raw_segs:
                    ipa = unicodedata.normalize("NFC", str(s.get("ipa", "")).strip())
                    if s.get("is_sil") or ipa in ("", "sil"):
                        out_segs.append({**s, "vocab_id": mv.SIL_ID, "vf32_known": 1})
                        continue
                    _, ok32 = ipa_to_phon_features_32_checked(ipa)
                    pid = mv.normalize_ipa_to_id(ipa)
                    out_segs.append({
                        **s,
                        "ipa": ipa,
                        "vocab_id": int(pid) if pid is not None else -1,
                        "vocab_sym": mv.ALIGN_M33_VOCAB[pid] if pid is not None else "",
                        "vf32_known": int(ok32),
                    })
                    ref_stats["pulmonic_segs"] += 1
                    if ok32:
                        ref_stats["vf32_ok_segs"] += 1
                    if pid is not None:
                        ref_stats["in_vocab_240_segs"] += 1
                ref_stats["pulmonic_clips"] += 1
                fr.write(json.dumps({**rec, "segments": out_segs}, ensure_ascii=False) + "\n")

    # --- B. English: TIMIT (kf_dataset_narrow_v2) + Expresso & LibriSpeech (align_v2_dataset.pt, NO GTSinger!) ---
    with gzip.open(en_out, "wt", encoding="utf-8") as fe:
        # B1. TIMIT strict narrow
        timit_mf = KF_V2_ROOT / "timit" / "manifest.jsonl"
        if timit_mf.is_file():
            with timit_mf.open(encoding="utf-8") as f_in:
                for line in f_in:
                    if not line.strip():
                        continue
                    rec = json.loads(line)
                    raw_segs = rec.get("segments") or []
                    before_seq = [_fmt_seg_preview(s) for s in raw_segs if not s.get("is_sil") and s.get("ipa") != "sil"]
                    cleaned_segs, st = rc.upgrade_timit_narrow_to_m33(raw_segs)
                    en_stats.update(st)
                    out_segs, after_seq, vocab_seq = [], [], []
                    for s in cleaned_segs:
                        ipa = s["ipa"]
                        if s.get("is_sil") or ipa in ("", "sil"):
                            out_segs.append({**s, "vocab_id": mv.SIL_ID, "is_long": 0})
                            continue
                        pid = mv.normalize_ipa_to_id(ipa)
                        if pid is None:
                            en_stats["unmapped_segs"] += 1
                            continue
                        v_sym = mv.ALIGN_M33_VOCAB[pid]
                        out_segs.append({**s, "ipa": ipa, "vocab_sym": v_sym, "vocab_id": pid, "is_long": int(mv.extract_length_flag(ipa))})
                        after_seq.append(_fmt_seg_preview(s))
                        vocab_seq.append(v_sym)
                        en_stats["speech_segs"] += 1
                    en_stats["utterances"] += 1
                    en_stats["src_timit"] += 1
                    fe.write(json.dumps({
                        "utt_id": rec.get("utt_id", ""),
                        "source": "timit",
                        "split": rec.get("split", "train"),
                        "wav_path": rec.get("wav_path", ""),
                        "npz_path": rec.get("npz_path", ""),
                        "n_frames": rec.get("n_frames", 0),
                        "segments": out_segs,
                    }, ensure_ascii=False) + "\n")
                    timit_seen += 1
                    _reservoir_add(
                        timit_samples,
                        {
                            "utt_id": f"timit/{rec.get('utt_id', '')}",
                            "before": " ".join(before_seq[:40]),
                            "after": " ".join(after_seq[:40]),
                            "vocab": " ".join(vocab_seq[:40]),
                            "changed": before_seq != after_seq,
                        },
                        timit_seen,
                        5,
                        rng,
                    )

        # B2. Expresso & LibriSpeech from align_v2_dataset.pt (explicitly excluding gtsinger_zh & gtsinger_en!)
        if ALIGN_V2_PT.is_file():
            d_v2 = torch.load(str(ALIGN_V2_PT), map_location="cpu", weights_only=False)
            for split_name in ("train", "val"):
                for u in d_v2.get(split_name, []):
                    src = str(u.get("source", "")).lower()
                    fpids = u.get("phone_ids")
                    if fpids is None:
                        continue
                    if hasattr(fpids, "tolist"):
                        fpids = fpids.tolist()
                    if src in ("gtsinger_zh", "gtsinger_en"):
                        sing_excluded[f"{src}_{split_name}_utts"] += 1
                        sing_excluded[f"{src}_frames"] += int(len(fpids))
                        continue
                    if src not in ("expresso", "librispeech"):
                        continue
                    # Reconstruct segment spans from 50 Hz phone_ids
                    raw_segs: List[Dict[str, Any]] = []
                    if fpids:
                        s0 = 0
                        cur = int(fpids[0])
                        for fi in range(1, len(fpids) + 1):
                            if fi == len(fpids) or int(fpids[fi]) != cur:
                                sym = mv.ALIGN_V2_CORE[cur] if 0 <= cur < len(mv.ALIGN_V2_CORE) else "sil"
                                raw_segs.append({
                                    "start_sec": round(s0 * 0.02, 4),
                                    "end_sec": round(fi * 0.02, 4),
                                    "ipa": sym,
                                    "is_sil": sym in ("<blank>", "sil"),
                                })
                                if fi < len(fpids):
                                    s0 = fi
                                    cur = int(fpids[fi])
                    before_seq = [s["ipa"] for s in raw_segs if not s["is_sil"]]
                    cleaned_segs, st = rc.refine_en_broad_segments_strict(raw_segs)
                    en_stats.update(st)
                    out_segs, after_seq, vocab_seq = [], [], []
                    for s in cleaned_segs:
                        ipa = s["ipa"]
                        if s.get("is_sil") or ipa in ("", "sil", "<blank>"):
                            out_segs.append({**s, "vocab_id": mv.SIL_ID, "is_long": 0})
                            continue
                        pid = mv.normalize_ipa_to_id(ipa)
                        if pid is None:
                            en_stats["unmapped_segs"] += 1
                            continue
                        v_sym = mv.ALIGN_M33_VOCAB[pid]
                        out_segs.append({**s, "ipa": ipa, "vocab_sym": v_sym, "vocab_id": pid, "is_long": 0})
                        after_seq.append(ipa)
                        vocab_seq.append(v_sym)
                        en_stats["speech_segs"] += 1
                    en_stats["utterances"] += 1
                    en_stats[f"src_{src}"] += 1
                    fe.write(json.dumps({
                        "utt_id": str(u.get("utt_id", "")),
                        "source": src,
                        "split": split_name,
                        "spk_id": str(u.get("spk_id", "")),
                        "wav_path": str(u.get("wav_path", "")),
                        "n_frames": len(fpids),
                        "segments": out_segs,
                    }, ensure_ascii=False) + "\n")
                    item = {
                        "utt_id": f"{src}/{u.get('utt_id', '')}",
                        "before": " ".join(before_seq[:40]),
                        "after": " ".join(after_seq[:40]),
                        "vocab": " ".join(vocab_seq[:40]),
                        "changed": before_seq != after_seq,
                    }
                    if src == "expresso":
                        expresso_seen += 1
                        _reservoir_add(expresso_samples, item, expresso_seen, 5, rng)
                    else:
                        libri_seen += 1
                        _reservoir_add(libri_samples, item, libri_seen, 5, rng)

    sing_report = {
        "policy": "STRICTLY EXCLUDED from IPA2Tract, Vox2Align, Text2Prosody, and canonical_m33_poses_narrow.json",
        "counts": dict(sing_excluded),
        "gtsinger_zh_utts_excluded": sing_excluded.get("gtsinger_zh_train_utts", 0) + sing_excluded.get("gtsinger_zh_val_utts", 0),
        "gtsinger_en_utts_excluded": sing_excluded.get("gtsinger_en_train_utts", 0) + sing_excluded.get("gtsinger_en_val_utts", 0),
        "gtsinger_zh_hours_excluded": round(sing_excluded.get("gtsinger_zh_frames", 0) * 0.02 / 3600.0, 3),
        "gtsinger_en_hours_excluded": round(sing_excluded.get("gtsinger_en_frames", 0) * 0.02 / 3600.0, 3),
    }
    en_samples = timit_samples + expresso_samples + libri_samples
    return dict(zh_stats), dict(en_stats), dict(ref_stats), sing_report, zh_samples, en_samples


def main() -> None:
    t0 = time.perf_counter()
    OUT_SEG_DIR.mkdir(parents=True, exist_ok=True)
    OUT_NP_DIR.mkdir(parents=True, exist_ok=True)
    OUT_QC_DIR.mkdir(parents=True, exist_ok=True)

    rng = random.Random(SAMPLE_SEED)
    summary: Dict[str, Any] = {
        "schema": "strict_narrow_clean_v1",
        "vocab_size": mv.VOCAB_SIZE,
        "sample_seed": SAMPLE_SEED,
        "output_root": str(OUT_ROOT),
        "corpora": {},
    }
    all_samples: Dict[str, List[Dict[str, Any]]] = {}

    print("[1/7] Cleaning Japanese JSUT/JVS L3 (post-s/ts/z /u/ fronting + NFC + geminate flags)...", flush=True)
    summary["corpora"]["ja"], all_samples["Japanese (JSUT/JVS L3)"] = clean_japanese(rng)

    print("[2/7] Cleaning Seoul Korean (hʷ preservation + nn+wi fix + explicit sil gaps)...", flush=True)
    summary["corpora"]["ko"], all_samples["Korean (Seoul)"] = clean_korean(rng)

    print("[3/7] Cleaning Tehran Persian (stop/cluster/geminate aspiration + prepausal k/g fixes)...", flush=True)
    summary["corpora"]["fa"], all_samples["Persian (Tehran)"] = clean_persian(rng)

    print("[4/7] Cleaning Modern Standard Arabic (onset tʰ/kʰ + is_long + junk removal)...", flush=True)
    summary["corpora"]["ar"], all_samples["Arabic (MSA)"] = clean_arabic(rng)

    print("[5/7] Rebuilding UCLA Voice Quality (Luchun/Yi/Bo `_` creaky recovery + tier names)...", flush=True)
    summary["corpora"]["ucla"], all_samples["UCLA Voice Quality"] = clean_ucla_voice(rng)

    print("[6/7] Cleaning DoReCo & VoxAngeles (Tier-A strict pulmonic + non-pulmonic archive)...", flush=True)
    summary["corpora"]["doreco"], all_samples["DoReCo (Strict Pulmonic)"] = clean_doreco(rng)
    summary["corpora"]["voxangeles"], all_samples["VoxAngeles (Tier-A Pulmonic)"] = clean_voxangeles(rng)

    print("[7/7] Cleaning Mandarin, Single-Phone IPA Ref & English (strict narrow, ꟹ U+A7F9, ZERO singing)...", flush=True)
    zh_st, en_st, ref_st, sing_rep, zh_smp, en_smp = clean_zh_and_en(rng)
    summary["corpora"]["zh"] = zh_st
    summary["corpora"]["ipa_single_phone_ref"] = ref_st
    summary["corpora"]["en"] = en_st
    summary["excluded_singing"] = sing_rep
    all_samples["Mandarin (ZH Spoken Only)"] = zh_smp
    all_samples["English (EN Spoken Only: 5 TIMIT + 5 Expresso + 5 LibriSpeech, ꟹ U+A7F9)"] = en_smp

    summary["elapsed_sec"] = round(time.perf_counter() - t0, 2)
    (OUT_QC_DIR / "cleaning_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    (OUT_QC_DIR / "excluded_singing_report.json").write_text(
        json.dumps(sing_rep, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    # Emit human-auditable fixed-seed stratified random sample markdown report
    md_lines = [
        f"# 阶段 2 全语种严式 IPA 批量清洗分层随机抽样质检报告（seed={SAMPLE_SEED}）",
        "",
        f"- 输出目录：`{OUT_ROOT}`（所有原始语料零修改）",
        f"- 词表规模：`{mv.VOCAB_SIZE}`（纯肺部严式，英语圆唇采用 `ꟹ` U+A7F9，日语 `/u/` 前化严限 `s/ts/z` 后）",
        f"- 歌唱语料排除：`gtsinger_zh` ({sing_rep['gtsinger_zh_hours_excluded']} h) + `gtsinger_en` ({sing_rep['gtsinger_en_hours_excluded']} h) 全部移出严式 IPA 语料",
        f"- 非肺部音独立归档：`{OUT_NP_DIR}`（DoReCo {summary['corpora']['doreco']['archived_np_utts']} 句 + VoxAngeles {summary['corpora']['voxangeles']['archived_np_utts']} 句）",
        "",
    ]
    for title, items in all_samples.items():
        md_lines.append(f"## {title}（随机抽样 {len(items)} 条）")
        md_lines.append("")
        for idx, it in enumerate(items, 1):
            md_lines.append(f"### {idx}. `{it['utt_id']}`")
            md_lines.append(f"- **清洗前**：`{it['before']}`")
            md_lines.append(f"- **清洗后**：`{it['after']}`")
            md_lines.append(f"- **入词表**：`{it['vocab']}`")
            md_lines.append("")
    (OUT_QC_DIR / f"stratified_random_samples_seed{SAMPLE_SEED}.md").write_text(
        "\n".join(md_lines),
        encoding="utf-8",
    )
    print(f"DONE in {summary['elapsed_sec']}s -> {OUT_ROOT}", flush=True)


if __name__ == "__main__":
    main()
