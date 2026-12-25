"""Pure, auditable strict narrow-IPA cleaning rules across ZH, EN, JA, KO, AR, FA, UCLA, DoReCo, and VoxAngeles.

Design invariants:
  1. Singing corpora (`gtsinger_zh`, `gtsinger_en`) are EXCLUDED from strict IPA training/alignment/prosody.
  2. Non-pulmonic sounds (clicks, ejectives including ASCII `'`, implosives) are NEVER mixed into the pulmonic
     training corpus; they are routed intact to a separate `non_pulmonic_archive/`.
  3. English open-rounded rhotics & postalveolars use `ꟹ` (U+A7F9): `ɹ̠ꟹ`, `ɹ̠̊ꟹ`, `ʃꟹ`, `ʒꟹ`, `tʃꟹ`, `tʃꟹʰ`, `dʒꟹ`,
     cleanly separated from unrounded bare `ɹ`, `ʃ`, `ʒ`, `tʃ`, `tʃʰ`, `dʒ` (Arabic/Persian/World) and Mandarin
     apical `ʃ̺`, `tʃ̺`, `tʃ̺ʰ`.
  4. Tokyo Japanese `/u/` fronting (`ɯ̈ᵝ -> ɯ̟ᵝ`, `ɯ̥̈ᵝ -> ɯ̟̥ᵝ`) is strictly limited to post-alveolar-sibilant
     contexts (`s / ts / z / dz`) per user-confirmed boundary.
  5. Phonemic length (`ː`/`ˑ`) is preserved via an explicit `is_long` flag so duration and geminate contrasts
     are never silently destroyed.
"""
from __future__ import annotations

from pathlib import Path
import sys

# VoxFigura-Core-Training self-contained path bootstrap
from voxfigura_train.config import bootstrap_paths as _vf_bootstrap_paths
_vf_bootstrap_paths()
import unicodedata
from typing import Any, Dict, List, Sequence, Tuple

M33_DIR = Path(__file__).resolve().parents[1]
if str(M33_DIR) not in sys.path:
    sys.path.insert(0, str(M33_DIR))

import vox2align_m33_vocab as mv  # noqa: E402

# ---------------------------------------------------------------------------
# 1. Tokyo Japanese (JSUT / JVS L3)
# ---------------------------------------------------------------------------
_JP_FRONT_U_PREV = frozenset({"s", "sː", "t͡s", "ts", "z", "d͡z", "dz"})
_JP_GEMINATE_FRICS = frozenset({"sː", "ɕː", "hː", "ɸː"})


def clean_japanese_utterance(segs: List[Dict[str, Any]]) -> Tuple[List[Dict[str, Any]], Dict[str, int]]:
    """Refine L3 Tokyo Japanese segments: post-s/ts/z `/u/` fronting, geminate fric preservation, NFC."""
    stats = {"jp_u_fronted": 0, "jp_u_devoiced_fronted": 0, "jp_geminate_fric_flagged": 0}
    out: List[Dict[str, Any]] = []
    for i, s in enumerate(segs):
        row = dict(s)
        ipa = unicodedata.normalize("NFC", str(row.get("narrow_ipa", "")).strip())
        note = str(row.get("rule_note", ""))
        prev_ipa = unicodedata.normalize("NFC", str(segs[i - 1].get("narrow_ipa", "")).strip()) if i > 0 else "sil"

        if ipa == unicodedata.normalize("NFC", "ɯ̈ᵝ") and prev_ipa in _JP_FRONT_U_PREV:
            ipa = unicodedata.normalize("NFC", "ɯ̟ᵝ")
            note = f"{note}|jp_u_fronted_after_s_ts_z"
            stats["jp_u_fronted"] += 1
        elif ipa == unicodedata.normalize("NFC", "ɯ̥̈ᵝ") and prev_ipa in _JP_FRONT_U_PREV:
            ipa = unicodedata.normalize("NFC", "ɯ̟̥ᵝ")
            note = f"{note}|jp_u_devoiced_fronted_after_s_ts_z"
            stats["jp_u_devoiced_fronted"] += 1

        is_long = int(mv.extract_length_flag(ipa))
        if ipa in _JP_GEMINATE_FRICS:
            note = f"{note}|jp_geminate_fricative_hold"
            stats["jp_geminate_fric_flagged"] += 1

        row["narrow_ipa"] = ipa
        row["is_long"] = is_long
        row["rule_note"] = note
        out.append(row)
    return out, stats


# ---------------------------------------------------------------------------
# 2. Seoul Korean
# ---------------------------------------------------------------------------
def clean_korean_utterance(
    segs: List[Dict[str, Any]],
    *,
    min_sil_gap_s: float = 0.030,
) -> Tuple[List[Dict[str, Any]], Dict[str, int]]:
    """Preserve Seoul 3-way stops & `hʷ`, fix `nn+wi->ɲ` over-palatalization, and synthesize explicit `sil` gaps."""
    stats = {"ko_hw_preserved": 0, "ko_nn_wi_fixed": 0, "ko_sil_gaps_inserted": 0}
    out: List[Dict[str, Any]] = []
    n = len(segs)
    for i, s in enumerate(segs):
        if i > 0:
            prev_end = float(segs[i - 1]["end_s"])
            cur_start = float(s["start_s"])
            if cur_start - prev_end >= min_sil_gap_s:
                sil_row = dict(s)
                sil_row["start_s"] = f"{prev_end:.6f}"
                sil_row["end_s"] = f"{cur_start:.6f}"
                sil_row["source_label"] = "<SIL_GAP>"
                sil_row["narrow_ipa"] = "sil"
                sil_row["is_long"] = 0
                sil_row["rule_note"] = "ko_synthesized_internal_pause"
                out.append(sil_row)
                stats["ko_sil_gaps_inserted"] += 1

        row = dict(s)
        ipa = unicodedata.normalize("NFC", str(row.get("narrow_ipa", "")).strip())
        src = str(row.get("source_label", "")).strip()
        note = str(row.get("rule_note", ""))
        nxt_ipa = unicodedata.normalize("NFC", str(segs[i + 1].get("narrow_ipa", "")).strip()) if i + 1 < n else ""

        if ipa == "hʷ":
            stats["ko_hw_preserved"] += 1
        elif src == "nn" and ipa == "ɲ" and nxt_ipa.startswith("w"):
            ipa = "n"
            note = f"{note}|ko_fix_nn_wi_no_palatal"
            stats["ko_nn_wi_fixed"] += 1

        row["narrow_ipa"] = ipa
        row["is_long"] = int(mv.extract_length_flag(ipa))
        row["rule_note"] = note
        out.append(row)
    return out, stats


# ---------------------------------------------------------------------------
# 3. Tehran Persian
# ---------------------------------------------------------------------------
_FA_VOWELS = frozenset({"a", "ā", "e", "i", "o", "u"})
_FA_FRONT_VOWELS = frozenset({"i", "e", "a"})
_FA_FRIC_CLUSTERS = frozenset({"s", "š", "f", "x"})
_FA_STOPS = frozenset({"p", "t", "k", "c"})
_FA_UNREL_MAP = {"p": "p̚", "t": "t̚", "k": "k̚", "c": "k̚"}


def clean_persian_utterance(segs: List[Dict[str, Any]]) -> Tuple[List[Dict[str, Any]], Dict[str, int]]:
    """Fix Persian over-aspiration (geminate first-half -> unreleased, coda/cluster -> unaspirated) & prepausal k/g."""
    stats = {
        "fa_geminate_first_unrel": 0,
        "fa_coda_deaspirated": 0,
        "fa_cluster_deaspirated": 0,
        "fa_prepausal_kg_fixed": 0,
        "fa_long_vowels": 0,
    }
    raw_phs = [
        ("ž" if str(s.get("source_label", "")).strip() == r"\305\276" else str(s.get("source_label", "")).strip())
        for s in segs
    ]
    out: List[Dict[str, Any]] = []
    n = len(segs)

    for i, s in enumerate(segs):
        row = dict(s)
        ph = raw_phs[i]
        prev_ph = raw_phs[i - 1] if i > 0 else "sil"
        next_ph = raw_phs[i + 1] if i + 1 < n else "sil"
        dur_ms = (float(row["end_s"]) - float(row["start_s"])) * 1000.0
        ipa = unicodedata.normalize("NFC", str(row.get("narrow_ipa", "")).strip())
        note = str(row.get("rule_note", ""))

        if ph in _FA_STOPS or ph == "č":
            next_is_vowel_or_y = (next_ph in _FA_VOWELS) or (next_ph == "y")
            is_palatal_k = (ph in ("k", "c")) and (
                (next_ph in _FA_FRONT_VOWELS) or (next_ph == "sil" and prev_ph in _FA_FRONT_VOWELS)
            )
            base_c = ("c" if is_palatal_k else "k") if ph in ("k", "c") else ("t͡ʃ" if ph == "č" else ph)

            if ph in _FA_STOPS and next_ph == ph:
                # Geminate first half is an unreleased closure hold, NEVER aspirated!
                ipa = _FA_UNREL_MAP[ph]
                note = f"{note}|fa_geminate_hold_unreleased"
                stats["fa_geminate_first_unrel"] += 1
            elif next_is_vowel_or_y:
                # Pre-vocalic onset: genuinely aspirated in Tehran Persian
                ipa = f"{base_c}ʰ"
                if ph in ("k", "c") and not is_palatal_k and str(row.get("narrow_ipa", "")) == "cʰ":
                    stats["fa_prepausal_kg_fixed"] += 1
            elif prev_ph in _FA_FRIC_CLUSTERS:
                # Post-fricative coda cluster (-st, -ft, -št, -xt): strictly unaspirated
                ipa = base_c
                note = f"{note}|fa_post_fric_unaspirated"
                stats["fa_cluster_deaspirated"] += 1
            elif next_ph == "sil":
                # Prepausal after vowel/sonorant: weakly released unless long release duration >= 95 ms
                if dur_ms >= 95.0:
                    ipa = f"{base_c}ʰ"
                else:
                    ipa = base_c
                    note = f"{note}|fa_prepausal_short_unaspirated"
                    stats["fa_coda_deaspirated"] += 1
                if ph in ("k", "c") and not is_palatal_k and str(row.get("narrow_ipa", "")) == "cʰ":
                    note = f"{note}|fa_fix_prepausal_k_nonfront"
                    stats["fa_prepausal_kg_fixed"] += 1
            else:
                # Pre-consonantal coda stop/affricate: unaspirated (unreleased before another stop)
                if ph in _FA_STOPS and next_ph in (_FA_STOPS | {"b", "d", "g", "ġ", "ğ"}):
                    ipa = _FA_UNREL_MAP[ph]
                    note = f"{note}|fa_prestop_coda_unreleased"
                else:
                    ipa = base_c
                    note = f"{note}|fa_precons_coda_unaspirated"
                stats["fa_coda_deaspirated"] += 1
        elif ph == "g":
            # Palatalize g -> ɟ ONLY before front vowels, or prepausal after front vowels
            is_pal_g = (next_ph in _FA_FRONT_VOWELS) or (next_ph == "sil" and prev_ph in _FA_FRONT_VOWELS)
            if not is_pal_g and ipa == "ɟ":
                ipa = "ɡ"
                note = f"{note}|fa_fix_prepausal_g_nonfront"
                stats["fa_prepausal_kg_fixed"] += 1

        is_long = int(mv.extract_length_flag(ipa))
        if is_long:
            stats["fa_long_vowels"] += 1

        row["narrow_ipa"] = ipa
        row["is_long"] = is_long
        row["rule_note"] = note
        out.append(row)
    return out, stats


# ---------------------------------------------------------------------------
# 4. Modern Standard Arabic
# ---------------------------------------------------------------------------
_AR_VOWEL_IPAS = frozenset({"a", "aː", "ɑ", "ɑː", "i", "iː", "ɪ", "u", "uː", "ʊ", "j", "w"})
_AR_JUNK = frozenset({"<DIST>", "<->", "<dist>"})


def clean_arabic_utterance(segs: List[Dict[str, Any]]) -> Tuple[List[Dict[str, Any]], Dict[str, int], bool]:
    """Clean MSA segments: drop junk tokens, flag phonemic length, context-aspirate onset non-emphatic t/k."""
    stats = {"ar_onset_tk_aspirated": 0, "ar_long_marked": 0, "ar_junk_dropped_utt": 0, "ar_pause_cleaned": 0}
    if any(str(s.get("narrow_ipa", "")).strip() in ("<DIST>", "<dist>") for s in segs):
        stats["ar_junk_dropped_utt"] += 1
        return [], stats, True

    cleaned_raw: List[Dict[str, Any]] = []
    for s in segs:
        ipa = unicodedata.normalize("NFC", str(s.get("narrow_ipa", "")).strip())
        if ipa in _AR_JUNK:
            row = dict(s)
            row["narrow_ipa"] = "sil"
            row["is_long"] = 0
            row["rule_note"] = f"{row.get('rule_note', '')}|ar_junk_to_sil"
            cleaned_raw.append(row)
            stats["ar_pause_cleaned"] += 1
        else:
            row = dict(s)
            row["narrow_ipa"] = ipa
            cleaned_raw.append(row)

    out: List[Dict[str, Any]] = []
    n = len(cleaned_raw)
    for i, row in enumerate(cleaned_raw):
        ipa = row["narrow_ipa"]
        note = str(row.get("rule_note", ""))
        nxt_ipa = cleaned_raw[i + 1]["narrow_ipa"] if i + 1 < n else "sil"
        is_long = int(mv.extract_length_flag(ipa))
        if is_long:
            stats["ar_long_marked"] += 1
        # Non-emphatic single /t, k/ in pre-vocalic onset -> aspirated [tʰ, kʰ] (contrasting with unaspirated tˤ, q)
        if ipa in ("t", "k") and nxt_ipa in _AR_VOWEL_IPAS:
            ipa = f"{ipa}ʰ"
            note = f"{note}|msa_onset_nonemphatic_aspirated"
            stats["ar_onset_tk_aspirated"] += 1

        row["narrow_ipa"] = ipa
        row["is_long"] = is_long
        row["rule_note"] = note
        out.append(row)
    return out, stats, False


# ---------------------------------------------------------------------------
# 5. English Strict Narrow (TIMIT + Expresso + LibriSpeech, NO Singing)
# ---------------------------------------------------------------------------
_EN_VOWEL_SET = frozenset({
    "a", "ɑ", "æ", "ʌ", "ɐ", "ɛ", "ɤ", "ə", "ɚ", "ɝ", "i", "ɪ", "ɨ", "o", "ɔ", "u", "ʊ", "ʉ", "y", "e", "ɒ", "ɜ",
    "aɪ", "aʊ", "ɑʊ", "eɪ", "oʊ", "ɔɪ",
    "ã", "ẽ", "ĩ", "õ", "ũ", "ɛ̃", "ɔ̃", "ɑ̃", "ɪ̃", "æ̃", "ə̃", "ɐ̃",
    "j",
})
_EN_UNSTRESSED_VOWELS = frozenset({"ə", "ɪ", "ɨ", "ɚ", "ə̥"})
_EN_FLAP_OR_MEDIAL_UNSTRESSED = frozenset({"ə", "ɪ", "ɨ", "ɚ", "ə̥", "ɝ"})
_EN_DIPHTHONG_SPLITS: Dict[str, Tuple[str, str]] = {
    "aɪ": ("a", "ɪ"),
    "aʊ": ("a", "ʊ"),
    "ɑʊ": ("ɑ", "ʊ"),
    "eɪ": ("e", "ɪ"),
    "oʊ": ("o", "ʊ"),
    "ɔɪ": ("ɔ", "ɪ"),
}
_EN_STOPS_AFFRIC = frozenset({
    "p", "pʰ", "b", "t", "tʰ", "d", "k", "kʰ", "ɡ", "tʃ", "tʃꟹ", "tʃꟹʰ", "dʒ", "dʒꟹ",
    "p̚", "t̚", "k̚", "b̚", "d̚", "ɡ̚", "b̥", "d̥", "ɡ̥", "t̠", "t̠ʰ", "d̠", "ʔ",
    "tⁿ", "dⁿ", "pⁿ", "bⁿ", "tˡ", "dˡ",
})
_EN_STOP_UNREL = {"p": "p̚", "t": "t̚", "k": "k̚", "b": "b̚", "d": "d̚", "ɡ": "ɡ̚"}


def is_en_vowel_or_glide(ipa: str) -> bool:
    s = unicodedata.normalize("NFC", (ipa or "").strip())
    if not s or s == "sil":
        return False
    if s in _EN_VOWEL_SET:
        return True
    base = s.replace("\u0303", "").replace("\u0325", "").replace("ː", "")
    return base in _EN_VOWEL_SET


def split_en_diphthongs_segments(
    segs: List[Dict[str, Any]],
    *,
    nucleus_ratio: float = 0.55,
) -> Tuple[List[Dict[str, Any]], int]:
    """Split unsplit English diphthongs (`aɪ/aʊ/ɑʊ/eɪ/oʊ/ɔɪ`) into 2 contiguous vowel segments (55% + 45%).

    Run AFTER contextual rules (`clear l`, aspiration, flaps) so both training data and App user `[aɪ]`
    input share identical 2-segment 32D representations!
    """
    out: List[Dict[str, Any]] = []
    n_split = 0
    for s in segs:
        ipa = unicodedata.normalize("NFC", str(s.get("ipa", "")).strip())
        if s.get("is_sil") or ipa not in _EN_DIPHTHONG_SPLITS:
            out.append(s)
            continue
        v1, v2 = _EN_DIPHTHONG_SPLITS[ipa]
        t0 = float(s["start_sec"])
        t1 = float(s["end_sec"])
        mid = round(t0 + nucleus_ratio * (t1 - t0), 4)
        if mid <= t0 or mid >= t1:
            out.append({**s, "ipa": v1})
            continue
        out.append({**s, "ipa": v1, "end_sec": mid, "is_diphthong_part": "nucleus"})
        out.append({**s, "ipa": v2, "start_sec": mid, "is_diphthong_part": "offglide"})
        n_split += 1
    return out, n_split


_TIMIT_R_VOICED_NFC = frozenset(
    unicodedata.normalize("NFC", s) for s in ("ɹ\u0320\u0339", "ɹ̠̹", "ɹ̠ʷ", "ɹ")
)
_TIMIT_R_DEVOICED_NFC = frozenset(
    unicodedata.normalize("NFC", s) for s in ("ɹ\u030a\u0320\u0339", "ɹ̠̹̊", "ɹ̠̹̊", "ɹ̠̊ʷ", "ɹ̠ʷ̊")
)
_TIMIT_S_CLUSTER_UNASP = {"pʰ": "p", "tʰ": "t", "kʰ": "k", "t̠ʰ": "t̠"}


def upgrade_timit_narrow_to_m33(segs: List[Dict[str, Any]]) -> Tuple[List[Dict[str, Any]], Dict[str, int]]:
    """Upgrade Batch-2 TIMIT narrow segments to M33 `ꟹ` (U+A7F9), real nasal/lateral release & split diphthongs."""
    stats = {
        "en_r_to_oe": 0, "en_r_dev_to_oe": 0, "en_postalv_to_oe": 0, "en_ch_asp_oe": 0,
        "en_timit_s_cluster_fixed": 0, "en_nasal_release": 0, "en_lateral_release": 0,
        "en_diphthongs_split": 0,
    }
    out: List[Dict[str, Any]] = []
    n = len(segs)
    for i, s in enumerate(segs):
        row = dict(s)
        ipa = unicodedata.normalize("NFC", str(row.get("ipa", "")).strip())
        if row.get("is_sil") or ipa in ("", "sil"):
            out.append(row)
            continue
        dur_ms = (float(row["end_sec"]) - float(row["start_sec"])) * 1000.0
        # Look back past preceding stop closure so `s + t[cl] + tʰ[rel]` sees `s`!
        prv_idx = i - 1
        if row.get("is_release") and prv_idx >= 0 and segs[prv_idx].get("is_closure"):
            prv_idx -= 1
        prv_ipa = "" if prv_idx < 0 or segs[prv_idx].get("is_sil") else str(segs[prv_idx].get("ipa", ""))
        nxt = segs[i + 1] if i + 1 < n else None
        nxt_ipa = "" if nxt is None or nxt.get("is_sil") else unicodedata.normalize("NFC", str(nxt.get("ipa", "")).strip())

        # Fix `s + stop` cluster aspiration leakage on TIMIT releases (`Steve`, `instruments`)
        if prv_ipa == "s" and ipa in _TIMIT_S_CLUSTER_UNASP:
            ipa = _TIMIT_S_CLUSTER_UNASP[ipa]
            row["is_aspiration"] = False
            stats["en_timit_s_cluster_fixed"] += 1
        elif row.get("is_closure") and nxt is not None and not nxt.get("is_release"):
            # TIMIT hand-annotated oral-burstless closures before homorganic nasal/lateral = real nasal/lateral release!
            if ipa in ("t", "t̚") and nxt_ipa in ("n", "n̩"):
                ipa = "tⁿ"
                stats["en_nasal_release"] += 1
            elif ipa in ("d", "d̚") and nxt_ipa in ("n", "n̩"):
                ipa = "dⁿ"
                stats["en_nasal_release"] += 1
            elif ipa in ("p", "p̚") and nxt_ipa in ("m", "m̩"):
                ipa = "pⁿ"
                stats["en_nasal_release"] += 1
            elif ipa in ("b", "b̚") and nxt_ipa in ("m", "m̩"):
                ipa = "bⁿ"
                stats["en_nasal_release"] += 1
            elif ipa in ("t", "t̚") and nxt_ipa in ("l", "ɫ", "ɫ̩"):
                ipa = "tˡ"
                stats["en_lateral_release"] += 1
            elif ipa in ("d", "d̚") and nxt_ipa in ("l", "ɫ", "ɫ̩"):
                ipa = "dˡ"
                stats["en_lateral_release"] += 1

        if ipa in _TIMIT_R_VOICED_NFC:
            ipa = "ɹ̠ꟹ"
            stats["en_r_to_oe"] += 1
        elif ipa in _TIMIT_R_DEVOICED_NFC:
            ipa = "ɹ̠̊ꟹ"
            stats["en_r_dev_to_oe"] += 1
        elif ipa == "ʃ":
            ipa = "ʃꟹ"
            stats["en_postalv_to_oe"] += 1
        elif ipa == "ʒ":
            ipa = "ʒꟹ"
            stats["en_postalv_to_oe"] += 1
        elif ipa == "dʒ":
            ipa = "dʒꟹ"
            stats["en_postalv_to_oe"] += 1
        elif ipa in ("tʃ", "tʃʰ"):
            # Only aspirate pre-vocalic onset `tʃ` (never coda/pre-consonantal `catch me`, `punch`!)
            if row.get("is_closure"):
                nxt2 = segs[i + 2] if i + 2 < n else None
                nxt2_ipa = "" if nxt2 is None or nxt2.get("is_sil") else str(nxt2.get("ipa", ""))
                nxt_dur = (float(nxt["end_sec"]) - float(nxt["start_sec"])) * 1000.0 if nxt else 0.0
                if (
                    nxt is not None and nxt.get("is_release") and prv_ipa != "s"
                    and is_en_vowel_or_glide(nxt2_ipa) and nxt_dur >= 45.0
                ):
                    ipa = "tʃꟹʰ"
                    stats["en_ch_asp_oe"] += 1
                else:
                    ipa = "tʃꟹ"
                    stats["en_postalv_to_oe"] += 1
            elif prv_ipa != "s" and is_en_vowel_or_glide(nxt_ipa) and (ipa == "tʃʰ" or row.get("is_aspiration") or dur_ms >= 45.0):
                ipa = "tʃꟹʰ"
                row["is_aspiration"] = True
                stats["en_ch_asp_oe"] += 1
            else:
                ipa = "tʃꟹ"
                row["is_aspiration"] = False
                stats["en_postalv_to_oe"] += 1

        row["ipa"] = ipa
        out.append(row)

    out, n_diph = split_en_diphthongs_segments(out)
    stats["en_diphthongs_split"] = n_diph
    return out, stats


def refine_en_broad_segments_strict(segs: List[Dict[str, Any]]) -> Tuple[List[Dict[str, Any]], Dict[str, int]]:
    """Convert broad US English spans (Expresso/LibriSpeech) to strict narrow IPA without diphthongs/aspiration bugs.

    Fixes ALL audited bugs:
      1. Includes all 6 diphthongs (`aɪ/aʊ/ɑʊ/eɪ/oʊ/ɔɪ`) in vowel check BEFORE splitting -> 0 clear `/l/` mislabeled as dark `ɫ`,
         and excludes `w` from vowel check so `always/shall we` properly get dark `ɫ`!
      2. Requires pre-vocalic context for `tʃ -> tʃꟹʰ` (0 coda/pre-consonantal `catch me`/`punch` over-aspiration).
      3. Handles `ɹ -> ɹ̠ꟹ` + `tɹ -> t̠ʰ/t̠ + ɹ̠̊ꟹ/ɹ̠ꟹ`, `dɹ -> d̠ + ɹ̠ꟹ`, `pʰ/kʰ + ɹ -> ɹ̠̊ꟹ`.
      4. Uses stricter unstressed/pre-`ɝ`/pre-glide gating for aspiration, flaps intervocalic short `t` before `ə/ɪ/ɨ/ɚ/ɝ`,
         unifies `ʌ -> ɐ`, marks coda/pre-stop unreleased `p̚/t̚/k̚/b̚/d̚/ɡ̚`, and splits diphthongs (55% + 45%) to match App input.
    """
    stats = {
        "en_asp_ptk": 0, "en_asp_ch": 0, "en_dark_l": 0, "en_clear_l_kept": 0,
        "en_flap": 0, "en_unrel": 0, "en_r_oe": 0, "en_r_dev_oe": 0,
        "en_postalv_oe": 0, "en_strut_to_a": 0, "en_tr_dr": 0, "en_diphthongs_split": 0,
    }
    out = [dict(s) for s in segs]
    n = len(out)

    # Pass 1: stops, affricates, flaps, unreleased, postalveolars, ʌ -> ɐ
    for i in range(n):
        row = out[i]
        ipa = unicodedata.normalize("NFC", str(row.get("ipa", "")).strip())
        if row.get("is_sil") or ipa in ("", "sil"):
            continue
        dur_ms = (float(row["end_sec"]) - float(row["start_sec"])) * 1000.0
        prv = out[i - 1] if i > 0 else None
        nxt = out[i + 1] if i + 1 < n else None
        prv_ipa = "" if (prv is None or prv.get("is_sil")) else str(prv.get("ipa", ""))
        nxt_ipa = "" if (nxt is None or nxt.get("is_sil")) else str(nxt.get("ipa", ""))

        if ipa == "ʌ":
            row["ipa"] = "ɐ"
            stats["en_strut_to_a"] += 1
            continue
        if ipa == "ʃ":
            row["ipa"] = "ʃꟹ"
            stats["en_postalv_oe"] += 1
            continue
        if ipa == "ʒ":
            row["ipa"] = "ʒꟹ"
            stats["en_postalv_oe"] += 1
            continue
        if ipa == "dʒ":
            row["ipa"] = "dʒꟹ"
            stats["en_postalv_oe"] += 1
            continue
        if ipa == "tʃ":
            # Only aspirate pre-vocalic `tʃ` (never coda/pre-consonantal `catch me`, `punch`!)
            if prv_ipa != "s" and is_en_vowel_or_glide(nxt_ipa) and (dur_ms >= 65.0 or prv_ipa == ""):
                row["ipa"] = "tʃꟹʰ"
                stats["en_asp_ch"] += 1
            else:
                row["ipa"] = "tʃꟹ"
                stats["en_postalv_oe"] += 1
            continue

        if ipa in ("p", "t", "k"):
            nxt_is_stop = nxt_ipa in _EN_STOPS_AFFRIC
            nxt_is_v = is_en_vowel_or_glide(nxt_ipa)
            nxt_is_liq = nxt_ipa in ("ɹ", "l", "w", "j")
            prv_is_v = is_en_vowel_or_glide(prv_ipa) or prv_ipa in ("ɹ", "l", "n")

            # Intervocalic short /t/ before unstressed vowel or rhotic `-er` (water/better/letter) -> flap [ɾ]
            if ipa == "t" and prv_is_v and nxt_ipa in _EN_FLAP_OR_MEDIAL_UNSTRESSED and dur_ms <= 52.0:
                row["ipa"] = "ɾ"
                stats["en_flap"] += 1
            elif nxt_is_stop or (nxt_ipa == "" and dur_ms <= 90.0):
                row["ipa"] = _EN_STOP_UNREL[ipa]
                stats["en_unrel"] += 1
            elif prv_ipa == "s":
                row["ipa"] = ipa  # s-cluster strictly unaspirated (spin/stay/sky/street)
            elif nxt_is_v or nxt_is_liq:
                # Gate aspiration strictly: avoid over-aspirating unstressed medial/word-final stops (open, diaper, after, but with)
                if prv_ipa == "":
                    need_ms = 55.0
                elif nxt_ipa in _EN_FLAP_OR_MEDIAL_UNSTRESSED or nxt_ipa in ("j", "w"):
                    need_ms = 95.0
                elif nxt_is_liq:
                    need_ms = 75.0
                else:
                    need_ms = 65.0
                if dur_ms >= need_ms:
                    row["ipa"] = f"{ipa}ʰ"
                    stats["en_asp_ptk"] += 1
        elif ipa in ("b", "d", "ɡ"):
            if nxt_ipa in _EN_STOPS_AFFRIC or (nxt_ipa == "" and dur_ms <= 85.0):
                row["ipa"] = _EN_STOP_UNREL[ipa]
                stats["en_unrel"] += 1

    # Pass 2: /r/ clusters & open-rounded ɹ̠ꟹ / ɹ̠̊ꟹ + clear/dark /l/
    for i in range(n):
        row = out[i]
        if row.get("is_sil"):
            continue
        ipa = str(row.get("ipa", ""))
        prv = out[i - 1] if i > 0 and not out[i - 1].get("is_sil") else None
        nxt = out[i + 1] if i + 1 < n and not out[i + 1].get("is_sil") else None
        prv_ipa = str(prv.get("ipa", "")) if prv is not None else ""
        nxt_ipa = str(nxt.get("ipa", "")) if nxt is not None else ""

        if ipa == "ɹ":
            if prv is not None and prv_ipa in ("t", "tʰ"):
                if "ʰ" in prv_ipa:
                    prv["ipa"] = "t̠ʰ"
                    row["ipa"] = "ɹ̠̊ꟹ"
                    stats["en_r_dev_oe"] += 1
                else:
                    prv["ipa"] = "t̠"
                    row["ipa"] = "ɹ̠ꟹ"
                    stats["en_r_oe"] += 1
                stats["en_tr_dr"] += 1
            elif prv is not None and prv_ipa == "d":
                prv["ipa"] = "d̠"
                row["ipa"] = "ɹ̠ꟹ"
                stats["en_tr_dr"] += 1
                stats["en_r_oe"] += 1
            elif prv_ipa in ("pʰ", "kʰ"):
                row["ipa"] = "ɹ̠̊ꟹ"
                stats["en_r_dev_oe"] += 1
            else:
                row["ipa"] = "ɹ̠ꟹ"
                stats["en_r_oe"] += 1
        elif ipa == "l":
            # All 6 diphthongs & `j` are in `_EN_VOWEL_SET` (while `w` is NOT -> `always` gets dark `ɫ`!)
            if is_en_vowel_or_glide(nxt_ipa):
                stats["en_clear_l_kept"] += 1
            else:
                row["ipa"] = "ɫ"
                stats["en_dark_l"] += 1

    # Pass 3: Split English diphthongs into 2 contiguous vowel segments (55% + 45%) to match ZH/JA/KO/App `[aɪ]`!
    out, n_diph = split_en_diphthongs_segments(out)
    stats["en_diphthongs_split"] = n_diph
    return out, stats


# ---------------------------------------------------------------------------
# 6. Mandarin Strict Narrow (from kf_dataset_narrow_v2, NO Singing)
# ---------------------------------------------------------------------------
def clean_mandarin_narrow_segments(segs: List[Dict[str, Any]]) -> Tuple[List[Dict[str, Any]], Dict[str, int]]:
    """Unify Batch-2 Mandarin narrow segments (`ɻ̩ -> ɻ̍`, `ʈʂ -> tʂ`, preserve `x`, `ä`, `ɹ̩`)."""
    stats = {"zh_apical_back_unified": 0, "zh_x_preserved": 0, "zh_retro_unified": 0}
    out: List[Dict[str, Any]] = []
    for s in segs:
        row = dict(s)
        ipa = unicodedata.normalize("NFC", str(row.get("ipa", "")).strip())
        if row.get("is_sil") or ipa in ("", "sil"):
            out.append(row)
            continue
        if ipa == "ɻ̩":
            ipa = "ɻ̍"
            stats["zh_apical_back_unified"] += 1
        elif ipa == "ʈʂ":
            ipa = "tʂ"
            stats["zh_retro_unified"] += 1
        elif ipa == "ʈʂʰ":
            ipa = "tʂʰ"
            stats["zh_retro_unified"] += 1
        elif ipa == "x":
            stats["zh_x_preserved"] += 1
        row["ipa"] = ipa
        out.append(row)
    return out, stats
