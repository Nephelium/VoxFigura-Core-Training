"""Unified Multilingual STRICT NARROW-IPA Pulmonic Vocabulary & 32-dim Phonetic Feature Contract for Vox2Align-M33.

Design principles:
  1. Indices 0..64 are 100% BIT-IDENTICAL to production `ALIGN_VOCAB_V2` (`engine/onnx_guided_alignment.py`).
  2. Indices 65..181 preserve the v1 multilingual slots in exact order (`ALIGN_M33_VOCAB_V1_SIZE = 182`).
  3. Indices 182..239 (`MULTILINGUAL_EXT_V2`, total 240 <= 255 `uint8`) add audited strict narrow pulmonic
     allophones without cross-language collisions:
       - English open-rounded (`ꟹ` U+A7F9): `ɹ̠ꟹ`, `ɹ̠̊ꟹ`, `ʃꟹ`, `ʒꟹ`, `tʃꟹ`, `tʃꟹʰ`, `dʒꟹ`
         (cleanly separated from unrounded `ɹ / ʃ / ʒ / tʃ / tʃʰ / dʒ`, Mandarin apical `ʃ̺ / tʃ̺ / tʃ̺ʰ`,
         and Caucasian labio-velarized `ʃʷ / ʒʷ / tʃʷ`)
       - English voiced unreleased & lenis devoiced & retracted alveolar stops: `b̚/d̚/ɡ̚`, `b̥/d̥/ɡ̥`, `t̠/t̠ʰ/d̠`
       - Japanese post-coronal fronted `/u/` (`s/ts/z` only): `ɯ̟ᵝ`, `ɯ̟̥ᵝ`
       - Korean labialized `hʷ`, voiceless sonorants `m̥/n̥/ŋ̊/l̥/r̥`, high-frequency palatalized/labialized/
         nasalized/syllabic/doubly-articulated pulmonic phones
  4. Non-pulmonic clicks, ejectives (including ASCII `'` variants), and implosives are strictly rejected by
     `is_non_pulmonic()` for the pulmonic core and routed to a dedicated archive by the corpus cleaner.
  5. Length (`ː`/`ˑ`) is inspected via `extract_length_flag()` so downstream prosody & geminate logic never
     loses duration contrasts when normalizing base IDs.
  6. `build_vocab_feat32_matrix()` uses `kf_ipa_synth.phonetics.ipa_to_phon_features_32_checked()` as the
     SINGLE SOURCE OF TRUTH (0 train/runtime feature discrepancies across the entire vocabulary).
"""
from __future__ import annotations

from pathlib import Path
import sys

# VoxFigura-Core-Training self-contained path bootstrap
from voxfigura_train.config import bootstrap_paths as _vf_bootstrap_paths
_vf_bootstrap_paths()
import unicodedata
from typing import Dict, List, Optional, Tuple

import numpy as np

ROOT = Path(__file__).resolve().parent
REPO_ROOT = ROOT.parents[1]
KF_PKG_DIR = REPO_ROOT / "engine" / "model_bundle" / "packages" / "kf_ipa_synth"
if KF_PKG_DIR.is_dir() and str(KF_PKG_DIR) not in sys.path:
    sys.path.insert(0, str(KF_PKG_DIR))

from kf_ipa_synth.phonetics import canonicalize_affricate_ipa, ipa_to_phon_features_32_checked  # noqa: E402

# ---------------------------------------------------------------------------
# Language & Mode Conditioning IDs (0 = universal language-agnostic IPA mode)
# ---------------------------------------------------------------------------
LANG_AUTO_IPA = 0
LANG_ZH = 1
LANG_EN = 2
LANG_JA = 3
LANG_KO = 4
LANG_FA = 5
LANG_AR = 6
LANG_WORLD = 7
LANG_SING_ZH = 8
LANG_SING_EN = 9

LANG_NAMES: Tuple[str, ...] = (
    "auto_ipa",
    "zh",
    "en",
    "ja",
    "ko",
    "fa",
    "ar",
    "world",
    "singing_zh",
    "singing_en",
)
NUM_LANGS = len(LANG_NAMES)

# ---------------------------------------------------------------------------
# Unified Strict Narrow-IPA Pulmonic Vocabulary (0..64 BIT-IDENTICAL to ALIGN_V2)
# ---------------------------------------------------------------------------
BLANK_ID = 0
SIL_ID = 1

ALIGN_V2_CORE: Tuple[str, ...] = (
    "<blank>", "sil",
    "p", "pʰ", "b", "t", "tʰ", "d", "k", "kʰ", "ɡ",
    "f", "v", "θ", "ð", "s", "z", "ʂ", "ɻ", "ʃ", "ʒ", "ɕ", "x", "h",
    "ts", "tsʰ", "tʂ", "tʂʰ", "tʃ", "dʒ", "tɕ", "tɕʰ",
    "m", "n", "ŋ", "l", "ɹ", "j", "w", "ɥ",
    "a", "ɑ", "æ", "ʌ", "ɛ", "ɤ", "ə", "ɚ", "ɝ",
    "i", "ɪ", "o", "ɔ", "u", "ʊ", "y", "ɹ̩", "ɻ̍", "ʋ̩",
    "aɪ", "aʊ", "ɑʊ", "eɪ", "oʊ", "ɔɪ",
)

MULTILINGUAL_EXT: Tuple[str, ...] = (
    # Pulmonic stops (uvular, palatal, retroflex, glottal, murmured, unreleased, fortis, Arabic emphatics)
    "q", "qʰ", "ɢ", "ʔ", "c", "cʰ", "ɟ", "ʈ", "ʈʰ", "ɖ", "bʰ", "dʰ", "ɡʰ",
    "p̚", "t̚", "k̚",
    "p͈", "t͈", "k͈", "s͈", "ɕ͈", "tɕ͈",
    "tˤ", "dˤ", "sˤ", "ðˤ",
    # Palatalized & labialized narrow allophones (Japanese/Russian/World)
    "kʲ", "ɡʲ", "pʲ", "bʲ", "mʲ", "nʲ", "tʲ", "dʲ", "tsʲ", "ɾʲ", "kʷ", "ɡʷ",
    # Fricatives (bilabial, palatal, velar, uvular, pharyngeal, glottal, retroflex, lateral)
    "ɸ", "β", "ç", "ʝ", "ɣ", "χ", "ʁ", "ħ", "ʕ", "ɦ", "ʑ", "ʐ", "ɬ", "ɮ", "ɹ̝",
    # Affricates
    "dz", "dʑ", "dʐ", "pf", "tʃʰ", "kx",
    # Nasals, taps/flaps, trills, laterals (incl. dark ɫ!), approximants
    "ɲ", "ɳ", "ɴ", "ɱ", "ɾ", "ɽ", "r", "ʀ", "ʙ", "ʎ", "ɭ", "ʟ", "ɫ", "ʋ", "ɰ", "ɰᵝ", "ɰ̃",
    # Strict narrow vowels (Tokyo ä/e̞/o̞/ɯ̈ᵝ + devoiced i̥/ɯ̥̈ᵝ + cardinal/central/rounded/nasalized)
    "e", "e̞", "e̝", "o̞", "ä", "ø", "œ", "ɶ", "ɒ", "ɨ", "ʉ", "ɯ", "ɯ̈ᵝ", "i̥", "ɯ̥̈ᵝ", "ʏ", "ɐ", "ɘ", "ɵ", "ɜ", "ɞ",
    "ã", "ẽ", "ĩ", "õ", "ũ", "ɛ̃", "ɔ̃", "ɑ̃",
    # UCLA / World explicit phonation vowels (creaky V̰ & breathy V̤)
    "a̰", "ḛ", "ḭ", "o̰", "ṵ", "æ̰",
    "a̤", "e̤", "i̤", "o̤", "ṳ", "æ̤",
)

ALIGN_M33_VOCAB_V1_SIZE = len(ALIGN_V2_CORE) + len(MULTILINGUAL_EXT)  # 182

MULTILINGUAL_EXT_V2: Tuple[str, ...] = (
    # English open-rounded (ꟹ U+A7F9) rhotics & postalveolars (separated from unrounded bare ɹ/ʃ/ʒ/tʃ/dʒ)
    "ɹ̠ꟹ", "ɹ̠̊ꟹ", "ʃꟹ", "ʒꟹ", "tʃꟹ", "tʃꟹʰ", "dʒꟹ",
    # Caucasian/World labio-velarized postalveolars
    "ʃʷ", "ʒʷ", "tʃʷ",
    # Mandarin literature apical postalveolars (unrounded apical, separated from English ʃꟹ/tʃꟹʰ)
    "ʃ̺", "tʃ̺", "tʃ̺ʰ",
    # English voiced unreleased, lenis devoiced & retracted alveolar stops
    "b̚", "d̚", "ɡ̚", "b̥", "d̥", "ɡ̥", "t̠", "t̠ʰ", "d̠",
    # Japanese post-coronal fronted /u/ (strictly after s/ts/z)
    "ɯ̟ᵝ", "ɯ̟̥ᵝ",
    # Korean labialized glottal fricative
    "hʷ",
    # Voiceless sonorants (never conflated with voiced or fricative ɬ)
    "m̥", "n̥", "ŋ̊", "l̥", "r̥",
    # High-frequency multilingual palatalized & labialized consonants
    "sʲ", "lʲ", "kʲʰ", "tʲʰ", "tsʲʰ", "dzʲ", "mʷ", "pʷ", "bʷ", "ŋʷ", "qʷ", "χʷ",
    # High-frequency nasalized vowels, syllabic sonorants & pulmonic consonants
    "ɪ̃", "æ̃", "ə̃", "ɐ̃", "œ̃", "n̩", "m̩", "ɫ̩",
    "kp", "ɡb", "ŋm", "sʰ", "ɕʰ", "β̞", "ʡ", "tɬ",
    # UCLA creaky vowels & apical creaky (zero creaky loss on Luchun/Yi/Bo), Slavic zʲ, TIMIT real nasal/lateral release
    "ɤ̰", "ɹ̩̰", "ɔ̰", "ɯ̰", "ṵ̃", "zʲ",
    "tⁿ", "dⁿ", "pⁿ", "bⁿ", "tˡ", "dˡ",
)

ALIGN_M33_VOCAB: Tuple[str, ...] = ALIGN_V2_CORE + MULTILINGUAL_EXT + MULTILINGUAL_EXT_V2
VOCAB_SIZE = len(ALIGN_M33_VOCAB)
assert VOCAB_SIZE <= 255, f"VOCAB_SIZE={VOCAB_SIZE} must fit in uint8!"
assert len(set(ALIGN_M33_VOCAB)) == VOCAB_SIZE, "Duplicate symbol in ALIGN_M33_VOCAB!"
IPA_TO_ID: Dict[str, int] = {sym: idx for idx, sym in enumerate(ALIGN_M33_VOCAB)}
# Also index Unicode NFC forms so non-NFC literals (e.g., ɯ̥̈ᵝ, ḛ/ḭ/ṵ/ṳ -> ḛ/ḭ/ṵ/ṳ) hit O(1) exact match!
_IPA_TO_ID_NFC: Dict[str, int] = {unicodedata.normalize("NFC", sym): idx for idx, sym in enumerate(ALIGN_M33_VOCAB)}

# Non-pulmonic symbols (clicks, implosives, ejectives including stray ASCII apostrophe `'` as in VoxAngeles `col`)
_NON_PULMONIC_CHARS = frozenset("ʘǀǃǂǁɓɗᶑʄɠʛʼ'")
# IMPORTANT: `"x"` is the voiceless velar fricative (ID=22), NEVER a silence token!
_SIL_TOKENS = frozenset({
    "", "sil", "sp", "spn", "pau", "h#", "epi", "nsn", "br", "breath", "noise",
    "<p:>", "<usb>", "<ap>", "<sp>", "ap", "vcl", "pause", "###", "?", "<dist>", "<->",
})

# Single-interval glide+vowel & diphthong complexes -> exact 2-phone split!
_GLIDE_SPLITS: Dict[str, Tuple[str, str]] = {
    "jɐ": ("j", "ɐ"), "ja": ("j", "a"), "jʌ": ("j", "ʌ"), "jo": ("j", "o"), "jo̞": ("j", "o̞"),
    "ju": ("j", "u"), "je": ("j", "e"), "je̞": ("j", "e̞"), "jɛ": ("j", "ɛ"), "ji": ("j", "i"),
    "wɐ": ("w", "ɐ"), "wa": ("w", "a"), "wʌ": ("w", "ʌ"), "we": ("w", "e"), "we̞": ("w", "e̞"),
    "wɛ": ("w", "ɛ"), "wi": ("w", "i"), "wo": ("w", "o"), "ɰi": ("ɰ", "i"),
    "ɥi": ("ɥ", "i"), "ɥe": ("ɥ", "e"), "ɥɛ": ("ɥ", "ɛ"),
    # Common world-language single-interval diphthongs (DoReCo / VoxAngeles)
    "ei": ("e", "i"), "uo": ("u", "o"), "ie": ("i", "e"), "əʊ": ("ə", "ʊ"),
    "ɛɪ": ("ɛ", "ɪ"), "oʉ": ("o", "ʉ"), "ia": ("i", "a"), "əe": ("ə", "e"),
    "ua": ("u", "a"), "eə": ("e", "ə"), "ɨa": ("ɨ", "a"), "ui": ("u", "i"),
    "yø": ("y", "ø"), "ɪə": ("ɪ", "ə"), "ɑi": ("ɑ", "i"), "ɔʊ": ("ɔ", "ʊ"),
}

# Canonical normalization aliases (all keys are tie/length-stripped & NFC-normalized -> zero dead code!)
_RAW_IPA_ALIASES: Dict[str, str] = {
    # ASCII g -> IPA ɡ
    "g": "ɡ", "gʲ": "ɡʲ", "gʷ": "ɡʷ", "gʰ": "ɡʰ", "g̚": "ɡ̚", "g̥": "ɡ̥", "gb": "ɡb",
    # Affricate & retroflex symbol normalization (already tie-stripped!)
    "ʈʂ": "tʂ", "ʈʂʰ": "tʂʰ", "ɖʐ": "dʐ",
    # Apical / syllabic vowels (unify U+0329 below vs U+030D above & Sinological aliases)
    "ɻ̩": "ɻ̍", "ɹ̍": "ɹ̩", "ɹ̟̍": "ɹ̩", "ɿ": "ɹ̩", "ʅ": "ɻ̍",
    # Rhotic & velarized/pharyngealized equivalents
    "ə˞": "ɚ", "lˠ": "ɫ", "l̴": "ɫ", "lˤ": "ɫ",
    "d̴": "dˤ", "s̴": "sˤ", "t̴": "tˤ", "ð̴": "ðˤ", "zˤ": "ðˤ",
    # English open-rounded ꟹ (U+A7F9) equivalence with ̹ (U+0339) and English /r/ ʷ
    "ɹ̠̹": "ɹ̠ꟹ", "ɹ̠̹̊": "ɹ̠̊ꟹ", "ɹ̠ʷ": "ɹ̠ꟹ", "ɹ̠̊ʷ": "ɹ̠̊ꟹ",
    "ʃ̹": "ʃꟹ", "ʒ̹": "ʒꟹ", "tʃ̹": "tʃꟹ", "tʃʰ̹": "tʃꟹʰ", "tʃ̹ʰ": "tʃꟹʰ", "tʃʰꟹ": "tʃꟹʰ", "dʒ̹": "dʒꟹ",
    "tʃʰ̺": "tʃ̺ʰ",
    # Japanese vowel variants (never conflate rounded u̥ with Tokyo unrounded ɯ̥̈ᵝ!)
    "ɯᵝ": "ɯ̈ᵝ", "ɯ̥ᵝ": "ɯ̥̈ᵝ", "ɯ̈": "ɯ",
    "ɯ̟̈ᵝ": "ɯ̟ᵝ", "ɯ̟̥̈ᵝ": "ɯ̟̥ᵝ",
    # Precomposed creaky/breathy vowels & voiceless nasal above/below ring
    "ḛ": "ḛ", "ḭ": "ḭ", "ṵ": "ṵ", "ṳ": "ṳ",
    "n̊": "n̥",
    # Rare secondary normalizations
    "ɾ̃": "ɾ", "l̩": "l", "ŋ̩": "ŋ",
    "n̪": "n", "t̪": "t", "d̪": "d", "l̪": "l", "s̪": "s", "z̪": "z",
    "t̪ʰ": "tʰ", "t̪ˤ": "tˤ", "d̪ˤ": "dˤ", "s̪ˤ": "sˤ", "ð̪ˤ": "ðˤ",
    "dʑʲ": "dʑ", "tɕʲ": "tɕ", "ɕʲ": "ɕ", "ɲʲ": "ɲ",
    "j̊": "ç", "w̥": "ɸ",
}
_IPA_ALIASES: Dict[str, str] = {
    unicodedata.normalize("NFC", k): v for k, v in _RAW_IPA_ALIASES.items()
}


def is_non_pulmonic(sym: str) -> bool:
    s = (sym or "").strip()
    if not s:
        return False
    return any(ch in _NON_PULMONIC_CHARS for ch in s)


def extract_length_flag(raw_sym: str) -> bool:
    """Return True if the raw narrow IPA token carries an explicit long (`ː`) or half-long (`ˑ`) mark."""
    s = (raw_sym or "").strip()
    return ("ː" in s) or ("ˑ" in s)


def _lookup_exact(sym: str) -> Optional[int]:
    if sym in IPA_TO_ID:
        return IPA_TO_ID[sym]
    nfc = unicodedata.normalize("NFC", sym)
    return _IPA_TO_ID_NFC.get(nfc)


def _clean_tie_len(s: str) -> str:
    s = unicodedata.normalize("NFC", canonicalize_affricate_ipa((s or "").strip()))
    for ch in ("͡", "͜", "ː", "ˑ", "ˈ", "ˌ", "\u0361", "\u035c"):
        s = s.replace(ch, "")
    return _IPA_ALIASES.get(s, s)


def split_narrow_token(raw_sym: str) -> List[str]:
    """Return 1 or 2 canonical narrow-IPA tokens (splits single-interval glide+vowel & world diphthongs)."""
    s = _clean_tie_len(raw_sym)
    if s in _GLIDE_SPLITS:
        return list(_GLIDE_SPLITS[s])
    if len(s) >= 2 and s[0] in ("j", "w", "ɥ", "ɰ") and _lookup_exact(s) is None:
        rest = s[1:]
        if normalize_ipa_to_id(rest) is not None:
            return [s[0], rest]
    return [s]


def normalize_ipa_to_id(raw_sym: str, *, lang_hint: int = LANG_AUTO_IPA) -> Optional[int]:
    """Map narrow IPA label directly to canonical ALIGN_M33_VOCAB ID, or None if invalid/non-pulmonic."""
    del lang_hint
    s_orig = unicodedata.normalize("NFC", (raw_sym or "").strip())
    if s_orig.lower() in _SIL_TOKENS or s_orig in _SIL_TOKENS:
        return SIL_ID
    if is_non_pulmonic(s_orig):
        return None

    # 1. Exact narrow match (raw & NFC, before and after tie/length strip + alias)
    hit = _lookup_exact(s_orig)
    if hit is not None:
        return hit
    s_clean = _clean_tie_len(s_orig)
    hit = _lookup_exact(s_clean)
    if hit is not None:
        return hit

    # 2. Check NFD combining form preserving ALL strict narrow diacritics
    nfd = unicodedata.normalize("NFD", s_clean)
    keep_narrow = {
        "ʰ", "ʱ", "͈", "\u0348", "̚", "\u031a", "ʲ", "ᵝ", "ʷ", "ꟹ", "ˤ", "ˠ", "˞", "ⁿ", "ˡ",
        "\u0303", "\u030a", "\u030d", "\u031d", "\u031e", "\u031f", "\u0320",
        "\u0324", "\u0325", "\u0329", "\u0330", "\u0334", "\u0339", "\u033a", "\u0308",
    }
    filt = unicodedata.normalize("NFC", "".join(
        ch for ch in nfd if unicodedata.category(ch) != "Mn" or ch in keep_narrow
    ))
    filt = _IPA_ALIASES.get(filt, filt)
    hit = _lookup_exact(filt)
    if hit is not None:
        return hit

    # 3. Secondary fallback: drop subtle articulatory modifiers while keeping core narrow contrasts
    keep_core = {
        "ʰ", "͈", "\u0348", "̚", "\u031a", "ᵝ", "ꟹ", "ⁿ", "ˡ",
        "\u0303", "\u030a", "\u030d", "\u0324", "\u0325", "\u0329", "\u0330", "\u033a",
    }
    core = unicodedata.normalize("NFC", "".join(
        ch for ch in nfd if unicodedata.category(ch) != "Mn" or ch in keep_core
    ))
    core = _IPA_ALIASES.get(core, core)
    hit = _lookup_exact(core)
    if hit is not None:
        return hit

    # 4. Last safe fallback: base IPA letter (only if genuine single-phone IPA symbol)
    base_only = unicodedata.normalize("NFC", "".join(
        ch for ch in nfd if unicodedata.category(ch) != "Mn" and ch not in "ʲʷꟹˤˠʱᵝ"
    ))
    base_only = _IPA_ALIASES.get(base_only, base_only)
    hit = _lookup_exact(base_only)
    if hit is not None:
        return hit
    return None


def build_vocab_feat32_matrix() -> np.ndarray:
    """Compute exact (VOCAB_SIZE, 32) float32 feature table directly from `phonetics.py` (single source of truth)."""
    mat = np.zeros((VOCAB_SIZE, 32), dtype=np.float32)
    for idx, sym in enumerate(ALIGN_M33_VOCAB):
        if idx == BLANK_ID:
            continue
        vec, ok = ipa_to_phon_features_32_checked(sym)
        if not ok:
            raise ValueError(f"ALIGN_M33_VOCAB[{idx}]={sym!r} failed ipa_to_phon_features_32_checked()")
        mat[idx] = np.clip(np.asarray(vec, dtype=np.float32)[:32], -1.0, 1.0)
    return mat.astype(np.float32)


if __name__ == "__main__":
    m = build_vocab_feat32_matrix()
    nonzero = int((m[2:].sum(axis=1) > 0.1).sum())
    print(f"ALIGN_M33_VOCAB={VOCAB_SIZE} (v1={ALIGN_M33_VOCAB_V1_SIZE}) | nonzero 32d rows={nonzero}/{VOCAB_SIZE-2} | langs={NUM_LANGS}")
    for sample in ("x", "ɻ̩", "ɻ̍", "ʈ͡ʂʰ", "ɹ̠ꟹ", "ɹ̠̹", "ʃꟹ", "ʃ", "ʃ̺", "tʃꟹʰ", "ɯ̟ᵝ", "ɯ̥̈ᵝ", "p͈", "hʷ", "k'", "ǃ"):
        toks = split_narrow_token(sample)
        print(f"  {sample!r:6s} -> split={toks} -> ids={[normalize_ipa_to_id(t) for t in toks]}")
