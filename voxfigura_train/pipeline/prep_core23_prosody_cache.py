"""Core 2.3 Phase 1A (`T5_v23`): Isolated Zero-Leakage Clean Prosody Cache Builder (`p5`).

Builds `${VOXFIGURA_DATA_ROOT}/core23_clean_cache\core23_text2prosody_cache.pt` (version
`"core23_prosody_p5_v1"`) strictly read-only from external corpora without modifying
`core22_clean_cache` or `${VOXFIGURA_DATA_ROOT}`.

Upgrades over Core 2.2 (`p4`):
  1. Strips unconditioned emotional Expresso styles (`sad / happy / confused / emphasis / essentials`)
     from BOTH `en` (`v4`) and `en_m33_dur` (`align_m33`) training buckets, keeping clean neutral/clear
     reading (`timit + librispeech + expresso_default + expresso_enunciated`). Retains both
     `val["en_clean"]` and full Core 2.2 `val["en"]` (`en_all`) for apples-to-apples benchmarking.
  2. Eliminates `brk_minor` (`pos_struct[:, 8]`) <-> `pause_flag` leakage on multilingual shard data
     (`ja / ko / ar / fa / world / zh_m33_dur / en_m33_dur`): internal pauses keep clean unpunctuated
     `brk_minor = 0.0, punct_id = 0` in cache (trainer dynamically samples punctuated commas).
  3. Recovers genuine Japanese `is_long` (`pos_struct[:, 0]`) from HTS merged identical consecutive
     vowels (`o+o`, `e+e`, `a+a`, `i+i`, `u+u`) and geminate fricatives (`is_long_arr[a:b].any()`),
     raising JA `is_long` coverage from `0.001%` to real ~5–8%.
  4. Harvests genuine non-English interrogative `?` (`PUNCT_QUESTION = 3`) stamped on last two
     syllables (matching `engine/prosody_timeline.py:795-798`):
       - JSUT/JVS HTS final-phrase `/F:...#1_` rising questions (~230+ utts, verified +4.85 st lift)
       - AISHELL-3 sentence-final `吗` yes-no questions (~135+ utts, verified +1.28 st lift)
  5. Synthesizes genuine multi-clause Korean (`seoul_ko`) samples by splicing consecutive same-stem
     same-speaker utterances with real acoustic inter-utterance pause gaps in `[80, 900] ms`, giving
     Korean true `pause_flag = 1` & `log_pause` supervision (plus separate `val["ko_spliced"]`,
     leaving `val["ko"]` 100% untouched for apples-to-apples Core 2.2 comparison).
  6. Stores real Korean `pWord`-level `(sw_pos_word, log_w_word)` alongside Core 2.2 alternating
     `(r_s % 2, log(2)/log(8))` so `v3.1` trains robustly for both live runtime modes.
  7. Enforces full Core 2.2 Max-Union blacklist, zero `U+0348` fortis IDs, zero JA prompt overlap,
     and zero cross-bucket speaker/UID leakage.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import gzip
import io
import json
import math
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
import unicodedata
from uuid import uuid4
import zipfile

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent
REPO_ROOT = ROOT.parents[1]
ENGINE_DIR = REPO_ROOT / "engine"
ENGINE_SRC = ENGINE_DIR / "model_bundle" / "src"
sys.path[:] = [
    p_entry for p_entry in sys.path
    if not ("__legacy_external_train_dir__" in p_entry.lower() and "src" in p_entry.lower())
]

for p_str in reversed((str(ENGINE_SRC), str(ROOT), str(ENGINE_DIR))):
    if Path(p_str).is_dir():
        while p_str in sys.path:
            sys.path.remove(p_str)
        sys.path.insert(0, p_str)

from vox2align_m33_vocab import (  # noqa: E402
    ALIGN_M33_VOCAB,
    LANG_AR as AL_AR,
    LANG_EN as AL_EN,
    LANG_FA as AL_FA,
    LANG_JA as AL_JA,
    LANG_KO as AL_KO,
    LANG_WORLD as AL_WORLD,
    LANG_ZH as AL_ZH,
    SIL_ID,
    VOCAB_SIZE,
    build_vocab_feat32_matrix,
)

for p_str in reversed((str(ENGINE_SRC), str(ROOT), str(ENGINE_DIR))):
    if Path(p_str).is_dir():
        while p_str in sys.path:
            sys.path.remove(p_str)
        sys.path.insert(0, p_str)

_FORBIDDEN_MODULES = (
    "verify_m33_native",
    "prep_core2_strict_cache",
    "prep_core21_clean_cache",
    "train_text2prosody_m33",
)


def assert_clean_isolation() -> None:
    for mod in _FORBIDDEN_MODULES:
        if mod in sys.modules:
            raise RuntimeError(f"{mod} must NEVER be imported by prep_core23_prosody_cache.py")
    for p_entry in sys.path:
        if "__legacy_external_train_dir__" in p_entry.lower() and "src" in p_entry.lower():
            raise RuntimeError(f"Forbidden external src path on sys.path: {p_entry}")


assert_clean_isolation()

CORPUS_ROOT = Path(os.environ.get("M33_CORPUS_ROOT", os.environ.get("VOXFIGURA_DATA_ROOT", "data")))
MULTI_ROOT = Path(os.environ.get("VOXFIGURA_MULTILANG_CORPUS_ROOT", "data/external_corpora"))
PROSODY_V4_PT = Path(os.environ.get("VOXFIGURA_DATA_ROOT", "data")) / "prosody_zh_en" / "prosody_dataset_v4_32d.pt"
AISHELL3_META_JSONL = Path(os.environ.get("VOXFIGURA_DATA_ROOT", "data")) / "prosody_zh_en" / "aishell3_selected_meta.jsonl"
ALIGN_MANIFEST = CORPUS_ROOT / "vox2align_m33_shards_v2_strict" / "manifest_align_m33.json"
RELABELS_PT = CORPUS_ROOT / "core22_clean_cache" / "core22_t1_soft_relabels.pt"
KO_SEG_TSV_GZ = CORPUS_ROOT / "strict_narrow_clean_v1" / "segments" / "ko_seoul_clean.tsv.gz"
SEOUL_LABEL_TGZ = MULTI_ROOT / "Seoul_Corpus" / "label.tgz"
JSUT_LABEL_ZIP = MULTI_ROOT / "JSUT" / "jsut-label.zip"
JVS_ZIP = MULTI_ROOT / "JVS" / "jvs_ver1.zip"

CACHE_VERSION = "core23_prosody_p5_v1"
DEFAULT_CACHE_PATH = CORPUS_ROOT / "core23_clean_cache" / "core23_text2prosody_cache.pt"

# Feature & token constants (100% drop-in identical to Core 2.2)
LANG_SIL = 0
LANG_ZH = 1
LANG_EN = 2
LANG_IPA = 3
LANG_JA = 4
LANG_KO = 5
LANG_AR = 6
LANG_FA = 7
NUM_LANGS = 8
PROSODY_LANG_NAMES = ("sil", "zh", "en", "ipa", "ja", "ko", "ar", "fa")

TONE_NONE = 0
TONE_ZH_1 = 1
TONE_ZH_2 = 2
TONE_ZH_3 = 3
TONE_ZH_4 = 4
TONE_ZH_5 = 5
TONE_ZH_HALF3 = 6
STRESS_EN_1 = 7
STRESS_EN_2 = 8
STRESS_EN_0 = 9
TONE_JA_L = 10
TONE_JA_H = 11
TONE_JA_FALL = 12
TONE_UNIV_H = 13
TONE_UNIV_M = 14
TONE_UNIV_L = 15
NUM_TONE_STRESS = 16

PUNCT_NONE = 0
PUNCT_COMMA = 1
PUNCT_PERIOD = 2
PUNCT_QUESTION = 3
PUNCT_EXCLAIM = 4
NUM_PUNCTS = 5

ROLE_NORMAL = 0
ROLE_CLOSURE = 1
ROLE_RELEASE = 2
ROLE_SIL = 3
NUM_ROLES = 4

PHON_FEAT_DIM = 32
POS_STRUCT_DIM = 10
DUR_REF_MS = 80.0
PAUSE_REF_MS = 120.0
ST_CLAMP_MIN = -14.0
ST_CLAMP_MAX = 16.0

_EN_CLEAN_SOURCES = frozenset({"timit", "librispeech_gpu", "expresso_default", "expresso_enunciated"})
_KO_AP_HIGH_ONSETS = frozenset({"pp", "tt", "kk", "ss", "cc", "ph", "th", "kh", "ch", "hh", "s0"})

_BLIND_FORBIDDEN_SUBSTRS = (
    "user_ref_ipa", "user_ref", "voxangeles", "gtsinger", "vocalset",
    "m4singer", "m4_opencpop", "opencpop", "usctimit", "usc_timit",
    "usc_mri", "timit_ema", "reference_library", "demo_zh_spka", "demo_zh_spkb", "demo_en",
)
_FORBIDDEN_TRAIN_PATTERNS = (
    re.compile(r"(?:^|[:_])ex04(?:$|[:_])", re.IGNORECASE),
    re.compile(r"(?:^|[:_])timit_test(?:$|[:_])", re.IGNORECASE),
    re.compile(r"(?:^|[:_])webedit_(?:f11|m04)(?:$|[:_])", re.IGNORECASE),
    re.compile(r"(?:^|[:_])ong_lip_tracking_data_\d+_zhy(?:$|[:_])", re.IGNORECASE),
    re.compile(r"(?:^|[:_])resi1247(?:$|[:_])", re.IGNORECASE),
    re.compile(r"jvs(?:08[6-9]|09\d|100)", re.IGNORECASE),
    re.compile(r"(?:^|[:_])s(?:3[7-9]|40)(?!\d)", re.IGNORECASE),
)
_JA_PROMPT_RE = re.compile(
    r"(BASIC5000_\d+|VOICEACTRESS100_\d+|repeat500_\d+|travel1000_\d+|onomatopee300_\d+)",
    re.IGNORECASE,
)
_JA_VAL_SPK_RE = re.compile(r"jvs(?:08[6-9]|09\d|100)", re.IGNORECASE)
_HELD_OUT_JA_P100 = frozenset({f"voiceactress100_{k:03d}" for k in range(81, 101)})
_WEBEDIT_SPK_RE = re.compile(r"webedit_t\d+_webedit_([fm]\d+)_", re.IGNORECASE)
_ONG_SPK_RE = re.compile(r"ong_lip_tracking_data_\d+_([a-z]+)_audio", re.IGNORECASE)
_AISHELL3_SPK_RE = re.compile(r"(ssb\d{4})", re.IGNORECASE)
_TIMIT_SPK_RE = re.compile(r"dr\d+_([a-z0-9]+)_", re.IGNORECASE)
_RE_HTS_A = re.compile(r"/A:(-?\d+|xx)\+(\d+|xx)\+(\d+|xx)/")
_RE_HTS_F_Q = re.compile(r"/F:[^#]+#(\d+)_")
_RE_HTS_PH = re.compile(r"-([^+]+)\+")
_TG_NUM_RE = re.compile(r"=\s*([+-]?\d+(?:\.\d+)?(?:e[+-]?\d+)?)", re.IGNORECASE)
_TG_TXT_RE = re.compile(r'text\s*=\s*"(.*)"')


def atomic_torch_save(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.parent / f".{path.name}.{os.getpid()}.{uuid4().hex[:8]}.tmp"
    try:
        torch.save(payload, str(tmp), pickle_protocol=4)
        for attempt in range(30):
            try:
                os.replace(tmp, path)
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


def _build_fortis_lut_and_set() -> tuple[np.ndarray, set[int]]:
    lut = np.arange(VOCAB_SIZE, dtype=np.int32)
    fset: set[int] = set()
    s2i = {s: i for i, s in enumerate(ALIGN_M33_VOCAB)}
    for pid, sym in enumerate(ALIGN_M33_VOCAB):
        if "\u0348" in sym:
            fset.add(pid)
            stripped = unicodedata.normalize(
                "NFC", "".join(ch for ch in unicodedata.normalize("NFD", sym) if ch != "\u0348")
            )
            if stripped in s2i:
                lut[pid] = int(s2i[stripped])
            else:
                raise RuntimeError(f"Missing lenis target for fortis {sym!r} ({stripped!r})")
    return lut, fset


def _canonical_spk_id(spk_raw: str, uid_raw: str, source: str) -> str:
    m_w = _WEBEDIT_SPK_RE.search(uid_raw)
    if m_w:
        return f"webedit:{m_w.group(1).lower()}"
    m_o = _ONG_SPK_RE.search(uid_raw)
    if m_o:
        return f"ong_iong:{m_o.group(1).lower()}"
    m_a = _AISHELL3_SPK_RE.search(uid_raw) or _AISHELL3_SPK_RE.search(spk_raw)
    if m_a:
        return f"aishell3:{m_a.group(1).lower()}"
    src_l = source.lower()
    uid_l = uid_raw.lower()
    s_l = spk_raw.strip().lower()
    if "timit" in src_l or "timit" in uid_l:
        m_t = _TIMIT_SPK_RE.search(uid_raw) or _TIMIT_SPK_RE.search(spk_raw)
        if m_t:
            return f"timit:{m_t.group(1).lower()}"
        if s_l:
            return f"timit:{s_l}"
    if s_l:
        return s_l
    return f"{source}:{uid_raw[:16]}".lower()


def _is_forbidden_text(s: str) -> bool:
    sl = s.lower()
    return any(sub in sl for sub in _BLIND_FORBIDDEN_SUBSTRS)


def _is_forbidden_train_identity(uid: str, spk: str, src: str) -> bool:
    if _is_forbidden_text(uid) or _is_forbidden_text(spk) or _is_forbidden_text(src):
        return True
    for pat in _FORBIDDEN_TRAIN_PATTERNS:
        if pat.search(uid) or (spk and pat.search(spk)):
            return True
    return False


def _is_clean_en_m33_utt(src: str, uid: str) -> bool:
    """Allow timit/librispeech + ONLY neutral/enunciated Expresso in `en_m33_dur`."""
    if src.lower() != "expresso":
        return True
    u = uid.lower()
    if "_essentials_" in u:
        return False
    return ("_default_" in u) or ("_enunciated_" in u)


def _load_aishell3_ma_question_uids() -> set[str]:
    """Load verified Mandarin sentence-final `吗` yes-no question UIDs from AISHELL-3 meta."""
    out: set[str] = set()
    if not AISHELL3_META_JSONL.is_file():
        return out
    with open(AISHELL3_META_JSONL, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            r = json.loads(line)
            hz = str(r.get("hanzi_raw", "")).strip().rstrip("$% ")
            if hz.endswith("吗"):
                uid = str(r.get("utt_id", "")).strip()
                if uid:
                    out.add(uid)
    return out


def _stamp_last_two_syllables_punct(
    punct_arr: np.ndarray,
    pos_struct: np.ndarray,
    utt_punct: int,
) -> np.ndarray:
    """Stamp `?` or `!` onto the last two syllables, matching `engine/prosody_timeline.py:795-798`."""
    L = len(punct_arr)
    if L == 0:
        return punct_arr
    out = punct_arr.copy()
    # Recover distinct syllable ranks monotonically from pos_struct[:, 5] (u_pos)
    u_pos = pos_struct[:, 5]
    # Group identical u_pos within tolerance 1e-4
    syl_ids = np.zeros(L, dtype=np.int32)
    cur = 0
    for i in range(1, L):
        if abs(float(u_pos[i]) - float(u_pos[i - 1])) > 1e-4:
            cur += 1
        syl_ids[i] = cur
    last_s = int(syl_ids[-1])
    for i in range(L):
        if (last_s - int(syl_ids[i])) <= 1:
            out[i] = utt_punct
    return out


# ---------------------------------------------------------------------------
# Japanese HTS accent + merged long-vowel / geminate + interrogative `/F:...#1_`
# ---------------------------------------------------------------------------
_JA_HTS_EXACT: dict[str, frozenset[str]] = {
    "a": frozenset({"ä", "a", "ḁ̈"}),
    "A": frozenset({"ä", "a", "ḁ̈"}),
    "i": frozenset({"i", "i̥"}),
    "I": frozenset({"i", "i̥"}),
    "u": frozenset({"ɯ̈ᵝ", "ɯ̟ᵝ", "ɯ̥̈ᵝ", "ɯ̟̥ᵝ", "u"}),
    "U": frozenset({"ɯ̈ᵝ", "ɯ̟ᵝ", "ɯ̥̈ᵝ", "ɯ̟̥ᵝ", "u"}),
    "e": frozenset({"e̞", "e"}),
    "E": frozenset({"e̞", "e"}),
    "o": frozenset({"o̞", "o", "o̞̥"}),
    "O": frozenset({"o̞", "o", "o̞̥"}),
    "k": frozenset({"k", "kʲ", "k̚"}),
    "ky": frozenset({"kʲ", "k"}),
    "g": frozenset({"ɡ", "ɡʲ", "ŋ"}),
    "gy": frozenset({"ɡʲ", "ɡ", "ŋ"}),
    "s": frozenset({"s"}),
    "sh": frozenset({"ɕ"}),
    "z": frozenset({"z", "dz"}),
    "j": frozenset({"ʑ", "dʑ"}),
    "t": frozenset({"t", "t̚"}),
    "ty": frozenset({"t", "tʲ", "tɕ"}),
    "ts": frozenset({"ts"}),
    "ch": frozenset({"tɕ"}),
    "d": frozenset({"d"}),
    "dy": frozenset({"d", "dʲ", "dʑ", "ʑ"}),
    "n": frozenset({"n", "ɲ"}),
    "ny": frozenset({"ɲ", "n"}),
    "h": frozenset({"h", "ç"}),
    "hy": frozenset({"ç", "h"}),
    "f": frozenset({"ɸ", "ɸʲ"}),
    "b": frozenset({"b", "bʲ"}),
    "by": frozenset({"bʲ", "b"}),
    "p": frozenset({"p", "pʲ", "p̚"}),
    "py": frozenset({"pʲ", "p"}),
    "m": frozenset({"m", "mʲ"}),
    "my": frozenset({"mʲ", "m"}),
    "r": frozenset({"ɾ", "ɾʲ"}),
    "ry": frozenset({"ɾʲ", "ɾ"}),
    "y": frozenset({"j"}),
    "w": frozenset({"ɰᵝ"}),
    "v": frozenset({"v", "b"}),
    "N": frozenset({"ɰ̃", "ɴ", "ŋ", "n", "ɲ", "m"}),
    "cl": frozenset({"t̚", "k̚", "p̚"}),
}
_JA_HTS_VOWELS = frozenset({"a", "A", "i", "I", "u", "U", "e", "E", "o", "O"})
_JA_IPA_VOWELS = frozenset({"ä", "a", "ḁ̈", "i", "i̥", "ɯ̈ᵝ", "ɯ̟ᵝ", "ɯ̥̈ᵝ", "ɯ̟̥ᵝ", "u", "e̞", "e", "o̞", "o", "o̞̥"})


def _parse_ja_hts_phones(lab_text: str) -> tuple[list[tuple[str, int]], bool]:
    """Return `(hts_seq, is_final_question)` where `is_final_question` checks `/F:...#1_` on the final phone."""
    seq: list[tuple[str, int]] = []
    last_is_q = False
    for line in lab_text.splitlines():
        parts = line.strip().split()
        if len(parts) < 3:
            continue
        lbl = parts[2]
        mp = _RE_HTS_PH.search(lbl)
        if not mp:
            continue
        ph = mp.group(1)
        if ph in ("sil", "pau"):
            continue
        tid = TONE_NONE
        ma = _RE_HTS_A.search(lbl)
        if ma and ma.group(1) != "xx" and ma.group(2) != "xx":
            a1, a2 = int(ma.group(1)), int(ma.group(2))
            if a1 == 0:
                tid = TONE_JA_FALL
            elif a1 < 0:
                tid = TONE_JA_L if a2 == 1 else TONE_JA_H
            else:
                tid = TONE_JA_L
        mf = _RE_HTS_F_Q.search(lbl)
        last_is_q = bool(mf and mf.group(1) == "1")
        seq.append((ph, tid))
    return seq, last_is_q


def _build_ja_hts_accent_lookup() -> dict[str, tuple[list[tuple[str, int]], bool]]:
    t0 = time.perf_counter()
    lut: dict[str, tuple[list[tuple[str, int]], bool]] = {}
    q_cnt = 0
    if JSUT_LABEL_ZIP.is_file():
        with zipfile.ZipFile(JSUT_LABEL_ZIP, "r") as zf:
            for n in zf.namelist():
                if n.endswith(".lab") and "basic5000" in n:
                    uid = Path(n).stem
                    seq, is_q = _parse_ja_hts_phones(zf.read(n).decode("utf-8", errors="replace"))
                    lut[f"jsut_ja_{uid}"] = (seq, is_q)
                    if is_q:
                        q_cnt += 1
    if JVS_ZIP.is_file():
        with zipfile.ZipFile(JVS_ZIP, "r") as zf:
            for n in zf.namelist():
                if n.endswith(".lab") and "/lab/ful/" in n:
                    parts = n.split("/")
                    if len(parts) >= 5:
                        spk, subset, stem = parts[1], parts[2], Path(n).stem
                        if "whisper" in subset or "falset" in subset:
                            continue
                        seq, is_q = _parse_ja_hts_phones(zf.read(n).decode("utf-8", errors="replace"))
                        lut[f"jvs_ja_{spk}_{subset}_{stem}"] = (seq, is_q)
                        if is_q:
                            q_cnt += 1
    print(
        f"[P5_v23] Parsed {len(lut)} JA HTS files (final_q={q_cnt}) in {time.perf_counter()-t0:.1f}s",
        flush=True,
    )
    return lut


def _align_ja_hts_phones(
    shard_pids: list[int],
    hts_seq: list[tuple[str, int]] | None,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Semi-global DP aligning shard IPA runs onto full-utterance HTS phones.

    Also returns `is_long_hts` (`float32[L]`) flagging merged consecutive identical HTS vowels
    (`o+o`, `e+e`, `a+a`, `i+i`, `u+u`) and `cl`-absorbed geminate fricatives (`s`, `ɕ`).
    """
    L = len(shard_pids)
    if L == 0 or not hts_seq:
        return np.zeros(L, dtype=np.int64), np.zeros(L, dtype=np.float32), 0.0
    M = len(hts_seq)
    shard_syms = [ALIGN_M33_VOCAB[int(p)] for p in shard_pids]
    dp = np.full((L + 1, M + 1), -1e9, dtype=np.float32)
    bt = np.zeros((L + 1, M + 1), dtype=np.int8)  # 1=diag, 2=skip_H, 3=skip_S
    dp[0, :] = 0.0
    for i in range(1, L + 1):
        s = shard_syms[i - 1]
        s_is_v = s in _JA_IPA_VOWELS
        for j in range(1, M + 1):
            hp = hts_seq[j - 1][0]
            if s in _JA_HTS_EXACT.get(hp, ()):
                sc = 3.0 if hp not in ("N", "cl") else 2.5
            elif s_is_v and hp in _JA_HTS_VOWELS:
                sc = -1.0
            else:
                sc = -3.0
            best_v = dp[i - 1, j - 1] + sc
            best_op = 1
            if j >= 2 and hp.lower() == hts_seq[j - 2][0].lower() and hp in _JA_HTS_VOWELS:
                gap_h = -0.1
            elif hp in ("cl", "N"):
                gap_h = -0.4
            else:
                gap_h = -2.0
            v_left = dp[i, j - 1] + gap_h
            if v_left > best_v:
                best_v = v_left
                best_op = 2
            v_up = dp[i - 1, j] - 2.0
            if v_up > best_v:
                best_v = v_up
                best_op = 3
            dp[i, j] = best_v
            bt[i, j] = best_op

    j = int(np.argmax(dp[L, :]))
    i = L
    tones = np.zeros(L, dtype=np.int64)
    is_long_hts = np.zeros(L, dtype=np.float32)
    matched = 0
    skipped_vow_ph = ""
    skipped_vow_tid = 0
    last_matched_i = -1
    last_matched_hp = ""
    while i > 0:
        op = int(bt[i, j])
        if op == 1 and j > 0:
            hp, tid = hts_seq[j - 1]
            if skipped_vow_ph and hp in _JA_HTS_VOWELS and hp.lower() == skipped_vow_ph.lower():
                # Two adjacent identical HTS vowels merged into one shard IPA run -> true Japanese long vowel!
                is_long_hts[i - 1] = 1.0
                if skipped_vow_tid == TONE_JA_FALL:
                    tid = TONE_JA_FALL
            if shard_syms[i - 1] in _JA_HTS_EXACT.get(hp, ()):
                matched += 1
            tones[i - 1] = tid
            last_matched_i = i - 1
            last_matched_hp = hp
            skipped_vow_ph = ""
            skipped_vow_tid = 0
            i -= 1
            j -= 1
        elif op == 2 and j > 0:
            hp, tid = hts_seq[j - 1]
            if hp in _JA_HTS_VOWELS:
                skipped_vow_ph = hp
                skipped_vow_tid = tid
            elif hp == "cl" and last_matched_i >= 0 and last_matched_hp in ("s", "sh"):
                # In forward order `cl` precedes `s`/`sh`, so in backward traversal `cl` follows `last_matched_hp`
                is_long_hts[last_matched_i] = 1.0
                skipped_vow_ph = ""
                skipped_vow_tid = 0
            else:
                skipped_vow_ph = ""
                skipped_vow_tid = 0
            j -= 1
        else:
            skipped_vow_ph = ""
            skipped_vow_tid = 0
            last_matched_i = -1
            last_matched_hp = ""
            i -= 1

    match_ratio = float(matched) / float(max(1, L))
    if match_ratio < 0.70:
        return np.zeros(L, dtype=np.int64), np.zeros(L, dtype=np.float32), match_ratio
    return tones, is_long_hts, match_ratio


# ---------------------------------------------------------------------------
# Seoul Korean pWord AP + Timestamps for Real Inter-Utterance Pause Splicing
# ---------------------------------------------------------------------------
def _parse_utf16_textgrid_tier_by_index(text: str, target_tier_idx: int) -> list[tuple[float, float, str]]:
    marker = f"item [{target_tier_idx}]:"
    pos = text.find(marker)
    if pos < 0:
        return []
    nxt_marker = f"item [{target_tier_idx + 1}]:"
    end_pos = text.find(nxt_marker, pos + len(marker))
    block = text[pos:] if end_pos < 0 else text[pos:end_pos]
    intervals: list[tuple[float, float, str]] = []
    xmin = xmax = None
    for raw_ln in block.splitlines():
        s = raw_ln.strip()
        if s.startswith("xmin ="):
            m = _TG_NUM_RE.search(s)
            if m:
                xmin = float(m.group(1))
        elif s.startswith("xmax ="):
            m = _TG_NUM_RE.search(s)
            if m:
                xmax = float(m.group(1))
        elif s.startswith("text ="):
            m = _TG_TXT_RE.search(s)
            if m and xmin is not None and xmax is not None:
                intervals.append((xmin, xmax, m.group(1).strip()))
            xmin = xmax = None
    return intervals


def _is_seoul_roman_high_onset(roman_pword: str) -> bool:
    s = roman_pword.strip().lower()
    if not s or s.startswith("<"):
        return False
    first_syl = s.split("-")[0].strip()
    return len(first_syl) >= 2 and first_syl[:2] in _KO_AP_HIGH_ONSETS


def _load_seoul_pword_and_spans(
    fortis_lut: np.ndarray,
) -> tuple[dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]], dict[str, tuple[float, float]]]:
    """Return `(pword_map, utt_time_spans)` from Seoul TextGrids + `ko_seoul_clean.tsv.gz`."""
    t0 = time.perf_counter()
    if not (SEOUL_LABEL_TGZ.is_file() and KO_SEG_TSV_GZ.is_file()):
        raise FileNotFoundError(f"Missing Seoul Corpus files: {SEOUL_LABEL_TGZ} / {KO_SEG_TSV_GZ}")

    tg_ap_by_stem: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    with tarfile.open(SEOUL_LABEL_TGZ, "r:gz") as tf:
        inner = None
        for m in tf:
            if m.isfile() and m.name.endswith("label-TextGrid.zip"):
                inner = tf.extractfile(m).read()
                break
        if inner is None:
            raise RuntimeError(f"label-TextGrid.zip missing inside {SEOUL_LABEL_TGZ}")
    with zipfile.ZipFile(io.BytesIO(inner)) as zf:
        for name in zf.namelist():
            bname = Path(name).name
            if name.startswith("__MACOSX/") or bname.startswith("._") or not bname.lower().endswith(".textgrid"):
                continue
            stem = Path(bname).stem
            txt = zf.read(name).decode("utf-16", errors="strict")
            if 'Object class = "TextGrid"' not in txt[:300]:
                raise RuntimeError(f"Unexpected TextGrid header in {name}")
            iv2 = _parse_utf16_textgrid_tier_by_index(txt, 2)
            iv3 = _parse_utf16_textgrid_tier_by_index(txt, 3)
            if not iv2:
                continue
            xs, xe, hi = [], [], []
            r_idx = 0
            for idx_k, (a2, b2, t2) in enumerate(iv2):
                t2_s = t2.strip()
                if not t2_s or t2_s.startswith("<"):
                    continue
                rom = ""
                if idx_k < len(iv3) and abs(iv3[idx_k][0] - a2) <= 0.02 and abs(iv3[idx_k][1] - b2) <= 0.02:
                    rom = iv3[idx_k][2]
                else:
                    mid2 = 0.5 * (a2 + b2)
                    while r_idx + 1 < len(iv3) and iv3[r_idx][1] < mid2:
                        r_idx += 1
                    if r_idx < len(iv3) and iv3[r_idx][0] - 0.02 <= mid2 <= iv3[r_idx][1] + 0.02:
                        rom = iv3[r_idx][2]
                xs.append(a2)
                xe.append(b2)
                hi.append(1 if _is_seoul_roman_high_onset(rom) else 0)
            if xs:
                tg_ap_by_stem[stem] = (
                    np.asarray(xs, dtype=np.float64),
                    np.asarray(xe, dtype=np.float64),
                    np.asarray(hi, dtype=np.int8),
                )
    del inner

    by_utt: dict[str, list[tuple[float, float, int]]] = defaultdict(list)
    utt_spans: dict[str, list[float]] = {}
    with gzip.open(KO_SEG_TSV_GZ, "rt", encoding="utf-8") as gf:
        hdr = gf.readline().rstrip("\n").split("\t")
        ci_uid = hdr.index("utterance_id")
        ci_s = hdr.index("start_s")
        ci_e = hdr.index("end_s")
        ci_vids = hdr.index("vocab_ids")
        for line in gf:
            cols = line.rstrip("\n").split("\t")
            if len(cols) <= ci_vids:
                continue
            uid = cols[ci_uid]
            stem = uid.split("#", 1)[0]
            if stem not in tg_ap_by_stem:
                continue
            st = float(cols[ci_s])
            en = float(cols[ci_e])
            sp_entry = utt_spans.get(uid)
            if sp_entry is None:
                utt_spans[uid] = [st, en]
            else:
                if st < sp_entry[0]:
                    sp_entry[0] = st
                if en > sp_entry[1]:
                    sp_entry[1] = en
            for v_str in re.split(r"[,\s]+", cols[ci_vids].strip()):
                if not v_str:
                    continue
                vi = int(v_str)
                if 2 <= vi < VOCAB_SIZE:
                    by_utt[uid].append((st, en, int(fortis_lut[vi])))

    out: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    for uid, rows in by_utt.items():
        stem = uid.split("#", 1)[0]
        xs, xe, hi = tg_ap_by_stem[stem]
        n = len(rows)
        pids = np.empty(n, dtype=np.int32)
        ap_ids = np.full(n, -1, dtype=np.int32)
        ap_hi = np.zeros(n, dtype=np.int8)
        for i, (st, en, pid) in enumerate(rows):
            pids[i] = pid
            mid = 0.5 * (st + en)
            j = int(np.searchsorted(xs, mid, side="right")) - 1
            if 0 <= j < len(xs) and xs[j] - 0.015 <= mid <= xe[j] + 0.015:
                ap_ids[i] = j
                ap_hi[i] = hi[j]
            elif j + 1 < len(xs) and xs[j + 1] - 0.015 <= mid <= xe[j + 1] + 0.015:
                ap_ids[i] = j + 1
                ap_hi[i] = hi[j + 1]
        out[uid] = (pids, ap_ids, ap_hi)

    spans_tuple = {u: (v[0], v[1]) for u, v in utt_spans.items()}
    print(
        f"[P5_v23] Loaded Seoul pWord map + spans: {len(tg_ap_by_stem)} TGs, {len(out)} utts in {time.perf_counter()-t0:.1f}s",
        flush=True,
    )
    return out, spans_tuple


def _align_seoul_phones_to_ap(
    shard_pids: list[int],
    pword_entry: tuple[np.ndarray, np.ndarray, np.ndarray] | None,
) -> tuple[np.ndarray, np.ndarray]:
    L = len(shard_pids)
    if pword_entry is None or L == 0:
        return np.full(L, -1, dtype=np.int32), np.zeros(L, dtype=np.int8)
    t_pids, t_aps, t_hi = pword_entry
    M = len(t_pids)
    if M == 0:
        return np.full(L, -1, dtype=np.int32), np.zeros(L, dtype=np.int8)
    if M == L:
        return t_aps.copy(), t_hi.copy()
    s_arr = np.asarray(shard_pids, dtype=np.int32)
    if M > L:
        for off in range(M - L + 1):
            if np.array_equal(t_pids[off : off + L], s_arr):
                return t_aps[off : off + L].copy(), t_hi[off : off + L].copy()
    out_ap = np.full(L, -1, dtype=np.int32)
    out_hi = np.zeros(L, dtype=np.int8)
    j = 0
    for i, sp in enumerate(shard_pids):
        found = -1
        for k in range(j, min(M, j + 5)):
            if int(t_pids[k]) == int(sp):
                found = k
                break
        if found >= 0:
            out_ap[i] = t_aps[found]
            out_hi[i] = t_hi[found]
            j = found + 1
        elif j < M:
            out_ap[i] = t_aps[min(j, M - 1)]
            out_hi[i] = t_hi[min(j, M - 1)]
            j += 1
    return out_ap, out_hi


def _assign_seoul_thlh_and_word_pos(
    syl_ids: np.ndarray,
    phone_ap_ids: np.ndarray,
    phone_ap_hi: np.ndarray,
    n_syls: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, bool]:
    """Assign Jun (1993/2000) Seoul AP THLH tones, AP breaks, and real pWord `(sw_pos_w, log_w_w)`."""
    L = len(syl_ids)
    tone_arr = np.zeros(L, dtype=np.int64)
    ap_breaks = np.zeros(n_syls, dtype=bool)
    sw_pos_w = np.full(L, 0.5, dtype=np.float32)
    log_w_w = np.zeros(L, dtype=np.float32)
    syl_ap: list[int] = [-1] * n_syls
    syl_hi: list[int] = [0] * n_syls
    for i in range(L):
        si = int(syl_ids[i])
        if phone_ap_ids[i] >= 0 and syl_ap[si] < 0:
            syl_ap[si] = int(phone_ap_ids[i])
            syl_hi[si] = int(phone_ap_hi[i])

    valid_syls = sum(1 for a in syl_ap if a >= 0)
    if valid_syls == 0:
        return tone_arr, ap_breaks, sw_pos_w, log_w_w, False

    ap_groups: list[tuple[list[int], int]] = []
    cur_sids: list[int] = []
    cur_ap = syl_ap[0]
    cur_hi = syl_hi[0]
    for si in range(n_syls):
        ap_i = syl_ap[si] if syl_ap[si] >= 0 else cur_ap
        if si > 0 and ap_i != cur_ap:
            ap_breaks[si - 1] = True
            if cur_sids:
                ap_groups.append((cur_sids, cur_hi))
            cur_sids = [si]
            cur_ap = ap_i
            cur_hi = syl_hi[si]
        else:
            cur_sids.append(si)
            if cur_ap < 0 and syl_ap[si] >= 0:
                cur_ap = syl_ap[si]
                cur_hi = syl_hi[si]
    if cur_sids:
        ap_groups.append((cur_sids, cur_hi))

    syl_tone = [TONE_NONE] * n_syls
    syl_sw = [0.5] * n_syls
    syl_lw = [0.0] * n_syls
    for grp_syls, init_h in ap_groups:
        N = len(grp_syls)
        T_tone = TONE_UNIV_H if init_h else TONE_UNIV_L
        if N == 1:
            seq = [T_tone]
        elif N == 2:
            seq = [T_tone, TONE_UNIV_H]
        elif N == 3:
            seq = [TONE_UNIV_L, TONE_UNIV_H, TONE_UNIV_H] if not init_h else [TONE_UNIV_H, TONE_UNIV_L, TONE_UNIV_H]
        elif N == 4:
            seq = [T_tone, TONE_UNIV_H, TONE_UNIV_L, TONE_UNIV_H]
        else:
            seq = [T_tone, TONE_UNIV_H] + [TONE_UNIV_L] * (N - 3) + [TONE_UNIV_H]
        lw_g = float(np.clip(np.log(float(min(8, max(1, N)))) / np.log(8.0), 0.0, 1.0))
        for k, (si, tv) in enumerate(zip(grp_syls, seq)):
            syl_tone[si] = tv
            syl_sw[si] = float(k) / float(N - 1) if N > 1 else 0.5
            syl_lw[si] = lw_g

    for i in range(L):
        si = int(syl_ids[i])
        tone_arr[i] = syl_tone[si]
        sw_pos_w[i] = syl_sw[si]
        log_w_w[i] = syl_lw[si]
    return tone_arr, ap_breaks, sw_pos_w, log_w_w, (valid_syls >= max(1, n_syls // 2))


def _sanitize_f0_sup_mask_abrupt_jumps(sample: dict[str, Any]) -> int:
    """Zero f0_sup_mask ONLY on abrupt octave-halving/doubling glitches."""
    L = len(sample["log_dur"])
    voiced = sample["voiced_tgt"] > 0.5
    st3 = sample["f0_st3"]
    tone = sample["tone_stress_id"]
    pos = sample["pos_struct"]
    base_w = float(sample.get("f0_sup_weight", 1.0))
    f0_mask = np.full(L, base_w, dtype=np.float32)
    if base_w <= 0.0:
        sample["f0_sup_mask"] = f0_mask
        return 0

    v_idxs = np.flatnonzero(voiced)
    masked_cnt = 0
    for pos_k, i in enumerate(v_idxs):
        s_lo, s_hi, s_mid = float(np.min(st3[i])), float(np.max(st3[i])), float(st3[i, 1])
        intra_span = s_hi - s_lo
        nbrs = [
            float(st3[v_idxs[pos_k + d], 1])
            for d in (-2, -1, 1, 2)
            if 0 <= pos_k + d < len(v_idxs) and v_idxs[pos_k + d] != i
        ]
        nbr_med = float(np.median(nbrs)) if nbrs else s_mid
        is_t3 = int(tone[i]) in (TONE_ZH_3, TONE_ZH_HALF3)
        has_brk = (float(pos[i, 8]) > 0.5) or (float(pos[i, 9]) > 0.5)

        glitch = False
        if intra_span >= 8.0:
            glitch = True
        elif s_lo <= -10.5 and (nbr_med - s_lo) >= 8.0 and (not is_t3) and (not has_brk):
            glitch = True
        elif s_hi >= 11.5 and (s_hi - nbr_med) >= 8.0:
            glitch = True

        if glitch:
            f0_mask[i] = 0.0
            masked_cnt += 1

    sample["f0_sup_mask"] = f0_mask
    return masked_cnt


def _extract_sample_from_align_utt_v23(
    utt: dict[str, Any],
    relabel_entry: dict[str, Any] | None,
    feat32_mat: np.ndarray,
    fortis_lut: np.ndarray,
    ja_accent_lut: dict[str, tuple[list[tuple[str, int]], bool]],
    seoul_pword_map: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]],
    *,
    prosody_lang_id: int,
) -> tuple[dict[str, Any] | None, dict[str, Any]]:
    """Extract Core 2.3 clean sample: leak-free `brk_minor`, real JA `is_long` + `?`, Seoul pWord AP."""
    stats: dict[str, Any] = {
        "fortis_stripped": 0,
        "ko_pword_hit": 0,
        "t1_bnd_hit": 0,
        "ja_hts_hit": 0,
        "ja_hts_match_r": 0.0,
        "ja_long_phones": 0,
        "ja_q_utt": 0,
        "f0_glitches": 0,
    }
    raw_ph = np.asarray(utt["phone_ids"], dtype=np.int32)
    f0_hz = np.asarray(utt["f0_q16"], dtype=np.float32) / 16.0
    is_long_arr = np.asarray(utt["is_long"], dtype=np.uint8) if "is_long" in utt else None
    T = int(utt["n_frames"])
    if T < 30 or len(raw_ph) < T or len(f0_hz) < T:
        return None, stats
    if str(utt.get("source", "")) == "ucla_voice":
        return None, stats
    f0_hz = f0_hz[:T]
    if is_long_arr is not None:
        is_long_arr = is_long_arr[:T]

    runs: list[tuple[int, int, int, float]] = []
    if relabel_entry is not None and len(relabel_entry.get("starts", [])) > 0:
        stats["t1_bnd_hit"] = 1
        starts = relabel_entry["starts"].tolist()
        ends = relabel_entry["ends"].tolist()
        orig_pids = relabel_entry["orig_pids"].tolist()
        valid_spans: list[tuple[int, int, int]] = []
        for s0, e0, op in zip(starts, ends, orig_pids):
            sa = max(0, min(T, int(s0)))
            sb = max(sa, min(T, int(e0)))
            pi = int(op)
            if sb <= sa or not (2 <= pi < VOCAB_SIZE):
                continue
            ci = int(fortis_lut[pi])
            if ci != pi:
                stats["fortis_stripped"] += 1
            valid_spans.append((ci, sa, sb))
        for k, (pid, sa, sb) in enumerate(valid_spans):
            p_ms = 0.0
            if k + 1 < len(valid_spans):
                gap_f = valid_spans[k + 1][1] - sb
                if gap_f > 0:
                    p_ms = float(gap_f) * 20.0
            runs.append((pid, sa, sb, p_ms))
    else:
        ph = raw_ph[:T].copy()
        clean_ph = np.where((ph >= 0) & (ph < VOCAB_SIZE), fortis_lut[np.clip(ph, 0, VOCAB_SIZE - 1)], ph)
        stats["fortis_stripped"] = int(np.sum(clean_ph != ph))
        raw_runs: list[tuple[int, int, int]] = []
        cur_p = int(clean_ph[0])
        s_f = 0
        for ti in range(1, T):
            pi = int(clean_ph[ti])
            if pi != cur_p:
                raw_runs.append((cur_p, s_f, ti))
                cur_p = pi
                s_f = ti
        raw_runs.append((cur_p, s_f, T))
        for ri, (pid, a, b) in enumerate(raw_runs):
            if pid <= SIL_ID or pid >= VOCAB_SIZE:
                continue
            p_ms = 0.0
            if ri + 1 < len(raw_runs) and raw_runs[ri + 1][0] == SIL_ID:
                p_ms = float(raw_runs[ri + 1][2] - raw_runs[ri + 1][1]) * 20.0
            runs.append((pid, a, b, p_ms))

    L = len(runs)
    if L < 4 or L > 180:
        return None, stats

    is_vow = np.array([(feat32_mat[p[0], 1] >= 0.5) or (feat32_mat[p[0], 26] > 0.5) for p in runs], dtype=bool)
    vow_f0_vals: list[np.ndarray] = []
    all_f0_vals: list[np.ndarray] = []
    for i, (_pid, a, b, _pms) in enumerate(runs):
        seg = f0_hz[a:b]
        ok = seg[(seg >= 55.0) & (seg <= 500.0)]
        if len(ok):
            all_f0_vals.append(ok)
            if is_vow[i]:
                vow_f0_vals.append(ok)
    pool0 = (
        np.concatenate(vow_f0_vals)
        if vow_f0_vals
        else (np.concatenate(all_f0_vals) if all_f0_vals else np.empty(0, np.float32))
    )
    if len(pool0) < 6:
        return None, stats
    m0 = float(np.median(pool0))
    pool1 = pool0[(pool0 >= 0.58 * m0) & (pool0 <= 1.95 * m0)]
    f0_med = float(np.median(pool1)) if len(pool1) >= 4 else m0
    if not (45.0 <= f0_med <= 700.0):
        return None, stats

    syl_ids = np.zeros(L, dtype=np.int32)
    cur_syl = 0
    seen_vow = False
    for i in range(L):
        if is_vow[i]:
            if seen_vow:
                cur_syl += 1
            seen_vow = True
        elif seen_vow and i + 1 < L and is_vow[i + 1]:
            cur_syl += 1
            seen_vow = False
        syl_ids[i] = cur_syl
    n_syls = max(1, int(syl_ids[-1]) + 1)

    phon_feat = np.zeros((L, PHON_FEAT_DIM), dtype=np.float32)
    pos_struct = np.zeros((L, POS_STRUCT_DIM), dtype=np.float32)
    lang_arr = np.full(L, prosody_lang_id, dtype=np.int64)
    tone_arr = np.zeros(L, dtype=np.int64)
    punct_arr = np.zeros(L, dtype=np.int64)
    role_arr = np.zeros(L, dtype=np.int64)
    log_dur = np.zeros(L, dtype=np.float32)
    f0_st3 = np.zeros((L, 3), dtype=np.float32)
    voiced_tgt = np.zeros(L, dtype=np.float32)
    pause_flag = np.zeros(L, dtype=np.float32)
    log_pause = np.zeros(L, dtype=np.float32)

    raw_uid = str(utt.get("utt_id", ""))
    base_uid = re.sub(r"_c\d+$", "", raw_uid)
    is_chunked = raw_uid != base_uid

    syl_counts = np.bincount(syl_ids, minlength=n_syls)
    syl_has_pause = np.zeros(n_syls, dtype=bool)
    for i, (_pid, _a, _b, p_ms) in enumerate(runs):
        if i < L - 1 and p_ms >= 60.0:
            syl_has_pause[int(syl_ids[i])] = True

    def _compute_phrase_pos(breaks_bool: np.ndarray) -> dict[int, float]:
        groups: list[list[int]] = [[]]
        for sid in range(n_syls):
            groups[-1].append(sid)
            if breaks_bool[sid] or sid == n_syls - 1:
                groups.append([])
        if not groups[-1]:
            groups.pop()
        sp_pos: dict[int, float] = {}
        for grp in groups:
            denom_g = max(1, len(grp) - 1)
            for kg, sid in enumerate(grp):
                sp_pos[sid] = float(kg) / float(denom_g) if len(grp) > 1 else 1.0
        return sp_pos

    syl_pos_blind_map = _compute_phrase_pos(syl_has_pause)
    ap_breaks = np.zeros(n_syls, dtype=bool)
    ko_hit = False
    sw_pos_word: np.ndarray | None = None
    log_w_word: np.ndarray | None = None
    if prosody_lang_id == LANG_KO:
        ko_key = base_uid.removeprefix("seoul_ko_")
        ap_ids_ph, ap_hi_ph = _align_seoul_phones_to_ap([r[0] for r in runs], seoul_pword_map.get(ko_key))
        tone_arr, ap_breaks, sw_pos_word, log_w_word, ko_hit = _assign_seoul_thlh_and_word_pos(
            syl_ids, ap_ids_ph, ap_hi_ph, n_syls
        )
        stats["ko_pword_hit"] = 1 if ko_hit else 0

    ja_is_long_hts = np.zeros(L, dtype=np.float32)
    ja_is_q = False
    if prosody_lang_id == LANG_JA:
        ja_entry = ja_accent_lut.get(raw_uid) or ja_accent_lut.get(base_uid)
        if ja_entry is not None:
            ja_seq, hts_final_q = ja_entry
            ja_tones, ja_is_long_hts, ja_match_r = _align_ja_hts_phones([r[0] for r in runs], ja_seq)
            stats["ja_hts_match_r"] = float(ja_match_r)
            if ja_match_r >= 0.70:
                tone_arr = ja_tones
                stats["ja_hts_hit"] = 1
                # Only mark question when full utterance (or final chunk) ends at HTS question
                if hts_final_q and (not is_chunked):
                    ja_is_q = True
                    stats["ja_q_utt"] = 1

    syl_pos_ap_map = _compute_phrase_pos(syl_has_pause | ap_breaks)
    syl_phrase_pos_blind = np.zeros(L, dtype=np.float32)
    log_utt_syls = float(np.clip(np.log(max(1, n_syls)) / np.log(32.0), 0.0, 1.0))
    log_w = float(np.clip(np.log(2.0) / np.log(8.0), 0.0, 1.0)) if n_syls > 1 else 0.0
    syl_pos_running = np.zeros(n_syls, dtype=np.int32)

    f0_lo_lim = max(55.0, 0.56 * f0_med)
    f0_hi_lim = 1.83 * f0_med

    for i, (pid, a, b, p_ms) in enumerate(runs):
        phon_feat[i] = feat32_mat[pid]
        dur_ms = max(20.0, float(b - a) * 20.0)
        log_dur[i] = float(np.clip(np.log(dur_ms / DUR_REF_MS), -2.2, 2.5))

        si = int(syl_ids[i])
        k_in_s = int(syl_pos_running[si])
        syl_pos_running[si] += 1
        n_in_s = max(1, int(syl_counts[si]))
        is_syl_end = k_in_s == n_in_s - 1
        p_pos = float(k_in_s) / float(max(1, n_in_s - 1)) if n_in_s > 1 else 0.5
        u_pos = float(si) / float(max(1, n_syls - 1)) if n_syls > 1 else 0.5
        sw_pos = float(si % 2) if n_syls > 1 else 0.5
        is_end_p = i == L - 1
        has_pause = (not is_end_p) and (p_ms >= 60.0)

        # CORE 2.3 LEAK-FREE CONTRACT:
        # Internal pauses keep `brk_minor = 0.0, punct_id = 0` in the clean cache so `brk_minor`
        # NEVER leaks `pause_flag`! Only utterance-final gets `brk_minor = brk_major = 1.0`.
        brk_minor = 1.0 if (is_syl_end and is_end_p) else 0.0
        brk_major = 1.0 if (is_syl_end and is_end_p) else 0.0

        # Fix Japanese geminate fricative (`cl` 30ms + `ɕ` 80ms -> `.any()`) + HTS merged long vowels
        is_long_arr_hit = False
        if is_long_arr is not None and b > a:
            if prosody_lang_id == LANG_JA:
                is_long_arr_hit = bool(np.any(is_long_arr[a:b] > 0))
            else:
                is_long_arr_hit = float((is_long_arr[a:b] > 0).mean()) >= 0.5
        is_long_val = 1.0 if (is_long_arr_hit or ja_is_long_hts[i] > 0.5) else 0.0
        if prosody_lang_id == LANG_JA and is_long_val > 0.5:
            stats["ja_long_phones"] += 1

        sp_ap = syl_pos_ap_map.get(si, u_pos)
        sp_bl = syl_pos_blind_map.get(si, u_pos)
        syl_phrase_pos_blind[i] = sp_bl
        pos_struct[i] = np.array(
            [
                is_long_val,
                1.0 if is_vow[i] else 0.0,
                p_pos,
                sw_pos,
                sp_ap,
                u_pos,
                log_utt_syls,
                log_w,
                brk_minor,
                brk_major,
            ],
            dtype=np.float32,
        )

        if is_end_p:
            punct_arr[i] = PUNCT_QUESTION if ja_is_q else PUNCT_PERIOD
        elif has_pause:
            # Leave punct_arr[i] = 0 (unpunctuated clean base; trainer adds 30% comma aug online)
            pause_flag[i] = 1.0
            log_pause[i] = float(np.clip(np.log(max(40.0, p_ms) / PAUSE_REF_MS), -1.5, 2.5))

        seg_f0 = f0_hz[a:b]
        vf = seg_f0[(seg_f0 >= f0_lo_lim) & (seg_f0 <= f0_hi_lim)]
        if len(vf) >= 1:
            voiced_tgt[i] = 1.0
            st = np.clip(12.0 * np.log2(vf / f0_med), ST_CLAMP_MIN, ST_CLAMP_MAX)
            nv = len(st)
            if nv == 1:
                f0_st3[i] = st[0]
            elif nv == 2:
                f0_st3[i] = [st[0], 0.5 * (st[0] + st[1]), st[1]]
            else:
                f0_st3[i] = [
                    float(np.mean(st[: max(1, nv // 3)])),
                    float(np.median(st)),
                    float(np.mean(st[-max(1, nv // 3) :])),
                ]

    if float(voiced_tgt.mean()) < 0.20:
        return None, stats

    if ja_is_q:
        # Stamp PUNCT_QUESTION on the last two syllables (matching prosody_timeline.py:795-798)
        for i in range(L):
            if (n_syls - 1 - int(syl_ids[i])) <= 1:
                punct_arr[i] = PUNCT_QUESTION

    canon_spk = _canonical_spk_id(str(utt.get("spk_id", "")), raw_uid, str(utt.get("source", "")))
    samp: dict[str, Any] = {
        "utt_id": raw_uid,
        "source": str(utt.get("source", "")),
        "split": str(utt.get("split", "train")),
        "spk_id": canon_spk,
        "f0_med": f0_med,
        "n_syls": n_syls,
        "phon_feat": phon_feat,
        "pos_struct": pos_struct,
        "syl_phrase_pos_blind": syl_phrase_pos_blind,
        "has_ko_ap": bool(ko_hit),
        "lang_id": lang_arr,
        "tone_stress_id": tone_arr,
        "punct_id": punct_arr,
        "role_id": role_arr,
        "log_dur": log_dur,
        "f0_st3": f0_st3,
        "voiced_tgt": voiced_tgt,
        "pause_flag": pause_flag,
        "log_pause": log_pause,
        "orig_pids": np.array([r[0] for r in runs], dtype=np.int32),
    }
    if sw_pos_word is not None and log_w_word is not None:
        samp["sw_pos_word"] = sw_pos_word
        samp["log_w_word"] = log_w_word
    return samp, stats


def _build_ko_real_pause_splices(
    ko_samples: list[dict[str, Any]],
    ko_spans: dict[str, tuple[float, float]],
    *,
    max_splices: int,
    seed: int = 20261225,
) -> list[dict[str, Any]]:
    """Splice adjacent same-stem same-speaker Seoul utterances using REAL acoustic gaps in [80, 900] ms."""
    by_stem: dict[str, list[tuple[float, float, dict[str, Any]]]] = defaultdict(list)
    for s in ko_samples:
        uid = str(s.get("utt_id", ""))
        base = re.sub(r"_c\d+$", "", uid)
        if base != uid:
            continue  # Skip already-chunked utterances to keep exact timestamp boundaries
        ko_key = base.removeprefix("seoul_ko_")
        span = ko_spans.get(ko_key)
        if span is None:
            continue
        stem = ko_key.split("#", 1)[0]
        by_stem[stem].append((span[0], span[1], s))

    candidates: list[tuple[dict[str, Any], dict[str, Any], float]] = []
    for _stem, items in sorted(by_stem.items()):
        items.sort(key=lambda x: x[0])
        for (sa, ea, a), (sb, _eb, b) in zip(items, items[1:]):
            if a["spk_id"] != b["spk_id"]:
                continue
            gap_ms = (sb - ea) * 1000.0
            if not (80.0 <= gap_ms <= 900.0):
                continue
            La = int(a["phon_feat"].shape[0])
            Lb = int(b["phon_feat"].shape[0])
            if La + Lb > 155 or La < 5 or Lb < 5:
                continue
            f0_a, f0_b = float(a["f0_med"]), float(b["f0_med"])
            if f0_a <= 45.0 or f0_b <= 45.0:
                continue
            diff_st = abs(12.0 * math.log2(f0_b / f0_a))
            if diff_st > 4.0:
                continue
            candidates.append((a, b, gap_ms))

    rng = np.random.default_rng(seed)
    if len(candidates) > max_splices:
        idx = rng.choice(len(candidates), size=max_splices, replace=False)
        candidates = [candidates[int(ii)] for ii in sorted(idx.tolist())]

    spliced: list[dict[str, Any]] = []
    for a, b, gap_ms in candidates:
        La = int(a["phon_feat"].shape[0])
        Lb = int(b["phon_feat"].shape[0])
        tot_syls = int(a["n_syls"]) + int(b["n_syls"])
        f0_a, f0_b = float(a["f0_med"]), float(b["f0_med"])
        va = max(1.0, float(a["voiced_tgt"].sum()))
        vb = max(1.0, float(b["voiced_tgt"].sum()))
        joint_f0 = float(2.0 ** ((va * math.log2(f0_a) + vb * math.log2(f0_b)) / (va + vb)))
        shift_a = float(12.0 * math.log2(f0_a / joint_f0))
        shift_b = float(12.0 * math.log2(f0_b / joint_f0))

        pos = np.concatenate([a["pos_struct"].copy(), b["pos_struct"].copy()], axis=0)
        sp_bl = np.concatenate([a["syl_phrase_pos_blind"].copy(), b["syl_phrase_pos_blind"].copy()], axis=0)
        pos[:, 6] = float(np.clip(np.log(max(1, tot_syls)) / np.log(32.0), 0.0, 1.0))
        wa = float(a["n_syls"]) / float(max(1, tot_syls))
        wb = float(b["n_syls"]) / float(max(1, tot_syls))
        pos[:La, 5] = pos[:La, 5] * wa
        pos[La:, 5] = wa + pos[La:, 5] * wb
        # Internal boundary: clean unpunctuated base (brk_minor = 0, brk_major = 0, punct = 0)
        pos[La - 1, 8] = 0.0
        pos[La - 1, 9] = 0.0

        punct = np.concatenate([a["punct_id"].copy(), b["punct_id"].copy()], axis=0)
        punct[La - 1] = PUNCT_NONE

        f0_st3 = np.concatenate([a["f0_st3"].copy(), b["f0_st3"].copy()], axis=0)
        vm_a = a["voiced_tgt"] > 0.5
        vm_b = b["voiced_tgt"] > 0.5
        f0_st3[:La][vm_a] = np.clip(f0_st3[:La][vm_a] + shift_a, ST_CLAMP_MIN, ST_CLAMP_MAX)
        f0_st3[La:][vm_b] = np.clip(f0_st3[La:][vm_b] + shift_b, ST_CLAMP_MIN, ST_CLAMP_MAX)

        p_flag = np.concatenate([a["pause_flag"].copy(), b["pause_flag"].copy()], axis=0)
        l_pause = np.concatenate([a["log_pause"].copy(), b["log_pause"].copy()], axis=0)
        p_flag[La - 1] = 1.0
        l_pause[La - 1] = float(np.clip(np.log(max(40.0, gap_ms) / PAUSE_REF_MS), -1.5, 2.5))

        rec: dict[str, Any] = {
            "utt_id": f"{a['utt_id']}__spl__{b['utt_id'].split('#')[-1]}",
            "source": "seoul_ko_spliced",
            "split": a["split"],
            "spk_id": a["spk_id"],
            "f0_med": joint_f0,
            "n_syls": tot_syls,
            "phon_feat": np.concatenate([a["phon_feat"], b["phon_feat"]], axis=0),
            "pos_struct": pos,
            "syl_phrase_pos_blind": sp_bl,
            "has_ko_ap": bool(a.get("has_ko_ap", False) and b.get("has_ko_ap", False)),
            "lang_id": np.concatenate([a["lang_id"], b["lang_id"]], axis=0),
            "tone_stress_id": np.concatenate([a["tone_stress_id"], b["tone_stress_id"]], axis=0),
            "punct_id": punct,
            "role_id": np.concatenate([a["role_id"], b["role_id"]], axis=0),
            "log_dur": np.concatenate([a["log_dur"], b["log_dur"]], axis=0),
            "f0_st3": f0_st3,
            "voiced_tgt": np.concatenate([a["voiced_tgt"], b["voiced_tgt"]], axis=0),
            "pause_flag": p_flag,
            "log_pause": l_pause,
            "f0_sup_weight": 1.0,
            "f0_sup_mask": np.concatenate([a["f0_sup_mask"], b["f0_sup_mask"]], axis=0),
            "orig_pids": np.concatenate([a["orig_pids"], b["orig_pids"]], axis=0),
        }
        if "sw_pos_word" in a and "sw_pos_word" in b:
            rec["sw_pos_word"] = np.concatenate([a["sw_pos_word"], b["sw_pos_word"]], axis=0)
            rec["log_w_word"] = np.concatenate([a["log_w_word"], b["log_w_word"]], axis=0)
        spliced.append(rec)
    return spliced


def _ja_prompt_sig(uid: str) -> str | None:
    m = _JA_PROMPT_RE.search(uid)
    return m.group(1).lower() if m else None


def _phone_sig(sample: dict[str, Any]) -> bytes:
    return np.round(sample["phon_feat"], 2).tobytes()


def load_or_build_core23_prosody_cache(
    *,
    rebuild: bool = False,
    smoke: bool = False,
    cache_path: Path = DEFAULT_CACHE_PATH,
) -> dict[str, Any]:
    """Build or load clean zero-leakage Core 2.3 prosody cache (`p5`)."""
    assert_clean_isolation()
    if cache_path.is_file() and not rebuild:
        doc = torch.load(str(cache_path), map_location="cpu", weights_only=False)
        if isinstance(doc, dict) and doc.get("version") == CACHE_VERSION:
            print(f"[P5_v23] Loaded clean cache {cache_path.name} | audit={doc.get('audit')}", flush=True)
            return doc

    t0 = time.perf_counter()
    for req_p in (PROSODY_V4_PT, ALIGN_MANIFEST, RELABELS_PT):
        if not req_p.is_file():
            raise FileNotFoundError(f"Missing required input: {req_p}")

    feat32_mat = build_vocab_feat32_matrix()
    fortis_lut, fortis_set = _build_fortis_lut_and_set()
    ja_accent_lut = _build_ja_hts_accent_lookup()
    zh_ma_q_uids = _load_aishell3_ma_question_uids()
    print(f"[P5_v23] Loaded {len(zh_ma_q_uids)} AISHELL-3 sentence-final 吗 question UIDs", flush=True)

    # 1. Load & sanitize PROSODY_V4_PT (read-only), dropping user_ref_ipa & emotional Expresso from train!
    v4 = torch.load(str(PROSODY_V4_PT), map_location="cpu", weights_only=False)
    tr_buckets: dict[str, list[dict[str, Any]]] = defaultdict(list)
    va_buckets: dict[str, list[dict[str, Any]]] = defaultdict(list)
    v4_val_spks: set[str] = set()
    v4_val_uids: set[str] = set()
    excluded_v4: dict[str, int] = defaultdict(int)
    f0_glitches_v4 = 0
    zh_q_tr_cnt = 0
    zh_q_va_cnt = 0

    for k_src, b_dst in (("zh_long", "zh"), ("zh_iso", "zh_iso"), ("en_long", "en")):
        items = list(v4.get(k_src, []))
        for s in items:
            sp = str(s.get("split", "train"))
            uid = str(s.get("utt_id", ""))
            spk = _canonical_spk_id(str(s.get("spk_id", "")), uid, b_dst)
            if sp == "val":
                v4_val_spks.add(spk)
                if uid:
                    v4_val_uids.add(uid)

        lim = 120 if smoke else None
        cnt_tr = cnt_va = 0
        for s in items:
            sp = str(s.get("split", "train"))
            uid = str(s.get("utt_id", ""))
            src_s = str(s.get("source", b_dst))
            spk = _canonical_spk_id(str(s.get("spk_id", "")), uid, b_dst)
            if _is_forbidden_text(uid) or _is_forbidden_text(spk):
                excluded_v4["forbidden_substr"] += 1
                continue
            if sp != "val":
                if spk in v4_val_spks or _is_forbidden_train_identity(uid, spk, b_dst):
                    excluded_v4["val_or_blind_leak"] += 1
                    continue
                # Fix #1: strip unconditioned emotional Expresso from EN training!
                if b_dst == "en" and src_s not in _EN_CLEAN_SOURCES:
                    excluded_v4[f"en_drop_{src_s}"] += 1
                    continue
                if lim is not None and cnt_tr >= lim:
                    continue
                cnt_tr += 1
            else:
                if lim is not None and cnt_va >= lim:
                    continue
                cnt_va += 1

            pos_arr = np.asarray(s["pos_struct"], dtype=np.float32).copy()
            punct_arr = np.asarray(s["punct_id"], dtype=np.int64).copy()
            if b_dst == "zh" and uid in zh_ma_q_uids:
                punct_arr = _stamp_last_two_syllables_punct(punct_arr, pos_arr, PUNCT_QUESTION)
                if sp == "val":
                    zh_q_va_cnt += 1
                else:
                    zh_q_tr_cnt += 1

            rec: dict[str, Any] = {
                "utt_id": uid,
                "source": src_s,
                "split": sp,
                "spk_id": spk,
                "f0_med": float(s.get("f0_med", 150.0)),
                "n_syls": int(s["n_syls"]),
                "phon_feat": np.asarray(s["phon_feat"], dtype=np.float32),
                "pos_struct": pos_arr,
                "lang_id": np.asarray(s["lang_id"], dtype=np.int64),
                "tone_stress_id": np.asarray(s["tone_stress_id"], dtype=np.int64),
                "punct_id": punct_arr,
                "role_id": np.asarray(s["role_id"], dtype=np.int64),
                "log_dur": np.asarray(s["log_dur"], dtype=np.float32),
                "f0_st3": np.asarray(s["f0_st3"], dtype=np.float32),
                "voiced_tgt": np.asarray(s["voiced_tgt"], dtype=np.float32),
                "pause_flag": np.asarray(s["pause_flag"], dtype=np.float32),
                "log_pause": np.asarray(s["log_pause"], dtype=np.float32),
                "f0_sup_weight": 1.0,
            }
            f0_glitches_v4 += _sanitize_f0_sup_mask_abrupt_jumps(rec)
            if sp == "val":
                va_buckets[b_dst].append(rec)
                if b_dst == "en" and src_s in _EN_CLEAN_SOURCES:
                    va_buckets["en_clean"].append(rec)
            else:
                tr_buckets[b_dst].append(rec)

    excluded_v4["user_ref_ipa"] = len(v4.get("user_ref_ipa", []))
    del v4

    # 2. Load T1_v22 boundary relabels + shard manifest + Seoul pWord/spans
    rel_doc = torch.load(str(RELABELS_PT), map_location="cpu", weights_only=False)
    rel_map: dict[str, dict[str, Any]] = rel_doc.get("relabels") or {}
    del rel_doc

    man = json.loads(ALIGN_MANIFEST.read_text(encoding="utf-8"))
    al_to_pr = {
        AL_ZH: LANG_ZH,
        AL_EN: LANG_EN,
        AL_JA: LANG_JA,
        AL_KO: LANG_KO,
        AL_AR: LANG_AR,
        AL_FA: LANG_FA,
        AL_WORLD: LANG_IPA,
    }

    seoul_pword_map, seoul_utt_spans = _load_seoul_pword_and_spans(fortis_lut)

    ja_train_prompts: set[str] = set()
    for k_ja in ja_accent_lut:
        if k_ja.startswith("jsut_ja_") or not _JA_VAL_SPK_RE.search(k_ja):
            ps_j = _ja_prompt_sig(k_ja)
            if ps_j is not None and ps_j not in _HELD_OUT_JA_P100:
                ja_train_prompts.add(ps_j)

    ja_val_prompts: set[str] = set()
    ar_fa_val_sigs: dict[str, set[bytes]] = {"ar": set(), "fa": set()}
    shard_val_recs: list[dict[str, Any]] = []
    for sm in list(man["shards"].get("val", [])):
        recs = torch.load(sm["path"], map_location="cpu", weights_only=False)
        for u in recs:
            al_lid = int(u["lang_id"])
            if al_lid not in al_to_pr or al_lid in (AL_ZH, AL_EN):
                continue
            src = str(u.get("source", ""))
            uid = str(u.get("utt_id", ""))
            spk = _canonical_spk_id(str(u.get("spk_id", "")), uid, src)
            if _is_forbidden_text(uid) or _is_forbidden_text(spk) or _is_forbidden_text(src) or src == "ucla_voice":
                continue
            if al_lid == AL_JA:
                psig = _ja_prompt_sig(uid)
                if psig is not None and psig in ja_train_prompts:
                    continue
                if psig is not None:
                    ja_val_prompts.add(psig)
            shard_val_recs.append(u)

    if smoke and shard_val_recs:
        sm_rng = np.random.default_rng(12345)
        perm = sm_rng.permutation(len(shard_val_recs))
        shard_val_recs = [shard_val_recs[int(ii)] for ii in perm]

    caps = {"zh_m33_dur": 22000, "en_m33_dur": 22000, "ja": 30000, "ko": 36000, "ar": 3500, "fa": 2500, "world": 14000}
    if smoke:
        caps = {k: 120 for k in caps}
    shard_val_cap = 120 if smoke else 10**9

    counts_tr: dict[str, int] = defaultdict(int)
    counts_va: dict[str, int] = defaultdict(int)
    agg: dict[str, Any] = {
        "fortis_stripped": 0,
        "t1_bnd_hits": 0,
        "ko_pword_hits": 0,
        "ko_total": 0,
        "ja_hts_hits": 0,
        "ja_hts_match_r_sum": 0.0,
        "ja_total": 0,
        "ja_long_phones_tr": 0,
        "ja_total_phones_tr": 0,
        "ja_long_phones_va": 0,
        "ja_total_phones_va": 0,
        "ja_q_utts_tr": 0,
        "ja_q_utts_va": 0,
        "f0_glitches": f0_glitches_v4,
        "excluded_ja_prompt": 0,
        "excluded_ar_fa_dup": 0,
        "excluded_blacklist": 0,
        "excluded_en_m33_emo_expresso": 0,
    }

    for u in shard_val_recs:
        al_lid = int(u["lang_id"])
        bname = {AL_JA: "ja", AL_KO: "ko", AL_AR: "ar", AL_FA: "fa", AL_WORLD: "world"}[al_lid]
        if smoke and counts_va[bname] >= shard_val_cap:
            continue
        uid_raw = str(u.get("utt_id", ""))
        samp, st = _extract_sample_from_align_utt_v23(
            u, rel_map.get(uid_raw), feat32_mat, fortis_lut, ja_accent_lut, seoul_pword_map, prosody_lang_id=al_to_pr[al_lid]
        )
        if samp is None:
            continue
        samp["split"] = "val"
        samp["f0_sup_weight"] = 0.0 if bname == "world" else 1.0
        st["f0_glitches"] = _sanitize_f0_sup_mask_abrupt_jumps(samp)
        agg["fortis_stripped"] += st["fortis_stripped"]
        agg["t1_bnd_hits"] += st["t1_bnd_hit"]
        agg["f0_glitches"] += st["f0_glitches"]
        if bname == "ja":
            agg["ja_total"] += 1
            agg["ja_hts_hits"] += st["ja_hts_hit"]
            agg["ja_hts_match_r_sum"] += float(st.get("ja_hts_match_r", 0.0))
            agg["ja_long_phones_va"] += st["ja_long_phones"]
            agg["ja_total_phones_va"] += len(samp["log_dur"])
            agg["ja_q_utts_va"] += st["ja_q_utt"]
        elif bname == "ko":
            agg["ko_total"] += 1
            agg["ko_pword_hits"] += st["ko_pword_hit"]
        elif bname in ("ar", "fa"):
            ar_fa_val_sigs[bname].add(_phone_sig(samp))
        va_buckets[bname].append(samp)
        counts_va[bname] += 1
    del shard_val_recs

    tr_metas = list(man["shards"].get("train", []))
    if smoke:
        picked_tr: list[dict[str, Any]] = []
        seen_s: set[str] = set()
        for sm in tr_metas:
            srcs_m = set(sm.get("sources", []))
            if srcs_m - seen_s:
                picked_tr.append(sm)
                seen_s |= srcs_m
        for sm in tr_metas:
            if sm not in picked_tr and any(
                s in set(sm.get("sources", [])) for s in ("seoul_ko", "jsut_ja", "jvs_ja", "arabic_ar", "persian_fa", "doreco")
            ):
                picked_tr.append(sm)
                if len(picked_tr) >= 24:
                    break
        tr_metas = picked_tr

    for sm in tr_metas:
        if all(counts_tr[k] >= caps[k] for k in caps):
            break
        recs = torch.load(sm["path"], map_location="cpu", weights_only=False)
        for u in recs:
            al_lid = int(u["lang_id"])
            if al_lid not in al_to_pr:
                continue
            bname = {
                AL_ZH: "zh_m33_dur",
                AL_EN: "en_m33_dur",
                AL_JA: "ja",
                AL_KO: "ko",
                AL_AR: "ar",
                AL_FA: "fa",
                AL_WORLD: "world",
            }[al_lid]
            if counts_tr[bname] >= caps[bname]:
                continue
            src = str(u.get("source", ""))
            uid_raw = str(u.get("utt_id", ""))
            uid_clean = re.sub(r"_c\d+$", "", uid_raw)
            spk = _canonical_spk_id(str(u.get("spk_id", "")), uid_raw, src)
            if src == "ucla_voice" or _is_forbidden_train_identity(uid_raw, spk, src):
                agg["excluded_blacklist"] += 1
                continue
            if uid_raw in v4_val_uids or uid_clean in v4_val_uids or spk in v4_val_spks:
                agg["excluded_blacklist"] += 1
                continue
            if bname == "en_m33_dur" and not _is_clean_en_m33_utt(src, uid_raw):
                agg["excluded_en_m33_emo_expresso"] += 1
                continue
            if al_lid == AL_JA:
                psig = _ja_prompt_sig(uid_raw)
                if psig is not None and (psig in _HELD_OUT_JA_P100 or psig in ja_val_prompts):
                    agg["excluded_ja_prompt"] += 1
                    continue
            samp, st = _extract_sample_from_align_utt_v23(
                u, rel_map.get(uid_raw), feat32_mat, fortis_lut, ja_accent_lut, seoul_pword_map, prosody_lang_id=al_to_pr[al_lid]
            )
            if samp is None:
                continue
            if bname in ("ar", "fa") and _phone_sig(samp) in ar_fa_val_sigs[bname]:
                agg["excluded_ar_fa_dup"] += 1
                continue
            samp["split"] = "train"
            samp["f0_sup_weight"] = 0.0 if bname in ("world", "zh_m33_dur", "en_m33_dur") else 1.0
            st["f0_glitches"] = _sanitize_f0_sup_mask_abrupt_jumps(samp)
            agg["fortis_stripped"] += st["fortis_stripped"]
            agg["t1_bnd_hits"] += st["t1_bnd_hit"]
            agg["f0_glitches"] += st["f0_glitches"]
            if bname == "ja":
                agg["ja_total"] += 1
                agg["ja_hts_hits"] += st["ja_hts_hit"]
                agg["ja_hts_match_r_sum"] += float(st.get("ja_hts_match_r", 0.0))
                agg["ja_long_phones_tr"] += st["ja_long_phones"]
                agg["ja_total_phones_tr"] += len(samp["log_dur"])
                agg["ja_q_utts_tr"] += st["ja_q_utt"]
            elif bname == "ko":
                agg["ko_total"] += 1
                agg["ko_pword_hits"] += st["ko_pword_hit"]
            tr_buckets[bname].append(samp)
            counts_tr[bname] += 1

    # 3. Real acoustic Korean multi-clause pause splices (strictly within train and within val!)
    ko_tr_spliced = _build_ko_real_pause_splices(
        tr_buckets.get("ko", []), seoul_utt_spans, max_splices=(80 if smoke else 8000), seed=20261225
    )
    ko_va_spliced = _build_ko_real_pause_splices(
        va_buckets.get("ko", []), seoul_utt_spans, max_splices=(60 if smoke else 800), seed=20261226
    )
    tr_buckets["ko"].extend(ko_tr_spliced)
    if ko_va_spliced:
        va_buckets["ko_spliced"] = ko_va_spliced
    print(
        f"[P5_v23] Built real Korean acoustic-pause splices: train=+{len(ko_tr_spliced)}, val[ko_spliced]={len(ko_va_spliced)}",
        flush=True,
    )

    # 4. Strict cross-split leakage, zero-fortis & quality assertions
    spk_overlaps: dict[str, int] = {}
    uid_overlaps: dict[str, int] = {}
    for bk in sorted(set(tr_buckets.keys()) | set(va_buckets.keys())):
        tr_l = tr_buckets.get(bk, [])
        va_l = va_buckets.get(bk, [])
        tr_sp = {str(r.get("spk_id", "")).lower() for r in tr_l if r.get("spk_id")}
        va_sp = {str(r.get("spk_id", "")).lower() for r in va_l if r.get("spk_id")}
        tr_ui = {str(r.get("utt_id", "")) for r in tr_l if r.get("utt_id")}
        va_ui = {str(r.get("utt_id", "")) for r in va_l if r.get("utt_id")}
        spk_overlaps[bk] = len(tr_sp & va_sp)
        uid_overlaps[bk] = len(tr_ui & va_ui)
        if bk not in ("ar", "fa") and spk_overlaps[bk] > 0:
            raise RuntimeError(f"Train/Val speaker overlap detected in {bk}: {tr_sp & va_sp}")
        if uid_overlaps[bk] > 0:
            raise RuntimeError(f"Train/Val UID overlap detected in {bk}: {uid_overlaps[bk]}")

    zh_tr_spks = {str(r.get("spk_id", "")).lower() for bk in ("zh", "zh_m33_dur", "zh_iso") for r in tr_buckets.get(bk, []) if r.get("spk_id")}
    zh_va_spks = {str(r.get("spk_id", "")).lower() for bk in ("zh", "zh_m33_dur", "zh_iso") for r in va_buckets.get(bk, []) if r.get("spk_id")}
    en_tr_spks = {str(r.get("spk_id", "")).lower() for bk in ("en", "en_m33_dur") for r in tr_buckets.get(bk, []) if r.get("spk_id")}
    en_va_spks = {str(r.get("spk_id", "")).lower() for bk in ("en", "en_clean", "en_m33_dur") for r in va_buckets.get(bk, []) if r.get("spk_id")}
    ko_tr_spks = {str(r.get("spk_id", "")).lower() for r in tr_buckets.get("ko", []) if r.get("spk_id")}
    ko_va_spks = {str(r.get("spk_id", "")).lower() for bk in ("ko", "ko_spliced") for r in va_buckets.get(bk, []) if r.get("spk_id")}
    cross_bucket_spk_overlaps = {
        "zh_group": len(zh_tr_spks & zh_va_spks),
        "en_group": len(en_tr_spks & en_va_spks),
        "ko_group": len(ko_tr_spks & ko_va_spks),
    }
    for grp_k, ov in cross_bucket_spk_overlaps.items():
        if ov > 0:
            raise RuntimeError(f"Cross-bucket speaker overlap in {grp_k}: {ov}")

    tr_ja_prompts = {p for r in tr_buckets.get("ja", []) if (p := _ja_prompt_sig(str(r.get("utt_id", "")))) is not None}
    va_ja_prompts = {p for r in va_buckets.get("ja", []) if (p := _ja_prompt_sig(str(r.get("utt_id", "")))) is not None}
    ja_prompt_overlap = len(tr_ja_prompts & va_ja_prompts)
    if ja_prompt_overlap > 0:
        raise RuntimeError(f"JA Train/Val prompt overlap: {sorted(tr_ja_prompts & va_ja_prompts)[:10]}")

    fortis_rem = 0
    for dct in (tr_buckets, va_buckets):
        for lst in dct.values():
            for r in lst:
                op = r.get("orig_pids")
                if op is not None and any(int(x) in fortis_set for x in op):
                    fortis_rem += 1
    if fortis_rem > 0:
        raise RuntimeError(f"Forbidden U+0348 fortis IDs remained in cache: {fortis_rem}")

    # Verify zero emotional Expresso in EN train & zero leaked internal brk_minor in JA/KO/AR/FA/WORLD
    en_tr_bad_emo = sum(1 for r in tr_buckets.get("en", []) if r.get("source") not in _EN_CLEAN_SOURCES)
    if en_tr_bad_emo > 0:
        raise RuntimeError(f"Emotional Expresso leaked into train['en']: {en_tr_bad_emo}")
    leaked_brk8 = {}
    for bk in ("ja", "ko", "ar", "fa", "world"):
        cnt_leak = sum(int((r["pos_struct"][:-1, 8] > 0.5).sum()) for r in tr_buckets.get(bk, []))
        leaked_brk8[bk] = cnt_leak
        if cnt_leak > 0:
            raise RuntimeError(f"Internal brk_minor leaked into train[{bk}]: {cnt_leak}")

    ja_hts_hit_rate = round(agg["ja_hts_hits"] / max(1, agg["ja_total"]), 4)
    ja_hts_match_mean = round(float(agg["ja_hts_match_r_sum"]) / max(1, agg["ja_total"]), 4)
    ko_pword_hit_rate = round(agg["ko_pword_hits"] / max(1, agg["ko_total"]), 4)
    ja_long_rate_tr = round(agg["ja_long_phones_tr"] / max(1, agg["ja_total_phones_tr"]), 4)
    ja_long_rate_va = round(agg["ja_long_phones_va"] / max(1, agg["ja_total_phones_va"]), 4)
    ko_tr_pauses = sum(int((r["pause_flag"][:-1] > 0.5).sum()) for r in tr_buckets.get("ko", []))

    audit = {
        "build_sec": round(time.perf_counter() - t0, 1),
        "cache_version": CACHE_VERSION,
        "train_counts": {k: len(v) for k, v in tr_buckets.items()},
        "val_counts": {k: len(v) for k, v in va_buckets.items()},
        "excluded_v4": dict(excluded_v4),
        "excluded_en_m33_emo_expresso": int(agg["excluded_en_m33_emo_expresso"]),
        "en_train_emotional_expresso": int(en_tr_bad_emo),
        "fortis_stripped_frames": int(agg["fortis_stripped"]),
        "fortis_remaining": int(fortis_rem),
        "t1_boundary_hits": int(agg["t1_bnd_hits"]),
        "ja_hts_hit_rate": ja_hts_hit_rate,
        "ja_hts_match_mean": ja_hts_match_mean,
        "ja_prompt_overlap": ja_prompt_overlap,
        "ja_long_phones_tr": int(agg["ja_long_phones_tr"]),
        "ja_long_rate_tr": ja_long_rate_tr,
        "ja_long_phones_va": int(agg["ja_long_phones_va"]),
        "ja_long_rate_va": ja_long_rate_va,
        "ja_q_utts_tr": int(agg["ja_q_utts_tr"]),
        "ja_q_utts_va": int(agg["ja_q_utts_va"]),
        "zh_q_utts_tr": int(zh_q_tr_cnt),
        "zh_q_utts_va": int(zh_q_va_cnt),
        "ko_pword_hit_rate": ko_pword_hit_rate,
        "ko_tr_spliced": len(ko_tr_spliced),
        "ko_va_spliced": len(ko_va_spliced),
        "ko_tr_internal_pauses": int(ko_tr_pauses),
        "leaked_internal_brk8": leaked_brk8,
        "f0_glitches_masked": int(agg["f0_glitches"]),
        "excluded_ja_prompt_overlap": int(agg["excluded_ja_prompt"]),
        "excluded_ar_fa_phone_dup": int(agg["excluded_ar_fa_dup"]),
        "excluded_blacklist_shards": int(agg["excluded_blacklist"]),
        "spk_overlaps": spk_overlaps,
        "cross_bucket_spk_overlaps": cross_bucket_spk_overlaps,
        "uid_overlaps": uid_overlaps,
    }
    payload = {
        "version": CACHE_VERSION,
        "train": dict(tr_buckets),
        "val": dict(va_buckets),
        "audit": audit,
    }
    atomic_torch_save(cache_path, payload)
    print(f"[P5_v23] Built clean cache {cache_path} -> audit={json.dumps(audit, ensure_ascii=False)}", flush=True)
    return payload


def main() -> None:
    assert_clean_isolation()
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--cache-path", type=Path, default=DEFAULT_CACHE_PATH)
    ap.add_argument("--rebuild", action="store_true")
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    cp = (ROOT / "outputs" / "smoke_core23_t5" / "smoke_p5_cache.pt") if (args.smoke and args.cache_path == DEFAULT_CACHE_PATH) else args.cache_path
    load_or_build_core23_prosody_cache(rebuild=(args.rebuild or args.smoke), smoke=args.smoke, cache_path=cp)


if __name__ == "__main__":
    main()
