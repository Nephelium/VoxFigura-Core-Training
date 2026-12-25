"""Phase 2.2 (`P2_2_flywheel`, Core 2.3): Unified Core 2.3 Teacher Cache, Real Contract, D2 Anchors & Vocoder Conditioning Flywheel.

Retires ALL legacy Core 1.0 JD2 caches (`ipa2tract_m33_teacher_cache_v4_strict_narrow.pt`,
Core 1.0 `inv_ckpt`/`spk_ckpt` inside `vocoder24k_full_cond_cache.pt`) by recomputing a
100% consistent Core 2.3 cache bundle strictly under `${VOXFIGURA_DATA_ROOT}/core23_clean_cache\\`:

  1. `core23_real_contract_cache.pt` (for `IPA2Tract v4.1` & `Tract2Vox V5.1` real contract):
       Re-inferred with signed-off `Vox2Tract-Lite v23` + frozen `Tract2Area-Proxy` (`ar6_f16`) +
       signed-off `Vox2Align-Lite v2.3` (`--fortis-mode freeze`) acoustic QC, full Max-Union
       anti-leakage guard, zero `U+0348` remapping, 20 ms Hann waveform voicing cues, and
       Physical Contract v2.3 (`subphase_mask`, `gamma_obs_vo`, `phi_shunt`, `u_rel`).
  2. `ipa2tract_m33_teacher_cache_v23.pt` (for `train_ipa2tract_core23.py --teacher-cache-pt`):
       Re-inferred from signed-off `Vox2Tract-Teacher stage4_v23` (or `Vox2Tract-Lite v23` when
       `--teacher-mode student`), exact drop-in schema `{created_at, caps_version, teacher_ckpt,
       aligner_ckpt, train, val}` matching `train_ipa2tract_core23.py:1022-1046`.
  3. `core23_d2_anchors_cache.pt`:
       Unified zero-`U+0348` counterfactual anchors merging `shards_m33_counterfactual_v2` (zero-F3)
       + `shards_m33_counterfactual_v22` (`F2b` 3-way stops) + `shards_m33_counterfactual_v23`
       (`D2_v23` palatal/retroflex/pharyngeal/weak-fric/native-LH) with shared `ar6_f16` & cues.
  4. `vocoder24k_full_cond_cache_v23.pt` (for `train_tract2vox_core23_v51.py --voc-cache`):
       Refreshes BOTH `m33_f16` (via `Vox2Tract-Lite v23`) AND `spk_emb_f16` (via `Vox2Spk-Lite v3.4`)
       across all 32,510 clips (`lane_a` + `lane_b` + `val_a`) while preserving raw waveforms & F0.
  5. `core23_t1_soft_relabels.pt`:
       Verifies UID coverage of Phase 1C `Vox2Align v2.3` soft relabels (or invokes
       `train_vox2align_core23.export_soft_relabels_v23` on demand if missing / `--rebuild-relabels`).

Strictly read-only on `engine/model_bundle/`, `${VOXFIGURA_DATA_ROOT}`, and `core22_clean_cache/`.
Supports `--dry-run-cpu` (zero GPU allocation, safe while another worker holds `[GPU-GRANT]`).
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import gc
import json
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys

# VoxFigura-Core-Training self-contained path bootstrap
from voxfigura_train.config import bootstrap_paths as _vf_bootstrap_paths
_vf_bootstrap_paths()
import time
from typing import Any
import unicodedata
from uuid import uuid4

import numpy as np
import onnxruntime as ort
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent
REPO_ROOT = ROOT.parents[1]
ENGINE_DIR = REPO_ROOT / "engine"
KF_PKG_DIR = ENGINE_DIR / "model_bundle" / "packages" / "kf_ipa_synth"
for p_str in (str(KF_PKG_DIR), str(ROOT), str(ENGINE_DIR)):
    if Path(p_str).is_dir() and p_str not in sys.path:
        sys.path.insert(0, p_str)

from core23_helpers import (  # noqa: E402
    CORPUS_ROOT,
    D2_ORIG_MANIFEST_PATH,
    D2_V22_MANIFEST_PATH,
    DEFAULT_PHON_PACK,
    DEFAULT_VOC_CACHE,
    OUTPUTS_DIR,
    TorchAcoustic165Core2Frontend,
    _BrowserStudentMasked,
    _append_jsonl_strict,
    _atomic_torch_save,
    _atomic_write_json_strict,
    _extract_sd,
    assert_clean_isolation_v23,
)
from kf_ipa_synth.phonetics import (  # noqa: E402
    PHON_FEAT_DIM_35,
    PHON_FEAT_NAMES_35,
    ipa_to_phon_features_35_checked,
)
from m33_contract import M33_INDEX as IDX, M33_NAMES, normalize_m33  # noqa: E402
from tract2vox_conformer_24k import HOP_16K, HOP_24K, resample_24k_to_16k_torch  # noqa: E402
from train_m33_inverter import FrozenWavLM25, Vox2TractM33Teacher  # noqa: E402
from train_tract2area_m33 import Tract2AreaProxyM33  # noqa: E402
from train_tract2vox_conformer_24k import _extract_speaker_emb_torch  # noqa: E402
from train_vox2align_m33 import Vox2AlignM33  # noqa: E402
from tt3.browser_m27_models import BrowserLightSpeakerEncoder  # noqa: E402
from vox2align_m33_vocab import (  # noqa: E402
    ALIGN_M33_VOCAB,
    LANG_SING_EN,
    LANG_SING_ZH,
    SIL_ID,
    VOCAB_SIZE,
)
from wide_f0_frontend import compute_pitch_cues_torch  # noqa: E402

assert_clean_isolation_v23()

ALIGN_MANIFEST = CORPUS_ROOT / "vox2align_m33_shards_v2_strict" / "manifest_align_m33.json"
D2_V23_MANIFEST_PATH = CORPUS_ROOT / "shards_m33_counterfactual_v23" / "manifest.json"
OUT_ROOT = CORPUS_ROOT / "core23_clean_cache"
SMOKE_OUT = OUTPUTS_DIR / "smoke_core23_flywheel"

DEFAULT_V2T_CKPT = OUTPUTS_DIR / "checkpoints" / "vox2tract_m33_v23" / "best.pt"
DEFAULT_V2T_ONNX = OUTPUTS_DIR / "staging_core23" / "models" / "Vox2Tract-Lite" / "vox2tract_lite.onnx"
DEFAULT_TEACHER_CKPT = OUTPUTS_DIR / "checkpoints" / "vox2tract_m33_teacher_v23" / "best.pt"
DEFAULT_SPK_CKPT = OUTPUTS_DIR / "checkpoints" / "vox2spk_v3_4" / "best.pt"
DEFAULT_ALIGNER_CKPT = OUTPUTS_DIR / "checkpoints" / "vox2align_m33_v23" / "best.pt"
DEFAULT_AREA_CKPT = OUTPUTS_DIR / "checkpoints" / "tract2area_m33" / "best.pt"
UCLA_BENCH_JSON = OUTPUTS_DIR / "benchmarks" / "ucla_egg_bench.json"

CKPT_TELEMETRY_DIR = OUTPUTS_DIR / "checkpoints" / "core23_flywheel"
METRICS_JSONL = OUTPUTS_DIR / "metrics" / "core23_flywheel.jsonl"
GATE_REPORT_JSON = OUTPUTS_DIR / "benchmarks" / "flywheel_v23_report.json"

# Physical Contract v2.3 subphase bits (100% identical to train_ipa2tract_core23.py)
BIT_CLOSURE = 1
BIT_RELEASE = 2
BIT_ASPIRATION = 4
BIT_VOICED = 8
BIT_UNCLOSED_STOP = 16
BIT_FINE_ANCHOR = 32
BIT_ALLOW_ORAL_OBS_CL = 64
BIT_PASSIVE_VELAR_DEVOICE = 128

FORTIS_PAIR_SYMS: tuple[tuple[str, str], ...] = (
    ("p\u0348", "p"), ("t\u0348", "t"), ("k\u0348", "k"),
    ("s\u0348", "s"), ("\u0255\u0348", "\u0255"), ("t\u0255\u0348", "t\u0255"),
)

_FORBIDDEN_GLOBAL_SOURCES = frozenset({
    "user_ref_ipa", "user_ref", "voxangeles", "gtsinger", "vocalset",
    "m4singer", "m4_opencpop", "opencpop", "usctimit", "usc_timit",
    "usc_mri", "timit_ema", "reference_library",
})
_FORBIDDEN_GLOBAL_SUBSTRS = (
    "user_ref_ipa", "user_ref", "voxangeles", "gtsinger", "vocalset",
    "m4singer", "m4_opencpop", "opencpop", "usctimit", "usc_timit",
    "usc_mri", "timit_ema", "reference_library",
)
_TRAIN_HELDOUT_PATTERNS = (
    re.compile(r"(?:^|[:_])ex04(?:$|[:_])", re.IGNORECASE),
    re.compile(r"(?:^|[:_])timit_test(?:$|[:_])", re.IGNORECASE),
    re.compile(r"(?:^|[:_])webedit_(?:f11|m04)(?:$|[:_])", re.IGNORECASE),
    re.compile(r"(?:^|[:_])ong_lip_tracking_data_\d+_zhy(?:$|[:_])", re.IGNORECASE),
    re.compile(r"(?:^|[:_])resi1247(?:$|[:_])", re.IGNORECASE),
    re.compile(r"jvs(?:08[6-9]|09\d|100)", re.IGNORECASE),
    re.compile(r"(?:^|[:_])s(?:3[7-9]|40)(?!\d)", re.IGNORECASE),
)
_MULTI_SPK_SOURCES = (
    "aishell3_mfa_narrow", "aishell3_v3_extra", "timit", "librispeech", "expresso",
    "webedit", "ong_iong", "jvs_ja", "seoul_ko", "doreco", "ucla_voice",
)
_TIER1_SRC = frozenset({
    "timit", "webedit", "ong_iong", "jsut_ja", "jvs_ja", "seoul_ko",
    "arabic_ar", "persian_fa", "doreco", "ucla_voice",
})
_TIER2_SRC = frozenset({"aishell3_mfa_narrow", "aishell3_v3_extra", "librispeech", "expresso"})
_SHORT_OK = frozenset({"ucla_voice", "webedit", "ong_iong"})
_SRC_CAPS_FULL: dict[str, int] = {
    "timit": 6000, "aishell3_mfa_narrow": 10000, "aishell3_v3_extra": 9000,
    "webedit": 7000, "ong_iong": 6000, "jsut_ja": 6000, "jvs_ja": 16000,
    "seoul_ko": 14000, "arabic_ar": 3500, "persian_fa": 2500, "doreco": 9000,
    "librispeech": 7000, "expresso": 6500, "ucla_voice": 3595,
}
_SRC_VAL_CAPS_FULL: dict[str, int] = {
    "timit": 400, "expresso": 300, "aishell3_mfa_narrow": 300, "aishell3_v3_extra": 300,
    "webedit": 150, "ong_iong": 120, "jvs_ja": 400, "seoul_ko": 400,
    "arabic_ar": 150, "persian_fa": 100, "doreco": 300,
}
_NASAL_BANK_SYMS = frozenset({"m", "n", "ɳ", "ɲ", "ŋ", "ɴ"})
_JA_PROMPT_RE = re.compile(r"(BASIC5000_\d+|VOICEACTRESS100_\d+|repeat500_\d+|travel1000_\d+|onomatopee300_\d+)", re.IGNORECASE)
_WF_SPEC = {"n_fft": 640, "win": 320, "hop": 320, "low_hz": [60, 400], "hi_hz": [2000, 7600], "power_agg": "band_sum"}
_WF_HANN_320 = np.hanning(320).astype(np.float32)
_WF_FREQS_640 = np.fft.rfftfreq(640, 1.0 / 16000.0)
_WF_M_LOW = (_WF_FREQS_640 >= 60.0) & (_WF_FREQS_640 <= 400.0)
_WF_M_HI = (_WF_FREQS_640 >= 2000.0) & (_WF_FREQS_640 <= 7600.0)
REF_DYN_BANK_SRC = ENGINE_DIR / "model_bundle" / "models" / "IPA2Tract-Lite" / "ref_dynamic_m33_bank.json"


def _build_fortis_lut() -> tuple[np.ndarray, set[int]]:
    lut = np.arange(VOCAB_SIZE, dtype=np.uint8)
    fids: set[int] = set()
    s2i = {s: i for i, s in enumerate(ALIGN_M33_VOCAB)}
    for f_sym, p_sym in FORTIS_PAIR_SYMS:
        if f_sym in s2i and p_sym in s2i:
            lut[s2i[f_sym]] = np.uint8(s2i[p_sym])
            fids.add(int(s2i[f_sym]))
    for i, sym in enumerate(ALIGN_M33_VOCAB):
        if "\u0348" in sym and i not in fids:
            fids.add(i)
    return lut, fids


def _build_vocab_feat35_matrix() -> tuple[np.ndarray, list[tuple[str, str]], list[tuple[str, str]]]:
    """Build VOCAB_SIZE x 35 PF35 table; distinguish intentional U+0303 nasalized pairs from real collisions."""
    mat = np.zeros((VOCAB_SIZE, PHON_FEAT_DIM_35), dtype=np.float32)
    for pid, sym in enumerate(ALIGN_M33_VOCAB):
        if pid == 0 or pid == SIL_ID:
            mat[pid, 0] = 1.0 if pid == SIL_ID else 0.0
            continue
        vec, ok = ipa_to_phon_features_35_checked(sym)
        if not ok:
            raise RuntimeError(f"PF35 failed to match ALIGN_M33_VOCAB[{pid}]={sym!r}")
        mat[pid] = vec
    unexpected_colls: list[tuple[str, str]] = []
    intentional_nasal_pairs: list[tuple[str, str]] = []
    for i in range(2, VOCAB_SIZE):
        if "\u0348" in ALIGN_M33_VOCAB[i]:
            continue
        si = unicodedata.normalize("NFD", ALIGN_M33_VOCAB[i])
        for j in range(i + 1, VOCAB_SIZE):
            if "\u0348" in ALIGN_M33_VOCAB[j]:
                continue
            if float(np.linalg.norm(mat[i] - mat[j])) < 1e-4:
                sj = unicodedata.normalize("NFD", ALIGN_M33_VOCAB[j])
                # phonetics.py intentionally omits manner_nasal on U+0303 nasalized vowels/approximants
                # so IPA2Tract-Lite v4/v4.1 pins VO directly without triggering [n] coronal occlusion.
                if si.replace("\u0303", "") == sj.replace("\u0303", "") and ("\u0303" in si) != ("\u0303" in sj):
                    intentional_nasal_pairs.append((ALIGN_M33_VOCAB[i], ALIGN_M33_VOCAB[j]))
                else:
                    unexpected_colls.append((ALIGN_M33_VOCAB[i], ALIGN_M33_VOCAB[j]))
    return mat, unexpected_colls, intentional_nasal_pairs


def _classify_vocab_pf35_meta(feat35_mat: np.ndarray) -> dict[int, dict[str, Any]]:
    """Exact PF35 feature & 6-zone `ar6` mapping matching `prep_core22_clean_cache.py`."""
    meta: dict[int, dict[str, Any]] = {}
    for pid in range(VOCAB_SIZE):
        sym = ALIGN_M33_VOCAB[pid]
        f = feat35_mat[pid]
        is_sil = (pid <= SIL_ID) or (float(f[0]) >= 0.5)
        is_vowel = (not is_sil) and (float(f[1]) >= 0.5) and (float(f[2]) < 0.5)
        is_affricate = (not is_sil) and (float(f[12]) >= 0.5)
        is_stop = (not is_sil) and (float(f[10]) >= 0.45 or is_affricate)
        is_glottal_stop = sym in ("ʔ", "ʡ")
        is_fric = (not is_sil) and (float(f[11]) >= 0.5)
        is_aspirated = (not is_sil) and (float(f[18]) >= 0.5)
        is_unreleased = (not is_sil) and (float(f[27]) >= 0.5)
        is_voiced = (not is_sil) and (float(f[17]) >= 0.5)
        is_nasal = (not is_sil) and (float(f[13]) >= 0.5)
        is_nasalized_vowel = (not is_sil) and ("\u0303" in unicodedata.normalize("NFD", sym))
        is_nasal_release = is_stop and (not is_glottal_stop) and (float(f[13]) > 0.1)
        is_oral_obstruent = (is_stop or is_fric) and (not is_glottal_stop) and (not is_nasal_release) and (not is_nasal)
        # 6-band ar6 indices: 0=global_min, 1=labial, 2=coronal, 3=velar/dorsal, 4=pharyngeal, 5=nasal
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
            "is_glottal_stop": is_glottal_stop,
            "is_affricate": is_affricate,
            "is_fric": is_fric,
            "is_aspirated": is_aspirated,
            "is_unreleased": is_unreleased,
            "is_voiced": is_voiced,
            "is_nasal": is_nasal,
            "is_nasalized_vowel": is_nasalized_vowel,
            "is_nasal_bank": sym in _NASAL_BANK_SYMS,
            "is_nasal_release": is_nasal_release,
            "is_oral_obstruent": is_oral_obstruent,
            "is_velar_voiced_stop": is_stop and is_voiced and (3 in zones),
            "zones": zones,
        }
    return meta


def _passes_tier2_duration_gate(ph_ids: np.ndarray) -> bool:
    T = len(ph_ids)
    if T < 35 or T > 320:
        return False
    ns_cnt = int((ph_ids != SIL_ID).sum())
    if ns_cnt < 16 or (ns_cnt / float(T)) < 0.55:
        return False
    spans: list[int] = []
    s0 = 0
    for ti in range(1, T + 1):
        if ti == T or int(ph_ids[ti]) != int(ph_ids[s0]):
            if int(ph_ids[s0]) != SIL_ID:
                spans.append(ti - s0)
            s0 = ti
    if len(spans) < 4 or max(spans) > 23 or float(np.mean(spans)) < 2.0:
        return False
    if (sum(1 for d in spans if d == 1) / float(len(spans))) > 0.35:
        return False
    return True


def _normalize_ja_prompt_key(source: str, utt_id: str) -> str:
    u = re.sub(r"_c\d+$", "", str(utt_id or "").strip().lower())
    if source == "jsut_ja":
        return re.sub(r"^jsut_ja_", "", u)
    if source == "jvs_ja":
        return re.sub(r"^jvs_ja_jvs\d+_(?:nonpara30|parallel100)_", "", u)
    return u


def _extract_true_speaker(src: str, spk: str, uid: str) -> str:
    s_low = src.strip().lower()
    u_low = uid.strip().lower()
    sp_low = spk.strip().lower()
    if s_low in ("aishell3_mfa_narrow", "aishell3_v3_extra"):
        m = re.search(r"(ssb\d{4})", u_low)
        return m.group(1) if m else sp_low
    if s_low == "ong_iong":
        m = re.search(r"ong_lip_tracking_data_\d+_([a-z0-9]+)_", u_low)
        return m.group(1) if m else sp_low
    if s_low == "webedit":
        m = re.search(r"webedit_([fm]\d+)", u_low)
        return m.group(1) if m else sp_low
    if s_low == "expresso":
        m = re.search(r"(ex\d+)", f"{sp_low}_{u_low}")
        return m.group(1) if m else sp_low
    if s_low == "jvs_ja":
        m = re.search(r"(jvs\d+)", f"{sp_low}_{u_low}")
        return m.group(1) if m else sp_low
    if s_low == "seoul_ko":
        m = re.search(r"(s\d+)", f"{sp_low}_{u_low}")
        return m.group(1) if m else sp_low
    if s_low == "timit":
        m = re.search(r"dr\d_([fm][a-z0-9]{4})", u_low)
        return m.group(1) if m else sp_low
    return sp_low


def _load_ucla_heldout_speakers() -> set[str]:
    out: set[str] = {"miao:f1", "gujarati:f10", "gujarati:m1"}
    if UCLA_BENCH_JSON.is_file():
        d = json.loads(UCLA_BENCH_JSON.read_text(encoding="utf-8"))
        excl = d.get("heldout_speakers_exclude_from_train")
        if isinstance(excl, dict):
            for lang, spks in excl.items():
                for s in (spks or ()):
                    out.add(f"{lang}:{s}".strip().lower())
        for it in d.get("items", []):
            sp = str(it.get("speaker") or it.get("spk_id") or "").strip().lower()
            if sp:
                out.add(sp)
                out.add(sp.replace("ucla_voice:", "").replace("ucla:", ""))
    return out


def _is_global_forbidden(src: str, spk: str, uid: str, lid: int, ucla_heldout: set[str]) -> str | None:
    sl, spl, ul = src.strip().lower(), spk.strip().lower(), uid.strip().lower()
    if sl in _FORBIDDEN_GLOBAL_SOURCES or lid in (LANG_SING_ZH, LANG_SING_EN) or "sing" in sl:
        return f"src:{sl}"
    joined = f"{sl} {spl} {ul}"
    for sub in _FORBIDDEN_GLOBAL_SUBSTRS:
        if sub in joined:
            return f"sub:{sub}"
    if "usc" in sl or "usc" in ul:
        return "sub:usc"
    sp_bare = re.sub(r"^(?:ucla_voice|ucla):", "", spl)
    u_bare = re.sub(r"^(?:ucla_voice|ucla)_", "", ul)
    if spl in ucla_heldout or sp_bare in ucla_heldout:
        return "ucla_heldout"
    for uh in ucla_heldout:
        uh_u = uh.replace(":", "_")
        if u_bare.startswith(uh_u + "_") or (f"_{uh_u}_") in u_bare or u_bare == uh_u:
            return "ucla_heldout"
    return None


def _is_train_heldout(src: str, spk: str, uid: str) -> str | None:
    joined = f"{src} {spk} {uid}"
    for pat in _TRAIN_HELDOUT_PATTERNS:
        if pat.search(joined):
            return f"pat:{pat.pattern[:18]}"
    return None


def _compute_waveform_voicing_cues_np(
    wav_16k: np.ndarray,
    phone_ids: np.ndarray,
    f0_hz: np.ndarray,
    is_vowel_lut: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Exact 20 ms non-overlapping Hann 16 kHz waveform cues matching `prep_core22_clean_cache.py`."""
    T = len(phone_ids)
    n_req = T * HOP_16K
    w = np.asarray(wav_16k[:n_req], dtype=np.float32)
    if len(w) < n_req:
        w = np.pad(w, (0, n_req - len(w)))
    fr = w.reshape(T, HOP_16K) * _WF_HANN_320[None, :]
    sp = np.abs(np.fft.rfft(fr, n=640, axis=-1)) ** 2
    e_low_db = 10.0 * np.log10(sp[:, _WF_M_LOW].sum(axis=-1) + 1e-10)
    e_hi_db = 10.0 * np.log10(sp[:, _WF_M_HI].sum(axis=-1) + 1e-10)
    lh_ratio = np.clip(e_low_db - e_hi_db, -60.0, 60.0).astype(np.float16)

    voiced_ok = (f0_hz[:T] > 20.0) & (e_low_db > -55.0)
    if int(voiced_ok.sum()) >= 2:
        utt_ref = float(np.median(e_low_db[voiced_ok]))
    else:
        utt_ref = float(np.clip(np.percentile(e_low_db, 85), -60.0, 0.0))

    vow_active = is_vowel_lut[np.clip(phone_ids[:T], 0, VOCAB_SIZE - 1)] & (e_low_db > -60.0)
    local_ref = np.full(T, utt_ref, dtype=np.float64)

    # Contiguous non-SIL speech islands prevent cross-pause reference bleeding
    ns_mask = phone_ids[:T] != SIL_ID
    idx = 0
    while idx < T:
        if not ns_mask[idx]:
            idx += 1
            continue
        j = idx
        while j < T and ns_mask[j]:
            j += 1
        centers: list[float] = []
        meds: list[float] = []
        k = idx
        while k < j:
            if not vow_active[k]:
                k += 1
                continue
            ke = k
            while ke < j and vow_active[ke]:
                ke += 1
            centers.append(0.5 * (k + ke - 1))
            meds.append(float(np.median(e_low_db[k:ke])))
            k = ke
        if centers:
            local_ref[idx:j] = np.interp(np.arange(idx, j, dtype=np.float64), centers, meds)
        else:
            isl_v = voiced_ok[idx:j]
            if int(isl_v.sum()) >= 2:
                local_ref[idx:j] = float(np.median(e_low_db[idx:j][isl_v]))
        idx = j

    low_rel = np.clip(e_low_db - local_ref, -60.0, 40.0).astype(np.float16)
    if not (np.all(np.isfinite(low_rel)) and np.all(np.isfinite(lh_ratio))):
        raise ValueError("Non-finite waveform cue generated")
    return low_rel, lh_ratio


def _compute_physical_contract_v23(
    records: list[dict[str, Any]],
    stop_meta: dict[int, dict[str, Any]],
    *,
    collect_bank: bool = False,
    closure_cand: dict[int, list[tuple[float, np.ndarray]]] | None = None,
    asp_cand: dict[int, list[tuple[float, np.ndarray]]] | None = None,
    steady_cand: dict[int, list[np.ndarray]] | None = None,
    steady_cand_clean: dict[int, list[np.ndarray]] | None = None,
) -> dict[str, Any]:
    """Compute Physical Contract v2.3 globally (100% parity with `prep_core22_clean_cache.py`)."""
    ra_idx, asp_idx, pr_idx = IDX["RA"], IDX["ASP_G"], IDX["PR"]
    res_rng = np.random.default_rng(20261224)
    seen_cl: dict[int, int] = defaultdict(int)
    seen_asp: dict[int, int] = defaultdict(int)
    seen_st: dict[int, int] = defaultdict(int)
    seen_sc: dict[int, int] = defaultdict(int)

    def _r_add(bank: dict[int, list[Any]], seen: dict[int, int], pid: int, item: Any, cap: int) -> None:
        seen[pid] += 1
        lst = bank[pid]
        if len(lst) < cap:
            lst.append(item)
        else:
            j = int(res_rng.integers(0, seen[pid]))
            if j < cap:
                lst[j] = item

    def _sigmoid(x: np.ndarray) -> np.ndarray:
        xc = np.clip(x.astype(np.float64), -30.0, 30.0)
        return 1.0 / (1.0 + np.exp(-xc))

    # Pass 1: reclaim post-pause stop closures + gather per-speaker area stats
    spk_cl_vals: dict[str, list[float]] = defaultdict(list)
    spk_vow_vals: dict[str, list[float]] = defaultdict(list)
    pre_phs: list[np.ndarray] = []

    for rec in records:
        T = int(rec["n_frames"])
        ph = rec["phone_ids"][:T].astype(np.uint8).copy()
        ar6 = rec["ar6_f16"][:T].astype(np.float32)
        m33_n = rec["m33_f16"][:T].astype(np.float32)
        pr_pa = (m33_n[:, pr_idx] + 1.0) * 800.0
        spk = str(rec.get("spk_id") or rec.get("source") or "unk")

        s0 = 0
        raw_runs: list[tuple[int, int, int]] = []
        for ti in range(1, T + 1):
            if ti == T or ph[ti] != ph[s0]:
                raw_runs.append((s0, ti, int(ph[s0])))
                s0 = ti
        if str(rec.get("source", "")) not in ("d2_counterfactual", "d2_f2b", "d2_v23"):
            for r_idx, (rs0, rti, pid) in enumerate(raw_runs):
                if rs0 <= 0 or r_idx == 0 or pid >= VOCAB_SIZE:
                    continue
                prev_s0, prev_ti, prev_pid = raw_runs[r_idx - 1]
                if prev_pid != SIL_ID or prev_ti != rs0 or (not stop_meta[pid]["is_stop"]) or stop_meta[pid]["is_glottal_stop"]:
                    continue
                if prev_s0 > 0 and (prev_ti - prev_s0) <= 1:
                    continue
                zones = stop_meta[pid]["zones"]
                reclaim_lo = max(prev_s0 + (1 if (prev_ti - prev_s0) > 1 else 0), rs0 - 3)
                a_at_s0 = float(ar6[rs0, zones[0]]) if len(zones) == 1 else float(min(ar6[rs0, zones[0]], ar6[rs0, zones[1]]))
                k = rs0 - 1
                while k >= reclaim_lo:
                    a_k = float(ar6[k, zones[0]]) if len(zones) == 1 else float(min(ar6[k, zones[0]], ar6[k, zones[1]]))
                    if a_k <= 0.14 and (a_k <= 0.08 or a_k < a_at_s0 * 0.75) and float(pr_pa[k]) >= 280.0:
                        ph[k] = np.uint8(pid)
                        k -= 1
                    else:
                        break

        for t in range(T):
            pid = int(ph[t])
            if pid >= VOCAB_SIZE:
                continue
            m = stop_meta[pid]
            if m["is_vowel"]:
                if len(spk_vow_vals[spk]) < 6000:
                    spk_vow_vals[spk].append(float(ar6[t, 0]))
            elif (not m["is_sil"]) and (not m["is_glottal_stop"]):
                zones = m["zones"]
                ap = float(ar6[t, zones[0]]) if len(zones) == 1 else float(min(ar6[t, zones[0]], ar6[t, zones[1]]))
                if len(spk_cl_vals[spk]) < 6000:
                    spk_cl_vals[spk].append(ap)
        pre_phs.append(ph)

    spk_refs: dict[str, tuple[float, float]] = {}
    for spk in set(spk_cl_vals.keys()) | set(spk_vow_vals.keys()):
        cl_list = spk_cl_vals.get(spk, [])
        vw_list = spk_vow_vals.get(spk, [])
        a_cl = float(np.clip(np.percentile(cl_list, 5), 0.005, 0.25)) if len(cl_list) >= 8 else 0.03
        a_vw = float(np.clip(np.percentile(vw_list, 75), 0.45, 4.00)) if len(vw_list) >= 8 else 1.80
        if a_vw <= a_cl + 0.15:
            a_vw = a_cl + 1.20
        spk_refs[spk] = (a_cl, a_vw)

    fine_count = 0
    oral_total = oral_unclosed = 0
    timit_oral_total = timit_oral_unclosed = 0
    aishell3_oral_total = aishell3_oral_unclosed = 0
    aff_total = aff_unclosed = 0

    for rec, ph in zip(records, pre_phs):
        T = int(rec["n_frames"])
        ar6 = rec["ar6_f16"][:T].astype(np.float32)
        m33_n = rec["m33_f16"][:T].astype(np.float32)
        asp_01 = (m33_n[:, asp_idx] + 1.0) * 0.5
        ra_phys = m33_n[:, ra_idx]
        src_l = str(rec.get("source", "")).lower()
        spk = str(rec.get("spk_id") or src_l or "unk")
        a_cl_ref, a_vow_ref = spk_refs.get(spk, (0.03, 1.80))
        ln_cl = math.log(a_cl_ref + 0.01)
        ln_span = max(0.25, math.log(a_vow_ref + 0.01) - ln_cl)

        gamma_vo = _sigmoid((ra_phys - 0.12) / 0.05).astype(np.float16)
        submask = np.zeros(T, dtype=np.uint8)
        if bool(rec.get("is_fine_anchor", False)):
            submask |= BIT_FINE_ANCHOR
            fine_count += 1
        phi_shunt = np.zeros(T, dtype=np.float32)
        a_prim_all = ar6[:, 0].copy()
        is_clean_pose_src = src_l != "ucla_voice"

        s0 = 0
        prev_pid = SIL_ID
        for ti in range(1, T + 1):
            if ti == T or ph[ti] != ph[s0]:
                pid = int(ph[s0])
                next_pid = int(ph[ti]) if ti < T else SIL_ID
                adj_nasal = (prev_pid < VOCAB_SIZE and stop_meta[prev_pid]["is_nasal"]) or (
                    next_pid < VOCAB_SIZE and stop_meta[next_pid]["is_nasal"]
                )
                span = ti - s0
                m = stop_meta[pid] if pid < VOCAB_SIZE else stop_meta[SIL_ID]
                zones = m["zones"]
                a_p = ar6[s0:ti, zones[0]] if len(zones) == 1 else np.minimum(ar6[s0:ti, zones[0]], ar6[s0:ti, zones[1]])
                a_prim_all[s0:ti] = a_p

                if m["is_voiced"]:
                    submask[s0:ti] |= BIT_VOICED

                t_cl_end = s0
                has_true_closure = False
                if m["is_stop"] and (not m["is_glottal_stop"]):
                    is_aff = bool(m["is_affricate"])
                    cl_thresh = 0.16 if is_aff else 0.14
                    frame_thresh = 0.17 if is_aff else 0.15
                    search_hi = max(1, span - 1) if (not m["is_unreleased"] and span > 1) else span
                    rel_min = int(np.argmin(a_p[:search_hi]))
                    a_min = float(a_p[rel_min])
                    has_true_closure = a_min <= cl_thresh

                    if span >= 2:
                        oral_total += 1
                        if not has_true_closure:
                            oral_unclosed += 1
                        if src_l == "timit":
                            timit_oral_total += 1
                            if not has_true_closure:
                                timit_oral_unclosed += 1
                        elif src_l in ("aishell3_mfa_narrow", "aishell3_v3_extra"):
                            aishell3_oral_total += 1
                            if not has_true_closure:
                                aishell3_oral_unclosed += 1
                        if is_aff:
                            aff_total += 1
                            if not has_true_closure:
                                aff_unclosed += 1

                    if not has_true_closure:
                        submask[s0:ti] |= BIT_UNCLOSED_STOP
                        if m["is_aspirated"]:
                            for af_i in range(s0, ti):
                                if float(asp_01[af_i]) >= 0.16:
                                    submask[af_i] |= BIT_ASPIRATION
                    elif m["is_unreleased"] or span == 1:
                        submask[s0:ti] |= BIT_CLOSURE
                        if not m["is_unreleased"]:
                            submask[ti - 1] |= BIT_RELEASE
                        t_cl_end = ti
                    else:
                        max_cl_len = max(1, span - (2 if (m["is_aspirated"] or is_aff) and span >= 4 else 1))
                        cl_len = min(max_cl_len, rel_min + 1)
                        thresh_open = min(cl_thresh, max(0.05 if is_aff else 0.04, a_min * 1.8))
                        asp_s = asp_01[s0:ti]
                        while cl_len < max_cl_len and float(a_p[cl_len]) <= thresh_open and float(asp_s[cl_len]) < 0.16:
                            cl_len += 1
                        t_cl_end = s0 + cl_len
                        for cf_i in range(s0, t_cl_end):
                            if float(a_p[cf_i - s0]) <= frame_thresh or cf_i == s0 + rel_min:
                                submask[cf_i] |= BIT_CLOSURE
                        submask[t_cl_end] |= BIT_RELEASE
                        if (m["is_aspirated"] or is_aff) and (ti - t_cl_end) == 1:
                            submask[t_cl_end] |= BIT_ASPIRATION
                        elif (t_cl_end + 1) < ti:
                            submask[t_cl_end + 1 : ti] |= (BIT_ASPIRATION if (m["is_aspirated"] or is_aff) else BIT_RELEASE)

                    if (prev_pid != SIL_ID) and (not m["is_nasal_release"]):
                        cl_core = (submask[s0:ti] & BIT_CLOSURE) != 0
                        submask[s0:ti][cl_core] |= BIT_ALLOW_ORAL_OBS_CL
                        if m["is_velar_voiced_stop"] and span >= 2:
                            half_pt = s0 + span // 2
                            submask[half_pt:ti] |= BIT_PASSIVE_VELAR_DEVOICE

                if m["is_oral_obstruent"]:
                    a_nas = np.maximum(ar6[s0:ti, 5].astype(np.float64), 0.0)
                    a_or = np.maximum(a_p.astype(np.float64), 0.0)
                    sig_or = _sigmoid((a_or - 0.14) / 0.03)
                    phi_shunt[s0:ti] = (a_nas / (a_nas + 0.25 * a_or + 0.08 * sig_or + 0.005)).astype(np.float32)

                if (
                    collect_bank and is_clean_pose_src and 1 < pid < VOCAB_SIZE and span >= 2
                    and closure_cand is not None and asp_cand is not None
                    and steady_cand is not None and steady_cand_clean is not None
                ):
                    if m["is_stop"] and (not m["is_glottal_stop"]):
                        if has_true_closure and t_cl_end > s0:
                            cl_sub = max(1, t_cl_end - s0)
                            k_cl = int(np.argmin(a_p[:cl_sub]))
                            _r_add(closure_cand, seen_cl, pid, (float(a_p[k_cl]), m33_n[s0 + k_cl].copy()), 4000)
                        rel_mask = (submask[s0:ti] & (BIT_RELEASE | BIT_ASPIRATION)) != 0
                        if rel_mask.any():
                            rel_idxs = np.flatnonzero(rel_mask)
                            if m["is_aspirated"]:
                                sc = asp_01[s0:ti][rel_idxs] - (0.35 * np.maximum(0.0, ra_phys[s0:ti][rel_idxs]) if not m["is_voiced"] else 0.0)
                                k_post = int(rel_idxs[int(np.argmax(sc))])
                            else:
                                k_post = int(rel_idxs[len(rel_idxs) // 2])
                            _r_add(asp_cand, seen_asp, pid, (float(asp_01[s0 + k_post]), m33_n[s0 + k_post].copy()), 3000)
                    else:
                        if m["is_nasal"]:
                            k_nas = int(np.argmin(a_p))
                            _r_add(closure_cand, seen_cl, pid, (float(a_p[k_nas]), m33_n[s0 + k_nas].copy()), 4000)
                        mid = (s0 + ti) // 2
                        is_nonnasal_oral = (not m["is_nasal"]) and (not m["is_nasalized_vowel"])
                        if (not adj_nasal) and is_nonnasal_oral:
                            _r_add(steady_cand_clean, seen_sc, pid, m33_n[mid].copy(), 1500)
                        if (not m["is_vowel"]) or (not is_nonnasal_oral) or (not adj_nasal):
                            _r_add(steady_cand, seen_st, pid, m33_n[mid].copy(), 1500)
                elif collect_bank and is_clean_pose_src and pid == SIL_ID and steady_cand is not None:
                    _r_add(steady_cand, seen_st, SIL_ID, m33_n[(s0 + ti) // 2].copy(), 1500)

                prev_pid = pid
                s0 = ti

        u_rel = np.clip((np.log(np.maximum(a_prim_all, 0.0) + 0.01) - ln_cl) / ln_span, -0.25, 1.50).astype(np.float16)
        rec["phone_ids"] = ph
        rec["gamma_obs_vo"] = gamma_vo
        rec["subphase_mask"] = submask
        rec["phi_shunt"] = phi_shunt.astype(np.float16)
        rec["u_rel"] = u_rel

    return {
        "fine_anchors": fine_count,
        "total": len(records),
        "oral_stops": oral_total,
        "oral_unclosed_pct": round(100.0 * oral_unclosed / max(1, oral_total), 2) if oral_total else None,
        "timit_oral_unclosed_pct": round(100.0 * timit_oral_unclosed / max(1, timit_oral_total), 2) if timit_oral_total else None,
        "aishell3_oral_unclosed_pct": round(100.0 * aishell3_oral_unclosed / max(1, aishell3_oral_total), 2) if aishell3_oral_total else None,
        "affricates": aff_total,
        "affricate_unclosed_pct": round(100.0 * aff_unclosed / max(1, aff_total), 2) if aff_total else None,
    }


def _update_status_ledger(
    *,
    status: str,
    note: str,
    step: int = 0,
    total_steps: int = 4,
    gate_pass: bool | None = None,
    gpu_owner: str | None = None,
    event_text: str | None = None,
    event_level: str = "info",
    metrics: dict[str, Any] | None = None,
) -> None:
    status_py = ROOT / "core23_status.py"
    if not status_py.is_file():
        return
    try:
        cmd = [
            sys.executable, "-B", str(status_py), "set",
            "--stage", "P2_2_flywheel",
            "--status", status,
            "--owner", "prosody-data-expert",
            "--note", note,
            "--ckpt-dir", "outputs/checkpoints/core23_flywheel",
            "--log-file", "outputs/checkpoints/core23_flywheel/run.log",
            "--metrics-file", "outputs/metrics/core23_flywheel.jsonl",
            "--gate-report", "outputs/benchmarks/flywheel_v23_report.json",
            "--step", str(step),
            "--total-steps", str(total_steps),
        ]
        if gate_pass is not None:
            cmd.extend(["--gate-pass", "true" if gate_pass else "false"])
        if metrics:
            cmd.extend(["--metrics-json", json.dumps(metrics, ensure_ascii=False)])
        subprocess.run(cmd, check=False, capture_output=True)
        if gpu_owner is not None:
            subprocess.run(
                [sys.executable, "-B", str(status_py), "gpu", "--owner", gpu_owner, "--stage", "P2_2_flywheel"],
                check=False,
                capture_output=True,
            )
        if event_text:
            subprocess.run(
                [
                    sys.executable, "-B", str(status_py), "event",
                    "--stage", "P2_2_flywheel",
                    "--agent", "prosody-data-expert",
                    "--level", event_level,
                    "--text", event_text,
                ],
                check=False,
                capture_output=True,
            )
    except Exception:
        pass


@torch.inference_mode()
def _infer_v2t_and_ar6_chunk(
    chunk: list[dict[str, Any]],
    ac_fe: TorchAcoustic165Core2Frontend,
    student: _BrowserStudentMasked,
    area_proxy: Tract2AreaProxyM33,
    device: torch.device,
    *,
    aligner: Vox2AlignM33 | None = None,
    teacher_bundle: tuple[FrozenWavLM25, Vox2TractM33Teacher] | None = None,
    ort_sess: ort.InferenceSession | None = None,
    bsz: int = 32,
) -> tuple[list[dict[str, Any]], dict[str, dict[str, int]], float | None, float | None, float | None]:
    """Batch-infer exact FP32 `m33_f16`/`ar6_f16` + optional Tier-2 aligner QC & Teacher `teacher_m33_f16`."""
    order = sorted(range(len(chunk)), key=lambda i: int(chunk[i]["n_frames"]))
    batches: list[list[dict[str, Any]]] = []
    cur: list[dict[str, Any]] = []
    for idx in order:
        r = chunk[idx]
        T = int(r["n_frames"])
        if cur and (len(cur) >= bsz or (T - int(cur[0]["n_frames"])) > 10 or (len(cur) + 1) * T > 6400):
            batches.append(cur)
            cur = []
        cur.append(r)
    if cur:
        batches.append(cur)

    qc_stats: dict[str, dict[str, int]] = defaultdict(lambda: {"seen": 0, "kept": 0})
    kept: list[dict[str, Any]] = []
    onnx_mae: float | None = None
    pad_mae: float | None = None
    ar6_mae: float | None = None
    did_parity = False

    for b in batches:
        B = len(b)
        T_max = max(int(r["n_frames"]) for r in b)
        wav_b = torch.zeros((B, T_max * HOP_16K), dtype=torch.float32, device=device)
        f0_b = torch.zeros((B, T_max), dtype=torch.float32, device=device)
        vf_b = torch.zeros((B, T_max), dtype=torch.bool, device=device)
        vm_b = torch.zeros((B, T_max), dtype=torch.bool, device=device)
        for bi, r in enumerate(b):
            T = int(r["n_frames"])
            w = r["wav_i16"][: T * HOP_16K].astype(np.float32) * (1.0 / 32767.0)
            wav_b[bi, : len(w)] = torch.from_numpy(w).to(device, non_blocking=True)
            f0_np = r["f0_q16"][:T].astype(np.float32) * (1.0 / 16.0)
            v_np = f0_np > 19.0
            f0_b[bi, :T] = torch.from_numpy(np.where(v_np, f0_np, 120.0).astype(np.float32)).to(device, non_blocking=True)
            vf_b[bi, :T] = torch.from_numpy(v_np).to(device, non_blocking=True)
            vm_b[bi, :T] = True

        # Exact FP32 frontend + student + area_proxy (zero VTLN, matches Core 2.2 ONNX parity)
        ac165, _ = ac_fe(wav_b, vm_b)
        pitch4 = compute_pitch_cues_torch(wav_b, f0_b, vf_b)
        m33_pred, _ = student(ac165, pitch4, valid_mask=vm_b)
        ar6_pred, _ = area_proxy(m33_pred[..., :20])

        if (ort_sess is not None) and (not did_parity) and (B >= 2) and (int(b[0]["n_frames"]) < T_max):
            diffs_o, diffs_p = [], []
            for bi in (0, B - 1):
                Ti = int(b[bi]["n_frames"])
                pt_b1, _ = student(ac165[bi : bi + 1, :Ti], pitch4[bi : bi + 1, :Ti], None)
                pt_pad = torch.clamp(m33_pred[bi, :Ti].float(), -1.0, 1.0).cpu().numpy()
                pt_unpad = torch.clamp(pt_b1[0].float(), -1.0, 1.0).cpu().numpy()
                ort_c, _ = ort_sess.run(None, {
                    "acoustic_165": ac165[bi : bi + 1, :Ti].cpu().numpy(),
                    "pitch_4": pitch4[bi : bi + 1, :Ti].cpu().numpy(),
                })
                diffs_p.append(float(np.mean(np.abs(pt_pad - pt_unpad))))
                diffs_o.append(float(np.mean(np.abs(pt_pad - ort_c[0]))))
            pad_mae = max(diffs_p)
            onnx_mae = max(diffs_o)
            m33_f16_t = torch.from_numpy(np.clip(m33_pred[:, :, :20].float().cpu().numpy(), -1.0, 1.0).astype(np.float16)).to(device).float()
            az6_rt, _ = area_proxy(m33_f16_t)
            ar6_mae = max(
                float(np.mean(np.abs(
                    ar6_pred[bi, : int(b[bi]["n_frames"])].float().clamp_min(0.0).cpu().numpy().astype(np.float16).astype(np.float32)
                    - az6_rt[bi, : int(b[bi]["n_frames"])].float().clamp_min(0.0).cpu().numpy()
                )))
                for bi in (0, B - 1)
            )
            did_parity = True

        t2_top1_np = t2_top2_np = t2_gtp_np = None
        if aligner is not None and any(int(r.get("tier", 1)) == 2 for r in b):
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                lt = torch.tensor([int(r["lang_id"]) for r in b], device=device, dtype=torch.long)
                a_out = aligner(ac165, pitch4, lt, vm_b)
                probs = torch.softmax(a_out["phone_frame"].float(), dim=-1)
                top2_idx = torch.topk(probs, k=2, dim=-1).indices
                gt_pad = np.zeros((B, T_max), dtype=np.int64)
                for bi, r in enumerate(b):
                    if int(r.get("tier", 1)) == 2:
                        Ti = int(r["n_frames"])
                        gt_pad[bi, :Ti] = np.clip(r["phone_ids"][:Ti].astype(np.int64), 0, VOCAB_SIZE - 1)
                gt_t = torch.from_numpy(gt_pad).to(device, non_blocking=True)
                t2_top1_np = (top2_idx[:, :, 0] == gt_t).cpu().numpy()
                t2_top2_np = ((top2_idx[:, :, 0] == gt_t) | (top2_idx[:, :, 1] == gt_t)).cpu().numpy()
                t2_gtp_np = probs.gather(-1, gt_t.unsqueeze(-1)).squeeze(-1).cpu().numpy()

        t_m33_np: np.ndarray | None = None
        if teacher_bundle is not None:
            wavlm, teacher = teacher_bundle
            feats25 = wavlm.extract(wav_b)[:, :, :T_max, :]
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                t_out = teacher(feats25, ac165, pitch4, valid_mask=vm_b)
            t_ctrl = t_out[0] if isinstance(t_out, (tuple, list)) else t_out["m33"]
            t_m33_np = t_ctrl.float().clamp(-1.0, 1.0).cpu().numpy().astype(np.float16)

        m33_np = m33_pred.float().clamp(-1.0, 1.0).cpu().numpy().astype(np.float16)
        ar6_np = ar6_pred.float().clamp_min(0.0).cpu().numpy().astype(np.float16)

        for bi, r in enumerate(b):
            T = int(r["n_frames"])
            src = str(r.get("source", "unknown"))
            qc_stats[src]["seen"] += 1
            ph_i = r["phone_ids"][:T].astype(np.uint8)
            if int(r.get("tier", 1)) == 2 and t2_top1_np is not None:
                ns = ph_i != SIL_ID
                if int(ns.sum()) < 16:
                    r.pop("wav_i16", None)
                    continue
                top1 = float(t2_top1_np[bi, :T][ns].mean())
                top2 = float(t2_top2_np[bi, :T][ns].mean())
                gtp = float(t2_gtp_np[bi, :T][ns].mean())
                ok = (
                    (top1 >= 0.75 and top2 >= 0.86 and gtp >= 0.60)
                    if src in ("aishell3_mfa_narrow", "aishell3_v3_extra")
                    else (top1 >= 0.78 and top2 >= 0.88 and gtp >= 0.65)
                )
                if not ok:
                    r.pop("wav_i16", None)
                    continue
            if not (np.all(np.isfinite(m33_np[bi, :T])) and np.all(np.isfinite(ar6_np[bi, :T]))):
                raise ValueError(f"Non-finite GPU output on {r.get('utt_id')}")
            qc_stats[src]["kept"] += 1
            r["m33_f16"] = m33_np[bi, :T].copy()
            r["ar6_f16"] = ar6_np[bi, :T].copy()
            if t_m33_np is not None:
                r["teacher_m33_f16"] = t_m33_np[bi, :T].copy()
            kept.append(r)

    return kept, {k: dict(v) for k, v in qc_stats.items()}, onnx_mae, pad_mae, ar6_mae


def _extract_aligner_base_sd(raw_obj: dict[str, Any]) -> dict[str, torch.Tensor]:
    """Extract `Vox2AlignM33` base weights from either bare `Vox2AlignM33` or `Vox2AlignCore23` (`aligner.*`) ckpts."""
    sd = _extract_sd(raw_obj)
    if any(k.startswith("aligner.") for k in sd):
        return {k[len("aligner."):]: v for k, v in sd.items() if k.startswith("aligner.")}
    return sd


@torch.inference_mode()
def _refresh_cond_split_exact_len(
    raw_list: list[dict[str, Any]],
    *,
    is_24k: bool,
    ac_fe: TorchAcoustic165Core2Frontend,
    student: _BrowserStudentMasked,
    spk_model: BrowserLightSpeakerEncoder,
    device: torch.device,
    bsz: int = 64,
) -> tuple[list[dict[str, Any]], list[float], list[float]]:
    """Exact-length bucketed refresh of `m33_f16` + `spk_emb_f16` (ZERO right-padding into Vox2Spk CMN/pooling)."""
    buckets: dict[tuple[int, int], list[int]] = defaultdict(list)
    for idx, r in enumerate(raw_list):
        T = int(len(r["f0_f16"]))
        wlen = int(len(r["wav_i16"]))
        buckets[(T, wlen)].append(idx)

    out_list: list[dict[str, Any] | None] = [None] * len(raw_list)
    m33_mae_vs_old: list[float] = []
    spk_cos_vs_old: list[float] = []

    for (T, _wlen), idxs in buckets.items():
        for s0 in range(0, len(idxs), bsz):
            sub_idxs = idxs[s0 : s0 + bsz]
            B = len(sub_idxs)
            w16_list: list[torch.Tensor] = []
            f0_list: list[np.ndarray] = []
            vf_list: list[np.ndarray] = []
            for idx in sub_idxs:
                r = raw_list[idx]
                w = torch.from_numpy(r["wav_i16"].astype(np.float32) * (1.0 / 32767.0)).to(device)
                w16 = resample_24k_to_16k_torch(w.unsqueeze(0)).squeeze(0) if is_24k else w
                w16_list.append(w16)
                f0_np = r["f0_f16"].astype(np.float32)
                vf_np = r["vf0"].astype(bool)
                f0_list.append(np.where(vf_np, f0_np, 120.0).astype(np.float32))
                vf_list.append(vf_np)

            # All items in this bucket share identical exact sample length -> zero right-padding!
            min_w16 = min(int(t.numel()) for t in w16_list)
            wav_spk_b = torch.stack([t[:min_w16] for t in w16_list], dim=0)
            req_l = T * HOP_16K
            if min_w16 >= req_l:
                wav_v2t_b = wav_spk_b[:, :req_l]
            else:
                wav_v2t_b = F.pad(wav_spk_b, (0, req_l - min_w16))
            f0_b = torch.from_numpy(np.stack(f0_list, axis=0)).to(device)
            vf_b = torch.from_numpy(np.stack(vf_list, axis=0)).to(device)

            ac165, _ = ac_fe(wav_v2t_b, None)
            pitch4 = compute_pitch_cues_torch(wav_v2t_b, f0_b, vf_b)
            m33_p, _ = student(ac165, pitch4, valid_mask=None)
            spk_e = _extract_speaker_emb_torch(spk_model, wav_spk_b)
            m33_np = m33_p.float().clamp(-1.0, 1.0).cpu().numpy().astype(np.float16)
            spk_np = F.normalize(spk_e.float(), dim=-1).cpu().numpy().astype(np.float16)

            for bi, idx in enumerate(sub_idxs):
                r = raw_list[idx]
                old_m33 = r.get("m33_f16")
                if old_m33 is not None and len(old_m33) >= T and len(m33_mae_vs_old) < 4000:
                    m33_mae_vs_old.append(float(np.mean(np.abs(m33_np[bi, :T].astype(np.float32) - old_m33[:T].astype(np.float32)))))
                old_spk = r.get("spk_emb_f16")
                if old_spk is not None and len(spk_cos_vs_old) < 4000:
                    o_f = old_spk.astype(np.float32)
                    o_n = float(np.linalg.norm(o_f))
                    if o_n > 1e-6:
                        spk_cos_vs_old.append(float(np.dot(spk_np[bi].astype(np.float32), o_f / o_n)))
                rec_new = dict(r)
                rec_new["m33_f16"] = m33_np[bi, :T].copy()
                rec_new["spk_emb_f16"] = spk_np[bi].copy()
                out_list[idx] = rec_new

    return [x for x in out_list if x is not None], m33_mae_vs_old, spk_cos_vs_old


@torch.inference_mode()
def _refresh_vocoder_cond_cache_v23(
    src_voc_cache: Path,
    dst_voc_cache: Path,
    ac_fe: TorchAcoustic165Core2Frontend,
    student: _BrowserStudentMasked,
    spk_model: BrowserLightSpeakerEncoder,
    device: torch.device,
    *,
    v2t_ckpt_str: str,
    spk_ckpt_str: str,
    smoke: bool,
) -> dict[str, Any]:
    """Exact-length bucketed refresh of `m33_f16` (Vox2Tract v23) + `spk_emb_f16` (Vox2Spk v3.4)."""
    vc = torch.load(str(src_voc_cache), map_location="cpu", weights_only=False)
    out_doc: dict[str, Any] = {
        "created_at": round(time.time(), 3),
        "version": "vocoder24k_full_cond_cache_v23",
        "inv_ckpt": v2t_ckpt_str,
        "spk_ckpt": spk_ckpt_str,
        "cache_frames": int(vc.get("cache_frames", 110)),
    }
    stats: dict[str, Any] = {"exact_length_bucketing": True}
    spk_cos_all: list[float] = []
    m33_mae_all: list[float] = []

    for split_k, is_24k in (("lane_a", True), ("lane_b", False), ("val_a", True)):
        raw_list = list(vc.get(split_k, []))
        if smoke:
            raw_list = raw_list[: min(len(raw_list), 64)]
        new_list, m_maes, s_coss = _refresh_cond_split_exact_len(
            raw_list, is_24k=is_24k, ac_fe=ac_fe, student=student, spk_model=spk_model, device=device, bsz=128,
        )
        out_doc[split_k] = new_list
        stats[split_k] = len(new_list)
        m33_mae_all.extend(m_maes[:1500])
        spk_cos_all.extend(s_coss[:1500])

    del vc
    gc.collect()
    _atomic_torch_save(dst_voc_cache, out_doc)
    stats["m33_mae_vs_c1_mean"] = round(float(np.mean(m33_mae_all)), 5) if m33_mae_all else None
    stats["spk_cos_vs_c1_mean"] = round(float(np.mean(spk_cos_all)), 4) if spk_cos_all else None
    return stats


@torch.inference_mode()
def _refresh_phonation_pack_v23(
    src_phon_pack: Path,
    dst_phon_pack: Path,
    ac_fe: TorchAcoustic165Core2Frontend,
    student: _BrowserStudentMasked,
    spk_model: BrowserLightSpeakerEncoder,
    device: torch.device,
    *,
    v2t_ckpt_str: str,
    spk_ckpt_str: str,
    smoke: bool,
) -> dict[str, Any]:
    """Exact-length bucketed refresh of `phonation_pack_24k.pt` -> `phonation_pack_24k_v23.pt`."""
    pp = torch.load(str(src_phon_pack), map_location="cpu", weights_only=False)
    out_doc: dict[str, Any] = {
        "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "version": "phonation_pack_24k_v23",
        "teacher_ckpt": v2t_ckpt_str,
        "inv_ckpt": v2t_ckpt_str,
        "spk_ckpt": spk_ckpt_str,
        "hrs_24k": pp.get("hrs_24k"),
        "hrs_16k": pp.get("hrs_16k"),
        "counts_by_cat": pp.get("counts_by_cat"),
    }
    stats: dict[str, Any] = {"exact_length_bucketing": True}
    spk_cos_all: list[float] = []
    m33_mae_all: list[float] = []
    for split_k, is_24k in (("lane_a_phonation_24k", True), ("lane_b_whisper_16k", False)):
        raw_list = list(pp.get(split_k, []))
        if smoke:
            raw_list = raw_list[: min(len(raw_list), 48)]
        new_list, m_maes, s_coss = _refresh_cond_split_exact_len(
            raw_list, is_24k=is_24k, ac_fe=ac_fe, student=student, spk_model=spk_model, device=device, bsz=128,
        )
        out_doc[split_k] = new_list
        stats[split_k] = len(new_list)
        m33_mae_all.extend(m_maes[:1500])
        spk_cos_all.extend(s_coss[:1500])
    del pp
    gc.collect()
    _atomic_torch_save(dst_phon_pack, out_doc)
    stats["m33_mae_vs_c1_mean"] = round(float(np.mean(m33_mae_all)), 5) if m33_mae_all else None
    stats["spk_cos_vs_c1_mean"] = round(float(np.mean(spk_cos_all)), 4) if spk_cos_all else None
    return stats


def _run_dry_run_cpu(args: argparse.Namespace) -> None:
    """Strict ZERO-GPU preflight checking all upstream inputs, D2_v23 integrity & end-to-end CPU tensor contracts."""
    t0 = time.perf_counter()
    feat35_mat, colls35, nasal_pairs = _build_vocab_feat35_matrix()
    if colls35:
        raise RuntimeError(f"Unexpected PF35 collisions found: {colls35}")
    stop_meta = _classify_vocab_pf35_meta(feat35_mat)
    _lut, fortis_ids = _build_fortis_lut()
    is_vowel_lut = np.array([bool(stop_meta[i]["is_vowel"]) for i in range(VOCAB_SIZE)], dtype=bool)

    upstream = {
        "align_manifest": {"path": str(ALIGN_MANIFEST), "exists": ALIGN_MANIFEST.is_file()},
        "d2_orig_manifest": {"path": str(D2_ORIG_MANIFEST_PATH), "exists": D2_ORIG_MANIFEST_PATH.is_file()},
        "d2_v22_manifest": {"path": str(D2_V22_MANIFEST_PATH), "exists": D2_V22_MANIFEST_PATH.is_file()},
        "d2_v23_manifest": {"path": str(args.d2_v23_manifest), "exists": args.d2_v23_manifest.is_file()},
        "vocoder_cond_cache": {"path": str(DEFAULT_VOC_CACHE), "exists": DEFAULT_VOC_CACHE.is_file()},
        "phonation_pack_24k": {"path": str(args.phon_pack_in), "exists": args.phon_pack_in.is_file()},
        "area_ckpt": {"path": str(args.area_ckpt), "exists": args.area_ckpt.is_file()},
        "vox2spk_v3_4_ckpt": {"path": str(args.spk_ckpt), "exists": args.spk_ckpt.is_file()},
        "vox2align_v2_3_ckpt": {"path": str(args.aligner_ckpt), "exists": args.aligner_ckpt.is_file()},
        "vox2tract_v23_ckpt": {"path": str(args.v2t_ckpt), "exists": args.v2t_ckpt.is_file()},
        "vox2tract_teacher_v23_ckpt": {"path": str(args.teacher_ckpt), "exists": args.teacher_ckpt.is_file()},
    }

    d2_v23_summary: dict[str, Any] = {}
    if args.d2_v23_manifest.is_file():
        d2m = json.loads(args.d2_v23_manifest.read_text(encoding="utf-8"))
        d2_v23_summary = {
            "total_shards": d2m.get("total_shards"),
            "total_clips": d2m.get("total_clips"),
            "total_hours": d2m.get("total_hours"),
            "max_lh_tract19_diff": d2m.get("max_lh_tract19_diff"),
            "max_lh_src13_diff": d2m.get("max_lh_src13_diff"),
            "area_proxy_audit": d2m.get("area_proxy_audit"),
        }

    # Verify end-to-end CPU forward pass of EVERY Phase 2.2 module (zero CUDA!)
    cpu_dev = torch.device("cpu")
    ac_fe = TorchAcoustic165Core2Frontend(cpu_dev)
    student = _BrowserStudentMasked(hidden=224, blocks=8, heads=4, conv_k=31, dropout=0.0).eval()
    area_proxy = Tract2AreaProxyM33(in_dim=20, hidden=384, blocks=5).eval()
    aligner = Vox2AlignM33(vocab_size=VOCAB_SIZE, hidden=256).eval()
    spk_model = BrowserLightSpeakerEncoder(n_mels=80, channels=512, mfa_dim=640, emb_dim=512).eval()

    T_d = 24
    wav_d = torch.randn(2, T_d * HOP_16K, dtype=torch.float32) * 0.05
    f0_d = torch.full((2, T_d), 150.0, dtype=torch.float32)
    vf_d = torch.ones((2, T_d), dtype=torch.bool)
    vm_d = torch.ones((2, T_d), dtype=torch.bool)
    vm_d[0, 20:] = False
    with torch.no_grad():
        ac_o, anat_o = ac_fe(wav_d, vm_d)
        pc_o = compute_pitch_cues_torch(wav_d, f0_d, vf_d)
        m33_o, ar65_o = student(ac_o, pc_o, valid_mask=vm_d)
        a6_o, a50_o = area_proxy(m33_o[..., :20])
        al_o = aligner(ac_o, pc_o, torch.zeros(2, dtype=torch.long), vm_d)
        spk_o = _extract_speaker_emb_torch(spk_model, torch.randn(2, 16000) * 0.05)
    assert tuple(ac_o.shape) == (2, T_d, 165) and tuple(pc_o.shape) == (2, T_d, 4)
    assert tuple(m33_o.shape) == (2, T_d, 33) and tuple(a6_o.shape) == (2, T_d, 6)
    assert tuple(al_o["phone_frame"].shape) == (2, T_d, VOCAB_SIZE) and tuple(spk_o.shape) == (2, 512)

    # Verify Vox2AlignCore23 `aligner.*` prefix stripping loads strictly into Vox2AlignM33
    wrapped_sd = {f"aligner.{k}": v for k, v in aligner.state_dict().items()}
    wrapped_sd["feat35_head.weight"] = torch.zeros(35, 256)
    wrapped_sd["ccpal.dummy"] = torch.zeros(4)
    aligner.load_state_dict(_extract_aligner_base_sd({"model": wrapped_sd}), strict=True)

    # Verify exact-length bucketing preserves B=1 zero-padding speaker embedding parity across mixed lengths
    w_short = (np.random.default_rng(1).standard_normal(40 * HOP_16K) * 3000.0).astype(np.int16)
    w_long = (np.random.default_rng(2).standard_normal(70 * HOP_16K) * 3000.0).astype(np.int16)
    mix_recs = [
        {"utt_id": "s", "wav_i16": w_short, "f0_f16": np.full(40, 150.0, dtype=np.float16), "vf0": np.ones(40, dtype=bool)},
        {"utt_id": "l", "wav_i16": w_long, "f0_f16": np.full(70, 150.0, dtype=np.float16), "vf0": np.ones(70, dtype=bool)},
    ]
    ref_mix, _, _ = _refresh_cond_split_exact_len(
        mix_recs, is_24k=False, ac_fe=ac_fe, student=student, spk_model=spk_model, device=cpu_dev, bsz=8,
    )
    with torch.no_grad():
        e_b1_s = F.normalize(
            _extract_speaker_emb_torch(spk_model, torch.from_numpy(w_short.astype(np.float32) * (1.0 / 32767.0)).unsqueeze(0)).float(),
            dim=-1,
        )[0].detach().numpy()
    e_bkt_s = ref_mix[0]["spk_emb_f16"].astype(np.float32)
    spk_bkt_cos = float(np.dot(e_b1_s, e_bkt_s) / (np.linalg.norm(e_b1_s) * np.linalg.norm(e_bkt_s) + 1e-8))
    assert spk_bkt_cos >= 0.9999, f"Exact-length bucket spk_emb mismatch: cos={spk_bkt_cos}"

    # Verify waveform cues + Physical Contract v2.3 on synthetic VCV with oral stop `[p]`
    p_id = ALIGN_M33_VOCAB.index("p")
    a_id = ALIGN_M33_VOCAB.index("a")
    ph_d = np.array([SIL_ID] * 4 + [a_id] * 4 + [p_id] * 6 + [a_id] * 6, dtype=np.uint8)
    low_rel, lh_rat = _compute_waveform_voicing_cues_np(
        wav_d[0, : 20 * HOP_16K].numpy(), ph_d, np.full(20, 150.0, dtype=np.float32), is_vowel_lut
    )
    assert low_rel.shape == (20,) and lh_rat.shape == (20,)
    dummy_rec = [{
        "utt_id": "dryrun_vcv_0",
        "source": "timit",
        "spk_id": "dryrun_spk",
        "n_frames": 20,
        "phone_ids": ph_d,
        "f0_q16": np.full(20, 150 * 16, dtype=np.int16),
        "m33_f16": np.zeros((20, 33), dtype=np.float16),
        "ar6_f16": np.full((20, 6), 0.5, dtype=np.float16),
        "is_fine_anchor": True,
    }]
    dummy_rec[0]["ar6_f16"][8:12, 1] = np.float16(0.01)  # Labial closure on `p` (zone 1)
    c_stats = _compute_physical_contract_v23(dummy_rec, stop_meta)
    assert c_stats["oral_stops"] == 1 and c_stats["oral_unclosed_pct"] == 0.0
    assert int(np.sum((dummy_rec[0]["subphase_mask"] & BIT_CLOSURE) != 0)) >= 1
    assert int(np.sum((dummy_rec[0]["subphase_mask"] & BIT_RELEASE) != 0)) >= 1

    schema_contract = {
        "out_dir": str(args.out_dir),
        "core23_real_contract_cache.pt": {
            "top_keys": ["version", "teacher", "pf35_vocab", "waveform_cue_spec", "train", "val", "stats"],
            "item_keys": [
                "utt_id", "source", "tier", "spk_id", "lang_id", "n_frames", "f0_q16", "phone_ids",
                "is_fine_anchor", "m33_f16", "ar6_f16", "wav_low_rel_db", "wav_lh_ratio_db",
                "gamma_obs_vo", "subphase_mask", "phi_shunt", "u_rel",
            ],
            "consumers": ["train_ipa2tract_core23.py", "train_tract2vox_core23_v51.py"],
        },
        "ipa2tract_m33_teacher_cache_v23.pt": {
            "top_keys": ["created_at", "caps_version", "teacher_ckpt", "aligner_ckpt", "train", "val"],
            "item_keys": ["utt_id", "source", "tier", "lang_id", "n_frames", "phone_ids", "f0_q16", "m33_f16"],
            "consumers": ["train_ipa2tract_core23.py"],
        },
        "core23_d2_anchors_cache.pt": {
            "top_keys": ["version", "waveform_cue_spec", "train", "val", "family_counts_train", "family_counts_val"],
            "sources": ["d2_counterfactual (zero-F3)", "d2_f2b (F2b)", "d2_v23 (palatal/retroflex/pharyngeal/LH)"],
            "consumers": ["train_vox2tract_core23.py", "train_tract2vox_core23_v51.py", "train_ipa2tract_core23.py"],
        },
        "vocoder24k_full_cond_cache_v23.pt": {
            "top_keys": ["created_at", "version", "inv_ckpt", "spk_ckpt", "cache_frames", "lane_a", "lane_b", "val_a"],
            "item_keys": ["spk", "corpus", "style", "wav_i16", "m33_f16 (Vox2Tract v23)", "f0_f16", "vf0", "spk_emb_f16 (Vox2Spk v3.4, exact-len bucketed)"],
            "consumers": ["train_tract2vox_core23_v51.py"],
        },
        "phonation_pack_24k_v23.pt": {
            "top_keys": ["created_at", "version", "teacher_ckpt", "inv_ckpt", "spk_ckpt", "hrs_24k", "hrs_16k", "counts_by_cat", "lane_a_phonation_24k", "lane_b_whisper_16k"],
            "item_keys": ["utt_id", "spk", "cat", "is_24k", "n_frames", "wav_i16", "f0_f16", "vf0", "m33_f16 (Vox2Tract v23)", "spk_emb_f16 (Vox2Spk v3.4, exact-len bucketed)"],
            "consumers": ["train_tract2vox_core23_v51.py"],
        },
        "core23_t1_soft_relabels.pt": {
            "producer": "train_vox2align_core23.py --export-relabels-only (auto-triggered in Stage 4 if coverage < 0.999)",
            "item_keys": ["starts", "ends", "orig_pids", "top_pids", "pf35_f16"],
            "consumers": ["train_ipa2tract_core23.py"],
        },
    }
    assert_clean_isolation_v23()
    print(
        json.dumps(
            {
                "dry_run_cpu_ok": True,
                "cuda_allocated_bytes": 0,
                "elapsed_sec": round(time.perf_counter() - t0, 2),
                "unexpected_pf35_collisions": 0,
                "intentional_nasal_vowel_pf35_pairs": len(nasal_pairs),
                "aligner_prefix_strip_ok": True,
                "exact_len_spk_bucket_cos": round(spk_bkt_cos, 6),
                "fortis_lut_ids": sorted(fortis_ids),
                "dummy_contract_stats": c_stats,
                "upstream_readiness": upstream,
                "d2_v23_summary": d2_v23_summary,
                "schema_contract": schema_contract,
            },
            ensure_ascii=False,
            indent=2,
            allow_nan=False,
        ),
        flush=True,
    )


def main() -> None:
    assert_clean_isolation_v23()
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out-dir", type=Path, default=OUT_ROOT)
    ap.add_argument("--v2t-ckpt", type=Path, default=DEFAULT_V2T_CKPT)
    ap.add_argument("--v2t-onnx", type=Path, default=DEFAULT_V2T_ONNX)
    ap.add_argument("--teacher-ckpt", type=Path, default=DEFAULT_TEACHER_CKPT)
    ap.add_argument("--teacher-mode", choices=("auto", "teacher", "student"), default="auto")
    ap.add_argument("--spk-ckpt", type=Path, default=DEFAULT_SPK_CKPT)
    ap.add_argument("--aligner-ckpt", type=Path, default=DEFAULT_ALIGNER_CKPT)
    ap.add_argument("--area-ckpt", type=Path, default=DEFAULT_AREA_CKPT)
    ap.add_argument("--d2-v23-manifest", type=Path, default=D2_V23_MANIFEST_PATH)
    ap.add_argument("--voc-cache-in", type=Path, default=DEFAULT_VOC_CACHE)
    ap.add_argument("--phon-pack-in", type=Path, default=DEFAULT_PHON_PACK)
    ap.add_argument("--skip-vocoder-refresh", action="store_true")
    ap.add_argument("--rebuild-relabels", action="store_true", help="Force rebuilding core23_t1_soft_relabels.pt against core23_real_contract_cache.pt.")
    ap.add_argument("--no-auto-rebuild-relabels", action="store_true", help="Disable auto-invoking --export-relabels-only when UID coverage < 0.999.")
    ap.add_argument("--batch-size", type=int, default=96)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--dry-run-cpu", action="store_true", help="Strict zero-GPU preflight verifying schemas and inputs.")
    args = ap.parse_args()

    if args.dry_run_cpu:
        _run_dry_run_cpu(args)
        return

    out_dir = SMOKE_OUT if (args.smoke and Path(args.out_dir) == OUT_ROOT) else Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    CKPT_TELEMETRY_DIR.mkdir(parents=True, exist_ok=True)

    for req_name, req_p in (
        ("ALIGN_MANIFEST", ALIGN_MANIFEST),
        ("v2t_ckpt", args.v2t_ckpt),
        ("area_ckpt", args.area_ckpt),
        ("spk_ckpt", args.spk_ckpt),
        ("d2_v23_manifest", args.d2_v23_manifest),
    ):
        if not req_p.is_file():
            raise FileNotFoundError(f"Missing required Phase 2.2 input {req_name}: {req_p}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.set_float32_matmul_precision("high")
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cudnn.benchmark = True

    t0 = time.perf_counter()
    if not args.smoke:
        _update_status_ledger(
            status="running",
            note="Phase 2.2 启动：使用 Core 2.3 新模型重算真实合同缓存、新教师缓存、D2_v23 锚点与 24k 声码器条件库",
            step=0, total_steps=4, gpu_owner="prosody-data-expert",
            event_text="Phase 2.2 Core 2.3 全量飞轮启动（淘汰 Core 1.0 JD2 旧教师，接入 Vox2Tract-Teacher/Lite v23 + Vox2Align v2.3 + Vox2Spk v3.4）",
        )
        _atomic_write_json_strict(CKPT_TELEMETRY_DIR / "progress.json", {
            "updated_at": round(time.time(), 3), "step": 0, "total_steps": 4, "pct": 0.0,
            "status": "running", "phase": "stage1_real_contract_and_teacher",
        })

    feat35_mat, colls35, nasal_pairs = _build_vocab_feat35_matrix()
    if colls35:
        raise RuntimeError(f"Unexpected PF35 collisions: {colls35}")
    stop_meta = _classify_vocab_pf35_meta(feat35_mat)
    fortis_lut, fortis_ids = _build_fortis_lut()
    is_vowel_lut = np.array([bool(stop_meta[i]["is_vowel"]) for i in range(VOCAB_SIZE)], dtype=bool)
    ucla_heldout = _load_ucla_heldout_speakers()

    # Load signed-off Core 2.3 models
    student = _BrowserStudentMasked(hidden=224, blocks=8, heads=4, conv_k=31, dropout=0.0).to(device).eval()
    student.load_state_dict(_extract_sd(torch.load(str(args.v2t_ckpt), map_location="cpu", weights_only=False)), strict=True)
    student.requires_grad_(False)

    area_proxy = Tract2AreaProxyM33(in_dim=20, hidden=384, blocks=5).to(device).eval()
    area_proxy.load_state_dict(_extract_sd(torch.load(str(args.area_ckpt), map_location="cpu", weights_only=False)), strict=True)
    area_proxy.requires_grad_(False)

    aligner: Vox2AlignM33 | None = None
    if args.aligner_ckpt.is_file():
        aligner = Vox2AlignM33(vocab_size=VOCAB_SIZE, hidden=256).to(device).eval()
        aligner.load_state_dict(
            _extract_aligner_base_sd(torch.load(str(args.aligner_ckpt), map_location="cpu", weights_only=False)),
            strict=True,
        )
        aligner.requires_grad_(False)

    ort_sess: ort.InferenceSession | None = None
    if args.v2t_onnx.is_file():
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 2
        ort_sess = ort.InferenceSession(str(args.v2t_onnx), sess_options=opts, providers=["CPUExecutionProvider"])

    teacher_bundle: tuple[FrozenWavLM25, Vox2TractM33Teacher] | None = None
    teacher_src_str = str(args.v2t_ckpt)
    use_teacher = (args.teacher_mode == "teacher") or (args.teacher_mode == "auto" and args.teacher_ckpt.is_file())
    if use_teacher:
        if not args.teacher_ckpt.is_file():
            raise FileNotFoundError(f"Requested --teacher-mode teacher but missing: {args.teacher_ckpt}")
        wavlm = FrozenWavLM25()
        if hasattr(wavlm, "model"):
            wavlm.model.to(device).eval()
        if hasattr(wavlm, "device"):
            wavlm.device = device
        t_ck = torch.load(str(args.teacher_ckpt), map_location="cpu", weights_only=False)
        teacher = Vox2TractM33Teacher(hidden=320, blocks=6, heads=8, conv_k=31, dropout=0.0).to(device).eval()
        teacher.load_state_dict(_extract_sd(t_ck), strict=True)
        teacher.requires_grad_(False)
        teacher_bundle = (wavlm, teacher)
        teacher_src_str = str(args.teacher_ckpt)
        print(f"[P2.2 Flywheel] Loaded Vox2Tract-Teacher v23: {args.teacher_ckpt}", flush=True)

    ac_fe = TorchAcoustic165Core2Frontend(device)
    man = json.loads(ALIGN_MANIFEST.read_text(encoding="utf-8"))

    # Stage 1: Stream real speech shards -> core23_real_contract_cache.pt + ipa2tract_m33_teacher_cache_v23.pt
    all_kept: dict[str, list[dict[str, Any]]] = {"train": [], "val": []}
    teacher_kept: dict[str, list[dict[str, Any]]] = {"train": [], "val": []}
    qc_tot: dict[str, dict[str, dict[str, int]]] = {
        "train": defaultdict(lambda: {"seen": 0, "kept": 0}),
        "val": defaultdict(lambda: {"seen": 0, "kept": 0}),
    }
    fortis_remapped = 0
    seen_uids: set[str] = set()
    kept_jsut_p: set[str] = set()
    kept_jvs_p: set[str] = set()
    onnx_mae: float | None = None
    pad_mae: float | None = None
    ar6_mae: float | None = None

    # Collect ALL normalized JSUT prompts first to enforce 0 JSUT/JVS overlap
    jsut_prompts: set[str] = set()
    for sp in ("train", "val"):
        for sm in man["shards"].get(sp, []):
            if "jsut_ja" in (sm.get("sources") or []):
                for u in torch.load(sm["path"], map_location="cpu", weights_only=False):
                    if str(u.get("source", "")) == "jsut_ja":
                        jsut_prompts.add(_normalize_ja_prompt_key("jsut_ja", str(u.get("utt_id", ""))))

    for sp in ("train", "val"):
        sh_list = list(man["shards"].get(sp, []))
        if args.smoke:
            sh_list = sh_list[: (4 if sp == "train" else 2)]
        else:
            rng_sh = np.random.default_rng(20261224 if sp == "train" else 20261225)
            rng_sh.shuffle(sh_list)
        got_src: dict[str, int] = defaultdict(int)
        base_caps = _SRC_CAPS_FULL if sp == "train" else _SRC_VAL_CAPS_FULL
        caps = {k: (40 if args.smoke else v) for k, v in base_caps.items()}
        chunk_buf: list[dict[str, Any]] = []

        def _flush() -> None:
            nonlocal onnx_mae, pad_mae, ar6_mae
            if not chunk_buf:
                return
            kept_c, qc_c, o_m, p_m, a_m = _infer_v2t_and_ar6_chunk(
                chunk_buf, ac_fe, student, area_proxy, device,
                aligner=aligner, teacher_bundle=teacher_bundle,
                ort_sess=(ort_sess if onnx_mae is None else None),
                bsz=min(64, int(args.batch_size)),
            )
            if o_m is not None:
                onnx_mae = o_m if onnx_mae is None else max(onnx_mae, o_m)
            if p_m is not None:
                pad_mae = p_m if pad_mae is None else max(pad_mae, p_m)
            if a_m is not None:
                ar6_mae = a_m if ar6_mae is None else max(ar6_mae, a_m)
            for sk, dk in qc_c.items():
                qc_tot[sp][sk]["seen"] += dk["seen"]
                qc_tot[sp][sk]["kept"] += dk["kept"]
            for rec in kept_c:
                T = int(rec["n_frames"])
                w16 = rec.pop("wav_i16").astype(np.float32) * (1.0 / 32767.0)
                f0_np = rec["f0_q16"][:T].astype(np.float32) * (1.0 / 16.0)
                low_rel, lh_rat = _compute_waveform_voicing_cues_np(w16, rec["phone_ids"][:T], f0_np, is_vowel_lut)
                rec["wav_low_rel_db"] = low_rel
                rec["wav_lh_ratio_db"] = lh_rat
                t_m33 = rec.pop("teacher_m33_f16", None)
                teacher_kept[sp].append({
                    "utt_id": rec["utt_id"],
                    "source": rec["source"],
                    "tier": rec["tier"],
                    "lang_id": rec["lang_id"],
                    "n_frames": T,
                    "phone_ids": rec["phone_ids"].copy(),
                    "f0_q16": rec["f0_q16"].copy(),
                    "m33_f16": (t_m33 if t_m33 is not None else rec["m33_f16"]).copy(),
                })
                all_kept[sp].append(rec)
            chunk_buf.clear()

        for sh_i, sm in enumerate(sh_list):
            if all(got_src[s] >= cap for s, cap in caps.items()):
                continue
            recs = torch.load(sm["path"], map_location="cpu", weights_only=False)
            for u in recs:
                src = str(u.get("source", ""))
                lid = int(u["lang_id"])
                spk = str(u.get("spk_id", ""))
                uid = str(u.get("utt_id", ""))
                if src not in _TIER1_SRC and src not in _TIER2_SRC:
                    continue
                if _is_global_forbidden(src, spk, uid, lid, ucla_heldout) is not None:
                    continue
                if sp == "train" and _is_train_heldout(src, spk, uid) is not None:
                    continue
                if src == "jvs_ja":
                    pk = _normalize_ja_prompt_key("jvs_ja", uid)
                    if pk in jsut_prompts:
                        continue
                    kept_jvs_p.add(pk)
                elif src == "jsut_ja":
                    kept_jsut_p.add(_normalize_ja_prompt_key("jsut_ja", uid))
                if got_src[src] >= caps.get(src, 0):
                    continue
                T = int(u["n_frames"])
                if T < (16 if src in _SHORT_OK else 35) or T > 320 or not uid or uid in seen_uids:
                    continue
                ph = u["phone_ids"][:T].astype(np.uint8)
                n_f = sum(int(np.sum(ph == fid)) for fid in fortis_ids)
                if n_f > 0:
                    fortis_remapped += n_f
                    ph = fortis_lut[ph]
                is_t2 = src in _TIER2_SRC
                if is_t2 and not _passes_tier2_duration_gate(ph):
                    continue
                seen_uids.add(uid)
                got_src[src] += 1
                chunk_buf.append({
                    "utt_id": uid, "source": src, "tier": 2 if is_t2 else 1,
                    "spk_id": spk, "lang_id": lid, "n_frames": T,
                    "wav_i16": u["wav_i16"], "f0_q16": u["f0_q16"][:T],
                    "phone_ids": ph, "is_fine_anchor": (src == "timit"),
                })
            if len(chunk_buf) >= 1600 or ((sh_i + 1) % 20 == 0 and chunk_buf):
                _flush()
                print(
                    f"[P2.2 Flywheel] Stage 1 {sp}: {sh_i + 1}/{len(sh_list)} shards, kept={len(all_kept[sp])}, elapsed={time.perf_counter() - t0:.1f}s",
                    flush=True,
                )
        _flush()

    del teacher_bundle, aligner, ort_sess
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    if onnx_mae is not None and onnx_mae >= 2e-4:
        raise RuntimeError(f"Vox2Tract v23 ONNX parity failed: {onnx_mae}")
    if pad_mae is not None and pad_mae >= 5e-5:
        raise RuntimeError(f"Vox2Tract v23 padded-batch parity failed: {pad_mae}")
    if ar6_mae is not None and ar6_mae >= 2e-3:
        raise RuntimeError(f"ar6 parity failed: {ar6_mae}")

    tr_real, va_real = all_kept["train"], all_kept["val"]
    tr_uids = {str(r["utt_id"]) for r in tr_real}
    va_uids = {str(r["utt_id"]) for r in va_real}
    uid_ov = len(tr_uids & va_uids)
    multisource_spk_ov: dict[str, dict[str, int]] = {}
    for ms_src in _MULTI_SPK_SOURCES:
        tr_s = {_extract_true_speaker(ms_src, str(r["spk_id"]), str(r["utt_id"])) for r in tr_real if r["source"] == ms_src}
        va_s = {_extract_true_speaker(ms_src, str(r["spk_id"]), str(r["utt_id"])) for r in va_real if r["source"] == ms_src}
        multisource_spk_ov[ms_src] = {"train_spks": len(tr_s), "val_spks": len(va_s), "overlap": len(tr_s & va_s)}
    jsut_jvs_ov = len(kept_jsut_p & kept_jvs_p)
    fortis_rem_real = sum(sum(int(np.sum(r["phone_ids"] == fid)) for fid in fortis_ids) for r in tr_real + va_real)
    assert uid_ov == 0, f"Train/val UID overlap={uid_ov}"
    assert all(v["overlap"] == 0 for v in multisource_spk_ov.values()), f"Multi-speaker overlap={multisource_spk_ov}"
    assert jsut_jvs_ov == 0, f"JSUT/JVS overlap={jsut_jvs_ov}"
    assert fortis_rem_real == 0, f"U+0348 remained in real contract cache: {fortis_rem_real}"
    st_tr = _compute_physical_contract_v23(tr_real, stop_meta)
    st_va = _compute_physical_contract_v23(va_real, stop_meta)

    real_cache_p = out_dir / "core23_real_contract_cache.pt"
    teacher_cache_p = out_dir / "ipa2tract_m33_teacher_cache_v23.pt"
    _atomic_torch_save(real_cache_p, {
        "version": "core23_real_contract_v1",
        "teacher": str(args.v2t_ckpt),
        "pf35_vocab": feat35_mat,
        "waveform_cue_spec": _WF_SPEC,
        "train": tr_real,
        "val": va_real,
        "stats": {"train": st_tr, "val": st_va},
    })
    _atomic_torch_save(teacher_cache_p, {
        "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "caps_version": "core23_teacher_v23_zero_fortis",
        "teacher_ckpt": teacher_src_str,
        "aligner_ckpt": str(args.aligner_ckpt),
        "train": teacher_kept["train"],
        "val": teacher_kept["val"],
    })
    print(f"[P2.2 Flywheel] Stage 1/4 done: real_tr={len(tr_real)}, real_va={len(va_real)}, teacher_src={teacher_src_str}", flush=True)
    if not args.smoke:
        _update_status_ledger(status="running", note=f"Stage 1/4 完成：real={len(tr_real)}/{len(va_real)} 与 Teacher v23 缓存已落盘", step=1, total_steps=4)
        _atomic_write_json_strict(CKPT_TELEMETRY_DIR / "progress.json", {
            "updated_at": round(time.time(), 3), "step": 1, "total_steps": 4, "pct": 25.0,
            "status": "running", "phase": "stage2_d2_anchors",
        })

    # Stage 2: Unified D2 Anchors (v2 zero-F3 + v22 F2b + v23 palatal/retroflex/pharyngeal/LH)
    d2_tr: list[dict[str, Any]] = []
    d2_va: list[dict[str, Any]] = []
    for d2_tag, d2_man_p, is_orig in (
        ("d2_counterfactual", D2_ORIG_MANIFEST_PATH, True),
        ("d2_f2b", D2_V22_MANIFEST_PATH, False),
        ("d2_v23", args.d2_v23_manifest, False),
    ):
        if not d2_man_p.is_file():
            continue
        dm = json.loads(d2_man_p.read_text(encoding="utf-8"))
        shs = list(dm.get("shards", []))
        if args.smoke:
            shs = shs[:4]
        rec_buf, m20_buf = [], []
        for sh in shs:
            zp = Path(sh["path"])
            if not zp.is_file():
                continue
            sp_s = str(sh.get("split", "train")).lower()
            if sp_s == "test":
                continue
            sp = "val" if sp_s in ("dev", "val") else "train"
            sh_i = int(sh["index"])
            with np.load(zp, allow_pickle=False) as z:
                pcm_a, sc_a = z["pcm"], z["pcm_scale"]
                m33_a = normalize_m33(z["m33"]).astype(np.float16)
                f0_a, vf_a = z["f0_hz"].astype(np.float32), z["valid_f0"].astype(bool)
                ids_a, tags_a, gid_a, fam_a = z["phone_ids_50"].astype(np.uint8), z["tags"], z["pair_group_id"], z["family_id"]
                anat_a = z["anatomy_meta"].astype(np.float32)
                fort_a = z["is_fortis_spillover"].astype(bool) if "is_fortis_spillover" in z else np.zeros(m33_a.shape[:2], dtype=bool)
            for i in range(len(m33_a)):
                fam = int(fam_a[i])
                T = int(m33_a.shape[1])
                ph = ids_a[i, :T]
                has_f = any(int(np.sum(ph == fid)) > 0 for fid in fortis_ids) or bool(np.any(fort_a[i]))
                if is_orig and (fam == 3 or "_f3_" in str(tags_a[i]).lower() or has_f):
                    continue
                if has_f:
                    raise RuntimeError(f"Forbidden U+0348 in {d2_tag} shard {sh_i}")
                w_f32 = (pcm_a[i].astype(np.float32) * float(sc_a[i]))[: T * HOP_16K]
                pk = max(1e-6, float(np.max(np.abs(w_f32))))
                f0_i = np.where(vf_a[i, :T], f0_a[i, :T], 0.0)
                lr_db, lh_db = _compute_waveform_voicing_cues_np((w_f32 / pk) * 0.89, ph, f0_i, is_vowel_lut)
                rec_buf.append({
                    "utt_id": f"{d2_tag}_s{sh_i:06d}_c{i:02d}_{tags_a[i]}",
                    "source": d2_tag, "tier": 1, "split": sp, "spk_id": f"{d2_tag}_anat_{sh_i:06d}",
                    "lang_id": 0, "n_frames": T, "phone_ids": ph.copy(),
                    "f0_q16": np.clip(np.round(f0_i * 16.0), 0, 32000).astype(np.int16),
                    "m33_f16": m33_a[i, :T], "wav_low_rel_db": lr_db, "wav_lh_ratio_db": lh_db,
                    "is_fine_anchor": True, "shard_path": str(zp), "clip_idx": int(i),
                    "pair_group_id": int(gid_a[i]), "family_id": fam, "anatomy_meta": anat_a[i],
                })
                m20_buf.append(m33_a[i, :T, :20].astype(np.float32))
        for b0 in range(0, len(rec_buf), 256):
            bx = torch.from_numpy(np.stack(m20_buf[b0 : b0 + 256], axis=0)).to(device)
            with torch.inference_mode():
                az6, _ = area_proxy(bx)
            ar_np = az6.float().clamp_min(0.0).cpu().numpy().astype(np.float16)
            for j, rec in enumerate(rec_buf[b0 : b0 + 256]):
                rec["ar6_f16"] = ar_np[j]
                (d2_tr if rec["split"] == "train" else d2_va).append(rec)

    _compute_physical_contract_v23(d2_tr, stop_meta)
    _compute_physical_contract_v23(d2_va, stop_meta)
    d2_cache_p = out_dir / "core23_d2_anchors_cache.pt"
    fam_tr = dict(Counter(str(int(r["family_id"])) for r in d2_tr))
    fam_va = dict(Counter(str(int(r["family_id"])) for r in d2_va))
    _atomic_torch_save(d2_cache_p, {
        "version": "core23_d2_unified_v1",
        "waveform_cue_spec": _WF_SPEC,
        "train": d2_tr,
        "val": d2_va,
        "family_counts_train": fam_tr,
        "family_counts_val": fam_va,
    })
    print(f"[P2.2 Flywheel] Stage 2/4 done: d2_tr={len(d2_tr)} ({fam_tr}), d2_va={len(d2_va)}", flush=True)
    if not args.smoke:
        _update_status_ledger(status="running", note=f"Stage 2/4 完成：D2 v2+v22+v23 统一锚点缓存已落盘 ({len(d2_tr)}/{len(d2_va)})", step=2, total_steps=4)
        _atomic_write_json_strict(CKPT_TELEMETRY_DIR / "progress.json", {
            "updated_at": round(time.time(), 3), "step": 2, "total_steps": 4, "pct": 50.0,
            "status": "running", "phase": "stage3_vocoder_and_phonation_refresh",
        })

    # Stage 3: Refresh 24 kHz vocoder full conditioning cache + phonation pack (Vox2Tract v23 + Vox2Spk v3.4, exact-len bucketed)
    voc_stats: dict[str, Any] = {"skipped": True}
    phon_stats: dict[str, Any] = {"skipped": True}
    voc_out_p = out_dir / "vocoder24k_full_cond_cache_v23.pt"
    phon_out_p = out_dir / "phonation_pack_24k_v23.pt"
    if not args.skip_vocoder_refresh:
        spk_model = BrowserLightSpeakerEncoder(n_mels=80, channels=512, mfa_dim=640, emb_dim=512).to(device).eval()
        spk_model.load_state_dict(_extract_sd(torch.load(str(args.spk_ckpt), map_location="cpu", weights_only=False)), strict=True)
        spk_model.requires_grad_(False)
        if args.voc_cache_in.is_file():
            voc_stats = _refresh_vocoder_cond_cache_v23(
                args.voc_cache_in, voc_out_p, ac_fe, student, spk_model, device,
                v2t_ckpt_str=str(args.v2t_ckpt), spk_ckpt_str=str(args.spk_ckpt), smoke=args.smoke,
            )
            print(f"[P2.2 Flywheel] Stage 3a/4 done: vocoder refresh={voc_stats}", flush=True)
        if args.phon_pack_in.is_file():
            phon_stats = _refresh_phonation_pack_v23(
                args.phon_pack_in, phon_out_p, ac_fe, student, spk_model, device,
                v2t_ckpt_str=str(args.v2t_ckpt), spk_ckpt_str=str(args.spk_ckpt), smoke=args.smoke,
            )
            print(f"[P2.2 Flywheel] Stage 3b/4 done: phonation pack refresh={phon_stats}", flush=True)
        del spk_model
        gc.collect()
    if not args.smoke:
        _update_status_ledger(status="running", note="Stage 3/4 完成：24k 声码器条件库与发声态包已按等长分桶全量刷新", step=3, total_steps=4)
        _atomic_write_json_strict(CKPT_TELEMETRY_DIR / "progress.json", {
            "updated_at": round(time.time(), 3), "step": 3, "total_steps": 4, "pct": 75.0,
            "status": "running", "phase": "stage4_relabels_and_audit",
        })

    # Free GPU memory before optional Stage 4 subprocess relabel export
    del student, area_proxy, ac_fe
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    # Stage 4: Check Phase 1C `core23_t1_soft_relabels.pt` coverage; auto-rebuild on `core23_real_contract_cache.pt` if < 0.999
    relabels_p = out_dir / "core23_t1_soft_relabels.pt"
    all_uids = {r["utt_id"] for r in tr_real + va_real}

    def _audit_relabels(rp: Path) -> dict[str, Any]:
        info: dict[str, Any] = {"path": str(rp), "exists": rp.is_file(), "rebuilt_with_v23": False}
        if rp.is_file():
            rdoc = torch.load(str(rp), map_location="cpu", weights_only=False)
            rmap = rdoc.get("relabels") or {}
            hit_u = sum(1 for u in all_uids if u in rmap)
            info["total_relabels"] = len(rmap)
            info["contract_uid_coverage"] = round(hit_u / max(1, len(all_uids)), 4)
            del rdoc, rmap
        return info

    relabel_audit = _audit_relabels(relabels_p)
    need_rebuild = args.rebuild_relabels or (
        (not args.no_auto_rebuild_relabels)
        and ((not relabels_p.is_file()) or float(relabel_audit.get("contract_uid_coverage", 0.0)) < 0.999)
    )
    if need_rebuild and args.aligner_ckpt.is_file():
        v2a_script = ROOT / "train_vox2align_core23.py"
        cmd_rel = [
            sys.executable, "-B", str(v2a_script),
            "--export-relabels-only", str(args.aligner_ckpt),
            "--contract-cache-pt", str(real_cache_p),
            "--relabels-out", str(relabels_p),
        ]
        if args.smoke:
            cmd_rel.append("--smoke")
        print(f"[P2.2 Flywheel] Stage 4/4 rebuilding T1 soft relabels against core23_real_contract_cache.pt...", flush=True)
        subprocess.run(cmd_rel, check=True)
        relabel_audit = _audit_relabels(relabels_p)
        relabel_audit["rebuilt_with_v23"] = True

    report = {
        "stage": "P2_2_flywheel",
        "version": "core23_flywheel_v1",
        "smoke": bool(args.smoke),
        "generated_at": round(time.time(), 3),
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "inputs": {
            "v2t_ckpt": str(args.v2t_ckpt),
            "teacher_src": teacher_src_str,
            "spk_ckpt": str(args.spk_ckpt),
            "aligner_ckpt": str(args.aligner_ckpt),
            "d2_v23_manifest": str(args.d2_v23_manifest),
        },
        "outputs": {
            "real_contract_cache": str(real_cache_p),
            "teacher_cache_v23": str(teacher_cache_p),
            "d2_anchors_cache": str(d2_cache_p),
            "vocoder_cond_cache_v23": str(voc_out_p) if voc_out_p.is_file() else "",
            "phonation_pack_24k_v23": str(phon_out_p) if phon_out_p.is_file() else "",
            "t1_soft_relabels_v23": str(relabels_p) if relabels_p.is_file() else "",
        },
        "real_contract_stats": {
            "train": st_tr,
            "val": st_va,
            "fortis_remapped": fortis_remapped,
            "fortis_remaining": fortis_rem_real,
            "uid_overlap_train_val": uid_ov,
            "jsut_jvs_overlap": jsut_jvs_ov,
            "multisource_true_speaker_overlap": multisource_spk_ov,
            "onnx_parity_mae": round(float(onnx_mae), 7) if onnx_mae is not None else None,
            "pad_batch_mae": round(float(pad_mae), 7) if pad_mae is not None else None,
            "ar6_parity_mae": round(float(ar6_mae), 7) if ar6_mae is not None else None,
            "unexpected_pf35_collisions": 0,
            "intentional_nasal_vowel_pf35_pairs": len(nasal_pairs),
            "qc_train": {k: dict(v) for k, v in qc_tot["train"].items()},
            "qc_val": {k: dict(v) for k, v in qc_tot["val"].items()},
        },
        "d2_stats": {"train": len(d2_tr), "val": len(d2_va), "family_counts_train": fam_tr, "family_counts_val": fam_va},
        "vocoder_refresh_stats": voc_stats,
        "phonation_pack_refresh_stats": phon_stats,
        "relabel_audit": relabel_audit,
        "gate_pass": bool(fortis_rem_real == 0 and uid_ov == 0 and jsut_jvs_ov == 0 and len(tr_real) > 0 and len(d2_tr) > 0),
    }
    report_out = (out_dir / "flywheel_v23_report.json") if args.smoke else GATE_REPORT_JSON
    _atomic_write_json_strict(out_dir / "leakage_audit.json", report["real_contract_stats"])
    _atomic_write_json_strict(report_out, report)
    if not args.smoke:
        _append_jsonl_strict(METRICS_JSONL, {
            "step": 4, "time": time.time(),
            "real_tr": len(tr_real), "real_va": len(va_real),
            "d2_tr": len(d2_tr), "d2_va": len(d2_va),
            "voc_lane_a": voc_stats.get("lane_a", 0), "phon_lane_a": phon_stats.get("lane_a_phonation_24k", 0),
            "relabel_cov": relabel_audit.get("contract_uid_coverage", 0.0),
        })
        _atomic_write_json_strict(CKPT_TELEMETRY_DIR / "progress.json", {
            "updated_at": round(time.time(), 3), "step": 4, "total_steps": 4, "pct": 100.0,
            "status": "completed", "phase": "complete",
        })
        _update_status_ledger(
            status="verifying",
            note=f"Phase 2.2 全量飞轮完成：real={len(tr_real)}/{len(va_real)}，d2={len(d2_tr)}/{len(d2_va)}，relabel_cov={relabel_audit.get('contract_uid_coverage')}",
            step=4, total_steps=4, gate_pass=report["gate_pass"], gpu_owner="idle",
            event_text=f"Phase 2.2 完成：real={len(tr_real)}/{len(va_real)}, d2={len(d2_tr)}/{len(d2_va)}, voc={voc_stats.get('lane_a', 0)}, phon={phon_stats.get('lane_a_phonation_24k', 0)}, relabel_cov={relabel_audit.get('contract_uid_coverage')}",
            event_level="pass",
            metrics={
                "real_tr": len(tr_real), "real_va": len(va_real),
                "d2_tr": len(d2_tr), "d2_va": len(d2_va),
                "voc_lane_a": voc_stats.get("lane_a", 0),
                "phon_lane_a": phon_stats.get("lane_a_phonation_24k", 0),
                "relabel_cov": relabel_audit.get("contract_uid_coverage", 0.0),
            },
        )
    print(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
