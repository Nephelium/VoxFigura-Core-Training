"""Phase 1C (Core 2.3): Vox2Align-Lite v2.3 — Singing High-F0 + Calibrated CC-PAL + Safe Fortis + Gate Fixes.

Drop-in ONNX upgrade (252 narrow-IPA vocab, 10 langs `0..9`, inputs `acoustic_165`, `pitch_4`, `lang_id`,
6 outputs `phone_frame_logits`, `phone_ctc_logits`, `feat32_logits`, `bnd_logits`, `speech_logit`, `lang_logits`)
warm-starting from Core 2.2 `vox2align_m33_v22_ccpal/best.pt`:
  1. Singing domain activation (`lang_id=8/9`): integrates aligned GTSinger ZH/EN shards (182->252 symbol remap)
     and speaker-disjoint VocalSet sustained vowels (`a/e/i/o/u` across techniques & soprano 300-880+ Hz) with
     high-F0 upweighting and mild formant-safe pitch/channel augmentation.
  2. Calibrated `CCPALRouterV23`: temperature-damped warm-start logit fusion (`0.45 * bar_z`) breaks warm-start
     inertia; widens `/ŋ/ -> [ɰ̃]` velar-openness contrast; raises JVS `ɣ` upper `min_urel` knee (`0.52 -> 0.78`)
     to recover JVS `/ɡ/ -> {ŋ, ɣ, ɰ}` >= 0.68 on both `val` and `val_a`.
  3. Multilingual boundary & closure refinement: upweights `doreco / ar / fa / ko` and refines stop closure-release
     boundaries to drive `val_multi_mae_ms < 15 ms` while keeping TIMIT MAE <= 8.2 ms.
  4. Blind VCV & silence/breath hardening: retains F2b anchor upweighting + clean Core 1.0 UNV6 KL anchoring
     (`blind_vcv >= 0.65`) and adds breath-puff / low-level room-noise negatives (`noise_36db_fp <= 0.005`,
     raw `-36 dBFS <= 0.04`, `timit_mf_gap <= 0.01`, `vn_misrej <= 0.02`).
  5. Strict zero-`U+0348` Korean fortis lock (`--fortis-mode freeze`, default & mandatory for Core 2.3):
     Korean fortis in VoxFigura uses plain voiceless IPA (`p/t/k/s/ɕ/tɕ`, matching `korean-g2p.ts`) without
     `U+0348` (`͈`), so vocab slots `[81..86]` remain permanently locked (`weight=0.0, bias=-24.0`) with
     zero fortis predictions and `max_fortis_logit <= -20.0` verified across Korean `val`, `val_00018.pt`, and silence.

Outputs strictly isolated under:
  - `experiments/m33_v2/outputs/checkpoints/vox2align_m33_v23/`
  - `experiments/m33_v2/outputs/metrics/vox2align_core23.jsonl`
  - `experiments/m33_v2/outputs/benchmarks/t1_v23_gate_report.json`
  - `${VOXFIGURA_DATA_ROOT}/core23_clean_cache\\core23_t1_soft_relabels.pt` (skipped on `--smoke` / `--check-data`)
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import gc
import json
import math
import os
from pathlib import Path
import queue
import re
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
from scipy.signal import lfilter, resample_poly
import soundfile as sf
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

# Core 2.3 clean bootstrap (resolves read-only tt3.models + TorchAcoustic165Core2Frontend cleanly)
from core23_helpers import (  # noqa: E402
    TorchAcoustic165Core2Frontend,
    _T2LiveProbeCtx,
    _append_jsonl_strict,
    _atomic_torch_save,
    _atomic_write_json_strict,
    _extract_sd,
    _load_pose_bank_json,
    assert_clean_isolation_v23,
)

try:
    import onnx  # noqa: E402
    from onnx import TensorProto, helper, numpy_helper  # noqa: E402
except ImportError:
    onnx = None  # type: ignore[assignment]
    TensorProto = helper = numpy_helper = None  # type: ignore[assignment]

from input_robustness import apply_input_channel_aug_torch  # noqa: E402
from m33_contract import M33_INDEX as IDX  # noqa: E402
from m33_onnx_runtime import (  # noqa: E402
    HOP_16K,
    SR_16K,
    extract_m33_wide_f0_np,
    get_nsf_params,
    run_vox2align_m33_session,
    synthesize_tract2vox_m33_24k_session,
)
from onnx_inference import load_speaker_profile_embedding  # noqa: E402
from train_ipa2tract_m33_v4 import (  # noqa: E402
    _build_v4_frame_conditioning,
    _classify_vocab_stop_meta,
)
from train_vox2align_m33 import (  # noqa: E402
    HOP,
    Vox2AlignM33,
    _AlignOnnxWrapper,
    _make_colored_room_noise,
    _soften_bnd,
    _viterbi_forced_align,
)
from kf_ipa_synth.phonetics import (  # noqa: E402
    PHON_FEAT_DIM_35,
    ipa_to_phon_features_35_checked,
)
from vox2align_m33_vocab import (  # noqa: E402
    ALIGN_M33_VOCAB,
    BLANK_ID,
    LANG_AUTO_IPA,
    LANG_EN,
    LANG_JA,
    LANG_KO,
    LANG_NAMES,
    LANG_SING_EN,
    LANG_SING_ZH,
    LANG_ZH,
    NUM_LANGS,
    SIL_ID,
    VOCAB_SIZE,
    build_vocab_feat32_matrix,
)
from wide_f0_frontend import compute_pitch_cues_torch  # noqa: E402

assert_clean_isolation_v23()

# Physical contract v2.2/v2.3 subphase bits
BIT_CLOSURE = 1
BIT_RELEASE = 2
BIT_ASPIRATION = 4
BIT_VOICED = 8
BIT_UNCLOSED_STOP = 16
BIT_FINE_ANCHOR = 32
BIT_ALLOW_ORAL_OBS_CL = 64
BIT_PASSIVE_VELAR_DEVOICE = 128

CORPUS_ROOT = Path(os.environ.get("M33_CORPUS_ROOT", os.environ.get("VOXFIGURA_DATA_ROOT", "data")))
DEFAULT_CACHE_DIR = CORPUS_ROOT / "core22_clean_cache"
DEFAULT_RELABEL_DIR = CORPUS_ROOT / "core23_clean_cache"
ALIGN_MANIFEST_V2 = CORPUS_ROOT / "vox2align_m33_shards_v2_strict" / "manifest_align_m33.json"
ALIGN_MANIFEST_V1 = CORPUS_ROOT / "vox2align_m33_shards" / "manifest_align_m33.json"
VOCALSET_ROOT = Path(os.environ.get("VOCALSET_ROOT", r"${VOXFIGURA_DATA_ROOT}/data\singing_vocalset"))
M4SINGER_ROOT = Path(os.environ.get("M4SINGER_ROOT", r"${VOXFIGURA_DATA_ROOT}/data\singing_m4_opencpop"))
DEFAULT_SINGING_CACHE = DEFAULT_RELABEL_DIR / "core23_singing_align_cache.pt"
DEFAULT_RELABELS_OUT = DEFAULT_RELABEL_DIR / "core23_t1_soft_relabels.pt"
VOC_CACHE_PATH = CORPUS_ROOT / "vocoder24k_full_cond_cache.pt"
KO_VAL_SHARD = CORPUS_ROOT / "vox2align_m33_shards_v2_strict" / "val_00018.pt"

OUTPUTS_DIR = ROOT / "outputs"
DEFAULT_OUT_DIR = OUTPUTS_DIR / "checkpoints" / "vox2align_m33_v23"
DEFAULT_METRICS_PATH = OUTPUTS_DIR / "metrics" / "vox2align_core23.jsonl"
DEFAULT_GATE_JSON = OUTPUTS_DIR / "benchmarks" / "t1_v23_gate_report.json"
SMOKE_OUT_DIR = OUTPUTS_DIR / "smoke_core23_t1"

WARM_CKPT_V22 = OUTPUTS_DIR / "checkpoints" / "vox2align_m33_v22_ccpal" / "best.pt"
REF_CKPT_C1 = OUTPUTS_DIR / "checkpoints" / "vox2align_m33_v3_robust" / "best.pt"

MODELS_ROOT = ENGINE_DIR / "model_bundle" / "models"
CORE1_I2T = MODELS_ROOT / "IPA2Tract-Lite" / "ipa2tract_lite.onnx"
CORE1_POSES = MODELS_ROOT / "IPA2Tract-Lite" / "canonical_m33_poses_narrow.json"
CORE1_T2V = MODELS_ROOT / "Tract2Vox-Lite" / "tract2vox_lite.onnx"
CORE1_T2V_NSF = MODELS_ROOT / "Tract2Vox-Lite" / "tract2vox_m33_24k_nsf_params.json"
MALE_SPK = ENGINE_DIR / "model_bundle" / "speakers" / "default-male.spk.json"

SYM2ID: dict[str, int] = {s: i for i, s in enumerate(ALIGN_M33_VOCAB)}
FORTIS_IDS: list[int] = [i for i, s in enumerate(ALIGN_M33_VOCAB) if "\u0348" in s]
FORTIS_SET: frozenset[int] = frozenset(FORTIS_IDS)
NON_FORTIS_IDX: list[int] = [i for i in range(VOCAB_SIZE) if i not in FORTIS_SET]
FORTIS_TO_LENIS: dict[int, int] = {
    SYM2ID[src]: SYM2ID[dst]
    for src, dst in (
        ("p\u0348", "p"),
        ("t\u0348", "t"),
        ("k\u0348", "k"),
        ("s\u0348", "s"),
        ("\u0255\u0348", "\u0255"),
        ("t\u0255\u0348", "t\u0255"),
    )
    if src in SYM2ID and dst in SYM2ID
}

UNV6_IDS: frozenset[int] = frozenset(SYM2ID[s] for s in ("p", "t", "k", "p\u02b0", "t\u02b0", "k\u02b0"))
VD3_IDS: frozenset[int] = frozenset(SYM2ID[s] for s in ("b", "d", "\u0261"))
KO_VL_STOP_SET: frozenset[int] = frozenset(SYM2ID[s] for s in ("p", "t", "k"))
UNV6_TO_VOICED_COG: dict[int, int] = {
    SYM2ID["p"]: SYM2ID["b"],
    SYM2ID["p\u02b0"]: SYM2ID["b"],
    SYM2ID["t"]: SYM2ID["d"],
    SYM2ID["t\u02b0"]: SYM2ID["d"],
    SYM2ID["k"]: SYM2ID["\u0261"],
    SYM2ID["k\u02b0"]: SYM2ID["\u0261"],
}
NG_ID: int = SYM2ID["\u014b"]
WTILDE_ID: int = SYM2ID["\u0270\u0303"]
HI_BACK_VOWEL_IDS: frozenset[int] = frozenset(
    SYM2ID[s] for s in ("u", "\u028a", "o", "\u0254", "\u026f", "\u0264") if s in SYM2ID
)

CTX_SIL_BOS = 0
CTX_VOWEL = 1
CTX_NASAL = 2
CTX_SONORANT = 3
CTX_OBSTRUENT = 4
NUM_LEFT_CTX = 5

_NASAL_BANK_SYMS = frozenset({"m", "n", "\u0273", "\u0272", "\u014b", "\u0274"})
_TIMIT_GENDER_RE = re.compile(r"(?:^|_)dr\d_([fm])[a-z0-9]{4}(?:_|$)", re.IGNORECASE)
_TIMIT_SPK_RE = re.compile(r"(?:^|_)((?:dr\d+_)?[fm][a-z0-9]{4})(?:_|$)", re.IGNORECASE)
_PROGRESS_META_KEYS = frozenset({"step", "total_steps", "lr", "samples_per_sec", "eta_minutes", "best_ckpt", "status", "updated_at"})

# VocalSet clean vowel singing speaker split (strictly disjoint train vs held-out val)
VOCALSET_VAL_SPEAKERS = frozenset({"f8", "f9", "m10", "m11"})
VOCALSET_ALLOWED_TECHS = frozenset({
    "belt", "breathy", "fast_forte", "fast_piano", "forte", "messa",
    "pp", "slow_forte", "slow_piano", "straight", "trill", "trillo",
    "vibrado", "vibrato", "vocal_fry",
})
VOCALSET_VOWEL_RE = re.compile(r"_([aeiou])(?:\.wav|_)", re.IGNORECASE)

# Multilingual source sampling multipliers (boost under-represented doreco/ar/fa/ko for multi MAE < 15 ms)
SOURCE_SAMPLE_BOOST: dict[str, float] = {
    "doreco": 2.35,
    "seoul_ko": 1.85,
    "arabic_ar": 1.75,
    "ong_iong": 1.65,
    "persian_fa": 1.55,
    "expresso": 1.35,
    "timit": 1.30,
    "ucla_voice": 1.25,
}
D2_V23_MANIFEST = CORPUS_ROOT / "shards_m33_counterfactual_v23" / "manifest.json"


def build_vocab_feat35_matrix(ref_vocab_json: Path | None = None) -> tuple[np.ndarray, list[tuple[str, str]]]:
    import unicodedata

    cand_json = ref_vocab_json or (WARM_CKPT_V22.parent / "vox2align_m33_vocab.json")
    if cand_json.is_file():
        raw = json.loads(cand_json.read_text(encoding="utf-8"))
        f35 = raw.get("feat35_matrix")
        if isinstance(f35, list) and len(f35) == VOCAB_SIZE and len(f35[0]) == PHON_FEAT_DIM_35:
            mat = np.asarray(f35, dtype=np.float32)
            colls = [
                (ALIGN_M33_VOCAB[i], ALIGN_M33_VOCAB[j])
                for i in range(2, VOCAB_SIZE)
                for j in range(i + 1, VOCAB_SIZE)
                if float(np.linalg.norm(mat[i] - mat[j])) < 1e-4
            ]
            if not colls:
                return mat, []

    mat = np.zeros((VOCAB_SIZE, PHON_FEAT_DIM_35), dtype=np.float32)
    for pid, sym in enumerate(ALIGN_M33_VOCAB):
        if pid == 0 or pid == SIL_ID:
            mat[pid, 0] = 1.0 if pid == SIL_ID else 0.0
            continue
        vec, ok = ipa_to_phon_features_35_checked(sym)
        if not ok:
            raise RuntimeError(f"PF35 failed to match ALIGN_M33_VOCAB[{pid}]={sym!r}")
        vec = np.asarray(vec, dtype=np.float32).copy()
        if "\u0303" in unicodedata.normalize("NFD", sym) and vec[13] < 0.5:
            vec[13] = 0.75
        mat[pid] = vec
    colls = [
        (ALIGN_M33_VOCAB[i], ALIGN_M33_VOCAB[j])
        for i in range(2, VOCAB_SIZE)
        for j in range(i + 1, VOCAB_SIZE)
        if float(np.linalg.norm(mat[i] - mat[j])) < 1e-4
    ]
    return mat, colls


def _classify_vocab_pf35_meta(feat35_mat: np.ndarray) -> dict[int, dict[str, Any]]:
    meta: dict[int, dict[str, Any]] = {}
    for pid in range(VOCAB_SIZE):
        f = feat35_mat[pid]
        is_sil = (pid <= SIL_ID) or (float(f[0]) >= 0.5)
        is_vowel = (not is_sil) and (float(f[1]) >= 0.5) and (float(f[2]) < 0.5)
        is_affricate = (not is_sil) and (float(f[12]) >= 0.5)
        is_stop = (not is_sil) and (float(f[10]) >= 0.45 or is_affricate)
        is_glottal_stop = ALIGN_M33_VOCAB[pid] == "\u0294"
        is_fric = (not is_sil) and (float(f[11]) >= 0.5)
        is_aspirated = (not is_sil) and (float(f[18]) >= 0.5)
        is_unreleased = (not is_sil) and (float(f[27]) >= 0.5)
        is_voiced = (not is_sil) and (float(f[17]) >= 0.5)
        is_nasal = (not is_sil) and (float(f[13]) >= 0.5)
        is_nasal_release = is_stop and (not is_glottal_stop) and (float(f[13]) > 0.1)
        is_oral_obstruent = (is_stop or is_fric) and (not is_glottal_stop) and (not is_nasal_release) and (not is_nasal)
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
            "sym": ALIGN_M33_VOCAB[pid],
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
            "is_nasal_bank": ALIGN_M33_VOCAB[pid] in _NASAL_BANK_SYMS,
            "is_nasal_release": is_nasal_release,
            "is_oral_obstruent": is_oral_obstruent,
            "is_velar_voiced_stop": is_stop and is_voiced and (3 in zones),
            "zones": zones,
        }
    return meta


def _write_t1_v23_progress(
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
        "step_id": "P1C_vox2align",
        "model_key": "vox2align_core23",
        "script": "train_vox2align_core23.py",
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


def _compute_left_cls_table(stop_meta: dict[int, dict[str, Any]]) -> np.ndarray:
    cls_lut = np.full(VOCAB_SIZE, CTX_SONORANT, dtype=np.int64)
    cls_lut[0] = CTX_SIL_BOS
    cls_lut[SIL_ID] = CTX_SIL_BOS
    for pid in range(2, VOCAB_SIZE):
        m = stop_meta[pid]
        if m["is_nasal"]:
            cls_lut[pid] = CTX_NASAL
        elif m["is_vowel"]:
            cls_lut[pid] = CTX_VOWEL
        elif m["is_stop"] or m["is_fric"] or m["is_affricate"]:
            cls_lut[pid] = CTX_OBSTRUENT
        else:
            cls_lut[pid] = CTX_SONORANT
    return cls_lut


def _build_ccpal_candidate_tables_v23() -> tuple[np.ndarray, np.ndarray]:
    """Build `(VOCAB_SIZE, NUM_LANGS, 5, 4)` Core 2.3 CC-PAL candidate IDs & masks (zero fortis targets)."""
    cand_ids = np.full((VOCAB_SIZE, NUM_LANGS, NUM_LEFT_CTX, 4), -1, dtype=np.int64)
    cand_mask = np.zeros((VOCAB_SIZE, NUM_LANGS, NUM_LEFT_CTX, 4), dtype=np.bool_)
    for pid in range(VOCAB_SIZE):
        cand_ids[pid, :, :, 0] = pid
        cand_mask[pid, :, :, 0] = True

    def _reg(lang_id: int, ctx_list: tuple[int, ...], center_sym: str, alt_syms: tuple[str, ...]) -> None:
        if center_sym not in SYM2ID:
            return
        cid = SYM2ID[center_sym]
        alts = [SYM2ID[s] for s in alt_syms if s in SYM2ID and SYM2ID[s] != cid][:3]
        if not alts:
            return
        for aid in [cid] + alts:
            if aid in FORTIS_SET:
                raise RuntimeError(f"CC-PAL must never register fortis ID {aid}")
        for lctx in ctx_list:
            if lctx == CTX_SIL_BOS:
                continue
            for k, aid in enumerate([cid] + alts):
                cand_ids[cid, lang_id, lctx, k] = aid
                cand_mask[cid, lang_id, lctx, k] = True

    sonorant_left = (CTX_VOWEL, CTX_NASAL, CTX_SONORANT)
    voiceless_son_left = (CTX_VOWEL, CTX_SONORANT)

    # Japanese: intervocalic /ɡ/ lenition/nasalization
    _reg(LANG_JA, voiceless_son_left, "\u0261", ("\u014b", "\u0263", "\u0270"))
    _reg(LANG_JA, (CTX_NASAL,), "\u0261", ("\u014b",))
    _reg(LANG_JA, voiceless_son_left, "\u0261\u02b2", ("\u014b", "\u0263", "\u0261"))
    _reg(LANG_JA, (CTX_NASAL,), "\u0261\u02b2", ("\u014b",))
    _reg(LANG_JA, voiceless_son_left, "b", ("\u03b2", "b\u0325"))
    _reg(LANG_JA, voiceless_son_left, "d", ("d\u0325",))

    # Korean: lenis voicing & velar lenition (fortis [81..86] stay strictly supervised, never CC-PAL routed)
    _reg(LANG_KO, sonorant_left, "p", ("b",))
    _reg(LANG_KO, sonorant_left, "t", ("d",))
    _reg(LANG_KO, sonorant_left, "k", ("\u0261", "\u0263"))
    _reg(LANG_KO, sonorant_left, "t\u0255", ("d\u0291",))
    _reg(LANG_KO, sonorant_left, "\u0261", ("\u0263", "k"))
    _reg(LANG_KO, sonorant_left, "d", ("t",))
    _reg(LANG_KO, (CTX_VOWEL,), "\u014b", ("\u0270\u0303",))

    # Mandarin: ZERO p/t/k voicing; post-vowel coda /ŋ/ -> [ɰ̃] only
    _reg(LANG_ZH, (CTX_VOWEL,), "\u014b", ("\u0270\u0303",))

    # English: intervocalic flapping + post-vowel coda /ŋ/ -> [ɰ̃]
    _reg(LANG_EN, (CTX_VOWEL,), "t", ("\u027e", "d\u0325"))
    _reg(LANG_EN, (CTX_VOWEL,), "d", ("\u027e", "d\u0325"))
    _reg(LANG_EN, (CTX_VOWEL,), "\u014b", ("\u0270\u0303",))

    assert not bool(cand_mask[:, :, CTX_SIL_BOS, 1:].any())
    assert not bool(cand_mask[FORTIS_IDS, :, :, 1:].any())
    assert not (FORTIS_SET & set(np.unique(cand_ids[..., 1:]).tolist()))
    assert not bool(cand_mask[:, LANG_AUTO_IPA, :, 1:].any())
    assert not bool(cand_mask[:, LANG_SING_ZH, :, 1:].any())
    assert not bool(cand_mask[:, LANG_SING_EN, :, 1:].any())
    return cand_ids, cand_mask


class CCPALRouterV23(nn.Module):
    """Calibrated Core 2.3 Context-Conditioned Allophone Router.

    Fixes Core 2.2 bottlenecks diagnosed in `task-132` & `task-243`:
      - Temperature-damped warm-start logit fusion (`bar_z_scale = 0.45`) prevents huge pretrained logit
        gaps from starving genuine physical `/ŋ/ -> [ɰ̃]` and JVS `/ɡ/ -> {ŋ, ɣ, ɰ}` shifts.
      - Branch A (`/ŋ/ -> [ɰ̃]`): `thresh_open = 0.30` (0.33 after high-back vowels), wider contrast
        `e(ŋ)=3.0 vs e(ɰ̃)=0.0` when `a_vel_min > thresh_open & vo_open >= 0.40 & bar_gam >= 0.30`.
      - Branch B (`LANG_KO`): calibrated dual-gate (`bar_ra_int >= 0.18, wav_low_p25 >= -26.0, wav_lh_mean >= 20.0`).
      - Branch C (`LANG_JA`): raises `ɣ` upper `min_urel` knee from `0.52 -> 0.78` and strengthens
        `open_pen` on unclosed intervocalic stops (`0.22` knee, `1.4x` weight) so JVS `/ɡ/ -> ɣ/ŋ` recovers >= 0.68.
    """

    def __init__(
        self,
        cand_ids_np: np.ndarray,
        cand_mask_np: np.ndarray,
        feat35_mat: np.ndarray,
        stop_meta: dict[int, dict[str, Any]],
    ) -> None:
        super().__init__()
        self.register_buffer("cand_ids", torch.from_numpy(cand_ids_np.copy()))
        self.register_buffer("cand_mask", torch.from_numpy(cand_mask_np.copy()))
        offdiag = torch.ones((VOCAB_SIZE, NUM_LANGS, NUM_LEFT_CTX, 4), dtype=torch.float32)
        offdiag[..., 0] = 0.0
        self.register_buffer("offdiag_mask", offdiag)
        self.register_buffer("feat35_table", torch.from_numpy(feat35_mat.astype(np.float32).copy()))

        self.is_oral_obstruent_lut = np.array([bool(stop_meta[i]["is_oral_obstruent"]) for i in range(VOCAB_SIZE)], dtype=bool)
        self.is_nasal_lut = np.array([bool(stop_meta[i]["is_nasal"]) for i in range(VOCAB_SIZE)], dtype=bool)
        self.is_stop_lut = np.array([bool(stop_meta[i]["is_stop"]) for i in range(VOCAB_SIZE)], dtype=bool)
        self.is_fric_lut = np.array([bool(stop_meta[i]["is_fric"]) for i in range(VOCAB_SIZE)], dtype=bool)
        self.is_voiced_lut = np.array([bool(stop_meta[i]["is_voiced"]) for i in range(VOCAB_SIZE)], dtype=bool)
        self.approx_ids = frozenset(SYM2ID[s] for s in ("\u0270", "\u0270\u0303", "j", "w", "\u028b") if s in SYM2ID)
        self.cand_ids_np = cand_ids_np
        self.cand_mask_np = cand_mask_np
        self.active_offdiag_count = float(max(1, int(cand_mask_np[..., 1:].sum())))
        self.W_raw = nn.Parameter(torch.zeros(VOCAB_SIZE, NUM_LANGS, NUM_LEFT_CTX, 4, dtype=torch.float32))

    def effective_w(self) -> torch.Tensor:
        return self.W_raw.clamp(-2.8, 2.8) * self.offdiag_mask

    def span_energy_np_v23(
        self,
        orig_pid: int,
        lang_id: int,
        left_cls: int,
        prev_pid: int,
        phi_sl: np.ndarray,
        gam_sl: np.ndarray,
        urel_sl: np.ndarray,
        sub_sl: np.ndarray,
        ra_sl: np.ndarray,
        vo_norm_sl: np.ndarray,
        ar6_sl: np.ndarray,
        wav_low_sl: np.ndarray,
        wav_lh_sl: np.ndarray,
    ) -> np.ndarray:
        cids = self.cand_ids_np[orig_pid, lang_id, left_cls]
        cmask = self.cand_mask_np[orig_pid, lang_id, left_cls]
        e_vec = np.zeros(4, dtype=np.float32)
        span = int(len(ra_sl))
        w_wav = min(1.0, max(0.0, float(span - 1) / 2.0))

        bar_phi = float(np.mean(phi_sl))
        bar_gam = float(np.mean(gam_sl))
        vo_phys = (float(np.mean(vo_norm_sl)) + 1.0) * 0.8 - 0.1
        vo_open = 1.0 / (1.0 + math.exp(-max(-20.0, min(20.0, (vo_phys - 0.10) / 0.06))))
        min_urel = float(np.min(urel_sl))
        unclosed_frac = float(np.mean((sub_sl & BIT_UNCLOSED_STOP) != 0))
        bar_ra = float(np.mean(ra_sl))
        passive_velar_dev = bool(np.any((sub_sl & BIT_PASSIVE_VELAR_DEVOICE) != 0))
        open_pen = max(0.0, min(1.0, (min_urel - 0.22) / 0.24))

        cl_mask = (sub_sl & BIT_CLOSURE) != 0
        if bool(cl_mask.any()):
            sl_int = cl_mask
        elif span >= 3:
            sl_int = np.zeros(span, dtype=bool)
            sl_int[1:-1] = True
        else:
            sl_int = np.ones(span, dtype=bool)

        wav_low_p25 = float(np.percentile(wav_low_sl[sl_int], 25))
        wav_lh_mean = float(np.mean(wav_lh_sl[sl_int]))
        bar_ra_int = float(np.mean(ra_sl[sl_int]))
        a_vel_min = float(np.min(ar6_sl[:, 3]))

        # Branch A: Calibrated post-vowel coda /ŋ/ -> [ɰ̃] velar-openness gate
        if orig_pid == NG_ID:
            thresh_open = 0.33 if prev_pid in HI_BACK_VOWEL_IDS else 0.30
            for k in range(4):
                if not cmask[k] or cids[k] <= SIL_ID:
                    continue
                uid = int(cids[k])
                if a_vel_min <= 0.18:
                    e = 0.0 if uid == NG_ID else 3.2
                elif span >= 2 and a_vel_min > thresh_open and vo_open >= 0.40 and bar_gam >= 0.30:
                    e = 3.0 if uid == NG_ID else 0.0
                else:
                    e = 0.0 if uid == NG_ID else 1.2
                e_vec[k] = e
            return e_vec

        # Branch B: Calibrated LANG_KO dual-gate (recovers true intervocalic voicing without voiceless leakage)
        if lang_id == LANG_KO:
            has_vd_dual = (span >= 2) and (bar_ra_int >= 0.18) and (wav_low_p25 >= -26.0) and (wav_lh_mean >= 20.0)
            has_dz_dual = (span >= 2) and (bar_ra_int >= 0.18) and (wav_low_p25 >= -24.0) and (wav_lh_mean >= 5.0)
            gamma_id = SYM2ID.get("\u0263", -1)
            k_id = SYM2ID["k"]
            t_id = SYM2ID["t"]
            d_id = SYM2ID["d"]
            g_id = SYM2ID["\u0261"]
            tc_id = SYM2ID["t\u0255"]
            dz_id = SYM2ID["d\u0291"]

            for k in range(4):
                if not cmask[k] or cids[k] <= SIL_ID:
                    continue
                uid = int(cids[k])
                e = 0.0
                if orig_pid in KO_VL_STOP_SET:
                    if uid == orig_pid:
                        if wav_low_p25 >= -20.0 and bar_ra_int >= 0.26:
                            e += 1.8 * w_wav
                    else:
                        if not has_vd_dual:
                            e += 2.4
                        if uid == gamma_id and a_vel_min < 0.09:
                            e += 0.9
                elif orig_pid == tc_id:
                    if uid == tc_id:
                        if wav_low_p25 >= -18.0 and bar_ra_int >= 0.26 and wav_lh_mean >= 5.0:
                            e += 1.8 * w_wav
                    elif uid == dz_id:
                        if not has_dz_dual:
                            e += 2.4
                elif orig_pid == g_id:
                    vl_confirmed = (wav_low_p25 <= -30.0) and (bar_ra_int <= 0.06)
                    if uid == g_id:
                        if vl_confirmed:
                            e += 1.3
                    elif uid == gamma_id:
                        if not (has_vd_dual and min_urel > 0.14):
                            e += 2.0
                    elif uid == k_id:
                        if not vl_confirmed:
                            e += 2.5
                elif orig_pid == d_id:
                    vl_extreme = (wav_low_p25 <= -32.0) and (wav_lh_mean <= 22.0) and (bar_ra_int <= 0.04)
                    if uid == d_id:
                        if vl_extreme:
                            e += 1.3
                    elif uid == t_id:
                        if not vl_extreme:
                            e += 2.6
                e_vec[k] = e
            return e_vec

        # Branch C: LANG_JA & LANG_EN non-/ŋ/ routes (calibrated for JVS /ɡ/ -> ɣ/ŋ recovery)
        for k in range(4):
            if not cmask[k] or cids[k] <= SIL_ID:
                continue
            uid = int(cids[k])
            e = 0.0
            if self.is_oral_obstruent_lut[uid]:
                e += 1.6 * bar_gam * (0.55 * bar_phi + 0.45 * vo_open)
            elif self.is_nasal_lut[uid]:
                e += 1.8 * bar_gam * (1.0 - vo_open)
            else:
                e += 1.6 * bar_gam * (0.3 * bar_phi + 0.7 * vo_open)

            if self.is_stop_lut[uid]:
                e += 1.8 * unclosed_frac + 1.4 * open_pen
                if lang_id == LANG_JA and uid == SYM2ID["\u0261"] and a_vel_min > 0.14:
                    e += 1.2 * min(1.0, (a_vel_min - 0.14) / 0.18)
            elif uid in self.approx_ids:
                e += 1.3 * max(0.0, min(1.0, (0.38 - min_urel) / 0.18))
            elif not self.is_nasal_lut[uid]:
                # Velar fricative ɣ: allow natural intervocalic min_urel up to 0.78 (JVS p75=0.61)
                e += 1.2 * max(0.0, min(1.0, (0.12 - min_urel) / 0.09))
                if self.is_fric_lut[uid]:
                    e += 0.6 * max(0.0, min(1.0, (min_urel - 0.78) / 0.25))

            if self.is_voiced_lut[uid]:
                if (not passive_velar_dev) and bar_ra < -0.05:
                    e += 1.0 * min(1.0, (-0.05 - bar_ra) / 0.25)
            else:
                if bar_ra > 0.18:
                    e += 1.2 * min(1.0, (bar_ra - 0.18) / 0.25)
            e_vec[k] = e
        return e_vec


def _self_check_router_v23(router: CCPALRouterV23) -> None:
    z = np.zeros(4, dtype=np.float32)
    o = np.ones(4, dtype=np.float32)
    su = np.full(4, BIT_CLOSURE, dtype=np.uint8)
    ar6_closed = np.full((4, 6), 1.2, dtype=np.float32)
    ar6_closed[:, 3] = 0.05
    ar6_open = np.full((4, 6), 1.2, dtype=np.float32)
    ar6_open[:, 3] = 0.45
    e_c = router.span_energy_np_v23(
        NG_ID, LANG_ZH, CTX_VOWEL, SYM2ID["a"],
        phi_sl=z, gam_sl=o, urel_sl=o, sub_sl=su, ra_sl=o, vo_norm_sl=np.full(4, -0.5, dtype=np.float32),
        ar6_sl=ar6_closed, wav_low_sl=z, wav_lh_sl=z,
    )
    e_o = router.span_energy_np_v23(
        NG_ID, LANG_ZH, CTX_VOWEL, SYM2ID["a"],
        phi_sl=z, gam_sl=o, urel_sl=o, sub_sl=su, ra_sl=o, vo_norm_sl=np.full(4, -0.5, dtype=np.float32),
        ar6_sl=ar6_open, wav_low_sl=z, wav_lh_sl=z,
    )
    assert float(e_c[0]) + 2.0 < float(e_c[1]), f"Closed /ŋ/ must strongly prefer ŋ: {e_c}"
    assert float(e_o[0]) > float(e_o[1]) + 2.0, f"Open /ŋ/ must strongly prefer ɰ̃: {e_o}"

    # Verify JVS lenited intervocalic /ɡ/ (min_urel=0.55, a_vel=0.22, closed VO=-0.90) prefers ɣ over ɡ!
    ar6_ja = np.full((4, 6), 1.2, dtype=np.float32)
    ar6_ja[:, 3] = 0.22
    e_ja = router.span_energy_np_v23(
        SYM2ID["\u0261"], LANG_JA, CTX_VOWEL, SYM2ID["a"],
        phi_sl=z, gam_sl=o, urel_sl=np.full(4, 0.55, dtype=np.float32),
        sub_sl=np.full(4, BIT_UNCLOSED_STOP, dtype=np.uint8), ra_sl=np.full(4, 0.7, dtype=np.float32),
        vo_norm_sl=np.full(4, -0.90, dtype=np.float32), ar6_sl=ar6_ja, wav_low_sl=z, wav_lh_sl=z,
    )
    # Candidate order for JA ɡ: [ɡ, ŋ, ɣ, ɰ]
    assert float(e_ja[2]) + 1.0 < float(e_ja[0]), f"JVS lenited /ɡ/ must strongly prefer ɣ over ɡ: {e_ja}"

    e_ko_vl = router.span_energy_np_v23(
        SYM2ID["k"], LANG_KO, CTX_VOWEL, SYM2ID["a"],
        phi_sl=z, gam_sl=z, urel_sl=z, sub_sl=su, ra_sl=np.full(4, 0.02, dtype=np.float32),
        vo_norm_sl=np.full(4, -0.9, dtype=np.float32), ar6_sl=ar6_closed,
        wav_low_sl=np.full(4, -36.0, dtype=np.float32), wav_lh_sl=np.full(4, 18.0, dtype=np.float32),
    )
    assert float(e_ko_vl[0]) < float(e_ko_vl[1]), f"KO voiceless /k/ must reject ɡ: {e_ko_vl}"


class Vox2AlignCore23(nn.Module):
    """Drop-in ONNX-compatible `Vox2AlignM33` + `feat35_head` + training-only `CCPALRouterV23`."""

    def __init__(
        self,
        *,
        vocab_size: int = VOCAB_SIZE,
        num_langs: int = NUM_LANGS,
        hidden: int = 256,
        blocks: int = 10,
        heads: int = 4,
        conv_k: int = 31,
        dropout: float = 0.05,
        cand_ids_np: np.ndarray,
        cand_mask_np: np.ndarray,
        feat35_mat: np.ndarray,
        stop_meta: dict[int, dict[str, Any]],
    ) -> None:
        super().__init__()
        self.aligner = Vox2AlignM33(
            vocab_size=vocab_size,
            num_langs=num_langs,
            hidden=hidden,
            blocks=blocks,
            heads=heads,
            conv_k=conv_k,
            dropout=dropout,
        )
        self.feat35_head = nn.Linear(hidden, 35)
        self.ccpal = CCPALRouterV23(cand_ids_np, cand_mask_np, feat35_mat, stop_meta)

    def warm_start(self, ckpt_path: Path, *, unfreeze_fortis: bool = True) -> dict[str, Any]:
        ck = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
        sd = _extract_sd(ck)
        if any(k.startswith("aligner.") for k in sd):
            align_sd = {k[len("aligner."):]: v for k, v in sd.items() if k.startswith("aligner.")}
            self.aligner.load_state_dict(align_sd, strict=True)
            f35_sd = {k[len("feat35_head."):]: v for k, v in sd.items() if k.startswith("feat35_head.")}
            if f35_sd:
                self.feat35_head.load_state_dict(f35_sd, strict=True)
            src_kind = "vox2align_core22"
        else:
            self.aligner.load_state_dict(sd, strict=True)
            with torch.no_grad():
                self.feat35_head.weight.zero_()
                self.feat35_head.bias.zero_()
                self.feat35_head.weight[:32].copy_(self.aligner.feat32_head.weight)
                self.feat35_head.bias[:32].copy_(self.aligner.feat32_head.bias)
            src_kind = "vox2align_m33_raw"

        # Reset CCPAL router W_raw to zero so Core 2.3 learns clean calibrated priors from scratch
        with torch.no_grad():
            self.ccpal.W_raw.zero_()
            if unfreeze_fortis:
                # Warm-initialize dead [81..86] fortis rows from lenis counterparts with conservative -2.0 bias
                for head in (self.aligner.phone_frame_head, self.aligner.phone_ctc_head):
                    for f_id, l_id in FORTIS_TO_LENIS.items():
                        head.weight[f_id].copy_(head.weight[l_id])
                        if head.bias is not None:
                            head.bias[f_id].fill_(-2.0)
            else:
                for head in (self.aligner.phone_frame_head, self.aligner.phone_ctc_head):
                    head.weight[FORTIS_IDS] = 0.0
                    if head.bias is not None:
                        head.bias[FORTIS_IDS] = -24.0
        return {"warm_source": str(ckpt_path), "kind": src_kind, "unfreeze_fortis": bool(unfreeze_fortis)}

    def forward(
        self,
        acoustic_165: torch.Tensor,
        pitch_4: torch.Tensor,
        lang_id: torch.Tensor,
        valid_mask: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        a = self.aligner
        x = torch.cat([acoustic_165, pitch_4], dim=-1).transpose(1, 2)
        x = a.stem_norm(a.stem(x).transpose(1, 2))
        x = x + a.lang_emb(lang_id.clamp(0, a.num_langs - 1)).unsqueeze(1).to(x.dtype)
        if valid_mask is not None:
            x = x * valid_mask.unsqueeze(-1).to(x.dtype)
        for blk in a.blocks:
            x = blk(x, valid_mask=valid_mask)
        if valid_mask is not None:
            x = x * valid_mask.unsqueeze(-1).to(x.dtype)
        for ref in a.refine:
            x = ref(x)
            if valid_mask is not None:
                x = x * valid_mask.unsqueeze(-1).to(x.dtype)
        h = a.out_norm(x)
        if valid_mask is not None:
            h = h * valid_mask.unsqueeze(-1).to(h.dtype)
        return {
            "phone_frame": a.phone_frame_head(h),
            "phone_ctc": a.phone_ctc_head(h),
            "feat32": a.feat32_head(h),
            "feat35": self.feat35_head(h),
            "bnd": a.bnd_head(h),
            "speech": a.speech_head(h).squeeze(-1),
            "lang": a.lang_head(h),
        }


# ---------------------------------------------------------------------------
# Data Loading Helpers (Real Speech + Fortis Recovery + Singing GTSinger/VocalSet)
# ---------------------------------------------------------------------------
def _derive_bnds_and_ctc(ph: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    T = len(ph)
    pb = np.zeros(T, dtype=np.uint8)
    sb = np.zeros(T, dtype=np.uint8)
    sp = (ph != SIL_ID).astype(np.uint8)
    ctc: list[int] = []
    prev = -1
    first_sp = True
    for t in range(T):
        pid = int(ph[t])
        if t > 0 and pid != int(ph[t - 1]):
            pb[t] = 1
        if pid != SIL_ID:
            if first_sp:
                if t > 0:
                    pb[t] = 1
                sb[t] = 1
                first_sp = False
            if pid != prev:
                ctc.append(pid)
        prev = pid
    return pb, sb, sp, np.asarray(ctc, dtype=np.uint8)


def _make_empty_contract_fields(T: int) -> dict[str, np.ndarray]:
    return {
        "m33_f16": np.zeros((T, 33), dtype=np.float16),
        "ar6_f16": np.full((T, 6), 1.5, dtype=np.float16),
        "gamma_obs_vo": np.zeros(T, dtype=np.float16),
        "subphase_mask": np.zeros(T, dtype=np.uint8),
        "phi_shunt": np.zeros(T, dtype=np.float16),
        "u_rel": np.zeros(T, dtype=np.float16),
        "wav_low_rel_db": np.full(T, -60.0, dtype=np.float16),
        "wav_lh_ratio_db": np.zeros(T, dtype=np.float16),
    }


def _build_v1_to_v2_remap(v1_manifest_path: Path) -> np.ndarray:
    m1 = json.loads(v1_manifest_path.read_text(encoding="utf-8"))
    v1_vocab = m1["vocab"]
    lut = np.full(len(v1_vocab), SIL_ID, dtype=np.uint8)
    for i, sym in enumerate(v1_vocab):
        if sym in SYM2ID:
            lut[i] = np.uint8(SYM2ID[sym])
    return lut


def _load_gtsinger_v1_items(
    v1_manifest_path: Path,
    split: str,
    *,
    max_clips: int = 0,
) -> list[dict[str, Any]]:
    """Load pre-aligned GTSinger ZH/EN singing shards from v1 corpus, remapping 182->252 IDs 1-to-1."""
    if not v1_manifest_path.is_file():
        return []
    m1 = json.loads(v1_manifest_path.read_text(encoding="utf-8"))
    remap = _build_v1_to_v2_remap(v1_manifest_path)
    shards = [
        str(s["path"])
        for s in m1.get("shards", {}).get(split, [])
        if any("gtsinger" in str(src).lower() for src in s.get("sources", []))
    ]
    out: list[dict[str, Any]] = []
    for sp in shards:
        if not os.path.isfile(sp):
            continue
        recs = torch.load(sp, map_location="cpu", weights_only=False)
        for r in recs:
            src = str(r.get("source", ""))
            if "gtsinger" not in src.lower():
                continue
            T = int(r["n_frames"])
            if T < 25 or T > 450:
                continue
            ph_v1 = np.asarray(r["phone_ids"][:T], dtype=np.int64)
            ph = remap[np.clip(ph_v1, 0, len(remap) - 1)]
            pb = np.asarray(r["phone_bnd"][:T], dtype=np.uint8).copy()
            for t in range(1, T):
                if ph[t] != ph[t - 1]:
                    pb[t] = max(int(pb[t]), 1)
            sb = np.asarray(r["syl_bnd"][:T], dtype=np.uint8)
            sp_m = (ph != SIL_ID).astype(np.uint8)
            ctc_l: list[int] = []
            prev = -1
            for p in ph:
                pi = int(p)
                if pi != SIL_ID and pi != prev:
                    ctc_l.append(pi)
                prev = pi
            lid = LANG_SING_ZH if "zh" in src.lower() else LANG_SING_EN
            fq = np.asarray(r["f0_q16"][:T], dtype=np.int16)
            f0_v = fq.astype(np.float32) / 16.0
            p90_f0 = float(np.percentile(f0_v[f0_v > 20.0], 90)) if bool((f0_v > 20.0).any()) else 0.0
            it = {
                "utt_id": str(r.get("utt_id", "")),
                "source": src,
                "family_id": 0,
                "spk_id": str(r.get("spk_id", "")),
                "lang_id": int(lid),
                "n_frames": T,
                "wav_i16": np.asarray(r["wav_i16"][: T * HOP], dtype=np.int16),
                "phone_ids": ph,
                "phone_bnd": pb,
                "syl_bnd": sb,
                "speech_mask": sp_m,
                "ctc_phones": np.asarray(ctc_l, dtype=np.uint8),
                "f0_q16": fq,
                "fine_mask_t": np.ones(T, dtype=np.bool_),
                "is_fine_anchor": False,
                "is_singing": True,
                "p90_f0_hz": p90_f0,
                **_make_empty_contract_fields(T),
            }
            out.append(it)
            if max_clips > 0 and len(out) >= max_clips:
                return out
    return out


def _index_vocalset_files(vocalset_root: Path) -> tuple[list[tuple[Path, str, str, str]], list[tuple[Path, str, str, str]]]:
    """Index VocalSet clean sustained vowel clips split strictly by speaker (`f8/f9/m10/m11` -> val)."""
    if not vocalset_root.is_dir():
        return [], []
    tr_files: list[tuple[Path, str, str, str]] = []
    va_files: list[tuple[Path, str, str, str]] = []
    for wav_p in sorted(vocalset_root.rglob("*.wav")):
        rel = wav_p.relative_to(vocalset_root)
        if len(rel.parts) < 3:
            continue
        spk = rel.parts[0].lower()
        tech = rel.parts[1].lower()
        if spk == "unknown" or tech not in VOCALSET_ALLOWED_TECHS:
            continue
        toks = wav_p.stem.lower().split("_")
        v_sym = toks[-1] if toks[-1] in ("a", "e", "i", "o", "u") else None
        if v_sym is None:
            m = VOCALSET_VOWEL_RE.search(wav_p.name)
            v_sym = m.group(1).lower() if m else None
        if v_sym not in SYM2ID:
            continue
        entry = (wav_p, spk, tech, v_sym)
        if spk in VOCALSET_VAL_SPEAKERS:
            va_files.append(entry)
        else:
            tr_files.append(entry)
    return tr_files, va_files


def _load_vocalset_clip(
    wav_p: Path,
    spk: str,
    tech: str,
    v_sym: str,
    *,
    max_frames: int = 240,
    rng: np.random.Generator | None = None,
) -> dict[str, Any] | None:
    """Read a VocalSet WAV on CPU, resample to 16 kHz, extract WideF0, and label active sung vowel frames."""
    try:
        wav, sr = sf.read(str(wav_p), dtype="float32", always_2d=False)
    except Exception:
        return None
    if wav.ndim > 1:
        wav = wav.mean(axis=1)
    if sr != SR_16K:
        g = math.gcd(int(sr), SR_16K)
        wav = resample_poly(wav, SR_16K // g, int(sr) // g).astype(np.float32)
    T_full = len(wav) // HOP
    if T_full < 25:
        return None
    # Random or centered crop to <= max_frames keeping peak energy region
    frames_w = wav[: T_full * HOP].reshape(T_full, HOP)
    rms = np.sqrt(np.mean(frames_w * frames_w, axis=1) + 1e-10)
    pk_rms = float(np.max(rms))
    if pk_rms < 1e-4:
        return None
    active = rms >= (pk_rms * 0.045)  # ~-27 dB from clip peak
    act_idx = np.flatnonzero(active)
    if act_idx.size < 12:
        return None
    if T_full > max_frames:
        a0, a1 = int(act_idx[0]), int(act_idx[-1]) + 1
        if a1 - a0 <= max_frames:
            pad_avail = max_frames - (a1 - a0)
            s0 = max(0, a0 - pad_avail // 2)
            s1 = min(T_full, s0 + max_frames)
            s0 = max(0, s1 - max_frames)
        else:
            lo = max(0, a0 - 6)
            hi = max(lo + 1, a1 - max_frames + 6)
            s0 = int(rng.integers(lo, hi)) if (rng is not None and hi > lo) else ((a0 + a1 - max_frames) // 2)
            s0 = max(0, min(T_full - max_frames, s0))
            s1 = s0 + max_frames
        wav = wav[s0 * HOP : s1 * HOP]
        active = active[s0:s1]
        T = s1 - s0
    else:
        wav = wav[: T_full * HOP]
        T = T_full

    f0_hz, v_f0 = extract_m33_wide_f0_np(wav)
    f0_hz = f0_hz[:T]
    v_f0 = v_f0[:T]
    # Active sung vowel frames = RMS active & (voiced OR surrounded by active energy)
    speech_m = active.astype(bool)
    if int(speech_m.sum()) < 10:
        return None
    v_pid = SYM2ID[v_sym]
    ph = np.where(speech_m, v_pid, SIL_ID).astype(np.uint8)
    pb, sb, sp_m, ctc = _derive_bnds_and_ctc(ph)
    fq = np.clip(np.round(np.where(v_f0 > 0.5, f0_hz, 0.0) * 16.0), 0, 32000).astype(np.int16)
    f0_act = f0_hz[(v_f0 > 0.5) & speech_m]
    med_f0 = float(np.median(f0_act)) if f0_act.size >= 5 else 0.0
    pk = max(1e-6, float(np.max(np.abs(wav))))
    w_i16 = np.clip(np.round((wav / pk) * 0.85 * 32767.0), -32767, 32767).astype(np.int16)
    return {
        "utt_id": f"vocalset_{spk}_{tech}_{wav_p.stem}",
        "source": f"vocalset_{tech}",
        "family_id": 0,
        "spk_id": spk,
        "lang_id": LANG_SING_EN,
        "n_frames": T,
        "wav_i16": w_i16,
        "phone_ids": ph,
        "phone_bnd": pb,
        "syl_bnd": sb,
        "speech_mask": sp_m,
        "ctc_phones": ctc,
        "f0_q16": fq,
        "fine_mask_t": np.ones(T, dtype=np.bool_),
        "is_fine_anchor": False,
        "is_singing": True,
        "has_phone_labels": True,
        "vowel_sym": v_sym,
        "med_f0_hz": med_f0,
        **_make_empty_contract_fields(T),
    }


def _index_m4soprano_files(m4_root: Path, *, max_train: int = 500, max_val: int = 100) -> tuple[list[tuple[Path, str]], list[tuple[Path, str]]]:
    """Index M4Singer soprano clips split strictly by singer (`m4_soprano_1/2` -> train, `m4_soprano_3` -> val)."""
    if not m4_root.is_dir():
        return [], []
    tr_files: list[tuple[Path, str]] = []
    va_files: list[tuple[Path, str]] = []
    for spk in ("m4_soprano_1", "m4_soprano_2", "m4_soprano_3"):
        sdir = m4_root / spk
        if not sdir.is_dir():
            continue
        wavs = sorted(sdir.glob("*.wav"))
        if spk == "m4_soprano_3":
            step = max(1, len(wavs) // max(1, max_val))
            va_files.extend((w, spk) for w in wavs[::step][:max_val])
        else:
            cap_each = max(1, max_train // 2)
            step = max(1, len(wavs) // cap_each)
            tr_files.extend((w, spk) for w in wavs[::step][:cap_each])
    return tr_files[:max_train], va_files[:max_val]


def _load_m4soprano_clip(wav_p: Path, spk: str, *, max_frames: int = 240) -> dict[str, Any] | None:
    """Load an unlabeled M4Singer soprano WAV as semi-supervised singing speech + LANG_SING_ZH clip."""
    try:
        wav, sr = sf.read(str(wav_p), dtype="float32", always_2d=False)
    except Exception:
        return None
    if wav.ndim > 1:
        wav = wav.mean(axis=1)
    if sr != SR_16K:
        g = math.gcd(int(sr), SR_16K)
        wav = resample_poly(wav, SR_16K // g, int(sr) // g).astype(np.float32)
    T_full = len(wav) // HOP
    if T_full < 30:
        return None
    frames_w = wav[: T_full * HOP].reshape(T_full, HOP)
    rms = np.sqrt(np.mean(frames_w * frames_w, axis=1) + 1e-10)
    pk_rms = float(np.max(rms))
    if pk_rms < 1e-4:
        return None
    active = rms >= (pk_rms * 0.045)
    if int(active.sum()) < 15:
        return None
    if T_full > max_frames:
        s0 = (T_full - max_frames) // 2
        wav = wav[s0 * HOP : (s0 + max_frames) * HOP]
        active = active[s0 : s0 + max_frames]
        T = max_frames
    else:
        wav = wav[: T_full * HOP]
        T = T_full
    f0_hz, v_f0 = extract_m33_wide_f0_np(wav)
    f0_hz, v_f0 = f0_hz[:T], v_f0[:T]
    fq = np.clip(np.round(np.where(v_f0 > 0.5, f0_hz, 0.0) * 16.0), 0, 32000).astype(np.int16)
    f0_act = f0_hz[(v_f0 > 0.5) & active]
    med_f0 = float(np.median(f0_act)) if f0_act.size >= 5 else 0.0
    pk = max(1e-6, float(np.max(np.abs(wav))))
    w_i16 = np.clip(np.round((wav / pk) * 0.85 * 32767.0), -32767, 32767).astype(np.int16)
    sp_m = active.astype(np.uint8)
    return {
        "utt_id": f"m4singer_{spk}_{wav_p.stem}",
        "source": "m4singer_soprano",
        "family_id": 0,
        "spk_id": spk,
        "lang_id": LANG_SING_ZH,
        "n_frames": T,
        "wav_i16": w_i16,
        "phone_ids": np.full(T, SIL_ID, dtype=np.uint8),
        "phone_bnd": np.zeros(T, dtype=np.uint8),
        "syl_bnd": np.zeros(T, dtype=np.uint8),
        "speech_mask": sp_m,
        "ctc_phones": np.zeros(0, dtype=np.uint8),
        "f0_q16": fq,
        "fine_mask_t": np.ones(T, dtype=np.bool_),
        "is_fine_anchor": False,
        "is_singing": True,
        "has_phone_labels": False,
        "med_f0_hz": med_f0,
    }


def _pack_singing_item_compact(it: dict[str, Any]) -> dict[str, Any]:
    return {
        "utt_id": it["utt_id"],
        "source": it["source"],
        "spk_id": it["spk_id"],
        "lang_id": int(it["lang_id"]),
        "n_frames": int(it["n_frames"]),
        "wav_i16": it["wav_i16"],
        "phone_ids": it["phone_ids"],
        "phone_bnd": it["phone_bnd"],
        "syl_bnd": it["syl_bnd"],
        "speech_mask": it["speech_mask"],
        "ctc_phones": it["ctc_phones"],
        "f0_q16": it["f0_q16"],
        "has_phone_labels": bool(it.get("has_phone_labels", True)),
        "vowel_sym": str(it.get("vowel_sym", "")),
        "med_f0_hz": float(it.get("med_f0_hz", 0.0)),
    }


def _unpack_singing_item_compact(raw: dict[str, Any]) -> dict[str, Any]:
    T = int(raw["n_frames"])
    out = dict(raw)
    out.update({
        "family_id": 0,
        "fine_mask_t": np.ones(T, dtype=np.bool_),
        "is_fine_anchor": False,
        "is_singing": True,
        "has_phone_labels": bool(raw.get("has_phone_labels", True)),
        **_make_empty_contract_fields(T),
    })
    return out


def build_singing_align_cache_cpu(
    vocalset_root: Path,
    m4singer_root: Path,
    cache_path: Path,
    *,
    workers: int = 8,
) -> dict[str, Any]:
    """Build compact CPU cache of VocalSet (train/val) + M4Singer soprano (train/val) clips."""
    from concurrent.futures import ThreadPoolExecutor

    t0 = time.perf_counter()
    vs_tr_idx, vs_va_idx = _index_vocalset_files(vocalset_root)
    m4_tr_idx, m4_va_idx = _index_m4soprano_files(m4singer_root, max_train=500, max_val=100)

    def _run_vs(entry: tuple[Path, str, str, str]) -> dict[str, Any] | None:
        it = _load_vocalset_clip(*entry, rng=None)
        return _pack_singing_item_compact(it) if it is not None else None

    def _run_m4(entry: tuple[Path, str]) -> dict[str, Any] | None:
        it = _load_m4soprano_clip(*entry)
        return _pack_singing_item_compact(it) if it is not None else None

    with ThreadPoolExecutor(max_workers=max(1, int(workers))) as ex:
        vs_tr = [x for x in ex.map(_run_vs, vs_tr_idx) if x is not None]
        vs_va = [x for x in ex.map(_run_vs, vs_va_idx) if x is not None]
        m4_tr = [x for x in ex.map(_run_m4, m4_tr_idx) if x is not None]
        m4_va = [x for x in ex.map(_run_m4, m4_va_idx) if x is not None]

    def _band_counts(items: list[dict[str, Any]]) -> dict[str, int]:
        c = {"f0_440": 0, "f0_645": 0, "f0_880": 0}
        for it in items:
            fq = it["f0_q16"].astype(np.float32) / 16.0
            sp = it["speech_mask"] > 0
            hz = fq[sp]
            c["f0_440"] += int(((hz >= 370.0) & (hz < 540.0)).sum())
            c["f0_645"] += int(((hz >= 540.0) & (hz < 760.0)).sum())
            c["f0_880"] += int(((hz >= 760.0) & (hz <= 1150.0)).sum())
        return c

    summary = {
        "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "vocalset_train_clips": len(vs_tr),
        "vocalset_val_clips": len(vs_va),
        "m4_soprano_train_clips": len(m4_tr),
        "m4_soprano_val_clips": len(m4_va),
        "vocalset_train_hi_frames": _band_counts(vs_tr),
        "vocalset_val_hi_frames": _band_counts(vs_va),
        "m4_soprano_train_hi_frames": _band_counts(m4_tr),
        "m4_soprano_val_hi_frames": _band_counts(m4_va),
    }
    _atomic_torch_save(
        cache_path,
        {
            "version": "core23_singing_align_cache_v1",
            "summary": summary,
            "vocalset_train": vs_tr,
            "vocalset_val": vs_va,
            "m4_soprano_train": m4_tr,
            "m4_soprano_val": m4_va,
        },
    )
    return summary


def _load_d2_v23_train_waves(manifest_path: Path, *, max_shards: int = 0) -> list[dict[str, Any]]:
    """Load strictly split=='train' D2_v23 VTL 2.4 counterfactuals (palatal/coronal/velar/retroflex/pharyngeal, zero U+0348)."""
    if not manifest_path.is_file():
        return []
    dm = json.loads(manifest_path.read_text(encoding="utf-8"))
    out: list[dict[str, Any]] = []
    sh_used = 0
    for sh in dm.get("shards", []):
        if str(sh.get("split", "")).lower() != "train":
            continue
        zp = Path(sh["path"])
        if not zp.is_file():
            continue
        sh_i = int(sh.get("index", sh_used))
        with np.load(zp, allow_pickle=False) as z:
            pcm_a, sc_a = z["pcm"], z["pcm_scale"]
            f0_a, vf_a = z["f0_hz"].astype(np.float32), z["valid_f0"].astype(bool)
            ids_a, tags_a, fam_a = z["phone_ids_50"].astype(np.uint8), z["tags"], z["family_id"]
        for i in range(len(pcm_a)):
            ph = ids_a[i].astype(np.uint8).copy()
            T = len(ph)
            if any(int(x) in FORTIS_SET for x in ph):
                raise RuntimeError(f"Forbidden U+0348 found in D2_v23 train shard {sh_i}")
            w = (pcm_a[i].astype(np.float32) * float(sc_a[i]))[: T * HOP]
            pk = max(1e-6, float(np.max(np.abs(w))))
            w_i16 = np.clip(np.round((w / pk) * 0.89 * 32767.0), -32767, 32767).astype(np.int16)
            pb, sb, sp_m, ctc = _derive_bnds_and_ctc(ph)
            f0_i = np.where(vf_a[i, :T], f0_a[i, :T], 0.0)
            fq = np.clip(np.round(f0_i * 16.0), 0, 32000).astype(np.int16)
            out.append({
                "utt_id": f"d2_v23_s{sh_i:06d}_c{i:02d}_{tags_a[i]}",
                "source": "d2_v23",
                "family_id": int(fam_a[i]),
                "lang_id": LANG_AUTO_IPA,
                "true_lang_seq": np.full(T, -100, dtype=np.int64),
                "n_frames": T,
                "wav_i16": w_i16,
                "phone_ids": ph,
                "phone_bnd": pb,
                "syl_bnd": sb,
                "speech_mask": sp_m,
                "ctc_phones": ctc,
                "f0_q16": fq,
                "fine_mask_t": np.ones(T, dtype=np.bool_),
                "is_fine_anchor": True,
                "is_singing": False,
                **_make_empty_contract_fields(T),
            })
        sh_used += 1
        if max_shards > 0 and sh_used >= max_shards:
            break
    return out


def _load_d2_wave_items_grouped(d2_records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    if not d2_records:
        return []
    by_shard: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in d2_records:
        if str(r.get("split", "")).lower() == "test" or int(r.get("family_id", 0)) == 3:
            raise RuntimeError(f"Forbidden test/F3 D2 record leaked into cache: {r.get('utt_id')}")
        by_shard[str(r["shard_path"])].append(r)

    out: list[dict[str, Any]] = []
    for sp, recs in by_shard.items():
        with np.load(sp) as z:
            pcm_all, scale_all = z["pcm"], z["pcm_scale"]
            for c_rec in recs:
                ci = int(c_rec["clip_idx"])
                T = int(c_rec["n_frames"])
                w = (pcm_all[ci].astype(np.float32) * float(scale_all[ci]))[: T * HOP]
                pk = max(1e-6, float(np.max(np.abs(w))))
                w_i16 = np.clip(np.round((w / pk) * 0.89 * 32767.0), -32767, 32767).astype(np.int16)
                ph = c_rec["phone_ids"][:T].astype(np.uint8).copy()
                pb, sb, sp_m, ctc = _derive_bnds_and_ctc(ph)
                fam_id = int(c_rec["family_id"])
                out.append({
                    "utt_id": str(c_rec["utt_id"]),
                    "source": str(c_rec.get("source") or ("d2_f2b" if fam_id == 7 else "d2_counterfactual")),
                    "family_id": fam_id,
                    "lang_id": LANG_AUTO_IPA,
                    "true_lang_seq": np.full(T, -100, dtype=np.int64),
                    "n_frames": T,
                    "wav_i16": w_i16,
                    "phone_ids": ph,
                    "phone_bnd": pb,
                    "syl_bnd": sb,
                    "speech_mask": sp_m,
                    "ctc_phones": ctc,
                    "f0_q16": c_rec["f0_q16"][:T].astype(np.int16).copy(),
                    "m33_f16": c_rec["m33_f16"][:T],
                    "ar6_f16": c_rec["ar6_f16"][:T],
                    "gamma_obs_vo": c_rec["gamma_obs_vo"][:T],
                    "subphase_mask": c_rec["subphase_mask"][:T],
                    "phi_shunt": c_rec["phi_shunt"][:T],
                    "u_rel": c_rec["u_rel"][:T],
                    "wav_low_rel_db": c_rec["wav_low_rel_db"][:T],
                    "wav_lh_ratio_db": c_rec["wav_lh_ratio_db"][:T],
                    "fine_mask_t": np.ones(T, dtype=np.bool_),
                    "is_fine_anchor": True,
                    "is_singing": False,
                })
    return out


def _attach_contract_v23(
    shard_rec: dict[str, Any],
    c_rec: dict[str, Any],
    stop_meta: dict[int, dict[str, Any]],
    *,
    unfreeze_fortis: bool = True,
) -> dict[str, Any]:
    """Overlay Core 2.2 physical contract + recover true `seoul_ko` fortis labels + refine stop closure boundaries."""
    T = int(c_rec["n_frames"])
    src = str(c_rec.get("source") or shard_rec.get("source", ""))
    lid = int(shard_rec["lang_id"])
    ph = c_rec["phone_ids"][:T].astype(np.uint8).copy()

    # Recover genuine human MFA Korean fortis [81..86] from raw v2_strict seoul_ko shard
    if unfreeze_fortis and lid == LANG_KO and src == "seoul_ko":
        raw_ph = np.asarray(shard_rec["phone_ids"][:T], dtype=np.uint8)
        f_mask = np.isin(raw_ph, FORTIS_IDS)
        if bool(f_mask.any()):
            ph[f_mask] = raw_ph[f_mask]

    pb = shard_rec["phone_bnd"][:T].astype(np.uint8).copy()
    sub = c_rec["subphase_mask"][:T].astype(np.uint8).copy()
    wlow = c_rec["wav_low_rel_db"][:T].astype(np.float32)

    # Backfill closure/release transition sharpness on doreco / ar / fa / ko stops
    if src in ("doreco", "arabic_ar", "persian_fa", "seoul_ko"):
        r0 = 0
        for ti in range(1, T + 1):
            if ti == T or int(ph[ti]) != int(ph[r0]):
                pid = int(ph[r0])
                if pid > SIL_ID and stop_meta[pid]["is_stop"] and (ti - r0) >= 3:
                    # Ensure span entry carries phone boundary and internal release rise carries subphase clarity
                    if r0 > 0:
                        pb[r0] = 1
                    if ti < T:
                        pb[ti] = 1
                    if not bool((sub[r0:ti] & BIT_CLOSURE).any()):
                        # Mark lowest-energy leading frames inside stop span as closure
                        n_cl = max(1, (ti - r0) // 2)
                        if float(np.mean(wlow[r0 : r0 + n_cl])) < float(np.mean(wlow[r0 + n_cl : ti])) + 3.0:
                            sub[r0 : r0 + n_cl] |= BIT_CLOSURE
                            sub[r0 + n_cl : ti] |= BIT_RELEASE
                r0 = ti

    for t in range(1, T):
        if ph[t] != ph[t - 1]:
            pb[t] = max(int(pb[t]), 1)
    sp = (ph != SIL_ID).astype(np.uint8)
    ctc: list[int] = []
    prev = -1
    for p in ph:
        pi = int(p)
        if pi != SIL_ID and pi != prev:
            ctc.append(pi)
        prev = pi
    is_fine = bool(c_rec.get("is_fine_anchor", False))
    # Mark fortis spans as fine_mask_t=True so CCPAL never touches them
    fm = np.full(T, is_fine, dtype=np.bool_)
    if unfreeze_fortis and lid == LANG_KO:
        fm |= np.isin(ph, FORTIS_IDS)
    return {
        "utt_id": str(shard_rec["utt_id"]),
        "source": src,
        "family_id": 0,
        "spk_id": str(shard_rec.get("spk_id", "")),
        "lang_id": lid,
        "n_frames": T,
        "wav_i16": shard_rec["wav_i16"],
        "phone_ids": ph,
        "phone_bnd": pb,
        "syl_bnd": shard_rec["syl_bnd"][:T].astype(np.uint8),
        "speech_mask": sp,
        "ctc_phones": np.asarray(ctc, dtype=np.uint8),
        "f0_q16": shard_rec["f0_q16"][:T],
        "m33_f16": c_rec["m33_f16"][:T],
        "ar6_f16": c_rec["ar6_f16"][:T],
        "gamma_obs_vo": c_rec["gamma_obs_vo"][:T],
        "subphase_mask": sub,
        "phi_shunt": c_rec["phi_shunt"][:T],
        "u_rel": c_rec["u_rel"][:T],
        "wav_low_rel_db": c_rec["wav_low_rel_db"][:T],
        "wav_lh_ratio_db": c_rec["wav_lh_ratio_db"][:T],
        "fine_mask_t": fm,
        "is_fine_anchor": is_fine,
        "is_singing": False,
    }


def _make_breath_or_noise_negative(n_samp: int, rng: np.random.Generator) -> np.ndarray:
    """Synthesize realistic breath puff, colored mic noise, or steep brown/1/f^2 rumble negative for silence FP hardening."""
    u = float(rng.random())
    if u < 0.28:
        # Soft breath-puff envelope (300-2500 Hz gentle shaped noise, low RMS -46..-28 dBFS)
        wn = rng.standard_normal(n_samp).astype(np.float32)
        b_hp = lfilter([0.85, -0.85], [1.0, -0.70], wn).astype(np.float32)
        b_lp = lfilter([0.25], [1.0, -0.75], b_hp).astype(np.float32)
        env = np.hanning(n_samp).astype(np.float32) ** float(rng.uniform(0.7, 2.0))
        sig = b_lp * env
        rms = float(np.sqrt(np.mean(sig * sig) + 1e-12))
        lvl = float(10.0 ** (float(rng.uniform(-46.0, -28.0)) / 20.0))
        return np.clip((sig / max(rms, 1e-6)) * lvl, -0.95, 0.95).astype(np.float32)
    if u < 0.68:
        # Steep brown / 1/f^2 mic rumble (matches real room rumble & cumsum brown-noise gate across -60..-22 dBFS)
        wn = rng.standard_normal(n_samp).astype(np.float32)
        if float(rng.random()) < 0.55:
            sig = np.cumsum(wn) * np.float32(0.03)
            sig = (sig - float(np.mean(sig))).astype(np.float32)
        else:
            alpha = float(rng.uniform(0.92, 0.996))
            sig = lfilter([1.0 - alpha], [1.0, -alpha], wn).astype(np.float32)
            sig = (sig - float(np.mean(sig))).astype(np.float32)
        rms = float(np.sqrt(np.mean(sig * sig) + 1e-12))
        lvl = float(10.0 ** (float(rng.uniform(-60.0, -22.0)) / 20.0))
        return np.clip((sig / max(rms, 1e-6)) * lvl, -0.95, 0.95).astype(np.float32)
    lvl = float(10.0 ** (float(rng.uniform(-58.0, -24.0)) / 20.0))
    return np.clip(_make_colored_room_noise(n_samp, rng) * lvl, -0.95, 0.95).astype(np.float32)


def _apply_d2_anti_shortcut_noise(it: dict[str, Any], rng: np.random.Generator) -> dict[str, Any]:
    if int(it.get("family_id", 0)) <= 0:
        return it
    T = int(it["n_frames"])
    L = T * HOP
    w = it["wav_i16"][:L].astype(np.float32) * np.float32(1.0 / 32767.0)
    target_pk = float(rng.uniform(0.18, 0.90))
    cur_pk = max(1e-6, float(np.max(np.abs(w))))
    w = w * np.float32(target_pk / cur_pk)
    if float(rng.random()) < 0.90:
        sp_m = it["speech_mask"][:T] > 0
        sp_rms = float(np.sqrt(np.mean(w.reshape(T, HOP)[sp_m] ** 2) + 1e-10)) if bool(sp_m.any()) else 0.08
        snr_db = float(rng.uniform(28.0, 50.0))
        n_std = max(1e-5, sp_rms) * float(10.0 ** (-snr_db / 20.0))
        w = np.clip(w + _make_colored_room_noise(L, rng) * np.float32(n_std), -0.96, 0.96)
    out = dict(it)
    out["wav_i16"] = np.clip(np.round(w * 32767.0), -32767, 32767).astype(np.int16)
    return out


def _apply_core23_silence_aug(it: dict[str, Any], rng: np.random.Generator, max_frames: int = 460) -> dict[str, Any]:
    T = int(it["n_frames"])
    # 3.5% pure silence / brown-rumble / room-noise / breath-puff negative clips -> crushes silFP & -36 dB(FS) FP
    if float(rng.random()) < 0.035:
        Tn = int(rng.integers(40, 180))
        Ln = Tn * HOP
        if float(rng.random()) < 0.15:
            w_neg = np.zeros(Ln, dtype=np.float32)
        else:
            w_neg = _make_breath_or_noise_negative(Ln, rng)
        return {
            "source": "silence_breath_neg",
            "family_id": 0,
            "n_frames": Tn,
            "lang_id": LANG_AUTO_IPA,
            "true_lang_seq": np.full(Tn, -100, dtype=np.int64),
            "wav_i16": np.clip(np.round(w_neg * 32767.0), -32767, 32767).astype(np.int16),
            "phone_ids": np.full(Tn, SIL_ID, dtype=np.uint8),
            "phone_bnd": np.zeros(Tn, dtype=np.uint8),
            "syl_bnd": np.zeros(Tn, dtype=np.uint8),
            "speech_mask": np.zeros(Tn, dtype=np.uint8),
            "ctc_phones": np.zeros(0, dtype=np.uint8),
            "f0_q16": np.zeros(Tn, dtype=np.int16),
            "fine_mask_t": np.ones(Tn, dtype=np.bool_),
            "is_fine_anchor": False,
            "is_singing": False,
            **_make_empty_contract_fields(Tn),
        }

    if float(rng.random()) >= 0.48 or T >= max_frames - 4:
        return it

    budget = max_frames - T
    pad_l = int(rng.integers(0, min(budget, 55) + 1)) if float(rng.random()) < 0.80 else 0
    rem = max(0, budget - pad_l)
    pad_r = int(rng.integers(0, min(rem, 55) + 1)) if float(rng.random()) < 0.80 else 0
    if pad_l + pad_r <= 0:
        return it

    T_new = T + pad_l + pad_r
    L_new = T_new * HOP
    w0 = it["wav_i16"][: T * HOP].astype(np.float32) * np.float32(1.0 / 32767.0)
    w_pad = np.zeros(L_new, dtype=np.float32)
    w_pad[pad_l * HOP : (pad_l + T) * HOP] = w0
    if float(rng.random()) < 0.78:
        sp_m = it["speech_mask"][:T] > 0
        sp_rms = float(np.sqrt(np.mean(w0.reshape(T, HOP)[sp_m] ** 2) + 1e-10)) if bool(sp_m.any()) else 0.08
        snr_db = float(rng.uniform(22.0, 56.0))
        n_std = max(0.0005, sp_rms * float(10.0 ** (-snr_db / 20.0)))
        if float(rng.random()) < 0.30:
            wn_m = rng.standard_normal(L_new).astype(np.float32)
            bg_m = np.cumsum(wn_m) * np.float32(0.03)
            bg_m = ((bg_m - float(np.mean(bg_m))) / max(float(np.std(bg_m)), 1e-6)).astype(np.float32)
        else:
            bg_m = _make_colored_room_noise(L_new, rng)
        w_pad = np.clip(w_pad + bg_m * np.float32(n_std), -0.98, 0.98)

    def _pad1(arr: np.ndarray, fill: Any, dtype: Any) -> np.ndarray:
        out = np.full(T_new, fill, dtype=dtype)
        out[pad_l : pad_l + T] = arr[:T]
        return out

    def _pad2(arr: np.ndarray, fill: Any, dtype: Any) -> np.ndarray:
        out = np.full((T_new, arr.shape[1]), fill, dtype=dtype)
        out[pad_l : pad_l + T] = arr[:T]
        return out

    pb_new = _pad1(it["phone_bnd"], 0, np.uint8)
    sb_new = _pad1(it["syl_bnd"], 0, np.uint8)
    sp_new = _pad1(it["speech_mask"], 0, np.uint8)
    if pad_l > 0 and sp_new[pad_l] == 1:
        pb_new[pad_l] = 1
        sb_new[pad_l] = 1
    out_it = {
        "utt_id": str(it.get("utt_id", "")),
        "source": str(it.get("source", "")),
        "family_id": int(it.get("family_id", 0)),
        "n_frames": T_new,
        "lang_id": int(it["lang_id"]),
        "wav_i16": np.clip(np.round(w_pad * 32767.0), -32767, 32767).astype(np.int16),
        "phone_ids": _pad1(it["phone_ids"], SIL_ID, np.uint8),
        "phone_bnd": pb_new,
        "syl_bnd": sb_new,
        "speech_mask": sp_new,
        "ctc_phones": it["ctc_phones"],
        "f0_q16": _pad1(it["f0_q16"], 0, np.int16),
        "m33_f16": _pad2(it["m33_f16"], 0.0, np.float16),
        "ar6_f16": _pad2(it["ar6_f16"], 1.5, np.float16),
        "gamma_obs_vo": _pad1(it["gamma_obs_vo"], 0.0, np.float16),
        "subphase_mask": _pad1(it["subphase_mask"], 0, np.uint8),
        "phi_shunt": _pad1(it["phi_shunt"], 0.0, np.float16),
        "u_rel": _pad1(it["u_rel"], 0.0, np.float16),
        "wav_low_rel_db": _pad1(it["wav_low_rel_db"], -60.0, np.float16),
        "wav_lh_ratio_db": _pad1(it["wav_lh_ratio_db"], 0.0, np.float16),
        "fine_mask_t": _pad1(it["fine_mask_t"], True, np.bool_),
        "is_fine_anchor": bool(it["is_fine_anchor"]),
        "is_singing": bool(it.get("is_singing", False)),
        "has_phone_labels": bool(it.get("has_phone_labels", True)),
    }
    if "true_lang_seq" in it:
        tls = np.full(T_new, -100 if int(it["lang_id"]) == LANG_AUTO_IPA else int(it["lang_id"]), dtype=np.int64)
        tls[pad_l : pad_l + T] = it["true_lang_seq"][:T]
        out_it["true_lang_seq"] = tls
    return out_it


def _apply_mild_singing_pitch_jitter(it: dict[str, Any], rng: np.random.Generator) -> dict[str, Any]:
    """Formant-safe mild pitch jitter (+-1.5 st) on singing clips to cover continuous 300-880 Hz F0."""
    if not bool(it.get("is_singing", False)) or float(rng.random()) >= 0.35:
        return it
    T = int(it["n_frames"])
    if T < 30 or T > 380:
        return it
    # Small resample ratio in [0.91, 1.12] (~ -1.6 to +2.0 st) keeps vowel formants well inside class boundaries
    st = float(rng.uniform(-1.5, 2.0))
    ratio = float(2.0 ** (st / 12.0))
    w0 = it["wav_i16"][: T * HOP].astype(np.float32) * np.float32(1.0 / 32767.0)
    up = int(round(100.0 / ratio))
    dn = 100
    g = math.gcd(up, dn)
    w_new = resample_poly(w0, up // g, dn // g).astype(np.float32)
    T_new = len(w_new) // HOP
    if T_new < 20 or T_new > 440:
        return it
    src_idx = np.clip(np.round(np.linspace(0, T - 1, T_new)).astype(np.int64), 0, T - 1)
    ph_new = it["phone_ids"][src_idx].astype(np.uint8)
    pb_new, sb_new, sp_new, ctc_new = _derive_bnds_and_ctc(ph_new)
    fq_old = it["f0_q16"][src_idx].astype(np.float32)
    fq_new = np.clip(np.round(np.where(fq_old > 304.0, fq_old * ratio, 0.0)), 0, 32000).astype(np.int16)
    out = dict(it)
    out.update({
        "n_frames": T_new,
        "wav_i16": np.clip(np.round(w_new[: T_new * HOP] * 32767.0), -32767, 32767).astype(np.int16),
        "phone_ids": ph_new,
        "phone_bnd": pb_new,
        "syl_bnd": sb_new,
        "speech_mask": sp_new,
        "ctc_phones": ctc_new,
        "f0_q16": fq_new,
        "fine_mask_t": np.ones(T_new, dtype=np.bool_),
        **_make_empty_contract_fields(T_new),
    })
    return out


def _splice_two(a: dict[str, Any], b: dict[str, Any], max_frames: int = 420, gap_frames: int = 8) -> dict[str, Any]:
    na, nb = int(a["n_frames"]), int(b["n_frames"])
    gap = max(4, int(gap_frames))
    if na + gap + nb > max_frames:
        nb = max(25, max_frames - na - gap)
        if na + gap + nb > max_frames:
            return a

    def _tls(it: dict[str, Any], n: int) -> np.ndarray:
        if "true_lang_seq" in it:
            return it["true_lang_seq"][:n]
        return np.full(n, int(it["lang_id"]), dtype=np.int64)

    wa, wb = a["wav_i16"][: na * HOP], b["wav_i16"][: nb * HOP]
    ph_cat = np.concatenate([a["phone_ids"][:na], np.full(gap, SIL_ID, dtype=np.uint8), b["phone_ids"][:nb]])
    pb_cat = np.concatenate([a["phone_bnd"][:na], np.zeros(gap, dtype=np.uint8), b["phone_bnd"][:nb]])
    sb_cat = np.concatenate([a["syl_bnd"][:na], np.zeros(gap, dtype=np.uint8), b["syl_bnd"][:nb]])
    sp_cat = np.concatenate([a["speech_mask"][:na], np.zeros(gap, dtype=np.uint8), b["speech_mask"][:nb]])
    if sp_cat[na + gap] == 1:
        pb_cat[na + gap] = 1
        sb_cat[na + gap] = 1
    ctc_l: list[int] = []
    prev = -1
    for pv in ph_cat:
        pi = int(pv)
        if pi != SIL_ID and pi != prev:
            ctc_l.append(pi)
        prev = pi

    return {
        "source": "spliced",
        "family_id": 0,
        "n_frames": na + gap + nb,
        "lang_id": LANG_AUTO_IPA,
        "true_lang_seq": np.concatenate([_tls(a, na), np.full(gap, -100, dtype=np.int64), _tls(b, nb)]),
        "wav_i16": np.concatenate([wa, np.zeros(gap * HOP, dtype=np.int16), wb]),
        "phone_ids": ph_cat,
        "phone_bnd": pb_cat,
        "syl_bnd": sb_cat,
        "speech_mask": sp_cat,
        "ctc_phones": np.asarray(ctc_l, dtype=np.uint8),
        "f0_q16": np.concatenate([a["f0_q16"][:na], np.zeros(gap, dtype=np.int16), b["f0_q16"][:nb]]),
        "m33_f16": np.concatenate([a["m33_f16"][:na], np.zeros((gap, 33), dtype=np.float16), b["m33_f16"][:nb]]),
        "ar6_f16": np.concatenate([a["ar6_f16"][:na], np.full((gap, 6), 1.5, dtype=np.float16), b["ar6_f16"][:nb]]),
        "gamma_obs_vo": np.concatenate([a["gamma_obs_vo"][:na], np.zeros(gap, dtype=np.float16), b["gamma_obs_vo"][:nb]]),
        "subphase_mask": np.concatenate([a["subphase_mask"][:na], np.zeros(gap, dtype=np.uint8), b["subphase_mask"][:nb]]),
        "phi_shunt": np.concatenate([a["phi_shunt"][:na], np.zeros(gap, dtype=np.float16), b["phi_shunt"][:nb]]),
        "u_rel": np.concatenate([a["u_rel"][:na], np.zeros(gap, dtype=np.float16), b["u_rel"][:nb]]),
        "wav_low_rel_db": np.concatenate([a["wav_low_rel_db"][:na], np.full(gap, -60.0, dtype=np.float16), b["wav_low_rel_db"][:nb]]),
        "wav_lh_ratio_db": np.concatenate([a["wav_lh_ratio_db"][:na], np.zeros(gap, dtype=np.float16), b["wav_lh_ratio_db"][:nb]]),
        "fine_mask_t": np.concatenate([a["fine_mask_t"][:na], np.ones(gap, dtype=np.bool_), b["fine_mask_t"][:nb]]),
        "is_fine_anchor": bool(a["is_fine_anchor"] and b["is_fine_anchor"]),
        "is_singing": bool(a.get("is_singing", False) or b.get("is_singing", False)),
    }


def _collate_core23_bucket(
    items: list[dict[str, Any]],
    lang_drop_prob: float,
    rng: np.random.Generator,
    router: CCPALRouterV23,
    left_cls_lut: np.ndarray,
    *,
    fine_lang_drop_prob: float = 0.50,
    sing_lang_drop_prob: float = 0.35,
) -> dict[str, Any]:
    B = len(items)
    T_max = max(int(x["n_frames"]) for x in items)
    T_max = ((T_max + 15) // 16) * 16
    L_max = T_max * HOP
    wavs = np.zeros((B, L_max), dtype=np.float32)
    f0 = np.zeros((B, T_max), dtype=np.float32)
    vf0 = np.zeros((B, T_max), dtype=np.bool_)
    valid_t = np.zeros((B, T_max), dtype=np.bool_)
    phone_ids = np.full((B, T_max), -100, dtype=np.int64)
    phone_ids_clean = np.full((B, T_max), SIL_ID, dtype=np.int64)
    bnd = np.zeros((B, T_max, 2), dtype=np.float32)
    speech = np.zeros((B, T_max), dtype=np.float32)
    lang_in = np.zeros(B, dtype=np.int64)
    lang_tgt = np.full((B, T_max), -100, dtype=np.int64)
    fine_t = np.zeros((B, T_max), dtype=np.bool_)
    has_phone_lbl = np.ones((B, T_max), dtype=np.bool_)
    d2_mask = np.zeros(B, dtype=np.bool_)
    sing_mask = np.zeros(B, dtype=np.bool_)
    is_bos_t = np.zeros((B, T_max), dtype=np.bool_)
    auto_ambig_mask = np.zeros((B, T_max), dtype=np.bool_)
    auto_has_ambig = np.zeros(B, dtype=np.bool_)
    frame_span_idx = np.full((B, T_max), -1, dtype=np.int64)
    in_lens = np.zeros(B, dtype=np.int64)
    ctc_list: list[np.ndarray] = []
    ctc_lens = np.zeros(B, dtype=np.int64)

    sp_b: list[int] = []
    sp_s0: list[int] = []
    sp_s1: list[int] = []
    sp_pid: list[int] = []
    sp_lid: list[int] = []
    sp_lctx: list[int] = []
    sp_e1: list[np.ndarray] = []
    utts_spans: list[list[tuple[int, int, int, int]]] = []

    inv_s = np.float32(1.0 / 32767.0)
    inv_f0 = np.float32(1.0 / 16.0)
    ra_idx, vo_idx = IDX["RA"], IDX["VO"]

    for i, it in enumerate(items):
        T = int(it["n_frames"])
        L = T * HOP
        w = it["wav_i16"][:L].astype(np.float32) * inv_s
        wavs[i, : len(w)] = w
        fq = it["f0_q16"][:T].astype(np.float32) * inv_f0
        v = fq > 19.0
        f0[i, :T] = np.where(v, fq, 125.0)
        vf0[i, :T] = v
        valid_t[i, :T] = True
        has_ph = bool(it.get("has_phone_labels", True))
        has_phone_lbl[i, :T] = has_ph
        ph = it["phone_ids"][:T].astype(np.int64)
        phone_ids[i, :T] = ph if has_ph else -100
        phone_ids_clean[i, :T] = ph if has_ph else SIL_ID
        bnd[i, :T, 0] = _soften_bnd(it["phone_bnd"][:T]) if has_ph else 0.0
        bnd[i, :T, 1] = _soften_bnd(it["syl_bnd"][:T]) if has_ph else 0.0
        speech[i, :T] = it["speech_mask"][:T].astype(np.float32)
        fm = it["fine_mask_t"][:T].astype(bool)
        fine_t[i, :T] = fm
        if not has_ph:
            auto_ambig_mask[i, :T] = True
            auto_has_ambig[i] = True
        d2_mask[i] = int(it.get("family_id", 0)) > 0
        is_sng = bool(it.get("is_singing", False))
        sing_mask[i] = is_sng

        lid = int(it["lang_id"])
        if lid == LANG_AUTO_IPA:
            lang_in[i] = LANG_AUTO_IPA
        else:
            if is_sng:
                p_drop = sing_lang_drop_prob
            elif bool(it.get("is_fine_anchor", False)):
                p_drop = fine_lang_drop_prob
            else:
                p_drop = lang_drop_prob
            lang_in[i] = LANG_AUTO_IPA if (p_drop > 0.0 and float(rng.random()) < p_drop) else lid

        lt_seq = it["true_lang_seq"][:T].astype(np.int64) if "true_lang_seq" in it else np.full(T, lid, dtype=np.int64)
        lang_tgt[i, :T] = lt_seq
        in_lens[i] = T

        c = it["ctc_phones"].astype(np.int64)
        if len(c) > max(1, T // 2):
            c = c[: max(1, T // 2)]
        if len(c) > 0:
            ctc_list.append(c)
        ctc_lens[i] = len(c)

        phi_arr = it["phi_shunt"][:T].astype(np.float32)
        gam_arr = it["gamma_obs_vo"][:T].astype(np.float32)
        ur_arr = it["u_rel"][:T].astype(np.float32)
        sub_arr = it["subphase_mask"][:T]
        m33_arr = it["m33_f16"][:T].astype(np.float32)
        ar6_arr = it["ar6_f16"][:T].astype(np.float32)
        wl_arr = it["wav_low_rel_db"][:T].astype(np.float32)
        lh_arr = it["wav_lh_ratio_db"][:T].astype(np.float32)

        s0 = 0
        prev_pid = SIL_ID
        u_spans: list[tuple[int, int, int, int]] = []
        is_auto_in = int(lang_in[i]) == LANG_AUTO_IPA
        for ti in range(1, T + 1):
            if ti == T or int(ph[ti]) != int(ph[s0]):
                pid = int(ph[s0])
                tlid = int(lt_seq[s0])
                at_bos = (s0 == 0) or (prev_pid <= SIL_ID)
                if at_bos and pid > SIL_ID:
                    is_bos_t[i, s0:ti] = True
                lctx = CTX_SIL_BOS if at_bos else int(left_cls_lut[min(VOCAB_SIZE - 1, max(0, prev_pid))])
                span_idx = -1
                has_cc_cand = (
                    (not is_sng)
                    and 0 <= tlid < NUM_LANGS
                    and 1 < pid < VOCAB_SIZE
                    and (not bool(np.any(fm[s0:ti])))
                    and bool(router.cand_mask_np[pid, tlid, lctx, 1])
                )
                if has_cc_cand:
                    if is_auto_in:
                        auto_ambig_mask[i, s0:ti] = True
                        auto_has_ambig[i] = True
                    else:
                        span_idx = len(sp_b)
                        e1 = router.span_energy_np_v23(
                            pid, tlid, lctx, prev_pid,
                            phi_arr[s0:ti], gam_arr[s0:ti], ur_arr[s0:ti], sub_arr[s0:ti],
                            m33_arr[s0:ti, ra_idx], m33_arr[s0:ti, vo_idx],
                            ar6_arr[s0:ti], wl_arr[s0:ti], lh_arr[s0:ti],
                        )
                        sp_b.append(i); sp_s0.append(s0); sp_s1.append(ti)
                        sp_pid.append(pid); sp_lid.append(tlid); sp_lctx.append(lctx)
                        sp_e1.append(e1)
                        frame_span_idx[i, s0:ti] = span_idx
                if pid != SIL_ID:
                    u_spans.append((s0, ti, pid, span_idx))
                prev_pid = pid
                s0 = ti
        utts_spans.append(u_spans)

    ctc_cat = np.concatenate(ctc_list, axis=0) if ctc_list else np.zeros(1, dtype=np.int64)
    n_sp = len(sp_b)
    return {
        "waves": torch.from_numpy(wavs),
        "f0": torch.from_numpy(f0),
        "vf0": torch.from_numpy(vf0),
        "valid_t": torch.from_numpy(valid_t),
        "phone_ids": torch.from_numpy(phone_ids),
        "phone_ids_clean": torch.from_numpy(phone_ids_clean),
        "bnd": torch.from_numpy(bnd),
        "speech": torch.from_numpy(speech),
        "fine_t": torch.from_numpy(fine_t),
        "has_phone_lbl": torch.from_numpy(has_phone_lbl),
        "d2_mask": torch.from_numpy(d2_mask),
        "sing_mask": torch.from_numpy(sing_mask),
        "is_bos_t": torch.from_numpy(is_bos_t),
        "auto_ambig_mask": torch.from_numpy(auto_ambig_mask),
        "auto_has_ambig": torch.from_numpy(auto_has_ambig),
        "frame_span_idx": torch.from_numpy(frame_span_idx),
        "lang_in": torch.from_numpy(lang_in),
        "lang_tgt": torch.from_numpy(lang_tgt),
        "in_lens": torch.from_numpy(in_lens),
        "ctc_targets": torch.from_numpy(ctc_cat),
        "ctc_lens": torch.from_numpy(ctc_lens),
        "sp_b": torch.tensor(sp_b, dtype=torch.long) if n_sp else torch.zeros(0, dtype=torch.long),
        "sp_s0": torch.tensor(sp_s0, dtype=torch.long) if n_sp else torch.zeros(0, dtype=torch.long),
        "sp_s1": torch.tensor(sp_s1, dtype=torch.long) if n_sp else torch.zeros(0, dtype=torch.long),
        "sp_pid": torch.tensor(sp_pid, dtype=torch.long) if n_sp else torch.zeros(0, dtype=torch.long),
        "sp_lid": torch.tensor(sp_lid, dtype=torch.long) if n_sp else torch.zeros(0, dtype=torch.long),
        "sp_lctx": torch.tensor(sp_lctx, dtype=torch.long) if n_sp else torch.zeros(0, dtype=torch.long),
        "sp_e1": torch.from_numpy(np.stack(sp_e1, axis=0)) if n_sp else torch.zeros((0, 4), dtype=torch.float32),
        "utts_spans": utts_spans,
    }


def _select_shards_for_uids(shard_metas: list[dict[str, Any]], c_records: list[dict[str, Any]]) -> list[str]:
    want_sources = {str(r.get("source", "")) for r in c_records if r.get("source")}
    picked_paths: list[str] = []
    picked_set: set[str] = set()
    for sh in shard_metas:
        sh_srcs = set(sh.get("sources", []))
        if sh_srcs & want_sources:
            picked_paths.append(str(sh["path"]))
            picked_set.add(str(sh["path"]))
            want_sources -= sh_srcs
    return picked_paths + [str(sh["path"]) for sh in shard_metas if str(sh["path"]) not in picked_set]


class Core23AlignPrefetcher:
    """Async prefetcher mixing multilingual real speech + F2b anchors + GTSinger/VocalSet high-F0 singing."""

    def __init__(
        self,
        shard_paths: list[str],
        real_contract_by_uid: dict[str, dict[str, Any]],
        d2_wave_items: list[dict[str, Any]],
        gtsinger_items: list[dict[str, Any]],
        vocalset_items: list[dict[str, Any]],
        router: CCPALRouterV23,
        left_cls_lut: np.ndarray,
        stop_meta: dict[int, dict[str, Any]],
        *,
        batch_size: int = 64,
        fine_min_frac: float = 0.22,
        sing_frac: float = 0.14,
        lang_drop_prob: float = 0.22,
        splice_prob: float = 0.12,
        unfreeze_fortis: bool = True,
        workers: int = 3,
        pin_memory: bool = True,
        seed: int = 20261225,
        preloaded_real: list[dict[str, Any]] | None = None,
    ) -> None:
        self.shard_paths = list(shard_paths)
        self.real_by_uid = real_contract_by_uid
        self.d2_items = list(d2_wave_items)
        self.f2b_indices = [i for i, x in enumerate(self.d2_items) if int(x.get("family_id", 0)) == 7]
        self.other_d2_indices = [i for i, x in enumerate(self.d2_items) if int(x.get("family_id", 0)) != 7]
        self.gtsinger_items = list(gtsinger_items)
        self.gtsinger_hi_idx = [i for i, x in enumerate(self.gtsinger_items) if float(x.get("p90_f0_hz", 0.0)) >= 340.0]
        self.vocalset_items = list(vocalset_items)
        self.vocalset_hi_idx = [i for i, x in enumerate(self.vocalset_items) if float(x.get("med_f0_hz", 0.0)) >= 380.0]
        self.router = router
        self.left_cls_lut = left_cls_lut
        self.stop_meta = stop_meta
        self.batch_size = int(batch_size)
        self.fine_min_frac = float(fine_min_frac)
        self.sing_frac = float(sing_frac)
        self.lang_drop_prob = float(lang_drop_prob)
        self.splice_prob = float(splice_prob)
        self.unfreeze_fortis = bool(unfreeze_fortis)
        self.pin_memory = pin_memory
        self.preloaded_real = preloaded_real
        self.preloaded_broad = [r for r in preloaded_real if not r["is_fine_anchor"]] if preloaded_real is not None else None
        self.preloaded_fine = [r for r in preloaded_real if r["is_fine_anchor"]] if preloaded_real is not None else None
        self.q: queue.Queue = queue.Queue(maxsize=16)
        self.stop_ev = threading.Event()
        self.threads = [
            threading.Thread(target=self._run, args=(seed + wid * 7919,), daemon=True)
            for wid in range(workers)
        ]
        for th in self.threads:
            th.start()

    def _sample_d2_items(self, count: int, rng: np.random.Generator) -> list[dict[str, Any]]:
        if not self.d2_items or count <= 0:
            return []
        n_f2b, n_oth = len(self.f2b_indices), len(self.other_d2_indices)
        p_f2b = (2.4 * n_f2b) / max(1e-6, 2.4 * n_f2b + 1.0 * n_oth) if n_f2b > 0 else 0.0
        out: list[dict[str, Any]] = []
        for _ in range(count):
            if self.f2b_indices and (not self.other_d2_indices or float(rng.random()) < p_f2b):
                out.append(self.d2_items[int(self.f2b_indices[int(rng.integers(n_f2b))])])
            else:
                out.append(self.d2_items[int(self.other_d2_indices[int(rng.integers(n_oth))])])
        return out

    def _crop_long_singing_item(self, it: dict[str, Any], rng: np.random.Generator, max_frames: int = 304) -> dict[str, Any]:
        T = int(it["n_frames"])
        if T <= max_frames:
            return it
        crop_len = int(rng.integers(max(200, max_frames - 48), max_frames + 1))
        s0 = int(rng.integers(0, T - crop_len + 1))
        s1 = s0 + crop_len
        ph = it["phone_ids"][s0:s1].astype(np.uint8)
        has_ph = bool(it.get("has_phone_labels", True))
        if has_ph:
            pb, sb, sp_m, ctc = _derive_bnds_and_ctc(ph)
        else:
            pb = np.zeros(crop_len, dtype=np.uint8)
            sb = np.zeros(crop_len, dtype=np.uint8)
            sp_m = it["speech_mask"][s0:s1].astype(np.uint8)
            ctc = np.zeros(0, dtype=np.uint8)
        out = dict(it)
        out.update({
            "n_frames": crop_len,
            "wav_i16": it["wav_i16"][s0 * HOP : s1 * HOP],
            "phone_ids": ph,
            "phone_bnd": pb,
            "syl_bnd": sb,
            "speech_mask": sp_m,
            "ctc_phones": ctc,
            "f0_q16": it["f0_q16"][s0:s1],
            "fine_mask_t": np.ones(crop_len, dtype=np.bool_),
            **_make_empty_contract_fields(crop_len),
        })
        return out

    def _sample_singing_item(self, rng: np.random.Generator) -> dict[str, Any] | None:
        has_gt = bool(self.gtsinger_items)
        has_vs = bool(self.vocalset_items)
        if not has_gt and not has_vs:
            return None
        # 55% GTSinger (full lyrical phones) / 45% VocalSet + M4Singer soprano (high-F0 up to 880+ Hz)
        pick_vs = has_vs and ((not has_gt) or float(rng.random()) < 0.45)
        if pick_vs:
            if self.vocalset_hi_idx and float(rng.random()) < 0.55:
                it = self.vocalset_items[int(self.vocalset_hi_idx[int(rng.integers(len(self.vocalset_hi_idx)))])]
            else:
                it = self.vocalset_items[int(rng.integers(len(self.vocalset_items)))]
        else:
            if self.gtsinger_hi_idx and float(rng.random()) < 0.45:
                it = self.gtsinger_items[int(self.gtsinger_hi_idx[int(rng.integers(len(self.gtsinger_hi_idx)))])]
            else:
                it = self.gtsinger_items[int(rng.integers(len(self.gtsinger_items)))]
        it = self._crop_long_singing_item(it, rng, max_frames=304)
        if bool(it.get("has_phone_labels", True)):
            it = _apply_mild_singing_pitch_jitter(it, rng)
        return _apply_core23_silence_aug(it, rng, max_frames=336)

    def _emit_batches(self, pool_broad: list[dict[str, Any]], pool_fine: list[dict[str, Any]], rng: np.random.Generator) -> None:
        if not pool_broad and not pool_fine:
            return
        by_src: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for it in pool_broad:
            by_src[str(it.get("source", "other"))].append(it)
        balanced: list[dict[str, Any]] = []
        if by_src:
            s_keys = list(by_src.keys())
            weights = np.array(
                [math.sqrt(len(by_src[k])) * float(SOURCE_SAMPLE_BOOST.get(k, 1.0)) for k in s_keys],
                dtype=np.float64,
            )
            probs = weights / weights.sum()
            picks = rng.choice(len(s_keys), size=len(pool_broad), p=probs)
            for pi in picks:
                lst = by_src[s_keys[int(pi)]]
                it = lst[int(rng.integers(len(lst)))]
                if len(s_keys) >= 2 and float(rng.random()) < self.splice_prob and int(it["n_frames"]) <= 165:
                    ok_k = s_keys[int(rng.integers(len(s_keys)))]
                    it2 = by_src[ok_k][int(rng.integers(len(by_src[ok_k])))]
                    if int(it2["lang_id"]) != int(it["lang_id"]) and int(it2["n_frames"]) <= 165:
                        it = _splice_two(it, it2, max_frames=336, gap_frames=int(rng.integers(6, 36)))
                it = _apply_core23_silence_aug(it, rng, max_frames=336)
                balanced.append(it)

        fine_src = pool_fine if pool_fine else self.d2_items
        has_sing = bool(self.gtsinger_items or self.vocalset_items)
        n_sing_per_b = max(1, int(round(self.batch_size * self.sing_frac))) if has_sing else 0
        n_fine_per_b = max(1, int(math.ceil(self.batch_size * self.fine_min_frac)))
        n_broad_per_b = max(1, self.batch_size - n_fine_per_b - n_sing_per_b)
        n_batches = max(1, len(balanced) // n_broad_per_b) if balanced else 1

        # Build unified mixed pool preserving exact broad/sing/fine proportions, THEN length-sort together
        # so every batch has tight T_max (eliminating O(T^2) padding waste & WDDM VRAM spill!).
        unified: list[dict[str, Any]] = list(balanced[: n_batches * n_broad_per_b])
        for _ in range(n_batches * n_sing_per_b):
            s_it = self._sample_singing_item(rng)
            if s_it is not None:
                unified.append(s_it)
        if fine_src:
            for _ in range(n_batches * n_fine_per_b):
                fit = fine_src[int(rng.integers(len(fine_src)))]
                fit = _apply_d2_anti_shortcut_noise(fit, rng)
                fit = _apply_core23_silence_aug(fit, rng, max_frames=336)
                unified.append(fit)

        unified.sort(key=lambda x: int(x["n_frames"]) + int(rng.integers(-6, 7)))
        batches_idx = list(range(0, max(1, len(unified) - self.batch_size + 1), self.batch_size))
        rng.shuffle(batches_idx)

        for b0 in batches_idx:
            if self.stop_ev.is_set():
                return
            b_items = unified[b0 : b0 + self.batch_size]
            if len(b_items) < max(8, self.batch_size // 2):
                continue
            pack = _collate_core23_bucket(b_items, self.lang_drop_prob, rng, self.router, self.left_cls_lut)
            if self.pin_memory:
                pack = {k: (v.pin_memory() if isinstance(v, torch.Tensor) else v) for k, v in pack.items()}
            while not self.stop_ev.is_set():
                try:
                    self.q.put(pack, timeout=0.5)
                    break
                except queue.Full:
                    continue

    def _run(self, seed: int) -> None:
        rng = np.random.default_rng(seed)
        while not self.stop_ev.is_set():
            if self.preloaded_broad is not None:
                n_b = len(self.preloaded_broad)
                if n_b > 4096:
                    idx_b = rng.integers(0, n_b, size=4096)
                    pool_broad = [self.preloaded_broad[int(i)] for i in idx_b]
                else:
                    pool_broad = list(self.preloaded_broad)
                real_fine = self.preloaded_fine or []
                if len(real_fine) > 768:
                    idx_f = rng.integers(0, len(real_fine), size=768)
                    rf_sub = [real_fine[int(i)] for i in idx_f]
                else:
                    rf_sub = list(real_fine)
                d2_pick = self._sample_d2_items(max(len(rf_sub) * 2, 768), rng)
                self._emit_batches(pool_broad, rf_sub + d2_pick, rng)
                continue

            order = list(self.shard_paths)
            rng.shuffle(order)
            for s0 in range(0, len(order), 8):
                if self.stop_ev.is_set():
                    break
                pool_broad, pool_fine = [], []
                for sp in order[s0 : s0 + 8]:
                    try:
                        raw_recs = torch.load(sp, map_location="cpu", weights_only=False)
                    except Exception:
                        continue
                    for r in raw_recs:
                        c_rec = self.real_by_uid.get(str(r.get("utt_id", "")))
                        if c_rec is None:
                            continue
                        joined = _attach_contract_v23(r, c_rec, self.stop_meta, unfreeze_fortis=self.unfreeze_fortis)
                        if joined["is_fine_anchor"]:
                            pool_fine.append(joined)
                        else:
                            pool_broad.append(joined)
                if self.d2_items:
                    pool_fine.extend(self._sample_d2_items(max(len(pool_fine) * 2, 320, len(pool_broad) // 3), rng))
                self._emit_batches(pool_broad, pool_fine, rng)

    def next_batch(self) -> dict[str, Any]:
        return self.q.get()

    def close(self) -> None:
        self.stop_ev.set()


# ---------------------------------------------------------------------------
# Evaluation, Soft-Relabel Export, ONNX Export, & Integrated Core 2.3 Exit Gate
# ---------------------------------------------------------------------------
def _load_val_joined_items(
    va_shards: list[str],
    real_val_by_uid: dict[str, dict[str, Any]],
    d2_val_items: list[dict[str, Any]],
    stop_meta: dict[int, dict[str, Any]],
    *,
    unfreeze_fortis: bool = True,
) -> list[dict[str, Any]]:
    by_src: dict[str, list[dict[str, Any]]] = defaultdict(list)
    remaining = len(real_val_by_uid)
    for sp in va_shards:
        if remaining <= 0:
            break
        for r in torch.load(sp, map_location="cpu", weights_only=False):
            c_rec = real_val_by_uid.get(str(r.get("utt_id", "")))
            if c_rec is None:
                continue
            by_src[str(c_rec.get("source") or r.get("source", ""))].append(
                _attach_contract_v23(r, c_rec, stop_meta, unfreeze_fortis=unfreeze_fortis)
            )
            remaining -= 1
    out: list[dict[str, Any]] = []
    for src, lst in sorted(by_src.items()):
        cap = 400 if src == "timit" else 220
        step_k = max(1, len(lst) // cap)
        out.extend(lst[::step_k][:cap])
    by_fam: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for it in d2_val_items:
        by_fam[int(it.get("family_id", 0))].append(it)
    for fid in sorted(by_fam.keys()):
        flst = by_fam[fid]
        out.extend(flst if fid == 7 else flst[:: max(1, len(flst) // 40)][:40])
    return out


@torch.inference_mode()
def evaluate_core23_aligner(
    model: Vox2AlignCore23,
    ac_fe: TorchAcoustic165Core2Frontend,
    val_items: list[dict[str, Any]],
    sing_val_items: list[dict[str, Any]],
    feat35_table: torch.Tensor,
    stop_meta: dict[int, dict[str, Any]],
    left_cls_lut: np.ndarray,
    device: torch.device,
    *,
    unfreeze_fortis: bool = True,
) -> dict[str, Any]:
    model.eval()
    rng = np.random.default_rng(12345)
    items = sorted(val_items, key=lambda x: int(x["n_frames"]))
    tot_f = tot_lang_f = hit_guided = hit_auto = hit_lang = 0
    fine_tot = fine_hit_g = 0
    ko_fortis_tp = ko_fortis_fp = ko_fortis_fn = 0
    non_ko_fortis_fp = 0
    coda_ng_open_tot = coda_ng_open_shift = coda_ng_cl_tot = coda_ng_cl_stay = 0
    jvs_g_tot = jvs_g_shifted = 0
    jvs_g_shift_counts: dict[str, int] = defaultdict(int)
    shift_targets = {SYM2ID[s] for s in ("\u014b", "\u0263", "\u0270") if s in SYM2ID}

    bnd_tp = bnd_fp = bnd_fn = 0.0
    timit_errs_ms: list[float] = []
    zh_errs_ms: list[float] = []
    multi_errs_ms: list[float] = []
    timit_m_sp = timit_m_rej = timit_f_sp = timit_f_rej = 0
    vn_tot = vn_rej = 0
    f2b_vl6_probs: list[float] = []
    f2b_vd3_probs: list[float] = []
    aishell_vl3_confuse = aishell_vl3_tot = 0
    fortis_id_t = torch.tensor(FORTIS_IDS, device=device, dtype=torch.long)

    bs = 48
    for s0 in range(0, len(items), bs):
        sub = items[s0 : s0 + bs]
        pack = _collate_core23_bucket(sub, 0.0, rng, model.ccpal, left_cls_lut, fine_lang_drop_prob=0.0, sing_lang_drop_prob=0.0)
        w = pack["waves"].to(device, non_blocking=True)
        f0 = pack["f0"].to(device, non_blocking=True)
        vf0 = pack["vf0"].to(device, non_blocking=True)
        vt = pack["valid_t"].to(device, non_blocking=True)
        ph = pack["phone_ids"].to(device, non_blocking=True)
        lid = pack["lang_in"].to(device, non_blocking=True)
        ltgt = pack["lang_tgt"].to(device, non_blocking=True)
        fine_m = pack["fine_t"].to(device, non_blocking=True)

        ac, _ = ac_fe(w, vt)
        p4 = compute_pitch_cues_torch(w, f0, vf0)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            out_g = model(ac, p4, lid, vt)
            out_a = model(ac, p4, torch.zeros_like(lid), vt)

        valid_mask = ph >= 0
        tot_f += int(valid_mask.sum())
        pred_g = out_g["phone_frame"].argmax(dim=-1)
        pred_a = out_a["phone_frame"].argmax(dim=-1)
        hit_guided += int((pred_g[valid_mask] == ph[valid_mask]).sum())
        hit_auto += int((pred_a[valid_mask] == ph[valid_mask]).sum())
        fm_eval = valid_mask & fine_m
        if bool(fm_eval.any()):
            fine_tot += int(fm_eval.sum())
            fine_hit_g += int((pred_g[fm_eval] == ph[fm_eval]).sum())

        # Korean fortis F1 & non-Korean fortis FP audit
        is_ko_f = valid_mask & (lid.unsqueeze(1) == LANG_KO)
        is_non_ko_f = valid_mask & (lid.unsqueeze(1) != LANG_KO)
        gt_fortis = torch.isin(ph, fortis_id_t)
        pr_fortis_g = torch.isin(pred_g, fortis_id_t)
        pr_fortis_a = torch.isin(pred_a, fortis_id_t)
        ko_fortis_tp += int((is_ko_f & gt_fortis & (pred_g == ph)).sum())
        ko_fortis_fp += int((is_ko_f & pr_fortis_g & (~gt_fortis)).sum())
        ko_fortis_fn += int((is_ko_f & gt_fortis & (pred_g != ph)).sum())
        non_ko_fortis_fp += int((is_non_ko_f & (pr_fortis_g | pr_fortis_a)).sum())

        lt_eval = valid_mask & (ltgt >= 0) & (ph != SIL_ID)
        if bool(lt_eval.any()):
            tot_lang_f += int(lt_eval.sum())
            hit_lang += int((out_a["lang"].argmax(dim=-1)[lt_eval] == ltgt[lt_eval]).sum())

        sp_prob = torch.sigmoid(out_g["speech"].float()).cpu().numpy()
        pred_g_np = pred_g.cpu().numpy()
        logp_g_np = F.log_softmax(out_g["phone_frame"].float(), dim=-1).cpu().numpy()
        lg_auto_np = out_a["phone_frame"].float().cpu().numpy()
        pb_prob = torch.sigmoid(out_g["bnd"][..., 0].float()).cpu().numpy()

        for bi, it in enumerate(sub):
            T = int(it["n_frames"])
            src = str(it.get("source", ""))
            uid = str(it.get("utt_id", ""))
            fam_id = int(it.get("family_id", 0))
            ph_gt = it["phone_ids"][:T]
            sp_gt = it["speech_mask"][:T] > 0

            if src == "timit":
                m_gen = _TIMIT_GENDER_RE.search(uid)
                if m_gen:
                    sp_cnt = int(sp_gt.sum())
                    rej_cnt = int((sp_prob[bi, :T][sp_gt] < 0.5).sum()) if sp_cnt else 0
                    if m_gen.group(1).lower() == "m":
                        timit_m_sp += sp_cnt; timit_m_rej += rej_cnt
                    else:
                        timit_f_sp += sp_cnt; timit_f_rej += rej_cnt

            runs_p, runs_s, runs_e = [], [], []
            r0 = 0
            for ti in range(1, T + 1):
                if ti == T or int(ph_gt[ti]) != int(ph_gt[r0]):
                    runs_p.append(int(ph_gt[r0])); runs_s.append(r0); runs_e.append(ti); r0 = ti

            ar6_u = it["ar6_f16"][:T].astype(np.float32)
            vo_u = it["m33_f16"][:T, IDX["VO"]].astype(np.float32)
            for ri, (pid, rs, re_i) in enumerate(zip(runs_p, runs_s, runs_e)):
                l_pid = runs_p[ri - 1] if ri > 0 else SIL_ID
                r_pid = runs_p[ri + 1] if ri + 1 < len(runs_p) else SIL_ID
                if pid < VOCAB_SIZE and stop_meta[pid]["is_vowel"]:
                    if (l_pid < VOCAB_SIZE and stop_meta[l_pid]["is_nasal"]) or (r_pid < VOCAB_SIZE and stop_meta[r_pid]["is_nasal"]):
                        vn_tot += (re_i - rs)
                        vn_rej += int((sp_prob[bi, rs:re_i] < 0.5).sum())
                if fam_id == 7 and (pid in UNV6_IDS or pid in VD3_IDS):
                    sl_lg = lg_auto_np[bi, max(0, rs - 1) : min(T, re_i + 1)].copy()
                    sl_lg[:, :2] = -1e9
                    if not unfreeze_fortis:
                        sl_lg[:, FORTIS_IDS] = -1e9
                    sl_lg -= np.max(sl_lg, axis=1, keepdims=True)
                    pr_a = np.exp(sl_lg) / np.sum(np.exp(sl_lg), axis=1, keepdims=True)
                    p_tgt = float(np.max(pr_a[:, pid]))
                    if pid in UNV6_IDS:
                        f2b_vl6_probs.append(p_tgt)
                    else:
                        f2b_vd3_probs.append(p_tgt)
                if src == "aishell3_mfa_narrow" and pid in KO_VL_STOP_SET:
                    aishell_vl3_tot += (re_i - rs)
                    aishell_vl3_confuse += int(np.isin(pred_g_np[bi, rs:re_i], list(VD3_IDS)).sum())
                if pid == NG_ID and ri > 0 and l_pid > SIL_ID and stop_meta[l_pid]["is_vowel"] and (re_i - rs) >= 2:
                    a_vel = float(np.min(ar6_u[rs:re_i, 3]))
                    vo_ph = (float(np.mean(vo_u[rs:re_i])) + 1.0) * 0.8 - 0.1
                    vo_op = 1.0 / (1.0 + math.exp(-max(-20.0, min(20.0, (vo_ph - 0.10) / 0.06))))
                    th_op = 0.33 if l_pid in HI_BACK_VOWEL_IDS else 0.30
                    mid_p = int(pred_g_np[bi, (rs + re_i) // 2])
                    if a_vel <= 0.18:
                        coda_ng_cl_tot += 1; coda_ng_cl_stay += int(mid_p == NG_ID)
                    elif a_vel > th_op and vo_op >= 0.40:
                        coda_ng_open_tot += 1; coda_ng_open_shift += int(mid_p == WTILDE_ID)
                if src == "jvs_ja" and pid == SYM2ID["\u0261"] and ri > 0 and l_pid > SIL_ID and left_cls_lut[l_pid] in (CTX_VOWEL, CTX_NASAL, CTX_SONORANT):
                    jvs_g_tot += 1
                    mid_p = int(pred_g_np[bi, (rs + re_i) // 2])
                    if mid_p in shift_targets:
                        jvs_g_shifted += 1
                        jvs_g_shift_counts[ALIGN_M33_VOCAB[mid_p]] += 1

            gt_b = np.flatnonzero(it["phone_bnd"][:T] > 0)
            pr_b = np.flatnonzero(pb_prob[bi, :T] > 0.45)
            pr_peaks: list[int] = []
            for p_idx in pr_b:
                if not pr_peaks or p_idx - pr_peaks[-1] > 1:
                    pr_peaks.append(int(p_idx))
                elif pb_prob[bi, p_idx] > pb_prob[bi, pr_peaks[-1]]:
                    pr_peaks[-1] = int(p_idx)
            used: set[int] = set()
            for g in gt_b:
                matched = False
                for pi, pr in enumerate(pr_peaks):
                    if pi not in used and abs(pr - int(g)) <= 1:
                        used.add(pi); matched = True; break
                if matched:
                    bnd_tp += 1.0
                else:
                    bnd_fn += 1.0
            bnd_fp += max(0.0, float(len(pr_peaks) - len(used)))

            if len(runs_p) >= 3 and fam_id == 0 and (src.startswith("timit") or src.startswith("aishell3") or (bi % 3 == 0)):
                st_pred = _viterbi_forced_align(logp_g_np[bi, :T], np.asarray(runs_p, dtype=np.int64))
                errs = np.abs(st_pred[1:] - np.asarray(runs_s[1:], dtype=np.int32)) * 20.0
                if src.startswith("timit"):
                    timit_errs_ms.extend(errs.tolist())
                elif src.startswith("aishell3"):
                    zh_errs_ms.extend(errs.tolist())
                else:
                    multi_errs_ms.extend(errs.tolist())

    # Singing validation (GTSinger val + VocalSet high-F0 440/645/880 Hz buckets + M4Singer soprano speech/LID)
    sing_tot = sing_hit_g = sing_hit_a = 0
    gt_sing_tot = gt_sing_hit_g = gt_sing_hit_a = 0
    m4_sp_tot = m4_sp_hit = m4_lang_tot = m4_lang_hit = 0
    sing_errs_ms: list[float] = []
    vs_buckets = {"f0_440": [0, 0], "f0_645": [0, 0], "f0_880": [0, 0]}  # [hit, tot]
    if sing_val_items:
        s_sorted = sorted(sing_val_items, key=lambda x: int(x["n_frames"]))
        for s0 in range(0, len(s_sorted), 32):
            sub = s_sorted[s0 : s0 + 32]
            pack = _collate_core23_bucket(sub, 0.0, rng, model.ccpal, left_cls_lut, fine_lang_drop_prob=0.0, sing_lang_drop_prob=0.0)
            w = pack["waves"].to(device, non_blocking=True)
            f0 = pack["f0"].to(device, non_blocking=True)
            vf0 = pack["vf0"].to(device, non_blocking=True)
            vt = pack["valid_t"].to(device, non_blocking=True)
            ph = pack["phone_ids"].to(device, non_blocking=True)
            has_ph = pack["has_phone_lbl"].to(device, non_blocking=True)
            lid = pack["lang_in"].to(device, non_blocking=True)
            ac, _ = ac_fe(w, vt)
            p4 = compute_pitch_cues_torch(w, f0, vf0)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                og = model(ac, p4, lid, vt)
                oa = model(ac, p4, torch.zeros_like(lid), vt)
            vm = (ph > SIL_ID) & has_ph
            pg = og["phone_frame"].argmax(dim=-1)
            pa = oa["phone_frame"].argmax(dim=-1)
            sing_tot += int(vm.sum())
            sing_hit_g += int((pg[vm] == ph[vm]).sum())
            sing_hit_a += int((pa[vm] == ph[vm]).sum())
            pg_np = pg.cpu().numpy()
            pa_np = pa.cpu().numpy()
            sp_sng_np = torch.sigmoid(oa["speech"].float()).cpu().numpy()
            lang_sng_np = oa["lang"].argmax(dim=-1).cpu().numpy()
            logp_np = F.log_softmax(og["phone_frame"].float(), dim=-1).cpu().numpy()
            for bi, it in enumerate(sub):
                T = int(it["n_frames"])
                src_s = str(it.get("source", ""))
                if not bool(it.get("has_phone_labels", True)):
                    sp_gt_s = it["speech_mask"][:T] > 0
                    cnt_s = int(sp_gt_s.sum())
                    if cnt_s > 0:
                        m4_sp_tot += cnt_s
                        m4_sp_hit += int((sp_sng_np[bi, :T][sp_gt_s] >= 0.5).sum())
                        m4_lang_tot += cnt_s
                        m4_lang_hit += int((lang_sng_np[bi, :T][sp_gt_s] == LANG_SING_ZH).sum())
                    continue
                ph_gt = it["phone_ids"][:T]
                if src_s.startswith("vocalset_"):
                    fq = it["f0_q16"][:T].astype(np.float32) / 16.0
                    v_sym = str(it.get("vowel_sym", ""))
                    # Accept tight narrow vowel group for sung vowel clarity (e.g. a/ɑ/ɐ, e/ɛ/e̞, i/ɪ, o/ɔ/o̞, u/ʊ)
                    v_accept = {
                        "a": {SYM2ID[x] for x in ("a", "\u0251", "\u0250", "\u00e4") if x in SYM2ID},
                        "e": {SYM2ID[x] for x in ("e", "\u025b", "e\u031e") if x in SYM2ID},
                        "i": {SYM2ID[x] for x in ("i", "\u026a") if x in SYM2ID},
                        "o": {SYM2ID[x] for x in ("o", "\u0254", "o\u031e") if x in SYM2ID},
                        "u": {SYM2ID[x] for x in ("u", "\u028a") if x in SYM2ID},
                    }.get(v_sym, {SYM2ID.get(v_sym, -1)})
                    for ti in range(T):
                        if int(ph_gt[ti]) <= SIL_ID:
                            continue
                        hz = float(fq[ti])
                        bkey = None
                        if 370.0 <= hz < 540.0:
                            bkey = "f0_440"
                        elif 540.0 <= hz < 760.0:
                            bkey = "f0_645"
                        elif 760.0 <= hz <= 1150.0:
                            bkey = "f0_880"
                        if bkey is not None:
                            vs_buckets[bkey][1] += 1
                            if int(pg_np[bi, ti]) in v_accept:
                                vs_buckets[bkey][0] += 1
                else:
                    nz_gt = ph_gt > SIL_ID
                    gt_sing_tot += int(nz_gt.sum())
                    if bool(nz_gt.any()):
                        gt_sing_hit_g += int((pg_np[bi, :T][nz_gt] == ph_gt[nz_gt]).sum())
                        gt_sing_hit_a += int((pa_np[bi, :T][nz_gt] == ph_gt[nz_gt]).sum())
                    runs_p, runs_s = [], []
                    r0 = 0
                    for ti in range(1, T + 1):
                        if ti == T or int(ph_gt[ti]) != int(ph_gt[r0]):
                            runs_p.append(int(ph_gt[r0])); runs_s.append(r0); r0 = ti
                    if len(runs_p) >= 3:
                        st_pr = _viterbi_forced_align(logp_np[bi, :T], np.asarray(runs_p, dtype=np.int64))
                        sing_errs_ms.extend((np.abs(st_pr[1:] - np.asarray(runs_s[1:], dtype=np.int32)) * 20.0).tolist())

    # Silence / -36 dB room-noise stress check
    noise_rng = np.random.default_rng(20261225)
    noise_fps: list[float] = []
    sil_fortis_fp = 0
    sil_max_fortis_logit = -1e9
    for _ in range(12):
        wn = noise_rng.standard_normal(int(1.6 * SR_16K)).astype(np.float32)
        b_wn = np.cumsum(wn) * 0.03
        b_unit = ((b_wn - b_wn.mean()) / (np.std(b_wn) + 1e-6)).astype(np.float32)
        b_rel = (b_unit * (0.10 * (10.0 ** (-36.0 / 20.0)))).astype(np.float32)
        wt = torch.from_numpy(b_rel[None]).to(device)
        Tn = len(b_rel) // HOP
        vt_n = torch.ones((1, Tn), dtype=torch.bool, device=device)
        ac_n, _ = ac_fe(wt, vt_n)
        p4_n = compute_pitch_cues_torch(wt, torch.full((1, Tn), 125.0, device=device), torch.zeros((1, Tn), dtype=torch.bool, device=device))
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            on = model(ac_n, p4_n, torch.zeros((1,), dtype=torch.long, device=device), vt_n)
        sp_n = torch.sigmoid(on["speech"].float()).cpu().numpy()[0]
        noise_fps.append(float(np.mean(sp_n > 0.5)))
        lg_n = on["phone_frame"].float().cpu().numpy()[0]
        sil_max_fortis_logit = max(sil_max_fortis_logit, float(np.max(lg_n[:, FORTIS_IDS])))
        sil_fortis_fp += int(np.isin(np.argmax(lg_n, axis=1), FORTIS_IDS).sum())

    bnd_f1 = (2.0 * bnd_tp) / max(1.0, 2.0 * bnd_tp + bnd_fp + bnd_fn)
    ko_fortis_f1 = (2.0 * ko_fortis_tp) / max(1.0, 2.0 * ko_fortis_tp + ko_fortis_fp + ko_fortis_fn)
    timit_mf_gap = abs((timit_m_rej / max(1, timit_m_sp)) - (timit_f_rej / max(1, timit_f_sp)))

    return {
        "val_acc_guided": round(hit_guided / max(1, tot_f), 4),
        "val_acc_auto_ipa": round(hit_auto / max(1, tot_f), 4),
        "val_acc_fine": round(fine_hit_g / max(1, fine_tot), 4),
        "val_lang_acc": round(hit_lang / max(1, tot_lang_f), 4),
        "val_bnd20_f1": round(bnd_f1, 4),
        "val_timit_mae_ms": round(float(np.mean(timit_errs_ms)), 2) if timit_errs_ms else 0.0,
        "val_zh_mae_ms": round(float(np.mean(zh_errs_ms)), 2) if zh_errs_ms else 0.0,
        "val_multi_mae_ms": round(float(np.mean(multi_errs_ms)), 2) if multi_errs_ms else 0.0,
        "val_sing_acc_guided": round(sing_hit_g / max(1, sing_tot), 4) if sing_tot else 0.0,
        "val_sing_acc_auto": round(sing_hit_a / max(1, sing_tot), 4) if sing_tot else 0.0,
        "val_gtsinger_acc_guided": round(gt_sing_hit_g / max(1, gt_sing_tot), 4) if gt_sing_tot else 0.0,
        "val_gtsinger_acc_auto": round(gt_sing_hit_a / max(1, gt_sing_tot), 4) if gt_sing_tot else 0.0,
        "val_sing_mae_ms": round(float(np.mean(sing_errs_ms)), 2) if sing_errs_ms else 0.0,
        "val_sing_440_acc": round(vs_buckets["f0_440"][0] / max(1, vs_buckets["f0_440"][1]), 4),
        "val_sing_645_acc": round(vs_buckets["f0_645"][0] / max(1, vs_buckets["f0_645"][1]), 4),
        "val_sing_880_acc": round(vs_buckets["f0_880"][0] / max(1, vs_buckets["f0_880"][1]), 4),
        "val_sing_hi_counts": {k: int(v[1]) for k, v in vs_buckets.items()},
        "val_m4_soprano_sp_recall": round(m4_sp_hit / max(1, m4_sp_tot), 4) if m4_sp_tot else 0.0,
        "val_m4_soprano_lang_acc": round(m4_lang_hit / max(1, m4_lang_tot), 4) if m4_lang_tot else 0.0,
        "va_c23_unv_stop_p": round(float(np.mean(f2b_vl6_probs)), 4) if f2b_vl6_probs else 0.0,
        "val_f2b_vd3_p_mean": round(float(np.mean(f2b_vd3_probs)), 4) if f2b_vd3_probs else 0.0,
        "val_jvs_g_shift_rate": round(jvs_g_shifted / max(1, jvs_g_tot), 4),
        "val_jvs_g_total": int(jvs_g_tot),
        "val_jvs_g_shifts": dict(jvs_g_shift_counts),
        "val_coda_ng_open_shift_rate": round(coda_ng_open_shift / max(1, coda_ng_open_tot), 4) if coda_ng_open_tot else 0.0,
        "val_coda_ng_closed_stay_rate": round(coda_ng_cl_stay / max(1, coda_ng_cl_tot), 4) if coda_ng_cl_tot else 0.0,
        "val_aishell_vl3_confuse": round(aishell_vl3_confuse / max(1, aishell_vl3_tot), 4) if aishell_vl3_tot else 0.0,
        "val_noise_sp_fp": round(float(np.mean(noise_fps)), 5),
        "val_timit_mf_gap": round(timit_mf_gap, 4),
        "val_vn_misrej": round(vn_rej / max(1, vn_tot), 4) if vn_tot else 0.0,
        "val_ko_fortis_f1": round(ko_fortis_f1, 4),
        "val_ko_fortis_fp": int(ko_fortis_fp),
        "val_non_ko_fortis_fp": int(non_ko_fortis_fp),
        "val_sil_fortis_fp": int(sil_fortis_fp),
        "val_sil_max_fortis_logit": round(sil_max_fortis_logit, 3),
    }


@torch.inference_mode()
def export_soft_relabels_v23(
    model: Vox2AlignCore23,
    ac_fe: TorchAcoustic165Core2Frontend,
    by_uid: dict[str, dict[str, Any]],
    expected_train_utts: int,
    expected_val_utts: int,
    align_manifest: Path,
    left_cls_lut: np.ndarray,
    stop_meta: dict[int, dict[str, Any]],
    feat35_mat: np.ndarray,
    device: torch.device,
    out_path: Path,
    *,
    smoke: bool = False,
) -> dict[str, Any]:
    """Export span-level Core 2.3 CC-PAL posteriors & expected PF35 (`core23_t1_soft_relabels.pt`)."""
    model.eval()
    man = json.loads(align_manifest.read_text(encoding="utf-8"))
    relabels: dict[str, dict[str, Any]] = {}
    w_eff = model.ccpal.effective_w()
    total_routed = total_shifted = ng_shifted = jvs_gamma_shifted = 0
    gamma_id = SYM2ID.get("\u0263", -1)

    for sp_lbl in ("train", "val"):
        sh_metas = list(man["shards"][sp_lbl])
        sh_paths = _select_shards_for_uids(sh_metas, list(by_uid.values())) if smoke else [str(s["path"]) for s in sh_metas]
        for sh_p in sh_paths:
            if smoke and len(relabels) >= min(120, len(by_uid)):
                break
            raw_recs = torch.load(sh_p, map_location="cpu", weights_only=False)
            batch_items = [
                _attach_contract_v23(r, by_uid[str(r.get("utt_id", ""))], stop_meta, unfreeze_fortis=False)
                for r in raw_recs
                if str(r.get("utt_id", "")) in by_uid and str(r.get("utt_id", "")) not in relabels
            ]
            if not batch_items:
                continue
            for s0 in range(0, len(batch_items), 48):
                sub = batch_items[s0 : s0 + 48]
                pk = _collate_core23_bucket(sub, 0.0, np.random.default_rng(0), model.ccpal, left_cls_lut, fine_lang_drop_prob=0.0, sing_lang_drop_prob=0.0)
                w = pk["waves"].to(device, non_blocking=True)
                f0 = pk["f0"].to(device, non_blocking=True)
                vf0 = pk["vf0"].to(device, non_blocking=True)
                vt = pk["valid_t"].to(device, non_blocking=True)
                lid = pk["lang_in"].to(device, non_blocking=True)
                ac, _ = ac_fe(w, vt)
                p4 = compute_pitch_cues_torch(w, f0, vf0)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                    out = model(ac, p4, lid, vt)
                logits_f = out["phone_frame"].float()

                sp_b, sp_s0, sp_s1 = pk["sp_b"].to(device), pk["sp_s0"].to(device), pk["sp_s1"].to(device)
                sp_pid, sp_lid, sp_lctx = pk["sp_pid"].to(device), pk["sp_lid"].to(device), pk["sp_lctx"].to(device)
                sp_e1 = pk["sp_e1"].to(device)
                q_np = np.zeros((0, 4), dtype=np.float32)
                cids_np = np.zeros((0, 4), dtype=np.int64)
                if len(sp_b) > 0:
                    cs = torch.zeros((logits_f.shape[0], logits_f.shape[1] + 1, VOCAB_SIZE), device=device, dtype=torch.float32)
                    cs[:, 1:] = torch.cumsum(logits_f, dim=1)
                    bar_z = (cs[sp_b, sp_s1] - cs[sp_b, sp_s0]) / (sp_s1 - sp_s0).clamp_min(1).float().unsqueeze(-1)
                    cids = model.ccpal.cand_ids[sp_pid, sp_lid, sp_lctx]
                    cmask = model.ccpal.cand_mask[sp_pid, sp_lid, sp_lctx]
                    bar_z_cand = 0.45 * bar_z.gather(-1, cids.clamp_min(0))
                    w_cand = w_eff[sp_pid, sp_lid, sp_lctx]
                    q_t = torch.softmax((bar_z_cand + w_cand - sp_e1).masked_fill(~cmask, -1e4), dim=-1)
                    q_np = q_t.cpu().numpy()
                    cids_np = cids.cpu().numpy()

                for bi, it in enumerate(sub):
                    spans = pk["utts_spans"][bi]
                    if not spans:
                        continue
                    starts = np.array([x[0] for x in spans], dtype=np.int16)
                    ends = np.array([x[1] for x in spans], dtype=np.int16)
                    orig_p = np.array([x[2] for x in spans], dtype=np.uint8)
                    safe_op = np.where(orig_p < VOCAB_SIZE, orig_p, SIL_ID)
                    top_p = orig_p.copy()
                    pf35_s = feat35_mat[safe_op].copy()
                    for idx_row, (_, _, opid, sp_i) in enumerate(spans):
                        if sp_i >= 0:
                            total_routed += 1
                            qi, ci = q_np[sp_i], cids_np[sp_i]
                            k_best = int(np.argmax(qi))
                            if ci[k_best] > 0:
                                top_p[idx_row] = np.uint8(ci[k_best])
                                if int(ci[k_best]) != opid:
                                    total_shifted += 1
                                    if opid == NG_ID and int(ci[k_best]) == WTILDE_ID:
                                        ng_shifted += 1
                                    elif int(ci[k_best]) == gamma_id:
                                        jvs_gamma_shifted += 1
                            pf_vec = np.zeros(35, dtype=np.float32)
                            for k in range(4):
                                if ci[k] > 0 and qi[k] > 0.0:
                                    pf_vec += float(qi[k]) * feat35_mat[int(ci[k])]
                            pf35_s[idx_row] = pf_vec
                    if any(int(x) in FORTIS_SET for x in orig_p) or any(int(x) in FORTIS_SET for x in top_p):
                        raise RuntimeError(f"Forbidden U+0348 fortis ID exported in {it.get('utt_id')}")
                    if not np.isfinite(pf35_s).all():
                        raise RuntimeError(f"Non-finite pf35 exported in {it.get('utt_id')}")
                    relabels[str(it["utt_id"])] = {
                        "starts": starts, "ends": ends, "orig_pids": orig_p, "top_pids": top_p,
                        "pf35_f16": pf35_s.astype(np.float16),
                    }

    if (not smoke) and len(relabels) != (expected_train_utts + expected_val_utts):
        raise RuntimeError(f"Relabel count mismatch: got {len(relabels)} vs expected {expected_train_utts + expected_val_utts}")
    summary = {
        "utts": len(relabels),
        "train_utts": int(expected_train_utts),
        "val_utts": int(expected_val_utts),
        "routed_spans": int(total_routed),
        "shifted_spans": int(total_shifted),
        "ng_to_wtilde_shifted": int(ng_shifted),
        "to_gamma_shifted": int(jvs_gamma_shifted),
    }
    _atomic_torch_save(out_path, {"version": "core23_t1_soft_relabels_v1", "summary": summary, "relabels": relabels})
    return summary


def export_core23_onnx(
    model: Vox2AlignCore23,
    feat35_mat: np.ndarray,
    out_dir: Path,
    *,
    unfreeze_fortis: bool = True,
) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    m_cpu = Vox2AlignM33(vocab_size=VOCAB_SIZE, num_langs=NUM_LANGS, hidden=256, blocks=10, heads=4, conv_k=31, dropout=0.0)
    m_cpu.load_state_dict(model.aligner.state_dict(), strict=True)
    m_cpu.eval()
    wrap = _AlignOnnxWrapper(m_cpu).eval()

    ac_d = torch.randn(1, 150, 165, dtype=torch.float32)
    p4_d = torch.randn(1, 150, 4, dtype=torch.float32)
    lid_d = torch.zeros(1, dtype=torch.int64)

    fp32_p = out_dir / "vox2align_m33_fp32.onnx"
    fp16_p = out_dir / "vox2align_m33_fp16s.onnx"
    fp32_tmp = out_dir / f".vox2align_m33_fp32.{os.getpid()}.{uuid4().hex[:6]}.tmp.onnx"
    fp16_tmp = out_dir / f".vox2align_m33_fp16s.{os.getpid()}.{uuid4().hex[:6]}.tmp.onnx"
    try:
        torch.onnx.export(
            wrap,
            (ac_d, p4_d, lid_d),
            str(fp32_tmp),
            input_names=["acoustic_165", "pitch_4", "lang_id"],
            output_names=["phone_frame_logits", "phone_ctc_logits", "feat32_logits", "bnd_logits", "speech_logit", "lang_logits"],
            dynamic_axes={
                "acoustic_165": {0: "batch", 1: "frames"},
                "pitch_4": {0: "batch", 1: "frames"},
                "lang_id": {0: "batch"},
                "phone_frame_logits": {0: "batch", 1: "frames"},
                "phone_ctc_logits": {0: "batch", 1: "frames"},
                "feat32_logits": {0: "batch", 1: "frames"},
                "bnd_logits": {0: "batch", 1: "frames"},
                "speech_logit": {0: "batch", 1: "frames"},
                "lang_logits": {0: "batch", 1: "frames"},
            },
            opset_version=17,
            do_constant_folding=True,
            dynamo=False,
        )
        os.replace(fp32_tmp, fp32_p)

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
        onnx.save(proto, str(fp16_tmp))
        os.replace(fp16_tmp, fp16_p)
    finally:
        for tp in (fp32_tmp, fp16_tmp):
            if tp.exists():
                try:
                    tp.unlink()
                except OSError:
                    pass

    opts = ort.SessionOptions()
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    opts.intra_op_num_threads = 4
    opts.inter_op_num_threads = 1
    sess = ort.InferenceSession(str(fp16_p), sess_options=opts, providers=["CPUExecutionProvider"])

    max_mae_b1 = max_mae_b2 = max_pf_mae = 0.0
    for b_sz in (1, 2):
        ac_t = torch.randn(b_sz, 150, 165, dtype=torch.float32) if b_sz == 2 else ac_d
        p4_t = torch.randn(b_sz, 150, 4, dtype=torch.float32) if b_sz == 2 else p4_d
        lid_t = torch.tensor([0, LANG_KO][:b_sz], dtype=torch.int64)
        with torch.no_grad():
            pt_o = wrap(ac_t, p4_t, lid_t)
        ort_o = sess.run(None, {"acoustic_165": ac_t.numpy(), "pitch_4": p4_t.numpy(), "lang_id": lid_t.numpy()})
        pf_mae = float(np.mean(np.abs(pt_o[0].numpy() - ort_o[0])))
        max_pf_mae = max(max_pf_mae, pf_mae)
        b_mae = max(float(np.mean(np.abs(pt_o[k].numpy() - ort_o[k]))) for k in range(len(pt_o)))
        if b_sz == 1:
            max_mae_b1 = b_mae
        else:
            max_mae_b2 = b_mae

    sil_ort = sess.run(None, {
        "acoustic_165": np.zeros((1, 80, 165), dtype=np.float32),
        "pitch_4": np.zeros((1, 80, 4), dtype=np.float32),
        "lang_id": np.array([LANG_AUTO_IPA], dtype=np.int64),
    })
    sil_max_fortis = float(max(np.max(sil_ort[0][..., FORTIS_IDS]), np.max(sil_ort[1][..., FORTIS_IDS])))
    if max_pf_mae >= 1e-3 or max(max_mae_b1, max_mae_b2) >= 2.5e-3:
        raise RuntimeError(f"ONNX parity MAE failed: pf={max_pf_mae}, b1={max_mae_b1}, b2={max_mae_b2}")
    if (not unfreeze_fortis) and sil_max_fortis > -20.0:
        raise RuntimeError(f"Frozen fortis logits > -20.0 in ONNX: {sil_max_fortis}")

    feeds = {"acoustic_165": ac_d.numpy(), "pitch_4": p4_d.numpy(), "lang_id": lid_d.numpy()}
    for _ in range(3):
        sess.run(None, feeds)
    t0 = time.perf_counter()
    for _ in range(15):
        sess.run(None, feeds)
    cpu_3s_ms = (time.perf_counter() - t0) * 1000.0 / 15.0

    _atomic_write_json_strict(
        out_dir / "vox2align_m33_vocab.json",
        {
            "vocab": list(ALIGN_M33_VOCAB),
            "lang_names": list(LANG_NAMES),
            "feat32_matrix": build_vocab_feat32_matrix().tolist(),
            "feat35_matrix": feat35_mat.round(5).tolist(),
        },
    )
    return {
        "fp32_mb": round(fp32_p.stat().st_size / (1024 * 1024), 2),
        "fp16_mb": round(fp16_p.stat().st_size / (1024 * 1024), 2),
        "ort_pf_mae": round(max_pf_mae, 7),
        "ort_mae_b1": round(max_mae_b1, 7),
        "ort_mae_b2": round(max_mae_b2, 7),
        "sil_max_fortis_logit": round(sil_max_fortis, 3),
        "cpu_3s_ms": round(cpu_3s_ms, 2),
    }


def run_t1_v23_exit_gate(
    v2a_onnx: Path,
    ev_metrics: dict[str, Any],
    onnx_info: dict[str, Any],
    gate_out_json: Path,
    *,
    unfreeze_fortis: bool = True,
    device: torch.device,
) -> dict[str, Any]:
    """Run blind Core 1.0 VCV + val_a JVS + -36 dBFS noise gates on the exported ONNX and write `t1_v23_gate_report.json`."""
    opts = ort.SessionOptions()
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    opts.intra_op_num_threads = 4
    opts.inter_op_num_threads = 1
    s_v2a = ort.InferenceSession(str(v2a_onnx), sess_options=opts, providers=["CPUExecutionProvider"])
    ac_fe = TorchAcoustic165Core2Frontend(device)

    def _fe_np(w16: np.ndarray, f0: np.ndarray, v: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        t = len(w16) // HOP_16K
        wt = torch.from_numpy(w16[: t * HOP_16K][None]).to(device)
        vt = torch.ones((1, t), dtype=torch.bool, device=device)
        ft = torch.from_numpy(np.where(v[:t], f0[:t], 125.0).astype(np.float32)[None]).to(device)
        vft = torch.from_numpy(v[:t].astype(bool)[None]).to(device)
        with torch.no_grad():
            ac, _ = ac_fe(wt, vt)
            p4 = compute_pitch_cues_torch(wt, ft, vft)
            return ac.cpu().numpy().astype(np.float32), p4.cpu().numpy().astype(np.float32)

    # 1. Blind Core 1.0 VCV probes (6 voiceless stops + 3 voiced velars)
    feat32_mat = build_vocab_feat32_matrix()
    stop_meta_v4 = _classify_vocab_stop_meta(feat32_mat)
    pose1, cl1, asp1 = _load_pose_bank_json(CORE1_POSES)
    s_i2t = ort.InferenceSession(str(CORE1_I2T), sess_options=opts, providers=["CPUExecutionProvider"])
    s_t2v = ort.InferenceSession(str(CORE1_T2V), sess_options=opts, providers=["CPUExecutionProvider"])
    nsf_p = get_nsf_params(CORE1_T2V_NSF)
    spk_male = load_speaker_profile_embedding(MALE_SPK)

    vl6_specs = (("a", "p", 4, 2), ("a", "p\u02b0", 4, 3), ("a", "t", 4, 2), ("a", "t\u02b0", 4, 3), ("a", "k", 4, 2), ("a", "k\u02b0", 4, 3))
    vd3_specs = (("a", "\u0261", 4, 2), ("o", "\u0261", 4, 2), ("u", "\u0261", 4, 2))
    vcv_detail: dict[str, dict[str, float]] = {}
    vl6_probs: list[float] = []
    c0 = 13
    for v_s, c_s, cl_f, rel_f in vl6_specs + vd3_specs:
        ph_list = [SIL_ID] * 4
        ph_u8_list = [0] * 4
        for idx_p, (s, nf) in enumerate(zip((v_s, c_s, v_s), (9, cl_f + rel_f, 9))):
            pid = SYM2ID[s]
            mc = stop_meta_v4[pid]
            ph_list.extend([pid] * nf)
            flags = [BIT_VOICED if mc["is_voiced"] else 0] * nf
            if mc["is_stop"]:
                rf = min(nf - 1, rel_f if idx_p == 1 else 2)
                for k in range(nf - rf):
                    flags[k] |= BIT_CLOSURE
                for k in range(nf - rf, nf):
                    flags[k] |= (BIT_ASPIRATION if mc["is_aspirated"] else BIT_RELEASE)
            ph_u8_list.extend(flags)
        ph_list.extend([SIL_ID] * 4); ph_u8_list.extend([0] * 4)
        ph_arr = np.array(ph_list, dtype=np.uint8)
        u8_arr = np.array(ph_u8_list, dtype=np.uint8)
        is_v = np.array([pid != SIL_ID and bool(stop_meta_v4[int(pid)]["is_voiced"]) for pid in ph_arr], dtype=bool)
        f0_q = np.where(is_v, np.round(135.0 * 16.0), 0.0).astype(np.int16)
        c108, xb, pm, _, _ = _build_v4_frame_conditioning(ph_arr, u8_arr, f0_q, np.zeros((len(ph_arr), 33), np.float32), feat32_mat, pose1, cl1, asp1, None)
        m_hat = np.clip(s_i2t.run(["m33_norm"], {"cond_108": c108[None], "x_base_33": xb[None], "pin_mask_33": pm[None]})[0][0].astype(np.float32), -1.0, 1.0)
        w24 = synthesize_tract2vox_m33_24k_session(s_t2v, nsf_p, m_hat, np.full(len(m_hat), 135.0, np.float32), is_v.astype(np.float32), spk_male, seed=20261225)
        w16 = resample_poly(w24, 2, 3).astype(np.float32)
        f0_a, v_a = extract_m33_wide_f0_np(w16)
        ac_a, p4_a = _fe_np(w16, f0_a, v_a)
        lgs = run_vox2align_m33_session(s_v2a, ac_a, p4_a, lang="auto")["phone_frame_logits"].copy()
        sl = lgs[max(0, c0 - 1) : min(len(lgs), c0 + cl_f + rel_f + 2)].copy()
        sl[:, :2] = -1e9
        sl -= np.max(sl, axis=1, keepdims=True)
        prb = np.exp(sl) / np.sum(np.exp(sl), axis=1, keepdims=True)
        p_t = float(np.max(prb[:, SYM2ID[c_s]]))
        vcv_detail[f"{v_s}{c_s}{v_s}"] = {"p_target": round(p_t, 4)}
        if (v_s, c_s, cl_f, rel_f) in vl6_specs:
            vl6_probs.append(p_t)
    blind_vcv_vl6_mean = round(float(np.mean(vl6_probs)), 4)

    # 2. val_a JVS velar allophone rate
    val_a_jvs: dict[str, Any] = {"velar_frames": 0, "non_g_allophone_rate": 0.0, "allophone_counts": {}}
    if VOC_CACHE_PATH.is_file():
        vc = torch.load(str(VOC_CACHE_PATH), map_location="cpu", weights_only=False)
        val_a = vc.get("val_a", [])[:48]
        del vc
        g_ids = {SYM2ID[s] for s in ("\u0261", "\u014b", "\u0263", "\u0270", "\u0261\u02b2") if s in SYM2ID}
        cnt_ng: Counter[str] = Counter()
        vel_tot = 0
        for rec in val_a:
            w24 = rec["wav_i16"].astype(np.float32) / 32767.0
            w16 = resample_poly(w24, 2, 3).astype(np.float32)
            nf = len(w16) // HOP_16K
            if nf < 40:
                continue
            f0_j, v_j = extract_m33_wide_f0_np(w16[: nf * HOP_16K])
            ac_j, p4_j = _fe_np(w16[: nf * HOP_16K], f0_j, v_j)
            lg = run_vox2align_m33_session(s_v2a, ac_j, p4_j, lang="ja")["phone_frame_logits"].copy()
            lg[:, 0] = -1e9
            top = np.argmax(lg, axis=1)
            for ti in range(6, nf - 4):
                if int(top[ti]) in g_ids and not any(int(top[k]) <= SIL_ID for k in range(max(0, ti - 2), ti)):
                    vel_tot += 1
                    sym_t = ALIGN_M33_VOCAB[int(top[ti])]
                    if sym_t in ("\u014b", "\u0263", "\u0270"):
                        cnt_ng[sym_t] += 1
        val_a_jvs = {
            "velar_frames": int(vel_tot),
            "allophone_counts": dict(cnt_ng),
            "non_g_allophone_rate": round(sum(cnt_ng.values()) / max(1, vel_tot), 4),
        }

    # 3. Raw -36 dBFS & speech-referenced -36 dB noise FP + held-out KO val_00018.pt + silence fortis check
    ko_shard_fortis = 0
    max_fortis_logit_all = -1e9
    if KO_VAL_SHARD.is_file():
        sh = torch.load(str(KO_VAL_SHARD), map_location="cpu", weights_only=False)
        k_items = (sh.get("items", sh) if isinstance(sh, dict) else sh)[:48]
        del sh
        for r in k_items:
            w16_k = np.asarray(r["wav_i16"], dtype=np.float32) / 32767.0
            nf_k = len(w16_k) // HOP_16K
            if nf_k < 20:
                continue
            f0_k, v_k = extract_m33_wide_f0_np(w16_k[: nf_k * HOP_16K])
            ac_k, p4_k = _fe_np(w16_k[: nf_k * HOP_16K], f0_k, v_k)
            for l_ko in ("ko", "auto"):
                lg_k = run_vox2align_m33_session(s_v2a, ac_k, p4_k, lang=l_ko)["phone_frame_logits"]
                max_fortis_logit_all = max(max_fortis_logit_all, float(np.max(lg_k[:, FORTIS_IDS])))
                ko_shard_fortis += int(np.isin(np.argmax(lg_k, axis=1), FORTIS_IDS).sum())

    rng_n = np.random.default_rng(20261225)
    noise_fps, noise_dbfs_fps = [], []
    sil_max_f = -1e9
    for _ in range(24):
        wn = rng_n.standard_normal(int(1.6 * SR_16K)).astype(np.float32)
        b_wn = np.cumsum(wn) * 0.03
        b_unit = ((b_wn - b_wn.mean()) / (np.std(b_wn) + 1e-6)).astype(np.float32)
        for scale, dst in ((0.10 * (10.0 ** (-36.0 / 20.0)), noise_fps), (10.0 ** (-36.0 / 20.0), noise_dbfs_fps)):
            sig = (b_unit * scale).astype(np.float32)
            f0_n, v_n = extract_m33_wide_f0_np(sig)
            ac_n, p4_n = _fe_np(sig, f0_n, v_n)
            al_n = run_vox2align_m33_session(s_v2a, ac_n, p4_n, lang="auto")
            f_mx = float(np.max(al_n["phone_frame_logits"][:, FORTIS_IDS]))
            sil_max_f = max(sil_max_f, f_mx)
            max_fortis_logit_all = max(max_fortis_logit_all, f_mx)
            sp_n = 1.0 / (1.0 + np.exp(-np.clip(al_n["speech_logit"], -20, 20)))
            dst.append(float(np.mean(sp_n > 0.5)))

    noise_fp = round(float(np.mean(noise_fps)), 5)
    noise_dbfs_fp = round(float(np.mean(noise_dbfs_fps)), 5)
    jvs_val_rate = float(ev_metrics.get("val_jvs_g_shift_rate", 0.0))
    jvs_val_a_rate = float(val_a_jvs.get("non_g_allophone_rate", 0.0))

    if unfreeze_fortis:
        fortis_gate = (
            int(ev_metrics.get("val_non_ko_fortis_fp", 999)) == 0
            and int(ev_metrics.get("val_sil_fortis_fp", 999)) == 0
            and sil_max_f <= -8.0
            and float(ev_metrics.get("val_ko_fortis_f1", 0.0)) >= 0.40
        )
    else:
        fortis_gate = (
            int(ev_metrics.get("val_non_ko_fortis_fp", 999)) == 0
            and int(ev_metrics.get("val_sil_fortis_fp", 999)) == 0
            and ko_shard_fortis == 0
            and max_fortis_logit_all <= -20.0
        )

    gates = {
        "gate1_blind_vcv_vl6_ge_065": blind_vcv_vl6_mean >= 0.65,
        "gate2_timit_mae_le_82ms": float(ev_metrics.get("val_timit_mae_ms", 99.0)) <= 8.2,
        "gate2b_multi_mae_le_15ms": float(ev_metrics.get("val_multi_mae_ms", 99.0)) <= 15.0,
        "gate3_jvs_shift_ge_065": (jvs_val_rate >= 0.65) and (jvs_val_a_rate >= 0.65),
        "gate4_fortis_safe": fortis_gate,
        "gate5_noise_and_bias": (
            noise_fp <= 0.005
            and noise_dbfs_fp <= 0.05
            and float(ev_metrics.get("val_timit_mf_gap", 9.0)) <= 0.01
            and float(ev_metrics.get("val_vn_misrej", 9.0)) <= 0.02
        ),
        "gate6_singing_highf0": (
            float(ev_metrics.get("val_sing_acc_guided", 0.0)) >= 0.72
            and float(ev_metrics.get("val_sing_440_acc", 0.0)) >= 0.65
            and float(ev_metrics.get("val_sing_645_acc", 0.0)) >= 0.55
        ),
    }
    report = {
        "schema_version": "core23_t1_gate_v1",
        "v2a_onnx": str(v2a_onnx),
        "unfreeze_fortis": bool(unfreeze_fortis),
        "overall_pass": all(gates.values()),
        "gates": gates,
        "onnx": onnx_info,
        "metrics": {
            **ev_metrics,
            "blind_vcv_vl6_mean": blind_vcv_vl6_mean,
            "blind_vcv_detail": vcv_detail,
            "val_a_jvs_allophone": val_a_jvs,
            "noise_36db_fp": noise_fp,
            "noise_36dbfs_raw_fp": noise_dbfs_fp,
            "ko_shard_00018_fortis_frames": int(ko_shard_fortis),
            "onnx_max_fortis_logit": round(max_fortis_logit_all, 3),
            "onnx_sil_max_fortis_logit": round(sil_max_f, 3),
        },
    }
    _atomic_write_json_strict(gate_out_json, report)
    return report


def main() -> None:
    assert_clean_isolation_v23()
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE_DIR)
    ap.add_argument("--align-manifest", type=Path, default=ALIGN_MANIFEST_V2)
    ap.add_argument("--v1-manifest", type=Path, default=ALIGN_MANIFEST_V1)
    ap.add_argument("--vocalset-root", type=Path, default=VOCALSET_ROOT)
    ap.add_argument("--m4singer-root", type=Path, default=M4SINGER_ROOT)
    ap.add_argument("--singing-cache", type=Path, default=DEFAULT_SINGING_CACHE)
    ap.add_argument("--relabels-out", type=Path, default=DEFAULT_RELABELS_OUT)
    ap.add_argument("--contract-cache-pt", type=Path, default=None, help="Optional real contract cache .pt override for --export-relabels-only.")
    ap.add_argument("--export-relabels-only", type=Path, default=None, help="Checkpoint .pt path to export CC-PAL soft relabels against --contract-cache-pt without training.")
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    ap.add_argument("--metrics-path", type=Path, default=DEFAULT_METRICS_PATH)
    ap.add_argument("--gate-json", type=Path, default=DEFAULT_GATE_JSON)
    ap.add_argument("--warm-start", type=Path, default=WARM_CKPT_V22)
    ap.add_argument("--ref-ckpt", type=Path, default=REF_CKPT_C1)
    ap.add_argument("--fortis-mode", choices=("freeze", "unfreeze"), default="freeze", help="Core 2.3 production MUST use 'freeze' (zero U+0348 Korean fortis per repo standard).")
    ap.add_argument("--steps", type=int, default=16000)
    ap.add_argument("--batch-size", type=int, default=96)
    ap.add_argument("--eval-every", type=int, default=1000)
    ap.add_argument("--lr", type=float, default=1.7e-4)
    ap.add_argument("--lang-drop", type=float, default=0.22)
    ap.add_argument("--sing-frac", type=float, default=0.16)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--no-preload-ram", action="store_true", help="Disable 64GB-RAM full train shard preload (fall back to disk streaming).")
    ap.add_argument("--resume", type=Path, default=None)
    ap.add_argument("--reset-opt", action="store_true", help="Reset AdamW optimizer state on --resume (for Stage 2 Polish FT).")
    ap.add_argument("--kl-weight", type=float, default=0.20, help="UNV6 KL anchor weight toward --ref-ckpt.")
    ap.add_argument("--d2-v23-manifest", type=Path, default=D2_V23_MANIFEST, help="Optional D2_v23 train-only counterfactual manifest.")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--build-singing-cache", action="store_true", help="CPU-only: pre-extract VocalSet + M4Singer soprano cache to --singing-cache (zero GPU).")
    ap.add_argument("--check-data", action="store_true", help="CPU-only dry-run verifying caches, singing pools, fortis labels, router, and warm-start (zero GPU allocation).")
    args = ap.parse_args()

    if args.build_singing_cache:
        info = build_singing_align_cache_cpu(args.vocalset_root, args.m4singer_root, args.singing_cache, workers=8)
        print(json.dumps({"singing_cache_built": str(args.singing_cache), **info}, ensure_ascii=False, indent=2))
        return

    unfreeze_fortis = (args.fortis_mode == "unfreeze")
    feat35_mat, colls35 = build_vocab_feat35_matrix()
    if colls35:
        raise RuntimeError(f"PF35 collisions detected: {colls35}")
    stop_meta = _classify_vocab_pf35_meta(feat35_mat)
    left_cls_lut = _compute_left_cls_table(stop_meta)
    cand_ids_np, cand_mask_np = _build_ccpal_candidate_tables_v23()

    if args.export_relabels_only is not None:
        ckpt_p = Path(args.export_relabels_only)
        cc_p = Path(args.contract_cache_pt) if args.contract_cache_pt is not None else (args.cache_dir / "core22_real_contract_cache.pt")
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if device.type == "cuda":
            torch.set_float32_matmul_precision("high")
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True
        rc = torch.load(str(cc_p), map_location="cpu", weights_only=False)
        by_u = {str(r["utt_id"]): r for r in list(rc["train"]) + list(rc["val"])}
        n_tr_u, n_va_u = len(rc["train"]), len(rc["val"])
        del rc
        m_rel = Vox2AlignCore23(
            vocab_size=VOCAB_SIZE, num_langs=NUM_LANGS, hidden=256, blocks=10, heads=4, conv_k=31, dropout=0.0,
            cand_ids_np=cand_ids_np, cand_mask_np=cand_mask_np, feat35_mat=feat35_mat, stop_meta=stop_meta,
        ).to(device).eval()
        ck_rel = torch.load(str(ckpt_p), map_location="cpu", weights_only=False)
        m_rel.load_state_dict(ck_rel.get("model", ck_rel), strict=True)
        ac_rel = TorchAcoustic165Core2Frontend(device)
        rel_info = export_soft_relabels_v23(
            m_rel, ac_rel, by_u, n_tr_u, n_va_u, Path(args.align_manifest),
            left_cls_lut, stop_meta, feat35_mat, device, Path(args.relabels_out), smoke=args.smoke,
        )
        print(json.dumps({"export_relabels_only_ok": True, "contract_cache": str(cc_p), "out": str(args.relabels_out), **rel_info}, ensure_ascii=False, indent=2), flush=True)
        return

    if args.check_data:
        # Strict CPU-only dry-run (NEVER touches CUDA!)
        t0 = time.perf_counter()
        router = CCPALRouterV23(cand_ids_np, cand_mask_np, feat35_mat, stop_meta)
        _self_check_router_v23(router)
        v1_remap = _build_v1_to_v2_remap(args.v1_manifest) if args.v1_manifest.is_file() else None
        gt_val_sample = _load_gtsinger_v1_items(args.v1_manifest, "val", max_clips=40)
        vs_tr_idx, vs_va_idx = _index_vocalset_files(args.vocalset_root)
        vs_sample_items = [x for e in vs_va_idx[:12] if (x := _load_vocalset_clip(*e)) is not None]
        # Verify warm-start checkpoint loads strictly on CPU
        m_cpu = Vox2AlignCore23(
            vocab_size=VOCAB_SIZE, num_langs=NUM_LANGS, hidden=256, blocks=10, heads=4, conv_k=31, dropout=0.05,
            cand_ids_np=cand_ids_np, cand_mask_np=cand_mask_np, feat35_mat=feat35_mat, stop_meta=stop_meta,
        )
        warm_info = m_cpu.warm_start(args.warm_start, unfreeze_fortis=unfreeze_fortis)
        # Verify raw seoul_ko fortis recovery on 1 val shard
        ko_fortis_frames = 0
        if KO_VAL_SHARD.is_file():
            sh = torch.load(str(KO_VAL_SHARD), map_location="cpu", weights_only=False)
            for r in sh:
                if r.get("source") == "seoul_ko":
                    ko_fortis_frames += int(np.isin(r["phone_ids"], FORTIS_IDS).sum())
        summary = {
            "check_data_ok": True,
            "elapsed_sec": round(time.perf_counter() - t0, 2),
            "warm_start": warm_info,
            "cache_exists": {
                "real_contract": (args.cache_dir / "core22_real_contract_cache.pt").is_file(),
                "d2_anchors": (args.cache_dir / "core22_d2_anchors_cache.pt").is_file(),
                "align_v2_manifest": args.align_manifest.is_file(),
                "align_v1_manifest": args.v1_manifest.is_file(),
                "singing_cache": args.singing_cache.is_file(),
                "ref_ckpt_c1": args.ref_ckpt.is_file(),
            },
            "gtsinger_v1_remap_len": int(len(v1_remap)) if v1_remap is not None else 0,
            "gtsinger_val_sample_loaded": len(gt_val_sample),
            "vocalset_train_files": len(vs_tr_idx),
            "vocalset_val_files": len(vs_va_idx),
            "vocalset_val_sample_loaded": len(vs_sample_items),
            "vocalset_val_sample_f0_hz": [round(float(x["med_f0_hz"]), 1) for x in vs_sample_items],
            "ko_val_00018_fortis_frames": ko_fortis_frames,
        }
        print(json.dumps(summary, ensure_ascii=False, indent=2))
        return

    out_dir = SMOKE_OUT_DIR if (args.smoke and Path(args.out_dir) == DEFAULT_OUT_DIR) else Path(args.out_dir)
    metrics_path = (SMOKE_OUT_DIR / "metrics.jsonl") if (args.smoke and Path(args.metrics_path) == DEFAULT_METRICS_PATH) else Path(args.metrics_path)
    gate_json = (SMOKE_OUT_DIR / "t1_v23_gate_report.json") if (args.smoke and Path(args.gate_json) == DEFAULT_GATE_JSON) else Path(args.gate_json)
    out_dir.mkdir(parents=True, exist_ok=True)
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    if (args.resume is None) and metrics_path.is_file():
        metrics_path.unlink()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.set_float32_matmul_precision("high")
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cudnn.benchmark = True

    real_cache = torch.load(str(args.cache_dir / "core22_real_contract_cache.pt"), map_location="cpu", weights_only=False)
    d2_cache = torch.load(str(args.cache_dir / "core22_d2_anchors_cache.pt"), map_location="cpu", weights_only=False)
    real_tr_by_uid = {str(r["utt_id"]): r for r in real_cache["train"]}
    real_va_by_uid = {str(r["utt_id"]): r for r in real_cache["val"]}
    if set(real_tr_by_uid.keys()) & set(real_va_by_uid.keys()):
        raise RuntimeError("Train/val utt_id overlap detected in real contract cache!")
    d2_tr_waves = _load_d2_wave_items_grouped(d2_cache["train"])
    d2_v23_tr = _load_d2_v23_train_waves(args.d2_v23_manifest, max_shards=(4 if args.smoke else 0))
    if d2_v23_tr:
        d2_tr_waves.extend(d2_v23_tr)
        print(f"[Vox2Align-Core23] Added {len(d2_v23_tr)} train-only D2_v23 VTL counterfactuals (palatal/coronal/velar/retroflex/pharyngeal)", flush=True)
    d2_va_waves = _load_d2_wave_items_grouped(d2_cache.get("val", ()))
    tr_recs_list = list(real_cache["train"])
    va_recs_list = list(real_cache["val"])
    del real_cache, d2_cache
    gc.collect()

    # Load GTSinger + VocalSet + M4Singer soprano singing pools (fast path via pre-built CPU cache)
    gt_tr = _load_gtsinger_v1_items(args.v1_manifest, "train", max_clips=(80 if args.smoke else 0))
    gt_va = _load_gtsinger_v1_items(args.v1_manifest, "val", max_clips=(24 if args.smoke else 320))
    if args.singing_cache.is_file():
        sc = torch.load(str(args.singing_cache), map_location="cpu", weights_only=False)
        vs_tr_raw = sc.get("vocalset_train", [])
        vs_va_raw = sc.get("vocalset_val", [])
        m4_tr_raw = sc.get("m4_soprano_train", [])
        m4_va_raw = sc.get("m4_soprano_val", [])
        if args.smoke:
            vs_tr_raw, vs_va_raw, m4_tr_raw, m4_va_raw = vs_tr_raw[:40], vs_va_raw[:20], m4_tr_raw[:20], m4_va_raw[:10]
        vs_tr_items = [_unpack_singing_item_compact(x) for x in vs_tr_raw] + [_unpack_singing_item_compact(x) for x in m4_tr_raw]
        vs_va_items = [_unpack_singing_item_compact(x) for x in vs_va_raw] + [_unpack_singing_item_compact(x) for x in m4_va_raw]
        del sc
    else:
        vs_tr_idx, vs_va_idx = _index_vocalset_files(args.vocalset_root)
        rng_vs = np.random.default_rng(20261225)
        vs_tr_items = [x for e in (vs_tr_idx[:60] if args.smoke else vs_tr_idx) if (x := _load_vocalset_clip(*e, rng=rng_vs)) is not None]
        vs_va_items = [x for e in (vs_va_idx[:24] if args.smoke else vs_va_idx) if (x := _load_vocalset_clip(*e, rng=None)) is not None]
    sing_val_items = gt_va + vs_va_items
    real_all_by_uid = {**real_tr_by_uid, **real_va_by_uid}
    n_tr_expected = len(real_tr_by_uid)
    n_va_expected = len(real_va_by_uid)

    man = json.loads(Path(args.align_manifest).read_text(encoding="utf-8"))
    tr_shards = [str(s["path"]) for s in man["shards"]["train"]]
    va_shards = _select_shards_for_uids(man["shards"]["val"], va_recs_list) if args.smoke else [str(s["path"]) for s in man["shards"]["val"]]

    preloaded_tr: list[dict[str, Any]] | None = None
    if args.smoke:
        preloaded_tr = []
        seen_tr: set[str] = set()
        for sp in _select_shards_for_uids(man["shards"]["train"], tr_recs_list):
            if len(preloaded_tr) >= 160:
                break
            for r in torch.load(sp, map_location="cpu", weights_only=False):
                uid = str(r.get("utt_id", ""))
                if uid in seen_tr:
                    continue
                c_rec = real_tr_by_uid.get(uid)
                if c_rec is not None:
                    preloaded_tr.append(_attach_contract_v23(r, c_rec, stop_meta, unfreeze_fortis=unfreeze_fortis))
                    seen_tr.add(uid)
    elif not args.no_preload_ram:
        # 64 GB RAM lossless acceleration (#31): preload all matched real train records (~7-8 GB RAM) once at startup -> zero disk IO!
        from concurrent.futures import ThreadPoolExecutor
        t_pre = time.perf_counter()
        def _load_sh_matched(sp_path: str) -> list[dict[str, Any]]:
            out_s: list[dict[str, Any]] = []
            try:
                raw_s = torch.load(sp_path, map_location="cpu", weights_only=False)
            except Exception:
                return out_s
            for r in raw_s:
                c_rec = real_tr_by_uid.get(str(r.get("utt_id", "")))
                if c_rec is not None:
                    out_s.append(_attach_contract_v23(r, c_rec, stop_meta, unfreeze_fortis=unfreeze_fortis))
            return out_s
        preloaded_tr = []
        seen_tr_all: set[str] = set()
        with ThreadPoolExecutor(max_workers=6) as ex:
            for chunk in ex.map(_load_sh_matched, tr_shards):
                for item in chunk:
                    uid = item["utt_id"]
                    if uid not in seen_tr_all:
                        seen_tr_all.add(uid)
                        preloaded_tr.append(item)
        print(f"[Vox2Align-Core23] Preloaded {len(preloaded_tr)} real train utterances into RAM in {time.perf_counter() - t_pre:.1f}s (zero disk IO during training)", flush=True)

    val_eval = _load_val_joined_items(va_shards, real_va_by_uid, d2_va_waves, stop_meta, unfreeze_fortis=unfreeze_fortis)
    print(
        f"[Vox2Align-Core23] real_tr={len(real_tr_by_uid)} | d2={len(d2_tr_waves)} | "
        f"gtsinger_tr={len(gt_tr)} | vocalset_tr={len(vs_tr_items)} | val_speech={len(val_eval)} | "
        f"val_sing={len(sing_val_items)} | fortis_mode={args.fortis_mode} | device={device}",
        flush=True,
    )

    model = Vox2AlignCore23(
        vocab_size=VOCAB_SIZE, num_langs=NUM_LANGS, hidden=256, blocks=10, heads=4, conv_k=31, dropout=0.05,
        cand_ids_np=cand_ids_np, cand_mask_np=cand_mask_np, feat35_mat=feat35_mat, stop_meta=stop_meta,
    ).to(device)
    _self_check_router_v23(model.ccpal)
    model.warm_start(args.warm_start, unfreeze_fortis=unfreeze_fortis)

    def _enforce_fortis_freeze_if_needed() -> None:
        if unfreeze_fortis:
            return
        with torch.no_grad():
            for head in (model.aligner.phone_frame_head, model.aligner.phone_ctc_head):
                head.weight[FORTIS_IDS] = 0.0
                if head.weight.grad is not None:
                    head.weight.grad[FORTIS_IDS] = 0.0
                if head.bias is not None:
                    head.bias[FORTIS_IDS] = -24.0
                    if head.bias.grad is not None:
                        head.bias.grad[FORTIS_IDS] = 0.0

    # Frozen reference aligner for clean UNV6 KL anchoring (strip `aligner.` prefix if loading Core 2.2/2.3 ckpt; keep fp32 weights)
    ref_aligner = Vox2AlignM33(vocab_size=VOCAB_SIZE, num_langs=NUM_LANGS, hidden=256, blocks=10, heads=4, conv_k=31, dropout=0.0).to(device)
    ref_ck = torch.load(str(args.ref_ckpt), map_location="cpu", weights_only=False)
    ref_sd = _extract_sd(ref_ck)
    if any(k.startswith("aligner.") for k in ref_sd):
        ref_sd = {k[len("aligner."):]: v for k, v in ref_sd.items() if k.startswith("aligner.")}
    ref_aligner.load_state_dict(ref_sd, strict=True)
    ref_aligner.eval()
    ref_aligner.requires_grad_(False)

    non_fortis_idx_t = torch.tensor(NON_FORTIS_IDX, device=device, dtype=torch.long)
    fortis_idx_t = torch.tensor(FORTIS_IDS, device=device, dtype=torch.long)
    pid_to_nf_arr = np.zeros(VOCAB_SIZE, dtype=np.int64)
    for nf_p, orig_p in enumerate(NON_FORTIS_IDX):
        pid_to_nf_arr[orig_p] = nf_p
    pid_to_nf_t = torch.from_numpy(pid_to_nf_arr).to(device)
    unv6_mask_lut = torch.zeros(VOCAB_SIZE, device=device, dtype=torch.bool)
    unv6_mask_lut[list(UNV6_IDS)] = True
    pid_to_vcog_nf_arr = np.zeros(VOCAB_SIZE, dtype=np.int64)
    for u_id, vc_id in UNV6_TO_VOICED_COG.items():
        pid_to_vcog_nf_arr[u_id] = pid_to_nf_arr[vc_id]
    pid_to_vcog_nf_t = torch.from_numpy(pid_to_vcog_nf_arr).to(device)

    ac_fe = TorchAcoustic165Core2Frontend(device)
    feat35_t = torch.from_numpy(feat35_mat).to(device)

    ccpal_params = list(model.ccpal.parameters())
    ccpal_ids = {id(p) for p in ccpal_params}
    base_params = [p for p in model.parameters() if id(p) not in ccpal_ids]
    opt = torch.optim.AdamW(
        [
            {"params": base_params, "lr": args.lr, "weight_decay": 1e-4, "lr_mult": 1.0},
            {"params": ccpal_params, "lr": args.lr * 6.0, "weight_decay": 0.0, "lr_mult": 6.0},
        ],
        lr=args.lr,
        fused=(device.type == "cuda"),
    )
    ctc_fn = nn.CTCLoss(blank=BLANK_ID, zero_infinity=True)
    pos_w_bnd = torch.tensor([4.0, 5.0], device=device)

    start_step = 0
    best_score = -1e9
    best_name = ""
    last_ev: dict[str, Any] = {}
    if args.resume and Path(args.resume).is_file():
        ck_r = torch.load(str(args.resume), map_location=device, weights_only=False)
        model.load_state_dict(ck_r.get("model", ck_r), strict=True)
        if (not args.reset_opt) and ("optimizer" in ck_r):
            opt.load_state_dict(ck_r["optimizer"])
        start_step = int(ck_r.get("step", 0))
        last_ev = dict(ck_r.get("metrics") or {})

    prefetcher = Core23AlignPrefetcher(
        tr_shards, real_tr_by_uid, d2_tr_waves, gt_tr, vs_tr_items,
        model.ccpal, left_cls_lut, stop_meta,
        batch_size=(16 if args.smoke else args.batch_size),
        fine_min_frac=0.22,
        sing_frac=args.sing_frac,
        lang_drop_prob=args.lang_drop,
        splice_prob=0.12,
        unfreeze_fortis=unfreeze_fortis,
        workers=(1 if args.smoke else args.workers),
        pin_memory=(device.type == "cuda"),
        preloaded_real=preloaded_tr,
    )

    run_steps = 20 if args.smoke else int(args.steps)
    total_steps = start_step + run_steps
    t_start = time.perf_counter()
    win_metrics: dict[str, list[float]] = defaultdict(list)

    try:
        for rel_step in range(1, run_steps + 1):
            step = start_step + rel_step
            model.train()
            warm = min(1.0, rel_step / 600.0)
            lr_base = 8.0e-6 + (args.lr - 8.0e-6) * 0.5 * (1.0 + math.cos(math.pi * rel_step / run_steps)) * warm
            for pg in opt.param_groups:
                pg["lr"] = lr_base * float(pg.get("lr_mult", 1.0))
            beta_phys = min(1.0, 0.35 + 0.65 * (rel_step / max(1, min(2500, run_steps // 2))))

            b = prefetcher.next_batch()
            waves = b["waves"].to(device, non_blocking=True)
            f0 = b["f0"].to(device, non_blocking=True)
            vf0 = b["vf0"].to(device, non_blocking=True)
            vt = b["valid_t"].to(device, non_blocking=True)
            ph = b["phone_ids"].to(device, non_blocking=True)
            ph_c = b["phone_ids_clean"].to(device, non_blocking=True)
            bnd = b["bnd"].to(device, non_blocking=True)
            sp = b["speech"].to(device, non_blocking=True)
            fine_t = b["fine_t"].to(device, non_blocking=True)
            has_ph_lbl = b["has_phone_lbl"].to(device, non_blocking=True)
            d2_m = b["d2_mask"].to(device, non_blocking=True)
            is_bos = b["is_bos_t"].to(device, non_blocking=True)
            auto_ambig = b["auto_ambig_mask"].to(device, non_blocking=True)
            auto_has_ambig = b["auto_has_ambig"].to(device, non_blocking=True)
            lid = b["lang_in"].to(device, non_blocking=True)
            ltgt = b["lang_tgt"].to(device, non_blocking=True)
            in_lens = b["in_lens"].to(device, non_blocking=True)
            ctc_t = b["ctc_targets"].to(device, non_blocking=True)
            ctc_l = b["ctc_lens"].to(device, non_blocking=True)

            waves_aug = waves.clone()
            if bool((~d2_m).any()):
                waves_aug[~d2_m] = apply_input_channel_aug_torch(
                    waves[~d2_m], p_gain=0.80, gain_db_range=(-24.0, 6.0),
                    p_noise=0.18, snr_db_range=(10.0, 28.0),
                    p_clip=0.08, clip_drive_range=(1.18, 1.80),
                    p_eq=0.25, p_denoise_sim=0.06,
                )
            if bool(d2_m.any()):
                waves_aug[d2_m] = apply_input_channel_aug_torch(
                    waves[d2_m], p_gain=0.80, gain_db_range=(-24.0, 6.0),
                    p_noise=0.25, snr_db_range=(16.0, 32.0),
                    p_clip=0.05, clip_drive_range=(1.12, 1.60),
                    p_eq=0.20, p_denoise_sim=0.0,
                )

            with torch.no_grad():
                ac, _ = ac_fe(waves_aug, vt)
                p4 = compute_pitch_cues_torch(waves_aug, f0, vf0).detach().clone()

            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                out = model(ac, p4, lid, vt)

            pf_logits = out["phone_frame"].float()
            ctc_logits = out["phone_ctc"].float()
            f35_logits = out["feat35"].float()
            f32_logits = out["feat32"].float()
            vm_f = vt.float()
            w_eff = model.ccpal.effective_w()

            routed_frame_mask = torch.zeros_like(vt)
            f35_tgt = feat35_t[ph_c].clone()
            soft_ce_sum = pf_logits.sum() * 0.0
            soft_ce_cnt_t = pf_logits.sum() * 0.0
            l_router = w_eff.sum() * 0.0
            n_active_spans = int(b["sp_b"].numel())
            n_shifted_spans = 0
            ctc_t_eff, ctc_l_eff = ctc_t, ctc_l

            if n_active_spans > 0:
                sp_b_t = b["sp_b"].to(device, non_blocking=True)
                sp_s0_t = b["sp_s0"].to(device, non_blocking=True)
                sp_s1_t = b["sp_s1"].to(device, non_blocking=True)
                sp_pid_t = b["sp_pid"].to(device, non_blocking=True)
                sp_lid_t = b["sp_lid"].to(device, non_blocking=True)
                sp_lctx_t = b["sp_lctx"].to(device, non_blocking=True)
                sp_e1_t = b["sp_e1"].to(device, non_blocking=True)

                B_sz, T_sz, _ = pf_logits.shape
                cs = torch.zeros((B_sz, T_sz + 1, VOCAB_SIZE), device=device, dtype=torch.float32)
                cs[:, 1:] = torch.cumsum(pf_logits.detach(), dim=1)
                bar_z = (cs[sp_b_t, sp_s1_t] - cs[sp_b_t, sp_s0_t]) / (sp_s1_t - sp_s0_t).clamp_min(1).float().unsqueeze(-1)
                cids = model.ccpal.cand_ids[sp_pid_t, sp_lid_t, sp_lctx_t]
                cmask = model.ccpal.cand_mask[sp_pid_t, sp_lid_t, sp_lctx_t]
                # Temperature-damped warm-start logits (0.45x) so strong physical evidence breaks inertia!
                bar_z_cand = 0.45 * bar_z.gather(-1, cids.clamp_min(0))
                w_cand = w_eff[sp_pid_t, sp_lid_t, sp_lctx_t]

                q_logits = (bar_z_cand.detach() + w_cand.detach() - beta_phys * sp_e1_t).masked_fill(~cmask, -1e4)
                q = torch.softmax(q_logits, dim=-1).detach()
                expected_f35 = torch.einsum("nk,nkd->nd", q, feat35_t[cids.clamp_min(0)])

                q_phys = torch.softmax((bar_z_cand.detach() - beta_phys * sp_e1_t).masked_fill(~cmask, -1e4), dim=-1).detach()
                log_pw = torch.log_softmax((bar_z_cand.detach() + w_cand).masked_fill(~cmask, -1e4), dim=-1)
                w_l2 = (w_eff ** 2).sum() / model.ccpal.active_offdiag_count
                l_router = -(q_phys * cmask.float() * log_pw).sum() / float(n_active_spans) + 1.5e-3 * w_l2

                fsp = b["frame_span_idx"].to(device, non_blocking=True)
                routed_frame_mask = fsp >= 0
                si = fsp.clamp_min(0)
                f35_tgt = torch.where(routed_frame_mask.unsqueeze(-1), expected_f35[si], f35_tgt)
                log_pf_all = F.log_softmax(pf_logits, dim=-1)
                lp_cand = log_pf_all.gather(-1, cids[si].clamp_min(0))
                tok_ce = -(lp_cand * q[si] * cmask[si].float()).sum(dim=-1)
                rf_f = routed_frame_mask.float()
                soft_ce_sum = (tok_ce * rf_f).sum()
                soft_ce_cnt_t = rf_f.sum()

                q_top_val, q_top_idx = q.max(dim=-1)
                n_shifted_spans = int(((q_top_idx != 0) & (q_top_val >= 0.58)).sum().item())
                if n_shifted_spans > 0:
                    q_cpu = q.cpu().numpy()
                    cids_cpu = cids.cpu().numpy()
                    new_ctc_l = np.zeros(len(b["utts_spans"]), dtype=np.int64)
                    new_ctc_chunks: list[np.ndarray] = []
                    for bi, u_sp in enumerate(b["utts_spans"]):
                        seq: list[int] = []
                        prev_s = -1
                        for _, _, opid, sp_i in u_sp:
                            pid_eff = opid
                            if sp_i >= 0:
                                kb = int(np.argmax(q_cpu[sp_i]))
                                if float(q_cpu[sp_i, kb]) >= 0.58 and int(cids_cpu[sp_i, kb]) > SIL_ID:
                                    pid_eff = int(cids_cpu[sp_i, kb])
                            if pid_eff != SIL_ID and pid_eff != prev_s:
                                seq.append(pid_eff)
                            prev_s = pid_eff
                        arr_c = np.asarray(seq[: max(1, int(b["in_lens"][bi]) // 2)], dtype=np.int64)
                        new_ctc_l[bi] = len(arr_c)
                        if len(arr_c) > 0:
                            new_ctc_chunks.append(arr_c)
                    ctc_l_eff = torch.from_numpy(new_ctc_l).to(device, non_blocking=True)
                    ctc_t_eff = torch.from_numpy(np.concatenate(new_ctc_chunks) if new_ctc_chunks else np.zeros(1, dtype=np.int64)).to(device, non_blocking=True)

            non_routed = vt & (~routed_frame_mask) & (~auto_ambig) & (ph >= 0)
            ce_hard = F.cross_entropy(
                pf_logits.reshape(-1, VOCAB_SIZE), ph.reshape(-1),
                ignore_index=-100, label_smoothing=0.025, reduction="none",
            ).reshape_as(ph)
            ce_w = torch.where(fine_t, torch.full_like(vm_f, 1.30), torch.where(ph == SIL_ID, torch.full_like(vm_f, 1.20), vm_f))
            ce_w = ce_w * non_routed.float()
            l_ce = ((ce_hard * ce_w).sum() + soft_ce_sum) / (ce_w.sum() + soft_ce_cnt_t).clamp_min(1.0)

            ctc_keep = (ctc_l_eff > 0) & (~auto_has_ambig)
            if bool(ctc_keep.all()):
                l_ctc = ctc_fn(F.log_softmax(ctc_logits, dim=-1).transpose(0, 1), ctc_t_eff, in_lens, ctc_l_eff)
            elif bool(ctc_keep.any()):
                offsets = torch.cat([torch.zeros(1, device=device, dtype=torch.long), torch.cumsum(ctc_l_eff, dim=0)[:-1]])
                sel_chunks = [ctc_t_eff[int(offsets[k]) : int(offsets[k]) + int(ctc_l_eff[k])] for k in torch.nonzero(ctc_keep, as_tuple=True)[0]]
                l_ctc = ctc_fn(F.log_softmax(ctc_logits[ctc_keep], dim=-1).transpose(0, 1), torch.cat(sel_chunks), in_lens[ctc_keep], ctc_l_eff[ctc_keep])
            else:
                l_ctc = ctc_logits.sum() * 0.0

            sp_m = (vt & has_ph_lbl & (ph != SIL_ID) & (~auto_ambig)).float().unsqueeze(-1)
            l_f35 = (F.binary_cross_entropy_with_logits(f35_logits, f35_tgt, reduction="none") * sp_m).sum() / (sp_m.sum().clamp_min(1.0) * 35.0)
            l_f32 = (F.binary_cross_entropy_with_logits(f32_logits, f35_tgt[:, :, :32], reduction="none") * sp_m).sum() / (sp_m.sum().clamp_min(1.0) * 32.0)
            bnd_m = (vt & has_ph_lbl).float().unsqueeze(-1)
            l_bnd = (F.binary_cross_entropy_with_logits(out["bnd"].float(), bnd, pos_weight=pos_w_bnd, reduction="none") * bnd_m).sum() / (bnd_m.sum().clamp_min(1.0) * 2.0)

            sp_bce = F.binary_cross_entropy_with_logits(out["speech"].float(), sp, reduction="none")
            sp_w = torch.where(sp < 0.5, torch.full_like(vm_f, 1.75), vm_f) * vm_f
            l_sp = (sp_bce * sp_w).sum() / sp_w.sum().clamp_min(1.0)

            ltgt_eff = torch.where(sp < 0.5, torch.full_like(ltgt, -100), ltgt)
            l_lang = F.cross_entropy(out["lang"].float().reshape(-1, NUM_LANGS), ltgt_eff.reshape(-1), ignore_index=-100) if bool((ltgt_eff >= 0).any()) else (out["lang"].float().sum() * 0.0)

            # Safe Korean fortis hard-negative suppression on all non-Korean & silence frames
            l_fortis_neg = pf_logits.sum() * 0.0
            if unfreeze_fortis:
                neg_f_mask = vt & ((ph == SIL_ID) | ((ltgt >= 0) & (ltgt != LANG_KO)) | ((lid.unsqueeze(1) != LANG_KO) & (lid.unsqueeze(1) != LANG_AUTO_IPA)))
                if bool(neg_f_mask.any()):
                    nm = neg_f_mask.float().unsqueeze(-1)
                    pf_f = pf_logits.index_select(-1, fortis_idx_t)
                    ctc_f = ctc_logits.index_select(-1, fortis_idx_t)
                    l_fortis_neg = (
                        (F.relu(pf_f + 10.0).square() + F.relu(ctc_f + 10.0).square()) * nm
                    ).sum() / (nm.sum().clamp_min(1.0) * float(len(FORTIS_IDS)) * 2.0)

            # Dual-gated clean Core 1.0 UNV6 KL anchor
            l_kl = pf_logits.sum() * 0.0
            kl_cand_mask = vt & unv6_mask_lut[ph_c] & (~routed_frame_mask) & (~auto_ambig) & (fine_t | is_bos | (ltgt != LANG_KO))
            if bool(kl_cand_mask.any()):
                has_kl_row = kl_cand_mask.any(dim=1)
                with torch.inference_mode():
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                        ref_out = ref_aligner(ac[has_kl_row], p4[has_kl_row], lid[has_kl_row], vt[has_kl_row])
                    ref_nf = ref_out["phone_frame"].float()[..., non_fortis_idx_t]
                    p_ref_1 = F.softmax(ref_nf, dim=-1)
                stu_nf = pf_logits[has_kl_row][..., non_fortis_idx_t]
                m_row = kl_cand_mask[has_kl_row]
                ph_sel = ph_c[has_kl_row][m_row]
                p_ref_sel = p_ref_1[m_row]
                p_gt = p_ref_sel.gather(-1, pid_to_nf_t[ph_sel].unsqueeze(-1)).squeeze(-1)
                p_vd = p_ref_sel.gather(-1, pid_to_vcog_nf_t[ph_sel].unsqueeze(-1)).squeeze(-1)
                gate = (p_gt >= 0.40) & (p_vd <= 0.15)
                if bool(gate.any()):
                    T_kl = 2.0
                    l_kl = F.kl_div(
                        F.log_softmax(stu_nf[m_row][gate] / T_kl, dim=-1),
                        F.softmax(ref_nf[m_row][gate].detach() / T_kl, dim=-1),
                        reduction="batchmean",
                    ) * (T_kl * T_kl)

            loss = (
                l_ce + 0.55 * l_ctc + 0.50 * l_f35 + 0.45 * l_f32
                + 0.50 * l_bnd + 0.48 * l_sp + 0.18 * l_lang
                + 0.25 * l_router + float(args.kl_weight) * l_kl + 0.35 * l_fortis_neg
            )
            if not torch.isfinite(loss):
                opt.zero_grad(set_to_none=True)
                continue
            loss.backward()
            _enforce_fortis_freeze_if_needed()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.5)
            opt.step()
            _enforce_fortis_freeze_if_needed()

            win_metrics["loss"].append(float(loss.detach()))
            win_metrics["ce"].append(float(l_ce.detach()))
            win_metrics["ctc"].append(float(l_ctc.detach()))
            win_metrics["bnd"].append(float(l_bnd.detach()))
            win_metrics["sp"].append(float(l_sp.detach()))
            win_metrics["kl"].append(float(l_kl.detach()))
            win_metrics["router"].append(float(l_router.detach()))
            win_metrics["fortis_neg"].append(float(l_fortis_neg.detach()))
            win_metrics["shifted_spans"].append(float(n_shifted_spans))

            if rel_step % (5 if args.smoke else 50) == 0 or rel_step == run_steps:
                elapsed = max(1e-3, time.perf_counter() - t_start)
                bs_eff = 16 if args.smoke else args.batch_size
                it_per_sec = rel_step / elapsed
                sps = (rel_step * bs_eff) / elapsed
                eta_min = ((run_steps - rel_step) / max(it_per_sec, 1e-6)) / 60.0
                peak_vram_gb = round(torch.cuda.max_memory_allocated(device) / (1024**3), 2) if device.type == "cuda" else 0.0
                row: dict[str, Any] = {
                    "step": step,
                    "lr": round(lr_base, 8),
                    "it_per_sec": round(it_per_sec, 2),
                    "peak_vram_gb": peak_vram_gb,
                    "train_loss": round(float(np.mean(win_metrics["loss"])), 5),
                    "ce_loss": round(float(np.mean(win_metrics["ce"])), 5),
                    "ctc_loss": round(float(np.mean(win_metrics["ctc"])), 5),
                    "bnd_loss": round(float(np.mean(win_metrics["bnd"])), 5),
                    "sp_loss": round(float(np.mean(win_metrics["sp"])), 5),
                    "kl_loss": round(float(np.mean(win_metrics["kl"])), 5),
                    "router_loss": round(float(np.mean(win_metrics["router"])), 5),
                    "fortis_neg_loss": round(float(np.mean(win_metrics["fortis_neg"])), 5),
                    "time": time.time(),
                }
                if (not args.smoke) and (rel_step % args.eval_every == 0 or rel_step == run_steps):
                    ev = evaluate_core23_aligner(
                        model, ac_fe, val_eval, sing_val_items, feat35_t, stop_meta, left_cls_lut, device,
                        unfreeze_fortis=unfreeze_fortis,
                    )
                    row.update(ev)
                    last_ev = ev
                    vl6 = ev["va_c23_unv_stop_p"]
                    vd3 = ev["val_f2b_vd3_p_mean"]
                    score = (
                        0.22 * ev["val_acc_guided"]
                        + 0.18 * ev["val_acc_auto_ipa"]
                        + 0.14 * ev["val_sing_acc_guided"]
                        + 0.12 * ev["val_sing_440_acc"]
                        + 0.10 * vl6
                        + 0.08 * ev["val_bnd20_f1"]
                        + 0.08 * min(1.0, ev["val_jvs_g_shift_rate"] / 0.70)
                        + 0.08 * max(0.0, 1.0 - ev["val_noise_sp_fp"])
                        - 0.60 * max(0.0, 0.72 - vl6)
                        - 0.60 * max(0.0, 0.72 - vd3)
                        - 0.03 * max(0.0, ev["val_multi_mae_ms"] - 14.5)
                        - 1.50 * max(0.0, ev["val_noise_sp_fp"] - 0.005)
                        - 0.50 * float(ev["val_non_ko_fortis_fp"] > 0)
                    )
                    _atomic_torch_save(out_dir / "latest.pt", {"step": step, "model": model.state_dict(), "optimizer": opt.state_dict(), "metrics": ev})
                    fortis_clean_ok = (ev["val_non_ko_fortis_fp"] == 0) and (ev["val_sil_fortis_fp"] == 0) and (unfreeze_fortis or ev["val_ko_fortis_fp"] == 0)
                    if score > best_score and fortis_clean_ok:
                        best_score = score
                        best_name = f"vox2align_core23_s{step}_acc{ev['val_acc_guided']:.3f}_sng{ev['val_sing_acc_guided']:.3f}.pt"
                        _atomic_torch_save(out_dir / "best.pt", {"step": step, "model": model.state_dict(), "metrics": ev})
                    print(
                        f"[Vox2Align-Core23] step {step}/{total_steps} | loss={row['train_loss']:.4f} | "
                        f"acc(g/a/sng)={ev['val_acc_guided']:.3f}/{ev['val_acc_auto_ipa']:.3f}/{ev['val_sing_acc_guided']:.3f} | "
                        f"sng440/645/880={ev['val_sing_440_acc']:.3f}/{ev['val_sing_645_acc']:.3f}/{ev['val_sing_880_acc']:.3f} | "
                        f"TIMIT/multi={ev['val_timit_mae_ms']:.1f}/{ev['val_multi_mae_ms']:.1f}ms | "
                        f"jvs={ev['val_jvs_g_shift_rate']:.3f} ng_op={ev['val_coda_ng_open_shift_rate']:.3f} | "
                        f"nFP={ev['val_noise_sp_fp']:.4f} nonKO_FP={ev['val_non_ko_fortis_fp']}",
                        flush=True,
                    )
                _append_jsonl_strict(metrics_path, row)
                _write_t1_v23_progress(
                    out_dir, status="running", step=step, total_steps=total_steps, lr=lr_base,
                    samples_per_sec=sps, eta_minutes=eta_min, best_ckpt=best_name,
                    metrics=last_ev, counters={
                        "shifted_spans_avg": round(float(np.mean(win_metrics["shifted_spans"])), 2),
                        "it_per_sec": round(it_per_sec, 2),
                        "peak_vram_gb": peak_vram_gb,
                    },
                )
                win_metrics.clear()
    finally:
        prefetcher.close()
        prefetcher.preloaded_real = None
        prefetcher.preloaded_broad = None
        prefetcher.preloaded_fine = None
        preloaded_tr = None
        gc.collect()

    if not (out_dir / "best.pt").is_file():
        ev = evaluate_core23_aligner(model, ac_fe, val_eval, sing_val_items, feat35_t, stop_meta, left_cls_lut, device, unfreeze_fortis=unfreeze_fortis)
        last_ev = ev
        best_name = f"vox2align_core23_s{total_steps}.pt"
        _atomic_torch_save(out_dir / "best.pt", {"step": total_steps, "model": model.state_dict(), "metrics": ev})

    ck_b = torch.load(out_dir / "best.pt", map_location="cpu", weights_only=False)
    model.load_state_dict(ck_b["model"], strict=True)
    model.to(device)
    _enforce_fortis_freeze_if_needed()
    del opt, ref_aligner
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    relabel_out = (out_dir / "core23_t1_soft_relabels.pt") if args.smoke else Path(args.relabels_out)
    rel_info = export_soft_relabels_v23(
        model, ac_fe, real_all_by_uid, n_tr_expected, n_va_expected,
        Path(args.align_manifest), left_cls_lut, stop_meta, feat35_mat, device, relabel_out, smoke=args.smoke,
    )
    onnx_info = export_core23_onnx(model, feat35_mat, out_dir, unfreeze_fortis=unfreeze_fortis)
    best_m = dict(ck_b.get("metrics") or last_ev)
    gate_report = run_t1_v23_exit_gate(
        out_dir / "vox2align_m33_fp16s.onnx", best_m, onnx_info, gate_json,
        unfreeze_fortis=unfreeze_fortis, device=device,
    )
    summary = {"best_ckpt": best_name, "fortis_mode": args.fortis_mode, "best_metrics": best_m, "relabel_export": rel_info, "onnx": onnx_info, "gate": gate_report}
    _atomic_write_json_strict(out_dir / "summary.json", summary)
    _write_t1_v23_progress(
        out_dir, status="completed", step=total_steps, total_steps=total_steps, lr=8.0e-6,
        samples_per_sec=round((run_steps * (16 if args.smoke else args.batch_size)) / max(1e-3, time.perf_counter() - t_start), 1),
        eta_minutes=0.0, best_ckpt=best_name, metrics=best_m,
        counters={"overall_gate_pass": bool(gate_report["overall_pass"])},
    )
    assert_clean_isolation_v23()
    print(json.dumps({"overall_pass": gate_report["overall_pass"], "gates": gate_report["gates"], "onnx": onnx_info}, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
