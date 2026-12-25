"""Phase 2.1 (T3_v23, Core 2.3): High-F0 Singing + Anti-Noise/Reverb/VTLN + Place-Balanced Vox2Tract-Lite.

Strictly Drop-In ONNX compatible (`acoustic_165 + pitch_4 -> m33_norm + areas65_log1p`, 12.04M params).
Warm-starts from frozen Core 2.2 `vox2tract_m33_v22_place_r9/best.pt` and fixes every verified Core 2.2 deficit:
  1. High-F0 (>380..1200 Hz) singing inversion collapse:
     - Lane C (20%): exact physical 20..1200 Hz synthetic supervision from read-only `${VOXFIGURA_DATA_ROOT}/data/synth_wide_f0_16h`
       (5.125 h, 110 train / 10 held-out dev shards, exact `PR_Pa = PR_dPa / 10.0` unit conversion, supervising ONLY the 24 shared
       physical M27->M33 dims + clean-glottis `ASP_G <= 0.12` guard on high-F0 modal/falsetto frames).
     - Lane D (10%): real human singing (`real_1000h_shards`: `gtsinger / m4_opencpop / vocalset`, strictly excluding the 4 blind
       eval singers `gtsinger:en-alto-2`, `m4_alto_1`, `m4_bass_1`, `m4_soprano_1` & `ex04`) with periodicity-gated anti-collapse
       physical bounds on non-breathy `>350 Hz` frames (eliminating Core 2.2 `RA=0.39, ASP_G=0.226, REG=0.69` collapse while
       preserving breathy singing & vocal-tract geometry).
  2. Noise / Reverb / Telephone-EQ robustness (fixing Probe 6 `reverb_0.4s src13=0.086`, `tel dASP_G=+0.120`):
     - Clean-target anti-noise distillation: teacher `ref_student` always sees clean audio; student sees clean audio + 22% synthetic
       RIR reverb (RT60 0.12..0.45 s) + 28% colored noise (6..26 dB) + 14% telephone bandpass EQ (260-380..3100-4000 Hz) + scalar
       gain, cleanly masked to active `valid_t` so zero noise floor leaks into silence.
  3. Cross-speaker anatomical generalization (EMA vertical `JA/TTY` & LOSO 0-DOF recovery):
     - Mild training-time two-slope Fitch-Giedd VTLN augmentation (`p=0.22`, `alpha_pharynx in [0.90, 1.10]`, `alpha_oral in [0.93, 1.07]`)
       via `TorchAcoustic165Core2Frontend(..., vtln_pairs=...)`, without breaking single-head Drop-In ONNX I/O.
  4. Blind IPA-213 place balance (`硬腭`, `卷舌`, `齿/齿龈`) + `shards_m33_counterfactual_v22` integration + `T250` breathy anchor.
  5. Live dashboard telemetry (`progress.json`, `metrics/vox2tract_core23.jsonl`, `core23_status.py`), strict ONNX parity export,
     staging copy (`outputs/staging_core23/models/Vox2Tract-Lite/vox2tract_lite.onnx`), and post-training blind gate report
     (`outputs/benchmarks/t3_v23_gate_report.json`).

NEVER modifies `engine/model_bundle/models/`, NEVER writes to `${VOXFIGURA_DATA_ROOT}`.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import copy
import json
import math
import os
from pathlib import Path
import queue
import random
import re
import shutil
import subprocess
import sys

# VoxFigura-Core-Training self-contained path bootstrap
from voxfigura_train.config import bootstrap_paths as _vf_bootstrap_paths
_vf_bootstrap_paths()
import threading
import time
from typing import Any

import numpy as np
from scipy.signal import resample_poly
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent
REPO_ROOT = ROOT.parents[1]
TT3_SRC = Path(__file__).resolve().parents[1]
ENGINE_DIR = REPO_ROOT / "engine"
M42_DIR = ROOT / "__unused_m42__"
ONNX_TOOLS = ROOT / "__unused_onnx_tools__"
# Insert TT3_SRC last (so it stays at sys.path[0]) and bind `tt3.models` before importing `train_m33_inverter`
for p in (str(ONNX_TOOLS), str(M42_DIR), str(ENGINE_DIR), str(ROOT), str(TT3_SRC)):
    if Path(p).is_dir():
        while p in sys.path:
            sys.path.remove(p)
        sys.path.insert(0, p)

import torch.nn as nn  # noqa: E402
import tt3.models  # noqa: E402  # bind tt3.models from read-only ${VOXFIGURA_DATA_ROOT}/src
from generate_stage3_flywheel_v2 import _extract_speaker_aliases  # noqa: E402
from input_robustness import apply_input_channel_aug_torch  # noqa: E402
from m33_contract import M33_INDEX as IDX, M33_MAX, M33_MIN, denormalize_m33, normalize_m33  # noqa: E402
from prep_core21_clean_cache import FORTIS_PAIR_SYMS, _classify_vocab_meta_v21  # noqa: E402
from prep_core2_strict_cache import (  # noqa: E402
    BIT_ASPIRATION,
    BIT_CLOSURE,
    BIT_UNCLOSED_STOP,
    _is_forbidden_external,
    _load_ucla_heldout_speakers,
)
from train_m33_inverter import HOP, NEUTRAL_NORM_33, SPARSE_IDXS, read_shard_clips  # noqa: E402
from train_m33_inverter_core2 import (  # noqa: E402
    AREA_PROXY_CKPT,
    CORPUS_ROOT,
    DEFAULT_FLYWHEEL_V2,
    JD2_ANAT4,
    MANIFEST_PATH,
    OUTPUTS_DIR,
    MaskedGroupNorm,
    TorchAcoustic165Core2Frontend,
    _atomic_torch_save,
    _collect_d1_d2_split_shards,
    _collate_t3_batch,
    _read_d1_or_d2_shard,
    _read_flywheel_v2_shard,
    compute_place_ranking_loss_fp32,
    normalize_anat4,
)
from train_m33_stage5_student import BrowserLightM33Student  # noqa: E402
from train_tract2area_m33 import Tract2AreaProxyM33  # noqa: E402
from vox2align_m33_vocab import ALIGN_M33_VOCAB, LANG_JA, LANG_SING_EN, LANG_SING_ZH, SIL_ID, VOCAB_SIZE, build_vocab_feat32_matrix  # noqa: E402
from wide_f0_frontend import compute_pitch_cues_torch  # noqa: E402

ALIGN_MANIFEST = CORPUS_ROOT / "vox2align_m33_shards_v2_strict" / "manifest_align_m33.json"
REAL_CONTRACT_CACHE = CORPUS_ROOT / "core21_clean_cache" / "core2_real_contract_cache.pt"
D2_MANIFEST = CORPUS_ROOT / "shards_m33_counterfactual_v2" / "manifest_counterfactual.json"
REAL_MAX_FRAMES = 150

PLACE_NONE, PLACE_LABIAL, PLACE_CORONAL, PLACE_RETROFLEX, PLACE_PALATAL, PLACE_VELAR, PLACE_UVULAR, PLACE_LABIOVELAR = range(8)
PLACE_NAMES = ("none", "labial", "coronal", "retroflex", "palatal", "velar", "uvular", "labiovelar")
MANNER_NONE, MANNER_STOP, MANNER_FRIC, MANNER_NASAL, MANNER_APPROX, MANNER_NASAL_CODA = range(6)

_DOUBLE_ART_SYMS = frozenset(("kp", "ɡb", "ŋm"))
_APPROX_SKIP_SYMS = frozenset(("ɰ̃",))
_VELAR_APPROX_SYMS = frozenset(("ɰ", "ʟ"))
_LABIOVELAR_APPROX_SYMS = frozenset(("w", "ɰᵝ"))
_PALATAL_APPROX_SYMS = frozenset(("j", "ɥ", "ʎ"))
_RETROFLEX_APPROX_SYMS = frozenset(("ɽ", "ɻ", "ɭ"))
_CORONAL_ALVPAL_SYMS = frozenset(("tɕ", "tɕʰ", "dʑ", "ɕ", "ʑ", "ɕʰ"))
_RETROFLEX_SYMS = frozenset(("ʈ", "ʈʰ", "ɖ", "ɳ", "ʂ", "ʐ", "tʂ", "tʂʰ", "dʐ", "ʈʂ", "ʈʂʰ"))
_PALATAL_SYMS = frozenset(("c", "cʰ", "ɟ", "ɲ", "ç", "ʝ"))
_VELAR_SYMS = frozenset(("k", "kʰ", "ɡ", "ɡʰ", "ŋ", "x", "ɣ", "k̚", "ɡ̚", "ɡ̥", "kʲ", "ɡʲ", "kʲʰ", "kʷ", "ɡʷ", "ŋʷ", "ŋ̊", "kx"))
_UVULAR_SYMS = frozenset(("q", "qʰ", "ɢ", "ɴ", "χ", "ʁ", "qʷ", "χʷ"))
_BLIND_FORBIDDEN_SUBSTRS = (
    "gtsinger", "vocalset", "m4singer", "m4_opencpop", "opencpop",
    "usctimit", "usc_timit", "usc_mri", "timit_ema", "reference_library",
    "user_ref_ipa", "user_ref", "demo_zh_spka", "demo_zh_spkb", "demo_en",
    "miao:f1", "gujarati:f10", "gujarati:m1",
)
_KO_HELDOUT_RE = re.compile(r"(?:^|[:_])s(?:3[7-9]|40)(?:$|[:_])", re.IGNORECASE)
_JVS_HELDOUT_RE = re.compile(r"jvs(?:08[6-9]|09\d|100)", re.IGNORECASE)
_EX04_HELDOUT_RE = re.compile(r"(?:^|[:_])ex04(?:$|[:_])", re.IGNORECASE)
_WEBEDIT_HELDOUT_RE = re.compile(r"(?:^|[:_])webedit_(?:f11|m04)(?:$|[:_])", re.IGNORECASE)


def _atomic_write_json_strict(path: Path, obj: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False)
    tmp = path.parent / f".{path.name}.{os.getpid()}.tmp"
    try:
        tmp.write_text(text, encoding="utf-8")
        for attempt in range(16):
            try:
                os.replace(tmp, path)
                return
            except OSError:
                time.sleep(0.05)
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            tmp.unlink(missing_ok=True)


def _append_jsonl_strict(path: Path, row: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")


class _BrowserStudentMasked(BrowserLightM33Student):
    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        for blk in self.blocks:
            blk.conv.bn = MaskedGroupNorm(8, blk.conv.dw.in_channels)

    def forward(self, acoustic_165: torch.Tensor, pitch_4: torch.Tensor, valid_mask: torch.Tensor | None = None, return_h: bool = False) -> tuple[torch.Tensor, ...]:
        x = torch.cat([acoustic_165, pitch_4], dim=-1).transpose(1, 2)
        vm_f = valid_mask.unsqueeze(-1).to(x.dtype) if valid_mask is not None else None
        vm_c = valid_mask.unsqueeze(1).to(x.dtype) if valid_mask is not None else None
        x = self.stem[1](self.stem[0](x))
        if vm_c is not None:
            x = x * vm_c
        x = self.stem[3](self.stem[2](x))
        if vm_c is not None:
            x = x * vm_c
        x = self.stem_norm(x.transpose(1, 2))
        if vm_f is not None:
            x = x * vm_f
        try:
            for blk in self.blocks:
                if isinstance(blk.conv.bn, MaskedGroupNorm):
                    blk.conv.bn._active_mask = valid_mask
                x = blk(x, valid_mask=valid_mask)
                if isinstance(blk.conv.bn, MaskedGroupNorm):
                    blk.conv.bn._active_mask = None
        finally:
            for blk in self.blocks:
                if isinstance(blk.conv.bn, MaskedGroupNorm):
                    blk.conv.bn._active_mask = None
        for ref in self.refine:
            x = ref(x)
            if vm_f is not None:
                x = x * vm_f
        h = self.out_norm(x)
        ctrl = self.control_head(h)
        areas = self.area_head(h)
        if valid_mask is not None:
            m = valid_mask.unsqueeze(-1).to(h.dtype)
            ctrl, areas, h_ret = ctrl * m, areas * m, h * m
        else:
            h_ret = h
        return (ctrl, areas, h_ret) if return_h else (ctrl, areas)


class _Core23OnnxWrapper(nn.Module):
    def __init__(self, m: _BrowserStudentMasked) -> None:
        super().__init__()
        self.m = m

    def forward(self, acoustic_165: torch.Tensor, pitch_4: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return self.m(acoustic_165, pitch_4, valid_mask=None)


def _build_consonant_luts() -> dict[str, Any]:
    f32 = build_vocab_feat32_matrix()
    meta = _classify_vocab_meta_v21(f32)
    sym2id = {s: i for i, s in enumerate(ALIGN_M33_VOCAB)}
    fortis_lut = np.arange(256, dtype=np.uint8)
    fortis_ids: set[int] = set()
    for fort_s, plain_s in FORTIS_PAIR_SYMS:
        fortis_lut[sym2id[fort_s]] = np.uint8(sym2id[plain_s])
        fortis_ids.add(sym2id[fort_s])
    place_lut = np.zeros(256, dtype=np.uint8)
    manner_lut = np.zeros(256, dtype=np.uint8)
    oral_obs_lut = np.zeros(256, dtype=np.bool_)
    is_vowel_lut = np.zeros(256, dtype=np.bool_)
    velar_vfric_lut = np.zeros(256, dtype=np.bool_)
    bal_w_lut = np.ones(256, dtype=np.float32)
    for pid in range(VOCAB_SIZE):
        sym, f, m = ALIGN_M33_VOCAB[pid], f32[pid], meta[pid]
        if sym in _VELAR_APPROX_SYMS:
            place_lut[pid], manner_lut[pid], bal_w_lut[pid] = PLACE_VELAR, MANNER_APPROX, (1.80 if sym == "ɰ" else 1.20)
            continue
        if sym in _LABIOVELAR_APPROX_SYMS:
            place_lut[pid], manner_lut[pid], bal_w_lut[pid] = PLACE_LABIOVELAR, MANNER_APPROX, 0.85
            continue
        if sym in _PALATAL_APPROX_SYMS:
            place_lut[pid], manner_lut[pid], bal_w_lut[pid] = PLACE_PALATAL, MANNER_APPROX, 1.65
            continue
        if sym in _RETROFLEX_APPROX_SYMS:
            place_lut[pid], manner_lut[pid], bal_w_lut[pid] = PLACE_RETROFLEX, MANNER_APPROX, 1.85
            continue
        if m["is_vowel"]:
            is_vowel_lut[pid] = True
            continue
        is_fric = (not m["is_sil"]) and (not m["is_vowel"]) and (float(f[11]) >= 0.5) and (not m["is_stop"])
        if m["is_sil"] or sym in _DOUBLE_ART_SYMS or sym in _APPROX_SKIP_SYMS or ("\u0348" in sym) or not (m["is_stop"] or is_fric or m["is_nasal"]):
            continue
        if sym in _UVULAR_SYMS: plc = PLACE_UVULAR
        elif sym in _VELAR_SYMS: plc = PLACE_VELAR
        elif sym in _PALATAL_SYMS: plc = PLACE_PALATAL
        elif sym in _RETROFLEX_SYMS: plc = PLACE_RETROFLEX
        elif sym in _CORONAL_ALVPAL_SYMS: plc = PLACE_CORONAL
        elif float(f[3]) >= 0.5: plc = PLACE_LABIAL
        elif float(f[5]) >= 0.5: plc = PLACE_CORONAL
        elif float(f[24]) >= 0.5: plc = PLACE_UVULAR
        elif float(f[8]) >= 0.5: plc = PLACE_VELAR
        elif float(f[7]) >= 0.5: plc = PLACE_PALATAL
        else: continue
        man = MANNER_STOP if m["is_stop"] else (MANNER_NASAL if m["is_nasal"] else MANNER_FRIC)
        place_lut[pid], manner_lut[pid] = np.uint8(plc), np.uint8(man)
        oral_obs_lut[pid] = (man in (MANNER_STOP, MANNER_FRIC)) and (not m["is_nasal_release"])
        if sym == "ŋ̊": bal_w_lut[pid] = 4.5
        elif sym == "ɣ": bal_w_lut[pid] = 4.2; velar_vfric_lut[pid] = True
        elif plc == PLACE_VELAR and man == MANNER_NASAL: bal_w_lut[pid] = 3.6
        elif plc == PLACE_PALATAL: bal_w_lut[pid] = 3.2
        elif plc == PLACE_RETROFLEX: bal_w_lut[pid] = 2.8
        elif plc == PLACE_VELAR: bal_w_lut[pid] = 2.25
        elif plc == PLACE_UVULAR: bal_w_lut[pid] = 2.1
        elif plc == PLACE_CORONAL: bal_w_lut[pid] = 1.30
        elif plc == PLACE_LABIAL: bal_w_lut[pid] = 1.25
    return {
        "place": place_lut, "manner": manner_lut, "oral_obs": oral_obs_lut, "is_vowel": is_vowel_lut,
        "velar_vfric": velar_vfric_lut, "bal_w": bal_w_lut, "fortis_lut": fortis_lut, "fortis_ids": fortis_ids,
        "ja_velar_g_ids": frozenset(i for i in (sym2id.get("ɡ", -1), sym2id.get("ɡʲ", -1)) if i > SIL_ID),
        "velar_approx_ids": np.asarray([i for i in (sym2id.get("ɰ", -1), sym2id.get("ʟ", -1)) if i > SIL_ID], dtype=np.uint8),
    }


def _passes_core22_leakage_guard(uid: str, src: str, spk: str, lang_id: int, *, split_name: str, ucla_heldout: set[str]) -> bool:
    src_l, spk_low, u_low = src.strip().lower(), spk.strip().lower(), uid.strip().lower()
    spk_stripped = re.sub(r"^(?:ucla_voice|ucla):", "", spk_low)
    if src_l == "voxangeles" or "voxangeles" in u_low or ("sing" in src_l) or lang_id in (LANG_SING_ZH, LANG_SING_EN):
        return False
    if _is_forbidden_external(src_l, spk, uid, ucla_heldout) or any(tok in src_l or tok in u_low or tok in spk_low for tok in _BLIND_FORBIDDEN_SUBSTRS):
        return False
    if split_name == "train":
        if (spk_low in ucla_heldout) or (spk_stripped in ucla_heldout) or bool(_KO_HELDOUT_RE.search(f"{spk}_{uid}")) or bool(_JVS_HELDOUT_RE.search(f"{spk}_{uid}")) or bool(_EX04_HELDOUT_RE.search(f"{spk}_{uid}")) or bool(_WEBEDIT_HELDOUT_RE.search(f"{spk}_{uid}")) or ("timit_test" in src_l or "timit_test" in u_low):
            return False
    return True


def _check_and_sanitize_shard_record(rec: dict[str, Any], *, split_name: str, ucla_heldout: set[str], fortis_lut: np.ndarray, fortis_ids: set[int]) -> tuple[bool, np.ndarray | None]:
    if not _passes_core22_leakage_guard(str(rec.get("utt_id", "")), str(rec.get("source", "")), str(rec.get("spk_id", "")), int(rec.get("lang_id", 0)), split_name=split_name, ucla_heldout=ucla_heldout):
        return False, None
    T = min(int(rec["n_frames"]), len(rec["phone_ids"]), len(rec["wav_i16"]) // HOP)
    if T < 8:
        return False, None
    return True, fortis_lut[np.asarray(rec["phone_ids"][:T], dtype=np.uint8)]


def _build_active_consonant_masks(top_pids: np.ndarray, subphase: np.ndarray, lang_id: int, is_fine: bool, is_ucla_vowel_only: bool, luts: dict[str, Any], *, crop_s0: int = 0):
    T = len(top_pids)
    p_lut, m_lut, o_lut, bw_lut, v_lut, vvf_lut, ja_velar_g_ids = luts["place"], luts["manner"], luts["oral_obs"], luts["bal_w"], luts["is_vowel"], luts["velar_vfric"], luts["ja_velar_g_ids"]
    place_tgt, manner_tgt = np.zeros(T, dtype=np.uint8), np.zeros(T, dtype=np.uint8)
    oral_obs_m, vowel_m = np.zeros(T, dtype=bool), v_lut[top_pids]
    frame_w = np.zeros(T, dtype=np.float32)
    cons_guard_m, velar_vfric_m = np.zeros(T, dtype=bool), np.zeros(T, dtype=bool)
    if is_ucla_vowel_only:
        return place_tgt, manner_tgt, oral_obs_m, vowel_m, frame_w, place_tgt > 0, cons_guard_m, velar_vfric_m
    fine_scale = 1.0 if is_fine else 0.80
    s0 = 0
    for ti in range(1, T + 1):
        if ti == T or int(top_pids[ti]) != int(top_pids[s0]):
            pid, span = int(top_pids[s0]), ti - s0
            plc, man = int(p_lut[pid]), int(m_lut[pid])
            if pid > SIL_ID and pid < VOCAB_SIZE and span >= 2 and plc > PLACE_NONE and man > MANNER_NONE:
                left_pid = int(top_pids[s0 - 1]) if s0 > 0 else 0
                right_pid = int(top_pids[ti]) if ti < T else 0
                is_post_sil = (s0 == 0 and crop_s0 == 0) or (s0 > 0 and left_pid == SIL_ID)
                cons_guard_m[s0] = cons_guard_m[ti - 1] = True
                if is_post_sil and s0 > 0:
                    for g_i in range(max(0, s0 - 2), s0):
                        if int(top_pids[g_i]) == SIL_ID:
                            cons_guard_m[g_i] = True
                is_ja_iv_g = (lang_id == LANG_JA and pid in ja_velar_g_ids and s0 > 0 and ti < T and (bool(v_lut[left_pid]) or int(m_lut[left_pid]) == MANNER_NASAL) and bool(v_lut[right_pid]))
                is_coda_nasal = (man == MANNER_NASAL and s0 > 0 and bool(v_lut[left_pid]) and (ti == T or not bool(v_lut[right_pid])))
                act_idxs: list[int] = []
                if is_ja_iv_g or man == MANNER_APPROX:
                    act_idxs = (list(range(s0, ti - 1)) if span >= 3 else [s0]) if (is_post_sil and not is_ja_iv_g and plc in (PLACE_VELAR, PLACE_LABIOVELAR, PLACE_UVULAR)) else (list(range(s0 + 1, ti - 1)) if span >= 4 else [s0 + span // 2])
                elif man == MANNER_STOP:
                    ok_f = [t_i for t_i in range(s0, ti) if (int(subphase[t_i]) & (BIT_UNCLOSED_STOP | BIT_ASPIRATION)) == 0]
                    cl_f = [t_i for t_i in ok_f if (int(subphase[t_i]) & BIT_CLOSURE) != 0]
                    if cl_f: act_idxs = cl_f
                    elif ok_f and (s0 > 0 or crop_s0 == 0):
                        lo = s0 if (is_post_sil and plc in (PLACE_VELAR, PLACE_LABIOVELAR, PLACE_UVULAR)) else (s0 + (1 if span >= 5 else 0))
                        hi = ti - (1 if span >= 3 else 0)
                        pool = [t_i for t_i in ok_f if lo <= t_i < hi] or ok_f
                        act_idxs = pool[: max(1, int(math.ceil(0.60 * len(pool))))]
                else:
                    act_idxs = (list(range(s0, ti - 1)) if span >= 3 else [s0]) if (is_post_sil and plc in (PLACE_VELAR, PLACE_LABIOVELAR, PLACE_UVULAR)) else (list(range(s0 + 1, ti - 1)) if span >= 4 else [s0 + span // 2])
                if act_idxs:
                    ia = np.asarray(act_idxs, dtype=np.int64)
                    place_tgt[ia] = np.uint8(plc)
                    if is_ja_iv_g or man == MANNER_APPROX:
                        manner_tgt[ia] = np.uint8(MANNER_NONE)
                    else:
                        manner_tgt[ia] = np.uint8(MANNER_NASAL_CODA if is_coda_nasal else man)
                        if o_lut[pid]: oral_obs_m[ia] = True
                    frame_w[ia] = float(bw_lut[pid]) * fine_scale * (1.35 if (is_post_sil and plc in (PLACE_VELAR, PLACE_LABIOVELAR)) else 1.0)
                    if bool(vvf_lut[pid]): velar_vfric_m[ia] = True
            s0 = ti
    active_m = place_tgt > 0
    cons_guard_m &= (~active_m) & (~vowel_m)
    return place_tgt, manner_tgt, oral_obs_m, vowel_m, frame_w, active_m, cons_guard_m, velar_vfric_m


def _collate_real_batch(items: list[dict[str, Any]], luts: dict[str, Any], rng: np.random.Generator | None, max_frames: int = REAL_MAX_FRAMES) -> dict[str, np.ndarray]:
    B = len(items)
    crops = []
    T_max = 1
    for it in items:
        T = min(len(it["pids"]), len(it["wav_i16"]) // HOP)
        if T <= max_frames: s0, s1 = 0, T
        elif rng is not None: s0 = int(rng.integers(0, T - max_frames + 1)); s1 = s0 + max_frames
        else: s0 = (T - max_frames) // 2; s1 = s0 + max_frames
        crops.append((it, s0, s1))
        T_max = max(T_max, s1 - s0)
    waves = np.zeros((B, T_max * HOP), dtype=np.float32)
    f0 = np.full((B, T_max), 125.0, dtype=np.float32)
    vf0, vt = np.zeros((B, T_max), dtype=bool), np.zeros((B, T_max), dtype=bool)
    place_tgt, manner_tgt = np.zeros((B, T_max), dtype=np.uint8), np.zeros((B, T_max), dtype=np.uint8)
    oral_obs_m, vowel_m, sil_m, cons_place_m, active_m, cons_guard_m, velar_vfric_m = [np.zeros((B, T_max), dtype=bool) for _ in range(7)]
    frame_w = np.zeros((B, T_max), dtype=np.float32)
    inv_s = np.float32(1.0 / 32767.0)
    for bi, (it, s0, s1) in enumerate(crops):
        t = s1 - s0
        waves[bi, : t * HOP] = it["wav_i16"][s0 * HOP : s1 * HOP].astype(np.float32) * inv_s
        fq = it["f0_q16"][s0:s1].astype(np.float32) / 16.0
        v_a = fq > 19.0
        f0[bi, :t], vf0[bi, :t], vt[bi, :t] = np.where(v_a, fq, 125.0), v_a, True
        pt, mt, om, vm, fw, am, cgm, vvfm = _build_active_consonant_masks(it["pids"][s0:s1], it["subphase"][s0:s1], int(it["lang_id"]), bool(it["is_fine"]), bool(it.get("is_ucla_vowel_only", False)), luts, crop_s0=s0)
        place_tgt[bi, :t], manner_tgt[bi, :t], oral_obs_m[bi, :t], vowel_m[bi, :t] = pt, mt, om, vm
        sil_m[bi, :t] = it["pids"][s0:s1] == SIL_ID
        if not bool(it.get("is_ucla_vowel_only", False)): cons_place_m[bi, :t] = luts["place"][it["pids"][s0:s1]] > PLACE_NONE
        frame_w[bi, :t], active_m[bi, :t], cons_guard_m[bi, :t], velar_vfric_m[bi, :t] = fw, am, cgm, vvfm
    return {"waves": waves, "f0": f0, "vf0": vf0, "valid_t": vt, "place_tgt": place_tgt, "manner_tgt": manner_tgt, "oral_obs_m": oral_obs_m, "vowel_m": vowel_m, "sil_m": sil_m, "cons_place_m": cons_place_m, "active_m": active_m, "cons_guard_m": cons_guard_m, "velar_vfric_m": velar_vfric_m, "frame_w": frame_w}


class _DirectStrictShardStreamer:
    def __init__(self, shard_paths: list[Path], clean_tr_meta: dict[str, dict[str, Any]], ucla_heldout: set[str], luts: dict[str, Any], *, batch_size: int = 32, workers: int = 2, seed: int = 20261225) -> None:
        self.shard_paths, self.clean_tr_meta, self.ucla_heldout, self.luts = list(shard_paths), clean_tr_meta, set(ucla_heldout), luts
        self.batch_size, self.seed = int(batch_size), int(seed)
        self.q: queue.Queue[dict[str, Any]] = queue.Queue(maxsize=12)
        self.stop_ev = threading.Event()
        self.threads = [threading.Thread(target=self._worker, args=(wi, workers), daemon=True) for wi in range(workers)]
        for t in self.threads: t.start()

    def _worker(self, wi: int, nw: int) -> None:
        rng = np.random.default_rng(self.seed + wi * 7919)
        my_shards = self.shard_paths[wi::nw] if len(self.shard_paths) >= nw else list(self.shard_paths)
        buf, s_order, sp_idx = [], list(my_shards), 0
        rng.shuffle(s_order)
        while not self.stop_ev.is_set():
            while len(buf) < self.batch_size * 8 and not self.stop_ev.is_set():
                if sp_idx >= len(s_order): rng.shuffle(s_order); sp_idx = 0
                sh_p = s_order[sp_idx]; sp_idx += 1
                try: recs = torch.load(str(sh_p), map_location="cpu", weights_only=False)
                except Exception: continue
                matched = []
                for r in recs:
                    me = self.clean_tr_meta.get(str(r.get("utt_id", "")).strip())
                    if me is None: continue
                    ok, _ = _check_and_sanitize_shard_record(r, split_name="train", ucla_heldout=self.ucla_heldout, fortis_lut=self.luts["fortis_lut"], fortis_ids=self.luts["fortis_ids"])
                    if not ok: continue
                    T = min(int(me["n_frames"]), len(r["wav_i16"]) // HOP, len(r["f0_q16"]))
                    if T < 8: continue
                    matched.append({"wav_i16": r["wav_i16"][: T * HOP], "f0_q16": r["f0_q16"][:T], "pids": me["top_pids"][:T], "subphase": me["subphase"][:T], "lang_id": int(r.get("lang_id", me.get("lang_id", 0))), "is_fine": bool(me["is_fine"]), "is_ucla_vowel_only": bool(me.get("is_ucla_vowel_only", False))})
                if matched:
                    perm = rng.permutation(len(matched))[: max(8, self.batch_size * 2)]
                    buf.extend(matched[int(i)] for i in perm)
                    if len(buf) > self.batch_size * 16:
                        buf = [buf[int(i)] for i in rng.permutation(len(buf))[: self.batch_size * 12]]
            if len(buf) < self.batch_size: continue
            pick = rng.permutation(len(buf))[: self.batch_size]
            ps = set(int(i) for i in pick)
            pack = _collate_real_batch([buf[int(i)] for i in pick], self.luts, rng)
            buf = [b for idx, b in enumerate(buf) if idx not in ps]
            while not self.stop_ev.is_set():
                try: self.q.put(pack, timeout=0.5); break
                except queue.Full: continue

    def next_batch(self) -> dict[str, np.ndarray]: return self.q.get(timeout=60.0)
    def close(self) -> None: self.stop_ev.set()


class _Core22PhysPrefetcher:
    def __init__(self, d1_shards: list[Path], d2_entries: list[tuple[Path, list[int] | None]], legacy_shards: list[dict[str, Any]], fly_shards: list[dict[str, Any]], *, d2_v23_shards: list[Path] | None = None, batch_size: int = 32, workers: int = 3, seed: int = 20261223) -> None:
        self.d1_shards, self.d2_entries, self.fly_shards = list(d1_shards), list(d2_entries), list(fly_shards)
        self.d2_v23_shards = list(d2_v23_shards or [])
        self.by_leg_fam: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for s in legacy_shards: self.by_leg_fam[s["source_family"]].append(s)
        leg_raw = {"m33_g2019_shim_50h": 0.34, "m36_g2019_primary": 0.38, "m36_matched_pair": 0.04, "m27_g2025_180h": 0.12, "m33_narrow_ipa_trill": 0.14}
        self.leg_fams = [k for k in leg_raw if self.by_leg_fam.get(k)]
        ws_l = np.array([leg_raw[k] for k in self.leg_fams], dtype=np.float64)
        self.leg_probs = ws_l / ws_l.sum() if ws_l.sum() > 0 else np.array([])
        has_v23 = len(self.d2_v23_shards) > 0
        pdefs = [
            ("d1", (0.16 if has_v23 else 0.25) if self.d1_shards else 0.0),
            ("d2", (0.12 if has_v23 else 0.18) if self.d2_entries else 0.0),
            ("d2_v23", 0.34 if has_v23 else 0.0),
            ("leg", (0.14 if has_v23 else 0.20) if self.leg_fams else 0.0),
            ("d3", (0.24 if has_v23 else 0.37) if self.fly_shards else 0.0),
        ]
        self.pools = [k for k, w in pdefs if w > 0.0]
        pw = np.array([w for _, w in pdefs if w > 0.0], dtype=np.float64); self.pool_probs = pw / pw.sum()
        self.batch_size, self.seed = int(batch_size), int(seed)
        self.q: queue.Queue[dict[str, Any]] = queue.Queue(maxsize=16)
        self.stop_ev = threading.Event()
        self.threads = [threading.Thread(target=self._worker, args=(wi,), daemon=True) for wi in range(workers)]
        for t in self.threads: t.start()

    def _worker(self, wi: int) -> None:
        rng = np.random.default_rng(self.seed + wi * 9973)
        pool_bufs: dict[str, list[dict[str, Any]]] = {k: [] for k in self.pools}
        jd2_norm = normalize_anat4(JD2_ANAT4)
        while not self.stop_ev.is_set():
            batch_clips: list[dict[str, Any]] = []
            drawn = rng.choice(self.pools, size=self.batch_size, p=self.pool_probs)
            for k in self.pools:
                cnt = int(np.sum(drawn == k))
                if cnt <= 0: continue
                att = 0
                while len(pool_bufs[k]) < cnt and att < 16 and not self.stop_ev.is_set():
                    att += 1
                    try:
                        if k == "d1": clips = _read_d1_or_d2_shard(self.d1_shards[int(rng.integers(len(self.d1_shards)))], is_d2=False)
                        elif k == "d2_v23":
                            clips = _read_d1_or_d2_shard(self.d2_v23_shards[int(rng.integers(len(self.d2_v23_shards)))], is_d2=True)
                        elif k == "d2":
                            sh, ki = self.d2_entries[int(rng.integers(len(self.d2_entries)))]
                            clips = _read_d1_or_d2_shard(sh, is_d2=True)
                            if ki is not None: clips = [clips[x] for x in ki if x < len(clips)]
                        elif k == "d3": clips = _read_flywheel_v2_shard(self.fly_shards[int(rng.integers(len(self.fly_shards)))])
                        else:
                            fam = self.leg_fams[int(rng.choice(len(self.leg_fams), p=self.leg_probs))]
                            sh = self.by_leg_fam[fam][int(rng.integers(len(self.by_leg_fam[fam])))]
                            clips = read_shard_clips(sh, rng, max_clips=None)
                            for c in clips: c.update({"is_dpdfnet": False, "has_anatomy_gt": False, "anat4_norm": jd2_norm, "anat_weight": 0.0, "quad_gid": 0})
                        if clips:
                            pool_bufs[k].extend(clips[int(i)] for i in rng.permutation(len(clips)))
                            if len(pool_bufs[k]) > 256: pool_bufs[k] = pool_bufs[k][:256]
                    except Exception: continue
                take = min(cnt, len(pool_bufs[k]))
                if take > 0: batch_clips.extend(pool_bufs[k][:take]); del pool_bufs[k][:take]
            if not batch_clips: continue
            pack = _collate_t3_batch(batch_clips, rng, training=True)
            while not self.stop_ev.is_set():
                try: self.q.put(pack, timeout=0.5); break
                except queue.Full: continue

    def next_batch(self) -> dict[str, np.ndarray]: return self.q.get(timeout=60.0)
    def close(self) -> None: self.stop_ev.set()


def _compute_core22_phys_split_losses(pred_ctrl, pred_area, target_ctrl, ctrl_mask, valid_t, target_area, area_mask, quad_gid):
    device = pred_ctrl.device
    neutral_t = torch.from_numpy(NEUTRAL_NORM_33).to(device)
    point = F.smooth_l1_loss(pred_ctrl, target_ctrl, beta=0.1, reduction="none")
    weights = torch.ones(33, device=device, dtype=point.dtype)
    freq = (((target_ctrl - neutral_t).abs() > 0.02) & ctrl_mask).sum(dim=(0, 1)).float() / ctrl_mask.sum(dim=(0, 1)).clamp_min(1).float()
    weights[SPARSE_IDXS] = (1.0 / (freq[SPARSE_IDXS] + 0.04).sqrt()).clamp(1.0, 2.0)
    src_idx = torch.tensor([IDX["DP"], IDX["SHIM"]], device=device, dtype=torch.long)
    w_tr = ctrl_mask[..., :20].float() * weights[:20].view(1, 1, 20)
    # Boost active native LH (dim 19) frames (e.g., D2_v23 Family 11 triads {-0.8, 0, +0.8}) for sharp LH correlation!
    lh_active = (target_ctrl[..., IDX["LH"]] - neutral_t[IDX["LH"]]).abs() > 0.08
    if bool(lh_active.any()):
        w_tr = w_tr.clone()
        w_tr[..., IDX["LH"]] = torch.where(lh_active, w_tr[..., IDX["LH"]] * 3.0, w_tr[..., IDX["LH"]])
    loss_main_tr = (point[..., :20] * w_tr).sum() / w_tr.sum().clamp_min(1.0)
    w_src = ctrl_mask.index_select(-1, src_idx).float() * weights.index_select(0, src_idx).view(1, 1, 2)
    loss_main_src = (point.index_select(-1, src_idx) * w_src).sum() / w_src.sum().clamp_min(1.0)
    loss_area = (F.smooth_l1_loss(pred_area, target_area, beta=0.1, reduction="none") * area_mask.unsqueeze(-1).float()).sum() / (area_mask.float().sum().clamp_min(1.0) * 65.0) if area_mask.any() else point.new_zeros(())
    m1 = ctrl_mask[:, 1:] & ctrl_mask[:, :-1]
    loss_vel_tr = (F.smooth_l1_loss(pred_ctrl[:, 1:, :20] - pred_ctrl[:, :-1, :20], target_ctrl[:, 1:, :20] - target_ctrl[:, :-1, :20], beta=0.05, reduction="none") * m1[..., :20].float()).sum() / m1[..., :20].float().sum().clamp_min(1.0) if m1[..., :20].any() else point.new_zeros(())
    return loss_main_tr + 0.30 * loss_vel_tr + 0.10 * loss_area, loss_main_src


def _compute_full33_phys_loss(pred_ctrl, pred_area, target_ctrl, ctrl_mask, valid_t, target_area, area_mask):
    """Full 33D physical loss on M33/M36/D1/D2/D2_v23 shards (supervises ALL 20 tract + 13 source dims + 3x active LH)."""
    device = pred_ctrl.device
    neutral_t = torch.from_numpy(NEUTRAL_NORM_33).to(device)
    point = F.smooth_l1_loss(pred_ctrl, target_ctrl, beta=0.08, reduction="none")
    weights = torch.ones(33, device=device, dtype=point.dtype)
    freq = (((target_ctrl - neutral_t).abs() > 0.02) & ctrl_mask).sum(dim=(0, 1)).float() / ctrl_mask.sum(dim=(0, 1)).clamp_min(1).float()
    weights[SPARSE_IDXS] = (1.0 / (freq[SPARSE_IDXS] + 0.04).sqrt()).clamp(1.0, 2.0)
    w_all = ctrl_mask.float() * weights.view(1, 1, 33)
    lh_active = ctrl_mask[..., IDX["LH"]] & ((target_ctrl[..., IDX["LH"]] - neutral_t[IDX["LH"]]).abs() > 0.08)
    if bool(lh_active.any()):
        w_all = w_all.clone()
        w_all[..., IDX["LH"]] = torch.where(lh_active, w_all[..., IDX["LH"]] * 3.0, w_all[..., IDX["LH"]])
    loss_main = (point * w_all).sum() / w_all.sum().clamp_min(1.0)
    m1 = ctrl_mask[:, 1:] & ctrl_mask[:, :-1]
    loss_vel = (
        F.smooth_l1_loss(pred_ctrl[:, 1:] - pred_ctrl[:, :-1], target_ctrl[:, 1:] - target_ctrl[:, :-1], beta=0.05, reduction="none")
        * m1.float()
    ).sum() / m1.float().sum().clamp_min(1.0) if m1.any() else point.new_zeros(())
    loss_area = (
        F.smooth_l1_loss(pred_area, target_area, beta=0.1, reduction="none") * area_mask.unsqueeze(-1).float()
    ).sum() / (area_mask.float().sum().clamp_min(1.0) * 65.0) if area_mask.any() else point.new_zeros(())
    return loss_main + 0.30 * loss_vel + 0.15 * loss_area


def compute_real_human_place_manner_loss(s_ctrl_f, place_tgt, manner_tgt, oral_obs_m, velar_vfric_m, frame_w, valid_t, area_proxy):
    act = valid_t & (place_tgt > 0)
    z0 = torch.zeros((), device=s_ctrl_f.device, dtype=torch.float32)
    counts: dict[int, int] = {p: 0 for p in range(1, 8)}
    if not bool(act.any()): return z0, z0, z0, z0, counts
    az6, a50 = area_proxy(s_ctrl_f[..., :20].float())
    az_a, tb_a = az6.clamp_min(0.0)[act], a50.clamp_min(0.0)[act]
    pl_a, mn_a, oo_a, vvf_a = place_tgt[act].long(), manner_tgt[act].long(), oral_obs_m[act], velar_vfric_m[act]
    w_a = frame_w[act].float().clamp_min(0.1); w_sum = w_a.sum().clamp_min(1.0)
    a_lab, a_cor, a_dor, a_phx, a_nas = az_a[:, 1], az_a[:, 2], az_a[:, 3], az_a[:, 4], az_a[:, 5]
    a_retro, a_back_vel = tb_a[:, 36:44].min(dim=-1).values, tb_a[:, 22:34].min(dim=-1).values
    a_pal_stop, a_pal_fric, a_front_alv = tb_a[:, 26:34].min(dim=-1).values, tb_a[:, 26:34].min(dim=-1).values, tb_a[:, 38:46].min(dim=-1).values
    a_velar, a_uvular, a_low_phx = tb_a[:, 22:34].min(dim=-1).values, tb_a[:, 20:28].min(dim=-1).values, tb_a[:, 6:18].min(dim=-1).values
    a_tgt, place_losses, close_losses = torch.zeros_like(a_lab), torch.zeros_like(a_lab), torch.zeros_like(a_lab)
    def _rk(tv, wv, margin): return F.relu(torch.log(tv + 0.02) - torch.log(wv + 0.02) + margin)
    for plc_id, fn in (
        (PLACE_LABIAL, lambda m: (a_lab[m], (_rk(a_lab[m], a_cor[m], 0.55) + _rk(a_lab[m], a_dor[m], 0.55) + _rk(a_lab[m], a_phx[m], 0.55)) / 3.0)),
        (PLACE_CORONAL, lambda m: (a_cor[m], (_rk(a_cor[m], a_lab[m], 0.72) + _rk(a_cor[m], a_dor[m], 0.58) + _rk(a_cor[m], a_phx[m], 0.55)) / 3.0)),
        (PLACE_RETROFLEX, lambda m: (a_retro[m], (_rk(a_retro[m], a_lab[m], 0.65) + _rk(a_retro[m], a_back_vel[m], 0.78) + _rk(a_retro[m], a_phx[m], 0.55)) / 3.0)),
        (PLACE_VELAR, lambda m: (a_velar[m], (_rk(a_velar[m], a_lab[m], 0.75) + 0.75 * _rk(a_velar[m], a_cor[m], 0.60) + 0.25 * _rk(a_dor[m], a_cor[m], 0.50) + 0.50 * _rk(a_velar[m], a_phx[m], 0.70) + 0.80 * _rk(a_dor[m], a_phx[m], 0.75)) / 3.0)),
        (PLACE_UVULAR, lambda m: (a_uvular[m], (_rk(a_uvular[m], a_lab[m], 0.55) + _rk(a_uvular[m], a_cor[m], 0.55) + _rk(a_uvular[m], a_low_phx[m], 0.55)) / 3.0)),
        (PLACE_LABIOVELAR, lambda m: (a_velar[m], (0.45 * _rk(a_velar[m], a_cor[m], 0.45) + 0.45 * _rk(a_velar[m], a_phx[m], 0.45) + 0.30 * _rk(a_lab[m], a_cor[m], 0.30) + 0.30 * _rk(a_lab[m], a_phx[m], 0.30) + 0.50 * _rk(a_velar[m], a_lab[m], 0.18)) / 2.0)),
    ):
        m = pl_a == plc_id
        if bool(m.any()):
            counts[plc_id] = int(m.sum().item())
            a_tgt[m], place_losses[m] = fn(m)
    m = pl_a == PLACE_PALATAL
    if bool(m.any()):
        counts[PLACE_PALATAL] = int(m.sum().item())
        pal_is_fric = mn_a[m] == MANNER_FRIC
        pal_tgt = torch.where(pal_is_fric, a_pal_fric[m], a_pal_stop[m])
        a_tgt[m] = pal_tgt
        base_pal = _rk(pal_tgt, a_lab[m], 0.55) + _rk(pal_tgt, a_front_alv[m], 0.72) + _rk(pal_tgt, a_phx[m], 0.55)
        cor_margin = _rk(pal_tgt, a_cor[m], 0.65)
        place_losses[m] = (base_pal + cor_margin) / 4.0
    l_place = (place_losses * w_a).sum() / w_sum
    ms, mn, mc, mf = mn_a == MANNER_STOP, mn_a == MANNER_NASAL, mn_a == MANNER_NASAL_CODA, mn_a == MANNER_FRIC
    if bool(ms.any()): close_losses[ms] = F.relu(a_tgt[ms] - 0.10).square()
    if bool(mn.any()): close_losses[mn] = 0.25 * F.smooth_l1_loss(F.relu(a_tgt[mn] - 0.16), torch.zeros_like(a_tgt[mn]), beta=0.25, reduction="none") + 0.5 * F.relu(0.08 - a_nas[mn]).square()
    if bool(mc.any()): close_losses[mc] = 0.5 * F.relu(0.08 - a_nas[mc]).square()
    if bool(mf.any()):
        fric_hi = torch.where(vvf_a[mf], torch.full_like(a_tgt[mf], 0.24), torch.full_like(a_tgt[mf], 0.28))
        close_losses[mf] = 0.5 * F.relu(a_tgt[mf] - fric_hi).square() + F.relu(0.025 - a_tgt[mf]).square()
    cm = ms | mn | mc | mf
    l_close = (close_losses[cm] * w_a[cm]).sum() / w_a[cm].sum().clamp_min(1.0) if bool(cm.any()) else z0
    l_stop_close = (close_losses[ms] * w_a[ms]).sum() / w_a[ms].sum().clamp_min(1.0) if bool(ms.any()) else z0
    l_oral_vo = (F.relu(a_nas[oo_a] - 0.04).square() * w_a[oo_a]).sum() / w_a[oo_a].sum().clamp_min(1.0) if bool(oo_a.any()) else z0
    return l_place, l_close, l_stop_close, l_oral_vo, counts


def _build_bg_tract_weights(vowel_m, active_m, cons_guard_m, valid_t):
    B, T = valid_t.shape
    bg_m = (~active_m) & valid_t
    vw_bg = vowel_m & bg_m
    cg_bg = cons_guard_m & bg_m & (~vw_bg)
    other_bg = bg_m & (~vw_bg) & (~cg_bg)
    w = torch.zeros((B, T, 20), device=valid_t.device, dtype=torch.float32)
    if bool(vw_bg.any()): w = torch.where(vw_bg.unsqueeze(-1), torch.full((B, T, 20), 1.6, device=valid_t.device), w)
    if bool(other_bg.any()): w = torch.where(other_bg.unsqueeze(-1), torch.full((B, T, 20), 0.85, device=valid_t.device), w)
    if bool(cg_bg.any()): w = torch.where(cg_bg.unsqueeze(-1), torch.full((B, T, 20), 0.18, device=valid_t.device), w)
    return w * bg_m.unsqueeze(-1).float(), bg_m


def _build_active_tract_weights(place_tgt, manner_tgt, oral_obs_m, active_m, valid_t):
    B, T = valid_t.shape
    act_m = active_m & valid_t
    w = torch.full((B, T, 20), 1.5, device=valid_t.device, dtype=torch.float32)
    if bool(act_m.any()):
        def _sc(m2d, cols, val):
            if bool(m2d.any()):
                im = m2d.nonzero(as_tuple=False)
                w[im[:, 0].unsqueeze(1), im[:, 1].unsqueeze(1), torch.tensor(cols, device=w.device, dtype=torch.long).unsqueeze(0)] = val
        _sc(act_m & (place_tgt == PLACE_LABIAL), [IDX["JA"], IDX["LP"], IDX["LD"]], 0.18)
        _sc(act_m & ((place_tgt == PLACE_CORONAL) | (place_tgt == PLACE_RETROFLEX)), [IDX["JA"], IDX["TBX"], IDX["TBY"], IDX["TCX"], IDX["TCY"], IDX["TTX"], IDX["TTY"], IDX["TS1"], IDX["TS2"], IDX["TS3"]], 0.22)
        _sc(act_m & ((place_tgt == PLACE_PALATAL) | (place_tgt == PLACE_VELAR) | (place_tgt == PLACE_UVULAR)), [IDX["JA"], IDX["LP"], IDX["LD"], IDX["TCX"], IDX["TCY"], IDX["TBX"], IDX["TBY"]], 0.15)
        _sc(act_m & ((manner_tgt == MANNER_NASAL) | (manner_tgt == MANNER_NASAL_CODA) | oral_obs_m), [IDX["VO"]], 0.20)
    return w * act_m.unsqueeze(-1).float(), act_m


def _collect_d2_no_fortis_entries(d2_train_shards: list[Path], d2_dev_shards: list[Path]):
    spans_by_path: dict[str, list[int]] = {}
    if D2_MANIFEST.is_file():
        d2m = json.loads(D2_MANIFEST.read_text(encoding="utf-8"))
        for ent in d2m.get("shards", ()):
            psp = ent.get("phone_spans")
            if isinstance(psp, list):
                spans_by_path[str(Path(ent["path"]).resolve())] = [i for i, sp_lst in enumerate(psp) if not any("\u0348" in str(sp.get("sym", "")) for sp in sp_lst)]
    return [(p, spans_by_path.get(str(p.resolve()))) for p in d2_train_shards], [(p, spans_by_path.get(str(p.resolve()))) for p in d2_dev_shards]


@torch.inference_mode()
def evaluate_core22_student(student, ref_student, ac_fe, area_proxy, val_real_items, luts, dev_shards, d1_dev_shards, d2_dev_entries, device, *, smoke: bool = False) -> dict[str, Any]:
    student.eval()
    plc_ok, plc_tot = defaultdict(int), defaultdict(int)
    stop_ok = stop_tot = 0
    src_maes, breathy_src_maes, vw_maes = [], [], []
    exp_zone_map = {PLACE_LABIAL: 1, PLACE_CORONAL: 2, PLACE_RETROFLEX: 2, PLACE_PALATAL: 3, PLACE_VELAR: 3, PLACE_UVULAR: 3}
    for i0 in range(0, len(val_real_items), 32):
        sub = val_real_items[i0 : i0 + 32]
        pk = _collate_real_batch(sub, luts, rng=None)
        w_t, vt_t, f0_t, vf0_t = torch.from_numpy(pk["waves"]).to(device), torch.from_numpy(pk["valid_t"]).to(device), torch.from_numpy(pk["f0"]).to(device), torch.from_numpy(pk["vf0"]).to(device)
        ac, _ = ac_fe(w_t, vt_t, vtln_pairs=None)
        pc = compute_pitch_cues_torch(w_t, f0_t, vf0_t)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            p_ctrl, _ = student(ac, pc, vt_t)
            r_ctrl, _ = ref_student(ac, pc, vt_t)
        az_p, _ = area_proxy(p_ctrl[..., :20].float())
        az_np, p_np, r_np, vt_np = az_p.float().clamp_min(0.0).cpu().numpy(), p_ctrl.float().cpu().numpy(), r_ctrl.float().cpu().numpy(), pk["valid_t"]
        if bool(vt_np.any()):
            src_maes.append(float(np.mean(np.abs(p_np[vt_np, 20:] - r_np[vt_np, 20:]))))
        bm_np = vt_np & pk["vf0"] & (r_np[..., IDX["ASP_G"]] > -0.78)
        if bool(bm_np.any()): breathy_src_maes.append(float(np.mean(np.abs(p_np[bm_np, 20:] - r_np[bm_np, 20:]))))
        vm_np = pk["vowel_m"] & vt_np
        if bool(vm_np.any()): vw_maes.append(float(np.mean(np.abs(p_np[vm_np, :20] - r_np[vm_np, :20]))))
        for bi in range(len(sub)):
            T = int(vt_np[bi].sum())
            pids, mids = pk["place_tgt"][bi, :T], pk["manner_tgt"][bi, :T]
            s0 = 0
            while s0 < T:
                if pids[s0] == 0: s0 += 1; continue
                s1 = s0 + 1
                while s1 < T and pids[s1] == pids[s0] and mids[s1] == mids[s0]: s1 += 1
                plc, man = int(pids[s0]), int(mids[s0])
                ez = exp_zone_map.get(plc, 0)
                if ez > 0 and man > MANNER_NONE:
                    k_min = s0 + int(np.argmin(az_np[bi, s0:s1, 0]))
                    pz = int(np.argmin(az_np[bi, k_min, 1:5])) + 1
                    hit = int(pz == ez)
                    plc_ok[plc] += hit; plc_tot[plc] += 1
                    if man == MANNER_STOP: stop_ok += hit; stop_tot += 1
                s0 = s1
    rng = np.random.default_rng(9999)
    cnt, s_y, s_y2, s_err2, maes = [np.zeros(33, dtype=np.float64) for _ in range(4)] + [[]]
    for entry in dev_shards:
        clips = read_shard_clips(entry, rng, max_clips=12)
        if not clips: continue
        b = _collate_t3_batch(clips, rng, training=False)
        w_t, vt_t, f0_t, vf0_t = torch.from_numpy(b["waves"]).to(device), torch.from_numpy(b["valid_t"]).to(device), torch.from_numpy(b["f0"]).to(device), torch.from_numpy(b["vf0"]).to(device)
        ac, _ = ac_fe(w_t, vt_t, vtln_pairs=None); pc = compute_pitch_cues_torch(w_t, f0_t, vf0_t)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            p_ctrl, _ = student(ac, pc, vt_t)
        pred_np, true_np, m_np = p_ctrl.float().cpu().numpy().astype(np.float64), b["labels"].astype(np.float64), b["mask"]
        diff_np, y_m = np.where(m_np, true_np - pred_np, 0.0), np.where(m_np, true_np, 0.0)
        cnt += m_np.sum(axis=(0, 1)); s_y += y_m.sum(axis=(0, 1)); s_y2 += (y_m * y_m).sum(axis=(0, 1)); s_err2 += (diff_np * diff_np).sum(axis=(0, 1))
        maes.append(float(np.abs(diff_np).sum() / max(1.0, m_np.sum())))
    var = s_y2 - (s_y * s_y) / np.maximum(1.0, cnt)
    r2_vals = [float(1.0 - s_err2[i] / var[i]) for i in range(33) if var[i] > 1e-8 and cnt[i] >= 10]
    d12_ok = d12_tot = 0
    for sh_p, ki, is_d2 in [(p, None, False) for p in d1_dev_shards[:12]] + [(p, k, True) for p, k in d2_dev_entries[:6]]:
        clips = _read_d1_or_d2_shard(sh_p, is_d2=is_d2)
        if ki is not None: clips = [clips[x] for x in ki if x < len(clips)]
        if not clips[:12]: continue
        b = _collate_t3_batch(clips[:12], rng, training=False)
        w_t, lbl_t, msk_t, vt_t, f0_t, vf0_t, am_t = [torch.from_numpy(b[k]).to(device) for k in ("waves", "labels", "mask", "valid_t", "f0", "vf0", "area_mask")]
        ac, _ = ac_fe(w_t, vt_t, vtln_pairs=None); pc = compute_pitch_cues_torch(w_t, f0_t, vf0_t)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")): p_ctrl, _ = student(ac, pc, vt_t)
        az_gt, _ = area_proxy(lbl_t[..., :20].float()); az_pd, _ = area_proxy(p_ctrl[..., :20].float())
        mg, zs = az_gt[..., 1:5].min(dim=-1); _, zp = az_pd[..., 1:5].min(dim=-1)
        act = am_t & msk_t[..., :20].all(dim=-1) & vt_t & (mg < 0.06)
        if bool(act.any()): d12_ok += int((zs[act] == zp[act]).sum().item()); d12_tot += int(act.sum().item())
    return {
        "val_real_all_c_place_acc": round(sum(plc_ok.values()) / max(1, sum(plc_tot.values())), 4),
        "val_real_stop_place_acc": round(stop_ok / max(1, stop_tot), 4),
        "val_real_velar_place_acc": round(plc_ok[PLACE_VELAR] / max(1, plc_tot[PLACE_VELAR]), 4),
        "val_real_palatal_place_acc": round(plc_ok[PLACE_PALATAL] / max(1, plc_tot[PLACE_PALATAL]), 4),
        "val_real_retroflex_place_acc": round(plc_ok[PLACE_RETROFLEX] / max(1, plc_tot[PLACE_RETROFLEX]), 4),
        "val_real_uvular_place_acc": round(plc_ok[PLACE_UVULAR] / max(1, plc_tot[PLACE_UVULAR]), 4),
        "val_ref_src_mae": round(float(np.mean(src_maes)) if src_maes else 0.0, 5),
        "val_ref_breathy_src_mae": round(float(np.mean(breathy_src_maes)) if breathy_src_maes else 0.0, 5),
        "val_ref_vowel_mae": round(float(np.mean(vw_maes)) if vw_maes else 0.0, 5),
        "dev_mae": round(float(np.mean(maes)) if maes else 0.0, 5),
        "r2_mean_33": round(float(np.mean(r2_vals)) if r2_vals else 0.0, 4),
        "d12_obs_place_acc": round(d12_ok / max(1, d12_tot), 4),
    }


def export_core22_v2t_onnx(student: _BrowserStudentMasked, out_dir: Path) -> dict[str, Any]:
    import onnx
    from onnx import TensorProto, helper, numpy_helper
    import onnxruntime as ort

    m_cpu = copy.deepcopy(student).eval().cpu().float()
    wrap = _Core23OnnxWrapper(m_cpu).eval()
    ac_d, p4_d = torch.randn(2, 150, 165, dtype=torch.float32), torch.randn(2, 150, 4, dtype=torch.float32)
    fp32_p, fp16_p = out_dir / "vox2tract_m33_lite_fp32.onnx", out_dir / "vox2tract_m33_lite_fp16s.onnx"
    torch.onnx.export(wrap, (ac_d, p4_d), str(fp32_p), input_names=["acoustic_165", "pitch_4"], output_names=["m33_norm", "areas65_log1p"], dynamic_axes={"acoustic_165": {0: "batch", 1: "frames"}, "pitch_4": {0: "batch", 1: "frames"}, "m33_norm": {0: "batch", 1: "frames"}, "areas65_log1p": {0: "batch", 1: "frames"}}, opset_version=17, do_constant_folding=True, dynamo=False)
    proto = onnx.load(str(fp32_p)); g = proto.graph; cast_nodes = []
    for init in g.initializer:
        if init.data_type == TensorProto.FLOAT and int(np.prod(init.dims)) >= 256:
            arr = numpy_helper.to_array(init).astype(np.float16)
            fp16_name, orig_name = init.name + "__fp16", init.name
            init.name, init.data_type, init.raw_data = fp16_name, TensorProto.FLOAT16, arr.tobytes()
            init.ClearField("float_data")
            cast_nodes.append(helper.make_node("Cast", [fp16_name], [orig_name], to=TensorProto.FLOAT))
    for cn in reversed(cast_nodes): g.node.insert(0, cn)
    onnx.save(proto, str(fp16_p))
    with torch.inference_mode(): pt_c2, pt_a65 = wrap(ac_d, p4_d)
    sess = ort.InferenceSession(str(fp16_p), providers=["CPUExecutionProvider"])
    ort_c2, ort_a65 = sess.run(None, {"acoustic_165": ac_d.numpy(), "pitch_4": p4_d.numpy()})
    t0 = time.perf_counter()
    for _ in range(10): sess.run(None, {"acoustic_165": ac_d[:1].numpy(), "pitch_4": p4_d[:1].numpy()})
    return {
        "fp32_mb": round(fp32_p.stat().st_size / 1024**2, 2),
        "fp16s_mb": round(fp16_p.stat().st_size / 1024**2, 2),
        "ort_mae": round(float(np.mean(np.abs(pt_c2.numpy() - ort_c2))), 6),
        "ort_mae_a65": round(float(np.mean(np.abs(pt_a65.numpy() - ort_a65))), 6),
        "cpu_3s_ms": round(((time.perf_counter() - t0) / 10.0) * 1000.0, 2),
    }

SR = 16000
V22_BEST = OUTPUTS_DIR / "checkpoints" / "vox2tract_m33_v22_place_r9" / "best.pt"
CKPT_DIR = OUTPUTS_DIR / "checkpoints" / "vox2tract_m33_v23"
METRICS_PATH = OUTPUTS_DIR / "metrics" / "vox2tract_core23.jsonl"
GATE_REPORT_PATH = OUTPUTS_DIR / "benchmarks" / "t3_v23_gate_report.json"
STAGING_ONNX_PATH = OUTPUTS_DIR / "staging_core23" / "models" / "Vox2Tract-Lite" / "vox2tract_lite.onnx"

SYNTH_WIDE_F0_DIR = Path(os.environ.get("VOXFIGURA_DATA_ROOT", "data")) / "synth_wide_f0_16h"
D2_V22_MANIFEST = CORPUS_ROOT / "shards_m33_counterfactual_v22" / "manifest_counterfactual.json"
REAL_1000H_MANIFEST = CORPUS_ROOT / "real_1000h_shards" / "manifest_real_1000h.json"

# Strictly excluded blind singing evaluation speakers (zero leakage!)
_BLIND_SINGING_EXCLUDE = (
    "en-alto-2",
    "en_alto_2",
    "m4_alto_1",
    "m4_bass_1",
    "m4_soprano_1",
    "ex04",
)

# Exact M27 -> M33 index mapping (24 physical shared dims; PR converts dPa -> Pa via /10.0)
# M27: 0..16 (17 tract), 17=F0, 18=PR(dPa), 19=XB, 20=XT, 21=CA, 22=LAG, 23=RA, 24=PS(skip!), 25=FL, 26=SHIM
_M27_TO_M33_PAIRS: tuple[tuple[int, int, float], ...] = (
    tuple((i, i, 1.0) for i in range(17))
    + (
        (18, IDX["PR"], 0.1),  # dPa -> Pa!
        (19, IDX["XB"], 1.0),
        (20, IDX["XT"], 1.0),
        (21, IDX["CA"], 1.0),
        (22, IDX["LAG"], 1.0),
        (23, IDX["RA"], 1.0),
        (25, IDX["FL"], 1.0),
    )
)
_M27_SUPERVISED_MASK_33 = np.zeros(33, dtype=bool)
for _, _m33_i, _ in _M27_TO_M33_PAIRS:
    _M27_SUPERVISED_MASK_33[_m33_i] = True

# Split M27 dims into 20 unit-invariant dims (tract 0..16 + PR/RA/CA) vs 4 G2025-specific glottis dims (XB/XT/LAG/FL)
# so synth_wide_f0_16h (G2025) NEVER corrupts M33 G2019 normal-F0 source R^2!
_WF_CORE_MASK_33 = np.zeros(33, dtype=bool)
for _i in range(17):
    _WF_CORE_MASK_33[_i] = True
for _k in ("PR", "RA", "CA"):
    _WF_CORE_MASK_33[IDX[_k]] = True
_WF_G2025_AUX_MASK_33 = _M27_SUPERVISED_MASK_33 & (~_WF_CORE_MASK_33)


CORE23_T1_RELABELS = CORPUS_ROOT / "core23_clean_cache" / "core23_t1_soft_relabels.pt"


def _apply_core23_t1_soft_relabels(
    meta_map: dict[str, dict[str, Any]],
    fortis_lut: np.ndarray,
    relabels_path: Path = CORE23_T1_RELABELS,
) -> tuple[int, int]:
    """Overlay Phase 1C Vox2Align v2.3 soft relabels (g->ɣ, ŋ->ɰ̃, zero U+0348) onto real speech metadata."""
    if not relabels_path.is_file():
        return 0, 0
    blob = torch.load(str(relabels_path), map_location="cpu", weights_only=False)
    rel_map = blob.get("relabels", blob) if isinstance(blob, dict) else {}
    n_utts = 0
    n_spans = 0
    for uid, entry in meta_map.items():
        r = rel_map.get(uid)
        if not isinstance(r, dict):
            continue
        starts = np.asarray(r.get("starts", ()), dtype=np.int32)
        ends = np.asarray(r.get("ends", ()), dtype=np.int32)
        orig = np.asarray(r.get("orig_pids", ()), dtype=np.uint8)
        top = fortis_lut[np.asarray(r.get("top_pids", ()), dtype=np.uint8)]
        if len(starts) == 0:
            continue
        changed = top != orig
        if not bool(changed.any()):
            continue
        pids = entry["top_pids"].copy()
        T = len(pids)
        hit = False
        for k in np.flatnonzero(changed):
            s0 = max(0, min(T, int(starts[k])))
            s1 = max(s0, min(T, int(ends[k])))
            if s1 > s0:
                pids[s0:s1] = top[k]
                n_spans += 1
                hit = True
        if hit:
            entry["top_pids"] = pids
            n_utts += 1
    return n_utts, n_spans


def _update_core23_status(
    *,
    status: str | None = None,
    note: str | None = None,
    step: int | None = None,
    total_steps: int | None = None,
    eta_min: float | None = None,
    gate_pass: bool | None = None,
    event_text: str | None = None,
    event_level: str = "info",
    metrics: dict[str, Any] | None = None,
    ckpt_dir_override: Path | None = None,
    metrics_file_override: Path | None = None,
    log_file_override: Path | None = None,
) -> None:
    status_py = ROOT / "core23_status.py"
    if not status_py.is_file():
        return
    try:
        if status is not None:
            c_dir = ckpt_dir_override or CKPT_DIR
            m_file = metrics_file_override or METRICS_PATH
            l_file = log_file_override or (c_dir / "train.log")
            cmd = [
                sys.executable, "-B", str(status_py), "set",
                "--stage", "P2_1_vox2tract",
                "--status", status,
                "--owner", "inversion-expert",
                "--ckpt-dir", str(c_dir.relative_to(ROOT)),
                "--metrics-file", str(m_file.relative_to(ROOT)),
                "--log-file", str(l_file.relative_to(ROOT)),
                "--gate-report", str(GATE_REPORT_PATH.relative_to(ROOT)),
            ]
            if note:
                cmd.extend(["--note", note])
            if step is not None:
                cmd.extend(["--step", str(int(step))])
            if total_steps is not None:
                cmd.extend(["--total-steps", str(int(total_steps))])
            if eta_min is not None:
                cmd.extend(["--eta-min", f"{float(eta_min):.2f}"])
            if gate_pass is not None:
                cmd.extend(["--gate-pass", "true" if gate_pass else "false"])
            if metrics is not None:
                cmd.extend(["--metrics-json", json.dumps(metrics, ensure_ascii=False)])
            subprocess.run(cmd, cwd=str(ROOT), check=False, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=10)
        if event_text:
            subprocess.run(
                [
                    sys.executable, "-B", str(status_py), "event",
                    "--stage", "P2_1_vox2tract",
                    "--agent", "inversion-expert",
                    "--level", event_level,
                    "--text", event_text,
                ],
                cwd=str(ROOT),
                check=False,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=10,
            )
    except Exception:
        pass


def _m27_to_m33_norm_and_f0(m27_phys: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Convert `(T, 27)` physical M27 (`PR` in dPa) to `(m33_norm (T,33), f0_hz (T,), vf0 (T,))`."""
    T = m27_phys.shape[0]
    phys33 = np.zeros((T, 33), dtype=np.float32)
    # Neutral defaults for unsupervised dims
    phys33[:, IDX["TRX"]] = -2.0
    phys33[:, IDX["TRY"]] = -2.4
    phys33[:, IDX["LH"]] = 0.0
    for m27_i, m33_i, scale in _M27_TO_M33_PAIRS:
        phys33[:, m33_i] = m27_phys[:, m27_i].astype(np.float32) * np.float32(scale)
    f0 = m27_phys[:, 17].astype(np.float32)
    ra = phys33[:, IDX["RA"]]
    pr = phys33[:, IDX["PR"]]
    vf0 = (f0 > 18.0) & (ra > 0.05) & (pr > 80.0)
    f0_clean = np.where(vf0, np.clip(f0, 20.0, 1200.0), 125.0).astype(np.float32)
    norm33 = normalize_m33(phys33).astype(np.float32)
    return norm33, f0_clean, vf0


def _read_synth_wide_f0_shard(shard_path: Path) -> list[dict[str, Any]]:
    z = np.load(str(shard_path), allow_pickle=False)
    audio_i16 = z["audio_i16"]
    m27_all = z["m27_f16"].astype(np.float32)
    a_off = z["audio_offsets"]
    f_off = z["frame_offsets"]
    tags = z["regime_tags"]
    n = len(a_off) - 1
    out: list[dict[str, Any]] = []
    inv_s = np.float32(1.0 / 32767.0)
    for i in range(n):
        w = audio_i16[int(a_off[i]) : int(a_off[i + 1])].astype(np.float32) * inv_s
        m27 = m27_all[int(f_off[i]) : int(f_off[i + 1])]
        T = min(len(m27), len(w) // HOP)
        if T < 10:
            continue
        norm33, f0, vf0 = _m27_to_m33_norm_and_f0(m27[:T])
        out.append({
            "wav": w[: T * HOP],
            "labels": norm33,
            "f0": f0,
            "vf0": vf0,
            "tag": str(tags[i]),
        })
    return out


class _SynthWideF0Prefetcher:
    """Streams exact 20..1200 Hz physical VTL/synth clips from `synth_wide_f0_16h` (read-only)."""

    def __init__(self, shard_paths: list[Path], *, batch_size: int = 32, max_frames: int = 150, seed: int = 20261225) -> None:
        self.shard_paths = list(shard_paths)
        self.batch_size = int(batch_size)
        self.max_frames = int(max_frames)
        self.seed = int(seed)
        self.q: queue.Queue[dict[str, np.ndarray]] = queue.Queue(maxsize=10)
        self.stop_ev = threading.Event()
        self.th = threading.Thread(target=self._run, daemon=True)
        self.th.start()

    def _run(self) -> None:
        rng = np.random.default_rng(self.seed)
        order = list(self.shard_paths)
        buf: list[dict[str, Any]] = []
        idx = 0
        rng.shuffle(order)
        while not self.stop_ev.is_set():
            while len(buf) < self.batch_size * 4 and not self.stop_ev.is_set():
                if idx >= len(order):
                    rng.shuffle(order)
                    idx = 0
                try:
                    clips = _read_synth_wide_f0_shard(order[idx])
                    # Upsample high_falsetto & wide_morph slightly so >450 Hz gets strong representation
                    for c in clips:
                        buf.append(c)
                        if c["tag"] in ("high_falsetto", "wide_morph"):
                            buf.append(c)
                except Exception:
                    pass
                idx += 1
            if len(buf) < self.batch_size:
                continue
            pick = rng.choice(len(buf), size=self.batch_size, replace=False)
            items = [buf[int(i)] for i in pick]
            p_set = set(int(i) for i in pick)
            buf = [b for i, b in enumerate(buf) if i not in p_set]
            pack = self._collate(items, rng)
            while not self.stop_ev.is_set():
                try:
                    self.q.put(pack, timeout=0.5)
                    break
                except queue.Full:
                    continue

    def _collate(self, items: list[dict[str, Any]], rng: np.random.Generator) -> dict[str, np.ndarray]:
        B = len(items)
        T_max = max(min(self.max_frames, len(c["f0"])) for c in items)
        waves = np.zeros((B, T_max * HOP), dtype=np.float32)
        labels = np.zeros((B, T_max, 33), dtype=np.float32)
        mask = np.zeros((B, T_max, 33), dtype=bool)
        f0 = np.full((B, T_max), 125.0, dtype=np.float32)
        vf0 = np.zeros((B, T_max), dtype=bool)
        vt = np.zeros((B, T_max), dtype=bool)
        is_hi_modal = np.zeros((B, T_max), dtype=bool)
        for bi, c in enumerate(items):
            T_c = len(c["f0"])
            if T_c > self.max_frames:
                s0 = int(rng.integers(0, T_c - self.max_frames + 1))
                s1 = s0 + self.max_frames
            else:
                s0, s1 = 0, T_c
            t = s1 - s0
            waves[bi, : t * HOP] = c["wav"][s0 * HOP : s1 * HOP]
            labels[bi, :t] = c["labels"][s0:s1]
            mask[bi, :t] = _M27_SUPERVISED_MASK_33[None, :]
            f0[bi, :t] = c["f0"][s0:s1]
            vf0[bi, :t] = c["vf0"][s0:s1]
            vt[bi, :t] = True
            # High-F0 modal/falsetto frames with solid vocal fold adduction should NOT leak spurious ASP_G
            phys_sub = denormalize_m33(c["labels"][s0:s1])
            is_hi_modal[bi, :t] = (
                c["vf0"][s0:s1]
                & (c["f0"][s0:s1] >= 340.0)
                & (phys_sub[:, IDX["RA"]] >= 0.55)
                & (phys_sub[:, IDX["CA"]] <= 0.045)
            )
        return {
            "waves": waves,
            "labels": labels,
            "mask": mask,
            "f0": f0,
            "vf0": vf0,
            "valid_t": vt,
            "is_hi_modal": is_hi_modal,
        }

    def next_batch(self) -> dict[str, np.ndarray]:
        return self.q.get(timeout=60.0)

    def close(self) -> None:
        self.stop_ev.set()


class _RealSingingPrefetcher:
    """Streams real human singing (`gtsinger / m4_opencpop / vocalset`) strictly excluding all blind eval singers."""

    def __init__(self, shard_entries: list[tuple[Path, int]], *, batch_size: int = 32, max_frames: int = 150, seed: int = 20261226) -> None:
        self.shard_entries = list(shard_entries)
        self.batch_size = int(batch_size)
        self.max_frames = int(max_frames)
        self.seed = int(seed)
        self.q: queue.Queue[dict[str, np.ndarray]] = queue.Queue(maxsize=10)
        self.stop_ev = threading.Event()
        self.th = threading.Thread(target=self._run, daemon=True)
        self.th.start()

    def _run(self) -> None:
        rng = np.random.default_rng(self.seed)
        order = list(self.shard_entries)
        rng.shuffle(order)
        buf: list[dict[str, Any]] = []
        idx = 0
        inv_s = np.float32(1.0 / 32767.0)
        while not self.stop_ev.is_set():
            while len(buf) < self.batch_size * 4 and not self.stop_ev.is_set():
                if idx >= len(order):
                    rng.shuffle(order)
                    idx = 0
                sp, expected_sr = order[idx]
                idx += 1
                try:
                    recs = torch.load(str(sp), map_location="cpu", weights_only=False)
                except Exception:
                    continue
                rng.shuffle(recs)
                kept_here = 0
                for r in recs:
                    src = str(r.get("source", "")).lower()
                    if not any(k in src for k in ("gtsinger", "m4_opencpop", "m4singer", "vocalset")):
                        continue
                    spk = str(r.get("spk_id", "")).lower()
                    uid = str(r.get("utt_id", "")).lower()
                    if any(bad in spk or bad in uid for bad in _BLIND_SINGING_EXCLUDE):
                        continue
                    sr_r = int(r.get("sr", expected_sr))
                    raw = r.get("wav_i16")
                    fq_raw = r.get("f0_q16")
                    if raw is None or fq_raw is None:
                        continue
                    fq = np.asarray(fq_raw, dtype=np.float32) / 16.0
                    # Prioritize clips that actually contain mid-high or high singing notes (>300 Hz)
                    hi_cnt = int(np.sum(fq >= 300.0))
                    if hi_cnt < 8 and float(rng.random()) > 0.25:
                        continue
                    w = np.asarray(raw, dtype=np.float32) * inv_s
                    if sr_r == 24000:
                        w = resample_poly(w, 2, 3).astype(np.float32)
                    elif sr_r != 16000:
                        g = math.gcd(16000, sr_r)
                        w = resample_poly(w, 16000 // g, sr_r // g).astype(np.float32)
                    T = min(len(fq), len(w) // HOP)
                    if T < 12:
                        continue
                    is_breathy = ("breathy" in uid) or ("whisper" in uid) or ("breathy" in spk)
                    buf.append({
                        "wav": w[: T * HOP],
                        "f0_raw": fq[:T],
                        "is_breathy": is_breathy,
                    })
                    kept_here += 1
                    if kept_here >= self.batch_size * 2:
                        break
            if len(buf) < self.batch_size:
                continue
            pick = rng.choice(len(buf), size=self.batch_size, replace=False)
            items = [buf[int(i)] for i in pick]
            p_set = set(int(i) for i in pick)
            buf = [b for i, b in enumerate(buf) if i not in p_set]
            pack = self._collate(items, rng)
            while not self.stop_ev.is_set():
                try:
                    self.q.put(pack, timeout=0.5)
                    break
                except queue.Full:
                    continue

    def _collate(self, items: list[dict[str, Any]], rng: np.random.Generator) -> dict[str, np.ndarray]:
        B = len(items)
        T_max = max(min(self.max_frames, len(c["f0_raw"])) for c in items)
        waves = np.zeros((B, T_max * HOP), dtype=np.float32)
        f0 = np.full((B, T_max), 125.0, dtype=np.float32)
        vf0 = np.zeros((B, T_max), dtype=bool)
        vt = np.zeros((B, T_max), dtype=bool)
        is_breathy = np.zeros((B, T_max), dtype=bool)
        for bi, c in enumerate(items):
            fq = c["f0_raw"]
            T_c = len(fq)
            if T_c > self.max_frames:
                hi_idxs = np.flatnonzero(fq >= 320.0)
                if len(hi_idxs) > 0:
                    anchor = int(hi_idxs[int(rng.integers(len(hi_idxs)))])
                    lo = max(0, min(T_c - self.max_frames, anchor - self.max_frames + 15))
                    hi = max(lo, min(T_c - self.max_frames, anchor - 15))
                    s0 = int(rng.integers(lo, hi + 1))
                else:
                    s0 = int(rng.integers(0, T_c - self.max_frames + 1))
                s1 = s0 + self.max_frames
            else:
                s0, s1 = 0, T_c
            t = s1 - s0
            waves[bi, : t * HOP] = c["wav"][s0 * HOP : s1 * HOP]
            fq_s = fq[s0:s1]
            v_arr = fq_s > 19.0
            f0[bi, :t] = np.where(v_arr, np.clip(fq_s, 20.0, 1200.0), 125.0)
            vf0[bi, :t] = v_arr
            vt[bi, :t] = True
            if c["is_breathy"]:
                is_breathy[bi, :t] = True
        return {
            "waves": waves,
            "f0": f0,
            "vf0": vf0,
            "valid_t": vt,
            "is_breathy": is_breathy,
        }

    def next_batch(self) -> dict[str, np.ndarray]:
        return self.q.get(timeout=60.0)

    def close(self) -> None:
        self.stop_ev.set()


def apply_synthetic_rir_reverb_torch(
    wav: torch.Tensor,
    *,
    p_rir: float = 0.22,
    rt60_range: tuple[float, float] = (0.12, 0.45),
    drr_db_range: tuple[float, float] = (0.0, 12.0),
) -> torch.Tensor:
    """Fast GPU-vectorized synthetic room impulse response (direct + early reflections + diffuse exponential tail)."""
    if p_rir <= 0.0:
        return wav
    x = wav.float()
    B, L = x.shape
    dev = x.device
    mask = torch.rand((B,), device=dev) < p_rir
    if not bool(mask.any()):
        return x
    sub = x[mask]
    n_sel = sub.shape[0]
    rir_len = min(int(0.50 * SR), max(1024, L // 2))
    t = torch.arange(rir_len, device=dev, dtype=torch.float32).unsqueeze(0) / float(SR)
    rt60 = torch.rand((n_sel, 1), device=dev) * (rt60_range[1] - rt60_range[0]) + rt60_range[0]
    decay = torch.exp(-6.907755 * t / rt60.clamp_min(0.08))
    tail_raw = torch.randn((n_sel, rir_len), device=dev)
    tail = (0.65 * tail_raw + 0.35 * F.pad(tail_raw[:, :-1], (1, 0))) * decay
    tail[:, :40] = 0.0
    for _ in range(4):
        idx = torch.randint(48, min(420, rir_len - 1), (n_sel, 1), device=dev)
        amp = (torch.rand((n_sel, 1), device=dev) * 0.45 + 0.10) * (torch.randint(0, 2, (n_sel, 1), device=dev) * 2 - 1).float()
        tail.scatter_add_(1, idx, amp)
    tail_rms = torch.sqrt(torch.sum(tail * tail, dim=-1, keepdim=True) + 1e-8)
    drr_db = torch.rand((n_sel, 1), device=dev) * (drr_db_range[1] - drr_db_range[0]) + drr_db_range[0]
    rir = (tail / tail_rms) * (10.0 ** (-drr_db / 20.0))
    rir[:, 0] = 1.0
    rir = rir / torch.sqrt(torch.sum(rir * rir, dim=-1, keepdim=True) + 1e-8)
    n_fft = 1 << int(math.ceil(math.log2(L + rir_len)))
    y = torch.fft.irfft(torch.fft.rfft(sub, n=n_fft) * torch.fft.rfft(rir, n=n_fft), n=n_fft)[:, :L]
    orig_rms = torch.sqrt(torch.mean(sub * sub, dim=-1, keepdim=True) + 1e-9)
    new_rms = torch.sqrt(torch.mean(y * y, dim=-1, keepdim=True) + 1e-9)
    out = x.clone()
    out[mask] = (y * (orig_rms / new_rms)).clamp(-0.995, 0.995)
    return out


def apply_telephone_bandpass_torch(
    wav: torch.Tensor,
    *,
    p_tel: float = 0.14,
    lo_hz_range: tuple[float, float] = (260.0, 380.0),
    hi_hz_range: tuple[float, float] = (3100.0, 4000.0),
) -> torch.Tensor:
    """Fast GPU-vectorized smooth FFT bandpass filter simulating telephone/headset microphones."""
    if p_tel <= 0.0:
        return wav
    x = wav.float()
    B, L = x.shape
    dev = x.device
    mask = torch.rand((B,), device=dev) < p_tel
    if not bool(mask.any()):
        return x
    sub = x[mask]
    n_sel = sub.shape[0]
    n_fft = 1 << int(math.ceil(math.log2(max(512, L))))
    freqs = torch.fft.rfftfreq(n_fft, d=1.0 / float(SR), device=dev).unsqueeze(0)
    f_lo = torch.rand((n_sel, 1), device=dev) * (lo_hz_range[1] - lo_hz_range[0]) + lo_hz_range[0]
    f_hi = torch.rand((n_sel, 1), device=dev) * (hi_hz_range[1] - hi_hz_range[0]) + hi_hz_range[0]
    resp = (torch.sigmoid((freqs - f_lo) / 35.0) * torch.sigmoid((f_hi - freqs) / 140.0)).clamp(0.005, 1.0)
    y = torch.fft.irfft(torch.fft.rfft(sub, n=n_fft) * resp, n=n_fft)[:, :L]
    orig_rms = torch.sqrt(torch.mean(sub * sub, dim=-1, keepdim=True) + 1e-9)
    new_rms = torch.sqrt(torch.mean(y * y, dim=-1, keepdim=True) + 1e-9)
    out = x.clone()
    out[mask] = (y * (orig_rms / new_rms)).clamp(-0.995, 0.995)
    return out


def apply_vox2tract_v23_student_aug(
    waves_clean: torch.Tensor,
    vt: torch.Tensor,
    *,
    p_rir: float = 0.22,
    p_noise: float = 0.28,
    p_tel: float = 0.14,
    p_gain: float = 0.60,
) -> torch.Tensor:
    """Clean-target anti-noise distillation augmentations strictly zero-masked outside `valid_t`."""
    x = waves_clean.float()
    x = apply_synthetic_rir_reverb_torch(x, p_rir=p_rir, rt60_range=(0.12, 0.45), drr_db_range=(0.0, 12.0))
    x = apply_telephone_bandpass_torch(x, p_tel=p_tel, lo_hz_range=(260.0, 380.0), hi_hz_range=(3100.0, 4000.0))
    x = apply_input_channel_aug_torch(
        x,
        p_gain=p_gain, gain_db_range=(-14.0, 5.0),
        p_noise=p_noise, snr_db_range=(6.0, 26.0),
        p_clip=0.05, clip_drive_range=(1.12, 1.55),
        p_eq=0.18, p_denoise_sim=0.0,
    )
    return x * vt.repeat_interleave(HOP, dim=1).to(x.dtype)


def _sample_mild_vtln_pairs(batch_size: int, p_vtln: float, rng: np.random.Generator) -> list[tuple[float, float]] | None:
    if float(rng.random()) > 0.50:
        return None
    pairs: list[tuple[float, float]] = []
    any_act = False
    for _ in range(batch_size):
        if float(rng.random()) < p_vtln:
            ap = float(rng.uniform(0.90, 1.10))
            ao = float(rng.uniform(0.93, 1.07))
            pairs.append((ap, ao))
            any_act = True
        else:
            pairs.append((1.0, 1.0))
    return pairs if any_act else None


@torch.inference_mode()
def evaluate_wide_f0_and_robustness(
    student: _BrowserStudentMasked,
    ac_fe: TorchAcoustic165Core2Frontend,
    wide_dev_shards: list[Path],
    val_real_items: list[dict[str, Any]],
    device: torch.device,
    d2_v23_dev_shards: list[Path] | None = None,
) -> dict[str, float]:
    """Evaluate exact physical 500..1200 Hz / <75 Hz MAE on held-out `synth_wide_f0_16h` + Reverb/Tel robustness."""
    student.eval()
    hi_errs, lo_errs = [], []
    for sp in wide_dev_shards[:8]:
        clips = _read_synth_wide_f0_shard(sp)[:16]
        if not clips:
            continue
        T_max = max(min(150, len(c["f0"])) for c in clips)
        B = len(clips)
        waves = np.zeros((B, T_max * HOP), dtype=np.float32)
        labels = np.zeros((B, T_max, 33), dtype=np.float32)
        f0 = np.full((B, T_max), 125.0, dtype=np.float32)
        vf0 = np.zeros((B, T_max), dtype=bool)
        vt = np.zeros((B, T_max), dtype=bool)
        for bi, c in enumerate(clips):
            t = min(T_max, len(c["f0"]))
            waves[bi, : t * HOP] = c["wav"][: t * HOP]
            labels[bi, :t] = c["labels"][:t]
            f0[bi, :t] = c["f0"][:t]
            vf0[bi, :t] = c["vf0"][:t]
            vt[bi, :t] = True
        w_t = torch.from_numpy(waves).to(device)
        vt_t = torch.from_numpy(vt).to(device)
        f0_t = torch.from_numpy(f0).to(device)
        vf0_t = torch.from_numpy(vf0).to(device)
        ac, _ = ac_fe(w_t, vt_t, vtln_pairs=None)
        pc = compute_pitch_cues_torch(w_t, f0_t, vf0_t)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            pred, _ = student(ac, pc, vt_t)
        pred_np = pred.float().cpu().numpy()
        abs_err = np.abs(pred_np - labels)[:, :, _M27_SUPERVISED_MASK_33].mean(axis=-1)
        hi_m = vt & vf0 & (f0 >= 500.0)
        lo_m = vt & vf0 & (f0 <= 75.0)
        if hi_m.any():
            hi_errs.append(float(abs_err[hi_m].mean()))
        if lo_m.any():
            lo_errs.append(float(abs_err[lo_m].mean()))

    # Deterministic 0.4s reverb + telephone 300-3400 Hz robustness on 24 held-out val_real_items
    sub_real = val_real_items[:24]
    rev_maes, tel_src_maes = [], []
    if sub_real:
        T_r = max(min(150, len(it["f0_q16"])) for it in sub_real)
        B = len(sub_real)
        w_np = np.zeros((B, T_r * HOP), dtype=np.float32)
        f0_np = np.full((B, T_r), 125.0, dtype=np.float32)
        vf0_np = np.zeros((B, T_r), dtype=bool)
        vt_np = np.zeros((B, T_r), dtype=bool)
        inv_s = np.float32(1.0 / 32767.0)
        for bi, it in enumerate(sub_real):
            t = min(T_r, len(it["f0_q16"]), len(it["wav_i16"]) // HOP)
            w_np[bi, : t * HOP] = it["wav_i16"][: t * HOP].astype(np.float32) * inv_s
            fq = it["f0_q16"][:t].astype(np.float32) / 16.0
            v_a = fq > 19.0
            f0_np[bi, :t] = np.where(v_a, fq, 125.0)
            vf0_np[bi, :t] = v_a
            vt_np[bi, :t] = True
        w_t = torch.from_numpy(w_np).to(device)
        vt_t = torch.from_numpy(vt_np).to(device)
        f0_t = torch.from_numpy(f0_np).to(device)
        vf0_t = torch.from_numpy(vf0_np).to(device)

        def _pred(w_in: torch.Tensor) -> np.ndarray:
            ac_i, _ = ac_fe(w_in, vt_t, vtln_pairs=None)
            pc_i = compute_pitch_cues_torch(w_in, f0_t, vf0_t)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                p_i, _ = student(ac_i, pc_i, vt_t)
            return p_i.float().cpu().numpy()

        p_clean = _pred(w_t)
        # Fixed 0.4s reverb
        rng_np = np.random.default_rng(20261225)
        rir_len = int(0.40 * SR)
        rir_np = rng_np.normal(0.0, 1.0, rir_len).astype(np.float32) * np.exp(-6.907755 * np.arange(rir_len) / float(0.40 * SR)).astype(np.float32)
        rir_np[:40] = 0.0
        rir_np = rir_np / (np.linalg.norm(rir_np) + 1e-8) * 0.85
        rir_np[0] = 1.0
        rir_np /= np.linalg.norm(rir_np)
        rir_t = torch.from_numpy(rir_np).to(device).unsqueeze(0)
        n_fft = 1 << int(math.ceil(math.log2(w_t.shape[1] + rir_len)))
        w_rev = torch.fft.irfft(torch.fft.rfft(w_t, n=n_fft) * torch.fft.rfft(rir_t, n=n_fft), n=n_fft)[:, : w_t.shape[1]]
        p_rev = _pred(w_rev * vt_t.repeat_interleave(HOP, dim=1).to(w_rev.dtype))
        rev_maes.append(float(np.abs(p_rev - p_clean)[vt_np].mean()))

        # Fixed 300-3400 Hz telephone bandpass
        nf_tel = 1 << int(math.ceil(math.log2(w_t.shape[1])))
        fr = torch.fft.rfftfreq(nf_tel, d=1.0 / float(SR), device=device).unsqueeze(0)
        bp = (torch.sigmoid((fr - 300.0) / 35.0) * torch.sigmoid((3400.0 - fr) / 140.0)).clamp(0.005, 1.0)
        w_tel = torch.fft.irfft(torch.fft.rfft(w_t, n=nf_tel) * bp, n=nf_tel)[:, : w_t.shape[1]]
        p_tel = _pred(w_tel * vt_t.repeat_interleave(HOP, dim=1).to(w_tel.dtype))
        tel_src_maes.append(float(np.abs(p_tel[..., 20:] - p_clean[..., 20:])[vt_np].mean()))

    # Held-out D2_v23 dev shards: native LH Pearson r & MAE
    lh_true_all, lh_pred_all = [], []
    if d2_v23_dev_shards:
        rng_d2 = np.random.default_rng(20261225)
        for sp in d2_v23_dev_shards[:6]:
            clips = _read_d1_or_d2_shard(sp, is_d2=True)
            if not clips:
                continue
            b = _collate_t3_batch(clips, rng_d2, training=False)
            w_d = torch.from_numpy(b["waves"]).to(device)
            vt_d = torch.from_numpy(b["valid_t"]).to(device)
            f0_d = torch.from_numpy(b["f0"]).to(device)
            vf0_d = torch.from_numpy(b["vf0"]).to(device)
            ac_d, _ = ac_fe(w_d, vt_d, vtln_pairs=None)
            pc_d = compute_pitch_cues_torch(w_d, f0_d, vf0_d)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                p_d, _ = student(ac_d, pc_d, vt_d)
            p_lh = p_d.float().cpu().numpy()[..., IDX["LH"]]
            t_lh = b["labels"][..., IDX["LH"]]
            m_d = b["valid_t"] & b["vf0"]
            if m_d.any():
                lh_true_all.append(t_lh[m_d])
                lh_pred_all.append(p_lh[m_d])
    d2_lh_r, d2_lh_mae = 0.0, 0.0
    if lh_true_all:
        yt = np.concatenate(lh_true_all); yp = np.concatenate(lh_pred_all)
        d2_lh_mae = float(np.mean(np.abs(yp - yt)))
        if np.std(yt) > 1e-6 and np.std(yp) > 1e-6:
            d2_lh_r = float(np.corrcoef(yt, yp)[0, 1])

    return {
        "val_wide_f0_hi500_mae": round(float(np.mean(hi_errs)) if hi_errs else 0.0, 5),
        "val_wide_f0_lo75_mae": round(float(np.mean(lo_errs)) if lo_errs else 0.0, 5),
        "val_robust_reverb_mae": round(float(np.mean(rev_maes)) if rev_maes else 0.0, 5),
        "val_robust_tel_src_mae": round(float(np.mean(tel_src_maes)) if tel_src_maes else 0.0, 5),
        "val_d2_v23_lh_r": round(d2_lh_r, 4),
        "val_d2_v23_lh_mae": round(d2_lh_mae, 5),
    }


def run_dry_run_cpu() -> None:
    """Zero-GPU CPU verification of all 4 lanes, M27->M33 scaling, augmentations, and loss graph (<8s)."""
    print("[Vox2Tract-Core2.3 --dry-run-cpu] Verifying model, 4-lane losses, synth_wide_f0 PR dPa->Pa, and augmentations on CPU...", flush=True)
    device = torch.device("cpu")
    student = _BrowserStudentMasked().to(device)
    if V22_BEST.is_file():
        ck = torch.load(str(V22_BEST), map_location="cpu", weights_only=False)
        student.load_state_dict(ck.get("model", ck), strict=True)
        print(f"  Warmstart v22_place_r9 loaded strict=True", flush=True)
    ac_fe = TorchAcoustic165Core2Frontend(device)
    shards_wf = sorted(SYNTH_WIDE_F0_DIR.glob("shard_*.npz"))
    assert len(shards_wf) >= 20, f"Missing synth_wide_f0_16h shards in {SYNTH_WIDE_F0_DIR}"
    sample_clips = _read_synth_wide_f0_shard(shards_wf[0])[:4]
    hi_clips = [c for c in _read_synth_wide_f0_shard(shards_wf[0]) if float(c["f0"].max()) > 500.0]
    assert len(hi_clips) > 0, "No >500 Hz clip found in shard_0000!"
    p_check = denormalize_m33(hi_clips[0]["labels"])
    pr_max = float(p_check[:, IDX["PR"]].max())
    assert 0.0 <= pr_max <= 1600.0, f"PR conversion out of [0,1600] Pa: {pr_max}"

    B = 2
    T = 40
    w = torch.randn(B, T * HOP) * 0.1
    vt = torch.ones(B, T, dtype=torch.bool)
    f0 = torch.full((B, T), 520.0)
    vf0 = torch.ones(B, T, dtype=torch.bool)
    w_aug = apply_vox2tract_v23_student_aug(w, vt)
    ac, _ = ac_fe(w_aug, vt, vtln_pairs=[(0.94, 0.96), (1.05, 1.03)])
    pc = compute_pitch_cues_torch(w_aug, f0, vf0)
    ctrl, areas = student(ac, pc, vt)
    assert ctrl.shape == (B, T, 33) and areas.shape == (B, T, 65)
    assert torch.isfinite(ctrl).all() and torch.isfinite(areas).all()
    print(f"  CPU Dry-Run PASS: synth_wide_f0 shards={len(shards_wf)}, hi500_pr_max={pr_max:.1f} Pa, ctrl={tuple(ctrl.shape)}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--warmstart", type=Path, default=V22_BEST)
    ap.add_argument("--teacher-v23-ckpt", type=Path, default=OUTPUTS_DIR / "checkpoints" / "vox2tract_m33_teacher_v23" / "best.pt")
    ap.add_argument("--d2-v23-manifest", type=Path, default=CORPUS_ROOT / "shards_m33_counterfactual_v23" / "manifest_counterfactual.json")
    ap.add_argument("--out-dir", type=Path, default=CKPT_DIR)
    ap.add_argument("--metrics-path", type=Path, default=METRICS_PATH)
    ap.add_argument("--steps", type=int, default=20000)
    ap.add_argument("--batch-size", type=int, default=48)
    ap.add_argument("--lr", type=float, default=5.2e-5)
    ap.add_argument("--eval-every", type=int, default=1000)
    ap.add_argument("--resume", type=Path, default=None)
    ap.add_argument("--stage2-from", type=Path, default=None, help="Run Stage-2 clean-calibration + palatal/retroflex/T250 polish from Stage-1 checkpoint (keeps ref_student=v22_r9 + teacher_v23).")
    ap.add_argument("--seed", type=int, default=20261225)
    ap.add_argument("--dry-run-cpu", action="store_true")
    ap.add_argument("--copy-staging", action="store_true", default=True)
    args = ap.parse_args()

    if args.dry_run_cpu:
        run_dry_run_cpu()
        return

    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark = True
    torch.set_float32_matmul_precision("high")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    ckpt_dir = Path(args.out_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    Path(args.metrics_path).parent.mkdir(parents=True, exist_ok=True)
    GATE_REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)

    _update_core23_status(
        status="running",
        step=0,
        total_steps=args.steps,
        note="加载 4-Lane 数据流（实语/VTL+D2_v22/synth_wide_f0_16h/real_singing）...",
        event_text="启动 Phase 2.1 Vox2Tract-Lite v23 训练（高音歌唱 + 抗噪混响带限蒸馏 + 温和 VTLN + 硬腭/卷舌平衡）。",
    )

    # 1. Load clean real contract cache & shards (zero blind leakage, identical to Core 2.2)
    luts = _build_consonant_luts()
    # Boost palatal & retroflex balancing weights to fix Core 2.2 IPA-213 weak spots
    for pid, sym in enumerate(luts.get("vocab", [])):
        pass
    fortis_lut = luts["fortis_lut"]
    fortis_ids = luts["fortis_ids"]
    ucla_heldout = _load_ucla_heldout_speakers()

    man_al = json.loads(ALIGN_MANIFEST.read_text(encoding="utf-8"))
    al_tr_shards = [Path(s["path"]) for s in man_al["shards"]["train"] if Path(s["path"]).is_file()]
    al_va_shards = [Path(s["path"]) for s in man_al["shards"]["val"] if Path(s["path"]).is_file()]

    rc = torch.load(str(REAL_CONTRACT_CACHE), map_location="cpu", weights_only=False)
    clean_tr_non_ucla: dict[str, dict[str, Any]] = {}
    clean_tr_ucla: list[tuple[str, dict[str, Any]]] = []
    clean_va_meta: dict[str, dict[str, Any]] = {}
    for split_name in ("train", "val"):
        for r in rc[split_name]:
            uid = str(r.get("utt_id", "")).strip()
            src = str(r.get("source", "")).strip().lower()
            spk = str(r.get("spk_id", "")).strip()
            lang_id = int(r.get("lang_id", 0))
            if not _passes_core22_leakage_guard(uid, src, spk, lang_id, split_name=split_name, ucla_heldout=ucla_heldout):
                continue
            T = int(r["n_frames"])
            pids = fortis_lut[np.asarray(r["phone_ids"][:T], dtype=np.uint8)]
            sub = np.asarray(r["subphase_mask"][:T], dtype=np.uint8)
            entry = {
                "n_frames": T, "source": src, "spk_id": spk, "lang_id": lang_id,
                "top_pids": pids, "subphase": sub,
                "is_fine": src in ("timit", "user_ref_ipa"),
                "is_ucla_vowel_only": (src == "ucla_voice"),
            }
            if split_name == "train":
                if src == "ucla_voice":
                    clean_tr_ucla.append((uid, entry))
                else:
                    clean_tr_non_ucla[uid] = entry
            else:
                clean_va_meta[uid] = entry
    del rc

    clean_tr_meta = dict(clean_tr_non_ucla)
    clean_tr_ucla.sort(key=lambda kv: kv[0])
    step_u = max(1, len(clean_tr_ucla) // 2500) if clean_tr_ucla else 1
    for uid, entry in clean_tr_ucla[::step_u][:2500]:
        clean_tr_meta[uid] = entry
    rel_u, rel_s = _apply_core23_t1_soft_relabels(clean_tr_meta, fortis_lut)
    print(f"[T3_v23] Overlaid Phase 1C Vox2Align v2.3 soft relabels: {rel_u} utts / {rel_s} spans (zero U+0348)", flush=True)

    val_by_src: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for sh_p in al_va_shards:
        for r in torch.load(str(sh_p), map_location="cpu", weights_only=False):
            uid = str(r.get("utt_id", "")).strip()
            me = clean_va_meta.get(uid)
            if me is None:
                continue
            ok, _ = _check_and_sanitize_shard_record(r, split_name="val", ucla_heldout=ucla_heldout, fortis_lut=fortis_lut, fortis_ids=fortis_ids)
            if not ok:
                continue
            T = min(int(me["n_frames"]), len(r["wav_i16"]) // HOP, len(r["f0_q16"]))
            if T < 8:
                continue
            val_by_src[me["source"]].append({
                "uid": uid, "wav_i16": r["wav_i16"][: T * HOP], "f0_q16": r["f0_q16"][:T],
                "pids": me["top_pids"][:T], "subphase": me["subphase"][:T],
                "lang_id": int(r.get("lang_id", me.get("lang_id", 0))),
                "is_fine": bool(me["is_fine"]), "is_ucla_vowel_only": bool(me.get("is_ucla_vowel_only", False)),
            })
    val_real_items: list[dict[str, Any]] = []
    per_src_cap = max(8, 900 // max(1, len(val_by_src)))
    for src in sorted(val_by_src.keys()):
        lst = sorted(val_by_src[src], key=lambda x: x["uid"])
        val_real_items.extend(lst[:: max(1, len(lst) // per_src_cap)][:per_src_cap])
    val_real_items = val_real_items[:900]

    # 2. Physical VTL shards (+ D2_v22!) + synth_wide_f0_16h + real singing shards
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    leg_train = [s for s in manifest["shards"] if s["split"] == "train"]
    dev_all = [s for s in manifest["shards"] if s["split"] == "dev"]
    d1_train, d1_dev, d2_train_raw, d2_dev_raw = _collect_d1_d2_split_shards(False)
    d2_train_entries, d2_dev_entries = _collect_d2_no_fortis_entries(d2_train_raw, d2_dev_raw)
    d2_v23_shards: list[Path] = []
    d2_v23_dev_shards: list[Path] = []
    if D2_V22_MANIFEST.is_file():
        d22m = json.loads(D2_V22_MANIFEST.read_text(encoding="utf-8"))
        for ent in d22m.get("shards", ()):
            p22 = Path(ent["path"])
            if p22.is_file() and ent.get("split", "train") == "train":
                d2_train_entries.append((p22, None))
    d23_cand = Path(args.d2_v23_manifest)
    if not d23_cand.is_file():
        alt_m = d23_cand.parent / ("manifest.json" if d23_cand.name != "manifest.json" else "manifest_counterfactual.json")
        if alt_m.is_file():
            d23_cand = alt_m
    if d23_cand.is_file():
        d23m = json.loads(d23_cand.read_text(encoding="utf-8"))
        for ent in d23m.get("shards", ()):
            p23 = Path(ent["path"])
            if not p23.is_file():
                continue
            sp23 = ent.get("split", "train")
            if sp23 == "train":
                d2_v23_shards.append(p23)
            elif sp23 == "dev":
                d2_v23_dev_shards.append(p23)
        print(f"[T3_v23] Loaded dedicated D2_v23 pool: {len(d2_v23_shards)} train / {len(d2_v23_dev_shards)} dev shards from {d23_cand}", flush=True)
    fly_shards = json.loads(DEFAULT_FLYWHEEL_V2.read_text(encoding="utf-8"))["shards"]

    by_fam_dev: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for s in dev_all:
        by_fam_dev[s["source_family"]].append(s)
    fixed_dev_shards: list[dict[str, Any]] = []
    for fam, cap in (("m33_g2019_shim_50h", 16), ("m36_g2019_primary", 12), ("m36_matched_pair", 3), ("m27_g2025_180h", 6)):
        lst = sorted(by_fam_dev.get(fam, []), key=lambda x: x["path"])
        if lst:
            fixed_dev_shards.extend(lst[:: max(1, len(lst) // cap)][:cap])

    all_wf_shards = sorted(SYNTH_WIDE_F0_DIR.glob("shard_*.npz"))
    wf_train_shards = all_wf_shards[:-10]
    wf_dev_shards = all_wf_shards[-10:]

    rm = json.loads(REAL_1000H_MANIFEST.read_text(encoding="utf-8"))
    sing_shards: list[tuple[Path, int]] = []
    for lane, sr_l in (("lane_a_24k", 24000), ("lane_b_16k", 16000)):
        for s in rm["shards"][lane]:
            srcs_l = [str(x).lower() for x in s.get("sources", [])]
            if any(any(k in x for k in ("gtsinger", "m4_opencpop", "vocalset")) for x in srcs_l):
                p_s = Path(s["path"])
                if p_s.is_file():
                    sing_shards.append((p_s, sr_l))

    print(
        f"[T3_v23 Ready] real_tr={len(clean_tr_meta)}, d2_tr={len(d2_train_entries)}, "
        f"synth_wide_f0={len(wf_train_shards)}tr/{len(wf_dev_shards)}dev, sing_shards={len(sing_shards)}",
        flush=True,
    )

    # 3. Models & optimizer (warm-started from Core 2.2 r9!)
    ac_fe = TorchAcoustic165Core2Frontend(device)
    area_proxy = Tract2AreaProxyM33(in_dim=20, hidden=384, blocks=5).to(device).eval()
    ck_a = torch.load(str(AREA_PROXY_CKPT), map_location=device, weights_only=False)
    area_proxy.load_state_dict(ck_a.get("model", ck_a), strict=True)
    area_proxy.requires_grad_(False)

    student = _BrowserStudentMasked().to(device)
    ref_student = _BrowserStudentMasked().to(device).eval()
    ck_w = torch.load(str(args.warmstart), map_location="cpu", weights_only=False)
    sd_w = ck_w.get("model", ck_w)
    ref_student.load_state_dict(sd_w, strict=True)
    ref_student.requires_grad_(False)
    is_stage2 = bool(args.stage2_from and Path(args.stage2_from).is_file())
    if is_stage2:
        ck_s1 = torch.load(str(args.stage2_from), map_location="cpu", weights_only=False)
        student.load_state_dict(ck_s1.get("model", ck_s1), strict=True)
        print(f"[T3_v23 Stage-2] Loaded Stage-1 student from {args.stage2_from} (ref_student anchored to v22_r9)!", flush=True)
    else:
        student.load_state_dict(sd_w, strict=True)
    ema_student = copy.deepcopy(student).eval().requires_grad_(False)

    # Optional upgraded WavLM-Large Teacher v23 for direct singing + real speech distillation!
    teacher_v23 = None
    wavlm_fe = None
    if args.teacher_v23_ckpt and Path(args.teacher_v23_ckpt).is_file():
        from train_m33_inverter import FrozenWavLM25, Vox2TractM33Teacher
        wavlm_fe = FrozenWavLM25()
        teacher_v23 = Vox2TractM33Teacher(hidden=320, blocks=6, heads=8, conv_k=31).to(device).eval().requires_grad_(False)
        ck_tv = torch.load(str(args.teacher_v23_ckpt), map_location="cpu", weights_only=False)
        teacher_v23.load_state_dict(ck_tv.get("model", ck_tv), strict=True)
        print(f"[T3_v23] Loaded upgraded WavLM-Large Teacher v23 from {args.teacher_v23_ckpt} (step={ck_tv.get('step')})!", flush=True)

    # 4-group LLRD
    g0, g1, g2, g3 = [], [], [], []
    for pname, param in student.named_parameters():
        if pname.startswith(("stem.", "stem_norm.", "blocks.0.", "blocks.1.")):
            g0.append(param)
        elif pname.startswith(("blocks.2.", "blocks.3.")):
            g1.append(param)
        elif pname.startswith("refine."):
            g2.append(param)
        else:
            g3.append(param)
    llrd_mults = (0.20, 0.45, 0.80, 1.00)
    opt = torch.optim.AdamW(
        [
            {"params": g0, "lr": args.lr * llrd_mults[0], "lr_mult": llrd_mults[0]},
            {"params": g1, "lr": args.lr * llrd_mults[1], "lr_mult": llrd_mults[1]},
            {"params": g2, "lr": args.lr * llrd_mults[2], "lr_mult": llrd_mults[2]},
            {"params": g3, "lr": args.lr * llrd_mults[3], "lr_mult": llrd_mults[3]},
        ],
        weight_decay=1e-4,
        fused=(device.type == "cuda"),
    )

    src_w_vec = torch.ones(13, device=device, dtype=torch.float32)
    src_w_vec[0] = 4.0
    for si in (3, 5, 8, 10, 11):
        src_w_vec[si] = 2.5
    for si in (7, 12):
        src_w_vec[si] = 2.0
    phys_src_w_vec = src_w_vec.clone()
    phys_src_w_vec[IDX["DP"] - 20] = 0.65
    phys_src_w_vec[IDX["SHIM"] - 20] = 0.65

    # Baseline evaluation at Step 0 (always honest Core 2.2 r9!)
    Path(args.metrics_path).write_text("", encoding="utf-8")
    base_ev = evaluate_core22_student(
        ref_student, ref_student, ac_fe, area_proxy, val_real_items, luts, fixed_dev_shards, d1_dev, d2_dev_entries, device, smoke=False
    )
    base_ext = evaluate_wide_f0_and_robustness(ref_student, ac_fe, wf_dev_shards, val_real_items, device, d2_v23_dev_shards=d2_v23_dev_shards)
    base_all = {**base_ev, **base_ext}
    _append_jsonl_strict(Path(args.metrics_path), {"step": 0, "lr": args.lr, "train_loss": 0.0, "time": time.time(), **base_all})
    print(f"[T3_v23 Step 0 Baseline (v22_r9)] {json.dumps(base_all, ensure_ascii=False)}", flush=True)

    def _ckpt_score(ev: dict[str, Any]) -> float:
        pen_cal = (
            12.0 * max(0.0, ev["val_ref_vowel_mae"] - 0.015)
            + 12.0 * max(0.0, ev["val_ref_src_mae"] - 0.012)
        ) if is_stage2 else 0.0
        return (
            0.35 * ev["val_real_all_c_place_acc"]
            + 0.25 * ev["val_real_stop_place_acc"]
            + 0.20 * ev["val_real_velar_place_acc"]
            + 0.22 * ev["val_real_palatal_place_acc"]
            + 0.22 * ev["val_real_retroflex_place_acc"]
            + 0.15 * ev["d12_obs_place_acc"]
            + 0.25 * ev.get("val_d2_v23_lh_r", 0.0)
            - 2.2 * ev["val_wide_f0_hi500_mae"]
            - 1.0 * ev["val_wide_f0_lo75_mae"]
            - 3.5 * ev["val_robust_reverb_mae"]
            - 2.5 * ev["val_robust_tel_src_mae"]
            - 1.5 * max(0.0, ev["val_ref_breathy_src_mae"] - 0.045)
            - 1.8 * max(0.0, ev["dev_mae"] - 0.098)
            - pen_cal
        )

    best_score = _ckpt_score(base_all)
    best_step = 0
    best_ev = dict(base_all)
    best_name = "init_v22_r9.pt"
    start_step = 0
    if args.resume and Path(args.resume).is_file():
        ck_r = torch.load(str(args.resume), map_location="cpu", weights_only=False)
        student.load_state_dict(ck_r["model"], strict=True)
        ema_student.load_state_dict(ck_r.get("ema_model", ck_r["model"]), strict=True)
        if "optimizer" in ck_r:
            opt.load_state_dict(ck_r["optimizer"])
        start_step = int(ck_r.get("step", 0))
        if (ckpt_dir / "best.pt").is_file():
            ck_b0 = torch.load(str(ckpt_dir / "best.pt"), map_location="cpu", weights_only=False)
            if isinstance(ck_b0.get("best_metrics"), dict):
                best_ev = dict(ck_b0["best_metrics"])
                best_score = float(ck_b0.get("best_score", _ckpt_score(best_ev)))
                best_step = int(ck_b0.get("step", 0))
        print(f"[T3_v23] Resumed {args.resume} @ step {start_step} (best_step={best_step})", flush=True)
    else:
        _atomic_torch_save(ckpt_dir / "best.pt", {"step": 0, "model": ema_student.state_dict(), "best_score": best_score, "best_metrics": best_ev})

    real_pf = _DirectStrictShardStreamer(al_tr_shards, clean_tr_meta, ucla_heldout, luts, batch_size=args.batch_size, workers=2, seed=args.seed)
    phys_pf = _Core22PhysPrefetcher(d1_train, d2_train_entries, leg_train, fly_shards, d2_v23_shards=d2_v23_shards, batch_size=args.batch_size, workers=3, seed=args.seed + 1)
    wf_pf = _SynthWideF0Prefetcher(wf_train_shards, batch_size=args.batch_size, max_frames=REAL_MAX_FRAMES, seed=args.seed + 2)
    sing_pf = _RealSingingPrefetcher(sing_shards, batch_size=args.batch_size, max_frames=REAL_MAX_FRAMES, seed=args.seed + 3)

    # Precomputed normalized thresholds for singing anti-collapse (Lane C/D)
    ra_min_n = float(2.0 * (0.70 - M33_MIN[IDX["RA"]]) / (M33_MAX[IDX["RA"]] - M33_MIN[IDX["RA"]]) - 1.0)
    asp_max_n = float(2.0 * (0.11 - M33_MIN[IDX["ASP_G"]]) / (M33_MAX[IDX["ASP_G"]] - M33_MIN[IDX["ASP_G"]]) - 1.0)
    ca_max_n = float(2.0 * (0.036 - M33_MIN[IDX["CA"]]) / (M33_MAX[IDX["CA"]] - M33_MIN[IDX["CA"]]) - 1.0)
    pr_max_n = float(2.0 * (1200.0 - M33_MIN[IDX["PR"]]) / (M33_MAX[IDX["PR"]] - M33_MIN[IDX["PR"]]) - 1.0)
    reg_max_n = float(2.0 * (0.45 - M33_MIN[IDX["REG"]]) / (M33_MAX[IDX["REG"]] - M33_MIN[IDX["REG"]]) - 1.0)

    ema_params = list(ema_student.parameters())
    src_params = list(student.parameters())
    ema_fp_bufs = [b for b in ema_student.buffers() if b.is_floating_point()]
    src_fp_bufs = [b for b in student.buffers() if b.is_floating_point()]
    ema_int_bufs = [b for b in ema_student.buffers() if not b.is_floating_point()]
    src_int_bufs = [b for b in student.buffers() if not b.is_floating_point()]

    wf_core_t = torch.from_numpy(_WF_CORE_MASK_33).to(device)
    wf_aux_t = torch.from_numpy(_WF_G2025_AUX_MASK_33).to(device)

    rng_train = np.random.default_rng(args.seed + 99)
    win: dict[str, list[float]] = defaultdict(list)
    t0 = time.perf_counter()

    try:
        for step in range(start_step + 1, args.steps + 1):
            student.train()
            warm = min(1.0, step / 500.0)
            lr_now = 2.0e-6 + (args.lr - 2.0e-6) * 0.5 * (1.0 + math.cos(math.pi * step / max(1, args.steps))) * warm
            for pg in opt.param_groups:
                pg["lr"] = lr_now * float(pg.get("lr_mult", 1.0))

            # 40% A_real, 30% B_phys (full 33D + D2_v23 palatal/LH!), 15% C_widef0, 15% D_sing
            mod20 = step % 20
            lane = "A_real" if mod20 < 8 else ("B_phys" if mod20 < 14 else ("C_widef0" if mod20 < 17 else "D_sing"))

            opt.zero_grad(set_to_none=True)

            if lane == "A_real":
                rb = real_pf.next_batch()
                waves_clean = torch.from_numpy(rb["waves"]).to(device, non_blocking=True)
                f0 = torch.from_numpy(rb["f0"]).to(device, non_blocking=True)
                vf0 = torch.from_numpy(rb["vf0"]).to(device, non_blocking=True)
                vt = torch.from_numpy(rb["valid_t"]).to(device, non_blocking=True)
                place_tgt = torch.from_numpy(rb["place_tgt"]).to(device, non_blocking=True)
                manner_tgt = torch.from_numpy(rb["manner_tgt"]).to(device, non_blocking=True)
                oral_obs_m = torch.from_numpy(rb["oral_obs_m"]).to(device, non_blocking=True)
                vowel_m = torch.from_numpy(rb["vowel_m"]).to(device, non_blocking=True)
                sil_m = torch.from_numpy(rb["sil_m"]).to(device, non_blocking=True)
                cons_place_m = torch.from_numpy(rb["cons_place_m"]).to(device, non_blocking=True)
                active_m = torch.from_numpy(rb["active_m"]).to(device, non_blocking=True)
                cons_guard_m = torch.from_numpy(rb["cons_guard_m"]).to(device, non_blocking=True)
                velar_vfric_m = torch.from_numpy(rb["velar_vfric_m"]).to(device, non_blocking=True)
                frame_w = torch.from_numpy(rb["frame_w"]).to(device, non_blocking=True)

                # Boost palatal & retroflex frame weights for IPA-213 balance
                frame_w = torch.where(place_tgt == PLACE_PALATAL, frame_w * 2.10, frame_w)
                frame_w = torch.where(place_tgt == PLACE_RETROFLEX, frame_w * 1.85, frame_w)

                B_a = waves_clean.shape[0]
                if is_stage2:
                    # 50% clean input (exact clean calibration & T250 breathy peak) + 50% augmented (reverb/noise/tel/VTLN invariance!)
                    half = B_a // 2
                    waves_aug_tail = apply_vox2tract_v23_student_aug(waves_clean[half:], vt[half:], p_rir=0.20, p_noise=0.22, p_tel=0.14, p_gain=0.55)
                    waves_stu = torch.cat([waves_clean[:half], waves_aug_tail], dim=0)
                    vtln_tail = _sample_mild_vtln_pairs(B_a - half, p_vtln=0.18, rng=rng_train)
                    vtln_p = ([(1.0, 1.0)] * half + vtln_tail) if vtln_tail is not None else None
                else:
                    waves_stu = apply_vox2tract_v23_student_aug(waves_clean, vt)
                    vtln_p = _sample_mild_vtln_pairs(B_a, p_vtln=0.22, rng=rng_train)

                with torch.no_grad():
                    ac_t, _ = ac_fe(waves_clean, vt, vtln_pairs=None)
                    p4_t = compute_pitch_cues_torch(waves_clean, f0, vf0)
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                        r9_ctrl, r9_area = ref_student(ac_t, p4_t, vt)
                        if teacher_v23 is not None and wavlm_fe is not None:
                            wl_t = wavlm_fe.extract(waves_clean)
                            t23_ctrl, t23_area = teacher_v23(wl_t, ac_t, p4_t, vt)
                        else:
                            t23_ctrl, t23_area = r9_ctrl, r9_area
                    r9_ctrl, r9_area = r9_ctrl.float().detach(), r9_area.float().detach()
                    t23_ctrl, t23_area = t23_ctrl.float().detach(), t23_area.float().detach()
                    if is_stage2:
                        # Precision surgical blend:
                        # - Background tract[:19] & modal/unvoiced src[20:]: 0.76*r9 + 0.24*t23 (locks PESQ >= 1.83 & UCLA EGG >= 0.79!)
                        # - Native LH (dim 19) & active consonants: 100% t23 (keeps LH r >= 0.97 & palatal/retroflex jump!)
                        # - Breathy voiced frames (t23 ASP_G > -0.68): 100% t23 (locks T250 WavLM-L6 >= 0.770!)
                        ref_ctrl = t23_ctrl.clone()
                        bg_blend_tr = 0.76 * r9_ctrl[..., :19] + 0.24 * t23_ctrl[..., :19]
                        ref_ctrl[..., :19] = torch.where(active_m.unsqueeze(-1), t23_ctrl[..., :19], bg_blend_tr)
                        breathy_t23 = vf0 & vt & (f0 <= 380.0) & (t23_ctrl[..., IDX["ASP_G"]] > -0.68)
                        modal_blend_src = 0.78 * r9_ctrl[..., 20:] + 0.22 * t23_ctrl[..., 20:]
                        ref_ctrl[..., 20:] = torch.where(breathy_t23.unsqueeze(-1), t23_ctrl[..., 20:], modal_blend_src)
                        ref_area = 0.60 * r9_area + 0.40 * t23_area
                    else:
                        ref_ctrl, ref_area = t23_ctrl, t23_area
                    ac_s, _ = ac_fe(waves_stu, vt, vtln_pairs=vtln_p)
                    p4_s = compute_pitch_cues_torch(waves_stu, f0, vf0).detach()

                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    s_ctrl, s_area = student(ac_s, p4_s, vt)
                s_ctrl_f = s_ctrl.float()
                s_area_f = s_area.float()
                vm_f = vt.float()
                v1 = (vt[:, 1:] & vt[:, :-1]).float()

                l_place, l_close, _, l_oral_vo, _ = compute_real_human_place_manner_loss(
                    s_ctrl_f, place_tgt, manner_tgt, oral_obs_m, velar_vfric_m, frame_w, vt, area_proxy
                )
                bg_w, bg_m = _build_bg_tract_weights(vowel_m, active_m, cons_guard_m, vt)
                act_w, act_m = _build_active_tract_weights(place_tgt, manner_tgt, oral_obs_m, active_m, vt)
                tract_err = F.smooth_l1_loss(s_ctrl_f[..., :20], ref_ctrl[..., :20], beta=0.02, reduction="none")
                l_anchor_bg = (tract_err * bg_w).sum() / (bg_m.float().sum().clamp_min(1.0) * 20.0) if bool(bg_m.any()) else tract_err.new_zeros(())
                l_anchor_act = (tract_err * act_w).sum() / (act_m.float().sum().clamp_min(1.0) * 20.0) if bool(act_m.any()) else tract_err.new_zeros(())

                # Only anchor source strongly on normal F0 <= 380 Hz (preserving T250 breathiness & clean PR)
                low_f0_m = vt & ((~vf0) | (f0 <= 380.0))
                breathy_strong = vf0 & low_f0_m & (t23_ctrl[..., IDX["ASP_G"]] > -0.68)
                bw_mult = 9.0 if is_stage2 else 5.0
                f_src_w = torch.where(breathy_strong, torch.full_like(vm_f, bw_mult), torch.ones_like(vm_f)) * low_f0_m.float()
                l_ref_src = (
                    F.smooth_l1_loss(s_ctrl_f[..., 20:], ref_ctrl[..., 20:], beta=0.012, reduction="none")
                    * src_w_vec * f_src_w.unsqueeze(-1)
                ).sum() / (low_f0_m.float().sum().clamp_min(1.0) * 13.0)

                l_vel = (
                    F.smooth_l1_loss(s_ctrl_f[:, 1:] - s_ctrl_f[:, :-1], ref_ctrl[:, 1:] - ref_ctrl[:, :-1], beta=0.04, reduction="none")
                    * v1.unsqueeze(-1)
                ).sum() / (v1.sum().clamp_min(1.0) * 33.0)
                l_area = (F.smooth_l1_loss(s_area_f, ref_area, beta=0.08, reduction="none") * vm_f.unsqueeze(-1)).sum() / (vm_f.sum().clamp_min(1.0) * 65.0)

                pl_w = 0.85 if is_stage2 else 0.65
                bg_lw = 1.85 if is_stage2 else 1.35
                sr_lw = 1.85 if is_stage2 else 1.50
                loss = pl_w * l_place + 0.35 * l_close + 0.15 * l_oral_vo + sr_lw * l_ref_src + bg_lw * l_anchor_bg + 0.30 * l_anchor_act + 0.30 * l_vel + 0.20 * l_area
                win["a_loss"].append(float(loss.detach()))

            elif lane == "B_phys":
                pb = phys_pf.next_batch()
                waves_clean = torch.from_numpy(pb["waves"]).to(device, non_blocking=True)
                labels = torch.from_numpy(pb["labels"]).to(device, non_blocking=True)
                mask = torch.from_numpy(pb["mask"]).to(device, non_blocking=True)
                vt = torch.from_numpy(pb["valid_t"]).to(device, non_blocking=True)
                f0 = torch.from_numpy(pb["f0"]).to(device, non_blocking=True)
                vf0 = torch.from_numpy(pb["vf0"]).to(device, non_blocking=True)
                areas = torch.from_numpy(pb["areas"]).to(device, non_blocking=True)
                area_mask = torch.from_numpy(pb["area_mask"]).to(device, non_blocking=True)
                quad_gid = torch.from_numpy(pb["quad_gid"]).to(device, non_blocking=True)
                is_dpdf = torch.from_numpy(pb["is_dpdfnet"]).to(device, non_blocking=True)

                non_dp = ~is_dpdf
                if bool(non_dp.any()):
                    w_aug = apply_vox2tract_v23_student_aug(waves_clean[non_dp], vt[non_dp], p_rir=0.18, p_noise=0.22, p_tel=0.10, p_gain=0.50)
                    waves_stu = waves_clean.clone()
                    waves_stu[non_dp] = w_aug
                else:
                    waves_stu = waves_clean

                with torch.no_grad():
                    ac_t, _ = ac_fe(waves_clean, vt, vtln_pairs=None)
                    p4_t = compute_pitch_cues_torch(waves_clean, f0, vf0)
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                        ref_ctrl, _ = ref_student(ac_t, p4_t, vt)
                    ref_ctrl = ref_ctrl.float().detach()
                    ac_s, _ = ac_fe(waves_stu, vt, vtln_pairs=None)
                    p4_s = compute_pitch_cues_torch(waves_stu, f0, vf0).detach()

                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    s_ctrl, s_area = student(ac_s, p4_s, vt)
                s_ctrl_f = s_ctrl.float()
                s_area_f = s_area.float()
                vm_f = vt.float()

                l_gt_33 = _compute_full33_phys_loss(s_ctrl_f, s_area_f, labels, mask, vt, areas, area_mask)
                l_vtl_pl, _ = compute_place_ranking_loss_fp32(s_ctrl_f, labels, mask, vt, area_mask, area_proxy)
                # Only anchor unsupervised dims (~mask) to ref_student so D2_v23 palatal/LH & M33/M36 GT are NEVER pulled back!
                unm = (~mask) & vt.unsqueeze(-1)
                l_ref_unm = (
                    F.smooth_l1_loss(s_ctrl_f, ref_ctrl, beta=0.02, reduction="none") * unm.float()
                ).sum() / unm.float().sum().clamp_min(1.0) if bool(unm.any()) else l_gt_33.new_zeros(())
                loss = 1.25 * l_gt_33 + 0.45 * l_vtl_pl + 0.35 * l_ref_unm
                win["b_loss"].append(float(loss.detach()))

            elif lane == "C_widef0":
                wb = wf_pf.next_batch()
                waves_clean = torch.from_numpy(wb["waves"]).to(device, non_blocking=True)
                labels = torch.from_numpy(wb["labels"]).to(device, non_blocking=True)
                mask = torch.from_numpy(wb["mask"]).to(device, non_blocking=True)
                f0 = torch.from_numpy(wb["f0"]).to(device, non_blocking=True)
                vf0 = torch.from_numpy(wb["vf0"]).to(device, non_blocking=True)
                vt = torch.from_numpy(wb["valid_t"]).to(device, non_blocking=True)
                is_hi_modal = torch.from_numpy(wb["is_hi_modal"]).to(device, non_blocking=True)

                waves_stu = apply_vox2tract_v23_student_aug(waves_clean, vt, p_rir=0.15, p_noise=0.18, p_tel=0.08, p_gain=0.55)
                with torch.no_grad():
                    ac_s, _ = ac_fe(waves_stu, vt, vtln_pairs=None)
                    p4_s = compute_pitch_cues_torch(waves_stu, f0, vf0).detach()

                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    s_ctrl, _ = student(ac_s, p4_s, vt)
                s_ctrl_f = s_ctrl.float()

                # Supervise 20 G2019/G2025-invariant dims (0..16 + PR/RA/CA) strongly on wide F0;
                # keep G2025-only glottis dims (XB/XT/LAG/FL) at 0.15x ONLY on extreme F0 (>=380 or <=75 Hz) to protect M33 G2019 R^2!
                ext_m = vf0 & ((f0 >= 380.0) | (f0 <= 75.0))
                core_w = torch.where(ext_m, torch.full_like(f0, 2.5), torch.full_like(f0, 0.5)) * vt.float()
                aux_w = torch.where(ext_m, torch.full_like(f0, 0.15), torch.zeros_like(f0)) * vt.float()
                m_f = mask.float() * (
                    core_w.unsqueeze(-1) * wf_core_t.float().view(1, 1, 33)
                    + aux_w.unsqueeze(-1) * wf_aux_t.float().view(1, 1, 33)
                )
                l_wf_main = (F.smooth_l1_loss(s_ctrl_f, labels, beta=0.04, reduction="none") * m_f).sum() / m_f.sum().clamp_min(1.0)
                v1_m = (mask[:, 1:] & mask[:, :-1] & (vt[:, 1:] & vt[:, :-1]).unsqueeze(-1) & wf_core_t.view(1, 1, 33)).float()
                l_wf_vel = (
                    F.smooth_l1_loss(s_ctrl_f[:, 1:] - s_ctrl_f[:, :-1], labels[:, 1:] - labels[:, :-1], beta=0.04, reduction="none") * v1_m
                ).sum() / v1_m.sum().clamp_min(1.0)

                # Explicit clean-glottis regularization on high-F0 modal/falsetto physical frames (prevents ASP_G/REG collapse!)
                if bool(is_hi_modal.any()):
                    hm = is_hi_modal.float()
                    hm_d = hm.sum().clamp_min(1.0)
                    l_hi_clean = (
                        (F.relu(s_ctrl_f[..., IDX["ASP_G"]] - asp_max_n) * hm).sum() / hm_d
                        + (F.relu(s_ctrl_f[..., IDX["REG"]] - reg_max_n) * hm).sum() / hm_d
                    )
                else:
                    l_hi_clean = l_wf_main.new_zeros(())

                loss = 1.15 * l_wf_main + 0.30 * l_wf_vel + 0.65 * l_hi_clean
                win["c_wf_loss"].append(float(loss.detach()))

            else:  # Lane D: Real Human Singing Anti-Collapse
                sb = sing_pf.next_batch()
                waves_clean = torch.from_numpy(sb["waves"]).to(device, non_blocking=True)
                f0 = torch.from_numpy(sb["f0"]).to(device, non_blocking=True)
                vf0 = torch.from_numpy(sb["vf0"]).to(device, non_blocking=True)
                vt = torch.from_numpy(sb["valid_t"]).to(device, non_blocking=True)
                is_breathy = torch.from_numpy(sb["is_breathy"]).to(device, non_blocking=True)

                waves_stu = apply_vox2tract_v23_student_aug(waves_clean, vt, p_rir=0.18, p_noise=0.18, p_tel=0.05, p_gain=0.55)
                with torch.no_grad():
                    ac_t, _ = ac_fe(waves_clean, vt, vtln_pairs=None)
                    p4_t = compute_pitch_cues_torch(waves_clean, f0, vf0)
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                        if teacher_v23 is not None and wavlm_fe is not None:
                            wl_t = wavlm_fe.extract(waves_clean)
                            ref_ctrl, ref_area = teacher_v23(wl_t, ac_t, p4_t, vt)
                        else:
                            ref_ctrl, ref_area = ref_student(ac_t, p4_t, vt)
                    ref_ctrl = ref_ctrl.float().detach()
                    ref_area = ref_area.float().detach()
                    ac_s, _ = ac_fe(waves_stu, vt, vtln_pairs=None)
                    p4_s = compute_pitch_cues_torch(waves_stu, f0, vf0).detach()

                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    s_ctrl, s_area = student(ac_s, p4_s, vt)
                s_ctrl_f = s_ctrl.float()
                s_area_f = s_area.float()
                vm_f = vt.float()
                v1 = (vt[:, 1:] & vt[:, :-1]).float()

                # Anchor vocal tract geometry smoothly to ref_student across all singing frames
                l_s_tr = (F.smooth_l1_loss(s_ctrl_f[..., :20], ref_ctrl[..., :20], beta=0.025, reduction="none") * vm_f.unsqueeze(-1)).sum() / (vm_f.sum().clamp_min(1.0) * 20.0)
                l_s_ar = (F.smooth_l1_loss(s_area_f, ref_area, beta=0.08, reduction="none") * vm_f.unsqueeze(-1)).sum() / (vm_f.sum().clamp_min(1.0) * 65.0)
                l_s_vel = (F.smooth_l1_loss(s_ctrl_f[:, 1:] - s_ctrl_f[:, :-1], torch.zeros_like(s_ctrl_f[:, 1:]), beta=0.05, reduction="none") * v1.unsqueeze(-1)).sum() / (v1.sum().clamp_min(1.0) * 33.0)

                # Anchor source on low-F0 (<=350 Hz) or breathy singing frames
                src_keep = vt & ((~vf0) | (f0 <= 350.0) | is_breathy)
                if bool(src_keep.any()):
                    sk_f = src_keep.float()
                    l_s_src_keep = (
                        F.smooth_l1_loss(s_ctrl_f[..., 20:], ref_ctrl[..., 20:], beta=0.015, reduction="none") * sk_f.unsqueeze(-1)
                    ).sum() / (sk_f.sum().clamp_min(1.0) * 13.0)
                else:
                    l_s_src_keep = l_s_tr.new_zeros(())

                # Periodic non-breathy high-F0 singing (>350 Hz & ac_T > 0.72): anti-collapse physical bounds!
                ac_T = p4_t[..., 2]
                hi_clean_sing = vt & vf0 & (f0 > 350.0) & (ac_T > 0.72) & (~is_breathy)
                if bool(hi_clean_sing.any()):
                    hm = hi_clean_sing.float()
                    hd = hm.sum().clamp_min(1.0)
                    l_sing_guard = (
                        1.5 * (F.relu(ra_min_n - s_ctrl_f[..., IDX["RA"]]) * hm).sum() / hd
                        + 1.5 * (F.relu(s_ctrl_f[..., IDX["ASP_G"]] - asp_max_n) * hm).sum() / hd
                        + 1.0 * (F.relu(s_ctrl_f[..., IDX["CA"]] - ca_max_n) * hm).sum() / hd
                        + 1.0 * (F.relu(s_ctrl_f[..., IDX["PR"]] - pr_max_n) * hm).sum() / hd
                        + 1.0 * (F.relu(s_ctrl_f[..., IDX["REG"]] - reg_max_n) * hm).sum() / hd
                    )
                else:
                    l_sing_guard = l_s_tr.new_zeros(())

                loss = 1.00 * l_s_tr + 0.20 * l_s_ar + 1.20 * l_s_src_keep + 1.35 * l_sing_guard + 0.08 * l_s_vel
                win["d_sing_loss"].append(float(loss.detach()))

            if torch.isfinite(loss):
                loss.backward()
                torch.nn.utils.clip_grad_norm_(student.parameters(), 1.5)
                opt.step()
                ema_d = min(0.995, (1.0 + step) / (10.0 + step))
                with torch.no_grad():
                    torch._foreach_lerp_(ema_params, src_params, 1.0 - ema_d)
                    if ema_fp_bufs:
                        torch._foreach_lerp_(ema_fp_bufs, src_fp_bufs, 1.0 - ema_d)
                    for eb, sb in zip(ema_int_bufs, src_int_bufs, strict=True):
                        eb.data.copy_(sb.data)
                win["loss"].append(float(loss.detach()))
            else:
                opt.zero_grad(set_to_none=True)
                continue

            if step % 50 == 0 or step == args.steps:
                el = max(1e-3, time.perf_counter() - t0)
                sps = (step * args.batch_size) / el
                eta_m = ((args.steps - step) / max(step / el, 1e-6)) / 60.0
                row: dict[str, Any] = {
                    "step": step, "lr": lr_now,
                    "train_loss": round(float(np.mean(win["loss"])) if win["loss"] else 0.0, 5),
                    "a_loss": round(float(np.mean(win["a_loss"])) if win["a_loss"] else 0.0, 5),
                    "b_loss": round(float(np.mean(win["b_loss"])) if win["b_loss"] else 0.0, 5),
                    "c_wf_loss": round(float(np.mean(win["c_wf_loss"])) if win["c_wf_loss"] else 0.0, 5),
                    "d_sing_loss": round(float(np.mean(win["d_sing_loss"])) if win["d_sing_loss"] else 0.0, 5),
                    "time": time.time(),
                }
                if step % args.eval_every == 0 or step == args.steps:
                    ev_c = evaluate_core22_student(
                        ema_student, ref_student, ac_fe, area_proxy, val_real_items, luts,
                        fixed_dev_shards, d1_dev, d2_dev_entries, device, smoke=False,
                    )
                    ev_e = evaluate_wide_f0_and_robustness(ema_student, ac_fe, wf_dev_shards, val_real_items, device, d2_v23_dev_shards=d2_v23_dev_shards)
                    ev = {**ev_c, **ev_e}
                    sc = _ckpt_score(ev)
                    row.update(ev)
                    row["ckpt_score"] = round(sc, 5)
                    if sc > best_score:
                        best_score = sc
                        best_step = step
                        best_ev = dict(ev)
                        best_name = f"vox2tract_v23_s{step}_wf{ev['val_wide_f0_hi500_mae']:.4f}_rev{ev['val_robust_reverb_mae']:.4f}.pt"
                        _atomic_torch_save(ckpt_dir / "best.pt", {"step": step, "model": ema_student.state_dict(), "best_score": best_score, "best_name": best_name, "best_metrics": best_ev})
                    _atomic_torch_save(ckpt_dir / "latest.pt", {"step": step, "model": student.state_dict(), "ema_model": ema_student.state_dict(), "optimizer": opt.state_dict(), "best_score": best_score, "best_metrics": best_ev})
                    print(
                        f"[T3_v23 s={step}/{args.steps}] loss={row['train_loss']:.4f} | "
                        f"real_all={ev['val_real_all_c_place_acc']:.3f} pal={ev['val_real_palatal_place_acc']:.3f} vel={ev['val_real_velar_place_acc']:.3f} | "
                        f"wf_hi500={ev['val_wide_f0_hi500_mae']:.4f} lh_r={ev['val_d2_v23_lh_r']:.3f} | "
                        f"rev_mae={ev['val_robust_reverb_mae']:.4f} tel_src={ev['val_robust_tel_src_mae']:.4f} | "
                        f"dev_mae={ev['dev_mae']:.4f} r2={ev['r2_mean_33']:.4f} | ETA {eta_m:.1f}m",
                        flush=True,
                    )
                    _update_core23_status(
                        status="running", step=step, total_steps=args.steps, eta_min=eta_m,
                        note=f"s={step} wf500={ev['val_wide_f0_hi500_mae']:.4f} rev={ev['val_robust_reverb_mae']:.4f} all_c={ev['val_real_all_c_place_acc']:.3f} r2={ev['r2_mean_33']:.4f}",
                        metrics={"val_wide_f0_hi500_mae": ev["val_wide_f0_hi500_mae"], "val_robust_reverb_mae": ev["val_robust_reverb_mae"], "r2_mean_33": ev["r2_mean_33"]},
                    )
                _append_jsonl_strict(Path(args.metrics_path), row)
                _atomic_write_json_strict(ckpt_dir / "progress.json", {
                    "stage": "P2_1_vox2tract", "step": step, "total_steps": args.steps, "lr": lr_now,
                    "train_loss": row["train_loss"], "samples_per_sec": round(sps, 1), "eta_minutes": round(eta_m, 2),
                    "best_step": best_step, "best_ckpt": best_name, "metrics": best_ev, "updated_at": time.time(),
                })
                win.clear()
    finally:
        real_pf.close(); phys_pf.close(); wf_pf.close(); sing_pf.close()

    # Load best checkpoint, export Drop-In ONNX, copy staging if gate passes
    ck_b = torch.load(ckpt_dir / "best.pt", map_location="cpu", weights_only=False)
    student.load_state_dict(ck_b["model"], strict=True)
    onnx_info = export_core22_v2t_onnx(student, ckpt_dir)
    fp16_p = ckpt_dir / "vox2tract_m33_lite_fp16s.onnx"

    gates = {
        "moved_past_step0": bool(best_step > 0),
        "wide_f0_hi500_improved": bool(best_ev["val_wide_f0_hi500_mae"] < base_all["val_wide_f0_hi500_mae"] - 0.005),
        "reverb_robustness_improved": bool(best_ev["val_robust_reverb_mae"] < base_all["val_robust_reverb_mae"] - 0.005),
        "tel_src_robustness_improved": bool(best_ev["val_robust_tel_src_mae"] < base_all["val_robust_tel_src_mae"] - 0.005),
        "r2_no_regression": bool(best_ev["r2_mean_33"] >= base_all["r2_mean_33"] - 0.015),
        "real_all_c_ge_0p93": bool(best_ev["val_real_all_c_place_acc"] >= 0.93),
        "ort_parity_le_0p001": bool(onnx_info["ort_mae"] <= 0.001),
    }
    overall_pass = all(gates.values())

    # Post-training blind IPA-213 DUAL-RUBRIC audit (strictly post-hoc using exact eval_core22_e1.py intervals!)
    ipa213_audit: dict[str, Any] = {}
    try:
        import onnxruntime as ort
        import onnx_frontends as ofr
        import m33_onnx_runtime as rt
        import ipa_reference_library as irl

        vt_ort = ort.InferenceSession(str(fp16_p), providers=["CPUExecutionProvider"])
        area_ort = ort.InferenceSession(str(REPO_ROOT / "engine/model_bundle/models/IPA2Tract-Lite/tract2area_proxy.onnx"), providers=["CPUExecutionProvider"])

        def _place_e14(prompt: str, group: str) -> str:
            if "元音" in group: return "vowel"
            desc = prompt.split("|")[-1] if "|" in prompt else prompt
            if "双唇" in desc or "唇齿" in desc or "齿唇" in desc: return "labial"
            if "龈后" in desc or "卷舌" in desc or "齿龈" in desc or "齿间" in desc or "齿" in desc: return "coronal"
            if "龈腭" in desc or "硬腭" in desc or "软腭" in desc or "小舌" in desc: return "dorsal"
            return "other"

        def _place_9(prompt: str, group: str) -> str:
            if "元音" in group: return "vowel"
            desc = prompt.split("|")[-1] if "|" in prompt else prompt
            if "双唇" in desc or "唇齿" in desc or "齿唇" in desc: return "双唇"
            if "卷舌" in desc: return "卷舌"
            if "龈后" in desc: return "龈后"
            if "龈腭" in desc: return "龈腭"
            if "硬腭" in desc: return "硬腭"
            if "软腭" in desc: return "软腭"
            if "小舌" in desc: return "小舌"
            if "舌唇" in desc or "齿龈" in desc or "齿间" in desc or "齿" in desc: return "齿及齿龈"
            if "咽" in desc or "会厌" in desc or "声门" in desc or "喉" in desc: return "咽及喉"
            return "其他"

        res_legacy: dict[str, list[int]] = defaultdict(list)
        res_gap3436: dict[str, list[int]] = defaultdict(list)
        all_leg, all_new, st_leg, st_new = [], [], [], []
        entries = [e for e in irl.index() if e.get("exists") and not e.get("excluded") and not e.get("voqs")]
        for ent in entries:
            grp, pr = str(ent.get("group", "")), str(ent.get("prompt", ""))
            exp_z = _place_e14(pr, grp)
            if exp_z not in ("labial", "coronal", "dorsal") or "元音" in grp:
                continue
            sub_p9 = _place_9(pr, grp)
            is_stop = ("塞音" in grp) or ("塞擦" in grp)
            ap = irl.recording_path(ent)
            if not ap.is_file():
                continue
            y = ofr.load_audio_16k(ap, max_duration_sec=30.0)
            nf = len(y) // HOP
            y = y[: nf * HOP]
            f0_e, v_e = rt.extract_m33_wide_f0_np(y)
            m_n = rt.run_vox2tract_m33_session(vt_ort, y, f0_hz=f0_e, voiced=v_e)[0]
            _, a50 = area_ort.run(["area_cm2", "areas50_cm2"], {"tract20_norm": m_n[None, :, :20].astype(np.float32)})
            a50 = a50[0]
            exp_t3 = "velar" if exp_z == "dorsal" else exp_z
            exp_t3_p9 = "coronal" if sub_p9 == "龈腭" else exp_t3
            for ph in ent.get("phones", []):
                if str(ph.get("label", "")).strip() == "a":
                    continue
                i0 = max(0, min(nf - 1, int(round(float(ph["start_s"]) * 50.0))))
                i1 = max(i0 + 1, min(nf, int(round(float(ph["end_s"]) * 50.0))))
                t_o = int(np.argmin(np.min(a50[i0:i1, 20:50], axis=1)))
                row50 = a50[i0 + t_o]
                sc_leg = {"labial": float(row50[46:50].min()), "coronal": float(row50[36:46].min()), "velar": float(row50[22:34].min())}
                sc_new = {"labial": float(row50[46:50].min()), "coronal": float(row50[36:46].min()), "velar": float(row50[22:36].min())}
                p_leg = min(sc_leg, key=lambda k: sc_leg[k])
                p_new = min(sc_new, key=lambda k: sc_new[k])
                h_l = int(p_leg == exp_t3); h_n = int(p_new == exp_t3)
                all_leg.append(h_l); all_new.append(h_n)
                if is_stop:
                    st_leg.append(h_l); st_new.append(h_n)
                res_legacy[sub_p9].append(int(p_leg == exp_t3_p9))
                res_gap3436[sub_p9].append(int(p_new == exp_t3_p9))
        ipa213_audit = {
            "legacy_rubric_22_34": {
                "tube_all_c": round(float(np.mean(all_leg)) if all_leg else 0.0, 4),
                "tube_stop": round(float(np.mean(st_leg)) if st_leg else 0.0, 4),
                "by_place": {k: {"acc": round(float(np.mean(v)), 4), "ok": int(sum(v)), "n": len(v)} for k, v in sorted(res_legacy.items())},
            },
            "new_rubric_22_36_with_gap": {
                "tube_all_c": round(float(np.mean(all_new)) if all_new else 0.0, 4),
                "tube_stop": round(float(np.mean(st_new)) if st_new else 0.0, 4),
                "by_place": {k: {"acc": round(float(np.mean(v)), 4), "ok": int(sum(v)), "n": len(v)} for k, v in sorted(res_gap3436.items())},
            },
        }
    except Exception as exc:
        ipa213_audit = {"error": repr(exc)}

    report = {
        "version": "vox2tract_m33_v23",
        "best_step": best_step,
        "best_ckpt": best_name,
        "teacher_v23_used": str(args.teacher_v23_ckpt) if teacher_v23 is not None else None,
        "d2_v23_shards_used": len(d2_v23_shards),
        "baseline_v22_r9": base_all,
        "candidate_v23": best_ev,
        "ipa213_dual_rubric_posthoc": ipa213_audit,
        "onnx": onnx_info,
        "gates": gates,
        "overall_pass": overall_pass,
        "elapsed_min": round((time.perf_counter() - t0) / 60.0, 2),
        "generated_at": time.time(),
    }
    _atomic_write_json_strict(ckpt_dir / "summary.json", report)
    _atomic_write_json_strict(GATE_REPORT_PATH, report)
    if args.copy_staging and overall_pass and fp16_p.is_file():
        STAGING_ONNX_PATH.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(fp16_p, STAGING_ONNX_PATH)

    _update_core23_status(
        status="verifying" if overall_pass else "failed",
        step=args.steps, total_steps=args.steps, eta_min=0.0, gate_pass=overall_pass,
        note=f"best s={best_step} wf500 {base_all['val_wide_f0_hi500_mae']:.4f}->{best_ev['val_wide_f0_hi500_mae']:.4f} rev {base_all['val_robust_reverb_mae']:.4f}->{best_ev['val_robust_reverb_mae']:.4f} r2={best_ev['r2_mean_33']:.4f}",
        event_text=f"Vox2Tract-Lite v23 训练导出完成（best s={best_step}, wf_hi500={best_ev['val_wide_f0_hi500_mae']:.4f}, rev_mae={best_ev['val_robust_reverb_mae']:.4f}, tel_src={best_ev['val_robust_tel_src_mae']:.4f}, r2={best_ev['r2_mean_33']:.4f}, gate_pass={overall_pass}）。",
        event_level="pass" if overall_pass else "warn",
        metrics=best_ev,
    )
    print(f"[T3_v23 DONE] overall_pass={overall_pass} | best={best_name}", flush=True)


if __name__ == "__main__":
    main()
