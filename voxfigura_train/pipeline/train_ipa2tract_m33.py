"""Phase 5C: IPA2Tract-M33 — Strict Narrow-IPA 32d + Canonical 33d Pose Prior -> Dynamic 33d Vocal-Tract Trajectory.

Trains a ~6.9M Conformer + BiGRU residual trajectory generator mapping 50 Hz frame-aligned narrow-IPA
sequences (`phon_feat_32 + pos_cue_4 + f0_norm + voiced + x_base_33 + pin_mask_33`, 104 dims) to
full 33-dim R21+G2019 vocal-tract + phonation trajectories (`x_hat_33 in [-1, 1]`).

Training data (maximum available highest-quality narrow-IPA + 12-trill data):
  1. Up to 42,000 balanced multilingual real-human narrow-IPA utterances from `Vox2Align-M33` shards
     (ZH, EN, JA L3, KO, AR, FA, Singing, World), cleanly tagged on GPU by promoted
     `Vox2Tract-M33 R2-Trill Teacher (step 62,000)` using a safe <=1,400-frame batch budget (zero OOM!).
  2. 15% mixed 8.00 h 12/12-Calibrated Narrow-IPA + Trill Pack (`shards_m33_narrow_trill_8h`) via
     sparse keyframe anchor inpainting so all 12 trills (`T20`) & rare constrictions are razor-sharp!
  3. Differentiable `Tract2Area-Proxy-M33` 6-zone constriction-area constraint loss (stops close cleanly,
     fricatives hold tight constriction, vowels remain open!).
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import json
import math
import os
from pathlib import Path
import sys

# VoxFigura-Core-Training self-contained path bootstrap
from voxfigura_train.config import bootstrap_paths as _vf_bootstrap_paths
_vf_bootstrap_paths()
import time
from typing import Any, Dict, List, Optional, Tuple
import unicodedata
from uuid import uuid4

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent
REPO_ROOT = ROOT.parents[1]
ENGINE_SRC = REPO_ROOT / "engine" / "model_bundle" / "src"
TT3_SRC = Path(__file__).resolve().parents[1]
for p in (str(ROOT), str(ENGINE_SRC), str(TT3_SRC)):
    if Path(p).is_dir() and p not in sys.path:
        sys.path.insert(0, p)

import train_m33_inverter as tm  # noqa: E402
from m33_contract import M33_INDEX as IDX, M33_NAMES, normalize_m33  # noqa: E402
from train_tract2area_m33 import Tract2AreaProxyM33  # noqa: E402
from tt3.models import ConformerBlock  # noqa: E402
from vox2align_m33_vocab import (  # noqa: E402
    ALIGN_M33_VOCAB,
    LANG_EN as AL_EN,
    LANG_NAMES,
    LANG_SING_EN as AL_SING_EN,
    LANG_SING_ZH as AL_SING_ZH,
    LANG_ZH as AL_ZH,
    SIL_ID,
    VOCAB_SIZE,
    build_vocab_feat32_matrix,
    ipa_to_phon_features_32_checked,
    normalize_ipa_to_id,
)
from kf_ipa_synth.phonetics import default_organ_mask  # noqa: E402
from wide_f0_frontend import _load_swift_f0_cls, compute_pitch_cues_torch  # noqa: E402

OOV_REF_PID = 255  # Sentinel uint8 ID for OOV IPA+ narrow symbols (VOCAB_SIZE=252 < 255)

CORPUS_ROOT = Path(os.environ.get("M33_CORPUS_ROOT", os.environ.get("VOXFIGURA_DATA_ROOT", "data")))
ALIGN_MANIFEST = CORPUS_ROOT / "vox2align_m33_shards_v2_strict" / "manifest_align_m33.json"
STRICT_REF_JSONL = CORPUS_ROOT / "strict_narrow_clean_v1" / "segments" / "ipa_single_phone_ref_clean.jsonl.gz"
NARROW_TRILL_MANIFEST = CORPUS_ROOT / "shards_m33_narrow_trill_8h" / "manifest_narrow_trill.json"
TEACHER_CACHE_PT = CORPUS_ROOT / "ipa2tract_m33_teacher_cache_v4_strict_narrow.pt"
TEACHER_CKPT = ROOT / "outputs" / "checkpoints" / "vox2tract_m33_stage4_r2_trill" / "best.pt"
ALIGNER_CKPT = ROOT / "outputs" / "checkpoints" / "vox2align_m33_v2_strict" / "best.pt"
AREA_CKPT = ROOT / "outputs" / "checkpoints" / "tract2area_m33" / "best.pt"
OUTPUTS_DIR = ROOT / "outputs"
CKPT_DIR = OUTPUTS_DIR / "checkpoints" / "ipa2tract_m33_v3_strict"
METRICS_PATH = OUTPUTS_DIR / "metrics" / "ipa2tract_v3_strict.jsonl"

HOP = 320
COND_DIM = 32 + 4 + 2 + 33 + 33  # 104


def atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(payload, ensure_ascii=False, indent=2)
    tmp = path.with_suffix(f".{uuid4().hex[:8]}.tmp")
    tmp.write_text(text, encoding="utf-8")
    for attempt in range(30):
        try:
            os.replace(tmp, path)
            return
        except PermissionError:
            time.sleep(0.05 * (1 + attempt // 5))
    try:
        path.write_text(text, encoding="utf-8")
    except OSError:
        pass
    tmp.unlink(missing_ok=True)


def append_jsonl(path: Path, row: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")


# ---------------------------------------------------------------------------
# Model: IPA2Tract-M33 (6L Conformer d=256 + BiGRU Residual Generator, ~6.9M)
# ---------------------------------------------------------------------------
class IPA2TractM33(nn.Module):
    def __init__(
        self,
        cond_dim: int = COND_DIM,
        hidden: int = 256,
        blocks: int = 6,
        heads: int = 4,
        conv_k: int = 15,
        dropout: float = 0.08,
    ) -> None:
        super().__init__()
        self.cond_dim = int(cond_dim)
        self.in_proj = nn.Sequential(
            nn.Linear(cond_dim, hidden),
            nn.LayerNorm(hidden),
            nn.GELU(),
        )
        self.blocks = nn.ModuleList([
            ConformerBlock(dim=hidden, heads=heads, ff_mult=4, conv_kernel_size=conv_k, dropout=dropout)
            for _ in range(blocks)
        ])
        for blk in self.blocks:
            blk.conv.bn = nn.GroupNorm(8, blk.conv.dw.in_channels)
        self.gru = nn.GRU(hidden, hidden // 2, num_layers=1, batch_first=True, bidirectional=True)
        self.out_norm = nn.LayerNorm(hidden)
        self.delta_head = nn.Sequential(
            nn.Linear(hidden, hidden),
            nn.GELU(),
            nn.Linear(hidden, 33),
        )
        nn.init.zeros_(self.delta_head[-1].weight)
        nn.init.zeros_(self.delta_head[-1].bias)

    def forward(
        self,
        cond_104: torch.Tensor,
        x_base_33: torch.Tensor,
        pin_mask_33: torch.Tensor,
        valid_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        h = self.in_proj(cond_104)
        vm_b = (valid_mask > 0.5) if valid_mask is not None else None
        for blk in self.blocks:
            h = blk(h, valid_mask=vm_b)
        if valid_mask is not None:
            lens = valid_mask.sum(dim=1).long().clamp(min=1).cpu()
            packed = nn.utils.rnn.pack_padded_sequence(h, lens, batch_first=True, enforce_sorted=False)
            g_out, _ = self.gru(packed)
            g_out, _ = nn.utils.rnn.pad_packed_sequence(g_out, batch_first=True, total_length=h.shape[1])
            h = self.out_norm(h + g_out) * valid_mask.unsqueeze(-1).to(h.dtype)
        else:
            g_out, _ = self.gru(h)
            h = self.out_norm(h + g_out)
        delta = self.delta_head(h)
        # Respect user/VoQS organ pins smoothly while allowing free coarticulation on unpinned dims
        eff_delta = delta * (1.0 - 0.90 * pin_mask_33.to(delta.dtype))
        x_hat = torch.clamp(x_base_33.to(delta.dtype) + eff_delta, -1.0, 1.0)
        return x_hat, delta


class _IPA2TractOnnxWrapper(nn.Module):
    def __init__(self, m: IPA2TractM33) -> None:
        super().__init__()
        self.m = m

    def forward(
        self,
        cond_104: torch.Tensor,
        x_base_33: torch.Tensor,
        pin_mask_33: torch.Tensor,
    ) -> torch.Tensor:
        x_hat, _ = self.m(cond_104, x_base_33, pin_mask_33, valid_mask=None)
        return x_hat


# ---------------------------------------------------------------------------
# Strict Narrow-IPA Conversion & Ultra-Strict Tier-2 Forced-Alignment QC
# ---------------------------------------------------------------------------
_EN_VOWEL_IDS = {
    pid for sym in (
        "i", "y", "ɨ", "ʉ", "ɯ", "u", "ɪ", "ʏ", "ʊ",
        "e", "ø", "ɘ", "ɵ", "ɤ", "o", "ə", "ɛ", "œ",
        "ɜ", "ɞ", "ʌ", "ɔ", "æ", "ɐ", "a", "ɶ", "ɑ", "ɒ", "ɚ", "ɝ",
    )
    for pid in (normalize_ipa_to_id(sym),) if pid is not None
}
_EN_STOP_IDS = {
    pid for sym in ("p", "b", "t", "d", "k", "ɡ", "pʰ", "tʰ", "kʰ", "p̚", "t̚", "k̚")
    for pid in (normalize_ipa_to_id(sym),) if pid is not None
}
_EN_SIBILANT_IDS = {
    pid for sym in ("s", "ʃ")
    for pid in (normalize_ipa_to_id(sym),) if pid is not None
}
_EN_ASP_MAP = {
    normalize_ipa_to_id("p"): normalize_ipa_to_id("pʰ"),
    normalize_ipa_to_id("t"): normalize_ipa_to_id("tʰ"),
    normalize_ipa_to_id("k"): normalize_ipa_to_id("kʰ"),
}
_EN_UNREL_MAP = {
    normalize_ipa_to_id("p"): normalize_ipa_to_id("p̚"),
    normalize_ipa_to_id("t"): normalize_ipa_to_id("t̚"),
    normalize_ipa_to_id("k"): normalize_ipa_to_id("k̚"),
}
_EN_L_ID = normalize_ipa_to_id("l")
_EN_DARK_L_ID = normalize_ipa_to_id("ɫ")
_EN_T_ID = normalize_ipa_to_id("t")
_EN_D_ID = normalize_ipa_to_id("d")
_EN_FLAP_ID = normalize_ipa_to_id("ɾ")
_EN_LIQ_GLIDE_IDS = {
    pid for sym in ("ɹ", "l", "w", "j")
    for pid in (normalize_ipa_to_id(sym),) if pid is not None
}


def _refine_en_broad_to_narrow_ids(ph_ids: np.ndarray) -> np.ndarray:
    """Deterministic broad->narrow phonological refinement for English forced alignments."""
    out = ph_ids.astype(np.uint8, copy=True)
    T = len(out)
    if T == 0:
        return out
    spans: List[Tuple[int, int, int]] = []
    s0 = 0
    for ti in range(1, T + 1):
        if ti == T or int(out[ti]) != int(out[s0]):
            spans.append((int(out[s0]), s0, ti))
            s0 = ti
    n_sp = len(spans)
    for idx, (pid, a, b) in enumerate(spans):
        if pid == SIL_ID:
            continue
        dur = b - a
        prev_pid = spans[idx - 1][0] if idx > 0 else SIL_ID
        next_pid = spans[idx + 1][0] if idx + 1 < n_sp else SIL_ID
        next2_pid = spans[idx + 2][0] if idx + 2 < n_sp else SIL_ID
        # 1. Alveolar flap [ɾ]: short intervocalic t/d (20..40 ms)
        if _EN_FLAP_ID is not None and pid in (_EN_T_ID, _EN_D_ID) and 1 <= dur <= 2:
            if prev_pid in _EN_VOWEL_IDS and next_pid in _EN_VOWEL_IDS:
                out[a:b] = int(_EN_FLAP_ID)
                continue
        # 2. Aspirated voiceless stops [pʰ/tʰ/kʰ]: onset not after s/ʃ, before vowel or liquid+vowel, dur >= 60 ms
        asp = _EN_ASP_MAP.get(pid)
        if asp is not None and prev_pid not in _EN_SIBILANT_IDS and dur >= 3:
            if next_pid in _EN_VOWEL_IDS or (next_pid in _EN_LIQ_GLIDE_IDS and next2_pid in _EN_VOWEL_IDS):
                out[a:b] = int(asp)
                continue
        # 3. Unreleased coda/pre-stop voiceless stops [p̚/t̚/k̚]
        unrel = _EN_UNREL_MAP.get(pid)
        if unrel is not None and (next_pid == SIL_ID or next_pid in _EN_STOP_IDS):
            out[a:b] = int(unrel)
            continue
        # 4. Dark L [ɫ] in coda / pre-consonantal position
        if _EN_L_ID is not None and _EN_DARK_L_ID is not None and pid == _EN_L_ID:
            if next_pid == SIL_ID or next_pid not in _EN_VOWEL_IDS:
                out[a:b] = int(_EN_DARK_L_ID)
    return out


def _passes_tier2_duration_gate(ph_ids: np.ndarray) -> bool:
    """Ultra-strict duration, flicker & silence sanity gate for Tier-2 forced alignments."""
    T = len(ph_ids)
    if T < 35 or T > 320:
        return False
    ns = ph_ids != SIL_ID
    ns_cnt = int(ns.sum())
    if ns_cnt < 16 or (ns_cnt / float(T)) < 0.55:
        return False
    spans: List[int] = []
    s0 = 0
    for ti in range(1, T + 1):
        if ti == T or int(ph_ids[ti]) != int(ph_ids[s0]):
            if int(ph_ids[s0]) != SIL_ID:
                spans.append(ti - s0)
            s0 = ti
    if len(spans) < 4:
        return False
    if max(spans) > 23:  # > 460 ms single-phone stall
        return False
    if float(np.mean(spans)) < 2.0:  # < 40 ms jammed phones
        return False
    if (sum(1 for d in spans if d == 1) / float(len(spans))) > 0.35:
        return False
    return True


# ---------------------------------------------------------------------------
# Step 1: Build Teacher-Tagged Strict Narrow-IPA Dataset + Canonical 33d Pose Bank
# ---------------------------------------------------------------------------
@torch.inference_mode()
def build_or_load_teacher_cache(
    device: torch.device,
    *,
    rebuild: bool = False,
    cache_path: Path = TEACHER_CACHE_PT,
    out_dir: Path = CKPT_DIR,
    align_manifest: Path = ALIGN_MANIFEST,
    aligner_ckpt: Path = ALIGNER_CKPT,
    strict_ref_jsonl: Path = STRICT_REF_JSONL,
) -> Dict[str, Any]:
    if cache_path.is_file() and not rebuild:
        print(f"[IPA2Tract-M33] Loading cached Teacher narrow-IPA trajectory pack: {cache_path}", flush=True)
        return torch.load(str(cache_path), map_location="cpu", weights_only=False)

    t0 = time.perf_counter()
    if not align_manifest.is_file():
        raise FileNotFoundError(f"Missing Vox2Align-M33 strict manifest: {align_manifest}")
    man = json.loads(align_manifest.read_text(encoding="utf-8"))

    # Pure spoken strict narrow-IPA caps (ZERO singing, ZERO non-pulmonic, ZERO broad->narrow post-hacks!)
    source_train_caps = {
        "user_ref_ipa": 300,
        "timit": 5000,
        "expresso": 7500,
        "librispeech": 5000,
        "aishell3_mfa_narrow": 7000,
        "webedit": 4500,
        "ong_iong": 6000,
        "jsut_ja": 6500,
        "jvs_ja": 19500,
        "seoul_ko": 14000,
        "arabic_ar": 3500,
        "persian_fa": 2500,
        "ucla_voice": 5000,  # Retain ALL non-heldout UCLA creaky/breathy/modal clips!
        "doreco": 5500,
        "voxangeles": 2500,
    }
    source_val_caps = {
        "timit": 350, "expresso": 350, "aishell3_mfa_narrow": 350, "webedit": 150, "ong_iong": 120,
        "jvs_ja": 350, "seoul_ko": 350, "arabic_ar": 200, "persian_fa": 100,
        "doreco": 300, "voxangeles": 150,
    }
    selected: Dict[str, List[Dict[str, Any]]] = {"train": [], "val": []}
    got_src: Dict[str, Dict[str, int]] = {"train": defaultdict(int), "val": defaultdict(int)}
    got_lang: Dict[str, Dict[str, int]] = {"train": defaultdict(int), "val": defaultdict(int)}
    seen_uids: set[str] = set()
    qc_stats: Dict[str, Dict[str, int]] = defaultdict(lambda: {"seen": 0, "dur_pass": 0, "ac_pass": 0})

    # -----------------------------------------------------------------------
    # Pass A (HIGHEST PRIORITY): Pulmonic-only single-phone IPA reference clips
    # (`strict_narrow_clean_v1/segments/ipa_single_phone_ref_clean.jsonl.gz`)
    # -----------------------------------------------------------------------
    if strict_ref_jsonl.is_file():
        import gzip
        import soundfile as sf
        from math import gcd
        from scipy.signal import resample_poly

        sw_cls = _load_swift_f0_cls()
        sw_f0 = sw_cls(fmin=46.875, fmax=1200.0)
        feat32_vocab = build_vocab_feat32_matrix()
        vocab_nfc_to_id = {
            unicodedata.normalize("NFC", sym): idx
            for idx, sym in enumerate(ALIGN_M33_VOCAB)
            if idx > SIL_ID
        }

        with gzip.open(strict_ref_jsonl, "rt", encoding="utf-8") as fh:
            for line in fh:
                if got_src["train"]["user_ref_ipa"] >= source_train_caps["user_ref_ipa"]:
                    break
                line = line.strip()
                if not line:
                    continue
                rec = json.loads(line)
                uid = str(rec.get("utt_id", ""))
                wp = str(rec.get("wav_path", ""))
                segs = rec.get("segments") or []
                if not uid or uid in seen_uids or not wp or not os.path.isfile(wp) or not segs:
                    continue
                qc_stats["user_ref_ipa"]["seen"] += 1
                try:
                    arr, sr = sf.read(wp, dtype="float32", always_2d=False)
                except Exception:
                    continue
                x = np.asarray(arr, dtype=np.float32)
                if x.ndim == 2:
                    x = x[:, 0]
                if x.size < 1600 or not np.all(np.isfinite(x)):
                    continue
                if int(sr) != 16000:
                    g = gcd(int(sr), 16000)
                    x = resample_poly(x, 16000 // g, int(sr) // g).astype(np.float32)
                n_f = len(x) // HOP
                if n_f < 16 or n_f > 320:
                    continue
                x = x[: n_f * HOP]
                rms = float(np.sqrt(np.mean(x * x) + 1e-12))
                if rms < 0.0025:
                    continue
                pk = float(np.max(np.abs(x))) + 1e-6
                xn = np.clip((x / pk) * 0.89, -0.99, 0.99).astype(np.float32)
                hz, v = sw_f0.extract_50hz(xn, num_frames=n_f)
                f0_q16 = np.clip(np.round(np.where(v, hz, 0.0) * 16.0), 0, 32000).astype(np.int16)
                wav_i16 = np.clip(np.round(xn * 32767.0), -32767, 32767).astype(np.int16)

                non_sil_ipas = [
                    str(s.get("ipa", "")).strip()
                    for s in segs
                    if not s.get("is_sil") and str(s.get("ipa", "")).strip()
                ]
                non_a_ipas = [s for s in non_sil_ipas if s != "a"]
                target_ipa = (
                    Counter(non_a_ipas).most_common(1)[0][0]
                    if non_a_ipas
                    else (non_sil_ipas[0] if non_sil_ipas else "")
                )
                target_exact_pid = int(vocab_nfc_to_id.get(unicodedata.normalize("NFC", target_ipa), -1))

                pids = np.full(n_f, SIL_ID, dtype=np.uint8)
                is_cl = np.zeros(n_f, dtype=np.uint8)
                custom_pf32 = np.broadcast_to(feat32_vocab[SIL_ID], (n_f, 32)).copy()
                raw_target_spans: List[Tuple[int, int]] = []
                mapped = 0
                for seg in segs:
                    a = max(0, min(n_f, int(round(float(seg.get("start_sec", 0.0)) * 50.0))))
                    b = max(a, min(n_f, int(round(float(seg.get("end_sec", 0.0)) * 50.0))))
                    if b <= a:
                        continue
                    vid = seg.get("vocab_id")
                    raw_ipa = str(seg.get("ipa", "")).strip()
                    if seg.get("is_sil") or not raw_ipa or raw_ipa.lower() == "sil":
                        pids[a:b] = SIL_ID
                        custom_pf32[a:b] = feat32_vocab[SIL_ID]
                        continue
                    if vid is not None and 0 < int(vid) < VOCAB_SIZE:
                        pids[a:b] = int(vid)
                    else:
                        # Preserve OOV narrow IPA+ symbols (e.g. cçʰ, kxʰ, qχʰ, t̪θʰ) instead of dropping as SIL!
                        pids[a:b] = OOV_REF_PID
                    fvec, fok = ipa_to_phon_features_32_checked(raw_ipa)
                    if fok:
                        custom_pf32[a:b] = np.clip(np.asarray(fvec, dtype=np.float32)[:32], -1.0, 1.0)
                    elif vid is not None and 0 < int(vid) < VOCAB_SIZE:
                        custom_pf32[a:b] = feat32_vocab[int(vid)]
                    if seg.get("is_closure"):
                        is_cl[a:b] = 1
                    if raw_ipa == target_ipa:
                        if raw_target_spans and a <= raw_target_spans[-1][1] + 1:
                            raw_target_spans[-1] = (raw_target_spans[-1][0], max(raw_target_spans[-1][1], b))
                        else:
                            raw_target_spans.append((a, b))
                    mapped += 1
                if mapped < 1:
                    continue
                qc_stats["user_ref_ipa"]["dur_pass"] += 1
                seen_uids.add(uid)
                selected["train"].append({
                    "utt_id": uid,
                    "source": "user_ref_ipa",
                    "tier": 1,
                    "lang_id": int(AL_ZH),
                    "n_frames": int(n_f),
                    "wav_i16": wav_i16,
                    "f0_q16": f0_q16,
                    "phone_ids": pids,
                    "is_closure": is_cl,
                    "custom_pf32_f16": custom_pf32.astype(np.float16),
                    "target_ipa": target_ipa,
                    "target_exact_pid": target_exact_pid,
                    "target_spans": raw_target_spans,
                })
                got_src["train"]["user_ref_ipa"] += 1
                got_lang["train"][LANG_NAMES[int(AL_ZH)]] += 1
        print(f"[IPA2Tract-M33] Pass A (pulmonic user_ref_ipa): train={got_src['train']['user_ref_ipa']}", flush=True)

    # -----------------------------------------------------------------------
    # Pass B: Strict Narrow-IPA Shards (ALL 9 cleaned spoken corpora, ZERO singing!)
    # -----------------------------------------------------------------------
    TIER1_SHARD_SOURCES = {
        "timit", "webedit", "ong_iong",
        "jsut_ja", "jvs_ja", "seoul_ko", "arabic_ar", "persian_fa",
        "doreco", "voxangeles", "ucla_voice",
    }
    TIER2_SHARD_SOURCES = {"aishell3_mfa_narrow", "expresso", "librispeech"}
    SHORT_OK_SOURCES = {"ucla_voice", "webedit", "ong_iong"}

    for sp, src_caps in (("train", source_train_caps), ("val", source_val_caps)):
        shards = list(man["shards"].get(sp, []))
        rng = np.random.default_rng(20261203)
        rng.shuffle(shards)
        for sh in shards:
            recs = torch.load(sh["path"], map_location="cpu", weights_only=False)
            for u in recs:
                src = str(u.get("source", ""))
                lid = int(u["lang_id"])
                # Strictly forbid singing corpora in articulatory IPA2Tract training!
                if lid in (AL_SING_ZH, AL_SING_EN) or src.startswith("gtsinger"):
                    continue
                if src not in TIER1_SHARD_SOURCES and src not in TIER2_SHARD_SOURCES:
                    continue
                cap_s = src_caps.get(src, 0)
                if got_src[sp][src] >= cap_s:
                    continue
                T = int(u["n_frames"])
                min_t = 16 if src in SHORT_OK_SOURCES else 35
                if T < min_t or T > 320:
                    continue
                uid = str(u.get("utt_id", ""))
                if not uid or uid in seen_uids:
                    continue
                qc_stats[src]["seen"] += 1
                is_t2 = src in TIER2_SHARD_SOURCES
                ph_raw = u["phone_ids"][:T].astype(np.uint8)
                if is_t2 and not _passes_tier2_duration_gate(ph_raw):
                    continue
                qc_stats[src]["dur_pass"] += 1
                seen_uids.add(uid)
                u["tier"] = 2 if is_t2 else 1
                selected[sp].append(u)
                got_src[sp][src] += 1
                got_lang[sp][LANG_NAMES[lid]] += 1

    print(
        f"[IPA2Tract-M33] Candidate pool before GPU Teacher & Tier-2 Acoustic QC: "
        f"train={len(selected['train'])} ({dict(got_src['train'])}), val={len(selected['val'])}; loading Teacher + Aligner...",
        flush=True,
    )
    wavlm = tm.FrozenWavLM25()
    ac165 = tm.TorchAcoustic165Frontend(device)
    t_ck = torch.load(str(TEACHER_CKPT), map_location="cpu", weights_only=False)
    teacher = tm.Vox2TractM33Teacher(hidden=320, blocks=6, heads=8, conv_k=31, dropout=0.0).to(device).eval()
    teacher.load_state_dict(t_ck.get("model_state", t_ck.get("model", t_ck)), strict=True)

    # Frozen 252-vocab Vox2Align-M33 strictly used as an ACOUSTIC CROSS-CHECKER for Tier-2 forced alignments!
    aligner = None
    has_tier2 = any(int(r.get("tier", 1)) == 2 for sp_k in ("train", "val") for r in selected[sp_k])
    if has_tier2:
        if not aligner_ckpt.is_file():
            raise FileNotFoundError(f"Tier-2 acoustic QC requires frozen 252-vocab Vox2Align-M33: {aligner_ckpt}")
        from train_vox2align_m33 import Vox2AlignM33
        a_ck = torch.load(str(aligner_ckpt), map_location="cpu", weights_only=False)
        aligner = Vox2AlignM33(vocab_size=VOCAB_SIZE, hidden=256).to(device).eval()
        aligner.load_state_dict(a_ck.get("model", a_ck), strict=True)
        print(f"[IPA2Tract-M33] Loaded frozen Vox2Align-M33 ({aligner_ckpt}) for ULTRA-STRICT Tier-2 acoustic cross-check!", flush=True)

    # Accumulate middle-frame Teacher vectors per narrow-IPA symbol (separating stop/affricate closures!)
    # Plus full dynamic 33D trajectory segments from user_ref_ipa ("IPA+ original recordings")!
    sym_samples: Dict[int, List[np.ndarray]] = defaultdict(list)
    closure_samples: Dict[int, List[np.ndarray]] = defaultdict(list)
    ref_dyn_samples: Dict[int, List[np.ndarray]] = defaultdict(list)  # exact-match 252-vocab dynamic takes for Mode B1
    ref_dyn_all_ipa: Dict[str, Dict[str, Any]] = {}  # ALL 213 IPA+ symbols (incl. OOV narrow symbols!) for JSON export
    inv_s = np.float32(1.0 / 32767.0)
    inv_f0 = np.float32(1.0 / 16.0)

    def _tag_list(items: List[Dict[str, Any]], split_lbl: str) -> List[Dict[str, Any]]:
        items_sorted = sorted(items, key=lambda r: int(r["n_frames"]))
        batches: List[List[Dict[str, Any]]] = []
        cur: List[Dict[str, Any]] = []
        max_frames_budget = 1400  # Strict VRAM cap (~6 GB peak, zero OOM!)
        for r in items_sorted:
            T = int(r["n_frames"])
            if cur and (len(cur) >= 16 or (T - int(cur[0]["n_frames"])) > 6 or (len(cur) + 1) * T > max_frames_budget):
                batches.append(cur)
                cur = []
            cur.append(r)
        if cur:
            batches.append(cur)

        tagged: List[Dict[str, Any]] = []
        done = 0
        for b in batches:
            B = len(b)
            T_max = max(int(r["n_frames"]) for r in b)
            w_pad = np.zeros((B, T_max * HOP), dtype=np.float32)
            f0_pad = np.zeros((B, T_max), dtype=np.float32)
            vf_pad = np.zeros((B, T_max), dtype=np.bool_)
            vm_pad = np.zeros((B, T_max), dtype=np.bool_)
            for bi, r in enumerate(b):
                T = int(r["n_frames"])
                w = r["wav_i16"][: T * HOP].astype(np.float32) * inv_s
                w_pad[bi, : len(w)] = w
                fq = r["f0_q16"][:T].astype(np.float32) * inv_f0
                v = fq > 19.0
                f0_pad[bi, :T] = np.where(v, fq, 120.0)
                vf_pad[bi, :T] = v
                vm_pad[bi, :T] = True

            wt = torch.from_numpy(w_pad).to(device, non_blocking=True)
            ft = torch.from_numpy(f0_pad).to(device, non_blocking=True)
            vt = torch.from_numpy(vf_pad).to(device, non_blocking=True)
            vm = torch.from_numpy(vm_pad).to(device, non_blocking=True)
            batch_has_t2 = aligner is not None and any(int(r.get("tier", 1)) == 2 for r in b)
            t2_top1_np = t2_top2_np = t2_gtp_np = None
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                wl = wavlm.extract(wt)
                ac = ac165(wt, vm)
                pc = compute_pitch_cues_torch(wt, ft, vt)
                m33_n, _ = teacher(wl, ac, pc, vm)
                if batch_has_t2:
                    lt = torch.tensor([int(r["lang_id"]) for r in b], device=device, dtype=torch.long)
                    a_out = aligner(ac, pc, lt, vm)
                    probs = torch.softmax(a_out["phone_frame"].float(), dim=-1)  # (B, T_max, V)
                    top2_idx = torch.topk(probs, k=2, dim=-1).indices  # (B, T_max, 2)
                    gt_pad = np.zeros((B, T_max), dtype=np.int64)
                    for bi, r in enumerate(b):
                        if int(r.get("tier", 1)) == 2:
                            T = int(r["n_frames"])
                            gt_pad[bi, :T] = np.clip(r["phone_ids"][:T].astype(np.int64), 0, VOCAB_SIZE - 1)
                    gt_t = torch.from_numpy(gt_pad).to(device, non_blocking=True)
                    t2_top1_np = (top2_idx[:, :, 0] == gt_t).cpu().numpy()
                    t2_top2_np = ((top2_idx[:, :, 0] == gt_t) | (top2_idx[:, :, 1] == gt_t)).cpu().numpy()
                    t2_gtp_np = probs.gather(-1, gt_t.unsqueeze(-1)).squeeze(-1).cpu().numpy()
                    del lt, a_out, probs, top2_idx, gt_t
            m33_np = m33_n.float().cpu().numpy()
            del wl, ac, pc, m33_n, wt, ft, vt, vm

            for bi, r in enumerate(b):
                T = int(r["n_frames"])
                src = str(r.get("source", "unknown"))
                ph_i = r["phone_ids"][:T].astype(np.uint8)
                cl_i = r["is_closure"][:T].astype(np.uint8) if "is_closure" in r else None
                tier = int(r.get("tier", 1))
                if tier == 2:
                    ns = ph_i != SIL_ID
                    if int(ns.sum()) < 16 or t2_top1_np is None:
                        r.pop("wav_i16", None)
                        continue
                    top1 = float(t2_top1_np[bi, :T][ns].mean())
                    top2 = float(t2_top2_np[bi, :T][ns].mean())
                    gtp = float(t2_gtp_np[bi, :T][ns].mean())
                    if src == "aishell3_mfa_narrow":
                        ok = (top1 >= 0.75) and (top2 >= 0.86) and (gtp >= 0.60)
                    else:
                        ok = (top1 >= 0.78) and (top2 >= 0.88) and (gtp >= 0.65)
                    if not ok:
                        r.pop("wav_i16", None)
                        continue
                qc_stats[src]["ac_pass"] += 1
                m33_i = np.clip(m33_np[bi, :T], -1.0, 1.0).astype(np.float16)
                if split_lbl == "train":
                    if src == "user_ref_ipa":
                        t_ipa = str(r.get("target_ipa", "")).strip()
                        t_pid = int(r.get("target_exact_pid", -1))
                        t_spans = list(r.get("target_spans") or [])
                        if t_ipa and t_spans:
                            entry = ref_dyn_all_ipa.setdefault(t_ipa, {"vocab_id": (t_pid if t_pid > SIL_ID else None), "takes": []})
                            for sa, sb in t_spans:
                                sa_c = max(0, min(T, int(sa)))
                                sb_c = max(sa_c, min(T, int(sb)))
                                if (sb_c - sa_c) >= 2:
                                    seg_arr = m33_i[sa_c:sb_c].astype(np.float32).copy()
                                    if len(entry["takes"]) < 6:
                                        entry["takes"].append(seg_arr)
                                    if t_pid > SIL_ID and len(ref_dyn_samples[t_pid]) < 6:
                                        ref_dyn_samples[t_pid].append(seg_arr)
                                    # Also add exact-match canonical/closure samples without carrier-'a' or allophone pollution
                                    if t_pid > SIL_ID:
                                        if cl_i is not None:
                                            cl_idx = np.where(cl_i[sa_c:sb_c] == 1)[0]
                                            rl_idx = np.where(cl_i[sa_c:sb_c] == 0)[0]
                                            if len(cl_idx) >= 2 and len(closure_samples[t_pid]) < 400:
                                                closure_samples[t_pid].append(m33_i[sa_c + int(cl_idx[len(cl_idx) // 2])].astype(np.float32))
                                            if len(rl_idx) >= 1 and len(sym_samples[t_pid]) < 400:
                                                sym_samples[t_pid].append(m33_i[sa_c + int(rl_idx[len(rl_idx) // 2])].astype(np.float32))
                                        elif len(sym_samples[t_pid]) < 400:
                                            sym_samples[t_pid].append(m33_i[(sa_c + sb_c) // 2].astype(np.float32))
                    else:
                        # Collect middle frame per phone span, separating explicit closure spans vs release/regular spans
                        s0 = 0
                        for ti in range(1, T + 1):
                            if ti == T or ph_i[ti] != ph_i[s0] or (cl_i is not None and cl_i[ti] != cl_i[s0]):
                                pid = int(ph_i[s0])
                                if 0 <= pid < VOCAB_SIZE and (ti - s0) >= 2:
                                    mid = (s0 + ti) // 2
                                    vec = m33_i[mid].astype(np.float32)
                                    is_cl_span = cl_i is not None and int(cl_i[s0]) == 1 and pid != SIL_ID
                                    if is_cl_span:
                                        if len(closure_samples[pid]) < 400:
                                            closure_samples[pid].append(vec)
                                    elif len(sym_samples[pid]) < 400:
                                        sym_samples[pid].append(vec)
                                s0 = ti
                rec_out: Dict[str, Any] = {
                    "utt_id": str(r["utt_id"]),
                    "source": src,
                    "tier": tier,
                    "lang_id": int(r["lang_id"]),
                    "n_frames": T,
                    "phone_ids": ph_i,
                    "f0_q16": r["f0_q16"][:T].astype(np.int16),
                    "m33_f16": m33_i,
                }
                if "custom_pf32_f16" in r:
                    rec_out["custom_pf32_f16"] = r["custom_pf32_f16"][:T]
                tagged.append(rec_out)
                r.pop("wav_i16", None)
            done += B
            if done % 4000 < B or done == len(items_sorted):
                print(f"    [Teacher Tag {split_lbl}] {done}/{len(items_sorted)} kept={len(tagged)} ({time.perf_counter()-t0:.1f}s)", flush=True)
        return tagged

    tr_tagged = _tag_list(selected["train"], "train")
    va_tagged = _tag_list(selected["val"], "val")

    del teacher, wavlm, ac165, aligner
    if device.type == "cuda":
        torch.cuda.empty_cache()

    print("[IPA2Tract-M33] Strict Narrow-IPA & Tier-2 QC Audit Summary:", flush=True)
    qc_out: Dict[str, Dict[str, Any]] = {}
    for src, st in sorted(qc_stats.items()):
        rate = round(100.0 * st["ac_pass"] / max(1, st["seen"]), 1)
        qc_out[src] = {**st, "pass_rate_pct": rate}
        print(f"    {src:22s}: seen={st['seen']:6d} -> dur_pass={st['dur_pass']:6d} -> kept={st['ac_pass']:6d} ({rate:5.1f}%)", flush=True)
    out_dir.mkdir(parents=True, exist_ok=True)
    atomic_write_json(out_dir / "qc_audit.json", qc_out)

    # Build Canonical 33-dim Narrow-IPA Pose Bank (VOCAB_SIZE, 33) + Separate Closure Pose Bank!
    pose_bank = np.zeros((VOCAB_SIZE, 33), dtype=np.float32)
    pose_json: Dict[str, List[float]] = {}
    closure_pose_json: Dict[str, List[float]] = {}
    all_vecs = [v for lst in sym_samples.values() for v in lst[:20]]
    global_med = np.median(np.stack(all_vecs, axis=0), axis=0).astype(np.float32) if all_vecs else np.zeros(33, dtype=np.float32)
    feat32_mat = build_vocab_feat32_matrix()
    for pid, sym in enumerate(ALIGN_M33_VOCAB):
        if pid == 0:
            pose_bank[pid] = np.clip(global_med, -1.0, 1.0)
        elif sym_samples.get(pid):
            med = np.median(np.stack(sym_samples[pid], axis=0), axis=0).astype(np.float32)
            pose_bank[pid] = np.clip(med, -1.0, 1.0)
        elif closure_samples.get(pid):
            med = np.median(np.stack(closure_samples[pid], axis=0), axis=0).astype(np.float32)
            pose_bank[pid] = np.clip(med, -1.0, 1.0)
        else:
            best_p = global_med
            best_sim = -1.0
            q = feat32_mat[pid]
            qn = float(np.linalg.norm(q))
            if qn > 1e-5:
                for opid, olst in sym_samples.items():
                    if not olst or opid in (0, 1):
                        continue
                    o = feat32_mat[opid]
                    sim = float(np.dot(q, o) / (qn * (float(np.linalg.norm(o)) + 1e-6)))
                    if sim > best_sim:
                        best_sim = sim
                        best_p = np.median(np.stack(olst[:60], axis=0), axis=0).astype(np.float32)
            pose_bank[pid] = np.clip(best_p, -1.0, 1.0)
        pose_json[sym] = [round(float(x), 4) for x in pose_bank[pid]]
        if closure_samples.get(pid):
            c_med = np.clip(np.median(np.stack(closure_samples[pid], axis=0), axis=0), -1.0, 1.0)
            closure_pose_json[sym] = [round(float(x), 4) for x in c_med]

    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "canonical_m33_poses_narrow.json").write_text(json.dumps({
        "names_33": list(M33_NAMES),
        "vocab_size": VOCAB_SIZE,
        "covered_by_real_teacher": sum(1 for k in range(VOCAB_SIZE) if sym_samples.get(k)),
        "covered_closure_poses": len(closure_pose_json),
        "poses_norm": pose_json,
        "closure_poses_norm": closure_pose_json,
    }, ensure_ascii=False, indent=2), encoding="utf-8")

    # Export user's IPA+ original-recording dynamic 33D trajectory bank (ALL 213 IPA+ symbols, incl. OOV!)
    ref_dynamic_bank: Dict[int, List[np.ndarray]] = {
        pid: [arr.astype(np.float16) for arr in seg_list]
        for pid, seg_list in sorted(ref_dyn_samples.items())
        if seg_list and SIL_ID < pid < VOCAB_SIZE
    }
    ref_dyn_json: Dict[str, Any] = {}
    grid16 = np.linspace(0.0, 1.0, 16, dtype=np.float32)
    for sym, info in sorted(ref_dyn_all_ipa.items()):
        seg_list = info.get("takes") or []
        if not seg_list:
            continue
        resamp_list = []
        for seg in seg_list:
            t_src = np.linspace(0.0, 1.0, len(seg), dtype=np.float32)
            r16 = np.stack([np.interp(grid16, t_src, seg[:, d]) for d in range(33)], axis=-1)
            resamp_list.append(r16)
        med16 = np.clip(np.median(np.stack(resamp_list, axis=0), axis=0), -1.0, 1.0)
        org20 = _compute_organ_mask_20(sym)
        ref_dyn_json[sym] = {
            "vocab_id": info.get("vocab_id"),
            "n_takes": len(seg_list),
            "median_frames_50hz": int(round(float(np.median([len(s) for s in seg_list])))),
            "organ_mask_20": [round(float(x), 3) for x in org20],
            "traj_16x33_norm": [[round(float(x), 4) for x in row] for row in med16],
        }
    (out_dir / "ref_dynamic_m33_bank.json").write_text(json.dumps({
        "names_33": list(M33_NAMES),
        "vocab_size": VOCAB_SIZE,
        "covered_symbols": len(ref_dyn_json),
        "covered_in_vocab": len(ref_dynamic_bank),
        "source": "ipa_single_phone_ref_clean.jsonl.gz (IPA+ original recordings, target spans incl. closure+release)",
        "templates": ref_dyn_json,
    }, ensure_ascii=False, indent=2), encoding="utf-8")

    payload = {
        "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "caps_version": "v4_strict_narrow_no_singing_252vocab_refdyn",
        "teacher_ckpt": str(TEACHER_CKPT),
        "aligner_ckpt": str(aligner_ckpt),
        "qc_audit": qc_out,
        "pose_bank": pose_bank,
        "ref_dynamic_bank": ref_dynamic_bank,
        "train": tr_tagged,
        "val": va_tagged,
    }
    tmp = cache_path.with_suffix(".tmp")
    torch.save(payload, str(tmp), pickle_protocol=4)
    tmp.replace(cache_path)
    print(
        f"[IPA2Tract-M33] Teacher cache DONE in {time.perf_counter()-t0:.1f}s -> "
        f"train={len(tr_tagged)}, val={len(va_tagged)}, "
        f"pose_bank_real={sum(1 for k in range(VOCAB_SIZE) if sym_samples.get(k))}/{VOCAB_SIZE}, "
        f"closure_poses={len(closure_pose_json)}, ref_dyn_all_ipa={len(ref_dyn_json)} (in_vocab={len(ref_dynamic_bank)})",
        flush=True,
    )
    return payload


def _compute_organ_mask_20(sym: str) -> np.ndarray:
    """Compute Recasens (1997) DAC 20-dim supraglottal organ constraint weights in [0, 1] for M33.

    Dims 0..16 inherit `default_organ_mask(sym)[:17]` directly; dims 17..19 (`TRX, TRY, LH`) track
    tongue-root/pharyngeal/uvular/ATR/RTR constraints while staying 0.0 on plain oral consonants.
    """
    w20 = np.zeros(20, dtype=np.float32)
    s = (sym or "").strip()
    if not s or s.lower() in ("<blank>", "sil", "sp", "pau"):
        return w20
    w26 = default_organ_mask(s)
    w20[:17] = np.clip(np.asarray(w26[:17], dtype=np.float32), 0.0, 1.0)
    f32, ok = ipa_to_phon_features_32_checked(s)
    s_nfd = unicodedata.normalize("NFD", s)
    is_root_constrained = (
        (ok and (float(f32[25]) >= 0.35 or float(f32[24]) >= 0.5))
        or any(ch in s_nfd for ch in ("ˤ", "\u0318", "\u0319", "\u0334", "ħ", "ʕ", "ʡ", "ʜ", "ʢ"))
    )
    if is_root_constrained:
        w20[17] = 0.90  # TRX
        w20[18] = 0.85  # TRY
        w20[19] = 0.65  # LH
    elif ok and float(f32[1]) >= 0.5 and float(f32[2]) < 0.5:
        w20[17] = 0.45
        w20[18] = 0.45
        w20[19] = 0.25
    # Ensure non-sil phones always constrain at least one primary organ (e.g. glottal h/ʔ)
    if float(w20.max()) < 0.15:
        w20[7] = 0.75  # VO
    return w20


def _build_vocab_organ_mask20_matrix() -> np.ndarray:
    """Precompute `(VOCAB_SIZE, 20)` DAC organ mask table for O(1) lookup during IPA2Tract training."""
    mat = np.zeros((VOCAB_SIZE, 20), dtype=np.float32)
    for pid, sym in enumerate(ALIGN_M33_VOCAB):
        if pid > SIL_ID:
            mat[pid] = _compute_organ_mask_20(sym)
    return mat


def _build_feat32_neighbor_table(feat32_mat: np.ndarray, top_k: int = 4) -> np.ndarray:
    """Precompute top-k nearest non-self phonetic neighbors per vocab ID for unseen-IPA prior drift simulation."""
    V = feat32_mat.shape[0]
    norms = np.linalg.norm(feat32_mat, axis=1, keepdims=True) + 1e-6
    unit = feat32_mat / norms
    sim = unit @ unit.T
    nn_table = np.zeros((V, top_k), dtype=np.int32)
    for pid in range(V):
        s = sim[pid].copy()
        s[0] = -2.0
        s[SIL_ID] = -2.0
        s[pid] = -2.0
        top = np.argsort(s)[::-1][:top_k]
        nn_table[pid] = top
    return nn_table


def _resample_traj_20(seg_33: np.ndarray, target_len: int) -> np.ndarray:
    """Linearly resample a dynamic reference trajectory's 20D tract channels to `target_len` frames."""
    src_len = seg_33.shape[0]
    if src_len == target_len:
        return seg_33[:, :20].astype(np.float32, copy=True)
    if target_len <= 1:
        return seg_33[src_len // 2 : src_len // 2 + 1, :20].astype(np.float32, copy=True)
    t_src = np.linspace(0.0, 1.0, src_len, dtype=np.float32)
    t_dst = np.linspace(0.0, 1.0, target_len, dtype=np.float32)
    out = np.empty((target_len, 20), dtype=np.float32)
    for d in range(20):
        out[:, d] = np.interp(t_dst, t_src, seg_33[:, d].astype(np.float32))
    return out


def _bell_pin_envelope(span_len: int, peak: float = 0.95, edge: float = 0.30) -> np.ndarray:
    """Smooth raised-sine pin envelope: strong fidelity at phone center, smooth coarticulation at edges."""
    if span_len <= 1:
        return np.array([peak], dtype=np.float32)
    u = np.linspace(0.0, 1.0, span_len, dtype=np.float32)
    return (edge + (peak - edge) * np.sin(np.pi * u)).astype(np.float32)


def _build_frame_conditioning(
    ph_ids: np.ndarray,
    f0_q16: np.ndarray,
    m33_tgt: np.ndarray,
    feat32_mat: np.ndarray,
    pose_bank: np.ndarray,
    rng: Optional[np.random.Generator],
    *,
    is_synth_anchor: bool = False,
    nn_table: Optional[np.ndarray] = None,
    ref_dynamic_bank: Optional[Dict[int, List[np.ndarray]]] = None,
    custom_pf32: Optional[np.ndarray] = None,
    organ_mask_table: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Build `(cond_104, x_base_33, pin_mask_33, eff_m33_tgt)` for one utterance."""
    T = len(m33_tgt)
    pos4 = np.zeros((T, 4), dtype=np.float32)
    x_base = np.zeros((T, 33), dtype=np.float32)
    pin_m = np.zeros((T, 33), dtype=np.float32)
    eff_tgt = m33_tgt.astype(np.float32, copy=True)

    if is_synth_anchor:
        # 12-Trill / Narrow-IPA physical shard: sparse keyframe anchor inpainting (20% frames pinned!)
        pf32 = np.zeros((T, 32), dtype=np.float32)
        n_anc = max(4, T // 6)
        anc_idx = np.sort(rng.choice(T, size=min(T, n_anc), replace=False)) if rng is not None else np.linspace(0, T - 1, n_anc, dtype=int)
        anc_idx = np.unique(np.concatenate(([0], anc_idx, [T - 1])))
        t_grid = np.arange(T, dtype=np.float32)
        for d in range(33):
            x_base[:, d] = np.interp(t_grid, anc_idx.astype(np.float32), eff_tgt[anc_idx, d])
        pin_m[anc_idx, :] = 1.0
        pos4[anc_idx, 2] = 1.0
    else:
        has_oov = bool(np.any(ph_ids >= VOCAB_SIZE))
        if custom_pf32 is not None:
            pf32 = custom_pf32[:T].astype(np.float32, copy=False)
        else:
            safe_ids = np.where(ph_ids < VOCAB_SIZE, ph_ids, SIL_ID)
            pf32 = feat32_mat[safe_ids]  # (T, 32)
        if has_oov:
            safe_ids = np.where(ph_ids < VOCAB_SIZE, ph_ids, 0)
            raw_base = pose_bank[safe_ids].copy()
            # For OOV narrow IPA+ frames (pid == OOV_REF_PID), seed x_base from 32D cosine nearest-neighbor pose!
            oov_idx = np.where(ph_ids >= VOCAB_SIZE)[0]
            if len(oov_idx) > 0:
                q_mat = pf32[oov_idx]
                q_norm = np.linalg.norm(q_mat, axis=1, keepdims=True) + 1e-6
                v_mat = feat32_mat[2:]
                v_norm = np.linalg.norm(v_mat, axis=1, keepdims=True) + 1e-6
                sims = (q_mat / q_norm) @ (v_mat / v_norm).T
                best_pids = np.argmax(sims, axis=1) + 2
                raw_base[oov_idx] = pose_bank[best_pids]
        else:
            raw_base = pose_bank[ph_ids].copy()
        spans_non_sil: List[Tuple[int, int, int]] = []
        s0 = 0
        for ti in range(1, T + 1):
            if ti == T or ph_ids[ti] != ph_ids[s0]:
                span = max(1, ti - s0)
                prog = np.linspace(0.0, 1.0, span, dtype=np.float32) if span > 1 else np.array([0.5], dtype=np.float32)
                pos4[s0:ti, 0] = prog
                pos4[s0:ti, 1] = float(np.clip(np.log(span * 20.0 / 80.0), -2.0, 2.5))
                pos4[s0, 2] = 1.0
                pos4[ti - 1, 3] = 1.0
                pid0 = int(ph_ids[s0])
                if pid0 != SIL_ID and span >= 2:
                    spans_non_sil.append((s0, ti, pid0))
                s0 = ti

        def _smooth3(arr: np.ndarray) -> np.ndarray:
            if len(arr) >= 3:
                out_s = arr.copy()
                out_s[1:-1] = 0.25 * arr[:-2] + 0.50 * arr[1:-1] + 0.25 * arr[2:]
                return out_s
            return arr.copy()

        x_base = _smooth3(raw_base)

        if rng is not None:
            r_aug = float(rng.random())
            if r_aug < 0.15:
                # 15% x_base neutral-pose dropout: force pure 32D-to-tract articulation
                x_base[:] = pose_bank[0]
                pin_m[:] = 0.0
            elif r_aug < 0.30 and spans_non_sil and nn_table is not None:
                # 15% Unseen-IPA Approximate Prior Drift (pin_m = 0):
                # Replace 35%..75% of phones' x_base with a 32D nearest-neighbor pose + mild Gaussian drift,
                # training the Conformer to correct approximate draft priors strictly using 32D phonetic features!
                frac = float(rng.uniform(0.35, 0.75))
                n_drift = max(1, int(round(len(spans_non_sil) * frac)))
                picked = rng.choice(len(spans_non_sil), size=min(n_drift, len(spans_non_sil)), replace=False)
                drifted_base = raw_base.copy()
                for ci in picked:
                    sa, sb, pid_c = spans_non_sil[int(ci)]
                    noise = rng.normal(0.0, 0.12, size=(1, 33)).astype(np.float32)
                    if 0 < pid_c < len(nn_table):
                        nbrs = nn_table[pid_c]
                        nbr_pid = int(nbrs[int(rng.integers(0, len(nbrs)))])
                        drifted_base[sa:sb] = np.clip(pose_bank[nbr_pid : nbr_pid + 1] + noise, -1.0, 1.0)
                    else:
                        drifted_base[sa:sb] = np.clip(raw_base[sa:sb] + noise, -1.0, 1.0)
                x_base = _smooth3(drifted_base)
                pin_m[:] = 0.0
            elif r_aug < 0.65:
                # 35% Pin Simulation:
                #   Mode A (25%): VoQS phonation pins (cols 20..32)
                #   Mode B1 (25%): DAC Organ-Selective IPA+ Dynamic Reference Bell Pinning
                #   Mode B2 (30%): Static Hand-Edited (50%) & Counterfactual OOD Custom Organ Offset (50%) Bell Pinning
                #   Mode C (20%): Random 2..5 global tract organ pins across utterance
                r_mode = float(rng.random())
                if r_mode < 0.25:
                    # Mode A: VoQS phonation pins (cols 20..32)
                    pin_m[:, 20:33] = 1.0
                    x_base[:, 20:33] = eff_tgt[:, 20:33]
                elif r_mode < 0.50 and spans_non_sil:
                    # Mode B1: DAC Organ-Selective IPA+ Dynamic Reference Trajectory Injection!
                    # Pins ONLY the primary constraining organs of each phone (leaving unconstrained organs free
                    # at pin_m = 0 so surrounding vowels coarticulate naturally without leaking [aCa] carrier color!)
                    n_pick = int(rng.integers(1, min(4, len(spans_non_sil) + 1)))
                    chosen = rng.choice(len(spans_non_sil), size=n_pick, replace=False)
                    for ci in chosen:
                        sa, sb, pid_c = spans_non_sil[int(ci)]
                        bell = _bell_pin_envelope(sb - sa, peak=0.95, edge=0.28)[:, None]  # (L, 1)
                        if organ_mask_table is not None and 0 < pid_c < len(organ_mask_table):
                            org20 = organ_mask_table[pid_c : pid_c + 1]  # (1, 20)
                        else:
                            org20 = np.ones((1, 20), dtype=np.float32)
                        pin_2d = bell * org20  # (L, 20)
                        takes = ref_dynamic_bank.get(pid_c) if (ref_dynamic_bank and 0 < pid_c < VOCAB_SIZE) else None
                        if takes:
                            take = takes[int(rng.integers(0, len(takes)))]
                            dyn_20 = _resample_traj_20(take, sb - sa)
                            x_base[sa:sb, :20] = np.where(org20 > 0.05, dyn_20, x_base[sa:sb, :20])
                            eff_tgt[sa:sb, :20] = (1.0 - pin_2d) * eff_tgt[sa:sb, :20] + pin_2d * dyn_20
                        else:
                            x_base[sa:sb, :20] = np.where(org20 > 0.05, eff_tgt[sa:sb, :20], x_base[sa:sb, :20])
                        pin_m[sa:sb, :20] = pin_2d
                elif r_mode < 0.80 and spans_non_sil:
                    # Mode B2: Static Hand-Edited (50%) & Counterfactual OOD Custom Organ Offset (50%) Bell Pinning!
                    # Counterfactual OOD half intentionally shifts pinned organs away from pf32 expectation so
                    # the model strictly learns: pin_m > 0 MUST obey x_base (never pull back to training phones!),
                    # while edges and unpinned organs coarticulate smoothly with neighbors!
                    n_pick = int(rng.integers(1, min(4, len(spans_non_sil) + 1)))
                    chosen = rng.choice(len(spans_non_sil), size=n_pick, replace=False)
                    is_ood_counterfactual = float(rng.random()) < 0.50
                    for ci in chosen:
                        sa, sb, pid_c = spans_non_sil[int(ci)]
                        mid = (sa + sb) // 2
                        bell = _bell_pin_envelope(sb - sa, peak=0.95, edge=0.25)[:, None]
                        if is_ood_counterfactual:
                            if organ_mask_table is not None and 0 < pid_c < len(organ_mask_table) and float(rng.random()) < 0.50:
                                sel_mask = organ_mask_table[pid_c : pid_c + 1].copy()
                            else:
                                sel_mask = np.zeros((1, 20), dtype=np.float32)
                                k_org = int(rng.integers(3, 9))
                                sel_mask[0, rng.choice(20, size=k_org, replace=False)] = 1.0
                            pin_2d = bell * sel_mask
                            signs = rng.choice(np.array([-1.0, 1.0], dtype=np.float32), size=(1, 20))
                            mags = rng.uniform(0.18, 0.42, size=(1, 20)).astype(np.float32)
                            custom_pose = np.clip(eff_tgt[mid : mid + 1, :20] + signs * mags * (sel_mask > 0.05), -0.95, 0.95)
                            x_base[sa:sb, :20] = np.where(sel_mask > 0.05, custom_pose, x_base[sa:sb, :20])
                            eff_tgt[sa:sb, :20] = (1.0 - pin_2d) * eff_tgt[sa:sb, :20] + pin_2d * custom_pose
                            pin_m[sa:sb, :20] = pin_2d
                        else:
                            if organ_mask_table is not None and 0 < pid_c < len(organ_mask_table) and float(rng.random()) < 0.50:
                                org20 = organ_mask_table[pid_c : pid_c + 1]
                                pin_2d = bell * org20
                                x_base[sa:sb, :20] = np.where(org20 > 0.05, eff_tgt[mid : mid + 1, :20], x_base[sa:sb, :20])
                                pin_m[sa:sb, :20] = pin_2d
                            else:
                                x_base[sa:sb, :20] = eff_tgt[mid : mid + 1, :20]
                                pin_m[sa:sb, :20] = bell
                else:
                    # Mode C: Random 2..5 tract organ pins across utterance
                    k_dims = int(rng.integers(2, 6))
                    d_idxs = rng.choice(20, size=k_dims, replace=False)
                    pin_m[:, d_idxs] = 1.0
                    x_base[:, d_idxs] = eff_tgt[:, d_idxs]

    fq = f0_q16.astype(np.float32) / 16.0
    v = (fq > 19.0).astype(np.float32)
    f0_norm = np.where(v > 0.5, np.clip(np.log2(np.maximum(20.0, fq) / 150.0) / 2.0, -2.0, 2.0), 0.0).astype(np.float32)
    f0v = np.stack([f0_norm, v], axis=-1)  # (T, 2)
    cond = np.concatenate([pf32, pos4, f0v, x_base, pin_m], axis=-1).astype(np.float32)  # (T, 104)
    return cond, x_base.astype(np.float32), pin_m.astype(np.float32), eff_tgt.astype(np.float32)


def _load_narrow_trill_physical_clips(max_clips: int = 2400) -> List[Dict[str, Any]]:
    """Load 8 h 12/12-Calibrated Narrow-IPA + Trill Pack physical M33 trajectories for anchor supervision."""
    if not NARROW_TRILL_MANIFEST.is_file():
        return []
    nman = json.loads(NARROW_TRILL_MANIFEST.read_text(encoding="utf-8"))
    tr_shards = [s["path"] for s in nman.get("shards", []) if s.get("split") == "train"]
    out: List[Dict[str, Any]] = []
    rng = np.random.default_rng(20261203)
    rng.shuffle(tr_shards)
    for sp in tr_shards:
        if len(out) >= max_clips:
            break
        try:
            with np.load(sp, allow_pickle=False) as d:
                m33_arr = d["m33"].astype(np.float32)
                f0_arr = d["f0_hz"].astype(np.float32)
                vf_arr = d["valid_f0"].astype(bool)
                for i in range(len(m33_arr)):
                    mn = np.clip(normalize_m33(m33_arr[i]), -1.0, 1.0).astype(np.float16)
                    fq = np.clip(np.round(np.where(vf_arr[i], f0_arr[i], 0.0) * 16.0), 0, 32000).astype(np.int16)
                    out.append({"n_frames": len(mn), "m33_f16": mn, "f0_q16": fq, "is_synth": True})
                    if len(out) >= max_clips:
                        break
        except Exception:
            continue
    print(f"[IPA2Tract-M33] Loaded {len(out)} 12-Trill + Narrow-IPA physical M33 trajectories!", flush=True)
    return out


def export_onnx(model: IPA2TractM33, out_dir: Path) -> Dict[str, Any]:
    onnx_tools = REPO_ROOT / ".cache" / "standard-onnx-pkg"
    if onnx_tools.is_dir() and str(onnx_tools) not in sys.path:
        sys.path.insert(0, str(onnx_tools))
    import onnx
    from onnx import TensorProto, helper, numpy_helper
    import onnxruntime as ort

    m_cpu = model.eval().cpu().float()
    wrap = _IPA2TractOnnxWrapper(m_cpu).eval()
    T = 150
    c_d = torch.randn(1, T, COND_DIM)
    xb_d = torch.zeros(1, T, 33)
    pm_d = torch.zeros(1, T, 33)

    fp32_p = out_dir / "ipa2tract_m33_fp32.onnx"
    fp16_p = out_dir / "ipa2tract_m33_fp16s.onnx"
    torch.onnx.export(
        wrap, (c_d, xb_d, pm_d), str(fp32_p),
        input_names=["cond_104", "x_base_33", "pin_mask_33"],
        output_names=["m33_norm"],
        dynamic_axes={
            "cond_104": {0: "batch", 1: "frames"},
            "x_base_33": {0: "batch", 1: "frames"},
            "pin_mask_33": {0: "batch", 1: "frames"},
            "m33_norm": {0: "batch", 1: "frames"},
        },
        opset_version=17, do_constant_folding=True, dynamo=False,
    )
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
    onnx.save(proto, str(fp16_p))

    with torch.no_grad():
        pt_o = wrap(c_d, xb_d, pm_d).numpy()
    sess = ort.InferenceSession(str(fp16_p), providers=["CPUExecutionProvider"])
    feeds = {"cond_104": c_d.numpy(), "x_base_33": xb_d.numpy(), "pin_mask_33": pm_d.numpy()}
    ort_o = sess.run(None, feeds)[0]
    mae = float(np.mean(np.abs(pt_o - ort_o)))
    t0 = time.perf_counter()
    for _ in range(20):
        sess.run(None, feeds)
    cpu_3s_ms = (time.perf_counter() - t0) * 1000.0 / 20.0
    return {
        "fp32_mb": round(fp32_p.stat().st_size / 1024**2, 2),
        "fp16s_mb": round(fp16_p.stat().st_size / 1024**2, 2),
        "ort_mae": round(mae, 6),
        "cpu_3s_ms": round(cpu_3s_ms, 2),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--align-manifest", type=str, default=str(ALIGN_MANIFEST))
    ap.add_argument("--aligner-ckpt", type=str, default=str(ALIGNER_CKPT))
    ap.add_argument("--steps", type=int, default=48000)
    ap.add_argument("--batch-size", type=int, default=48)
    ap.add_argument("--lr", type=float, default=4.0e-4)
    ap.add_argument("--eval-every", type=int, default=2000)
    ap.add_argument("--rebuild-cache", action="store_true")
    ap.add_argument("--resume-ckpt", type=str, default="", help="Optional existing checkpoint (.pt) for warm-start continuation")
    ap.add_argument("--out-dir", type=str, default=str(CKPT_DIR), help="Checkpoint & ONNX output directory")
    ap.add_argument("--cache-path", type=str, default=str(TEACHER_CACHE_PT), help="Teacher-tagged trajectory cache path")
    ap.add_argument("--metrics-path", type=str, default=str(METRICS_PATH), help="JSONL metrics output path")
    ap.add_argument("--status-json", type=str, default=str(OUTPUTS_DIR / "models" / "ipa2tract.json"))
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--seed", type=int, default=20261203)
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    cache_path = Path(args.cache_path)
    align_manifest = Path(args.align_manifest)
    aligner_ckpt = Path(args.aligner_ckpt)
    metrics_path = Path(args.metrics_path)
    status_json = Path(args.status_json)

    np.random.seed(args.seed); torch.manual_seed(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir.mkdir(parents=True, exist_ok=True)
    metrics_path.parent.mkdir(parents=True, exist_ok=True)

    if args.smoke and not cache_path.is_file():
        # Fast synthetic smoke test before GPU teacher cache is built
        rng_s = np.random.default_rng(args.seed)
        pose_bank = rng_s.uniform(-0.5, 0.5, size=(VOCAB_SIZE, 33)).astype(np.float32)
        tr_real = [
            {
                "source": ("user_ref_ipa" if k < 8 else "timit"),
                "n_frames": 80,
                "phone_ids": rng_s.integers(1, VOCAB_SIZE, size=80, dtype=np.uint8),
                "f0_q16": np.full(80, 2400, dtype=np.int16),
                "m33_f16": rng_s.uniform(-0.8, 0.8, size=(80, 33)).astype(np.float16),
            }
            for k in range(64)
        ]
        va_real = tr_real[:16]
        ref_dynamic_bank: Dict[int, List[np.ndarray]] = {
            pid: [rng_s.uniform(-0.6, 0.6, size=(8, 33)).astype(np.float16)]
            for pid in range(2, 40)
        }
        synth_trill = []
    else:
        cache = build_or_load_teacher_cache(
            device,
            rebuild=args.rebuild_cache,
            cache_path=cache_path,
            out_dir=out_dir,
            align_manifest=align_manifest,
            aligner_ckpt=aligner_ckpt,
        )
        pose_bank = cache["pose_bank"]
        tr_real = cache["train"]
        va_real = cache["val"]
        ref_dynamic_bank = cache.get("ref_dynamic_bank") or {}
        synth_trill = _load_narrow_trill_physical_clips(max_clips=2400)
    feat32_mat = build_vocab_feat32_matrix()
    nn_table = _build_feat32_neighbor_table(feat32_mat, top_k=4)
    organ_mask_table = _build_vocab_organ_mask20_matrix()
    tr_ref_gold = [r for r in tr_real if r.get("source") == "user_ref_ipa"]
    print(
        f"[IPA2Tract-M33] Unseen-IPA prior drift nn_table={nn_table.shape} | DAC organ_mask={organ_mask_table.shape} | "
        f"IPA+ gold dynamic clips={len(tr_ref_gold)} | ref_dynamic_bank={len(ref_dynamic_bank)} syms",
        flush=True,
    )

    # Load frozen Tract2Area-Proxy-M33 for differentiable constriction-area supervision!
    area_proxy: Optional[Tract2AreaProxyM33] = None
    if AREA_CKPT.is_file():
        area_proxy = Tract2AreaProxyM33(in_dim=20, hidden=384, blocks=5).to(device).eval()
        ck_a = torch.load(str(AREA_CKPT), map_location=device, weights_only=False)
        area_proxy.load_state_dict(ck_a["model"], strict=True)
        area_proxy.requires_grad_(False)
        print(f"[IPA2Tract-M33] Loaded frozen Tract2Area-Proxy-M33 ({AREA_CKPT.name}) for physical constriction loss!", flush=True)

    model = IPA2TractM33(cond_dim=COND_DIM, hidden=256, blocks=6, heads=4, conv_k=15, dropout=0.10).to(device)
    if args.resume_ckpt and Path(args.resume_ckpt).is_file():
        ck_res = torch.load(args.resume_ckpt, map_location=device, weights_only=False)
        state = ck_res["model"] if isinstance(ck_res, dict) and "model" in ck_res else ck_res
        model.load_state_dict(state, strict=True)
        print(f"[IPA2Tract-M33] Warm-started from {args.resume_ckpt}", flush=True)
    n_p = sum(p.numel() for p in model.parameters()) / 1e6
    run_steps = 20 if args.smoke else args.steps
    print(f"[IPA2Tract-M33] params={n_p:.2f}M | steps={run_steps} | train_real={len(tr_real)} | synth_trill={len(synth_trill)} | val={len(va_real)} | out={out_dir}", flush=True)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=2e-4, fused=(device.type == "cuda"))
    rng = np.random.default_rng(args.seed)
    if not args.smoke:
        metrics_path.write_text("", encoding="utf-8")

    # Per-channel importance weights (boost tight oral articulators, T20 trill, PR, RA, DP, ASP_G!)
    ch_w = torch.ones(33, device=device, dtype=torch.float32)
    for k in ("TTX", "TTY", "TBX", "TBY", "TCX", "TCY", "LP", "LD", "VO", "VS", "PR", "RA", "DP", "ASP_G"):
        if k in IDX:
            ch_w[IDX[k]] = 1.45
    ch_w = (ch_w / ch_w.mean()).view(1, 1, 33)

    def _collate_items(batch_recs: List[Dict[str, Any]], use_rng: Optional[np.random.Generator]) -> Dict[str, torch.Tensor]:
        B = len(batch_recs)
        T_max = max(int(r["n_frames"]) for r in batch_recs)
        cond_b = np.zeros((B, T_max, COND_DIM), dtype=np.float32)
        xb_b = np.zeros((B, T_max, 33), dtype=np.float32)
        pm_b = np.zeros((B, T_max, 33), dtype=np.float32)
        tgt_b = np.zeros((B, T_max, 33), dtype=np.float32)
        vm_b = np.zeros((B, T_max), dtype=np.float32)
        for bi, r in enumerate(batch_recs):
            T = int(r["n_frames"])
            m33_t = r["m33_f16"][:T].astype(np.float32)
            is_syn = bool(r.get("is_synth", False))
            ph_i = r.get("phone_ids", np.zeros(T, dtype=np.uint8))[:T]
            c_i, xb_i, pm_i, tgt_i = _build_frame_conditioning(
                ph_i,
                r["f0_q16"][:T],
                m33_t,
                feat32_mat,
                pose_bank,
                use_rng,
                is_synth_anchor=is_syn,
                nn_table=nn_table,
                ref_dynamic_bank=ref_dynamic_bank,
                custom_pf32=r.get("custom_pf32_f16"),
                organ_mask_table=organ_mask_table,
            )
            cond_b[bi, :T] = c_i
            xb_b[bi, :T] = xb_i
            pm_b[bi, :T] = pm_i
            tgt_b[bi, :T] = tgt_i
            vm_b[bi, :T] = 1.0
        return {
            "cond": torch.from_numpy(cond_b).to(device, non_blocking=True),
            "x_base": torch.from_numpy(xb_b).to(device, non_blocking=True),
            "pin_mask": torch.from_numpy(pm_b).to(device, non_blocking=True),
            "x_tgt": torch.from_numpy(tgt_b).to(device, non_blocking=True),
            "vm": torch.from_numpy(vm_b).to(device, non_blocking=True),
        }

    def _compute_loss(x_hat: torch.Tensor, x_tgt: torch.Tensor, x_base: torch.Tensor, pm: torch.Tensor, vm: torch.Tensor) -> Tuple[torch.Tensor, Dict[str, float]]:
        xh, xt, xb = x_hat.float(), x_tgt.float(), x_base.float()
        vm3 = vm.float().unsqueeze(-1)
        denom = vm3.sum().clamp_min(1.0) * 33.0
        l_pos = (F.smooth_l1_loss(xh, xt, beta=0.06, reduction="none") * ch_w * vm3).sum() / denom
        v1 = (vm[:, 1:] * vm[:, :-1]).unsqueeze(-1)
        l_vel = (F.smooth_l1_loss(xh[:, 1:] - xh[:, :-1], xt[:, 1:] - xt[:, :-1], beta=0.04, reduction="none") * ch_w * v1).sum() / (v1.sum().clamp_min(1.0) * 33.0)
        if xh.shape[1] >= 3:
            v2 = (vm[:, 2:] * vm[:, 1:-1] * vm[:, :-2]).unsqueeze(-1)
            acc_h = xh[:, 2:] - 2.0 * xh[:, 1:-1] + xh[:, :-2]
            acc_t = xt[:, 2:] - 2.0 * xt[:, 1:-1] + xt[:, :-2]
            l_acc = (F.smooth_l1_loss(acc_h, acc_t, beta=0.04, reduction="none") * v2).sum() / (v2.sum().clamp_min(1.0) * 33.0)
        else:
            l_acc = l_pos.new_zeros(())
        pm_v = pm.float() * vm3
        l_pin = (F.smooth_l1_loss(xh, xb, beta=0.03, reduction="none") * pm_v).sum() / pm_v.sum().clamp_min(1.0)
        l_area = l_pos.new_zeros(())
        if area_proxy is not None:
            az_h, _ = area_proxy(xh[..., :20])
            with torch.no_grad():
                az_t, _ = area_proxy(xt[..., :20])
            w_tight = 1.0 + 2.0 * torch.exp(-az_t / 0.25)
            l_area = (F.smooth_l1_loss(az_h, az_t, beta=0.05, reduction="none") * w_tight * vm3).sum() / (vm3.sum().clamp_min(1.0) * 6.0)
        tot = l_pos + 0.45 * l_vel + 0.15 * l_acc + 0.40 * l_pin + 0.12 * l_area
        return tot, {"loss": float(tot.detach()), "pos": float(l_pos.detach()), "area": float(l_area.detach())}

    @torch.no_grad()
    def _eval() -> Dict[str, float]:
        model.eval()
        maes, base_maes, area_errs, val_losses = [], [], [], []
        for i0 in range(0, min(len(va_real), 800), 48):
            b = _collate_items(va_real[i0 : i0 + 48], use_rng=None)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                xh, _ = model(b["cond"], b["x_base"], b["pin_mask"], b["vm"])
            lv, _ = _compute_loss(xh, b["x_tgt"], b["x_base"], b["pin_mask"], b["vm"])
            if torch.isfinite(lv):
                val_losses.append(float(lv.detach()))
            vm3 = b["vm"].unsqueeze(-1)
            dn = vm3.sum().clamp_min(1.0) * 33.0
            maes.append(float(((xh.float() - b["x_tgt"]).abs() * vm3).sum() / dn))
            base_maes.append(float(((b["x_base"] - b["x_tgt"]).abs() * vm3).sum() / dn))
            if area_proxy is not None:
                az_h, _ = area_proxy(xh.float()[..., :20])
                az_t, _ = area_proxy(b["x_tgt"][..., :20])
                area_errs.append(float(((az_h - az_t).abs() * vm3).sum() / (vm3.sum().clamp_min(1.0) * 6.0)))
        m_v = float(np.mean(maes)) if maes else 1.0
        b_v = float(np.mean(base_maes)) if base_maes else 1.0
        return {
            "val_loss": round(float(np.mean(val_losses)), 5) if val_losses else 0.0,
            "val_mae33": round(m_v, 5),
            "val_base_mae33": round(b_v, 5),
            "val_gain_pct": round(100.0 * (1.0 - m_v / max(1e-6, b_v)), 2),
            "val_area_cm2": round(float(np.mean(area_errs)), 4) if area_errs else 0.0,
        }

    # Sort training pool into loose length groups for minimal padding waste
    tr_real.sort(key=lambda r: int(r["n_frames"]))
    n_real = len(tr_real)
    best_mae = 1e9
    best_name = ""
    best_ev: Dict[str, float] = {}
    last_ev: Dict[str, float] = {}
    t_start = time.perf_counter()
    win_l, win_p, win_a = [], [], []

    for step in range(1, run_steps + 1):
        model.train()
        warm = min(1.0, step / 600.0)
        cos_f = 0.5 * (1.0 + math.cos(math.pi * step / run_steps))
        lr_now = 1e-5 + (args.lr - 1e-5) * cos_f * warm
        for pg in opt.param_groups:
            pg["lr"] = lr_now

        # 85% real narrow-IPA length-bucketed batch (+2 IPA+ gold recordings per batch), 15% 12-trill anchor batch!
        if synth_trill and (step % 7 == 0):
            idxs = rng.integers(0, len(synth_trill), size=args.batch_size)
            batch_recs = [synth_trill[int(i)] for i in idxs]
        else:
            n_gold = 2 if (tr_ref_gold and args.batch_size >= 8) else 0
            n_main = args.batch_size - n_gold
            w_span = min(n_real, max(n_main * 4, 256))
            c0 = int(rng.integers(0, max(1, n_real - w_span + 1)))
            idxs = rng.integers(c0, min(n_real, c0 + w_span), size=n_main)
            batch_recs = [tr_real[int(i)] for i in idxs]
            if n_gold > 0:
                g_idxs = rng.integers(0, len(tr_ref_gold), size=n_gold)
                batch_recs.extend(tr_ref_gold[int(i)] for i in g_idxs)

        b = _collate_items(batch_recs, use_rng=rng)
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            xh, _ = model(b["cond"], b["x_base"], b["pin_mask"], b["vm"])
        loss, parts = _compute_loss(xh, b["x_tgt"], b["x_base"], b["pin_mask"], b["vm"])
        if not torch.isfinite(loss):
            opt.zero_grad(set_to_none=True)
            continue
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
        opt.step()

        win_l.append(parts["loss"]); win_p.append(parts["pos"]); win_a.append(parts["area"])

        if step % 100 == 0 or step == run_steps:
            el = max(1e-3, time.perf_counter() - t_start)
            sps = (step * args.batch_size) / el
            eta_m = ((run_steps - step) / max(step / el, 1e-6)) / 60.0
            row: Dict[str, Any] = {
                "step": step, "lr": lr_now,
                "train_loss": round(float(np.mean(win_l)), 5),
                "pos_loss": round(float(np.mean(win_p)), 5),
                "area_loss": round(float(np.mean(win_a)), 5),
                "time": time.time(),
            }
            if (step % args.eval_every == 0 or step == run_steps) and not args.smoke:
                ev = _eval()
                last_ev = ev
                row.update(ev)
                torch.save({"step": step, "model": model.state_dict(), "metrics": ev}, out_dir / "latest.pt")
                if ev["val_mae33"] < best_mae:
                    best_mae = ev["val_mae33"]
                    best_name = f"ipa2tract_m33_s{step}_mae{best_mae:.4f}_gain{ev['val_gain_pct']:.1f}pct.pt"
                    best_ev = dict(ev)
                    torch.save({"step": step, "model": model.state_dict(), "metrics": ev}, out_dir / "best.pt")
                print(
                    f"[IPA2Tract-M33 s={step}/{run_steps}] loss={row['train_loss']:.4f} | "
                    f"val_mae33={ev['val_mae33']:.4f} (base={ev['val_base_mae33']:.4f}, gain=+{ev['val_gain_pct']:.1f}%) | "
                    f"area={ev['val_area_cm2']:.4f} cm² | {sps:.0f} utt/s",
                    flush=True,
                )
            if not args.smoke:
                append_jsonl(metrics_path, row)
                atomic_write_json(status_json, {
                    "model_key": "ipa2tract",
                    "name": f"IPA2Tract-M33 ({len(tr_real)//1000}k Strict Narrow-IPA + 12-Trills)",
                    "status": "completed" if step == run_steps else "running",
                    "step": step, "total_steps": run_steps, "lr": lr_now,
                    "samples_per_sec": round(sps, 1), "eta_minutes": round(eta_m, 1),
                    "best_ckpt": best_name or "training", "updated_at": time.time(),
                    "metrics": {**{k: v for k, v in row.items() if isinstance(v, (int, float)) and k not in ("step", "lr", "time")}, **last_ev},
                })
            win_l.clear(); win_p.clear(); win_a.clear()

    if args.smoke:
        print(f"[IPA2Tract-M33 SMOKE OK] steps={run_steps} loss={parts['loss']:.4f}", flush=True)
        return

    ck_b = torch.load(out_dir / "best.pt", map_location="cpu", weights_only=False)
    model.load_state_dict(ck_b["model"], strict=True)
    onnx_info = export_onnx(model, out_dir)
    (out_dir / "summary.json").write_text(json.dumps({
        "best_ckpt": best_name, "best_metrics": best_ev or last_ev, "metrics": last_ev, "onnx": onnx_info,
        "train_real": len(tr_real), "synth_trill": len(synth_trill), "val_real": len(va_real),
        "vocab_size": VOCAB_SIZE, "singing_included": False,
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[IPA2Tract-M33 DONE] best={best_name} | ONNX={onnx_info}", flush=True)


if __name__ == "__main__":
    main()
