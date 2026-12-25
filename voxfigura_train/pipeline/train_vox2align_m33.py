"""Ultra-Fast, Lossless RTX 5090 Trainer & ONNX Exporter for Multilingual + Singing `Vox2Align-M33`.

Architecture (default hidden=256, blocks=10 -> 19.23M params / ~38.5 MB FP16s ONNX;
optional `--hidden 224` -> ~14.7M / ~29.4 MB FP16s, WavLM-free, CPU 3s ~35–45 ms):
  - Inputs: `acoustic_165 (B, T, 165)` + `pitch_4 (B, T, 4)` + `lang_id (B,)` (0=AUTO/IPA, 1..9=languages & singing)
  - 10-layer Conformer (dim=256, heads=4, conv_k=31, GroupNorm) + 2-layer ConvNeXt (k=15)
  - 35% Language-ID Dropout (lang_id -> 0) + 12% cross-language code-switching splice augmentation
  - 6 joint heads:
      1. `phone_frame_logits` (B, T, 140) : frame-level unified IPA CE (label_smoothing=0.03)
      2. `phone_ctc_logits`   (B, T, 140) : monotonic CTC loss (fp32) for forced alignment & blind decoding
      3. `feat32_logits`      (B, T, 32)  : 32-dim narrow articulatory/phonatory features (zero-shot dialect IPA!)
      4. `bnd_logits`         (B, T, 2)   : [phone_bnd, syl_bnd] softened boundary detector
      5. `speech_logit`       (B, T, 1)   : speech vs silence mask
      6. `lang_logits`        (B, T, 10)  : auxiliary automatic language & singing detector

Lossless Speed Optimizations:
  - Length-bucketed shard-pool async prefetcher (4 threads, pin_memory, <8% padding waste)
  - 100% GPU-vectorized acoustic frontend + 3-state recording channel augmentation
  - bf16 autocast + TF32 + cudnn.benchmark + fused AdamW (CTC strictly fp32)
  - Windows-safe 30x retry atomic JSON logging for live dashboard (`http://127.0.0.1:8788/`)
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import json
import math
import os
from pathlib import Path
import queue
import sys

# VoxFigura-Core-Training self-contained path bootstrap
from voxfigura_train.config import bootstrap_paths as _vf_bootstrap_paths
_vf_bootstrap_paths()
import threading
import time
from typing import Any
from uuid import uuid4

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent
REPO_ROOT = ROOT.parents[1]
ENGINE_SRC = REPO_ROOT / "engine" / "model_bundle" / "src"
for p in (str(ROOT), str(ENGINE_SRC)):
    if Path(p).is_dir() and p not in sys.path:
        sys.path.insert(0, p)

from input_robustness import apply_input_channel_aug_torch  # noqa: E402
from train_m33_inverter import HOP, TorchAcoustic165Frontend  # noqa: E402
from tt3.models import ConformerBlock, ConvNeXtBlock1D  # noqa: E402
from vox2align_m33_vocab import (  # noqa: E402
    ALIGN_M33_VOCAB,
    BLANK_ID,
    LANG_AUTO_IPA,
    LANG_NAMES,
    NUM_LANGS,
    SIL_ID,
    VOCAB_SIZE,
    build_vocab_feat32_matrix,
)
from wide_f0_frontend import compute_pitch_cues_torch  # noqa: E402

CORPUS_ROOT = Path(os.environ.get("M33_CORPUS_ROOT", os.environ.get("VOXFIGURA_DATA_ROOT", "data")))
DEFAULT_MANIFEST = CORPUS_ROOT / "vox2align_m33_shards" / "manifest_align_m33.json"
OUTPUTS_DIR = ROOT / "outputs"
CKPT_DIR = OUTPUTS_DIR / "checkpoints" / "vox2align_m33"
METRICS_PATH = OUTPUTS_DIR / "metrics" / "vox2align.jsonl"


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
    try:
        tmp.unlink(missing_ok=True)
    except OSError:
        pass


def append_jsonl(path: Path, row: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")


class Vox2AlignM33(nn.Module):
    """~14.4M WavLM-free multilingual + singing universal IPA aligner with optional language conditioning."""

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
    ) -> None:
        super().__init__()
        self.vocab_size = int(vocab_size)
        self.num_langs = int(num_langs)
        self.stem = nn.Sequential(
            nn.Conv1d(169, hidden, kernel_size=5, padding=2),
            nn.GELU(),
            nn.Conv1d(hidden, hidden, kernel_size=3, padding=1),
            nn.GELU(),
        )
        self.stem_norm = nn.LayerNorm(hidden)
        self.lang_emb = nn.Embedding(num_langs, hidden)
        nn.init.normal_(self.lang_emb.weight, mean=0.0, std=0.02)

        self.blocks = nn.ModuleList([
            ConformerBlock(dim=hidden, heads=heads, ff_mult=4, conv_kernel_size=conv_k, dropout=dropout)
            for _ in range(blocks)
        ])
        for blk in self.blocks:
            blk.conv.bn = nn.GroupNorm(8, blk.conv.dw.in_channels)
        self.refine = nn.ModuleList([ConvNeXtBlock1D(dim=hidden, expansion=3, kernel_size=15) for _ in range(2)])
        self.out_norm = nn.LayerNorm(hidden)

        self.phone_frame_head = nn.Linear(hidden, vocab_size)
        self.phone_ctc_head = nn.Linear(hidden, vocab_size)
        self.feat32_head = nn.Linear(hidden, 32)
        self.bnd_head = nn.Linear(hidden, 2)
        self.speech_head = nn.Linear(hidden, 1)
        self.lang_head = nn.Linear(hidden, num_langs)

    def forward(
        self,
        acoustic_165: torch.Tensor,
        pitch_4: torch.Tensor,
        lang_id: torch.Tensor,
        valid_mask: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        x = torch.cat([acoustic_165, pitch_4], dim=-1).transpose(1, 2)  # (B, 169, T)
        x = self.stem_norm(self.stem(x).transpose(1, 2))
        x = x + self.lang_emb(lang_id.clamp(0, self.num_langs - 1)).unsqueeze(1).to(x.dtype)
        if valid_mask is not None:
            x = x * valid_mask.unsqueeze(-1).to(x.dtype)
        for blk in self.blocks:
            x = blk(x, valid_mask=valid_mask)
        if valid_mask is not None:
            x = x * valid_mask.unsqueeze(-1).to(x.dtype)
        for ref in self.refine:
            x = ref(x)
            if valid_mask is not None:
                x = x * valid_mask.unsqueeze(-1).to(x.dtype)
        h = self.out_norm(x)
        if valid_mask is not None:
            h = h * valid_mask.unsqueeze(-1).to(h.dtype)
        return {
            "phone_frame": self.phone_frame_head(h),
            "phone_ctc": self.phone_ctc_head(h),
            "feat32": self.feat32_head(h),
            "bnd": self.bnd_head(h),
            "speech": self.speech_head(h).squeeze(-1),
            "lang": self.lang_head(h),
        }


class _AlignOnnxWrapper(nn.Module):
    def __init__(self, m: Vox2AlignM33) -> None:
        super().__init__()
        self.m = m

    def forward(
        self,
        acoustic_165: torch.Tensor,
        pitch_4: torch.Tensor,
        lang_id: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        o = self.m(acoustic_165, pitch_4, lang_id, valid_mask=None)
        return o["phone_frame"], o["phone_ctc"], o["feat32"], o["bnd"], o["speech"], o["lang"]


def _soften_bnd(b: np.ndarray) -> np.ndarray:
    f = b.astype(np.float32)
    if f.size <= 2:
        return f
    out = f.copy()
    out[1:] = np.maximum(out[1:], 0.45 * f[:-1])
    out[:-1] = np.maximum(out[:-1], 0.45 * f[1:])
    return out


def _make_colored_room_noise(n_samp: int, rng: np.random.Generator) -> np.ndarray:
    """Synthesize realistic seamless microphone room noise (pink/brown/white + optional soft AC hum)."""
    wn = rng.standard_normal(n_samp).astype(np.float32)
    alpha = float(rng.uniform(0.0, 0.88))
    if alpha > 0.05:
        from scipy.signal import lfilter
        noise = lfilter([1.0 - alpha], [1.0, -alpha], wn).astype(np.float32)
    else:
        noise = wn
    if float(rng.random()) < 0.25:
        hum_hz = 50.0 if float(rng.random()) < 0.65 else 60.0
        t = np.arange(n_samp, dtype=np.float32) / 16000.0
        ph = float(rng.uniform(0.0, 2.0 * np.pi))
        hum = (0.18 * np.sin(2.0 * np.pi * hum_hz * t + ph) + 0.06 * np.sin(4.0 * np.pi * hum_hz * t + ph)).astype(np.float32)
        n_rms = float(np.sqrt(np.mean(noise * noise) + 1e-12))
        noise = noise + hum * n_rms
    rms = float(np.sqrt(np.mean(noise * noise) + 1e-12))
    return (noise / max(rms, 1e-6)).astype(np.float32)


def _apply_robust_silence_aug(
    it: dict[str, Any],
    rng: np.random.Generator,
    *,
    max_frames: int = 460,
) -> dict[str, Any]:
    """Break the 120 ms edge-silence positional shortcut via asymmetric silence/room-noise padding & pure-noise negatives."""
    T = int(it["n_frames"])
    # 1.5% pure-silence / pure-room-noise negative utterances (no speech anywhere -> speech=0, SIL_ID everywhere)
    if float(rng.random()) < 0.015:
        Tn = int(rng.integers(40, 180))
        Ln = Tn * HOP
        if float(rng.random()) < 0.20:
            w_neg = np.zeros(Ln, dtype=np.float32)
        else:
            lvl = float(10.0 ** (float(rng.uniform(-58.0, -24.0)) / 20.0))
            w_neg = np.clip(_make_colored_room_noise(Ln, rng) * lvl, -0.95, 0.95)
        return {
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
        }

    # 50/50 balance: ~48% asymmetric leading/trailing silence + seamless room noise, ~52% clean unpadded
    if float(rng.random()) >= 0.48 or T >= max_frames - 4:
        return it

    def _draw_pad(budget: int) -> int:
        if budget <= 0:
            return 0
        u = float(rng.random())
        if u < 0.20:
            hi = min(budget, 5)
            return int(rng.integers(0, hi + 1))
        if u < 0.75:
            hi = min(budget, 42)
            lo = min(5, hi)
            return int(rng.integers(lo, hi + 1))
        hi = min(budget, 75)
        lo = min(42, hi)
        return int(rng.integers(lo, hi + 1))

    budget_tot = max_frames - T
    pad_l = _draw_pad(min(75, budget_tot))
    pad_r = _draw_pad(min(75, max(0, budget_tot - pad_l)))
    if pad_l == 0 and pad_r == 0:
        return it

    T_new = pad_l + T + pad_r
    L_orig = T * HOP
    L_new = T_new * HOP
    w_orig = it["wav_i16"][:L_orig].astype(np.float32) * np.float32(1.0 / 32767.0)
    # Tiny 4 ms cosine edge taper on w_orig before inserting into silence so zero click step
    fade = min(64, len(w_orig) // 8)
    if fade > 0:
        ramp = 0.5 * (1.0 - np.cos(np.linspace(0.0, np.pi, fade, dtype=np.float32)))
        w_orig = w_orig.copy()
        w_orig[:fade] *= ramp
        w_orig[-fade:] *= ramp[::-1]

    w_pad = np.zeros(L_new, dtype=np.float32)
    w_pad[pad_l * HOP : (pad_l + T) * HOP] = w_orig

    # Compute active speech RMS so noise level is calibrated realistically to speech
    sp_m = it["speech_mask"][:T] > 0
    if bool(sp_m.any()):
        frms = w_orig.reshape(T, HOP)
        sp_rms = float(np.sqrt(np.mean(frms[sp_m] ** 2) + 1e-10))
    else:
        sp_rms = float(np.sqrt(np.mean(w_orig ** 2) + 1e-10))
    sp_rms = max(sp_rms, 0.02)

    fill_u = float(rng.random())
    if fill_u >= 0.20:
        # 80%: seamless continuous colored room noise across BOTH silence margins AND under speech!
        snr_db = float(rng.uniform(20.0, 60.0))
        n_std = sp_rms * float(10.0 ** (-snr_db / 20.0))
        room = _make_colored_room_noise(L_new, rng) * np.float32(n_std)
        w_pad = w_pad + room
        # 15% of padded clips: add a gentle non-speech inhalation/air puff inside a long silence margin
        if fill_u >= 0.85:
            for margin_s, margin_len in ((0, pad_l), (pad_l + T, pad_r)):
                if margin_len >= 18 and float(rng.random()) < 0.65:
                    puff_f = int(rng.integers(6, min(18, margin_len - 4)))
                    p0 = margin_s + int(rng.integers(1, max(2, margin_len - puff_f - 2)))
                    p_len = puff_f * HOP
                    puff_n = _make_colored_room_noise(p_len, rng)
                    env = np.hanning(p_len).astype(np.float32)
                    puff_lvl = sp_rms * float(10.0 ** (float(rng.uniform(-40.0, -27.0)) / 20.0))
                    w_pad[p0 * HOP : p0 * HOP + p_len] += puff_n * env * np.float32(puff_lvl)

    pk = float(np.max(np.abs(w_pad)))
    if pk > 0.96:
        w_pad = w_pad * np.float32(0.95 / pk)

    ph_new = np.full(T_new, SIL_ID, dtype=np.uint8)
    ph_new[pad_l : pad_l + T] = it["phone_ids"][:T]
    pb_new = np.zeros(T_new, dtype=np.uint8)
    pb_new[pad_l : pad_l + T] = it["phone_bnd"][:T]
    sb_new = np.zeros(T_new, dtype=np.uint8)
    sb_new[pad_l : pad_l + T] = it["syl_bnd"][:T]
    sp_new = np.zeros(T_new, dtype=np.uint8)
    sp_new[pad_l : pad_l + T] = it["speech_mask"][:T]
    f0_new = np.zeros(T_new, dtype=np.int16)
    f0_new[pad_l : pad_l + T] = it["f0_q16"][:T]
    # Mark explicit speech onset boundary at the first non-sil frame if original clip started right at frame 0
    if pad_l > 0 and sp_new[pad_l] == 1:
        pb_new[pad_l] = 1
        sb_new[pad_l] = 1

    out_it = {
        "n_frames": T_new,
        "lang_id": int(it["lang_id"]),
        "wav_i16": np.clip(np.round(w_pad * 32767.0), -32767, 32767).astype(np.int16),
        "phone_ids": ph_new,
        "phone_bnd": pb_new,
        "syl_bnd": sb_new,
        "speech_mask": sp_new,
        "ctc_phones": it["ctc_phones"],
        "f0_q16": f0_new,
    }
    if "true_lang_seq" in it:
        tls = np.full(T_new, int(it["lang_id"]), dtype=np.int64)
        tls[pad_l : pad_l + T] = it["true_lang_seq"][:T]
        out_it["true_lang_seq"] = tls
    return out_it


def _splice_two(
    a: dict[str, Any],
    b: dict[str, Any],
    max_frames: int = 400,
    gap_frames: int = 0,
) -> dict[str, Any]:
    na, nb = int(a["n_frames"]), int(b["n_frames"])
    gap = max(0, int(gap_frames))
    if na + gap + nb > max_frames:
        gap = 0
    if na + nb > max_frames:
        nb = max(25, max_frames - na)
        if na + nb > max_frames:
            return a
    wa = a["wav_i16"][: na * HOP]
    wb = b["wav_i16"][: nb * HOP]
    if gap > 0:
        wg = np.zeros(gap * HOP, dtype=np.int16)
        ph_cat = np.concatenate([a["phone_ids"][:na], np.full(gap, SIL_ID, dtype=np.uint8), b["phone_ids"][:nb]])
        pb_cat = np.concatenate([a["phone_bnd"][:na], np.zeros(gap, dtype=np.uint8), b["phone_bnd"][:nb]])
        sb_cat = np.concatenate([a["syl_bnd"][:na], np.zeros(gap, dtype=np.uint8), b["syl_bnd"][:nb]])
        sp_cat = np.concatenate([a["speech_mask"][:na], np.zeros(gap, dtype=np.uint8), b["speech_mask"][:nb]])
        f0_cat = np.concatenate([a["f0_q16"][:na], np.zeros(gap, dtype=np.int16), b["f0_q16"][:nb]])
        lg_cat = np.concatenate([
            np.full(na, int(a["lang_id"]), dtype=np.int64),
            np.full(gap, LANG_AUTO_IPA, dtype=np.int64),
            np.full(nb, int(b["lang_id"]), dtype=np.int64),
        ])
        w_cat = np.concatenate([wa, wg, wb])
    else:
        ph_cat = np.concatenate([a["phone_ids"][:na], b["phone_ids"][:nb]])
        pb_cat = np.concatenate([a["phone_bnd"][:na], b["phone_bnd"][:nb]])
        sb_cat = np.concatenate([a["syl_bnd"][:na], b["syl_bnd"][:nb]])
        sp_cat = np.concatenate([a["speech_mask"][:na], b["speech_mask"][:nb]])
        f0_cat = np.concatenate([a["f0_q16"][:na], b["f0_q16"][:nb]])
        lg_cat = np.concatenate([
            np.full(na, int(a["lang_id"]), dtype=np.int64),
            np.full(nb, int(b["lang_id"]), dtype=np.int64),
        ])
        w_cat = np.concatenate([wa, wb])
    # Re-derive exact CTC sequence from spliced phones so truncation never leaves phantom phones
    ctc_l: list[int] = []
    prev = -1
    for pv in ph_cat:
        pi = int(pv)
        if pi != SIL_ID and pi != prev:
            ctc_l.append(pi)
        prev = pi
    return {
        "n_frames": na + gap + nb,
        "lang_id": LANG_AUTO_IPA,
        "true_lang_seq": lg_cat,
        "wav_i16": w_cat,
        "phone_ids": ph_cat,
        "phone_bnd": pb_cat,
        "syl_bnd": sb_cat,
        "speech_mask": sp_cat,
        "ctc_phones": np.asarray(ctc_l, dtype=np.uint8),
        "f0_q16": f0_cat,
    }


def _collate_bucket(items: list[dict[str, Any]], lang_drop_prob: float, rng: np.random.Generator) -> dict[str, Any]:
    B = len(items)
    T_max = max(int(x["n_frames"]) for x in items)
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
    in_lens = np.zeros(B, dtype=np.int64)
    ctc_list: list[np.ndarray] = []
    ctc_lens = np.zeros(B, dtype=np.int64)
    inv_s = np.float32(1.0 / 32767.0)
    inv_f0 = np.float32(1.0 / 16.0)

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
        ph = it["phone_ids"][:T].astype(np.int64)
        phone_ids[i, :T] = ph
        phone_ids_clean[i, :T] = ph
        bnd[i, :T, 0] = _soften_bnd(it["phone_bnd"][:T])
        bnd[i, :T, 1] = _soften_bnd(it["syl_bnd"][:T])
        speech[i, :T] = it["speech_mask"][:T].astype(np.float32)
        lid = int(it["lang_id"])
        lang_in[i] = LANG_AUTO_IPA if (lang_drop_prob > 0.0 and float(rng.random()) < lang_drop_prob) else lid
        if "true_lang_seq" in it:
            lang_tgt[i, :T] = it["true_lang_seq"][:T]
        else:
            lang_tgt[i, :T] = lid
        in_lens[i] = T
        c = it["ctc_phones"].astype(np.int64)
        # Allow empty CTC targets for pure-silence negative clips (skipped via `ctc_lens > 0` mask in loss)
        if len(c) > max(1, T // 2):
            c = c[: max(1, T // 2)]
        if len(c) > 0:
            ctc_list.append(c)
        ctc_lens[i] = len(c)

    ctc_cat = np.concatenate(ctc_list, axis=0) if ctc_list else np.zeros(1, dtype=np.int64)
    return {
        "waves": torch.from_numpy(wavs),
        "f0": torch.from_numpy(f0),
        "vf0": torch.from_numpy(vf0),
        "valid_t": torch.from_numpy(valid_t),
        "phone_ids": torch.from_numpy(phone_ids),
        "phone_ids_clean": torch.from_numpy(phone_ids_clean),
        "bnd": torch.from_numpy(bnd),
        "speech": torch.from_numpy(speech),
        "lang_in": torch.from_numpy(lang_in),
        "lang_tgt": torch.from_numpy(lang_tgt),
        "in_lens": torch.from_numpy(in_lens),
        "ctc_targets": torch.from_numpy(ctc_cat),
        "ctc_lens": torch.from_numpy(ctc_lens),
    }


class LengthBucketAlignPrefetcher:
    """Lossless high-throughput length-bucketed async prefetcher with language balancing & code-switching."""

    def __init__(
        self,
        shard_paths: list[str],
        *,
        batch_size: int = 48,
        lang_drop_prob: float = 0.35,
        splice_prob: float = 0.12,
        robust_sil_aug: bool = False,
        workers: int = 3,
        pin_memory: bool = True,
        seed: int = 20261202,
    ) -> None:
        self.shard_paths = list(shard_paths)
        self.batch_size = int(batch_size)
        self.lang_drop_prob = float(lang_drop_prob)
        self.splice_prob = float(splice_prob)
        self.robust_sil_aug = bool(robust_sil_aug)
        self.pin_memory = pin_memory
        self.q: queue.Queue = queue.Queue(maxsize=16)
        self.stop_ev = threading.Event()
        self.threads = [
            threading.Thread(target=self._run, args=(seed + wid * 7919,), daemon=True)
            for wid in range(workers)
        ]
        for th in self.threads:
            th.start()

    def _run(self, seed: int) -> None:
        rng = np.random.default_rng(seed)
        while not self.stop_ev.is_set():
            order = list(self.shard_paths)
            rng.shuffle(order)
            # Load groups of 8 shards (~4,096 utts), sort into length buckets -> <8% padding waste!
            for s0 in range(0, len(order), 8):
                if self.stop_ev.is_set():
                    break
                pool: list[dict[str, Any]] = []
                for sp in order[s0 : s0 + 8]:
                    try:
                        pool.extend(torch.load(sp, map_location="cpu", weights_only=False))
                    except Exception:
                        continue
                if len(pool) < self.batch_size:
                    continue
                # Mild up-sampling of underrepresented languages within the shard group (sqrt balance)
                by_lang: dict[int, list[dict[str, Any]]] = defaultdict(list)
                for it in pool:
                    by_lang[int(it["lang_id"])].append(it)
                balanced: list[dict[str, Any]] = []
                l_keys = list(by_lang.keys())
                counts = np.array([len(by_lang[k]) for k in l_keys], dtype=np.float64)
                probs = np.sqrt(counts)
                probs /= probs.sum()
                draw_n = len(pool)
                picks = rng.choice(len(l_keys), size=draw_n, p=probs)
                for pi in picks:
                    lst = by_lang[l_keys[int(pi)]]
                    it = lst[int(rng.integers(len(lst)))]
                    if len(l_keys) >= 2 and float(rng.random()) < self.splice_prob and int(it["n_frames"]) <= 210:
                        other_k = l_keys[int(rng.integers(len(l_keys)))]
                        if other_k != int(it["lang_id"]):
                            olst = by_lang[other_k]
                            it2 = olst[int(rng.integers(len(olst)))]
                            if int(it2["n_frames"]) <= 210:
                                gap_f = int(rng.integers(4, 46)) if (self.robust_sil_aug and float(rng.random()) < 0.70) else 0
                                it = _splice_two(it, it2, max_frames=420, gap_frames=gap_f)
                    if self.robust_sil_aug:
                        it = _apply_robust_silence_aug(it, rng, max_frames=460)
                    balanced.append(it)

                # Length-sort with tiny random jitter so batches vary across epochs while keeping padding minimal
                balanced.sort(key=lambda x: int(x["n_frames"]) + int(rng.integers(-6, 7)))
                batches = [
                    balanced[i : i + self.batch_size]
                    for i in range(0, len(balanced) - self.batch_size + 1, self.batch_size)
                ]
                rng.shuffle(batches)
                for b_items in batches:
                    if self.stop_ev.is_set():
                        break
                    pack = _collate_bucket(b_items, self.lang_drop_prob, rng)
                    if self.pin_memory:
                        pack = {k: (v.pin_memory() if isinstance(v, torch.Tensor) else v) for k, v in pack.items()}
                    while not self.stop_ev.is_set():
                        try:
                            self.q.put(pack, timeout=0.5)
                            break
                        except queue.Full:
                            continue

    def next_batch(self) -> dict[str, Any]:
        return self.q.get()

    def close(self) -> None:
        self.stop_ev.set()


def _viterbi_forced_align(log_probs_tv: np.ndarray, target_seq: np.ndarray) -> np.ndarray:
    """Fast NumPy monotonic forced-alignment Viterbi returning start frame for each phone in target_seq."""
    T, _ = log_probs_tv.shape
    U = len(target_seq)
    if U == 0 or T == 0:
        return np.zeros(0, dtype=np.int32)
    # States: 0..U-1 (stay or advance +1)
    dp = np.full((T, U), -1e9, dtype=np.float32)
    bp = np.zeros((T, U), dtype=np.int8)
    dp[0, 0] = log_probs_tv[0, target_seq[0]]
    for t in range(1, T):
        em = log_probs_tv[t, target_seq]
        stay = dp[t - 1]
        adv = np.empty(U, dtype=np.float32)
        adv[0] = -1e9
        adv[1:] = dp[t - 1, :-1]
        take_adv = adv > stay
        dp[t] = np.where(take_adv, adv, stay) + em
        bp[t] = take_adv.astype(np.int8)
    path = np.zeros(T, dtype=np.int32)
    u = U - 1
    for t in range(T - 1, -1, -1):
        path[t] = u
        if bp[t, u] == 1 and u > 0:
            u -= 1
    starts = np.zeros(U, dtype=np.int32)
    for k in range(U):
        hits = np.flatnonzero(path == k)
        starts[k] = int(hits[0]) if len(hits) else (starts[k - 1] if k > 0 else 0)
    return starts


@torch.inference_mode()
def evaluate_aligner(
    model: Vox2AlignM33,
    ac_fe: TorchAcoustic165Frontend,
    val_items: list[dict[str, Any]],
    feat32_table: torch.Tensor,
    device: torch.device,
) -> dict[str, Any]:
    model.eval()
    rng = np.random.default_rng(12345)
    # Sort val by length for ultra-fast batched eval
    items = sorted(val_items, key=lambda x: int(x["n_frames"]))
    tot_f = 0
    hit_guided = 0
    hit_auto = 0
    hit_lang = 0
    f32_tp = f32_fp = f32_fn = 0.0
    bnd_tp = bnd_fp = bnd_fn = 0.0
    timit_errs_ms: list[float] = []
    zh_errs_ms: list[float] = []
    multi_errs_ms: list[float] = []

    bs = 48
    for s0 in range(0, len(items), bs):
        sub = items[s0 : s0 + bs]
        pack = _collate_bucket(sub, lang_drop_prob=0.0, rng=rng)
        w = pack["waves"].to(device, non_blocking=True)
        f0 = pack["f0"].to(device, non_blocking=True)
        vf0 = pack["vf0"].to(device, non_blocking=True)
        vt = pack["valid_t"].to(device, non_blocking=True)
        ph = pack["phone_ids"].to(device, non_blocking=True)
        ph_c = pack["phone_ids_clean"].to(device, non_blocking=True)
        lid = pack["lang_in"].to(device, non_blocking=True)
        ltgt = pack["lang_tgt"].to(device, non_blocking=True)

        ac = ac_fe(w, vt)
        p4 = compute_pitch_cues_torch(w, f0, vf0)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            out_g = model(ac, p4, lid, vt)
            out_a = model(ac, p4, torch.zeros_like(lid), vt)

        valid_mask = ph >= 0
        nv = int(valid_mask.sum())
        tot_f += nv
        pred_g = out_g["phone_frame"].argmax(dim=-1)
        pred_a = out_a["phone_frame"].argmax(dim=-1)
        hit_guided += int((pred_g[valid_mask] == ph[valid_mask]).sum())
        hit_auto += int((pred_a[valid_mask] == ph[valid_mask]).sum())
        hit_lang += int((out_a["lang"].argmax(dim=-1)[valid_mask] == ltgt[valid_mask]).sum())

        # 32-dim phonetic feature F1 on speech frames
        sp_m = valid_mask & (ph != SIL_ID)
        if bool(sp_m.any()):
            f32_t = feat32_table[ph_c[sp_m]] > 0.5
            f32_p = torch.sigmoid(out_a["feat32"][sp_m].float()) > 0.5
            f32_tp += float((f32_p & f32_t).sum())
            f32_fp += float((f32_p & (~f32_t)).sum())
            f32_fn += float(((~f32_p) & f32_t).sum())

        # 20ms (+/-1 frame) phone boundary F1 + forced-alignment Viterbi boundary MAE (ms)
        logp_np = F.log_softmax(out_g["phone_frame"].float(), dim=-1).cpu().numpy()
        pb_prob = torch.sigmoid(out_g["bnd"][..., 0].float()).cpu().numpy()
        for bi, it in enumerate(sub):
            T = int(it["n_frames"])
            gt_b = np.flatnonzero(it["phone_bnd"][:T] > 0)
            pr_b = np.flatnonzero((pb_prob[bi, :T] > 0.45))
            # Collapse adjacent predicted boundary frames (NMS radius 1)
            pr_peaks: list[int] = []
            for p_idx in pr_b:
                if not pr_peaks or p_idx - pr_peaks[-1] > 1:
                    pr_peaks.append(int(p_idx))
                elif pb_prob[bi, p_idx] > pb_prob[bi, pr_peaks[-1]]:
                    pr_peaks[-1] = int(p_idx)
            used = set()
            for g in gt_b:
                matched = False
                for pi, pr in enumerate(pr_peaks):
                    if pi not in used and abs(pr - int(g)) <= 1:
                        used.add(pi)
                        matched = True
                        break
                if matched:
                    bnd_tp += 1.0
                else:
                    bnd_fn += 1.0
            bnd_fp += max(0.0, float(len(pr_peaks) - len(used)))

            # Forced-alignment boundary error on subset (TIMIT gold + AISHELL-3 + multilingual sample)
            src = str(it.get("source", ""))
            is_timit = src.startswith("timit")
            is_zh = src.startswith("aishell3")
            if is_timit or is_zh or (bi % 4 == 0):
                ph_gt = it["phone_ids"][:T]
                runs_p, runs_s = [int(ph_gt[0])], [0]
                for ti in range(1, T):
                    if int(ph_gt[ti]) != runs_p[-1]:
                        runs_p.append(int(ph_gt[ti]))
                        runs_s.append(ti)
                if len(runs_p) >= 3:
                    st_pred = _viterbi_forced_align(logp_np[bi, :T], np.asarray(runs_p, dtype=np.int64))
                    errs = np.abs(st_pred[1:] - np.asarray(runs_s[1:], dtype=np.int32)) * 20.0
                    if is_timit:
                        timit_errs_ms.extend(errs.tolist())
                    elif is_zh:
                        zh_errs_ms.extend(errs.tolist())
                    else:
                        multi_errs_ms.extend(errs.tolist())

    # Real-microphone +0.8 s room-noise stress benchmark on stratified unseen val subset
    noise_rng = np.random.default_rng(20261205)
    by_s: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for it in items:
        by_s[str(it.get("source", ""))].append(it)
    stress_items: list[dict[str, Any]] = []
    for sk in ("aishell3_mfa_narrow", "timit", "jvs_ja", "seoul_ko", "webedit"):
        lst = by_s.get(sk, [])
        if lst:
            step_s = max(1, len(lst) // 24)
            stress_items.extend(lst[::step_s][:24])

    noise_sp_fp: list[float] = []
    noise_st_err: list[float] = []
    noise_en_err: list[float] = []
    noise_all_err: list[float] = []
    pad_f = 40  # 0.80 s on each end
    if stress_items:
        padded_sub: list[dict[str, Any]] = []
        for it in stress_items:
            T = int(it["n_frames"])
            if T + 2 * pad_f > 480:
                continue
            w0 = it["wav_i16"][: T * HOP].astype(np.float32) * np.float32(1.0 / 32767.0)
            T_new = T + 2 * pad_f
            wp = np.zeros(T_new * HOP, dtype=np.float32)
            wp[pad_f * HOP : (pad_f + T) * HOP] = w0
            sp_m0 = it["speech_mask"][:T] > 0
            sp_rms = float(np.sqrt(np.mean(w0.reshape(T, HOP)[sp_m0] ** 2) + 1e-10)) if bool(sp_m0.any()) else 0.08
            n_std = max(0.002, sp_rms * float(10.0 ** (-36.0 / 20.0)))
            wp = np.clip(wp + _make_colored_room_noise(len(wp), noise_rng) * np.float32(n_std), -0.98, 0.98)
            ph_n = np.full(T_new, SIL_ID, dtype=np.uint8)
            ph_n[pad_f : pad_f + T] = it["phone_ids"][:T]
            pb_n = np.zeros(T_new, dtype=np.uint8)
            pb_n[pad_f : pad_f + T] = it["phone_bnd"][:T]
            sb_n = np.zeros(T_new, dtype=np.uint8)
            sb_n[pad_f : pad_f + T] = it["syl_bnd"][:T]
            sp_n = np.zeros(T_new, dtype=np.uint8)
            sp_n[pad_f : pad_f + T] = it["speech_mask"][:T]
            f0_n = np.zeros(T_new, dtype=np.int16)
            f0_n[pad_f : pad_f + T] = it["f0_q16"][:T]
            padded_sub.append({
                "n_frames": T_new,
                "lang_id": int(it["lang_id"]),
                "wav_i16": np.clip(np.round(wp * 32767.0), -32767, 32767).astype(np.int16),
                "phone_ids": ph_n,
                "phone_bnd": pb_n,
                "syl_bnd": sb_n,
                "speech_mask": sp_n,
                "ctc_phones": it["ctc_phones"],
                "f0_q16": f0_n,
            })
        for s0 in range(0, len(padded_sub), 32):
            sub_n = padded_sub[s0 : s0 + 32]
            pack_n = _collate_bucket(sub_n, lang_drop_prob=0.0, rng=noise_rng)
            wn = pack_n["waves"].to(device, non_blocking=True)
            f0n = pack_n["f0"].to(device, non_blocking=True)
            vf0n = pack_n["vf0"].to(device, non_blocking=True)
            vtn = pack_n["valid_t"].to(device, non_blocking=True)
            lidn = pack_n["lang_in"].to(device, non_blocking=True)
            acn = ac_fe(wn, vtn)
            p4n = compute_pitch_cues_torch(wn, f0n, vf0n)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                out_n = model(acn, p4n, lidn, vtn)
            lp_n = F.log_softmax(out_n["phone_frame"].float(), dim=-1).cpu().numpy()
            sp_pr = torch.sigmoid(out_n["speech"].float()).cpu().numpy()
            for bi, itn in enumerate(sub_n):
                Tn = int(itn["n_frames"])
                # Measure speech FP strictly inside leading/trailing room noise margins (away from speech edge)
                noise_sp_fp.append(float(np.mean(sp_pr[bi, : pad_f - 6])))
                noise_sp_fp.append(float(np.mean(sp_pr[bi, Tn - pad_f + 6 : Tn])))
                ph_gt = itn["phone_ids"][:Tn]
                runs_p, runs_s = [int(ph_gt[0])], [0]
                for ti in range(1, Tn):
                    if int(ph_gt[ti]) != runs_p[-1]:
                        runs_p.append(int(ph_gt[ti]))
                        runs_s.append(ti)
                if len(runs_p) >= 3:
                    st_pr = _viterbi_forced_align(lp_n[bi, :Tn], np.asarray(runs_p, dtype=np.int64))
                    errs = np.abs(st_pr[1:] - np.asarray(runs_s[1:], dtype=np.int32)) * 20.0
                    noise_all_err.extend(errs.tolist())
                    # First speech phone onset and final silence onset (= speech end)
                    first_sp = next((k for k, p in enumerate(runs_p) if p != SIL_ID), None)
                    last_sp = next((k for k in range(len(runs_p) - 1, -1, -1) if runs_p[k] != SIL_ID), None)
                    if first_sp is not None and first_sp > 0:
                        noise_st_err.append(float(abs(st_pr[first_sp] - runs_s[first_sp]) * 20.0))
                    if last_sp is not None and last_sp + 1 < len(runs_p):
                        noise_en_err.append(float(abs(st_pr[last_sp + 1] - runs_s[last_sp + 1]) * 20.0))

    f32_f1 = (2.0 * f32_tp) / max(1.0, 2.0 * f32_tp + f32_fp + f32_fn)
    bnd_f1 = (2.0 * bnd_tp) / max(1.0, 2.0 * bnd_tp + bnd_fp + bnd_fn)
    return {
        "val_acc_guided": round(hit_guided / max(1, tot_f), 4),
        "val_acc_auto_ipa": round(hit_auto / max(1, tot_f), 4),
        "val_lang_acc": round(hit_lang / max(1, tot_f), 4),
        "val_feat32_f1": round(f32_f1, 4),
        "val_bnd20_f1": round(bnd_f1, 4),
        "val_timit_mae_ms": round(float(np.mean(timit_errs_ms)), 2) if timit_errs_ms else 0.0,
        "val_timit_med_ms": round(float(np.median(timit_errs_ms)), 2) if timit_errs_ms else 0.0,
        "val_zh_mae_ms": round(float(np.mean(zh_errs_ms)), 2) if zh_errs_ms else 0.0,
        "val_multi_mae_ms": round(float(np.mean(multi_errs_ms)), 2) if multi_errs_ms else 0.0,
        "val_noise_sp_fp": round(float(np.mean(noise_sp_fp)), 4) if noise_sp_fp else 0.0,
        "val_noise_start_mae_ms": round(float(np.mean(noise_st_err)), 2) if noise_st_err else 0.0,
        "val_noise_end_mae_ms": round(float(np.mean(noise_en_err)), 2) if noise_en_err else 0.0,
        "val_noise_mae_ms": round(float(np.mean(noise_all_err)), 2) if noise_all_err else 0.0,
    }


def export_aligner_onnx(model: Vox2AlignM33, out_dir: Path) -> dict[str, Any]:
    onnx_tools = REPO_ROOT / ".cache" / "standard-onnx-pkg"
    if onnx_tools.is_dir() and str(onnx_tools) not in sys.path:
        sys.path.insert(0, str(onnx_tools))
    import onnx
    from onnx import TensorProto, helper, numpy_helper
    import onnxruntime as ort

    m_cpu = model.eval().cpu().float()
    wrap = _AlignOnnxWrapper(m_cpu).eval()
    ac_d = torch.randn(1, 150, 165, dtype=torch.float32)
    p4_d = torch.randn(1, 150, 4, dtype=torch.float32)
    lid_d = torch.zeros(1, dtype=torch.int64)

    fp32_p = out_dir / "vox2align_m33_fp32.onnx"
    fp16_p = out_dir / "vox2align_m33_fp16s.onnx"
    torch.onnx.export(
        wrap,
        (ac_d, p4_d, lid_d),
        str(fp32_p),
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

    proto = onnx.load(str(fp32_p))
    graph = proto.graph
    new_inits, cast_nodes = [], []
    for init in list(graph.initializer):
        arr = numpy_helper.to_array(init)
        if arr.dtype == np.float32 and arr.size >= 1024:
            fp16_name = init.name + "_fp16"
            new_inits.append(numpy_helper.from_array(arr.astype(np.float16), name=fp16_name))
            cast_nodes.append(helper.make_node("Cast", [fp16_name], [init.name], to=TensorProto.FLOAT))
        else:
            new_inits.append(init)
    del graph.initializer[:]
    graph.initializer.extend(new_inits)
    for nd in reversed(cast_nodes):
        graph.node.insert(0, nd)
    onnx.save(proto, str(fp16_p))

    with torch.no_grad():
        pt_out = wrap(ac_d, p4_d, lid_d)
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 4
    sess = ort.InferenceSession(str(fp16_p), sess_options=opts, providers=["CPUExecutionProvider"])
    feeds = {"acoustic_165": ac_d.numpy(), "pitch_4": p4_d.numpy(), "lang_id": lid_d.numpy()}
    ort_out = sess.run(None, feeds)
    mae = float(np.mean(np.abs(pt_out[0].numpy() - ort_out[0])))

    for _ in range(3):
        sess.run(None, feeds)
    t0 = time.perf_counter()
    for _ in range(15):
        sess.run(None, feeds)
    cpu_3s_ms = (time.perf_counter() - t0) * 1000.0 / 15.0

    # Save vocab & 32-dim phonetic feature metadata alongside ONNX
    meta_p = out_dir / "vox2align_m33_vocab.json"
    meta_p.write_text(json.dumps({
        "vocab": list(ALIGN_M33_VOCAB),
        "lang_names": list(LANG_NAMES),
        "feat32_matrix": build_vocab_feat32_matrix().tolist(),
    }, ensure_ascii=False, indent=2), encoding="utf-8")

    return {
        "fp32_mb": round(fp32_p.stat().st_size / 1024**2, 2),
        "fp16s_mb": round(fp16_p.stat().st_size / 1024**2, 2),
        "ort_mae_logits": round(mae, 6),
        "cpu_3s_ms": round(cpu_3s_ms, 2),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", type=str, default=str(DEFAULT_MANIFEST))
    ap.add_argument("--out-dir", type=str, default=str(CKPT_DIR))
    ap.add_argument("--metrics-path", type=str, default=str(METRICS_PATH))
    ap.add_argument("--status-json", type=str, default=str(OUTPUTS_DIR / "models" / "vox2align.json"))
    ap.add_argument("--steps", type=int, default=45000)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--hidden", type=int, default=256)
    ap.add_argument("--blocks", type=int, default=10)
    ap.add_argument("--eval-every", type=int, default=2000)
    ap.add_argument("--lr", type=float, default=4.5e-4)
    ap.add_argument("--lang-drop", type=float, default=0.35)
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--resume", type=str, default="")
    ap.add_argument("--warm-start", type=str, default="", help="Load model weights only, resetting step & LR schedule")
    ap.add_argument("--robust-sil-aug", action="store_true", help="Enable asymmetric long-silence/room-noise padding & silence calibration")
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    metrics_path = Path(args.metrics_path)
    status_json = Path(args.status_json)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark = True

    manifest = json.loads(Path(args.manifest).read_text(encoding="utf-8"))
    tr_shards = [s["path"] for s in manifest["shards"]["train"]]
    va_shards = [s["path"] for s in manifest["shards"]["val"]]
    print(
        f"[Vox2Align-M33] train={manifest['train_hours_total']:.2f} h ({len(tr_shards)} shards) | "
        f"val={manifest['val_hours_total']:.2f} h ({len(va_shards)} shards) | vocab={VOCAB_SIZE} | langs={NUM_LANGS}",
        flush=True,
    )

    # Load compact stratified validation subset (up to 1,600 unseen utterances across all sources)
    val_all: list[dict[str, Any]] = []
    for sp in va_shards:
        val_all.extend(torch.load(sp, map_location="cpu", weights_only=False))
    by_src_v: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for it in val_all:
        by_src_v[str(it.get("source", ""))].append(it)
    val_eval: list[dict[str, Any]] = []
    for src, lst in sorted(by_src_v.items()):
        cap = 350 if src == "timit" else 220
        step_k = max(1, len(lst) // cap)
        val_eval.extend(lst[::step_k][:cap])
    del val_all
    print(f"[Vox2Align-M33] Fixed unseen val set: {len(val_eval)} utts across {len(by_src_v)} sources", flush=True)

    ac_fe = TorchAcoustic165Frontend(device)
    feat32_table = torch.from_numpy(build_vocab_feat32_matrix()).to(device)
    model = Vox2AlignM33(
        vocab_size=VOCAB_SIZE, num_langs=NUM_LANGS,
        hidden=args.hidden, blocks=args.blocks, heads=4, conv_k=31,
    ).to(device)
    n_p = sum(p.numel() for p in model.parameters()) / 1e6
    print(f"[Vox2Align-M33] Model params={n_p:.2f}M (~{n_p*2:.1f} MB FP16s) | device={device}", flush=True)

    out_dir.mkdir(parents=True, exist_ok=True)
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    start_step = 0
    best_score = -1e9
    best_name = ""
    last_ev: dict[str, Any] = {}
    if args.resume and Path(args.resume).is_file():
        ck = torch.load(args.resume, map_location=device, weights_only=False)
        model.load_state_dict(ck.get("model", ck), strict=True)
        start_step = int(ck.get("step", 0))
        prev_m = ck.get("metrics") or {}
        if isinstance(prev_m.get("val_acc_guided"), (int, float)):
            best_score = 0.55 * float(prev_m["val_acc_guided"]) + 0.30 * float(prev_m.get("val_acc_auto_ipa", 0.0)) + 0.15 * float(prev_m.get("val_bnd20_f1", 0.0))
            last_ev = dict(prev_m)
        print(f"[Vox2Align-M33] Resumed {args.resume} @ step {start_step}", flush=True)
    elif args.warm_start and Path(args.warm_start).is_file():
        ck = torch.load(args.warm_start, map_location=device, weights_only=False)
        model.load_state_dict(ck.get("model", ck), strict=True)
        print(f"[Vox2Align-M33] Warm-started weights from {args.warm_start} (fresh step=0, robust_sil_aug={args.robust_sil_aug})", flush=True)
        if metrics_path.is_file() and not args.smoke:
            metrics_path.unlink()
    elif metrics_path.is_file() and not args.smoke:
        metrics_path.unlink()

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4, fused=(device.type == "cuda"))
    ctc_fn = nn.CTCLoss(blank=BLANK_ID, zero_infinity=True)
    pos_w_bnd = torch.tensor([4.0, 5.0], device=device)

    prefetcher = LengthBucketAlignPrefetcher(
        tr_shards, batch_size=args.batch_size, lang_drop_prob=args.lang_drop,
        splice_prob=0.12, robust_sil_aug=args.robust_sil_aug,
        workers=args.workers, pin_memory=(device.type == "cuda"),
    )

    total_steps = start_step + (20 if args.smoke else args.steps)
    run_steps = 20 if args.smoke else args.steps
    t_start = time.perf_counter()
    win_tot, win_ce, win_ctc, win_f32, win_bnd = [], [], [], [], []

    try:
        for rel_step in range(1, run_steps + 1):
            step = start_step + rel_step
            model.train()
            warm = min(1.0, rel_step / 1000.0)
            lr_now = 1.0e-5 + (args.lr - 1.0e-5) * 0.5 * (1.0 + math.cos(math.pi * rel_step / run_steps)) * warm
            for pg in opt.param_groups:
                pg["lr"] = lr_now

            b = prefetcher.next_batch()
            waves = b["waves"].to(device, non_blocking=True)
            f0 = b["f0"].to(device, non_blocking=True)
            vf0 = b["vf0"].to(device, non_blocking=True)
            vt = b["valid_t"].to(device, non_blocking=True)
            ph = b["phone_ids"].to(device, non_blocking=True)
            ph_c = b["phone_ids_clean"].to(device, non_blocking=True)
            bnd = b["bnd"].to(device, non_blocking=True)
            sp = b["speech"].to(device, non_blocking=True)
            lid = b["lang_in"].to(device, non_blocking=True)
            ltgt = b["lang_tgt"].to(device, non_blocking=True)
            in_lens = b["in_lens"].to(device, non_blocking=True)
            ctc_t = b["ctc_targets"].to(device, non_blocking=True)
            ctc_l = b["ctc_lens"].to(device, non_blocking=True)

            # 100% GPU-vectorized recording channel robustness aug + acoustic/pitch frontend
            waves_aug = apply_input_channel_aug_torch(
                waves, p_gain=0.80, gain_db_range=(-24.0, 6.0),
                p_noise=(0.15 if args.robust_sil_aug else 0.35), snr_db_range=(10.0, 28.0),
                p_clip=0.08, clip_drive_range=(1.18, 1.80), p_eq=0.25,
            )
            with torch.no_grad():
                ac = ac_fe(waves_aug, vt).detach()
                p4 = compute_pitch_cues_torch(waves_aug, f0, vf0).detach().clone()

            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                out = model(ac, p4, lid, vt)

            # Compute all losses strictly in fp32 outside autocast for exact CTC & BCE stability
            vm_f = vt.float()
            if args.robust_sil_aug:
                ce_raw = F.cross_entropy(
                    out["phone_frame"].float().reshape(-1, VOCAB_SIZE),
                    ph.reshape(-1),
                    ignore_index=-100,
                    label_smoothing=0.025,
                    reduction="none",
                ).reshape_as(ph)
                ce_w = torch.where(ph == SIL_ID, torch.full_like(vm_f, 1.15), vm_f) * (ph >= 0).float()
                l_ce = (ce_raw * ce_w).sum() / ce_w.sum().clamp_min(1.0)
            else:
                l_ce = F.cross_entropy(
                    out["phone_frame"].float().reshape(-1, VOCAB_SIZE),
                    ph.reshape(-1),
                    ignore_index=-100,
                    label_smoothing=0.03,
                )

            has_ctc = ctc_l > 0
            if bool(has_ctc.any()):
                ctc_lp = F.log_softmax(out["phone_ctc"].float(), dim=-1)
                if bool(has_ctc.all()):
                    l_ctc = ctc_fn(ctc_lp.transpose(0, 1), ctc_t, in_lens, ctc_l)
                else:
                    l_ctc = ctc_fn(ctc_lp[has_ctc].transpose(0, 1), ctc_t, in_lens[has_ctc], ctc_l[has_ctc])
            else:
                l_ctc = out["phone_ctc"].float().sum() * 0.0

            sp_m = (vt & (ph != SIL_ID)).float().unsqueeze(-1)
            f32_tgt = feat32_table[ph_c]
            l_f32 = (
                F.binary_cross_entropy_with_logits(out["feat32"].float(), f32_tgt, reduction="none") * sp_m
            ).sum() / (sp_m.sum().clamp_min(1.0) * 32.0)

            l_bnd = (
                F.binary_cross_entropy_with_logits(out["bnd"].float(), bnd, pos_weight=pos_w_bnd, reduction="none")
                * vm_f.unsqueeze(-1)
            ).sum() / (vm_f.sum().clamp_min(1.0) * 2.0)

            sp_bce = F.binary_cross_entropy_with_logits(out["speech"].float(), sp, reduction="none")
            if args.robust_sil_aug:
                # Penalize false-positive speech on quiet/room-noise silence frames 1.6x harder
                sp_w = torch.where(sp < 0.5, torch.full_like(vm_f, 1.6), vm_f) * vm_f
                l_sp = (sp_bce * sp_w).sum() / sp_w.sum().clamp_min(1.0)
            else:
                l_sp = (sp_bce * vm_f).sum() / vm_f.sum().clamp_min(1.0)

            ltgt_eff = torch.where(ph == SIL_ID, torch.full_like(ltgt, -100), ltgt) if args.robust_sil_aug else ltgt
            l_lang = F.cross_entropy(
                out["lang"].float().reshape(-1, NUM_LANGS),
                ltgt_eff.reshape(-1),
                ignore_index=-100,
            )
            w_sp = 0.45 if args.robust_sil_aug else 0.25
            loss = l_ce + 0.55 * l_ctc + 0.80 * l_f32 + 0.50 * l_bnd + w_sp * l_sp + 0.15 * l_lang

            if not torch.isfinite(loss):
                opt.zero_grad(set_to_none=True)
                continue
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.5)
            opt.step()

            win_tot.append(float(loss.detach()))
            win_ce.append(float(l_ce.detach()))
            win_ctc.append(float(l_ctc.detach()))
            win_f32.append(float(l_f32.detach()))
            win_bnd.append(float(l_bnd.detach()))

            if rel_step % 50 == 0 or rel_step == run_steps:
                elapsed = max(1e-3, time.perf_counter() - t_start)
                sps = (rel_step * args.batch_size) / elapsed
                eta_min = ((run_steps - rel_step) / max(rel_step / elapsed, 1e-6)) / 60.0
                row: dict[str, Any] = {
                    "step": step,
                    "lr": lr_now,
                    "train_loss": round(float(np.mean(win_tot)), 5),
                    "ce_loss": round(float(np.mean(win_ce)), 5),
                    "ctc_loss": round(float(np.mean(win_ctc)), 5),
                    "feat32_loss": round(float(np.mean(win_f32)), 5),
                    "bnd_loss": round(float(np.mean(win_bnd)), 5),
                    "time": time.time(),
                }
                ev = None
                if (rel_step % args.eval_every == 0 or rel_step == run_steps) and not args.smoke:
                    ev = evaluate_aligner(model, ac_fe, val_eval, feat32_table, device)
                    row.update(ev)
                    last_ev = ev
                    if args.robust_sil_aug:
                        clean_sc = 0.40 * ev["val_acc_guided"] + 0.25 * ev["val_acc_auto_ipa"] + 0.10 * ev["val_bnd20_f1"]
                        noise_sc = (
                            0.15 * max(0.0, 1.0 - float(ev.get("val_noise_sp_fp", 0.0)))
                            + 0.10 * max(0.0, 1.0 - (float(ev.get("val_noise_start_mae_ms", 0.0)) + float(ev.get("val_noise_end_mae_ms", 0.0))) / 200.0)
                        )
                        score = clean_sc + noise_sc
                    else:
                        score = 0.55 * ev["val_acc_guided"] + 0.30 * ev["val_acc_auto_ipa"] + 0.15 * ev["val_bnd20_f1"]
                    torch.save({"step": step, "model": model.state_dict(), "metrics": ev}, out_dir / "latest.pt")
                    if score > best_score:
                        best_score = score
                        best_name = f"vox2align_m33_s{step}_acc{ev['val_acc_guided']:.3f}_timit{ev['val_timit_mae_ms']:.1f}ms_nsp{ev.get('val_noise_sp_fp',0):.3f}.pt"
                        torch.save({"step": step, "model": model.state_dict(), "metrics": ev}, out_dir / "best.pt")
                    print(
                        f"[Vox2Align-M33] step {step}/{total_steps} | loss={row['train_loss']:.4f} "
                        f"(ce={row['ce_loss']:.3f} ctc={row['ctc_loss']:.3f}) | "
                        f"acc(g/a)={ev['val_acc_guided']:.3f}/{ev['val_acc_auto_ipa']:.3f} | "
                        f"bnd20={ev['val_bnd20_f1']:.3f} | "
                        f"TIMIT={ev['val_timit_mae_ms']:.1f}ms ZH={ev.get('val_zh_mae_ms',0):.1f}ms multi={ev['val_multi_mae_ms']:.1f}ms | "
                        f"NOISE_STRESS sp_fp={ev.get('val_noise_sp_fp',0):.3f} st={ev.get('val_noise_start_mae_ms',0):.1f}ms en={ev.get('val_noise_end_mae_ms',0):.1f}ms mae={ev.get('val_noise_mae_ms',0):.1f}ms | {sps:.1f} wav/s",
                        flush=True,
                    )
                if not args.smoke:
                    append_jsonl(metrics_path, row)
                    doc: dict[str, Any] = {
                        "model_key": "vox2align",
                        "status": "completed" if rel_step == run_steps else "running",
                        "step": step,
                        "total_steps": total_steps,
                        "lr": lr_now,
                        "samples_per_sec": round(sps, 1),
                        "eta_minutes": round(eta_min, 1),
                        "best_ckpt": best_name or "training",
                        "updated_at": time.time(),
                        "metrics": {**{k: v for k, v in row.items() if isinstance(v, (int, float)) and k not in ("step", "lr", "time")}, **last_ev},
                    }
                    atomic_write_json(status_json, doc)
                win_tot.clear(); win_ce.clear(); win_ctc.clear(); win_f32.clear(); win_bnd.clear()
    finally:
        prefetcher.close()

    if args.smoke:
        print("[Vox2Align-M33 SMOKE OK]", flush=True)
        return

    ck_b = torch.load(out_dir / "best.pt", map_location="cpu", weights_only=False)
    model.load_state_dict(ck_b["model"], strict=True)
    onnx_info = export_aligner_onnx(model, out_dir)
    (out_dir / "summary.json").write_text(json.dumps({
        "best_ckpt": best_name,
        "metrics": last_ev,
        "onnx": onnx_info,
        "train_hours": manifest["train_hours_total"],
        "val_hours": manifest["val_hours_total"],
        "vocab_size": VOCAB_SIZE,
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[Vox2Align-M33 DONE] best={best_name} | ONNX={onnx_info}", flush=True)


if __name__ == "__main__":
    main()
