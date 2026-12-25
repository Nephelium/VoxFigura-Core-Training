"""Core 2.3 Phase 1A (`T5_v23`): Drop-In `Text2Prosody-Lite v3.1` Training, Verification & Benchmarking.

Upgrades over Core 2.2 (`T5_v22`):
  1. Consumes isolated zero-leakage `p5` cache (`prep_core23_prosody_cache.py`):
     - Clean neutral/clear English (`timit + librispeech + expresso_default + expresso_enunciated`)
     - Leak-free `brk_minor` <-> `pause_flag` decoupling (70% unpunctuated / 30% punctuated comma aug)
     - Real Japanese `is_long` (~5–8% via HTS merged long vowels + geminate fricatives)
     - Genuine multilingual `? / !` supervision (EN clean + JSUT HTS final `/F:...#1_` + AISHELL-3 `吗`)
     - Real acoustic Korean multi-clause pauses (spliced same-stem Seoul pairs) + dual-mode `pWord` word-pos
  2. Warm-starts `strict=True` from Core 2.2 `outputs/checkpoints/text2prosody_m33_v22/best.pt`.
  3. Selective KD anchor (`0.03`): ONLY on declarative non-long `zh/ja` (never anchoring leaked pauses,
     noisy Expresso EN, `is_long=1`, or `? / !` contours).
  4. Utterance-level F0 std preservation loss (`0.15`) to combat SmoothL1 F0 mean-shrinkage
     (`en/ko` F0 std ratio `0.59–0.64x` -> `>= 0.78x`) + `2.5x` F0 focus on `? / !` last-2 syllables.
  5. Exports drop-in FP32 + FP16s ONNX (`100%` identical I/O schema), verifies `B=1/B=2` parity `< 5e-3`,
     browser `detectLimits > 0.05`, runs full Core 2.2 vs Core 2.3 A/B benchmark into
     `outputs/benchmarks/t5_v23_gate_report.json`, and stages verified FP16s ONNX to
     `outputs/staging_core23/models/Text2Prosody-Lite/text2prosody_lite.onnx`.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import sys

# VoxFigura-Core-Training self-contained path bootstrap
from voxfigura_train.config import bootstrap_paths as _vf_bootstrap_paths
_vf_bootstrap_paths()
import time
from typing import Any
from uuid import uuid4

import numpy as np
import onnxruntime as ort
import torch
import torch.nn as nn
import torch.nn.functional as F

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

from vox2align_m33_vocab import build_vocab_feat32_matrix  # noqa: E402
from prep_core23_prosody_cache import (  # noqa: E402
    DEFAULT_CACHE_PATH,
    DUR_REF_MS,
    LANG_AR,
    LANG_EN,
    LANG_FA,
    LANG_IPA,
    LANG_JA,
    LANG_KO,
    LANG_ZH,
    NUM_LANGS,
    NUM_PUNCTS,
    NUM_ROLES,
    NUM_TONE_STRESS,
    PAUSE_REF_MS,
    PHON_FEAT_DIM,
    POS_STRUCT_DIM,
    PROSODY_LANG_NAMES,
    PUNCT_COMMA,
    PUNCT_EXCLAIM,
    PUNCT_NONE,
    PUNCT_PERIOD,
    PUNCT_QUESTION,
    ST_CLAMP_MAX,
    ST_CLAMP_MIN,
    TONE_JA_FALL,
    TONE_JA_H,
    TONE_JA_L,
    TONE_NONE,
    TONE_UNIV_H,
    TONE_UNIV_L,
    TONE_ZH_1,
    TONE_ZH_3,
    TONE_ZH_HALF3,
    assert_clean_isolation,
    atomic_torch_save,
    load_or_build_core23_prosody_cache,
)

for p_str in reversed((str(ENGINE_SRC), str(ROOT), str(ENGINE_DIR))):
    if Path(p_str).is_dir():
        while p_str in sys.path:
            sys.path.remove(p_str)
        sys.path.insert(0, p_str)

assert_clean_isolation()

OUTPUTS_DIR = ROOT / "outputs"
DEFAULT_WARMSTART = OUTPUTS_DIR / "checkpoints" / "text2prosody_m33_v22" / "best.pt"
DEFAULT_CORE22_ONNX = ENGINE_DIR / "model_bundle" / "models" / "Text2Prosody-Lite" / "text2prosody_lite.onnx"
DEFAULT_OUT_DIR = OUTPUTS_DIR / "checkpoints" / "text2prosody_m33_v23"
DEFAULT_METRICS_PATH = OUTPUTS_DIR / "metrics" / "text2prosody_core23.jsonl"
DEFAULT_GATE_REPORT = OUTPUTS_DIR / "benchmarks" / "t5_v23_gate_report.json"
DEFAULT_STAGING_ONNX = OUTPUTS_DIR / "staging_core23" / "models" / "Text2Prosody-Lite" / "text2prosody_lite.onnx"

_PROGRESS_META_KEYS = frozenset({"step", "lr", "time"})


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False)
    tmp = path.parent / f".{path.name}.{os.getpid()}.{uuid4().hex[:8]}.tmp"
    try:
        tmp.write_text(text, encoding="utf-8")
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


def _append_jsonl(path: Path, row: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _write_progress(
    out_dir: Path,
    *,
    status: str,
    step: int,
    total_steps: int,
    lr: float | None = None,
    samples_per_sec: float,
    eta_minutes: float,
    best_ckpt: str = "",
    metrics: dict[str, Any],
) -> None:
    clean_metrics = {
        k: v
        for k, v in metrics.items()
        if k not in _PROGRESS_META_KEYS
        and isinstance(v, (int, float, bool))
        and (isinstance(v, bool) or math.isfinite(float(v)))
    }
    payload: dict[str, Any] = {
        "updated_at": round(time.time(), 3),
        "step_id": "T5_v23",
        "model_key": "text2prosody_core23",
        "script": "train_text2prosody_core23.py",
        "status": status,
        "step": int(step),
        "total_steps": int(total_steps),
        "lr": lr,
        "samples_per_sec": round(float(samples_per_sec), 1),
        "eta_minutes": round(float(eta_minutes), 1),
        "pct": round(100.0 * step / max(1, total_steps), 1),
        "best_ckpt": best_ckpt,
        "metrics": clean_metrics,
    }
    _atomic_write_json(out_dir / "progress.json", payload)
    if "smoke" not in str(out_dir).lower():
        try:
            import core23_status
            core23_status.set_stage(
                "P1A_text2prosody",
                status=("running" if status == "running" else "verifying"),
                owner="prosody-data-expert",
                step=int(step),
                total_steps=int(total_steps),
                eta_minutes=round(float(eta_minutes), 1),
                metrics=clean_metrics,
            )
        except Exception:
            pass


# ---------------------------------------------------------------------------
# Self-Contained Conformer + Drop-In Text2ProsodyM33 (100% state_dict compatible)
# ---------------------------------------------------------------------------
class RelPosSelfAttention(nn.Module):
    def __init__(self, dim: int = 192, heads: int = 4, max_rel_dist: int = 512, dropout: float = 0.1) -> None:
        super().__init__()
        if dim % heads != 0:
            raise ValueError(f"dim={dim} must be divisible by heads={heads}")
        self.heads = heads
        self.head_dim = dim // heads
        self.scale = self.head_dim ** -0.5
        self.max_rel_dist = max_rel_dist
        self.to_qkv = nn.Linear(dim, dim * 3, bias=False)
        self.rel_emb = nn.Embedding(2 * max_rel_dist + 1, self.head_dim)
        self.to_out = nn.Linear(dim, dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, valid_mask: torch.Tensor | None = None) -> torch.Tensor:
        bsz, seq_len, _ = x.shape
        qkv = self.to_qkv(x).view(bsz, seq_len, 3, self.heads, self.head_dim)
        q, k, v = qkv.unbind(dim=2)
        q = q.transpose(1, 2)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)

        dots = torch.matmul(q, k.transpose(-2, -1)) * self.scale
        pos = torch.arange(seq_len, device=x.device)
        rel_idx = (pos[:, None] - pos[None, :]).clamp(-self.max_rel_dist, self.max_rel_dist) + self.max_rel_dist
        rel_k = self.rel_emb(rel_idx)
        pos_bias = torch.einsum("b h i d, i j d -> b h i j", q, rel_k) * self.scale
        dots = dots + pos_bias

        if valid_mask is not None:
            key_mask = valid_mask.bool().view(bsz, 1, 1, seq_len)
            dots = dots.masked_fill(~key_mask, torch.finfo(dots.dtype).min)

        attn = self.dropout(torch.softmax(dots, dim=-1))
        out = torch.matmul(attn, v).transpose(1, 2).contiguous().view(bsz, seq_len, -1)
        return self.dropout(self.to_out(out))


class ConformerConvModule(nn.Module):
    def __init__(self, dim: int = 192, expansion: int = 2, kernel_size: int = 31, dropout: float = 0.1) -> None:
        super().__init__()
        inner = dim * expansion
        self.norm = nn.LayerNorm(dim)
        self.pw1 = nn.Conv1d(dim, inner * 2, kernel_size=1)
        self.dw = nn.Conv1d(inner, inner, kernel_size=kernel_size, padding=kernel_size // 2, groups=inner)
        self.bn = nn.BatchNorm1d(inner)
        self.pw2 = nn.Conv1d(inner, dim, kernel_size=1)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, valid_mask: torch.Tensor | None = None) -> torch.Tensor:
        h = self.norm(x).transpose(1, 2)
        a, b = self.pw1(h).chunk(2, dim=1)
        h = a * torch.sigmoid(b)
        if valid_mask is not None:
            h = h * valid_mask.unsqueeze(1).to(h.dtype)
        h = self.dw(h)
        h = self.bn(h)
        h = F.silu(h)
        h = self.pw2(h).transpose(1, 2)
        return self.drop(h)


class ConformerBlock(nn.Module):
    def __init__(
        self,
        dim: int = 192,
        heads: int = 4,
        ff_mult: int = 4,
        conv_kernel_size: int = 31,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.norm_ff1 = nn.LayerNorm(dim)
        self.ff1 = nn.Sequential(
            nn.Linear(dim, dim * ff_mult),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(dim * ff_mult, dim),
            nn.Dropout(dropout),
        )
        self.norm_attn = nn.LayerNorm(dim)
        self.attn = RelPosSelfAttention(dim=dim, heads=heads, dropout=dropout)
        self.conv = ConformerConvModule(dim=dim, kernel_size=conv_kernel_size, dropout=dropout)
        self.norm_ff2 = nn.LayerNorm(dim)
        self.ff2 = nn.Sequential(
            nn.Linear(dim, dim * ff_mult),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(dim * ff_mult, dim),
            nn.Dropout(dropout),
        )
        self.post_norm = nn.LayerNorm(dim)

    def forward(self, x: torch.Tensor, valid_mask: torch.Tensor | None = None) -> torch.Tensor:
        x = x + 0.5 * self.ff1(self.norm_ff1(x))
        x = x + self.attn(self.norm_attn(x), valid_mask=valid_mask)
        x = x + self.conv(x, valid_mask=valid_mask)
        x = x + 0.5 * self.ff2(self.norm_ff2(x))
        x = self.post_norm(x)
        if valid_mask is not None:
            x = x * valid_mask.unsqueeze(-1).to(x.dtype)
        return x


class Text2ProsodyM33(nn.Module):
    def __init__(
        self,
        hidden_dim: int = 192,
        num_layers: int = 6,
        num_heads: int = 4,
        conv_kernel_size: int = 7,
        dropout: float = 0.08,
        phon_feat_dim: int = PHON_FEAT_DIM,
    ) -> None:
        super().__init__()
        self.hidden_dim = int(hidden_dim)
        self.num_layers = int(num_layers)
        self.num_heads = int(num_heads)
        self.conv_kernel_size = int(conv_kernel_size)
        self.dropout = float(dropout)
        self.phon_feat_dim = int(phon_feat_dim)

        self.lang_emb = nn.Embedding(NUM_LANGS, 20)
        self.tone_emb = nn.Embedding(NUM_TONE_STRESS, 28)
        self.punct_emb = nn.Embedding(NUM_PUNCTS, 16)
        self.role_emb = nn.Embedding(NUM_ROLES, 8)

        in_dim = self.phon_feat_dim + POS_STRUCT_DIM + 20 + 28 + 16 + 8  # 114
        self.in_proj = nn.Sequential(
            nn.Linear(in_dim, self.hidden_dim),
            nn.LayerNorm(self.hidden_dim),
            nn.GELU(),
        )
        self.blocks = nn.ModuleList([
            ConformerBlock(
                dim=self.hidden_dim,
                heads=self.num_heads,
                ff_mult=4,
                conv_kernel_size=self.conv_kernel_size,
                dropout=self.dropout,
            )
            for _ in range(self.num_layers)
        ])
        for blk in self.blocks:
            blk.conv.bn = nn.GroupNorm(8, blk.conv.dw.in_channels)
        self.gru = nn.GRU(
            input_size=self.hidden_dim,
            hidden_size=self.hidden_dim // 2,
            num_layers=1,
            batch_first=True,
            bidirectional=True,
        )
        self.out_norm = nn.LayerNorm(self.hidden_dim)

        self.dur_head = nn.Sequential(
            nn.Linear(self.hidden_dim, self.hidden_dim // 2),
            nn.GELU(),
            nn.Linear(self.hidden_dim // 2, 1),
        )
        self.pause_head = nn.Sequential(
            nn.Linear(self.hidden_dim + 1, self.hidden_dim // 2),
            nn.GELU(),
            nn.Linear(self.hidden_dim // 2, 2),
        )
        self.f0_head = nn.Sequential(
            nn.Linear(self.hidden_dim + 1, self.hidden_dim),
            nn.GELU(),
            nn.Dropout(self.dropout * 0.5),
            nn.Linear(self.hidden_dim, 4),
        )

    def forward(
        self,
        phon_feat: torch.Tensor,
        pos_struct: torch.Tensor,
        lang_id: torch.Tensor,
        tone_stress_id: torch.Tensor,
        punct_id: torch.Tensor,
        role_id: torch.Tensor,
        valid_mask: torch.Tensor | None = None,
        gt_log_dur: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        x = torch.cat([
            phon_feat.float(),
            pos_struct.float(),
            self.lang_emb(lang_id.long().clamp(0, NUM_LANGS - 1)),
            self.tone_emb(tone_stress_id.long().clamp(0, NUM_TONE_STRESS - 1)),
            self.punct_emb(punct_id.long().clamp(0, NUM_PUNCTS - 1)),
            self.role_emb(role_id.long().clamp(0, NUM_ROLES - 1)),
        ], dim=-1)
        h = self.in_proj(x)
        vm_bool = (valid_mask > 0.5) if valid_mask is not None else None
        for blk in self.blocks:
            h = blk(h, valid_mask=vm_bool)
        if valid_mask is not None:
            lengths = valid_mask.sum(dim=1).long().clamp(min=1).cpu()
            packed = nn.utils.rnn.pack_padded_sequence(h, lengths, batch_first=True, enforce_sorted=False)
            gru_out, _ = self.gru(packed)
            gru_out, _ = nn.utils.rnn.pad_packed_sequence(gru_out, batch_first=True, total_length=h.shape[1])
            h = self.out_norm(h + gru_out) * valid_mask.unsqueeze(-1).to(h.dtype)
        else:
            gru_out, _ = self.gru(h)
            h = self.out_norm(h + gru_out)

        log_dur = self.dur_head(h).squeeze(-1)
        dur_cond = (gt_log_dur if gt_log_dur is not None else log_dur.detach()).unsqueeze(-1)
        p_out = self.pause_head(torch.cat([h, dur_cond], dim=-1))
        f_out = self.f0_head(torch.cat([h, dur_cond], dim=-1))
        return {
            "log_dur": log_dur,
            "f0_st3": f_out[..., :3],
            "voiced_logit": f_out[..., 3],
            "pause_logit": p_out[..., 0],
            "log_pause_dur": p_out[..., 1],
        }


class _ProsodyOnnxWrapper(nn.Module):
    def __init__(self, m: Text2ProsodyM33) -> None:
        super().__init__()
        self.m = m

    def forward(
        self,
        phon_feat: torch.Tensor,
        pos_struct: torch.Tensor,
        lang_id: torch.Tensor,
        tone_stress_id: torch.Tensor,
        punct_id: torch.Tensor,
        role_id: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        o = self.m(phon_feat, pos_struct, lang_id, tone_stress_id, punct_id, role_id, valid_mask=None, gt_log_dur=None)
        return o["log_dur"], o["f0_st3"], o["voiced_logit"], o["pause_logit"], o["log_pause_dur"]


# ---------------------------------------------------------------------------
# Leak-Free Splicing, Collation & Loss
# ---------------------------------------------------------------------------
def _splice_two_v23(a: dict[str, Any], b: dict[str, Any], rng: np.random.Generator) -> dict[str, Any]:
    La, Lb = a["phon_feat"].shape[0], b["phon_feat"].shape[0]
    if La + Lb > 190:
        return a
    phon = np.concatenate([a["phon_feat"], b["phon_feat"]], axis=0)
    pos = np.concatenate([a["pos_struct"].copy(), b["pos_struct"].copy()], axis=0)
    sp_bl_a = a.get("syl_phrase_pos_blind")
    sp_bl_b = b.get("syl_phrase_pos_blind")
    if sp_bl_a is None:
        sp_bl_a = a["pos_struct"][:, 4]
    if sp_bl_b is None:
        sp_bl_b = b["pos_struct"][:, 4]
    sp_bl = np.concatenate([sp_bl_a.copy(), sp_bl_b.copy()], axis=0)

    lang = np.concatenate([a["lang_id"], b["lang_id"]], axis=0)
    tone = np.concatenate([a["tone_stress_id"], b["tone_stress_id"]], axis=0)
    punct = np.concatenate([a["punct_id"].copy(), b["punct_id"].copy()], axis=0)
    role = np.concatenate([a["role_id"], b["role_id"]], axis=0)
    log_dur = np.concatenate([a["log_dur"], b["log_dur"]], axis=0)
    f0_st3 = np.concatenate([a["f0_st3"].copy(), b["f0_st3"].copy()], axis=0)
    voiced = np.concatenate([a["voiced_tgt"], b["voiced_tgt"]], axis=0)
    p_flag = np.concatenate([a["pause_flag"].copy(), b["pause_flag"].copy()], axis=0)
    l_pause = np.concatenate([a["log_pause"].copy(), b["log_pause"].copy()], axis=0)

    tot_syls = int(a["n_syls"]) + int(b["n_syls"])
    pos[:, 6] = float(np.clip(np.log(max(1, tot_syls)) / np.log(32.0), 0.0, 1.0))
    wa = float(a["n_syls"]) / float(max(1, tot_syls))
    wb = float(b["n_syls"]) / float(max(1, tot_syls))
    pos[:La, 5] = pos[:La, 5] * wa
    pos[La:, 5] = wa + pos[La:, 5] * wb

    # Leak-free splice boundary: decouple comma/brk_minor from pause_flag!
    has_p = bool(rng.random() < 0.60)
    show_comma = bool(rng.random() < (0.35 if has_p else 0.25))
    pos[La - 1, 8] = 1.0 if show_comma else 0.0
    pos[La - 1, 9] = 0.0
    punct[La - 1] = PUNCT_COMMA if show_comma else PUNCT_NONE
    if has_p:
        p_flag[La - 1] = 1.0
        l_pause[La - 1] = float(np.log(float(rng.uniform(80.0, 210.0)) / PAUSE_REF_MS))
    else:
        p_flag[La - 1] = 0.0
        l_pause[La - 1] = 0.0

    vm_a = voiced[:La] > 0.5
    vm_b = voiced[La:] > 0.5
    f0_st3[:La][vm_a] = np.clip(f0_st3[:La][vm_a] + 0.28, ST_CLAMP_MIN, ST_CLAMP_MAX)
    f0_st3[La:][vm_b] = np.clip(f0_st3[La:][vm_b] - 0.28, ST_CLAMP_MIN, ST_CLAMP_MAX)
    f0_sup_a = a["f0_sup_mask"] if "f0_sup_mask" in a else np.full(La, float(a.get("f0_sup_weight", 1.0)), dtype=np.float32)
    f0_sup_b = b["f0_sup_mask"] if "f0_sup_mask" in b else np.full(Lb, float(b.get("f0_sup_weight", 1.0)), dtype=np.float32)
    return {
        "n_syls": tot_syls,
        "phon_feat": phon,
        "pos_struct": pos,
        "syl_phrase_pos_blind": sp_bl,
        "has_ko_ap": bool(a.get("has_ko_ap", False) or b.get("has_ko_ap", False)),
        "lang_id": lang,
        "tone_stress_id": tone,
        "punct_id": punct,
        "role_id": role,
        "log_dur": log_dur,
        "f0_st3": f0_st3,
        "voiced_tgt": voiced,
        "pause_flag": p_flag,
        "log_pause": l_pause,
        "f0_sup_mask": np.concatenate([f0_sup_a, f0_sup_b], axis=0),
        "is_spliced": True,
    }


def _recompute_phrase_pos_from_visible_breaks(u_pos: np.ndarray, vis_brk_phone: np.ndarray) -> np.ndarray:
    """Recompute syl_phrase_pos (`pos_struct[:, 4]`) strictly from visible breaks (zero pause leakage)."""
    n = len(u_pos)
    if n <= 1 or not np.any(vis_brk_phone[:-1]):
        return u_pos.copy()
    syl_ids = np.zeros(n, dtype=np.int32)
    cur = 0
    for j in range(1, n):
        if abs(float(u_pos[j]) - float(u_pos[j - 1])) > 1e-4:
            cur += 1
        syl_ids[j] = cur
    n_s = cur + 1
    syl_brk = np.zeros(n_s, dtype=bool)
    for j in range(n - 1):
        if vis_brk_phone[j]:
            syl_brk[int(syl_ids[j])] = True
    syl_val = np.empty(n_s, dtype=np.float32)
    g_start = 0
    for sid in range(n_s):
        if syl_brk[sid] or sid == n_s - 1:
            g_len = sid - g_start + 1
            if g_len == 1:
                syl_val[g_start] = 1.0
            else:
                denom = float(g_len - 1)
                for k in range(g_len):
                    syl_val[g_start + k] = float(k) / denom
            g_start = sid + 1
    return syl_val[syl_ids]


def _collate_t5_v23(
    batch: list[dict[str, Any]],
    device: torch.device,
    *,
    rng: np.random.Generator | None = None,
    ipa_drop_prob: float = 0.20,
    ko_eval_mode: str = "ap",       # "ap" or "blind" when rng is None
    eval_pause_mode: str = "raw",   # "raw", "unpunct" (strip internal brk8/comma), or "punct" (mark pauses with comma)
) -> dict[str, torch.Tensor]:
    B = len(batch)
    L = max(s["phon_feat"].shape[0] for s in batch)
    phon = np.zeros((B, L, PHON_FEAT_DIM), dtype=np.float32)
    pos = np.zeros((B, L, POS_STRUCT_DIM), dtype=np.float32)
    lang = np.zeros((B, L), dtype=np.int64)
    tone = np.zeros((B, L), dtype=np.int64)
    punct = np.zeros((B, L), dtype=np.int64)
    role = np.zeros((B, L), dtype=np.int64)
    vm = np.zeros((B, L), dtype=np.float32)
    f0_sup = np.zeros((B, L), dtype=np.float32)
    log_dur = np.zeros((B, L), dtype=np.float32)
    f0_st3 = np.zeros((B, L, 3), dtype=np.float32)
    voiced = np.zeros((B, L), dtype=np.float32)
    p_flag = np.zeros((B, L), dtype=np.float32)
    l_pause = np.zeros((B, L), dtype=np.float32)

    for i, s in enumerate(batch):
        n = s["phon_feat"].shape[0]
        phon[i, :n] = s["phon_feat"]
        pos_i = s["pos_struct"].copy()
        l_arr = s["lang_id"].copy()
        t_arr = s["tone_stress_id"].copy()
        p_arr = s["punct_id"].copy()
        pf_i = s["pause_flag"]
        sp_blind = s.get("syl_phrase_pos_blind")

        if rng is not None:
            # 1. Korean AP/blind + dual word-position augmentation
            ko_m = l_arr == LANG_KO
            if np.any(ko_m):
                rk = float(rng.random())
                if rk < 0.28:
                    t_arr[ko_m] = TONE_NONE
                    if sp_blind is not None:
                        pos_i[ko_m, 4] = sp_blind[:n][ko_m]
                elif rk < 0.76:
                    pass
                elif rk < 0.90:
                    t_arr[ko_m] = TONE_NONE
                else:
                    if sp_blind is not None:
                        pos_i[ko_m, 4] = sp_blind[:n][ko_m]
                if "sw_pos_word" in s and "log_w_word" in s and float(rng.random()) < 0.55:
                    pos_i[ko_m, 3] = s["sw_pos_word"][:n][ko_m]
                    pos_i[ko_m, 7] = s["log_w_word"][:n][ko_m]

            # 2. Leak-free internal punctuation / brk_minor / syl_phrase_pos decoupling across ALL languages!
            if n > 1 and not s.get("is_spliced", False):
                int_slice = slice(0, n - 1)
                int_p = p_arr[int_slice]
                int_b8 = pos_i[int_slice, 8]
                int_pf = pf_i[int_slice] > 0.5
                has_v4_brk = (int_b8 > 0.5) | (int_p == PUNCT_COMMA)

                if np.any(has_v4_brk):
                    # ZH/EN from v4: keep comma+brk_minor on 35% of breaks, strip 65% to match unpunctuated text!
                    drop_m = has_v4_brk & (rng.random(n - 1) < 0.65)
                    pos_i[int_slice, 8] = np.where(drop_m, 0.0, int_b8)
                    p_arr[int_slice] = np.where(drop_m & (int_p == PUNCT_COMMA), PUNCT_NONE, int_p)
                    pos_i[int_slice, 8] = np.where(p_arr[int_slice] >= PUNCT_COMMA, 1.0, 0.0)
                elif np.any(int_pf):
                    # JA/KO/AR/FA/WORLD clean cache: show comma+brk_minor on 35% of real pauses, keep 65% unpunctuated!
                    show_m = int_pf & (rng.random(n - 1) < 0.35) & (int_p == PUNCT_NONE)
                    pos_i[int_slice, 8] = np.where(show_m, 1.0, 0.0)
                    p_arr[int_slice] = np.where(show_m, PUNCT_COMMA, int_p)

                # CRITICAL: Eliminate hidden `syl_phrase_pos` (pos[:, 4]) pause leakage!
                # On non-KO languages, recompute pos[:, 4] strictly from VISIBLE commas (equals u_pos when unpunctuated).
                if not np.any(ko_m):
                    pos_i[:, 4] = _recompute_phrase_pos_from_visible_breaks(pos_i[:, 5], pos_i[:, 8] > 0.5)
            elif n > 1 and s.get("is_spliced", False) and (not np.any(ko_m)):
                pos_i[:, 4] = _recompute_phrase_pos_from_visible_breaks(pos_i[:, 5], pos_i[:, 8] > 0.5)

            # 3. LANG_IPA dropout
            if float(rng.random()) < ipa_drop_prob:
                l_arr[:] = LANG_IPA
                if float(rng.random()) < 0.50:
                    t_arr[:] = TONE_NONE
            h3 = t_arr == TONE_ZH_HALF3
            if np.any(h3) and float(rng.random()) < 0.30:
                t_arr[h3] = TONE_ZH_3
        else:
            is_ko_seq = bool(np.any(l_arr == LANG_KO))
            if ko_eval_mode == "blind" and is_ko_seq:
                ko_m = l_arr == LANG_KO
                t_arr[ko_m] = TONE_NONE
                if sp_blind is not None:
                    pos_i[ko_m, 4] = sp_blind[:n][ko_m]
            if eval_pause_mode == "unpunct" and n > 1:
                pos_i[: n - 1, 8] = 0.0
                p_arr[: n - 1] = np.where(p_arr[: n - 1] == PUNCT_COMMA, PUNCT_NONE, p_arr[: n - 1])
                if (not is_ko_seq) or (ko_eval_mode == "blind"):
                    pos_i[:, 4] = pos_i[:, 5]
            elif eval_pause_mode == "punct" and n > 1:
                int_pf = pf_i[: n - 1] > 0.5
                pos_i[: n - 1, 8] = np.where(int_pf | (p_arr[: n - 1] >= PUNCT_COMMA), 1.0, 0.0)
                p_arr[: n - 1] = np.where(int_pf & (p_arr[: n - 1] == PUNCT_NONE), PUNCT_COMMA, p_arr[: n - 1])
                if (not is_ko_seq) or (ko_eval_mode == "blind"):
                    pos_i[:, 4] = _recompute_phrase_pos_from_visible_breaks(pos_i[:, 5], pos_i[:, 8] > 0.5)

        pos[i, :n] = pos_i
        lang[i, :n] = l_arr
        tone[i, :n] = t_arr
        punct[i, :n] = p_arr
        role[i, :n] = s["role_id"]
        vm[i, :n] = 1.0
        if "f0_sup_mask" in s:
            f0_sup[i, :n] = s["f0_sup_mask"][:n]
        else:
            f0_sup[i, :n] = float(s.get("f0_sup_weight", 1.0))
        log_dur[i, :n] = s["log_dur"]
        f0_st3[i, :n] = s["f0_st3"]
        voiced[i, :n] = s["voiced_tgt"]
        p_flag[i, :n] = pf_i
        l_pause[i, :n] = s["log_pause"]

    return {
        "phon_feat": torch.from_numpy(phon).to(device, non_blocking=True),
        "pos_struct": torch.from_numpy(pos).to(device, non_blocking=True),
        "lang_id": torch.from_numpy(lang).to(device, non_blocking=True),
        "tone_stress_id": torch.from_numpy(tone).to(device, non_blocking=True),
        "punct_id": torch.from_numpy(punct).to(device, non_blocking=True),
        "role_id": torch.from_numpy(role).to(device, non_blocking=True),
        "valid_mask": torch.from_numpy(vm).to(device, non_blocking=True),
        "f0_sup_mask": torch.from_numpy(f0_sup).to(device, non_blocking=True),
        "log_dur": torch.from_numpy(log_dur).to(device, non_blocking=True),
        "f0_st3": torch.from_numpy(f0_st3).to(device, non_blocking=True),
        "voiced_tgt": torch.from_numpy(voiced).to(device, non_blocking=True),
        "pause_flag": torch.from_numpy(p_flag).to(device, non_blocking=True),
        "log_pause": torch.from_numpy(l_pause).to(device, non_blocking=True),
    }


def _prosody_loss_v23(
    out: dict[str, torch.Tensor],
    b: dict[str, torch.Tensor],
    kd_ref: dict[str, torch.Tensor] | None = None,
) -> tuple[torch.Tensor, dict[str, float]]:
    vm = b["valid_mask"].float()
    denom_v = vm.sum().clamp(min=1.0)
    log_dur_p = out["log_dur"].float()
    pred_st = out["f0_st3"].float()
    tgt_st = b["f0_st3"].float()

    # Upweight `is_long == 1` slightly (1.5x) so JA/AR/FA length contrasts stay crisp
    is_long_m = (b["pos_struct"][..., 0] > 0.5).float()
    dur_w = vm * (1.0 + 0.5 * is_long_m)
    l_dur = (F.smooth_l1_loss(log_dur_p, b["log_dur"].float(), reduction="none", beta=0.15) * dur_w).sum() / dur_w.sum().clamp(min=1.0)

    f0_mask = vm * b["voiced_tgt"].float() * b["f0_sup_mask"].float()
    denom_f0 = f0_mask.sum().clamp(min=1.0)

    # Give `?` and `!` final tokens 2.5x F0 weight so crisp interrogative/exclamative contours aren't drowned out
    pi = b["punct_id"]
    qe_boost = torch.where((pi == PUNCT_QUESTION) | (pi == PUNCT_EXCLAIM), 2.5, 1.0).float()
    f0_w = f0_mask * qe_boost
    denom_f0_w = f0_w.sum().clamp(min=1.0)
    l_f0 = (F.smooth_l1_loss(pred_st, tgt_st, reduction="none", beta=0.5).mean(dim=-1) * f0_w).sum() / denom_f0_w

    pred_d1 = pred_st[..., 2] - pred_st[..., 0]
    tgt_d1 = tgt_st[..., 2] - tgt_st[..., 0]
    pred_curv = pred_st[..., 1] - 0.5 * (pred_st[..., 0] + pred_st[..., 2])
    tgt_curv = tgt_st[..., 1] - 0.5 * (tgt_st[..., 0] + tgt_st[..., 2])
    l_slope = (
        (
            F.smooth_l1_loss(pred_d1, tgt_d1, reduction="none", beta=0.4)
            + 0.7 * F.smooth_l1_loss(pred_curv, tgt_curv, reduction="none", beta=0.4)
        )
        * f0_w
    ).sum() / denom_f0_w

    if pred_st.shape[1] > 1:
        pm = f0_mask[:, :-1] * f0_mask[:, 1:]
        l_trans = (
            F.smooth_l1_loss(
                pred_st[:, 1:, 0] - pred_st[:, :-1, 2],
                tgt_st[:, 1:, 0] - tgt_st[:, :-1, 2],
                reduction="none",
                beta=0.5,
            )
            * pm
        ).sum() / pm.sum().clamp(min=1.0)
    else:
        l_trans = l_f0.new_zeros(())

    # Utterance-level F0 standard deviation preservation (mitigates SmoothL1 mean-shrinkage!)
    utt_cnt = f0_mask.sum(dim=1)  # (B,)
    ok_u = utt_cnt >= 4.0
    if bool(ok_u.any()):
        m_u = f0_mask[ok_u]  # (Bu, L)
        c_u = m_u.sum(dim=1, keepdim=True).clamp(min=1.0)
        p_mid = pred_st[ok_u, :, 1]
        t_mid = tgt_st[ok_u, :, 1]
        p_mu = (p_mid * m_u).sum(dim=1, keepdim=True) / c_u
        t_mu = (t_mid * m_u).sum(dim=1, keepdim=True) / c_u
        p_std = torch.sqrt((((p_mid - p_mu) ** 2) * m_u).sum(dim=1) / c_u.squeeze(1) + 1e-4)
        t_std = torch.sqrt((((t_mid - t_mu) ** 2) * m_u).sum(dim=1) / c_u.squeeze(1) + 1e-4)
        # Gentle symmetric std-preservation loss (lifts expressiveness without inflating F0 MAE on noisy corpora)
        l_f0_std = F.smooth_l1_loss(p_std, t_std, reduction="mean", beta=0.35)
    else:
        l_f0_std = l_f0.new_zeros(())

    l_voi = (F.binary_cross_entropy_with_logits(out["voiced_logit"].float(), b["voiced_tgt"].float(), reduction="none") * vm).sum() / denom_v

    # Compute pause BCE strictly on internal phones (never count final padding/end-of-utt noise)
    if vm.shape[1] > 1:
        # Exclude the last valid token of each sequence from internal pause BCE (runtime never inserts pause after last phone)
        seq_lens = vm.sum(dim=1).long()
        idx_ar = torch.arange(vm.shape[1], device=vm.device).unsqueeze(0)
        int_vm = vm * (idx_ar < (seq_lens - 1).unsqueeze(1)).float()
    else:
        int_vm = vm * 0.0
    pos_w = torch.tensor(4.0, device=vm.device)
    l_pflag = (
        F.binary_cross_entropy_with_logits(out["pause_logit"].float(), b["pause_flag"].float(), pos_weight=pos_w, reduction="none")
        * int_vm
    ).sum() / int_vm.sum().clamp(min=1.0)
    pmask = int_vm * b["pause_flag"].float()
    l_pdur = (
        F.smooth_l1_loss(out["log_pause_dur"].float(), b["log_pause"].float(), reduction="none", beta=0.2) * pmask
    ).sum() / pmask.sum().clamp(min=1.0)

    # Selective KD anchor: ONLY on declarative non-long ZH/JA (never anchors EN Expresso noise, `? / !`, `is_long`, or pauses!)
    l_kd = l_f0.new_zeros(())
    if kd_ref is not None:
        li = b["lang_id"]
        is_decl = (pi == PUNCT_NONE) | (pi == PUNCT_PERIOD)
        anchor_m = vm * ((li == LANG_ZH) | (li == LANG_JA)).float() * (1.0 - is_long_m) * is_decl.float()
        if float(anchor_m.sum()) > 1.0:
            am_v = anchor_m * b["voiced_tgt"].float()
            kd_f0 = (
                F.smooth_l1_loss(pred_st, kd_ref["f0_st3"].float(), reduction="none", beta=0.5).mean(dim=-1) * am_v
            ).sum() / am_v.sum().clamp(min=1.0)
            kd_dur = (
                F.smooth_l1_loss(log_dur_p, kd_ref["log_dur"].float(), reduction="none", beta=0.15) * anchor_m
            ).sum() / anchor_m.sum().clamp(min=1.0)
            l_kd = kd_f0 + kd_dur

    total = (
        2.0 * l_dur
        + 1.0 * l_f0
        + 0.65 * l_slope
        + 0.35 * l_trans
        + 0.06 * l_f0_std
        + 0.25 * l_voi
        + 0.35 * l_pflag
        + 0.30 * l_pdur
        + 0.03 * l_kd
    )
    return total, {
        "loss": float(total.detach()),
        "dur": float(l_dur.detach()),
        "f0": float(l_f0.detach()),
        "f0_std": float(l_f0_std.detach()),
        "pause": float(l_pflag.detach()),
        "kd": float(l_kd.detach()),
    }


def _f1_from_counts(tp: int, fp: int, fn: int) -> tuple[float, float, float]:
    prec = tp / max(1, tp + fp)
    rec = tp / max(1, tp + fn)
    f1 = 2.0 * prec * rec / max(1e-9, prec + rec) if (prec + rec) > 0 else 0.0
    return round(prec, 4), round(rec, 4), round(f1, 4)


@torch.no_grad()
def _evaluate_split_v23(
    model: Text2ProsodyM33,
    samples: list[dict[str, Any]],
    device: torch.device,
    *,
    bsz: int = 64,
    ko_eval_mode: str = "ap",
    eval_pause_mode: str = "unpunct",
) -> dict[str, float]:
    model.eval()
    if not samples:
        return {"dur_ms": 0.0, "f0_st": 0.0, "f0_corr": 0.0, "f0_std_ratio": 0.0, "pause_f1": 0.0, "val_loss": 0.0}
    dur_errs, f0_errs, val_losses = [], [], []
    fp_all, ft_all = [], []
    tp = fp = fn = 0
    for i0 in range(0, len(samples), bsz):
        b = _collate_t5_v23(
            samples[i0 : i0 + bsz],
            device,
            rng=None,
            ipa_drop_prob=0.0,
            ko_eval_mode=ko_eval_mode,
            eval_pause_mode=eval_pause_mode,
        )
        out = model(
            b["phon_feat"], b["pos_struct"], b["lang_id"], b["tone_stress_id"], b["punct_id"], b["role_id"], b["valid_mask"]
        )
        loss_v, _ = _prosody_loss_v23(out, b, kd_ref=None)
        if torch.isfinite(loss_v):
            val_losses.append(float(loss_v.detach()))
        vm = b["valid_mask"].cpu().numpy() > 0.5
        dp = np.clip(DUR_REF_MS * np.exp(out["log_dur"].cpu().numpy()[vm]), 15.0, 900.0)
        dt = np.clip(DUR_REF_MS * np.exp(b["log_dur"].cpu().numpy()[vm]), 15.0, 900.0)
        dur_errs.append(float(np.mean(np.abs(dp - dt))))
        fm = (b["valid_mask"] * b["voiced_tgt"] * b["f0_sup_mask"]).cpu().numpy() > 0.5
        if np.any(fm):
            p3 = out["f0_st3"].cpu().numpy()[fm]
            t3 = b["f0_st3"].cpu().numpy()[fm]
            f0_errs.append(float(np.mean(np.abs(p3 - t3))))
            fp_all.append(p3.reshape(-1))
            ft_all.append(t3.reshape(-1))
        # Leak-free internal pause F1
        p_prob = torch.sigmoid(out["pause_logit"]).cpu().numpy()
        p_tgt = b["pause_flag"].cpu().numpy() > 0.5
        seq_lens = vm.sum(axis=1)
        for bi in range(vm.shape[0]):
            n_bi = int(seq_lens[bi])
            if n_bi <= 1:
                continue
            pr = p_prob[bi, : n_bi - 1] >= 0.5
            gt = p_tgt[bi, : n_bi - 1]
            tp += int(np.sum(pr & gt))
            fp += int(np.sum(pr & (~gt)))
            fn += int(np.sum((~pr) & gt))

    corr = 0.0
    std_ratio = 0.0
    if fp_all:
        a, c = np.concatenate(fp_all), np.concatenate(ft_all)
        sa, sc = float(np.std(a)), float(np.std(c))
        if sa > 1e-5 and sc > 1e-5:
            corr = float(np.corrcoef(a, c)[0, 1])
            std_ratio = sa / sc
    p_prec, p_rec, p_f1 = _f1_from_counts(tp, fp, fn)
    return {
        "dur_ms": round(float(np.mean(dur_errs)), 2) if dur_errs else 0.0,
        "f0_st": round(float(np.mean(f0_errs)), 3) if f0_errs else 0.0,
        "f0_corr": round(corr, 4),
        "f0_std_ratio": round(std_ratio, 4),
        "pause_prec": p_prec,
        "pause_rec": p_rec,
        "pause_f1": p_f1,
        "val_loss": round(float(np.mean(val_losses)), 5) if val_losses else 0.0,
    }


def _export_and_verify_onnx(model: Text2ProsodyM33, out_dir: Path) -> dict[str, Any]:
    onnx_tools = REPO_ROOT / ".cache" / "standard-onnx-pkg"
    if onnx_tools.is_dir() and str(onnx_tools) not in sys.path:
        sys.path.insert(0, str(onnx_tools))
    import onnx
    from onnx import TensorProto, helper, numpy_helper

    m_cpu = copy.deepcopy(model).eval().cpu().float()
    wrap = _ProsodyOnnxWrapper(m_cpu).eval()
    L = 40
    pf = torch.randn(2, L, PHON_FEAT_DIM)
    ps = torch.rand(2, L, POS_STRUCT_DIM)
    li = torch.ones(2, L, dtype=torch.int64)
    ti = torch.zeros(2, L, dtype=torch.int64)
    pi = torch.zeros(2, L, dtype=torch.int64)
    ri = torch.zeros(2, L, dtype=torch.int64)

    fp32_p = out_dir / "text2prosody_m33_fp32.onnx"
    fp16_p = out_dir / "text2prosody_m33_fp16s.onnx"
    fp32_tmp = out_dir / f".{fp32_p.name}.{os.getpid()}.{uuid4().hex[:8]}.tmp"
    fp16_tmp = out_dir / f".{fp16_p.name}.{os.getpid()}.{uuid4().hex[:8]}.tmp"
    try:
        torch.onnx.export(
            wrap,
            (pf, ps, li, ti, pi, ri),
            str(fp32_tmp),
            input_names=["phon_feat", "pos_struct", "lang_id", "tone_stress_id", "punct_id", "role_id"],
            output_names=["log_dur", "f0_st3", "voiced_logit", "pause_logit", "log_pause_dur"],
            dynamic_axes={
                k: {0: "batch", 1: "phones"}
                for k in (
                    "phon_feat", "pos_struct", "lang_id", "tone_stress_id", "punct_id", "role_id",
                    "log_dur", "f0_st3", "voiced_logit", "pause_logit", "log_pause_dur",
                )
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
        for t in (fp32_tmp, fp16_tmp):
            if t.exists():
                try:
                    t.unlink()
                except OSError:
                    pass

    opts = ort.SessionOptions()
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    opts.intra_op_num_threads = 4
    opts.inter_op_num_threads = 1
    sess = ort.InferenceSession(str(fp16_p), sess_options=opts, providers=["CPUExecutionProvider"])

    def _run_parity(bs: int) -> dict[str, float]:
        with torch.no_grad():
            pt_o = [x.numpy() for x in wrap(pf[:bs], ps[:bs], li[:bs], ti[:bs], pi[:bs], ri[:bs])]
        feeds = {
            "phon_feat": pf[:bs].numpy(), "pos_struct": ps[:bs].numpy(),
            "lang_id": li[:bs].numpy(), "tone_stress_id": ti[:bs].numpy(),
            "punct_id": pi[:bs].numpy(), "role_id": ri[:bs].numpy(),
        }
        ort_o = sess.run(None, feeds)
        return {
            k: round(float(np.mean(np.abs(a - b))), 6)
            for k, a, b in zip(("log_dur", "f0_st3", "voiced", "pause", "lpause"), pt_o, ort_o)
        }

    maes_b1 = _run_parity(1)
    maes_b2 = _run_parity(2)
    max_b1 = max(maes_b1.values())
    max_b2 = max(maes_b2.values())
    if not (max_b1 < 5e-3 and max_b2 < 5e-3):
        raise RuntimeError(f"T5_v23 ONNX parity MAE exceeded 5e-3: b1={maes_b1}, b2={maes_b2}")

    # Browser detectLimits check (`src/data/browser-prosody.worker.ts:25-58`)
    pf_d = np.tile(build_vocab_feat32_matrix()[10][None, None, :], (1, 2, 1)).astype(np.float32)
    ps_d = np.array(
        [[[0.0, 1.0, 0.5, 0.0, 0.0, 0.0, 0.3, 0.2, 0.0, 0.0], [0.0, 1.0, 0.5, 1.0, 1.0, 1.0, 0.3, 0.2, 1.0, 1.0]]],
        dtype=np.float32,
    )
    f_ja_a = {
        "phon_feat": pf_d, "pos_struct": ps_d,
        "lang_id": np.array([[LANG_JA, LANG_JA]], np.int64),
        "tone_stress_id": np.array([[TONE_JA_FALL, TONE_JA_L]], np.int64),
        "punct_id": np.array([[PUNCT_NONE, PUNCT_PERIOD]], np.int64),
        "role_id": np.array([[0, 0]], np.int64),
    }
    f_ja_b = {**f_ja_a, "tone_stress_id": np.array([[TONE_JA_L, TONE_JA_H]], np.int64)}
    detect_limits_diff = round(
        float(np.max(np.abs(sess.run(["f0_st3"], f_ja_a)[0] - sess.run(["f0_st3"], f_ja_b)[0]))), 4
    )
    if not (detect_limits_diff > 0.05):
        raise RuntimeError(f"Browser detectLimits check failed: maxDiff={detect_limits_diff} <= 0.05")

    f_ko_h = {**f_ja_a, "lang_id": np.array([[LANG_KO, LANG_KO]], np.int64), "tone_stress_id": np.array([[TONE_UNIV_H, TONE_UNIV_L]], np.int64)}
    f_ko_l = {**f_ja_a, "lang_id": np.array([[LANG_KO, LANG_KO]], np.int64), "tone_stress_id": np.array([[TONE_UNIV_L, TONE_UNIV_H]], np.int64)}
    ko_ap_tone_diff = round(
        float(np.max(np.abs(sess.run(["f0_st3"], f_ko_h)[0] - sess.run(["f0_st3"], f_ko_l)[0]))), 4
    )

    feeds1 = {
        "phon_feat": pf[:1].numpy(), "pos_struct": ps[:1].numpy(),
        "lang_id": li[:1].numpy(), "tone_stress_id": ti[:1].numpy(),
        "punct_id": pi[:1].numpy(), "role_id": ri[:1].numpy(),
    }
    t0 = time.perf_counter()
    for _ in range(30):
        sess.run(None, feeds1)
    cpu_ms = (time.perf_counter() - t0) * 1000.0 / 30.0
    return {
        "fp32_path": str(fp32_p),
        "fp16s_path": str(fp16_p),
        "fp16s_sha256": _sha256_file(fp16_p),
        "fp32_mb": round(fp32_p.stat().st_size / 1024**2, 2),
        "fp16s_mb": round(fp16_p.stat().st_size / 1024**2, 2),
        "all_maes_b1": maes_b1,
        "all_maes_b2": maes_b2,
        "ort_mae_b1_max": round(max_b1, 6),
        "ort_mae_b2_max": round(max_b2, 6),
        "detect_limits_diff": detect_limits_diff,
        "ko_ap_tone_diff": ko_ap_tone_diff,
        "cpu_40ph_ms": round(cpu_ms, 2),
    }


# ---------------------------------------------------------------------------
# Comprehensive Core 2.2 vs Core 2.3 ONNX A/B Benchmark Suite
# ---------------------------------------------------------------------------
def _eval_onnx_on_samples(
    sess: ort.InferenceSession,
    samples: list[dict[str, Any]],
    *,
    ko_eval_mode: str = "ap",
    eval_pause_mode: str = "unpunct",
) -> dict[str, float]:
    if not samples:
        return {}
    dur_errs, f0_errs, fp_all, ft_all = [], [], [], []
    tp50 = fp50 = fn50 = 0
    tp88 = fp88 = fn88 = 0
    for s in samples:
        n = s["phon_feat"].shape[0]
        pos_i = s["pos_struct"].copy()
        t_arr = s["tone_stress_id"].copy()
        p_arr = s["punct_id"].copy()
        l_arr = s["lang_id"].copy()
        pf_i = s["pause_flag"]
        sp_blind = s.get("syl_phrase_pos_blind")

        is_ko_seq = bool(np.any(l_arr == LANG_KO))
        if ko_eval_mode == "blind" and is_ko_seq:
            ko_m = l_arr == LANG_KO
            t_arr[ko_m] = TONE_NONE
            if sp_blind is not None:
                pos_i[ko_m, 4] = sp_blind[:n][ko_m]
        if eval_pause_mode == "unpunct" and n > 1:
            pos_i[: n - 1, 8] = 0.0
            p_arr[: n - 1] = np.where(p_arr[: n - 1] == PUNCT_COMMA, PUNCT_NONE, p_arr[: n - 1])
            if (not is_ko_seq) or (ko_eval_mode == "blind"):
                pos_i[:, 4] = pos_i[:, 5]
        elif eval_pause_mode == "punct" and n > 1:
            int_pf = pf_i[: n - 1] > 0.5
            pos_i[: n - 1, 8] = np.where(int_pf | (p_arr[: n - 1] >= PUNCT_COMMA), 1.0, 0.0)
            p_arr[: n - 1] = np.where(int_pf & (p_arr[: n - 1] == PUNCT_NONE), PUNCT_COMMA, p_arr[: n - 1])
            if (not is_ko_seq) or (ko_eval_mode == "blind"):
                pos_i[:, 4] = _recompute_phrase_pos_from_visible_breaks(pos_i[:, 5], pos_i[:, 8] > 0.5)

        feeds = {
            "phon_feat": s["phon_feat"][None, :, :].astype(np.float32),
            "pos_struct": pos_i[None, :, :].astype(np.float32),
            "lang_id": l_arr[None, :].astype(np.int64),
            "tone_stress_id": t_arr[None, :].astype(np.int64),
            "punct_id": p_arr[None, :].astype(np.int64),
            "role_id": s["role_id"][None, :].astype(np.int64),
        }
        ld, f0p, _vl, plgt, _lpd = sess.run(None, feeds)
        dp = np.clip(DUR_REF_MS * np.exp(ld[0]), 15.0, 900.0)
        dt = np.clip(DUR_REF_MS * np.exp(s["log_dur"]), 15.0, 900.0)
        dur_errs.append(float(np.mean(np.abs(dp - dt))))

        f0_sup = s["f0_sup_mask"] if "f0_sup_mask" in s else np.full(n, float(s.get("f0_sup_weight", 1.0)), dtype=np.float32)
        fm = (s["voiced_tgt"] > 0.5) & (f0_sup > 0.5)
        if np.any(fm):
            p3 = f0p[0][fm]
            t3 = s["f0_st3"][fm]
            f0_errs.append(float(np.mean(np.abs(p3 - t3))))
            fp_all.append(p3.reshape(-1))
            ft_all.append(t3.reshape(-1))

        if n > 1:
            pr_p = 1.0 / (1.0 + np.exp(-np.clip(plgt[0, : n - 1].astype(np.float64), -60.0, 60.0)))
            gt = pf_i[: n - 1] > 0.5
            pr50 = pr_p >= 0.5
            pr88 = pr_p >= 0.88
            tp50 += int(np.sum(pr50 & gt))
            fp50 += int(np.sum(pr50 & (~gt)))
            fn50 += int(np.sum((~pr50) & gt))
            tp88 += int(np.sum(pr88 & gt))
            fp88 += int(np.sum(pr88 & (~gt)))
            fn88 += int(np.sum((~pr88) & gt))

    corr = std_ratio = 0.0
    if fp_all:
        a, c = np.concatenate(fp_all), np.concatenate(ft_all)
        sa, sc = float(np.std(a)), float(np.std(c))
        if sa > 1e-5 and sc > 1e-5:
            corr = float(np.corrcoef(a, c)[0, 1])
            std_ratio = sa / sc
    p50, r50, f1_50 = _f1_from_counts(tp50, fp50, fn50)
    p88, r88, f1_88 = _f1_from_counts(tp88, fp88, fn88)
    return {
        "n": len(samples),
        "dur_ms": round(float(np.mean(dur_errs)), 2) if dur_errs else 0.0,
        "f0_st": round(float(np.mean(f0_errs)), 3) if f0_errs else 0.0,
        "f0_corr": round(corr, 4),
        "f0_std_ratio": round(std_ratio, 4),
        "pause_p50": p50,
        "pause_r50": r50,
        "pause_f1_50": f1_50,
        "pause_r88": r88,
        "pause_f1_88": f1_88,
    }


def _probe_onnx_behaviors(sess: ort.InferenceSession) -> dict[str, Any]:
    """Probe `? / !` end-F0 lift and `is_long` duration ratio across languages on clean CV utterances."""
    f32 = build_vocab_feat32_matrix()
    # Simple 4-syllable CV sequence: [t, a, k, a, s, a, m, a] (8 phones, 4 syls)
    from vox2align_m33_vocab import ALIGN_M33_VOCAB
    s2i = {sym: idx for idx, sym in enumerate(ALIGN_M33_VOCAB)}
    c_ids = [s2i.get(ch, 10) for ch in ("t", "k", "s", "m")]
    v_id = s2i.get("a", s2i.get("ä", 145))
    pids = [c_ids[0], v_id, c_ids[1], v_id, c_ids[2], v_id, c_ids[3], v_id]
    L = len(pids)
    pf = np.stack([f32[p] for p in pids], axis=0)[None, :, :].astype(np.float32)

    def _make_pos(long_idx: int | None = None) -> np.ndarray:
        ps = np.zeros((1, L, POS_STRUCT_DIM), dtype=np.float32)
        for i in range(L):
            si = i // 2
            is_v = (i % 2) == 1
            ps[0, i] = [
                1.0 if (long_idx is not None and i == long_idx) else 0.0,
                1.0 if is_v else 0.0,
                1.0 if is_v else 0.0,
                float(si % 2),
                float(si) / 3.0,
                float(si) / 3.0,
                float(np.log(4.0) / np.log(32.0)),
                float(np.log(2.0) / np.log(8.0)),
                1.0 if i == L - 1 else 0.0,
                1.0 if i == L - 1 else 0.0,
            ]
        return ps

    def _make_punct(utt_p: int) -> np.ndarray:
        arr = np.zeros((1, L), dtype=np.int64)
        if utt_p in (PUNCT_QUESTION, PUNCT_EXCLAIM):
            arr[0, L - 4 :] = utt_p  # last 2 syllables, matching prosody_timeline.py
        else:
            arr[0, L - 1] = utt_p
        return arr

    lang_cfgs = [
        ("zh", LANG_ZH, [TONE_ZH_1, TONE_ZH_1, TONE_ZH_3, TONE_ZH_3, TONE_ZH_1, TONE_ZH_1, 5, 5]),  # ends in neutral tone 5 (吗)
        ("zh_t1", LANG_ZH, [TONE_ZH_1] * L),
        ("en", LANG_EN, [7, 7, 9, 9, 7, 7, 9, 9]),
        ("ja", LANG_JA, [TONE_JA_L, TONE_JA_L, TONE_JA_H, TONE_JA_H, TONE_JA_H, TONE_JA_H, TONE_JA_H, TONE_JA_H]),
        ("ko", LANG_KO, [TONE_UNIV_L, TONE_UNIV_L, TONE_UNIV_H, TONE_UNIV_H, TONE_UNIV_L, TONE_UNIV_L, TONE_UNIV_H, TONE_UNIV_H]),
        ("ar", LANG_AR, [TONE_NONE] * L),
        ("fa", LANG_FA, [TONE_NONE] * L),
        ("ipa", LANG_IPA, [TONE_NONE] * L),
    ]
    punct_probe: dict[str, Any] = {}
    is_long_probe: dict[str, float] = {}
    role0 = np.zeros((1, L), dtype=np.int64)
    ps_short = _make_pos(None)
    ps_long = _make_pos(3)  # second syllable vowel

    for lname, lid, tseq in lang_cfgs:
        li = np.full((1, L), lid, dtype=np.int64)
        ti = np.array([tseq], dtype=np.int64)
        base_f = {"phon_feat": pf, "pos_struct": ps_short, "lang_id": li, "tone_stress_id": ti, "role_id": role0}
        ld_p, f0_p, *_ = sess.run(None, {**base_f, "punct_id": _make_punct(PUNCT_PERIOD)})
        _, f0_q, *_ = sess.run(None, {**base_f, "punct_id": _make_punct(PUNCT_QUESTION)})
        _, f0_e, *_ = sess.run(None, {**base_f, "punct_id": _make_punct(PUNCT_EXCLAIM)})
        punct_probe[lname] = {
            "q_end_lift_st": round(float(f0_q[0, -1, 2] - f0_p[0, -1, 2]), 2),
            "ex_end_lift_st": round(float(f0_e[0, -1, 2] - f0_p[0, -1, 2]), 2),
            "ex_peak_lift_st": round(float(np.max(f0_e[0, -4:, :]) - np.max(f0_p[0, -4:, :])), 2),
        }
        ld_l, *_ = sess.run(None, {**base_f, "pos_struct": ps_long, "punct_id": _make_punct(PUNCT_PERIOD)})
        ratio = float(np.exp(ld_l[0, 3] - ld_p[0, 3]))
        is_long_probe[lname] = round(ratio, 3)

    # Korean AP H-onset vs L-onset first-syllable F0 difference
    li_ko = np.full((1, L), LANG_KO, dtype=np.int64)
    t_ko_l = np.array([[TONE_UNIV_L, TONE_UNIV_L, TONE_UNIV_H, TONE_UNIV_H, TONE_UNIV_L, TONE_UNIV_L, TONE_UNIV_H, TONE_UNIV_H]], np.int64)
    t_ko_h = np.array([[TONE_UNIV_H, TONE_UNIV_H, TONE_UNIV_H, TONE_UNIV_H, TONE_UNIV_L, TONE_UNIV_L, TONE_UNIV_H, TONE_UNIV_H]], np.int64)
    _, f0_kl, *_ = sess.run(None, {"phon_feat": pf, "pos_struct": ps_short, "lang_id": li_ko, "tone_stress_id": t_ko_l, "punct_id": _make_punct(PUNCT_PERIOD), "role_id": role0})
    _, f0_kh, *_ = sess.run(None, {"phon_feat": pf, "pos_struct": ps_short, "lang_id": li_ko, "tone_stress_id": t_ko_h, "punct_id": _make_punct(PUNCT_PERIOD), "role_id": role0})
    ko_h_vs_l_st = round(float(f0_kh[0, 1, 1] - f0_kl[0, 1, 1]), 2)

    return {
        "punct_end_f0": punct_probe,
        "is_long_dur_ratio": is_long_probe,
        "ko_ap_first_syl_h_minus_l_st": ko_h_vs_l_st,
    }


def run_ab_gate_benchmark(
    core22_onnx: Path,
    core23_onnx: Path,
    va_buckets: dict[str, list[dict[str, Any]]],
    onnx_info: dict[str, Any],
    audit: dict[str, Any],
    *,
    max_per_split: int = 400,
    gate_report_path: Path = DEFAULT_GATE_REPORT,
) -> dict[str, Any]:
    opts = ort.SessionOptions()
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    opts.intra_op_num_threads = 4
    opts.inter_op_num_threads = 1
    sess_22 = ort.InferenceSession(str(core22_onnx), sess_options=opts, providers=["CPUExecutionProvider"]) if core22_onnx.is_file() else None
    sess_23 = ort.InferenceSession(str(core23_onnx), sess_options=opts, providers=["CPUExecutionProvider"])

    ev_rng = np.random.default_rng(20261225)
    eval_splits: dict[str, tuple[list[dict[str, Any]], str, str]] = {}

    def _cap(lst: list[dict[str, Any]]) -> list[dict[str, Any]]:
        if len(lst) <= max_per_split:
            return lst
        idx = ev_rng.choice(len(lst), size=max_per_split, replace=False)
        return [lst[int(ii)] for ii in sorted(idx.tolist())]

    if va_buckets.get("zh"):
        eval_splits["zh"] = (_cap(va_buckets["zh"]), "ap", "unpunct")
    if va_buckets.get("en_clean"):
        eval_splits["en_clean"] = (_cap(va_buckets["en_clean"]), "ap", "unpunct")
        timit_l = [x for x in va_buckets["en_clean"] if x.get("source") == "timit"]
        libri_l = [x for x in va_buckets["en_clean"] if x.get("source") == "librispeech_gpu"]
        if timit_l:
            eval_splits["en_timit"] = (_cap(timit_l), "ap", "unpunct")
        if libri_l:
            eval_splits["en_librispeech"] = (_cap(libri_l), "ap", "unpunct")
    if va_buckets.get("en"):
        eval_splits["en_all"] = (_cap(va_buckets["en"]), "ap", "unpunct")
    if va_buckets.get("ja"):
        eval_splits["ja"] = (_cap(va_buckets["ja"]), "ap", "unpunct")
    if va_buckets.get("ko"):
        ko_sub = _cap(va_buckets["ko"])
        eval_splits["ko_ap"] = (ko_sub, "ap", "unpunct")
        eval_splits["ko_blind"] = (ko_sub, "blind", "unpunct")
    if va_buckets.get("ko_spliced"):
        ko_sp = _cap(va_buckets["ko_spliced"])
        eval_splits["ko_spliced_unpunct"] = (ko_sp, "ap", "unpunct")
        eval_splits["ko_spliced_punct"] = (ko_sp, "ap", "punct")
    for k in ("ar", "fa", "world"):
        if va_buckets.get(k):
            eval_splits[k] = (_cap(va_buckets[k]), "ap", "unpunct")

    # Also test comma-punctuated pause recall on zh / en_clean / ja
    if va_buckets.get("zh"):
        eval_splits["zh_punct"] = (eval_splits["zh"][0], "ap", "punct")
    if va_buckets.get("en_clean"):
        eval_splits["en_clean_punct"] = (eval_splits["en_clean"][0], "ap", "punct")
    if va_buckets.get("ja"):
        eval_splits["ja_punct"] = (eval_splits["ja"][0], "ap", "punct")

    res_22: dict[str, Any] = {}
    res_23: dict[str, Any] = {}
    for sname, (slist, ko_m, p_m) in eval_splits.items():
        if sess_22 is not None:
            res_22[sname] = _eval_onnx_on_samples(sess_22, slist, ko_eval_mode=ko_m, eval_pause_mode=p_m)
        res_23[sname] = _eval_onnx_on_samples(sess_23, slist, ko_eval_mode=ko_m, eval_pause_mode=p_m)

    beh_22 = _probe_onnx_behaviors(sess_22) if sess_22 is not None else {}
    beh_23 = _probe_onnx_behaviors(sess_23)

    # Real held-out val["ja"] short vs long vowel duration accuracy (far more rigorous than a single synthetic CV!)
    ja_long_eval: dict[str, Any] = {}
    ja_all = va_buckets.get("ja", [])
    if ja_all:
        gt_s, gt_l, p22_s, p22_l, p23_s, p23_l = [], [], [], [], [], []
        for s in ja_all:
            pos = s["pos_struct"].copy()
            is_v = pos[:, 1] > 0.5
            is_l = pos[:, 0] > 0.5
            gt_ms = np.clip(DUR_REF_MS * np.exp(s["log_dur"]), 15.0, 900.0)
            gt_s.extend(gt_ms[is_v & (~is_l)].tolist())
            gt_l.extend(gt_ms[is_v & is_l].tolist())
            feeds = {
                "phon_feat": s["phon_feat"][None, :, :].astype(np.float32),
                "pos_struct": pos[None, :, :].astype(np.float32),
                "lang_id": s["lang_id"][None, :].astype(np.int64),
                "tone_stress_id": s["tone_stress_id"][None, :].astype(np.int64),
                "punct_id": s["punct_id"][None, :].astype(np.int64),
                "role_id": s["role_id"][None, :].astype(np.int64),
            }
            if sess_22 is not None:
                d22 = np.clip(DUR_REF_MS * np.exp(sess_22.run(["log_dur"], feeds)[0][0]), 15.0, 900.0)
                p22_s.extend(d22[is_v & (~is_l)].tolist())
                p22_l.extend(d22[is_v & is_l].tolist())
            d23 = np.clip(DUR_REF_MS * np.exp(sess_23.run(["log_dur"], feeds)[0][0]), 15.0, 900.0)
            p23_s.extend(d23[is_v & (~is_l)].tolist())
            p23_l.extend(d23[is_v & is_l].tolist())
        if gt_s and gt_l:
            gt_s_a, gt_l_a = np.asarray(gt_s), np.asarray(gt_l)
            p23_s_a, p23_l_a = np.asarray(p23_s), np.asarray(p23_l)
            ja_long_eval = {
                "n_utts": len(ja_all),
                "n_short_vowels": len(gt_s),
                "n_long_vowels": len(gt_l),
                "gt_short_ms": round(float(np.mean(gt_s_a)), 2),
                "gt_long_ms": round(float(np.mean(gt_l_a)), 2),
                "gt_ratio": round(float(np.mean(gt_l_a) / np.mean(gt_s_a)), 4),
                "core23_short_ms": round(float(np.mean(p23_s_a)), 2),
                "core23_long_ms": round(float(np.mean(p23_l_a)), 2),
                "core23_ratio": round(float(np.mean(p23_l_a) / np.mean(p23_s_a)), 4),
                "core23_long_mae_ms": round(float(np.mean(np.abs(p23_l_a - gt_l_a))), 2),
            }
            if p22_s and p22_l:
                p22_s_a, p22_l_a = np.asarray(p22_s), np.asarray(p22_l)
                ja_long_eval["core22_short_ms"] = round(float(np.mean(p22_s_a)), 2)
                ja_long_eval["core22_long_ms"] = round(float(np.mean(p22_l_a)), 2)
                ja_long_eval["core22_ratio"] = round(float(np.mean(p22_l_a) / np.mean(p22_s_a)), 4)
                ja_long_eval["core22_long_mae_ms"] = round(float(np.mean(np.abs(p22_l_a - gt_l_a))), 2)

    # Hard gates for Core 2.3 Phase 1A promotion to staging_core23
    real_ja_long_ok = (
        1.65 <= ja_long_eval.get("core23_ratio", 0.0) <= 2.35
        and ja_long_eval.get("core23_long_mae_ms", 99.0) <= ja_long_eval.get("core22_long_mae_ms", 99.0)
    ) if ja_long_eval else (1.30 <= beh_23["is_long_dur_ratio"].get("ja", 0.0) <= 2.60)
    checks = {
        "zero_fortis": int(audit.get("fortis_remaining", 99)) == 0,
        "zero_ja_prompt_overlap": int(audit.get("ja_prompt_overlap", 99)) == 0,
        "zero_en_emo_expresso_train": int(audit.get("en_train_emotional_expresso", 99)) == 0,
        "ort_parity_b1_b2_lt_5e3": onnx_info["ort_mae_b1_max"] < 5e-3 and onnx_info["ort_mae_b2_max"] < 5e-3,
        "detect_limits_gt_0_05": onnx_info["detect_limits_diff"] > 0.05,
        "zh_f0_non_regression": res_23.get("zh", {}).get("f0_st", 9.9) <= (res_22.get("zh", {}).get("f0_st", 1.25) + 0.06),
        "en_clean_f0_improved_or_held": res_23.get("en_clean", {}).get("f0_st", 9.9) <= (res_22.get("en_clean", {}).get("f0_st", 1.85) + 0.03),
        "ja_f0_non_regression": res_23.get("ja", {}).get("f0_st", 9.9) <= (res_22.get("ja", {}).get("f0_st", 1.65) + 0.06),
        "ja_dur_non_regression": res_23.get("ja", {}).get("dur_ms", 99.0) <= (res_22.get("ja", {}).get("dur_ms", 20.0) + 1.0),
        "ko_ap_f0_non_regression": res_23.get("ko_ap", {}).get("f0_st", 9.9) <= (res_22.get("ko_ap", {}).get("f0_st", 2.05) + 0.06),
        "ja_is_long_realistic": bool(real_ja_long_ok),
        "ja_question_lifts_f0": beh_23["punct_end_f0"].get("ja", {}).get("q_end_lift_st", 0.0) >= 1.5,
        "zh_question_lifts_f0": beh_23["punct_end_f0"].get("zh", {}).get("q_end_lift_st", 0.0) >= 0.8,
        "en_question_lifts_f0": beh_23["punct_end_f0"].get("en", {}).get("q_end_lift_st", 0.0) >= 2.0,
        "ja_unpunct_pause_f1_beats_c22": res_23.get("ja", {}).get("pause_f1_50", 0.0) >= res_22.get("ja", {}).get("pause_f1_50", 0.0),
        "ko_spliced_pause_detected": (res_23.get("ko_spliced_punct", {}).get("pause_r50", 0.0) >= 0.70) if "ko_spliced_punct" in res_23 else True,
    }
    all_pass = all(checks.values())

    report = {
        "stage": "P1A_text2prosody",
        "version": "text2prosody_m33_v23_p5",
        "generated_at": round(time.time(), 3),
        "core22_onnx": str(core22_onnx),
        "core23_onnx": str(core23_onnx),
        "onnx": onnx_info,
        "core22_splits": res_22,
        "core23_splits": res_23,
        "ja_long_vowel_eval": ja_long_eval,
        "core22_behaviors": beh_22,
        "core23_behaviors": beh_23,
        "gate_checks": checks,
        "gate_pass": bool(all_pass),
        "cache_audit": audit,
    }
    _atomic_write_json(gate_report_path, report)
    return report


def main() -> None:
    assert_clean_isolation()
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--steps", type=int, default=12000)
    ap.add_argument("--batch-size", type=int, default=96)
    ap.add_argument("--lr", type=float, default=6.0e-5)
    ap.add_argument("--eval-every", type=int, default=1000)
    ap.add_argument("--rebuild-cache", action="store_true")
    ap.add_argument("--warmstart", type=Path, default=DEFAULT_WARMSTART)
    ap.add_argument("--core22-onnx", type=Path, default=DEFAULT_CORE22_ONNX)
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    ap.add_argument("--cache-path", type=Path, default=DEFAULT_CACHE_PATH)
    ap.add_argument("--metrics-path", type=Path, default=DEFAULT_METRICS_PATH)
    ap.add_argument("--gate-report", type=Path, default=DEFAULT_GATE_REPORT)
    ap.add_argument("--staging-onnx", type=Path, default=DEFAULT_STAGING_ONNX)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--eval-only", action="store_true")
    ap.add_argument("--seed", type=int, default=20261225)
    args = ap.parse_args()

    out_dir = (OUTPUTS_DIR / "smoke_core23_t5") if (args.smoke and Path(args.out_dir) == DEFAULT_OUT_DIR) else Path(args.out_dir)
    cache_path = (OUTPUTS_DIR / "smoke_core23_t5" / "smoke_p5_cache.pt") if (args.smoke and Path(args.cache_path) == DEFAULT_CACHE_PATH) else Path(args.cache_path)
    metrics_path = (OUTPUTS_DIR / "smoke_core23_t5" / "metrics.jsonl") if (args.smoke and Path(args.metrics_path) == DEFAULT_METRICS_PATH) else Path(args.metrics_path)
    gate_report_path = (OUTPUTS_DIR / "smoke_core23_t5" / "gate_report.json") if (args.smoke and Path(args.gate_report) == DEFAULT_GATE_REPORT) else Path(args.gate_report)

    out_dir.mkdir(parents=True, exist_ok=True)
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    if (not args.eval_only) and metrics_path.is_file():
        metrics_path.unlink()

    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    cache_doc = load_or_build_core23_prosody_cache(
        rebuild=(args.rebuild_cache or args.smoke),
        smoke=args.smoke,
        cache_path=cache_path,
    )
    tr_buckets: dict[str, list[dict[str, Any]]] = cache_doc["train"]
    va_buckets: dict[str, list[dict[str, Any]]] = cache_doc["val"]
    audit: dict[str, Any] = cache_doc["audit"]

    if args.eval_only:
        fp16_p = out_dir / "text2prosody_m33_fp16s.onnx"
        ck_b = torch.load(out_dir / "best.pt", map_location="cpu", weights_only=False)
        model = Text2ProsodyM33(hidden_dim=192, num_layers=6, num_heads=4, conv_kernel_size=7, dropout=0.12)
        model.load_state_dict(ck_b["model"], strict=True)
        onnx_info = _export_and_verify_onnx(model, out_dir)
        report = run_ab_gate_benchmark(
            args.core22_onnx, fp16_p, va_buckets, onnx_info, audit,
            max_per_split=(80 if args.smoke else 500),
            gate_report_path=gate_report_path,
        )
        staged_path = ""
        staged_sha = ""
        if report["gate_pass"] and args.staging_onnx and (not args.smoke):
            args.staging_onnx.parent.mkdir(parents=True, exist_ok=True)
            tmp_st = args.staging_onnx.parent / f".{args.staging_onnx.name}.{os.getpid()}.tmp"
            shutil.copy2(onnx_info["fp16s_path"], tmp_st)
            os.replace(tmp_st, args.staging_onnx)
            staged_path = str(args.staging_onnx)
            staged_sha = _sha256_file(args.staging_onnx)
        sum_p = out_dir / "summary.json"
        if sum_p.is_file():
            sdoc = json.loads(sum_p.read_text(encoding="utf-8"))
            sdoc["gate_pass"] = bool(report["gate_pass"])
            sdoc["gate_checks"] = report["gate_checks"]
            sdoc["ja_long_vowel_eval"] = report.get("ja_long_vowel_eval", {})
            sdoc["onnx"] = onnx_info
            sdoc["staged_onnx"] = staged_path
            sdoc["staged_sha256"] = staged_sha
            _atomic_write_json(sum_p, sdoc)
        print(json.dumps({"gate_pass": report["gate_pass"], "gate_checks": report["gate_checks"], "ja_long_vowel_eval": report.get("ja_long_vowel_eval"), "staged_onnx": staged_path, "staged_sha256": staged_sha, "onnx": onnx_info}, ensure_ascii=False, indent=2, allow_nan=False), flush=True)
        return

    weights_spec = {
        "zh": 0.24, "zh_m33_dur": 0.03, "zh_iso": 0.02,
        "en": 0.22, "en_m33_dur": 0.04,
        "ja": 0.22, "ko": 0.15, "ar": 0.03, "fa": 0.02, "world": 0.03,
    }
    avail = [k for k in weights_spec if tr_buckets.get(k)]
    probs = np.array([weights_spec[k] for k in avail], dtype=np.float64)
    probs /= probs.sum()
    tot_tr = sum(len(tr_buckets[k]) for k in avail)
    tot_va = sum(len(v) for k, v in va_buckets.items() if k != "en_clean")

    # Pre-index question subsets for gentle 6% question oversampling in ZH & JA
    q_indices: dict[str, np.ndarray] = {}
    for qbk in ("zh", "ja"):
        idxs = [ii for ii, r in enumerate(tr_buckets.get(qbk, [])) if np.any(r["punct_id"] == PUNCT_QUESTION)]
        if idxs:
            q_indices[qbk] = np.asarray(idxs, dtype=np.int32)
    print(f"[T5_v23] Question oversample pools: { {k: len(v) for k, v in q_indices.items()} }", flush=True)

    model = Text2ProsodyM33(hidden_dim=192, num_layers=6, num_heads=4, conv_kernel_size=7, dropout=0.12).to(device)
    if not Path(args.warmstart).is_file():
        raise FileNotFoundError(f"Missing warm-start checkpoint: {args.warmstart}")
    ck_w = torch.load(str(args.warmstart), map_location="cpu", weights_only=False)
    w_state = ck_w["model"] if isinstance(ck_w, dict) and "model" in ck_w else ck_w
    model.load_state_dict(w_state, strict=True)

    kd_model = Text2ProsodyM33(hidden_dim=192, num_layers=6, num_heads=4, conv_kernel_size=7, dropout=0.12).to(device).eval()
    kd_model.load_state_dict(w_state, strict=True)
    kd_model.requires_grad_(False)
    del ck_w, w_state
    print(f"[T5_v23] Warm-started strict=True from {args.warmstart} | train={tot_tr} val={tot_va}", flush=True)

    run_steps = 30 if args.smoke else int(args.steps)
    bs_eff = 32 if args.smoke else int(args.batch_size)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=3e-4, fused=(device.type == "cuda"))
    rng = np.random.default_rng(args.seed)
    splice_keys = [k for k in ("zh", "en", "ja", "ko") if tr_buckets.get(k)]

    best_score = 1e9
    best_name = ""
    best_ev: dict[str, Any] = {}
    last_ev: dict[str, Any] = {}
    row: dict[str, Any] = {}
    t_start = time.perf_counter()
    win_l, win_d, win_f, win_s, win_p, win_k = [], [], [], [], [], []
    log_every = 10 if args.smoke else 100

    # Pre-sample fixed validation subsets for fast, deterministic in-loop evaluation
    ev_rng = np.random.default_rng(12345)
    sub_va: dict[str, list[dict[str, Any]]] = {}
    for vk in ("zh", "en_clean", "en", "ja", "ko", "ko_spliced", "ar", "fa", "world"):
        vl = va_buckets.get(vk, [])
        if not vl:
            continue
        cap_v = 120 if args.smoke else 600
        if len(vl) > cap_v:
            idx = ev_rng.choice(len(vl), size=cap_v, replace=False)
            vl = [vl[int(ii)] for ii in sorted(idx.tolist())]
        sub_va[vk] = vl

    def _run_full_val() -> dict[str, Any]:
        ev_all: dict[str, Any] = {}
        key_vlosses: list[float] = []
        for vk, vl in sub_va.items():
            if vk == "ko":
                ev_ap = _evaluate_split_v23(model, vl, device, ko_eval_mode="ap", eval_pause_mode="unpunct")
                ev_bl = _evaluate_split_v23(model, vl, device, ko_eval_mode="blind", eval_pause_mode="unpunct")
                ev_all["ko_ap_dur_ms"] = ev_ap["dur_ms"]
                ev_all["ko_ap_f0_st"] = ev_ap["f0_st"]
                ev_all["ko_ap_f0_corr"] = ev_ap["f0_corr"]
                ev_all["ko_ap_std_r"] = ev_ap["f0_std_ratio"]
                ev_all["ko_blind_dur_ms"] = ev_bl["dur_ms"]
                ev_all["ko_blind_f0_st"] = ev_bl["f0_st"]
                ev_all["ko_blind_f0_corr"] = ev_bl["f0_corr"]
                if ev_ap["val_loss"] > 0.0:
                    key_vlosses.append(0.5 * (ev_ap["val_loss"] + ev_bl["val_loss"]))
            elif vk == "ko_spliced":
                ev_u = _evaluate_split_v23(model, vl, device, ko_eval_mode="ap", eval_pause_mode="unpunct")
                ev_p = _evaluate_split_v23(model, vl, device, ko_eval_mode="ap", eval_pause_mode="punct")
                ev_all["ko_spl_pause_f1_unpunct"] = ev_u["pause_f1"]
                ev_all["ko_spl_pause_f1_punct"] = ev_p["pause_f1"]
            else:
                ev_k = _evaluate_split_v23(model, vl, device, ko_eval_mode="ap", eval_pause_mode="unpunct")
                ev_all[f"{vk}_dur_ms"] = ev_k["dur_ms"]
                ev_all[f"{vk}_f0_st"] = ev_k["f0_st"]
                ev_all[f"{vk}_f0_corr"] = ev_k["f0_corr"]
                ev_all[f"{vk}_std_r"] = ev_k["f0_std_ratio"]
                if vk in ("zh", "en_clean", "ja"):
                    ev_all[f"{vk}_pause_f1"] = ev_k["pause_f1"]
                    if ev_k["val_loss"] > 0.0:
                        key_vlosses.append(ev_k["val_loss"])

        key_scores = []
        for vk in ("zh", "en_clean", "ja"):
            if f"{vk}_f0_st" in ev_all:
                key_scores.append(ev_all[f"{vk}_dur_ms"] / 20.0 + ev_all[f"{vk}_f0_st"])
        if "ko_blind_f0_st" in ev_all and "ko_ap_f0_st" in ev_all:
            sc_bl = ev_all["ko_blind_dur_ms"] / 20.0 + ev_all["ko_blind_f0_st"]
            sc_ap = ev_all["ko_ap_dur_ms"] / 20.0 + ev_all["ko_ap_f0_st"]
            key_scores.append(0.5 * (sc_bl + sc_ap))
        # Reward leak-free unpunctuated pause F1 gently so checkpoint selection values pause quality too
        pf1_mean = float(np.mean([ev_all.get(f"{k}_pause_f1", 0.0) for k in ("zh", "en_clean", "ja")]))
        sc = (float(np.mean(key_scores)) if key_scores else 999.0) - 0.15 * pf1_mean
        ev_all["val_score"] = round(sc, 4)
        ev_all["val_loss"] = round(float(np.mean(key_vlosses)), 5) if key_vlosses else 0.0
        return ev_all

    base_ev = _run_full_val()
    print(
        f"[T5_v23 Step-0 Baseline] ZH={base_ev.get('zh_dur_ms',0):.1f}/{base_ev.get('zh_f0_st',0):.3f} (pf1={base_ev.get('zh_pause_f1',0):.3f}) | "
        f"EN_cln={base_ev.get('en_clean_dur_ms',0):.1f}/{base_ev.get('en_clean_f0_st',0):.3f} (std={base_ev.get('en_clean_std_r',0):.2f} pf1={base_ev.get('en_clean_pause_f1',0):.3f}) | "
        f"JA={base_ev.get('ja_dur_ms',0):.1f}/{base_ev.get('ja_f0_st',0):.3f} (pf1={base_ev.get('ja_pause_f1',0):.3f}) | "
        f"KO_ap={base_ev.get('ko_ap_f0_st',0):.3f} (std={base_ev.get('ko_ap_std_r',0):.2f})",
        flush=True,
    )

    for step in range(1, run_steps + 1):
        model.train()
        warm = min(1.0, step / 600.0)
        cos_f = 0.5 * (1.0 + math.cos(math.pi * step / run_steps))
        lr_now = 3e-6 + (args.lr - 3e-6) * cos_f * warm
        for pg in opt.param_groups:
            pg["lr"] = lr_now

        picks = rng.choice(len(avail), size=bs_eff, p=probs)
        batch_items: list[dict[str, Any]] = []
        for pi_idx in picks:
            bk = avail[int(pi_idx)]
            lst = tr_buckets[bk]
            if bk in q_indices and float(rng.random()) < 0.08:
                s = lst[int(q_indices[bk][int(rng.integers(len(q_indices[bk])))])]
            else:
                s = lst[int(rng.integers(len(lst)))]
            if len(splice_keys) >= 2 and bk in splice_keys and float(rng.random()) < 0.16:
                ok_k = splice_keys[int(rng.integers(len(splice_keys)))]
                s2 = tr_buckets[ok_k][int(rng.integers(len(tr_buckets[ok_k])))]
                s = _splice_two_v23(s, s2, rng)
            batch_items.append(s)

        b = _collate_t5_v23(batch_items, device, rng=rng, ipa_drop_prob=0.20)
        opt.zero_grad(set_to_none=True)
        with torch.no_grad():
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                kd_ref = kd_model(
                    b["phon_feat"], b["pos_struct"], b["lang_id"], b["tone_stress_id"],
                    b["punct_id"], b["role_id"], b["valid_mask"],
                )
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            out = model(
                b["phon_feat"], b["pos_struct"], b["lang_id"], b["tone_stress_id"],
                b["punct_id"], b["role_id"], b["valid_mask"],
                gt_log_dur=(b["log_dur"] if step < int(run_steps * 0.60) and float(rng.random()) < 0.5 else None),
            )
        loss, parts = _prosody_loss_v23(out, b, kd_ref=kd_ref)
        if not torch.isfinite(loss):
            opt.zero_grad(set_to_none=True)
            continue
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
        opt.step()

        win_l.append(parts["loss"])
        win_d.append(parts["dur"])
        win_f.append(parts["f0"])
        win_s.append(parts["f0_std"])
        win_p.append(parts["pause"])
        win_k.append(parts["kd"])

        if step % log_every == 0 or step == run_steps:
            el = max(1e-3, time.perf_counter() - t_start)
            sps = (step * bs_eff) / el
            eta_m = ((run_steps - step) / max(step / el, 1e-6)) / 60.0
            row = {
                "step": step,
                "lr": lr_now,
                "train_loss": round(float(np.mean(win_l)) if win_l else 0.0, 5),
                "dur_loss": round(float(np.mean(win_d)) if win_d else 0.0, 5),
                "f0_loss": round(float(np.mean(win_f)) if win_f else 0.0, 5),
                "f0_std_loss": round(float(np.mean(win_s)) if win_s else 0.0, 5),
                "pause_loss": round(float(np.mean(win_p)) if win_p else 0.0, 5),
                "kd_loss": round(float(np.mean(win_k)) if win_k else 0.0, 5),
                "time": time.time(),
            }
            if (not args.smoke) and (step % args.eval_every == 0 or step == run_steps):
                ev_all = _run_full_val()
                last_ev = ev_all
                row.update(ev_all)
                atomic_torch_save(out_dir / "latest.pt", {"step": step, "model": model.state_dict(), "metrics": ev_all})
                if ev_all["val_score"] < best_score:
                    best_score = ev_all["val_score"]
                    best_name = f"text2prosody_core23_s{step}_sc{ev_all['val_score']:.3f}.pt"
                    best_ev = dict(ev_all)
                    atomic_torch_save(out_dir / "best.pt", {"step": step, "model": model.state_dict(), "metrics": ev_all})
                print(
                    f"[T5_v23 s={step}/{run_steps}] loss={row['train_loss']:.4f} | "
                    f"ZH={ev_all.get('zh_dur_ms',0):.1f}/{ev_all.get('zh_f0_st',0):.3f} (pf1={ev_all.get('zh_pause_f1',0):.3f}) | "
                    f"EN_cln={ev_all.get('en_clean_dur_ms',0):.1f}/{ev_all.get('en_clean_f0_st',0):.3f} (std={ev_all.get('en_clean_std_r',0):.2f} pf1={ev_all.get('en_clean_pause_f1',0):.3f}) | "
                    f"JA={ev_all.get('ja_dur_ms',0):.1f}/{ev_all.get('ja_f0_st',0):.3f} (pf1={ev_all.get('ja_pause_f1',0):.3f}) | "
                    f"KO_ap={ev_all.get('ko_ap_f0_st',0):.3f} (std={ev_all.get('ko_ap_std_r',0):.2f} spl={ev_all.get('ko_spl_pause_f1_unpunct',0):.2f}/{ev_all.get('ko_spl_pause_f1_punct',0):.2f}) | "
                    f"best={best_score:.3f}",
                    flush=True,
                )
            _append_jsonl(metrics_path, row)
            if not args.smoke:
                _write_progress(
                    out_dir,
                    status="running",
                    step=step,
                    total_steps=run_steps,
                    lr=lr_now,
                    samples_per_sec=sps,
                    eta_minutes=eta_m,
                    best_ckpt=best_name,
                    metrics=last_ev,
                )
            win_l.clear(); win_d.clear(); win_f.clear(); win_s.clear(); win_p.clear(); win_k.clear()

    if args.smoke:
        ev_all = _run_full_val()
        atomic_torch_save(out_dir / "best.pt", {"step": run_steps, "model": model.state_dict(), "metrics": ev_all})
        onnx_info = _export_and_verify_onnx(model, out_dir)
        report = run_ab_gate_benchmark(
            args.core22_onnx, Path(onnx_info["fp16s_path"]), va_buckets, onnx_info, audit,
            max_per_split=60, gate_report_path=gate_report_path,
        )
        _write_progress(
            out_dir,
            status="completed",
            step=run_steps,
            total_steps=run_steps,
            lr=lr_now,
            samples_per_sec=round(run_steps * bs_eff / max(1e-3, time.perf_counter() - t_start), 1),
            eta_minutes=0.0,
            best_ckpt="best.pt",
            metrics=ev_all,
        )
        assert_clean_isolation()
        print(
            json.dumps(
                {
                    "smoke_ok": True,
                    "baseline_step0": base_ev,
                    "eval": ev_all,
                    "onnx": onnx_info,
                    "gate_checks": report["gate_checks"],
                    "core23_behaviors": report["core23_behaviors"],
                },
                ensure_ascii=False,
                indent=2,
                allow_nan=False,
            ),
            flush=True,
        )
        return

    ck_b = torch.load(out_dir / "best.pt", map_location="cpu", weights_only=False)
    model.load_state_dict(ck_b["model"], strict=True)
    onnx_info = _export_and_verify_onnx(model, out_dir)
    report = run_ab_gate_benchmark(
        args.core22_onnx, Path(onnx_info["fp16s_path"]), va_buckets, onnx_info, audit,
        max_per_split=500, gate_report_path=gate_report_path,
    )

    staged_path = ""
    staged_sha = ""
    if report["gate_pass"] and args.staging_onnx:
        args.staging_onnx.parent.mkdir(parents=True, exist_ok=True)
        tmp_st = args.staging_onnx.parent / f".{args.staging_onnx.name}.{os.getpid()}.tmp"
        shutil.copy2(onnx_info["fp16s_path"], tmp_st)
        os.replace(tmp_st, args.staging_onnx)
        staged_path = str(args.staging_onnx)
        staged_sha = _sha256_file(args.staging_onnx)

    final_metrics = best_ev or last_ev
    summary = {
        "version": "core23_t5_v31_leakfree_punct_jalong_cleanen",
        "warmstart": str(args.warmstart),
        "best_ckpt": best_name,
        "gate_pass": bool(report["gate_pass"]),
        "gate_checks": report["gate_checks"],
        "gate_report": str(gate_report_path),
        "staged_onnx": staged_path,
        "staged_sha256": staged_sha,
        "baseline_step0": base_ev,
        "best_metrics": final_metrics,
        "onnx": onnx_info,
        "core22_behaviors": report["core22_behaviors"],
        "core23_behaviors": report["core23_behaviors"],
        "audit": audit,
        "train_utts": tot_tr,
        "val_utts": tot_va,
        "lang_names": list(PROSODY_LANG_NAMES),
    }
    _atomic_write_json(out_dir / "summary.json", summary)
    _write_progress(
        out_dir,
        status="completed",
        step=run_steps,
        total_steps=run_steps,
        lr=lr_now,
        samples_per_sec=round(run_steps * bs_eff / max(1e-3, time.perf_counter() - t_start), 1),
        eta_minutes=0.0,
        best_ckpt=best_name,
        metrics=final_metrics,
    )
    assert_clean_isolation()
    print(json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
