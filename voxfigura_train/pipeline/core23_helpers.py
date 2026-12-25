"""Self-contained Core 2.3 helpers (zero dependency on deprecated engine/model_bundle/src/tt3/models.py).

Loads PyTorch model definitions read-only from `TT3_SRC_ROOT` (default `${VOXFIGURA_DATA_ROOT}/src`),
reproducing the exact Core 2.2 evaluation probes, VoQS audit, stop-closure builders, and ONNX parity checks.
"""
from __future__ import annotations

from collections import defaultdict
import json
import math
from math import gcd
import os
from pathlib import Path
import re
import sys

# VoxFigura-Core-Training self-contained path bootstrap
from voxfigura_train.config import bootstrap_paths as _vf_bootstrap_paths
_vf_bootstrap_paths()
import time
from typing import Any
from uuid import uuid4

import numpy as np
import onnxruntime as ort
from scipy.signal import resample_poly
import soundfile as sf
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent
REPO_ROOT = ROOT.parents[1]
ENGINE_DIR = REPO_ROOT / "engine"
TT3_SRC_ROOT = Path(__file__).resolve().parents[1]
TT3_BUNDLE = ENGINE_DIR / "model_bundle" / "src"
KF_PKG_DIR = ENGINE_DIR / "model_bundle" / "packages" / "kf_ipa_synth"
ONNX_TOOLS = ROOT / "__unused_onnx_tools__"
M42_DIR = ROOT / "__unused_m42__"

# Ensure read-only TT3_SRC_ROOT takes precedence over stripped engine/model_bundle/src for PyTorch training models
_ORDERED_PATHS = (
    str(ONNX_TOOLS),
    str(M42_DIR),
    str(KF_PKG_DIR),
    str(ROOT),
    str(ENGINE_DIR),
    str(TT3_SRC_ROOT) if (TT3_SRC_ROOT / "tt3" / "models.py").is_file() else str(TT3_BUNDLE),
)
for p_str in _ORDERED_PATHS:
    if Path(p_str).is_dir():
        while p_str in sys.path:
            sys.path.remove(p_str)
        sys.path.insert(0, p_str)

import tt3.models  # noqa: E402
from m33_contract import M33_INDEX as IDX, denormalize_m33, normalize_m33  # noqa: E402
try:
    from m33_onnx_runtime import (  # noqa: E402
        VTLN_DEFAULT_BREAK_HZ,
        _get_ac165_tables,
        extract_m33_wide_f0_np,
        get_nsf_params,
        run_vox2align_m33_session,
        synthesize_tract2vox_m33_24k_session,
    )
    from m33_voice_morph import M33PresetMorphConfig, apply_m33_preset_phonation_morph, load_m33_builtin_presets  # noqa: E402
    from onnx_inference import load_speaker_profile_embedding  # noqa: E402
except ImportError:
    # Standalone training/CI mode without a sibling Nephelium/VoxFigura engine checkout.
    VTLN_DEFAULT_BREAK_HZ = 3600.0
    _get_ac165_tables = None  # type: ignore[assignment]
    extract_m33_wide_f0_np = None  # type: ignore[assignment]
    get_nsf_params = None  # type: ignore[assignment]
    run_vox2align_m33_session = None  # type: ignore[assignment]
    synthesize_tract2vox_m33_24k_session = None  # type: ignore[assignment]
    M33PresetMorphConfig = None  # type: ignore[assignment]
    apply_m33_preset_phonation_morph = None  # type: ignore[assignment]
    load_m33_builtin_presets = None  # type: ignore[assignment]
    load_speaker_profile_embedding = None  # type: ignore[assignment]
from tract2vox_conformer_24k import (  # noqa: E402
    HOP_16K,
    HOP_24K,
    MultiScaleMelLossBand,
    SR_16K,
    SR_24K,
    resample_24k_to_16k_torch,
)
from tract2vox_hybrid_hnm_24k import ConformerHybridHNM24k, td_minphase_fir_noise_filter_torch  # noqa: E402
from train_ipa2tract_m33_v4 import _build_v4_frame_conditioning, _classify_vocab_stop_meta  # noqa: E402
from train_m33_inverter import FrozenWavLM25, Vox2TractM33Teacher  # noqa: E402
from train_m33_stage5_student import BrowserLightM33Student  # noqa: E402
from train_tract2vox_conformer_24k import _extract_speaker_emb_torch  # noqa: E402
from train_tract2vox_hybrid_hnm_24k import _compute_50hz_cb_db  # noqa: E402
from tt3.browser_m27_models import BrowserLightSpeakerEncoder  # noqa: E402
from vox2align_m33_vocab import ALIGN_M33_VOCAB, SIL_ID, VOCAB_SIZE, build_vocab_feat32_matrix  # noqa: E402
from wide_f0_frontend import _load_swift_f0_cls, compute_pitch_cues_torch  # noqa: E402

_FORBIDDEN_MODULES: tuple[str, ...] = (
    "verify_m33_native",
    "prep_core2_strict_cache",
    "prep_core21_clean_cache",
    "train_vox2tract_core21",
    "train_ipa2tract_core21",
    "train_vox2tract_core22",
    "train_tract2vox_v5_core2",
    "train_m33_inverter_core2",
    "generate_stage3_flywheel_v2",
)


def assert_clean_isolation_v23() -> None:
    if not hasattr(tt3.models, "ConformerBlock"):
        raise RuntimeError(f"tt3.models missing ConformerBlock: {tt3.models.__file__}")
    loaded_bad = [m for m in _FORBIDDEN_MODULES if m in sys.modules]
    if loaded_bad:
        raise RuntimeError(f"Forbidden modules loaded in Core 2.3: {loaded_bad}")


CORPUS_ROOT = Path(os.environ.get("M33_CORPUS_ROOT", os.environ.get("VOXFIGURA_DATA_ROOT", "data")))
MANIFEST_PATH = CORPUS_ROOT / "manifest.json"
D1_DIR = CORPUS_ROOT / "shards_m33_nonuniform_v2"
D2_ORIG_MANIFEST_PATH = CORPUS_ROOT / "shards_m33_counterfactual_v2" / "manifest_counterfactual.json"
D2_V22_MANIFEST_PATH = CORPUS_ROOT / "shards_m33_counterfactual_v22" / "manifest_counterfactual.json"
REAL_CACHE_PATH = CORPUS_ROOT / "core22_clean_cache" / "core22_real_contract_cache.pt"
PROSODY_CACHE_PATH = CORPUS_ROOT / "core22_clean_cache" / "core22_text2prosody_cache.pt"
OUTPUTS_DIR = ROOT / "outputs"
UCLA_BENCH_JSON = OUTPUTS_DIR / "benchmarks" / "ucla_egg_bench.json"

DEFAULT_T3_CKPT = OUTPUTS_DIR / "checkpoints" / "vox2tract_m33_v22_place_r9" / "best.pt"
SMOKE_T3_CKPT = OUTPUTS_DIR / "smoke_core22_t3" / "best.pt"
DEFAULT_C1_TEACHER_CKPT = OUTPUTS_DIR / "checkpoints" / "vox2tract_m33_stage4_r2_trill" / "best.pt"
DEFAULT_C1_STUDENT_CKPT = OUTPUTS_DIR / "checkpoints" / "vox2tract_m33_student_xl" / "best.pt"
DEFAULT_SPK_CKPT = OUTPUTS_DIR / "checkpoints" / "vox2spk_v3_full" / "best.pt"
DEFAULT_VOC_CACHE = CORPUS_ROOT / "vocoder24k_full_cond_cache.pt"
DEFAULT_PHON_PACK = CORPUS_ROOT / "vocoder_phonation_pack_24k" / "phonation_pack_24k.pt"

MODELS_DIR = ENGINE_DIR / "model_bundle" / "models"
CORE1_VA_ONNX = MODELS_DIR / "Vox2Align-Lite" / "vox2align_lite_v2.onnx"
C22_I2T_ONNX = OUTPUTS_DIR / "checkpoints" / "ipa2tract_m33_v22" / "ipa2tract_m33_fp16s.onnx"
C22_POSES_JSON = OUTPUTS_DIR / "checkpoints" / "ipa2tract_m33_v22" / "canonical_m33_poses_narrow_v22_clean.json"
C22_VA_ONNX = OUTPUTS_DIR / "checkpoints" / "vox2align_m33_v22_ccpal" / "vox2align_m33_fp16s.onnx"
DEFAULT_SPK_MALE = ENGINE_DIR / "model_bundle" / "speakers" / "default-male.spk.json"
DEFAULT_SPK_FEMALE = ENGINE_DIR / "model_bundle" / "speakers" / "default-female.spk.json"

_ORAL_ART_IDX: tuple[int, ...] = (3, 4, 5, 8, 9, 10, 11, 12, 13, 14, 15, 16)
BIT_CLOSURE = 1
BIT_RELEASE = 2
BIT_ASPIRATION = 4
BIT_VOICED = 8
GENDER_M = 0
GENDER_F = 1
GENDER_MID = 2

FORTIS_IDS: frozenset[int] = frozenset(i for i, s in enumerate(ALIGN_M33_VOCAB) if "\u0348" in s)
NASAL_STOP_SYMS: tuple[str, ...] = ("m", "ɱ", "n", "ɳ", "ɲ", "ŋ", "ɴ", "m̥", "n̥", "ŋ̊")
FORTIS_PAIR_SYMS: tuple[tuple[str, str], ...] = (
    ("p\u0348", "p"), ("t\u0348", "t"), ("k\u0348", "k"), ("s\u0348", "s"),
    ("t\u0361\u0255\u0348", "t\u0361\u0255"), ("t\u0255\u0348", "t\u0255"),
)
CLEAN_VCV_CASES: tuple[tuple[str, str, int, int], ...] = (
    ("a", "ɡ", 4, 2), ("o", "ɡ", 4, 2), ("u", "ɡ", 4, 2),
    ("a", "p", 4, 2), ("a", "pʰ", 4, 3), ("a", "t", 4, 2),
    ("a", "tʰ", 4, 3), ("a", "k", 4, 2), ("a", "kʰ", 4, 3),
)

_V22_FORBIDDEN_SUBSTRS: tuple[str, ...] = (
    "ucla", "ucla_phonation", "gtsinger", "m4singer", "m4_opencpop", "opencpop", "vocalset",
    "timit", "usctimit", "usc_timit", "usc_mri", "timit_ema", "reference_library", "main-t2",
    "user_ref", "webedit_f11", "webedit_m04", "ex04", "expresso:ex04", "jsut:studio01",
    "arabic:studio01", "persian:studio01", "demo_zh_spka", "demo_zh_spkb", "demo_en",
    "chunjiang", "ljub", "ong_iong:zhy", "resi1247", "doreco", "ong_lip",
    "miao:f1", "gujarati:f10", "gujarati:m1",
)
_SSB_RE = re.compile(r"ssb\d{4}", re.IGNORECASE)
_JVS_VALA_RE = re.compile(r"jvs(?:08[6-9]|09\d|100)", re.IGNORECASE)
_JVS_ANY_RE = re.compile(r"jvs\d{3}", re.IGNORECASE)
_LS_RE = re.compile(r"(?:^|[:_])ls[_:]?(\d+)", re.IGNORECASE)
_TIMIT_RE = re.compile(r"(?:timit[_:]?)([fm][a-z0-9]{4})", re.IGNORECASE)
_WEBEDIT_RE = re.compile(r"webedit[:_]([fm]\d+)", re.IGNORECASE)
_KO_HELDOUT_RE = re.compile(r"(?:^|[^a-z0-9])s(?:3[7-9]|40)(?!\d)", re.IGNORECASE)


def _extract_sd(raw_ck: dict[str, Any]) -> dict[str, Any]:
    for k in ("model_state", "model", "state_dict", "encoder"):
        if k in raw_ck and isinstance(raw_ck[k], dict):
            return raw_ck[k]
    return raw_ck


def _atomic_write_json_strict(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False)
    tmp = path.parent / f".{path.name}.{os.getpid()}.{uuid4().hex[:8]}.tmp"
    try:
        tmp.write_text(text, encoding="utf-8")
        for attempt in range(30):
            try:
                os.replace(tmp, path)
                return
            except PermissionError:
                time.sleep(0.05 * (1 + attempt // 5))
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            try:
                tmp.unlink()
            except OSError:
                pass


def _atomic_torch_save(path: Path, obj: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.parent / f".{path.name}.{os.getpid()}.{uuid4().hex[:8]}.tmp"
    try:
        torch.save(obj, str(tmp))
        for attempt in range(24):
            try:
                os.replace(tmp, path)
                return
            except OSError:
                time.sleep(0.05 * (1 + attempt // 6))
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            try:
                tmp.unlink()
            except OSError:
                pass


def _append_jsonl_strict(path: Path, row: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")


class MaskedGroupNorm(nn.GroupNorm):
    def __init__(self, num_groups: int, num_channels: int, eps: float = 1e-5, affine: bool = True) -> None:
        super().__init__(num_groups, num_channels, eps=eps, affine=affine)
        self._active_mask: torch.Tensor | None = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        vm = self._active_mask
        if vm is None or bool(vm.all()):
            return F.group_norm(x, self.num_groups, self.weight, self.bias, self.eps)
        bsz, ch, seq_len = x.shape
        g = self.num_groups
        cpg = ch // g
        xg = x.float().view(bsz, g, cpg, seq_len)
        m = vm.view(bsz, 1, 1, seq_len).float()
        denom = (m.sum(dim=(2, 3), keepdim=True) * float(cpg)).clamp_min(1.0)
        mean = (xg * m).sum(dim=(2, 3), keepdim=True) / denom
        var = (((xg - mean) ** 2) * m).sum(dim=(2, 3), keepdim=True) / denom
        y = ((xg - mean) * torch.rsqrt(var + self.eps) * m).view(bsz, ch, seq_len).to(x.dtype)
        if self.affine:
            y = y * self.weight.view(1, ch, 1).to(y.dtype) + self.bias.view(1, ch, 1).to(y.dtype)
        return y * vm.view(bsz, 1, seq_len).to(y.dtype)


class _BrowserStudentMasked(BrowserLightM33Student):
    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        for blk in self.blocks:
            blk.conv.bn = MaskedGroupNorm(8, blk.conv.dw.in_channels)

    def forward(
        self,
        acoustic_165: torch.Tensor,
        pitch_4: torch.Tensor,
        valid_mask: torch.Tensor | None = None,
        return_h: bool = False,
    ) -> tuple[torch.Tensor, ...]:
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
            ctrl = ctrl * m
            areas = areas * m
            h_ret = h * m
        else:
            h_ret = h
        if return_h:
            return ctrl, areas, h_ret
        return ctrl, areas


class TorchAcoustic165Core2Frontend(nn.Module):
    def __init__(self, device: torch.device) -> None:
        super().__init__()
        self.device = device
        self.n_fft = 1024
        self.win = 640
        self.hop = 320
        hann, _, _, _, _, _ = _get_ac165_tables(1.0, 1.0, VTLN_DEFAULT_BREAK_HZ)
        self.register_buffer("hann", torch.from_numpy(hann.copy()).to(device))
        self._table_cache: dict[tuple[float, float], tuple[torch.Tensor, ...]] = {}
        self._get_gpu_tables(1.0, 1.0)

    def _get_gpu_tables(self, ap_q: float, ao_q: float) -> tuple[torch.Tensor, ...]:
        key = (round(float(ap_q), 2), round(float(ao_q), 2))
        hit = self._table_cache.get(key)
        if hit is not None:
            return hit
        _, fb_t, m_low, m_mid, m_sng, m_hi = _get_ac165_tables(key[0], key[1], VTLN_DEFAULT_BREAK_HZ)
        entry = (
            torch.from_numpy(fb_t.copy()).to(self.device),
            torch.from_numpy(m_low.copy()).to(self.device),
            torch.from_numpy(m_mid.copy()).to(self.device),
            torch.from_numpy(m_sng.copy()).to(self.device),
            torch.from_numpy(m_hi.copy()).to(self.device),
        )
        self._table_cache[key] = entry
        return entry

    @torch.inference_mode()
    def forward(self, waves: torch.Tensor, valid_mask: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        w32 = waves.float()
        B, L = w32.shape
        T = L // self.hop
        vm = valid_mask.bool() if valid_mask is not None else torch.ones((B, T), dtype=torch.bool, device=w32.device)
        v_cnt = vm.sum(dim=1).clamp_min(1)
        pad = self.win // 2
        x = F.pad(w32.unsqueeze(1), (pad, pad + 160), mode="replicate" if L <= pad + 160 else "reflect").squeeze(1)
        for bi in range(B):
            li = int(v_cnt[bi].item()) * self.hop
            if li < L and li >= 162:
                x[bi, pad + li : pad + li + 160] = torch.flip(w32[bi, li - 161 : li - 1], dims=(0,))
            elif li < L and li >= 1:
                x[bi, pad + li : pad + li + 160] = w32[bi, li - 1]
        x_off = x[:, 160 : 160 + (T - 1) * self.hop + self.win]
        frames = x_off.unfold(dimension=1, size=self.win, step=self.hop)[:, :T, :]
        w_frames = frames * self.hann.view(1, 1, -1)
        spec = torch.abs(torch.fft.rfft(w_frames, n=self.n_fft, dim=-1)) ** 2
        fb_t, m_low, m_mid, m_sng, m_hi = self._get_gpu_tables(1.0, 1.0)
        mel = torch.matmul(spec, fb_t)
        log_mel = (torch.log(mel.clamp_min(1e-10)) + 8.0) / 4.0
        delta = torch.zeros_like(log_mel)
        if T > 1:
            delta[:, 1:-1] = 0.5 * (log_mel[:, 2:] - log_mel[:, :-2])
            delta[:, 0] = log_mel[:, 1] - log_mel[:, 0]
            delta[:, -1] = log_mel[:, -1] - log_mel[:, -2]
            for bi in range(B):
                tl = int(v_cnt[bi].item()) - 1
                if 1 <= tl < T - 1:
                    delta[bi, tl] = log_mel[bi, tl] - log_mel[bi, tl - 1]
                elif tl == 0:
                    delta[bi, 0] = 0.0
        energy = torch.log(w_frames.pow(2).mean(dim=-1, keepdim=True) + 1e-10) / 4.0

        def _band(mask_b: torch.Tensor) -> torch.Tensor:
            return torch.log(((spec * mask_b.view(1, 1, -1)).sum(dim=-1, keepdim=True) / mask_b.sum().clamp_min(1.0)) + 1e-10) / 4.0

        b_low, b_mid, b_sng, b_hi = _band(m_low), _band(m_mid), _band(m_sng), _band(m_hi)
        spec_cues = torch.cat([b_mid - b_low, b_sng - b_low, b_hi - b_low, b_hi - b_mid], dim=-1)
        vm_f = vm.unsqueeze(-1).float()
        rel_mel = (log_mel - (log_mel * vm_f).sum(dim=1, keepdim=True) / vm_f.sum(dim=1, keepdim=True).clamp_min(1.0)) * vm_f
        e_flat = energy.squeeze(-1)
        e_sorted, _ = torch.sort(torch.where(vm, e_flat, torch.full_like(e_flat, -1e9)), dim=1, descending=True)
        idx_95 = torch.clamp((v_cnt.float() * 0.05).long(), min=0, max=max(0, T - 1))
        e_ref = e_sorted.gather(1, idx_95.unsqueeze(1)).unsqueeze(-1)
        rel_energy = (energy - e_ref) * vm_f
        ac165 = torch.cat([rel_mel, delta * vm_f, rel_energy, spec_cues * vm_f], dim=-1)
        return ac165, torch.zeros((B, 3), device=w32.device, dtype=torch.float32)


def _diff_ac165_only(ac_fe: TorchAcoustic165Core2Frontend, waves_16k: torch.Tensor) -> torch.Tensor:
    w32 = waves_16k.float()
    t_len = w32.shape[1] // ac_fe.hop
    pad = ac_fe.win // 2
    x = F.pad(w32.unsqueeze(1), (pad, pad + 160), mode="replicate" if w32.shape[1] <= pad + 160 else "reflect").squeeze(1)
    x_off = x[:, 160 : 160 + (t_len - 1) * ac_fe.hop + ac_fe.win]
    frames = x_off.unfold(dimension=1, size=ac_fe.win, step=ac_fe.hop)[:, :t_len, :]
    w_frames = frames * ac_fe.hann.view(1, 1, -1)
    spec = torch.abs(torch.fft.rfft(w_frames, n=ac_fe.n_fft, dim=-1)) ** 2
    fb_t, m_low, m_mid, m_sng, m_hi = ac_fe._get_gpu_tables(1.0, 1.0)
    log_mel = (torch.log(torch.matmul(spec, fb_t).clamp_min(1e-10)) + 8.0) / 4.0
    delta = torch.zeros_like(log_mel)
    if t_len > 1:
        delta[:, 1:-1] = 0.5 * (log_mel[:, 2:] - log_mel[:, :-2])
        delta[:, 0] = log_mel[:, 1] - log_mel[:, 0]
        delta[:, -1] = log_mel[:, -1] - log_mel[:, -2]
    energy = torch.log(w_frames.pow(2).mean(dim=-1, keepdim=True) + 1e-10) / 4.0

    def _band(mask_b: torch.Tensor) -> torch.Tensor:
        return torch.log(((spec * mask_b.view(1, 1, -1)).sum(dim=-1, keepdim=True) / mask_b.sum().clamp_min(1.0)) + 1e-10) / 4.0

    b_low, b_mid, b_sng, b_hi = _band(m_low), _band(m_mid), _band(m_sng), _band(m_hi)
    spec_cues = torch.cat([b_mid - b_low, b_sng - b_low, b_hi - b_low, b_hi - b_mid], dim=-1)
    rel_mel = log_mel - log_mel.mean(dim=1, keepdim=True)
    e_sorted, _ = torch.sort(energy.squeeze(-1), dim=1, descending=True)
    idx_95 = min(max(0, t_len - 1), int(t_len * 0.05))
    rel_energy = energy - e_sorted[:, idx_95 : idx_95 + 1].unsqueeze(-1)
    return torch.cat([rel_mel, delta, rel_energy, spec_cues], dim=-1)


def _extract_speaker_aliases(spk: str, utt: str = "") -> set[str]:
    joined = f"{spk or ''} {utt or ''}".strip().lower()
    raw = str(spk or "").strip().lower()
    aliases: set[str] = set()
    if raw:
        aliases.add(raw)
        tail = raw.split(":")[-1].strip()
        if tail:
            aliases.add(tail)
    for m in _SSB_RE.findall(joined):
        aliases.add(m.lower())
    for m in _JVS_ANY_RE.findall(joined):
        aliases.add(m.lower())
    for m in _LS_RE.finditer(joined):
        aliases.add(f"ls:{m.group(1)}")
        aliases.add(f"ls_{m.group(1)}")
    for m in _TIMIT_RE.finditer(joined):
        aliases.add(m.group(1).lower())
        aliases.add(f"timit:{m.group(1).lower()}")
    for m in _WEBEDIT_RE.finditer(joined):
        wb = m.group(1).lower()
        aliases.update({f"webedit_{wb}", f"webedit:webedit_{wb}", f"mono:webedit_{wb}"})
    return aliases


def _load_ucla_heldout_speakers() -> set[str]:
    out: set[str] = {"miao:f1", "gujarati:f10", "gujarati:m1"}
    if UCLA_BENCH_JSON.is_file():
        try:
            d = json.loads(UCLA_BENCH_JSON.read_text(encoding="utf-8"))
            excl = d.get("heldout_speakers_exclude_from_train")
            if isinstance(excl, dict):
                for lang, spks in excl.items():
                    for s in (spks or ()):
                        out.add(f"{lang}:{s}".strip().lower())
            elif isinstance(excl, (list, tuple)):
                for s in excl:
                    out.add(str(s).strip().lower())
            for it in d.get("items", ()):
                sp = str(it.get("speaker", it.get("spk_id", ""))).strip().lower()
                if sp:
                    out.add(sp)
        except Exception:
            pass
    return out


def _gender_bucket_from_f0(f0_hz: float) -> int:
    if f0_hz <= 148.0:
        return GENDER_M
    if f0_hz >= 175.0:
        return GENDER_F
    return GENDER_MID


def _band_4_12k_db(wav_24k: np.ndarray) -> float:
    w = np.asarray(wav_24k, dtype=np.float64)
    n = len(w)
    if n < 256:
        return -99.0
    spec = np.abs(np.fft.rfft((w - w.mean()) * np.hanning(n))) ** 2
    fr = np.fft.rfftfreq(n, 1.0 / float(SR_24K))
    m_hi = (fr >= 4000.0) & (fr <= 12000.0)
    return 10.0 * math.log10((float(spec[m_hi].sum()) + 1e-18) / (float(spec.sum()) + 1e-18))


def _band_4_12k_db_segments(segs: list[np.ndarray]) -> float:
    hi_sum = 0.0
    tot_sum = 0.0
    for seg in segs:
        s = np.asarray(seg, dtype=np.float64)
        if len(s) < 64:
            continue
        spec = np.abs(np.fft.rfft(s * np.hanning(len(s)))) ** 2
        freqs = np.fft.rfftfreq(len(s), 1.0 / float(SR_24K))
        hi_sum += float(spec[(freqs >= 4000.0) & (freqs <= 12000.0)].sum())
        tot_sum += float(spec.sum())
    return float(10.0 * math.log10((hi_sum + 1e-18) / (tot_sum + 1e-18)))


def _measure_hnr_and_peak_f0_24k(wav_24k: np.ndarray, target_f0: float) -> tuple[float, float, float]:
    w = np.asarray(wav_24k, dtype=np.float64)
    i0 = min(len(w) // 4, int(0.14 * SR_24K))
    i1 = max(i0 + 256, min(len(w), int(0.46 * SR_24K)))
    seg = w[i0:i1]
    n_fft = 16384
    spec = np.abs(np.fft.rfft((seg - seg.mean()) * np.hanning(len(seg)), n=n_fft)) ** 2
    fr = np.fft.rfftfreq(n_fft, 1.0 / float(SR_24K))
    in_band = fr <= 11500.0
    hm = np.zeros_like(fr, dtype=bool)
    for k in range(1, int(11500.0 / target_f0) + 1):
        bw_k = min(0.28 * target_f0, max(28.0, k * target_f0 * 0.032))
        hm |= np.abs(fr - k * target_f0) <= bw_k
    hnr_db = 10.0 * math.log10((float(spec[hm & in_band].sum()) + 1e-15) / (float(spec[(~hm) & in_band].sum()) + 1e-15))
    h1_mask = (fr >= target_f0 * 0.85) & (fr <= target_f0 * 1.15)
    h1_idx = np.flatnonzero(h1_mask)
    peak_f0 = float(fr[h1_idx[int(np.argmax(spec[h1_idx]))]]) if len(h1_idx) > 0 else float(target_f0)
    f0_pow = float(spec[h1_mask].sum()) + 1e-15
    sub_mask = (np.abs(fr - 0.5 * target_f0) <= max(10.0, 0.14 * target_f0)) | (
        np.abs(fr - 1.5 * target_f0) <= max(10.0, 0.14 * target_f0)
    )
    sub_pow = float(spec[sub_mask].sum()) + 1e-15
    return float(hnr_db), float(peak_f0), float(10.0 * math.log10(f0_pow / sub_pow))


def _max_sliding_50hz_cb_db(wav_24k: np.ndarray) -> float:
    w = np.asarray(wav_24k, dtype=np.float64)
    win = 16384
    if len(w) <= win:
        return float(_compute_50hz_cb_db(w))
    step = 8192
    vals = [float(_compute_50hz_cb_db(w[s : s + win])) for s in range(0, len(w) - win + 1, step)]
    if (len(w) - win) % step != 0:
        vals.append(float(_compute_50hz_cb_db(w[-win:])))
    return float(max(vals)) if vals else 0.0


def _measure_closure_voicing_db(w24: np.ndarray, c0: int, cl_f: int) -> float:
    s_cl0 = c0 * HOP_24K
    s_cl1 = min(len(w24), (c0 + max(1, cl_f)) * HOP_24K)
    s_vw0 = max(0, (c0 - 5) * HOP_24K)
    s_vw1 = max(s_vw0 + 1, (c0 - 1) * HOP_24K)
    seg_cl = np.asarray(w24[s_cl0:s_cl1], dtype=np.float64)
    seg_vw = np.asarray(w24[s_vw0:s_vw1], dtype=np.float64)
    vw_rms = float(np.sqrt(np.mean(seg_vw * seg_vw) + 1e-12))
    sp_cl = np.abs(np.fft.rfft(seg_cl * np.hanning(len(seg_cl)), n=4096)) ** 2 if len(seg_cl) >= 64 else np.zeros(2049)
    fq = np.fft.rfftfreq(4096, 1.0 / float(SR_24K))
    lo_rms = float(np.sqrt(np.mean(sp_cl[(fq >= 60.0) & (fq <= 400.0)]) / max(len(seg_cl), 1) + 1e-14))
    return float(20.0 * math.log10(max(lo_rms, 1e-9) / max(vw_rms, 1e-9)))


def _huber_pos(x: torch.Tensor, beta: float = 0.5) -> torch.Tensor:
    pos = F.relu(x)
    return F.smooth_l1_loss(pos, torch.zeros_like(pos), beta=beta, reduction="none")


def _synth_from_heads_v5(
    gen_mod: ConformerHybridHNM24k,
    log_mag: torch.Tensor, d_u_cos: torch.Tensor, d_u_sin: torch.Tensor,
    f_cos: torch.Tensor, f_sin: torch.Tensor, noise_log_mag: torch.Tensor,
    exc_u_cos: torch.Tensor, exc_u_sin: torch.Tensor, n_wb: torch.Tensor, length: int,
) -> torch.Tensor:
    mag = torch.exp(log_mag.float())
    rot_cos = exc_u_cos * d_u_cos.float() - exc_u_sin * d_u_sin.float()
    rot_sin = exc_u_sin * d_u_cos.float() + exc_u_cos * d_u_sin.float()
    out_cos = rot_cos + f_cos.float()
    out_sin = rot_sin + f_sin.float()
    out_norm = torch.sqrt(out_cos.square() + out_sin.square() + 1e-7)
    spec_har = torch.complex((mag * (out_cos / out_norm)).float(), (mag * (out_sin / out_norm)).float())
    wav_har = torch.istft(
        spec_har, n_fft=gen_mod.n_fft, hop_length=gen_mod.hop_stft, win_length=gen_mod.n_fft,
        window=gen_mod.stft_win, center=True, length=int(length),
    )
    wav_noi = td_minphase_fir_noise_filter_torch(
        noise_log_mag.float(), n_wb.float(), hop=gen_mod.hop_stft, n_fft=gen_mod.n_fft,
        fir_len=gen_mod.fir_len, tail=gen_mod.fir_tail, mp_w=gen_mod.fir_mp_w,
        taper=gen_mod.fir_taper, fade=gen_mod.fir_fade,
    )
    return (wav_har + wav_noi).clamp(-1.0, 1.0)


def _forward_v5_with_exc(
    gen_mod: ConformerHybridHNM24k,
    m33_norm: torch.Tensor, f0_hz: torch.Tensor, voiced: torch.Tensor, spk_emb: torch.Tensor,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    T = m33_norm.shape[1]
    L = T * gen_mod.hop
    exc_wav, n_wb = gen_mod.glottis_nsf(m33_norm, f0_hz, voiced)
    exc_spec = torch.stft(
        exc_wav.float(), n_fft=gen_mod.n_fft, hop_length=gen_mod.hop_stft, win_length=gen_mod.n_fft,
        window=gen_mod.stft_win, center=True, return_complex=True,
    )
    exc_mag = torch.sqrt(exc_spec.real.square() + exc_spec.imag.square() + 1e-7)
    exc_log_mag = torch.log(exc_mag.clamp_min(1e-5))
    exc_u_cos = exc_spec.real / exc_mag
    exc_u_sin = exc_spec.imag / exc_mag
    log_mag, d_u_cos, d_u_sin, f_cos, f_sin, noise_log_mag, v_gate_100 = gen_mod.predict_heads(
        m33_norm, f0_hz, voiced, spk_emb, exc_log_mag,
    )
    wav_24k = _synth_from_heads_v5(
        gen_mod, log_mag, d_u_cos, d_u_sin, f_cos, f_sin, noise_log_mag, exc_u_cos, exc_u_sin, n_wb, L
    )
    return wav_24k, {
        "har_log_mag": log_mag.float(), "noise_log_mag": noise_log_mag.float(),
        "v_gate_100": v_gate_100.float(), "d_u_cos": d_u_cos.float(), "d_u_sin": d_u_sin.float(),
        "f_cos": f_cos.float(), "f_sin": f_sin.float(), "exc_log_mag": exc_log_mag.float(),
        "exc_u_cos": exc_u_cos.float(), "exc_u_sin": exc_u_sin.float(), "n_wb": n_wb.float(),
    }


def _compute_frame_ac_peak_100hz(wav: torch.Tensor, sr: int, hop_100: int) -> torch.Tensor:
    win = int(round(sr * 0.025))
    half = win // 2
    wp = F.pad(wav.float(), (half, half))
    fr = wp.unfold(-1, win, hop_100)
    fr = fr - fr.mean(dim=-1, keepdim=True)
    n_ac = 1 << (2 * win - 1).bit_length()
    sp = torch.fft.rfft(fr, n=n_ac, dim=-1)
    ac = torch.fft.irfft(sp.real.square() + sp.imag.square(), n=n_ac, dim=-1)
    lag_min = max(1, int(sr) // 400)
    lag_max = min(win - 2, int(sr) // 66)
    cs = F.pad(fr.square().cumsum(dim=-1), (1, 0))
    e_left = cs[:, :, win - lag_max : win - lag_min + 1].flip(dims=(-1,))
    e_right = cs[:, :, -1:] - cs[:, :, lag_min : lag_max + 1]
    denom = torch.sqrt((e_left * e_right).clamp_min(1e-16))
    return (ac[:, :, lag_min : lag_max + 1] / denom).amax(dim=-1).clamp(0.0, 1.0).unsqueeze(1)


def _measure_voqs_audio_metrics(wav_24k: np.ndarray, ref_24k: np.ndarray | None = None) -> dict[str, float]:
    w = np.asarray(wav_24k, dtype=np.float32)
    t_tot = len(w) // HOP_24K
    fr_r = np.sqrt(np.mean(w[: t_tot * HOP_24K].reshape(t_tot, HOP_24K) ** 2, axis=1) + 1e-12)
    if ref_24k is not None and len(ref_24k) >= t_tot * HOP_24K:
        rr = np.sqrt(np.mean(np.asarray(ref_24k[: t_tot * HOP_24K], dtype=np.float32).reshape(t_tot, HOP_24K) ** 2, axis=1) + 1e-12)
        act_mask = rr > (0.08 * np.percentile(rr, 95))
    else:
        act_mask = fr_r > (0.10 * np.percentile(fr_r, 95))
    rms_db = 20.0 * math.log10(float(np.sqrt(np.mean(w * w) + 1e-12)) + 1e-12)
    act_db = 20.0 * math.log10(float(np.mean(fr_r[act_mask])) + 1e-12) if act_mask.any() else -99.0
    sil_db = 20.0 * math.log10(float(np.mean(fr_r[~act_mask])) + 1e-12) if (~act_mask).any() else -99.0
    ac_vals = []
    for t in np.flatnonzero(act_mask):
        blk = w[t * HOP_24K : (t + 2) * HOP_24K]
        if len(blk) < 800:
            continue
        blk = blk - blk.mean()
        e = float(np.dot(blk, blk))
        if e < 1e-7:
            continue
        ac_v = np.correlate(blk, blk, mode="full")[len(blk) - 1 :]
        if len(ac_v) > 400:
            ac_vals.append(float(np.max(ac_v[60:400]) / e))
    ac_med = float(np.median(ac_vals)) if ac_vals else 0.0
    nh_db = 10.0 * math.log10(max(1e-5, 1.0 - min(0.9999, max(0.0, ac_med))) / max(1e-4, ac_med))
    spec = np.abs(np.fft.rfft(w * np.hanning(len(w)))) ** 2 + 1e-18
    freqs = np.fft.rfftfreq(len(w), 1.0 / SR_24K)
    hi4_8_db = 10.0 * math.log10(float(spec[(freqs >= 4000) & (freqs <= 8000)].sum() / spec.sum()))
    hi8_12_db = 10.0 * math.log10(float(spec[(freqs >= 8000) & (freqs <= 12000)].sum() / spec.sum()))
    return {
        "rms_db": round(rms_db, 1), "snr_db": round(act_db - sil_db, 1),
        "ac_peak": round(ac_med, 3), "nh_db": round(nh_db, 1),
        "hi4_8k": round(hi4_8_db, 1), "hi8_12k": round(hi8_12_db, 1),
        "cb_db": round(_compute_50hz_cb_db(w), 1),
    }


def _collect_split_shards(smoke: bool) -> tuple[list[Path], list[Path], list[Path]]:
    d1_train: list[Path] = []
    if D1_DIR.is_dir():
        for sd in sorted(D1_DIR.glob("shard-*")):
            mp, npz = sd / "meta.json", sd / "arrays.npz"
            if not mp.is_file() or not npz.is_file():
                continue
            try:
                if json.loads(mp.read_text(encoding="utf-8")).get("split", "") == "train":
                    d1_train.append(npz)
            except Exception:
                continue
            if smoke and len(d1_train) >= 4:
                break

    def _read_d2_man(man_p: Path, cap: int) -> list[Path]:
        out: list[Path] = []
        if man_p.is_file():
            for sh in json.loads(man_p.read_text(encoding="utf-8")).get("shards", []):
                p = Path(sh["path"])
                if p.is_file() and sh.get("split") == "train":
                    out.append(p)
                if smoke and len(out) >= cap:
                    break
        return out

    return d1_train, _read_d2_man(D2_ORIG_MANIFEST_PATH, 2), _read_d2_man(D2_V22_MANIFEST_PATH, 4)


def _read_d2_strict_clean(npz_path: Path, allowed_idxs: set[int] | None) -> tuple[list[dict[str, Any]], int, int]:
    out: list[dict[str, Any]] = []
    dropped_fortis = remaining_fortis = 0
    with np.load(npz_path, allow_pickle=False) as d:
        phys_all = d["m33"].astype(np.float32)
        f0_all = d["f0_hz"].astype(np.float32)
        vf0_all = d["valid_f0"].astype(bool)
        anat_all = d["anatomy_meta"].astype(np.float32) if "anatomy_meta" in d else None
        tags_all = d["tags"] if "tags" in d else None
        fort_all = d["is_fortis_spillover"] if "is_fortis_spillover" in d else None
        fam_all = d["family_id"] if "family_id" in d else None
        pids_all = d["phone_ids_50"] if "phone_ids_50" in d else None
        cl_all = d["is_closure"] if "is_closure" in d else None
        os_all = d["is_oral_stop"] if "is_oral_stop" in d else None
        for i in range(len(phys_all)):
            tag_s = str(tags_all[i]) if tags_all is not None else ""
            is_f3 = (
                ("f3_" in tag_s.lower()) or ("\u0348" in tag_s)
                or ((fort_all is not None) and bool(np.any(fort_all[i])))
                or ((fam_all is not None) and (str(fam_all[i]).strip().upper() in ("3", "F3")))
                or ((pids_all is not None) and bool(set(int(x) for x in np.unique(pids_all[i])) & FORTIS_IDS))
                or ((allowed_idxs is not None) and (i not in allowed_idxs))
            )
            if is_f3:
                dropped_fortis += 1
                continue
            if len(phys_all[i]) < 100:
                continue
            vf, f0 = vf0_all[i].copy(), f0_all[i].copy()
            f0_med = float(np.median(f0[vf])) if int(np.sum(vf)) >= 5 else 125.0
            gender = (0 if float(anat_all[i, 6]) >= 7.75 else (1 if float(anat_all[i, 6]) <= 7.25 else _gender_bucket_from_f0(f0_med))) if anat_all is not None else _gender_bucket_from_f0(f0_med)
            is_cl = cl_all[i].astype(bool) if cl_all is not None else np.zeros(len(vf), dtype=bool)
            is_os = os_all[i].astype(bool) if os_all is not None else np.ones(len(vf), dtype=bool)
            out.append({
                "m33_f16": normalize_m33(phys_all[i]).astype(np.float16),
                "f0_f16": f0.astype(np.float16), "vf0": vf, "unv_cl": is_cl & is_os & (~vf), "gender": gender,
            })
    return out, dropped_fortis, remaining_fortis


def _read_d1_clean(npz_path: Path) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    with np.load(npz_path, allow_pickle=False) as d:
        phys_all = d["m33"].astype(np.float32)
        f0_all = d["f0_hz"].astype(np.float32)
        vf0_all = d["valid_f0"].astype(bool)
        anat_all = d["anatomy_meta"].astype(np.float32) if "anatomy_meta" in d else None
        tags_all = d["tags"] if "tags" in d else None
        cl_all = d["is_closure"] if "is_closure" in d else None
        for i in range(len(phys_all)):
            if (tags_all is not None and "_decoupled" in str(tags_all[i])) or len(phys_all[i]) < 100:
                continue
            vf, f0 = vf0_all[i].copy(), f0_all[i].copy()
            f0_med = float(np.median(f0[vf])) if int(np.sum(vf)) >= 5 else 125.0
            gender = (0 if float(anat_all[i, 6]) >= 7.75 else (1 if float(anat_all[i, 6]) <= 7.25 else _gender_bucket_from_f0(f0_med))) if anat_all is not None else _gender_bucket_from_f0(f0_med)
            phys_raw = phys_all[i]
            unv_cl = np.zeros(len(vf), dtype=bool)
            if cl_all is not None:
                raw_cl = (
                    cl_all[i].astype(bool) & (~vf)
                    & (phys_raw[:, IDX["VO"]] <= 0.05) & (phys_raw[:, IDX["PR"]] >= 60.0)
                    & (phys_raw[:, IDX["RA"]] <= 0.05) & (phys_raw[:, IDX["ASP_G"]] <= 0.10)
                    & (phys_raw[:, IDX["DP"]] <= 0.25)
                )
                if len(raw_cl) >= 3:
                    unv_cl[1:-1] = raw_cl[:-2] & raw_cl[1:-1] & raw_cl[2:]
            out.append({
                "m33_f16": normalize_m33(phys_raw).astype(np.float16),
                "f0_f16": f0.astype(np.float16), "vf0": vf, "unv_cl": unv_cl, "gender": gender,
            })
    return out


def _read_d1_smoke_wav_clips(npz_path: Path, limit: int = 24) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    with np.load(npz_path, allow_pickle=False) as d:
        pcm, scale, f0_all, vf0_all = d["pcm"], d["pcm_scale"].astype(np.float32), d["f0_hz"].astype(np.float32), d["valid_f0"].astype(bool)
        for i in range(min(limit, len(pcm))):
            out.append({"wav": (pcm[i].astype(np.float32) * scale[i]).copy(), "f0": f0_all[i].copy(), "vf0": vf0_all[i].copy()})
    return out


def _extract_d2_stop_spans(clips: list[dict[str, Any]], *, max_spans: int = 4000) -> list[dict[str, Any]]:
    spans: list[dict[str, Any]] = []
    idx_art = np.asarray(_ORAL_ART_IDX, dtype=np.int64)
    for c in clips:
        uc = np.asarray(c.get("unv_cl"), dtype=bool)
        if not uc.any():
            continue
        m33 = np.asarray(c["m33_f16"], dtype=np.float32)
        vf = np.asarray(c["vf0"], dtype=bool)
        pr_pa = 0.5 * (m33[:, IDX["PR"]] + 1.0) * 1600.0
        ok = uc & (m33[:, IDX["VO"]] <= -0.85) & (pr_pa >= 60.0) & (m33[:, IDX["DP"]] <= -0.90)
        if not ok.any():
            continue
        i, t_len = 0, len(ok)
        while i < t_len:
            if not ok[i]:
                i += 1
                continue
            j = i
            while j < t_len and ok[j]:
                j += 1
            if 2 <= (j - i) <= 5:
                oral_rel = m33[j, idx_art].astype(np.float16) if (j < t_len and (not vf[j]) and pr_pa[j] >= 60.0) else None
                spans.append({"oral_cl": m33[i:j, idx_art].astype(np.float16), "cl_len": int(j - i), "oral_rel": oral_rel})
                if len(spans) >= max_spans:
                    return spans
            i = j
    return spans


def _build_voqs_morph_batch_core22(
    ma: torch.Tensor, f0a: torch.Tensor, va: torch.Tensor, spka: torch.Tensor, n_morph: int, rng: np.random.Generator,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    dev = ma.device
    bs_a = ma.shape[0]
    n = max(1, int(n_morph))
    idx_src = torch.as_tensor(np.arange(n) % bs_a, device=dev, dtype=torch.long)
    m_np = ma.index_select(0, idx_src).detach().cpu().numpy().copy()
    f0_np = f0a.index_select(0, idx_src).detach().cpu().numpy().copy()
    v_np = (va.index_select(0, idx_src).detach().cpu().numpy() > 0.5).astype(np.float32)
    spk_out = spka.index_select(0, idx_src).detach().clone()
    phys = denormalize_m33(m_np)
    regimes = ("modal", "pressed", "breathy", "whispery", "whisper", "voiceless", "creak", "creaky", "falsetto", "whispery_creaky", "creaky_falsetto", "whispery_creaky_falsetto")
    clean_mask = np.zeros(n, dtype=np.float32)
    airy_mask = np.zeros(n, dtype=np.float32)
    is_creak_arr = np.zeros(n, dtype=bool)
    cyc_mask_33 = np.ones((n, 33), dtype=np.float32)

    for bi in range(n):
        reg = ("breathy", "whispery", "whisper", "creak", "creaky")[int(rng.integers(5))] if (bi == 0 and n >= 2) else regimes[int(rng.integers(len(regimes)))]
        alpha = float(rng.uniform(0.72, 1.0))
        pr = phys[bi, :, IDX["PR"]]
        speech = np.clip((pr - 100.0) / 220.0, 0.0, 1.0).astype(np.float32)
        v_mask = (v_np[bi] > 0.5).astype(np.float32)
        w = (alpha * speech) if reg in ("whisper", "voiceless") else (alpha * speech * np.maximum(v_mask, 0.25 * speech))
        tgt = phys[bi, :, 20:33].copy()
        if reg == "modal":
            clean_mask[bi] = 1.0
            tgt[:, 0] = np.clip(pr * float(rng.uniform(0.92, 1.08)), 0.0, 1400.0)
            tgt[:, 1], tgt[:, 2], tgt[:, 3] = float(rng.uniform(0.032, 0.052)), float(rng.uniform(0.024, 0.042)), float(rng.uniform(0.005, 0.022))
            tgt[:, 4], tgt[:, 5], tgt[:, 7], tgt[:, 8] = float(rng.uniform(1.15, 1.45)), float(rng.uniform(0.55, 0.82)), 0.0, float(rng.uniform(0.08, 0.28))
            tgt[:, 9], tgt[:, 10], tgt[:, 11], tgt[:, 12] = float(rng.uniform(0.0, 0.06)), float(rng.uniform(0.0, 0.025)), float(rng.uniform(-0.35, 0.05)), float(rng.uniform(0.0, 4.0))
        elif reg == "pressed":
            clean_mask[bi] = 1.0
            tgt[:, 0] = np.clip(pr * float(rng.uniform(1.12, 1.42)), 0.0, 1580.0)
            tgt[:, 1], tgt[:, 2], tgt[:, 3] = float(rng.uniform(0.006, 0.022)), float(rng.uniform(0.005, 0.020)), float(rng.uniform(-0.040, 0.002))
            tgt[:, 4], tgt[:, 5], tgt[:, 7], tgt[:, 8] = float(rng.uniform(1.00, 1.35)), float(rng.uniform(0.72, 0.96)), 0.0, float(rng.uniform(0.28, 0.48))
            tgt[:, 9], tgt[:, 10], tgt[:, 11], tgt[:, 12] = float(rng.uniform(0.0, 0.05)), float(rng.uniform(0.0, 0.015)), float(rng.uniform(-0.20, 0.15)), float(rng.uniform(0.0, 3.0))
        elif reg == "breathy":
            airy_mask[bi] = 1.0
            tgt[:, 0] = np.clip(pr * float(rng.uniform(0.95, 1.18)), 0.0, 1450.0)
            tgt[:, 1], tgt[:, 2], tgt[:, 3] = float(rng.uniform(0.055, 0.088)), float(rng.uniform(0.030, 0.058)), float(rng.uniform(0.038, 0.085))
            tgt[:, 5], tgt[:, 7], tgt[:, 8], tgt[:, 9] = float(rng.uniform(0.35, 0.62)), 0.0, float(rng.uniform(-0.32, -0.08)), float(rng.uniform(0.0, 0.12))
            tgt[:, 10], tgt[:, 11] = float(rng.uniform(0.28, 0.52)), float(rng.uniform(-0.15, 0.25))
            cyc_mask_33[bi, [IDX["ASP_G"], IDX["ASP_TILT"], IDX["RA"], IDX["CA"]]] = 0.0
        elif reg == "whispery":
            airy_mask[bi] = 1.0
            tgt[:, 0] = np.clip(pr * float(rng.uniform(0.98, 1.20)), 0.0, 1480.0)
            tgt[:, 1], tgt[:, 2], tgt[:, 3] = float(rng.uniform(0.065, 0.105)), float(rng.uniform(0.035, 0.068)), float(rng.uniform(0.055, 0.12))
            tgt[:, 5], tgt[:, 7], tgt[:, 8], tgt[:, 9] = float(rng.uniform(0.15, 0.35)), 0.0, float(rng.uniform(-0.35, -0.10)), float(rng.uniform(0.0, 0.10))
            tgt[:, 10], tgt[:, 11] = float(rng.uniform(0.48, 0.78)), float(rng.uniform(0.05, 0.50))
            cyc_mask_33[bi, [IDX["ASP_G"], IDX["ASP_TILT"], IDX["RA"], IDX["CA"]]] = 0.0
        elif reg == "whisper":
            w = np.where(speech > 0.25, speech, 0.0).astype(np.float32)
            tgt[:, 0] = np.clip(pr * float(rng.uniform(0.95, 1.22)), 0.0, 1450.0)
            tgt[:, 1], tgt[:, 2], tgt[:, 3] = float(rng.uniform(0.068, 0.125)), float(rng.uniform(0.042, 0.085)), float(rng.uniform(0.058, 0.130))
            tgt[:, 4], tgt[:, 5], tgt[:, 7], tgt[:, 9] = float(rng.uniform(1.45, 2.00)), float(rng.uniform(-0.18, 0.02)), 0.0, 0.0
            tgt[:, 10], tgt[:, 11] = float(rng.uniform(0.24, 0.62)), float(rng.uniform(-0.25, 0.25))
            v_np[bi] = np.where(speech > 0.25, 0.0, v_np[bi]).astype(np.float32)
            cyc_mask_33[bi, [IDX["ASP_G"], IDX["ASP_TILT"], IDX["RA"], IDX["CA"]]] = 0.0
        elif reg == "voiceless":
            w = np.where(speech > 0.25, speech, 0.0).astype(np.float32)
            tgt[:, 0] = np.clip(pr * float(rng.uniform(0.45, 0.72)), 0.0, 760.0)
            tgt[:, 1], tgt[:, 2], tgt[:, 3] = float(rng.uniform(0.11, 0.24)), float(rng.uniform(0.11, 0.24)), float(rng.uniform(0.08, 0.17))
            tgt[:, 4], tgt[:, 5], tgt[:, 7], tgt[:, 9] = float(rng.uniform(1.00, 1.48)), float(rng.uniform(-0.15, 0.02)), 0.0, 0.0
            tgt[:, 10], tgt[:, 11] = float(rng.uniform(0.04, 0.24)), float(rng.uniform(-0.30, 0.20))
            v_np[bi] = np.where(speech > 0.25, 0.0, v_np[bi]).astype(np.float32)
            cyc_mask_33[bi, [IDX["ASP_G"], IDX["ASP_TILT"], IDX["RA"], IDX["CA"]]] = 0.0
        elif reg in ("creak", "creaky"):
            clean_mask[bi] = 1.0; is_creak_arr[bi] = True
            tgt[:, 0] = np.clip(pr * float(rng.uniform(0.55, 0.82)), 0.0, 1100.0)
            tgt[:, 1], tgt[:, 2], tgt[:, 3] = float(rng.uniform(0.015, 0.040)), float(rng.uniform(0.015, 0.040)), float(rng.uniform(-0.02, 0.010))
            tgt[:, 4], tgt[:, 5], tgt[:, 6] = float(rng.uniform(1.50, 2.25)), float(rng.uniform(0.45, 0.88)), float(rng.uniform(10.0, 36.0))
            tgt[:, 7], tgt[:, 8], tgt[:, 9] = float(rng.uniform(0.32, 0.82)), float(rng.uniform(0.15, 0.38)), float(rng.uniform(0.0, 0.06))
            tgt[:, 10], tgt[:, 11], tgt[:, 12] = float(rng.uniform(0.0, 0.025)), float(rng.uniform(-0.45, -0.05)), float(rng.uniform(3.0, 18.0))
            tgt_f0 = float(rng.uniform(28.0, 48.0)) if reg == "creak" else float(rng.uniform(52.0, 74.0))
            f0_np[bi] = np.where(v_np[bi] > 0.5, (1.0 - w) * f0_np[bi] + w * tgt_f0, f0_np[bi])
            cyc_mask_33[bi, [IDX["DP"], IDX["SHIM"], IDX["RA"]]] = 0.0
        elif reg == "falsetto":
            clean_mask[bi] = 1.0
            tgt[:, 0] = np.clip(pr * float(rng.uniform(0.68, 0.95)), 0.0, 1200.0)
            tgt[:, 4], tgt[:, 5], tgt[:, 7], tgt[:, 8] = float(rng.uniform(0.45, 0.90)), float(rng.uniform(0.45, 0.75)), 0.0, float(rng.uniform(-0.35, -0.05))
            tgt[:, 9], tgt[:, 10], tgt[:, 11] = float(rng.uniform(0.60, 0.95)), float(rng.uniform(0.02, 0.10)), float(rng.uniform(-0.45, -0.08))
            f0_np[bi] = np.where(v_np[bi] > 0.5, (1.0 - w) * f0_np[bi] + w * float(rng.uniform(280.0, 480.0)), f0_np[bi])
            cyc_mask_33[bi, IDX["REG"]] = 0.0
        elif reg == "whispery_creaky":
            airy_mask[bi] = 1.0; is_creak_arr[bi] = True
            tgt[:, 0] = np.clip(pr * float(rng.uniform(0.60, 0.88)), 0.0, 1200.0)
            tgt[:, 1], tgt[:, 2], tgt[:, 3] = float(rng.uniform(0.050, 0.085)), float(rng.uniform(0.035, 0.065)), float(rng.uniform(0.040, 0.095))
            tgt[:, 4], tgt[:, 5], tgt[:, 7] = float(rng.uniform(1.50, 2.05)), float(rng.uniform(0.15, 0.40)), float(rng.uniform(0.40, 0.78))
            tgt[:, 10], tgt[:, 11] = float(rng.uniform(0.24, 0.50)), float(rng.uniform(-0.10, 0.35))
            f0_np[bi] = np.where(v_np[bi] > 0.5, (1.0 - w) * f0_np[bi] + w * float(rng.uniform(46.0, 72.0)), f0_np[bi])
            cyc_mask_33[bi, [IDX["DP"], IDX["SHIM"], IDX["RA"], IDX["ASP_G"], IDX["ASP_TILT"], IDX["CA"]]] = 0.0
        elif reg == "creaky_falsetto":
            clean_mask[bi] = 1.0; is_creak_arr[bi] = True
            tgt[:, 0] = np.clip(pr * float(rng.uniform(0.68, 0.95)), 0.0, 1250.0)
            tgt[:, 1], tgt[:, 2], tgt[:, 5], tgt[:, 6] = float(rng.uniform(0.015, 0.045)), float(rng.uniform(0.015, 0.045)), float(rng.uniform(0.50, 0.82)), float(rng.uniform(10.0, 30.0))
            tgt[:, 7], tgt[:, 8], tgt[:, 9] = float(rng.uniform(0.35, 0.72)), float(rng.uniform(-0.20, 0.15)), float(rng.uniform(0.50, 0.85))
            tgt[:, 10], tgt[:, 11], tgt[:, 12] = float(rng.uniform(0.02, 0.08)), float(rng.uniform(-0.40, -0.05)), float(rng.uniform(15.0, 45.0))
            f0_np[bi] = np.where(v_np[bi] > 0.5, (1.0 - w) * f0_np[bi] + w * float(rng.uniform(240.0, 380.0)), f0_np[bi])
            cyc_mask_33[bi, [IDX["REG"], IDX["DP"], IDX["SHIM"], IDX["RA"]]] = 0.0
        elif reg == "whispery_creaky_falsetto":
            airy_mask[bi] = 1.0; is_creak_arr[bi] = True
            tgt[:, 1], tgt[:, 2], tgt[:, 3] = float(rng.uniform(0.048, 0.082)), float(rng.uniform(0.035, 0.065)), float(rng.uniform(0.040, 0.090))
            tgt[:, 5], tgt[:, 7], tgt[:, 9] = float(rng.uniform(0.20, 0.48)), float(rng.uniform(0.30, 0.68)), float(rng.uniform(0.45, 0.80))
            tgt[:, 10], tgt[:, 11], tgt[:, 12] = float(rng.uniform(0.24, 0.50)), float(rng.uniform(-0.10, 0.35)), float(rng.uniform(10.0, 32.0))
            f0_np[bi] = np.where(v_np[bi] > 0.5, (1.0 - w) * f0_np[bi] + w * float(rng.uniform(220.0, 360.0)), f0_np[bi])
            cyc_mask_33[bi, [IDX["REG"], IDX["DP"], IDX["SHIM"], IDX["RA"], IDX["ASP_G"], IDX["ASP_TILT"], IDX["CA"]]] = 0.0
        w_col = w[:, None]
        phys[bi, :, 20:33] = (1.0 - w_col) * phys[bi, :, 20:33] + w_col * tgt
        if not is_creak_arr[bi]:
            cyc_mask_33[bi, IDX["DP"]] = 0.0
            cyc_mask_33[bi, IDX["SHIM"]] = 0.0

    return (
        torch.from_numpy(normalize_m33(phys)).to(dev, non_blocking=True),
        torch.from_numpy(f0_np.astype(np.float32)).to(dev, non_blocking=True),
        torch.from_numpy(v_np.astype(np.float32)).to(dev, non_blocking=True),
        spk_out,
        torch.from_numpy(clean_mask).to(dev, non_blocking=True),
        torch.from_numpy(airy_mask).to(dev, non_blocking=True),
        torch.from_numpy(cyc_mask_33).to(dev, non_blocking=True),
        torch.from_numpy(is_creak_arr).to(dev, non_blocking=True),
    )


def _build_t3cl_hybrid_batch_core22(
    ma: torch.Tensor, f0a: torch.Tensor, va: torch.Tensor, spka: torch.Tensor,
    skip_host_a: torch.Tensor, use_t3_a: torch.Tensor, d2_stop_spans: list[dict[str, Any]],
    n_t3cl: int, rng: np.random.Generator,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, int]:
    dev = ma.device
    t_cur = int(ma.shape[1])
    if n_t3cl <= 0 or not d2_stop_spans:
        empty_f = torch.empty((0, t_cur), device=dev, dtype=torch.float32)
        return torch.empty((0, t_cur, 33), device=dev, dtype=torch.float32), empty_f, empty_f, torch.empty((0, int(spka.shape[-1])), device=dev, dtype=torch.float32), torch.empty((0, t_cur), device=dev, dtype=torch.bool), 0
    elig = torch.nonzero((~skip_host_a) & use_t3_a, as_tuple=False).squeeze(-1)
    if elig.numel() == 0:
        elig = torch.nonzero(~skip_host_a, as_tuple=False).squeeze(-1)
    if elig.numel() == 0:
        empty_f = torch.empty((0, t_cur), device=dev, dtype=torch.float32)
        return torch.empty((0, t_cur, 33), device=dev, dtype=torch.float32), empty_f, empty_f, torch.empty((0, int(spka.shape[-1])), device=dev, dtype=torch.float32), torch.empty((0, t_cur), device=dev, dtype=torch.bool), 0
    elig_np = elig.detach().cpu().numpy().astype(np.int64)
    idx_art = np.asarray(_ORAL_ART_IDX, dtype=np.int64)
    short_pool = [s for s in d2_stop_spans if 2 <= int(s["cl_len"]) <= 3] or d2_stop_spans
    long_pool = [s for s in d2_stop_spans if 3 <= int(s["cl_len"]) <= 5] or d2_stop_spans
    m_host_np, f0_host_np, v_host_np, spk_host_np = ma.detach().cpu().numpy(), f0a.detach().cpu().numpy(), va.detach().cpu().numpy(), spka.detach().cpu().numpy()
    m_out_l, f0_out_l, v_out_l, spk_out_l, mask_out_l = [], [], [], [], []
    for k in range(int(n_t3cl)):
        sp = (short_pool if k == 0 else long_pool)[int(rng.integers(len(short_pool if k == 0 else long_pool)))]
        cl_len = int(sp["cl_len"])
        chosen_h = int(elig_np[int(rng.integers(len(elig_np)))])
        t0 = max(12, min(t_cur - cl_len - 12, t_cur // 2 - cl_len // 2))
        for hi in rng.permutation(elig_np):
            vh = v_host_np[int(hi)] > 0.5
            pr_h = 0.5 * (m_host_np[int(hi), :, IDX["PR"]] + 1.0) * 1600.0
            ok_v = vh & (pr_h >= 250.0)
            segs, p = [], 0
            while p < t_cur:
                if not ok_v[p]:
                    p += 1; continue
                q = p
                while q < t_cur and ok_v[q]:
                    q += 1
                if (q - p) >= (cl_len + 8):
                    segs.append((p, q))
                p = q
            if segs:
                chosen_h = int(hi)
                sg_s, sg_e = segs[int(rng.integers(len(segs)))]
                t0 = int(rng.integers(sg_s + 4, max(sg_s + 5, sg_e - cl_len - 3)))
                break
        mh, fh, vh, sh = m_host_np[chosen_h].copy(), f0_host_np[chosen_h].copy(), (v_host_np[chosen_h] > 0.5).astype(np.float32), spk_host_np[chosen_h].copy()
        cl_mask = np.zeros(t_cur, dtype=bool)
        has_rel = (sp["oral_rel"] is not None) and (float(rng.random()) < 0.50) and ((t0 + cl_len + 2) < t_cur)
        t1 = t0 + cl_len
        if t0 - 1 >= 0:
            mh[t0 - 1, idx_art] = 0.5 * mh[t0 - 1, idx_art] + 0.5 * sp["oral_cl"][0].astype(np.float32)
            mh[t0 - 1, IDX["RA"]] = float(np.clip(mh[t0 - 1, IDX["RA"]] * 0.45, -1.0, 1.0))
            vh[t0 - 1] = 1.0
        mh[t0:t1, idx_art] = sp["oral_cl"].astype(np.float32)
        mh[t0:t1, IDX["VO"]] = -1.0
        vh[t0:t1] = 0.0
        cl_mask[t0:t1] = True
        def _jit(val: float, lo: float, hi: float) -> np.ndarray:
            return np.clip(val + rng.uniform(-0.01, 0.01, size=cl_len).astype(np.float32), lo, hi)
        mh[t0:t1, IDX["XB"]] = _jit(float(rng.uniform(-0.22, 0.05)), -0.30, 0.15)
        mh[t0:t1, IDX["XT"]] = _jit(float(rng.uniform(-0.18, 0.08)), -0.30, 0.15)
        mh[t0:t1, IDX["CA"]] = _jit(float(rng.uniform(0.06, 0.18)), 0.02, 0.22)
        mh[t0:t1, IDX["FL"]] = _jit(float(rng.uniform(-0.88, -0.78)), -0.95, -0.70)
        mh[t0:t1, IDX["REG"]] = _jit(float(rng.uniform(-0.98, -0.85)), -1.0, -0.70)
        mh[t0:t1, IDX["RA"]] = _jit(float(rng.uniform(-0.22, 0.02)), -0.28, 0.05)
        mh[t0:t1, IDX["ASP_G"]] = _jit(float(rng.uniform(-0.98, -0.92)), -1.0, -0.85)
        mh[t0:t1, IDX["DP"]] = -0.98
        mh[t0:t1, IDX["SHIM"]] = -0.98
        mh[t0:t1, IDX["PR"]] = np.clip(mh[t0:t1, IDX["PR"]], -0.45, 0.40)
        t_r = t1
        if has_rel:
            mh[t1, idx_art] = 0.5 * mh[t1, idx_art] + 0.5 * sp["oral_rel"].astype(np.float32)
            mh[t1, IDX["VO"]], mh[t1, IDX["RA"]], mh[t1, IDX["ASP_G"]], mh[t1, IDX["DP"]], vh[t1] = -0.95, float(rng.uniform(-0.18, -0.02)), float(rng.uniform(-0.96, -0.76)), -0.98, 0.0
            t_r = t1 + 1
        if t_r < t_cur:
            mh[t_r, idx_art] = 0.5 * mh[t_r, idx_art] + 0.5 * sp["oral_cl"][-1].astype(np.float32)
            mh[t_r, IDX["RA"]] = float(np.clip(mh[t_r, IDX["RA"]] * 0.45, -1.0, 1.0))
            vh[t_r] = 1.0
        m_out_l.append(np.clip(mh, -1.0, 1.0).astype(np.float32))
        f0_out_l.append(fh.astype(np.float32))
        v_out_l.append(vh.astype(np.float32))
        spk_out_l.append(sh.astype(np.float32))
        mask_out_l.append(cl_mask)
    return (
        torch.from_numpy(np.stack(m_out_l)).to(dev, non_blocking=True),
        torch.from_numpy(np.stack(f0_out_l)).to(dev, non_blocking=True),
        torch.from_numpy(np.stack(v_out_l)).to(dev, non_blocking=True),
        torch.from_numpy(np.stack(spk_out_l)).to(dev, non_blocking=True),
        torch.from_numpy(np.stack(mask_out_l)).to(dev, non_blocking=True),
        len(m_out_l),
    )


def _classify_vocab_meta_v22(feat32_mat: np.ndarray) -> dict[int, dict[str, Any]]:
    meta = _classify_vocab_stop_meta(feat32_mat)
    nasal_set = set(NASAL_STOP_SYMS)
    for pid in range(VOCAB_SIZE):
        f, m, sym = feat32_mat[pid], meta[pid], ALIGN_M33_VOCAB[pid]
        is_glottal_stop = (sym == "\u0294") or (not m["is_sil"] and float(f[9]) >= 0.5 and m["is_stop"] and float(f[5]) < 0.4 and float(f[7]) < 0.4 and float(f[8]) < 0.4)
        is_fric = (not m["is_sil"]) and (not float(f[1]) >= 0.5) and (float(f[11]) >= 0.5) and (not m["is_stop"])
        is_vowel = (not m["is_sil"]) and (float(f[1]) >= 0.5)
        is_nasal = (not m["is_sil"]) and (sym in nasal_set or float(f[13]) >= 0.5)
        is_nasal_release = (not m["is_sil"]) and (float(f[28]) >= 0.5)
        m.update({
            "is_glottal_stop": is_glottal_stop, "is_vowel": is_vowel, "is_fricative": is_fric,
            "is_nasal": is_nasal, "is_nasal_release": is_nasal_release,
            "is_oral_obstruent": (not m["is_sil"]) and (m["is_stop"] or is_fric) and (not is_nasal) and (not is_nasal_release) and (not is_glottal_stop),
        })
    return meta


def _load_pose_bank_json(poses_json_path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    pj = json.loads(poses_json_path.read_text(encoding="utf-8"))
    poses_d, cl_d, asp_d = pj["poses_norm"], pj.get("closure_poses_norm") or {}, pj.get("aspiration_poses_norm") or {}
    fortis_map = dict(FORTIS_PAIR_SYMS)
    pose_bank = np.zeros((VOCAB_SIZE, 33), dtype=np.float32)
    closure_bank = np.zeros((VOCAB_SIZE, 33), dtype=np.float32)
    asp_bank = np.zeros((VOCAB_SIZE, 33), dtype=np.float32)
    fallback = poses_d.get("<blank>", [0.0] * 33)
    for pid, sym in enumerate(ALIGN_M33_VOCAB):
        lookup = sym if sym in poses_d else fortis_map.get(sym, sym)
        vec = np.asarray(poses_d.get(lookup, fallback), dtype=np.float32)
        pose_bank[pid] = np.clip(vec, -1.0, 1.0)
        closure_bank[pid] = np.clip(np.asarray(cl_d.get(lookup, cl_d.get(sym, vec)), dtype=np.float32), -1.0, 1.0)
        asp_bank[pid] = np.clip(np.asarray(asp_d.get(lookup, asp_d.get(sym, vec)), dtype=np.float32), -1.0, 1.0)
    return pose_bank, closure_bank, asp_bank


class _T2LiveProbeCtx:
    def __init__(self, *, smoke: bool = False) -> None:
        self.feat32_mat = build_vocab_feat32_matrix()
        self.stop_meta = _classify_vocab_meta_v22(self.feat32_mat)
        self.sym2id = {s: i for i, s in enumerate(ALIGN_M33_VOCAB)}
        self.spk_male = load_speaker_profile_embedding(DEFAULT_SPK_MALE)
        self.spk_female = load_speaker_profile_embedding(DEFAULT_SPK_FEMALE)

        opts = ort.SessionOptions()
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        opts.intra_op_num_threads = 4
        self.s_va_c1 = ort.InferenceSession(str(CORE1_VA_ONNX), sess_options=opts, providers=["CPUExecutionProvider"])
        self.s_va_c22 = ort.InferenceSession(str(C22_VA_ONNX), sess_options=opts, providers=["CPUExecutionProvider"])

        core1_i2t = MODELS_DIR / "IPA2Tract-Lite" / "ipa2tract_lite.onnx"
        core1_poses = MODELS_DIR / "IPA2Tract-Lite" / "canonical_m33_poses_narrow.json"
        core1_t2v = MODELS_DIR / "Tract2Vox-Lite" / "tract2vox_lite.onnx"
        core1_t2v_nsf = MODELS_DIR / "Tract2Vox-Lite" / "tract2vox_m33_24k_nsf_params.json"
        s_i2t_c1 = ort.InferenceSession(str(core1_i2t), sess_options=opts, providers=["CPUExecutionProvider"])
        p1, cl1, asp1 = _load_pose_bank_json(core1_poses)
        s_t2v_c1 = ort.InferenceSession(str(core1_t2v), sess_options=opts, providers=["CPUExecutionProvider"])
        nsf_c1 = get_nsf_params(core1_t2v_nsf)

        s_i2t_c22 = ort.InferenceSession(str(C22_I2T_ONNX), sess_options=opts, providers=["CPUExecutionProvider"])
        p22, cl22, asp22 = _load_pose_bank_json(C22_POSES_JSON)

        self.c1_hi_db: dict[str, float] = {}
        self.c1_vow_hi_db: dict[str, float] = {}
        self.vcv_items: list[dict[str, Any]] = []

        for v_s, c_s, cl_f, rel_f in CLEAN_VCV_CASES:
            cname = f"{v_s}{c_s}{v_s}"
            ph_list, u8_list = [SIL_ID] * 4, [0] * 4
            for s, nf in zip([v_s, c_s, v_s], [9, cl_f + rel_f, 9]):
                pid = self.sym2id[s]
                mc = self.stop_meta[pid]
                ph_list.extend([pid] * nf)
                flags = [BIT_VOICED if mc["is_voiced"] else 0] * nf
                if mc["is_stop"]:
                    for k in range(cl_f):
                        flags[k] |= BIT_CLOSURE
                    for k in range(cl_f, nf):
                        flags[k] |= (BIT_ASPIRATION if mc["is_aspirated"] else BIT_RELEASE)
                u8_list.extend(flags)
            ph_list.extend([SIL_ID] * 4); u8_list.extend([0] * 4)
            ph, ph_u8 = np.array(ph_list, dtype=np.uint8), np.array(u8_list, dtype=np.uint8)
            is_v = np.array([pid != SIL_ID and bool(self.stop_meta[int(pid)]["is_voiced"]) for pid in ph], dtype=bool)
            f0_q = np.where(is_v, np.round(135.0 * 16.0), 0.0).astype(np.int16)
            dummy = np.zeros((len(ph), 33), dtype=np.float32)

            c108_1, xb1, pm1, _, _ = _build_v4_frame_conditioning(ph, ph_u8, f0_q, dummy, self.feat32_mat, p1, cl1, asp1, None)
            m_c1 = np.clip(s_i2t_c1.run(["m33_norm"], {"cond_108": c108_1[None], "x_base_33": xb1[None], "pin_mask_33": pm1[None]})[0][0].astype(np.float32), -1.0, 1.0)
            w_c1 = synthesize_tract2vox_m33_24k_session(s_t2v_c1, nsf_c1, m_c1, np.full(len(m_c1), 135.0, np.float32), is_v.astype(np.float32), self.spk_male, seed=20261211)
            c0, c1 = 13, 13 + cl_f + rel_f
            self.c1_hi_db[cname] = _band_4_12k_db(w_c1[4 * HOP_24K : -4 * HOP_24K])
            self.c1_vow_hi_db[cname] = _band_4_12k_db_segments([w_c1[4 * HOP_24K : c0 * HOP_24K], w_c1[c1 * HOP_24K : -4 * HOP_24K]])

            c108_22, xb22, pm22, _, _ = _build_v4_frame_conditioning(ph, ph_u8, f0_q, dummy, self.feat32_mat, p22, cl22, asp22, None)
            m_c22 = np.clip(s_i2t_c22.run(["m33_norm"], {"cond_108": c108_22[None], "x_base_33": xb22[None], "pin_mask_33": pm22[None]})[0][0].astype(np.float32), -1.0, 1.0)
            self.vcv_items.append({
                "name": cname, "c_sym": c_s, "m33": m_c22, "f0": np.full(len(m_c22), 135.0, dtype=np.float32),
                "voiced": is_v.astype(np.float32), "cid": self.sym2id[c_s],
                "is_voiced_stop": bool(self.stop_meta[self.sym2id[c_s]]["is_voiced"]), "cl_f": int(cl_f), "c0": c0, "c1": c1,
            })

        pose_a = p22[self.sym2id["a"]].copy()
        pose_a[IDX["PR"]] = 0.05
        self.m_pose_a = np.tile(pose_a[None, :], (35, 1)).astype(np.float32)

    @torch.inference_mode()
    def eval_probes(self, gen_ema: ConformerHybridHNM24k, ac_fe: TorchAcoustic165Core2Frontend, device: torch.device) -> dict[str, float]:
        gen_ema.eval()
        spk_m_t = torch.from_numpy(self.spk_male[None]).to(device)
        g_ps, unv_c22_ps, unv_c1_ps, cl_vc_dbs, hi_exs, vow_hi_exs = [], [], [], [], [], []
        ata_p = apha_p = akha_p = 0.0
        for it in self.vcv_items:
            m_t = torch.from_numpy(it["m33"][None]).to(device)
            f_t = torch.from_numpy(it["f0"][None]).to(device)
            v_t = torch.from_numpy(it["voiced"][None]).to(device)
            c0, c1 = int(it["c0"]), int(it["c1"])
            seeds = (20261211,) if it["is_voiced_stop"] else (20261211, 20261212, 20261213)
            seed_hi, seed_vow_hi, seed_c22, seed_c1, seed_cl = [], [], [], [], []
            for sd_i in seeds:
                torch.manual_seed(sd_i)
                w24 = gen_ema(m_t, f_t, v_t, spk_m_t)[0].float().cpu().numpy()
                seed_hi.append(_band_4_12k_db(w24[4 * HOP_24K : -4 * HOP_24K]) - max(self.c1_hi_db[it["name"]], -43.0))
                seed_vow_hi.append(_band_4_12k_db_segments([w24[4 * HOP_24K : c0 * HOP_24K], w24[c1 * HOP_24K : -4 * HOP_24K]]) - max(self.c1_vow_hi_db[it["name"]], -43.0))
                w16 = resample_poly(w24, 2, 3).astype(np.float32)
                t16 = len(w16) // HOP_16K
                w16 = w16[: t16 * HOP_16K]
                f0_ext, v_ext = extract_m33_wide_f0_np(w16)
                wt = torch.from_numpy(w16[None]).to(device)
                vt = torch.ones((1, t16), dtype=torch.bool, device=device)
                v_bool = np.asarray(v_ext[:t16], dtype=bool)
                f_arr = np.where(v_bool, np.asarray(f0_ext[:t16], dtype=np.float32), 125.0).astype(np.float32)
                ac_np = ac_fe(wt, vt)[0].float().cpu().numpy().astype(np.float32)
                p4_np = compute_pitch_cues_torch(wt, torch.from_numpy(f_arr[None]).to(device), torch.from_numpy(v_bool[None]).to(device)).float().cpu().numpy().astype(np.float32)

                def _max_p(sess: ort.InferenceSession) -> float:
                    lgs = run_vox2align_m33_session(sess, ac_np, p4_np, lang="auto")["phone_frame_logits"]
                    sl = lgs[max(0, c0 - 1) : min(len(lgs), c1 + 2)].copy()
                    sl[:, :2] = -1e9
                    sl -= np.max(sl, axis=1, keepdims=True)
                    pr = np.exp(sl) / np.sum(np.exp(sl), axis=1, keepdims=True)
                    return float(np.max(pr[:, it["cid"]]))

                seed_c22.append(_max_p(self.s_va_c22))
                if not it["is_voiced_stop"]:
                    seed_c1.append(_max_p(self.s_va_c1))
                    seed_cl.append(_measure_closure_voicing_db(w24, c0, it["cl_f"]))
            hi_exs.append(float(np.mean(seed_hi)))
            vow_hi_exs.append(float(np.mean(seed_vow_hi)))
            p_c22_mean = float(np.mean(seed_c22))
            if it["is_voiced_stop"]:
                g_ps.append(p_c22_mean)
            else:
                unv_c22_ps.append(p_c22_mean)
                unv_c1_ps.append(float(np.mean(seed_c1)))
                cl_vc_dbs.append(float(np.mean(seed_cl)))
                if it["name"] == "ata":
                    ata_p = p_c22_mean
                elif it["name"] == "apʰa":
                    apha_p = p_c22_mean
                elif it["name"] == "akʰa":
                    akha_p = p_c22_mean

        m_a_t = torch.from_numpy(self.m_pose_a[None]).to(device)
        v_a_t = torch.ones((1, len(self.m_pose_a)), dtype=torch.float32, device=device)
        spk_f_t = torch.from_numpy(self.spk_female[None]).to(device)
        hnrs: dict[str, float] = {}
        for f0_t, key in ((55.0, "hnr_55_db"), (240.0, "hnr_240_db"), (440.0, "hnr_440_db"), (645.0, "hnr_645_db")):
            f_a_t = torch.full((1, len(self.m_pose_a)), f0_t, dtype=torch.float32, device=device)
            torch.manual_seed(42)
            w_f = gen_ema(m_a_t, f_a_t, v_a_t, spk_m_t if f0_t < 80.0 else spk_f_t)[0].float().cpu().numpy()
            hnr_v, _, _ = _measure_hnr_and_peak_f0_24k(w_f, f0_t)
            hnrs[key] = round(hnr_v, 2)

        return {
            "t2_g_c22_p_mean": round(float(np.mean(g_ps)) if g_ps else 0.0, 4),
            "t2_unv_c22_p_mean": round(float(np.mean(unv_c22_ps)) if unv_c22_ps else 0.0, 4),
            "t2_unv_c1_p_mean": round(float(np.mean(unv_c1_ps)) if unv_c1_ps else 0.0, 4),
            "t2_ata_c22_p": round(ata_p, 4), "t2_apha_c22_p": round(apha_p, 4), "t2_akha_c22_p": round(akha_p, 4),
            "t2_closure_voicing_db": round(float(np.mean(cl_vc_dbs)) if cl_vc_dbs else 0.0, 2),
            "t2_vow_hi4_12k_excess_db": round(float(np.max(vow_hi_exs)) if vow_hi_exs else 0.0, 2),
            "t2_hi4_12k_excess_db": round(float(np.max(hi_exs)) if hi_exs else 0.0, 2),
            "t2_hi4_12k_excess_mean_db": round(float(np.mean(hi_exs)) if hi_exs else 0.0, 2),
            **hnrs,
        }


@torch.inference_mode()
def audit_7_phonations_demo(
    gen_ema: ConformerHybridHNM24k, t3_student: _BrowserStudentMasked,
    ac_fe: TorchAcoustic165Core2Frontend, spk_model: BrowserLightSpeakerEncoder,
    device: torch.device, *, sw_f0: Any = None,
) -> dict[str, dict[str, float]]:
    demo_p = REPO_ROOT / "public" / "onboarding" / "demo_zh_spkA.mp3"
    if not demo_p.is_file():
        return {}
    y, sr = sf.read(str(demo_p), dtype="float32")
    if y.ndim > 1:
        y = y.mean(axis=1)
    g16, g24 = gcd(int(sr), 16000), gcd(int(sr), SR_24K)
    w16 = resample_poly(y, 16000 // g16, int(sr) // g16).astype(np.float32)
    w24 = resample_poly(y, SR_24K // g24, int(sr) // g24).astype(np.float32)
    t_len = min(len(w16) // HOP_16K, len(w24) // HOP_24K)
    w16, w24 = w16[: t_len * HOP_16K], w24[: t_len * HOP_24K]
    if sw_f0 is None:
        sw_f0 = _load_swift_f0_cls()(fmin=46.875, fmax=1200.0)
    xn = np.clip((w16 / (float(np.max(np.abs(w16))) + 1e-6)) * 0.89, -0.99, 0.99).astype(np.float32)
    hz_sw, v_sw = sw_f0.extract_50hz(xn, num_frames=t_len)
    v_m33 = np.asarray(v_sw, dtype=bool)[:t_len]
    f0_m33 = np.where(v_m33, np.asarray(hz_sw, dtype=np.float32)[:t_len], 110.0).astype(np.float32)
    w16_t = torch.from_numpy(w16[None]).to(device)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16) if device.type == "cuda" else torch.amp.autocast("cpu", enabled=False):
        spk = _extract_speaker_emb_torch(spk_model, w16_t)[0].float().cpu().numpy()
    vt_full = torch.ones((1, t_len), dtype=torch.bool, device=device)
    ac_full, _ = ac_fe(w16_t, vt_full)
    p4_full = compute_pitch_cues_torch(w16_t, torch.from_numpy(f0_m33[None]).to(device), torch.from_numpy(v_m33[None]).to(device))
    m33_norm = t3_student(ac_full, p4_full, vt_full)[0][0].float().clamp(-1.0, 1.0).cpu().numpy()
    presets = load_m33_builtin_presets()
    gen_ema.eval()
    out: dict[str, dict[str, float]] = {}
    s_t = torch.from_numpy(spk[None]).to(device)
    for pid in ("modal", "breathy", "whispery", "whisper", "voiceless", "creaky", "creak"):
        p = presets[pid]
        res = apply_m33_preset_phonation_morph(m33_norm, f0_m33, v_m33, M33PresetMorphConfig(preset_id=pid, enable_f0_coupling=bool(p.get("default_f0_coupling", False))), preset_dict=p)
        torch.manual_seed(20261204)
        w = gen_ema(
            torch.from_numpy(np.asarray(res["m33_norm"], dtype=np.float32)[None]).to(device),
            torch.from_numpy(np.asarray(res["f0_hz"], dtype=np.float32)[None]).to(device),
            torch.from_numpy(np.asarray(res["voiced"], dtype=np.float32)[None]).to(device),
            s_t,
        )[0].float().cpu().numpy()
        out[pid] = _measure_voqs_audio_metrics(w, ref_24k=w24)
    return out


@torch.inference_mode()
def evaluate_v5_core22_val(
    gen_ema: ConformerHybridHNM24k, val_a: list[dict[str, Any]], val_a_by_spk: dict[str, list[int]],
    mel24_fn: MultiScaleMelLossBand, spk_model: BrowserLightSpeakerEncoder, wavlm: FrozenWavLM25,
    ac_fe: TorchAcoustic165Core2Frontend, t3_student: _BrowserStudentMasked, c1_teacher: Vox2TractM33Teacher,
    t2_probe: _T2LiveProbeCtx, device: torch.device, *, smoke: bool = False, val0_max_cb: float | None = None,
) -> dict[str, Any]:
    gen_ema.eval()
    inv_s = np.float32(1.0 / 32767.0)
    def _fit_1d(arr: np.ndarray, tgt: int) -> np.ndarray:
        a = arr[:tgt]
        return np.pad(a, (0, tgt - len(a))) if len(a) < tgt else a

    t_eval = 100
    eval_limit = min(4 if smoke else 32, len(val_a))
    spk_keys = sorted(val_a_by_spk.keys())
    eval_idxs, pos_r = [], 0
    while len(eval_idxs) < eval_limit and spk_keys:
        added_any = False
        for sk in spk_keys:
            if pos_r < len(val_a_by_spk[sk]):
                eval_idxs.append(val_a_by_spk[sk][pos_r])
                added_any = True
                if len(eval_idxs) >= eval_limit:
                    break
        if not added_any:
            break
        pos_r += 1

    mel_s, spk_s, cyc20_s, w24_s, w6_s, cb_s, max_cb_s, hi_err_s = [], [], [], [], [], [], [], []
    mel_t, spk_t, cyc20_t, w24_t, w6_t, cb_t = [], [], [], [], [], []
    cached_t3_for_voqs: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []
    seen_voqs_spks: set[str] = set()
    voqs_cap = 2 if smoke else 4

    for s in range(0, len(eval_idxs), 8):
        sub = eval_idxs[s : s + 8]
        y_real = torch.from_numpy(np.stack([_fit_1d(val_a[i]["wav_i16"], t_eval * HOP_24K).astype(np.float32) * inv_s for i in sub])).to(device)
        f0 = torch.from_numpy(np.stack([_fit_1d(val_a[i]["f0_f16"], t_eval).astype(np.float32) for i in sub])).to(device)
        vf0 = torch.from_numpy(np.stack([_fit_1d(val_a[i]["vf0"], t_eval).astype(np.float32) for i in sub])).to(device)
        vt = torch.ones((len(sub), t_eval), dtype=torch.bool, device=device)
        spk_arr = []
        for i in sub:
            peers = val_a_by_spk[val_a[i]["spk"]]
            other = peers[(peers.index(i) + 1) % len(peers)] if len(peers) >= 2 else i
            spk_arr.append(val_a[other]["spk_emb_f16"].astype(np.float32))
        spk = torch.from_numpy(np.stack(spk_arr)).to(device)
        spk_norm = F.normalize(spk, p=2, dim=-1)
        y16_real = resample_24k_to_16k_torch(y_real)
        ac_r, _ = ac_fe(y16_real, vt)
        p4_r = compute_pitch_cues_torch(y16_real, f0, vf0 > 0.5)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16) if device.type == "cuda" else torch.amp.autocast("cpu", enabled=False):
            w25_r = wavlm.extract(y16_real)
            m33_live_s, _ = t3_student(ac_r, p4_r, vt)
            m33_live_t, _ = c1_teacher(w25_r, ac_r, p4_r, vt)
        w6_r = F.layer_norm(w25_r[:, 6].float(), (1024,)) * 0.25
        w24_r = w25_r[:, 24].float()

        if len(cached_t3_for_voqs) < voqs_cap:
            for bi, vi in enumerate(sub):
                sp_k = str(val_a[vi]["spk"])
                if (len(val_a_by_spk) >= voqs_cap) and (sp_k in seen_voqs_spks):
                    continue
                seen_voqs_spks.add(sp_k)
                cached_t3_for_voqs.append((m33_live_s[bi].float().clamp(-1.0, 1.0).cpu().numpy(), f0[bi].float().cpu().numpy(), (vf0[bi] > 0.5).cpu().numpy(), spk[bi].float().cpu().numpy(), y_real[bi].float().cpu().numpy()))
                if len(cached_t3_for_voqs) >= voqs_cap:
                    break

        for branch, m33_raw in (("student", m33_live_s), ("teacher", m33_live_t)):
            m33 = m33_raw.float().clamp(-1.0, 1.0)
            torch.manual_seed(20261204)
            y_fake = gen_ema(m33, f0, vf0, spk).float()
            mel_val = float(mel24_fn(y_fake, y_real))
            cbs, max_cbs, hi_errs = [], [], []
            for bi in range(y_fake.shape[0]):
                wnp, rnp = y_fake[bi].cpu().numpy(), y_real[bi].cpu().numpy()
                cbs.append(_compute_50hz_cb_db(wnp))
                if branch == "student":
                    max_cbs.append(_max_sliding_50hz_cb_db(wnp))
                    hi_errs.append(abs(_band_4_12k_db(wnp) - _band_4_12k_db(rnp)))
            y16_fake = resample_24k_to_16k_torch(y_fake)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16) if device.type == "cuda" else torch.amp.autocast("cpu", enabled=False):
                e_fake = _extract_speaker_emb_torch(spk_model, y16_fake)
            spk_cos = float((e_fake * spk_norm).sum(-1).mean())
            w25_f = wavlm.extract(y16_fake)
            w24_cos = float(F.cosine_similarity(w25_f[:, 24].float(), w24_r, dim=-1).mean())
            w6_cos = float(F.cosine_similarity(F.layer_norm(w25_f[:, 6].float(), (1024,)) * 0.25, w6_r, dim=-1).mean())
            ac_f, _ = ac_fe(y16_fake, vt)
            p4_f = compute_pitch_cues_torch(y16_fake, f0, vf0 > 0.5)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16) if device.type == "cuda" else torch.amp.autocast("cpu", enabled=False):
                m33_rec, _ = t3_student(ac_f, p4_f, vt) if branch == "student" else c1_teacher(w25_f, ac_f, p4_f, vt)
            cyc20_val = float(F.smooth_l1_loss(m33_rec[..., :20].float(), m33[..., :20], beta=0.1))
            if branch == "student":
                mel_s.append(mel_val); spk_s.append(spk_cos); cyc20_s.append(cyc20_val); w24_s.append(w24_cos); w6_s.append(w6_cos); cb_s.extend(cbs); max_cb_s.extend(max_cbs); hi_err_s.extend(hi_errs)
            else:
                mel_t.append(mel_val); spk_t.append(spk_cos); cyc20_t.append(cyc20_val); w24_t.append(w24_cos); w6_t.append(w6_cos); cb_t.extend(cbs)

    presets = load_m33_builtin_presets()
    voqs_vala: dict[str, list[dict[str, float]]] = defaultdict(list)
    for m_np, f_np, vb_np, sp_np, w_ref in cached_t3_for_voqs:
        s_t = torch.from_numpy(sp_np[None]).to(device)
        for pid in ("modal", "breathy", "whispery", "whisper", "creak"):
            p = presets[pid]
            res = apply_m33_preset_phonation_morph(m_np, f_np, vb_np, M33PresetMorphConfig(preset_id=pid, enable_f0_coupling=bool(p.get("default_f0_coupling", False))), preset_dict=p)
            torch.manual_seed(20261204)
            w_out = gen_ema(
                torch.from_numpy(np.asarray(res["m33_norm"], dtype=np.float32)[None]).to(device),
                torch.from_numpy(np.asarray(res["f0_hz"], dtype=np.float32)[None]).to(device),
                torch.from_numpy(np.asarray(res["voiced"], dtype=np.float32)[None]).to(device),
                s_t,
            )[0].float().cpu().numpy()
            voqs_vala[pid].append(_measure_voqs_audio_metrics(w_out, ref_24k=w_ref))

    val_voqs_modal_nh = float(np.mean([x["nh_db"] for x in voqs_vala["modal"]]))
    val_voqs_breathy_nh = float(np.mean([x["nh_db"] for x in voqs_vala["breathy"]]))
    val_voqs_whispery_nh = float(np.mean([x["nh_db"] for x in voqs_vala["whispery"]]))
    val_voqs_whisper_nh = float(np.mean([x["nh_db"] for x in voqs_vala["whisper"]]))
    val_voqs_whisper_cb = float(np.mean([x["cb_db"] for x in voqs_vala["whisper"]]))
    val_voqs_creak_cb = float(np.mean([x["cb_db"] for x in voqs_vala["creak"]]))
    val_voqs_modal_snr = float(np.mean([x["snr_db"] for x in voqs_vala["modal"]]))
    brt_lift_db = float(np.mean([b["hi8_12k"] - m["hi8_12k"] for b, m in zip(voqs_vala["breathy"], voqs_vala["modal"])]))
    brt_rms_gap_db = float(np.mean([m["rms_db"] - b["rms_db"] for b, m in zip(voqs_vala["breathy"], voqs_vala["modal"])]))
    voqs_mono = bool((val_voqs_modal_nh < val_voqs_whispery_nh < val_voqs_whisper_nh) and (val_voqs_breathy_nh < val_voqs_whispery_nh) and ((val_voqs_whisper_nh - val_voqs_modal_nh) >= 5.0))

    t2_m = t2_probe.eval_probes(gen_ema, ac_fe, device)
    vs_mel, vs_spk, vs_cyc, vs_l24, vs_l6 = map(lambda x: float(np.mean(x)), (mel_s, spk_s, cyc20_s, w24_s, w6_s))
    v_mel, v_spk, v_cyc, v_l24, v_l6 = map(lambda x: float(np.mean(x)), (mel_t, spk_t, cyc20_t, w24_t, w6_t))
    hi_abs_err = float(np.mean(hi_err_s)) if hi_err_s else 0.0
    vs_max_cb = float(np.mean(max_cb_s)) if max_cb_s else 0.0
    cb_cap = (float(val0_max_cb) + 0.8) if val0_max_cb is not None else 9.0
    mel_mix = 0.70 * vs_mel + 0.30 * v_mel
    l24_mix = 0.70 * vs_l24 + 0.30 * v_l24
    l6_mix = 0.70 * vs_l6 + 0.30 * v_l6
    spk_mix = 0.70 * vs_spk + 0.30 * v_spk
    cyc20_mix = 0.70 * vs_cyc + 0.30 * v_cyc
    base_score = mel_mix - 0.60 * l24_mix - 0.35 * l6_mix - 0.35 * spk_mix + 1.20 * cyc20_mix
    cb_soft_cap = (float(val0_max_cb) + 0.5) if val0_max_cb is not None else 4.2
    penalty = (
        0.04 * max(0.0, hi_abs_err - 1.2) + 0.03 * max(0.0, val_voqs_modal_nh - (-2.5))
        + 0.02 * max(0.0, 23.0 - float(t2_m["hnr_240_db"])) + 0.02 * max(0.0, 4.5 - val_voqs_whisper_nh)
        + 0.01 * max(0.0, val_voqs_whisper_cb - 4.5) + 0.01 * max(0.0, 6.0 - val_voqs_creak_cb)
        + 0.30 * max(0.0, 0.78 - float(t2_m["t2_g_c22_p_mean"])) + 0.35 * max(0.0, 0.65 - float(t2_m["t2_unv_c22_p_mean"]))
        + 0.45 * max(0.0, 0.55 - float(t2_m["t2_ata_c22_p"])) + 0.25 * max(0.0, 0.58 - float(t2_m["t2_unv_c1_p_mean"]))
        + 0.02 * max(0.0, float(t2_m["t2_closure_voicing_db"]) - (-26.0)) + 0.02 * max(0.0, float(t2_m["t2_vow_hi4_12k_excess_db"]) - 2.0)
        + 0.02 * max(0.0, float(t2_m["t2_hi4_12k_excess_mean_db"]) - 1.5) + 0.04 * max(0.0, vs_max_cb - cb_soft_cap)
        + 0.03 * max(0.0, 2.5 - brt_lift_db) + 0.04 * max(0.0, brt_rms_gap_db - 1.2)
    )
    gate_pass = bool(
        (hi_abs_err <= 1.8) and (val_voqs_modal_nh <= -2.5) and (val_voqs_whisper_cb <= 4.5)
        and (brt_lift_db >= 1.5) and (vs_max_cb <= cb_cap) and (float(t2_m["hnr_240_db"]) >= 23.0)
        and (float(t2_m["t2_g_c22_p_mean"]) >= 0.72) and (float(t2_m["t2_unv_c22_p_mean"]) >= 0.60)
        and (float(t2_m["t2_ata_c22_p"]) >= 0.50) and (float(t2_m["t2_unv_c1_p_mean"]) >= 0.56)
        and (float(t2_m["t2_closure_voicing_db"]) <= -24.0) and (float(t2_m["t2_vow_hi4_12k_excess_db"]) <= 3.5)
        and (float(t2_m["t2_hi4_12k_excess_mean_db"]) <= 2.5) and (float(t2_m["t2_hi4_12k_excess_db"]) <= 5.5)
        and voqs_mono
    )
    return {
        "val_stu_mel_24k": round(vs_mel, 5), "val_stu_spk_cos": round(vs_spk, 4), "val_stu_cycle_t20": round(vs_cyc, 5),
        "val_stu_wavlm_l24": round(vs_l24, 4), "val_stu_wavlm_l6": round(vs_l6, 4),
        "val_stu_50hz_cb_db": round(float(np.mean(cb_s)) if cb_s else 0.0, 2), "val_stu_max_cb_db": round(vs_max_cb, 2),
        "val_t3_hi4_12k_abs_err_db": round(hi_abs_err, 3),
        "val_mel_24k": round(v_mel, 5), "val_spk_cos": round(v_spk, 4), "val_cycle_t20": round(v_cyc, 5),
        "val_wavlm_l24": round(v_l24, 4), "val_wavlm_l6": round(v_l6, 4),
        "val_50hz_cb_db": round(float(np.mean(cb_t)) if cb_t else 0.0, 2),
        "val_voqs_modal_nh_db": round(val_voqs_modal_nh, 2), "val_voqs_breathy_nh_db": round(val_voqs_breathy_nh, 2),
        "val_voqs_whispery_nh_db": round(val_voqs_whispery_nh, 2), "val_voqs_whisper_nh_db": round(val_voqs_whisper_nh, 2),
        "val_voqs_whisper_cb_db": round(val_voqs_whisper_cb, 2), "val_voqs_creak_cb_db": round(val_voqs_creak_cb, 2),
        "val_voqs_modal_snr_db": round(val_voqs_modal_snr, 2), "val_voqs_breathy_8_12k_lift_db": round(brt_lift_db, 2),
        "val_voqs_breathy_rms_gap_db": round(brt_rms_gap_db, 2), "voqs_monotonic": voqs_mono,
        **t2_m, "gate_pass": gate_pass, "val_score": round(base_score + penalty, 5),
    }


def _verify_lh0_and_wideband(ckpt_path: Path, ckpt_dir: Path) -> dict[str, Any]:
    ck = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
    sd = ck.get("gen_ema", ck["gen"])
    gen = ConformerHybridHNM24k().eval().cpu().float()
    gen.load_state_dict(sd, strict=True)
    fp16s_p = ckpt_dir / "tract2vox_m33_24k_fp16s.onnx"
    nsf_p = ckpt_dir / "tract2vox_m33_24k_nsf_params.json"
    nsf_meta = get_nsf_params(nsf_p)
    so = ort.SessionOptions()
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    so.intra_op_num_threads = 4
    so.inter_op_num_threads = 1
    sess = ort.InferenceSession(str(fp16s_p), sess_options=so, providers=["CPUExecutionProvider"])
    parity_lh0: dict[str, Any] = {}
    with torch.inference_mode():
        for T_chk in (40, 100, 150):
            rng = np.random.default_rng(2000 + T_chk)
            tm = rng.uniform(-0.80, 0.80, size=(T_chk, 33)).astype(np.float32)
            tm[:, IDX["PR"]], tm[:, IDX["RA"]], tm[:, IDX["LH"]] = 0.25, 0.80, 0.0
            tf = np.full(T_chk, 180.0, dtype=np.float32)
            tv = np.ones(T_chk, dtype=np.float32)
            tv[T_chk // 2 : (T_chk * 3) // 4] = 0.0
            tm[T_chk // 2 : (T_chk * 3) // 4, IDX["RA"]] = -1.0
            tspk = rng.standard_normal(512).astype(np.float32)
            tspk /= float(np.linalg.norm(tspk) + 1e-8)
            jit_r = rng.standard_normal(T_chk * 2).astype(np.float32)
            shim_r = (rng.random(4096, dtype=np.float32) * 2.0 - 1.0).astype(np.float32)
            w_n = rng.standard_normal(T_chk * 480).astype(np.float32)
            tm_t, tf_t, tv_t, ts_t = torch.from_numpy(tm)[None], torch.from_numpy(tf)[None], torch.from_numpy(tv)[None], torch.from_numpy(tspk)[None]
            exc_pt, nwb_pt = gen.glottis_nsf(tm_t, tf_t, tv_t, jit_rand_100hz=torch.from_numpy(jit_r).view(1, 1, -1), shim_rand_table=torch.from_numpy(shim_r), w_noise=torch.from_numpy(w_n).view(1, -1), init_phase=torch.zeros(1, 1, 1, dtype=torch.float64))
            es_pt = torch.stft(exc_pt.float(), n_fft=gen.n_fft, hop_length=gen.hop_stft, win_length=gen.n_fft, window=gen.stft_win, center=True, return_complex=True)
            em_pt = torch.sqrt(es_pt.real.square() + es_pt.imag.square() + 1e-7)
            elm_pt = torch.log(em_pt.clamp_min(1e-5))
            lm, duc, dus, fc, fs, nlm_pt, _ = gen.predict_heads(tm_t, tf_t, tv_t, ts_t, elm_pt)
            wav_pt = _synth_from_heads_v5(gen, lm, duc, dus, fc, fs, nlm_pt, es_pt.real / em_pt, es_pt.imag / em_pt, nwb_pt, T_chk * 480)[0].numpy()
            wav_rt = synthesize_tract2vox_m33_24k_session(sess, nsf_meta, tm, tf, tv, tspk, jit_rand_100hz=jit_r, shim_rand_table=shim_r, w_noise=w_n, apply_silence_gate=False)
            mae = float(np.mean(np.abs(wav_pt - wav_rt)))
            corr = float(np.corrcoef(wav_pt, wav_rt)[0, 1]) if float(np.std(wav_pt)) > 1e-6 else 1.0
            parity_lh0[str(T_chk)] = {"e2e_wav_mae": round(mae, 6), "e2e_corr": round(corr, 6)}

    pose_a = np.asarray(json.loads(C22_POSES_JSON.read_text(encoding="utf-8"))["poses_norm"]["a"], dtype=np.float32)
    pose_a[IDX["PR"]] = 0.05
    m_seq = np.tile(pose_a[None, :], (35, 1)).astype(np.float32)
    v_seq = np.ones(35, dtype=np.float32)
    spk_f, spk_m = load_speaker_profile_embedding(DEFAULT_SPK_FEMALE), load_speaker_profile_embedding(DEFAULT_SPK_MALE)
    wf_runtime: dict[str, Any] = {}
    for f0_t, lbl in ((55.0, "55hz"), (240.0, "240hz"), (440.0, "440hz"), (645.0, "645hz"), (880.0, "880hz"), (1568.0, "1568hz")):
        wav_w = synthesize_tract2vox_m33_24k_session(sess, nsf_meta, m_seq, np.full(35, f0_t, np.float32), v_seq, spk_m if f0_t < 80.0 else spk_f, seed=42)
        hnr_db, pk_hz, sub_db = _measure_hnr_and_peak_f0_24k(wav_w, f0_t)
        wf_runtime[lbl] = {"target_hz": f0_t, "peak_f0_hz": round(pk_hz, 2), "hnr_db": round(hnr_db, 2), "f0_to_subharm_db": round(sub_db, 2), "finite": bool(np.all(np.isfinite(wav_w)))}
    out_doc = {"ckpt": str(ckpt_path), "nsf_sidecar": str(nsf_p), "exc_mag_gate": float(nsf_meta.get("exc_mag_gate", 0.0)), "parity_lh0_by_T": parity_lh0, "wideband_6freq": wf_runtime}
    _atomic_write_json_strict(ckpt_dir / "onnx_verify_lh0.json", out_doc)
    return out_doc
