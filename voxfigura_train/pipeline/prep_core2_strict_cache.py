"""Step D4 (Core 2.0): PF35 + Canonical Pose Bank v2 + Physical Contract v2.0 GPU Cache.

Builds isolated assets under ${VOXFIGURA_DATA_ROOT}/core2_strict_cache\\ (or --out-dir):
  1. Verifies PF35 (35-dim zero-collision phonological matrix, 252 ALIGN_M33_VOCAB symbols, 0 collisions)
     keeping Core 1.0.0 32D untouched.
  2. Applies hard anti-leakage filters & logs `leakage_audit.json`:
     - Drops all `jvs_ja` utterances whose normalized prompt overlaps `jsut_ja` (`BASIC5000_*` prompts)
     - Forbids `seoul:s37..s40` from `train` (held-out strictly in `val`)
     - Forbids `gtsinger*`, `usc*`, `timit_ema`, `ucla_egg` held-out speakers, and `engine/reference_library/`
  3. Runs frozen Core 1.0.0 `Vox2Tract-Lite` (`BrowserLightM33Student` Student XL) with dual-slope
     Fitch-Giedd VTLN (`estimate_fitch_giedd_vtln_np(..., mode="auto")`), frozen `Vox2Align-Lite v2`
     for Tier-2 alignment QC, and frozen `Tract2AreaProxyM33` (v2) on GPU.
  4. Computes Physical Contract v2.0 frame tensors:
     - `gamma_obs_vo`  (float16[T]): sigmoid((RA_phys - 0.12) / 0.05) (exempts voiceless nasals)
     - `subphase_mask` (uint8[T]):   CLOSURE / RELEASE / ASPIRATION / VOICED / UNCLOSED_STOP /
                                     FINE_ANCHOR / ALLOW_ORAL_OBS_CL / PASSIVE_VELAR_DEVOICE
     - `phi_shunt`     (float16[T]): strictly 0.0 outside `oral_obstruent & ~nasal_release`
     - `u_rel`         (float16[T]): speaker-relative normalized log-aperture
  5. Rebuilds `canonical_m33_poses_narrow_v2.json` in `out_dir` (never mutating frozen production JSON):
     - Nasals `[m,n,ɳ,ɲ,ŋ,ɴ]` oral geometry from <0.05 cm^2 closure bank (preserving nasal VS/VO)
     - Non-nasal low vowels `[a,ä,ɑ,eɪ]` restricted to `!adj_nasal`
     - `closure_poses_norm['ɡ'][IDX['RA']] >= +0.35`, Korean fortis `DP == 0.0`
  6. Merges Step D2 causal counterfactual anchors into `core2_d2_anchors_cache.pt` (`>= 12%` fine anchors).
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import gzip
import hashlib
import json
import math
from math import gcd
import os
from pathlib import Path
import re
import shutil
import sys

# VoxFigura-Core-Training self-contained path bootstrap
from voxfigura_train.config import bootstrap_paths as _vf_bootstrap_paths
_vf_bootstrap_paths()
import time
import unicodedata
from typing import Any
from uuid import uuid4

import numpy as np
from scipy.signal import resample_poly
import soundfile as sf
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent
REPO_ROOT = ROOT.parents[1]
ENGINE_DIR = REPO_ROOT / "engine"
KF_PKG_DIR = ENGINE_DIR / "model_bundle" / "packages" / "kf_ipa_synth"
TT3_SRC = Path(__file__).resolve().parents[1]

for p_str in (str(ROOT), str(ENGINE_DIR), str(KF_PKG_DIR), str(TT3_SRC)):
    if Path(p_str).is_dir() and p_str not in sys.path:
        sys.path.insert(0, p_str)

from kf_ipa_synth.phonetics import (  # noqa: E402
    PHON_FEAT_DIM_35,
    PHON_FEAT_NAMES_35,
    ipa_to_phon_features_35_checked,
)
from m33_contract import M33_INDEX as IDX, M33_MAX, M33_MIN, M33_NAMES, normalize_m33  # noqa: E402
from m33_onnx_runtime import (  # noqa: E402
    VTLN_DEFAULT_BREAK_HZ,
    _get_ac165_tables,
    estimate_fitch_giedd_vtln_np,
    extract_m33_acoustic_165_np,
)
from train_m33_stage5_student import BrowserLightM33Student  # noqa: E402
from train_tract2area_m33 import Tract2AreaProxyM33  # noqa: E402
from train_vox2align_m33 import Vox2AlignM33  # noqa: E402
from vox2align_m33_vocab import (  # noqa: E402
    ALIGN_M33_VOCAB,
    LANG_NAMES,
    LANG_SING_EN,
    LANG_SING_ZH,
    LANG_ZH,
    SIL_ID,
    VOCAB_SIZE,
    build_vocab_feat32_matrix,
)
from wide_f0_frontend import _load_swift_f0_cls, compute_pitch_cues_torch  # noqa: E402

if "verify_m33_native" in sys.modules:
    raise RuntimeError("verify_m33_native must NEVER be imported by prep_core2_strict_cache.py")

OOV_REF_PID = 255  # Sentinel uint8 ID for OOV narrow symbols (VOCAB_SIZE=252 < 255)
REF_DYN_BANK_SRC = ENGINE_DIR / "model_bundle" / "models" / "IPA2Tract-Lite" / "ref_dynamic_m33_bank.json"
DP_ZERO_NORM = float(2.0 * (0.0 - M33_MIN[IDX["DP"]]) / (M33_MAX[IDX["DP"]] - M33_MIN[IDX["DP"]]) - 1.0)


def _passes_tier2_duration_gate(ph_ids: np.ndarray) -> bool:
    """Duration, flicker & silence sanity gate for Tier-2 forced alignments."""
    T = len(ph_ids)
    if T < 35 or T > 320:
        return False
    ns = ph_ids != SIL_ID
    ns_cnt = int(ns.sum())
    if ns_cnt < 16 or (ns_cnt / float(T)) < 0.55:
        return False
    spans: list[int] = []
    s0 = 0
    for ti in range(1, T + 1):
        if ti == T or int(ph_ids[ti]) != int(ph_ids[s0]):
            if int(ph_ids[s0]) != SIL_ID:
                spans.append(ti - s0)
            s0 = ti
    if len(spans) < 4:
        return False
    if max(spans) > 23 or float(np.mean(spans)) < 2.0:
        return False
    if (sum(1 for d in spans if d == 1) / float(len(spans))) > 0.35:
        return False
    return True

CORPUS_ROOT = Path(os.environ.get("M33_CORPUS_ROOT", os.environ.get("VOXFIGURA_DATA_ROOT", "data")))
ALIGN_MANIFEST = CORPUS_ROOT / "vox2align_m33_shards_v2_strict" / "manifest_align_m33.json"
STRICT_REF_JSONL = CORPUS_ROOT / "strict_narrow_clean_v1" / "segments" / "ipa_single_phone_ref_clean.jsonl.gz"
UCLA_BENCH_JSON = ROOT / "outputs" / "benchmarks" / "ucla_egg_bench.json"

D2_DEFAULT_MANIFEST = CORPUS_ROOT / "shards_m33_counterfactual_v2" / "manifest_counterfactual.json"
D2_SMOKE_MANIFEST = ROOT / "outputs" / "smoke_core2_d2" / "manifest_counterfactual.json"

STUDENT_XL_CKPT = ROOT / "outputs" / "checkpoints" / "vox2tract_m33_student_xl" / "best.pt"
ALIGNER_CKPT = ROOT / "outputs" / "checkpoints" / "vox2align_m33_v3_robust" / "best.pt"
AREA_CKPT = ROOT / "outputs" / "checkpoints" / "tract2area_m33" / "best.pt"

OUT_ROOT = CORPUS_ROOT / "core2_strict_cache"
SMOKE_OUT = ROOT / "outputs" / "smoke_core2_d4"

SR = 16000
HOP = 320

# Physical Contract v2.0 `subphase_mask` (uint8)
BIT_CLOSURE = 1
BIT_RELEASE = 2
BIT_ASPIRATION = 4
BIT_VOICED = 8
BIT_UNCLOSED_STOP = 16
BIT_FINE_ANCHOR = 32
BIT_ALLOW_ORAL_OBS_CL = 64
BIT_PASSIVE_VELAR_DEVOICE = 128

_NASAL_BANK_SYMS = frozenset({"m", "n", "ɳ", "ɲ", "ŋ", "ɴ"})
_FORTIS_SYMS = frozenset({"p͈", "t͈", "k͈", "s͈", "ɕ͈", "tɕ͈"})


def _atomic_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.parent / f".{path.name}.{os.getpid()}.{uuid4().hex[:8]}.tmp"
    try:
        tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")
        for attempt in range(4):
            try:
                os.replace(tmp, path)
                return
            except OSError:
                if attempt == 3:
                    raise
                time.sleep(0.05)
    finally:
        if tmp.exists():
            try:
                tmp.unlink()
            except OSError:
                pass


def _atomic_torch_save(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.parent / f".{path.name}.{os.getpid()}.{uuid4().hex[:8]}.tmp"
    try:
        torch.save(obj, str(tmp))
        for attempt in range(4):
            try:
                os.replace(tmp, path)
                return
            except OSError:
                if attempt == 3:
                    raise
                time.sleep(0.05)
    finally:
        if tmp.exists():
            try:
                tmp.unlink()
            except OSError:
                pass


def _write_d4_progress(out_dir: Path, *, status: str, phase: str, done: int, total: int, extra: dict[str, Any] | None = None) -> None:
    pct = round(100.0 * done / max(1, total), 1)
    norm_status = "completed" if status == "done" else status
    payload: dict[str, Any] = {
        "updated_at": round(time.time(), 3),
        "step_id": "D4",
        "script": "prep_core2_strict_cache.py",
        "status": norm_status,
        "phase": phase,
        "shards_done": int(done),
        "shards_target": int(total),
        "items_done": int(done),
        "items_total": int(total),
        "hours_done": float(done),
        "hours_target": float(total),
        "pct": pct,
    }
    if extra:
        payload.update(extra)
    _atomic_json(out_dir / "progress.json", payload)


def build_vocab_feat35_matrix() -> tuple[np.ndarray, list[tuple[str, str]]]:
    """Build `(252, 35)` PF35 matrix via `ipa_to_phon_features_35_checked` and verify 0 collisions."""
    mat = np.zeros((VOCAB_SIZE, PHON_FEAT_DIM_35), dtype=np.float32)
    for pid, sym in enumerate(ALIGN_M33_VOCAB):
        if pid == 0 or pid == SIL_ID:
            mat[pid, 0] = 1.0 if pid == SIL_ID else 0.0
            continue
        vec, ok = ipa_to_phon_features_35_checked(sym)
        if not ok:
            raise RuntimeError(f"PF35 failed to match ALIGN_M33_VOCAB[{pid}]={sym!r}")
        mat[pid] = vec
    colls: list[tuple[str, str]] = []
    for i in range(2, VOCAB_SIZE):
        for j in range(i + 1, VOCAB_SIZE):
            if float(np.linalg.norm(mat[i] - mat[j])) < 1e-4:
                colls.append((ALIGN_M33_VOCAB[i], ALIGN_M33_VOCAB[j]))
    return mat, colls


def _normalize_ja_prompt_key(source: str, utt_id: str) -> str:
    u = re.sub(r"_c\d+$", "", str(utt_id or "").strip())
    if source == "jsut_ja":
        return re.sub(r"^jsut_ja_", "", u)
    if source == "jvs_ja":
        return re.sub(r"^jvs_ja_jvs\d+_(?:nonpara30|parallel100)_", "", u)
    return u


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


def _is_forbidden_external(source: str, spk_id: str, utt_id: str, ucla_heldout: set[str]) -> bool:
    s_low = (source or "").lower()
    sp_low = (spk_id or "").lower()
    sp_stripped = re.sub(r"^(?:ucla_voice|ucla):", "", sp_low)
    u_low = (utt_id or "").lower()
    if s_low.startswith("gtsinger") or "reference_library" in u_low:
        return True
    if any(tok in s_low or tok in u_low for tok in ("usc", "usctimit", "usc_mri", "timit_ema")):
        return True
    if sp_low in ucla_heldout or sp_stripped in ucla_heldout:
        return True
    return False


class TorchAcoustic165VTLNFrontend(nn.Module):
    """Exact GPU replica of `extract_m33_acoustic_165_np(..., alpha_pharynx, alpha_oral)`."""

    def __init__(self, device: torch.device) -> None:
        super().__init__()
        self.device = device
        self.n_fft = 1024
        self.win = 640
        self.hop = 320
        hann, _, _, _, _, _ = _get_ac165_tables(1.0, 1.0, VTLN_DEFAULT_BREAK_HZ)
        self.register_buffer("hann", torch.from_numpy(hann.copy()).to(device))
        self._table_cache: dict[tuple[float, float], tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] = {}

    def _get_gpu_tables(self, ap_q: float, ao_q: float) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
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
    def forward(
        self,
        waves: torch.Tensor,
        valid_mask: torch.Tensor,
        *,
        alpha_pharynx: float = 1.0,
        alpha_oral: float = 1.0,
    ) -> torch.Tensor:
        w32 = waves.float()
        B, L = w32.shape
        T = L // self.hop
        v_cnt = valid_mask.sum(dim=1).clamp_min(1)
        mel_fb_t, m_low, m_mid, m_sng, m_hi = self._get_gpu_tables(alpha_pharynx, alpha_oral)
        pad = self.win // 2  # 320
        if L <= pad + 160:
            x = F.pad(w32.unsqueeze(1), (pad, pad + 160), mode="replicate").squeeze(1)
        else:
            x = F.pad(w32.unsqueeze(1), (pad, pad + 160), mode="reflect").squeeze(1)
        # Match unpadded per-clip right reflection for clips shorter than L_max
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
        mel = torch.matmul(spec, mel_fb_t)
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

        def _band(m: torch.Tensor) -> torch.Tensor:
            denom = m.sum().clamp_min(1.0)
            return torch.log(((spec * m.view(1, 1, -1)).sum(dim=-1, keepdim=True) / denom) + 1e-10) / 4.0

        b_low, b_mid, b_sng, b_hi = _band(m_low), _band(m_mid), _band(m_sng), _band(m_hi)
        spec_cues = torch.cat([b_mid - b_low, b_sng - b_low, b_hi - b_low, b_hi - b_mid], dim=-1)

        vm = valid_mask.unsqueeze(-1).float()
        denom = vm.sum(dim=1, keepdim=True).clamp_min(1.0)
        mel_mean = (log_mel * vm).sum(dim=1, keepdim=True) / denom
        rel_mel = (log_mel - mel_mean) * vm
        e_flat = energy.squeeze(-1)
        e_masked = torch.where(valid_mask, e_flat, torch.full_like(e_flat, 1e9))
        e_asc, _ = torch.sort(e_masked, dim=1, descending=False)
        pos_q = 0.95 * (v_cnt - 1).clamp_min(0).float()
        lo_q = pos_q.floor().long()
        hi_q = pos_q.ceil().long()
        frac_q = (pos_q - lo_q.float()).unsqueeze(-1)
        e_ref = torch.lerp(e_asc.gather(1, lo_q.unsqueeze(1)), e_asc.gather(1, hi_q.unsqueeze(1)), frac_q).unsqueeze(-1)
        rel_energy = (energy - e_ref) * vm
        return torch.cat([rel_mel, delta * vm, rel_energy, spec_cues * vm], dim=-1)


def _classify_vocab_pf35_meta(feat35_mat: np.ndarray) -> dict[int, dict[str, Any]]:
    meta: dict[int, dict[str, Any]] = {}
    for pid in range(VOCAB_SIZE):
        f = feat35_mat[pid]
        is_sil = (pid <= SIL_ID) or (float(f[0]) >= 0.5)
        is_vowel = (not is_sil) and (float(f[1]) >= 0.5) and (float(f[2]) < 0.5)
        is_affricate = (not is_sil) and (float(f[12]) >= 0.5)
        is_stop = (not is_sil) and (float(f[10]) >= 0.45 or is_affricate)
        is_fric = (not is_sil) and (float(f[11]) >= 0.5)
        is_aspirated = (not is_sil) and (float(f[18]) >= 0.5)
        is_unreleased = (not is_sil) and (float(f[27]) >= 0.5)
        is_voiced = (not is_sil) and (float(f[17]) >= 0.5)
        is_nasal = (not is_sil) and (float(f[13]) >= 0.5)
        is_nasal_release = is_stop and (float(f[13]) > 0.1)
        is_oral_obstruent = (is_stop or is_fric) and (not is_nasal_release) and (not is_nasal)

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


def _compute_contract_v2_and_collect_bank(
    records: list[dict[str, Any]],
    areas_list: list[np.ndarray],
    stop_meta: dict[int, dict[str, Any]],
    *,
    collect_bank: bool,
    closure_cand: dict[int, list[tuple[float, np.ndarray]]],
    asp_cand: dict[int, list[tuple[float, np.ndarray]]],
    steady_cand: dict[int, list[np.ndarray]],
    steady_cand_clean: dict[int, list[np.ndarray]],
) -> dict[str, Any]:
    """Compute Physical Contract v2.0 tensors (`gamma_obs_vo`, `subphase_mask`, `phi_shunt`, `u_rel`) per clip."""
    ra_idx, asp_idx, pr_idx = IDX["RA"], IDX["ASP_G"], IDX["PR"]

    def _sigmoid(x: np.ndarray) -> np.ndarray:
        xc = np.clip(x.astype(np.float64), -30.0, 30.0)
        return 1.0 / (1.0 + np.exp(-xc))

    # First pass: reclaim post-pause stop closures + compute per-speaker A_cl_ref(s) and A_vow_ref(s)
    spk_cl_vals: dict[str, list[float]] = defaultdict(list)
    spk_vow_vals: dict[str, list[float]] = defaultdict(list)
    pre_recs: list[tuple[dict[str, Any], np.ndarray, np.ndarray]] = []

    for rec, ar6 in zip(records, areas_list):
        T = int(rec["n_frames"])
        ph = rec["phone_ids"][:T].astype(np.uint8).copy()
        m33_n = rec["m33_f16"][:T].astype(np.float32)
        pr_pa = (m33_n[:, pr_idx] + 1.0) * 800.0
        spk = str(rec.get("spk_id") or rec.get("source") or "unk")

        # Pass 1: reclaim up to 3 post-silence closure frames only when closure was tight & pressurized
        s0 = 0
        raw_runs: list[tuple[int, int, int]] = []
        for ti in range(1, T + 1):
            if ti == T or ph[ti] != ph[s0]:
                raw_runs.append((s0, ti, int(ph[s0])))
                s0 = ti
        for r_idx, (rs0, rti, pid) in enumerate(raw_runs):
            if rs0 <= 0 or r_idx == 0 or pid >= VOCAB_SIZE:
                continue
            prev_s0, prev_ti, prev_pid = raw_runs[r_idx - 1]
            if prev_pid != SIL_ID or prev_ti != rs0 or not stop_meta[pid]["is_stop"]:
                continue
            # Never erase an internal 1-frame silence pause (keeps LeftContext == SIL intact)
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

        # Gather per-speaker vowel and consonant aperture statistics
        for t in range(T):
            pid = int(ph[t])
            if pid >= VOCAB_SIZE:
                continue
            m = stop_meta[pid]
            if m["is_vowel"]:
                if len(spk_vow_vals[spk]) < 6000:
                    spk_vow_vals[spk].append(float(ar6[t, 0]))
            elif not m["is_sil"]:
                zones = m["zones"]
                ap = float(ar6[t, zones[0]]) if len(zones) == 1 else float(min(ar6[t, zones[0]], ar6[t, zones[1]]))
                if len(spk_cl_vals[spk]) < 6000:
                    spk_cl_vals[spk].append(ap)
        pre_recs.append((rec, ar6, ph))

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
    for rec, ar6, ph in pre_recs:
        T = int(rec["n_frames"])
        m33_n = rec["m33_f16"][:T].astype(np.float32)
        asp_01 = (m33_n[:, asp_idx] + 1.0) * 0.5
        pr_pa = (m33_n[:, pr_idx] + 1.0) * 800.0
        ra_phys = m33_n[:, ra_idx]
        spk = str(rec.get("spk_id") or rec.get("source") or "unk")
        a_cl_ref, a_vow_ref = spk_refs.get(spk, (0.03, 1.80))
        ln_cl = math.log(a_cl_ref + 0.01)
        ln_span = max(0.25, math.log(a_vow_ref + 0.01) - ln_cl)

        # 1. Nasality observability weight gamma_obs_vo (auto exempts voiceless nasals when RA <= 0)
        gamma_vo = _sigmoid((ra_phys - 0.12) / 0.05).astype(np.float16)

        # 2. Sub-phase & physical contract masks + Phi_shunt + u_rel
        submask = np.zeros(T, dtype=np.uint8)
        if bool(rec.get("is_fine_anchor", False)):
            submask |= BIT_FINE_ANCHOR
            fine_count += 1
        phi_shunt = np.zeros(T, dtype=np.float32)
        a_prim_all = ar6[:, 0].copy()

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
                if m["is_stop"]:
                    search_hi = max(1, span - 1) if (not m["is_unreleased"] and span > 1) else span
                    rel_min = int(np.argmin(a_p[:search_hi]))
                    a_min = float(a_p[rel_min])
                    has_true_closure = a_min <= 0.18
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
                        max_cl_len = max(1, span - (2 if (m["is_aspirated"] or m["is_affricate"]) and span >= 4 else 1))
                        cl_len = min(max_cl_len, rel_min + 1)
                        thresh_open = min(0.18, max(0.06, a_min * 2.0))
                        asp_s = asp_01[s0:ti]
                        while cl_len < max_cl_len and float(a_p[cl_len]) <= thresh_open and float(asp_s[cl_len]) < 0.16:
                            cl_len += 1
                        t_cl_end = s0 + cl_len
                        for cf_i in range(s0, t_cl_end):
                            if float(a_p[cf_i - s0]) <= 0.20 or cf_i == s0 + rel_min:
                                submask[cf_i] |= BIT_CLOSURE
                        submask[t_cl_end] |= BIT_RELEASE
                        if (m["is_aspirated"] or m["is_affricate"]) and (ti - t_cl_end) == 1:
                            submask[t_cl_end] |= BIT_ASPIRATION
                        elif (t_cl_end + 1) < ti:
                            submask[t_cl_end + 1 : ti] |= (BIT_ASPIRATION if (m["is_aspirated"] or m["is_affricate"]) else BIT_RELEASE)

                    # Allow oral obstruent closure contract ONLY when LeftContext != SIL and !nasal_release
                    if (prev_pid != SIL_ID) and (not m["is_nasal_release"]):
                        cl_core = (submask[s0:ti] & BIT_CLOSURE) != 0
                        submask[s0:ti][cl_core] |= BIT_ALLOW_ORAL_OBS_CL
                        if m["is_velar_voiced_stop"] and span >= 2:
                            half_pt = s0 + span // 2
                            submask[half_pt:ti] |= BIT_PASSIVE_VELAR_DEVOICE

                # Oral obstruent shunt potential (strictly ZERO outside oral obstruents & nasal-release)
                if m["is_oral_obstruent"]:
                    a_nas = np.maximum(ar6[s0:ti, 5].astype(np.float64), 0.0)
                    a_or = np.maximum(a_p.astype(np.float64), 0.0)
                    sig_or = _sigmoid((a_or - 0.14) / 0.03)
                    phi_shunt[s0:ti] = (a_nas / (a_nas + 0.25 * a_or + 0.08 * sig_or + 0.005)).astype(np.float32)

                # Collect clean pose-bank samples
                if collect_bank and 1 < pid < VOCAB_SIZE and span >= 2:
                    if m["is_stop"]:
                        if has_true_closure and t_cl_end > s0:
                            cl_sub = max(1, t_cl_end - s0)
                            k_best = int(np.argmin(a_p[:cl_sub]))
                            if len(closure_cand[pid]) < 1500:
                                closure_cand[pid].append((float(a_p[k_best]), m33_n[s0 + k_best].copy()))
                        if t_cl_end < ti:
                            post_sl = slice(t_cl_end - s0, span)
                            score_p = asp_01[s0:ti][post_sl] + 0.00025 * pr_pa[s0:ti][post_sl] - (
                                0.35 * np.maximum(0.0, ra_phys[s0:ti][post_sl]) if not m["is_voiced"] else 0.0
                            )
                            k_post = int(np.argmax(score_p))
                            if len(asp_cand[pid]) < 1200:
                                asp_cand[pid].append((float(asp_01[t_cl_end + k_post]), m33_n[t_cl_end + k_post].copy()))
                    else:
                        if m["is_nasal"]:
                            k_nas = int(np.argmin(a_p))
                            if len(closure_cand[pid]) < 1500:
                                closure_cand[pid].append((float(a_p[k_nas]), m33_n[s0 + k_nas].copy()))
                        mid = (s0 + ti) // 2
                        # Strictly isolate clean oral vowels & diphthongs from adj_nasal bleeding
                        is_nonnasal_oral = not m["is_nasal"]
                        if (not adj_nasal) and is_nonnasal_oral and len(steady_cand_clean[pid]) < 600:
                            steady_cand_clean[pid].append(m33_n[mid].copy())
                        if ((not m["is_vowel"]) or (not is_nonnasal_oral) or (not adj_nasal)) and len(steady_cand[pid]) < 600:
                            steady_cand[pid].append(m33_n[mid].copy())

                prev_pid = pid
                s0 = ti

        u_rel = np.clip((np.log(np.maximum(a_prim_all, 0.0) + 0.01) - ln_cl) / ln_span, -0.25, 1.50).astype(np.float16)
        rec["phone_ids"] = ph
        rec["gamma_obs_vo"] = gamma_vo
        rec["subphase_mask"] = submask
        rec["phi_shunt"] = phi_shunt.astype(np.float16)
        rec["u_rel"] = u_rel
        # Strip raw audio from contract cache to keep disk lean (~1.5 GB)
        rec.pop("wav_i16", None)

    return {"fine_anchors": fine_count, "total": len(pre_recs)}


def _build_pose_bank_v2(
    feat35_mat: np.ndarray,
    stop_meta: dict[int, dict[str, Any]],
    closure_cand: dict[int, list[tuple[float, np.ndarray]]],
    asp_cand: dict[int, list[tuple[float, np.ndarray]]],
    steady_cand: dict[int, list[np.ndarray]],
    steady_cand_clean: dict[int, list[np.ndarray]],
) -> dict[str, Any]:
    """Assemble `canonical_m33_poses_narrow_v2.json` payload with Core 2.0 hygiene rules."""
    ra_idx, asp_idx, pr_idx, dp_idx, vo_idx = IDX["RA"], IDX["ASP_G"], IDX["PR"], IDX["DP"], IDX["VO"]
    pose_bank = np.zeros((VOCAB_SIZE, 33), dtype=np.float32)
    closure_bank = np.zeros((VOCAB_SIZE, 33), dtype=np.float32)
    asp_bank = np.zeros((VOCAB_SIZE, 33), dtype=np.float32)

    all_s = [v for lst in steady_cand.values() for v in lst[:20]]
    global_med = np.median(np.stack(all_s, axis=0), axis=0).astype(np.float32) if all_s else np.zeros(33, dtype=np.float32)
    pose_bank[0] = global_med
    pose_bank[SIL_ID] = np.median(np.stack(steady_cand[SIL_ID], axis=0), axis=0) if steady_cand.get(SIL_ID) else global_med

    closure_pose_json: dict[str, list[float]] = {}
    asp_pose_json: dict[str, list[float]] = {}
    covered_real_steady = [ALIGN_M33_VOCAB[k] for k in range(2, VOCAB_SIZE) if steady_cand.get(k)]
    covered_real_closure = [ALIGN_M33_VOCAB[k] for k in range(2, VOCAB_SIZE) if closure_cand.get(k)]
    covered_real_asp = [ALIGN_M33_VOCAB[k] for k in range(2, VOCAB_SIZE) if asp_cand.get(k)]

    # Pass A: assemble empirical stop closure & aspiration banks first (before NN stop fallbacks)
    pop_stops: list[int] = []
    for pid, sym in enumerate(ALIGN_M33_VOCAB):
        if pid <= SIL_ID or not stop_meta[pid]["is_stop"]:
            continue
        m = stop_meta[pid]
        cands = closure_cand.get(pid) or []
        if cands:
            c_sorted = sorted(cands, key=lambda x: x[0])
            tight = [c for c in c_sorted if c[0] < 0.05]
            use_c = tight[: max(12, len(tight) // 2)] if len(tight) >= 12 else c_sorted[: max(1, min(len(c_sorted), max(10, len(c_sorted) // 4)))]
            c_vec = np.median(np.stack([c[1] for c in use_c], axis=0), axis=0).astype(np.float32)
            if not m["is_voiced"]:
                c_vec[ra_idx] = min(float(c_vec[ra_idx]), -0.10)
                c_vec[asp_idx] = min(float(c_vec[asp_idx]), -0.90)
                c_vec[pr_idx] = max(float(c_vec[pr_idx]), 0.12)
            elif sym == "ɡ" or (3 in m["zones"]):
                c_vec[ra_idx] = max(float(c_vec[ra_idx]), 0.3501)
            if not m["is_nasal_release"]:
                c_vec[vo_idx] = min(float(c_vec[vo_idx]), -0.875)
            if sym in _FORTIS_SYMS:
                c_vec[dp_idx] = DP_ZERO_NORM
            closure_bank[pid] = np.clip(c_vec, -1.0, 1.0)
            closure_pose_json[sym] = [round(float(x), 4) for x in closure_bank[pid]]
            pop_stops.append(pid)

        acands = asp_cand.get(pid) or []
        if acands:
            if m["is_aspirated"] or m["is_affricate"]:
                ac_sorted = sorted(acands, key=lambda x: x[0], reverse=True)
                use_a = ac_sorted[: max(1, min(len(ac_sorted), max(12, (len(ac_sorted) * 2) // 5)))]
                a_vec = np.median(np.stack([c[1] for c in use_a], axis=0), axis=0).astype(np.float32)
                a_vec[pr_idx] = max(float(a_vec[pr_idx]), 0.25)
            else:
                a_vec = np.median(np.stack([c[1] for c in acands], axis=0), axis=0).astype(np.float32)
            if not m["is_voiced"]:
                a_vec[ra_idx] = min(float(a_vec[ra_idx]), -0.10)
            if not m["is_nasal_release"]:
                a_vec[vo_idx] = min(float(a_vec[vo_idx]), -0.875)
            if sym in _FORTIS_SYMS:
                a_vec[dp_idx] = DP_ZERO_NORM
            asp_bank[pid] = np.clip(a_vec, -1.0, 1.0)
            asp_pose_json[sym] = [round(float(x), 4) for x in asp_bank[pid]]

    # Pass B: populate poses_norm (stops from asp_bank/closure_bank; non-stops from steady_cand / matched NN)
    for pid, sym in enumerate(ALIGN_M33_VOCAB):
        if pid <= SIL_ID:
            continue
        m = stop_meta[pid]
        if m["is_stop"]:
            if sym not in closure_pose_json:
                # Nearest neighbor strictly within populated stop closures matching voiced/nasal traits
                q = feat35_mat[pid]
                qn = float(np.linalg.norm(q)) + 1e-6
                best_sim = -1e9
                best_c = global_med.copy()
                for opid in pop_stops:
                    om = stop_meta[opid]
                    if om["is_nasal_release"] != m["is_nasal_release"]:
                        continue
                    bonus = (0.35 if om["is_voiced"] == m["is_voiced"] else 0.0) + (0.25 if om["zones"] == m["zones"] else 0.0)
                    o = feat35_mat[opid]
                    sim = float(np.dot(q, o) / (qn * (float(np.linalg.norm(o)) + 1e-6))) + bonus
                    if sim > best_sim:
                        best_sim = sim
                        best_c = closure_bank[opid].copy()
                if not m["is_voiced"]:
                    best_c[ra_idx] = min(float(best_c[ra_idx]), -0.10)
                    best_c[asp_idx] = min(float(best_c[asp_idx]), -0.90)
                    best_c[pr_idx] = max(float(best_c[pr_idx]), 0.12)
                elif sym == "ɡ" or (3 in m["zones"]):
                    best_c[ra_idx] = max(float(best_c[ra_idx]), 0.3501)
                if not m["is_nasal_release"]:
                    best_c[vo_idx] = min(float(best_c[vo_idx]), -0.875)
                if sym in _FORTIS_SYMS:
                    best_c[dp_idx] = DP_ZERO_NORM
                closure_bank[pid] = np.clip(best_c, -1.0, 1.0)
                closure_pose_json[sym] = [round(float(x), 4) for x in closure_bank[pid]]

            s_vec = asp_bank[pid].copy() if sym in asp_pose_json else closure_bank[pid].copy()
            if not m["is_voiced"]:
                s_vec[ra_idx] = min(float(s_vec[ra_idx]), -0.10)
            if not m["is_nasal_release"]:
                s_vec[vo_idx] = min(float(s_vec[vo_idx]), -0.875)
            if sym in _FORTIS_SYMS:
                s_vec[dp_idx] = DP_ZERO_NORM
            pose_bank[pid] = np.clip(s_vec, -1.0, 1.0)
            continue

        s_pool = steady_cand_clean.get(pid) if len(steady_cand_clean.get(pid, ())) >= 2 else steady_cand.get(pid)
        if s_pool:
            s_vec = np.clip(np.median(np.stack(s_pool, axis=0), axis=0), -1.0, 1.0).astype(np.float32)
        else:
            # PF35 cosine nearest neighbor restricted to compatible nasality class
            best_sim = -1e9
            s_vec = global_med.copy()
            q = feat35_mat[pid]
            qn = float(np.linalg.norm(q)) + 1e-6
            for opid, olst in steady_cand.items():
                if not olst or opid <= SIL_ID:
                    continue
                if bool(stop_meta[opid]["is_nasal"]) != bool(m["is_nasal"]):
                    continue
                o = feat35_mat[opid]
                sim = float(np.dot(q, o) / (qn * (float(np.linalg.norm(o)) + 1e-6)))
                if sim > best_sim:
                    best_sim = sim
                    s_vec = np.median(np.stack(olst[:60], axis=0), axis=0).astype(np.float32)

        # Nasals [m,n,ɳ,ɲ,ŋ,ɴ]: oral dimensions collected strictly from < 0.05 cm^2 closure bank
        if m["is_nasal_bank"] and closure_cand.get(pid):
            nc_sorted = sorted(closure_cand[pid], key=lambda x: x[0])
            ntight = [c for c in nc_sorted if c[0] < 0.05]
            n_take = ntight[: max(8, len(ntight) // 2)] if len(ntight) >= 8 else nc_sorted[: max(1, min(len(nc_sorted), 16))]
            n_cl = np.median(np.stack([c[1] for c in n_take], axis=0), axis=0).astype(np.float32)
            for oi in range(20):
                if oi not in (6, 7):  # keep nasal VS and VO while enforcing tight oral seal
                    s_vec[oi] = n_cl[oi]

        if not m["is_voiced"]:
            s_vec[ra_idx] = min(float(s_vec[ra_idx]), -0.10)
        if m["is_nasal"] or float(feat35_mat[pid, 13]) >= 0.5:
            s_vec[vo_idx] = max(float(s_vec[vo_idx]), -0.65)
        elif float(feat35_mat[pid, 13]) < 0.25:
            s_vec[vo_idx] = min(float(s_vec[vo_idx]), -0.875)
        if sym in _FORTIS_SYMS:
            s_vec[dp_idx] = DP_ZERO_NORM  # Physical DP == 0.0 (-1.0 norm) mandatory non-creaky fortis separation
        pose_bank[pid] = np.clip(s_vec, -1.0, 1.0)

    # Ensure `closure_poses_norm['ɡ'].RA >= +0.35` invariant holds unconditionally
    g_pid = ALIGN_M33_VOCAB.index("ɡ")
    assert float(closure_bank[g_pid, ra_idx]) >= 0.35, f"closure['ɡ'].RA={closure_bank[g_pid, ra_idx]} < 0.35"

    pose_json = {sym: [round(float(x), 4) for x in pose_bank[pid]] for pid, sym in enumerate(ALIGN_M33_VOCAB)}
    return {
        "schema": "core2_canonical_poses_v2",
        "names_33": list(M33_NAMES),
        "vocab_size": VOCAB_SIZE,
        "pf_dim": PHON_FEAT_DIM_35,
        "pf_names": list(PHON_FEAT_NAMES_35),
        "covered_by_real_teacher": len(covered_real_steady),
        "covered_real_steady": covered_real_steady,
        "covered_real_closure": covered_real_closure,
        "covered_real_asp": covered_real_asp,
        "covered_closure_poses": len(closure_pose_json),
        "covered_aspiration_poses": len(asp_pose_json),
        "poses_norm": pose_json,
        "closure_poses_norm": closure_pose_json,
        "aspiration_poses_norm": asp_pose_json,
        "feat35_vocab": feat35_mat.round(5).tolist(),
    }


@torch.inference_mode()
def _run_gpu_student_and_areas(
    records: list[dict[str, Any]],
    ac_fe: TorchAcoustic165VTLNFrontend,
    student: BrowserLightM33Student,
    area_proxy: Tract2AreaProxyM33,
    aligner: Vox2AlignM33 | None,
    device: torch.device,
    out_dir: Path,
    split_lbl: str,
    *,
    verify_vtln_parity: bool = False,
) -> tuple[list[dict[str, Any]], list[np.ndarray], dict[str, dict[str, int]], float]:
    """Run dual-slope VTLN Student XL + Tier-2 Aligner QC + Tract2AreaProxy v2 on GPU."""
    inv_s = np.float32(1.0 / 32767.0)
    inv_f0 = np.float32(1.0 / 16.0)
    qc_stats: dict[str, dict[str, int]] = defaultdict(lambda: {"seen": 0, "kept": 0})
    max_vtln_mae = 0.0

    # Assign dual-slope Fitch-Giedd VTLN bucket `(ap_q, ao_q)` to each clip
    buckets: dict[tuple[float, float], list[dict[str, Any]]] = defaultdict(list)
    for r in records:
        T = int(r["n_frames"])
        fq = r["f0_q16"][:T].astype(np.float32) * inv_f0
        v = fq > 19.0
        vt = estimate_fitch_giedd_vtln_np(fq, v, mode="auto")
        key = (round(float(vt["alpha_pharynx"]), 2), round(float(vt["alpha_oral"]), 2))
        r["_ap_ao"] = key
        buckets[key].append(r)

    kept_recs: list[dict[str, Any]] = []
    kept_areas: list[np.ndarray] = []
    done = 0
    total = len(records)

    for (ap_q, ao_q), grp in buckets.items():
        grp_sorted = sorted(grp, key=lambda x: int(x["n_frames"]))
        batches: list[list[dict[str, Any]]] = []
        cur: list[dict[str, Any]] = []
        for r in grp_sorted:
            T = int(r["n_frames"])
            if cur and (len(cur) >= 24 or (T - int(cur[0]["n_frames"])) > 8 or (len(cur) + 1) * T > 3200):
                batches.append(cur)
                cur = []
            cur.append(r)
        if cur:
            batches.append(cur)

        for b in batches:
            B = len(b)
            T_max = max(int(r["n_frames"]) for r in b)
            w_pad = np.zeros((B, T_max * HOP), dtype=np.float32)
            f0_pad = np.zeros((B, T_max), dtype=np.float32)
            vf_pad = np.zeros((B, T_max), dtype=bool)
            vm_pad = np.zeros((B, T_max), dtype=bool)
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

            ac = ac_fe(wt, vm, alpha_pharynx=ap_q, alpha_oral=ao_q)
            pc = compute_pitch_cues_torch(wt, ft, vt)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                m33_n, _ = student(ac, pc, vm)
                az6, _ = area_proxy(m33_n[:, :, :20])

            if verify_vtln_parity and B > 0:
                for chk_i in sorted({0, B - 1}):
                    Ti = int(b[chk_i]["n_frames"])
                    wi = w_pad[chk_i, : Ti * HOP]
                    ac_cpu = extract_m33_acoustic_165_np(wi, alpha_pharynx=ap_q, alpha_oral=ao_q)[0, :Ti]
                    ac_gpu = ac[chk_i, :Ti].float().cpu().numpy()
                    max_vtln_mae = max(max_vtln_mae, float(np.mean(np.abs(ac_cpu - ac_gpu))))

            # Tier-2 Aligner QC (aishell3_mfa_narrow, expresso, librispeech)
            t2_top1_np = t2_top2_np = t2_gtp_np = None
            has_t2 = aligner is not None and any(int(r.get("tier", 1)) == 2 for r in b)
            if has_t2:
                ac_al = ac_fe(wt, vm, alpha_pharynx=1.0, alpha_oral=1.0) if (abs(ap_q - 1.0) > 1e-4 or abs(ao_q - 1.0) > 1e-4) else ac
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    lt = torch.tensor([int(r["lang_id"]) for r in b], device=device, dtype=torch.long)
                    a_out = aligner(ac_al, pc, lt, vm)
                    probs = torch.softmax(a_out["phone_frame"].float(), dim=-1)
                    top2_idx = torch.topk(probs, k=2, dim=-1).indices
                    gt_pad = np.zeros((B, T_max), dtype=np.int64)
                    for bi, r in enumerate(b):
                        if int(r.get("tier", 1)) == 2:
                            T = int(r["n_frames"])
                            gt_pad[bi, :T] = np.clip(r["phone_ids"][:T].astype(np.int64), 0, VOCAB_SIZE - 1)
                    gt_t = torch.from_numpy(gt_pad).to(device, non_blocking=True)
                    t2_top1_np = (top2_idx[:, :, 0] == gt_t).cpu().numpy()
                    t2_top2_np = ((top2_idx[:, :, 0] == gt_t) | (top2_idx[:, :, 1] == gt_t)).cpu().numpy()
                    t2_gtp_np = probs.gather(-1, gt_t.unsqueeze(-1)).squeeze(-1).cpu().numpy()

            m33_np = np.clip(m33_n.float().cpu().numpy(), -1.0, 1.0)
            ar6_np = az6.float().clamp_min(0.0).cpu().numpy()
            del wt, ft, vt, vm, ac, pc, m33_n, az6

            for bi, r in enumerate(b):
                T = int(r["n_frames"])
                src = str(r.get("source", "unknown"))
                qc_stats[src]["seen"] += 1
                ph_i = r["phone_ids"][:T].astype(np.uint8)
                tier = int(r.get("tier", 1))
                if tier == 2:
                    ns = ph_i != SIL_ID
                    if int(ns.sum()) < 16 or t2_top1_np is None:
                        r.pop("wav_i16", None)
                        continue
                    top1 = float(t2_top1_np[bi, :T][ns].mean())
                    top2 = float(t2_top2_np[bi, :T][ns].mean())
                    gtp = float(t2_gtp_np[bi, :T][ns].mean())
                    ok = (top1 >= 0.75 and top2 >= 0.86 and gtp >= 0.60) if src == "aishell3_mfa_narrow" else (top1 >= 0.78 and top2 >= 0.88 and gtp >= 0.65)
                    if not ok:
                        r.pop("wav_i16", None)
                        continue
                qc_stats[src]["kept"] += 1
                r["m33_f16"] = m33_np[bi, :T].astype(np.float16)
                r["vtln_ap_ao"] = r.pop("_ap_ao")
                r.pop("wav_i16", None)
                kept_recs.append(r)
                kept_areas.append(ar6_np[bi, :T].astype(np.float32))
            done += B
            if done % 3000 < B or done == total:
                _write_d4_progress(out_dir, status="running", phase=f"gpu_tag_{split_lbl}", done=done, total=total)
    return kept_recs, kept_areas, qc_stats, max_vtln_mae


def _load_d2_anchors_and_areas(
    d2_manifest_path: Path,
    area_proxy: Tract2AreaProxyM33,
    device: torch.device,
) -> tuple[list[dict[str, Any]], list[np.ndarray], list[dict[str, Any]], list[np.ndarray]]:
    """Convert Step D2 counterfactual pairs into normalized M33 + Tract2AreaProxy tensors."""
    if not d2_manifest_path.is_file():
        raise FileNotFoundError(f"Missing Step D2 manifest: {d2_manifest_path}")
    man = json.loads(d2_manifest_path.read_text(encoding="utf-8"))
    tr_recs: list[dict[str, Any]] = []
    va_recs: list[dict[str, Any]] = []
    tr_m20: list[np.ndarray] = []
    va_m20: list[np.ndarray] = []

    for sh in man.get("shards", []):
        zpath = Path(sh["path"])
        if not zpath.is_file():
            continue
        sh_sp = str(sh.get("split", "train")).lower()
        if sh_sp == "test":
            continue
        sp = "val" if sh_sp in ("dev", "val") else "train"
        with np.load(zpath) as z:
            m33_all = normalize_m33(z["m33"]).astype(np.float16)
            f0_all = z["f0_hz"].astype(np.float32)
            vf_all = z["valid_f0"].astype(bool)
            ids_all = z["phone_ids_50"].astype(np.uint8)
            tags_all = z["tags"]
            gid_all = z["pair_group_id"]
            fam_all = z["family_id"]
            anat_all = z["anatomy_meta"].astype(np.float32)
            fortis_all = z["is_fortis_spillover"].astype(bool) if "is_fortis_spillover" in z else np.zeros(m33_all.shape[:2], dtype=bool)
        sh_idx = int(sh["index"])
        for i in range(len(m33_all)):
            T = int(m33_all.shape[1])
            fq = np.clip(np.round(np.where(vf_all[i], f0_all[i], 0.0) * 16.0), 0, 32000).astype(np.int16)
            rec = {
                "utt_id": f"d2_s{sh_idx:06d}_c{i:02d}_{str(tags_all[i])}",
                "source": "d2_counterfactual",
                "tier": 1,
                "split": sp,
                "spk_id": f"d2_anat_{sh_idx:06d}",
                "lang_id": 0,
                "n_frames": T,
                "phone_ids": ids_all[i],
                "f0_q16": fq,
                "m33_f16": m33_all[i],
                "is_fine_anchor": True,
                "is_fortis_spillover": fortis_all[i],
                "shard_path": str(zpath),
                "clip_idx": int(i),
                "pair_group_id": int(gid_all[i]),
                "family_id": int(fam_all[i]),
                "anatomy_meta": anat_all[i],
            }
            if sp == "train":
                tr_recs.append(rec)
                tr_m20.append(m33_all[i, :, :20].astype(np.float32))
            else:
                va_recs.append(rec)
                va_m20.append(m33_all[i, :, :20].astype(np.float32))

    @torch.inference_mode()
    def _eval_ar(m20_list: list[np.ndarray]) -> list[np.ndarray]:
        out: list[np.ndarray] = []
        bs = 256
        for i in range(0, len(m20_list), bs):
            bx = torch.from_numpy(np.stack(m20_list[i : i + bs], axis=0)).to(device)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                az6, _ = area_proxy(bx)
            ar_np = az6.float().clamp_min(0.0).cpu().numpy()
            out.extend([ar_np[j] for j in range(len(ar_np))])
        return out

    tr_areas = _eval_ar(tr_m20) if tr_m20 else []
    va_areas = _eval_ar(va_m20) if va_m20 else []
    return tr_recs, tr_areas, va_recs, va_areas


def _load_filtered_real_candidates(
    align_manifest: Path,
    *,
    smoke: bool,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    man = json.loads(align_manifest.read_text(encoding="utf-8"))
    ucla_heldout = _load_ucla_heldout_speakers()

    # Pass 1: gather ALL `jsut_ja` normalized prompt keys so overlapping `jvs_ja` prompts are zero-leaked
    jsut_prompts: set[str] = set()
    for sp in ("train", "val"):
        for sh in man["shards"].get(sp, []):
            if "jsut_ja" not in sh.get("sources", []):
                continue
            recs = torch.load(sh["path"], map_location="cpu", weights_only=False)
            for r in recs:
                if str(r.get("source", "")) == "jsut_ja":
                    jsut_prompts.add(_normalize_ja_prompt_key("jsut_ja", str(r.get("utt_id", ""))))

    source_train_caps = {
        "user_ref_ipa": 300,
        "timit": 5000,
        "expresso": 6500,
        "librispeech": 5000,
        "aishell3_mfa_narrow": 6500,
        "webedit": 3800,
        "ong_iong": 6000,
        "jsut_ja": 5856,
        "jvs_ja": 16000,
        "seoul_ko": 14000,
        "arabic_ar": 2800,
        "persian_fa": 1940,
        "ucla_voice": 3595,
        "doreco": 5500,
        "voxangeles": 1367,
    }
    source_val_caps = {
        "timit": 400, "expresso": 300, "aishell3_mfa_narrow": 300, "webedit": 150, "ong_iong": 120,
        "jvs_ja": 400, "seoul_ko": 400, "arabic_ar": 150, "persian_fa": 100,
        "doreco": 300, "voxangeles": 100,
    }
    if smoke:
        source_train_caps = {k: 48 for k in source_train_caps}
        source_val_caps = {k: 16 for k in source_val_caps}

    TIER1_SRC = {"timit", "webedit", "ong_iong", "jsut_ja", "jvs_ja", "seoul_ko", "arabic_ar", "persian_fa", "doreco", "voxangeles", "ucla_voice"}
    TIER2_SRC = {"aishell3_mfa_narrow", "expresso", "librispeech"}
    SHORT_OK = {"ucla_voice", "webedit", "ong_iong"}
    KOREAN_HELDOUT = {"seoul:s37", "seoul:s38", "seoul:s39", "seoul:s40", "s37", "s38", "s39", "s40"}

    selected: dict[str, list[dict[str, Any]]] = {"train": [], "val": []}
    got_src: dict[str, dict[str, int]] = {"train": defaultdict(int), "val": defaultdict(int)}
    audit = {
        "jsut_unique_prompts": len(jsut_prompts),
        "jvs_overlap_dropped": 0,
        "ko_s37_40_train_blocked": 0,
        "forbidden_ext_blocked": 0,
        "train_ko_s37_40_hits": 0,
        "jsut_jvs_overlap_after_filter": 0,
    }
    seen_uids: set[str] = set()
    kept_jsut_p: set[str] = set()
    kept_jvs_p: set[str] = set()

    # Load strict pulmonic user_ref_ipa if available
    if STRICT_REF_JSONL.is_file():
        sw_f0 = _load_swift_f0_cls()(fmin=46.875, fmax=1200.0)
        vocab_nfc_to_id = {unicodedata.normalize("NFC", sym): idx for idx, sym in enumerate(ALIGN_M33_VOCAB) if idx > SIL_ID}
        with gzip.open(STRICT_REF_JSONL, "rt", encoding="utf-8") as fh:
            for line in fh:
                if got_src["train"]["user_ref_ipa"] >= source_train_caps["user_ref_ipa"]:
                    break
                if not line.strip():
                    continue
                rec = json.loads(line)
                uid = str(rec.get("utt_id", ""))
                wp = str(rec.get("wav_path", ""))
                segs = rec.get("segments") or []
                if not uid or uid in seen_uids or not wp or not os.path.isfile(wp) or not segs:
                    continue
                if _is_forbidden_external("user_ref_ipa", "", wp + "_" + uid, ucla_heldout):
                    audit["forbidden_ext_blocked"] += 1
                    continue
                try:
                    arr, sr = sf.read(wp, dtype="float32", always_2d=False)
                except Exception:
                    continue
                x = arr[:, 0] if np.asarray(arr).ndim == 2 else np.asarray(arr, dtype=np.float32)
                if x.size < 1600 or not np.all(np.isfinite(x)):
                    continue
                if int(sr) != SR:
                    g = gcd(int(sr), SR)
                    x = resample_poly(x, SR // g, int(sr) // g).astype(np.float32)
                n_f = len(x) // HOP
                if n_f < 16 or n_f > 320:
                    continue
                x = x[: n_f * HOP]
                if float(np.sqrt(np.mean(x * x) + 1e-12)) < 0.0025:
                    continue
                pk = float(np.max(np.abs(x))) + 1e-6
                xn = np.clip((x / pk) * 0.89, -0.99, 0.99).astype(np.float32)
                hz, v = sw_f0.extract_50hz(xn, num_frames=n_f)
                pids = np.full(n_f, SIL_ID, dtype=np.uint8)
                for seg in segs:
                    a = max(0, min(n_f, int(round(float(seg.get("start_sec", 0.0)) * 50.0))))
                    b = max(a, min(n_f, int(round(float(seg.get("end_sec", 0.0)) * 50.0))))
                    if b <= a:
                        continue
                    vid = seg.get("vocab_id")
                    if seg.get("is_sil") or not str(seg.get("ipa", "")).strip():
                        pids[a:b] = SIL_ID
                    elif vid is not None and 0 < int(vid) < VOCAB_SIZE:
                        pids[a:b] = int(vid)
                    else:
                        raw_n = unicodedata.normalize("NFC", str(seg.get("ipa", "")).strip())
                        pids[a:b] = vocab_nfc_to_id.get(raw_n, OOV_REF_PID)
                seen_uids.add(uid)
                selected["train"].append({
                    "utt_id": uid,
                    "source": "user_ref_ipa",
                    "tier": 1,
                    "spk_id": "user_ref",
                    "lang_id": int(LANG_ZH),
                    "n_frames": int(n_f),
                    "wav_i16": np.clip(np.round(xn * 32767.0), -32767, 32767).astype(np.int16),
                    "f0_q16": np.clip(np.round(np.where(v, hz, 0.0) * 16.0), 0, 32000).astype(np.int16),
                    "phone_ids": pids,
                    "is_fine_anchor": True,
                })
                got_src["train"]["user_ref_ipa"] += 1

    # Pass 2: Shards with strict anti-leakage checks
    for sp, src_caps in (("train", source_train_caps), ("val", source_val_caps)):
        shards = list(man["shards"].get(sp, []))
        if smoke:
            # Pick shards covering zh, en, ja, ko in smoke mode
            pick_shards: list[dict[str, Any]] = []
            want_srcs = {"timit", "aishell3_mfa_narrow", "jsut_ja", "jvs_ja", "seoul_ko"}
            for sh in shards:
                if any(s in want_srcs for s in sh.get("sources", [])):
                    pick_shards.append(sh)
                    want_srcs -= set(sh.get("sources", []))
                    if not want_srcs:
                        break
            shards = pick_shards if pick_shards else shards[:4]
        else:
            rng = np.random.default_rng(20261212)
            rng.shuffle(shards)

        for sh in shards:
            if all(got_src[sp][s] >= cap for s, cap in src_caps.items()):
                break
            recs = torch.load(sh["path"], map_location="cpu", weights_only=False)
            for u in recs:
                src = str(u.get("source", ""))
                lid = int(u["lang_id"])
                spk = str(u.get("spk_id", ""))
                uid = str(u.get("utt_id", ""))
                if lid in (LANG_SING_ZH, LANG_SING_EN) or (src not in TIER1_SRC and src not in TIER2_SRC):
                    continue
                if _is_forbidden_external(src, spk, uid, ucla_heldout):
                    audit["forbidden_ext_blocked"] += 1
                    continue
                if src == "seoul_ko" and sp == "train" and spk.lower() in KOREAN_HELDOUT:
                    audit["ko_s37_40_train_blocked"] += 1
                    continue
                if src == "jvs_ja":
                    pk = _normalize_ja_prompt_key("jvs_ja", uid)
                    if pk in jsut_prompts:
                        audit["jvs_overlap_dropped"] += 1
                        continue
                    kept_jvs_p.add(pk)
                elif src == "jsut_ja":
                    kept_jsut_p.add(_normalize_ja_prompt_key("jsut_ja", uid))

                if got_src[sp][src] >= src_caps.get(src, 0):
                    continue
                T = int(u["n_frames"])
                min_t = 16 if src in SHORT_OK else 35
                if T < min_t or T > 320 or not uid or uid in seen_uids:
                    continue
                is_t2 = src in TIER2_SRC
                if is_t2 and not _passes_tier2_duration_gate(u["phone_ids"][:T].astype(np.uint8)):
                    continue
                seen_uids.add(uid)
                selected[sp].append({
                    "utt_id": uid,
                    "source": src,
                    "tier": 2 if is_t2 else 1,
                    "spk_id": spk,
                    "lang_id": lid,
                    "n_frames": T,
                    "wav_i16": u["wav_i16"],
                    "f0_q16": u["f0_q16"][:T],
                    "phone_ids": u["phone_ids"][:T].astype(np.uint8),
                    "is_fine_anchor": (src in ("timit", "user_ref_ipa")),
                })
                got_src[sp][src] += 1

    audit["jsut_jvs_overlap_after_filter"] = len(kept_jsut_p & kept_jvs_p)
    audit["train_ko_s37_40_hits"] = sum(
        1
        for r in selected["train"]
        if str(r.get("source", "")) == "seoul_ko" and str(r.get("spk_id", "")).lower() in KOREAN_HELDOUT
    )
    audit["train_sources"] = dict(got_src["train"])
    audit["val_sources"] = dict(got_src["val"])
    return selected["train"], selected["val"], audit


def _load_frozen_models(device: torch.device) -> tuple[BrowserLightM33Student, Tract2AreaProxyM33, Vox2AlignM33 | None]:
    student = BrowserLightM33Student(hidden=224, blocks=8, heads=4, conv_k=31, dropout=0.0).to(device).eval()
    s_ck = torch.load(str(STUDENT_XL_CKPT), map_location="cpu", weights_only=False)
    student.load_state_dict(s_ck.get("model", s_ck), strict=True)
    student.requires_grad_(False)

    area_proxy = Tract2AreaProxyM33().to(device).eval()
    a_ck = torch.load(str(AREA_CKPT), map_location="cpu", weights_only=False)
    area_proxy.load_state_dict(a_ck.get("model", a_ck), strict=True)
    area_proxy.requires_grad_(False)

    aligner = None
    if ALIGNER_CKPT.is_file():
        aligner = Vox2AlignM33(vocab_size=VOCAB_SIZE, hidden=256).to(device).eval()
        al_ck = torch.load(str(ALIGNER_CKPT), map_location="cpu", weights_only=False)
        aligner.load_state_dict(al_ck.get("model", al_ck), strict=True)
        aligner.requires_grad_(False)
    return student, area_proxy, aligner


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--real-only", action="store_true")
    parser.add_argument("--merge-d2", action="store_true")
    parser.add_argument("--out-dir", type=Path, default=OUT_ROOT)
    parser.add_argument("--d2-manifest", type=Path, default=None)
    args = parser.parse_args()

    out_dir = SMOKE_OUT if (args.smoke and Path(args.out_dir) == OUT_ROOT) else Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    d2_manifest = Path(args.d2_manifest) if args.d2_manifest else (D2_SMOKE_MANIFEST if args.smoke else D2_DEFAULT_MANIFEST)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    t0 = time.perf_counter()
    feat35_mat, colls35 = build_vocab_feat35_matrix()
    if colls35:
        raise RuntimeError(f"PF35 must have 0 collisions across 252 ALIGN_M33_VOCAB, got: {colls35}")
    stop_meta = _classify_vocab_pf35_meta(feat35_mat)

    area_proxy = Tract2AreaProxyM33().to(device).eval()
    a_ck = torch.load(str(AREA_CKPT), map_location="cpu", weights_only=False)
    area_proxy.load_state_dict(a_ck.get("model", a_ck), strict=True)
    area_proxy.requires_grad_(False)

    real_cache_path = out_dir / "core2_real_contract_cache.pt"
    d2_cache_path = out_dir / "core2_d2_anchors_cache.pt"
    poses_v2_path = out_dir / "canonical_m33_poses_narrow_v2.json"
    poses_v2_real_path = out_dir / "canonical_m33_poses_narrow_v2.real.json"

    if not args.merge_d2:
        student, _, aligner = _load_frozen_models(device)
        ac_fe = TorchAcoustic165VTLNFrontend(device)
        _write_d4_progress(out_dir, status="running", phase="load_real_candidates", done=0, total=1)
        tr_cand, va_cand, leak_audit = _load_filtered_real_candidates(ALIGN_MANIFEST, smoke=args.smoke)
        tr_real, tr_areas, qc_tr, vtln_mae_tr = _run_gpu_student_and_areas(
            tr_cand, ac_fe, student, area_proxy, aligner, device, out_dir, "train", verify_vtln_parity=args.smoke,
        )
        del tr_cand
        va_real, va_areas, qc_va, vtln_mae_va = _run_gpu_student_and_areas(
            va_cand, ac_fe, student, area_proxy, aligner, device, out_dir, "val", verify_vtln_parity=args.smoke,
        )
        del va_cand, student, aligner, ac_fe
        vtln_mae = max(vtln_mae_tr, vtln_mae_va)
        if args.smoke and vtln_mae > 5e-4:
            raise RuntimeError(f"GPU vs CPU VTLN acoustic parity exceeded 5e-4 MAE: {vtln_mae:.6f}")

        cl_cand: dict[int, list[tuple[float, np.ndarray]]] = defaultdict(list)
        as_cand: dict[int, list[tuple[float, np.ndarray]]] = defaultdict(list)
        st_cand: dict[int, list[np.ndarray]] = defaultdict(list)
        st_clean: dict[int, list[np.ndarray]] = defaultdict(list)

        st_tr = _compute_contract_v2_and_collect_bank(
            tr_real, tr_areas, stop_meta, collect_bank=True,
            closure_cand=cl_cand, asp_cand=as_cand, steady_cand=st_cand, steady_cand_clean=st_clean,
        )
        st_va = _compute_contract_v2_and_collect_bank(
            va_real, va_areas, stop_meta, collect_bank=False,
            closure_cand=cl_cand, asp_cand=as_cand, steady_cand=st_cand, steady_cand_clean=st_clean,
        )
        del tr_areas, va_areas
        pose_v2 = _build_pose_bank_v2(feat35_mat, stop_meta, cl_cand, as_cand, st_cand, st_clean)
        _atomic_json(poses_v2_real_path, pose_v2)
        _atomic_json(poses_v2_path, pose_v2)
        _atomic_json(out_dir / "leakage_audit.json", {
            **leak_audit,
            "qc_train": qc_tr,
            "qc_val": qc_va,
            "vtln_gpu_cpu_mae": round(vtln_mae, 7),
            "pf35_collisions": len(colls35),
        })
        _atomic_torch_save(real_cache_path, {
            "version": "core2_real_contract_v2",
            "pf35_vocab": feat35_mat,
            "train": tr_real,
            "val": va_real,
            "stats": {"train": st_tr, "val": st_va},
        })
    else:
        leak_audit = json.loads((out_dir / "leakage_audit.json").read_text(encoding="utf-8"))
        rc = torch.load(str(real_cache_path), map_location="cpu", weights_only=False)
        tr_real, va_real = rc["train"], rc["val"]
        st_tr, st_va = rc["stats"]["train"], rc["stats"]["val"]
        vtln_mae = float(leak_audit.get("vtln_gpu_cpu_mae", 0.0))

    ref_dyn_out = out_dir / "ref_dynamic_m33_bank.json"
    if REF_DYN_BANK_SRC.is_file() and not ref_dyn_out.is_file():
        shutil.copy2(REF_DYN_BANK_SRC, ref_dyn_out)

    d2_tr_cnt = d2_va_cnt = 0
    if not args.real_only:
        _write_d4_progress(out_dir, status="running", phase="merge_d2_anchors", done=1, total=2)
        d2_tr, d2_tr_ar, d2_va, d2_va_ar = _load_d2_anchors_and_areas(d2_manifest, area_proxy, device)
        cl_d2: dict[int, list[tuple[float, np.ndarray]]] = defaultdict(list)
        as_d2: dict[int, list[tuple[float, np.ndarray]]] = defaultdict(list)
        sd_d2: dict[int, list[np.ndarray]] = defaultdict(list)
        sc_d2: dict[int, list[np.ndarray]] = defaultdict(list)
        _compute_contract_v2_and_collect_bank(
            d2_tr, d2_tr_ar, stop_meta, collect_bank=True,
            closure_cand=cl_d2, asp_cand=as_d2, steady_cand=sd_d2, steady_cand_clean=sc_d2,
        )
        _compute_contract_v2_and_collect_bank(
            d2_va, d2_va_ar, stop_meta, collect_bank=False,
            closure_cand=cl_d2, asp_cand=as_d2, steady_cand=sd_d2, steady_cand_clean=sc_d2,
        )
        # Idempotent merge from immutable real baseline (.real.json)
        base_pose_path = poses_v2_real_path if poses_v2_real_path.is_file() else poses_v2_path
        if base_pose_path.is_file():
            pose_v2 = json.loads(base_pose_path.read_text(encoding="utf-8"))
            if not poses_v2_real_path.is_file():
                _atomic_json(poses_v2_real_path, pose_v2)
            ra_idx, dp_idx, vo_idx = IDX["RA"], IDX["DP"], IDX["VO"]
            poses_dict = pose_v2.setdefault("poses_norm", {})
            cl_dict = pose_v2.setdefault("closure_poses_norm", {})
            asp_dict = pose_v2.setdefault("aspiration_poses_norm", {})
            cov_steady = set(pose_v2.get("covered_real_steady") or ())
            cov_closure = set(pose_v2.get("covered_real_closure") or ())
            cov_asp = set(pose_v2.get("covered_real_asp") or ())
            d2_merged_syms: list[str] = []
            for pid, sym in enumerate(ALIGN_M33_VOCAB):
                if pid <= SIL_ID:
                    continue
                m = stop_meta[pid]
                updated = False
                d2_steady_pool = sc_d2.get(pid) if len(sc_d2.get(pid, ())) >= 2 else sd_d2.get(pid)
                if d2_steady_pool and not m["is_stop"]:
                    d2_med = np.clip(np.median(np.stack(d2_steady_pool, axis=0), axis=0), -1.0, 1.0).astype(np.float32)
                    if sym in _FORTIS_SYMS or sym not in cov_steady:
                        vec = d2_med
                    else:
                        cur_v = np.asarray(poses_dict[sym], dtype=np.float32)
                        vec = np.clip(0.5 * cur_v + 0.5 * d2_med, -1.0, 1.0)
                    if not m["is_voiced"]:
                        vec[ra_idx] = min(float(vec[ra_idx]), -0.10)
                    if m["is_nasal"] or float(feat35_mat[pid, 13]) >= 0.5:
                        vec[vo_idx] = max(float(vec[vo_idx]), -0.65)
                    elif float(feat35_mat[pid, 13]) < 0.25:
                        vec[vo_idx] = min(float(vec[vo_idx]), -0.875)
                    if sym in _FORTIS_SYMS:
                        vec[dp_idx] = DP_ZERO_NORM
                    poses_dict[sym] = [round(float(x), 4) for x in vec]
                    updated = True
                if cl_d2.get(pid) and (m["is_stop"] or m["is_nasal_bank"]):
                    c_sorted = sorted(cl_d2[pid], key=lambda x: x[0])
                    tight = [c for c in c_sorted if c[0] < 0.05]
                    use_c = tight[: max(8, len(tight) // 2)] if len(tight) >= 8 else c_sorted[: max(1, min(len(c_sorted), 16))]
                    d2_c = np.clip(np.median(np.stack([c[1] for c in use_c], axis=0), axis=0), -1.0, 1.0).astype(np.float32)
                    if m["is_nasal_bank"]:
                        cur_n = np.asarray(poses_dict[sym], dtype=np.float32)
                        for oi in range(20):
                            if oi not in (6, 7):
                                cur_n[oi] = d2_c[oi]
                        poses_dict[sym] = [round(float(x), 4) for x in cur_n]
                        updated = True
                    elif m["is_stop"]:
                        if sym not in cov_closure or sym in _FORTIS_SYMS:
                            c_out = d2_c
                        else:
                            c_out = np.clip(0.5 * np.asarray(cl_dict[sym], dtype=np.float32) + 0.5 * d2_c, -1.0, 1.0)
                        if sym == "ɡ" or (3 in m["zones"] and m["is_voiced"]):
                            c_out[ra_idx] = max(float(c_out[ra_idx]), 0.3501)
                        elif not m["is_voiced"]:
                            c_out[ra_idx] = min(float(c_out[ra_idx]), -0.10)
                        if not m["is_nasal_release"]:
                            c_out[vo_idx] = min(float(c_out[vo_idx]), -0.875)
                        if sym in _FORTIS_SYMS:
                            c_out[dp_idx] = DP_ZERO_NORM
                        cl_dict[sym] = [round(float(x), 4) for x in c_out]
                        updated = True
                if as_d2.get(pid) and m["is_stop"]:
                    d2_a = np.clip(np.median(np.stack([c[1] for c in as_d2[pid]], axis=0), axis=0), -1.0, 1.0).astype(np.float32)
                    if sym not in cov_asp or sym in _FORTIS_SYMS:
                        a_out = d2_a
                    else:
                        a_out = np.clip(0.5 * np.asarray(asp_dict[sym], dtype=np.float32) + 0.5 * d2_a, -1.0, 1.0)
                    if not m["is_voiced"]:
                        a_out[ra_idx] = min(float(a_out[ra_idx]), -0.10)
                    if not m["is_nasal_release"]:
                        a_out[vo_idx] = min(float(a_out[vo_idx]), -0.875)
                    if sym in _FORTIS_SYMS:
                        a_out[dp_idx] = DP_ZERO_NORM
                    asp_dict[sym] = [round(float(x), 4) for x in a_out]
                    updated = True
                if m["is_stop"] and updated:
                    # Keep poses_dict synchronized with updated stop asp/closure poses
                    base_stop = asp_dict.get(sym) if (as_d2.get(pid) or sym in cov_asp) else cl_dict.get(sym)
                    if base_stop is not None:
                        p_out = np.asarray(base_stop, dtype=np.float32).copy()
                        if not m["is_voiced"]:
                            p_out[ra_idx] = min(float(p_out[ra_idx]), -0.10)
                        if not m["is_nasal_release"]:
                            p_out[vo_idx] = min(float(p_out[vo_idx]), -0.875)
                        if sym in _FORTIS_SYMS:
                            p_out[dp_idx] = DP_ZERO_NORM
                        poses_dict[sym] = [round(float(x), 4) for x in p_out]
                if updated:
                    d2_merged_syms.append(sym)
            pose_v2["d2_merged_symbols"] = d2_merged_syms
            pose_v2["covered_closure_poses"] = len(cl_dict)
            pose_v2["covered_aspiration_poses"] = len(asp_dict)
            _atomic_json(poses_v2_path, pose_v2)

        d2_tr_cnt, d2_va_cnt = len(d2_tr), len(d2_va)
        _atomic_torch_save(d2_cache_path, {
            "version": "core2_d2_anchors_v2",
            "train": d2_tr,
            "val": d2_va,
        })

    tot_tr = len(tr_real) + d2_tr_cnt
    fine_tr = int(st_tr["fine_anchors"]) + d2_tr_cnt
    fine_ratio = fine_tr / max(1, tot_tr)
    manifest = {
        "schema_version": "core2_strict_cache_v1",
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "real_only": bool(args.real_only),
        "device": str(device),
        "pf35_collisions": 0,
        "vtln_gpu_cpu_mae": round(vtln_mae, 7),
        "real_train": len(tr_real),
        "real_val": len(va_real),
        "d2_train": d2_tr_cnt,
        "d2_val": d2_va_cnt,
        "total_train": tot_tr,
        "fine_anchors_train": fine_tr,
        "fine_anchor_ratio": round(fine_ratio, 4),
        "leakage_audit": leak_audit,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "files": {
            "poses_v2": str(out_dir / "canonical_m33_poses_narrow_v2.json"),
            "ref_dynamic_bank": str(ref_dyn_out) if ref_dyn_out.is_file() else None,
            "leakage_audit": str(out_dir / "leakage_audit.json"),
            "real_cache": str(real_cache_path),
            "d2_cache": str(d2_cache_path) if d2_cache_path.is_file() else None,
        },
    }
    _atomic_json(out_dir / "manifest_core2_strict_cache.json", manifest)
    _write_d4_progress(out_dir, status="done", phase="complete", done=1, total=1, extra={"fine_anchor_ratio": round(fine_ratio, 4)})
    print(json.dumps(manifest, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
