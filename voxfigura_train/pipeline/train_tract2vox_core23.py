"""Step T4_v23 (Core 2.3 Exp1): V5-Hybrid-TD-FIR 24 kHz Vocoder High-F0 Singing + ASP_G Decoupling Fine-Tuning.

Warm-starts strictly from frozen Core 2.2 `Tract2Vox-Lite V5` EMA + Discriminators
(`tract2vox_m33_24k_hybrid_v5_core22_r3/best.pt`), keeping 100% ONNX & GlottisNSF24kV5 runtime
compatibility (Route A, zero breaking changes to desktop/portable/web inference), while adding:
  1. Controlled singing re-introduction (24% Lane A: GTSinger + M4Singer/Opencpop 24 kHz; 20% Lane B: VocalSet 16 kHz)
     with strict speaker-disjoint held-out singing validation (`VAL_SING_SPKS_A/B`), high-F0 (300-680 Hz)
     bucket oversampling & high-F0 crop targeting, hard P95(F0) <= 680 Hz filter, and 75% Core 2.2
     speech/closure/VoQS anti-forgetting anchor.
  2. Chaosinger-inspired 24 kHz differentiable acoustic objectives (`core23_singing_losses.py`):
     - GT-cleanliness-adaptive dual-band inter-harmonic valley suppression (2.0-4.5 kHz & 4.5-10.0 kHz)
     - Relative-to-GT glottal tilt & singer's formant supervision (H1-H2, H1-A3)
     - One-sided low-frequency (<= 2 kHz) pitch-cycle coherence loss
     - Non-F0 M33 micro-jitter augmentation (std 0.01-0.02, zero jitter on silence/stop closures)
     - Paired single-factor ASP_G decoupling supervision (shared excitation, locked CA/RA/SKEW/tract20)
  3. Full Core 2.2 regression gate preservation (`gate_pass`) PLUS held-out singing high-F0 PVR/coherence/tilt
     and ASP_G single-slider crosstalk evaluation from Step 0 baseline through final ONNX export.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import copy
import gc
import json
import math
import os
from pathlib import Path
import queue
import random
import subprocess
import sys

# VoxFigura-Core-Training self-contained path bootstrap
from voxfigura_train.config import bootstrap_paths as _vf_bootstrap_paths
_vf_bootstrap_paths()
import threading
import time
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent
REPO_ROOT = ROOT.parents[1]
ENGINE_DIR = REPO_ROOT / "engine"
TT3_SRC_ROOT = Path(__file__).resolve().parents[1]
TT3_BUNDLE = ENGINE_DIR / "model_bundle" / "src"
KF_PKG_DIR = ENGINE_DIR / "model_bundle" / "packages" / "kf_ipa_synth"
ONNX_TOOLS = ROOT / "__unused_onnx_tools__"
M42_DIR = ROOT / "__unused_m42__"
for p_str in (
    str(ONNX_TOOLS),
    str(M42_DIR),
    str(KF_PKG_DIR),
    str(ROOT),
    str(ENGINE_DIR),
    str(TT3_SRC_ROOT) if (TT3_SRC_ROOT / "tt3" / "models.py").is_file() else str(TT3_BUNDLE),
):
    if Path(p_str).is_dir():
        while p_str in sys.path:
            sys.path.remove(p_str)
        sys.path.insert(0, p_str)

from core23_helpers import (  # noqa: E402
    CORPUS_ROOT,
    D2_ORIG_MANIFEST_PATH,
    D2_V22_MANIFEST_PATH,
    DEFAULT_C1_STUDENT_CKPT,
    DEFAULT_C1_TEACHER_CKPT,
    DEFAULT_PHON_PACK,
    DEFAULT_SPK_CKPT,
    DEFAULT_T3_CKPT,
    DEFAULT_VOC_CACHE,
    MANIFEST_PATH,
    OUTPUTS_DIR,
    PROSODY_CACHE_PATH,
    REAL_CACHE_PATH,
    SMOKE_T3_CKPT,
    TorchAcoustic165Core2Frontend,
    _BrowserStudentMasked,
    _JVS_VALA_RE,
    _KO_HELDOUT_RE,
    _T2LiveProbeCtx,
    _V22_FORBIDDEN_SUBSTRS,
    _append_jsonl_strict,
    _atomic_torch_save,
    _atomic_write_json_strict,
    _build_t3cl_hybrid_batch_core22,
    _build_voqs_morph_batch_core22,
    _collect_split_shards,
    _compute_frame_ac_peak_100hz,
    _diff_ac165_only,
    _extract_d2_stop_spans,
    _extract_sd,
    _extract_speaker_aliases,
    _forward_v5_with_exc,
    _gender_bucket_from_f0,
    _huber_pos,
    _load_ucla_heldout_speakers,
    _measure_hnr_and_peak_f0_24k,
    _read_d1_clean,
    _read_d1_smoke_wav_clips,
    _read_d2_strict_clean,
    _synth_from_heads_v5,
    _verify_lh0_and_wideband,
    assert_clean_isolation_v23 as _assert_clean_isolation,
    audit_7_phonations_demo,
    evaluate_v5_core22_val,
)
from core23_singing_losses import (  # noqa: E402
    apply_non_f0_m33_micro_jitter,
    compute_paired_asp_decouple_loss,
    interharmonic_valley_and_tilt_loss_24k,
    lf_cycle_coherence_loss_24k,
    measure_singing_highf0_metrics_24k,
)
from export_vocoder_v5_v6_onnx import export_vocoder  # noqa: E402
from m33_contract import M33_INDEX as IDX  # noqa: E402
from tract2vox_conformer_24k import (  # noqa: E402
    HOP_16K,
    HOP_24K,
    MultiPeriodDiscriminator24k,
    MultiResLinearSTFTAndEnvLoss,
    MultiResSTFTDiscriminator,
    MultiScaleMelLossBand,
    SR_16K,
    SR_24K,
    feat_match_loss,
    lowpass_16k_matched,
    lsgan_d_loss,
    lsgan_g_loss,
    resample_24k_to_16k_torch,
)
from tract2vox_hybrid_hnm_24k import ConformerHybridHNM24k  # noqa: E402
from train_m33_inverter import FrozenWavLM25, Vox2TractM33Teacher, read_shard_clips  # noqa: E402
from train_m33_stage5_student import BrowserLightM33Student  # noqa: E402
from train_tract2vox_conformer_24k import _diff_wavlm25, _extract_speaker_emb_torch  # noqa: E402
from tt3.browser_m27_models import BrowserLightSpeakerEncoder  # noqa: E402
from wide_f0_frontend import _load_swift_f0_cls, compute_pitch_cues_torch  # noqa: E402

_assert_clean_isolation()

DEFAULT_C22_CKPT = OUTPUTS_DIR / "checkpoints" / "tract2vox_m33_24k_hybrid_v5_core22_r3" / "best.pt"
DEFAULT_CKPT_DIR = OUTPUTS_DIR / "checkpoints" / "tract2vox_m33_24k_hybrid_v5_core23_exp1"
DEFAULT_METRICS_PATH = OUTPUTS_DIR / "metrics" / "tract2vox_core23_exp1.jsonl"

_SING_TOKENS: frozenset[str] = frozenset({"gtsinger", "m4singer", "m4_opencpop", "opencpop", "vocalset"})
_V23_FORBIDDEN_SUBSTRS: tuple[str, ...] = tuple(tok for tok in _V22_FORBIDDEN_SUBSTRS if tok not in _SING_TOKENS)

# Speaker-disjoint held-out singing validation speakers (strictly excluded from train!)
VAL_SING_SPKS_A: frozenset[str] = frozenset({
    "gtsinger:en-alto-2",
    "m4singer:m4_soprano_1",
    "m4singer:m4_alto_1",
    "m4singer:m4_bass_1",
})
VAL_SING_SPKS_B: frozenset[str] = frozenset({
    "vocalset:f8",
    "vocalset:m10",
})


def _is_singing_record(corpus: str, spk: str, utt: str) -> bool:
    joined = f"{corpus} {spk} {utt}".lower()
    return ("singing" in joined) or any(tok in joined for tok in _SING_TOKENS)


def _is_forbidden_external_v23(source: str, spk_id: str, utt_id: str, ucla_heldout: set[str]) -> bool:
    s_low = (source or "").lower()
    sp_low = (spk_id or "").lower()
    sp_stripped = sp_low.replace("ucla_voice:", "").replace("ucla:", "")
    u_low = (utt_id or "").lower()
    if "reference_library" in u_low:
        return True
    if any(tok in s_low or tok in u_low for tok in ("usc", "usctimit", "usc_mri", "timit_ema")):
        return True
    if sp_low in ucla_heldout or sp_stripped in ucla_heldout:
        return True
    return False


def _is_spk_forbidden_v23(spk: str, utt: str, ucla_heldout: set[str], val_aliases: set[str]) -> tuple[bool, str]:
    low = str(spk or "").strip().lower()
    u_low = str(utt or "").strip().lower()
    joined = f"{low} {u_low}".strip()
    if not low:
        return True, "empty"
    if _is_forbidden_external_v23("", low, u_low, ucla_heldout):
        return True, "external_heldout"
    for tok in _V23_FORBIDDEN_SUBSTRS:
        if tok in joined:
            return True, f"substr:{tok}"
    if _KO_HELDOUT_RE.search(joined):
        return True, "ko_heldout"
    if low in VAL_SING_SPKS_A or low in VAL_SING_SPKS_B:
        return True, "val_sing_heldout"
    aliases = _extract_speaker_aliases(low, u_low)
    if aliases & val_aliases:
        return True, "val_overlap"
    return False, ""


def _compute_hi_f0_window_starts(f0: np.ndarray, vf: np.ndarray, crop_f: int, f0_lo: float = 300.0, f0_hi: float = 680.0) -> list[int]:
    """Find 100-frame crop start positions where [f0_lo, f0_hi] voiced frames are densest."""
    t_tot = len(f0)
    if t_tot <= crop_f:
        return [0]
    hi_m = (vf > 0.5) & (f0 >= f0_lo) & (f0 <= f0_hi)
    if int(hi_m.sum()) < 10:
        return []
    cs = np.concatenate([[0], np.cumsum(hi_m.astype(np.int32))])
    counts = cs[crop_f:] - cs[:-crop_f]
    max_c = int(counts.max())
    if max_c < 10:
        return []
    thresh = max(10, int(0.70 * max_c))
    return np.flatnonzero(counts >= thresh).astype(np.int32).tolist()


def _write_t4_v23_progress(
    ckpt_dir: Path,
    *,
    status: str,
    step: int,
    total_steps: int,
    lr: float,
    samples_per_sec: float,
    eta_minutes: float,
    best_ckpt: str,
    counters: dict[str, Any],
    metrics: dict[str, Any],
    voqs_audit: dict[str, Any] | None = None,
) -> None:
    payload: dict[str, Any] = {
        "updated_at": round(time.time(), 3),
        "step_id": "T4_v23_exp1",
        "model_key": "tract2vox_core23_exp1",
        "script": "train_tract2vox_core23.py",
        "status": status,
        "step": int(step),
        "total_steps": int(total_steps),
        "lr": float(lr),
        "samples_per_sec": round(float(samples_per_sec), 1),
        "eta_minutes": round(float(eta_minutes), 1),
        "pct": round(100.0 * step / max(1, total_steps), 1),
        "best_ckpt": str(best_ckpt or "best.pt"),
        "counters": counters,
        "metrics": metrics,
    }
    if voqs_audit is not None:
        payload["voqs_audit"] = voqs_audit
    _atomic_write_json_strict(ckpt_dir / "progress.json", payload)


def _build_t4_v23_pools(
    *,
    voc_cache_path: Path,
    phon_pack_path: Path,
    phys_pool_clips: int,
    sing_f0_p95_max: float,
    smoke: bool,
    seed: int,
) -> tuple[
    list[dict[str, Any]],
    list[dict[str, Any]],
    list[dict[str, Any]],
    list[dict[str, Any]],
    list[dict[str, Any]],
    list[dict[str, Any]],
    dict[str, Any],
]:
    """Build strictly leak-free Core 2.3 Lane A/B/C + speech val_a + speaker-disjoint singing val_sing_a pools."""
    rng = np.random.default_rng(seed)
    ucla_heldout = _load_ucla_heldout_speakers()

    # Self-test v23 speaker filter
    assert _is_spk_forbidden_v23("gtsinger:en-alto-2", "u0", ucla_heldout, set())[0], "Held-out singing spk must be blocked"
    assert not _is_spk_forbidden_v23("gtsinger:zh-alto-1", "u0", ucla_heldout, set())[0], "Train singing spk must pass"
    assert _is_spk_forbidden_v23("ucla:miao:f1", "u0", ucla_heldout, set())[0], "UCLA must remain blocked"

    d1_train, d2_orig_train, d2_v22_train = _collect_split_shards(smoke)

    # 1. Lane C Physical Pool (exact Core 2.2 composition)
    phys_pool: list[dict[str, Any]] = []
    if smoke:
        target_d1, target_d2_orig, target_d2_v22, target_trill, target_leg = 12, 8, 24, 0, 0
    else:
        target_d1 = max(1, int(round(phys_pool_clips * 0.25)))
        target_d2_orig = max(1, int(round(phys_pool_clips * 0.25)))
        target_d2_v22 = max(1, int(round(phys_pool_clips * 0.25)))
        target_trill = max(0, int(round(phys_pool_clips * 0.125)))
        target_leg = max(0, phys_pool_clips - target_d1 - target_d2_orig - target_d2_v22 - target_trill)

    def _push_phys(c: dict[str, Any], limit: int, bucket: list[dict[str, Any]]) -> None:
        if len(bucket) >= limit:
            return
        if "m33_f16" in c:
            if len(c["m33_f16"]) >= 100:
                if "unv_cl" not in c:
                    c["unv_cl"] = np.zeros(len(c["vf0"]), dtype=bool)
                bucket.append(c)
            return
        if len(c["lbl"]) < 100:
            return
        vf = c["vf0"].astype(bool)
        f0 = c["f0"].astype(np.float32)
        f0_med = float(np.median(f0[vf])) if int(np.sum(vf)) >= 5 else 125.0
        bucket.append({
            "m33_f16": c["lbl"].astype(np.float16),
            "f0_f16": f0.astype(np.float16),
            "vf0": vf,
            "unv_cl": np.zeros(len(vf), dtype=bool),
            "gender": _gender_bucket_from_f0(f0_med),
        })

    d1_cnt = d2o_cnt = d2v22_cnt = trill_cnt = leg_cnt = 0
    if d1_train:
        d1_buf: list[dict[str, Any]] = []
        for idx in rng.permutation(len(d1_train)):
            for c in _read_d1_clean(d1_train[int(idx)]):
                _push_phys(c, target_d1, d1_buf)
            if len(d1_buf) >= target_d1:
                break
        phys_pool.extend(d1_buf)
        d1_cnt = len(d1_buf)

    def _load_d2_man_allowed(man_p: Path) -> dict[str, set[int]]:
        allowed_map: dict[str, set[int]] = {}
        if man_p.is_file():
            d2m = json.loads(man_p.read_text(encoding="utf-8"))
            for ent in d2m.get("shards", ()):
                if str(ent.get("split", "")) != "train":
                    continue
                p_res = str(Path(ent["path"]).resolve())
                psp = ent.get("phone_spans")
                if isinstance(psp, list):
                    allowed_map[p_res] = {
                        i for i, sp_lst in enumerate(psp)
                        if not any("\u0348" in str(sp.get("sym", "")) for sp in sp_lst)
                    }
        return allowed_map

    d2_fortis_dropped = 0
    d2_fortis_remaining = 0

    def _collect_d2_bucket(shards: list[Path], allowed_map: dict[str, set[int]], target_n: int) -> list[dict[str, Any]]:
        nonlocal d2_fortis_dropped, d2_fortis_remaining
        buf: list[dict[str, Any]] = []
        if not shards or target_n <= 0:
            return buf
        for idx in rng.permutation(len(shards)):
            sh_p = shards[int(idx)]
            clips, n_drop, n_rem = _read_d2_strict_clean(sh_p, allowed_map.get(str(sh_p.resolve())))
            d2_fortis_dropped += n_drop
            d2_fortis_remaining += n_rem
            for c in clips:
                _push_phys(c, target_n, buf)
            if len(buf) >= target_n:
                break
        return buf

    d2o_buf = _collect_d2_bucket(d2_orig_train, _load_d2_man_allowed(D2_ORIG_MANIFEST_PATH), target_d2_orig)
    phys_pool.extend(d2o_buf)
    d2o_cnt = len(d2o_buf)

    d2v22_buf = _collect_d2_bucket(d2_v22_train, _load_d2_man_allowed(D2_V22_MANIFEST_PATH), target_d2_v22)
    phys_pool.extend(d2v22_buf)
    d2v22_cnt = len(d2v22_buf)
    d2_stop_spans = _extract_d2_stop_spans(d2o_buf + d2v22_buf, max_spans=4000)

    if d2_fortis_remaining != 0:
        raise RuntimeError(f"Forbidden U+0348/F3 clips remained in Lane C D2 pool: {d2_fortis_remaining}")

    narrow_p = CORPUS_ROOT / "shards_m33_narrow_trill_8h" / "manifest_narrow_trill.json"
    if target_trill > 0 and narrow_p.is_file():
        nman = json.loads(narrow_p.read_text(encoding="utf-8"))
        n_sh = [dict(s) for s in nman.get("shards", []) if s.get("split") == "train"]
        rng.shuffle(n_sh)
        tr_buf: list[dict[str, Any]] = []
        for sh in n_sh:
            sh.setdefault("format", "m33_arrays_npz_33d")
            sh.setdefault("supervised_mask_33", [1] * 33)
            for c in read_shard_clips(sh, rng, max_clips=10):
                _push_phys(c, target_trill, tr_buf)
            if len(tr_buf) >= target_trill:
                break
        phys_pool.extend(tr_buf)
        trill_cnt = len(tr_buf)

    if target_leg > 0 and MANIFEST_PATH.is_file():
        lman = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
        l_sh = [
            s for s in lman.get("shards", [])
            if s.get("split") == "train" and s.get("source_family") in ("m33_g2019_shim_50h", "m36_g2019_primary")
        ]
        rng.shuffle(l_sh)
        lg_buf: list[dict[str, Any]] = []
        for sh in l_sh:
            for c in read_shard_clips(sh, rng, max_clips=8):
                _push_phys(c, target_leg, lg_buf)
            if len(lg_buf) >= target_leg:
                break
        phys_pool.extend(lg_buf)
        leg_cnt = len(lg_buf)

    if smoke:
        from scipy.signal import resample_poly as _rp

        lane_a: list[dict[str, Any]] = []
        lane_b: list[dict[str, Any]] = []
        val_a: list[dict[str, Any]] = []
        val_sing_a: list[dict[str, Any]] = []
        if d1_train:
            wclips = _read_d1_smoke_wav_clips(d1_train[0], limit=24)
            for idx_w, wc in enumerate(wclips):
                w16 = wc["wav"]
                f0 = wc["f0"]
                vf = wc["vf0"]
                t_len = min(len(f0), len(w16) // HOP_16K)
                if t_len < 100:
                    continue
                w16 = w16[: t_len * HOP_16K]
                w24 = _rp(w16, 3, 2).astype(np.float32)[: t_len * HOP_24K]
                if len(w24) < t_len * HOP_24K:
                    w24 = np.pad(w24, (0, t_len * HOP_24K - len(w24)))
                emb = rng.standard_normal(512).astype(np.float32)
                emb /= float(np.linalg.norm(emb) + 1e-8)
                is_s = (idx_w % 3 == 0)
                f0_use = (f0[:t_len] * (2.2 if is_s else 1.0)).clip(60.0, 580.0).astype(np.float16)
                rec24 = {
                    "spk": f"smoke_sing_{idx_w % 2}" if is_s else f"smoke_spk_{idx_w % 4}",
                    "corpus": "singing" if is_s else "smoke_d1",
                    "utt_id": f"smoke_{idx_w}",
                    "wav_i16": np.clip(np.round(w24 * 32767.0), -32767, 32767).astype(np.int16),
                    "f0_f16": f0_use,
                    "vf0": vf[:t_len].astype(bool),
                    "spk_emb_f16": emb.astype(np.float16),
                    "gender": 1 if is_s else 0,
                    "is_phon": False,
                    "is_sing": is_s,
                    "is_hi_sing": is_s,
                    "hi_starts": _compute_hi_f0_window_starts(f0_use.astype(np.float32), vf[:t_len], 100) if is_s else [],
                }
                rec16 = dict(rec24, wav_i16=np.clip(np.round(w16 * 32767.0), -32767, 32767).astype(np.int16))
                if idx_w < 16:
                    lane_a.append(rec24)
                    lane_b.append(rec16)
                elif idx_w < 20:
                    val_a.append(rec24)
                else:
                    val_sing_a.append(rec24)
        if not val_sing_a:
            val_sing_a = list(val_a[:2])
        audit_info = {
            "smoke": True,
            "lane_a": len(lane_a),
            "lane_a_sing": sum(1 for r in lane_a if r["is_sing"]),
            "lane_b": len(lane_b),
            "val_a": len(val_a),
            "val_sing_a": len(val_sing_a),
            "phys_pool": len(phys_pool),
            "d2_stop_spans_count": len(d2_stop_spans),
            "leak_hits": [],
        }
        print(f"[T4_v23 SmokePool] {json.dumps(audit_info)}", flush=True)
        return lane_a, lane_b, val_a, val_sing_a, phys_pool, d2_stop_spans, audit_info

    # 2. Register held-out val/test speakers & utterances from REAL_CACHE_PATH + PROSODY_CACHE_PATH + VAL_SING_SPKS
    if not REAL_CACHE_PATH.is_file():
        raise FileNotFoundError(f"Missing Core 2.2 real contract cache: {REAL_CACHE_PATH}")
    val_aliases: set[str] = set()
    val_utt_ids: set[str] = set()

    for sp_s in VAL_SING_SPKS_A | VAL_SING_SPKS_B:
        val_aliases.update(_extract_speaker_aliases(sp_s, ""))

    def _register_val_records(recs: Any) -> None:
        if isinstance(recs, dict):
            iter_recs = [r for sub in recs.values() if isinstance(sub, (list, tuple)) for r in sub]
        elif isinstance(recs, (list, tuple)):
            iter_recs = recs
        else:
            iter_recs = ()
        for _vr in iter_recs:
            if not isinstance(_vr, dict):
                continue
            _spk_s = str(_vr.get("spk_id") or _vr.get("spk") or "").strip()
            _utt_s = str(_vr.get("utt_id") or "").strip()
            if _utt_s:
                val_utt_ids.add(_utt_s.lower())
            if _spk_s or _utt_s:
                val_aliases.update(_extract_speaker_aliases(_spk_s, _utt_s))

    rc_val = torch.load(str(REAL_CACHE_PATH), map_location="cpu", weights_only=False)
    for _split_k in ("val", "val_a", "test"):
        _register_val_records(rc_val.get(_split_k, ()))
    del rc_val
    gc.collect()

    if PROSODY_CACHE_PATH.is_file():
        pc_val = torch.load(str(PROSODY_CACHE_PATH), map_location="cpu", weights_only=False)
        for _split_k in ("val", "val_a", "test"):
            _register_val_records(pc_val.get(_split_k, ()))
        del pc_val
        gc.collect()

    if not {"webedit_f11", "webedit_m04"}.issubset(val_aliases):
        raise RuntimeError(f"Expected webedit_f11 & webedit_m04 in val_aliases, got {sorted(val_aliases)[:12]}")

    if not voc_cache_path.is_file():
        raise FileNotFoundError(f"Missing real vocoder cache: {voc_cache_path}")
    vc = torch.load(str(voc_cache_path), map_location="cpu", weights_only=False)

    val_a: list[dict[str, Any]] = []
    val_a_spks: set[str] = set()
    for rec in vc.get("val_a", []):
        spk = str(rec.get("spk") or rec.get("spk_id") or "").strip()
        utt = str(rec.get("utt_id") or "").strip()
        if spk:
            al = _extract_speaker_aliases(spk, utt)
            val_aliases.update(al)
            val_a_spks.update(al)
        if utt:
            val_utt_ids.add(utt.lower())
        if len(rec["f0_f16"]) >= 100 and len(rec["wav_i16"]) >= 100 * HOP_24K:
            val_a.append({
                "spk": spk or "val_jvs",
                "wav_i16": rec["wav_i16"],
                "f0_f16": rec["f0_f16"],
                "vf0": rec["vf0"],
                "spk_emb_f16": rec["spk_emb_f16"],
            })

    lane_a: list[dict[str, Any]] = []
    lane_b: list[dict[str, Any]] = []
    val_sing_a: list[dict[str, Any]] = []
    excluded_cnt = 0
    sing_f0_dropped_a = 0
    sing_f0_dropped_b = 0

    def _accept_real_rec(rec: dict[str, Any], is_24k: bool, *, is_phon: bool, cat_hint: str = "") -> tuple[dict[str, Any] | None, bool]:
        """Returns `(clean_rec, is_val_sing_a)`."""
        nonlocal excluded_cnt, sing_f0_dropped_a, sing_f0_dropped_b
        spk = str(rec.get("spk") or rec.get("spk_id") or "").strip()
        spk_l = spk.lower()
        corpus = str(rec.get("corpus") or cat_hint or "").strip().lower()
        utt_id = str(rec.get("utt_id") or "").strip()
        utt_l = utt_id.lower()
        joined = f"{corpus} {spk_l} {utt_l}"

        for txt_k in ("text", "ipa", "phones"):
            if txt_k in rec and "\u0348" in str(rec[txt_k]):
                raise RuntimeError(f"Forbidden U+0348 found in real vocoder cache record {utt_id}")

        hop = HOP_24K if is_24k else HOP_16K
        if len(rec["f0_f16"]) < 100 or len(rec["wav_i16"]) < 100 * hop:
            excluded_cnt += 1
            return None, False
        emb = rec["spk_emb_f16"].astype(np.float32)
        n_e = float(np.linalg.norm(emb))
        if not np.isfinite(n_e) or n_e < 1e-6 or not np.all(np.isfinite(emb)):
            excluded_cnt += 1
            return None, False

        vf = rec["vf0"].astype(bool)
        f0 = rec["f0_f16"].astype(np.float32)
        v_f0 = f0[vf & (f0 > 20.0)]
        f0_med = float(np.median(v_f0)) if len(v_f0) >= 5 else 150.0
        f0_p95 = float(np.percentile(v_f0, 95)) if len(v_f0) >= 5 else 150.0
        is_sing = (not is_phon) and _is_singing_record(corpus, spk_l, utt_l)

        # Route held-out 24 kHz singing speakers exclusively to `val_sing_a`
        if is_24k and is_sing and (spk_l in VAL_SING_SPKS_A):
            if f0_p95 <= float(sing_f0_p95_max):
                hi_starts = _compute_hi_f0_window_starts(f0, vf, 100, 300.0, float(sing_f0_p95_max))
                return {
                    "spk": spk,
                    "corpus": corpus,
                    "utt_id": utt_id,
                    "wav_i16": rec["wav_i16"],
                    "f0_f16": rec["f0_f16"],
                    "vf0": rec["vf0"],
                    "spk_emb_f16": (emb / n_e).astype(np.float16),
                    "gender": _gender_bucket_from_f0(f0_med),
                    "is_phon": False,
                    "is_sing": True,
                    "is_hi_sing": f0_p95 >= 300.0,
                    "f0_p95": f0_p95,
                    "hi_starts": hi_starts,
                }, True
            excluded_cnt += 1
            return None, False

        forb_spk, _ = _is_spk_forbidden_v23(spk, utt_id, ucla_heldout, val_aliases)
        jvs_val = bool(_JVS_VALA_RE.search(joined))
        tok_hit = any(tok in joined for tok in _V23_FORBIDDEN_SUBSTRS)
        uid_hit = bool(utt_l and utt_l in val_utt_ids)
        if forb_spk or jvs_val or tok_hit or uid_hit or _is_forbidden_external_v23(corpus, spk, utt_l, ucla_heldout):
            excluded_cnt += 1
            return None, False

        # Hard F0 P95 ceiling for singing training clips to avoid >680 Hz upstream inversion collapse
        if is_sing and f0_p95 > float(sing_f0_p95_max):
            if is_24k:
                sing_f0_dropped_a += 1
            else:
                sing_f0_dropped_b += 1
            excluded_cnt += 1
            return None, False

        hi_starts = _compute_hi_f0_window_starts(f0, vf, 100, 300.0, float(sing_f0_p95_max)) if is_sing else []
        return {
            "spk": spk,
            "corpus": corpus,
            "utt_id": utt_id,
            "wav_i16": rec["wav_i16"],
            "f0_f16": rec["f0_f16"],
            "vf0": rec["vf0"],
            "spk_emb_f16": (emb / n_e).astype(np.float16),
            "gender": _gender_bucket_from_f0(f0_med),
            "is_phon": bool(is_phon),
            "is_sing": bool(is_sing),
            "is_hi_sing": bool(is_sing and (f0_p95 >= 300.0) and len(hi_starts) > 0),
            "hi_starts": hi_starts,
        }, False

    for rec in vc.get("lane_a", []):
        clean_r, is_vs = _accept_real_rec(rec, True, is_phon=False)
        if clean_r is not None:
            if is_vs:
                val_sing_a.append(clean_r)
            else:
                lane_a.append(clean_r)
    for rec in vc.get("lane_b", []):
        clean_r, _ = _accept_real_rec(rec, False, is_phon=False)
        if clean_r is not None:
            lane_b.append(clean_r)
    del vc
    gc.collect()

    phon_a_added = 0
    phon_b_added = 0
    if phon_pack_path and phon_pack_path.is_file():
        pp = torch.load(str(phon_pack_path), map_location="cpu", weights_only=False)
        for rec in pp.get("lane_a_phonation_24k", []):
            cat = str(rec.get("cat") or "").lower()
            if "ucla" in cat:
                excluded_cnt += 1
                continue
            clean_r, _ = _accept_real_rec(rec, True, is_phon=True, cat_hint=cat)
            if clean_r is not None:
                lane_a.append(clean_r)
                phon_a_added += 1
        for rec in pp.get("lane_b_whisper_16k", []):
            cat = str(rec.get("cat") or "").lower()
            if "ucla" in cat:
                excluded_cnt += 1
                continue
            clean_r, _ = _accept_real_rec(rec, False, is_phon=True, cat_hint=cat)
            if clean_r is not None:
                lane_b.append(clean_r)
                phon_b_added += 1
        del pp

    # Red-team overlap audit on ALL accepted train records
    leak_hits: list[str] = []
    val_sing_spks_found = {str(r["spk"]).lower() for r in val_sing_a}
    for r in lane_a + lane_b:
        sp = str(r.get("spk", ""))
        sp_l = sp.lower()
        cp = str(r.get("corpus", ""))
        ui = str(r.get("utt_id", ""))
        aliases = _extract_speaker_aliases(sp, ui)
        if sp_l in VAL_SING_SPKS_A or sp_l in VAL_SING_SPKS_B or (aliases & (val_a_spks | val_aliases)):
            leak_hits.append(f"val_spk:{sp}:{ui}")
        if ui and ui.lower() in val_utt_ids:
            leak_hits.append(f"val_uid:{ui}")
        joined = f"{cp} {sp_l} {ui}".lower()
        for tok in _V23_FORBIDDEN_SUBSTRS:
            if tok in joined:
                leak_hits.append(f"tok:{tok}:{sp}:{ui}")
                break
        if _JVS_VALA_RE.search(joined) or _KO_HELDOUT_RE.search(joined):
            leak_hits.append(f"regex:{sp}:{ui}")
    if leak_hits:
        raise RuntimeError(f"Red-team pool overlap detected ({len(leak_hits)}): {leak_hits[:10]}")

    lane_a_sing = [r for r in lane_a if r["is_sing"]]
    lane_a_sing_hi = [r for r in lane_a_sing if r["is_hi_sing"]]
    lane_b_sing = [r for r in lane_b if r["is_sing"]]
    lane_b_sing_hi = [r for r in lane_b_sing if r["is_hi_sing"]]

    audit_info = {
        "smoke": False,
        "lane_a": len(lane_a),
        "lane_a_speech": len([r for r in lane_a if (not r["is_phon"]) and (not r["is_sing"])]),
        "lane_a_phon": phon_a_added,
        "lane_a_sing": len(lane_a_sing),
        "lane_a_sing_hi": len(lane_a_sing_hi),
        "lane_b": len(lane_b),
        "lane_b_speech": len([r for r in lane_b if (not r["is_phon"]) and (not r["is_sing"])]),
        "lane_b_phon": phon_b_added,
        "lane_b_sing": len(lane_b_sing),
        "lane_b_sing_hi": len(lane_b_sing_hi),
        "sing_f0_dropped_a": sing_f0_dropped_a,
        "sing_f0_dropped_b": sing_f0_dropped_b,
        "val_a": len(val_a),
        "val_sing_a": len(val_sing_a),
        "val_sing_spks": sorted(val_sing_spks_found),
        "phys_pool": len(phys_pool),
        "phys_breakdown": {"d1": d1_cnt, "d2_orig": d2o_cnt, "d2_v22_f2b": d2v22_cnt, "trill": trill_cnt, "legacy": leg_cnt},
        "d2_fortis_dropped": d2_fortis_dropped,
        "d2_fortis_remaining": d2_fortis_remaining,
        "d2_stop_spans_count": len(d2_stop_spans),
        "excluded": excluded_cnt,
        "val_aliases_count": len(val_aliases),
        "leak_hits": leak_hits,
    }
    print(f"[T4_v23 RealPool PASS] {json.dumps(audit_info, ensure_ascii=False)}", flush=True)
    if not lane_a or not lane_b or not val_a or not val_sing_a or not phys_pool or not d2_stop_spans:
        raise RuntimeError(f"Empty pool after Core 2.3 filtering: {audit_info}")
    return lane_a, lane_b, val_a, val_sing_a, phys_pool, d2_stop_spans, audit_info


class Core23T4Prefetcher:
    """Thread-prefetched Core 2.3 speech + high-F0 singing + phonation + Lane C physical batches."""

    def __init__(
        self,
        lane_a: list[dict[str, Any]],
        lane_b: list[dict[str, Any]],
        phys_pool: list[dict[str, Any]],
        *,
        bs_a: int,
        bs_b: int,
        bs_c: int,
        phon_a_prob: float,
        phon_b_prob: float,
        sing_a_prob: float,
        sing_b_prob: float,
        sing_hi_frac: float,
        lane_c_every: int,
        gan_start: int,
        start_step: int,
        total_steps: int,
        seed: int = 20261225,
    ) -> None:
        self.lane_a_speech = [r for r in lane_a if (not r["is_phon"]) and (not r["is_sing"])] or list(lane_a)
        self.lane_a_phon = [r for r in lane_a if r["is_phon"]] or self.lane_a_speech
        self.lane_a_sing = [r for r in lane_a if r["is_sing"]] or self.lane_a_speech
        self.lane_a_sing_hi = [r for r in self.lane_a_sing if r.get("is_hi_sing")] or self.lane_a_sing

        self.lane_b_speech = [r for r in lane_b if (not r["is_phon"]) and (not r["is_sing"])] or list(lane_b)
        self.lane_b_phon = [r for r in lane_b if r["is_phon"]] or self.lane_b_speech
        self.lane_b_sing = [r for r in lane_b if r["is_sing"]] or self.lane_b_speech
        self.lane_b_sing_hi = [r for r in self.lane_b_sing if r.get("is_hi_sing")] or self.lane_b_sing
        self.phys_pool = list(phys_pool)

        self.spk_by_gender: dict[int, list[np.ndarray]] = {0: [], 1: [], 2: []}
        for r in self.lane_a_speech:
            self.spk_by_gender[int(r["gender"])].append(r["spk_emb_f16"])
        self.spk_all_a = [r["spk_emb_f16"] for r in self.lane_a_speech]

        self.bs_a = int(bs_a)
        self.bs_b = int(bs_b)
        self.bs_c = int(bs_c)
        self.phon_a_prob = float(phon_a_prob)
        self.phon_b_prob = float(phon_b_prob)
        self.sing_a_prob = float(sing_a_prob)
        self.sing_b_prob = float(sing_b_prob)
        self.sing_hi_frac = float(sing_hi_frac)
        self.lane_c_every = max(1, int(lane_c_every))
        self.gan_start = int(gan_start)
        self.start_step = int(start_step)
        self.total_steps = int(total_steps)
        self.seed = int(seed)
        self.q: queue.Queue[tuple[int, dict[str, Any] | None]] = queue.Queue(maxsize=12)
        self.stop_ev = threading.Event()
        self._err: BaseException | None = None
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()

    @staticmethod
    def _crop_real(
        rec: dict[str, Any],
        is_24k: bool,
        crop_f: int,
        rng: np.random.Generator,
        *,
        prefer_hi_crop: bool = False,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        inv_s = np.float32(1.0 / 32767.0)
        hop = HOP_24K if is_24k else HOP_16K
        t_tot = len(rec["f0_f16"])
        hi_starts = rec.get("hi_starts") or []
        if prefer_hi_crop and hi_starts and float(rng.random()) < 0.75:
            s0 = int(hi_starts[int(rng.integers(len(hi_starts)))])
            s0 = max(0, min(max(0, t_tot - crop_f), s0))
        else:
            s0 = int(rng.integers(0, max(1, t_tot - crop_f + 1)))
        w = rec["wav_i16"][s0 * hop : (s0 + crop_f) * hop].astype(np.float32) * inv_s
        if len(w) < crop_f * hop:
            w = np.pad(w, (0, crop_f * hop - len(w)))
        f0 = rec["f0_f16"][s0 : s0 + crop_f].astype(np.float32)
        vf = rec["vf0"][s0 : s0 + crop_f].astype(np.float32)
        if len(f0) < crop_f:
            f0 = np.pad(f0, (0, crop_f - len(f0)), constant_values=125.0)
            vf = np.pad(vf, (0, crop_f - len(vf)), constant_values=0.0)
        return w, f0, vf, rec["spk_emb_f16"].astype(np.float32)

    def _run(self) -> None:
        rng = np.random.default_rng(self.seed)
        crop_f = 100
        try:
            for step in range(self.start_step + 1, self.total_steps + 1):
                if self.stop_ev.is_set():
                    break
                use_c = (step <= self.gan_start) or (step % self.lane_c_every == 0)

                ya_l, f0a_l, va_l, sa_l, is_phon_a_l, is_sing_a_l = [], [], [], [], [], []
                for _ in range(self.bs_a):
                    u = float(rng.random())
                    if u < self.sing_a_prob:
                        use_hi = float(rng.random()) < self.sing_hi_frac
                        src_a = self.lane_a_sing_hi if use_hi else self.lane_a_sing
                        r = src_a[int(rng.integers(len(src_a)))]
                        w, f0, vf, spk = self._crop_real(r, True, crop_f, rng, prefer_hi_crop=use_hi)
                    elif u < self.sing_a_prob + self.phon_a_prob:
                        r = self.lane_a_phon[int(rng.integers(len(self.lane_a_phon)))]
                        w, f0, vf, spk = self._crop_real(r, True, crop_f, rng)
                    else:
                        r = self.lane_a_speech[int(rng.integers(len(self.lane_a_speech)))]
                        w, f0, vf, spk = self._crop_real(r, True, crop_f, rng)
                    ya_l.append(w); f0a_l.append(f0); va_l.append(vf); sa_l.append(spk)
                    is_phon_a_l.append(bool(r["is_phon"]))
                    is_sing_a_l.append(bool(r["is_sing"]))

                yb_l, f0b_l, vb_l, sb_l, is_phon_b_l, is_sing_b_l = [], [], [], [], [], []
                for _ in range(self.bs_b):
                    u = float(rng.random())
                    if u < self.sing_b_prob:
                        use_hi = float(rng.random()) < self.sing_hi_frac
                        src_b = self.lane_b_sing_hi if use_hi else self.lane_b_sing
                        r = src_b[int(rng.integers(len(src_b)))]
                        w, f0, vf, spk = self._crop_real(r, False, crop_f, rng, prefer_hi_crop=use_hi)
                    elif u < self.sing_b_prob + self.phon_b_prob:
                        r = self.lane_b_phon[int(rng.integers(len(self.lane_b_phon)))]
                        w, f0, vf, spk = self._crop_real(r, False, crop_f, rng)
                    else:
                        r = self.lane_b_speech[int(rng.integers(len(self.lane_b_speech)))]
                        w, f0, vf, spk = self._crop_real(r, False, crop_f, rng)
                    yb_l.append(w); f0b_l.append(f0); vb_l.append(vf); sb_l.append(spk)
                    is_phon_b_l.append(bool(r["is_phon"]))
                    is_sing_b_l.append(bool(r["is_sing"]))

                f0_all = f0a_l + f0b_l
                v_all = va_l + vb_l
                spk_all = sa_l + sb_l
                mc_l: list[np.ndarray] = []
                unv_cl_c_l: list[np.ndarray] = []
                if use_c:
                    for _ in range(self.bs_c):
                        pc = self.phys_pool[int(rng.integers(len(self.phys_pool)))]
                        t_tot = len(pc["m33_f16"])
                        s0 = int(rng.integers(0, max(1, t_tot - crop_f + 1)))
                        mc_l.append(pc["m33_f16"][s0 : s0 + crop_f].astype(np.float32))
                        f0_all.append(pc["f0_f16"][s0 : s0 + crop_f].astype(np.float32))
                        v_all.append(pc["vf0"][s0 : s0 + crop_f].astype(np.float32))
                        uc_arr = pc.get("unv_cl")
                        unv_cl_c_l.append(
                            uc_arr[s0 : s0 + crop_f].astype(np.float32)
                            if uc_arr is not None
                            else np.zeros(crop_f, dtype=np.float32)
                        )
                        g_pool = self.spk_by_gender.get(int(pc["gender"])) or self.spk_all_a
                        spk_all.append(g_pool[int(rng.integers(len(g_pool)))].astype(np.float32))

                pack: dict[str, Any] = {
                    "use_c": use_c,
                    "ya": torch.from_numpy(np.stack(ya_l)),
                    "yb": torch.from_numpy(np.stack(yb_l)),
                    "is_phon_a": torch.tensor(is_phon_a_l, dtype=torch.bool),
                    "is_phon_b": torch.tensor(is_phon_b_l, dtype=torch.bool),
                    "is_sing_a": torch.tensor(is_sing_a_l, dtype=torch.bool),
                    "is_sing_b": torch.tensor(is_sing_b_l, dtype=torch.bool),
                    "mc": torch.from_numpy(np.stack(mc_l)) if use_c else None,
                    "unv_cl_c": torch.from_numpy(np.stack(unv_cl_c_l)) if use_c else None,
                    "f0_all": torch.from_numpy(np.stack(f0_all)),
                    "v_all": torch.from_numpy(np.stack(v_all)),
                    "spk_all": torch.from_numpy(np.stack(spk_all)),
                }
                while not self.stop_ev.is_set():
                    try:
                        self.q.put((step, pack), timeout=0.5)
                        break
                    except queue.Full:
                        continue
        except BaseException as exc:
            self._err = exc
            while not self.stop_ev.is_set():
                try:
                    self.q.put((-1, None), timeout=0.5)
                    break
                except queue.Full:
                    continue

    def next_batch(self) -> tuple[int, dict[str, Any]]:
        step, pack = self.q.get(timeout=180.0)
        if step < 0 or pack is None:
            raise RuntimeError(f"Core23T4Prefetcher failed: {self._err!r}") from self._err
        return step, pack

    def close(self) -> None:
        self.stop_ev.set()
        if self.thread.is_alive():
            self.thread.join(timeout=2.0)


@torch.inference_mode()
def evaluate_v5_core23_singing_and_asp(
    gen_ema: ConformerHybridHNM24k,
    val_sing_a: list[dict[str, Any]],
    mel24_fn: MultiScaleMelLossBand,
    spk_model: BrowserLightSpeakerEncoder,
    wavlm: FrozenWavLM25,
    ac_fe: TorchAcoustic165Core2Frontend,
    t3_student: _BrowserStudentMasked,
    t2_probe: _T2LiveProbeCtx,
    device: torch.device,
    *,
    smoke: bool = False,
) -> dict[str, Any]:
    """Evaluate speaker-disjoint held-out 24 kHz singing high-F0 quality + ASP_G single-slider decoupling."""
    gen_ema.eval()
    inv_s = np.float32(1.0 / 32767.0)
    t_eval = 100

    # Round-robin across held-out singing speakers, prioritizing high-F0 clips
    by_spk: dict[str, list[int]] = defaultdict(list)
    for i, r in enumerate(val_sing_a):
        by_spk[str(r["spk"])].append(i)
    for spk_k in by_spk:
        by_spk[spk_k].sort(key=lambda idx: float(val_sing_a[idx].get("f0_p95", 0.0)), reverse=True)

    eval_limit = min(4 if smoke else 32, len(val_sing_a))
    eval_idxs: list[int] = []
    spk_keys = sorted(by_spk.keys())
    pos = 0
    while len(eval_idxs) < eval_limit and spk_keys:
        added = False
        for sk in spk_keys:
            if pos < len(by_spk[sk]):
                eval_idxs.append(by_spk[sk][pos])
                added = True
                if len(eval_idxs) >= eval_limit:
                    break
        if not added:
            break
        pos += 1

    def _slice_eval(rec: dict[str, Any]) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        t_tot = len(rec["f0_f16"])
        hi_starts = rec.get("hi_starts") or []
        s0 = int(hi_starts[len(hi_starts) // 2]) if hi_starts else max(0, (t_tot - t_eval) // 2)
        s0 = max(0, min(max(0, t_tot - t_eval), s0))
        w = rec["wav_i16"][s0 * HOP_24K : (s0 + t_eval) * HOP_24K].astype(np.float32) * inv_s
        if len(w) < t_eval * HOP_24K:
            w = np.pad(w, (0, t_eval * HOP_24K - len(w)))
        f0 = rec["f0_f16"][s0 : s0 + t_eval].astype(np.float32)
        vf = rec["vf0"][s0 : s0 + t_eval].astype(np.float32)
        if len(f0) < t_eval:
            f0 = np.pad(f0, (0, t_eval - len(f0)), constant_values=220.0)
            vf = np.pad(vf, (0, t_eval - len(vf)), constant_values=0.0)
        return w, f0, vf, rec["spk_emb_f16"].astype(np.float32)

    mels, spks, w24s = [], [], []
    all_pred_w, all_gt_w, all_f0, all_vf = [], [], [], []

    for s in range(0, len(eval_idxs), 8):
        sub = eval_idxs[s : s + 8]
        ws, f0s, vfs, ses = zip(*[_slice_eval(val_sing_a[i]) for i in sub])
        y_real = torch.from_numpy(np.stack(ws)).to(device)
        f0 = torch.from_numpy(np.stack(f0s)).to(device)
        vf0 = torch.from_numpy(np.stack(vfs)).to(device)
        spk = torch.from_numpy(np.stack(ses)).to(device)
        spk_norm = F.normalize(spk, p=2, dim=-1)
        vt = torch.ones((len(sub), t_eval), dtype=torch.bool, device=device)

        y16_r = resample_24k_to_16k_torch(y_real)
        ac_r, _ = ac_fe(y16_r, vt)
        p4_r = compute_pitch_cues_torch(y16_r, f0, vf0 > 0.5)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16) if device.type == "cuda" else torch.amp.autocast("cpu", enabled=False):
            m33_s, _ = t3_student(ac_r, p4_r, vt)
            w25_r = wavlm.extract(y16_r)
        m33 = m33_s.float().clamp(-1.0, 1.0)
        torch.manual_seed(20261225)
        y_fake = gen_ema(m33, f0, vf0, spk).float()

        mels.append(float(mel24_fn(y_fake, y_real)))
        y16_f = resample_24k_to_16k_torch(y_fake)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16) if device.type == "cuda" else torch.amp.autocast("cpu", enabled=False):
            e_f = _extract_speaker_emb_torch(spk_model, y16_f)
            w25_f = wavlm.extract(y16_f)
        spks.append(float((e_f * spk_norm).sum(-1).mean()))
        w24s.append(float(F.cosine_similarity(w25_f[:, 24].float(), w25_r[:, 24].float(), dim=-1).mean()))

        all_pred_w.append(y_fake)
        all_gt_w.append(y_real)
        all_f0.append(f0)
        all_vf.append(vf0)

    sing_stats = measure_singing_highf0_metrics_24k(
        torch.cat(all_pred_w, dim=0),
        torch.cat(all_gt_w, dim=0),
        torch.cat(all_f0, dim=0),
        torch.cat(all_vf, dim=0),
    )

    # Sustained high-F0 HNR ladder (330 / 440 / 550 / 645 Hz) on female speaker
    m_a = torch.from_numpy(t2_probe.m_pose_a[None]).to(device)
    v_a = torch.ones((1, len(t2_probe.m_pose_a)), dtype=torch.float32, device=device)
    spk_f = torch.from_numpy(t2_probe.spk_female[None]).to(device)
    hnr_hi: dict[str, float] = {}
    for f_hz, key in ((330.0, "sing_hnr_330_db"), (440.0, "sing_hnr_440_db"), (550.0, "sing_hnr_550_db"), (645.0, "sing_hnr_645_db")):
        f_t = torch.full((1, len(t2_probe.m_pose_a)), f_hz, dtype=torch.float32, device=device)
        torch.manual_seed(42)
        w_f = gen_ema(m_a, f_t, v_a, spk_f)[0].float().cpu().numpy()
        hnr_v, _, _ = _measure_hnr_and_peak_f0_24k(w_f, f_hz)
        hnr_hi[key] = round(hnr_v, 2)

    # Single-factor ASP_G crosstalk probe (locked CA/XB/XT/RA/SKEW/REG/tract20, fixed excitation)
    m_asp0 = m_a.clone()
    m_asp0[..., IDX["ASP_G"]] = -1.0
    f_240 = torch.full((1, len(t2_probe.m_pose_a)), 240.0, dtype=torch.float32, device=device)
    torch.manual_seed(42)
    _, aux0 = _forward_v5_with_exc(gen_ema, m_asp0, f_240, v_a, spk_f)
    elm0 = aux0["exc_log_mag"]
    har0 = aux0["har_log_mag"]
    nlm0 = aux0["noise_log_mag"]

    m_asp_hi = m_asp0.clone()
    m_asp_hi[..., IDX["ASP_G"]] = 0.2  # ASP_G = 0.60
    har_hi, _, _, _, _, nlm_hi, _ = gen_ema.predict_heads(m_asp_hi, f_240, v_a, spk_f, elm0)
    # 1.5-8 kHz noise lift (dB-like: 20/ln10 ~ 8.686) vs <3.5 kHz harmonic drift
    asp_noi_lift_db = float((nlm_hi[:, 64:341, :] - nlm0[:, 64:341, :]).mean().item() * 8.6859)
    asp_har_drift_db = float((har_hi[:, 1:150, :] - har0[:, 1:150, :]).abs().mean().item() * 8.6859)

    out: dict[str, Any] = {
        "sing_mel_24k": round(float(np.mean(mels)), 5),
        "sing_spk_cos": round(float(np.mean(spks)), 4),
        "sing_wavlm_l24": round(float(np.mean(w24s)), 4),
        "asp_single_noi_lift_db": round(asp_noi_lift_db, 2),
        "asp_single_har_drift_db": round(asp_har_drift_db, 2),
        **hnr_hi,
    }
    for k, v in sing_stats.items():
        if math.isfinite(v):
            out[f"sing_{k}"] = v
    return out


def _compute_core23_selection_score(val_speech: dict[str, Any], val_sing: dict[str, Any]) -> float:
    """Selection score preserving Core 2.2 speech/closure/VoQS priority while rewarding high-F0 singing gains."""
    base = float(val_speech["val_score"])
    sing_mel = float(val_sing.get("sing_mel_24k", 0.55))
    sing_l24 = float(val_sing.get("sing_wavlm_l24", 0.85))
    pvr24_pred = float(val_sing.get("sing_hi300_pvr_2_4p5k_pred", 18.0))
    pvr24_gt = float(val_sing.get("sing_hi300_pvr_2_4p5k_gt", 20.0))
    pvr410_pred = float(val_sing.get("sing_hi300_pvr_4p5_10k_pred", 14.0))
    pvr410_gt = float(val_sing.get("sing_hi300_pvr_4p5_10k_gt", 16.0))
    pvr_gap = max(0.0, pvr24_gt - pvr24_pred) + max(0.0, pvr410_gt - pvr410_pred)
    h12_mae = float(val_sing.get("sing_hi300_h1_h2_mae_db", 3.0))
    asp_drift = float(val_sing.get("asp_single_har_drift_db", 1.5))
    sing_term = 0.28 * sing_mel - 0.18 * sing_l24 + 0.008 * pvr_gap + 0.005 * h12_mae + 0.015 * max(0.0, asp_drift - 0.8)
    return round(base + sing_term, 5)


def main() -> None:
    _assert_clean_isolation()
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--steps", type=int, default=2000)
    ap.add_argument("--batch-size", type=int, default=10, help="Lane A 24k batch size")
    ap.add_argument("--batch-b", type=int, default=6, help="Lane B 16k batch size")
    ap.add_argument("--batch-c", type=int, default=8, help="Lane C physical M33 batch size")
    ap.add_argument("--gan-subbatch", type=int, default=8)
    ap.add_argument("--gan-start", type=int, default=150)
    ap.add_argument("--lane-c-every", type=int, default=1)
    ap.add_argument("--cyc-every", type=int, default=2)
    ap.add_argument("--w-every", type=int, default=2)
    ap.add_argument("--vc-every", type=int, default=3)
    ap.add_argument("--vc-pairs", type=int, default=2)
    ap.add_argument("--eval-every", type=int, default=250)
    ap.add_argument("--phys-pool-clips", type=int, default=4800)
    ap.add_argument("--phon-a-prob", type=float, default=0.14)
    ap.add_argument("--phon-b-prob", type=float, default=0.14)
    ap.add_argument("--sing-a-prob", type=float, default=0.24)
    ap.add_argument("--sing-b-prob", type=float, default=0.20)
    ap.add_argument("--sing-hi-frac", type=float, default=0.65)
    ap.add_argument("--sing-f0-p95-max", type=float, default=680.0)
    ap.add_argument("--voqs-morph-prob", type=float, default=0.25)
    ap.add_argument("--t3-prob", type=float, default=0.65)
    ap.add_argument("--c1-teacher-prob", type=float, default=0.25)
    ap.add_argument("--clean-noise-weight", type=float, default=0.7)
    ap.add_argument("--cycle-weight", type=float, default=1.6)
    # Core 2.3 new hyperparameters
    ap.add_argument("--valley-weight", type=float, default=1.2)
    ap.add_argument("--tilt-weight", type=float, default=0.6)
    ap.add_argument("--lf-coh-weight", type=float, default=2.0)
    ap.add_argument("--asp-dec-weight", type=float, default=0.6)
    ap.add_argument("--asp-dec-every", type=int, default=2)
    ap.add_argument("--m33-jitter-min", type=float, default=0.01)
    ap.add_argument("--m33-jitter-max", type=float, default=0.02)
    ap.add_argument("--m33-jitter-prob", type=float, default=0.65)
    # Optimizer
    ap.add_argument("--lr", type=float, default=1.2e-5)
    ap.add_argument("--lr-min", type=float, default=2.5e-6)
    ap.add_argument("--noise-lr-mult", type=float, default=0.85)
    ap.add_argument("--lr-warmup-steps", type=int, default=200)
    # Checkpoints & paths
    ap.add_argument("--warmstart", type=Path, default=DEFAULT_C22_CKPT)
    ap.add_argument("--ref-ckpt", type=Path, default=DEFAULT_C22_CKPT)
    ap.add_argument("--t3-ckpt", type=Path, default=DEFAULT_T3_CKPT)
    ap.add_argument("--c1-teacher-ckpt", type=Path, default=DEFAULT_C1_TEACHER_CKPT)
    ap.add_argument("--c1-student-ckpt", type=Path, default=DEFAULT_C1_STUDENT_CKPT)
    ap.add_argument("--spk-ckpt", type=Path, default=DEFAULT_SPK_CKPT)
    ap.add_argument("--voc-cache", type=Path, default=DEFAULT_VOC_CACHE)
    ap.add_argument("--phonation-pack", type=Path, default=DEFAULT_PHON_PACK)
    ap.add_argument("--ckpt-dir", type=Path, default=DEFAULT_CKPT_DIR)
    ap.add_argument("--metrics-path", type=Path, default=DEFAULT_METRICS_PATH)
    ap.add_argument("--resume", type=Path, default=None)
    ap.add_argument("--seed", type=int, default=20261225)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    if args.smoke:
        args.steps = 12
        args.gan_start = 4
        args.eval_every = 12
        args.batch_size = 4
        args.batch_b = 2
        args.batch_c = 4
        args.gan_subbatch = 4
        args.vc_pairs = 2
        args.lr_warmup_steps = 4
        if Path(args.ckpt_dir) == DEFAULT_CKPT_DIR:
            args.ckpt_dir = OUTPUTS_DIR / "smoke_core23_t4_exp1"
        if Path(args.metrics_path) == DEFAULT_METRICS_PATH:
            args.metrics_path = OUTPUTS_DIR / "smoke_core23_t4_exp1" / "metrics.jsonl"
        if Path(args.t3_ckpt) == DEFAULT_T3_CKPT and (not DEFAULT_T3_CKPT.is_file()) and SMOKE_T3_CKPT.is_file():
            args.t3_ckpt = SMOKE_T3_CKPT

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark = True
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    for req_name, req_p in (
        ("Core 2.2 Warmstart", args.warmstart),
        ("Core 2.2 Ref", args.ref_ckpt),
        ("T3_v22 r9", args.t3_ckpt),
        ("Core 1.0 Teacher", args.c1_teacher_ckpt),
        ("Core 1.0 Student XL", args.c1_student_ckpt),
        ("Vox2Spk", args.spk_ckpt),
    ):
        if not Path(req_p).is_file():
            raise FileNotFoundError(f"Missing {req_name} checkpoint: {req_p}")

    ckpt_dir = Path(args.ckpt_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = Path(args.metrics_path)
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    if (not args.resume) and metrics_path.is_file():
        metrics_path.unlink()

    lane_a, lane_b, val_a, val_sing_a, phys_pool, d2_stop_spans, pool_audit = _build_t4_v23_pools(
        voc_cache_path=Path(args.voc_cache),
        phon_pack_path=Path(args.phonation_pack),
        phys_pool_clips=args.phys_pool_clips,
        sing_f0_p95_max=args.sing_f0_p95_max,
        smoke=args.smoke,
        seed=args.seed,
    )
    val_a_by_spk: dict[str, list[int]] = defaultdict(list)
    for vi, vrec in enumerate(val_a):
        val_a_by_spk[vrec["spk"]].append(vi)
    val_a_by_spk = dict(val_a_by_spk)

    gen = ConformerHybridHNM24k().to(device)
    mpd_24k = MultiPeriodDiscriminator24k(periods=(2, 3, 5, 7, 11)).to(device)
    mrd_24k = MultiResSTFTDiscriminator(resolutions=((2048, 512, 2048), (1024, 256, 1024), (512, 128, 512))).to(device)
    mrd_16k = MultiResSTFTDiscriminator(resolutions=((1024, 256, 1024), (512, 128, 512), (256, 64, 256))).to(device)

    mel_24k_fn = MultiScaleMelLossBand(
        sr=SR_24K, f_max=11500.0, specs=((2048, 480, 2048, 128), (1024, 240, 1024, 96), (512, 120, 512, 64))
    ).to(device)
    mel_16k_fn = MultiScaleMelLossBand(
        sr=SR_16K, f_max=7400.0, specs=((1024, 256, 1024, 80), (512, 128, 512, 64), (256, 64, 256, 48))
    ).to(device)
    lin_env_24k_fn = MultiResLinearSTFTAndEnvLoss().to(device)
    lin_env_16k_fn = MultiResLinearSTFTAndEnvLoss(resolutions=((1024, 240, 1024), (512, 120, 512), (256, 64, 256))).to(device)
    win_240 = torch.hann_window(240, device=device)
    win_240_norm = win_240 * (512.0 / win_240.sum().clamp_min(1e-6))
    win_160 = torch.hann_window(160, device=device)
    win_160_norm = win_160 * (512.0 / win_160.sum().clamp_min(1e-6))
    win_1024 = torch.hann_window(1024, device=device)
    win_2048 = torch.hann_window(2048, device=device)
    sw_f0 = _load_swift_f0_cls()(fmin=46.875, fmax=1200.0)

    spk_model = BrowserLightSpeakerEncoder(n_mels=80, channels=512, mfa_dim=640, emb_dim=512).to(device).eval()
    spk_model.load_state_dict(_extract_sd(torch.load(str(args.spk_ckpt), map_location=device, weights_only=False)), strict=True)
    spk_model.requires_grad_(False)

    wavlm = FrozenWavLM25()
    ac_fe = TorchAcoustic165Core2Frontend(device)

    t3_student = _BrowserStudentMasked().to(device).eval()
    t3_student.load_state_dict(_extract_sd(torch.load(str(args.t3_ckpt), map_location=device, weights_only=False)), strict=True)
    t3_student.requires_grad_(False)

    c1_teacher = Vox2TractM33Teacher().to(device).eval()
    c1_teacher.load_state_dict(_extract_sd(torch.load(str(args.c1_teacher_ckpt), map_location=device, weights_only=False)), strict=True)
    c1_teacher.requires_grad_(False)

    c1_student = BrowserLightM33Student(hidden=224, blocks=8, heads=4, conv_k=31).to(device).eval()
    c1_student.load_state_dict(_extract_sd(torch.load(str(args.c1_student_ckpt), map_location=device, weights_only=False)), strict=True)
    c1_student.requires_grad_(False)

    t2_probe = _T2LiveProbeCtx(smoke=args.smoke)

    wck = torch.load(str(args.warmstart), map_location=device, weights_only=False)
    warm_sd = wck.get("gen_ema", wck["gen"])
    rck = torch.load(str(args.ref_ckpt), map_location=device, weights_only=False)
    ref_sd = rck.get("gen_ema", rck["gen"])
    gen_ref = ConformerHybridHNM24k().to(device).eval()
    gen_ref.load_state_dict(ref_sd, strict=True)
    gen_ref.requires_grad_(False)
    del rck, ref_sd

    start_step = 0
    best_gate_score = float("inf")
    best_any_score = float("inf")
    best_gate_found = False
    best_metrics: dict[str, Any] = {}
    step0_baseline: dict[str, Any] = {}
    val0_max_cb: float | None = None
    unv_cl_hits_total = 0
    t3cl_hits_total = 0
    lane_a_cl_hits_total = 0
    lane_b_cl_hits_total = 0
    ck_res: dict[str, Any] | None = None
    if args.resume and Path(args.resume).is_file():
        ck_res = torch.load(str(args.resume), map_location=device, weights_only=False)
        gen.load_state_dict(ck_res["gen"], strict=True)
        gen_ema = copy.deepcopy(gen).eval()
        if "gen_ema" in ck_res:
            gen_ema.load_state_dict(ck_res["gen_ema"], strict=True)
        for nm, mod in (("mpd_24k", mpd_24k), ("mrd_24k", mrd_24k), ("mrd_16k", mrd_16k)):
            if nm in ck_res:
                mod.load_state_dict(ck_res[nm], strict=True)
        start_step = int(ck_res.get("step", 0))
        best_gate_found = bool(ck_res.get("best_gate_found", False))
        best_gate_score = float(ck_res.get("best_gate_score", float("inf")))
        best_any_score = float(ck_res.get("best_any_score", float("inf")))
        best_metrics = dict(ck_res.get("best_metrics", {}))
        step0_baseline = dict(ck_res.get("step0_baseline", {}))
        val0_max_cb = ck_res.get("val0_max_cb")
        unv_cl_hits_total = int(ck_res.get("unv_cl_hits_total", 0))
        t3cl_hits_total = int(ck_res.get("t3cl_hits_total", 0))
        lane_a_cl_hits_total = int(ck_res.get("lane_a_cl_hits_total", 0))
        lane_b_cl_hits_total = int(ck_res.get("lane_b_cl_hits_total", 0))
        print(f"[T4_v23] Resumed @ step {start_step} (gate_found={best_gate_found})", flush=True)
    else:
        gen.load_state_dict(warm_sd, strict=True)
        gen_ema = copy.deepcopy(gen).eval()
        for nm, mod in (("mpd_24k", mpd_24k), ("mrd_24k", mrd_24k), ("mrd_16k", mrd_16k)):
            if nm in wck:
                mod.load_state_dict(wck[nm], strict=False)
        print(f"[T4_v23] Warm-started strict=True from Core 2.2 r3 step={wck.get('step')}", flush=True)
    del wck, warm_sd

    for p in gen_ema.parameters():
        p.requires_grad_(False)

    noise_params, base_params = [], []
    for pname, p in gen.named_parameters():
        if not p.requires_grad:
            continue
        if pname.startswith("noise_mag_head."):
            noise_params.append(p)
        else:
            base_params.append(p)
    g_groups = [{"params": base_params, "lr": args.lr, "lr_mult": 1.0}]
    if noise_params:
        g_groups.append({"params": noise_params, "lr": args.lr * float(args.noise_lr_mult), "lr_mult": float(args.noise_lr_mult)})

    disc_params = list(mpd_24k.parameters()) + list(mrd_24k.parameters()) + list(mrd_16k.parameters())
    opt_g = torch.optim.AdamW(g_groups, betas=(0.8, 0.99), weight_decay=1e-4, fused=(device.type == "cuda"))
    opt_d = torch.optim.AdamW(disc_params, lr=args.lr, betas=(0.8, 0.99), weight_decay=1e-4, fused=(device.type == "cuda"))
    if ck_res is not None:
        if "opt_g" in ck_res:
            opt_g.load_state_dict(ck_res["opt_g"])
        if "opt_d" in ck_res:
            opt_d.load_state_dict(ck_res["opt_d"])

    total_steps = max(int(args.steps), start_step)
    bs_a, bs_b, bs_c = int(args.batch_size), int(args.batch_b), int(args.batch_c)
    gan_a = min(bs_a, int(args.gan_subbatch))
    gan_b = min(bs_b, max(2, int(args.gan_subbatch) // 2))

    cyc_w = torch.ones((1, 1, 33), device=device)
    cyc_w[:, :, :20] = 1.6
    for k_art in ("TCX", "TCY", "TTX", "TTY", "TBX", "TBY", "LP", "LD"):
        cyc_w[:, :, IDX[k_art]] = 2.0
    cyc_w[:, :, 20:] = 0.6
    cyc_w[:, :, IDX["PR"]] = 1.2
    cyc_w[:, :, IDX["VO"]] = 1.4
    cyc_w[:, :, IDX["RA"]] = 1.2
    cyc_w[:, :, IDX["ASP_G"]] = 1.2
    cyc_w[:, :, IDX["DP"]] = 0.3
    cyc_w[:, :, IDX["SHIM"]] = 0.3

    best_ckpt_name = "best.pt"
    last_lr = float(args.lr)

    def _run_full_eval(v0_cb: float | None) -> tuple[dict[str, Any], dict[str, Any]]:
        val_sp = evaluate_v5_core22_val(
            gen_ema, val_a, val_a_by_spk, mel_24k_fn, spk_model, wavlm, ac_fe, t3_student, c1_teacher, t2_probe,
            device, smoke=args.smoke, val0_max_cb=v0_cb,
        )
        val_sg = evaluate_v5_core23_singing_and_asp(
            gen_ema, val_sing_a, mel_24k_fn, spk_model, wavlm, ac_fe, t3_student, t2_probe, device, smoke=args.smoke,
        )
        merged = {**val_sp, **val_sg}
        merged["val_score_c22"] = val_sp["val_score"]
        merged["val_score_v23"] = _compute_core23_selection_score(val_sp, val_sg)
        voqs_a = audit_7_phonations_demo(gen_ema, t3_student, ac_fe, spk_model, device, sw_f0=sw_f0)
        return merged, voqs_a

    if start_step == 0:
        val0, voqs0 = _run_full_eval(None)
        val0_max_cb = float(val0["val_stu_max_cb_db"])
        step0_baseline = dict(val0)
        best_any_score = float(val0["val_score_v23"])
        if val0.get("gate_pass"):
            best_gate_found = True
            best_gate_score = best_any_score
        best_metrics = dict(val0)
        ck0 = {
            "step": 0,
            "arch_config": gen.get_arch_config(),
            "nsf_params": gen.glottis_nsf.get_nsf_params(),
            "best_gate_found": best_gate_found,
            "best_gate_score": best_gate_score,
            "best_any_score": best_any_score,
            "best_metrics": best_metrics,
            "step0_baseline": step0_baseline,
            "val0_max_cb": val0_max_cb,
            "gen": gen.state_dict(),
            "gen_ema": gen_ema.state_dict(),
            "mpd_24k": mpd_24k.state_dict(),
            "mrd_24k": mrd_24k.state_dict(),
            "mrd_16k": mrd_16k.state_dict(),
            **val0,
            "voqs_audit": voqs0,
        }
        _atomic_torch_save(ckpt_dir / "latest.pt", ck0)
        _atomic_torch_save(ckpt_dir / "best.pt", ck0)
        _append_jsonl_strict(metrics_path, {"step": 0, "lr": args.lr, **val0, "voqs_audit": voqs0, "time": time.time()})
        _write_t4_v23_progress(
            ckpt_dir, status="running", step=0, total_steps=total_steps, lr=args.lr,
            samples_per_sec=0.0, eta_minutes=0.0, best_ckpt=best_ckpt_name,
            counters={"unv_cl_hits": 0, "t3cl_hits": 0, "lane_a_cl_hits": 0, "lane_b_cl_hits": 0},
            metrics=val0, voqs_audit=voqs0,
        )
        print(f"[T4_v23 Step 0 Baseline] {json.dumps(val0, ensure_ascii=False)}", flush=True)

    prefetcher = Core23T4Prefetcher(
        lane_a, lane_b, phys_pool,
        bs_a=bs_a, bs_b=bs_b, bs_c=bs_c,
        phon_a_prob=args.phon_a_prob, phon_b_prob=args.phon_b_prob,
        sing_a_prob=args.sing_a_prob, sing_b_prob=args.sing_b_prob,
        sing_hi_frac=args.sing_hi_frac,
        lane_c_every=args.lane_c_every, gan_start=args.gan_start,
        start_step=start_step, total_steps=total_steps, seed=args.seed + start_step + 19,
    )

    t_start = time.perf_counter()
    acc = {
        k: torch.zeros((), device=device)
        for k in (
            "mel24", "mel16", "lin24", "v32", "hi_a", "unv_cl", "rms_a",
            "valley", "tilt", "lf_coh", "asp_dec",
            "w24", "w6", "vc_spk", "vc_l24", "sil", "env24", "cyc", "gang", "d",
        )
    }
    cnt_mel = cnt_w = cnt_vc = cnt_gan = cnt_cyc = cnt_asp = 0
    last_val: dict[str, Any] = dict(best_metrics)
    last_voqs: dict[str, Any] = dict(ck_res.get("voqs_audit", {})) if ck_res is not None else {}
    morph_rng = np.random.default_rng(args.seed + 919 + start_step)
    smoke_new_grad_norm = 0.0
    oom_streak = 0

    gen_params_list = [p for p in gen.parameters() if p.requires_grad]
    ema_params_list = [p for p in gen_ema.parameters()]

    try:
        for _ in range(start_step + 1, total_steps + 1):
            step, pack = prefetcher.next_batch()
            rel_step = step - start_step
            gen.train()
            mpd_24k.train()
            mrd_24k.train()
            mrd_16k.train()

            if args.lr_warmup_steps > 0 and step <= args.lr_warmup_steps:
                w_mult = 0.15 + 0.85 * (float(step) / float(args.lr_warmup_steps))
                lr_base = float(args.lr) * w_mult
            else:
                prog = float(max(0, step - args.lr_warmup_steps)) / float(max(1, total_steps - args.lr_warmup_steps))
                lr_base = float(args.lr_min) + 0.5 * (float(args.lr) - float(args.lr_min)) * (1.0 + math.cos(math.pi * min(1.0, prog)))
            last_lr = lr_base
            for pg in opt_g.param_groups:
                pg["lr"] = lr_base * float(pg.get("lr_mult", 1.0))
            for pg in opt_d.param_groups:
                pg["lr"] = lr_base

            use_c = bool(pack["use_c"])
            use_gan = step >= args.gan_start
            loss_d_val = None
            l_w6 = l_w24 = l_adv_g_step = l_cyc_c_step = l_vc_spk_step = l_vc_l24_step = l_asp_step = None
            finite_g = False

            try:
                ya_24 = pack["ya"].to(device, non_blocking=True)
                yb_16 = pack["yb"].to(device, non_blocking=True)
                is_phon_a = pack["is_phon_a"].to(device, non_blocking=True)
                is_phon_b = pack["is_phon_b"].to(device, non_blocking=True)
                is_sing_a = pack["is_sing_a"].to(device, non_blocking=True)
                is_sing_b = pack["is_sing_b"].to(device, non_blocking=True)
                f0_all = pack["f0_all"].to(device, non_blocking=True)
                v_all = pack["v_all"].to(device, non_blocking=True)
                spk_all = pack["spk_all"].to(device, non_blocking=True)

                # 1. Live Core 2.2 (65% T3_v22 r9 + 25% Core 1 Teacher + 10% Core 1 Student XL) M33 inference
                ya_16_real = resample_24k_to_16k_torch(ya_24)
                real_n = bs_a + bs_b
                with torch.no_grad():
                    w16_real_ab = torch.cat([ya_16_real, yb_16], dim=0)
                    t_ab = w16_real_ab.shape[1] // HOP_16K
                    vt_ab = torch.ones((real_n, t_ab), dtype=torch.bool, device=device)
                    f0_ab = f0_all[:real_n]
                    v_ab_b = v_all[:real_n] > 0.5
                    a165_ab, _ = ac_fe(w16_real_ab, vt_ab)
                    p4_ab = compute_pitch_cues_torch(w16_real_ab, f0_ab, v_ab_b)

                    u_draw = torch.rand(real_n, device=device)
                    use_t3 = u_draw < float(args.t3_prob)
                    use_c1t = (u_draw >= float(args.t3_prob)) & (u_draw < float(args.t3_prob) + float(args.c1_teacher_prob))
                    use_c1s = ~(use_t3 | use_c1t)
                    m_real_ab = torch.empty((real_n, t_ab, 33), dtype=torch.float32, device=device)

                    if bool(use_t3.any()):
                        idx_t3 = torch.nonzero(use_t3, as_tuple=False).squeeze(-1)
                        with torch.amp.autocast("cuda", dtype=torch.bfloat16) if device.type == "cuda" else torch.amp.autocast("cpu", enabled=False):
                            mt3, _ = t3_student(a165_ab.index_select(0, idx_t3), p4_ab.index_select(0, idx_t3), vt_ab.index_select(0, idx_t3))
                        m_real_ab.index_copy_(0, idx_t3, mt3.float().clamp(-1.0, 1.0))
                    if bool(use_c1t.any()):
                        idx_ct = torch.nonzero(use_c1t, as_tuple=False).squeeze(-1)
                        with torch.amp.autocast("cuda", dtype=torch.bfloat16) if device.type == "cuda" else torch.amp.autocast("cpu", enabled=False):
                            wl_ct = wavlm.extract(w16_real_ab.index_select(0, idx_ct))
                            mct, _ = c1_teacher(wl_ct, a165_ab.index_select(0, idx_ct), p4_ab.index_select(0, idx_ct), vt_ab.index_select(0, idx_ct))
                        m_real_ab.index_copy_(0, idx_ct, mct.float().clamp(-1.0, 1.0))
                    if bool(use_c1s.any()):
                        idx_cs = torch.nonzero(use_c1s, as_tuple=False).squeeze(-1)
                        with torch.amp.autocast("cuda", dtype=torch.bfloat16) if device.type == "cuda" else torch.amp.autocast("cpu", enabled=False):
                            mcs, _ = c1_student(a165_ab.index_select(0, idx_cs), p4_ab.index_select(0, idx_cs), vt_ab.index_select(0, idx_cs))
                        m_real_ab.index_copy_(0, idx_cs, mcs.float().clamp(-1.0, 1.0))

                if use_c and pack["mc"] is not None:
                    m_c = pack["mc"].to(device, non_blocking=True)
                    m_all = torch.cat([m_real_ab, m_c], dim=0)
                else:
                    m_all = m_real_ab

                # 2. Inject 12-regime VoQS counterfactual morphs into Lane C (prefer non-singing hosts when available)
                n_morph = 0
                morph_clean_mask = morph_airy_mask = morph_cyc_mask33 = None
                if use_c and args.voqs_morph_prob > 0.0:
                    n_morph = max(1, min(bs_c, bs_a, int(round(bs_c * float(args.voqs_morph_prob)))))
                    mm, fm, vm, sm, morph_clean_mask, morph_airy_mask, morph_cyc_mask33, _ = _build_voqs_morph_batch_core22(
                        m_all[:bs_a], f0_all[:bs_a], v_all[:bs_a], spk_all[:bs_a], n_morph, morph_rng
                    )
                    c0 = bs_a + bs_b
                    m_all = m_all.clone(); f0_all = f0_all.clone(); v_all = v_all.clone(); spk_all = spk_all.clone()
                    m_all[c0 : c0 + n_morph] = mm
                    f0_all[c0 : c0 + n_morph] = fm
                    v_all[c0 : c0 + n_morph] = vm
                    spk_all[c0 : c0 + n_morph] = sm

                # Component 1 (T3_v22-domain real-context stop-closure hybrids) + Component 3 (D1/D2 glottis bridge)
                n_t3cl = 0
                unv_cl_p_50_mask: torch.Tensor | None = None
                no_cl_phys_idx: torch.Tensor | None = None
                if use_c and bs_c > n_morph:
                    c0_p = real_n + n_morph
                    n_phys = bs_c - n_morph
                    n_t3cl_req = max(1, min(2, n_phys - 1)) if n_phys >= 2 else 0
                    unv_cl_t3cl_mask: torch.Tensor | None = None
                    if n_t3cl_req > 0 and d2_stop_spans:
                        m_tc, f_tc, v_tc, s_tc, mask_tc, n_built = _build_t3cl_hybrid_batch_core22(
                            m_all[:bs_a], f0_all[:bs_a], v_all[:bs_a], spk_all[:bs_a],
                            is_phon_a | is_sing_a, use_t3[:bs_a], d2_stop_spans, n_t3cl_req, morph_rng,
                        )
                        if n_built > 0:
                            n_t3cl = int(n_built)
                            if n_morph == 0:
                                m_all = m_all.clone(); f0_all = f0_all.clone(); v_all = v_all.clone(); spk_all = spk_all.clone()
                            m_all[c0_p : c0_p + n_t3cl] = m_tc
                            f0_all[c0_p : c0_p + n_t3cl] = f_tc
                            v_all[c0_p : c0_p + n_t3cl] = v_tc
                            spk_all[c0_p : c0_p + n_t3cl] = s_tc
                            unv_cl_t3cl_mask = mask_tc

                    vc_p_pre = v_all[c0_p:]
                    m_p_pre = m_all[c0_p:]
                    pr_p_pa_pre = 0.5 * (m_p_pre[..., IDX["PR"]].clamp(-1.0, 1.0) + 1.0) * 1600.0
                    ra_p_pre = m_p_pre[..., IDX["RA"]]
                    asp_g_p_pre = m_p_pre[..., IDX["ASP_G"]]
                    if pack["unv_cl_c"] is not None:
                        gt_unv_cl_p_50 = pack["unv_cl_c"][n_morph:].to(device, non_blocking=True) > 0.5
                    else:
                        gt_unv_cl_p_50 = torch.zeros_like(vc_p_pre, dtype=torch.bool)

                    unv_cl_p_50_mask = (
                        gt_unv_cl_p_50
                        & (vc_p_pre < 0.5)
                        & (pr_p_pa_pre >= 60.0)
                        & (ra_p_pre <= 0.05)
                        & (asp_g_p_pre <= -0.80)
                    )
                    if n_t3cl > 0 and unv_cl_t3cl_mask is not None:
                        unv_cl_p_50_mask = unv_cl_p_50_mask.clone()
                        unv_cl_p_50_mask[:n_t3cl] = unv_cl_t3cl_mask

                    if n_phys > n_t3cl and bool(unv_cl_p_50_mask[n_t3cl:].any()):
                        aug_clip = torch.zeros((n_phys, 1), dtype=torch.bool, device=device)
                        aug_vals: dict[str, torch.Tensor] = {
                            k: torch.zeros((n_phys, 1), dtype=torch.float32, device=device)
                            for k in ("XB", "XT", "CA", "FL", "RA", "JX", "REG")
                        }
                        ranges = {
                            "XB": (-0.22, 0.25), "XT": (-0.18, 0.25), "CA": (0.05, 0.18),
                            "FL": (-0.90, -0.68), "RA": (-0.25, 0.02), "JX": (0.35, 0.85), "REG": (-0.98, -0.85),
                        }
                        for bi_p in range(n_t3cl, n_phys):
                            if bool(unv_cl_p_50_mask[bi_p].any()) and float(morph_rng.random()) < 0.50:
                                aug_clip[bi_p, 0] = True
                                for k_aug, (lo_a, hi_a) in ranges.items():
                                    aug_vals[k_aug][bi_p, 0] = float(morph_rng.uniform(lo_a, hi_a))
                        if bool(aug_clip.any()):
                            aug_mask = unv_cl_p_50_mask & aug_clip
                            if n_morph == 0 and n_t3cl == 0:
                                m_all = m_all.clone()
                            for k_aug, (lo_a, hi_a) in ranges.items():
                                jit = torch.empty((n_phys, m_all.shape[1]), dtype=torch.float32, device=device).uniform_(-0.015, 0.015)
                                cand = (aug_vals[k_aug] + jit).clamp(max(-1.0, lo_a - 0.02), min(1.0, hi_a + 0.02))
                                m_all[c0_p:, :, IDX[k_aug]] = torch.where(aug_mask, cand, m_all[c0_p:, :, IDX[k_aug]])

                    if n_t3cl > 0:
                        t3cl_hits_total += int(unv_cl_p_50_mask[:n_t3cl].sum().item())
                    phys_has_cl = unv_cl_p_50_mask.any(dim=1).clone()
                    if n_t3cl > 0:
                        phys_has_cl[:n_t3cl] = True
                    no_cl_phys_idx = torch.nonzero(~phys_has_cl, as_tuple=False).squeeze(-1)

                if not bool(torch.isfinite(m_all).all()):
                    raise RuntimeError("Non-finite value in m_all before forward pass")

                # Core 2.3: Non-F0 M33 micro-jitter on voiced active real frames (F0, voiced, silence, unvoiced frozen!)
                m_in = m_all.clone()
                if args.m33_jitter_max > 0.0:
                    pr_ab_pa_pre = 0.5 * (m_all[:real_n, :, IDX["PR"]].clamp(-1.0, 1.0) + 1.0) * 1600.0
                    freeze_ab = (v_all[:real_n] < 0.5) | (pr_ab_pa_pre < 100.0)
                    m_in[:real_n] = apply_non_f0_m33_micro_jitter(
                        m_all[:real_n],
                        std_min=args.m33_jitter_min,
                        std_max=args.m33_jitter_max,
                        freeze_mask=freeze_ab,
                        prob=args.m33_jitter_prob,
                    )

                m_cat, f0_cat, v_cat, spk_cat = m_in, f0_all, v_all, spk_all

                # 3. Single fused FP32/TF32 Generator forward
                y_all_24, aux_all = _forward_v5_with_exc(gen, m_cat, f0_cat, v_cat, spk_cat)
                y_all_24 = y_all_24.float()
                nlm_all = aux_all["noise_log_mag"]
                har_all = aux_all["har_log_mag"]
                vg_all = aux_all["v_gate_100"]

                if use_c:
                    ya_fake, yb_fake_24, yc_fake = y_all_24.split([bs_a, bs_b, bs_c], dim=0)
                    nlm_a, nlm_b, nlm_c = nlm_all.split([bs_a, bs_b, bs_c], dim=0)
                    har_a, har_b, har_c = har_all.split([bs_a, bs_b, bs_c], dim=0)
                else:
                    ya_fake, yb_fake_24 = y_all_24.split([bs_a, bs_b], dim=0)
                    yc_fake = None
                    nlm_a, nlm_b = nlm_all.split([bs_a, bs_b], dim=0)
                    har_a, har_b = har_all.split([bs_a, bs_b], dim=0)
                    nlm_c = har_c = None

                y_all_16 = resample_24k_to_16k_torch(y_all_24)
                if use_c:
                    ya_fake_16, yb_fake_16, yc_fake_16 = y_all_16.split([bs_a, bs_b, bs_c], dim=0)
                else:
                    ya_fake_16, yb_fake_16 = y_all_16.split([bs_a, bs_b], dim=0)
                    yc_fake_16 = None

                def _up100(x_bt: torch.Tensor) -> torch.Tensor:
                    u = F.interpolate(x_bt.unsqueeze(1).float(), scale_factor=2.0, mode="linear", align_corners=False)
                    return F.pad(u, (0, 1), mode="replicate")

                t_cur = m_all.shape[1]
                pr_a_pa = 0.5 * (m_all[:bs_a, :, IDX["PR"]].clamp(-1.0, 1.0) + 1.0) * 1600.0
                ya_fr_rms = ya_24.view(bs_a, t_cur, HOP_24K).pow(2).mean(dim=-1).sqrt()
                ya_fake_fr_rms = ya_fake.view(bs_a, t_cur, HOP_24K).pow(2).mean(dim=-1).sqrt()
                sil_a_50 = (((ya_fr_rms < 0.0015) | ((ya_fr_rms < 0.0045) & (pr_a_pa < 90.0))) & (v_all[:bs_a] < 0.5)).float()
                sil_a_100 = _up100(sil_a_50)

                pr_b_pa = 0.5 * (m_all[bs_a:real_n, :, IDX["PR"]].clamp(-1.0, 1.0) + 1.0) * 1600.0
                yb_fr_rms = yb_16.view(bs_b, t_cur, HOP_16K).pow(2).mean(dim=-1).sqrt()
                yb_fake_fr_rms = yb_fake_16.view(bs_b, t_cur, HOP_16K).pow(2).mean(dim=-1).sqrt()
                sil_b_50 = (((yb_fr_rms < 0.0015) | ((yb_fr_rms < 0.0045) & (pr_b_pa < 90.0))) & (v_all[bs_a:real_n] < 0.5)).float()
                sil_b_100 = _up100(sil_b_50)

                m_a_tr = m_all[:bs_a]
                asp_a_100 = _up100((m_a_tr[..., IDX["ASP_G"]] + 1.0) * 0.5)
                ca_a_phys_100 = _up100(m_a_tr[..., IDX["CA"]] * 0.25)
                dp_a_phys_100 = _up100((m_a_tr[..., IDX["DP"]] + 1.0) * 0.5)

                m_b = m_all[bs_a:real_n]
                asp_b_100 = _up100((m_b[..., IDX["ASP_G"]] + 1.0) * 0.5)
                ca_b_phys_100 = _up100(m_b[..., IDX["CA"]] * 0.25)
                dp_b_phys_100 = _up100((m_b[..., IDX["DP"]] + 1.0) * 0.5)

                with torch.no_grad():
                    v_a = v_all[:bs_a]
                    v_b = v_all[bs_a:real_n]
                    sp_ra_10 = torch.stft(ya_24, n_fft=512, hop_length=240, win_length=240, window=win_240_norm, center=True, return_complex=True)
                    mr_a_10 = torch.log(torch.sqrt(sp_ra_10.real.square() + sp_ra_10.imag.square() + 1e-8).clamp_min(1e-5))
                    sp_rb_10 = torch.stft(yb_16, n_fft=512, hop_length=160, win_length=160, window=win_160_norm, center=True, return_complex=True)
                    mr_b_10 = torch.log(torch.sqrt(sp_rb_10.real.square() + sp_rb_10.imag.square() + 1e-8).clamp_min(1e-5))

                    ac_a_100 = _compute_frame_ac_peak_100hz(ya_24, SR_24K, 240)
                    ac_b_100 = _compute_frame_ac_peak_100hz(yb_16, SR_16K, 160)

                    # Exclude singing clips from speech stop-closure detector
                    speech_a_ok = (~is_phon_a) & (~is_sing_a)
                    speech_b_ok = (~is_phon_b) & (~is_sing_b)

                    v_raw_a_100 = F.pad((v_a < 0.5).float().repeat_interleave(2, dim=1).unsqueeze(1), (0, 1), mode="replicate")
                    vp_a = F.pad(v_raw_a_100, (1, 1), value=0.0)
                    unv_eroded_a_100 = (vp_a[:, :, :-2] > 0.5) & (vp_a[:, :, 1:-1] > 0.5) & (vp_a[:, :, 2:] > 0.5)
                    v_pos_a = 1.0 - v_raw_a_100
                    has_left_v_a = F.max_pool1d(F.pad(v_pos_a[:, :, :-1], (12, 0), value=0.0), kernel_size=12, stride=1) > 0.5
                    has_right_v_a = F.max_pool1d(F.pad(v_pos_a[:, :, 1:], (0, 12), value=0.0), kernel_size=12, stride=1) > 0.5
                    flank_v_a = has_left_v_a & has_right_v_a

                    vo_a_phys_100 = _up100(-0.1 + 0.8 * (m_a_tr[..., IDX["VO"]] + 1.0))
                    pr_a_pa_100 = _up100(pr_a_pa)
                    ra_a_100 = _up100(m_a_tr[..., IDX["RA"]])
                    unv_cl_a_raw = (
                        unv_eroded_a_100 & flank_v_a & speech_a_ok.view(bs_a, 1, 1) & (sil_a_100 < 0.5)
                        & (vo_a_phys_100 <= 0.05) & (pr_a_pa_100 >= 100.0) & (ra_a_100 <= 0.08)
                        & (asp_a_100 <= 0.10) & (dp_a_phys_100 <= 0.10) & (ac_a_100 < 0.52)
                        & (mr_a_10[:, 85:256, :].mean(dim=1, keepdim=True) < -4.5)
                        & (mr_a_10[:, 1:11, :].mean(dim=1, keepdim=True) < -0.3)
                    )
                    af = unv_cl_a_raw.float()
                    unv_cl_a_100 = ((af > 0.5) & ((F.pad(af[:, :, :-1], (1, 0), value=0.0) > 0.5) | (F.pad(af[:, :, 1:], (0, 1), value=0.0) > 0.5))).float()
                    unv_cl_a_right_100 = ((unv_cl_a_100 > 0.5) & (F.pad(unv_cl_a_100[:, :, 1:], (0, 1), value=1.0) < 0.5)).float()
                    unv_cl_a_main_100 = ((unv_cl_a_100 > 0.5) & (unv_cl_a_right_100 < 0.5)).float()

                    v_raw_b_100 = F.pad((v_b < 0.5).float().repeat_interleave(2, dim=1).unsqueeze(1), (0, 1), mode="replicate")
                    vp_b = F.pad(v_raw_b_100, (1, 1), value=0.0)
                    unv_eroded_b_100 = (vp_b[:, :, :-2] > 0.5) & (vp_b[:, :, 1:-1] > 0.5) & (vp_b[:, :, 2:] > 0.5)
                    v_pos_b = 1.0 - v_raw_b_100
                    has_left_v_b = F.max_pool1d(F.pad(v_pos_b[:, :, :-1], (12, 0), value=0.0), kernel_size=12, stride=1) > 0.5
                    has_right_v_b = F.max_pool1d(F.pad(v_pos_b[:, :, 1:], (0, 12), value=0.0), kernel_size=12, stride=1) > 0.5
                    flank_v_b = has_left_v_b & has_right_v_b

                    vo_b_phys_100 = _up100(-0.1 + 0.8 * (m_b[..., IDX["VO"]] + 1.0))
                    pr_b_pa_100 = _up100(pr_b_pa)
                    ra_b_100 = _up100(m_b[..., IDX["RA"]])
                    unv_cl_b_raw = (
                        unv_eroded_b_100 & flank_v_b & speech_b_ok.view(bs_b, 1, 1) & (sil_b_100 < 0.5)
                        & (vo_b_phys_100 <= 0.05) & (pr_b_pa_100 >= 100.0) & (ra_b_100 <= 0.08)
                        & (asp_b_100 <= 0.10) & (dp_b_phys_100 <= 0.10) & (ac_b_100 < 0.52)
                        & (mr_b_10[:, 128:231, :].mean(dim=1, keepdim=True) < -4.4)
                        & (mr_b_10[:, 1:16, :].mean(dim=1, keepdim=True) < -0.3)
                    )
                    bf = unv_cl_b_raw.float()
                    unv_cl_b_100 = ((bf > 0.5) & ((F.pad(bf[:, :, :-1], (1, 0), value=0.0) > 0.5) | (F.pad(bf[:, :, 1:], (0, 1), value=0.0) > 0.5))).float()
                    unv_cl_b_right_100 = ((unv_cl_b_100 > 0.5) & (F.pad(unv_cl_b_100[:, :, 1:], (0, 1), value=1.0) < 0.5)).float()
                    unv_cl_b_main_100 = ((unv_cl_b_100 > 0.5) & (unv_cl_b_right_100 < 0.5)).float()
                    unv_cl_ab_100 = torch.cat([unv_cl_a_100, unv_cl_b_100], dim=0)

                    m_a_24k_raw = unv_cl_a_main_100[:, 0, :-1].unsqueeze(-1).expand(-1, -1, 240).reshape(bs_a, -1)
                    m_a_24k = F.avg_pool1d(m_a_24k_raw.unsqueeze(1), kernel_size=97, stride=1, padding=48).squeeze(1).clamp(0.0, 1.0)
                    m_b_16k_raw = unv_cl_b_main_100[:, 0, :-1].unsqueeze(-1).expand(-1, -1, 160).reshape(bs_b, -1)
                    m_b_16k = F.avg_pool1d(m_b_16k_raw.unsqueeze(1), kernel_size=65, stride=1, padding=32).squeeze(1).clamp(0.0, 1.0)

                ya_fake_unhook = ya_fake * (1.0 - m_a_24k) + ya_24.detach() * m_a_24k
                yb_fake_16_unhook = yb_fake_16 * (1.0 - m_b_16k) + yb_16.detach() * m_b_16k
                ya_fake_16_unhook = resample_24k_to_16k_torch(ya_fake_unhook)

                # 4. Discriminator step
                if use_gan:
                    yc_gan_det = (
                        yc_fake[n_morph:].index_select(0, no_cl_phys_idx).detach()
                        if (yc_fake is not None and bs_c > n_morph and no_cl_phys_idx is not None and no_cl_phys_idx.numel() > 0)
                        else None
                    )
                    for p in disc_params:
                        p.requires_grad_(True)
                    opt_d.zero_grad(set_to_none=True)
                    ya_24_d = ya_24[:gan_a]
                    yb_16_d = lowpass_16k_matched(yb_16[:gan_b])
                    fake_24_pool = torch.cat([ya_fake_unhook[:gan_a].detach(), yc_gan_det], dim=0) if yc_gan_det is not None else ya_fake_unhook[:gan_a].detach()
                    r_mpd, f_mpd, _, _ = mpd_24k(ya_24_d, fake_24_pool)
                    r_mrd24, f_mrd24, _, _ = mrd_24k(ya_24_d, fake_24_pool)
                    r_mrd16, f_mrd16, _, _ = mrd_16k(yb_16_d, yb_fake_16_unhook[:gan_b].detach())
                    loss_d = lsgan_d_loss(r_mpd, f_mpd) + lsgan_d_loss(r_mrd24, f_mrd24) + 0.7 * lsgan_d_loss(r_mrd16, f_mrd16)
                    if torch.isfinite(loss_d):
                        loss_d.backward()
                        torch.nn.utils.clip_grad_norm_(disc_params, 5.0)
                        opt_d.step()
                        loss_d_val = loss_d.detach()

                # 5. Generator step
                opt_g.zero_grad(set_to_none=True)
                loss_mel24 = mel_24k_fn(ya_fake_unhook, ya_24)
                loss_mel16 = mel_16k_fn(yb_fake_16_unhook, yb_16)

                # Core 2.3: GT-cleanliness-adaptive dual-band valley + glottal tilt + LF cycle coherence
                non_cl_a_50 = (unv_cl_a_main_100[:, 0, :-1].view(bs_a, t_cur, 2).amax(dim=-1) < 0.5) & (sil_a_50 < 0.5)
                l_valley_24, l_tilt_24 = interharmonic_valley_and_tilt_loss_24k(
                    ya_fake_unhook, ya_24, f0_all[:bs_a], v_all[:bs_a],
                    high_f0_boost=0.55, frame_extra_mask=non_cl_a_50,
                )
                l_lf_coh_24 = lf_cycle_coherence_loss_24k(
                    ya_fake_unhook, ya_24, f0_all[:bs_a], v_all[:bs_a],
                    frame_extra_mask=non_cl_a_50,
                )

                # Core 2.3: Paired single-factor ASP_G decoupling loss (every asp_dec_every steps)
                l_asp_dec = l_valley_24.new_zeros(())
                if args.asp_dec_weight > 0.0 and args.asp_dec_every > 0 and (step % args.asp_dec_every == 0):
                    n_dec = min(2, bs_a)
                    l_asp_dec = compute_paired_asp_decouple_loss(
                        gen,
                        m_all[:n_dec],
                        f0_all[:n_dec],
                        v_all[:n_dec],
                        spk_all[:n_dec],
                        aux_all["exc_log_mag"][:n_dec],
                        har_a[:n_dec],
                        nlm_a[:n_dec],
                        morph_rng,
                    )
                    l_asp_step = l_asp_dec.detach()

                if args.smoke and ya_fake_unhook.requires_grad:
                    g_new = torch.autograd.grad(
                        l_valley_24 + l_tilt_24 + l_lf_coh_24, ya_fake_unhook, retain_graph=True, allow_unused=True
                    )[0]
                    if g_new is not None:
                        smoke_new_grad_norm = max(smoke_new_grad_norm, float(g_new.abs().sum().detach()))

                with torch.amp.autocast("cuda", dtype=torch.bfloat16) if device.type == "cuda" else torch.amp.autocast("cpu", enabled=False):
                    e_all = _extract_speaker_emb_torch(spk_model, y_all_16)
                cos_all = (e_all * F.normalize(spk_all, p=2, dim=-1)).sum(-1)
                v_mask_a = (v_all[:bs_a].mean(dim=-1) > 0.25).float()
                v_mask_b = (v_all[bs_a:real_n].mean(dim=-1) > 0.25).float()
                l_spk_a = (((1.0 - cos_all[:bs_a]) * v_mask_a).sum() / v_mask_a.sum().clamp_min(1.0)) * (v_mask_a.sum() > 0.5).float()
                l_spk_b = (((1.0 - cos_all[bs_a:real_n]) * v_mask_b).sum() / v_mask_b.sum().clamp_min(1.0)) * (v_mask_b.sum() > 0.5).float()
                if use_c:
                    cos_c = cos_all[real_n:]
                    v_mask_c = (v_all[real_n:].mean(dim=-1) > 0.15).float()
                    if n_morph > 0 and bs_c > n_morph:
                        v_m, v_p = v_mask_c[:n_morph], v_mask_c[n_morph:]
                        l_spk_cm = (((1.0 - cos_c[:n_morph]) * v_m).sum() / v_m.sum().clamp_min(1.0)) * (v_m.sum() > 0.5).float()
                        l_spk_cp = (((1.0 - cos_c[n_morph:]) * v_p).sum() / v_p.sum().clamp_min(1.0)) * (v_p.sum() > 0.5).float()
                        loss_spk = l_spk_a + 0.80 * l_spk_b + 0.35 * l_spk_cm + 0.55 * l_spk_cp
                    else:
                        loss_spk_c = (((1.0 - cos_c) * v_mask_c).sum() / v_mask_c.sum().clamp_min(1.0)) * (v_mask_c.sum() > 0.5).float()
                        loss_spk = l_spk_a + 0.80 * l_spk_b + 0.35 * loss_spk_c
                else:
                    loss_spk = l_spk_a + 0.80 * l_spk_b

                l_lin24, l_env24 = lin_env_24k_fn(ya_fake_unhook, ya_24)
                l_lin16, l_env16 = lin_env_16k_fn(yb_fake_16_unhook, yb_16)

                dc_global = ya_fake.mean(dim=-1).abs().mean() + yb_fake_24.mean(dim=-1).abs().mean()
                dc_win = F.avg_pool1d(ya_fake.unsqueeze(1), kernel_size=960, stride=480).abs().mean()
                l_dc = 0.5 * dc_global + 0.5 * dc_win

                sil_a_24k = sil_a_50.unsqueeze(-1).expand(-1, -1, HOP_24K).reshape(bs_a, t_cur * HOP_24K)
                sil_a_cnt = sil_a_24k.sum()
                l_sil_wav = ((ya_fake.abs() * sil_a_24k).sum() / sil_a_cnt.clamp_min(1.0)) * (sil_a_cnt > 32.0).float()

                sil_100_cnt = sil_a_100.sum()
                l_sil_nlm_a = ((F.relu(nlm_a + 9.5) * sil_a_100).sum() / (sil_100_cnt.clamp_min(1.0) * 513.0)) * (sil_100_cnt > 1.0).float()
                sil_b_cnt = sil_b_100.sum()
                l_sil_nlm_b = ((F.relu(nlm_b + 9.5) * sil_b_100).sum() / (sil_b_cnt.clamp_min(1.0) * 513.0)) * (sil_b_cnt > 1.0).float()
                l_sil_nlm = l_sil_nlm_a + 0.5 * l_sil_nlm_b

                act_rms_a = ((v_all[:bs_a] > 0.5) & (ya_fr_rms > 0.015)).float()
                act_rms_b = ((v_all[bs_a:real_n] > 0.5) & (yb_fr_rms > 0.015)).float()
                l_rms_a = (
                    F.smooth_l1_loss(torch.log(ya_fake_fr_rms.clamp_min(1e-4)), torch.log(ya_fr_rms.clamp_min(1e-4)), beta=0.15, reduction="none") * act_rms_a
                ).sum() / act_rms_a.sum().clamp_min(1.0) * (act_rms_a.sum() > 0.5).float()
                l_rms_b = (
                    F.smooth_l1_loss(torch.log(yb_fake_fr_rms.clamp_min(1e-4)), torch.log(yb_fr_rms.clamp_min(1e-4)), beta=0.15, reduction="none") * act_rms_b
                ).sum() / act_rms_b.sum().clamp_min(1.0) * (act_rms_b.sum() > 0.5).float()
                l_active_rms = 0.8 * l_rms_a + 0.4 * l_rms_b

                # Hard voiced noise ceiling only on speech (singing uses GT-adaptive interharmonic_valley_loss!)
                l_v32_noise = l_lin24.new_zeros(())
                non_phon_sing_a = ((~is_phon_a) & (~is_sing_a)).float().view(bs_a, 1, 1)
                cln_a_mask = (
                    (vg_all[:bs_a] > 0.45) & (asp_a_100 < 0.025) & (ca_a_phys_100 < 0.025) & (dp_a_phys_100 < 0.15)
                ).float() * non_phon_sing_a
                if float(cln_a_mask.sum()) > 1.0:
                    ceil_a_mid = torch.maximum(har_a[:, 170:256, :].detach() - 1.3, har_a.new_full((), -4.6))
                    ex_a_mid = F.relu(nlm_a[:, 170:256, :] - ceil_a_mid).square()
                    ceil_a_hi = torch.maximum(har_a[:, 256:, :].detach() - 1.5, har_a.new_full((), -4.8))
                    ex_a_hi = F.relu(nlm_a[:, 256:, :] - ceil_a_hi).square()
                    l_v32_noise = l_v32_noise + 0.6 * ((ex_a_mid * cln_a_mask).sum() / (cln_a_mask.sum().clamp_min(1.0) * 86.0))
                    l_v32_noise = l_v32_noise + 0.8 * ((ex_a_hi * cln_a_mask).sum() / (cln_a_mask.sum().clamp_min(1.0) * 257.0))

                non_sing_b = (~is_sing_b).float().view(bs_b, 1, 1)
                cln_b_mask = (
                    (vg_all[bs_a:real_n] > 0.45) & (asp_b_100 < 0.025) & (ca_b_phys_100 < 0.025) & (dp_b_phys_100 < 0.15)
                ).float() * non_sing_b
                if float(cln_b_mask.sum()) > 1.0:
                    ceil_b = torch.maximum(har_b[:, 256:, :].detach() - 1.5, har_b.new_full((), -4.6))
                    ex_b = F.relu(nlm_b[:, 256:, :] - ceil_b).square()
                    l_v32_noise = l_v32_noise + 0.6 * ((ex_b * cln_b_mask).sum() / (cln_b_mask.sum().clamp_min(1.0) * 257.0))

                l_v32_clean_c = l_lin24.new_zeros(())
                if use_c and n_morph > 0 and morph_clean_mask is not None and nlm_c is not None and har_c is not None:
                    c0_n = real_n
                    c1_n = c0_n + n_morph
                    pr_c_100 = _up100((m_all[c0_n:c1_n, :, IDX["PR"]] + 1.0) * 0.5)
                    cm = morph_clean_mask[:, None, None] * (vg_all[c0_n:c1_n] > 0.30).float() * (pr_c_100 > 0.08).float()
                    if float(cm.sum()) > 1.0:
                        ceil_c_mid = torch.maximum(har_c[:n_morph, 150:, :].detach() - 1.7, har_c.new_full((), -4.6))
                        ex_c_mid = F.relu(nlm_c[:n_morph, 150:, :] - ceil_c_mid).square()
                        ceil_c_hi = torch.maximum(har_c[:n_morph, 256:, :].detach() - 1.9, har_c.new_full((), -4.9))
                        ex_c_hi = F.relu(nlm_c[:n_morph, 256:, :] - ceil_c_hi).square()
                        l_v32_clean_c = (
                            0.8 * ((ex_c_mid * cm).sum() / (cm.sum().clamp_min(1.0) * 363.0))
                            + 1.2 * ((ex_c_hi * cm).sum() / (cm.sum().clamp_min(1.0) * 257.0))
                        )

                f_sub_bins = (torch.arange(1, 16, device=device, dtype=torch.float32) * (float(SR_24K) / 1024.0)).view(1, 15, 1)
                f0_ab_100 = _up100(f0_all[:real_n])
                v_ab_100 = _up100(v_all[:real_n])
                dp_ab_100 = _up100((m_all[:real_n, :, IDX["DP"]] + 1.0) * 0.5)
                sf_fr = ((v_ab_100 > 0.70) & (f0_ab_100 >= 105.0) & (dp_ab_100 < 0.15)).float()
                sub_m = torch.sigmoid((0.50 * f0_ab_100 - f_sub_bins) / 6.0) * sf_fr

                sp_fa = torch.stft(ya_fake, n_fft=1024, hop_length=240, win_length=1024, window=win_1024, center=True, return_complex=True)
                sp_fb = torch.stft(yb_fake_16, n_fft=1024, hop_length=160, win_length=1024, window=win_1024, center=True, return_complex=True)
                with torch.no_grad():
                    sp_ra = torch.stft(ya_24, n_fft=1024, hop_length=240, win_length=1024, window=win_1024, center=True, return_complex=True)
                    mr_a = torch.log(torch.sqrt(sp_ra.real.square() + sp_ra.imag.square() + 1e-8).clamp_min(1e-5))
                    pre_on_a = torch.zeros_like(v_a); pre_on_a[:, :-1] = ((v_a[:, :-1] < 0.5) & (v_a[:, 1:] > 0.5)).float()
                    post_off_a = torch.zeros_like(v_a); post_off_a[:, 1:] = ((v_a[:, 1:] < 0.5) & (v_a[:, :-1] > 0.5)).float()
                    unv_50_a = ((v_a < 0.5) & (pre_on_a < 0.5) & (post_off_a < 0.5)).float()
                    unv_a_100 = (F.pad(F.interpolate(unv_50_a.unsqueeze(1), scale_factor=2.0, mode="nearest"), (0, 1), mode="replicate") > 0.5).float()
                    obs_a_mask = ((unv_a_100 > 0.5) & (mr_a[:, 85:341, :].mean(dim=1, keepdim=True) > -5.5)).float()
                    obs_a_cnt = obs_a_mask.sum()
                    obs_a_active = (obs_a_cnt > 1.0).float()

                    sp_rb = torch.stft(yb_16, n_fft=1024, hop_length=160, win_length=1024, window=win_1024, center=True, return_complex=True)
                    mr_b = torch.log(torch.sqrt(sp_rb.real.square() + sp_rb.imag.square() + 1e-8).clamp_min(1e-5))
                    pre_on_b = torch.zeros_like(v_b); pre_on_b[:, :-1] = ((v_b[:, :-1] < 0.5) & (v_b[:, 1:] > 0.5)).float()
                    post_off_b = torch.zeros_like(v_b); post_off_b[:, 1:] = ((v_b[:, 1:] < 0.5) & (v_b[:, :-1] > 0.5)).float()
                    unv_50_b = ((v_b < 0.5) & (pre_on_b < 0.5) & (post_off_b < 0.5)).float()
                    unv_b_100 = (F.pad(F.interpolate(unv_50_b.unsqueeze(1), scale_factor=2.0, mode="nearest"), (0, 1), mode="replicate") > 0.5).float()
                    obs_b_mask = ((unv_b_100 > 0.5) & (mr_b[:, 128:461, :].mean(dim=1, keepdim=True) > -5.5)).float()
                    obs_b_cnt = obs_b_mask.sum()
                    obs_b_active = (obs_b_cnt > 1.0).float()

                    unv_cl_a_sup = ((unv_cl_a_main_100 > 0.5) & (ac_a_100 < 0.45) & (ra_a_100 <= 0.05) & (mr_a_10[:, 1:11, :].mean(dim=1, keepdim=True) < -0.8)).float()
                    unv_cl_b_sup = ((unv_cl_b_main_100 > 0.5) & (ac_b_100 < 0.45) & (ra_b_100 <= 0.05) & (mr_b_10[:, 1:16, :].mean(dim=1, keepdim=True) < -0.8)).float()

                    act_a_50 = (ya_fr_rms > 0.004).float()
                    act_a_100 = _up100(act_a_50).squeeze(1) * (v_ab_100[:bs_a, 0, :] > 0.5).float()
                    act_b_50 = (yb_fr_rms > 0.004).float()
                    act_b_100 = _up100(act_b_50).squeeze(1) * (v_ab_100[bs_a:real_n, 0, :] > 0.5).float()
                    fb_ok_a = (mr_a[:, 341:512, :].mean(dim=(1, 2)) > (mr_a[:, 171:341, :].mean(dim=(1, 2)) - 2.0)).float()

                mf_a = torch.log(torch.sqrt(sp_fa.real.square() + sp_fa.imag.square() + 1e-8).clamp_min(1e-5))
                mf_b = torch.log(torch.sqrt(sp_fb.real.square() + sp_fb.imag.square() + 1e-8).clamp_min(1e-5))

                l_obs_a = (((mf_a[:, 64:384, :] - mr_a[:, 64:384, :]).abs() * obs_a_mask).sum() / (obs_a_cnt.clamp_min(1.0) * 320.0)) * obs_a_active
                l_obs_b = (((mf_b[:, 96:461, :] - mr_b[:, 96:461, :]).abs() * obs_b_mask).sum() / (obs_b_cnt.clamp_min(1.0) * 365.0)) * obs_b_active
                l_obs = l_obs_a + 0.65 * l_obs_b

                cla_cnt = unv_cl_a_sup.sum()
                if float(cla_cnt.item()) > 0.5:
                    sp_fa_10 = torch.stft(ya_fake, n_fft=512, hop_length=240, win_length=240, window=win_240_norm, center=True, return_complex=True)
                    mf_a_10 = torch.log(torch.sqrt(sp_fa_10.real.square() + sp_fa_10.imag.square() + 1e-8).clamp_min(1e-5))
                    l_unv_cl_a = (
                        1.20 * ((_huber_pos(nlm_a[:, :22, :] + 8.4) * unv_cl_a_sup).sum() / (cla_cnt.clamp_min(1.0) * 22.0))
                        + 0.40 * ((_huber_pos(mf_a_10[:, 1:11, :] + 3.55) * unv_cl_a_sup).sum() / (cla_cnt.clamp_min(1.0) * 10.0))
                        + 0.30 * ((_huber_pos(har_a[:, 1:22, :] + 6.5) * unv_cl_a_sup).sum() / (cla_cnt.clamp_min(1.0) * 21.0))
                    )
                else:
                    l_unv_cl_a = l_lin24.new_zeros(())

                clb_cnt = unv_cl_b_sup.sum()
                if float(clb_cnt.item()) > 0.5:
                    sp_fb_10 = torch.stft(yb_fake_16, n_fft=512, hop_length=160, win_length=160, window=win_160_norm, center=True, return_complex=True)
                    mf_b_10 = torch.log(torch.sqrt(sp_fb_10.real.square() + sp_fb_10.imag.square() + 1e-8).clamp_min(1e-5))
                    l_unv_cl_b = (
                        1.20 * ((_huber_pos(nlm_b[:, :22, :] + 8.4) * unv_cl_b_sup).sum() / (clb_cnt.clamp_min(1.0) * 22.0))
                        + 0.40 * ((_huber_pos(mf_b_10[:, 1:16, :] + 3.55) * unv_cl_b_sup).sum() / (clb_cnt.clamp_min(1.0) * 15.0))
                        + 0.30 * ((_huber_pos(har_b[:, 1:22, :] + 6.5) * unv_cl_b_sup).sum() / (clb_cnt.clamp_min(1.0) * 21.0))
                    )
                else:
                    l_unv_cl_b = l_lin24.new_zeros(())
                l_unv_cl_ab = 0.60 * l_unv_cl_a + 0.40 * l_unv_cl_b

                sub_m_a, sub_m_b = sub_m[:bs_a], sub_m[bs_a:real_n]
                ceil_sub_a = torch.maximum(mr_a[:, 1:16, :] + 0.25, mr_a.new_full((), -5.0))
                k_idx = torch.arange(1, 16, device=device)
                b_lo = (k_idx * 3) // 2
                b_hi = (k_idx * 3 + 1) // 2
                mr_b_sub = torch.maximum(mr_b[:, b_lo, :], mr_b[:, b_hi, :])
                ceil_sub_b = torch.maximum(mr_b_sub + 0.35, mr_b.new_full((), -5.0))
                f_ab = aux_all["f_cos"][:real_n, 1:16, :].square() + aux_all["f_sin"][:real_n, 1:16, :].square()
                l_subf0_har = (
                    (F.relu(har_a[:, 1:16, :] - ceil_sub_a).square() * sub_m_a).sum() / sub_m_a.sum().clamp_min(1.0)
                    + (F.relu(har_b[:, 1:16, :] - ceil_sub_b).square() * sub_m_b).sum() / sub_m_b.sum().clamp_min(1.0)
                    + 0.15 * ((f_ab[:bs_a] * sub_m_a).sum() / sub_m_a.sum().clamp_min(1.0))
                )
                v_cont_100 = ((vg_all[:, :, 2:] > 0.70) & (vg_all[:, :, 1:-1] > 0.70) & (vg_all[:, :, :-2] > 0.70)).float()
                d2_nlm = nlm_all[:, :48, 2:] - 2.0 * nlm_all[:, :48, 1:-1] + nlm_all[:, :48, :-2]
                d2_har_sub = har_all[:real_n, 1:16, 2:] - 2.0 * har_all[:real_n, 1:16, 1:-1] + har_all[:real_n, 1:16, :-2]
                sub_m_mid = sub_m[:, :, 1:-1] * v_cont_100[:real_n]
                sub_mid_cnt = sub_m_mid.sum()
                l_d2_nlm = (d2_nlm.square() * v_cont_100).sum() / (v_cont_100.sum().clamp_min(1.0) * 48.0)
                l_d2_sub = ((d2_har_sub.square() * sub_m_mid).sum() / sub_mid_cnt.clamp_min(1.0)) * (sub_mid_cnt > 1.0).float()
                l_d2_100 = l_d2_nlm + 0.5 * l_d2_sub

                sf_loa = torch.stft(ya_fake, n_fft=2048, hop_length=240, win_length=2048, window=win_2048, center=True, return_complex=True)
                sf_lob = torch.stft(yb_fake_16, n_fft=2048, hop_length=160, win_length=2048, window=win_2048, center=True, return_complex=True)
                with torch.no_grad():
                    sr_loa = torch.stft(ya_24, n_fft=2048, hop_length=240, win_length=2048, window=win_2048, center=True, return_complex=True)
                    sr_lob = torch.stft(yb_16, n_fft=2048, hop_length=160, win_length=2048, window=win_2048, center=True, return_complex=True)
                    mr_loa = torch.log(torch.sqrt(sr_loa.real.square() + sr_loa.imag.square() + 1e-8).clamp_min(1e-5))[:, 1:52, :]
                    mr_lob = torch.log(torch.sqrt(sr_lob.real.square() + sr_lob.imag.square() + 1e-8).clamp_min(1e-5))[:, 1:78, :]
                    vg_ok_a = ((vg_all[:bs_a].detach() > 0.70) & (v_ab_100[:bs_a] > 0.70)).float()
                    vg_ok_b = ((vg_all[bs_a:real_n].detach() > 0.70) & (v_ab_100[bs_a:real_n] > 0.70)).float()
                    va_core_201 = (-F.max_pool1d(-vg_ok_a, kernel_size=9, stride=1, padding=4) > 0.5).float()
                    vb_core_201 = (-F.max_pool1d(-vg_ok_b, kernel_size=13, stride=1, padding=6) > 0.5).float()
                    va_core_199 = va_core_201[:, :, 1:-1]
                    vb_core_199 = vb_core_201[:, :, 1:-1]
                mf_loa = torch.log(torch.sqrt(sf_loa.real.square() + sf_loa.imag.square() + 1e-8).clamp_min(1e-5))[:, 1:52, :]
                mf_lob = torch.log(torch.sqrt(sf_lob.real.square() + sf_lob.imag.square() + 1e-8).clamp_min(1e-5))[:, 1:78, :]
                d2_loa = (mf_loa[:, :, 2:] - 2.0 * mf_loa[:, :, 1:-1] + mf_loa[:, :, :-2]) - (mr_loa[:, :, 2:] - 2.0 * mr_loa[:, :, 1:-1] + mr_loa[:, :, :-2])
                d2_lob = (mf_lob[:, :, 2:] - 2.0 * mf_lob[:, :, 1:-1] + mf_lob[:, :, :-2]) - (mr_lob[:, :, 2:] - 2.0 * mr_lob[:, :, 1:-1] + mr_lob[:, :, :-2])
                l_lo_a = (((mf_loa - mr_loa).abs() * va_core_201).sum() / (va_core_201.sum().clamp_min(1.0) * 51.0)) * (va_core_201.sum() > 1.0).float()
                l_lo_b = (((mf_lob - mr_lob).abs() * vb_core_201).sum() / (vb_core_201.sum().clamp_min(1.0) * 77.0)) * (vb_core_201.sum() > 1.0).float()
                l_d2_a = ((d2_loa.abs() * va_core_199).sum() / (va_core_199.sum().clamp_min(1.0) * 51.0)) * (va_core_199.sum() > 1.0).float()
                l_d2_b = ((d2_lob.abs() * vb_core_199).sum() / (vb_core_199.sum().clamp_min(1.0) * 77.0)) * (vb_core_199.sum() > 1.0).float()
                l_lo_comb = l_lo_a + 0.7 * l_lo_b + 0.15 * (l_d2_a + 0.7 * l_d2_b)

                ha_w = act_a_100 * (~is_phon_a).float().unsqueeze(-1) * fb_ok_a.unsqueeze(-1)
                ha_cnt = ha_w.sum().clamp_min(1.0)
                ha_act = (ha_w.sum() > 1.0).float()
                m48_r, m48_f = mr_a[:, 171:341, :].mean(dim=1), mf_a[:, 171:341, :].mean(dim=1)
                m812_r, m812_f = mr_a[:, 341:512, :].mean(dim=1), mf_a[:, 341:512, :].mean(dim=1)
                l_hi_fr = (0.65 * ((m48_f - m48_r).abs() * ha_w).sum() + 0.35 * ((m812_f - m812_r).abs() * ha_w).sum()) / ha_cnt
                u_den = ha_w.sum(dim=1).clamp_min(1.0)
                l_hi_utt = (0.65 * ((((m48_f - m48_r) * ha_w).sum(dim=1) / u_den).abs() * (ha_w.sum(dim=1) > 1.0).float()).mean()
                            + 0.35 * ((((m812_f - m812_r) * ha_w).sum(dim=1) / u_den).abs() * (ha_w.sum(dim=1) > 1.0).float()).mean())
                l_hi4_12k_a = 0.5 * (l_hi_fr + l_hi_utt) * ha_act

                hb_cnt = act_b_100.sum().clamp_min(1.0)
                hb_act = (act_b_100.sum() > 1.0).float()
                mb_r, mb_f = mr_b[:, 256:474, :].mean(dim=1), mf_b[:, 256:474, :].mean(dim=1)
                l_hi4_7k_b = (((mb_f - mb_r).abs() * act_b_100).sum() / hb_cnt) * hb_act

                # Frozen Core 2.2 r3 (`gen_ref`) 3-Zone Head-Space Anchor (speech & VoQS/closures preserved; singing unhooked!)
                l_ref_anchor = l_lin24.new_zeros(())
                l_unv_cl_c = l_lin24.new_zeros(())
                elm_all = aux_all["exc_log_mag"]
                trans_50_p: torch.Tensor | None = None
                unv_cl_p_cnt = 0
                if use_c and n_morph > 0 and nlm_c is not None and har_c is not None:
                    c0_m = real_n
                    idx_src = torch.arange(n_morph, device=device, dtype=torch.long) % bs_a
                    with torch.no_grad():
                        rlm_s, rduc_s, rdus_s, rfc_s, rfs_s, rnlm_s, _ = gen_ref.predict_heads(
                            m_cat.index_select(0, idx_src), f0_cat.index_select(0, idx_src),
                            v_cat.index_select(0, idx_src), spk_cat.index_select(0, idx_src),
                            elm_all.index_select(0, idx_src),
                        )
                        ya_ref_base = _synth_from_heads_v5(
                            gen_ref, rlm_s, rduc_s, rdus_s, rfc_s, rfs_s, rnlm_s,
                            aux_all["exc_u_cos"].index_select(0, idx_src),
                            aux_all["exc_u_sin"].index_select(0, idx_src),
                            aux_all["n_wb"].index_select(0, idx_src),
                            yc_fake.shape[-1],
                        )
                        g_vals = torch.ones((n_morph,), device=device, dtype=torch.float32)
                        valid_g = torch.zeros((n_morph,), device=device, dtype=torch.bool)
                        for bi_g in range(n_morph):
                            si = int(idx_src[bi_g].item())
                            if not bool(is_phon_a[si].item()):
                                act_v = (v_all[si] > 0.5) & (ya_fr_rms[si] > 0.015)
                                if int(act_v.sum().item()) >= 12:
                                    ref_fr_rms = ya_ref_base[bi_g].view(t_cur, HOP_24K).pow(2).mean(dim=-1).sqrt()
                                    r_real = float(ya_fr_rms[si][act_v].pow(2).mean().sqrt().item())
                                    r_ref = float(ref_fr_rms[act_v].pow(2).mean().sqrt().item())
                                    if r_real >= 0.01 and r_ref >= 0.01:
                                        g_vals[bi_g] = max(0.93, min(1.07, r_real / r_ref))
                                        valid_g[bi_g] = True
                        if valid_g.any() and (not bool(valid_g.all())):
                            g_vals[~valid_g] = g_vals[valid_g].mean()

                        rlm_m, rduc_m, rdus_m, rfc_m, rfs_m, rnlm_m, rvg_m = gen_ref.predict_heads(
                            m_cat[c0_m : c0_m + n_morph], f0_cat[c0_m : c0_m + n_morph],
                            v_cat[c0_m : c0_m + n_morph], spk_cat[c0_m : c0_m + n_morph],
                            elm_all[c0_m : c0_m + n_morph],
                        )
                        yc_ref_morph = _synth_from_heads_v5(
                            gen_ref, rlm_m, rduc_m, rdus_m, rfc_m, rfs_m, rnlm_m,
                            aux_all["exc_u_cos"][c0_m : c0_m + n_morph],
                            aux_all["exc_u_sin"][c0_m : c0_m + n_morph],
                            aux_all["n_wb"][c0_m : c0_m + n_morph],
                            yc_fake.shape[-1],
                        )
                        g_eff = torch.where(morph_clean_mask > 0.5, g_vals, torch.ones_like(g_vals))
                        pr_m_pa = 0.5 * (m_cat[c0_m : c0_m + n_morph, :, IDX["PR"]].clamp(-1.0, 1.0) + 1.0) * 1600.0
                        sp_m_100 = (_up100(pr_m_pa) > 64.0).float()
                        log_g = torch.log(g_eff).view(n_morph, 1, 1)
                        rlm_m_cal = (rlm_m + log_g * sp_m_100).clamp(-11.5, 4.5)
                        rnlm_m_cal = (rnlm_m + log_g * sp_m_100).clamp(-11.5, 4.5)
                        yc_ref_morph_cal = (yc_ref_morph * g_eff.view(n_morph, 1)).clamp(-1.0, 1.0)
                    rvg_m_f = (rvg_m > 0.05).float()
                    l_ref_morph = (
                        1.5 * F.smooth_l1_loss(nlm_c[:n_morph], rnlm_m_cal, beta=0.25)
                        + 1.5 * ((F.smooth_l1_loss(har_c[:n_morph], rlm_m_cal, beta=0.25, reduction="none") * rvg_m_f).sum() / (rvg_m_f.sum().clamp_min(1.0) * 513.0))
                        + 2.5 * mel_24k_fn(yc_fake[:n_morph], yc_ref_morph_cal)
                    )
                    l_ref_anchor = l_ref_anchor + l_ref_morph

                if use_c and bs_c > n_morph and nlm_c is not None and har_c is not None:
                    c0_p = real_n + n_morph
                    vc_p = v_cat[c0_p:]
                    m_p = m_cat[c0_p:]
                    pr_p_pa = 0.5 * (m_p[..., IDX["PR"]].clamp(-1.0, 1.0) + 1.0) * 1600.0
                    oral_vel = torch.zeros_like(vc_p)
                    oral_vel[:, 1:] = (m_p[:, 1:, :16] - m_p[:, :-1, :16]).abs().mean(dim=-1)
                    on_50 = torch.zeros_like(vc_p); on_50[:, 1:] = ((vc_p[:, 1:] > 0.5) & (vc_p[:, :-1] < 0.5)).float()
                    on_p1 = torch.zeros_like(vc_p); on_p1[:, 2:] = on_50[:, 1:-1]
                    off_50 = torch.zeros_like(vc_p); off_50[:, :-1] = ((vc_p[:, :-1] > 0.5) & (vc_p[:, 1:] < 0.5)).float()
                    trans_50_p = ((vc_p < 0.5) | (on_50 > 0.5) | (on_p1 > 0.5) | (off_50 > 0.5)).float()
                    vstop_50_p = ((vc_p >= 0.5) & (trans_50_p < 0.5) & ((pr_p_pa < 650.0) | (oral_vel > 0.10))).float()
                    sil_p_50 = ((pr_p_pa < 60.0) & (vc_p < 0.5)).float()
                    on_pair_50 = ((on_50 > 0.5) | (on_p1 > 0.5)).float()

                    unv_cl_p_50 = unv_cl_p_50_mask.float() if unv_cl_p_50_mask is not None else torch.zeros_like(vc_p)
                    unv_cl_p_cnt = int(unv_cl_p_50.sum().item())
                    unv_cl_p_100 = F.pad(unv_cl_p_50.repeat_interleave(2, dim=1).unsqueeze(1), (0, 1), mode="replicate")
                    next_cl_100 = F.pad(unv_cl_p_100[:, :, 1:], (0, 1), value=1.0)
                    unv_cl_right_100 = ((unv_cl_p_100 > 0.5) & (next_cl_100 < 0.5)).float()
                    unv_cl_main_100 = ((unv_cl_p_100 > 0.5) & (unv_cl_right_100 < 0.5)).float()
                    unv_cl_eroded_100 = (1.0 - F.max_pool1d(1.0 - unv_cl_p_100, kernel_size=3, stride=1, padding=1)).clamp(0.0, 1.0)

                    with torch.no_grad():
                        rlm_p, rduc_p, rdus_p, rfc_p, rfs_p, rnlm_p, rvg_p = gen_ref.predict_heads(
                            m_cat[c0_p:], f0_cat[c0_p:], v_cat[c0_p:], spk_cat[c0_p:], elm_all[c0_p:],
                        )
                        rnlm_p_clean = rnlm_p.clone()
                        rnlm_lo = rnlm_p_clean[:, :22, :]
                        rnlm_lo = torch.where(unv_cl_main_100 > 0.5, torch.minimum(rnlm_lo, rnlm_lo.new_full((), -8.8)), rnlm_lo)
                        rnlm_lo = torch.where(unv_cl_right_100 > 0.5, torch.minimum(rnlm_lo, rnlm_lo.new_full((), -7.0)), rnlm_lo)
                        rnlm_p_clean[:, :22, :] = rnlm_lo
                        yc_ref_phys_clean = _synth_from_heads_v5(
                            gen_ref, rlm_p, rduc_p, rdus_p, rfc_p, rfs_p, rnlm_p_clean,
                            aux_all["exc_u_cos"][c0_p:], aux_all["exc_u_sin"][c0_p:], aux_all["n_wb"][c0_p:],
                            yc_fake.shape[-1],
                        )

                    trans_act_no_cl_50 = ((trans_50_p > 0.5) & (sil_p_50 < 0.5) & (unv_cl_p_50 < 0.5)).float()
                    trans_act_all_50 = ((trans_50_p > 0.5) & (sil_p_50 < 0.5)).float()
                    steady_50_p = ((vc_p >= 0.5) & (trans_50_p < 0.5) & (vstop_50_p < 0.5)).float()
                    trans_no_cl_100 = F.pad(trans_act_no_cl_50.repeat_interleave(2, dim=1).unsqueeze(1), (0, 1), mode="replicate")
                    trans_all_100 = F.pad(trans_act_all_50.repeat_interleave(2, dim=1).unsqueeze(1), (0, 1), mode="replicate")
                    on_pair_100 = F.pad(on_pair_50.repeat_interleave(2, dim=1).unsqueeze(1), (0, 1), mode="replicate")
                    vstop_100 = F.pad(vstop_50_p.repeat_interleave(2, dim=1).unsqueeze(1), (0, 1), mode="replicate")
                    steady_100 = F.pad(steady_50_p.repeat_interleave(2, dim=1).unsqueeze(1), (0, 1), mode="replicate")
                    tv_no_cl_100 = (trans_no_cl_100 + 0.8 * vstop_100).clamp_max(1.0)
                    tv_all_100 = (trans_all_100 + 0.8 * vstop_100).clamp_max(1.0)

                    f0_cp_100 = _up100(f0_cat[c0_p:])
                    v_cp_100 = _up100(vc_p)
                    dp_cp_100 = _up100((m_p[..., IDX["DP"]] + 1.0) * 0.5)
                    sf_cp = ((v_cp_100 > 0.70) & (f0_cp_100 >= 105.0) & (dp_cp_100 < 0.15)).float()
                    sub_m_cp = torch.sigmoid((0.50 * f0_cp_100 - f_sub_bins) / 6.0) * sf_cp
                    rvg_p_f = (rvg_p > 0.05).float()

                    wh_tv = (tv_no_cl_100 * rvg_p_f).expand(-1, 513, -1).clone()
                    wh_tv[:, :43, :] *= (1.0 + 2.0 * on_pair_100)
                    wh_tv[:, 1:16, :] *= (1.0 - sub_m_cp)
                    wh_tv_sum = wh_tv.sum()
                    tv_all_sum = tv_all_100.sum()
                    l_ref_trans_har = ((F.smooth_l1_loss(har_c[n_morph:], rlm_p, beta=0.25, reduction="none") * wh_tv).sum() / wh_tv_sum.clamp_min(1.0)) * (wh_tv_sum > 1.0).float()
                    l_ref_trans_nlm = ((F.smooth_l1_loss(nlm_c[n_morph:], rnlm_p_clean, beta=0.25, reduction="none") * tv_all_100).sum() / (tv_all_sum.clamp_min(1.0) * 513.0)) * (tv_all_sum > 1.0).float()
                    ph_diff = (
                        F.smooth_l1_loss(aux_all["d_u_cos"][c0_p:], rduc_p, beta=0.25, reduction="none")
                        + F.smooth_l1_loss(aux_all["d_u_sin"][c0_p:], rdus_p, beta=0.25, reduction="none")
                        + F.smooth_l1_loss(aux_all["f_cos"][c0_p:], rfc_p, beta=0.25, reduction="none")
                        + F.smooth_l1_loss(aux_all["f_sin"][c0_p:], rfs_p, beta=0.25, reduction="none")
                    )
                    l_ref_trans_phase = ((ph_diff * wh_tv).sum() / wh_tv_sum.clamp_min(1.0)) * (wh_tv_sum > 1.0).float()

                    wh_st = (steady_100 * rvg_p_f).expand(-1, 513, -1).clone()
                    wh_st[:, 1:16, :] *= (1.0 - sub_m_cp)
                    wh_st_sum = wh_st.sum()
                    st_sum = steady_100.sum()
                    l_ref_st_har = ((F.smooth_l1_loss(har_c[n_morph:], rlm_p, beta=0.25, reduction="none") * wh_st).sum() / wh_st_sum.clamp_min(1.0)) * (wh_st_sum > 1.0).float()
                    l_ref_st_nlm = ((F.smooth_l1_loss(nlm_c[n_morph:], rnlm_p_clean, beta=0.25, reduction="none") * steady_100).sum() / (st_sum.clamp_min(1.0) * 513.0)) * (st_sum > 1.0).float()
                    l_ref_phys_mel = mel_24k_fn(yc_fake[n_morph:], yc_ref_phys_clean)

                    l_ref_anchor = (
                        l_ref_anchor
                        + 5.0 * l_ref_trans_har + 3.5 * l_ref_trans_nlm + 1.0 * l_ref_trans_phase
                        + 0.5 * l_ref_st_har + 0.5 * l_ref_st_nlm + 2.0 * l_ref_phys_mel
                    )

                    cl_main_cnt = unv_cl_main_100.sum()
                    cl_eroded_cnt = unv_cl_eroded_100.sum()
                    if float(unv_cl_p_100.sum().item()) > 0.5:
                        sp_fc_10 = torch.stft(yc_fake[n_morph:], n_fft=512, hop_length=240, win_length=240, window=win_240_norm, center=True, return_complex=True)
                        mf_c_10 = torch.log(torch.sqrt(sp_fc_10.real.square() + sp_fc_10.imag.square() + 1e-8).clamp_min(1e-5))
                        l_cl_c_nlm = ((_huber_pos(nlm_c[n_morph:, :22, :] + 8.6) * unv_cl_main_100).sum() / (cl_main_cnt.clamp_min(1.0) * 22.0)) * (cl_main_cnt > 0.5).float()
                        l_cl_c_har = ((_huber_pos(har_c[n_morph:, 1:22, :] + 6.5) * unv_cl_main_100).sum() / (cl_main_cnt.clamp_min(1.0) * 21.0)) * (cl_main_cnt > 0.5).float()
                        l_cl_c_mf = ((_huber_pos(mf_c_10[:, 1:11, :] + 3.55) * unv_cl_eroded_100).sum() / (cl_eroded_cnt.clamp_min(1.0) * 10.0)) * (cl_eroded_cnt > 0.5).float()
                        l_unv_cl_c = 2.5 * l_cl_c_nlm + 0.5 * l_cl_c_mf + 0.30 * l_cl_c_har

                la_hit = int(unv_cl_a_100.sum().item())
                lb_hit = int(unv_cl_b_100.sum().item())
                lane_a_cl_hits_total += la_hit
                lane_b_cl_hits_total += lb_hit
                unv_cl_hits_total += int(unv_cl_p_cnt + la_hit + lb_hit)

                # Anchor non-T3 speech (excluding singing so high-F0 singing is free to improve beyond Core 2.2)
                is_sing_ab = torch.cat([is_sing_a, is_sing_b], dim=0)
                idx_c1 = torch.nonzero((~use_t3) & (~is_sing_ab), as_tuple=False).squeeze(-1)
                if idx_c1.numel() > 0:
                    with torch.no_grad():
                        rlm_1, _, _, _, _, rnlm_1, _ = gen_ref.predict_heads(
                            m_cat.index_select(0, idx_c1), f0_cat.index_select(0, idx_c1),
                            v_cat.index_select(0, idx_c1), spk_cat.index_select(0, idx_c1),
                            elm_all.index_select(0, idx_c1),
                        )
                    keep_c1 = (1.0 - unv_cl_ab_100.index_select(0, idx_c1)).float()
                    har_c1 = har_all.index_select(0, idx_c1)
                    wh_c1 = torch.ones_like(har_c1) * keep_c1
                    wh_c1[:, 1:16, :] *= (1.0 - sub_m.index_select(0, idx_c1))
                    l_har_c1 = ((F.smooth_l1_loss(har_c1, rlm_1, beta=0.25, reduction="none") * wh_c1).sum() / wh_c1.sum().clamp_min(1.0)) * (wh_c1.sum() > 1.0).float()
                    l_nlm_c1 = ((F.smooth_l1_loss(nlm_all.index_select(0, idx_c1), rnlm_1, beta=0.25, reduction="none") * keep_c1).sum() / (keep_c1.sum().clamp_min(1.0) * 513.0)) * (keep_c1.sum() > 1.0).float()
                    l_ref_anchor = l_ref_anchor + 0.15 * (l_nlm_c1 + l_har_c1)

                l_unv_cl_all = 0.85 * l_unv_cl_c + l_unv_cl_ab

                loss_g = (
                    45.0 * loss_mel24
                    + 35.0 * loss_mel16
                    + 4.5 * loss_spk
                    + 4.5 * l_lin24
                    + 2.5 * l_lin16
                    + 1.5 * l_env24
                    + 0.75 * l_env16
                    + 8.0 * l_dc
                    + 1.8 * l_obs
                    + 4.0 * l_sil_wav
                    + 2.0 * l_sil_nlm
                    + float(args.clean_noise_weight) * l_v32_noise
                    + l_v32_clean_c
                    + 0.70 * l_hi4_12k_a
                    + 0.45 * l_hi4_7k_b
                    + 1.3 * l_subf0_har
                    + 0.30 * l_d2_100
                    + 1.0 * l_lo_comb
                    + l_active_rms
                    + l_unv_cl_all
                    + l_ref_anchor
                    + float(args.valley_weight) * l_valley_24
                    + float(args.tilt_weight) * l_tilt_24
                    + float(args.lf_coh_weight) * l_lf_coh_24
                    + float(args.asp_dec_weight) * l_asp_dec
                )

                if args.w_every > 0 and ((step + 1) % args.w_every == 0):
                    nwa = min(4, bs_a)
                    nwb = min(4, bs_b)
                    w_real_mix = torch.cat([ya_16_real[:nwa], yb_16[:nwb]], dim=0)
                    w_fake_mix = torch.cat([ya_fake_16_unhook[:nwa], yb_fake_16_unhook[:nwb]], dim=0)
                    ok_w = w_real_mix.pow(2).mean(dim=-1) > 1e-6
                    if ok_w.any():
                        idx_w = torch.nonzero(ok_w, as_tuple=False).squeeze(-1)
                        with torch.no_grad():
                            w25_r = _diff_wavlm25(wavlm, w_real_mix.index_select(0, idx_w))
                            w6_r = F.layer_norm(w25_r[:, 6].float(), (1024,)) * 0.25
                            w24_r = w25_r[:, 24].float()
                        w25_f = _diff_wavlm25(wavlm, w_fake_mix.index_select(0, idx_w))
                        w6_f = F.layer_norm(w25_f[:, 6].float(), (1024,)) * 0.25
                        w24_f = w25_f[:, 24].float()
                        l_w6 = (1.0 - F.cosine_similarity(w6_f, w6_r, dim=-1)).mean()
                        l_w24 = (1.0 - F.cosine_similarity(w24_f, w24_r, dim=-1)).mean()
                        loss_g = loss_g + 9.5 * l_w6 + 10.0 * l_w24

                if use_gan:
                    for p in disc_params:
                        p.requires_grad_(False)
                    ya_24_g = ya_24[:gan_a]
                    yb_16_g = lowpass_16k_matched(yb_16[:gan_b])
                    yc_gan = (
                        yc_fake[n_morph:].index_select(0, no_cl_phys_idx)
                        if (yc_fake is not None and bs_c > n_morph and no_cl_phys_idx is not None and no_cl_phys_idx.numel() > 0)
                        else None
                    )
                    fake_24_g = torch.cat([ya_fake_unhook[:gan_a], yc_gan], dim=0) if yc_gan is not None else ya_fake_unhook[:gan_a]
                    with torch.no_grad():
                        rf_mpd_a = [d(ya_24_g.unsqueeze(1))[1] for d in mpd_24k.discs]
                        rf_mrd_a = [d(ya_24_g)[1] for d in mrd_24k.discs]
                        rf_mrd16_b = [d(yb_16_g)[1] for d in mrd_16k.discs]
                    f_mpd_g, ff_mpd_g = zip(*[d(fake_24_g.unsqueeze(1)) for d in mpd_24k.discs])
                    f_mrd24_g, ff_mrd24_g = zip(*[d(fake_24_g) for d in mrd_24k.discs])
                    f_mrd16_b, ff_mrd16_b = zip(*[d(yb_fake_16_unhook[:gan_b]) for d in mrd_16k.discs])

                    l_adv_24 = lsgan_g_loss(f_mpd_g) + lsgan_g_loss(f_mrd24_g)
                    ff_mpd_a = [[t[:gan_a] for t in sub] for sub in ff_mpd_g]
                    ff_mrd_a = [[t[:gan_a] for t in sub] for sub in ff_mrd24_g]
                    l_fm_a = feat_match_loss(rf_mpd_a, ff_mpd_a) + feat_match_loss(rf_mrd_a, ff_mrd_a)
                    l_adv_b = lsgan_g_loss(f_mrd16_b)
                    l_fm_b = feat_match_loss(rf_mrd16_b, ff_mrd16_b)
                    l_adv_g_step = l_adv_24 + 0.7 * l_adv_b
                    loss_g = loss_g + l_adv_24 + 2.0 * l_fm_a + 0.7 * (l_adv_b + 2.0 * l_fm_b)

                    if args.vc_every > 0 and (step % args.vc_every == 0) and bs_a >= 4:
                        n_vc = min(int(args.vc_pairs), bs_a)
                        shift = (step % (bs_a - 1)) + 1
                        src_idx = torch.arange(n_vc, device=device)
                        tgt_idx = (src_idx + shift) % bs_a
                        with torch.no_grad():
                            m_vc = m_all.index_select(0, src_idx)
                            f0_src = f0_all.index_select(0, src_idx)
                            v_vc = v_all.index_select(0, src_idx)
                            f0_tgt = f0_all.index_select(0, tgt_idx)
                            v_tgt = v_all.index_select(0, tgt_idx)
                            spk_vc = spk_all.index_select(0, tgt_idx)
                            f0_vc = f0_src.clone()
                            for vi in range(n_vc):
                                sv = f0_src[vi][v_vc[vi] > 0.5]
                                tv = f0_tgt[vi][v_tgt[vi] > 0.5]
                                if sv.numel() >= 8 and tv.numel() >= 8:
                                    ratio = max(0.62, min(1.65, float(torch.median(tv) / torch.median(sv).clamp_min(40.0))))
                                    f0_vc[vi] = (f0_src[vi] * ratio).clamp(20.0, 1200.0)
                            w24_vc_src = _diff_wavlm25(wavlm, ya_16_real.index_select(0, src_idx))[:, 24].float()

                        y_vc_24 = gen(m_vc, f0_vc, v_vc, spk_vc).float()
                        y_vc_16 = resample_24k_to_16k_torch(y_vc_24)
                        with torch.amp.autocast("cuda", dtype=torch.bfloat16) if device.type == "cuda" else torch.amp.autocast("cpu", enabled=False):
                            e_vc = _extract_speaker_emb_torch(spk_model, y_vc_16)
                        v_vc_ok = (v_vc.mean(dim=-1) > 0.15).float()
                        cos_vc_spk = (e_vc * F.normalize(spk_vc, p=2, dim=-1)).sum(-1)
                        l_vc_spk = ((1.0 - cos_vc_spk) * v_vc_ok).sum() / v_vc_ok.sum().clamp_min(1.0)
                        w24_vc_hat = _diff_wavlm25(wavlm, y_vc_16)[:, 24].float()
                        l_vc_l24 = (1.0 - F.cosine_similarity(w24_vc_hat, w24_vc_src, dim=-1)).mean()
                        fp_vc = [d(y_vc_24.unsqueeze(1))[0] for d in mpd_24k.discs]
                        fs_vc = [d(y_vc_24)[0] for d in mrd_24k.discs]
                        l_vc_adv = lsgan_g_loss(fp_vc) + lsgan_g_loss(fs_vc)
                        l_vc_spk_step = l_vc_spk
                        l_vc_l24_step = l_vc_l24
                        loss_g = loss_g + 3.5 * l_vc_spk + 4.5 * l_vc_l24 + 0.25 * l_vc_adv

                if yc_fake_16 is not None and yc_fake is not None:
                    mc = m_all[real_n:]
                    f0c = f0_all[real_n:]
                    vc = v_all[real_n:]
                    vt_c = torch.ones((mc.shape[0], mc.shape[1]), dtype=torch.bool, device=device)

                    pr_c_pa = 0.5 * (mc[..., IDX["PR"]].clamp(-1.0, 1.0) + 1.0) * 1600.0
                    sil_c_50 = ((pr_c_pa < 60.0) & (vc < 0.5)).float()
                    sil_c_24k = sil_c_50.unsqueeze(-1).expand(-1, -1, HOP_24K).reshape(bs_c, t_cur * HOP_24K)
                    sc_cnt = sil_c_24k.sum()
                    l_sil_c = ((yc_fake.abs() * sil_c_24k).sum() / sc_cnt.clamp_min(1.0)) * (sc_cnt > 32.0).float()

                    sil_c_100 = _up100(sil_c_50)
                    sc_100_cnt = sil_c_100.sum()
                    l_sil_c_nlm = (
                        ((F.relu(nlm_c + 9.5) * sil_c_100).sum() / (sc_100_cnt.clamp_min(1.0) * 513.0)) * (sc_100_cnt > 1.0).float()
                        if nlm_c is not None else l_sil_c.new_zeros(())
                    )
                    loss_g = loss_g + 2.0 * l_sil_c + 2.0 * l_sil_c_nlm

                    use_cyc = use_gan and (int(args.cyc_every) > 0) and (step % int(args.cyc_every) == 0)
                    if use_cyc:
                        cyc_mask = (1.0 - sil_c_50).unsqueeze(-1).expand(-1, -1, 33).clone()
                        asp_inactive = mc[..., IDX["ASP_G"]] <= -0.9995
                        cyc_mask[..., IDX["ASP_TILT"]] *= (~asp_inactive).float()
                        if n_morph > 0 and morph_cyc_mask33 is not None:
                            cyc_mask[:n_morph] *= morph_cyc_mask33.unsqueeze(1)
                            if n_morph < bs_c:
                                cyc_mask[n_morph:, :, IDX["DP"]] = 0.0
                                cyc_mask[n_morph:, :, IDX["SHIM"]] = 0.0
                        else:
                            cyc_mask[:, :, IDX["DP"]] = 0.0
                            cyc_mask[:, :, IDX["SHIM"]] = 0.0
                        if n_morph < bs_c:
                            vc_p_cyc = vc[n_morph:]
                            if trans_50_p is not None and trans_50_p.shape == vc_p_cyc.shape:
                                steady_v_p = ((vc_p_cyc > 0.5) & (trans_50_p < 0.5)).float()
                            else:
                                steady_v_p = (vc_p_cyc > 0.5).float()
                            if unv_cl_p_50_mask is not None:
                                dil_cl = F.max_pool1d(unv_cl_p_50_mask.float().unsqueeze(1), kernel_size=7, stride=1, padding=3).squeeze(1) > 0.5
                                steady_v_p = steady_v_p * (~dil_cl).float()
                            cyc_mask[n_morph:] *= steady_v_p.unsqueeze(-1)

                        a165_c = _diff_ac165_only(ac_fe, yc_fake_16)
                        p4_c = compute_pitch_cues_torch(yc_fake_16.detach(), f0c, vc > 0.5)
                        with torch.amp.autocast("cuda", dtype=torch.bfloat16) if device.type == "cuda" else torch.amp.autocast("cpu", enabled=False):
                            m33_rec_c, _ = t3_student(a165_c, p4_c, vt_c)
                        w_cyc_eff = cyc_w * cyc_mask
                        l_cyc_c = (F.smooth_l1_loss(m33_rec_c.float(), mc, beta=0.1, reduction="none") * w_cyc_eff).sum() / w_cyc_eff.sum().clamp_min(1.0)
                        l_cyc_c_step = l_cyc_c
                        loss_g = loss_g + float(args.cycle_weight) * l_cyc_c

                finite_g = bool(torch.isfinite(loss_g))
                if finite_g:
                    loss_g.backward()
                    torch.nn.utils.clip_grad_norm_(gen_params_list, 5.0)
                    opt_g.step()
                    with torch.no_grad():
                        decay = 0.996 if step < 1000 else 0.999
                        torch._foreach_lerp_(ema_params_list, gen_params_list, 1.0 - decay)
                    acc["mel24"] += loss_mel24.detach()
                    acc["mel16"] += loss_mel16.detach()
                    acc["env24"] += l_env24.detach()
                    acc["sil"] += (l_sil_wav + l_sil_nlm).detach()
                    acc["lin24"] += l_lin24.detach()
                    acc["v32"] += l_v32_noise.detach()
                    acc["hi_a"] += l_hi4_12k_a.detach()
                    acc["unv_cl"] += l_unv_cl_all.detach()
                    acc["rms_a"] += l_active_rms.detach()
                    acc["valley"] += l_valley_24.detach()
                    acc["tilt"] += l_tilt_24.detach()
                    acc["lf_coh"] += l_lf_coh_24.detach()
                    cnt_mel += 1
                    if l_asp_step is not None and torch.isfinite(l_asp_step):
                        acc["asp_dec"] += l_asp_step
                        cnt_asp += 1
                    if l_w6 is not None and l_w24 is not None and torch.isfinite(l_w6) and torch.isfinite(l_w24):
                        acc["w6"] += l_w6.detach(); acc["w24"] += l_w24.detach(); cnt_w += 1
                    if l_adv_g_step is not None and torch.isfinite(l_adv_g_step):
                        acc["gang"] += l_adv_g_step.detach()
                        if loss_d_val is not None:
                            acc["d"] += loss_d_val
                        cnt_gan += 1
                    if l_cyc_c_step is not None and torch.isfinite(l_cyc_c_step):
                        acc["cyc"] += l_cyc_c_step.detach(); cnt_cyc += 1
                    if l_vc_spk_step is not None and l_vc_l24_step is not None and torch.isfinite(l_vc_spk_step) and torch.isfinite(l_vc_l24_step):
                        acc["vc_spk"] += l_vc_spk_step.detach(); acc["vc_l24"] += l_vc_l24_step.detach(); cnt_vc += 1
                    oom_streak = 0
                else:
                    opt_g.zero_grad(set_to_none=True)
                    if step < total_steps and (step % (4 if args.smoke else 50) != 0) and (step % args.eval_every != 0):
                        continue
            except torch.cuda.OutOfMemoryError:
                oom_streak += 1
                opt_g.zero_grad(set_to_none=True)
                opt_d.zero_grad(set_to_none=True)
                if device.type == "cuda":
                    torch.cuda.empty_cache()
                print(f"[T4_v23 WARN] CUDA OOM at step {step} (streak={oom_streak}), skipped step.", flush=True)
                if oom_streak > 5:
                    raise
                if step < total_steps and (step % (4 if args.smoke else 50) != 0) and (step % args.eval_every != 0):
                    continue

            log_every = 4 if args.smoke else 50
            wavs_per_step = bs_a + bs_b + (bs_c / max(1, args.lane_c_every)) + (args.vc_pairs / max(1, args.vc_every) if use_gan else 0.0)
            if step % log_every == 0 or step == total_steps:
                elapsed = max(1e-3, time.perf_counter() - t_start)
                steps_per_sec = rel_step / elapsed
                eta_min = ((total_steps - step) / max(steps_per_sec, 1e-6)) / 60.0
                row: dict[str, Any] = {
                    "step": step,
                    "lr": lr_base,
                    "mel_24k": round(float(acc["mel24"] / max(1, cnt_mel)), 5),
                    "mel_16k": round(float(acc["mel16"] / max(1, cnt_mel)), 5),
                    "valley_24k": round(float(acc["valley"] / max(1, cnt_mel)), 5),
                    "tilt_24k": round(float(acc["tilt"] / max(1, cnt_mel)), 5),
                    "lf_coh_24k": round(float(acc["lf_coh"] / max(1, cnt_mel)), 5),
                    "unv_cl_loss": round(float(acc["unv_cl"] / max(1, cnt_mel)), 5),
                    "v32_noise": round(float(acc["v32"] / max(1, cnt_mel)), 5),
                    "steps_per_sec": round(steps_per_sec, 3),
                    "samples_per_sec": round(steps_per_sec * wavs_per_step, 2),
                    "time": time.time(),
                }
                if cnt_asp > 0:
                    row["asp_dec_loss"] = round(float(acc["asp_dec"] / cnt_asp), 4)
                if cnt_w > 0:
                    row["w24_loss"] = round(float(acc["w24"] / cnt_w), 4)
                    row["w6_loss"] = round(float(acc["w6"] / cnt_w), 4)
                if cnt_gan > 0:
                    row["gan_g"] = round(float(acc["gang"] / cnt_gan), 4)
                    row["gan_d"] = round(float(acc["d"] / cnt_gan), 4)
                if cnt_cyc > 0:
                    row["cycle_m33"] = round(float(acc["cyc"] / cnt_cyc), 4)

                eval_row_written = False
                if step % args.eval_every == 0 or step == total_steps:
                    val_m, voqs_m = _run_full_eval(val0_max_cb)
                    last_val = val_m
                    last_voqs = voqs_m

                    v_sc = float(val_m["val_score_v23"])
                    is_best = False
                    if val_m.get("gate_pass"):
                        if (not best_gate_found) or (v_sc < best_gate_score):
                            best_gate_found = True
                            best_gate_score = v_sc
                            best_any_score = min(best_any_score, v_sc)
                            is_best = True
                    elif (not best_gate_found) and (v_sc < best_any_score):
                        best_any_score = v_sc
                        is_best = True
                    if is_best:
                        best_metrics = dict(val_m)

                    ck_payload = {
                        "step": step,
                        "arch_config": gen.get_arch_config(),
                        "nsf_params": gen.glottis_nsf.get_nsf_params(),
                        "best_gate_found": best_gate_found,
                        "best_gate_score": best_gate_score,
                        "best_any_score": best_any_score,
                        "best_metrics": best_metrics,
                        "step0_baseline": step0_baseline,
                        "val0_max_cb": val0_max_cb,
                        "unv_cl_hits_total": int(unv_cl_hits_total),
                        "t3cl_hits_total": int(t3cl_hits_total),
                        "lane_a_cl_hits_total": int(lane_a_cl_hits_total),
                        "lane_b_cl_hits_total": int(lane_b_cl_hits_total),
                        "gen": gen.state_dict(),
                        "gen_ema": gen_ema.state_dict(),
                        "mpd_24k": mpd_24k.state_dict(),
                        "mrd_24k": mrd_24k.state_dict(),
                        "mrd_16k": mrd_16k.state_dict(),
                        "opt_g": opt_g.state_dict(),
                        "opt_d": opt_d.state_dict(),
                        **val_m,
                        "voqs_audit": voqs_m,
                    }
                    _atomic_torch_save(ckpt_dir / "latest.pt", ck_payload)
                    if is_best:
                        _atomic_torch_save(ckpt_dir / "best.pt", ck_payload)
                    _append_jsonl_strict(metrics_path, {**row, **val_m, "voqs_audit": voqs_m})
                    eval_row_written = True
                    print(
                        f"[T4_v23 step {step}/{total_steps}] sp_mel={val_m['val_stu_mel_24k']:.4f} "
                        f"| sing_mel={val_m['sing_mel_24k']:.4f} pvr24={val_m.get('sing_hi300_pvr_2_4p5k_pred', 0):.1f}/{val_m.get('sing_hi300_pvr_2_4p5k_gt', 0):.1f} "
                        f"pvr410={val_m.get('sing_hi300_pvr_4p5_10k_pred', 0):.1f}/{val_m.get('sing_hi300_pvr_4p5_10k_gt', 0):.1f} "
                        f"coh={val_m.get('sing_hi300_lf_coh_pred', 0):.4f} "
                        f"| asp_lift={val_m['asp_single_noi_lift_db']:+.1f}dB har_drift={val_m['asp_single_har_drift_db']:.2f}dB "
                        f"| cl_v={val_m['t2_closure_voicing_db']:.1f}dB gate={val_m['gate_pass']} best={is_best}",
                        flush=True,
                    )
                else:
                    print(
                        f"[T4_v23 step {step}/{total_steps}] mel24={row['mel_24k']:.4f} valy={row['valley_24k']:.4f} "
                        f"tilt={row['tilt_24k']:.4f} coh={row['lf_coh_24k']:.5f} asp={row.get('asp_dec_loss', 0):.4f} "
                        f"| {steps_per_sec:.2f} it/s eta={eta_min:.1f}m",
                        flush=True,
                    )

                if not eval_row_written:
                    _append_jsonl_strict(metrics_path, row)

                _write_t4_v23_progress(
                    ckpt_dir, status="running", step=step, total_steps=total_steps, lr=lr_base,
                    samples_per_sec=steps_per_sec * wavs_per_step, eta_minutes=0.0 if step == total_steps else eta_min,
                    best_ckpt=best_ckpt_name,
                    counters={
                        "unv_cl_hits": int(unv_cl_hits_total),
                        "t3cl_hits": int(t3cl_hits_total),
                        "lane_a_cl_hits": int(lane_a_cl_hits_total),
                        "lane_b_cl_hits": int(lane_b_cl_hits_total),
                    },
                    metrics={**row, **last_val},
                    voqs_audit=last_voqs or None,
                )
                for k in acc:
                    acc[k].zero_()
                cnt_mel = cnt_w = cnt_vc = cnt_gan = cnt_cyc = cnt_asp = 0
    finally:
        prefetcher.close()

    if args.smoke and smoke_new_grad_norm <= 0.0:
        raise RuntimeError(f"Core 2.3 new acoustic losses produced zero gradient during smoke: {smoke_new_grad_norm}")

    best_pt_p = ckpt_dir / "best.pt"
    if not best_pt_p.is_file():
        raise FileNotFoundError(f"Missing best.pt checkpoint before ONNX export: {best_pt_p}")

    del (
        gen, gen_ema, gen_ref, mpd_24k, mrd_24k, mrd_16k,
        wavlm, t3_student, c1_teacher, c1_student, spk_model,
        opt_g, opt_d, lane_a, lane_b, val_a, val_sing_a, phys_pool,
        gen_params_list, ema_params_list, disc_params, t2_probe,
    )
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    onnx_info = export_vocoder(best_pt_p, ckpt_dir, use_ema=True)
    rtf_script = "\n".join([
        "import hashlib, json, pathlib, sys, time, numpy as np, onnxruntime as ort",
        f"sys.path.insert(0, {str(ENGINE_DIR)!r})",
        f"sys.path.insert(0, {str(TT3_BUNDLE)!r})",
        "from m33_onnx_runtime import synthesize_tract2vox_m33_24k_session, get_nsf_params",
        f"fp = pathlib.Path({str(ckpt_dir / 'tract2vox_m33_24k_fp16s.onnx')!r})",
        f"np_p = pathlib.Path({str(ckpt_dir / 'tract2vox_m33_24k_nsf_params.json')!r})",
        "sha = hashlib.sha256(fp.read_bytes()).hexdigest().upper()",
        "so = ort.SessionOptions()",
        "so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL",
        "so.intra_op_num_threads = 4",
        "so.inter_op_num_threads = 1",
        "sess = ort.InferenceSession(str(fp), sess_options=so, providers=['CPUExecutionProvider'])",
        "nsf = get_nsf_params(np_p)",
        "rng = np.random.default_rng(100150)",
        "tm = rng.uniform(-0.85, 0.85, (150, 33)).astype(np.float32)",
        "tm[:, 20] = 0.25",
        "tm[:, 25] = 0.80",
        "tf = np.full(150, 180.0, np.float32)",
        "tv = np.ones(150, np.float32)",
        "spk = rng.standard_normal(512).astype(np.float32)",
        "spk /= float(np.linalg.norm(spk) + 1e-8)",
        "synthesize_tract2vox_m33_24k_session(sess, nsf, tm, tf, tv, spk, seed=12345)",
        "ts = []",
        "for _ in range(5):",
        "    t0 = time.perf_counter()",
        "    synthesize_tract2vox_m33_24k_session(sess, nsf, tm, tf, tv, spk, seed=12345)",
        "    ts.append((time.perf_counter() - t0) * 1000.0)",
        "med = float(np.median(ts))",
        "print(json.dumps({'sha': sha, 'ms': round(med, 2), 'rtf': round(med / 3000.0, 4)}))",
    ])
    child_env = {**os.environ, "CUDA_VISIBLE_DEVICES": ""}
    res_rtf = subprocess.run([sys.executable, "-B", "-c", rtf_script], env=child_env, capture_output=True, text=True)
    if res_rtf.returncode != 0:
        raise RuntimeError(f"Isolated CPU RTF subprocess failed (rc={res_rtf.returncode}):\n{res_rtf.stderr}")
    rtf_doc = json.loads(res_rtf.stdout.strip().splitlines()[-1])
    if str(rtf_doc["sha"]).upper() != str(onnx_info.get("fp16s_sha256", "")).upper():
        raise RuntimeError(f"ONNX SHA mismatch: {rtf_doc['sha']} vs {onnx_info.get('fp16s_sha256')}")
    onnx_info["cpu_3s_e2e_ms"] = float(rtf_doc["ms"])
    onnx_info["rtf_cpu"] = float(rtf_doc["rtf"])
    _atomic_write_json_strict(ckpt_dir / "onnx_verify.json", onnx_info)

    lh0_info = _verify_lh0_and_wideband(best_pt_p, ckpt_dir)
    _assert_clean_isolation()

    summary_doc = {
        "step_id": "T4_v23_exp1",
        "pool_audit": pool_audit,
        "best_gate_found": best_gate_found,
        "best_gate_score": best_gate_score if math.isfinite(best_gate_score) else None,
        "best_any_score": best_any_score,
        "step0_baseline": step0_baseline,
        "best_metrics": best_metrics,
        "smoke_new_grad_norm": round(smoke_new_grad_norm, 4) if args.smoke else None,
        "total_unv_cl_hits": int(unv_cl_hits_total),
        "total_t3cl_hits": int(t3cl_hits_total),
        "lane_a_cl_hits": int(lane_a_cl_hits_total),
        "lane_b_cl_hits": int(lane_b_cl_hits_total),
        "onnx": onnx_info,
        "onnx_verify_lh0": lh0_info,
    }
    _atomic_write_json_strict(ckpt_dir / "summary.json", summary_doc)
    _write_t4_v23_progress(
        ckpt_dir, status="completed", step=total_steps, total_steps=total_steps, lr=last_lr,
        samples_per_sec=0.0, eta_minutes=0.0, best_ckpt=best_ckpt_name,
        counters={
            "unv_cl_hits": int(unv_cl_hits_total),
            "t3cl_hits": int(t3cl_hits_total),
            "lane_a_cl_hits": int(lane_a_cl_hits_total),
            "lane_b_cl_hits": int(lane_b_cl_hits_total),
        },
        metrics=dict(last_val or best_metrics),
        voqs_audit=last_voqs or None,
    )
    print(json.dumps(summary_doc, ensure_ascii=False, indent=2, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
