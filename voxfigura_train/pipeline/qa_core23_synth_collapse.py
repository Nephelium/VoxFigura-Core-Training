"""VoxFigura v1.2.0 Pre-Release Synthetic Audio Collapse QA Suite (Core 2.3 Staging vs Core 2.2).

Strictly CPU-only (`CUDA_VISIBLE_DEVICES=""`) and strictly read-only on all frozen Core 2.2
production models (`engine/model_bundle/**`), lockfiles, and external corpora.
Writes ONLY under `experiments/m33_v2/outputs/qa_v120/`.

Covers 33 full-stack synthesis cases driven by `outputs/staging_core23/`:
  - Text2Prosody-Lite v3.1 (`prosody_timeline.prosody_inference_steps`)
  - IPA2Tract-Lite v4.1 (`canonical_m33_poses_narrow.json` + chunked sliding window for >10s)
  - Tract2Vox-Lite V5.1 (`tract2vox_m33_24k_nsf_params.json`, `lhs=0.25`, `vgs=0.45`, + phase-aligned chunk stitching)
  - Vox2Spk-Lite v3.4 preset speakers (`default-male/female.spk.json`)
  - VoQS 7 presets (`m33_voice_morph.py`), continuous `ASP_G` & `LH` sweeps, `55–1568 Hz` + glide + vibrato,
    unvoiced/voiced stops, palatals, affricate `atɕʰi`, onset `/ŋa/`, Korean zero-`U+0348`, and §6.9 sentences.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys

# VoxFigura-Core-Training self-contained path bootstrap
from voxfigura_train.config import bootstrap_paths as _vf_bootstrap_paths
_vf_bootstrap_paths()
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import numpy as np
import onnxruntime as ort
from scipy.signal import resample_poly
import soundfile as sf

ROOT = Path(__file__).resolve().parent
REPO_ROOT = ROOT.parents[1]
ENGINE_DIR = REPO_ROOT / "engine"
BUNDLE_ROOT = ENGINE_DIR / "model_bundle"
BUNDLE_SRC = BUNDLE_ROOT / "src"
KF_PKG = BUNDLE_ROOT / "packages" / "kf_ipa_synth"
STAGING_23 = ROOT / "outputs" / "staging_core23"
QA_DIR = ROOT / "outputs" / "qa_v120"
WAV_DIR = QA_DIR / "synth_wavs"
REF_WAV_DIR = WAV_DIR / "core22_ref"
REPORT_PATH = QA_DIR / "synth_collapse_report.json"
SPEC_PNG_PATH = QA_DIR / "synth_spectrograms.png"

for p in reversed((str(KF_PKG), str(ROOT), str(ENGINE_DIR), str(BUNDLE_SRC))):
    if Path(p).is_dir():
        while p in sys.path:
            sys.path.remove(p)
        sys.path.insert(0, p)

if "verify_m33_native" in sys.modules:
    raise RuntimeError("Forbidden module verify_m33_native loaded!")

from chunked_synthesis import (  # noqa: E402
    DEFAULT_MAX_CHUNK_FRAMES,
    HOP_24K,
    IPA_BLEND_FRAMES,
    IPA_OVERLAP_FRAMES,
    VOCODER_ALIGN_MAX_LAG_24K,
    VOCODER_CTX_FRAMES,
    VOCODER_XFADE_SAMPLES_24K,
    _stitch_vocoder_chunks,
    plan_control_chunks,
)
from core23_helpers import (  # noqa: E402
    _classify_vocab_meta_v22,
    _load_pose_bank_json,
    _max_sliding_50hz_cb_db,
    _measure_hnr_and_peak_f0_24k,
    _measure_voqs_audio_metrics,
)
from kf_ipa_synth.phonetics import is_ipa_voiced  # noqa: E402
from keyframe_lite import _predict_ipa2tract_m33_modal_guarded  # noqa: E402
from m33_contract import M33_INDEX as IDX  # noqa: E402
from m33_onnx_runtime import (  # noqa: E402
    extract_m33_wide_f0_np,
    get_nsf_params,
    synthesize_tract2vox_m33_24k_session,
)
from m33_voice_morph import (  # noqa: E402
    M33PresetMorphConfig,
    apply_m33_preset_phonation_morph,
    load_m33_builtin_presets,
)
from onnx_inference import load_speaker_profile_embedding  # noqa: E402
from prosody_timeline import prosody_inference_steps  # noqa: E402
from train_ipa2tract_m33_v4 import (  # noqa: E402
    BIT_ASPIRATION,
    BIT_CLOSURE,
    BIT_RELEASE,
    BIT_VOICED,
    _build_v4_frame_conditioning,
)
from vox2align_m33_vocab import ALIGN_M33_VOCAB, SIL_ID, build_vocab_feat32_matrix  # noqa: E402

SR_24K = 24000
SR_16K = 16000
FRAME_MS = 20.0

# ── Helpers ──────────────────────────────────────────────────────────────────

def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for blk in iter(lambda: f.read(1 << 20), b""):
            h.update(blk)
    return h.hexdigest()


def _ort_cpu(path: Path) -> ort.InferenceSession:
    opts = ort.SessionOptions()
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    opts.intra_op_num_threads = 4
    opts.inter_op_num_threads = 1
    return ort.InferenceSession(str(path), sess_options=opts, providers=["CPUExecutionProvider"])


def _save_wav_raw(path: Path, wav: np.ndarray, sr: int = SR_24K) -> None:
    """Save raw float32 audio (clipped ONLY at +/-1.0 by PCM_16, NEVER silently normalized so QA reflects true level)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    x = np.asarray(wav, dtype=np.float32).reshape(-1)
    x = np.nan_to_num(x, nan=0.0, posinf=1.0, neginf=-1.0)
    sf.write(str(path), np.clip(x, -1.0, 1.0), sr, subtype="PCM_16")


# ── Production-Parity Staging / Core 2.2 Synth Runtime ───────────────────────

class SynthStack:
    """Loads either `core23` (staging_core23) or `core22` (frozen production) read-only on CPU."""

    def __init__(self, tag: str) -> None:
        self.tag = tag
        if tag == "core23":
            m_root = STAGING_23 / "models"
            s_root = STAGING_23 / "speakers"
        elif tag == "core22":
            m_root = BUNDLE_ROOT / "models"
            s_root = BUNDLE_ROOT / "speakers"
        else:
            raise ValueError(tag)

        self.paths = {
            "t2p": m_root / "Text2Prosody-Lite" / "text2prosody_lite.onnx",
            "i2t": m_root / "IPA2Tract-Lite" / "ipa2tract_lite.onnx",
            "poses": m_root / "IPA2Tract-Lite" / "canonical_m33_poses_narrow.json",
            "t2v": m_root / "Tract2Vox-Lite" / "tract2vox_lite.onnx",
            "t2v_nsf": m_root / "Tract2Vox-Lite" / "tract2vox_m33_24k_nsf_params.json",
            "spk_male": s_root / "default-male.spk.json",
            "spk_female": s_root / "default-female.spk.json",
        }
        for k, p in self.paths.items():
            if not p.is_file():
                raise FileNotFoundError(f"Missing {tag}.{k}: {p}")

        self.s_t2p = _ort_cpu(self.paths["t2p"])
        self.s_i2t = _ort_cpu(self.paths["i2t"])
        self.s_t2v = _ort_cpu(self.paths["t2v"])
        self.nsf = get_nsf_params(self.paths["t2v_nsf"])
        self.pose_bank = _load_pose_bank_json(self.paths["poses"])
        self.spk = {
            "male": load_speaker_profile_embedding(self.paths["spk_male"]),
            "female": load_speaker_profile_embedding(self.paths["spk_female"]),
        }
        self.feat32 = build_vocab_feat32_matrix()
        self.stop_meta = _classify_vocab_meta_v22(self.feat32)
        self.sym2id = {s: i for i, s in enumerate(ALIGN_M33_VOCAB)}
        self.t2p_feat_dim = int(self.s_t2p.get_inputs()[0].shape[2])

    def run_prosody(
        self,
        text: str,
        *,
        lang: str = "zh",
        base_f0: float = 155.0,
        ja_moras: Optional[List[Dict[str, Any]]] = None,
        ipa_syllables: Optional[List[Dict[str, Any]]] = None,
    ) -> Dict[str, Any]:
        gen = prosody_inference_steps(
            text,
            phon_feat_dim=self.t2p_feat_dim,
            model_file=self.paths["t2p"].name,
            lang=lang,
            base_f0=base_f0,
            ja_moras=ja_moras,
            ipa_syllables=ipa_syllables,
            max_lang_id=7,
            max_tone_id=15,
        )
        out_names, feeds = next(gen)
        outs = self.s_t2p.run(out_names, feeds)
        try:
            gen.send(outs)
            raise RuntimeError("prosody_inference_steps did not terminate")
        except StopIteration as stop:
            return stop.value

    def _resolve_pid(self, ipa_raw: str) -> int:
        s = str(ipa_raw or "").strip()
        if not s or s.lower() in ("sil", "sp", "pau", "<sil>"):
            return SIL_ID
        if s in self.sym2id:
            return self.sym2id[s]
        # Strip tie-bar / length / tone / stress fallbacks
        cleaned = s.replace("\u0361", "").replace("\u035c", "").replace("ˈ", "").replace("ˌ", "").replace("ː", "").replace("ˑ", "")
        if cleaned in self.sym2id:
            return self.sym2id[cleaned]
        # Base char fallback
        for ch in (s[0], cleaned[:2], cleaned[:1]):
            if ch in self.sym2id:
                return self.sym2id[ch]
        return self.sym2id.get("ə", SIL_ID)

    def keyframes_to_frames(
        self,
        kfs: Sequence[Dict[str, Any]],
        *,
        f0_knots: Optional[Sequence[Dict[str, float]]] = None,
        default_f0: float = 155.0,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, List[Dict[str, Any]]]:
        """Convert prosody_timeline keyframes -> 50 Hz `(ph_ids, flags_u8, f0_hz, voiced_bool, spans)`."""
        ph_l: List[int] = []
        u8_l: List[int] = []
        f0_l: List[float] = []
        v_l: List[bool] = []
        spans: List[Dict[str, Any]] = []
        cursor_fr = 0

        for kf in kfs:
            ipa = str(kf.get("ipa") or "").strip()
            role = str(kf.get("role") or "normal")
            dur_ms = float(kf.get("duration_ms", 60.0))
            nf = max(1, int(round(dur_ms / FRAME_MS)))
            f0_v = float(kf.get("f0_hz", default_f0) or default_f0)
            if role == "silence" or ipa.lower() in ("sil", "sp", "pau", ""):
                ph_l.extend([SIL_ID] * nf)
                u8_l.extend([0] * nf)
                f0_l.extend([0.0] * nf)
                v_l.extend([False] * nf)
                spans.append({"ipa": "sil", "phase": "silence", "start_frame": cursor_fr, "end_frame": cursor_fr + nf})
                cursor_fr += nf
                continue

            pid = self._resolve_pid(ipa)
            mc = self.stop_meta[pid]
            is_v = bool(mc["is_voiced"]) if pid != SIL_ID else False
            if not is_v and is_ipa_voiced(ipa) and not mc["is_stop"]:
                is_v = True
            fl = [BIT_VOICED if is_v else 0] * nf
            if mc["is_stop"]:
                if role == "closure":
                    fl = [f | BIT_CLOSURE for f in fl]
                    spans.append({"ipa": ipa, "phase": "closure", "start_frame": cursor_fr, "end_frame": cursor_fr + nf})
                elif role == "release":
                    bit = BIT_ASPIRATION if mc["is_aspirated"] else BIT_RELEASE
                    fl = [f | bit for f in fl]
                    spans.append({"ipa": ipa, "phase": "release", "start_frame": cursor_fr, "end_frame": cursor_fr + nf})
                else:
                    cf = max(1, nf // 2)
                    for k in range(cf):
                        fl[k] |= BIT_CLOSURE
                    bit = BIT_ASPIRATION if mc["is_aspirated"] else BIT_RELEASE
                    for k in range(cf, nf):
                        fl[k] |= bit
                    spans.append({"ipa": ipa, "phase": "closure", "start_frame": cursor_fr, "end_frame": cursor_fr + cf})
                    spans.append({"ipa": ipa, "phase": "release", "start_frame": cursor_fr + cf, "end_frame": cursor_fr + nf})
            else:
                spans.append({"ipa": ipa, "phase": "normal", "start_frame": cursor_fr, "end_frame": cursor_fr + nf})

            ph_l.extend([pid] * nf)
            u8_l.extend(fl)
            f0_l.extend([f0_v if is_v else 0.0] * nf)
            v_l.extend([is_v] * nf)
            cursor_fr += nf

        ph = np.asarray(ph_l, dtype=np.uint8)
        u8 = np.asarray(u8_l, dtype=np.uint8)
        f0 = np.asarray(f0_l, dtype=np.float32)
        vb = np.asarray(v_l, dtype=bool)

        # Interpolate smooth F0 contour from neural f0_knots if available
        if f0_knots and len(f0_knots) >= 2:
            kt = np.array([float(pt["t"]) for pt in f0_knots], dtype=np.float32)
            khz = np.array([float(pt["hz"]) for pt in f0_knots], dtype=np.float32)
            order = np.argsort(kt)
            kt, khz = kt[order], khz[order]
            ft = (np.arange(len(ph), dtype=np.float32) + 0.5) * (FRAME_MS / 1000.0)
            f0_interp = np.interp(ft, kt, khz).astype(np.float32)
            f0 = np.where(vb, f0_interp, np.float32(0.0))

        return ph, u8, f0, vb, spans

    def predict_ipa2tract_chunked(
        self,
        ph: np.ndarray,
        u8: np.ndarray,
        f0_hz: np.ndarray,
        vb: np.ndarray,
        spans: Optional[Sequence[Dict[str, Any]]] = None,
        *,
        max_frames: int = DEFAULT_MAX_CHUNK_FRAMES,
    ) -> Tuple[np.ndarray, List[Dict[str, Any]]]:
        """Production-parity chunked IPA2Tract inference (exercises real <=10s sliding window & cosine blend)."""
        n_f = len(ph)
        f0_q = np.where(vb, np.round(np.clip(f0_hz, 0.0, 2000.0) * 16.0), 0.0).astype(np.int16)
        pb, cb, ab = self.pose_bank
        c108, xb, pm, _, _ = _build_v4_frame_conditioning(
            ph, u8, f0_q, np.zeros((n_f, 33), np.float32), self.feat32, pb, cb, ab, None
        )

        # Build proxy M27 array for `plan_control_chunks` (PR in dPa @ col 18)
        proxy_m27 = np.zeros((n_f, 27), dtype=np.float32)
        proxy_m27[:, 18] = np.where(ph == SIL_ID, 0.0, 7500.0)
        chunks = plan_control_chunks(
            proxy_m27,
            articulation_spans=spans,
            step_hz=50,
            max_frames=max_frames,
            split_on_pauses=True,
        )
        chunk_meta = [
            {
                "index": c.index, "start_frame": c.start_frame, "end_frame": c.end_frame,
                "left_is_silence": c.left_is_silence, "right_is_silence": c.right_is_silence,
                "cut_reason": c.cut_reason,
            }
            for c in chunks
        ]
        def _run_chunked_i2t(cond_in: np.ndarray, xb_in: np.ndarray, pm_in: np.ndarray, **_: Any) -> np.ndarray:
            if len(chunks) <= 1:
                m33_1 = self.s_i2t.run(
                    ["m33_norm"],
                    {"cond_108": cond_in[None], "x_base_33": xb_in[None], "pin_mask_33": pm_in[None]},
                )[0][0].astype(np.float32)
                return np.clip(m33_1, -1.0, 1.0)

            out_full = np.empty((n_f, 33), dtype=np.float32)
            chunk_outs: List[Tuple[Any, np.ndarray, int, int]] = []
            for ch in chunks:
                pad_l = 0 if ch.left_is_silence else min(IPA_OVERLAP_FRAMES, ch.start_frame)
                pad_r = 0 if ch.right_is_silence else min(IPA_OVERLAP_FRAMES, n_f - ch.end_frame)
                a, b = ch.start_frame - pad_l, ch.end_frame + pad_r
                pred = self.s_i2t.run(
                    ["m33_norm"],
                    {
                        "cond_108": np.ascontiguousarray(cond_in[None, a:b, :]),
                        "x_base_33": np.ascontiguousarray(xb_in[None, a:b, :]),
                        "pin_mask_33": np.ascontiguousarray(pm_in[None, a:b, :]),
                    },
                )[0][0].astype(np.float32)
                chunk_outs.append((ch, pred, pad_l, pad_r))

            for idx, (ch, pred, pad_l, _) in enumerate(chunk_outs):
                core = pred[pad_l : pad_l + ch.num_frames, :]
                out_full[ch.start_frame : ch.end_frame, :] = core
                if idx > 0 and not ch.left_is_silence:
                    prev_ch, prev_pred, prev_pad_l, prev_pad_r = chunk_outs[idx - 1]
                    blend_n = min(IPA_BLEND_FRAMES, prev_pad_r, pad_l, ch.num_frames, prev_ch.num_frames)
                    if blend_n > 0:
                        u = (np.arange(blend_n, dtype=np.float32) + 0.5) / float(blend_n)
                        w = (0.5 * (1.0 - np.cos(np.pi * u)))[:, None]
                        prev_tail = prev_pred[prev_pad_l + prev_ch.num_frames : prev_pad_l + prev_ch.num_frames + blend_n, :]
                        out_full[ch.start_frame : ch.start_frame + blend_n, :] = (1.0 - w) * prev_tail + w * core[:blend_n, :]
            return np.clip(out_full, -1.0, 1.0)

        m33_guarded = _predict_ipa2tract_m33_modal_guarded(
            _run_chunked_i2t,
            c108,
            xb,
            pm,
            f0_hz,
            vb.astype(np.float32),
            articulation_spans=list(spans) if spans else None,
            step_hz=50,
        )
        return np.clip(m33_guarded, -1.0, 1.0), chunk_meta

    def synthesize_24k_chunked(
        self,
        m33_norm: np.ndarray,
        f0_hz: np.ndarray,
        voiced: np.ndarray,
        spk_emb: np.ndarray,
        spans: Optional[Sequence[Dict[str, Any]]] = None,
        *,
        seed: int = 20261225,
        max_frames: int = DEFAULT_MAX_CHUNK_FRAMES,
        force_chunking: bool = False,
        split_on_pauses: bool = True,
    ) -> Tuple[np.ndarray, List[Dict[str, Any]]]:
        """Production-parity chunked Tract2Vox-Lite 24 kHz synthesis (exact `_stitch_vocoder_chunks` seams!)."""
        n_f = int(m33_norm.shape[0])
        pr_dpa = np.clip((m33_norm[:, IDX["PR"]] + 1.0) * 8000.0, 0.0, 16000.0)
        proxy_m27 = np.zeros((n_f, 27), dtype=np.float32)
        proxy_m27[:, :17] = m33_norm[:, :17]
        proxy_m27[:, 18] = pr_dpa

        eff_max = min(max_frames, 320) if force_chunking else max_frames
        chunks = plan_control_chunks(
            proxy_m27,
            articulation_spans=spans,
            step_hz=50,
            max_frames=eff_max,
            split_on_pauses=split_on_pauses,
        )
        chunk_meta = [
            {
                "index": c.index, "start_frame": c.start_frame, "end_frame": c.end_frame,
                "left_is_silence": c.left_is_silence, "right_is_silence": c.right_is_silence,
                "cut_reason": c.cut_reason,
            }
            for c in chunks
        ]
        f0_clean = np.where(voiced > 0.5, np.maximum(f0_hz, 20.0), np.float32(140.0)).astype(np.float32)
        v_f = np.asarray(voiced, dtype=np.float32)

        if len(chunks) <= 1:
            wav = synthesize_tract2vox_m33_24k_session(
                self.s_t2v, self.nsf, m33_norm, f0_clean, v_f, spk_emb, seed=seed
            )
            return wav, chunk_meta

        chunk_res: List[Tuple[Any, np.ndarray, int, int]] = []
        for ch in chunks:
            ctx_l = min(VOCODER_CTX_FRAMES, ch.start_frame)
            ctx_r = min(VOCODER_CTX_FRAMES, n_f - ch.end_frame)
            a, b = ch.start_frame - ctx_l, ch.end_frame + ctx_r
            w_sl = synthesize_tract2vox_m33_24k_session(
                self.s_t2v, self.nsf, m33_norm[a:b], f0_clean[a:b], v_f[a:b], spk_emb, seed=seed
            )
            chunk_res.append((ch, w_sl, ctx_l, ctx_r))

        wav = _stitch_vocoder_chunks(
            chunk_res,
            n_f,
            hop_samples=HOP_24K,
            xfade_samples=VOCODER_XFADE_SAMPLES_24K,
            max_lag_samples=VOCODER_ALIGN_MAX_LAG_24K,
        )
        return wav, chunk_meta

    def synth_ipa_segments(
        self,
        segs: Sequence[Tuple[str, int, float, Optional[str]]],
        spk_role: str = "male",
        *,
        seed: int = 20261225,
        pad_sil_frames: int = 6,
        force_chunking: bool = False,
        presets: Optional[Dict[str, Any]] = None,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, List[Dict[str, Any]]]:
        """Synthesize explicit `(ipa, n_frames, f0_hz, voqs_preset_or_None)` sequence."""
        ph_l = [SIL_ID] * pad_sil_frames
        u8_l = [0] * pad_sil_frames
        f0_l = [0.0] * pad_sil_frames
        vq_l: List[Optional[str]] = [None] * pad_sil_frames
        spans: List[Dict[str, Any]] = [{"ipa": "sil", "phase": "silence", "start_frame": 0, "end_frame": pad_sil_frames}]
        cur = pad_sil_frames

        for sym, nf, f0_v, vq in segs:
            if sym in ("<sil>", "sil", ""):
                ph_l.extend([SIL_ID] * nf)
                u8_l.extend([0] * nf)
                f0_l.extend([0.0] * nf)
                vq_l.extend([None] * nf)
                spans.append({"ipa": "sil", "phase": "silence", "start_frame": cur, "end_frame": cur + nf})
                cur += nf
                continue
            pid = self._resolve_pid(sym)
            mc = self.stop_meta[pid]
            is_v = bool(mc["is_voiced"]) and (vq != "whisper")
            if f0_v <= 0.0:
                is_v = False
            fl = [BIT_VOICED if is_v else 0] * nf
            if mc["is_stop"]:
                cf = max(1, nf // 2)
                for k in range(cf):
                    fl[k] |= BIT_CLOSURE
                bit = BIT_ASPIRATION if mc["is_aspirated"] else BIT_RELEASE
                for k in range(cf, nf):
                    fl[k] |= bit
                spans.append({"ipa": sym, "phase": "closure", "start_frame": cur, "end_frame": cur + cf})
                spans.append({"ipa": sym, "phase": "release", "start_frame": cur + cf, "end_frame": cur + nf})
            else:
                spans.append({"ipa": sym, "phase": "normal", "start_frame": cur, "end_frame": cur + nf})
            ph_l.extend([pid] * nf)
            u8_l.extend(fl)
            f0_l.extend([f0_v if is_v else 0.0] * nf)
            vq_l.extend([vq] * nf)
            cur += nf

        ph_l.extend([SIL_ID] * pad_sil_frames)
        u8_l.extend([0] * pad_sil_frames)
        f0_l.extend([0.0] * pad_sil_frames)
        vq_l.extend([None] * pad_sil_frames)
        spans.append({"ipa": "sil", "phase": "silence", "start_frame": cur, "end_frame": cur + pad_sil_frames})

        ph = np.asarray(ph_l, dtype=np.uint8)
        u8 = np.asarray(u8_l, dtype=np.uint8)
        f0_a = np.asarray(f0_l, dtype=np.float32)
        vb = np.asarray([(f0_a[i] > 0.0) and (ph[i] != SIL_ID) for i in range(len(ph))], dtype=bool)
        m33, _ = self.predict_ipa2tract_chunked(ph, u8, f0_a, vb, spans)

        f0_o = np.where(vb, f0_a, 140.0).astype(np.float32)
        v_o = vb.astype(np.float32)
        if presets:
            for vtag in sorted({t for t in vq_l if t is not None}):
                if vtag not in presets:
                    continue
                msk = np.asarray([t == vtag for t in vq_l], dtype=bool)
                pr = presets[vtag]
                mr = apply_m33_preset_phonation_morph(
                    m33, f0_o, v_o > 0.5,
                    M33PresetMorphConfig(preset_id=vtag, enable_f0_coupling=bool(pr.get("default_f0_coupling", False))),
                    preset_dict=pr,
                )
                m33[msk] = np.asarray(mr["m33_norm"], dtype=np.float32)[msk]
                f0_o[msk] = np.asarray(mr["f0_hz"], dtype=np.float32)[msk]
                v_o[msk] = np.asarray(mr["voiced"], dtype=np.float32)[msk]

        wav, chunk_meta = self.synthesize_24k_chunked(
            m33, f0_o, v_o, self.spk[spk_role], spans, seed=seed, force_chunking=force_chunking
        )
        return wav, m33, f0_o, v_o, chunk_meta


# ── Strict Collapse Detector Suite ───────────────────────────────────────────


def _measure_hf_whistle_prominence_db(wav_24k: np.ndarray) -> Tuple[float, float, float, float]:
    """Return `(hi8_12k_ratio_db, max_narrow_prom_db, peak_freq_hz, peak_bin_rel_frame_db)` over 5.5–11.5 kHz."""
    w = np.asarray(wav_24k, dtype=np.float64)
    if len(w) < 1024:
        return -60.0, 0.0, 0.0, -100.0
    n_fft = 2048
    hop = 480
    win = np.hanning(n_fft)
    freqs = np.fft.rfftfreq(n_fft, 1.0 / float(SR_24K))
    m_hi = freqs >= 8000.0
    m_wh = (freqs >= 5500.0) & (freqs <= 11500.0)
    f_wh = freqs[m_wh]

    hi_sum = 0.0
    tot_sum = 0.0
    max_prom = 0.0
    best_freq = 0.0
    best_rel_db = -100.0
    for s0 in range(0, len(w) - n_fft + 1, hop):
        seg = w[s0 : s0 + n_fft]
        rms = float(np.sqrt(np.mean(seg * seg)))
        if rms < 0.005:
            continue
        sp = np.abs(np.fft.rfft(seg * win)) ** 2
        sp_tot = float(sp.sum())
        hi_sum += float(sp[m_hi].sum())
        tot_sum += sp_tot
        sp_wh = sp[m_wh]
        sub_db = 10.0 * np.log10(sp_wh + 1e-14)
        if len(sub_db) >= 25:
            pad = np.pad(sub_db, 10, mode="edge")
            w21 = np.lib.stride_tricks.sliding_window_view(pad, 21)
            med21 = np.median(w21, axis=-1)
            diff = sub_db - med21
            k = int(np.argmax(diff))
            prom = float(diff[k])
            if prom > max_prom:
                max_prom = prom
                best_freq = float(f_wh[k])
                best_rel_db = float(10.0 * math.log10((float(sp_wh[k]) + 1e-18) / (sp_tot + 1e-18)))

    hi_ratio_db = 10.0 * math.log10((hi_sum + 1e-18) / (tot_sum + 1e-18)) if tot_sum > 0 else -60.0
    return round(hi_ratio_db, 2), round(max_prom, 2), round(best_freq, 1), round(best_rel_db, 1)


def detect_audio_collapse(
    wav: np.ndarray,
    m33_norm: np.ndarray,
    f0_target: np.ndarray,
    voiced_target: np.ndarray,
    chunk_meta: Sequence[Dict[str, Any]],
    *,
    expect_pitch_tracking: bool = True,
    target_const_f0: Optional[float] = None,
    allow_quiet_voqs: bool = False,
    allow_bright_hf: bool = False,
) -> Dict[str, Any]:
    """Run exhaustive collapse detection on one synthesized 24 kHz waveform."""
    x = np.asarray(wav, dtype=np.float32).reshape(-1)
    n_f = int(m33_norm.shape[0])
    expected_len = n_f * HOP_24K

    all_finite = bool(np.all(np.isfinite(x)))
    len_ok = (len(x) == expected_len)
    if not all_finite or len(x) == 0:
        return {
            "status": "FAIL",
            "flags": ["NON_FINITE_OR_EMPTY"],
            "all_finite": all_finite,
            "len_ok": len_ok,
        }

    peak_abs = float(np.max(np.abs(x)))
    clipped_n = int(np.sum(np.abs(x) >= 0.999))
    clipped_pct = 100.0 * clipped_n / max(1, len(x))
    rms_all = float(np.sqrt(np.mean(x.astype(np.float64) ** 2) + 1e-14))
    rms_dbfs = 20.0 * math.log10(max(rms_all, 1e-9))

    # DC offset (global & max 40 ms sliding window)
    dc_global = float(abs(np.mean(x.astype(np.float64))))
    win_dc = min(len(x), 960)
    if len(x) >= win_dc:
        cs = np.cumsum(np.insert(x.astype(np.float64), 0, 0.0))
        dc_win_max = float(np.max(np.abs((cs[win_dc:] - cs[:-win_dc]) / float(win_dc))))
    else:
        dc_win_max = dc_global

    # Sample-to-sample pop/click detector
    dx = np.abs(np.diff(x))
    max_abs_delta = float(np.max(dx)) if len(dx) else 0.0
    p999_abs_delta = float(np.percentile(dx, 99.9)) if len(dx) else 0.0
    idx_max_dx = int(np.argmax(dx)) if len(dx) else 0
    local_seg = x[max(0, idx_max_dx - 240) : min(len(x), idx_max_dx + 240)]
    local_rms = float(np.sqrt(np.mean(local_seg.astype(np.float64) ** 2) + 1e-12))
    click_spike_ratio = max_abs_delta / max(local_rms, 0.01)

    # Multi-chunk seam audit
    seam_max_delta = 0.0
    seam_max_rms_jump_db = 0.0
    seam_details: List[Dict[str, Any]] = []
    if len(chunk_meta) > 1:
        for cm in chunk_meta[1:]:
            sf_idx = int(cm["start_frame"])
            s_pos = sf_idx * HOP_24K
            if 240 <= s_pos < len(x) - 240:
                s_dx = float(np.max(np.abs(np.diff(x[s_pos - 16 : s_pos + 16]))))
                r_l = float(np.sqrt(np.mean(x[s_pos - 240 : s_pos].astype(np.float64) ** 2) + 1e-12))
                r_r = float(np.sqrt(np.mean(x[s_pos : s_pos + 240].astype(np.float64) ** 2) + 1e-12))
                j_db = abs(20.0 * math.log10(max(r_r, 1e-6) / max(r_l, 1e-6))) if (r_l > 0.008 and r_r > 0.008) else 0.0
                seam_max_delta = max(seam_max_delta, s_dx)
                seam_max_rms_jump_db = max(seam_max_rms_jump_db, j_db)
                seam_details.append({
                    "frame": sf_idx,
                    "sec": round(sf_idx * 0.02, 2),
                    "left_is_silence": cm["left_is_silence"],
                    "cut_reason": cm["cut_reason"],
                    "seam_max_delta": round(s_dx, 4),
                    "seam_rms_jump_db": round(j_db, 2),
                })

    # Active voiced dropout / silence hole check (interior of voiced runs >= 3 frames, PR >= 150 Pa, excluding stop closures)
    fr_rms = np.array(
        [float(np.sqrt(np.mean(x[i * HOP_24K : (i + 1) * HOP_24K].astype(np.float64) ** 2) + 1e-14)) for i in range(n_f)],
        dtype=np.float32,
    )
    fr_db = 20.0 * np.log10(np.maximum(fr_rms, 1e-9))
    pr_pa = 0.5 * (m33_norm[:, IDX["PR"]].clip(-1.0, 1.0) + 1.0) * 1600.0
    ra_v = m33_norm[:, IDX["RA"]]
    v_bool = (voiced_target > 0.5) & (pr_pa >= 180.0) & (ra_v > 0.10)
    # Erode 1 frame on both ends of voiced spans so natural onset/offset ramps aren't counted as dropouts
    if n_f >= 3:
        v_interior = np.zeros(n_f, dtype=bool)
        v_interior[1:-1] = v_bool[:-2] & v_bool[1:-1] & v_bool[2:]
    else:
        v_interior = v_bool
    n_v_int = int(v_interior.sum())
    if n_v_int > 0:
        min_voiced_dbfs = float(np.min(fr_db[v_interior]))
        med_voiced_dbfs = float(np.median(fr_db[v_interior]))
        dropout_n_55 = int(np.sum(fr_db[v_interior] < -55.0))
        dropout_n_45 = int(np.sum(fr_db[v_interior] < -45.0))
    else:
        min_voiced_dbfs = 0.0
        med_voiced_dbfs = 0.0
        dropout_n_55 = 0
        dropout_n_45 = 0

    # HF whistle & 50 Hz checkerboard ripple
    hi8_12k_db, hf_whistle_prom_db, hf_whistle_freq_hz, hf_whistle_bin_rel_db = _measure_hf_whistle_prominence_db(x)
    cb50_max_db = float(_max_sliding_50hz_cb_db(x))

    # F0 octave-jump / pitch accuracy check
    f0_octave_jump_pct = 0.0
    f0_med_err_st: Optional[float] = None
    dft_peak_hz: Optional[float] = None
    dft_hnr_db: Optional[float] = None
    if target_const_f0 is not None:
        hnr_v, pk_v, _ = _measure_hnr_and_peak_f0_24k(x, target_const_f0)
        dft_peak_hz = round(pk_v, 1)
        dft_hnr_db = round(hnr_v, 2)
        f0_med_err_st = round(abs(12.0 * math.log2(max(pk_v, 1.0) / max(target_const_f0, 1.0))), 3)
        if f0_med_err_st > 6.0:
            f0_octave_jump_pct = 100.0
    elif expect_pitch_tracking and n_v_int >= 5:
        w16 = resample_poly(x, 2, 3).astype(np.float32)
        pa, va = extract_m33_wide_f0_np(w16)
        n_m = min(len(pa), n_f)
        if n_m >= 2:
            errs_st = []
            for fi in np.flatnonzero(v_interior[:n_m]):
                if va[fi] and pa[fi] > 35.0 and 55.0 <= f0_target[fi] <= 1100.0:
                    errs_st.append(abs(12.0 * math.log2(float(pa[fi]) / float(f0_target[fi]))))
            if errs_st:
                arr_e = np.asarray(errs_st, dtype=np.float32)
                f0_med_err_st = round(float(np.median(arr_e)), 2)
                f0_octave_jump_pct = round(100.0 * float(np.mean(arr_e > 6.0)), 2)

    # Strict verdict rules
    flags: List[str] = []
    warns: List[str] = []
    if not len_ok:
        flags.append(f"LEN_MISMATCH({len(x)}!={expected_len})")
    if clipped_pct > 0.50:
        flags.append(f"HEAVY_CLIPPING({clipped_pct:.2f}%)")
    elif clipped_n > 0:
        warns.append(f"MINOR_CLIPPING({clipped_n}smp/{clipped_pct:.3f}%)")
    if (not allow_quiet_voqs) and dropout_n_55 > 0:
        flags.append(f"VOICED_DROPOUT_LT_55DBFS({dropout_n_55}fr,min={min_voiced_dbfs:.1f})")
    elif (not allow_quiet_voqs) and dropout_n_45 > 2:
        warns.append(f"LOW_VOICED_RMS_LT_45DBFS({dropout_n_45}fr,min={min_voiced_dbfs:.1f})")
    if dc_global > 0.03 or dc_win_max > 0.12:
        flags.append(f"DC_OFFSET(glob={dc_global:.4f},win={dc_win_max:.4f})")
    elif dc_global > 0.01:
        warns.append(f"MILD_DC({dc_global:.4f})")
    if max_abs_delta > 0.85 and click_spike_ratio > 8.0:
        flags.append(f"CLICK_POP(dx={max_abs_delta:.3f},ratio={click_spike_ratio:.1f})")
    if seam_max_delta > 0.45:
        flags.append(f"SEAM_CLICK(dx={seam_max_delta:.3f})")
    elif seam_max_delta > 0.25 or seam_max_rms_jump_db > 6.0:
        warns.append(f"SEAM_NOTICE(dx={seam_max_delta:.3f},jump={seam_max_rms_jump_db:.1f}dB)")
    if (not allow_bright_hf) and hi8_12k_db > -4.0:
        flags.append(f"HF_EXPLOSION(hi8_12k={hi8_12k_db:.1f}dB)")
    if (not allow_bright_hf) and hf_whistle_prom_db > 28.0 and hf_whistle_bin_rel_db > -30.0:
        warns.append(f"HF_WHISTLE({hf_whistle_prom_db:.1f}dB@{hf_whistle_freq_hz:.0f}Hz,rel={hf_whistle_bin_rel_db:+.1f}dB)")
    if cb50_max_db > 11.0:
        flags.append(f"CB50_SPIKE({cb50_max_db:.2f}dB)")
    elif cb50_max_db > 8.5:
        warns.append(f"CB50_ELEVATED({cb50_max_db:.2f}dB)")
    if expect_pitch_tracking and f0_octave_jump_pct > 15.0:
        flags.append(f"F0_OCTAVE_JUMP({f0_octave_jump_pct:.1f}%)")
    elif expect_pitch_tracking and f0_octave_jump_pct > 5.0:
        warns.append(f"F0_TRACK_DRIFT({f0_octave_jump_pct:.1f}%)")
    if target_const_f0 is not None and f0_med_err_st is not None and f0_med_err_st > 0.6:
        flags.append(f"CONST_F0_OFF({f0_med_err_st:.2f}st,pk={dft_peak_hz}Hz)")

    status = "FAIL" if flags else ("WARN" if warns else "PASS")
    return {
        "status": status,
        "flags": flags,
        "warns": warns,
        "sec": round(len(x) / float(SR_24K), 2),
        "n_frames": n_f,
        "n_chunks": len(chunk_meta),
        "all_finite": all_finite,
        "len_ok": len_ok,
        "peak_abs": round(peak_abs, 4),
        "clipped_samples": clipped_n,
        "clipped_pct": round(clipped_pct, 4),
        "rms_dbfs": round(rms_dbfs, 2),
        "min_voiced_dbfs": round(min_voiced_dbfs, 2),
        "med_voiced_dbfs": round(med_voiced_dbfs, 2),
        "dropout_lt55_frames": dropout_n_55,
        "max_abs_delta": round(max_abs_delta, 4),
        "p999_abs_delta": round(p999_abs_delta, 4),
        "click_spike_ratio": round(click_spike_ratio, 2),
        "dc_global": round(dc_global, 5),
        "dc_win_max": round(dc_win_max, 5),
        "hi8_12k_ratio_db": hi8_12k_db,
        "hf_whistle_prom_db": hf_whistle_prom_db,
        "hf_whistle_freq_hz": hf_whistle_freq_hz,
        "hf_whistle_bin_rel_db": hf_whistle_bin_rel_db,
        "max_sliding_50hz_cb_db": round(cb50_max_db, 2),
        "f0_med_err_st": f0_med_err_st,
        "f0_octave_jump_pct": f0_octave_jump_pct,
        "dft_peak_hz": dft_peak_hz,
        "dft_hnr_db": dft_hnr_db,
        "seam_max_delta": round(seam_max_delta, 4),
        "seam_max_rms_jump_db": round(seam_max_rms_jump_db, 2),
        "seams": seam_details,
    }


def _compute_centroid_1500_5500(w: np.ndarray) -> float:
    seg = np.asarray(w, dtype=np.float64)
    i0, i1 = int(len(seg) * 0.2), int(len(seg) * 0.8)
    s = seg[i0:i1]
    if len(s) < 256:
        return 0.0
    sp = np.abs(np.fft.rfft(s * np.hanning(len(s)))) ** 2
    fr = np.fft.rfftfreq(len(s), 1.0 / float(SR_24K))
    m = (fr >= 1500.0) & (fr <= 5500.0)
    return float(np.sum(fr[m] * sp[m]) / (np.sum(sp[m]) + 1e-12))


# ── Main QA Runner ───────────────────────────────────────────────────────────

def main() -> None:
    t_all = time.perf_counter()
    QA_DIR.mkdir(parents=True, exist_ok=True)
    WAV_DIR.mkdir(parents=True, exist_ok=True)
    REF_WAV_DIR.mkdir(parents=True, exist_ok=True)

    # Snapshot protected Core 2.2 files before run
    protected_paths = [
        BUNDLE_ROOT / "models" / "manifest.json",
        BUNDLE_ROOT / "models" / "Tract2Vox-Lite" / "tract2vox_lite.onnx",
        BUNDLE_ROOT / "models" / "Tract2Vox-Lite" / "tract2vox_m33_24k_nsf_params.json",
        BUNDLE_ROOT / "models" / "IPA2Tract-Lite" / "ipa2tract_lite.onnx",
        BUNDLE_ROOT / "models" / "Text2Prosody-Lite" / "text2prosody_lite.onnx",
        REPO_ROOT / "assets" / "web-synthesis" / "inputs.lock.json",
        REPO_ROOT / "scripts" / "portable" / "inputs.lock.json",
    ]
    sha_before = {str(p.relative_to(REPO_ROOT)): _sha256_file(p) for p in protected_paths if p.is_file()}

    print("=== Loading Core 2.3 Staging & Core 2.2 Frozen Stacks (CPU-only) ===", flush=True)
    c23 = SynthStack("core23")
    c22 = SynthStack("core22")
    presets = load_m33_builtin_presets()

    cases: List[Dict[str, Any]] = []
    spec_panels_meta: List[Dict[str, Any]] = []  # {title, wav_path, seams}

    def _record(
        cid: str,
        cat: str,
        desc: str,
        wav: np.ndarray,
        m33: np.ndarray,
        f0: np.ndarray,
        v: np.ndarray,
        cmeta: List[Dict[str, Any]],
        *,
        extra: Optional[Dict[str, Any]] = None,
        c22_wav_pair: Optional[Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, List[Dict[str, Any]]]] = None,
        add_spec: bool = False,
        spec_title: Optional[str] = None,
        **det_kw: Any,
    ) -> Dict[str, Any]:
        wp = WAV_DIR / f"{cid}.wav"
        _save_wav_raw(wp, wav)
        qa = detect_audio_collapse(wav, m33, f0, v, cmeta, **det_kw)
        entry: Dict[str, Any] = {
            "id": cid,
            "category": cat,
            "desc": desc,
            "wav_path": str(wp.relative_to(REPO_ROOT)).replace("\\", "/"),
            "qa": qa,
        }
        if extra:
            entry["extra"] = extra
        if c22_wav_pair is not None:
            w22, m22, f22, v22, cm22 = c22_wav_pair
            rp = REF_WAV_DIR / f"{cid}_core22.wav"
            _save_wav_raw(rp, w22)
            qa22 = detect_audio_collapse(w22, m22, f22, v22, cm22, **det_kw)
            entry["core22_ref"] = {
                "wav_path": str(rp.relative_to(REPO_ROOT)).replace("\\", "/"),
                "status": qa22["status"],
                "rms_dbfs": qa22["rms_dbfs"],
                "max_sliding_50hz_cb_db": qa22["max_sliding_50hz_cb_db"],
                "hi8_12k_ratio_db": qa22["hi8_12k_ratio_db"],
                "peak_abs": qa22["peak_abs"],
                "flags": qa22["flags"],
                "warns": qa22["warns"],
            }
        cases.append(entry)
        if add_spec:
            seam_s = [float(s["sec"]) for s in qa.get("seams", [])]
            spec_panels_meta.append({
                "title": spec_title or cid,
                "wav_path": str(wp.relative_to(REPO_ROOT)).replace("\\", "/"),
                "seams": seam_s,
            })
        print(
            f"  [{qa['status']:4s}] {cid:32s} | {qa['sec']:5.2f}s ch={qa['n_chunks']} rms={qa['rms_dbfs']:+5.1f}dBFS "
            f"pk={qa['peak_abs']:.3f} cb50={qa['max_sliding_50hz_cb_db']:4.2f} dx={qa['max_abs_delta']:.3f} "
            f"f0oct={qa['f0_octave_jump_pct']:4.1f}% flags={qa['flags']} warns={qa['warns']}",
            flush=True,
        )
        return entry

    # ── Category A: Long-Sentence & Multilingual Full Pipeline ───────────────
    print("\n--- Category A: Long-Sentence & Multilingual Full Pipeline ---", flush=True)

    # A01: Long Mandarin Chinese ~14-16s (multi-chunk seam stress test + Core 2.2 A/B)
    zh_long_text = (
        "春江潮水连海平，海上明月共潮生。"
        "滟滟随波千万里，何处春江无月明！"
        "语音学实验不仅观察声波频谱，更要还原发声器官在三维声道里的连续协同运动。"
        "请仔细核查长句分块接缝处，是否有咔嗒爆音、断帧掉声或者异常共振。"
    )
    def _run_text_case(stack: SynthStack, text: str, lang: str, base_f0: float, spk_role: str, *, ja_moras=None, ipa_syllables=None, force_chunking=False):
        pr = stack.run_prosody(text, lang=lang, base_f0=base_f0, ja_moras=ja_moras, ipa_syllables=ipa_syllables)
        kfs = pr["keyframes_neural"]
        ph, u8, f0, vb, spans = stack.keyframes_to_frames(kfs, f0_knots=pr.get("f0_knots_neural"), default_f0=base_f0)
        m33, _ = stack.predict_ipa2tract_chunked(ph, u8, f0, vb, spans)
        wav, cm = stack.synthesize_24k_chunked(m33, f0, vb.astype(np.float32), stack.spk[spk_role], spans, seed=20261225, force_chunking=force_chunking)
        return pr, wav, m33, f0, vb.astype(np.float32), cm, kfs

    pr_zh23, w_zh23, m_zh23, f_zh23, v_zh23, cm_zh23, _ = _run_text_case(c23, zh_long_text, "zh", 135.0, "male", force_chunking=True)
    _, w_zh22, m_zh22, f_zh22, v_zh22, cm_zh22, _ = _run_text_case(c22, zh_long_text, "zh", 135.0, "male", force_chunking=True)
    _record(
        "A01_zh_long_15s_male", "A_multilingual", "汉语长段多句（检验滑窗分块接缝与韵律）",
        w_zh23, m_zh23, f_zh23, v_zh23, cm_zh23,
        extra={"neural_total_sec": pr_zh23["neural_total_sec"], "n_phones": len(pr_zh23["phone_cards"])},
        c22_wav_pair=(w_zh22, m_zh22, f_zh22, v_zh22, cm_zh22),
        add_spec=True, spec_title="A01 汉语长段（男声，含分块接缝）",
    )

    # A02: Long English ~14-16s female (fricatives, aspirated stops, chunk seams)
    en_long_text = (
        "Articulatory speech synthesis translates narrow phonetic symbols into continuous vocal tract motion. "
        "Please pay close attention to voiceless aspirated stops like pie, tie, and key, "
        "as well as crisp sibilant fricatives such as six shining shells by the seashore. "
        "Finally, verify that every sliding window boundary across this long passage stays completely seamless."
    )
    pr_en23, w_en23, m_en23, f_en23, v_en23, cm_en23, _ = _run_text_case(c23, en_long_text, "en", 215.0, "female", force_chunking=True)
    _, w_en22, m_en22, f_en22, v_en22, cm_en22, _ = _run_text_case(c22, en_long_text, "en", 215.0, "female", force_chunking=True)
    _record(
        "A02_en_long_15s_female", "A_multilingual", "英语长段多句（女声，检验送气/擦音/分块接缝）",
        w_en23, m_en23, f_en23, v_en23, cm_en23,
        extra={"neural_total_sec": pr_en23["neural_total_sec"], "n_phones": len(pr_en23["phone_cards"])},
        c22_wav_pair=(w_en22, m_en22, f_en22, v_en22, cm_en22),
        add_spec=True, spec_title="A02 英语长段（女声，含分块接缝）",
    )

    # A03: Japanese ここ vs こうこう (Text2Prosody v3.1 duration contrast + audio)
    ja_koko_moras = [
        {"text": "こ", "ipa": "k o", "tone": "L"},
        {"text": "こ", "ipa": "k o", "tone": "H", "pause_ms": 220},
        {"text": "こう", "ipa": "k oː", "tone": "L"},
        {"text": "こう", "ipa": "k oː", "tone": "H", "pause_ms": 120},
    ]
    pr_ja23, w_ja23, m_ja23, f_ja23, v_ja23, cm_ja23, _ = _run_text_case(c23, "ここ こうこう", "ja", 145.0, "male", ja_moras=ja_koko_moras)
    pr_ja22, w_ja22, m_ja22, f_ja22, v_ja22, cm_ja22, _ = _run_text_case(c22, "ここ こうこう", "ja", 145.0, "male", ja_moras=ja_koko_moras)
    cards23 = [c for c in pr_ja23["phone_cards"] if c["ipa"] != "sil"]
    koko_ms_23 = sum(c["dur_ms"] for c in cards23[:4])
    koukou_ms_23 = sum(c["dur_ms"] for c in cards23[4:8])
    cards22 = [c for c in pr_ja22["phone_cards"] if c["ipa"] != "sil"]
    koko_ms_22 = sum(c["dur_ms"] for c in cards22[:4])
    koukou_ms_22 = sum(c["dur_ms"] for c in cards22[4:8])
    _record(
        "A03_ja_koko_koukou_contrast", "A_multilingual", "日语长短元音对比（ここ vs こうこう）",
        w_ja23, m_ja23, f_ja23, v_ja23, cm_ja23,
        extra={
            "c23_koko_ms": round(koko_ms_23, 1), "c23_koukou_ms": round(koukou_ms_23, 1),
            "c23_ratio_pct": round(100.0 * (koukou_ms_23 / max(koko_ms_23, 1.0) - 1.0), 1),
            "c22_koko_ms": round(koko_ms_22, 1), "c22_koukou_ms": round(koukou_ms_22, 1),
        },
        c22_wav_pair=(w_ja22, m_ja22, f_ja22, v_ja22, cm_ja22),
        add_spec=True, spec_title="A03 日语 ここ / こうこう 长短音对比",
    )

    # A04: Long Japanese ~12s female (ja_moras pitch accent + chunk seam)
    ja_long_moras: List[Dict[str, Any]] = []
    ja_phrase_1 = [
        ("こ", "k o", "L", 0), ("の", "n o", "H", 0), ("は", "h a", "H", 0), ("し", "ɕ i", "L", 160),
        ("を", "o", "L", 0), ("わ", "w a", "H", 0), ("た", "t a", "H", 0), ("る", "ɾ u", "H", 0), ("と", "t o", "L", 260),
        ("と", "t o", "L", 0), ("う", "oː", "H", 0), ("きょ", "kʲ o", "H", 0), ("う", "oː", "H", 0), ("の", "n o", "H", 0),
        ("そ", "s o", "H", 0), ("ら", "ɾ a", "L", 0), ("が", "ɡ a", "L", 0), ("み", "m i", "L", 0), ("え", "e", "H", 0), ("ま", "m a", "H", 0), ("す", "s u", "L", 320),
    ]
    for rep in range(3):
        for tx, ip, tn, pm_ms in ja_phrase_1:
            ja_long_moras.append({"text": tx, "ipa": ip, "tone": tn, "pause_ms": pm_ms})
    pr_jal, w_jal, m_jal, f_jal, v_jal, cm_jal, _ = _run_text_case(c23, "日本語長文", "ja", 220.0, "female", ja_moras=ja_long_moras, force_chunking=True)
    _record(
        "A04_ja_long_12s_female", "A_multilingual", "日语长句（女声，高低音调 + 长元音 + 分块接缝）",
        w_jal, m_jal, f_jal, v_jal, cm_jal,
        extra={"neural_total_sec": pr_jal["neural_total_sec"]},
    )

    # A05: Korean AP & stops (fortis ㄲ/ㄸ/ㅃ/ㅆ/ㅉ + aspirated ㅍ/ㅋ/ㅌ) — explicit ZERO U+0348 fortis check!
    ko_text = "안녕하세요, 오늘 서울 날씨가 아주 맑고 따뜻합니다. 파도 소리가 들려요."
    ko_ipa_syllables = [
        {"text": "안", "phones": ["a", "n"]},
        {"text": "녕", "phones": ["ɲ", "ʌ", "ŋ"]},
        {"text": "하", "phones": ["h", "a"]},
        {"text": "세", "phones": ["s", "e"]},
        {"text": "요", "phones": ["j", "o"], "pause_ms": 180},
        {"text": "오", "phones": ["o"]},
        {"text": "늘", "phones": ["n", "ɯ", "l"], "pause_ms": 60},
        {"text": "서", "phones": ["s", "ʌ"]},
        {"text": "울", "phones": ["u", "l"], "pause_ms": 60},
        {"text": "날", "phones": ["n", "a", "l"]},
        {"text": "씨", "phones": ["ɕ", "i"]},       # fortis ㅆ -> plain ɕ (ZERO U+0348!)
        {"text": "가", "phones": ["ɡ", "a"], "pause_ms": 80},
        {"text": "아", "phones": ["a"]},
        {"text": "주", "phones": ["dʑ", "u"], "pause_ms": 60},
        {"text": "맑", "phones": ["m", "a", "l"]},
        {"text": "고", "phones": ["k", "o"], "pause_ms": 60},  # post-obstruent fortis -> plain k
        {"text": "따", "phones": ["t", "a"]},       # fortis ㄸ -> plain t (ZERO U+0348!)
        {"text": "뜻", "phones": ["t", "ɯ", "t"]},
        {"text": "함", "phones": ["h", "a", "m"]},
        {"text": "니", "phones": ["n", "i"]},
        {"text": "다", "phones": ["d", "a"], "pause_ms": 220},
        {"text": "파", "phones": ["pʰ", "a"]},      # aspirated ㅍ
        {"text": "도", "phones": ["d", "o"], "pause_ms": 60},
        {"text": "소", "phones": ["s", "o"]},
        {"text": "리", "phones": ["ɾ", "i"]},
        {"text": "가", "phones": ["ɡ", "a"], "pause_ms": 60},
        {"text": "들", "phones": ["t", "ɯ", "l"]},
        {"text": "려", "phones": ["ɾ", "j", "ʌ"]},
        {"text": "요", "phones": ["j", "o"], "pause_ms": 120},
    ]
    pr_ko, w_ko, m_ko, f_ko, v_ko, cm_ko, kfs_ko = _run_text_case(
        c23, ko_text, "ko", 150.0, "male", ipa_syllables=ko_ipa_syllables
    )
    ko_g2p_ts = (REPO_ROOT / "packages" / "g2p-ts" / "src" / "korean-g2p.ts").read_text(encoding="utf-8")
    ko_fortis_ipas = [str(k.get("ipa", "")) for k in kfs_ko if "\u0348" in str(k.get("ipa", ""))]
    _record(
        "A05_ko_ap_zero_fortis", "A_multilingual", "韩语韵律与塞音（验证严格零 U+0348）",
        w_ko, m_ko, f_ko, v_ko, cm_ko,
        extra={
            "u0348_count": len(ko_fortis_ipas),
            "u0348_hits": ko_fortis_ipas,
            "korean_g2p_ts_has_u0348_emission": any("\u0348" in ln for ln in ko_g2p_ts.splitlines() if "onset =" in ln),
            "n_phones": len(pr_ko["phone_cards"]),
        },
        add_spec=True, spec_title="A05 韩语（零 U+0348 核验）",
    )

    # A06: Cantonese 6-tone + unreleased entering stops (-p̚, -t̚, -k̚)
    yue_segs = [
        ("s", 6, 0.0, None), ("i", 10, 175.0, None), ("k", 4, 0.0, None), ("<sil>", 3, 0.0, None),
        ("f", 5, 0.0, None), ("a", 9, 130.0, None), ("n", 6, 132.0, None), ("<sil>", 4, 0.0, None),
        ("tɕ", 5, 0.0, None), ("ɔ", 10, 140.0, None), ("i", 6, 165.0, None), ("<sil>", 3, 0.0, None),
        ("k", 5, 0.0, None), ("i", 9, 150.0, None), ("n", 6, 148.0, None), ("<sil>", 4, 0.0, None),
        ("h", 5, 0.0, None), ("œ", 10, 128.0, None), ("ŋ", 6, 125.0, None), ("<sil>", 3, 0.0, None),
        ("k", 5, 0.0, None), ("ɔ", 9, 135.0, None), ("ŋ", 6, 155.0, None), ("<sil>", 3, 0.0, None),
        ("p", 5, 0.0, None), ("a", 8, 150.0, None), ("t", 4, 0.0, None), ("<sil>", 4, 0.0, None),
        ("s", 6, 0.0, None), ("ɐ", 7, 170.0, None), ("p", 4, 0.0, None),
    ]
    w_yue, m_yue, f_yue, v_yue, cm_yue = c23.synth_ipa_segments(yue_segs, "male")
    _record("A06_yue_cantonese_tones", "A_multilingual", "粤语六调与入声塞尾（男声严式 IPA）", w_yue, m_yue, f_yue, v_yue, cm_yue)

    # A07: Narrow IPA difficult consonants (palatal, uvular, pharyngeal, trill, retroflex, lateral fricative)
    nipa_segs = [
        ("a", 8, 145.0, None), ("c", 6, 0.0, None), ("a", 8, 145.0, None), ("<sil>", 5, 0.0, None),
        ("a", 8, 145.0, None), ("ɟ", 6, 140.0, None), ("a", 8, 145.0, None), ("<sil>", 5, 0.0, None),
        ("a", 8, 145.0, None), ("ɲ", 7, 142.0, None), ("a", 8, 145.0, None), ("<sil>", 5, 0.0, None),
        ("a", 8, 145.0, None), ("ç", 8, 0.0, None), ("a", 8, 145.0, None), ("<sil>", 5, 0.0, None),
        ("a", 8, 145.0, None), ("q", 6, 0.0, None), ("a", 8, 145.0, None), ("<sil>", 5, 0.0, None),
        ("a", 8, 145.0, None), ("χ", 8, 0.0, None), ("a", 8, 145.0, None), ("<sil>", 5, 0.0, None),
        ("a", 8, 145.0, None), ("r", 10, 142.0, None), ("a", 8, 145.0, None), ("<sil>", 5, 0.0, None),
        ("a", 8, 145.0, None), ("ħ", 8, 0.0, None), ("a", 8, 145.0, None), ("<sil>", 5, 0.0, None),
        ("a", 8, 145.0, None), ("ʕ", 8, 136.0, None), ("a", 8, 145.0, None), ("<sil>", 5, 0.0, None),
        ("a", 8, 145.0, None), ("ɬ", 8, 0.0, None), ("a", 8, 145.0, None),
    ]
    w_nipa, m_nipa, f_nipa, v_nipa, cm_nipa = c23.synth_ipa_segments(nipa_segs, "male")
    _record(
        "A07_narrow_ipa_rare_consonants", "A_multilingual", "严式 IPA 罕见辅音串（硬腭/小舌/颤音/咽音/边擦音）",
        w_nipa, m_nipa, f_nipa, v_nipa, cm_nipa,
        add_spec=True, spec_title="A07 严式 IPA（c/ɟ/ɲ/ç/q/χ/r/ħ/ʕ/ɬ）",
    )

    # ── Category B: VoQS 7 Presets & Continuous Slider Sweeps ────────────────
    print("\n--- Category B: VoQS 7 Presets & ASP_G / LH Sweeps ---", flush=True)
    voqs_base_text = "声音从声带发出，经过声道共鸣变化。"
    pr_vb = c23.run_prosody(voqs_base_text, lang="zh", base_f0=185.0)
    ph_vb, u8_vb, f0_vb, vb_vb, sp_vb = c23.keyframes_to_frames(pr_vb["keyframes_neural"], f0_knots=pr_vb["f0_knots_neural"], default_f0=185.0)
    m33_vb, _ = c23.predict_ipa2tract_chunked(ph_vb, u8_vb, f0_vb, vb_vb, sp_vb)
    f0_vb_clean = np.where(vb_vb, f0_vb, 185.0).astype(np.float32)

    voqs_nh_summary: Dict[str, float] = {}
    for idx_v, pid in enumerate(("modal", "breathy", "whispery", "whisper", "creaky", "falsetto", "pressed", "creak"), start=1):
        p_dict = presets[pid]
        mr = apply_m33_preset_phonation_morph(
            m33_vb, f0_vb_clean, vb_vb,
            M33PresetMorphConfig(preset_id=pid, enable_f0_coupling=bool(p_dict.get("default_f0_coupling", False))),
            preset_dict=p_dict,
        )
        m_v = np.asarray(mr["m33_norm"], dtype=np.float32)
        f_v = np.asarray(mr["f0_hz"], dtype=np.float32)
        v_v = np.asarray(mr["voiced"], dtype=np.float32)
        w_v, cm_v = c23.synthesize_24k_chunked(m_v, f_v, v_v, c23.spk["female"], sp_vb, seed=20261225)
        vm = _measure_voqs_audio_metrics(w_v)
        voqs_nh_summary[pid] = vm["nh_db"]
        _record(
            f"B0{idx_v}_voqs_{pid}", "B_voqs_sliders", f"VoQS 发声态预设：{pid}",
            w_v, m_v, f_v, v_v, cm_v,
            extra={"voqs_metrics": vm},
            expect_pitch_tracking=(pid in ("modal", "breathy", "falsetto", "pressed")),
            allow_quiet_voqs=(pid in ("whisper", "whispery", "creaky", "creak")),
            allow_bright_hf=(pid in ("whisper", "whispery", "pressed")),
            add_spec=(pid in ("breathy", "whisper")),
            spec_title=f"B0{idx_v} VoQS {pid}",
        )

    # B08: Continuous ASP_G sweep (0.0 -> 0.35 -> 0.65) + discrete zero-bleed check
    pose_a23 = c23.pose_bank[0][c23.sym2id["a"]].copy()
    pose_a23[IDX["PR"]] = 0.08
    pose_a23[IDX["RA"]] = 0.85
    pose_a23[IDX["ASP_G"]] = -1.0
    pose_a23[IDX["ASP_TILT"]] = 0.0
    n_sw = 150  # 3.0 s continuous sweep
    m_asp_sw = np.tile(pose_a23[None, :], (n_sw, 1)).astype(np.float32)
    asp_ramp = np.concatenate([
        np.full(30, 0.0, np.float32),
        np.linspace(0.0, 0.35, 35, dtype=np.float32),
        np.full(20, 0.35, np.float32),
        np.linspace(0.35, 0.65, 35, dtype=np.float32),
        np.full(30, 0.65, np.float32),
    ])
    m_asp_sw[:, IDX["ASP_G"]] = 2.0 * asp_ramp - 1.0
    f_sw = np.full(n_sw, 240.0, np.float32)
    v_sw = np.ones(n_sw, np.float32)
    w_asp_sw, cm_asp = c23.synthesize_24k_chunked(m_asp_sw, f_sw, v_sw, c23.spk["female"], seed=42)
    # Also Core 2.2 ref on same ASP_G sweep
    pose_a22 = c22.pose_bank[0][c22.sym2id["a"]].copy()
    pose_a22[IDX["PR"]] = 0.08; pose_a22[IDX["RA"]] = 0.85; pose_a22[IDX["ASP_TILT"]] = 0.0
    m_asp_sw22 = np.tile(pose_a22[None, :], (n_sw, 1)).astype(np.float32)
    m_asp_sw22[:, IDX["ASP_G"]] = 2.0 * asp_ramp - 1.0
    w_asp_sw22, cm_asp22 = c22.synthesize_24k_chunked(m_asp_sw22, f_sw, v_sw, c22.spk["female"], seed=42)
    # Measure 4.5-10 kHz lift along the ramp (0.0 -> 0.35 -> 0.65)
    def _band_db_seg(w_arr, a_s, b_s, f_lo, f_hi):
        seg = w_arr[int(a_s * SR_24K) : int(b_s * SR_24K)].astype(np.float64)
        sp = np.abs(np.fft.rfft(seg * np.hanning(len(seg)))) ** 2
        fr = np.fft.rfftfreq(len(seg), 1.0 / SR_24K)
        return float(10.0 * np.log10(sp[(fr >= f_lo) & (fr <= f_hi)].mean() + 1e-14))
    asp_hf0 = _band_db_seg(w_asp_sw, 0.1, 0.55, 4500, 10000)
    asp_hf35 = _band_db_seg(w_asp_sw, 1.32, 1.68, 4500, 10000)
    asp_hf65 = _band_db_seg(w_asp_sw, 2.45, 2.90, 4500, 10000)
    asp_lo0 = _band_db_seg(w_asp_sw, 0.1, 0.55, 200, 2000)
    asp_lo65 = _band_db_seg(w_asp_sw, 2.45, 2.90, 200, 2000)
    _record(
        "B09_slider_asp_g_sweep", "B_voqs_sliders", "单滑杆 ASP_G 连续扫频 0 -> 0.35 -> 0.65",
        w_asp_sw, m_asp_sw, f_sw, v_sw, cm_asp,
        extra={
            "hf_4p5_10k_lift_0_to_035_db": round(asp_hf35 - asp_hf0, 2),
            "hf_4p5_10k_lift_0_to_065_db": round(asp_hf65 - asp_hf0, 2),
            "lf_200_2k_drift_0_to_065_db": round(abs(asp_lo65 - asp_lo0), 2),
        },
        c22_wav_pair=(w_asp_sw22, m_asp_sw22, f_sw, v_sw, cm_asp22),
        target_const_f0=240.0,
        add_spec=True, spec_title="B09 ASP_G 扫频 0→0.35→0.65（零谐波串扰）",
    )

    # B09: Continuous LH sweep (-0.8 -> 0.0 -> +0.8)
    m_lh_sw = np.tile(pose_a23[None, :], (n_sw, 1)).astype(np.float32)
    lh_ramp = np.concatenate([
        np.full(30, -0.8, np.float32),
        np.linspace(-0.8, 0.0, 35, dtype=np.float32),
        np.full(20, 0.0, np.float32),
        np.linspace(0.0, 0.8, 35, dtype=np.float32),
        np.full(30, 0.8, np.float32),
    ])
    m_lh_sw[:, IDX["LH"]] = lh_ramp
    f_lh = np.full(n_sw, 165.0, np.float32)
    w_lh_sw, cm_lh = c23.synthesize_24k_chunked(m_lh_sw, f_lh, v_sw, c23.spk["male"], seed=42)
    def _lh_formant_stats(seg_w: np.ndarray) -> Dict[str, float]:
        s = np.asarray(seg_w, dtype=np.float64)
        s = s[int(len(s) * 0.15) : int(len(s) * 0.85)]
        sp = np.abs(np.fft.rfft(s * np.hanning(len(s)))) ** 2
        fr = np.fft.rfftfreq(len(s), 1.0 / float(SR_24K))
        def _pk(lo: float, hi: float) -> float:
            m = (fr >= lo) & (fr <= hi)
            return float(fr[m][np.argmax(sp[m])])
        m42 = (fr >= 400.0) & (fr <= 2200.0)
        c42 = float(np.sum(fr[m42] * sp[m42]) / (np.sum(sp[m42]) + 1e-12))
        return {"f1_pk_hz": round(_pk(400, 1050), 1), "f2_pk_hz": round(_pk(1050, 2000), 1), "c400_2200_hz": round(c42, 1)}
    lh_lo_st = _lh_formant_stats(w_lh_sw[: int(0.6 * SR_24K)])
    lh_mid_st = _lh_formant_stats(w_lh_sw[int(1.3 * SR_24K) : int(1.7 * SR_24K)])
    lh_hi_st = _lh_formant_stats(w_lh_sw[int(2.4 * SR_24K) :])
    _record(
        "B10_slider_lh_sweep", "B_voqs_sliders", "单滑杆喉高 LH 连续扫频 -0.8 -> 0 -> +0.8 (lhs=0.25)",
        w_lh_sw, m_lh_sw, f_lh, v_sw, cm_lh,
        extra={
            "lh_neg08": lh_lo_st,
            "lh_0": lh_mid_st,
            "lh_pos08": lh_hi_st,
            "f2_shift_lo_to_hi_hz": round(lh_hi_st["f2_pk_hz"] - lh_lo_st["f2_pk_hz"], 1),
            "c400_2200_shift_hz": round(lh_hi_st["c400_2200_hz"] - lh_lo_st["c400_2200_hz"], 1),
        },
        target_const_f0=165.0,
        add_spec=True, spec_title="B10 喉高 LH 扫频 -0.8→0→+0.8",
    )

    # ── Category C: Extreme Pitch & Singing (55..1568 Hz + Glide + Vibrato) ──
    print("\n--- Category C: Extreme Pitch & Singing ---", flush=True)
    pitch_specs = [
        ("C01_f0_55hz_creak_male", 55.0, "male", "55 Hz 极低嘎裂元音 [a]"),
        ("C02_f0_110hz_bass_male", 110.0, "male", "110 Hz 低音男声（核查 50 Hz 周期伪影）"),
        ("C03_f0_240hz_modal_female", 240.0, "female", "240 Hz 常规女声模态元音"),
        ("C04_f0_440hz_soprano_a4", 440.0, "female", "440 Hz (A4) 中高音歌唱"),
        ("C05_f0_550hz_soprano_cs5", 550.0, "female", "550 Hz (C#5) 高音区（防沙哑守卫）"),
        ("C07_f0_880hz_soprano_a5", 880.0, "female", "880 Hz (A5) 女高音宽域合成"),
        ("C08_f0_1568hz_whistle_g6", 1568.0, "female", "1568 Hz (G6) 哨音区宽域合成"),
    ]
    for cid, f_hz, spk_r, desc in pitch_specs:
        # Run FULL IPA2Tract v4.1 -> Tract2Vox V5.1 (not raw pose!) so IPA2Tract high-F0 guard is ALSO tested!
        segs_p = [("a", 25, f_hz, None), ("i", 20, f_hz, None), ("u", 20, f_hz, None), ("a", 25, f_hz, None)]
        w_p, m_p, f_p, v_p, cm_p = c23.synth_ipa_segments(segs_p, spk_r, seed=42)
        # Also evaluate DFT peak on steady vowel [a] portion (frames 8..28)
        w_a_only = w_p[8 * HOP_24K : 28 * HOP_24K]
        hnr_a, pk_a, _ = _measure_hnr_and_peak_f0_24k(w_a_only, f_hz)
        c22_pair = None
        if f_hz in (55.0, 880.0, 1568.0):
            c22_pair = c22.synth_ipa_segments(segs_p, spk_r, seed=42)
        _record(
            cid, "C_pitch_singing", desc, w_p, m_p, f_p, v_p, cm_p,
            extra={
                "target_hz": f_hz, "vowel_a_dft_peak_hz": round(pk_a, 1),
                "vowel_a_peak_err_pct": round(100.0 * abs(pk_a - f_hz) / f_hz, 2),
                "vowel_a_dft_hnr_db": round(hnr_a, 2),
                "i2t_median_asp_g": round(float(np.median(0.5 * (m_p[8:88, IDX["ASP_G"]] + 1.0))), 4),
                "i2t_median_ra": round(float(np.median(m_p[8:88, IDX["RA"]])), 4),
            },
            c22_wav_pair=c22_pair,
            target_const_f0=f_hz,
            add_spec=(f_hz in (55.0, 880.0, 1568.0)),
            spec_title=f"{cid[:3]} {int(f_hz)} Hz [a-i-u-a] 全链",
        )

    # C06: Continuous 580 -> 710 Hz crossover glide across 600-690 Hz wideband handoff
    n_gl = 80  # 1.6 s glide
    ph_gl = np.concatenate([[SIL_ID] * 4, np.full(n_gl, c23.sym2id["a"], np.uint8), [SIL_ID] * 4])
    u8_gl = np.concatenate([[0] * 4, np.full(n_gl, BIT_VOICED, np.uint8), [0] * 4])
    f0_gl = np.concatenate([[0.0] * 4, np.linspace(570.0, 720.0, n_gl, dtype=np.float32), [0.0] * 4]).astype(np.float32)
    vb_gl = (f0_gl > 0.0)
    m_gl23, _ = c23.predict_ipa2tract_chunked(ph_gl, u8_gl, f0_gl, vb_gl)
    w_gl23, cm_gl23 = c23.synthesize_24k_chunked(m_gl23, f0_gl, vb_gl.astype(np.float32), c23.spk["female"], seed=42)
    m_gl22, _ = c22.predict_ipa2tract_chunked(ph_gl, u8_gl, f0_gl, vb_gl)
    w_gl22, cm_gl22 = c22.synthesize_24k_chunked(m_gl22, f0_gl, vb_gl.astype(np.float32), c22.spk["female"], seed=42)
    fr_gl = np.array([20.0 * math.log10(float(np.sqrt(np.mean(w_gl23[i * HOP_24K : (i + 1) * HOP_24K] ** 2) + 1e-12))) for i in range(len(ph_gl))])
    glide_max_jump_db = float(np.max(np.abs(np.diff(fr_gl[10 : 4 + n_gl - 6]))))
    _record(
        "C06_f0_glide_600_to_690hz", "C_pitch_singing", "570->720 Hz 跨 600–690 Hz 宽域交接滑音",
        w_gl23, m_gl23, f0_gl, vb_gl.astype(np.float32), cm_gl23,
        extra={"glide_max_frame_rms_jump_db": round(glide_max_jump_db, 2)},
        c22_wav_pair=(w_gl22, m_gl22, f0_gl, vb_gl.astype(np.float32), cm_gl22),
        expect_pitch_tracking=True,
        add_spec=True, spec_title="C06 570→720 Hz 宽域滑音接缝",
    )

    # C09: Long ~12 s singing phrase with 5.5 Hz vibrato spanning 330 -> 587 -> 784 -> 523 -> 440 Hz (multi-chunk!)
    sing_notes = [
        ("l", 4, 330.0), ("a", 45, 330.0), ("m", 4, 392.0), ("e", 45, 392.0),
        ("n", 4, 494.0), ("i", 50, 494.0), ("<sil>", 8, 0.0),
        ("s", 5, 0.0), ("o", 55, 587.3), ("l", 4, 659.3), ("a", 65, 784.0), ("<sil>", 8, 0.0),
        ("v", 4, 659.3), ("e", 55, 659.3), ("m", 4, 523.3), ("o", 55, 523.3),
        ("n", 4, 440.0), ("a", 75, 440.0), ("<sil>", 6, 0.0),
        ("l", 4, 392.0), ("u", 60, 392.0), ("a", 65, 330.0),
    ]
    ph_sg, u8_sg, f0_sg_l, spans_sg = [SIL_ID] * 4, [0] * 4, [0.0] * 4, [{"ipa": "sil", "phase": "silence", "start_frame": 0, "end_frame": 4}]
    cur_sg = 4
    for sym, nf, f_base in sing_notes:
        if sym == "<sil>":
            ph_sg.extend([SIL_ID] * nf); u8_sg.extend([0] * nf); f0_sg_l.extend([0.0] * nf)
            spans_sg.append({"ipa": "sil", "phase": "silence", "start_frame": cur_sg, "end_frame": cur_sg + nf})
            cur_sg += nf
            continue
        pid = c23._resolve_pid(sym)
        is_v = (f_base > 0.0) and bool(c23.stop_meta[pid]["is_voiced"])
        ph_sg.extend([pid] * nf)
        u8_sg.extend([BIT_VOICED if is_v else 0] * nf)
        if is_v and nf >= 20:
            t_loc = np.arange(nf, dtype=np.float32) * 0.02
            vib_env = np.clip((t_loc - 0.12) / 0.15, 0.0, 1.0)
            vib_st = 0.55 * vib_env * np.sin(2.0 * math.pi * 5.5 * t_loc)
            f_arr = f_base * (2.0 ** (vib_st / 12.0))
            f0_sg_l.extend([float(x) for x in f_arr])
        else:
            f0_sg_l.extend([f_base if is_v else 0.0] * nf)
        spans_sg.append({"ipa": sym, "phase": "normal", "start_frame": cur_sg, "end_frame": cur_sg + nf})
        cur_sg += nf
    ph_sg.extend([SIL_ID] * 4); u8_sg.extend([0] * 4); f0_sg_l.extend([0.0] * 4)
    ph_sga, u8_sga, f0_sga = np.asarray(ph_sg, np.uint8), np.asarray(u8_sg, np.uint8), np.asarray(f0_sg_l, np.float32)
    vb_sga = (f0_sga > 0.0)
    m_sg23, _ = c23.predict_ipa2tract_chunked(ph_sga, u8_sga, f0_sga, vb_sga, spans_sg)
    w_sg23, cm_sg23 = c23.synthesize_24k_chunked(m_sg23, f0_sga, vb_sga.astype(np.float32), c23.spk["female"], spans_sg, seed=42, force_chunking=True)
    _record(
        "C09_singing_vibrato_long_12s", "C_pitch_singing", "12s 宽音域颤音歌唱长乐句（330–784 Hz + 分块接缝）",
        w_sg23, m_sg23, f0_sga, vb_sga.astype(np.float32), cm_sg23,
        expect_pitch_tracking=True,
        add_spec=False,
    )

    # C10: 13.2s continuous uninterrupted voiced legato stress test (>10s DEFAULT_MAX_CHUNK_FRAMES -> real active mid-vowel seam!)
    legato_notes = [
        ("a", 110, 220.0), ("e", 110, 293.7), ("i", 110, 349.2),
        ("o", 110, 392.0), ("u", 110, 330.0), ("a", 110, 261.6),
    ]
    ph_lg, u8_lg, f0_lg_l, spans_lg = [SIL_ID] * 4, [0] * 4, [0.0] * 4, [{"ipa": "sil", "phase": "silence", "start_frame": 0, "end_frame": 4}]
    cur_lg = 4
    for sym, nf, f_base in legato_notes:
        pid = c23._resolve_pid(sym)
        ph_lg.extend([pid] * nf)
        u8_lg.extend([BIT_VOICED] * nf)
        t_loc = np.arange(nf, dtype=np.float32) * 0.02
        f_arr = f_base * (2.0 ** (0.35 * np.sin(2.0 * math.pi * 5.2 * t_loc) / 12.0))
        f0_lg_l.extend([float(x) for x in f_arr])
        spans_lg.append({"ipa": sym, "phase": "normal", "start_frame": cur_lg, "end_frame": cur_lg + nf})
        cur_lg += nf
    ph_lg.extend([SIL_ID] * 4); u8_lg.extend([0] * 4); f0_lg_l.extend([0.0] * 4)
    ph_lga, u8_lga, f0_lga = np.asarray(ph_lg, np.uint8), np.asarray(u8_lg, np.uint8), np.asarray(f0_lg_l, np.float32)
    vb_lga = (f0_lga > 0.0)
    m_lg23, _ = c23.predict_ipa2tract_chunked(ph_lga, u8_lga, f0_lga, vb_lga, spans_lg)
    w_lg23, cm_lg23 = c23.synthesize_24k_chunked(
        m_lg23, f0_lga, vb_lga.astype(np.float32), c23.spk["female"], spans_lg,
        seed=42, split_on_pauses=False,
    )
    _record(
        "C10_continuous_voiced_seam_stress", "C_pitch_singing", "13.4s 无停顿连唱活跃元音接缝压测（>10s 实切活跃谐波）",
        w_lg23, m_lg23, f0_lga, vb_lga.astype(np.float32), cm_lg23,
        expect_pitch_tracking=True,
        add_spec=True, spec_title="C10 13.4s 无停顿连唱活跃元音接缝",
    )

    # ── Category D: Difficult Segments, Stops, Palatals & §6.9 Sentences ─────
    print("\n--- Category D: Stops, Affricates, Palatals & §6.9 Sentences ---", flush=True)

    # D01: Unvoiced stops + word-initial #pʰa (male 135 Hz + Core 2.2 ref)
    unv_segs_m = [
        ("pʰ", 8, 0.0, None), ("a", 10, 135.0, None), ("<sil>", 6, 0.0, None),
        ("a", 9, 135.0, None), ("pʰ", 8, 0.0, None), ("a", 9, 135.0, None), ("<sil>", 6, 0.0, None),
        ("a", 9, 135.0, None), ("p", 6, 0.0, None), ("a", 9, 135.0, None), ("<sil>", 6, 0.0, None),
        ("a", 9, 135.0, None), ("t", 6, 0.0, None), ("a", 9, 135.0, None), ("<sil>", 6, 0.0, None),
        ("a", 9, 135.0, None), ("tʰ", 8, 0.0, None), ("a", 9, 135.0, None), ("<sil>", 6, 0.0, None),
        ("a", 9, 135.0, None), ("k", 6, 0.0, None), ("a", 9, 135.0, None), ("<sil>", 6, 0.0, None),
        ("a", 9, 135.0, None), ("kʰ", 8, 0.0, None), ("a", 9, 135.0, None),
    ]
    w_d1, m_d1, f_d1, v_d1, cm_d1 = c23.synth_ipa_segments(unv_segs_m, "male")
    c22_d1 = c22.synth_ipa_segments(unv_segs_m, "male")
    _record(
        "D01_stops_unvoiced_male_135hz", "D_stops_segments", "清塞音全集（#pʰa/apʰa/apa/ata/atʰa/aka/akʰa，男声 135 Hz）",
        w_d1, m_d1, f_d1, v_d1, cm_d1,
        c22_wav_pair=c22_d1,
        add_spec=True, spec_title="D01 清塞音全集（男声 135 Hz）",
    )

    # D02: Unvoiced stops female 210 Hz (verify zero >900 Pa resonance cliff!)
    unv_segs_f = [(s, n, (210.0 if f > 0 else 0.0), q) for s, n, f, q in unv_segs_m]
    w_d2, m_d2, f_d2, v_d2, cm_d2 = c23.synth_ipa_segments(unv_segs_f, "female")
    _record("D02_stops_unvoiced_female_210hz", "D_stops_segments", "清塞音全集（女声 210 Hz，验证无高气压悬崖）", w_d2, m_d2, f_d2, v_d2, cm_d2)

    # D03 & D04: Voiced stops (aba / ada / aɡa / oɡo / uɡu) male 125 Hz & female 210 Hz
    v_segs_m = [
        ("a", 9, 125.0, None), ("b", 6, 120.0, None), ("a", 9, 125.0, None), ("<sil>", 6, 0.0, None),
        ("a", 9, 125.0, None), ("d", 6, 120.0, None), ("a", 9, 125.0, None), ("<sil>", 6, 0.0, None),
        ("a", 9, 125.0, None), ("ɡ", 6, 120.0, None), ("a", 9, 125.0, None), ("<sil>", 6, 0.0, None),
        ("o", 9, 125.0, None), ("ɡ", 6, 120.0, None), ("o", 9, 125.0, None), ("<sil>", 6, 0.0, None),
        ("u", 9, 125.0, None), ("ɡ", 6, 120.0, None), ("u", 9, 125.0, None),
    ]
    w_d3, m_d3, f_d3, v_d3, cm_d3 = c23.synth_ipa_segments(v_segs_m, "male")
    _record("D03_stops_voiced_male_125hz", "D_stops_segments", "浊塞音全集（aba/ada/aɡa/oɡo/uɡu，男声 125 Hz）", w_d3, m_d3, f_d3, v_d3, cm_d3)

    v_segs_f = [(s, n, (210.0 if f > 0 else 0.0), q) for s, n, f, q in v_segs_m]
    w_d4, m_d4, f_d4, v_d4, cm_d4 = c23.synth_ipa_segments(v_segs_f, "female")
    _record("D04_stops_voiced_female_210hz", "D_stops_segments", "浊塞音全集（aba/ada/aɡa/oɡo/uɡu，女声 210 Hz）", w_d4, m_d4, f_d4, v_d4, cm_d4)

    # D05: Affricate atɕʰi + onset /ŋa/ + aŋa
    d5_segs = [
        ("a", 9, 150.0, None), ("tɕʰ", 9, 0.0, None), ("i", 10, 155.0, None), ("<sil>", 6, 0.0, None),
        ("tɕʰ", 9, 0.0, None), ("i", 10, 155.0, None), ("<sil>", 6, 0.0, None),
        ("ŋ", 8, 145.0, None), ("a", 12, 145.0, None), ("<sil>", 6, 0.0, None),
        ("a", 9, 145.0, None), ("ŋ", 8, 145.0, None), ("a", 9, 145.0, None),
    ]
    w_d5, m_d5, f_d5, v_d5, cm_d5 = c23.synth_ipa_segments(d5_segs, "male")
    _record("D05_affricate_atshi_and_nga", "D_stops_segments", "送气龈腭塞擦音 atɕʰi 与声母 /ŋa/", w_d5, m_d5, f_d5, v_d5, cm_d5)

    # D06: Palatal consonants [c, ɟ, ɲ, ç]
    d6_segs = [
        ("a", 9, 145.0, None), ("c", 6, 0.0, None), ("a", 9, 145.0, None), ("<sil>", 5, 0.0, None),
        ("a", 9, 145.0, None), ("ɟ", 6, 140.0, None), ("a", 9, 145.0, None), ("<sil>", 5, 0.0, None),
        ("a", 9, 145.0, None), ("ɲ", 7, 142.0, None), ("a", 9, 145.0, None), ("<sil>", 5, 0.0, None),
        ("a", 9, 145.0, None), ("ç", 8, 0.0, None), ("a", 9, 145.0, None),
    ]
    w_d6, m_d6, f_d6, v_d6, cm_d6 = c23.synth_ipa_segments(d6_segs, "male")
    _record("D06_palatal_c_j_ny_ch", "D_stops_segments", "硬腭辅音组（aca/aɟa/aɲa/aça）", w_d6, m_d6, f_d6, v_d6, cm_d6)

    # D07 & D08: Mandatory AGENTS.md §6.9 Audition Sentence (Male & Female + Core 2.2 A/B)
    sent_69_base = [
        ("n", 4, 155.0, None), ("ɔ", 8, 175.0, None), ("m", 4, 160.0, None), ("ə", 5, 145.0, None), ("l", 5, 138.0, None),
        ("<sil>", 4, 0.0, None),
        ("v", 4, 150.0, None), ("ɔ", 7, 168.0, None), ("ɪ", 5, 152.0, None), ("s", 7, 0.0, None),
        ("<sil>", 10, 0.0, None),
        ("f", 6, 0.0, "falsetto"), ("ɔ", 6, 260.0, "falsetto"), ("l", 4, 270.0, "falsetto"),
        ("s", 6, 0.0, "falsetto"), ("ɛ", 7, 305.0, "falsetto"), ("t", 5, 0.0, "falsetto"), ("o", 6, 285.0, "falsetto"), ("ʊ", 6, 265.0, "falsetto"),
        ("<sil>", 10, 0.0, None),
        ("w", 4, 145.0, "whispery"), ("ɪ", 6, 155.0, "whispery"), ("s", 6, 0.0, "whispery"),
        ("p", 5, 0.0, "whispery"), ("ə", 5, 142.0, "whispery"), ("ɹ", 5, 138.0, "whispery"), ("i", 8, 132.0, "whispery"),
    ]
    w_d7, m_d7, f_d7, v_d7, cm_d7 = c23.synth_ipa_segments(sent_69_base, "male", seed=20261204, presets=presets)
    c22_d7 = c22.synth_ipa_segments(sent_69_base, "male", seed=20261204, presets=presets)
    _record(
        "D07_section_6_9_sentence_male", "D_stops_segments", "§6.9 标准必听句（男声，modal + falsetto + whispery）",
        w_d7, m_d7, f_d7, v_d7, cm_d7,
        c22_wav_pair=c22_d7,
        expect_pitch_tracking=False,  # whispery tail intentionally noisy/aperiodic
        allow_quiet_voqs=True,
        add_spec=True, spec_title="D07 §6.9 标准试听句（男声）",
    )

    sent_69_fem = [(s, n, (round(f * 1.35, 1) if f > 0 else 0.0), q) for s, n, f, q in sent_69_base]
    w_d8, m_d8, f_d8, v_d8, cm_d8 = c23.synth_ipa_segments(sent_69_fem, "female", seed=20261204, presets=presets)
    c22_d8 = c22.synth_ipa_segments(sent_69_fem, "female", seed=20261204, presets=presets)
    _record(
        "D08_section_6_9_sentence_female", "D_stops_segments", "§6.9 标准必听句（女声，modal + falsetto + whispery）",
        w_d8, m_d8, f_d8, v_d8, cm_d8,
        c22_wav_pair=c22_d8,
        expect_pitch_tracking=False,
        allow_quiet_voqs=True,
        add_spec=False,
    )

    # Verify zero mutation on protected Core 2.2 files
    sha_after = {str(p.relative_to(REPO_ROOT)): _sha256_file(p) for p in protected_paths if p.is_file()}
    zero_mutation = (sha_before == sha_after)

    n_pass = sum(1 for c in cases if c["qa"]["status"] == "PASS")
    n_warn = sum(1 for c in cases if c["qa"]["status"] == "WARN")
    n_fail = sum(1 for c in cases if c["qa"]["status"] == "FAIL")

    recommended_audition = [
        {"id": "A01_zh_long_15s_male", "why": "15秒汉语长段：核查分块滑窗接缝、韵律停顿与自然度（附 core22_ref 对比）", "path": str((WAV_DIR / "A01_zh_long_15s_male.wav").resolve())},
        {"id": "A02_en_long_15s_female", "why": "15秒英语长段：核查齿擦音/送气塞音与长句接缝（附 core22_ref 对比）", "path": str((WAV_DIR / "A02_en_long_15s_female.wav").resolve())},
        {"id": "A03_ja_koko_koukou_contrast", "why": "日语 ここ vs こうこう：核查长短元音时长拉升与音调清晰度（附 core22_ref 对比）", "path": str((WAV_DIR / "A03_ja_koko_koukou_contrast.wav").resolve())},
        {"id": "B09_slider_asp_g_sweep", "why": "ASP_G 0->0.35->0.65 连续扫频：耳测谐波零变调且气声平滑起噪（附 core22_ref 对比）", "path": str((WAV_DIR / "B09_slider_asp_g_sweep.wav").resolve())},
        {"id": "C06_f0_glide_600_to_690hz", "why": "570->720 Hz 跨宽域交接滑音：耳测 600-690 Hz 过渡是否丝滑无断层（附 core22_ref 对比）", "path": str((WAV_DIR / "C06_f0_glide_600_to_690hz.wav").resolve())},
        {"id": "C09_singing_vibrato_long_12s", "why": "12秒 330-784 Hz 颤音歌唱长乐句：核查高音清澈度、颤音自然度与多块拼接", "path": str((WAV_DIR / "C09_singing_vibrato_long_12s.wav").resolve())},
        {"id": "D01_stops_unvoiced_male_135hz", "why": "#pʰa/apʰa/ata/atʰa/aka/akʰa 全集：耳测清送气爆破与闭塞干净度（附 core22_ref 对比）", "path": str((WAV_DIR / "D01_stops_unvoiced_male_135hz.wav").resolve())},
        {"id": "D07_section_6_9_sentence_male", "why": "§6.9 标准必听句（modal+falsetto+whispery，男/女双声，附 core22_ref 对比）", "path": str((WAV_DIR / "D07_section_6_9_sentence_male.wav").resolve())},
    ]

    report = {
        "schema": "voxfigura_v120_synth_collapse_qa_v1",
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "elapsed_sec": round(time.perf_counter() - t_all, 2),
        "zero_mutation_protected_core22": zero_mutation,
        "staging_sha256": {k: _sha256_file(p) for k, p in c23.paths.items()},
        "nsf_params_core23": c23.nsf,
        "summary": {
            "total_cases": len(cases),
            "pass": n_pass,
            "warn": n_warn,
            "fail": n_fail,
            "any_non_finite": any(not c["qa"].get("all_finite", False) for c in cases),
            "any_heavy_clipping": any(c["qa"].get("clipped_pct", 0.0) > 0.50 for c in cases),
            "any_voiced_dropout": any("VOICED_DROPOUT" in " ".join(c["qa"].get("flags", [])) for c in cases),
            "any_click_or_seam_fail": any(("CLICK_POP" in " ".join(c["qa"].get("flags", []))) or ("SEAM_CLICK" in " ".join(c["qa"].get("flags", []))) for c in cases),
            "ko_u0348_count": len(ko_fortis_ipas),
            "voqs_nh_db_ordering": voqs_nh_summary,
            "ja_koko_vs_koukou_ms": {"koko": round(koko_ms_23, 1), "koukou": round(koukou_ms_23, 1)},
        },
        "recommended_audition_wavs": recommended_audition,
        "spectrogram_mosaic": str(SPEC_PNG_PATH.relative_to(REPO_ROOT)).replace("\\", "/"),
        "spec_panels_meta": spec_panels_meta,
        "cases": cases,
    }
    REPORT_PATH.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    # Render 16-panel spectrogram mosaic (in-process if matplotlib available, else delegate to VOXFIGURA_PLOT_PYTHON)
    try:
        render_spectrogram_mosaic(spec_panels_meta)
    except ImportError:
        conda_py = Path(os.environ.get("VOXFIGURA_PLOT_PYTHON", sys.executable))
        if conda_py.is_file():
            print(f"=== matplotlib absent in current venv; delegating mosaic plot -> {conda_py} ===", flush=True)
            subprocess.run([str(conda_py), "-B", str(Path(__file__).resolve()), "--plot-only"], check=True)
        else:
            raise

    print(
        f"\n=== QA COMPLETE ({report['elapsed_sec']}s) | total={len(cases)} PASS={n_pass} WARN={n_warn} FAIL={n_fail} "
        f"| zero_mutation={zero_mutation} -> {REPORT_PATH} ===",
        flush=True,
    )


def render_spectrogram_mosaic(spec_panels_meta: Sequence[Dict[str, Any]]) -> None:
    """Render 16-panel 0-12 kHz spectrogram mosaic from saved QA WAVs (uses matplotlib)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    print(f"\n=== Rendering {len(spec_panels_meta)}-Panel Spectrogram Mosaic -> {SPEC_PNG_PATH} ===", flush=True)
    plt.rcParams["font.family"] = ["Times New Roman", "SimSun", "Doulos SIL", "DejaVu Serif"]
    plt.rcParams["axes.unicode_minus"] = False

    n_panels = min(16, len(spec_panels_meta))
    ncols = 4
    nrows = max(1, math.ceil(n_panels / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(20, 3.2 * nrows), dpi=180, facecolor="#FFFFFF")
    axes_flat = np.atleast_1d(axes).ravel()
    for idx_p in range(len(axes_flat)):
        ax = axes_flat[idx_p]
        if idx_p >= n_panels:
            ax.axis("off")
            continue
        meta = spec_panels_meta[idx_p]
        title_p = str(meta["title"])
        seams_p = [float(s) for s in meta.get("seams", [])]
        w_p, sr_p = sf.read(str(REPO_ROOT / meta["wav_path"]), dtype="float32")
        if w_p.ndim > 1:
            w_p = w_p[:, 0]
        w_disp = w_p[: min(len(w_p), 14 * int(sr_p))]
        n_fft = 1024
        hop = 240
        if len(w_disp) >= n_fft:
            n_fr = (len(w_disp) - n_fft) // hop + 1
            win = np.hanning(n_fft)
            frames = np.lib.stride_tricks.sliding_window_view(w_disp, n_fft)[::hop][:n_fr]
            mag = np.abs(np.fft.rfft(frames * win, axis=-1))
            db = 20.0 * np.log10(np.maximum(mag, 1e-5)).T
            vmax = float(np.percentile(db, 99.5))
            vmin = vmax - 70.0
            t_max = len(w_disp) / float(sr_p)
            ax.imshow(
                db,
                origin="lower",
                aspect="auto",
                extent=[0.0, t_max, 0.0, float(sr_p) / 2000.0],
                cmap="magma",
                vmin=vmin,
                vmax=vmax,
            )
            for sc in seams_p:
                if 0.0 < sc < t_max:
                    ax.axvline(sc, color="#00F5D4", linestyle="--", linewidth=1.1, alpha=0.9)
        ax.set_title(title_p, fontsize=9.5, pad=4)
        ax.set_ylabel("kHz", fontsize=8)
        ax.set_xlabel("Time (s)", fontsize=8)
        ax.tick_params(labelsize=7.5)
    fig.suptitle(
        "VoxFigura v1.2.0 Pre-Release Core 2.3 Synthesis Collapse QA Spectrograms (0–12 kHz, Cyan = Chunk Seams)",
        fontsize=13, fontweight="bold", y=0.995,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.975])
    fig.savefig(str(SPEC_PNG_PATH), dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--plot-only", action="store_true")
    args = ap.parse_args()
    if args.plot_only:
        rep = json.loads(REPORT_PATH.read_text(encoding="utf-8"))
        render_spectrogram_mosaic(rep["spec_panels_meta"])
    else:
        main()
