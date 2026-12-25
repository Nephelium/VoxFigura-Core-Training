"""Stage 2B: Tract2Vox-M33-24k (Conformer-Glottis-Vocos 24 kHz) High-Throughput Lossless Trainer.

Lossless RTX 5090 optimizations:
  1. Multi-threaded (12 workers) audio decode + WideF0 cache builder (~4x faster cache prep).
  2. Single fused Generator forward over [Lane A, Lane B, Lane C] (same crop length -> 3x fewer launches).
  3. Single fused Speaker Encoder forward + single fused 24 kHz Discriminator pass.
  4. Native bfloat16 autocast for Conformer + MPD/MRD discriminators + Speaker critic (STFT/iSTFT strictly fp32).
  5. AdamW(fused=True) + background pinned-memory batch prefetcher (zero CPU-GPU idle gaps).
  6. 3 strict data lanes (100% pure pulmonic studio audio; zero clicks/ejectives/implosives/beatbox/EMVD/Khoomei):
       * Lane A (>=22.05 kHz studio): 0..12 kHz Mel + 24 kHz MPD + 24 kHz MR-STFT LSGAN (real pool!).
       * Lane B (16 kHz studio): 0..7.6 kHz masked Mel + 16 kHz MR-STFT ONLY (NEVER enters 24 kHz real pool!).
       * Lane C (Stream-5 physical M33): ZERO VTL Mel, NEVER enters real pool; 24 kHz GAN + differentiable
         24k->16k -> frozen Vox2Tract-M33 33-dim cycle consistency + frozen Vox2Spk-v3.1 speaker cosine!
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import copy
import io
import json
import math
from math import gcd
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
import zipfile

import numpy as np
from scipy.signal import resample_poly
import soundfile as sf
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent
REPO_ROOT = ROOT.parents[1]
TT3_SRC = Path(__file__).resolve().parents[1]
ENGINE_DIR = REPO_ROOT / "engine"
M42_DIR = ROOT / "__unused_m42__"
for p in (str(ROOT), str(TT3_SRC), str(ENGINE_DIR), str(M42_DIR)):
    if Path(p).is_dir() and p not in sys.path:
        sys.path.insert(0, p)

from m33_contract import M33_INDEX as IDX, M33_MAX, M33_MIN, denormalize_m33, normalize_m33  # noqa: E402
from tract2vox_conformer_24k import (  # noqa: E402
    HOP_16K,
    HOP_24K,
    SR_16K,
    SR_24K,
    BandPeriodicityLoss,
    ConformerGlottisVocos24k,
    MultiPeriodDiscriminator24k,
    MultiResLinearSTFTAndEnvLoss,
    MultiResSTFTDiscriminator,
    MultiScaleMelLossBand,
    feat_match_loss,
    highband_narrow_spike_loss,
    lowpass_16k_matched,
    lsgan_d_loss,
    lsgan_g_loss,
    resample_24k_to_16k_torch,
)
from train_m33_inverter import (  # noqa: E402
    FrozenWavLM25,
    TorchAcoustic165Frontend,
    Vox2TractM33Teacher,
    read_shard_clips as load_shard_clips,
)
from tt3.browser_m27_models import BrowserLightSpeakerEncoder  # noqa: E402
from wide_f0_frontend import WideF0Frontend, compute_pitch_cues_torch  # noqa: E402

CORPUS_ROOT = Path(os.environ.get("M33_CORPUS_ROOT", os.environ.get("VOXFIGURA_DATA_ROOT", "data")))
MANIFEST_PATH = CORPUS_ROOT / "manifest.json"
SPEAKER_INDEX_PATH = Path(os.environ.get("VOXFIGURA_DATA_ROOT", "data")) / "speaker_index_m27.json"
EXTRA_PHON_MANIFEST = Path(os.environ.get("VOXFIGURA_DATA_ROOT", "data")) / "extra_phonation_real" / "manifest.json"
MULTI_ROOT = Path(os.environ.get("VOXFIGURA_MULTILANG_CORPUS_ROOT", "data/external_corpora"))
JVS_ZIP_PATH = MULTI_ROOT / "JVS" / "jvs_ver1.zip"
ARABIC_ZIP = MULTI_ROOT / "Arabic_Speech_Corpus" / "arabic-speech-corpus.zip"
PERSIAN_ZIP = MULTI_ROOT / "Persian_Speech_Corpus" / "persian-speech-corpus.zip"
JSUT_ZIP = MULTI_ROOT / "JSUT" / "jsut_ver1.1.zip"
UCLA_ROOT = MULTI_ROOT / "UCLA_发声态"
UCLA_BENCH_JSON = ROOT / "outputs" / "benchmarks" / "ucla_egg_bench.json"

OUTPUTS_DIR = ROOT / "outputs"
AUDIO_DIR = OUTPUTS_DIR / "audio"
CKPT_DIR = OUTPUTS_DIR / "checkpoints" / "tract2vox_m33_24k"
METRICS_PATH = OUTPUTS_DIR / "metrics" / "vocoder24k.jsonl"
DEFAULT_CACHE_PATH = CORPUS_ROOT / "vocoder24k_cond_cache.pt"
DEFAULT_INV_CKPT = OUTPUTS_DIR / "checkpoints" / "vox2tract_m33_stage1" / "best.pt"
DEFAULT_SPK_CKPT_FULL = OUTPUTS_DIR / "checkpoints" / "vox2spk_v3_full" / "best.pt"
DEFAULT_SPK_CKPT_WARM = OUTPUTS_DIR / "checkpoints" / "vox2spk_v3_warmstart" / "best.pt"

CACHE_FRAMES = 110                      # 2.20 s per cached real clip (supports 64f=1.28s & 100f=2.00s crops)
CACHE_SMP_24K = CACHE_FRAMES * HOP_24K  # 52,800
CACHE_SMP_16K = CACHE_FRAMES * HOP_16K  # 35,200

_TL = threading.local()


def _extract_sd(ck: dict[str, Any]) -> dict[str, Any]:
    for k in ("model_state", "model", "state_dict"):
        if k in ck and isinstance(ck[k], dict):
            return ck[k]
    return ck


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


def _append_event(msg: str, tone: str = "info") -> None:
    append_jsonl(OUTPUTS_DIR / "events_extra.jsonl", {"time": time.time(), "tone": tone, "text": msg})


def _extract_speaker_emb_torch(model: BrowserLightSpeakerEncoder, wav_16k: torch.Tensor) -> torch.Tensor:
    """Differentiable speaker embedding extractor matching production Vox2Spk-v3.1 contract."""
    mel, fmask = model._extract_cmn_logmel(wav_16k.float(), None)
    h0 = model.in_conv(mel)
    x1 = model.layer1(h0, mask=fmask)
    x2 = model.layer2(x1, mask=fmask)
    x3 = model.layer3(x2, mask=fmask)
    h = model.mfa(torch.cat([x1, x2, x3], dim=1))
    g_mean = h.mean(dim=-1, keepdim=True)
    g_std = torch.sqrt(h.var(dim=-1, unbiased=False, keepdim=True) + 1e-5)
    t_len = h.shape[-1]
    attn_in = torch.cat([h, g_mean.expand(-1, -1, t_len), g_std.expand(-1, -1, t_len)], dim=1)
    w = torch.softmax(model.attn(attn_in), dim=-1)
    mu = (h * w).sum(dim=-1)
    sg = torch.sqrt((((h - mu.unsqueeze(-1)) ** 2) * w).sum(dim=-1).clamp(min=1e-6))
    stats = model.bn_pool(torch.cat([mu, sg], dim=1))
    emb = model.bn_out(model.fc(stats))
    return F.normalize(emb.float(), p=2, dim=-1)


def _diff_acoustic_165(fe: TorchAcoustic165Frontend, waves_16k: torch.Tensor) -> torch.Tensor:
    """Differentiable replica of TorchAcoustic165Frontend (for Lane C cycle consistency backprop)."""
    B, L = waves_16k.shape
    T = L // fe.hop
    pad = fe.win // 2
    x = F.pad(waves_16k.float().unsqueeze(1), (pad, pad + 160), mode="reflect").squeeze(1)
    x_off = x[:, 160 : 160 + (T - 1) * fe.hop + fe.win]
    frames = x_off.unfold(dimension=1, size=fe.win, step=fe.hop)[:, :T, :]
    w_frames = frames * fe.hann.view(1, 1, -1)

    spec = torch.abs(torch.fft.rfft(w_frames, n=fe.n_fft, dim=-1)) ** 2
    mel = torch.matmul(spec, fe.mel_fb_t)
    log_mel = (torch.log(mel.clamp_min(1e-10)) + 8.0) / 4.0

    delta = torch.zeros_like(log_mel)
    if T > 1:
        delta[:, 1:-1] = 0.5 * (log_mel[:, 2:] - log_mel[:, :-2])
        delta[:, 0] = log_mel[:, 1] - log_mel[:, 0]
        delta[:, -1] = log_mel[:, -1] - log_mel[:, -2]

    energy = torch.log(w_frames.pow(2).mean(dim=-1, keepdim=True) + 1e-10) / 4.0

    def _band(m: torch.Tensor) -> torch.Tensor:
        denom = m.sum().clamp_min(1.0)
        return torch.log(((spec * m.view(1, 1, -1)).sum(dim=-1, keepdim=True) / denom) + 1e-10) / 4.0

    b_low = _band(fe.m_low)
    b_mid = _band(fe.m_mid)
    b_sng = _band(fe.m_sng)
    b_hi = _band(fe.m_hi)
    # Exact channel order matching TorchAcoustic165Frontend.forward!
    spec_cues = torch.cat([b_mid - b_low, b_sng - b_low, b_hi - b_low, b_hi - b_mid], dim=-1)

    rel_mel = log_mel - log_mel.mean(dim=1, keepdim=True)
    rel_energy = energy - torch.quantile(energy.squeeze(-1), 0.95, dim=-1).view(B, 1, 1)
    return torch.cat([rel_mel, delta, rel_energy, spec_cues], dim=-1)


def _diff_wavlm25(wavlm: FrozenWavLM25, waves_16k: torch.Tensor) -> torch.Tensor:
    """Differentiable forward through frozen WavLM-Large (weights frozen, input grads preserved!)."""
    audio = waves_16k.float()
    audio = (audio - audio.mean(dim=-1, keepdim=True)) / (audio.var(dim=-1, correction=0, keepdim=True) + 1e-7).sqrt()
    audio = F.pad(audio.unsqueeze(1), (wavlm.padding, wavlm.padding), mode="reflect").squeeze(1).to(torch.bfloat16)
    out = wavlm.model(audio, output_hidden_states=True, return_dict=True)
    layers = (*out.hidden_states[:-1], out.last_hidden_state)
    stacked = torch.stack(layers, dim=1)
    T = waves_16k.shape[1] // HOP_16K
    if stacked.shape[2] != T:
        stacked = stacked[:, :, :T, :]
    return stacked


def _get_tl_tar(path: str):
    cache = getattr(_TL, "tars", None)
    if cache is None:
        cache = {}
        _TL.tars = cache
    fh = cache.get(path)
    if fh is None or fh.closed:
        fh = open(path, "rb")
        cache[path] = fh
    return fh


def _get_tl_zip(path: str) -> zipfile.ZipFile:
    cache = getattr(_TL, "zips", None)
    if cache is None:
        cache = {}
        _TL.zips = cache
    zf = cache.get(path)
    if zf is None:
        zf = zipfile.ZipFile(path, "r")
        cache[path] = zf
    return zf


def _get_tl_wf0() -> WideF0Frontend:
    wf = getattr(_TL, "wf0", None)
    if wf is None:
        wf = WideF0Frontend()
        _TL.wf0 = wf
    return wf


def _decode_raw_entry(entry: dict[str, Any], rng: np.random.Generator) -> tuple[np.ndarray | None, int]:
    try:
        src = entry["src"]
        if src == "tar":
            fh = _get_tl_tar(entry["tar"])
            fh.seek(int(entry["offset"]))
            raw = fh.read(int(entry["size"]))
            wav, sr = sf.read(io.BytesIO(raw), dtype="float32", always_2d=False)
        elif src == "zip":
            zf = _get_tl_zip(entry["zip"])
            raw = zf.read(entry["member"])
            wav, sr = sf.read(io.BytesIO(raw), dtype="float32", always_2d=False)
        else:
            wav, sr = sf.read(entry["path"], dtype="float32", always_2d=False)
    except Exception:
        return None, 0
    arr = np.asarray(wav, dtype=np.float32)
    if arr.ndim == 2:
        arr = arr[:, 0]
    if arr.size < int(1.3 * sr) or not np.all(np.isfinite(arr)):
        return None, 0
    return arr, int(sr)


def _crop_and_resample(arr: np.ndarray, orig_sr: int, target_sr: int, target_smp: int, rng: np.random.Generator) -> np.ndarray | None:
    need_orig = int(math.ceil(target_smp * orig_sr / target_sr)) + 64
    if len(arr) > need_orig:
        s0 = int(rng.integers(0, len(arr) - need_orig + 1))
        arr = arr[s0 : s0 + need_orig]
    if orig_sr != target_sr:
        g = gcd(orig_sr, target_sr)
        arr = resample_poly(arr, target_sr // g, orig_sr // g).astype(np.float32)
    if len(arr) < target_smp:
        if len(arr) < int(0.65 * target_smp):
            return None
        arr = np.pad(arr, (0, target_smp - len(arr)))
    elif len(arr) > target_smp:
        s0 = int(rng.integers(0, len(arr) - target_smp + 1))
        arr = arr[s0 : s0 + target_smp]
    rms = float(np.sqrt(np.mean(arr * arr) + 1e-12))
    if rms < 0.005 or not np.all(np.isfinite(arr)):
        return None
    pk = float(np.max(np.abs(arr))) + 1e-6
    arr = (arr / pk) * 0.89
    return np.clip(arr, -0.99, 0.99).astype(np.float32)


def collect_real_lane_catalogs(
    max_lane_a_clips: int = 4800,
    max_lane_b_clips: int = 2400,
    max_val_a_clips: int = 120,
    seed: int = 20261202,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    """Collect 100% pure pulmonic studio Lane A (>=22.05 kHz) and Lane B (16 kHz) corpora."""
    rng = np.random.default_rng(seed)
    ucla_excluded: set[tuple[str, str]] = set()
    if UCLA_BENCH_JSON.is_file():
        bdata = json.loads(UCLA_BENCH_JSON.read_text(encoding="utf-8"))
        for lang, spks in bdata.get("heldout_speakers_exclude_from_train", {}).items():
            for spk in spks:
                ucla_excluded.add((lang.lower(), spk.lower()))

    lane_a_by_spk: dict[str, list[dict[str, Any]]] = defaultdict(list)
    lane_b_by_spk: dict[str, list[dict[str, Any]]] = defaultdict(list)
    val_a_by_spk: dict[str, list[dict[str, Any]]] = defaultdict(list)

    # 1. speaker_index_m27.json (split by native sample rate)
    if SPEAKER_INDEX_PATH.is_file():
        si = json.loads(SPEAKER_INDEX_PATH.read_text(encoding="utf-8"))
        for grp, spk_map in si.get("train", {}).items():
            for spk, entries in spk_map.items():
                sl = spk.lower()
                is_hi = sl.startswith(("aishell3", "opencpop", "m4singer", "gtsinger"))
                target = lane_a_by_spk if is_hi else lane_b_by_spk
                for e in entries[:24]:
                    target[spk].append(dict(e, spk=spk, corpus=grp))

    # 2. extra_phonation_real (STRICTLY pulmonic solo speech/emotion/opera;
    #    HARD EXCLUDES beatbox, AVP, EMVD metal growl/scream, Tuvan Khoomei, EmotionTalk)
    extra_id_regex = {
        "hf_ATH-MaaS/CSEMOTIONS": r"csemo_((?:fe)?male\d+)_",
        "hf_duanyu027/emov_db": r"emov_([^_]+)_",
        "hf_xbgoose/ravdess": r"rav_sp_(a\d+)_",
    }
    allowed_extra = set(extra_id_regex.keys()) | {"zenodo_1421692_jacrc_part2"}
    if EXTRA_PHON_MANIFEST.is_file():
        em = json.loads(EXTRA_PHON_MANIFEST.read_text(encoding="utf-8"))
        eroot = EXTRA_PHON_MANIFEST.parent
        for c in em.get("clips", []):
            sname = str(c.get("source", ""))
            if sname not in allowed_extra:
                continue
            wp = str(c.get("wav_path") or "")
            if not wp and c.get("rel_path"):
                wp = str(eroot / str(c["rel_path"]))
            if not wp or not Path(wp).is_file():
                continue
            fn = Path(wp).name.lower()
            if "jingju" in fn and "__s00" in fn:
                continue
            if float(c.get("duration_sec", 2.0)) < 1.3 or float(c.get("rms", 0.02)) < 0.006 or float(c.get("peak", 0.5)) >= 0.998:
                continue
            spk = str(c.get("speaker") or "")
            if not spk or spk.lower() in ("unknown", "default", "single", "none"):
                m = re.search(extra_id_regex.get(sname, r"(?!)"), Path(wp).stem, re.IGNORECASE)
                spk = m.group(1) if m else ""
            if not spk:
                continue
            sid = f"extra:{sname.split('/')[-1]}:{spk.lower()}"
            lane_a_by_spk[sid].append({"src": "file", "path": wp, "spk": sid, "corpus": sname.split("/")[-1]})

    # 3. JVS 24 kHz native (jvs001..jvs085 train Lane A, jvs086..jvs100 unseen val Lane A)
    if JVS_ZIP_PATH.is_file():
        with zipfile.ZipFile(JVS_ZIP_PATH, "r") as zf:
            for name in zf.namelist():
                if not name.endswith(".wav"):
                    continue
                parts = name.split("/")
                if len(parts) < 4 or not parts[1].startswith("jvs"):
                    continue
                snum = int(parts[1][3:])
                sid = f"jvs:{parts[1]}"
                subset = parts[2].lower()
                style = "whisper" if "whisper" in subset else ("falsetto" if "falset" in subset else "modal")
                e = {"src": "zip", "zip": str(JVS_ZIP_PATH), "member": name, "spk": sid, "corpus": "JVS", "style": style}
                if snum <= 85:
                    lane_a_by_spk[sid].append(e)
                else:
                    val_a_by_spk[sid].append(e)

    # 4. Studio 44.1/48 kHz solo multilingual speakers (Arabic, Persian, JSUT)
    for sid, zp, cname in (("arabic:studio01", ARABIC_ZIP, "Arabic"), ("persian:studio01", PERSIAN_ZIP, "Persian"), ("jsut:studio01", JSUT_ZIP, "JSUT")):
        if zp.is_file():
            try:
                with zipfile.ZipFile(zp, "r") as zf:
                    wavs = [n for n in zf.namelist() if n.lower().endswith(".wav") and "__MACOSX" not in n]
                step = max(1, len(wavs) // 48)
                for m in wavs[::step][:48]:
                    lane_a_by_spk[sid].append({"src": "zip", "zip": str(zp), "member": m, "spk": sid, "corpus": cname})
            except Exception:
                pass

    # 5. Non-heldout UCLA_发声态 (100% pure pulmonic phonation contrasts)
    if UCLA_ROOT.is_dir():
        for zp in sorted(UCLA_ROOT.rglob("*_Audio.zip")):
            lang = zp.parent.name
            try:
                with zipfile.ZipFile(zp, "r") as zf:
                    for m in zf.namelist():
                        if not m.lower().endswith(".wav") or "__MACOSX" in m:
                            continue
                        parts = [p for p in m.split("/") if p]
                        spk = parts[-2] if len(parts) >= 2 else "unknown"
                        if (lang.lower(), spk.lower()) in ucla_excluded:
                            continue
                        sid = f"ucla:{lang}:{spk}"
                        if len(lane_a_by_spk[sid]) < 12:
                            lane_a_by_spk[sid].append({"src": "zip", "zip": str(zp), "member": m, "spk": sid, "corpus": "UCLA"})
            except Exception:
                pass

    def _sample_balanced(by_spk: dict[str, list[dict[str, Any]]], cap_total: int, max_per_spk: int) -> list[dict[str, Any]]:
        spks = [s for s, v in by_spk.items() if len(v) >= 2]
        rng.shuffle(spks)
        per_spk = max(2, min(max_per_spk, int(math.ceil(cap_total / max(1, len(spks))))))
        selected: list[dict[str, Any]] = []
        for s in spks:
            items = list(by_spk[s])
            rng.shuffle(items)
            selected.extend(items[:per_spk])
            if len(selected) >= cap_total:
                break
        return selected[:cap_total]

    return (
        _sample_balanced(lane_a_by_spk, max_lane_a_clips, max_per_spk=20),
        _sample_balanced(lane_b_by_spk, max_lane_b_clips, max_per_spk=14),
        _sample_balanced(val_a_by_spk, max_val_a_clips, max_per_spk=8),
    )


@torch.inference_mode()
def build_or_load_vocoder_cache(
    cache_path: Path,
    inv_ckpt: Path,
    spk_ckpt: Path,
    device: torch.device,
    *,
    max_lane_a: int = 4800,
    max_lane_b: int = 2400,
    rebuild: bool = False,
    raw_audio_cache: Path | None = None,
) -> dict[str, Any]:
    """Multi-threaded decode+WideF0 (or instant load from raw_audio_cache) + batched RTX 5090 condition cache."""
    if cache_path.is_file() and not rebuild:
        print(f"[Stage 2B Cache] Loading cached real conditions from {cache_path}...", flush=True)
        return torch.load(cache_path, map_location="cpu", weights_only=False)

    t0 = time.perf_counter()
    wavlm = FrozenWavLM25()
    ac_fe = TorchAcoustic165Frontend(device)
    inv_model = Vox2TractM33Teacher().to(device).eval()
    inv_model.load_state_dict(_extract_sd(torch.load(inv_ckpt, map_location=device, weights_only=False)), strict=True)
    inv_model.requires_grad_(False)

    spk_model = BrowserLightSpeakerEncoder(n_mels=80, channels=512, mfa_dim=640, emb_dim=512).to(device).eval()
    spk_model.load_state_dict(_extract_sd(torch.load(spk_ckpt, map_location=device, weights_only=False)), strict=True)
    spk_model.requires_grad_(False)

    def _infer_gpu_conditions(decoded: list[dict[str, Any]], *, is_24k: bool, label: str) -> list[dict[str, Any]]:
        out_records: list[dict[str, Any]] = []
        bs = 64
        inv_s = np.float32(1.0 / 32767.0)
        for s in range(0, len(decoded), bs):
            chunk = decoded[s : s + bs]
            if "w16" in chunk[0]:
                w16_b = torch.from_numpy(np.stack([c["w16"] for c in chunk], axis=0)).to(device, non_blocking=True)
            elif is_24k:
                w24_b = torch.from_numpy(np.stack([c["wav_i16"].astype(np.float32) * inv_s for c in chunk], axis=0)).to(device, non_blocking=True)
                w16_b = resample_24k_to_16k_torch(w24_b)
            else:
                w16_b = torch.from_numpy(np.stack([c["wav_i16"].astype(np.float32) * inv_s for c in chunk], axis=0)).to(device, non_blocking=True)
            f0_arr = np.stack([(c["f0"] if "f0" in c else c["f0_f16"].astype(np.float32)) for c in chunk], axis=0)
            f0_b = torch.from_numpy(f0_arr).to(device, non_blocking=True)
            vf0_b = torch.from_numpy(np.stack([c["vf0"] for c in chunk], axis=0)).to(device, non_blocking=True)
            wavlm25 = wavlm.extract(w16_b)
            ac165 = ac_fe(w16_b)
            pitch4 = compute_pitch_cues_torch(w16_b, f0_b, vf0_b)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                pred_m33, _ = inv_model(wavlm25, ac165, pitch4)
                spk_emb = _extract_speaker_emb_torch(spk_model, w16_b)
            pred_np = pred_m33.float().clamp(-1.05, 1.05).cpu().numpy().astype(np.float16)
            emb_np = spk_emb.float().cpu().numpy().astype(np.float16)
            for i, c in enumerate(chunk):
                out_records.append({
                    "spk": c["spk"],
                    "corpus": c.get("corpus", ""),
                    "style": c.get("style", "default"),
                    "wav_i16": c["wav_i16"],
                    "m33_f16": pred_np[i],
                    "f0_f16": c["f0_f16"] if "f0_f16" in c else c["f0"].astype(np.float16),
                    "vf0": c["vf0"],
                    "spk_emb_f16": emb_np[i],
                })
            if (s // bs + 1) % 80 == 0:
                print(f"  [{label}] GPU cond {min(s+bs, len(decoded))}/{len(decoded)} ({time.perf_counter()-t0:.1f}s)", flush=True)
        print(f"  [{label}] ready: {len(out_records)} clips across {len({r['spk'] for r in out_records})} speakers ({time.perf_counter()-t0:.1f}s)", flush=True)
        return out_records

    if raw_audio_cache is not None and raw_audio_cache.is_file():
        print(f"[Stage 2B Cache] Fast GPU conditioning from pre-decoded raw audio cache {raw_audio_cache}...", flush=True)
        raw_d = torch.load(raw_audio_cache, map_location="cpu", weights_only=False)
        lane_a = _infer_gpu_conditions(raw_d["lane_a"], is_24k=True, label="Lane A 24k")
        lane_b = _infer_gpu_conditions(raw_d["lane_b"], is_24k=False, label="Lane B 16k")
        val_a = _infer_gpu_conditions(raw_d["val_a"], is_24k=True, label="Val A 24k")
        del raw_d
    else:
        print(f"[Stage 2B Cache] Building 24k/16k condition cache ({cache_path}) with 10 threads...", flush=True)
        lane_a_cat, lane_b_cat, val_a_cat = collect_real_lane_catalogs(
            max_lane_a_clips=max_lane_a, max_lane_b_clips=max_lane_b, max_val_a_clips=120
        )
        print(f"  Catalog candidates: Lane A={len(lane_a_cat)}, Lane B={len(lane_b_cat)}, Val A(JVS unseen)={len(val_a_cat)}", flush=True)

        def _process_lane(items: list[dict[str, Any]], *, is_24k: bool, label: str) -> list[dict[str, Any]]:
            def _decode_one(pair: tuple[int, dict[str, Any]]) -> dict[str, Any] | None:
                idx, it = pair
                lrng = np.random.default_rng(20261202 + idx * 17 + (0 if is_24k else 99991))
                arr, orig_sr = _decode_raw_entry(it, lrng)
                if arr is None:
                    return None
                if is_24k and orig_sr < 22050:
                    return None
                if is_24k:
                    w24 = _crop_and_resample(arr, orig_sr, SR_24K, CACHE_SMP_24K, lrng)
                    if w24 is None:
                        return None
                    w16 = resample_poly(w24, 2, 3).astype(np.float32)[:CACHE_SMP_16K]
                    if len(w16) < CACHE_SMP_16K:
                        w16 = np.pad(w16, (0, CACHE_SMP_16K - len(w16)))
                    wav_store = np.clip(np.round(w24 * 32767.0), -32767, 32767).astype(np.int16)
                else:
                    w16 = _crop_and_resample(arr, orig_sr, SR_16K, CACHE_SMP_16K, lrng)
                    if w16 is None:
                        return None
                    wav_store = np.clip(np.round(w16 * 32767.0), -32767, 32767).astype(np.int16)
                f0_res = _get_tl_wf0().extract(w16)
                f0_hz = f0_res.f0_pulse_hz[:CACHE_FRAMES]
                v_f0 = (f0_hz > 0.0)
                f0_hz = np.where(v_f0, f0_hz, 125.0).astype(np.float32)
                return {
                    "spk": it["spk"],
                    "corpus": it.get("corpus", ""),
                    "style": it.get("style", "default"),
                    "wav_i16": wav_store,
                    "w16": w16,
                    "f0": f0_hz.astype(np.float32),
                    "vf0": v_f0.astype(np.bool_),
                }

            decoded: list[dict[str, Any]] = []
            with ThreadPoolExecutor(max_workers=10) as ex:
                for k, res in enumerate(ex.map(_decode_one, enumerate(items))):
                    if res is not None:
                        decoded.append(res)
                    if (k + 1) % 1200 == 0:
                        print(f"  [{label}] decoded+F0 {k+1}/{len(items)} (kept {len(decoded)}, {time.perf_counter()-t0:.1f}s)", flush=True)

            cnt = defaultdict(int)
            for d in decoded:
                cnt[d["spk"]] += 1
            decoded = [d for d in decoded if cnt[d["spk"]] >= 2]
            return _infer_gpu_conditions(decoded, is_24k=is_24k, label=label)

        lane_a = _process_lane(lane_a_cat, is_24k=True, label="Lane A 24k")
        lane_b = _process_lane(lane_b_cat, is_24k=False, label="Lane B 16k")
        val_a = _process_lane(val_a_cat, is_24k=True, label="Val A 24k")

    payload = {
        "created_at": time.time(),
        "inv_ckpt": str(inv_ckpt),
        "spk_ckpt": str(spk_ckpt),
        "cache_frames": CACHE_FRAMES,
        "lane_a": lane_a,
        "lane_b": lane_b,
        "val_a": val_a,
    }
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = cache_path.with_suffix(".pt.tmp")
    torch.save(payload, tmp, pickle_protocol=4)
    os.replace(tmp, cache_path)
    print(f"[Stage 2B Cache] Saved {cache_path} ({cache_path.stat().st_size / 1024**2:.1f} MB) in {time.perf_counter()-t0:.1f}s", flush=True)

    del wavlm, ac_fe, inv_model, spk_model
    torch.cuda.empty_cache()
    return payload


def load_lane_c_physical_pool(max_clips: int = 3600, seed: int = 20261203) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    train_shards = [
        s for s in manifest["shards"]
        if s["split"] == "train" and s["source_family"] in ("m33_g2019_shim_50h", "m36_g2019_primary")
    ]
    dev_pack_c = [
        s for s in manifest["shards"]
        if s["split"] == "dev" and s["source_family"] == "m33_g2019_shim_50h" and "pack_c_quad" in s["path"]
    ]
    rng = np.random.default_rng(seed)
    rng.shuffle(train_shards)

    pool: list[dict[str, Any]] = []
    # Auto-include 8h Narrow-IPA + 18..23.5 Hz Physiological Trill/Tap Pack when available (~20% of Lane C!)
    narrow_man_p = CORPUS_ROOT / "shards_m33_narrow_trill_8h" / "manifest_narrow_trill.json"
    n_narrow = 0
    if narrow_man_p.is_file():
        try:
            nman = json.loads(narrow_man_p.read_text(encoding="utf-8"))
            n_shards = [s for s in nman.get("shards", []) if s.get("split") == "train"]
            rng.shuffle(n_shards)
            narrow_cap = min(max_clips // 5, 960)
            for sh in n_shards:
                sh_e = dict(sh)
                sh_e.setdefault("format", "m33_arrays_npz_33d")
                sh_e.setdefault("supervised_mask_33", [1] * 33)
                for c in load_shard_clips(sh_e, rng, max_clips=10):
                    if len(c["lbl"]) >= 100:
                        pool.append({
                            "m33_f16": c["lbl"].astype(np.float16),
                            "f0_f16": c["f0"].astype(np.float16),
                            "vf0": c["vf0"].astype(np.bool_),
                        })
                        n_narrow += 1
                if n_narrow >= narrow_cap:
                    break
        except Exception as exc:
            print(f"[Lane C] Skipped narrow_trill pack: {exc}", flush=True)

    for sh in train_shards:
        clips = load_shard_clips(sh, rng, max_clips=12)
        for c in clips:
            if len(c["lbl"]) >= 100:
                pool.append({
                    "m33_f16": c["lbl"].astype(np.float16),
                    "f0_f16": c["f0"].astype(np.float16),
                    "vf0": c["vf0"].astype(np.bool_),
                })
        if len(pool) >= max_clips:
            break

    audition_quad: list[dict[str, Any]] = []
    best_quad_score = 1e9
    for sh in dev_pack_c[:12]:
        clips = load_shard_clips(sh, rng, max_clips=None)
        for q0 in range(0, len(clips) - 3, 4):
            cand = clips[q0 : q0 + 4]
            # Prefer a genuine modal arm-0 (low ASP_G, low REG, low CA) so audition listeners hear crisp DP/SHIM contrast!
            p0 = denormalize_m33(cand[0]["lbl"])
            asp_m = float(np.mean(p0[:, IDX["ASP_G"]]))
            reg_m = float(np.mean(np.abs(p0[:, IDX["REG"]])))
            ca_m = float(np.mean(p0[:, IDX["CA"]]))
            sc = asp_m * 3.0 + reg_m * 1.5 + ca_m * 10.0
            if sc < best_quad_score:
                best_quad_score = sc
                audition_quad = cand
        if best_quad_score < 0.45:
            break

    print(f"[Lane C Physical M33] Loaded {len(pool)} trajectories (>=2.0s, incl. {n_narrow} narrow-IPA/trill) + {len(audition_quad)} Pack C quad arms", flush=True)
    return pool, audition_quad


def _index_by_spk(records: list[dict[str, Any]]) -> dict[str, list[int]]:
    by_s: dict[str, list[int]] = defaultdict(list)
    for i, r in enumerate(records):
        by_s[r["spk"]].append(i)
    return dict(by_s)


def sample_real_batch(
    records: list[dict[str, Any]],
    by_spk: dict[str, list[int]],
    *,
    batch_size: int,
    crop_frames: int,
    hop_samples: int,
    rng: np.random.Generator,
    ctrl_noise_std: float = 0.012,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    n = len(records)
    idxs = rng.integers(0, n, size=batch_size)
    L = crop_frames * hop_samples
    wavs = np.empty((batch_size, L), dtype=np.float32)
    m33s = np.empty((batch_size, crop_frames, 33), dtype=np.float32)
    f0s = np.empty((batch_size, crop_frames), dtype=np.float32)
    vf0s = np.empty((batch_size, crop_frames), dtype=np.float32)
    spks = np.empty((batch_size, 512), dtype=np.float32)

    inv_s = np.float32(1.0 / 32767.0)
    for bi, idx in enumerate(idxs):
        i_int = int(idx)
        rec = records[i_int]
        T_tot = len(rec["f0_f16"])
        s0 = int(rng.integers(0, max(1, T_tot - crop_frames + 1)))
        s1 = s0 + crop_frames
        wavs[bi] = rec["wav_i16"][s0 * hop_samples : s1 * hop_samples].astype(np.float32) * inv_s
        m = rec["m33_f16"][s0:s1].astype(np.float32)
        if ctrl_noise_std > 0.0:
            m = np.clip(m + rng.normal(0.0, ctrl_noise_std, m.shape).astype(np.float32), -1.05, 1.05)
        m33s[bi] = m
        f0s[bi] = rec["f0_f16"][s0:s1].astype(np.float32)
        vf0s[bi] = rec["vf0"][s0:s1].astype(np.float32)

        peers = by_spk[rec["spk"]]
        if len(peers) >= 2:
            pick = int(rng.integers(len(peers)))
            other = peers[pick]
            if other == i_int:
                other = peers[(pick + 1) % len(peers)]
            spks[bi] = records[other]["spk_emb_f16"].astype(np.float32)
        else:
            spks[bi] = rec["spk_emb_f16"].astype(np.float32)

    return (
        torch.from_numpy(wavs),
        torch.from_numpy(m33s),
        torch.from_numpy(f0s),
        torch.from_numpy(vf0s),
        torch.from_numpy(spks),
    )


def sample_lane_c_batch(
    phys_pool: list[dict[str, Any]],
    lane_a_records: list[dict[str, Any]],
    *,
    batch_size: int,
    crop_frames: int,
    rng: np.random.Generator,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    m33s = np.empty((batch_size, crop_frames, 33), dtype=np.float32)
    f0s = np.empty((batch_size, crop_frames), dtype=np.float32)
    vf0s = np.empty((batch_size, crop_frames), dtype=np.float32)
    spks = np.empty((batch_size, 512), dtype=np.float32)

    for bi in range(batch_size):
        rec = phys_pool[int(rng.integers(len(phys_pool)))]
        T_tot = len(rec["f0_f16"])
        s0 = int(rng.integers(0, max(1, T_tot - crop_frames + 1)))
        s1 = s0 + crop_frames
        m33s[bi] = rec["m33_f16"][s0:s1].astype(np.float32)
        f0s[bi] = rec["f0_f16"][s0:s1].astype(np.float32)
        vf0s[bi] = rec["vf0"][s0:s1].astype(np.float32)
        spks[bi] = lane_a_records[int(rng.integers(len(lane_a_records)))]["spk_emb_f16"].astype(np.float32)

    return (
        torch.from_numpy(m33s),
        torch.from_numpy(f0s),
        torch.from_numpy(vf0s),
        torch.from_numpy(spks),
    )


class VocoderBatchPrefetcher:
    """Zero-idle background pinned-memory batch generator for Stage 2B."""

    def __init__(
        self,
        lane_a: list[dict[str, Any]],
        lane_a_by_spk: dict[str, list[int]],
        lane_b: list[dict[str, Any]],
        lane_b_by_spk: dict[str, list[int]],
        phys_pool: list[dict[str, Any]],
        *,
        start_step: int,
        total_steps: int,
        crop_switch_step: int,
        gan_start: int,
        lane_c_every: int,
        bs_a: int,
        bs_b: int,
        bs_c: int,
        pin_memory: bool = True,
    ) -> None:
        self.lane_a = lane_a
        self.lane_a_by_spk = lane_a_by_spk
        self.lane_b = lane_b
        self.lane_b_by_spk = lane_b_by_spk
        self.phys_pool = phys_pool
        self.start_step = start_step
        self.total_steps = total_steps
        self.crop_switch_step = crop_switch_step
        self.gan_start = gan_start
        self.lane_c_every = max(1, lane_c_every)
        self.bs_a = bs_a
        self.bs_b = bs_b
        self.bs_c = bs_c
        self.pin_memory = pin_memory
        self.q: queue.Queue[tuple[int, dict[str, Any]]] = queue.Queue(maxsize=10)
        self.stop_ev = threading.Event()
        self.t = threading.Thread(target=self._run, daemon=True)
        self.t.start()

    def _pin(self, t: torch.Tensor) -> torch.Tensor:
        return t.pin_memory() if self.pin_memory else t

    def _run(self) -> None:
        rng = np.random.default_rng(20261204 + self.start_step)
        for step in range(self.start_step + 1, self.total_steps + 1):
            if self.stop_ev.is_set():
                return
            crop_f = 100 if step >= self.crop_switch_step else 64
            use_c = (step >= self.gan_start) and (step % self.lane_c_every == 0)
            ya, ma, f0a, va, spka = sample_real_batch(
                self.lane_a, self.lane_a_by_spk, batch_size=self.bs_a, crop_frames=crop_f, hop_samples=HOP_24K, rng=rng
            )
            yb, mb, f0b, vb, spkb = sample_real_batch(
                self.lane_b, self.lane_b_by_spk, batch_size=self.bs_b, crop_frames=crop_f, hop_samples=HOP_16K, rng=rng
            )
            if use_c:
                mc, f0c, vc, spkc = sample_lane_c_batch(self.phys_pool, self.lane_a, batch_size=self.bs_c, crop_frames=crop_f, rng=rng)
                m_all = torch.cat([ma, mb, mc], dim=0)
                f0_all = torch.cat([f0a, f0b, f0c], dim=0)
                v_all = torch.cat([va, vb, vc], dim=0)
                spk_all = torch.cat([spka, spkb, spkc], dim=0)
            else:
                mc = f0c = vc = spkc = None
                m_all = torch.cat([ma, mb], dim=0)
                f0_all = torch.cat([f0a, f0b], dim=0)
                v_all = torch.cat([va, vb], dim=0)
                spk_all = torch.cat([spka, spkb], dim=0)

            pack = {
                "crop_f": crop_f,
                "use_c": use_c,
                "ya": self._pin(ya),
                "yb": self._pin(yb),
                "m_all": self._pin(m_all),
                "f0_all": self._pin(f0_all),
                "v_all": self._pin(v_all),
                "spk_all": self._pin(spk_all),
            }
            while not self.stop_ev.is_set():
                try:
                    self.q.put((step, pack), timeout=0.5)
                    break
                except queue.Full:
                    continue

    def next_batch(self) -> tuple[int, dict[str, Any]]:
        return self.q.get()

    def close(self) -> None:
        self.stop_ev.set()


def _save_wav_norm(path: Path, wav: np.ndarray, sr: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    x = np.asarray(wav, dtype=np.float32).reshape(-1)
    pk = float(np.max(np.abs(x))) + 1e-6
    x = np.clip((x / pk) * 0.89, -0.99, 0.99)
    for attempt in range(12):
        try:
            sf.write(str(path), x, int(sr), subtype="PCM_16")
            return
        except (PermissionError, OSError):
            time.sleep(0.05 * (attempt + 1))


def _curves_from_m33(m33_norm: np.ndarray, f0_hz: np.ndarray, vf0: np.ndarray) -> dict[str, Any]:
    phys = denormalize_m33(m33_norm)
    f0_list = [round(float(f0_hz[i]), 2) if vf0[i] > 0.5 else None for i in range(len(f0_hz))]
    return {
        "frames": int(len(f0_hz)),
        "f0_hz": f0_list,
        "pr_pa": [round(float(v), 1) for v in phys[:, IDX["PR"]]],
        "ja_deg": [round(float(v), 3) for v in phys[:, IDX["JA"]]],
        "lh_cm": [round(float(v), 3) for v in phys[:, IDX["LH"]]],
        "dp": [round(float(v), 3) for v in phys[:, IDX["DP"]]],
        "shim_ratio": [round(float(v), 3) for v in phys[:, IDX["SHIM"]]],
        "reg": [round(float(v), 3) for v in phys[:, IDX["REG"]]],
        "asp_g": [round(float(v), 3) for v in phys[:, IDX["ASP_G"]]],
    }


@torch.inference_mode()
def evaluate_and_render_auditions(
    gen_ema: ConformerGlottisVocos24k,
    val_a: list[dict[str, Any]],
    val_a_by_spk: dict[str, list[int]],
    audition_quad: list[dict[str, Any]],
    mel24_fn: MultiScaleMelLossBand,
    spk_model: BrowserLightSpeakerEncoder,
    wavlm: FrozenWavLM25,
    ac_fe: TorchAcoustic165Frontend,
    inv_model: Vox2TractM33Teacher,
    device: torch.device,
    step: int,
) -> dict[str, float]:
    gen_ema.eval()
    inv_s = np.float32(1.0 / 32767.0)

    def _fit_1d(arr: np.ndarray, tgt: int) -> np.ndarray:
        a = arr[:tgt]
        if len(a) < tgt:
            a = np.pad(a, (0, tgt - len(a)))
        return a

    def _fit_2d(arr: np.ndarray, tgt: int) -> np.ndarray:
        a = arr[:tgt]
        if len(a) < tgt:
            a = np.pad(a, ((0, tgt - len(a)), (0, 0)))
        return a

    T_eval = 100
    eval_idxs = list(range(min(32, len(val_a))))
    mel_vals, spk_vals, cyc_vals = [], [], []
    for s in range(0, len(eval_idxs), 16):
        sub = eval_idxs[s : s + 16]
        y_real = torch.from_numpy(np.stack([_fit_1d(val_a[i]["wav_i16"], T_eval * HOP_24K).astype(np.float32) * inv_s for i in sub])).to(device)
        m33 = torch.from_numpy(np.stack([_fit_2d(val_a[i]["m33_f16"], T_eval).astype(np.float32) for i in sub])).to(device)
        f0 = torch.from_numpy(np.stack([_fit_1d(val_a[i]["f0_f16"], T_eval).astype(np.float32) for i in sub])).to(device)
        vf0 = torch.from_numpy(np.stack([_fit_1d(val_a[i]["vf0"], T_eval).astype(np.float32) for i in sub])).to(device)
        spk_arr = []
        for i in sub:
            peers = val_a_by_spk[val_a[i]["spk"]]
            other = peers[(peers.index(i) + 1) % len(peers)] if len(peers) >= 2 else i
            spk_arr.append(val_a[other]["spk_emb_f16"].astype(np.float32))
        spk = torch.from_numpy(np.stack(spk_arr)).to(device)

        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            y_fake = gen_ema(m33, f0, vf0, spk).float()
        mel_vals.append(float(mel24_fn(y_fake, y_real)))
        y16_fake = resample_24k_to_16k_torch(y_fake)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            e_fake = _extract_speaker_emb_torch(spk_model, y16_fake)
        spk_vals.append(float((e_fake * F.normalize(spk, p=2, dim=-1)).sum(-1).mean()))
        w25 = wavlm.extract(y16_fake)
        a165 = ac_fe(y16_fake)
        p4 = compute_pitch_cues_torch(y16_fake, f0, vf0 > 0.5)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            m33_rec, _ = inv_model(w25, a165, p4)
        cyc_vals.append(float(F.smooth_l1_loss(m33_rec.float(), m33, beta=0.1)))

    items: list[dict[str, Any]] = []
    if len(val_a) >= 4:
        modal_idx = next((i for i, r in enumerate(val_a) if r.get("style") == "modal"), 0)
        alt_idx = next((i for i, r in enumerate(val_a) if r.get("style") in ("whisper", "falsetto")), min(1, len(val_a) - 1))
        diff_spk_idx = next((i for i, r in enumerate(val_a) if r["spk"] != val_a[modal_idx]["spk"]), min(2, len(val_a) - 1))

        for card_id, title, group, src_i, spk_src_i in (
            ("voc24k_jvs_modal", f"24 kHz 未见说话人重合成（普通话态 · {val_a[modal_idx]['spk']}）", f"Step {step} · Lane A", modal_idx, modal_idx),
            ("voc24k_jvs_alt", f"24 kHz 跨发声态重合成（{val_a[alt_idx].get('style', 'alt')} · {val_a[alt_idx]['spk']}）", f"Step {step} · Lane A", alt_idx, alt_idx),
            ("voc24k_vc", f"24 kHz 跨人音色转换（{val_a[modal_idx]['spk']} → {val_a[diff_spk_idx]['spk']}）", f"Step {step} · 解耦音色", modal_idx, diff_spk_idx),
        ):
            rec = val_a[src_i]
            if spk_src_i == src_i:
                peers = val_a_by_spk[rec["spk"]]
                other = peers[(peers.index(src_i) + 1) % len(peers)] if len(peers) >= 2 else src_i
                spk_vec = val_a[other]["spk_emb_f16"].astype(np.float32)
            else:
                spk_vec = val_a[spk_src_i]["spk_emb_f16"].astype(np.float32)

            m33_np = rec["m33_f16"][:T_eval].astype(np.float32)
            f0_np = rec["f0_f16"][:T_eval].astype(np.float32)
            vf0_np = rec["vf0"][:T_eval].astype(np.float32)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                y_gen = gen_ema(
                    torch.from_numpy(m33_np[None]).to(device),
                    torch.from_numpy(f0_np[None]).to(device),
                    torch.from_numpy(vf0_np[None]).to(device),
                    torch.from_numpy(spk_vec[None]).to(device),
                )[0].float().cpu().numpy()

            f_real = f"{card_id}_real.wav"
            f_gen = f"{card_id}_gen.wav"
            _save_wav_norm(AUDIO_DIR / f_real, rec["wav_i16"][: T_eval * HOP_24K].astype(np.float32) * inv_s, SR_24K)
            _save_wav_norm(AUDIO_DIR / f_gen, y_gen, SR_24K)
            tracks = [
                {"label": "原音 (24 kHz)", "url": f"/audio/{f_real}?s={step}"},
                {"label": "Conformer 24k 重合成", "url": f"/audio/{f_gen}?s={step}"},
            ]
            if spk_src_i != src_i:
                f_ref = f"{card_id}_refspk.wav"
                _save_wav_norm(AUDIO_DIR / f_ref, val_a[spk_src_i]["wav_i16"][: T_eval * HOP_24K].astype(np.float32) * inv_s, SR_24K)
                tracks.insert(1, {"label": "目标音色参考 (24 kHz)", "url": f"/audio/{f_ref}?s={step}"})
            items.append({
                "id": card_id,
                "title": title,
                "group": group,
                "seconds": round(T_eval / 50.0, 2),
                "sr_label": "24 kHz",
                "tracks": tracks,
                "curves": _curves_from_m33(m33_np, f0_np, vf0_np),
            })

    if len(audition_quad) == 4 and len(val_a) >= 1:
        spk_ref = val_a[0]["spk_emb_f16"].astype(np.float32)
        arm_names = ("象限0: 普通 (DP=0, SHIM=0)", "象限1: 纯微扰 (SHIM>0, DP=0)", "象限2: 纯双脉冲 (DP>0, SHIM=0)", "象限3: 混合 (DP+SHIM)")
        tracks_q = []
        T_q = min(100, min(len(a["lbl"]) for a in audition_quad))
        for ai, (arm, aname) in enumerate(zip(audition_quad, arm_names)):
            m33_np = arm["lbl"][:T_q].astype(np.float32)
            f0_np = arm["f0"][:T_q].astype(np.float32)
            vf0_np = arm["vf0"][:T_q].astype(np.float32)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                y_gen = gen_ema(
                    torch.from_numpy(m33_np[None]).to(device),
                    torch.from_numpy(f0_np[None]).to(device),
                    torch.from_numpy(vf0_np[None]).to(device),
                    torch.from_numpy(spk_ref[None]).to(device),
                )[0].float().cpu().numpy()
            fg = f"voc24k_packc_arm{ai}_gen.wav"
            _save_wav_norm(AUDIO_DIR / fg, y_gen, SR_24K)
            tracks_q.append({"label": f"{aname} · 24k 神经", "url": f"/audio/{fg}?s={step}"})
        fv0 = "voc24k_packc_arm0_vtl.wav"
        _save_wav_norm(AUDIO_DIR / fv0, audition_quad[0]["wav"][: T_q * HOP_16K], SR_16K)
        tracks_q.insert(0, {"label": "物理 VTL 原音 (象限0)", "url": f"/audio/{fv0}?s={step}"})
        items.append({
            "id": "voc24k_packc_quad",
            "title": "Pack C 四象限物理 M33 → 24 kHz 真人去机械化重合成",
            "group": f"Step {step} · Stream-5",
            "seconds": round(T_q / 50.0, 2),
            "sr_label": "24 kHz",
            "tracks": tracks_q,
            "curves": _curves_from_m33(audition_quad[3]["lbl"][:T_q], audition_quad[3]["f0"][:T_q], audition_quad[3]["vf0"][:T_q]),
        })

    if items:
        aud_p = OUTPUTS_DIR / "auditions.json"
        pinned: list[dict[str, Any]] = []
        if aud_p.is_file():
            try:
                prev_doc = json.loads(aud_p.read_text(encoding="utf-8"))
                pinned = [it for it in prev_doc.get("items", []) if str(it.get("id", "")).startswith("trill_calib_")]
            except Exception:
                pinned = []
        atomic_write_json(aud_p, {"updated_at": time.time(), "step": step, "items": pinned + items})

    return {
        "val_mel_24k": round(float(np.mean(mel_vals)) if mel_vals else 0.0, 4),
        "val_spk_cos": round(float(np.mean(spk_vals)) if spk_vals else 0.0, 4),
        "val_cycle_m33": round(float(np.mean(cyc_vals)) if cyc_vals else 0.0, 4),
    }


def _build_voqs_morph_batch(
    ma: torch.Tensor,
    f0a: torch.Tensor,
    va: torch.Tensor,
    spka: torch.Tensor,
    n_morph: int,
    rng: np.random.Generator,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Synthesize real-tract + 11-regime VoQS parametric-morph targets for Lane C cycle consistency.

    Covers ALL Voice Morph Studio regimes (including `modal` & `pressed` anchors, with strictly
    monotonic noise progression `modal/pressed < breathy < whispery < whisper` and soft `falsetto`).
    Also returns `(clean_mask, airy_mask)` boolean `(n,)` tensors so V3.2 noise-ceiling and
    high-band tilt regularization prevent 6-12 kHz white-noise explosion on counterfactual morphs!
    """
    dev = ma.device
    bs_a, T, _ = ma.shape
    n = min(n_morph, bs_a)
    m_np = ma[:n].detach().cpu().numpy().copy()
    f0_np = f0a[:n].detach().cpu().numpy().copy()
    v_np = va[:n].detach().cpu().numpy().copy()
    spk_out = spka[:n].detach().clone()

    phys = denormalize_m33(m_np)  # (n, T, 33)
    regimes = (
        "modal", "pressed", "breathy", "whispery", "whisper", "voiceless", "creak", "creaky",
        "falsetto", "whispery_creaky", "creaky_falsetto", "whispery_creaky_falsetto",
    )
    clean_mask = np.zeros(n, dtype=np.float32)
    airy_mask = np.zeros(n, dtype=np.float32)

    for bi in range(n):
        reg = regimes[int(rng.integers(len(regimes)))]
        alpha = float(rng.uniform(0.68, 1.0))
        pr = phys[bi, :, IDX["PR"]]
        speech = np.clip((pr - 100.0) / 220.0, 0.0, 1.0).astype(np.float32)
        v_mask = (v_np[bi] > 0.5).astype(np.float32)
        w = (alpha * speech) if reg in ("whisper", "voiceless") else (alpha * speech * np.maximum(v_mask, 0.25 * speech))

        tgt = phys[bi, :, 20:33].copy()
        if reg == "modal":
            clean_mask[bi] = 1.0
            tgt[:, 0] = np.clip(pr * float(rng.uniform(0.92, 1.08)), 0.0, 1400.0)
            tgt[:, 1] = float(rng.uniform(0.032, 0.052))  # XB
            tgt[:, 2] = float(rng.uniform(0.024, 0.042))  # XT
            tgt[:, 3] = float(rng.uniform(0.005, 0.022))  # CA
            tgt[:, 4] = float(rng.uniform(1.15, 1.45))    # LAG
            tgt[:, 5] = float(rng.uniform(0.55, 0.82))    # RA
            tgt[:, 7] = 0.0                               # DP
            tgt[:, 8] = float(rng.uniform(0.08, 0.28))    # SKEW
            tgt[:, 9] = float(rng.uniform(0.0, 0.06))     # REG
            tgt[:, 10] = float(rng.uniform(0.0, 0.025))   # ASP_G
            tgt[:, 11] = float(rng.uniform(-0.35, 0.05))  # ASP_TILT
            tgt[:, 12] = float(rng.uniform(0.0, 4.0))     # SHIM
        elif reg == "pressed":
            clean_mask[bi] = 1.0
            tgt[:, 0] = np.clip(pr * float(rng.uniform(1.12, 1.42)), 0.0, 1580.0)
            tgt[:, 1] = float(rng.uniform(0.006, 0.022))  # tight glottal adduction
            tgt[:, 2] = float(rng.uniform(0.005, 0.020))
            tgt[:, 3] = float(rng.uniform(-0.040, 0.002))
            tgt[:, 4] = float(rng.uniform(1.00, 1.35))
            tgt[:, 5] = float(rng.uniform(0.72, 0.96))
            tgt[:, 7] = 0.0
            tgt[:, 8] = float(rng.uniform(0.28, 0.48))    # bright pressed spectral tilt (within [-0.5, 0.5])!
            tgt[:, 9] = float(rng.uniform(0.0, 0.05))
            tgt[:, 10] = float(rng.uniform(0.0, 0.015))
            tgt[:, 11] = float(rng.uniform(-0.20, 0.15))
            tgt[:, 12] = float(rng.uniform(0.0, 3.0))
        elif reg == "breathy":
            airy_mask[bi] = 1.0
            tgt[:, 0] = np.clip(pr * float(rng.uniform(0.95, 1.18)), 0.0, 1450.0)
            tgt[:, 1] = float(rng.uniform(0.055, 0.088))
            tgt[:, 2] = float(rng.uniform(0.030, 0.058))
            tgt[:, 3] = float(rng.uniform(0.038, 0.085))
            tgt[:, 5] = float(rng.uniform(0.25, 0.52))    # keeps warm voicing!
            tgt[:, 7] = 0.0
            tgt[:, 8] = float(rng.uniform(-0.38, -0.10))  # warm low-tilt breathiness
            tgt[:, 9] = float(rng.uniform(0.0, 0.12))
            tgt[:, 10] = float(rng.uniform(0.16, 0.38))   # strictly softer than whispery/whisper!
            tgt[:, 11] = float(rng.uniform(-0.60, -0.10)) # warm dark breath air (no shrill hiss!)
        elif reg == "whispery":
            airy_mask[bi] = 1.0
            tgt[:, 0] = np.clip(pr * float(rng.uniform(0.98, 1.20)), 0.0, 1480.0)
            tgt[:, 1] = float(rng.uniform(0.065, 0.105))
            tgt[:, 2] = float(rng.uniform(0.035, 0.068))
            tgt[:, 3] = float(rng.uniform(0.055, 0.12))
            tgt[:, 5] = float(rng.uniform(0.10, 0.28))
            tgt[:, 7] = 0.0
            tgt[:, 8] = float(rng.uniform(-0.35, -0.10))
            tgt[:, 9] = float(rng.uniform(0.0, 0.10))
            tgt[:, 10] = float(rng.uniform(0.28, 0.52))
            tgt[:, 11] = float(rng.uniform(-0.30, 0.08))
        elif reg == "whisper":
            # V3.3: do NOT set airy_mask on unvoiced whisper (direct 24k cepstral supervision handles whisper loudness/spectrum!)
            tgt[:, 0] = np.clip(pr * float(rng.uniform(0.95, 1.22)), 0.0, 1450.0)
            tgt[:, 1] = float(rng.uniform(0.068, 0.125))
            tgt[:, 2] = float(rng.uniform(0.042, 0.085))
            tgt[:, 3] = float(rng.uniform(0.058, 0.130))
            tgt[:, 4] = float(rng.uniform(1.45, 2.00))
            tgt[:, 5] = float(rng.uniform(-0.18, 0.02))
            tgt[:, 7] = 0.0
            tgt[:, 9] = 0.0
            tgt[:, 10] = float(rng.uniform(0.24, 0.62))
            tgt[:, 11] = float(rng.uniform(-0.25, 0.25))
            v_np[bi] = (v_np[bi] * (1.0 - w)).astype(np.float32)
        elif reg == "voiceless":
            tgt[:, 0] = np.clip(pr * float(rng.uniform(0.45, 0.72)), 0.0, 760.0)
            tgt[:, 1] = float(rng.uniform(0.11, 0.24))
            tgt[:, 2] = float(rng.uniform(0.11, 0.24))
            tgt[:, 3] = float(rng.uniform(0.08, 0.17))
            tgt[:, 4] = float(rng.uniform(1.00, 1.48))
            tgt[:, 5] = float(rng.uniform(-0.15, 0.02))
            tgt[:, 7] = 0.0
            tgt[:, 9] = 0.0
            tgt[:, 10] = float(rng.uniform(0.04, 0.24))
            tgt[:, 11] = float(rng.uniform(-0.30, 0.20))
            v_np[bi] = (v_np[bi] * (1.0 - w)).astype(np.float32)
        elif reg == "creak":
            clean_mask[bi] = 1.0
            tgt[:, 0] = np.clip(pr * float(rng.uniform(0.55, 0.80)), 0.0, 1100.0)
            tgt[:, 1] = float(rng.uniform(0.015, 0.042))
            tgt[:, 2] = float(rng.uniform(0.015, 0.042))
            tgt[:, 3] = float(rng.uniform(-0.02, 0.010))
            tgt[:, 4] = float(rng.uniform(1.55, 2.25))
            tgt[:, 5] = float(rng.uniform(0.45, 0.80))
            tgt[:, 6] = float(rng.uniform(12.0, 38.0))
            tgt[:, 7] = float(rng.uniform(0.32, 0.78))
            tgt[:, 8] = float(rng.uniform(0.15, 0.38))
            tgt[:, 9] = float(rng.uniform(0.0, 0.06))
            tgt[:, 10] = float(rng.uniform(0.0, 0.025))
            tgt[:, 11] = float(rng.uniform(-0.45, -0.05))
            tgt[:, 12] = float(rng.uniform(4.0, 18.0))
            tgt_f0 = float(rng.uniform(28.0, 48.0))
            f0_np[bi] = np.where(v_np[bi] > 0.5, (1.0 - w) * f0_np[bi] + w * tgt_f0, f0_np[bi])
        elif reg == "creaky":
            clean_mask[bi] = 1.0
            tgt[:, 0] = np.clip(pr * float(rng.uniform(0.55, 0.82)), 0.0, 1100.0)
            tgt[:, 1] = float(rng.uniform(0.015, 0.038))
            tgt[:, 2] = float(rng.uniform(0.015, 0.038))
            tgt[:, 3] = float(rng.uniform(-0.02, 0.008))
            tgt[:, 4] = float(rng.uniform(1.50, 2.20))
            tgt[:, 5] = float(rng.uniform(0.58, 0.88))
            tgt[:, 6] = float(rng.uniform(10.0, 32.0))
            tgt[:, 7] = float(rng.uniform(0.42, 0.82))
            tgt[:, 8] = float(rng.uniform(0.15, 0.38))
            tgt[:, 9] = float(rng.uniform(0.0, 0.06))
            tgt[:, 10] = float(rng.uniform(0.0, 0.020))
            tgt[:, 11] = float(rng.uniform(-0.45, -0.05))
            tgt[:, 12] = float(rng.uniform(3.0, 16.0))
            tgt_f0 = float(rng.uniform(52.0, 74.0))
            f0_np[bi] = np.where(v_np[bi] > 0.5, (1.0 - w) * f0_np[bi] + w * tgt_f0, f0_np[bi])
        elif reg == "falsetto":
            clean_mask[bi] = 1.0
            tgt[:, 0] = np.clip(pr * float(rng.uniform(0.68, 0.95)), 0.0, 1200.0)
            tgt[:, 4] = float(rng.uniform(0.45, 0.90))
            tgt[:, 5] = float(rng.uniform(0.45, 0.75))
            tgt[:, 7] = 0.0
            tgt[:, 8] = float(rng.uniform(-0.35, -0.05))  # soft flute-like harmonic tilt!
            tgt[:, 9] = float(rng.uniform(0.60, 0.95))
            tgt[:, 10] = float(rng.uniform(0.02, 0.10))
            tgt[:, 11] = float(rng.uniform(-0.45, -0.08))
            tgt_f0 = float(rng.uniform(280.0, 480.0))
            f0_np[bi] = np.where(v_np[bi] > 0.5, (1.0 - w) * f0_np[bi] + w * tgt_f0, f0_np[bi])
        elif reg == "whispery_creaky":
            airy_mask[bi] = 1.0
            tgt[:, 0] = np.clip(pr * float(rng.uniform(0.60, 0.88)), 0.0, 1200.0)
            tgt[:, 1] = float(rng.uniform(0.050, 0.085))
            tgt[:, 2] = float(rng.uniform(0.035, 0.065))
            tgt[:, 3] = float(rng.uniform(0.040, 0.095))
            tgt[:, 4] = float(rng.uniform(1.50, 2.05))
            tgt[:, 5] = float(rng.uniform(0.15, 0.40))
            tgt[:, 7] = float(rng.uniform(0.40, 0.78))
            tgt[:, 10] = float(rng.uniform(0.18, 0.42))
            tgt[:, 11] = float(rng.uniform(-0.40, 0.05))
            tgt_f0 = float(rng.uniform(46.0, 72.0))
            f0_np[bi] = np.where(v_np[bi] > 0.5, (1.0 - w) * f0_np[bi] + w * tgt_f0, f0_np[bi])
        elif reg == "creaky_falsetto":
            clean_mask[bi] = 1.0
            tgt[:, 0] = np.clip(pr * float(rng.uniform(0.68, 0.95)), 0.0, 1250.0)
            tgt[:, 1] = float(rng.uniform(0.015, 0.045))
            tgt[:, 2] = float(rng.uniform(0.015, 0.045))
            tgt[:, 5] = float(rng.uniform(0.50, 0.82))
            tgt[:, 6] = float(rng.uniform(10.0, 30.0))
            tgt[:, 7] = float(rng.uniform(0.35, 0.72))
            tgt[:, 8] = float(rng.uniform(-0.20, 0.15))
            tgt[:, 9] = float(rng.uniform(0.50, 0.85))
            tgt[:, 10] = float(rng.uniform(0.02, 0.08))
            tgt[:, 11] = float(rng.uniform(-0.40, -0.05))
            tgt[:, 12] = float(rng.uniform(15.0, 45.0))
            tgt_f0 = float(rng.uniform(240.0, 380.0))
            f0_np[bi] = np.where(v_np[bi] > 0.5, (1.0 - w) * f0_np[bi] + w * tgt_f0, f0_np[bi])
        elif reg == "whispery_creaky_falsetto":
            airy_mask[bi] = 1.0
            tgt[:, 1] = float(rng.uniform(0.048, 0.082))
            tgt[:, 2] = float(rng.uniform(0.035, 0.065))
            tgt[:, 3] = float(rng.uniform(0.040, 0.090))
            tgt[:, 5] = float(rng.uniform(0.20, 0.48))
            tgt[:, 7] = float(rng.uniform(0.30, 0.68))
            tgt[:, 9] = float(rng.uniform(0.45, 0.80))
            tgt[:, 10] = float(rng.uniform(0.18, 0.42))
            tgt[:, 11] = float(rng.uniform(-0.40, 0.05))
            tgt[:, 12] = float(rng.uniform(10.0, 32.0))
            tgt_f0 = float(rng.uniform(220.0, 360.0))
            f0_np[bi] = np.where(v_np[bi] > 0.5, (1.0 - w) * f0_np[bi] + w * tgt_f0, f0_np[bi])

        w_col = w[:, None]
        phys[bi, :, 20:33] = (1.0 - w_col) * phys[bi, :, 20:33] + w_col * tgt

    m_out = normalize_m33(phys)
    return (
        torch.from_numpy(m_out).to(dev, non_blocking=True),
        torch.from_numpy(f0_np.astype(np.float32)).to(dev, non_blocking=True),
        torch.from_numpy(v_np.astype(np.float32)).to(dev, non_blocking=True),
        spk_out,
        torch.from_numpy(clean_mask).to(dev, non_blocking=True),
        torch.from_numpy(airy_mask).to(dev, non_blocking=True),
    )


def _build_whisper_voiceless_24k_supervision(
    ya_24: torch.Tensor,
    ma: torch.Tensor,
    f0a: torch.Tensor,
    va: torch.Tensor,
    spka: torch.Tensor,
    n_wh: int,
    rng: np.random.Generator,
    win_1024: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """V3.3: On-the-fly 24 kHz broadband cepstral-envelope whisper & voiceless supervision.

    Extracts the exact 24 kHz time-varying vocal-tract formant envelope (F1..F5 + fricative poles)
    from real Lane A 24 kHz studio speech via low-order real cepstrum liftering (L=26 @ 24 kHz,
    ~1.08 ms -> completely strips F0 harmonics while keeping exact speaker vocal-tract resonances),
    excites it with broadband stochastic phase + natural whisper/voiceless spectral shaping calibrated
    to real human whisper (`main-T252.wav`), and pairs it with in-manifold M33 whisper & voiceless
    glottal controls (`voiced=0`). Unvoiced consonants and silences retain original waveforms.
    """
    dev = ya_24.device
    bs_a, n_smp = ya_24.shape
    n = max(2, min(int(n_wh), int(bs_a)))
    idx = rng.choice(bs_a, size=n, replace=False)
    idx_t = torch.as_tensor(idx, device=dev, dtype=torch.long)

    ya_sub = ya_24.index_select(0, idx_t).float()
    m_np = ma.index_select(0, idx_t).detach().cpu().numpy().copy()
    f0_np = f0a.index_select(0, idx_t).detach().cpu().numpy().copy()
    v_np = va.index_select(0, idx_t).detach().cpu().numpy().copy()
    spk_sub = spka.index_select(0, idx_t).detach().clone()

    phys = denormalize_m33(m_np)  # (n, T, 33)
    n_whisper = max(1, (2 * n) // 3)
    is_voiceless_arr = np.zeros(n, dtype=bool)
    is_voiceless_arr[n_whisper:] = True
    rel_db_arr = np.zeros(n, dtype=np.float32)
    tilt_arr = np.zeros(n, dtype=np.float32)
    v_orig_np = v_np.copy()

    for bi in range(n):
        pr = phys[bi, :, IDX["PR"]]
        v_act = (v_orig_np[bi] > 0.5).astype(np.float32)
        speech = np.clip((pr - 120.0) / 200.0, 0.0, 1.0).astype(np.float32)
        w = (v_act * speech).astype(np.float32)
        tgt = phys[bi, :, 20:33].copy()
        if not is_voiceless_arr[bi]:
            # Whisper: narrow glottal slit + posterior chink + high subglottal drive, RA <= 0
            pr_scale = float(rng.uniform(0.92, 1.24))
            asp_g = float(rng.uniform(0.22, 0.68))
            asp_tilt = float(rng.uniform(-0.28, 0.28))
            tgt[:, 0] = np.clip(pr * pr_scale, 0.0, 1480.0)
            tgt[:, 1] = float(rng.uniform(0.068, 0.128))
            tgt[:, 2] = float(rng.uniform(0.042, 0.088))
            tgt[:, 3] = float(rng.uniform(0.055, 0.135))
            tgt[:, 4] = float(rng.uniform(1.45, 2.05))
            tgt[:, 5] = float(rng.uniform(-0.20, 0.02))
            tgt[:, 6] = 0.0
            tgt[:, 7] = 0.0
            tgt[:, 8] = 0.0
            tgt[:, 9] = 0.0
            tgt[:, 10] = asp_g
            tgt[:, 11] = asp_tilt
            tgt[:, 12] = 0.0
            # Calibrated natural whisper loudness: -13.5 dB rel modal (range -17..-10 dB), monotonic with PR & ASP_G
            rel_db_arr[bi] = float(np.clip(-13.5 + 3.0 * (pr_scale - 1.05) + 4.5 * (asp_g - 0.38), -17.0, -9.8))
            tilt_arr[bi] = asp_tilt
        else:
            # Voiceless: wide abducted glottis + low gentle subglottal airflow, soft unvoiced vowels
            pr_scale = float(rng.uniform(0.42, 0.72))
            asp_g = float(rng.uniform(0.04, 0.24))
            asp_tilt = float(rng.uniform(-0.30, 0.22))
            tgt[:, 0] = np.clip(pr * pr_scale, 0.0, 760.0)
            tgt[:, 1] = float(rng.uniform(0.11, 0.24))
            tgt[:, 2] = float(rng.uniform(0.11, 0.24))
            tgt[:, 3] = float(rng.uniform(0.08, 0.18))
            tgt[:, 4] = float(rng.uniform(0.95, 1.50))
            tgt[:, 5] = float(rng.uniform(-0.16, 0.02))
            tgt[:, 6] = 0.0
            tgt[:, 7] = 0.0
            tgt[:, 8] = 0.0
            tgt[:, 9] = 0.0
            tgt[:, 10] = asp_g
            tgt[:, 11] = asp_tilt
            tgt[:, 12] = 0.0
            # Soft voiceless airflow loudness: -20.5 dB rel modal (range -24.5..-16.5 dB), NEVER loud white noise
            rel_db_arr[bi] = float(np.clip(-20.5 + 4.0 * (pr_scale - 0.55) + 5.0 * (asp_g - 0.10), -24.5, -16.5))
            tilt_arr[bi] = asp_tilt

        w_col = w[:, None]
        phys[bi, :, 20:33] = (1.0 - w_col) * phys[bi, :, 20:33] + w_col * tgt
        v_np[bi] = (v_np[bi] * (1.0 - w)).astype(np.float32)

    m_wh = torch.from_numpy(normalize_m33(phys)).to(dev, non_blocking=True)
    f0_wh = torch.from_numpy(f0_np.astype(np.float32)).to(dev, non_blocking=True)
    v_wh = torch.from_numpy(v_np.astype(np.float32)).to(dev, non_blocking=True)

    with torch.no_grad():
        S = torch.stft(ya_sub, n_fft=1024, hop_length=240, win_length=1024, window=win_1024, center=True, return_complex=True)
        mag = torch.sqrt(S.real.square() + S.imag.square() + 1e-10).clamp_min(1e-5)
        lm = torch.log(mag)
        ceps = torch.fft.irfft(lm, n=1024, dim=1)
        lifter = torch.zeros(1024, device=dev, dtype=torch.float32)
        lifter[:21] = 1.0
        ramp = 0.5 * (1.0 + torch.cos(torch.linspace(0.0, math.pi, 9, device=dev)))
        lifter[20:29] = ramp
        lifter[1024 - 28 :] = torch.flip(lifter[1:29], dims=[0])
        env_lm = torch.fft.rfft(ceps * lifter.view(1, 1024, 1), n=1024, dim=1).real

        freqs = torch.linspace(0.0, 12000.0, 513, device=dev, dtype=torch.float32).view(1, 513, 1)
        is_vl_t = torch.as_tensor(is_voiceless_arr, device=dev, dtype=torch.float32).view(n, 1, 1)
        tilt_t = torch.as_tensor(tilt_arr, device=dev, dtype=torch.float32).view(n, 1, 1)

        # Low-frequency glottal-pulse roll-off (<450 Hz) + natural 6-12 kHz roll-off matching real T252 whisper
        lo_wh = -1.15 * torch.exp(-((freqs / 330.0) ** 2))
        lo_vl = -1.55 * torch.exp(-((freqs / 430.0) ** 2))
        lo_att = (1.0 - is_vl_t) * lo_wh + is_vl_t * lo_vl

        hi_wh = -0.55 * ((freqs - 5800.0).clamp_min(0.0) / 6200.0).pow(1.35)
        hi_vl = -0.90 * ((freqs - 4600.0).clamp_min(0.0) / 7400.0).pow(1.25)
        hi_roll = (1.0 - is_vl_t) * hi_wh + is_vl_t * hi_vl

        tilt_curve = 0.42 * tilt_t * ((freqs - 2600.0) / 4200.0).clamp(-1.0, 1.5)
        env_shaped = (env_lm + lo_att + hi_roll + tilt_curve).clamp(-12.0, 6.0)

        rand_phase = torch.rand_like(env_shaped) * (2.0 * math.pi)
        S_wh = torch.polar(torch.exp(env_shaped), rand_phase)
        y_raw = torch.istft(S_wh, n_fft=1024, hop_length=240, win_length=1024, window=win_1024, center=True, length=n_smp)

        # Smooth sample-level voiced-active mask (only morph voiced segments; preserve real unvoiced stops/fricatives/silence!)
        vm_50 = torch.from_numpy((v_orig_np > 0.5).astype(np.float32)).to(dev, non_blocking=True)
        pr_50 = torch.from_numpy(np.clip((phys[:, :, IDX["PR"]] - 120.0) / 200.0, 0.0, 1.0).astype(np.float32)).to(dev, non_blocking=True)
        mask_50 = (vm_50 * pr_50).unsqueeze(1)
        mask_smp = F.interpolate(mask_50, size=n_smp, mode="linear", align_corners=False).squeeze(1).clamp(0.0, 1.0)
        # Anti-click smoothing (~8 ms moving average)
        mask_smp = F.avg_pool1d(mask_smp.unsqueeze(1), kernel_size=193, stride=1, padding=96).squeeze(1)

        m_sum = mask_smp.sum(dim=-1, keepdim=True).clamp_min(240.0)
        rms_real = torch.sqrt(((ya_sub * mask_smp).square().sum(dim=-1, keepdim=True) / m_sum).clamp_min(1e-8))
        rms_raw = torch.sqrt(((y_raw * mask_smp).square().sum(dim=-1, keepdim=True) / m_sum).clamp_min(1e-8))
        rel_gain = torch.pow(10.0, torch.as_tensor(rel_db_arr, device=dev, dtype=torch.float32).view(n, 1) / 20.0)
        scale = (rms_real * rel_gain / rms_raw).clamp(0.01, 20.0)
        y_scaled = (y_raw * scale).clamp(-0.98, 0.98)

        y_wh_tgt = (mask_smp * y_scaled + (1.0 - mask_smp) * ya_sub).clamp(-0.99, 0.99)

    return y_wh_tgt, m_wh, f0_wh, v_wh, spk_sub


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=22000)
    ap.add_argument("--batch-size", type=int, default=24)
    ap.add_argument("--gan-start", type=int, default=2000)
    ap.add_argument("--gan-subbatch", type=int, default=16, help="Sub-batch size for Conv2d GAN discriminators (0=full bs_a; Mel/Spk stay full-batch)")
    ap.add_argument("--lane-c-every", type=int, default=3)
    ap.add_argument("--eval-every", type=int, default=2000)
    ap.add_argument("--lr", type=float, default=2.2e-4)
    ap.add_argument("--max-lane-a", type=int, default=4800)
    ap.add_argument("--max-lane-b", type=int, default=2400)
    ap.add_argument("--cache-path", type=str, default=str(DEFAULT_CACHE_PATH))
    ap.add_argument("--raw-audio-cache", type=str, default="")
    ap.add_argument("--real-shard-manifest", type=str, default="")
    ap.add_argument("--phys-pool-clips", type=int, default=3600)
    ap.add_argument("--ckpt-dir", type=str, default=str(CKPT_DIR))
    ap.add_argument("--inv-ckpt", type=str, default=str(DEFAULT_INV_CKPT))
    ap.add_argument("--spk-ckpt", type=str, default="")
    ap.add_argument("--rebuild-cache", action="store_true")
    ap.add_argument("--cache-only", action="store_true")
    ap.add_argument("--resume", type=str, default="")
    ap.add_argument("--reset-step", action="store_true")
    ap.add_argument("--phonation-pack", type=str, default="")
    ap.add_argument("--phonation-ratio-a", type=float, default=0.28)
    ap.add_argument("--phonation-ratio-b", type=float, default=0.30)
    ap.add_argument("--reset-8k-bias", action="store_true")
    ap.add_argument("--lin-stft-weight", type=float, default=6.0)
    ap.add_argument("--env-weight", type=float, default=4.0)
    ap.add_argument("--spike-weight", type=float, default=2.5)
    ap.add_argument("--v3-phonation", action="store_true", help="Enable V3-Phonation dual-stream stochastic noise Vocos + GlottisFiLM + GlottisNSF24kV3")
    ap.add_argument("--v3-clean", action="store_true", help="Enable V3.2-Clean-HNM natural creak impulse roll-off, clean-voiced 6-12 kHz noise ceiling, airy tilt guard & obstruent burst weight")
    ap.add_argument("--clean-noise-weight", type=float, default=3.5, help="V3.2 clean-voiced noise ceiling & airy tilt regularization weight")
    ap.add_argument("--obstruent-weight", type=float, default=3.0, help="V3.2 unvoiced stop/affricate/fricative 2-8 kHz burst preservation weight on Lane A")
    ap.add_argument("--periodicity-weight", type=float, default=0.0, help="Multi-band periodicity/aperiodicity match loss weight on Lane A")
    ap.add_argument("--voqs-morph-prob", type=float, default=0.0, help="Fraction of Lane C slots using real-tract + 12-regime VoQS parametric morphs")
    ap.add_argument("--source-cycle-mult", type=float, default=1.0, help="Extra weight multiplier on 13 G2019 source dims in Lane C cycle consistency")
    ap.add_argument("--whisper-sup-weight", type=float, default=0.0, help="V3.3 direct 24 kHz cepstral-envelope whisper & voiceless supervision weight (1.0 = full Lane-A mel/stft scale)")
    ap.add_argument("--whisper-sup-batch", type=int, default=6, help="V3.3 number of 24 kHz whisper+voiceless supervised clips per step")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark = True

    inv_ckpt = Path(args.inv_ckpt)
    spk_ckpt = Path(args.spk_ckpt) if args.spk_ckpt else (DEFAULT_SPK_CKPT_FULL if DEFAULT_SPK_CKPT_FULL.is_file() else DEFAULT_SPK_CKPT_WARM)
    print(f"[Stage 2B Fast] device={device} | inv_ckpt={inv_ckpt.name} | spk_ckpt={spk_ckpt}", flush=True)

    use_xl_stream = bool(args.real_shard_manifest and Path(args.real_shard_manifest).is_file())
    if use_xl_stream:
        from real_1000h_stream import StreamingVocoderXLPrefetcher, load_val_jvs_from_shards
        xl_man = json.loads(Path(args.real_shard_manifest).read_text(encoding="utf-8"))
        lane_a, lane_b = [], []
        lane_a_by_spk, lane_b_by_spk = {}, {}
        val_a = load_val_jvs_from_shards(args.real_shard_manifest)
        val_a_by_spk = _index_by_spk(val_a)
        print(
            f"[Stage 2B/5B XL Stream] Total={xl_man['total_train_hours']:.2f} h clean studio "
            f"(Lane A 24k={xl_man['lane_a_24k_hours']:.2f} h | Lane B 16k={xl_man['lane_b_16k_hours']:.2f} h) | "
            f"Val JVS={len(val_a)} clips ({len(val_a_by_spk)} spks)",
            flush=True,
        )
    else:
        cache = build_or_load_vocoder_cache(
            Path(args.cache_path),
            inv_ckpt,
            spk_ckpt,
            device,
            max_lane_a=args.max_lane_a,
            max_lane_b=args.max_lane_b,
            rebuild=args.rebuild_cache,
            raw_audio_cache=Path(args.raw_audio_cache) if args.raw_audio_cache else None,
        )
        lane_a, lane_b, val_a = cache["lane_a"], cache["lane_b"], cache["val_a"]
        lane_a_by_spk, lane_b_by_spk, val_a_by_spk = _index_by_spk(lane_a), _index_by_spk(lane_b), _index_by_spk(val_a)
        print(
            f"[Stage 2B Data] Lane A={len(lane_a)} ({len(lane_a_by_spk)} spks) | "
            f"Lane B={len(lane_b)} ({len(lane_b_by_spk)} spks) | Val A={len(val_a)} ({len(val_a_by_spk)} spks)",
            flush=True,
        )
    if args.cache_only:
        return

    phys_pool, audition_quad = load_lane_c_physical_pool(max_clips=args.phys_pool_clips)

    gen = ConformerGlottisVocos24k(v3_phonation=args.v3_phonation, v3_clean=args.v3_clean).to(device)
    gen_ema = copy.deepcopy(gen).eval().requires_grad_(False)
    mpd_24k = MultiPeriodDiscriminator24k(periods=(2, 3, 5, 7, 11)).to(device)
    mrd_24k = MultiResSTFTDiscriminator(resolutions=((2048, 480, 2048), (1024, 240, 1024), (512, 120, 512))).to(device)
    mrd_16k = MultiResSTFTDiscriminator(resolutions=((1024, 256, 1024), (512, 128, 512), (256, 64, 256))).to(device)

    mel_24k_fn = MultiScaleMelLossBand(
        sr=SR_24K, f_max=11980.0,
        specs=((2048, 480, 2048, 128), (1024, 240, 1024, 96), (512, 120, 512, 64)),
    ).to(device)
    mel_16k_fn = MultiScaleMelLossBand(
        sr=SR_16K, f_max=7400.0,
        specs=((1024, 256, 1024, 80), (512, 128, 512, 64), (256, 64, 256, 48)),
    ).to(device)
    lin_env_24k_fn = MultiResLinearSTFTAndEnvLoss().to(device)
    period_24k_fn = BandPeriodicityLoss().to(device)
    spike_win_1024 = torch.hann_window(1024, device=device)

    wavlm = FrozenWavLM25()
    ac_fe = TorchAcoustic165Frontend(device)
    inv_model = Vox2TractM33Teacher().to(device).eval()
    inv_model.load_state_dict(_extract_sd(torch.load(inv_ckpt, map_location=device, weights_only=False)), strict=True)
    inv_model.requires_grad_(False)
    inv_model.bilstm.train()  # 1-layer BiLSTM has 0 dropout; enables cuDNN backward for Lane C

    spk_model = BrowserLightSpeakerEncoder(n_mels=80, channels=512, mfa_dim=640, emb_dim=512).to(device).eval()
    spk_model.load_state_dict(_extract_sd(torch.load(spk_ckpt, map_location=device, weights_only=False)), strict=True)
    spk_model.requires_grad_(False)

    disc_params = list(mpd_24k.parameters()) + list(mrd_24k.parameters()) + list(mrd_16k.parameters())
    if args.v3_phonation:
        new_p, base_p = [], []
        for nm, p in gen.named_parameters():
            if nm.startswith(("glottis_film.", "noise_mag_head.")):
                new_p.append(p)
            else:
                base_p.append(p)
        opt_g = torch.optim.AdamW(
            [{"params": base_p, "lr": args.lr, "lr_mult": 1.0}, {"params": new_p, "lr": args.lr * 2.5, "lr_mult": 2.5}],
            lr=args.lr, betas=(0.8, 0.99), weight_decay=1e-4, fused=(device.type == "cuda"),
        )
    else:
        opt_g = torch.optim.AdamW(gen.parameters(), lr=args.lr, betas=(0.8, 0.99), weight_decay=1e-4, fused=(device.type == "cuda"))
    opt_d = torch.optim.AdamW(disc_params, lr=args.lr, betas=(0.8, 0.99), weight_decay=1e-4, fused=(device.type == "cuda"))

    ckpt_dir = Path(args.ckpt_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    start_step = 0
    best_val_mel = 1e9
    best_name = ""
    if args.resume and Path(args.resume).is_file():
        ck = torch.load(args.resume, map_location=device, weights_only=False)
        src_is_v3 = bool(ck.get("v3_phonation", False) or ("noise_mag_head.weight" in ck["gen"]))
        if args.v3_phonation and not src_is_v3:
            # Clean warm-start from V2-Clean into V3-Phonation: transfer 100% of backbone/FiLM/Vocos-head weights,
            # dropping only legacy V2 `glottis_nsf.*` (replaced by analytical GlottisNSF24kV3).
            def _load_v2_to_v3(mod: nn.Module, sd_in: dict[str, torch.Tensor]) -> tuple[list[str], list[str]]:
                filt = {k: v for k, v in sd_in.items() if not k.startswith("glottis_nsf.")}
                res = mod.load_state_dict(filt, strict=False)
                return list(res.missing_keys), list(res.unexpected_keys)
            miss_g, unexp_g = _load_v2_to_v3(gen, ck["gen"])
            _load_v2_to_v3(gen_ema, ck.get("gen_ema", ck["gen"]))
            print(f"[Stage 2B V3-WarmStart] Upgraded V2->V3 | new_init_keys={len(miss_g)} ({miss_g[:6]}...) | unexpected={unexp_g}", flush=True)
            assert not unexp_g, f"Unexpected keys during V2->V3 warm-start: {unexp_g}"
        else:
            gen.load_state_dict(ck["gen"], strict=True)
            gen_ema.load_state_dict(ck.get("gen_ema", ck["gen"]), strict=True)
        if "mpd_24k" in ck:
            mpd_24k.load_state_dict(ck["mpd_24k"])
            mrd_24k.load_state_dict(ck["mrd_24k"])
            mrd_16k.load_state_dict(ck["mrd_16k"])
        start_step = 0 if args.reset_step else int(ck.get("step", 0))
        best_val_mel = 1e9 if (args.reset_step or args.reset_8k_bias) else float(ck.get("val_mel_24k", 1e9))
        print(f"[Stage 2B Fast] Resumed from {args.resume} @ step {start_step} (reset_step={args.reset_step}, v3={args.v3_phonation})", flush=True)
        if args.reset_8k_bias:
            with torch.no_grad():
                for m_ref in (gen, gen_ema):
                    heads = [m_ref.mag_head]
                    if args.v3_phonation and getattr(m_ref, "noise_mag_head", None) is not None:
                        heads.append(m_ref.noise_mag_head)
                    for hd in heads:
                        b = hd.bias
                        w = hd.weight
                        # Smooth 7.64..8.34 kHz (bins 326..356) to wipe Lane-B boundary notch/hump
                        b_lo, b_hi = float(b[325].item()), float(b[357].item())
                        w_lo, w_hi = w[325].clone(), w[357].clone()
                        for bi in range(326, 357):
                            al = (bi - 325) / float(357 - 325)
                            b[bi] = (1.0 - al) * b_lo + al * b_hi
                            w[bi].copy_((1.0 - al) * w_lo + al * w_hi)
                        # Flatten 11.79..12.0 kHz Nyquist edge (bins 503..512) to bin 502
                        b_nyq = float(b[502].item())
                        w_nyq = w[502].clone()
                        for bi in range(503, 513):
                            b[bi] = b_nyq
                            w[bi].copy_(w_nyq)
                    if not args.v3_phonation:
                        m_ref.glottis_nsf.sub_gain.fill_(max(0.22, float(m_ref.glottis_nsf.sub_gain.item())))
                        m_ref.glottis_nsf.asp_gain.fill_(max(0.22, float(m_ref.glottis_nsf.asp_gain.item())))
                        m_ref.glottis_nsf.unv_gain.fill_(max(0.06, float(m_ref.glottis_nsf.unv_gain.item())))
            print("[Stage 2B] Smoothed 7.6-8.3kHz [326:357] + 11.8-12kHz [503:513] on mag_head & noise_mag_head cleanly!", flush=True)

    # Guarantee an apples-to-apples baseline best.pt exists in a fresh ckpt_dir (prevents missing best.pt on new val set!)
    need_anchor = not (ckpt_dir / "best.pt").is_file()
    if not need_anchor and (ckpt_dir / "best.pt").is_file():
        try:
            old_b = torch.load(ckpt_dir / "best.pt", map_location="cpu", weights_only=False)
            if int(old_b.get("step", -1)) == start_step and float(old_b.get("val_mel_24k", 0.0)) > 0.85:
                need_anchor = True
        except Exception:
            need_anchor = True
    if need_anchor and len(val_a) >= 4:
        base_ev = evaluate_and_render_auditions(
            gen_ema, val_a, val_a_by_spk, audition_quad,
            mel_24k_fn, spk_model, wavlm, ac_fe, inv_model, device, start_step,
        )
        best_val_mel = float(base_ev["val_mel_24k"])
        best_name = f"warmstart_base_s{start_step}_mel{best_val_mel:.4f}.pt"
        torch.save({
            "step": start_step,
            "v3_phonation": bool(args.v3_phonation),
            "v3_clean": bool(args.v3_clean),
            "gen": gen.state_dict(),
            "gen_ema": gen_ema.state_dict(),
            "mpd_24k": mpd_24k.state_dict(),
            "mrd_24k": mrd_24k.state_dict(),
            "mrd_16k": mrd_16k.state_dict(),
            **base_ev,
        }, ckpt_dir / "best.pt")
        print(
            f"[Stage 2B Baseline] Fresh ckpt_dir anchored @ step {start_step} | "
            f"val_mel24={base_ev['val_mel_24k']:.4f} | val_spk={base_ev['val_spk_cos']:.4f} | val_cyc={base_ev['val_cycle_m33']:.4f}",
            flush=True,
        )

    total_steps = start_step + args.steps
    crop_switch_step = start_step + int(args.steps * 0.80)
    bs_a = args.batch_size
    bs_b = max(4, args.batch_size // 2)
    bs_c = max(4, args.batch_size // 3)
    if (not args.resume or args.reset_step) and METRICS_PATH.is_file():
        METRICS_PATH.unlink()

    n_gen_m = sum(p.numel() for p in gen.parameters()) / 1e6
    print(
        f"[Stage 2B Fast] Tract2Vox-M33-24k ({n_gen_m:.2f}M) | steps {start_step}->{total_steps} | "
        f"bs(A/B/C)={bs_a}/{bs_b}/{bs_c} | gan_start={args.gan_start} | lane_c_every={args.lane_c_every} | "
        f"crop 1.28s->2.0s @ step {crop_switch_step}",
        flush=True,
    )
    _append_event(
        f"启动 Stage 2B 24 kHz Conformer 声码器高速训练（bs={bs_a}/{bs_b}/{bs_c}，共 {args.steps} 步，Lane A 24k 棚录 {len(lane_a)} 条 / Lane B 16k {len(lane_b)} 条 / Lane C Stream-5 物理去机械化 {len(phys_pool)} 条）。",
        "info",
    )

    if use_xl_stream:
        prefetcher = StreamingVocoderXLPrefetcher(
            args.real_shard_manifest, phys_pool,
            start_step=start_step, total_steps=total_steps, crop_switch_step=crop_switch_step,
            gan_start=args.gan_start, lane_c_every=args.lane_c_every,
            bs_a=bs_a, bs_b=bs_b, bs_c=bs_c, pin_memory=(device.type == "cuda"),
            phonation_pack_path=args.phonation_pack,
            phonation_ratio_a=args.phonation_ratio_a,
            phonation_ratio_b=args.phonation_ratio_b,
        )
    else:
        prefetcher = VocoderBatchPrefetcher(
            lane_a, lane_a_by_spk, lane_b, lane_b_by_spk, phys_pool,
            start_step=start_step, total_steps=total_steps, crop_switch_step=crop_switch_step,
            gan_start=args.gan_start, lane_c_every=args.lane_c_every,
            bs_a=bs_a, bs_b=bs_b, bs_c=bs_c, pin_memory=(device.type == "cuda"),
        )

    t_start = time.perf_counter()
    gen_params_list = list(gen.parameters())
    ema_params_list = list(gen_ema.parameters())
    acc_mel24 = torch.zeros((), device=device)
    acc_mel16 = torch.zeros((), device=device)
    acc_lin24 = torch.zeros((), device=device)
    acc_env24 = torch.zeros((), device=device)
    acc_per24 = torch.zeros((), device=device)
    acc_spike = torch.zeros((), device=device)
    acc_wh24 = torch.zeros((), device=device)
    acc_cyc = torch.zeros((), device=device)
    acc_gang = torch.zeros((), device=device)
    acc_d = torch.zeros((), device=device)
    cnt_mel = cnt_cyc = cnt_gan = 0
    last_eval: dict[str, Any] = {}
    morph_rng = np.random.default_rng(20261205)
    cyc_w = torch.ones((1, 1, 33), device=device, dtype=torch.float32)
    if args.source_cycle_mult > 1.0:
        cyc_w[:, :, 20:33] = float(args.source_cycle_mult)
        cyc_w = cyc_w / cyc_w.mean()
    gan_a = min(bs_a, args.gan_subbatch) if args.gan_subbatch > 0 else bs_a
    gan_b = min(bs_b, max(8, args.gan_subbatch // 2)) if args.gan_subbatch > 0 else bs_b
    print(
        f"[Stage 2B Fast] Lossless GAN opts active: disc_freeze_in_G=True | no_grad_real=True | "
        f"gan_subbatch(A/B)={gan_a}/{gan_b} (Mel/Spk=full {bs_a}/{bs_b}) | "
        f"v3={args.v3_phonation} per_w={args.periodicity_weight} voqs_morph={args.voqs_morph_prob} src_cyc={args.source_cycle_mult}",
        flush=True,
    )

    def _lr_at(st: int) -> float:
        rel = max(0, st - start_step)
        warm = min(1.0, (rel + 1) / 400.0)
        prog = min(1.0, rel / max(1, args.steps))
        cos_f = 0.5 * (1.0 + math.cos(math.pi * prog))
        return args.lr * warm * (0.05 + 0.95 * cos_f)

    try:
        for _ in range(args.steps):
            step, pack = prefetcher.next_batch()
            gen.train()
            lr_now = _lr_at(step)
            for pg in opt_g.param_groups:
                pg["lr"] = lr_now * float(pg.get("lr_mult", 1.0))
            for pg in opt_d.param_groups:
                pg["lr"] = lr_now

            crop_f = pack["crop_f"]
            use_gan = step >= args.gan_start
            use_c = pack["use_c"]

            ya_24 = pack["ya"].to(device, non_blocking=True)
            yb_16 = pack["yb"].to(device, non_blocking=True)
            m_all = pack["m_all"].to(device, non_blocking=True)
            f0_all = pack["f0_all"].to(device, non_blocking=True)
            v_all = pack["v_all"].to(device, non_blocking=True)
            spk_all = pack["spk_all"].to(device, non_blocking=True)

            # Inject real-tract + 11-regime VoQS parametric morphs into Lane C for full phonation controllability!
            morph_clean_mask = None
            morph_airy_mask = None
            n_morph = 0
            if use_c and args.voqs_morph_prob > 0.0:
                n_morph = max(1, min(bs_c, int(round(bs_c * float(args.voqs_morph_prob)))))
                mm, fm, vm, sm, morph_clean_mask, morph_airy_mask = _build_voqs_morph_batch(
                    m_all[:bs_a], f0_all[:bs_a], v_all[:bs_a], spk_all[:bs_a], n_morph, morph_rng
                )
                c0 = bs_a + bs_b
                m_all = m_all.clone()
                f0_all = f0_all.clone()
                v_all = v_all.clone()
                spk_all = spk_all.clone()
                m_all[c0 : c0 + n_morph] = mm
                f0_all[c0 : c0 + n_morph] = fm
                v_all[c0 : c0 + n_morph] = vm
                spk_all[c0 : c0 + n_morph] = sm

            # 1. SINGLE FUSED GENERATOR FORWARD over [Lane A, Lane B (, Lane C)]!
            want_aux = bool(args.v3_phonation and args.v3_clean and args.clean_noise_weight > 0.0)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                gen_out = gen(m_all, f0_all, v_all, spk_all, return_aux=want_aux)
            if want_aux:
                y_all_24, gen_aux = gen_out
            else:
                y_all_24, gen_aux = gen_out, None
            y_all_24 = y_all_24.float()

            if use_c:
                ya_fake, yb_fake_24, yc_fake = y_all_24.split([bs_a, bs_b, bs_c], dim=0)
            else:
                ya_fake, yb_fake_24 = y_all_24.split([bs_a, bs_b], dim=0)
                yc_fake = None

            # Single fused 24k -> 16k resample for speaker critic & Lane B/C!
            y_all_16 = resample_24k_to_16k_torch(y_all_24)
            if use_c:
                ya_fake_16, yb_fake_16, yc_fake_16 = y_all_16.split([bs_a, bs_b, bs_c], dim=0)
            else:
                ya_fake_16, yb_fake_16 = y_all_16.split([bs_a, bs_b], dim=0)
                yc_fake_16 = None

            # ---------------- 2. Discriminator Step (bf16 autocast, no duplicate real clips!) ----------------
            if use_gan:
                for p in disc_params:
                    p.requires_grad_(True)
                opt_d.zero_grad(set_to_none=True)
                ya_24_d = ya_24[:gan_a]
                yb_16_d = lowpass_16k_matched(yb_16[:gan_b])
                fake_24_pool = torch.cat([ya_fake[:gan_a].detach(), yc_fake.detach()], dim=0) if yc_fake is not None else ya_fake[:gan_a].detach()
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    r_mpd, f_mpd, _, _ = mpd_24k(ya_24_d, fake_24_pool)
                    r_mrd24, f_mrd24, _, _ = mrd_24k(ya_24_d, fake_24_pool)
                    r_mrd16, f_mrd16, _, _ = mrd_16k(yb_16_d, yb_fake_16[:gan_b].detach())
                    loss_d = lsgan_d_loss(r_mpd, f_mpd) + lsgan_d_loss(r_mrd24, f_mrd24) + 0.7 * lsgan_d_loss(r_mrd16, f_mrd16)
                loss_d.backward()
                torch.nn.utils.clip_grad_norm_(disc_params, 5.0)
                opt_d.step()
                acc_d += loss_d.detach()

            # ---------------- 3. Generator Step (fused speaker critic + fused 24k GAN!) ----------------
            opt_g.zero_grad(set_to_none=True)
            loss_mel24 = mel_24k_fn(ya_fake, ya_24)
            loss_mel16 = mel_16k_fn(yb_fake_16, yb_16)

            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                e_all = _extract_speaker_emb_torch(spk_model, y_all_16)
            cos_all = (e_all * F.normalize(spk_all, p=2, dim=-1)).sum(-1)
            if use_c:
                cos_a, cos_b, cos_c = cos_all.split([bs_a, bs_b, bs_c], dim=0)
                # Gate speaker loss on Lane C pure-whisper clips so speaker loss never injects harmonics into whisper!
                v_mask_c = (v_all[bs_a + bs_b :].mean(dim=-1) > 0.15).float()
                loss_spk_c = ((1.0 - cos_c) * v_mask_c).sum() / v_mask_c.sum().clamp_min(1.0)
                loss_spk = (1.0 - cos_a).mean() + 0.5 * (1.0 - cos_b).mean() + 1.0 * loss_spk_c
            else:
                cos_a, cos_b = cos_all.split([bs_a, bs_b], dim=0)
                loss_spk = (1.0 - cos_a).mean() + 0.5 * (1.0 - cos_b).mean()

            loss_g = 45.0 * loss_mel24 + 30.0 * loss_mel16 + 2.0 * loss_spk
            if args.lin_stft_weight > 0.0 or args.env_weight > 0.0:
                l_lin24, l_env24 = lin_env_24k_fn(ya_fake, ya_24)
                loss_g = loss_g + args.lin_stft_weight * l_lin24 + args.env_weight * l_env24
                acc_lin24 += l_lin24.detach()
                acc_env24 += l_env24.detach()
            if args.periodicity_weight > 0.0:
                l_per24 = period_24k_fn(ya_fake, ya_24)
                loss_g = loss_g + args.periodicity_weight * l_per24
                acc_per24 += l_per24.detach()
            if args.spike_weight > 0.0:
                spike_src = torch.cat([yb_fake_24, yc_fake], dim=0) if yc_fake is not None else yb_fake_24
                l_spike_bc = highband_narrow_spike_loss(spike_src, spike_win_1024)
                l_spike_a = highband_narrow_spike_loss(ya_fake, spike_win_1024, y_real_24k=ya_24)
                l_spike = l_spike_bc + l_spike_a
                loss_g = loss_g + args.spike_weight * l_spike
                acc_spike += l_spike.detach()

            # V3.2-Clean-HNM: Physical noise-stream ceiling (kills +20 dB creaky/falsetto 6-12 kHz white noise!),
            # airy natural high-band roll-off (kills shrill whisper/breathy hiss!), and unvoiced obstruent burst weight!
            if args.v3_clean and gen_aux is not None and "noise_log_mag" in gen_aux:
                har_lm = gen_aux["har_log_mag"]      # (B_all, 513, 2T+1)
                noi_lm = gen_aux["noise_log_mag"]    # (B_all, 513, 2T+1)
                vg_100 = gen_aux["v_gate_100"]       # (B_all, 1, 2T+1)

                def _up100(x_bt: torch.Tensor) -> torch.Tensor:
                    u = F.interpolate(x_bt.unsqueeze(1).float(), scale_factor=2.0, mode="linear", align_corners=False)
                    return F.pad(u, (0, 1), mode="replicate")

                l_v32_noise = loss_g.new_zeros(())
                # (a) Lane B blind band (>6 kHz) clean-voiced ceiling so 16k audio never invents 8-12 kHz hiss
                # NOTE: CA is signed [-0.25, +0.25] cm² -> physical CA = norm * 0.25 (0.04 cm² == norm +0.16)!
                m_b = m_all[bs_a : bs_a + bs_b]
                asp_b_100 = _up100((m_b[..., IDX["ASP_G"]] + 1.0) * 0.5)
                ca_b_phys_100 = _up100(m_b[..., IDX["CA"]] * 0.25)
                cln_b_mask = ((vg_100[bs_a : bs_a + bs_b] > 0.60) & (asp_b_100 < 0.05) & (ca_b_phys_100 < 0.04)).float()
                if float(cln_b_mask.sum()) > 1.0:
                    ceil_b = torch.maximum(har_lm[bs_a : bs_a + bs_b, 256:, :].detach() - 1.8, har_lm.new_full((), -4.6))
                    ex_b = F.relu(noi_lm[bs_a : bs_a + bs_b, 256:, :] - ceil_b).square()
                    l_v32_noise = l_v32_noise + 0.6 * ((ex_b * cln_b_mask).sum() / (cln_b_mask.sum().clamp_min(1.0) * 257.0))

                # (b) Lane C counterfactual VoQS morphs: strict clean ceiling + natural airy tilt roll-off!
                if use_c and n_morph > 0 and morph_clean_mask is not None and morph_airy_mask is not None:
                    c0 = bs_a + bs_b
                    c1 = c0 + n_morph
                    m_c = m_all[c0:c1]
                    pr_c_100 = _up100((m_c[..., IDX["PR"]] + 1.0) * 0.5)
                    asp_tilt_c_100 = _up100(m_c[..., IDX["ASP_TILT"]].clamp(-1.0, 1.0))

                    # Clean voiced regimes (modal / pressed / creaky / creak / falsetto / creaky_falsetto)
                    cm = morph_clean_mask[:, None, None] * (vg_100[c0:c1] > 0.30).float() * (pr_c_100 > 0.08).float()
                    if float(cm.sum()) > 1.0:
                        ceil_c_mid = torch.maximum(har_lm[c0:c1, 150:, :].detach() - 1.9, har_lm.new_full((), -4.6))
                        ex_c_mid = F.relu(noi_lm[c0:c1, 150:, :] - ceil_c_mid).square()
                        ceil_c_hi = torch.maximum(har_lm[c0:c1, 256:, :].detach() - 2.2, har_lm.new_full((), -5.0))
                        ex_c_hi = F.relu(noi_lm[c0:c1, 256:, :] - ceil_c_hi).square()
                        l_v32_noise = l_v32_noise + 1.5 * ((ex_c_mid * cm).sum() / (cm.sum().clamp_min(1.0) * 363.0))
                        l_v32_noise = l_v32_noise + 2.0 * ((ex_c_hi * cm).sum() / (cm.sum().clamp_min(1.0) * 257.0))

                    # Airy/whispery voiced regimes (breathy / whispery / whispery_creaky*): formant-colored roll-off above 6 kHz!
                    # V3.3: restrict to voiced airy frames (vg_100 > 0.15) so unvoiced whisper is governed by direct 24k supervision!
                    am = morph_airy_mask[:, None, None] * (vg_100[c0:c1] > 0.15).float() * (pr_c_100 > 0.08).float()
                    if float(am.sum()) > 1.0:
                        mid_ref = noi_lm[c0:c1, 64:192, :].mean(dim=1, keepdim=True).detach()
                        hi_ramp = torch.linspace(0.0, 0.85, 513 - 256, device=device, dtype=torch.float32).view(1, -1, 1)
                        tilt_ceil = mid_ref - 0.50 + 0.40 * asp_tilt_c_100 - hi_ramp
                        ex_air = F.relu(noi_lm[c0:c1, 256:, :] - tilt_ceil).square()
                        l_v32_noise = l_v32_noise + 1.6 * ((ex_air * am).sum() / (am.sum().clamp_min(1.0) * 257.0))

                loss_g = loss_g + float(args.clean_noise_weight) * l_v32_noise

            # V3.3: Direct 24 kHz broadband whisper & soft-voiceless supervision (fixes -50.7 dB whisper collapse & +7 dB voiceless explosion!)
            if args.whisper_sup_weight > 0.0:
                y_wh_tgt, m_wh, f0_wh, v_wh, spk_wh = _build_whisper_voiceless_24k_supervision(
                    ya_24, m_all[:bs_a], f0_all[:bs_a], v_all[:bs_a], spk_all[:bs_a],
                    args.whisper_sup_batch, morph_rng, spike_win_1024,
                )
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    y_wh_fake = gen(m_wh, f0_wh, v_wh, spk_wh, return_aux=False)
                y_wh_fake = y_wh_fake.float()
                l_wh_mel = mel_24k_fn(y_wh_fake, y_wh_tgt)
                l_wh_lin, l_wh_env = lin_env_24k_fn(y_wh_fake, y_wh_tgt)
                loss_g = loss_g + float(args.whisper_sup_weight) * (32.0 * l_wh_mel + 4.0 * l_wh_lin + 3.0 * l_wh_env)
                acc_wh24 += l_wh_mel.detach()

            # V3.2 unvoiced obstruent/stop-burst preservation on Lane A (prevents -38 dB voiceless stop dropouts!)
            if args.v3_clean and args.obstruent_weight > 0.0:
                sp_fa = torch.stft(ya_fake.float(), n_fft=1024, hop_length=240, win_length=1024, window=spike_win_1024, center=True, return_complex=True)
                with torch.no_grad():
                    sp_ra = torch.stft(ya_24.float(), n_fft=1024, hop_length=240, win_length=1024, window=spike_win_1024, center=True, return_complex=True)
                    mr_a = torch.log(torch.sqrt(sp_ra.real.square() + sp_ra.imag.square() + 1e-8).clamp_min(1e-5))
                    unv_50 = (v_all[:bs_a] < 0.5).float()
                    unv_100 = F.pad(F.interpolate(unv_50.unsqueeze(1), scale_factor=2.0, mode="linear", align_corners=False), (0, 1), mode="replicate")
                    obs_mask = ((unv_100 > 0.5) & (mr_a[:, 85:341, :].mean(dim=1, keepdim=True) > -5.5)).float()
                mf_a = torch.log(torch.sqrt(sp_fa.real.square() + sp_fa.imag.square() + 1e-8).clamp_min(1e-5))
                if float(obs_mask.sum()) > 1.0:
                    l_obs = ((mf_a[:, 64:384, :] - mr_a[:, 64:384, :]).abs() * obs_mask).sum() / (obs_mask.sum().clamp_min(1.0) * 320.0)
                    loss_g = loss_g + float(args.obstruent_weight) * l_obs

            if use_gan:
                for p in disc_params:
                    p.requires_grad_(False)
                ya_24_g = ya_24[:gan_a]
                yb_16_g = lowpass_16k_matched(yb_16[:gan_b])
                fake_24_g = torch.cat([ya_fake[:gan_a], yc_fake], dim=0) if yc_fake is not None else ya_fake[:gan_a]
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    # Real-side features under no_grad on gan_a / gan_b ONLY (100% lossless vs detaching later!)
                    with torch.no_grad():
                        rf_mpd_a = [d(ya_24_g.unsqueeze(1))[1] for d in mpd_24k.discs]
                        rf_mrd_a = [d(ya_24_g)[1] for d in mrd_24k.discs]
                        rf_mrd16_b = [d(yb_16_g)[1] for d in mrd_16k.discs]
                    f_mpd_g, ff_mpd_g = zip(*[d(fake_24_g.unsqueeze(1)) for d in mpd_24k.discs])
                    f_mrd24_g, ff_mrd24_g = zip(*[d(fake_24_g) for d in mrd_24k.discs])
                    f_mrd16_b, ff_mrd16_b = zip(*[d(yb_fake_16[:gan_b]) for d in mrd_16k.discs])

                    l_adv_24 = lsgan_g_loss(f_mpd_g) + lsgan_g_loss(f_mrd24_g)
                    ff_mpd_a = [[t[:gan_a] for t in sub] for sub in ff_mpd_g]
                    ff_mrd_a = [[t[:gan_a] for t in sub] for sub in ff_mrd24_g]
                    l_fm_a = feat_match_loss(rf_mpd_a, ff_mpd_a) + feat_match_loss(rf_mrd_a, ff_mrd_a)

                    l_adv_b = lsgan_g_loss(f_mrd16_b)
                    l_fm_b = feat_match_loss(rf_mrd16_b, ff_mrd16_b)

                loss_g = loss_g + l_adv_24.float() + l_fm_a.float() + 0.7 * (l_adv_b.float() + l_fm_b.float())
                acc_gang += (l_adv_24 + 0.7 * l_adv_b).detach()
                cnt_gan += 1

                # Lane C: Differentiable 33-dim physical cycle consistency through frozen Vox2Tract-M33!
                if yc_fake_16 is not None:
                    mc = m_all[bs_a + bs_b :]
                    f0c = f0_all[bs_a + bs_b :]
                    vc = v_all[bs_a + bs_b :]
                    w25_c = _diff_wavlm25(wavlm, yc_fake_16)
                    a165_c = _diff_acoustic_165(ac_fe, yc_fake_16)
                    p4_c = compute_pitch_cues_torch(yc_fake_16.detach(), f0c, vc > 0.5)
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                        m33_rec_c, _ = inv_model(w25_c, a165_c, p4_c)
                    l_cyc_c = (F.smooth_l1_loss(m33_rec_c.float(), mc, beta=0.1, reduction="none") * cyc_w).mean()
                    loss_g = loss_g + 12.0 * l_cyc_c
                    acc_cyc += l_cyc_c.detach()
                    cnt_cyc += 1

            loss_g.backward()
            torch.nn.utils.clip_grad_norm_(gen_params_list, 5.0)
            opt_g.step()

            with torch.no_grad():
                decay = 0.995 if step < 2000 else 0.999
                torch._foreach_lerp_(ema_params_list, gen_params_list, 1.0 - decay)

            acc_mel24 += loss_mel24.detach()
            acc_mel16 += loss_mel16.detach()
            cnt_mel += 1

            if step % 50 == 0 or step == total_steps:
                elapsed = max(1e-3, time.perf_counter() - t_start)
                done_rel = step - start_step
                clips_per_step = bs_a + bs_b + (bs_c / max(1, args.lane_c_every) if use_gan else 0.0)
                sps = (done_rel * clips_per_step) / elapsed
                eta_min = ((total_steps - step) / max(done_rel / elapsed, 1e-6)) / 60.0
                row: dict[str, Any] = {
                    "step": step,
                    "lr": lr_now,
                    "mel_24k": round(float(acc_mel24 / max(1, cnt_mel)), 5),
                    "mel_16k_masked": round(float(acc_mel16 / max(1, cnt_mel)), 5),
                    "lin_stft_24k": round(float(acc_lin24 / max(1, cnt_mel)), 5),
                    "env_3ms_24k": round(float(acc_env24 / max(1, cnt_mel)), 5),
                    "period_24k": round(float(acc_per24 / max(1, cnt_mel)), 5),
                    "spike_8k": round(float(acc_spike / max(1, cnt_mel)), 5),
                    "wh_mel_24k": round(float(acc_wh24 / max(1, cnt_mel)), 5),
                    "time": time.time(),
                }
                if cnt_cyc > 0:
                    row["cycle_m33"] = round(float(acc_cyc / cnt_cyc), 5)
                if cnt_gan > 0:
                    row["gan_g"] = round(float(acc_gang / cnt_gan), 5)
                    row["gan_d"] = round(float(acc_d / cnt_gan), 5)
                append_jsonl(METRICS_PATH, row)

                atomic_write_json(OUTPUTS_DIR / "models" / "vocoder24k.json", {
                    "model_key": "vocoder24k",
                    "status": "completed" if step == total_steps else "running",
                    "step": step,
                    "total_steps": total_steps,
                    "lr": lr_now,
                    "samples_per_sec": round(sps, 1),
                    "eta_minutes": round(eta_min, 1),
                    "best_ckpt": best_name or "warmup",
                    "updated_at": time.time(),
                    "metrics": {k: v for k, v in {**row, **last_eval}.items() if isinstance(v, (int, float)) and k not in ("step", "lr", "time")},
                })
                if step % 250 == 0:
                    print(
                        f"[Stage 2B Fast] step {step}/{total_steps} | mel24={row['mel_24k']:.4f} | mel16={row['mel_16k_masked']:.4f} | "
                        f"wh24={row['wh_mel_24k']:.4f} | lin={row['lin_stft_24k']:.3f} env={row['env_3ms_24k']:.3f} per={row['period_24k']:.3f} spk8k={row['spike_8k']:.3f} | "
                        f"cyc={row.get('cycle_m33', 0.0):.4f} | ganG={row.get('gan_g', 0.0):.3f} | "
                        f"crop={crop_f/50:.2f}s | {sps:.1f} wav/s | ETA {eta_min:.1f}m",
                        flush=True,
                    )
                acc_mel24.zero_(); acc_mel16.zero_(); acc_lin24.zero_(); acc_env24.zero_(); acc_per24.zero_(); acc_spike.zero_(); acc_wh24.zero_()
                acc_cyc.zero_(); acc_gang.zero_(); acc_d.zero_()
                cnt_mel = cnt_cyc = cnt_gan = 0

            if step % args.eval_every == 0 or step == total_steps:
                ev = evaluate_and_render_auditions(
                    gen_ema, val_a, val_a_by_spk, audition_quad,
                    mel_24k_fn, spk_model, wavlm, ac_fe, inv_model, device, step,
                )
                last_eval = ev
                append_jsonl(METRICS_PATH, {"step": step, "lr": lr_now, "time": time.time(), **ev})
                print(
                    f"[Stage 2B EVAL] step {step}/{total_steps} | val_mel24={ev['val_mel_24k']:.4f} | "
                    f"val_spk_cos={ev['val_spk_cos']:.4f} | val_cycle_m33={ev['val_cycle_m33']:.4f}",
                    flush=True,
                )
                ckpt_payload = {
                    "step": step,
                    "v3_phonation": bool(args.v3_phonation),
                    "v3_clean": bool(args.v3_clean),
                    "gen": gen.state_dict(),
                    "gen_ema": gen_ema.state_dict(),
                    "mpd_24k": mpd_24k.state_dict(),
                    "mrd_24k": mrd_24k.state_dict(),
                    "mrd_16k": mrd_16k.state_dict(),
                    **ev,
                }
                torch.save(ckpt_payload, ckpt_dir / "latest.pt")
                if ev["val_mel_24k"] < best_val_mel:
                    best_val_mel = ev["val_mel_24k"]
                    best_name = f"tract2vox_m33_24k_s{step}_mel{best_val_mel:.4f}_spk{ev['val_spk_cos']:.3f}.pt"
                    torch.save(ckpt_payload, ckpt_dir / "best.pt")
    finally:
        prefetcher.close()

    _append_event(
        f"Stage 2B 24 kHz Conformer 声码器完成 {total_steps} 步：best_val_mel24={best_val_mel:.4f}，val_spk_cos={last_eval.get('val_spk_cos')}，val_cycle_m33={last_eval.get('val_cycle_m33')}。",
        "ok",
    )
    print(f"[Stage 2B Fast] Completed {total_steps} steps | best_val_mel24={best_val_mel:.4f}", flush=True)


if __name__ == "__main__":
    main()
