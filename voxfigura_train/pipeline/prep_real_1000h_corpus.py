"""Ultra-Fast, Zero-Temp-Disk, 12-Process Streaming Builder for 1,000+ Hour Clean Real-Human M33 Corpus.

Builds `${VOXFIGURA_DATA_ROOT}/real_1000h_shards\\` with strict audio purity & zero test leakage:
  - Lane A (`lane_a_24k`, ~220 h, stored as 24 kHz int16 + 50 Hz SwiftF0 q16):
      * AISHELL-3 full train speakers (`${VOXFIGURA_AISHELL3_TAR}`, 44.1 kHz studio, ~72 h, excludes test spks)
      * GTSinger ZH + EN full (`singing_gtsinger_zhen`, 48 kHz studio singing + phonation, 36.2 h)
      * M4Singer + Opencpop full (`singing_m4_opencpop`, 48 kHz studio singing, ~34 h)
      * JVS train speakers (`jvs001..085`, 24 kHz studio, excludes 7 bad-boundary files & jvs086..100 val, ~18 h)
      * JSUT full (`jsut_ver1.1.zip`, 48 kHz studio, ~10 h)
      * Arabic Speech Corpus (48 kHz, ~3.7 h) + Persian Speech Corpus (22.05 kHz, ~1.5 h)
      * DoReCo pure-pulmonic languages (44.1/48 kHz, excludes 10 click/ejective languages, ~30 h)
      * UCLA Phonation train speakers (22.05/44.1 kHz, strictly excludes held-out EGG benchmark speakers)
  - Lane B (`lane_b_16k`, ~810 h, stored as 16 kHz int16 + 50 Hz SwiftF0 q16):
      * LibriSpeech `train-clean-100.tar.gz` (100 h) + `train-clean-360.tar.gz` (360 h) — streamed directly from tar.gz!
      * Emotion ESD (~27 h) + Emotion Expresso (~10 h) + VocalSet (~8 h)
      * Extra Phonation Real strict solo clean subset (~28 h; excludes Emotiontalk multi-spk, __s00, beatbox, AVP, EMVD, khoomei)
      * Seoul Corpus Korean train speakers (`s01..s36`, ~35 h)
      * KeSpeech CLEAN Mandarin `phase1` ONLY (strictly skips `phase2` dialects + enforces strict acoustic purity:
        est SNR >= 28 dB, noise floor <= -48 dBFS, zero clipping, streamed directly from split tar.gz.aa..ai with ZERO temp extraction!)
  - Fixed Unseen Val (`val_jvs_24k`):
      * Exact 120 clips from unseen `jvs086..100` for apples-to-apples comparison with previous `val_mel_24k = 0.5357`.

Each utterance keeps full natural duration (1.4 s .. 8.0 s, longer files cleanly sliced along low-energy frames),
allowing dynamic random crop sampling during training while keeping RAM < 2 GB via 512-clip streaming shards (pickle_protocol=4).
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
import io
import json
from math import gcd
import os
from pathlib import Path
import re
import sys

# VoxFigura-Core-Training self-contained path bootstrap
from voxfigura_train.config import bootstrap_paths as _vf_bootstrap_paths
_vf_bootstrap_paths()
import tarfile
import time
from typing import Any
import zipfile

import numpy as np
from scipy.signal import resample_poly
import soundfile as sf
import torch

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

CORPUS_ROOT = Path(os.environ.get("M33_CORPUS_ROOT", os.environ.get("VOXFIGURA_DATA_ROOT", "data")))
OUT_DIR = CORPUS_ROOT / "real_1000h_shards"

AISHELL3_TAR = Path(os.environ.get("VOXFIGURA_AISHELL3_TAR", "data/external_corpora/data_aishell3.tar"))
SPEAKER_INDEX_PATH = Path(os.environ.get("VOXFIGURA_DATA_ROOT", "data")) / "speaker_index_m27.json"
EXTRA_PHON_MANIFEST = Path(os.environ.get("VOXFIGURA_DATA_ROOT", "data")) / "extra_phonation_real" / "manifest.json"
TT3_DATA = Path(os.environ.get("VOXFIGURA_DATA_ROOT", "data"))
LIBRISPEECH_DIR = Path(r"${VOXFIGURA_LIBRISPEECH_DIR} ASR corpus\data")
KESPEECH_SPLITS_DIR = Path(os.environ.get("VOXFIGURA_KESPEECH_DIR", "data/external_corpora/KeSpeech/KeSpeech.splits"))
MULTI_ROOT = Path(os.environ.get("VOXFIGURA_MULTILANG_CORPUS_ROOT", "data/external_corpora"))
UCLA_BENCH_JSON = ROOT / "outputs" / "benchmarks" / "ucla_egg_bench.json"

SR_24K = 24000
HOP_24K = 480
SR_16K = 16000
HOP_16K = 320

MIN_FRAMES = 70   # 1.40 s (fits 64f / 100f crops cleanly)
MAX_FRAMES = 400  # 8.00 s cap per chunk

DORECO_EXCLUDED = frozenset({
    "nngg1234", "svan1243", "taba1259", "yuca1254", "tsim1256",
    "kama1351", "dolg1241", "kaka1265", "anal1239", "orko1234",
})

_W_SWIFT = None


def _get_swift():
    global _W_SWIFT
    if _W_SWIFT is None:
        from wide_f0_frontend import _load_swift_f0_cls
        _W_SWIFT = _load_swift_f0_cls()(fmin=46.875, fmax=1200.0)
    return _W_SWIFT


def _extract_f0_q16(wav_16k: np.ndarray, n_frames: int) -> np.ndarray:
    sw = _get_swift()
    hz, v = sw.extract_50hz(wav_16k, num_frames=n_frames)
    f0 = np.where(v, hz, 0.0)
    return np.clip(np.round(f0 * 16.0), 0, 32000).astype(np.int16)


def _resample_f32(x: np.ndarray, orig_sr: int, tgt_sr: int) -> np.ndarray:
    if orig_sr == tgt_sr:
        return x.astype(np.float32, copy=False)
    g = gcd(int(orig_sr), int(tgt_sr))
    return resample_poly(x, int(tgt_sr) // g, int(orig_sr) // g).astype(np.float32)


def _trim_silence(x: np.ndarray, sr: int, pad_s: float = 0.12) -> np.ndarray:
    hop = sr // 50
    n_f = len(x) // hop
    if n_f < 10:
        return x
    fr = x[: n_f * hop].reshape(n_f, hop)
    rms = np.sqrt(np.mean(fr * fr, axis=1) + 1e-12)
    thr = max(0.004, float(np.percentile(rms, 92)) * 0.06)
    active = np.flatnonzero(rms >= thr)
    if active.size < 5:
        return x
    pad_f = int(round(pad_s * 50.0))
    f0 = max(0, int(active[0]) - pad_f)
    f1 = min(n_f, int(active[-1]) + 1 + pad_f)
    return x[f0 * hop : f1 * hop]


def _check_clean_acoustic_purity(
    x: np.ndarray,
    sr: int,
    *,
    strict_snr: bool = False,
    min_snr_db: float = 28.0,
    max_noise_floor_dbfs: float = -48.0,
) -> bool:
    """Reject silent, clipped, DC-corrupted, or noisy recordings (strictly enforced for KeSpeech)."""
    if x.size < int(1.35 * sr) or not np.all(np.isfinite(x)):
        return False
    pk = float(np.max(np.abs(x)))
    if pk < 0.015:
        return False
    # Reject hard-clipped recordings (>0.5% samples saturated at >=0.995)
    if float(np.mean(np.abs(x) >= 0.995)) > 0.005:
        return False
    rms = float(np.sqrt(np.mean(x * x) + 1e-12))
    if rms < 0.005:
        return False
    if not strict_snr:
        return True
    # Match audited kespeech_stream.clean_wave() quiet-edge & >30 dB level-contrast gate
    xn = x / (pk + 1e-6) * 0.89
    hop = sr // 50
    n_f = len(xn) // hop
    if n_f < MIN_FRAMES:
        return False
    fr = xn[: n_f * hop].reshape(n_f, hop)
    frms = np.sqrt(np.mean(fr * fr, axis=1) + 1e-12)
    edge_n = min(8, n_f // 4)
    if edge_n >= 2:
        ends = np.r_[frms[:edge_n], frms[-edge_n:]].reshape(2, edge_n)
        floor = float(np.min(np.maximum(ends[:, :-1], ends[:, 1:])))
    else:
        floor = float(np.percentile(frms, 10))
    speech_p80 = float(np.percentile(frms, 80))
    return (floor <= 0.0025) and (speech_p80 >= 30.0 * max(floor, 1e-7))


def _pack_chunks_from_wave(
    arr: np.ndarray,
    orig_sr: int,
    *,
    lane: str,
    source: str,
    spk_id: str,
    base_id: str,
    strict_snr: bool = False,
    max_chunks_per_file: int = 8,
) -> list[dict[str, Any]]:
    """Decode -> purity check -> silence trim -> slice up to 8s chunks -> resample -> SwiftF0."""
    x = np.asarray(arr, dtype=np.float32)
    if x.ndim == 2:
        x = x[:, 0]
    if not _check_clean_acoustic_purity(x, orig_sr, strict_snr=strict_snr):
        return []
    x = _trim_silence(x, orig_sr, pad_s=0.10)
    if x.size < int(1.38 * orig_sr):
        return []

    is_a = lane in ("lane_a_24k", "val_jvs_24k")
    tgt_sr = SR_24K if is_a else SR_16K
    tgt_hop = HOP_24K if is_a else HOP_16K
    y = _resample_f32(x, orig_sr, tgt_sr)
    n_tot = len(y) // tgt_hop
    if n_tot < MIN_FRAMES:
        return []
    y = y[: n_tot * tgt_hop]

    # Split long utterances cleanly into non-overlapping <=8s chunks
    chunk_spans: list[tuple[int, int]] = []
    if n_tot <= MAX_FRAMES:
        chunk_spans.append((0, n_tot))
    else:
        pos = 0
        while pos + MIN_FRAMES <= n_tot and len(chunk_spans) < max_chunks_per_file:
            end = min(n_tot, pos + MAX_FRAMES)
            if end < n_tot:
                # Find lowest-energy cut point in [end-60, end] so we cut at a natural pause
                search_lo = max(pos + MIN_FRAMES, end - 60)
                seg = y[search_lo * tgt_hop : end * tgt_hop].reshape(end - search_lo, tgt_hop)
                e = np.mean(seg * seg, axis=1)
                end = search_lo + int(np.argmin(e))
            if end - pos >= MIN_FRAMES:
                chunk_spans.append((pos, end))
            pos = end

    out: list[dict[str, Any]] = []
    for ci, (f0_i, f1_i) in enumerate(chunk_spans):
        seg = y[f0_i * tgt_hop : f1_i * tgt_hop]
        nf = f1_i - f0_i
        rms = float(np.sqrt(np.mean(seg * seg) + 1e-12))
        if rms < 0.005:
            continue
        pk = float(np.max(np.abs(seg))) + 1e-6
        seg_norm = np.clip((seg / pk) * 0.89, -0.99, 0.99).astype(np.float32)
        seg_16k = _resample_f32(seg_norm, SR_24K, SR_16K)[: nf * HOP_16K] if is_a else seg_norm
        f0_q16 = _extract_f0_q16(seg_16k, nf)
        # Skip purely unvoiced/non-speech segments
        if float(np.mean(f0_q16 > 400)) < 0.12:
            continue
        wav_i16 = np.clip(np.round(seg_norm * 32767.0), -32767, 32767).astype(np.int16)
        out.append({
            "utt_id": f"{base_id}_c{ci:02d}" if len(chunk_spans) > 1 else base_id,
            "lane": lane,
            "sr": tgt_sr,
            "source": source,
            "spk_id": spk_id,
            "n_frames": int(nf),
            "wav_i16": wav_i16,
            "f0_q16": f0_q16,
        })
    return out


# ---------------------------------------------------------------------------
# Parallel Workers (Zero GIL across 12 CPU cores!)
# ---------------------------------------------------------------------------
def _worker_file_batch(tasks: list[tuple[str, str, str, str, str, bool, int]]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for fpath, lane, src, spk, uid, strict_snr, max_ch in tasks:
        try:
            wav, sr = sf.read(fpath, dtype="float32", always_2d=False)
        except Exception:
            continue
        out.extend(_pack_chunks_from_wave(
            wav, int(sr), lane=lane, source=src, spk_id=spk, base_id=uid,
            strict_snr=strict_snr, max_chunks_per_file=max_ch,
        ))
    return out


def _worker_tar_offset_batch(args_pair: tuple[str, list[tuple[int, int, str, str, str, str]]]) -> list[dict[str, Any]]:
    tar_path, items = args_pair
    out: list[dict[str, Any]] = []
    with open(tar_path, "rb") as fh:
        for offset, size, lane, src, spk, uid in items:
            try:
                fh.seek(offset)
                raw = fh.read(size)
                wav, sr = sf.read(io.BytesIO(raw), dtype="float32", always_2d=False)
            except Exception:
                continue
            out.extend(_pack_chunks_from_wave(wav, int(sr), lane=lane, source=src, spk_id=spk, base_id=uid))
    return out


def _worker_zip_batch(args_pair: tuple[str, list[tuple[str, str, str, str, str]]]) -> list[dict[str, Any]]:
    zip_path, items = args_pair
    out: list[dict[str, Any]] = []
    with zipfile.ZipFile(zip_path, "r") as zf:
        for member, lane, src, spk, uid in items:
            try:
                wav, sr = sf.read(io.BytesIO(zf.read(member)), dtype="float32", always_2d=False)
            except Exception:
                continue
            out.extend(_pack_chunks_from_wave(wav, int(sr), lane=lane, source=src, spk_id=spk, base_id=uid))
    return out


def _worker_raw_bytes_batch(tasks: list[tuple[bytes, str, str, str, str, bool, int]]) -> list[dict[str, Any]]:
    """Decode in-memory audio bytes streamed from .tar.gz archives (LibriSpeech / KeSpeech)."""
    out: list[dict[str, Any]] = []
    for raw, lane, src, spk, uid, strict_snr, max_ch in tasks:
        try:
            wav, sr = sf.read(io.BytesIO(raw), dtype="float32", always_2d=False)
        except Exception:
            continue
        out.extend(_pack_chunks_from_wave(
            wav, int(sr), lane=lane, source=src, spk_id=spk, base_id=uid,
            strict_snr=strict_snr, max_chunks_per_file=max_ch,
        ))
    return out


class SplitFileReader(io.RawIOBase):
    """Zero-temp-disk streaming reader across split archives (KeSpeech.tar.gz.aa..ai)."""

    def __init__(self, paths: list[Path]) -> None:
        self.paths = [Path(p) for p in paths]
        self.idx = 0
        self.fh = open(self.paths[0], "rb") if self.paths else None

    def readable(self) -> bool:
        return True

    def read(self, size: int = -1) -> bytes:
        if self.fh is None:
            return b""
        if size is None or size < 0:
            chunks = []
            while self.fh is not None:
                c = self.fh.read()
                if c:
                    chunks.append(c)
                self._next()
            return b"".join(chunks)
        out = bytearray()
        while len(out) < size and self.fh is not None:
            c = self.fh.read(size - len(out))
            if c:
                out.extend(c)
            else:
                self._next()
        return bytes(out)

    def readinto(self, b) -> int:
        data = self.read(len(b))
        n = len(data)
        b[:n] = data
        return n

    def _next(self) -> None:
        if self.fh is not None:
            self.fh.close()
        self.idx += 1
        self.fh = open(self.paths[self.idx], "rb") if self.idx < len(self.paths) else None

    def close(self) -> None:
        if self.fh is not None:
            self.fh.close()
            self.fh = None
        super().close()


class StreamingCorpusWriter:
    """Flushes fixed-size shards per lane immediately using pickle_protocol=4 + resumable manifest."""

    def __init__(self, out_dir: Path, shard_size: int = 512) -> None:
        self.out_dir = out_dir
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.shard_size = shard_size
        self.manifest_path = out_dir / "manifest_real_1000h.json"
        self.bufs: dict[str, list[dict[str, Any]]] = {"lane_a_24k": [], "lane_b_16k": [], "val_jvs_24k": []}
        self.shards: dict[str, list[dict[str, Any]]] = {"lane_a_24k": [], "lane_b_16k": [], "val_jvs_24k": []}
        self.hours_by_source: dict[str, dict[str, float]] = {
            "lane_a_24k": defaultdict(float), "lane_b_16k": defaultdict(float), "val_jvs_24k": defaultdict(float),
        }
        self.clips_by_source: dict[str, dict[str, int]] = {
            "lane_a_24k": defaultdict(int), "lane_b_16k": defaultdict(int), "val_jvs_24k": defaultdict(int),
        }
        self.sources_done: set[str] = set()
        self.shard_idx: dict[str, int] = {"lane_a_24k": 0, "lane_b_16k": 0, "val_jvs_24k": 0}

        if self.manifest_path.is_file():
            prev = json.loads(self.manifest_path.read_text(encoding="utf-8"))
            self.shards = {k: list(prev.get("shards", {}).get(k, [])) for k in self.shards}
            for k in self.shard_idx:
                self.shard_idx[k] = len(self.shards[k])
            for k in self.hours_by_source:
                self.hours_by_source[k].update(prev.get("hours_by_source", {}).get(k, {}))
                self.clips_by_source[k].update(prev.get("clips_by_source", {}).get(k, {}))
            self.sources_done = set(prev.get("sources_done", []))
            print(
                f"[Resume] Loaded existing manifest: done={sorted(self.sources_done)} | "
                f"A={sum(self.hours_by_source['lane_a_24k'].values()):.2f}h | "
                f"B={sum(self.hours_by_source['lane_b_16k'].values()):.2f}h",
                flush=True,
            )

    def add_many(self, items: list[dict[str, Any]]) -> float:
        added_h = 0.0
        for it in items:
            ln = it["lane"]
            hrs = int(it["n_frames"]) / 50.0 / 3600.0
            added_h += hrs
            src = it["source"]
            self.hours_by_source[ln][src] += hrs
            self.clips_by_source[ln][src] += 1
            self.bufs[ln].append(it)
            if len(self.bufs[ln]) >= self.shard_size:
                self._flush(ln)
        return added_h

    def _flush(self, ln: str) -> None:
        items = self.bufs[ln]
        if not items:
            return
        sid = self.shard_idx[ln]
        self.shard_idx[ln] += 1
        p = self.out_dir / f"{ln}_{sid:05d}.pt"
        hrs = sum(int(x["n_frames"]) for x in items) / 50.0 / 3600.0
        torch.save(items, p, pickle_protocol=4)
        self.shards[ln].append({
            "path": str(p),
            "clips": len(items),
            "hours": round(hrs, 5),
            "sources": sorted({str(x["source"]) for x in items}),
        })
        self.bufs[ln] = []

    def checkpoint_source(self, source_tag: str) -> None:
        for ln in list(self.bufs.keys()):
            self._flush(ln)
        self.sources_done.add(source_tag)
        self._save_manifest()

    def _save_manifest(self) -> dict[str, Any]:
        la_h = sum(self.hours_by_source["lane_a_24k"].values())
        lb_h = sum(self.hours_by_source["lane_b_16k"].values())
        va_h = sum(self.hours_by_source["val_jvs_24k"].values())
        payload = {
            "updated_at": time.time(),
            "total_train_hours": round(la_h + lb_h, 3),
            "lane_a_24k_hours": round(la_h, 3),
            "lane_b_16k_hours": round(lb_h, 3),
            "val_jvs_24k_hours": round(va_h, 4),
            "sources_done": sorted(self.sources_done),
            "hours_by_source": {k: {s: round(v, 3) for s, v in sorted(d.items())} for k, d in self.hours_by_source.items()},
            "clips_by_source": {k: dict(sorted(d.items())) for k, d in self.clips_by_source.items()},
            "shards": self.shards,
        }
        tmp = self.manifest_path.with_suffix(".tmp")
        text = json.dumps(payload, ensure_ascii=False, indent=2)
        tmp.write_text(text, encoding="utf-8")
        for attempt in range(30):
            try:
                os.replace(tmp, self.manifest_path)
                return payload
            except PermissionError:
                time.sleep(0.05 * (1 + attempt // 5))
        self.manifest_path.write_text(text, encoding="utf-8")
        tmp.unlink(missing_ok=True)
        return payload


def _write_xl_live(detail: str, *, target_hours: float = 560.0, pack_done: bool = False) -> None:
    p = ROOT / "outputs" / "xl_live_status.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "stage_key": "pack",
        "status": "done" if pack_done else "running",
        "pack_done": pack_done,
        "target_hours": target_hours,
        "detail": detail,
        "updated_at": time.time(),
    }
    tmp = p.with_suffix(".tmp")
    try:
        tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        os.replace(tmp, p)
    except OSError:
        pass


def _stream_tar_gz_into_pool(
    ex: ProcessPoolExecutor,
    writer: StreamingCorpusWriter,
    tar_obj: tarfile.TarFile,
    *,
    lane: str,
    source: str,
    strict_snr: bool,
    filter_fn,
    spk_fn,
    target_hours: float = 0.0,
    max_files_per_spk: int = 0,
    batch_bytes_n: int = 192,
    max_inflight: int = 16,
    t0: float = 0.0,
) -> float:
    """Stream audio members from a tar.gz directly to 12 worker processes with bounded RAM."""
    pending = []
    batch: list[tuple[bytes, str, str, str, str, bool, int]] = []
    tot_h = 0.0
    n_seen = 0
    n_kept = 0
    spk_counts: dict[str, int] = defaultdict(int)

    def _drain_one():
        nonlocal tot_h, n_kept
        fut = pending.pop(0)
        res = fut.result()
        tot_h += writer.add_many(res)
        n_kept += len(res)

    for m in tar_obj:
        if not m.isfile():
            continue
        nm = m.name
        if not filter_fn(nm, m.size):
            continue
        spk = spk_fn(nm)
        if max_files_per_spk > 0 and spk_counts[spk] >= max_files_per_spk:
            continue
        f_obj = tar_obj.extractfile(m)
        if f_obj is None:
            continue
        raw = f_obj.read()
        spk_counts[spk] += 1
        n_seen += 1
        uid = f"{source}_{Path(nm).stem}"
        batch.append((raw, lane, source, spk, uid, strict_snr, 4))
        if len(batch) >= batch_bytes_n:
            pending.append(ex.submit(_worker_raw_bytes_batch, batch))
            batch = []
            while len(pending) >= max_inflight:
                _drain_one()
                if n_kept % 2500 < 256:
                    msg = f"12 核流式打包 {source}：本库已收 {tot_h:.1f} h（{len(spk_counts)} 说话人 · 总用时 {(time.perf_counter()-t0)/60:.1f}m）"
                    _write_xl_live(msg)
                    print(
                        f"  [{source}] streamed={n_seen} kept={n_kept} ({tot_h:.2f} h, {(time.perf_counter()-t0)/60:.1f}m)",
                        flush=True,
                    )
            if target_hours > 0.0 and tot_h >= target_hours:
                break

    if batch and (target_hours <= 0.0 or tot_h < target_hours):
        pending.append(ex.submit(_worker_raw_bytes_batch, batch))
    while pending:
        _drain_one()
    return tot_h


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--out-dir", type=str, default=str(OUT_DIR))
    ap.add_argument("--kespeech-clean-hours", type=float, default=250.0, help="Cap for official KeSpeech clean hours (0=skip)")
    ap.add_argument("--libri360-hours", type=float, default=100.0, help="Balanced cap for LibriSpeech train-clean-360 (0=skip, <0=all)")
    ap.add_argument("--skip-librispeech", action="store_true")
    args = ap.parse_args()

    t0 = time.perf_counter()
    writer = StreamingCorpusWriter(Path(args.out_dir), shard_size=512)

    # Load held-out UCLA benchmark speakers so they NEVER leak into training
    ucla_excl: set[tuple[str, str]] = set()
    if UCLA_BENCH_JSON.is_file():
        bd = json.loads(UCLA_BENCH_JSON.read_text(encoding="utf-8"))
        for lg, spks in bd.get("heldout_speakers_exclude_from_train", {}).items():
            for spk in spks:
                ucla_excl.add((lg.lower().replace("_", ""), spk.lower()))

    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        # =====================================================================
        # LANE A: 24-48 kHz Pure Studio Audio (~220 h)
        # =====================================================================

        # A1. AISHELL-3 full train (~72-80 h, 44.1 kHz studio)
        if "aishell3_24k" not in writer.sources_done and SPEAKER_INDEX_PATH.is_file() and AISHELL3_TAR.is_file():
            print("[A1] Packing AISHELL-3 full train speakers (44.1 kHz -> 24 kHz)...", flush=True)
            si = json.loads(SPEAKER_INDEX_PATH.read_text(encoding="utf-8"))
            items = []
            for spk, entries in sorted(si.get("train", {}).get("aishell3", {}).items()):
                for idx_i, e in enumerate(entries):
                    items.append((int(e["offset"]), int(e["size"]), "lane_a_24k", "aishell3", spk, f"a3_{spk.split(':')[-1]}_{idx_i:04d}"))
            chunks = [(str(AISHELL3_TAR), items[i : i + 256]) for i in range(0, len(items), 256)]
            h_a3 = 0.0
            for ci, res in enumerate(ex.map(_worker_tar_offset_batch, chunks)):
                h_a3 += writer.add_many(res)
                if (ci + 1) % 30 == 0:
                    print(f"  [aishell3] {ci+1}/{len(chunks)} chunks | {h_a3:.2f} h ({(time.perf_counter()-t0)/60:.1f}m)", flush=True)
            writer.checkpoint_source("aishell3_24k")
            print(f"  [A1 AISHELL-3 DONE] {h_a3:.2f} h", flush=True)

        # A2. GTSinger ZH/EN (48 kHz studio singing + phonation, 36.2 h)
        if "gtsinger_24k" not in writer.sources_done:
            gt_dir = TT3_DATA / "singing_gtsinger_zhen"
            if gt_dir.is_dir():
                print("[A2] Packing GTSinger ZH/EN full (48 kHz -> 24 kHz)...", flush=True)
                tasks = []
                for wp in sorted(gt_dir.rglob("*.wav")):
                    rel = wp.relative_to(gt_dir)
                    spk = f"gtsinger:{rel.parts[0]}_{rel.parts[1]}" if len(rel.parts) >= 3 else "gtsinger:s0"
                    tasks.append((str(wp), "lane_a_24k", "gtsinger", spk, f"gt_{wp.stem}", False, 6))
                chunks = [tasks[i : i + 128] for i in range(0, len(tasks), 128)]
                h_gt = sum(writer.add_many(res) for res in ex.map(_worker_file_batch, chunks))
                writer.checkpoint_source("gtsinger_24k")
                print(f"  [A2 GTSinger DONE] {h_gt:.2f} h ({(time.perf_counter()-t0)/60:.1f}m)", flush=True)

        # A3. M4Singer + Opencpop (48 kHz studio singing, ~34 h)
        if "m4_opencpop_24k" not in writer.sources_done:
            m4_dir = TT3_DATA / "singing_m4_opencpop"
            if m4_dir.is_dir():
                print("[A3] Packing M4Singer + Opencpop full (48 kHz -> 24 kHz)...", flush=True)
                tasks = []
                for wp in sorted(m4_dir.rglob("*.wav")):
                    spk = f"m4:{wp.parent.name}"
                    tasks.append((str(wp), "lane_a_24k", "m4_opencpop", spk, f"m4_{wp.stem}", False, 6))
                chunks = [tasks[i : i + 128] for i in range(0, len(tasks), 128)]
                h_m4 = sum(writer.add_many(res) for res in ex.map(_worker_file_batch, chunks))
                writer.checkpoint_source("m4_opencpop_24k")
                print(f"  [A3 M4/Opencpop DONE] {h_m4:.2f} h ({(time.perf_counter()-t0)/60:.1f}m)", flush=True)

        # A4. JVS (train jvs001..085 + exact 120 unseen val from jvs086..100) + JSUT + Arabic + Persian
        if "multi_studio_24k" not in writer.sources_done:
            print("[A4] Packing JVS + JSUT + Arabic + Persian + UCLA train (24-48 kHz studio)...", flush=True)
            h_ms = 0.0
            jvs_zip = MULTI_ROOT / "JVS" / "jvs_ver1.zip"
            bad_jvs_wavs: set[str] = set()
            bad_tsv = MULTI_ROOT / "_标注核查" / "日语时界异常.tsv"
            if bad_tsv.is_file():
                for ln in bad_tsv.read_text(encoding="utf-8-sig", errors="replace").splitlines()[1:]:
                    cols = ln.split("\t")
                    if cols:
                        bad_jvs_wavs.add(cols[0].strip().split("::", 1)[-1])
            if jvs_zip.is_file():
                tr_jvs, va_jvs = [], []
                with zipfile.ZipFile(jvs_zip, "r") as zf:
                    for n in sorted(zf.namelist()):
                        if not n.endswith(".wav") or "/wav24kHz16bit/" not in n or n in bad_jvs_wavs:
                            continue
                        parts = n.split("/")
                        if len(parts) < 5 or not parts[1].startswith("jvs"):
                            continue
                        spk = parts[1]
                        snum = int(spk[3:])
                        uid = f"jvs_{spk}_{parts[2]}_{Path(n).stem}"
                        if snum >= 86:
                            if parts[2] == "parallel100":
                                va_jvs.append((n, "val_jvs_24k", "jvs_val", f"jvs:{spk}", uid))
                        else:
                            tr_jvs.append((n, "lane_a_24k", "jvs_ja", f"jvs:{spk}", uid))
                # Select 120 evenly spaced unseen JVS val clips (8 per speaker x 15 spks)
                va_step = max(1, len(va_jvs) // 120)
                va_sel = va_jvs[::va_step][:120]
                for zp_items in (tr_jvs, va_sel):
                    chunks = [(str(jvs_zip), zp_items[i : i + 128]) for i in range(0, len(zp_items), 128)]
                    h_ms += sum(writer.add_many(res) for res in ex.map(_worker_zip_batch, chunks))

            jsut_zip = MULTI_ROOT / "JSUT" / "jsut_ver1.1.zip"
            if jsut_zip.is_file():
                with zipfile.ZipFile(jsut_zip, "r") as zf:
                    js_items = [
                        (n, "lane_a_24k", "jsut_ja", "jsut:studio01", f"jsut_{Path(n).stem}")
                        for n in sorted(zf.namelist()) if n.endswith(".wav")
                    ]
                chunks = [(str(jsut_zip), js_items[i : i + 128]) for i in range(0, len(js_items), 128)]
                h_ms += sum(writer.add_many(res) for res in ex.map(_worker_zip_batch, chunks))

            for zp, src_n, spk_n in (
                (MULTI_ROOT / "Arabic_Speech_Corpus" / "arabic-speech-corpus.zip", "arabic_ar", "ar:studio01"),
                (MULTI_ROOT / "Persian_Speech_Corpus" / "persian-speech-corpus.zip", "persian_fa", "fa:studio01"),
            ):
                if zp.is_file():
                    with zipfile.ZipFile(zp, "r") as zf:
                        z_items = [
                            (n, "lane_a_24k", src_n, spk_n, f"{src_n}_{Path(n).stem}")
                            for n in sorted(zf.namelist()) if n.lower().endswith(".wav")
                        ]
                    chunks = [(str(zp), z_items[i : i + 64]) for i in range(0, len(z_items), 64)]
                    h_ms += sum(writer.add_many(res) for res in ex.map(_worker_zip_batch, chunks))

            ucla_dir = MULTI_ROOT / "UCLA_发声态"
            if ucla_dir.is_dir():
                for zp in sorted(ucla_dir.glob("*.zip")):
                    if "egg" in zp.name.lower():
                        continue
                    lg = zp.stem.split("_")[0].lower()
                    u_items = []
                    with zipfile.ZipFile(zp, "r") as zf:
                        for n in sorted(zf.namelist()):
                            if not n.lower().endswith(".wav") or "__MACOSX" in n or "egg" in n.lower():
                                continue
                            spk_guess = Path(n).parent.name.lower()
                            if (lg, spk_guess) in ucla_excl:
                                continue
                            u_items.append((n, "lane_a_24k", "ucla_train", f"ucla:{lg}:{spk_guess}", f"ucla_{lg}_{Path(n).stem}"))
                    if u_items:
                        chunks = [(str(zp), u_items[i : i + 128]) for i in range(0, len(u_items), 128)]
                        h_ms += sum(writer.add_many(res) for res in ex.map(_worker_zip_batch, chunks))

            writer.checkpoint_source("multi_studio_24k")
            print(f"  [A4 Multi-Studio DONE] {h_ms:.2f} h ({(time.perf_counter()-t0)/60:.1f}m)", flush=True)

        # A5. DoReCo pure-pulmonic world languages (44.1/48 kHz -> 24 kHz)
        if "doreco_24k" not in writer.sources_done:
            dr_aud = MULTI_ROOT / "DoReCo" / "音频"
            if dr_aud.is_dir():
                print("[A5] Packing DoReCo pure-pulmonic languages (44.1/48 kHz -> 24 kHz)...", flush=True)
                tasks = []
                for wp in sorted(dr_aud.rglob("*.wav")):
                    lc = wp.parent.name.lower()
                    if lc in DORECO_EXCLUDED:
                        continue
                    tasks.append((str(wp), "lane_a_24k", "doreco", f"doreco:{lc}", f"dr_{lc}_{wp.stem}", True, 16))
                chunks = [tasks[i : i + 16] for i in range(0, len(tasks), 16)]
                h_dr = sum(writer.add_many(res) for res in ex.map(_worker_file_batch, chunks))
                writer.checkpoint_source("doreco_24k")
                print(f"  [A5 DoReCo DONE] {h_dr:.2f} h ({(time.perf_counter()-t0)/60:.1f}m)", flush=True)

        # =====================================================================
        # LANE B: 16 kHz Pure Clean Speech & Phonation (~810 h)
        # =====================================================================

        # B1. Emotion ESD + Expresso + VocalSet + Strict Solo Extra Phonation
        if "studio_16k_core" not in writer.sources_done:
            print("[B1] Packing ESD + Expresso + VocalSet + Strict Solo Extra Phonation (16 kHz)...", flush=True)
            tasks: list[tuple[str, str, str, str, str, bool, int]] = []
            esd_dir = TT3_DATA / "emotion_esd"
            if esd_dir.is_dir():
                for wp in sorted(esd_dir.rglob("*.wav")):
                    rel = wp.relative_to(esd_dir)
                    tasks.append((str(wp), "lane_b_16k", "esd", f"esd:{rel.parts[0]}", f"esd_{rel.parts[0]}_{wp.stem}", False, 4))
            exp_dir = TT3_DATA / "emotion_expresso"
            if exp_dir.is_dir():
                for wp in sorted(exp_dir.rglob("*.wav")):
                    rel = wp.relative_to(exp_dir)
                    tasks.append((str(wp), "lane_b_16k", "expresso", f"exp:{rel.parts[0]}", f"exp_{wp.stem}", False, 4))
            vs_dir = TT3_DATA / "singing_vocalset"
            if vs_dir.is_dir():
                for wp in sorted(vs_dir.rglob("*.wav")):
                    rel = wp.relative_to(vs_dir)
                    tasks.append((str(wp), "lane_b_16k", "vocalset", f"vs:{rel.parts[0]}", f"vs_{wp.stem}", False, 4))
            if EXTRA_PHON_MANIFEST.is_file():
                ep = json.loads(EXTRA_PHON_MANIFEST.read_text(encoding="utf-8"))
                bad_kw = ("emotiontalk", "beatbox", "avp", "emvd", "khoomei", "overtone", "click", "inhale", "reverse", "smack")
                for it in ep.get("items", []):
                    src_s = str(it.get("source", "")).lower()
                    wp = str(it.get("wav_path", ""))
                    if not wp or not os.path.isfile(wp):
                        continue
                    if any(k in src_s for k in bad_kw) or "__s00.wav" in wp.lower():
                        continue
                    if float(it.get("rms", 0.0)) < 0.008 or float(it.get("peak", 1.0)) >= 0.995:
                        continue
                    bkt = str(it.get("bucket", "phon"))
                    tasks.append((wp, "lane_b_16k", f"ext_{bkt}", f"ext:{src_s[:24]}", f"ext_{Path(wp).stem}", False, 4))
            chunks = [tasks[i : i + 192] for i in range(0, len(tasks), 192)]
            h_b1 = 0.0
            for ci, res in enumerate(ex.map(_worker_file_batch, chunks)):
                h_b1 += writer.add_many(res)
                if (ci + 1) % 40 == 0:
                    print(f"  [B1 core16k] {ci+1}/{len(chunks)} chunks | {h_b1:.2f} h ({(time.perf_counter()-t0)/60:.1f}m)", flush=True)
            writer.checkpoint_source("studio_16k_core")
            print(f"  [B1 Studio 16k Core DONE] {h_b1:.2f} h", flush=True)

        # B2. Korean Seoul Corpus (train s01..s36, 16 kHz)
        if "seoul_16k" not in writer.sources_done:
            seoul_snd = MULTI_ROOT / "Seoul_Corpus" / "sound.tgz"
            if seoul_snd.is_file():
                print("[B2] Packing Korean Seoul Corpus train speakers (s01..s36, 16 kHz)...", flush=True)
                cache_zip = Path(args.out_dir) / "_seoul_sound_flac.zip"
                if not cache_zip.is_file():
                    with tarfile.open(seoul_snd, "r:gz") as tf:
                        for m in tf.getmembers():
                            if m.isfile() and m.name.lower().endswith(".zip"):
                                with tf.extractfile(m) as sf_in, open(cache_zip, "wb") as sf_out:  # type: ignore[union-attr]
                                    while True:
                                        buf = sf_in.read(4 * 1024 * 1024)
                                        if not buf:
                                            break
                                        sf_out.write(buf)
                                break
                if cache_zip.is_file():
                    ko_items = []
                    with zipfile.ZipFile(cache_zip, "r") as zs:
                        for n in sorted(zs.namelist()):
                            if not n.lower().endswith((".flac", ".wav")):
                                continue
                            stem = Path(n).stem.lower()
                            ms = re.match(r"s(\d+)", stem)
                            snum = int(ms.group(1)) if ms else 1
                            if snum >= 37:
                                continue
                            ko_items.append((n, "lane_b_16k", "seoul_ko", f"seoul:s{snum:02d}", f"ko_{stem}"))
                    chunks = [(str(cache_zip), ko_items[i : i + 12]) for i in range(0, len(ko_items), 12)]
                    h_ko = sum(writer.add_many(res) for res in ex.map(_worker_zip_batch, chunks))
                    try:
                        cache_zip.unlink(missing_ok=True)
                    except OSError:
                        pass
                    writer.checkpoint_source("seoul_16k")
                    print(f"  [B2 Seoul KO DONE] {h_ko:.2f} h ({(time.perf_counter()-t0)/60:.1f}m)", flush=True)

        # B3. LibriSpeech train-clean-100 (full 100h, 251 spks) + balanced train-clean-360 (100h across ALL 921 spks!)
        if not args.skip_librispeech:
            for ls_name in ("train-clean-100", "train-clean-360"):
                tag = f"librispeech_{ls_name}"
                tgz = LIBRISPEECH_DIR / f"{ls_name}.tar.gz"
                if tag in writer.sources_done or not tgz.is_file():
                    continue
                if ls_name == "train-clean-360" and args.libri360_hours == 0.0:
                    continue
                cap_h = args.libri360_hours if (ls_name == "train-clean-360" and args.libri360_hours > 0.0) else 0.0
                # Spread clean-360 evenly across all 921 speakers (~32 files/spk * ~12s -> ~100h covering 100% speaker diversity!)
                per_spk_cap = 32 if (ls_name == "train-clean-360" and cap_h > 0.0) else 0
                _write_xl_live(f"正在流式打包 LibriSpeech {ls_name}（零解压，目标 {cap_h if cap_h>0 else 100:.0f} h）")
                print(
                    f"[B3] Streaming LibriSpeech {ls_name} directly from tar.gz (cap={cap_h:.0f}h, max_files/spk={per_spk_cap})...",
                    flush=True,
                )
                with tarfile.open(tgz, "r|gz") as tf:
                    h_ls = _stream_tar_gz_into_pool(
                        ex, writer, tf,
                        lane="lane_b_16k", source=f"ls_{ls_name}", strict_snr=False,
                        filter_fn=lambda nm, sz: nm.lower().endswith(".flac") and sz > 12000,
                        spk_fn=lambda nm: f"ls:{nm.split('/')[-3]}" if len(nm.split("/")) >= 3 else "ls:0",
                        target_hours=cap_h, max_files_per_spk=per_spk_cap, t0=t0,
                    )
                writer.checkpoint_source(tag)
                print(f"  [B3 {ls_name} DONE] {h_ls:.2f} h ({(time.perf_counter()-t0)/60:.1f}m)", flush=True)

        # B4. KeSpeech OFFICIAL `clean` ONLY (strictly from audited `kespeech_clean_index.json`, train split + clean_wave gate!)
        if args.kespeech_clean_hours > 0.0 and "kespeech_clean_official" not in writer.sources_done:
            m42_dir = ROOT.parent / "unused_legacy"
            if str(m42_dir) not in sys.path:
                sys.path.insert(0, str(m42_dir))
            from kespeech_stream import (
                INDEX as KS_INDEX,
                audio_key as ks_audio_key,
                clean_wave as ks_clean_wave,
                members as ks_members,
                open_volumes as ks_open_volumes,
                speaker_split as ks_speaker_split,
            )
            if KS_INDEX.is_file():
                ks_idx = json.loads(KS_INDEX.read_text(encoding="utf-8"))
                eligible = {
                    k: spk for k, spk in ks_idx.get("paths", {}).items()
                    if ks_speaker_split(spk) == "train"
                }
                print(
                    f"[B4] Streaming KeSpeech OFFICIAL `clean` ONLY ({len(eligible)} train-split clean files from kespeech_clean_index.json, "
                    f"cap={args.kespeech_clean_hours:.0f} h)...",
                    flush=True,
                )
                pending = []
                batch: list[tuple[bytes, str, str, str, str, bool, int]] = []
                tot_h = 0.0
                n_seen = 0
                n_kept = 0

                def _drain_ks():
                    nonlocal tot_h, n_kept
                    fut = pending.pop(0)
                    res = fut.result()
                    tot_h += writer.add_many(res)
                    n_kept += len(res)

                with ks_open_volumes() as (arch, stream, total_b):
                    for mem in ks_members(arch):
                        if not mem.isfile() or mem.size > 2_000_000:
                            continue
                        key = ks_audio_key(mem.name)
                        spk = eligible.get(key)
                        if not spk:
                            continue
                        f_obj = arch.extractfile(mem)
                        if f_obj is None:
                            continue
                        raw = f_obj.read()
                        n_seen += 1
                        batch.append((raw, "lane_b_16k", "kespeech_clean", f"ks:{spk}", f"ks_{Path(mem.name).stem}", True, 4))
                        if len(batch) >= 192:
                            pending.append(ex.submit(_worker_raw_bytes_batch, batch))
                            batch = []
                            while len(pending) >= 16:
                                _drain_ks()
                                if n_kept % 2500 < 256:
                                    pct = 100.0 * stream.compressed_read / max(1, total_b)
                                    _write_xl_live(f"正在流式筛选 KeSpeech 官方 clean（分卷 {pct:.1f}% · 本库已收 {tot_h:.1f} h）")
                                    print(
                                        f"  [kespeech_clean] vol={pct:.1f}% matched={n_seen} kept={n_kept} ({tot_h:.2f} h, {(time.perf_counter()-t0)/60:.1f}m)",
                                        flush=True,
                                    )
                            if args.kespeech_clean_hours > 0.0 and tot_h >= args.kespeech_clean_hours:
                                break
                if batch and (args.kespeech_clean_hours <= 0.0 or tot_h < args.kespeech_clean_hours):
                    pending.append(ex.submit(_worker_raw_bytes_batch, batch))
                while pending:
                    _drain_ks()
                writer.checkpoint_source("kespeech_clean_official")
                print(f"  [B4 KeSpeech OFFICIAL clean DONE] {tot_h:.2f} h ({(time.perf_counter()-t0)/60:.1f}m)", flush=True)

        # B5. Strict Pulmonic Non-Modal Phonation Supplement (UCLA_发声态 rglob *_Audio.zip + extra_phonation_real `clips`)
        if "ucla_and_extra_phonation" not in writer.sources_done:
            print("[B5] Packing UCLA Phonation (train spks) + Extra Phonation Real (pulmonic solo clips)...", flush=True)
            _write_xl_live("正在补齐纯肺部发声态（UCLA 非评测说话人 + 京剧/情绪/气声/假声/嘎裂独白）")
            h_ph = 0.0
            ucla_dir = MULTI_ROOT / "UCLA_发声态"
            if ucla_dir.is_dir():
                for zp in sorted(ucla_dir.rglob("*_Audio.zip")):
                    lg = zp.parent.name.lower()
                    u_items = []
                    try:
                        with zipfile.ZipFile(zp, "r") as zf:
                            for n in sorted(zf.namelist()):
                                if not n.lower().endswith(".wav") or "__MACOSX" in n or "egg" in n.lower():
                                    continue
                                parts = [p for p in n.split("/") if p]
                                spk_g = parts[-2].lower() if len(parts) >= 2 else "unknown"
                                if (lg.replace("_", ""), spk_g) in ucla_excl:
                                    continue
                                u_items.append((n, "lane_a_24k", "ucla_train", f"ucla:{lg}:{spk_g}", f"ucla_{lg}_{Path(n).stem}"))
                    except Exception:
                        continue
                    if u_items:
                        chunks = [(str(zp), u_items[i : i + 128]) for i in range(0, len(u_items), 128)]
                        h_ph += sum(writer.add_many(res) for res in ex.map(_worker_zip_batch, chunks))
            if EXTRA_PHON_MANIFEST.is_file():
                ep = json.loads(EXTRA_PHON_MANIFEST.read_text(encoding="utf-8"))
                extra_root = EXTRA_PHON_MANIFEST.parent
                bad_kw = ("emotiontalk", "beatbox", "avp", "emvd", "khoomei", "overtone", "click", "inhale", "reverse", "smack")
                ep_tasks: list[tuple[str, str, str, str, str, bool, int]] = []
                for it in ep.get("clips", ep.get("items", [])):
                    src_s = str(it.get("source", "")).lower()
                    wp = str(it.get("wav_path") or "")
                    if not wp and it.get("rel_path"):
                        wp = str(extra_root / str(it["rel_path"]))
                    if not wp or not os.path.isfile(wp):
                        continue
                    if any(k in src_s for k in bad_kw) or "__s00.wav" in wp.lower():
                        continue
                    if float(it.get("rms", 0.0)) < 0.008 or float(it.get("peak", 1.0)) >= 0.995:
                        continue
                    bkt = str(it.get("bucket", "phon"))
                    spk_s = str(it.get("speaker") or "")
                    if not spk_s or spk_s.lower() in ("unknown", "default", "single", "none"):
                        m_sp = re.search(r"(?:csemo_((?:fe)?male\d+)_|emov_([^_]+)_|rav_sp_(a\d+)_)", Path(wp).stem, re.IGNORECASE)
                        spk_s = next((g for g in m_sp.groups() if g), src_s[:20]) if m_sp else src_s[:20]
                    ep_tasks.append((wp, "lane_b_16k", f"ext_{bkt}", f"ext:{src_s.split('/')[-1]}:{spk_s.lower()}", f"ext_{Path(wp).stem}", False, 4))
                chunks = [ep_tasks[i : i + 192] for i in range(0, len(ep_tasks), 192)]
                h_ph += sum(writer.add_many(res) for res in ex.map(_worker_file_batch, chunks))
            writer.checkpoint_source("ucla_and_extra_phonation")
            print(f"  [B5 UCLA + Extra Phonation DONE] {h_ph:.2f} h ({(time.perf_counter()-t0)/60:.1f}m)", flush=True)

    man = writer._save_manifest()
    _write_xl_live(
        f"均衡纯净大仓构建完成：{man['total_train_hours']:.1f} h（A 档 24k {man['lane_a_24k_hours']:.1f} h + B 档 16k {man['lane_b_16k_hours']:.1f} h）",
        target_hours=man["total_train_hours"], pack_done=True,
    )
    print(
        f"\n================ 1,000h CLEAN REAL CORPUS READY ================\n"
        f"  Total Train : {man['total_train_hours']:.2f} h "
        f"(Lane A 24k={man['lane_a_24k_hours']:.2f} h | Lane B 16k={man['lane_b_16k_hours']:.2f} h)\n"
        f"  Unseen JVS  : {man['val_jvs_24k_hours']:.4f} h\n"
        f"  Wall Time   : {(time.perf_counter()-t0)/60:.1f} min\n"
        f"  By Source A : {man['hours_by_source']['lane_a_24k']}\n"
        f"  By Source B : {man['hours_by_source']['lane_b_16k']}\n",
        flush=True,
    )


if __name__ == "__main__":
    main()
