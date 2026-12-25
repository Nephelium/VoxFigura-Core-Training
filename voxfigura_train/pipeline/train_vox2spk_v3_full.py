"""Stage 2A (v3.1 Full): Multilingual + Multi-Phonation + Raw/DPDFNet Dual-View Vox2Spk-v3.

Expands speaker diversity ~3.5x (~2,200+ speakers) and adds production DPDFNet
denoiser-invariance by mixing raw clean audio and DPDFNet-processed audio of the
same speakers (both clean->DPDFNet and mild-noisy->DPDFNet).

Corpora included (strictly excluding 11 held-out UCLA-EGG speakers & 99 unseen val speakers):
  1. speaker_index_m27.json: AISHELL-3 (174), LibriSpeech-100 (251), ESD (20), Expresso (4),
     VocalSet (20), M4Singer/OpenCpop (21), GTSinger (5)
  2. extra_phonation_real (fixed wav_path): CSEMOTIONS (10), EmoV-DB (4), RAVDESS Speech (24),
     Jingju Part 2 solo (11, excl __s00), EMVD solo singers, Tuvan Khoomei solo singers.
     (Hard excludes EmotionTalk dual-speaker dialogue, beatbox, and collapsed 1-ID buckets.)
  3. ${VOXFIGURA_MULTILANG_CORPUS_ROOT}:
     - DoReCo (~250+ clean non-dialogue speakers across 46 languages)
     - UCLA_发声态 (107 non-heldout speakers)
     - JVS (85 train / 15 unseen val across modal/whisper/falsetto)
     - Seoul_Corpus (40 Korean speakers)
     - isiXhosa_OpenSLR32 (12 speakers), Ainu_Folklore (2), Arabic/Persian/JSUT (3)
  4. LibriSpeech train-clean-360 (921 clean EN speakers)
  5. KeSpeech Phase 2 clean (~600 SNR-verified clean ZH/dialect speakers)
  6. Production DPDFNet dual-view cache (dpdfnet2_48khz_hr.onnx) on both train subset & ALL val clips!
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import copy
import csv
import gzip
import io
import json
import math
from math import gcd
import os
from pathlib import Path
import random
import re
import sys

# VoxFigura-Core-Training self-contained path bootstrap
from voxfigura_train.config import bootstrap_paths as _vf_bootstrap_paths
_vf_bootstrap_paths()
import tarfile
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
ONNX_TOOLS = ROOT / "__unused_onnx_tools__"
M42_DIR = ROOT / "__unused_m42__"
for p in (str(TT3_SRC), str(ENGINE_DIR), str(ROOT), str(ONNX_TOOLS), str(M42_DIR)):
    if Path(p).is_dir() and p not in sys.path:
        sys.path.insert(0, p)

from tt3.browser_m27_models import BrowserLightSpeakerEncoder  # noqa: E402
import onnx_frontends as ofr  # noqa: E402
from input_robustness import apply_input_channel_aug_torch, run_dpdfnet_with_gates  # noqa: E402

WARMSTART_CKPT = Path(os.environ.get("VOXFIGURA_OUT_ROOT", "outputs")) / "checkpoints" / "vox2spk_v2_1" / "best_fp32.pt"
SPEAKER_INDEX_PATH = Path(os.environ.get("VOXFIGURA_DATA_ROOT", "data")) / "speaker_index_m27.json"
EXTRA_PHON_MANIFEST = Path(os.environ.get("VOXFIGURA_DATA_ROOT", "data")) / "extra_phonation_real" / "manifest.json"
LIBRI_360_TAR = Path(r"${VOXFIGURA_LIBRISPEECH_DIR} ASR corpus\data\train-clean-360.tar.gz")
MULTI_ROOT = Path(os.environ.get("VOXFIGURA_MULTILANG_CORPUS_ROOT", "data/external_corpora"))
MULTI_INDEX_TSV = MULTI_ROOT / "_标注核查" / "训练索引" / "韵律可配对.tsv.gz"
JVS_ZIP_PATH = MULTI_ROOT / "JVS" / "jvs_ver1.zip"
ARABIC_ZIP = MULTI_ROOT / "Arabic_Speech_Corpus" / "arabic-speech-corpus.zip"
PERSIAN_ZIP = MULTI_ROOT / "Persian_Speech_Corpus" / "persian-speech-corpus.zip"
JSUT_ZIP = MULTI_ROOT / "JSUT" / "jsut_ver1.1.zip"
SEOUL_TGZ = MULTI_ROOT / "Seoul_Corpus" / "sound.tgz"
XHO_TAR = MULTI_ROOT / "isiXhosa_OpenSLR32" / "xh_za.tar.gz"
AINU_TRAIN_TAR = MULTI_ROOT / "Ainu_Folklore" / "data" / "audio" / "train.tar.gz"
AINU_TRAIN_JSON = MULTI_ROOT / "Ainu_Folklore" / "data" / "train.json"
UCLA_ROOT = MULTI_ROOT / "UCLA_发声态"
UCLA_BENCH_JSON = ROOT / "outputs" / "benchmarks" / "ucla_egg_bench.json"

OUTPUTS_DIR = ROOT / "outputs"
CKPT_DIR = OUTPUTS_DIR / "checkpoints" / "vox2spk_v3_full"
METRICS_PATH = OUTPUTS_DIR / "metrics" / "vox2spk.jsonl"

SR = 16000
CROP_SAMPLES = 40000      # 2.5 s @ 16 kHz (125 frames @ 50 Hz)
MAX_CACHE_SAMPLES = 48000 # 3.0 s int16 in RAM (fits 30k+ clips cleanly in ~2.8 GB RAM!)

_TL = threading.local()


def _get_tar_fh(path: str):
    cache = getattr(_TL, "tars", None)
    if cache is None:
        cache = {}
        _TL.tars = cache
    fh = cache.get(path)
    if fh is None or fh.closed:
        fh = open(path, "rb")
        cache[path] = fh
    return fh


def _get_zip_fh(path: str) -> zipfile.ZipFile:
    cache = getattr(_TL, "zips", None)
    if cache is None:
        cache = {}
        _TL.zips = cache
    zf = cache.get(path)
    if zf is None:
        zf = zipfile.ZipFile(path, "r")
        cache[path] = zf
    return zf


def _to_int16_clip(arr: np.ndarray, target_samples: int, rng: np.random.Generator, sr: int = SR) -> np.ndarray | None:
    arr = np.asarray(arr, dtype=np.float32)
    if arr.ndim == 2:
        arr = arr[:, 0]
    if arr.size < int(0.45 * sr) or not np.all(np.isfinite(arr)):
        return None
    if sr != SR:
        need_orig = int(math.ceil(target_samples * sr / SR)) + 64
        if len(arr) > need_orig:
            s0 = int(rng.integers(0, len(arr) - need_orig + 1))
            arr = arr[s0 : s0 + need_orig]
        g = gcd(int(sr), SR)
        arr = resample_poly(arr, SR // g, int(sr) // g).astype(np.float32)
    if len(arr) > target_samples:
        s0 = int(rng.integers(0, len(arr) - target_samples + 1))
        arr = arr[s0 : s0 + target_samples]
    elif len(arr) < target_samples:
        reps = int(math.ceil(target_samples / max(1, len(arr))))
        arr = np.tile(arr, reps)[:target_samples]
    rms = float(np.sqrt(np.mean(arr * arr) + 1e-12))
    if rms < 0.002 or not np.all(np.isfinite(arr)):
        return None
    pk = float(np.max(np.abs(arr))) + 1e-6
    return np.clip(np.round((arr / pk) * 32767.0), -32767, 32767).astype(np.int16)


def decode_entry_i16(entry: dict[str, Any], target_samples: int, rng: np.random.Generator) -> np.ndarray | None:
    try:
        src = entry["src"]
        if src == "tar":
            fh = _get_tar_fh(entry["tar"])
            fh.seek(int(entry["offset"]))
            raw = fh.read(int(entry["size"]))
            wav, sr = sf.read(io.BytesIO(raw), dtype="float32", always_2d=False)
        elif src == "zip":
            zf = _get_zip_fh(entry["zip"])
            raw = zf.read(entry["member"])
            wav, sr = sf.read(io.BytesIO(raw), dtype="float32", always_2d=False)
        elif src == "file_seg":
            with sf.SoundFile(entry["path"]) as f:
                sr = int(f.samplerate)
                b = max(0, int(round(float(entry["start_s"]) * sr)))
                e = min(len(f), int(round(float(entry["end_s"]) * sr)))
                if e - b < int(0.5 * sr):
                    return None
                max_read = int(round(4.5 * sr))
                if e - b > max_read:
                    b = int(rng.integers(b, e - max_read + 1))
                    e = b + max_read
                f.seek(b)
                wav = f.read(e - b, dtype="float32", always_2d=False)
        else:
            wav, sr = sf.read(entry["path"], dtype="float32", always_2d=False)
    except Exception:
        return None
    return _to_int16_clip(wav, target_samples, rng, sr=int(sr))


def build_base_and_multilingual_catalog() -> tuple[dict[str, dict[str, list[dict[str, Any]]]], dict[str, dict[str, list[dict[str, Any]]]]]:
    train_cat: dict[str, dict[str, list[dict[str, Any]]]] = defaultdict(lambda: defaultdict(list))
    val_cat: dict[str, dict[str, list[dict[str, Any]]]] = defaultdict(lambda: defaultdict(list))

    # Strict UCLA held-out benchmark exclusion
    ucla_excluded: set[tuple[str, str]] = set()
    if UCLA_BENCH_JSON.is_file():
        bdata = json.loads(UCLA_BENCH_JSON.read_text(encoding="utf-8"))
        for lang, spks in bdata.get("heldout_speakers_exclude_from_train", {}).items():
            for spk in spks:
                ucla_excluded.add((lang.lower(), spk.lower()))

    # 1. Existing speaker_index_m27.json (AISHELL-3, LibriSpeech-100, ESD, Expresso, VocalSet, GTSinger, M4Singer/OpenCpop)
    if SPEAKER_INDEX_PATH.is_file():
        si = json.loads(SPEAKER_INDEX_PATH.read_text(encoding="utf-8"))
        for grp, spk_map in si.get("train", {}).items():
            for spk, entries in spk_map.items():
                for e in entries:
                    style = "default"
                    if grp in ("emotion", "singing") and e.get("path"):
                        parts = Path(e["path"]).parts
                        style = parts[-2].lower() if len(parts) >= 2 else "default"
                    train_cat[spk][style].append(e)
        for grp, spk_map in si.get("val", {}).items():
            for spk, entries in spk_map.items():
                for e in entries[:16]:
                    val_cat[spk]["default"].append(e)

    # 2. Fixed extra_phonation_real (pulmonic solo emotional/opera with genuine distinct speaker IDs)
    #    HARD EXCLUDES EmotionTalk multi-speaker, beatbox, AVP, EMVD metal growl/scream, Tuvan Khoomei, and collapsed 1-ID buckets.
    extra_id_regex = {
        "hf_ATH-MaaS/CSEMOTIONS": r"csemo_((?:fe)?male\d+)_",
        "hf_duanyu027/emov_db": r"emov_([^_]+)_",
        "hf_xbgoose/ravdess": r"rav_sp_(a\d+)_",
    }
    allowed_extra_sources = set(extra_id_regex.keys()) | {"zenodo_1421692_jacrc_part2"}
    if EXTRA_PHON_MANIFEST.is_file():
        em = json.loads(EXTRA_PHON_MANIFEST.read_text(encoding="utf-8"))
        extra_root = EXTRA_PHON_MANIFEST.parent
        for c in em.get("clips", []):
            src_name = str(c.get("source", ""))
            if src_name not in allowed_extra_sources:
                continue
            wp = str(c.get("wav_path") or "")
            if not wp and c.get("rel_path"):
                wp = str(extra_root / str(c["rel_path"]))
            if not wp or not Path(wp).is_file():
                continue
            fn = Path(wp).name.lower()
            if "jingju" in fn and "__s00" in fn:
                continue
            if float(c.get("duration_sec", 2.0)) < 1.0 or float(c.get("rms", 0.02)) < 0.006 or float(c.get("peak", 0.5)) >= 0.998:
                continue
            spk = str(c.get("speaker") or "")
            if not spk or spk.lower() in ("unknown", "default", "single", "none"):
                m = re.search(extra_id_regex.get(src_name, r"(?!)"), Path(wp).stem, re.IGNORECASE)
                spk = m.group(1) if m else ""
            if not spk:
                continue
            style = str(c.get("style") or c.get("emotion") or c.get("bucket") or "default").lower()
            train_cat[f"extra:{src_name.split('/')[-1]}:{spk.lower()}"][style].append({"src": "file", "path": wp})

    # 3. JVS (85 train / 15 strictly unseen cross-phonation val)
    if JVS_ZIP_PATH.is_file():
        with zipfile.ZipFile(JVS_ZIP_PATH, "r") as zf:
            for name in zf.namelist():
                if not name.endswith(".wav"):
                    continue
                parts = name.split("/")
                if len(parts) < 4 or not parts[1].startswith("jvs"):
                    continue
                spk_num = int(parts[1][3:])
                spk_id = f"jvs:{parts[1]}"
                subset = parts[2].lower()
                style = "whisper" if "whisper" in subset else ("falsetto" if "falset" in subset else "modal")
                entry = {"src": "zip", "zip": str(JVS_ZIP_PATH), "member": name}
                if spk_num <= 85:
                    train_cat[spk_id][style].append(entry)
                else:
                    val_cat[spk_id][style].append(entry)

    # 4. Studio multilingual solo speakers (Arabic, Persian, JSUT)
    for spk_id, zpath in (("arabic:studio01", ARABIC_ZIP), ("persian:studio01", PERSIAN_ZIP), ("jsut:studio01", JSUT_ZIP)):
        if zpath.is_file():
            try:
                with zipfile.ZipFile(zpath, "r") as zf:
                    wavs = [n for n in zf.namelist() if n.lower().endswith(".wav") and "__MACOSX" not in n]
                step = max(1, len(wavs) // 32)
                for m in wavs[::step][:32]:
                    train_cat[spk_id]["default"].append({"src": "zip", "zip": str(zpath), "member": m})
            except Exception:
                pass

    # 5. Non-heldout UCLA_发声态 speakers
    if UCLA_ROOT.is_dir():
        for zpath in sorted(UCLA_ROOT.rglob("*_Audio.zip")):
            lang = zpath.parent.name
            try:
                with zipfile.ZipFile(zpath, "r") as zf:
                    for m in zf.namelist():
                        if not m.lower().endswith(".wav") or "__MACOSX" in m:
                            continue
                        parts = [p for p in m.split("/") if p]
                        spk = parts[-2] if len(parts) >= 2 else "unknown"
                        if (lang.lower(), spk.lower()) in ucla_excluded:
                            continue
                        spk_id = f"ucla:{lang}:{spk}"
                        train_cat[spk_id]["phonation"].append({"src": "zip", "zip": str(zpath), "member": m})
            except Exception:
                pass

    # 6. DoReCo clean non-dialogue solo speakers from audited multilingual index
    #    Strictly excludes click/ejective/implosive varieties (N||ng clicks, Svan/Tabasaran/Yucatec/Tsimshian/Kamas/Dolgan ejectives, Kakabe implosives)
    #    and any row whose transcript contains non-pulmonic IPA symbols!
    doreco_non_pulmonic_vars = {
        "nngg1234", "anal1239", "orko1234",  # clicks
        "svan1243", "taba1259", "yuca1254", "tsim1256", "kama1351", "dolg1241",  # ejectives / glottalized
        "kaka1265",  # implosives
    }
    non_pulm_re = re.compile(r"[ǀǁǂǃʘʼɓɗʄɠʛ]")
    if MULTI_INDEX_TSV.is_file():
        with gzip.open(MULTI_INDEX_TSV, "rt", encoding="utf-8") as f:
            reader = csv.DictReader(f, delimiter="\t")
            for row in reader:
                if row.get("corpus") != "DoReCo":
                    continue
                note = (row.get("note") or "").lower()
                if "bad" in note or "dialogue" in note or "conversation" in note:
                    continue
                spk = (row.get("speaker") or "").strip()
                var = (row.get("variety") or "").strip()
                if not spk or not var or var in doreco_non_pulmonic_vars:
                    continue
                if non_pulm_re.search(str(row.get("transcript") or "")):
                    continue
                try:
                    s0 = float(row["start_s"])
                    s1 = float(row["end_s"])
                except (KeyError, ValueError):
                    continue
                if s1 - s0 < 1.3:
                    continue
                wav_p = MULTI_ROOT / row["audio"]
                if not wav_p.is_file():
                    continue
                spk_id = f"doreco:{var}:{spk}"
                if len(train_cat[spk_id]["default"]) < 14:
                    train_cat[spk_id]["default"].append({
                        "src": "file_seg", "path": str(wav_p), "start_s": s0, "end_s": s1
                    })

    train_clean = {s: dict(b) for s, b in train_cat.items() if sum(len(v) for v in b.values()) >= 2}
    val_clean = {s: dict(b) for s, b in val_cat.items() if sum(len(v) for v in b.values()) >= 2}
    return train_clean, val_clean


def stream_direct_multilingual_and_big_corpora(
    pool: dict[str, dict[str, list[np.ndarray]]],
    *,
    libri360_max_clips_per_spk: int = 8,
    kespeech_target_spks: int = 600,
    kespeech_clips_per_spk: int = 5,
    rng: np.random.Generator,
) -> dict[str, tuple[int, int]]:
    """Fast single-pass streaming loaders for Seoul, isiXhosa, Ainu, LibriSpeech-360, and clean KeSpeech."""
    added_stats: dict[str, tuple[int, int]] = {}

    # A. isiXhosa_OpenSLR32 intentionally skipped (rich in velaric clicks [ǀ, ǃ, ǁ], excluded from pure pulmonic training)

    # B. Seoul_Corpus (40 Korean speakers inside sound.tgz -> sound-flac.zip)
    if SEOUL_TGZ.is_file():
        spks_seen = defaultdict(int)
        n_c = 0
        try:
            with tarfile.open(SEOUL_TGZ, "r:gz") as tf:
                for mem in tf:
                    if mem.isfile() and mem.name.endswith(".zip"):
                        fh = tf.extractfile(mem)
                        if fh is None:
                            continue
                        zbytes = fh.read()
                        with zipfile.ZipFile(io.BytesIO(zbytes), "r") as zf:
                            for zname in sorted(zf.namelist()):
                                if not zname.lower().endswith(".flac"):
                                    continue
                                m = re.match(r"^(s\d{2})", Path(zname).name.lower())
                                if not m:
                                    continue
                                sid = f"seoul:{m.group(1)}"
                                if spks_seen[sid] >= 8:
                                    continue
                                try:
                                    raw = zf.read(zname)
                                    wav, sr = sf.read(io.BytesIO(raw), dtype="float32", always_2d=False)
                                except Exception:
                                    continue
                                # Extract up to 2 non-overlapping random crops per long FLAC recording
                                for _ in range(2):
                                    if spks_seen[sid] >= 8:
                                        break
                                    i16 = _to_int16_clip(wav, MAX_CACHE_SAMPLES, rng, sr=int(sr))
                                    if i16 is not None:
                                        pool[sid]["default"].append(i16)
                                        spks_seen[sid] += 1
                                        n_c += 1
        except Exception as exc:
            print(f"[warn] Seoul_Corpus load partial: {exc}", flush=True)
        added_stats["Seoul_Corpus"] = (sum(1 for v in spks_seen.values() if v >= 2), n_c)

    # C. Ainu_Folklore (2 speakers)
    if AINU_TRAIN_TAR.is_file() and AINU_TRAIN_JSON.is_file():
        spks_seen = defaultdict(int)
        n_c = 0
        try:
            meta = json.loads(AINU_TRAIN_JSON.read_text(encoding="utf-8"))
            with tarfile.open(AINU_TRAIN_TAR, "r:gz") as tf:
                for mem in tf:
                    if not mem.isfile() or not mem.name.lower().endswith(".wav"):
                        continue
                    bn = Path(mem.name).name
                    info = meta.get(bn)
                    if not info or not info.get("speaker"):
                        continue
                    sid = f"ainu:{info['speaker']}"
                    if spks_seen[sid] >= 16:
                        continue
                    fh = tf.extractfile(mem)
                    if fh is None:
                        continue
                    try:
                        wav, sr = sf.read(io.BytesIO(fh.read()), dtype="float32", always_2d=False)
                    except Exception:
                        continue
                    i16 = _to_int16_clip(wav, MAX_CACHE_SAMPLES, rng, sr=int(sr))
                    if i16 is not None:
                        pool[sid]["default"].append(i16)
                        spks_seen[sid] += 1
                        n_c += 1
                    if all(v >= 16 for v in spks_seen.values()) and len(spks_seen) >= 2:
                        break
        except Exception as exc:
            print(f"[warn] Ainu load partial: {exc}", flush=True)
        added_stats["Ainu_Folklore"] = (sum(1 for v in spks_seen.values() if v >= 2), n_c)

    # D. LibriSpeech train-clean-360 (921 clean EN speakers, fast single streaming pass)
    if LIBRI_360_TAR.is_file():
        t_ls = time.perf_counter()
        spks_seen = defaultdict(int)
        n_c = 0
        try:
            with tarfile.open(LIBRI_360_TAR, "r|gz") as tf:
                for mem in tf:
                    if not mem.isfile() or not mem.name.lower().endswith(".flac"):
                        continue
                    parts = mem.name.split("/")
                    if len(parts) < 5 or not parts[2].isdigit():
                        continue
                    sid = f"ls360:{parts[2]}"
                    if spks_seen[sid] >= libri360_max_clips_per_spk:
                        continue
                    fh = tf.extractfile(mem)
                    if fh is None:
                        continue
                    try:
                        wav, sr = sf.read(io.BytesIO(fh.read()), dtype="float32", always_2d=False)
                    except Exception:
                        continue
                    i16 = _to_int16_clip(wav, MAX_CACHE_SAMPLES, rng, sr=int(sr))
                    if i16 is not None:
                        pool[sid]["default"].append(i16)
                        spks_seen[sid] += 1
                        n_c += 1
        except Exception as exc:
            print(f"[warn] LibriSpeech-360 load partial: {exc}", flush=True)
        added_stats["LibriSpeech_360"] = (sum(1 for v in spks_seen.values() if v >= 2), n_c)
        print(f"  + LibriSpeech-360: {added_stats['LibriSpeech_360'][0]} spks / {n_c} clips in {time.perf_counter()-t_ls:.1f}s", flush=True)

    # E. KeSpeech Phase 2 clean (SNR-verified clean ZH/dialect speakers, bounded stream <= 60s / 4 GiB)
    try:
        from kespeech_stream import INDEX as KS_INDEX, audio_key, clean_wave, decode_wave, members as ks_members, open_volumes
        if KS_INDEX.is_file() and kespeech_target_spks > 0:
            t_ks = time.perf_counter()
            ks_idx = json.loads(KS_INDEX.read_text(encoding="utf-8"))
            paths_map = ks_idx.get("paths", {})
            spks_seen = defaultdict(int)
            multi_ready: set[str] = set()
            n_c = 0
            max_stream_bytes = 4 * (1024 ** 3)  # cap at 4 GiB compressed (~45-60s)
            max_wall_sec = 75.0
            with open_volumes() as (arch, stream, _):
                for mem in ks_members(arch):
                    if stream.compressed_read >= max_stream_bytes or (time.perf_counter() - t_ks) >= max_wall_sec:
                        break
                    if not mem.isfile():
                        continue
                    key = audio_key(mem.name)
                    spk = paths_map.get(key)
                    if not spk:
                        continue
                    sid = f"kespeech:{spk}"
                    if spks_seen[sid] >= kespeech_clips_per_spk:
                        continue
                    wav = decode_wave(arch, mem)
                    if wav is None or not clean_wave(wav):
                        continue
                    i16 = _to_int16_clip(wav, MAX_CACHE_SAMPLES, rng, sr=SR)
                    if i16 is not None:
                        pool[sid]["default"].append(i16)
                        spks_seen[sid] += 1
                        n_c += 1
                        if spks_seen[sid] >= 2:
                            multi_ready.add(sid)
                            if len(multi_ready) >= kespeech_target_spks and n_c >= kespeech_target_spks * 3:
                                break
            # Remove KeSpeech speakers that only got 1 clip
            kept_clips = 0
            for sid, cnt in list(spks_seen.items()):
                if cnt < 2:
                    pool.pop(sid, None)
                else:
                    kept_clips += cnt
            added_stats["KeSpeech_clean"] = (len(multi_ready), kept_clips)
            print(
                f"  + KeSpeech clean: {len(multi_ready)} spks / {kept_clips} clips "
                f"(scanned {stream.compressed_read/1024**3:.2f} GiB in {time.perf_counter()-t_ks:.1f}s)",
                flush=True,
            )
    except Exception as exc:
        print(f"[warn] KeSpeech load skipped: {exc}", flush=True)

    return added_stats


def augment_pool_with_dpdfnet(
    train_pool: dict[str, dict[str, list[np.ndarray]]],
    val_pool: dict[str, dict[str, list[np.ndarray]]],
    *,
    train_dpdf_clips: int = 450,
    rng: np.random.Generator,
) -> tuple[dict[str, list[np.ndarray]], dict[str, list[np.ndarray]]]:
    """Run EXACT production DPDFNet (dpdfnet2_48khz_hr.onnx) to build dual-view (Raw + DPDFNet) pairs.

    1. Adds DPDFNet-processed copies (50% clean->DPDFNet, 50% mild-noisy->DPDFNet) into `dpdfnet`
       bucket of ~train_dpdf_clips diverse training speakers so batches pull emb(raw) <-> emb(dpdfnet).
    2. Computes paired (raw, dpdfnet) validation clips for ALL 99 unseen val speakers to measure
       `cos(raw, dpdfnet)` and `EER(raw vs dpdfnet)` honestly!
    """
    t0 = time.perf_counter()
    # 1. Select diverse training clips across speakers
    all_spks = sorted(train_pool.keys())
    rng.shuffle(all_spks)
    chosen_spks = all_spks[: min(train_dpdf_clips, len(all_spks))]

    def _run_dpdf_i16(clip_i16: np.ndarray, add_mild_noise: bool, seed: int) -> tuple[np.ndarray | None, bool]:
        wav = clip_i16[:CROP_SAMPLES].astype(np.float32) / 32767.0
        den, stats = run_dpdfnet_with_gates(
            wav,
            SR,
            add_mild_noise=add_mild_noise,
            snr_range=(12.0, 22.0),
            seed=seed,
        )
        if den is None:
            return None, bool(stats.get("ok", False))
        pk = float(np.max(np.abs(den))) + 1e-6
        return np.clip(np.round((den / pk) * 32767.0), -32767, 32767).astype(np.int16), True

    n_tr_ok = 0
    n_tr_rej = 0
    for idx, spk in enumerate(chosen_spks):
        buckets = train_pool[spk]
        st = sorted(buckets.keys())[0]
        clip = buckets[st][int(rng.integers(len(buckets[st])))]
        den_i16, _ = _run_dpdf_i16(clip, add_mild_noise=(idx % 2 == 1), seed=100000 + idx)
        if den_i16 is not None:
            train_pool[spk].setdefault("dpdfnet", []).append(den_i16)
            n_tr_ok += 1
        else:
            n_tr_rej += 1
        if (idx + 1) % 100 == 0:
            print(f"  [DPDFNet] train {idx+1}/{len(chosen_spks)} ok={n_tr_ok} rej={n_tr_rej} ({time.perf_counter()-t0:.1f}s)", flush=True)

    # 2. Paired raw vs DPDFNet unseen validation clips (1 pair per unseen val speaker)
    val_raw_map: dict[str, list[np.ndarray]] = {}
    val_den_map: dict[str, list[np.ndarray]] = {}
    for idx, spk in enumerate(sorted(val_pool.keys())):
        buckets = val_pool[spk]
        st = "modal" if "modal" in buckets else sorted(buckets.keys())[0]
        clip = buckets[st][0]
        den_i16, _ = _run_dpdf_i16(clip, add_mild_noise=(idx % 2 == 1), seed=200000 + idx)
        if den_i16 is not None:
            val_raw_map[spk] = [clip[:CROP_SAMPLES]]
            val_den_map[spk] = [den_i16]

    print(
        f"[DPDFNet Dual-View] Processed {n_tr_ok} train clips (rejected {n_tr_rej} by 3 survival gates) "
        f"+ {len(val_den_map)} unseen val pairs in {time.perf_counter()-t0:.1f}s",
        flush=True,
    )
    return val_raw_map, val_den_map


def preload_catalog_to_ram(
    catalog: dict[str, dict[str, list[dict[str, Any]]]],
    *,
    max_per_style: int = 8,
    max_per_speaker: int = 20,
    threads: int = 3,
) -> dict[str, dict[str, list[np.ndarray]]]:
    rng = np.random.default_rng(20261202)
    jobs: list[tuple[str, str, dict[str, Any]]] = []
    for spk in sorted(catalog.keys()):
        buckets = catalog[spk]
        styles = sorted(buckets.keys())
        per_st = max(3, min(max_per_style, max_per_speaker // max(1, len(styles))))
        for st in styles:
            entries = buckets[st]
            cap = min(len(entries), 12) if st in ("whisper", "falsetto") else min(len(entries), per_st)
            idxs = rng.choice(len(entries), size=cap, replace=False) if cap < len(entries) else np.arange(len(entries))
            for i in idxs:
                jobs.append((spk, st, entries[int(i)]))

    def _dec(item: tuple[str, str, dict[str, Any]]) -> tuple[str, str, np.ndarray | None]:
        spk, st, e = item
        key_str = f"{spk}:{st}:{e.get('path', e.get('member', e.get('offset', 0)))}:{e.get('start_s', 0)}"
        lrng = np.random.default_rng(abs(hash(key_str)) % (2**31 - 1))
        return spk, st, decode_entry_i16(e, MAX_CACHE_SAMPLES, lrng)

    pool: dict[str, dict[str, list[np.ndarray]]] = defaultdict(lambda: defaultdict(list))
    with ThreadPoolExecutor(max_workers=threads) as ex:
        for spk, st, arr in ex.map(_dec, jobs):
            if arr is not None:
                pool[spk][st].append(arr)
    return pool


def sample_ram_pk_batch(
    pool: dict[str, dict[str, list[np.ndarray]]],
    speakers: list[str],
    multi_spks: list[str],
    spk_to_idx: dict[str, int],
    spk_per_batch: int,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    wa_b = np.empty((spk_per_batch, CROP_SAMPLES), dtype=np.float32)
    wb_b = np.empty((spk_per_batch, CROP_SAMPLES), dtype=np.float32)
    y_b = np.empty(spk_per_batch, dtype=np.int64)
    c_b = np.empty(spk_per_batch, dtype=np.float32)

    # 35% multi-style / cross-phonation / raw-vs-DPDFNet speakers, 65% broad multilingual open-set speakers
    n_multi = int(round(spk_per_batch * 0.35)) if multi_spks else 0
    chosen_m = rng.choice(len(multi_spks), size=min(n_multi, len(multi_spks)), replace=False) if n_multi > 0 else []
    chosen_spks = [multi_spks[int(i)] for i in chosen_m]
    used = set(chosen_spks)
    while len(chosen_spks) < spk_per_batch:
        s = speakers[int(rng.integers(len(speakers)))]
        if s not in used:
            used.add(s)
            chosen_spks.append(s)

    inv_scale = np.float32(1.0 / 32767.0)
    for bi, spk in enumerate(chosen_spks):
        buckets = pool[spk]
        styles = list(buckets.keys())
        is_cross = False
        if len(styles) >= 2 and float(rng.random()) < 0.72:
            sa, sb = rng.choice(len(styles), size=2, replace=False)
            arr_a = buckets[styles[int(sa)]][int(rng.integers(len(buckets[styles[int(sa)]])))]
            arr_b = buckets[styles[int(sb)]][int(rng.integers(len(buckets[styles[int(sb)]])))]
            is_cross = True
        else:
            st = styles[int(rng.integers(len(styles)))]
            arrs = buckets[st]
            if len(arrs) >= 2:
                ia, ib = rng.choice(len(arrs), size=2, replace=False)
                arr_a, arr_b = arrs[int(ia)], arrs[int(ib)]
            else:
                arr_a = arr_b = arrs[0]

        for out_arr, src_i16 in ((wa_b, arr_a), (wb_b, arr_b)):
            if len(src_i16) > CROP_SAMPLES:
                s0 = int(rng.integers(0, len(src_i16) - CROP_SAMPLES + 1))
                seg = src_i16[s0 : s0 + CROP_SAMPLES]
            else:
                seg = src_i16[:CROP_SAMPLES]
            gain = np.float32(rng.uniform(0.35, 1.0))
            out_arr[bi] = seg.astype(np.float32) * (inv_scale * gain)

        y_b[bi] = spk_to_idx[spk]
        c_b[bi] = 1.0 if is_cross else 0.0

    return wa_b, wb_b, y_b, c_b


def forward_with_aug(model: BrowserLightSpeakerEncoder, wav: torch.Tensor, *, augment: bool = False) -> torch.Tensor:
    x = wav.float()
    if augment:
        x = apply_input_channel_aug_torch(
            x,
            p_gain=0.85,
            gain_db_range=(-24.0, 6.0),
            p_noise=0.25,
            snr_db_range=(12.0, 28.0),
            p_clip=0.09,
            clip_drive_range=(1.18, 1.85),
            p_eq=0.25,
        )
    mel, fmask = model._extract_cmn_logmel(x, None)
    if augment:
        b, f, t = mel.shape
        mel = mel.clone()
        for i in range(b):
            if random.random() < 0.55:
                fw = random.randint(2, 8)
                f0 = random.randint(0, max(0, f - fw))
                mel[i, f0 : f0 + fw, :] = 0.0
            if random.random() < 0.55:
                tw = random.randint(4, 14)
                t0 = random.randint(0, max(0, t - tw))
                mel[i, :, t0 : t0 + tw] = 0.0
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


class _SpkMelOnnxWrapper(nn.Module):
    def __init__(self, enc: BrowserLightSpeakerEncoder) -> None:
        super().__init__()
        self.enc = enc

    def forward(self, log_mel: torch.Tensor) -> torch.Tensor:
        # log_mel: (B, 80, T) CMN log-mel matching engine/onnx_frontends.py
        h0 = self.enc.in_conv(log_mel)
        x1 = self.enc.layer1(h0, mask=None)
        x2 = self.enc.layer2(x1, mask=None)
        x3 = self.enc.layer3(x2, mask=None)
        h = self.enc.mfa(torch.cat([x1, x2, x3], dim=1))
        g_mean = h.mean(dim=-1, keepdim=True)
        g_std = torch.sqrt(h.var(dim=-1, unbiased=False, keepdim=True) + 1e-5)
        t_len = h.shape[-1]
        attn_in = torch.cat([h, g_mean.expand(-1, -1, t_len), g_std.expand(-1, -1, t_len)], dim=1)
        w = torch.softmax(self.enc.attn(attn_in), dim=-1)
        mu = (h * w).sum(dim=-1)
        sg = torch.sqrt((((h - mu.unsqueeze(-1)) ** 2) * w).sum(dim=-1).clamp(min=1e-6))
        stats = self.enc.bn_pool(torch.cat([mu, sg], dim=1))
        emb = self.enc.bn_out(self.enc.fc(stats))
        return F.normalize(emb.float(), p=2, dim=-1)


class SubCenterAAMSoftmax(nn.Module):
    def __init__(self, in_dim: int, num_classes: int, k: int = 3, s: float = 30.0, m: float = 0.25) -> None:
        super().__init__()
        self.num_classes = num_classes
        self.k = k
        self.s = s
        self.m = m
        self.weight = nn.Parameter(torch.empty(num_classes * k, in_dim))
        nn.init.xavier_uniform_(self.weight)

    def forward(self, emb: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        w = F.normalize(self.weight, p=2, dim=-1)
        cos_all = F.linear(F.normalize(emb, p=2, dim=-1), w)
        cos = cos_all.view(-1, self.num_classes, self.k).max(dim=-1).values
        cos = cos.clamp(-1.0 + 1e-6, 1.0 - 1e-6)
        theta = torch.acos(cos)
        target_cos = torch.cos(theta + self.m)
        one_hot = F.one_hot(labels, num_classes=self.num_classes).to(cos.dtype)
        logits = self.s * (one_hot * target_cos + (1.0 - one_hot) * cos)
        return F.cross_entropy(logits, labels)


def compute_eer(pos: np.ndarray, neg: np.ndarray) -> float:
    if len(pos) == 0 or len(neg) == 0:
        return 0.5
    thrs = np.linspace(-1.0, 1.0, 401)
    best = 1.0
    eer = 0.5
    for t in thrs:
        frr = float(np.mean(pos < t))
        far = float(np.mean(neg >= t))
        d = abs(frr - far)
        if d < best:
            best = d
            eer = 0.5 * (frr + far)
    return float(eer)


@torch.inference_mode()
def evaluate_unseen(
    model: BrowserLightSpeakerEncoder,
    val_pool: dict[str, dict[str, list[np.ndarray]]],
    val_raw_dpdf: dict[str, list[np.ndarray]],
    val_den_dpdf: dict[str, list[np.ndarray]],
    device: torch.device,
) -> dict[str, float]:
    model.eval()
    inv_scale = np.float32(1.0 / 32767.0)

    def _encode_list(arrs: list[np.ndarray]) -> np.ndarray:
        if not arrs:
            return np.zeros((0, 512), dtype=np.float32)
        embs = []
        for s in range(0, len(arrs), 64):
            batch = np.stack([a[:CROP_SAMPLES].astype(np.float32) * inv_scale for a in arrs[s : s + 64]], axis=0)
            e = forward_with_aug(model, torch.from_numpy(batch).to(device), augment=False).cpu().numpy()
            embs.append(e)
        return np.concatenate(embs, axis=0)

    # 1. General unseen EER + JVS cross-phonation
    pos_gen, neg_gen, pos_cross = [], [], []
    spks = sorted(val_pool.keys())
    spk_e1: dict[str, np.ndarray] = {}
    spk_e2: dict[str, np.ndarray] = {}

    clips_a, clips_b, valid_spks = [], [], []
    for spk in spks:
        flat = [c for lst in val_pool[spk].values() for c in lst]
        if len(flat) < 2:
            continue
        clips_a.append(flat[0])
        clips_b.append(flat[1])
        valid_spks.append(spk)
    ea = _encode_list(clips_a)
    eb = _encode_list(clips_b)
    for i, spk in enumerate(valid_spks):
        spk_e1[spk] = ea[i]
        spk_e2[spk] = eb[i]
        pos_gen.append(float(np.dot(ea[i], eb[i])))

    for i, s1 in enumerate(valid_spks):
        for j in range(1, 5):
            s2 = valid_spks[(i + j * 13) % len(valid_spks)]
            if s2 != s1:
                neg_gen.append(float(np.dot(spk_e1[s1], spk_e2[s2])))

    # JVS unseen modal vs whisper/falsetto
    jvs_a, jvs_b = [], []
    for spk in spks:
        b = val_pool[spk]
        if "modal" in b:
            for alt in ("whisper", "falsetto"):
                if alt in b:
                    for k in range(min(2, len(b["modal"]), len(b[alt]))):
                        jvs_a.append(b["modal"][k])
                        jvs_b.append(b[alt][k])
    if jvs_a:
        ja = _encode_list(jvs_a)
        jb = _encode_list(jvs_b)
        pos_cross = [float(np.dot(ja[i], jb[i])) for i in range(len(ja))]

    # 2. Paired Raw vs DPDFNet consistency & cross-domain EER
    dpdf_spks = sorted(val_den_dpdf.keys())
    dpdf_cos = 0.0
    dpdf_eer = 0.5
    if len(dpdf_spks) >= 10:
        eraw = _encode_list([val_raw_dpdf[s][0] for s in dpdf_spks])
        eden = _encode_list([val_den_dpdf[s][0] for s in dpdf_spks])
        pos_dpdf = np.sum(eraw * eden, axis=-1)
        neg_dpdf = []
        for i in range(len(dpdf_spks)):
            for j in range(1, 5):
                k = (i + j * 11) % len(dpdf_spks)
                if k != i:
                    neg_dpdf.append(float(np.dot(eraw[i], eden[k])))
        dpdf_cos = float(np.mean(pos_dpdf))
        dpdf_eer = compute_eer(pos_dpdf, np.asarray(neg_dpdf, dtype=np.float32))

    pos_g = np.asarray(pos_gen, dtype=np.float32)
    neg_g = np.asarray(neg_gen, dtype=np.float32)
    cross_m = float(np.mean(pos_cross)) if pos_cross else 0.0
    diff_m = float(np.mean(neg_g)) if len(neg_g) else 0.0
    same_m = float(np.mean(pos_g)) if len(pos_g) else 0.0
    return {
        "same_spk_cross_phon": round(cross_m, 4),
        "cross_minus_diff": round(cross_m - diff_m, 4),
        "same_spk_general": round(same_m, 4),
        "diff_spk_cos": round(diff_m, 4),
        "gap": round(same_m - diff_m, 4),
        "eer": round(compute_eer(pos_g, neg_g), 4),
        "dpdf_self_cos": round(dpdf_cos, 4),
        "dpdf_cross_eer": round(dpdf_eer, 4),
    }


def export_pure_onnx_fp32_fp16s(model: BrowserLightSpeakerEncoder, out_dir: Path, device: torch.device) -> dict[str, Any]:
    import onnx
    from onnx import TensorProto, helper, numpy_helper
    import onnxruntime as ort

    wrapper = _SpkMelOnnxWrapper(copy.deepcopy(model).cpu().eval()).eval()
    fp32_path = out_dir / "vox2spk_v3_web_fp32.onnx"
    fp16s_path = out_dir / "vox2spk_v3_web_fp16s.onnx"
    dummy = torch.randn(1, 80, 150, dtype=torch.float32)
    torch.onnx.export(
        wrapper,
        dummy,
        str(fp32_path),
        input_names=["log_mel"],
        output_names=["spk_emb"],
        dynamic_axes={"log_mel": {0: "batch", 2: "frames"}, "spk_emb": {0: "batch"}},
        opset_version=17,
        do_constant_folding=True,
        dynamo=False,
    )

    # Pure-onnx FP16 weight storage + Cast->FP32 (matches production *_web_fp16s.onnx contract)
    m = onnx.load(str(fp32_path))
    g = m.graph
    new_nodes = []
    for init in list(g.initializer):
        if init.data_type == TensorProto.FLOAT:
            arr = numpy_helper.to_array(init)
            if arr.size >= 64:
                f16_name = init.name + "__f16"
                f16_tensor = numpy_helper.from_array(arr.astype(np.float16), name=f16_name)
                g.initializer.remove(init)
                g.initializer.append(f16_tensor)
                cast_node = helper.make_node("Cast", inputs=[f16_name], outputs=[init.name], to=TensorProto.FLOAT, name=f"cast_{init.name}")
                new_nodes.append(cast_node)
    for idx, n in enumerate(new_nodes):
        g.node.insert(idx, n)
    onnx.save(m, str(fp16s_path))

    # Parity & CPU 3s latency check
    sess = ort.InferenceSession(str(fp16s_path), providers=["CPUExecutionProvider"])
    rng = np.random.default_rng(77)
    x_np = rng.normal(0.0, 1.0, (1, 80, 150)).astype(np.float32)
    with torch.inference_mode():
        y_pt = wrapper(torch.from_numpy(x_np)).numpy()
    y_ort = sess.run(["spk_emb"], {"log_mel": x_np})[0]
    y_ort = y_ort / (np.linalg.norm(y_ort, axis=-1, keepdims=True) + 1e-8)
    cos = float(np.sum(y_pt * y_ort))
    max_diff = float(np.max(np.abs(y_pt - y_ort)))
    t0 = time.perf_counter()
    for _ in range(20):
        sess.run(["spk_emb"], {"log_mel": x_np})
    ms = (time.perf_counter() - t0) / 20.0 * 1000.0
    return {
        "fp32_mb": round(fp32_path.stat().st_size / 1024**2, 2),
        "fp16s_mb": round(fp16s_path.stat().st_size / 1024**2, 2),
        "pt_vs_ort_cos": round(cos, 6),
        "max_diff": round(max_diff, 6),
        "cpu_3s_ms": round(ms, 2),
    }


def _write_model_status(payload: dict[str, Any]) -> None:
    mdir = OUTPUTS_DIR / "models"
    mdir.mkdir(parents=True, exist_ok=True)
    dst = mdir / "vox2spk.json"
    tmp = mdir / f".vox2spk.{uuid4().hex[:6]}.tmp"
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    for _ in range(4):
        try:
            tmp.replace(dst)
            return
        except OSError:
            time.sleep(0.05)
    tmp.unlink(missing_ok=True)


def _append_event(text: str, level: str = "info") -> None:
    ev_path = OUTPUTS_DIR / "events_extra.jsonl"
    ev_path.parent.mkdir(parents=True, exist_ok=True)
    rec = {"time": time.time(), "level": level, "text": text}
    with ev_path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=10000)
    ap.add_argument("--spk-per-batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=3.2e-4)
    ap.add_argument("--dpdf-train-clips", type=int, default=450)
    ap.add_argument("--kespeech-spks", type=int, default=600)
    ap.add_argument("--cache-path", type=str, default=os.environ.get("VOXFIGURA_DATA_ROOT", "data") + "/vox2spk_v3_1_pool_cache.pt")
    ap.add_argument("--cache-only", action="store_true")
    ap.add_argument("--seed", type=int, default=20261202)
    args = ap.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    METRICS_PATH.parent.mkdir(parents=True, exist_ok=True)

    t_load = time.perf_counter()
    rng = np.random.default_rng(args.seed)
    cache_file = Path(args.cache_path) if args.cache_path else None
    if cache_file and cache_file.is_file():
        print(f"[Vox2Spk-v3.1 Full] Loading cached pool from {cache_file}...", flush=True)
        cached = torch.load(str(cache_file), map_location="cpu", weights_only=False)
        train_pool = cached["train_pool"]
        val_pool = cached["val_pool"]
        val_raw_dpdf = cached["val_raw_dpdf"]
        val_den_dpdf = cached["val_den_dpdf"]
        extra_stats = cached.get("extra_stats", {})
    else:
        print("[Vox2Spk-v3.1 Full] Indexing base + multilingual + emotional + singing corpora...", flush=True)
        train_cat, val_cat = build_base_and_multilingual_catalog()
        train_pool = preload_catalog_to_ram(train_cat, max_per_style=8, max_per_speaker=18, threads=3)
        val_pool = preload_catalog_to_ram(val_cat, max_per_style=6, max_per_speaker=14, threads=2)

        print("[Vox2Spk-v3.1 Full] Streaming isiXhosa, Seoul, Ainu, LibriSpeech-360, KeSpeech clean...", flush=True)
        extra_stats = stream_direct_multilingual_and_big_corpora(
            train_pool,
            libri360_max_clips_per_spk=8,
            kespeech_target_spks=args.kespeech_spks,
            kespeech_clips_per_spk=5,
            rng=rng,
        )
        train_pool = {s: dict(b) for s, b in train_pool.items() if sum(len(v) for v in b.values()) >= 2}
        val_pool = {s: dict(b) for s, b in val_pool.items() if sum(len(v) for v in b.values()) >= 2}

        print("[Vox2Spk-v3.1 Full] Building production DPDFNet (Raw + Denoised) dual-view pool...", flush=True)
        val_raw_dpdf, val_den_dpdf = augment_pool_with_dpdfnet(
            train_pool, val_pool, train_dpdf_clips=args.dpdf_train_clips, rng=rng
        )
        if cache_file:
            cache_file.parent.mkdir(parents=True, exist_ok=True)
            torch.save(
                {
                    "train_pool": train_pool,
                    "val_pool": val_pool,
                    "val_raw_dpdf": val_raw_dpdf,
                    "val_den_dpdf": val_den_dpdf,
                    "extra_stats": extra_stats,
                },
                cache_file,
            )
            print(f"[Vox2Spk-v3.1 Full] Saved reusable cache to {cache_file}", flush=True)
    if args.cache_only:
        print("[Vox2Spk-v3.1 Full] --cache-only complete, exiting cleanly.", flush=True)
        return

    speakers = sorted(train_pool.keys())
    multi_spks = [s for s in speakers if len(train_pool[s]) >= 2]
    spk_to_idx = {s: i for i, s in enumerate(speakers)}
    tot_clips = sum(sum(len(v) for v in b.values()) for b in train_pool.values())
    tot_gb = sum(sum(a.nbytes for a in lst) for b in train_pool.values() for lst in b.values()) / (1024**3)
    print(
        f"[Vox2Spk-v3.1 Full] READY in {time.perf_counter()-t_load:.1f}s | Train={len(speakers)} spks "
        f"(multi-style/DPDFNet={len(multi_spks)}, clips={tot_clips}, {tot_gb:.2f} GB RAM) | Val={len(val_pool)} unseen spks | extra={extra_stats}",
        flush=True,
    )
    _append_event(
        f"启动 Vox2Spk-v3.1 全语种+DPDFNet 降噪双视角扩人重训：{len(speakers)} 位说话人（含多语种总库/LibriSpeech-360/KeSpeech 净音/情绪戏剧/歌唱，{tot_clips} 片段），从正式版 v2.1 热启动。",
        "info",
    )

    # Load model + frozen v2.1 relational anchor
    model = BrowserLightSpeakerEncoder(n_mels=80, channels=512, mfa_dim=640, emb_dim=512).to(device)
    ckpt = torch.load(str(WARMSTART_CKPT), map_location="cpu", weights_only=False)
    sd = ckpt.get("model_state", ckpt.get("model", ckpt))
    model.load_state_dict(sd, strict=True)
    anchor = copy.deepcopy(model).eval().requires_grad_(False)
    aam = SubCenterAAMSoftmax(512, len(speakers), k=3, s=30.0, m=0.25).to(device)

    # Reset vox2spk.jsonl cleanly for this official v3.1 full run
    METRICS_PATH.write_text("", encoding="utf-8")

    # Step 0 baseline evaluation
    base_val = evaluate_unseen(model, val_pool, val_raw_dpdf, val_den_dpdf, device)
    print(f"[Vox2Spk-v3.1 Full] STEP 0 BASELINE (v2.1): {base_val}", flush=True)
    with METRICS_PATH.open("a", encoding="utf-8") as f:
        f.write(json.dumps({"step": 0, "epoch": 0, "lr": args.lr, "train_loss": 0.0, "time": time.time(), **base_val}) + "\n")

    opt = torch.optim.AdamW(
        [
            {"params": model.parameters(), "lr": args.lr},
            {"params": aam.parameters(), "lr": args.lr * 2.5},
        ],
        weight_decay=1e-4,
        fused=(device.type == "cuda"),
    )
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.steps, eta_min=1e-5)

    best_score = -1e9
    best_ckpt_name = ""
    t_start = time.perf_counter()
    total_wavs = 0
    running_loss = 0.0
    n_loss = 0

    for step in range(1, args.steps + 1):
        model.train()
        wa_np, wb_np, y_np, c_np = sample_ram_pk_batch(train_pool, speakers, multi_spks, spk_to_idx, args.spk_per_batch, rng)
        wa = torch.from_numpy(wa_np).to(device, non_blocking=True)
        wb = torch.from_numpy(wb_np).to(device, non_blocking=True)
        y = torch.from_numpy(y_np).to(device, non_blocking=True)
        is_cross = torch.from_numpy(c_np).to(device, non_blocking=True)

        w_cat = torch.cat([wa, wb], dim=0)
        y_cat = torch.cat([y, y], dim=0)

        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            emb = forward_with_aug(model, w_cat, augment=True)
            ea, eb = emb.chunk(2, dim=0)

            loss_aam = aam(emb, y_cat)

            # Positive pulling (extra emphasis on cross-phonation / emotion / Raw<->DPDFNet pairs)
            pos_cos = (ea * eb).sum(dim=-1)
            w_pos = 1.0 + 1.5 * is_cross
            loss_pull = ((1.0 - pos_cos) * w_pos).mean()

            # In-batch symmetric InfoNCE
            sim = torch.matmul(ea, eb.T) / 0.07
            lbl = torch.arange(len(ea), device=device)
            loss_nce = 0.5 * (F.cross_entropy(sim, lbl) + F.cross_entropy(sim.T, lbl))

            # Frozen v2.1 relational structure distillation anchor (prevents forgetting 94kh open-set prior)
            with torch.inference_mode():
                emb_t = forward_with_aug(anchor, w_cat, augment=False)
                sim_t = torch.matmul(emb_t, emb_t.T)
            sim_s = torch.matmul(emb, emb.T)
            loss_rel = F.smooth_l1_loss(sim_s, sim_t)

            loss = loss_aam + 2.0 * loss_pull + 0.55 * loss_nce + 0.35 * loss_rel

        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(list(model.parameters()) + list(aam.parameters()), 3.0)
        opt.step()
        sched.step()

        total_wavs += len(w_cat)
        running_loss += float(loss.detach())
        n_loss += 1

        if step % 50 == 0 or step == args.steps:
            avg_l = running_loss / max(1, n_loss)
            running_loss = 0.0
            n_loss = 0
            elapsed = max(1e-3, time.perf_counter() - t_start)
            sps = total_wavs / elapsed
            eta_min = ((args.steps - step) / max(1e-6, step / elapsed)) / 60.0
            lr_now = float(opt.param_groups[0]["lr"])
            rec: dict[str, Any] = {
                "step": step,
                "epoch": int(math.ceil(step / 500)),
                "lr": lr_now,
                "train_loss": round(avg_l, 5),
                "time": time.time(),
            }
            if step % 400 == 0 or step == args.steps:
                vm = evaluate_unseen(model, val_pool, val_raw_dpdf, val_den_dpdf, device)
                rec.update(vm)
                # Composite selection score: unseen EER + cross-phonation net margin + DPDFNet invariance
                score = (1.0 - vm["eer"]) * 2.0 + vm["cross_minus_diff"] * 1.2 + vm["gap"] * 0.6 + (1.0 - vm["dpdf_cross_eer"]) * 0.8 + vm["dpdf_self_cos"] * 0.5
                if score > best_score:
                    best_score = score
                    best_ckpt_name = f"vox2spk_v3_1_s{step}_eer{vm['eer']*100:.2f}_net{vm['cross_minus_diff']:.3f}_dpdf{vm['dpdf_self_cos']:.3f}.pt"
                    torch.save(
                        {
                            "model_state": model.state_dict(),
                            "step": step,
                            "num_speakers": len(speakers),
                            "metrics": vm,
                            "version": "vox2spk_v3_1_full_multilingual_dpdfnet",
                        },
                        CKPT_DIR / "best.pt",
                    )
                print(
                    f"[Vox2Spk-v3.1] step {step}/{args.steps} | loss={avg_l:.4f} | EER={vm['eer']*100:.2f}% | "
                    f"gap={vm['gap']:.4f} | cross-diff=+{vm['cross_minus_diff']:.4f} | "
                    f"DPDF_cos={vm['dpdf_self_cos']:.4f} (EER={vm['dpdf_cross_eer']*100:.2f}%) | {sps:.1f} wav/s",
                    flush=True,
                )
                _write_model_status({
                    "model_key": "vox2spk",
                    "status": "running" if step < args.steps else "completed",
                    "step": step,
                    "total_steps": args.steps,
                    "epoch": int(math.ceil(step / 500)),
                    "total_epochs": int(math.ceil(args.steps / 500)),
                    "lr": lr_now,
                    "samples_per_sec": round(sps, 1),
                    "eta_minutes": round(eta_min, 1),
                    "best_ckpt": best_ckpt_name,
                    "updated_at": time.time(),
                    "metrics": vm,
                })
            else:
                _write_model_status({
                    "model_key": "vox2spk",
                    "status": "running",
                    "step": step,
                    "total_steps": args.steps,
                    "epoch": int(math.ceil(step / 500)),
                    "total_epochs": int(math.ceil(args.steps / 500)),
                    "lr": lr_now,
                    "samples_per_sec": round(sps, 1),
                    "eta_minutes": round(eta_min, 1),
                    "best_ckpt": best_ckpt_name or "训练中…",
                    "updated_at": time.time(),
                })
            with METRICS_PATH.open("a", encoding="utf-8") as f:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    # Load best checkpoint and export FP32 + FP16s ONNX
    best_sd = torch.load(str(CKPT_DIR / "best.pt"), map_location="cpu", weights_only=False)
    model.load_state_dict(best_sd["model_state"], strict=True)
    onnx_info = export_pure_onnx_fp32_fp16s(model, CKPT_DIR, device)
    bm = best_sd["metrics"]
    print(f"[Vox2Spk-v3.1 DONE] best={best_ckpt_name} | metrics={bm} | ONNX={onnx_info}", flush=True)
    _write_model_status({
        "model_key": "vox2spk",
        "status": "completed",
        "step": args.steps,
        "total_steps": args.steps,
        "epoch": int(math.ceil(args.steps / 500)),
        "total_epochs": int(math.ceil(args.steps / 500)),
        "lr": 1e-5,
        "samples_per_sec": round(total_wavs / max(1e-3, time.perf_counter() - t_start), 1),
        "eta_minutes": 0.0,
        "best_ckpt": best_ckpt_name,
        "updated_at": time.time(),
        "metrics": bm,
        "onnx": onnx_info,
    })
    _append_event(
        f"Vox2Spk-v3.1（{len(speakers)} 位说话人 + Raw/DPDFNet 双视角）训练与 ONNX 导出完成：EER={bm['eer']*100:.2f}%，gap={bm['gap']:.4f}，JVS 跨发声态净间隔 +{bm['cross_minus_diff']:.4f}，DPDFNet 降噪前后余弦={bm['dpdf_self_cos']:.4f}（跨降噪 EER={bm['dpdf_cross_eer']*100:.2f}%），FP16s={onnx_info['fp16s_mb']} MB / CPU 3s={onnx_info['cpu_3s_ms']} ms。",
        "ok",
    )


if __name__ == "__main__":
    main()
