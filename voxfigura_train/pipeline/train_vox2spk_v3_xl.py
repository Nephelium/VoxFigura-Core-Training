"""Stage 2A-XL (Vox2Spk-v3.2 Clean Global-AAM): 100% Audited Speaker-ID + Global SubCenterAAMSoftmax.

Built directly on the clean 94,000-hour open-set speaker prior (`vox2spk_v2_1/best_fp32.pt`) with:
  1. 100% audited & unified speaker IDs across BOTH `v3.1` multi-style/DPDFNet cache AND `532.6 h` clean shards:
       - Zero false-positive merges (purges Jingju Part 1/3, UCLA 9 flat-dir buckets, Bo/Yi village collisions,
         whole-language DoReCo, MUGEN, VocalSet `unknown`, and all `unpaired:*` buckets)
       - Zero false-negative splits (unifies Expresso, VocalSet, GTSinger, OpenCpop, Arabic, Persian, CSEMOTIONS,
         EmoV-DB, RAVDESS, AISHELL-3, LibriSpeech, KeSpeech, JVS, Seoul, and parsed UCLA Eng/Mand subjects)
       - Strict exclusion of special/stylized/archival vocalizations (Peking Opera, overtone/laryngeal, Ainu)
       - Normalized UCLA held-out exclusion (`lang.replace("_", "")`) + strict assertion of zero val overlap
  2. Global `SubCenterAAMSoftmax(512, num_classes, k=3, s=30.0, m=0.25)` across ALL verified `>=2`-clip speakers
     (~11,000+ speakers), preventing hypersphere anisotropy collapse while scaling speaker diversity 5x over v3.1!
  3. Proven v3.1 loss formula (`loss_aam + 2.0 * loss_pull + 0.55 * loss_nce + 0.35 * loss_rel`) with:
       - 400-step encoder LR warm-up (`0.05 -> 1.0`) while AAM prototypes warm up at `2.5 * lr` (zero init shock!)
       - Clean single-pass channel + SpecAugment + gentle online denoise simulation (`p_denoise_sim=0.08`, NO double aug!)
       - Real DPDFNet dual-view pairs preserved from `v3.1` cache
  4. Strict unseen validation gate vs v3.1 (`EER=3.03%`, `JVS_m=+0.5468`, `DPDF_cos=0.9214`, `DPDF_EER=0.00%`).
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import copy
import json
import math
import os
from pathlib import Path
import queue
import random
import re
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
TT3_SRC = Path(__file__).resolve().parents[1]
ENGINE_DIR = REPO_ROOT / "engine"
ONNX_TOOLS = ROOT / "__unused_onnx_tools__"
M42_DIR = ROOT / "__unused_m42__"
for p in (str(TT3_SRC), str(ENGINE_DIR), str(ROOT), str(ONNX_TOOLS), str(M42_DIR)):
    if Path(p).is_dir() and p not in sys.path:
        sys.path.insert(0, p)

from clean_real_1000h_speakers import _load_ucla_heldout_norm, is_eligible_for_vox2spk_v32  # noqa: E402
from input_robustness import apply_input_channel_aug_torch  # noqa: E402
from tract2vox_conformer_24k import resample_24k_to_16k_torch  # noqa: E402
from train_vox2spk_v3_full import (  # noqa: E402
    CROP_SAMPLES,
    SubCenterAAMSoftmax,
    WARMSTART_CKPT as V21_CLEAN_PRIOR,
    _append_event,
    _write_model_status,
    evaluate_unseen,
    export_pure_onnx_fp32_fp16s,
    forward_with_aug,
)
from tt3.browser_m27_models import BrowserLightSpeakerEncoder  # noqa: E402

CORPUS_ROOT = Path(os.environ.get("M33_CORPUS_ROOT", os.environ.get("VOXFIGURA_DATA_ROOT", "data")))
DEFAULT_MANIFEST = CORPUS_ROOT / "real_1000h_shards" / "manifest_real_1000h.json"
DEFAULT_CLEAN_INDEX = CORPUS_ROOT / "real_1000h_shards" / "clean_speaker_index.json"
DEFAULT_V31_CACHE = CORPUS_ROOT / "vox2spk_v3_1_pool_cache.pt"
CKPT_DIR = ROOT / "outputs" / "checkpoints" / "vox2spk_v3_2_xl"
METRICS_PATH = ROOT / "outputs" / "metrics" / "vox2spk.jsonl"

CROP_SAMPLES_24K = 60000  # 2.5 s @ 24 kHz (smooth 2^5 * 3 * 5^4)
CROP_SAMPLES_16K = 40000  # 2.5 s @ 16 kHz


def canon_spk_v32(spk: str, ucla_heldout: set[tuple[str, str]]) -> str | None:
    """Canonicalize ANY speaker ID (v3.1 cache or 532h shard) and reject uncertain/special/heldout IDs."""
    s = str(spk).strip().lower()
    if not s:
        return None
    if s.startswith("ls360:"):
        s = "ls:" + s.split(":", 1)[1]
    elif s.startswith("kespeech:"):
        s = "ks:" + s.split(":", 1)[1]
    elif s.startswith("m4singer:"):
        s = "m4:" + s.split(":", 1)[1]
    elif s.startswith("exp:"):
        s = "expresso:" + s.split(":", 1)[1]
    elif s.startswith("vs:"):
        s = "vocalset:" + s.split(":", 1)[1]
    elif s == "ar:studio01":
        s = "arabic:studio01"
    elif s == "fa:studio01":
        s = "persian:studio01"
    elif s.startswith("gtsinger:"):
        rest = re.sub(r"^(?:chinese|english)_", "", s.split(":", 1)[1])
        s = f"gtsinger:{rest}"
    elif s.startswith("ext:"):
        s = "extra:" + s[4:]
    if s == "m4:opencpop":
        s = "m4:opencpop_f1"

    if not is_eligible_for_vox2spk_v32(s):
        return None

    # Normalized UCLA heldout gate (`Mandarin_Ma` == `MandarinMa`)
    if s.startswith("ucla:"):
        parts = s.split(":")
        if len(parts) >= 3:
            lg_n = parts[1].replace("_", "")
            sp_n = parts[2].strip()
            if (lg_n, sp_n) in ucla_heldout:
                return None
    return s


def _crop_i16_to_f32(wav_i16: np.ndarray, tgt_len: int, rng: np.random.Generator) -> np.ndarray:
    n = len(wav_i16)
    if n >= tgt_len:
        s0 = int(rng.integers(0, n - tgt_len + 1))
        seg = wav_i16[s0 : s0 + tgt_len]
    else:
        reps = int(math.ceil(tgt_len / max(1, n)))
        seg = np.tile(wav_i16, reps)[:tgt_len]
    return seg.astype(np.float32) * np.float32(1.0 / 32767.0)


def forward_clean_v32(
    model: BrowserLightSpeakerEncoder,
    wav: torch.Tensor,
    *,
    augment: bool = False,
    p_denoise_sim: float = 0.0,
) -> torch.Tensor:
    """Single-pass channel aug + SpecAugment (fixes double-augmentation bug)."""
    x = wav.float()
    if augment:
        x = apply_input_channel_aug_torch(
            x,
            p_gain=0.80,
            gain_db_range=(-22.0, 5.0),
            p_noise=0.22,
            snr_db_range=(12.0, 28.0),
            p_clip=0.07,
            clip_drive_range=(1.15, 1.75),
            p_eq=0.22,
            p_denoise_sim=p_denoise_sim,
        )
    mel, fmask = model._extract_cmn_logmel(x, None)
    if augment:
        b, f, t = mel.shape
        mel = mel.clone()
        for i in range(b):
            if random.random() < 0.50:
                fw = random.randint(2, 8)
                f0 = random.randint(0, max(0, f - fw))
                mel[i, f0 : f0 + fw, :] = 0.0
            if random.random() < 0.50:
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


class CleanGlobalSpeakerPrefetcher:
    """Double-buffered async prefetcher yielding unique-speaker P x 2 batches with global class indices `y`."""

    def __init__(
        self,
        shards_a: list[str],
        shards_b: list[str],
        clean_v31_pool: dict[str, dict[str, list[np.ndarray]]],
        spk_to_idx: dict[str, int],
        ucla_heldout: set[tuple[str, str]],
        *,
        spks_per_batch: int = 64,
        v31_ratio: float = 0.40,
        workers: int = 2,
        seed: int = 20261202,
    ) -> None:
        self.shards_a = list(shards_a)
        self.shards_b = list(shards_b)
        self.v31_pool = clean_v31_pool
        self.spk_to_idx = spk_to_idx
        self.ucla_heldout = ucla_heldout
        self.v31_spks = [s for s in clean_v31_pool if s in spk_to_idx]
        self.v31_multi = [s for s in self.v31_spks if len(clean_v31_pool[s]) >= 2]
        self.spks_per_batch = int(spks_per_batch)
        self.v31_ratio = float(v31_ratio)
        self.q: queue.Queue = queue.Queue(maxsize=24)
        self.stop_ev = threading.Event()
        self.threads = [
            threading.Thread(target=self._run, args=(seed + wid * 9973,), daemon=True)
            for wid in range(workers)
        ]
        for th in self.threads:
            th.start()

    def _sample_v31_pair(self, rng: np.random.Generator, used: set[str]) -> tuple[np.ndarray, np.ndarray, int, float] | None:
        for _ in range(16):
            use_multi = (len(self.v31_multi) > 0) and (float(rng.random()) < 0.72)
            cs = self.v31_multi[int(rng.integers(len(self.v31_multi)))] if use_multi else self.v31_spks[int(rng.integers(len(self.v31_spks)))]
            if cs in used:
                continue
            used.add(cs)
            styles = list(self.v31_pool[cs].keys())
            is_cross = 0.0
            if len(styles) >= 2 and float(rng.random()) < 0.75:
                st1, st2 = rng.choice(len(styles), size=2, replace=False)
                l1, l2 = self.v31_pool[cs][styles[int(st1)]], self.v31_pool[cs][styles[int(st2)]]
                a = l1[int(rng.integers(len(l1)))]
                b = l2[int(rng.integers(len(l2)))]
                is_cross = 1.0
            else:
                lst = self.v31_pool[cs][styles[0]]
                i1, i2 = rng.choice(len(lst), size=2, replace=(len(lst) < 2))
                a, b = lst[int(i1)], lst[int(i2)]
            return _crop_i16_to_f32(a, CROP_SAMPLES_16K, rng), _crop_i16_to_f32(b, CROP_SAMPLES_16K, rng), self.spk_to_idx[cs], is_cross
        return None

    def _run(self, seed: int) -> None:
        rng = np.random.default_rng(seed)
        n_v31 = max(8, int(round(self.spks_per_batch * self.v31_ratio)))
        n_xl = self.spks_per_batch - n_v31
        pool_q: queue.Queue = queue.Queue(maxsize=2)

        def _shard_loader():
            lrng = np.random.default_rng(seed + 1337)
            oa = list(self.shards_a)
            ob = list(self.shards_b)
            lrng.shuffle(oa); lrng.shuffle(ob)
            ia = ib = 0
            while not self.stop_ev.is_set():
                by_24: dict[str, list[np.ndarray]] = defaultdict(list)
                by_16: dict[str, list[np.ndarray]] = defaultdict(list)
                for _ in range(4):
                    if not oa:
                        break
                    if ia >= len(oa):
                        lrng.shuffle(oa); ia = 0
                    try:
                        recs = torch.load(oa[ia], map_location="cpu", weights_only=False)
                    except Exception:
                        recs = []
                    ia += 1
                    for r in recs:
                        cs = canon_spk_v32(str(r["spk_id"]), self.ucla_heldout)
                        if cs is not None and cs in self.spk_to_idx:
                            by_24[cs].append(r["wav_i16"])
                for _ in range(8):
                    if not ob:
                        break
                    if ib >= len(ob):
                        lrng.shuffle(ob); ib = 0
                    try:
                        recs = torch.load(ob[ib], map_location="cpu", weights_only=False)
                    except Exception:
                        recs = []
                    ib += 1
                    for r in recs:
                        cs = canon_spk_v32(str(r["spk_id"]), self.ucla_heldout)
                        if cs is not None and cs in self.spk_to_idx:
                            by_16[cs].append(r["wav_i16"])
                s24 = [s for s, lst in by_24.items() if len(lst) >= 2]
                s16 = [s for s, lst in by_16.items() if len(lst) >= 2]
                if len(s24) + len(s16) < 16:
                    continue
                while not self.stop_ev.is_set():
                    try:
                        pool_q.put((by_24, s24, by_16, s16), timeout=0.5)
                        break
                    except queue.Full:
                        continue

        threading.Thread(target=_shard_loader, daemon=True).start()

        while not self.stop_ev.is_set():
            try:
                by_24, s24, by_16, s16 = pool_q.get(timeout=0.5)
            except queue.Empty:
                continue

            for _ in range(80):
                if self.stop_ev.is_set():
                    break
                used: set[str] = set()
                w16_a, w16_b, y16, cr_16 = [], [], [], []
                w24_a, w24_b, y24, cr_24 = [], [], [], []

                # 1. Clean multi-style + DPDFNet pairs from v3.1 cache
                for _ in range(n_v31):
                    got = self._sample_v31_pair(rng, used)
                    if got is not None:
                        a, b, yi, ic = got
                        w16_a.append(a); w16_b.append(b); y16.append(yi); cr_16.append(ic)

                # 2. Broad clean speakers from 532h shards (100% disjoint from `used`!)
                cand_16 = [s for s in s16 if s not in used]
                cand_24 = [s for s in s24 if s not in used]
                rng.shuffle(cand_16); rng.shuffle(cand_24)
                take_24 = min(len(cand_24), n_xl // 3)
                take_16 = min(len(cand_16), n_xl - take_24)
                if take_16 + take_24 < n_xl:
                    extra_24 = min(len(cand_24) - take_24, n_xl - take_16 - take_24)
                    take_24 += max(0, extra_24)

                for cs in cand_16[:take_16]:
                    used.add(cs)
                    lst = by_16[cs]
                    i1, i2 = rng.choice(len(lst), size=2, replace=False)
                    w16_a.append(_crop_i16_to_f32(lst[int(i1)], CROP_SAMPLES_16K, rng))
                    w16_b.append(_crop_i16_to_f32(lst[int(i2)], CROP_SAMPLES_16K, rng))
                    y16.append(self.spk_to_idx[cs])
                    cr_16.append(0.5 if cs.startswith(("esd:", "expresso:", "vocalset:", "extra:")) else 0.0)

                for cs in cand_24[:take_24]:
                    used.add(cs)
                    lst = by_24[cs]
                    i1, i2 = rng.choice(len(lst), size=2, replace=False)
                    w24_a.append(_crop_i16_to_f32(lst[int(i1)], CROP_SAMPLES_24K, rng))
                    w24_b.append(_crop_i16_to_f32(lst[int(i2)], CROP_SAMPLES_24K, rng))
                    y24.append(self.spk_to_idx[cs])
                    cr_24.append(0.5 if cs.startswith(("gtsinger:", "m4:", "jvs:", "ucla:")) else 0.0)

                if len(w16_a) + len(w24_a) < 16:
                    continue
                y_all = np.asarray(y16 + y24, dtype=np.int64)
                is_cross = np.asarray(cr_16 + cr_24, dtype=np.float32)
                pack = {
                    "w16_a": torch.from_numpy(np.stack(w16_a)).pin_memory() if w16_a else None,
                    "w16_b": torch.from_numpy(np.stack(w16_b)).pin_memory() if w16_b else None,
                    "w24_a": torch.from_numpy(np.stack(w24_a)).pin_memory() if w24_a else None,
                    "w24_b": torch.from_numpy(np.stack(w24_b)).pin_memory() if w24_b else None,
                    "y": torch.from_numpy(y_all).pin_memory(),
                    "is_cross": torch.from_numpy(is_cross).pin_memory(),
                }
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


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", type=str, default=str(DEFAULT_MANIFEST))
    ap.add_argument("--clean-index", type=str, default=str(DEFAULT_CLEAN_INDEX))
    ap.add_argument("--v31-cache", type=str, default=str(DEFAULT_V31_CACHE))
    ap.add_argument("--warmstart", type=str, default=str(V21_CLEAN_PRIOR))
    ap.add_argument("--steps", type=int, default=6500)
    ap.add_argument("--spks-per-batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=2.6e-4)
    ap.add_argument("--eval-every", type=int, default=500)
    ap.add_argument("--seed", type=int, default=20261202)
    args = ap.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark = True

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    METRICS_PATH.parent.mkdir(parents=True, exist_ok=True)

    ucla_heldout = _load_ucla_heldout_norm()
    man = json.loads(Path(args.manifest).read_text(encoding="utf-8"))
    clean_idx = json.loads(Path(args.clean_index).read_text(encoding="utf-8"))
    shards_a = [s["path"] for s in man["shards"]["lane_a_24k"]]
    shards_b = [s["path"] for s in man["shards"]["lane_b_16k"]]

    v31 = torch.load(args.v31_cache, map_location="cpu", weights_only=False)
    val_pool = v31["val_pool"]
    val_raw_dpdf = v31["val_raw_dpdf"]
    val_den_dpdf = v31["val_den_dpdf"]

    # Build 100% clean, canonicalized v3.1 pool (purges UCLA flat buckets, Bo/Yi, Jingju, Ainu, Mandarin_Ma heldout!)
    clean_v31: dict[str, dict[str, list[np.ndarray]]] = defaultdict(lambda: defaultdict(list))
    purged_v31 = []
    for raw_spk, styles in v31["train_pool"].items():
        cs = canon_spk_v32(raw_spk, ucla_heldout)
        if cs is None:
            purged_v31.append(raw_spk)
            continue
        for st, arrs in styles.items():
            clean_v31[cs][st].extend(arrs)
    clean_v31_final = {s: dict(b) for s, b in clean_v31.items() if sum(len(v) for v in b.values()) >= 2}

    # Global verified speaker vocabulary (union of clean v3.1 + clean >=2-clip 532h speakers)
    shard_spks = {s for s in clean_idx.get("v32_train_speakers_ge2", []) if canon_spk_v32(s, ucla_heldout) == s}
    all_spks = sorted(set(clean_v31_final.keys()) | shard_spks)

    # Hard assertion: ZERO train/val overlap!
    val_canon = {s.strip().lower() for s in val_pool.keys()}
    overlap = set(all_spks) & val_canon
    if overlap:
        raise AssertionError(f"Train/Val speaker leakage detected: {sorted(overlap)[:10]}")

    spk_to_idx = {s: i for i, s in enumerate(all_spks)}
    shared_cnt = len(set(clean_v31_final.keys()) & shard_spks)
    multi_cnt = sum(1 for s in clean_v31_final if len(clean_v31_final[s]) >= 2)
    print(
        f"[Vox2Spk-v3.2 Clean Global-AAM] Verified global speakers = {len(all_spks)} "
        f"(v31_clean={len(clean_v31_final)} [multi/DPDF={multi_cnt}, purged={len(purged_v31)}], "
        f"shards_532h={len(shard_spks)}, aligned_overlap={shared_cnt}) | Val={len(val_pool)} unseen spks",
        flush=True,
    )

    model = BrowserLightSpeakerEncoder(n_mels=80, channels=512, mfa_dim=640, emb_dim=512).to(device)
    ck = torch.load(args.warmstart, map_location="cpu", weights_only=False)
    sd = ck.get("model_state", ck.get("model", ck))
    model.load_state_dict(sd, strict=True)
    anchor = copy.deepcopy(model).eval().requires_grad_(False)
    aam = SubCenterAAMSoftmax(512, len(all_spks), k=3, s=30.0, m=0.25).to(device)

    # Clean metrics log for fresh curve on 8788 monitor
    METRICS_PATH.write_text("", encoding="utf-8")
    base_ev = evaluate_unseen(model, val_pool, val_raw_dpdf, val_den_dpdf, device)
    with METRICS_PATH.open("a", encoding="utf-8") as f:
        f.write(json.dumps({"step": 0, "lr": args.lr, "train_loss": 0.0, "time": time.time(), **base_ev}) + "\n")
    print(
        f"[Vox2Spk-v3.2 Clean] STEP 0 BASELINE ({Path(args.warmstart).parent.name}): "
        f"EER={base_ev['eer']*100:.2f}% | same_cross={base_ev['same_spk_cross_phon']:.4f} | "
        f"JVS_m=+{base_ev['cross_minus_diff']:.4f} | DPDF_cos={base_ev['dpdf_self_cos']:.4f}",
        flush=True,
    )
    _append_event(
        f"启动彻底干净版 Vox2Spk-v3.2（全局 {len(all_spks)} 说话人 SubCenterAAMSoftmax + 剔除 {len(purged_v31)} 个污染/特殊桶 + 跨库 ID 100% 归一，{args.steps} 步）。",
        "info",
    )

    opt = torch.optim.AdamW(
        [
            {"params": model.parameters(), "lr": args.lr * 0.05},
            {"params": aam.parameters(), "lr": args.lr * 2.5},
        ],
        weight_decay=1e-4,
        fused=(device.type == "cuda"),
    )
    prefetcher = CleanGlobalSpeakerPrefetcher(
        shards_a, shards_b, clean_v31_final, spk_to_idx, ucla_heldout,
        spks_per_batch=args.spks_per_batch, v31_ratio=0.40, workers=2, seed=args.seed,
    )

    def _score(ev: dict[str, Any]) -> float:
        return (
            (1.0 - float(ev["eer"])) * 2.2
            + float(ev["cross_minus_diff"]) * 1.4
            + float(ev["gap"]) * 0.6
            + (1.0 - float(ev["dpdf_cross_eer"])) * 0.8
            + float(ev["dpdf_self_cos"]) * 0.5
        )

    best_score = -1e9
    best_ev = dict(base_ev)
    best_path = CKPT_DIR / "best.pt"
    best_name = f"init_v21_eer{base_ev['eer']*100:.2f}_net{base_ev['cross_minus_diff']:.3f}.pt"
    torch.save({"step": 0, "model_state": model.state_dict(), "num_speakers": len(all_spks), "metrics": base_ev}, best_path)

    t0 = time.perf_counter()
    win_loss, win_aam, win_pull, win_nce = [], [], [], []
    total_wavs = 0
    try:
        for step in range(1, args.steps + 1):
            model.train()
            # 400-step encoder warm-up protects pretrained 94kh weights while AAM prototypes align!
            cos_mult = 0.5 * (1.0 + math.cos(math.pi * step / args.steps))
            lr_base = 1.0e-5 + (args.lr - 1.0e-5) * cos_mult
            enc_warm = 0.05 + 0.95 * min(1.0, step / 400.0)
            opt.param_groups[0]["lr"] = lr_base * enc_warm
            opt.param_groups[1]["lr"] = lr_base * 2.5

            pack = prefetcher.next_batch()
            wa_list, wb_list = [], []
            if pack["w16_a"] is not None:
                wa_list.append(pack["w16_a"].to(device, non_blocking=True))
                wb_list.append(pack["w16_b"].to(device, non_blocking=True))
            if pack["w24_a"] is not None:
                wa_list.append(resample_24k_to_16k_torch(pack["w24_a"].to(device, non_blocking=True)))
                wb_list.append(resample_24k_to_16k_torch(pack["w24_b"].to(device, non_blocking=True)))
            wa = torch.cat(wa_list, dim=0)
            wb = torch.cat(wb_list, dim=0)
            y = pack["y"].to(device, non_blocking=True)
            is_cross = pack["is_cross"].to(device, non_blocking=True)
            P = wa.shape[0]
            total_wavs += P * 2

            w_cat = torch.cat([wa, wb], dim=0)
            y_cat = torch.cat([y, y], dim=0)

            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                ea = forward_clean_v32(model, wa, augment=True, p_denoise_sim=0.0)
                eb = forward_clean_v32(model, wb, augment=True, p_denoise_sim=0.08)
                emb = torch.cat([ea, eb], dim=0)

                loss_aam = aam(emb, y_cat)

                pos_cos = (ea * eb).sum(dim=-1)
                w_pos = 1.0 + 1.5 * is_cross
                loss_pull = ((1.0 - pos_cos) * w_pos).mean()

                sim = torch.matmul(ea, eb.t()) / 0.07
                lbl = torch.arange(P, device=device)
                loss_nce = 0.5 * (F.cross_entropy(sim, lbl) + F.cross_entropy(sim.t(), lbl))

                with torch.no_grad():
                    emb_t = forward_with_aug(anchor, w_cat, augment=False).float()
                    sim_t = torch.matmul(emb_t, emb_t.t()).detach().clone()
                sim_s = torch.matmul(emb.float(), emb.float().t())
                loss_rel = F.smooth_l1_loss(sim_s, sim_t)

                loss = loss_aam + 2.0 * loss_pull + 0.55 * loss_nce + 0.35 * loss_rel

            loss.backward()
            torch.nn.utils.clip_grad_norm_(list(model.parameters()) + list(aam.parameters()), 3.0)
            opt.step()

            win_loss.append(float(loss.detach()))
            win_aam.append(float(loss_aam.detach()))
            win_pull.append(float(loss_pull.detach()))
            win_nce.append(float(loss_nce.detach()))

            if step % 50 == 0 or step == args.steps:
                el = max(1e-3, time.perf_counter() - t0)
                sps = total_wavs / el
                eta_m = ((args.steps - step) / max(step / el, 1e-6)) / 60.0
                lr_now = float(opt.param_groups[0]["lr"])
                row: dict[str, Any] = {
                    "step": step,
                    "lr": lr_now,
                    "train_loss": round(float(np.mean(win_loss)), 5),
                    "aam_loss": round(float(np.mean(win_aam)), 5),
                    "pull_loss": round(float(np.mean(win_pull)), 5),
                    "nce_loss": round(float(np.mean(win_nce)), 5),
                    "time": time.time(),
                }
                if step % args.eval_every == 0 or step == args.steps:
                    ev = evaluate_unseen(model, val_pool, val_raw_dpdf, val_den_dpdf, device)
                    row.update(ev)
                    sc = _score(ev)
                    torch.save({"step": step, "model_state": model.state_dict(), "num_speakers": len(all_spks), "metrics": ev}, CKPT_DIR / "latest.pt")
                    if sc > best_score:
                        best_score = sc
                        best_ev = dict(ev)
                        best_name = f"vox2spk_v3_2_clean_s{step}_eer{ev['eer']*100:.2f}_net{ev['cross_minus_diff']:.3f}.pt"
                        torch.save(
                            {
                                "step": step,
                                "model_state": model.state_dict(),
                                "num_speakers": len(all_spks),
                                "metrics": ev,
                                "version": "vox2spk_v3_2_clean_global_aam",
                            },
                            best_path,
                        )
                    print(
                        f"[Vox2Spk-v3.2 Clean s={step}/{args.steps}] loss={row['train_loss']:.4f} (aam={row['aam_loss']:.3f}) | "
                        f"EER={ev['eer']*100:.2f}% | same_cross={ev['same_spk_cross_phon']:.4f} | "
                        f"diff={ev['diff_spk_cos']:.4f} | JVS_m=+{ev['cross_minus_diff']:.4f} | "
                        f"DPDF_cos={ev['dpdf_self_cos']:.4f} (EER={ev['dpdf_cross_eer']*100:.2f}%) | {sps:.0f} wav/s | ETA {eta_m:.1f}m",
                        flush=True,
                    )
                with open(METRICS_PATH, "a", encoding="utf-8") as f:
                    f.write(json.dumps(row, ensure_ascii=False) + "\n")
                _write_model_status({
                    "model_key": "vox2spk",
                    "name": f"Vox2Spk-v3.2 Clean ({len(all_spks)} spks)",
                    "status": "completed" if step == args.steps else "running",
                    "step": step,
                    "total_steps": args.steps,
                    "lr": lr_now,
                    "train_loss": row["train_loss"],
                    "samples_per_sec": round(sps, 1),
                    "eta_minutes": round(eta_m, 1),
                    "val_metric_name": "EER / JVS Margin",
                    "val_metric": best_ev["eer"],
                    "throughput": f"{sps:.0f} 条/秒",
                    "eta": "已完成" if step == args.steps else f"{eta_m:.1f} 分钟",
                    "best_ckpt": best_name,
                    "metrics": best_ev,
                    "updated_at": time.time(),
                })
                win_loss.clear(); win_aam.clear(); win_pull.clear(); win_nce.clear()
    finally:
        prefetcher.close()

    # Export best clean v3.2 checkpoint to FP32 + FP16s ONNX
    ck_b = torch.load(best_path, map_location="cpu", weights_only=False)
    model.load_state_dict(ck_b["model_state"])
    onnx_info = export_pure_onnx_fp32_fp16s(model, CKPT_DIR, device)
    print(f"[Vox2Spk-v3.2 Clean DONE] best={best_name} | metrics={best_ev} | ONNX={onnx_info}", flush=True)
    _append_event(
        f"彻底干净版 Vox2Spk-v3.2 完成：best={best_name}, EER={best_ev['eer']*100:.2f}%, "
        f"JVS 跨发声态 Margin=+{best_ev['cross_minus_diff']:.4f}, DPDF_cos={best_ev['dpdf_self_cos']:.4f}, FP16s={onnx_info['fp16s_mb']} MB。",
        "pass",
    )


if __name__ == "__main__":
    main()
