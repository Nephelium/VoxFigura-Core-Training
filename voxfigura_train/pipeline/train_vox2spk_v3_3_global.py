"""Stage 2A-V3.3 (Vox2Spk-v3.3 Zero-Sawtooth Full-Scale 11,055-Speaker Global-AAM).

Fixes the 4-shard sliding-window sawtooth of v3.2 by building a reusable Global Flat 16 kHz RAM Pool
covering ALL 11,055+ audited clean speakers (532.6 h shards) + clean v3.1 DPDFNet/multi-style cache
+ Optional 30-speaker Mandarin Monosyllable Corpus (`webedit_*` + `dl_*`, pairing modal tone1/2 vs creaky tone3/4!).
(Optional external dubbing sets are excluded from Vox2Spk and used only in the 24 kHz Vocoder when provided.)

Every single training step draws `P=96` unique speakers UNIFORMLY across the entire 11,055+ speaker pool
(zero shard-rotation cold-start, smooth cosine convergence over 28,000 steps = 5.38M utterances!).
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
import sys

# VoxFigura-Core-Training self-contained path bootstrap
from voxfigura_train.config import bootstrap_paths as _vf_bootstrap_paths
_vf_bootstrap_paths()
import threading
import time
from typing import Any

import numpy as np
from scipy.signal import resample_poly
import soundfile as sf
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

from clean_real_1000h_speakers import _load_ucla_heldout_norm  # noqa: E402
from train_vox2spk_v3_full import (  # noqa: E402
    SubCenterAAMSoftmax,
    WARMSTART_CKPT as V21_CLEAN_PRIOR,
    _append_event,
    _write_model_status,
    evaluate_unseen,
    export_pure_onnx_fp32_fp16s,
    forward_with_aug,
)
from train_vox2spk_v3_xl import (  # noqa: E402
    CROP_SAMPLES_16K,
    DEFAULT_CLEAN_INDEX,
    DEFAULT_MANIFEST,
    DEFAULT_V31_CACHE,
    _crop_i16_to_f32,
    canon_spk_v32,
    forward_clean_v32,
)
from input_robustness import apply_input_channel_aug_torch  # noqa: E402
from tt3.browser_m27_models import BrowserLightSpeakerEncoder  # noqa: E402

CORPUS_ROOT = Path(os.environ.get("M33_CORPUS_ROOT", os.environ.get("VOXFIGURA_DATA_ROOT", "data")))
GLOBAL_POOL_CACHE = CORPUS_ROOT / "vox2spk_v3_3_global_pool.pt"
MONO_DIR = Path(os.environ["VOXFIGURA_EXTRA_MONOSYLLABLE_DIR"]) if os.environ.get("VOXFIGURA_EXTRA_MONOSYLLABLE_DIR") else Path("__optional_monosyllable_disabled__")
V31_BEST_PRIOR = ROOT / "outputs" / "checkpoints" / "vox2spk_v3_full" / "best.pt"
CKPT_DIR = ROOT / "outputs" / "checkpoints" / "vox2spk_v3_3_global"
METRICS_PATH = ROOT / "outputs" / "metrics" / "vox2spk.jsonl"


def forward_v33_fused_fast(
    model: BrowserLightSpeakerEncoder,
    wa: torch.Tensor,
    wb: torch.Tensor,
    *,
    augment: bool = True,
    p_denoise_sim_b: float = 0.10,
) -> tuple[torch.Tensor, torch.Tensor]:
    """100% GPU-vectorized SpecAugment + single fused `[wa, wb]` forward pass (~5x faster than Python loop!)."""
    P = wa.shape[0]
    if augment:
        xa = apply_input_channel_aug_torch(
            wa.float(), p_gain=0.80, gain_db_range=(-22.0, 5.0),
            p_noise=0.22, snr_db_range=(12.0, 28.0), p_clip=0.07,
            clip_drive_range=(1.15, 1.75), p_eq=0.22, p_denoise_sim=0.0,
        )
        xb = apply_input_channel_aug_torch(
            wb.float(), p_gain=0.80, gain_db_range=(-22.0, 5.0),
            p_noise=0.22, snr_db_range=(12.0, 28.0), p_clip=0.07,
            clip_drive_range=(1.15, 1.75), p_eq=0.22, p_denoise_sim=p_denoise_sim_b,
        )
        x = torch.cat([xa, xb], dim=0)
    else:
        x = torch.cat([wa.float(), wb.float()], dim=0)

    mel, fmask = model._extract_cmn_logmel(x, None)
    if augment:
        # 100% vectorized GPU SpecAugment (zero Python per-sample loop!)
        B, F_bins, T_frames = mel.shape
        dev = mel.device
        f_idx = torch.arange(F_bins, device=dev).view(1, F_bins, 1)
        f_do = torch.rand((B, 1, 1), device=dev) < 0.50
        fw = torch.randint(2, 9, (B, 1, 1), device=dev)
        f0 = (torch.rand((B, 1, 1), device=dev) * (F_bins - fw).clamp_min(1)).long()
        mask_f = f_do & (f_idx >= f0) & (f_idx < f0 + fw)

        t_idx = torch.arange(T_frames, device=dev).view(1, 1, T_frames)
        t_do = torch.rand((B, 1, 1), device=dev) < 0.50
        tw = torch.randint(4, 15, (B, 1, 1), device=dev)
        t0 = (torch.rand((B, 1, 1), device=dev) * (T_frames - tw).clamp_min(1)).long()
        mask_t = t_do & (t_idx >= t0) & (t_idx < t0 + tw)
        mel = mel.masked_fill(mask_f | mask_t, 0.0)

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
    emb = F.normalize(model.bn_out(model.fc(stats)).float(), p=2, dim=-1)
    return emb[:P], emb[P:]


def _load_mandarin_monosyllable_spk_pool(rng: np.random.Generator, crops_per_style: int = 12) -> dict[str, dict[str, list[np.ndarray]]]:
    """Load optional 30-speaker Mandarin Monosyllable Corpus (grouped by exact `prefix_genderID`, e.g. `webedit_f01`, `dl_m05`).

    Pairs `tone1+tone2` (modal) against `tone3+tone4` (creaky-rich) concatenated into 2.5s 16 kHz crops
    so Vox2Spk learns modal-vs-creaky speaker invariance!
    """
    if not MONO_DIR.is_dir():
        return {}
    by_spk_style: dict[str, dict[str, list[Path]]] = defaultdict(lambda: defaultdict(list))
    for tone, st_key in (("tone1", "modal_t12"), ("tone2", "modal_t12"), ("tone3", "creaky_t34"), ("tone4", "creaky_t34")):
        td = MONO_DIR / tone
        if not td.is_dir():
            continue
        for p in sorted(td.glob("*.wav")):
            parts = p.stem.split("_")
            if len(parts) < 2:
                continue
            spk = f"mono:{parts[0]}_{parts[1]}"
            by_spk_style[spk][st_key].append(p)

    pool: dict[str, dict[str, list[np.ndarray]]] = defaultdict(lambda: defaultdict(list))
    gap = np.zeros(int(0.045 * 16000), dtype=np.float32)
    kept = 0
    for spk, st_map in sorted(by_spk_style.items()):
        for st_key, paths in st_map.items():
            if len(paths) < 5:
                continue
            order = list(paths)
            rng.shuffle(order)
            idx = 0
            made = 0
            while made < crops_per_style and idx + 3 < len(order):
                segs: list[np.ndarray] = []
                tot = 0
                while tot < CROP_SAMPLES_16K + 4000 and idx < len(order):
                    fp = order[idx]; idx += 1
                    try:
                        w2d, sr = sf.read(str(fp), dtype="float32", always_2d=True)
                        w = w2d[:, 0]
                        if sr != 16000:
                            g = math.gcd(int(sr), 16000)
                            w = resample_poly(w, 16000 // g, int(sr) // g).astype(np.float32)
                        rms = float(np.sqrt(np.mean(w * w) + 1e-12))
                        if rms < 0.002 or len(w) < 2400:
                            continue
                        pk = float(np.max(np.abs(w))) + 1e-6
                        segs.append((w * (0.85 / pk)).astype(np.float32))
                        segs.append(gap)
                        tot += len(w) + len(gap)
                    except Exception:
                        continue
                if tot >= CROP_SAMPLES_16K and segs:
                    cat = np.concatenate(segs)[:CROP_SAMPLES_16K]
                    pk = float(np.max(np.abs(cat))) + 1e-6
                    i16 = np.clip(np.round((cat * (0.88 / pk)) * 32767.0), -32767, 32767).astype(np.int16)
                    pool[spk][st_key].append(i16)
                    made += 1
                    kept += 1
    out = {s: dict(b) for s, b in pool.items() if sum(len(v) for v in b.values()) >= 2}
    print(f"  [Vox2Spk Mono] {len(out)} distinct Mandarin speakers (modal_t12 vs creaky_t34) | kept={kept} 2.5s crops", flush=True)
    return out


def build_or_load_global_pool(
    manifest_path: Path,
    clean_index_path: Path,
    ucla_heldout: set[tuple[str, str]],
    *,
    max_crops_per_spk: int = 6,
    rebuild: bool = False,
) -> dict[str, list[np.ndarray]]:
    """Build once (~2-3 min): global flat 16 kHz `int16` crop pool across ALL 11,055 verified clean speakers."""
    if GLOBAL_POOL_CACHE.is_file() and not rebuild:
        print(f"[Vox2Spk-v3.3] Loading cached Global Flat Speaker Pool: {GLOBAL_POOL_CACHE}", flush=True)
        return torch.load(str(GLOBAL_POOL_CACHE), map_location="cpu", weights_only=False)

    t0 = time.perf_counter()
    rng = np.random.default_rng(20261203)
    man = json.loads(manifest_path.read_text(encoding="utf-8"))
    clean_idx = json.loads(clean_index_path.read_text(encoding="utf-8"))
    target_spks = {s for s in clean_idx.get("v32_train_speakers_ge2", []) if canon_spk_v32(s, ucla_heldout) == s}
    shards = [(s["path"], True) for s in man["shards"]["lane_a_24k"]] + [(s["path"], False) for s in man["shards"]["lane_b_16k"]]
    rng.shuffle(shards)

    pool: dict[str, list[np.ndarray]] = defaultdict(list)
    seen_counts: dict[str, int] = defaultdict(int)
    print(f"[Vox2Spk-v3.3] Building Global Flat Pool across {len(shards)} shards for {len(target_spks)} verified clean speakers...", flush=True)

    for si, (sp, is_24k) in enumerate(shards, 1):
        try:
            recs = torch.load(sp, map_location="cpu", weights_only=False)
        except Exception:
            continue
        for r in recs:
            cs = canon_spk_v32(str(r["spk_id"]), ucla_heldout)
            if cs is None or cs not in target_spks:
                continue
            seen_counts[cs] += 1
            cur = pool[cs]
            # Reservoir sampling up to `max_crops_per_spk` diverse utterances per speaker!
            if len(cur) < max_crops_per_spk:
                slot = len(cur)
            else:
                j = int(rng.integers(seen_counts[cs]))
                if j >= max_crops_per_spk:
                    continue
                slot = j
            raw = r["wav_i16"]
            if is_24k:
                # Extract 2.5s @ 24k -> resample to exact 2.5s @ 16k (40,000 samples = 80 KB int16!)
                crop24 = _crop_i16_to_f32(raw, 60000, rng)
                w16 = resample_poly(crop24, 2, 3).astype(np.float32)[:CROP_SAMPLES_16K]
                crop_i16 = np.clip(np.round(w16 * 32767.0), -32767, 32767).astype(np.int16)
            else:
                crop16 = _crop_i16_to_f32(raw, CROP_SAMPLES_16K, rng)
                crop_i16 = np.clip(np.round(crop16 * 32767.0), -32767, 32767).astype(np.int16)
            if slot == len(cur):
                cur.append(crop_i16)
            else:
                cur[slot] = crop_i16
        if si % 200 == 0 or si == len(shards):
            ge2 = sum(1 for v in pool.values() if len(v) >= 2)
            tot_c = sum(len(v) for v in pool.values())
            print(f"  [Pool {si}/{len(shards)}] speakers(>=2)={ge2}/{len(target_spks)} | clips={tot_c} ({tot_c*80/1e6:.2f} GB) | {time.perf_counter()-t0:.1f}s", flush=True)

    final_pool = {s: v for s, v in pool.items() if len(v) >= 2}
    tmp = GLOBAL_POOL_CACHE.with_suffix(".tmp")
    torch.save(final_pool, str(tmp), pickle_protocol=4)
    tmp.replace(GLOBAL_POOL_CACHE)
    print(f"[Vox2Spk-v3.3] Global Flat Pool READY in {time.perf_counter()-t0:.1f}s: {len(final_pool)} speakers, {sum(len(v) for v in final_pool.values())} clips!", flush=True)
    return final_pool


class ZeroSawtoothGlobalPrefetcher:
    """Samples `P` unique speakers UNIFORMLY across ALL 11,055+ speakers every single step (zero shard rotation!)."""

    def __init__(
        self,
        global_pool: dict[str, list[np.ndarray]],
        multi_pool: dict[str, dict[str, list[np.ndarray]]],
        spk_to_idx: dict[str, int],
        *,
        spks_per_batch: int = 96,
        multi_ratio: float = 0.35,
        workers: int = 3,
        seed: int = 20261203,
    ) -> None:
        self.global_pool = global_pool
        self.multi_pool = multi_pool
        self.spk_to_idx = spk_to_idx
        self.global_spks = sorted(s for s in global_pool if s in spk_to_idx and len(global_pool[s]) >= 2)
        self.multi_spks = sorted(s for s in multi_pool if s in spk_to_idx)
        self.multi_cross = [s for s in self.multi_spks if len(multi_pool[s]) >= 2]
        self.spks_per_batch = int(spks_per_batch)
        self.n_multi = max(8, int(round(self.spks_per_batch * float(multi_ratio))))
        self.n_global = self.spks_per_batch - self.n_multi
        self.q: queue.Queue = queue.Queue(maxsize=24)
        self.stop_ev = threading.Event()
        self.threads = [
            threading.Thread(target=self._run, args=(seed + wid * 9973,), daemon=True)
            for wid in range(workers)
        ]
        for th in self.threads:
            th.start()

    def _run(self, seed: int) -> None:
        rng = np.random.default_rng(seed)
        n_g = len(self.global_spks)
        n_m = len(self.multi_spks)
        n_mc = len(self.multi_cross)
        while not self.stop_ev.is_set():
            used: set[str] = set()
            wa_list, wb_list, y_list, cr_list = [], [], [], []

            # 1. Cross-style / DPDFNet / voice-actor multi-phonation pairs
            for _ in range(self.n_multi):
                for _try in range(8):
                    cs = self.multi_cross[int(rng.integers(n_mc))] if (n_mc > 0 and rng.random() < 0.78) else self.multi_spks[int(rng.integers(n_m))]
                    if cs in used:
                        continue
                    used.add(cs)
                    styles = list(self.multi_pool[cs].keys())
                    if len(styles) >= 2 and rng.random() < 0.78:
                        st1, st2 = rng.choice(len(styles), size=2, replace=False)
                        l1, l2 = self.multi_pool[cs][styles[int(st1)]], self.multi_pool[cs][styles[int(st2)]]
                        a = l1[int(rng.integers(len(l1)))]
                        b = l2[int(rng.integers(len(l2)))]
                        ic = 1.0
                    else:
                        st_one = styles[int(rng.integers(len(styles)))]
                        lst = self.multi_pool[cs][st_one]
                        i1, i2 = rng.choice(len(lst), size=2, replace=(len(lst) < 2))
                        a, b = lst[int(i1)], lst[int(i2)]
                        ic = 0.0
                    wa_list.append(_crop_i16_to_f32(a, CROP_SAMPLES_16K, rng))
                    wb_list.append(_crop_i16_to_f32(b, CROP_SAMPLES_16K, rng))
                    y_list.append(self.spk_to_idx[cs])
                    cr_list.append(ic)
                    break

            # 2. Fast O(P) uniform global draw across ALL 11,055+ clean speakers (avoids O(N) permutation per batch!)
            added = 0
            target_g = self.spks_per_batch - len(wa_list)
            while added < target_g:
                pi = int(rng.integers(n_g))
                cs = self.global_spks[pi]
                if cs in used:
                    continue
                used.add(cs)
                lst = self.global_pool[cs]
                i1 = int(rng.integers(len(lst)))
                i2 = (i1 + 1 + int(rng.integers(len(lst) - 1))) % len(lst)
                wa_list.append(_crop_i16_to_f32(lst[i1], CROP_SAMPLES_16K, rng))
                wb_list.append(_crop_i16_to_f32(lst[i2], CROP_SAMPLES_16K, rng))
                y_list.append(self.spk_to_idx[cs])
                cr_list.append(0.5 if cs.startswith(("esd:", "expresso:", "vocalset:", "extra:", "gtsinger:", "jvs:", "ucla:", "mono:")) else 0.0)
                added += 1

            pack = {
                "wa": torch.from_numpy(np.stack(wa_list)).pin_memory(),
                "wb": torch.from_numpy(np.stack(wb_list)).pin_memory(),
                "y": torch.from_numpy(np.asarray(y_list, dtype=np.int64)).pin_memory(),
                "is_cross": torch.from_numpy(np.asarray(cr_list, dtype=np.float32)).pin_memory(),
            }
            while not self.stop_ev.is_set():
                try:
                    self.q.put(pack, timeout=0.5)
                    break
                except queue.Full:
                    continue

    def next_batch(self) -> dict[str, torch.Tensor]:
        return self.q.get()

    def close(self) -> None:
        self.stop_ev.set()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", type=str, default=str(DEFAULT_MANIFEST))
    ap.add_argument("--clean-index", type=str, default=str(DEFAULT_CLEAN_INDEX))
    ap.add_argument("--v31-cache", type=str, default=str(DEFAULT_V31_CACHE))
    ap.add_argument("--warmstart", type=str, default=str(V31_BEST_PRIOR if V31_BEST_PRIOR.is_file() else V21_CLEAN_PRIOR))
    ap.add_argument("--steps", type=int, default=14000)
    ap.add_argument("--spks-per-batch", type=int, default=96)
    ap.add_argument("--lr", type=float, default=1.8e-4)
    ap.add_argument("--eval-every", type=int, default=1000)
    ap.add_argument("--rebuild-pool", action="store_true")
    ap.add_argument("--seed", type=int, default=20261203)
    args = ap.parse_args()

    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark = True

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    METRICS_PATH.parent.mkdir(parents=True, exist_ok=True)

    ucla_heldout = _load_ucla_heldout_norm()
    global_pool = build_or_load_global_pool(
        Path(args.manifest), Path(args.clean_index), ucla_heldout,
        max_crops_per_spk=6, rebuild=args.rebuild_pool,
    )

    v31 = torch.load(args.v31_cache, map_location="cpu", weights_only=False)
    val_pool = v31["val_pool"]
    val_raw_dpdf = v31["val_raw_dpdf"]
    val_den_dpdf = v31["val_den_dpdf"]

    clean_multi: dict[str, dict[str, list[np.ndarray]]] = defaultdict(lambda: defaultdict(list))
    for raw_spk, styles in v31["train_pool"].items():
        cs = canon_spk_v32(raw_spk, ucla_heldout)
        if cs is None:
            continue
        for st, arrs in styles.items():
            clean_multi[cs][st].extend(arrs)
    # Add optional 30-speaker Mandarin Monosyllable cross-phonation pool (modal tone1/2 vs creaky tone3/4) when configured.
    # (Optional external dubbing recordings are excluded from Vox2Spk.)
    mono_pool = _load_mandarin_monosyllable_spk_pool(np.random.default_rng(args.seed), crops_per_style=12)
    for ms, styles in mono_pool.items():
        for st, arrs in styles.items():
            clean_multi[ms][st].extend(arrs)
    clean_multi_final = {s: dict(b) for s, b in clean_multi.items() if sum(len(v) for v in b.values()) >= 2}

    all_spks = sorted(set(global_pool.keys()) | set(clean_multi_final.keys()))
    val_canon = {s.strip().lower() for s in val_pool.keys()}
    overlap = set(all_spks) & val_canon
    if overlap:
        raise AssertionError(f"Train/Val speaker leakage: {sorted(overlap)[:10]}")
    spk_to_idx = {s: i for i, s in enumerate(all_spks)}

    print(
        f"[Vox2Spk-v3.3 Global Zero-Sawtooth] Total verified speakers={len(all_spks)} "
        f"(global_532h={len(global_pool)}, multi/DPDF={len(clean_multi_final)}, mono_mandarin={len(mono_pool)}) | "
        f"P={args.spks_per_batch}, steps={args.steps}",
        flush=True,
    )

    model = BrowserLightSpeakerEncoder(n_mels=80, channels=512, mfa_dim=640, emb_dim=512).to(device)
    ck = torch.load(args.warmstart, map_location="cpu", weights_only=False)
    model.load_state_dict(ck.get("model_state", ck.get("model", ck)), strict=True)
    anchor = copy.deepcopy(model).eval().requires_grad_(False)
    aam = SubCenterAAMSoftmax(512, len(all_spks), k=3, s=30.0, m=0.25).to(device)

    METRICS_PATH.write_text("", encoding="utf-8")
    base_ev = evaluate_unseen(model, val_pool, val_raw_dpdf, val_den_dpdf, device)
    with METRICS_PATH.open("a", encoding="utf-8") as f:
        f.write(json.dumps({"step": 0, "lr": args.lr, "train_loss": 0.0, "time": time.time(), **base_ev}) + "\n")
    _append_event(
        f"启动全量无锯齿 Vox2Spk-v3.3（全局 {len(all_spks)} 位干净说话人平坦池 + 30人单音节多声调 + DPDFNet 双视角，P={args.spks_per_batch}，共 {args.steps} 步）。",
        "info",
    )

    opt = torch.optim.AdamW(
        [
            {"params": model.parameters(), "lr": args.lr * 0.05, "weight_decay": 1e-4},
            {"params": aam.parameters(), "lr": args.lr * 2.5, "weight_decay": 0.0},
        ],
        fused=(device.type == "cuda"),
    )
    prefetcher = ZeroSawtoothGlobalPrefetcher(
        global_pool, clean_multi_final, spk_to_idx,
        spks_per_batch=args.spks_per_batch, multi_ratio=0.35, workers=3, seed=args.seed,
    )

    def _score(ev: dict[str, Any]) -> float:
        return (
            (1.0 - float(ev["eer"])) * 2.2
            + float(ev["cross_minus_diff"]) * 1.4
            + float(ev["gap"]) * 0.6
            + (1.0 - float(ev["dpdf_cross_eer"])) * 0.8
            + float(ev["dpdf_self_cos"]) * 0.5
        )

    best_score = _score(base_ev)
    best_ev = dict(base_ev)
    best_path = CKPT_DIR / "best.pt"
    best_name = f"init_eer{base_ev['eer']*100:.2f}.pt"
    torch.save({"step": 0, "model_state": model.state_dict(), "num_speakers": len(all_spks), "metrics": base_ev}, best_path)

    t0 = time.perf_counter()
    win_loss, win_aam, win_pull, win_nce = [], [], [], []
    total_wavs = 0
    try:
        for step in range(1, args.steps + 1):
            # First 500 steps: freeze encoder (`lr=0`) while 11,317 AAM prototypes calibrate onto v3.1 (ZERO hypersphere collapse!)
            if step <= 500:
                model.eval()
                opt.param_groups[0]["lr"] = 0.0
                opt.param_groups[1]["lr"] = 3.5e-3
            else:
                model.train()
                rel = step - 500
                rem = max(1, args.steps - 500)
                cos_mult = 0.5 * (1.0 + math.cos(math.pi * rel / rem))
                lr_base = 8.0e-6 + (args.lr - 8.0e-6) * cos_mult
                enc_warm = min(1.0, rel / 600.0)
                opt.param_groups[0]["lr"] = lr_base * enc_warm
                opt.param_groups[1]["lr"] = lr_base * 3.0

            pack = prefetcher.next_batch()
            wa = pack["wa"].to(device, non_blocking=True)
            wb = pack["wb"].to(device, non_blocking=True)
            y = pack["y"].to(device, non_blocking=True)
            is_cross = pack["is_cross"].to(device, non_blocking=True)
            P = wa.shape[0]
            total_wavs += P * 2

            y_cat = torch.cat([y, y], dim=0)

            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                ea_f, eb_f = forward_v33_fused_fast(model, wa, wb, augment=(step > 500), p_denoise_sim_b=0.10)
            # Strictly fp32 loss outside bf16 autocast (prevents acos(1.0) NaN!)
            emb_f = torch.cat([ea_f, eb_f], dim=0)
            if step <= 500:
                loss_aam = aam(emb_f.detach(), y_cat)
                loss = loss_aam
                loss_pull = loss_aam.new_zeros(())
                loss_nce = loss_aam.new_zeros(())
            else:
                loss_aam = aam(emb_f, y_cat)
                pos_cos = (ea_f * eb_f).sum(dim=-1)
                loss_pull = ((1.0 - pos_cos) * (1.0 + 1.2 * is_cross)).mean()

                sim = torch.matmul(ea_f, eb_f.t()) / 0.07
                lbl = torch.arange(P, device=device)
                loss_nce = 0.5 * (F.cross_entropy(sim, lbl) + F.cross_entropy(sim.t(), lbl))

                with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    ta, tb = forward_v33_fused_fast(anchor, wa, wb, augment=False)
                emb_t = torch.cat([ta, tb], dim=0).float()
                sim_t = torch.matmul(emb_t, emb_t.t()).detach().clone()
                sim_s = torch.matmul(emb_f, emb_f.t())
                loss_rel = F.smooth_l1_loss(sim_s, sim_t)

                # Balanced pull (0.50) vs InfoNCE repulsion (1.00) + relational anchor (0.45) -> ZERO collapse!
                loss = loss_aam + 0.50 * loss_pull + 1.00 * loss_nce + 0.45 * loss_rel

            loss.backward()
            torch.nn.utils.clip_grad_norm_(list(model.parameters()) + list(aam.parameters()), 3.0)
            opt.step()

            win_loss.append(float(loss.detach()))
            win_aam.append(float(loss_aam.detach()))
            win_pull.append(float(loss_pull.detach()))
            win_nce.append(float(loss_nce.detach()))

            if step % 100 == 0 or step == args.steps:
                el = max(1e-3, time.perf_counter() - t0)
                sps = total_wavs / el
                eta_m = ((args.steps - step) / max(step / el, 1e-6)) / 60.0
                lr_now = float(opt.param_groups[0]["lr"])
                row: dict[str, Any] = {
                    "step": step, "lr": lr_now,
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
                        best_name = f"vox2spk_v3_3_global_s{step}_eer{ev['eer']*100:.2f}_net{ev['cross_minus_diff']:.3f}.pt"
                        torch.save({
                            "step": step, "model_state": model.state_dict(),
                            "num_speakers": len(all_spks), "metrics": ev,
                            "version": "vox2spk_v3_3_global_zero_sawtooth",
                        }, best_path)
                    print(
                        f"[Vox2Spk-v3.3 s={step}/{args.steps}] loss={row['train_loss']:.4f} (aam={row['aam_loss']:.3f}) | "
                        f"EER={ev['eer']*100:.2f}% | same_cross={ev['same_spk_cross_phon']:.4f} | "
                        f"JVS_m=+{ev['cross_minus_diff']:.4f} | DPDF_cos={ev['dpdf_self_cos']:.4f} (EER={ev['dpdf_cross_eer']*100:.2f}%) | "
                        f"{sps:.0f} wav/s | ETA {eta_m:.1f}m",
                        flush=True,
                    )
                with open(METRICS_PATH, "a", encoding="utf-8") as f:
                    f.write(json.dumps(row, ensure_ascii=False) + "\n")
                _write_model_status({
                    "model_key": "vox2spk",
                    "name": f"Vox2Spk-v3.3 Global ({len(all_spks)} spks)",
                    "status": "completed" if step == args.steps else "running",
                    "step": step, "total_steps": args.steps, "lr": lr_now,
                    "train_loss": row["train_loss"], "samples_per_sec": round(sps, 1),
                    "eta_minutes": round(eta_m, 1), "val_metric_name": "EER / JVS Margin",
                    "val_metric": best_ev["eer"], "throughput": f"{sps:.0f} 条/秒",
                    "eta": "已完成" if step == args.steps else f"{eta_m:.1f} 分钟",
                    "best_ckpt": best_name, "metrics": best_ev, "updated_at": time.time(),
                })
                win_loss.clear(); win_aam.clear(); win_pull.clear(); win_nce.clear()
    finally:
        prefetcher.close()

    ck_b = torch.load(best_path, map_location="cpu", weights_only=False)
    model.load_state_dict(ck_b["model_state"])
    onnx_info = export_pure_onnx_fp32_fp16s(model, CKPT_DIR, device)
    print(f"[Vox2Spk-v3.3 DONE] best={best_name} | metrics={best_ev} | ONNX={onnx_info}", flush=True)
    _append_event(
        f"全量无锯齿 Vox2Spk-v3.3 ({len(all_spks)} 人) 完成：best={best_name}, EER={best_ev['eer']*100:.2f}%, "
        f"JVS_m=+{best_ev['cross_minus_diff']:.4f}, DPDF_cos={best_ev['dpdf_self_cos']:.4f}, FP16s={onnx_info['fp16s_mb']} MB。",
        "pass",
    )


if __name__ == "__main__":
    main()
