"""Stage 4: Final Vox2Tract-M33 Inversion Teacher Fine-Tuning (Physical + Real-Speaker Flywheel + 3-State Robustness).

Warm-starts from Stage 1 best.pt (R2=0.792, M27-beating physical anchor) and trains over:
  - 50% Original Physical VTL M33 Total Corpus (464.45 h) -> locks exact 33-dim & 65-dim area physics (zero drift!)
  - 50% Stage 3 De-mechanized Real-Speaker Flywheel (~20,000 realistic 24k->16k clips with exact 33-dim ground truth,
        including ~20% offline 3-gate verified DPDFNet clips!)
  - Input-side realistic recording robustness (applied ONLY to non-DPDFNet clean clips via input_robustness.py):
        * ~55% clean (mild realistic gain -18..+3 dB)
        * ~25% mild room/mic noise (SNR 12..28 dB) + spectral tilt + wide -24..+6 dB gain
        * ~20% verified 3-gate DPDFNet clips (untouched by extra noise!)
        * ~9% mild clipping overdrive (1.18..1.85x)

Streams live curves & physiological gate metrics (UCLA-EGG Gates 2/3, USC-TIMIT EMA Gate 4, Pack C crosstalk)
to http://127.0.0.1:8788/ (outputs/models/inverter.json & metrics/inverter.jsonl).
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import json
import math
import os
from pathlib import Path
import queue
import sys

# VoxFigura-Core-Training self-contained path bootstrap
from voxfigura_train.config import bootstrap_paths as _vf_bootstrap_paths
_vf_bootstrap_paths()
import threading
import time
from typing import Any
from uuid import uuid4

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent
REPO_ROOT = ROOT.parents[1]
M42_DIR = ROOT / "__unused_m42__"
TT3_BUNDLE = REPO_ROOT / "engine" / "model_bundle" / "src"
for p in (str(ROOT), str(M42_DIR), str(TT3_BUNDLE)):
    if Path(p).is_dir() and p not in sys.path:
        sys.path.insert(0, p)

from input_robustness import apply_input_channel_aug_torch  # noqa: E402
from m33_contract import M33_INDEX as IDX, M33_NAMES, normalize_m33  # noqa: E402
from tract2vox_conformer_24k import (  # noqa: E402
    ConformerGlottisVocos24k,
    HOP_16K,
    HOP_24K,
    MultiScaleMelLossBand,
    SR_16K,
    SR_24K,
    resample_24k_to_16k_torch,
)
from train_m33_inverter import (  # noqa: E402
    FrozenWavLM25,
    HOP,
    MAX_FRAMES,
    TorchAcoustic165Frontend,
    Vox2TractM33Teacher,
    collate_mixed_length,
    compute_m33_loss,
    prepare_physio_benchmark_cache,
    read_shard_clips,
    run_full_evaluation,
)
from wide_f0_frontend import compute_pitch_cues_torch, run_gate5_probe  # noqa: E402

CORPUS_ROOT = Path(os.environ.get("M33_CORPUS_ROOT", os.environ.get("VOXFIGURA_DATA_ROOT", "data")))
MANIFEST_PATH = CORPUS_ROOT / "manifest.json"
FLYWHEEL_MANIFEST = CORPUS_ROOT / "shards_stage3_flywheel" / "manifest_flywheel.json"
STAGE1_BEST = ROOT / "outputs" / "checkpoints" / "vox2tract_m33_stage1" / "best.pt"
OUTPUTS_DIR = ROOT / "outputs"
CKPT_DIR = OUTPUTS_DIR / "checkpoints" / "vox2tract_m33_stage4_final"
METRICS_PATH = OUTPUTS_DIR / "metrics" / "inverter.jsonl"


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


def read_flywheel_shard(entry: dict[str, Any]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    with np.load(entry["path"], allow_pickle=False) as d:
        pcm = d["pcm"]
        scale = d["pcm_scale"].astype(np.float32)
        phys_all = d["m33"].astype(np.float32)
        mask_all = d["mask"].astype(bool)
        f0_all = d["f0_hz"].astype(np.float32)
        vf0_all = d["valid_f0"].astype(bool)
        ar_all = d["areas65_log1p"].astype(np.float32)
        has_ar = d["has_area"].astype(bool)
        is_dp = d["is_dpdfnet"].astype(bool)
        for i in range(len(pcm)):
            out.append({
                "wav": (pcm[i].astype(np.float32) * scale[i]).copy(),
                "lbl": normalize_m33(phys_all[i]),
                "mask": mask_all[i].copy(),
                "f0": f0_all[i].copy(),
                "vf0": vf0_all[i].copy(),
                "areas": ar_all[i].copy(),
                "has_area": bool(has_ar[i]),
                "quad_gid": 0,
                "is_dpdfnet": bool(is_dp[i]),
            })
    return out


class Stage4HybridPrefetcher:
    """50% Physical VTL M33 + 50% Stage 3 De-mechanized Real-Speaker Flywheel (3 length buckets, 6 workers)."""

    def __init__(
        self,
        phys_shards: list[dict[str, Any]],
        fly_shards: list[dict[str, Any]],
        *,
        batch_size: int = 32,
        flywheel_ratio: float = 0.50,
        narrow_weight: float = 0.12,
        workers: int = 6,
        seed: int = 20261206,
    ) -> None:
        self.by_fam: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for s in phys_shards:
            self.by_fam[s["source_family"]].append(s)
        raw_w = {
            "m33_g2019_shim_50h": 0.34,
            "m36_g2019_primary": 0.38,
            "m36_matched_pair": 0.04,
            "m27_g2025_180h": 0.12,
            "m33_narrow_ipa_trill": float(narrow_weight),
        }
        self.fams = [k for k in raw_w if self.by_fam.get(k)]
        ws = np.array([raw_w[k] for k in self.fams], dtype=np.float64)
        self.probs = ws / ws.sum()
        self.fly_shards = list(fly_shards)
        self.batch_size = int(batch_size)
        self.flywheel_ratio = float(flywheel_ratio)
        self.seed = int(seed)
        self.q: queue.Queue[dict[str, np.ndarray]] = queue.Queue(maxsize=24)
        self.stop_ev = threading.Event()
        self.threads = [threading.Thread(target=self._worker, args=(wi,), daemon=True) for wi in range(workers)]
        for t in self.threads:
            t.start()

    @staticmethod
    def _bucket_of(T: int) -> int:
        if T <= 100:
            return 0
        if T <= 150:
            return 1
        return 2

    def _worker(self, wi: int) -> None:
        rng = np.random.default_rng(self.seed + wi * 9973)
        buckets: list[list[dict[str, Any]]] = [[], [], []]
        while not self.stop_ev.is_set():
            if max(len(b) for b in buckets) < self.batch_size * 2:
                try:
                    if self.fly_shards and float(rng.random()) < self.flywheel_ratio:
                        sh = self.fly_shards[int(rng.integers(len(self.fly_shards)))]
                        clips = read_flywheel_shard(sh)
                    else:
                        fam = self.fams[int(rng.choice(len(self.fams), p=self.probs))]
                        sh = self.by_fam[fam][int(rng.integers(len(self.by_fam[fam])))]
                        clips = read_shard_clips(sh, rng, max_clips=None)
                        for c in clips:
                            c["is_dpdfnet"] = False
                    for c in clips:
                        buckets[self._bucket_of(len(c["lbl"]))].append(c)
                except Exception:
                    continue
                continue

            ready = [bi for bi, b in enumerate(buckets) if len(b) >= self.batch_size]
            if not ready:
                continue
            bi = int(rng.choice(ready))
            pool = buckets[bi]
            # Mix clips from pool
            chosen_idx = rng.choice(len(pool), size=self.batch_size, replace=False)
            chosen_set = set(int(i) for i in chosen_idx)
            batch_clips = [pool[int(i)] for i in chosen_idx]
            buckets[bi] = [c for idx, c in enumerate(pool) if idx not in chosen_set]

            batch = collate_mixed_length(batch_clips, rng, training=True)
            batch["is_dpdfnet"] = np.array([bool(c.get("is_dpdfnet", False)) for c in batch_clips], dtype=bool)
            while not self.stop_ev.is_set():
                try:
                    self.q.put(batch, timeout=0.5)
                    break
                except queue.Full:
                    continue

    def next_batch(self) -> dict[str, np.ndarray]:
        return self.q.get()

    def close(self) -> None:
        self.stop_ev.set()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=14000)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--eval-every", type=int, default=1000)
    ap.add_argument("--lr", type=float, default=1.0e-4)
    ap.add_argument("--flywheel-ratio", type=float, default=0.50)
    ap.add_argument("--warmstart", type=str, default=str(STAGE1_BEST))
    ap.add_argument("--flywheel-manifest", type=str, default=str(FLYWHEEL_MANIFEST))
    ap.add_argument("--ckpt-dir", type=str, default=str(CKPT_DIR))
    ap.add_argument("--abs-voc-ckpt", type=str, default="")
    ap.add_argument("--real-cache", type=str, default="")
    ap.add_argument("--real-shard-manifest", type=str, default="")
    ap.add_argument("--abs-every", type=int, default=4)
    ap.add_argument("--abs-weight", type=float, default=0.35)
    ap.add_argument("--abs-bs", type=int, default=12)
    ap.add_argument("--narrow-weight", type=float, default=0.14)
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark = True

    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    train_shards = [s for s in manifest["shards"] if s["split"] == "train"]
    dev_shards = [s for s in manifest["shards"] if s["split"] == "dev"]
    # Auto-include 8h 12/12 Calibrated Narrow-IPA + Physiological Trill/Tap Pack when available!
    narrow_man_p = MANIFEST_PATH.parent / "shards_m33_narrow_trill_8h" / "manifest_narrow_trill.json"
    n_narrow_tr = 0
    if narrow_man_p.is_file():
        nman = json.loads(narrow_man_p.read_text(encoding="utf-8"))
        for sh in nman.get("shards", []):
            sh_e = dict(sh)
            sh_e.setdefault("source_family", "m33_narrow_ipa_trill")
            sh_e.setdefault("format", "m33_arrays_npz_33d")
            sh_e.setdefault("supervised_mask_33", [1] * 33)
            if sh_e.get("split") == "train":
                train_shards.append(sh_e)
                n_narrow_tr += 1
            else:
                dev_shards.append(sh_e)
        print(f"[Stage 4 Final] Included Narrow-IPA + Trill supplement: {n_narrow_tr} train shards (w={args.narrow_weight})", flush=True)
    fly_meta = json.loads(Path(args.flywheel_manifest).read_text(encoding="utf-8"))
    fly_shards = fly_meta["shards"]
    ckpt_dir = Path(args.ckpt_dir)
    print(
        f"[Stage 4 Final] Phys train={len(train_shards)} shards | Flywheel={len(fly_shards)} shards "
        f"({fly_meta['total_clips']} clips / {fly_meta['total_hours']} h, DPDFNet={fly_meta['dpdf_ok']})",
        flush=True,
    )

    # Optional Real-Human Acoustic Analysis-by-Synthesis critic (frozen Full-Scale Tract2Vox-M33-24k!)
    abs_gen = None
    abs_mel24 = None
    abs_mel16 = None
    real_lane_a: list[dict[str, Any]] = []
    real_lane_b: list[dict[str, Any]] = []
    abs_stream = None
    has_real_src = bool(
        (args.real_shard_manifest and Path(args.real_shard_manifest).is_file())
        or (args.real_cache and Path(args.real_cache).is_file())
    )
    if args.abs_voc_ckpt and has_real_src and Path(args.abs_voc_ckpt).is_file():
        abs_gen = ConformerGlottisVocos24k().to(device).eval()
        vck = torch.load(args.abs_voc_ckpt, map_location=device, weights_only=False)
        abs_gen.load_state_dict(vck.get("gen_ema", vck["gen"]), strict=True)
        abs_gen.requires_grad_(False)
        abs_mel24 = MultiScaleMelLossBand(
            sr=SR_24K, f_max=11800.0,
            specs=((2048, 480, 2048, 128), (1024, 240, 1024, 96), (512, 120, 512, 64)),
        ).to(device)
        abs_mel16 = MultiScaleMelLossBand(
            sr=SR_16K, f_max=7600.0,
            specs=((1024, 256, 1024, 80), (512, 128, 512, 64), (256, 64, 256, 48)),
        ).to(device)
        if args.real_shard_manifest and Path(args.real_shard_manifest).is_file():
            from real_1000h_stream import StreamingRealAbSPrefetcher
            abs_stream = StreamingRealAbSPrefetcher(
                args.real_shard_manifest, batch_size=args.abs_bs, crop_f=64, lane_a_prob=0.50, workers=2,
            )
            print(
                f"[Stage 4 AbS-XL] Streaming Real-Human AbS every {args.abs_every} steps "
                f"({abs_stream.total_hours:.1f} h clean shards, bs={args.abs_bs}, w={args.abs_weight})",
                flush=True,
            )
        else:
            rc = torch.load(args.real_cache, map_location="cpu", weights_only=False)
            real_lane_a = rc.get("lane_a", [])
            real_lane_b = rc.get("lane_b", [])
            del rc
            print(
                f"[Stage 4 AbS] Enabled Real-Human Analysis-by-Synthesis every {args.abs_every} steps "
                f"(Lane A={len(real_lane_a)}, Lane B={len(real_lane_b)}, w={args.abs_weight})",
                flush=True,
            )

    wavlm = FrozenWavLM25()
    ac_fe = TorchAcoustic165Frontend(device)
    model = Vox2TractM33Teacher().to(device)

    ck = torch.load(args.warmstart, map_location=device, weights_only=False)
    sd = ck.get("model_state", ck.get("model", ck))
    model.load_state_dict(sd, strict=True)
    step_offset = int(ck.get("step", 35000))
    # Keep a frozen lightweight anchor copy (~65 MB VRAM) so streaming AbS needs ZERO offline Pass-1 teacher tagging!
    import copy as _copy
    abs_anchor_inv = _copy.deepcopy(model).eval().requires_grad_(False) if abs_gen is not None else None
    print(f"[Stage 4 Final] Warm-started from {Path(args.warmstart).name} (prev step={step_offset})", flush=True)

    # Stratified 57-shard fixed dev subset matching Stage 1
    by_fam_dev: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for s in dev_shards:
        by_fam_dev[s["source_family"]].append(s)
    fixed_dev_shards: list[dict[str, Any]] = []
    for fam, cap in (("m33_g2019_shim_50h", 24), ("m36_g2019_primary", 20), ("m36_matched_pair", 3), ("m27_g2025_180h", 10)):
        lst = sorted(by_fam_dev.get(fam, []), key=lambda x: x["path"])
        if lst:
            step_k = max(1, len(lst) // cap)
            fixed_dev_shards.extend(lst[::step_k][:cap])
    physio = prepare_physio_benchmark_cache()
    gate5_cached = run_gate5_probe()
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4, fused=(device.type == "cuda"))

    def _lr_at(rel_step: int) -> float:
        warm = min(1.0, (rel_step + 1) / 400.0)
        prog = min(1.0, rel_step / max(1, args.steps))
        return 1.0e-5 + (args.lr - 1.0e-5) * 0.5 * (1.0 + math.cos(math.pi * prog)) * warm

    # Initial baseline eval on Stage 1 warm-start
    base_ev = run_full_evaluation(model, wavlm, ac_fe, fixed_dev_shards, physio, device, gate5_cached)
    print(
        f"[Stage 4 BASELINE] dev={base_ev['dev_loss']:.4f} | R2(33)={base_ev['r2_mean_33']:.3f} | "
        f"UCLA modal_DP={base_ev['dp_modal_med']:.4f}/P90={base_ev['dp_modal_p90']:.4f} AUC={base_ev['egg_dp_auc']:.3f} | "
        f"EMA JA_PCC={base_ev['ema_ja_pcc']:.3f} | xtalk={base_ev['shim40_dp_xtalk']:.4f}",
        flush=True,
    )

    prefetcher = Stage4HybridPrefetcher(
        train_shards, fly_shards, batch_size=args.batch_size, flywheel_ratio=args.flywheel_ratio,
        narrow_weight=args.narrow_weight, workers=6,
    )

    total_steps = step_offset + args.steps
    best_score = (
        base_ev["r2_mean_33"] * 2.0
        + base_ev["egg_dp_auc"] * 0.8
        + base_ev["ema_ja_pcc"] * 0.8
        - base_ev["dp_modal_p90"] * 1.0
        - base_ev["shim40_dp_xtalk"] * 2.0
    )
    best_name = f"warmstart_base_s{step_offset}_r2{base_ev['r2_mean_33']:.3f}"
    # Save warmstart baseline as initial best.pt so we NEVER overwrite with a worse checkpoint!
    torch.save(
        {"step": step_offset, "model": model.state_dict(), "metrics": {k: v for k, v in base_ev.items() if k != "r2_by_dim"}},
        ckpt_dir / "best.pt",
    )
    last_r2_by_dim: dict[str, float] = base_ev.get("r2_by_dim", {})
    last_eval_metrics: dict[str, Any] = {k: v for k, v in base_ev.items() if k != "r2_by_dim"}
    t_start = time.perf_counter()
    win_tot, win_main, win_area = [], [], []
    abs_rng = np.random.default_rng(20261209)

    try:
        for rel in range(1, args.steps + 1):
            step = step_offset + rel
            model.train()
            lr_now = _lr_at(rel)
            for pg in opt.param_groups:
                pg["lr"] = lr_now

            b = prefetcher.next_batch()
            waves = torch.from_numpy(b["waves"]).to(device, non_blocking=True)
            labels = torch.from_numpy(b["labels"]).to(device, non_blocking=True)
            mask = torch.from_numpy(b["mask"]).to(device, non_blocking=True)
            valid_t = torch.from_numpy(b["valid_t"]).to(device, non_blocking=True)
            f0 = torch.from_numpy(b["f0"]).to(device, non_blocking=True)
            vf0 = torch.from_numpy(b["vf0"]).to(device, non_blocking=True)
            areas = torch.from_numpy(b["areas"]).to(device, non_blocking=True)
            area_mask = torch.from_numpy(b["area_mask"]).to(device, non_blocking=True)
            quad_gid = torch.from_numpy(b["quad_gid"]).to(device, non_blocking=True)
            is_dpdf = torch.from_numpy(b["is_dpdfnet"]).to(device, non_blocking=True)

            # Input-side 3-state realistic recording robustness ONLY on non-DPDFNet clean clips!
            #   ~55% stay clean (mild gain only), ~25% mild room/mic noise (12..28 dB), ~9% mild clipping, wide -24..+6 dB gain
            non_dp = ~is_dpdf
            if bool(non_dp.any()):
                w_aug = apply_input_channel_aug_torch(
                    waves[non_dp],
                    p_gain=0.80,
                    gain_db_range=(-24.0, 6.0),
                    p_noise=0.30,       # ~30% of non-DPDF (~24% overall) get realistic mild noise!
                    snr_db_range=(12.0, 28.0),
                    p_clip=0.09,        # ~9% mild peak overdrive clipping
                    clip_drive_range=(1.18, 1.85),
                    p_eq=0.25,
                )
                waves = waves.clone()
                waves[non_dp] = w_aug

            wavlm25 = wavlm.extract(waves)
            ac165 = ac_fe(waves, valid_mask=valid_t)
            pitch4 = compute_pitch_cues_torch(waves, f0, vf0)

            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                pred_ctrl, pred_area = model(wavlm25, ac165, pitch4, valid_mask=valid_t)
                loss, parts = compute_m33_loss(
                    pred_ctrl.float(), pred_area.float(), labels, mask, valid_t, areas, area_mask, quad_gid, training=True
                )

            # Real-Human Acoustic Analysis-by-Synthesis every abs_every steps (bridges synthetic->real EMA & creaky DP!)
            if abs_gen is not None and (rel % max(1, args.abs_every) == 0) and (abs_stream is not None or real_lane_a or real_lane_b):
                if abs_stream is not None:
                    abp = abs_stream.next_batch()
                    use_a = bool(abp["use_a"])
                    wt_t = abp["w_tgt"].to(device, non_blocking=True)
                    ma_t = abp["m_anc"].to(device, non_blocking=True) if abp["m_anc"] is not None else None
                    f0_t = abp["f0_r"].to(device, non_blocking=True)
                    vf_t = abp["vf_r"].to(device, non_blocking=True)
                    spk_t = abp["spk_r"].to(device, non_blocking=True)
                    bs_r, crop_r = f0_t.shape
                else:
                    use_a = (len(real_lane_a) > 0) and (abs_rng.random() < 0.65 or len(real_lane_b) == 0)
                    rpool = real_lane_a if use_a else real_lane_b
                    bs_r = args.abs_bs
                    crop_r = 64  # 1.28 s
                    r_idxs = abs_rng.integers(0, len(rpool), size=bs_r)
                    inv_s = np.float32(1.0 / 32767.0)
                    hop_r = HOP_24K if use_a else HOP_16K
                    w_tgt = np.empty((bs_r, crop_r * hop_r), dtype=np.float32)
                    m_anc = np.empty((bs_r, crop_r, 33), dtype=np.float32)
                    f0_r = np.empty((bs_r, crop_r), dtype=np.float32)
                    vf_r = np.empty((bs_r, crop_r), dtype=bool)
                    spk_r = np.empty((bs_r, 512), dtype=np.float32)
                    for bi, ri in enumerate(r_idxs):
                        rec = rpool[int(ri)]
                        T_r = len(rec["f0_f16"])
                        s0 = int(abs_rng.integers(0, max(1, T_r - crop_r + 1)))
                        s1 = s0 + crop_r
                        w_tgt[bi] = rec["wav_i16"][s0 * hop_r : s1 * hop_r].astype(np.float32) * inv_s
                        m_anc[bi] = rec["m33_f16"][s0:s1].astype(np.float32)
                        f0_r[bi] = rec["f0_f16"][s0:s1].astype(np.float32)
                        vf_r[bi] = rec["vf0"][s0:s1]
                        spk_r[bi] = rec["spk_emb_f16"].astype(np.float32)
                    wt_t = torch.from_numpy(w_tgt).to(device, non_blocking=True)
                    ma_t = torch.from_numpy(m_anc).to(device, non_blocking=True)
                    f0_t = torch.from_numpy(f0_r).to(device, non_blocking=True)
                    vf_t = torch.from_numpy(vf_r).to(device, non_blocking=True)
                    spk_t = torch.from_numpy(spk_r).to(device, non_blocking=True)
                w16_t = resample_24k_to_16k_torch(wt_t) if use_a else wt_t
                vt_r = torch.ones((bs_r, crop_r), dtype=torch.bool, device=device)

                if ma_t is None and abs_anchor_inv is not None:
                    # Compute exact clean fp32 anchor on-the-fly (~0.8 ms, saves 75 min offline Pass-1 tagging!)
                    with torch.no_grad():
                        wl_c = wavlm.extract(w16_t)
                        ac_c = ac_fe(w16_t, vt_r)
                        p4_c = compute_pitch_cues_torch(w16_t, f0_t, vf_t)
                        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                            ma_t, _ = abs_anchor_inv(wl_c, ac_c, p4_c, vt_r)
                        ma_t = ma_t.float().detach().clone()

                w16_in = apply_input_channel_aug_torch(
                    w16_t, p_gain=0.6, gain_db_range=(-18.0, 4.0), p_noise=0.20, snr_db_range=(15.0, 28.0), p_clip=0.05, p_eq=0.20
                )
                wl_r = wavlm.extract(w16_in)
                ac_r = ac_fe(w16_in, vt_r)
                p4_r = compute_pitch_cues_torch(w16_in, f0_t, vf_t)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    m33_r_hat, _ = model(wl_r, ac_r, p4_r, vt_r)
                    y24_hat = abs_gen(m33_r_hat.float().clamp(-1.05, 1.05), f0_t, vf_t.float(), spk_t).float()
                if use_a:
                    l_mel_r = abs_mel24(y24_hat, wt_t)
                else:
                    l_mel_r = abs_mel16(resample_24k_to_16k_torch(y24_hat), wt_t)
                # Gentle Stage-1 anchor regularization prevents ill-posed drift while letting acoustic Mel guide real human articulation & creak!
                l_anc_r = F.smooth_l1_loss(m33_r_hat.float(), ma_t, beta=0.1)
                loss = loss + args.abs_weight * (0.65 * l_mel_r + 0.35 * l_anc_r)

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()

            win_tot.append(float(loss.detach()))
            win_main.append(parts["main"])
            win_area.append(parts["area"])

            if rel % 50 == 0 or rel == args.steps:
                elapsed = max(1e-3, time.perf_counter() - t_start)
                sps = (rel * args.batch_size) / elapsed
                eta_min = ((args.steps - rel) / max(rel / elapsed, 1e-6)) / 60.0
                row: dict[str, Any] = {
                    "step": step,
                    "lr": lr_now,
                    "train_loss": round(float(np.mean(win_tot)), 5),
                    "main_loss": round(float(np.mean(win_main)), 5),
                    "area_loss": round(float(np.mean(win_area)), 5),
                    "time": time.time(),
                }
                ev_payload: dict[str, Any] | None = None
                if rel % args.eval_every == 0 or rel == args.steps:
                    ev_payload = run_full_evaluation(model, wavlm, ac_fe, fixed_dev_shards, physio, device, gate5_cached)
                    row.update({k: v for k, v in ev_payload.items() if k != "r2_by_dim"})
                    # Composite selection balancing physical precision + real human EGG/EMA + zero crosstalk
                    score = (
                        ev_payload["r2_mean_33"] * 2.0
                        + ev_payload["egg_dp_auc"] * 0.8
                        + ev_payload["ema_ja_pcc"] * 0.8
                        - ev_payload["dp_modal_p90"] * 1.0
                        - ev_payload["shim40_dp_xtalk"] * 2.0
                    )
                    ck_data = {"step": step, "model": model.state_dict(), "metrics": {k: v for k, v in ev_payload.items() if k != "r2_by_dim"}}
                    torch.save(ck_data, ckpt_dir / "latest.pt")
                    if score > best_score:
                        best_score = score
                        best_name = f"vox2tract_m33_s4_s{step}_r2{ev_payload['r2_mean_33']:.3f}_auc{ev_payload['egg_dp_auc']:.2f}_ema{ev_payload['ema_ja_pcc']:.2f}.pt"
                        torch.save(ck_data, ckpt_dir / "best.pt")
                    last_r2_by_dim = ev_payload["r2_by_dim"]
                    last_eval_metrics = {k: v for k, v in ev_payload.items() if k != "r2_by_dim"}
                    print(
                        f"[Stage 4 Final] step {step}/{total_steps} | train={row['train_loss']:.4f} | dev={ev_payload['dev_loss']:.4f} | "
                        f"R2(33)={ev_payload['r2_mean_33']:.3f} (T20={ev_payload['r2_tract20']:.3f}, S13={ev_payload['r2_source13']:.3f}) | "
                        f"UCLA modal={ev_payload['dp_modal_med']:.4f}/P90={ev_payload['dp_modal_p90']:.4f} AUC={ev_payload['egg_dp_auc']:.3f} | "
                        f"EMA JA={ev_payload['ema_ja_pcc']:.3f} | xtalk={ev_payload['shim40_dp_xtalk']:.4f} | {sps:.1f} wav/s",
                        flush=True,
                    )
                append_jsonl(METRICS_PATH, row)
                st_doc: dict[str, Any] = {
                    "model_key": "inverter",
                    "status": "completed" if rel == args.steps else "running",
                    "step": step,
                    "total_steps": total_steps,
                    "lr": lr_now,
                    "samples_per_sec": round(sps, 1),
                    "eta_minutes": round(eta_min, 1),
                    "best_ckpt": best_name or "stage4_finetuning",
                    "updated_at": time.time(),
                    "r2_by_dim": last_r2_by_dim,
                    "metrics": last_eval_metrics,
                }
                atomic_write_json(OUTPUTS_DIR / "models" / "inverter.json", st_doc)
                win_tot.clear(); win_main.clear(); win_area.clear()
    finally:
        prefetcher.close()
        if abs_stream is not None:
            abs_stream.close()

    print(f"[Stage 4 Final DONE] best={best_name}", flush=True)


if __name__ == "__main__":
    main()
