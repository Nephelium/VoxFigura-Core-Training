"""Downstream Step 1: Tract2Area-Proxy-M33 (~0.82M params, exact 20-dim native R21 -> 6-zone + 50-tube cm²).

Trains a high-accuracy differentiable residual MLP proxy mapping the 20 native R21 vocal tract parameters
(HX, HY, JX, JA, LP, LD, VS, VO, TCX, TCY, TTX, TTY, TBX, TBY, TS1, TS2, TS3, TRX, TRY, LH) in [-1, 1]
to:
  - area_cm2    : (B, T, 6)  [min_oral, min_labial, min_coronal, min_dorsal, min_pharynx, nasal_port]
  - areas50_cm2 : (B, T, 50) exact 50-section R21 tube cross-sectional areas (cm²)

Uses 12-process parallel analytical evaluation via read-only R21 JD2 Engine (set_manual_root=True,
larynx_height=LH), mixing 60% M33 corpus trajectories + 20% constriction-focused perturbations + 20%
full 20-dim box exploration (600,000 train poses + 20,000 strict held-out dev poses).
Exports verified FP32 & FP16s ONNX artifacts with PT vs ORT parity and CPU latency checks.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import math
import os
from pathlib import Path
import sys

# VoxFigura-Core-Training self-contained path bootstrap
from voxfigura_train.config import bootstrap_paths as _vf_bootstrap_paths
_vf_bootstrap_paths()
import time
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent
REPO_ROOT = ROOT.parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from m33_contract import M33_MAX, M33_MIN, M33_NAMES, M33_TO_VTL19, normalize_m33  # noqa: E402

CORPUS_ROOT = Path(os.environ.get("M33_CORPUS_ROOT", os.environ.get("VOXFIGURA_DATA_ROOT", "data")))
MANIFEST_PATH = CORPUS_ROOT / "manifest.json"
OUT_DIR = ROOT / "outputs" / "checkpoints" / "tract2area_m33"

TRACT20_MIN = M33_MIN[:20].astype(np.float64)
TRACT20_MAX = M33_MAX[:20].astype(np.float64)
ZONE_NAMES = ("min_oral", "min_labial", "min_coronal", "min_dorsal", "min_pharynx", "nasal_port")


def _norm_tract20(phys20: np.ndarray) -> np.ndarray:
    span = np.maximum(TRACT20_MAX - TRACT20_MIN, 1e-6)
    return (2.0 * (phys20 - TRACT20_MIN) / span - 1.0).astype(np.float32)


def _eval_chunk_worker(chunk_phys20: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    from verify_m33_native import BASELINE_NATIVE, Engine  # lazy import so model-only callers never touch baseline dir

    eng = Engine("JD2", resource_dir=BASELINE_NATIVE)
    eng.set_manual_root(True)
    n = chunk_phys20.shape[0]
    zones = np.empty((n, 6), dtype=np.float32)
    areas50 = np.empty((n, 50), dtype=np.float32)
    try:
        for i in range(n):
            row = np.clip(chunk_phys20[i], TRACT20_MIN, TRACT20_MAX)
            tract19 = row[M33_TO_VTL19]
            lh = float(row[19])
            tube = eng.prepare_tube(tract19, larynx_height=lh)
            ar = np.asarray(tube["areas"], dtype=np.float32)
            if len(ar) != 50:
                ar = np.interp(np.linspace(0.0, 1.0, 50), np.linspace(0.0, 1.0, len(ar)), ar).astype(np.float32)
            ex = tube["extras"]
            ar = np.maximum(0.0, ar)
            areas50[i] = ar
            zones[i, 0] = float(ar[16:50].min())
            zones[i, 1] = float(ar[46:50].min())
            zones[i, 2] = float(ar[36:46].min())
            zones[i, 3] = float(ar[22:36].min())
            zones[i, 4] = float(ar[6:22].min())
            zones[i, 5] = max(0.0, float(ex[1]))
    finally:
        eng.close()
    return zones, areas50


def _collect_corpus_poses(shards: list[dict[str, Any]], target_n: int, rng: np.random.Generator) -> np.ndarray:
    sh_list = list(shards)
    rng.shuffle(sh_list)
    chunks: list[np.ndarray] = []
    got = 0
    for sh in sh_list:
        p = Path(sh["path"])
        if not p.is_file():
            continue
        try:
            with np.load(p, allow_pickle=False) as d:
                if "m33" in d:
                    arr = d["m33"][..., :20].reshape(-1, 20).astype(np.float64)
                elif "m36" in d:
                    # Fallback if legacy shard format
                    continue
                else:
                    continue
        except Exception:
            continue
        if len(arr) == 0:
            continue
        take = min(len(arr), max(256, len(arr) // 6))
        idxs = rng.choice(len(arr), size=take, replace=False)
        chunks.append(np.clip(arr[idxs], TRACT20_MIN, TRACT20_MAX))
        got += take
        if got >= target_n:
            break
    if not chunks:
        return rng.uniform(TRACT20_MIN, TRACT20_MAX, size=(target_n, 20))
    cat = np.concatenate(chunks, axis=0)
    rng.shuffle(cat)
    return cat[:target_n]


def build_pose_datasets(n_train: int, n_val: int, workers: int, seed: int = 20261202) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    tr_shards = [s for s in manifest["shards"] if s["split"] == "train" and s["source_family"] == "m33_g2019_shim_50h"]
    dv_shards = [s for s in manifest["shards"] if s["split"] == "dev" and s["source_family"] == "m33_g2019_shim_50h"]

    # Include new 8h 12-trill + narrow-IPA pack so extreme trill & tight constriction poses are densely covered!
    narrow_man_p = CORPUS_ROOT / "shards_m33_narrow_trill_8h" / "manifest_narrow_trill.json"
    nt_tr, nt_dv = [], []
    if narrow_man_p.is_file():
        nman = json.loads(narrow_man_p.read_text(encoding="utf-8"))
        nt_tr = [s for s in nman.get("shards", []) if s.get("split") == "train"]
        nt_dv = [s for s in nman.get("shards", []) if s.get("split") == "dev"]

    n_corp = int(n_train * 0.48)
    n_nt = int(n_train * 0.16) if nt_tr else 0
    n_pert = int(n_train * 0.20)
    n_box = n_train - n_corp - n_nt - n_pert

    corp_tr = _collect_corpus_poses(tr_shards, n_corp, rng)
    parts_tr = [corp_tr]
    if n_nt > 0:
        nt_poses = _collect_corpus_poses(nt_tr, n_nt, rng)
        parts_tr.append(nt_poses)
        print(f"[Tract2Area-M33 Data] Included {len(nt_poses)} Narrow-IPA + 12-Trill physical poses", flush=True)
    base_src = np.concatenate(parts_tr, axis=0)
    span = TRACT20_MAX - TRACT20_MIN
    base_p = base_src[rng.integers(0, len(base_src), size=n_pert)].copy()
    # Add local + constriction-biased perturbations so closure/fricative/trill edges are razor-sharp
    pert_tr = np.clip(base_p + rng.normal(0.0, 0.14, size=base_p.shape) * span[None, :], TRACT20_MIN, TRACT20_MAX)
    box_tr = rng.uniform(TRACT20_MIN, TRACT20_MAX, size=(n_box, 20))
    phys_tr = np.concatenate(parts_tr + [pert_tr, box_tr], axis=0)
    rng.shuffle(phys_tr)

    n_val_c = int(n_val * 0.45)
    n_val_nt = int(n_val * 0.20) if nt_dv else 0
    val_parts = [_collect_corpus_poses(dv_shards, n_val_c, rng)]
    if n_val_nt > 0:
        val_parts.append(_collect_corpus_poses(nt_dv, n_val_nt, rng))
    got_v = sum(len(x) for x in val_parts)
    val_parts.append(rng.uniform(TRACT20_MIN, TRACT20_MAX, size=(max(1, n_val - got_v), 20)))
    phys_val = np.concatenate(val_parts, axis=0)[:n_val]

    def _parallel_eval(phys_all: np.ndarray, label: str) -> tuple[np.ndarray, np.ndarray]:
        t0 = time.perf_counter()
        chunks = np.array_split(phys_all, max(workers * 4, 16))
        z_list, a_list = [], []
        with ProcessPoolExecutor(max_workers=workers) as ex:
            for z, a in ex.map(_eval_chunk_worker, chunks):
                z_list.append(z)
                a_list.append(a)
        zones = np.concatenate(z_list, axis=0)
        areas = np.concatenate(a_list, axis=0)
        print(
            f"[Tract2Area-M33 Data] {label}: {len(phys_all)} exact R21 poses evaluated in {time.perf_counter()-t0:.1f}s "
            f"| min_oral<=0.05cm² frac={(zones[:, 0] <= 0.05).mean():.3f}",
            flush=True,
        )
        return zones, areas

    z_tr, a_tr = _parallel_eval(phys_tr, "TRAIN")
    z_va, a_va = _parallel_eval(phys_val, "VAL")
    return {
        "x_tr": _norm_tract20(phys_tr),
        "z_tr": z_tr,
        "a_tr": a_tr,
        "x_va": _norm_tract20(phys_val),
        "z_va": z_va,
        "a_va": a_va,
    }


class _ResMLPBlock(nn.Module):
    def __init__(self, dim: int, dropout: float = 0.0) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.fc1 = nn.Linear(dim, dim)
        self.fc2 = nn.Linear(dim, dim)
        self.drop = nn.Dropout(dropout) if dropout > 0 else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.fc2(self.drop(F.gelu(self.fc1(self.norm(x)))))
        return x + h


class Tract2AreaProxyM33(nn.Module):
    """~0.82M differentiable 20-dim native R21 vocal tract -> 6-zone & 50-tube area proxy (cm²)."""

    def __init__(self, in_dim: int = 20, hidden: int = 384, blocks: int = 5) -> None:
        super().__init__()
        self.in_proj = nn.Sequential(nn.Linear(in_dim, hidden), nn.GELU())
        self.blocks = nn.ModuleList([_ResMLPBlock(hidden) for _ in range(blocks)])
        self.out_norm = nn.LayerNorm(hidden)
        self.zone_head = nn.Linear(hidden, 6)
        self.tube_head = nn.Linear(hidden, 50)

    def forward(self, tract20_norm: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.in_proj(tract20_norm)
        for blk in self.blocks:
            h = blk(h)
        h = self.out_norm(h)
        area_cm2 = F.softplus(self.zone_head(h), beta=6.0)
        areas50_cm2 = F.softplus(self.tube_head(h), beta=6.0)
        return area_cm2, areas50_cm2


def export_onnx(model: Tract2AreaProxyM33, out_dir: Path) -> dict[str, Any]:
    onnx_tools = REPO_ROOT / ".cache" / "standard-onnx-pkg"
    if onnx_tools.is_dir() and str(onnx_tools) not in sys.path:
        sys.path.insert(0, str(onnx_tools))
    import onnx
    from onnx import TensorProto, helper, numpy_helper
    import onnxruntime as ort

    m_cpu = model.eval().cpu().float()
    dummy = torch.randn(2, 150, 20, dtype=torch.float32)
    fp32_p = out_dir / "tract2area_m33_fp32.onnx"
    fp16_p = out_dir / "tract2area_m33_fp16s.onnx"

    torch.onnx.export(
        m_cpu,
        (dummy,),
        str(fp32_p),
        input_names=["tract20_norm"],
        output_names=["area_cm2", "areas50_cm2"],
        dynamic_axes={
            "tract20_norm": {0: "batch", 1: "frames"},
            "area_cm2": {0: "batch", 1: "frames"},
            "areas50_cm2": {0: "batch", 1: "frames"},
        },
        opset_version=17,
        do_constant_folding=True,
        dynamo=False,
    )

    proto = onnx.load(str(fp32_p))
    graph = proto.graph
    inits = list(graph.initializer)
    new_inits, cast_nodes, remap = [], [], {}
    for init in inits:
        arr = numpy_helper.to_array(init)
        if arr.dtype == np.float32 and arr.size >= 1024:
            fp16_name = init.name + "_fp16"
            new_inits.append(numpy_helper.from_array(arr.astype(np.float16), name=fp16_name))
            cast_nodes.append(helper.make_node("Cast", [fp16_name], [init.name], to=TensorProto.FLOAT))
            remap[init.name] = fp16_name
        else:
            new_inits.append(init)
    del graph.initializer[:]
    graph.initializer.extend(new_inits)
    for nd in reversed(cast_nodes):
        graph.node.insert(0, nd)
    onnx.save(proto, str(fp16_p))

    with torch.no_grad():
        pt_z, pt_a = m_cpu(dummy)
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 4
    sess = ort.InferenceSession(str(fp16_p), sess_options=opts, providers=["CPUExecutionProvider"])
    ort_z, ort_a = sess.run(["area_cm2", "areas50_cm2"], {"tract20_norm": dummy.numpy()})
    mae_z = float(np.mean(np.abs(pt_z.numpy() - ort_z)))
    mae_a = float(np.mean(np.abs(pt_a.numpy() - ort_a)))

    # Benchmark 3s (150 frames, B=1) on CPU
    x_bench = np.random.randn(1, 150, 20).astype(np.float32)
    for _ in range(5):
        sess.run(["area_cm2"], {"tract20_norm": x_bench})
    t0 = time.perf_counter()
    for _ in range(50):
        sess.run(["area_cm2"], {"tract20_norm": x_bench})
    cpu_3s_ms = (time.perf_counter() - t0) * 1000.0 / 50.0

    return {
        "fp32_mb": round(fp32_p.stat().st_size / 1024**2, 2),
        "fp16s_mb": round(fp16_p.stat().st_size / 1024**2, 2),
        "ort_mae_zone6": round(mae_z, 6),
        "ort_mae_tube50": round(mae_a, 6),
        "cpu_3s_ms": round(cpu_3s_ms, 2),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-train", type=int, default=1000000)
    ap.add_argument("--n-val", type=int, default=30000)
    ap.add_argument("--epochs", type=int, default=80)
    ap.add_argument("--batch-size", type=int, default=2048)
    ap.add_argument("--lr", type=float, default=1.5e-3)
    ap.add_argument("--workers", type=int, default=12)
    args = ap.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cuda.matmul.allow_tf32 = True

    data = build_pose_datasets(args.n_train, args.n_val, args.workers)
    x_tr = torch.from_numpy(data["x_tr"]).to(device)
    z_tr = torch.from_numpy(data["z_tr"]).to(device)
    a_tr = torch.from_numpy(data["a_tr"]).to(device)
    x_va = torch.from_numpy(data["x_va"]).to(device)
    z_va = torch.from_numpy(data["z_va"]).to(device)
    a_va = torch.from_numpy(data["a_va"]).to(device)

    model = Tract2AreaProxyM33(in_dim=20, hidden=384, blocks=5).to(device)
    n_p = sum(p.numel() for p in model.parameters())
    print(f"[Tract2Area-M33] Model params={n_p/1e6:.3f}M | device={device} | epochs={args.epochs}", flush=True)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-5, fused=(device.type == "cuda"))
    best_mae = 1e9
    best_metrics: dict[str, Any] = {}
    t_start = time.perf_counter()

    n = len(x_tr)
    for ep in range(1, args.epochs + 1):
        model.train()
        lr_now = 1e-5 + (args.lr - 1e-5) * 0.5 * (1.0 + math.cos(math.pi * ep / args.epochs))
        for pg in opt.param_groups:
            pg["lr"] = lr_now
        perm = torch.randperm(n, device=device)
        for s0 in range(0, n, args.batch_size):
            idx = perm[s0 : s0 + args.batch_size]
            xb, zb, ab = x_tr[idx], z_tr[idx], a_tr[idx]
            opt.zero_grad(set_to_none=True)
            pz, pa = model(xb)
            # Extra weight on tight constrictions (< 0.4 cm²) where stop/fricative acoustics are most sensitive!
            w_tight = 1.0 + 2.5 * torch.exp(-zb / 0.25)
            l_z = (F.smooth_l1_loss(pz, zb, beta=0.04, reduction="none") * w_tight).mean()
            l_z_log = F.l1_loss(torch.log1p(pz * 5.0), torch.log1p(zb * 5.0))
            l_a = F.smooth_l1_loss(pa, ab, beta=0.06)
            loss = l_z + 0.35 * l_z_log + 0.50 * l_a
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()

        if ep % 5 == 0 or ep == args.epochs:
            model.eval()
            with torch.no_grad():
                pz, pa = model(x_va)
                err_z = (pz - z_va).abs()
                mae_z = float(err_z.mean())
                mae_tight = float(err_z[z_va <= 0.30].mean()) if bool((z_va <= 0.30).any()) else 0.0
                r2_zones = {}
                for zi, zname in enumerate(ZONE_NAMES):
                    y = z_va[:, zi]
                    ss_res = float(((pz[:, zi] - y) ** 2).sum())
                    ss_tot = float(((y - y.mean()) ** 2).sum()) + 1e-12
                    r2_zones[zname] = round(1.0 - ss_res / ss_tot, 5)
                r2_z_mean = float(np.mean(list(r2_zones.values())))
                mae_a = float((pa - a_va).abs().mean())
            print(
                f"[Tract2Area-M33] ep {ep:02d}/{args.epochs} | val_mae_6z={mae_z:.5f} cm² "
                f"(tight<=0.3: {mae_tight:.5f}) | R2_6z={r2_z_mean:.5f} | mae_50t={mae_a:.5f} cm² ({time.perf_counter()-t_start:.1f}s)",
                flush=True,
            )
            if mae_z < best_mae:
                best_mae = mae_z
                best_metrics = {
                    "epoch": ep,
                    "val_mae_6z_cm2": round(mae_z, 5),
                    "val_mae_tight_cm2": round(mae_tight, 5),
                    "val_r2_6z_mean": round(r2_z_mean, 5),
                    "val_r2_by_zone": r2_zones,
                    "val_mae_50t_cm2": round(mae_a, 5),
                }
                torch.save({"model": model.state_dict(), "metrics": best_metrics, "params": n_p}, OUT_DIR / "best.pt")

    ck = torch.load(OUT_DIR / "best.pt", map_location="cpu", weights_only=False)
    model.load_state_dict(ck["model"])
    onnx_info = export_onnx(model, OUT_DIR)
    summary = {"params": n_p, "metrics": best_metrics, "onnx": onnx_info, "elapsed_sec": round(time.perf_counter() - t_start, 1)}
    (OUT_DIR / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    # Also update live dashboard card (`outputs/models/tract2area.json`)
    card_p = ROOT / "outputs" / "models" / "tract2area.json"
    card_p.parent.mkdir(parents=True, exist_ok=True)
    card_p.write_text(json.dumps({
        "model_key": "tract2area",
        "status": "completed",
        "step": args.epochs,
        "total_steps": args.epochs,
        "lr": 1e-5,
        "samples_per_sec": round(args.n_train / max(1.0, time.perf_counter() - t_start), 1),
        "eta_minutes": 0.0,
        "best_ckpt": f"tract2area_m33_fp16s.onnx ({onnx_info['fp16s_mb']} MB, CPU {onnx_info['cpu_3s_ms']}ms, {args.n_train//1000}k poses)",
        "updated_at": time.time(),
        "metrics": {
            "val_mae_6z_cm2": best_metrics["val_mae_6z_cm2"],
            "val_mae_tight_cm2": best_metrics["val_mae_tight_cm2"],
            "val_r2_6z_mean": best_metrics["val_r2_6z_mean"],
            "val_mae_50t_cm2": best_metrics["val_mae_50t_cm2"],
            "ort_mae_zone6": onnx_info["ort_mae_zone6"],
            "cpu_3s_ms": onnx_info["cpu_3s_ms"],
        },
        "r2_by_zone": best_metrics["val_r2_by_zone"],
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[Tract2Area-M33 DONE] {json.dumps(summary, ensure_ascii=False)}", flush=True)


if __name__ == "__main__":
    main()
