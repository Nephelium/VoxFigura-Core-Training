"""Phase 2.1A (Teacher `stage4_v23`): WavLM-Large + Conformer-6L Vox2Tract-Teacher Core 2.3 Upgrade.

Warm-starts `strict=True` from `vox2tract_m33_stage4_r2_trill/best.pt` (`r2_mean_33=0.7768`, step 62000)
and upgrades the Teacher ceiling BEFORE distilling `Vox2Tract-Lite v23` (18k-24k steps):
  - Lane B (35%): Physical VTL (`D1 + D2 + D2_v22 + optional D2_v23 + D3 + Legacy/Trill`) with exact 33D+65D GT
    and 35% clean-target anti-noise/reverb/telephone distillation.
  - Lane C (30%): `synth_wide_f0_16h` (read-only 5.125 h, 20..1200 Hz exact physical 24D GT, `PR_Pa = PR_dPa / 10.0`)
    + clean-glottis `ASP_G/REG` guard on high-F0 modal/falsetto frames.
  - Lane A (20%): Real human speech (`core2_real_contract_cache.pt`, zero blind leakage) with palatal/retroflex/dental/velar
    place-manner ranking + clean-target anti-noise distillation + mild Fitch-Giedd VTLN.
  - Lane D (15%): Real human singing (`gtsinger / m4_opencpop / vocalset`, strictly excluding blind singers) with
    periodicity-gated high-F0 anti-collapse bounds (`RA >= 0.72, ASP_G <= 0.11, CA <= 0.036, PR <= 1200 Pa, REG <= 0.45`)
    and preserved breathy singing.

Outputs:
  - `experiments/m33_v2/outputs/checkpoints/vox2tract_m33_stage4_v23/best.pt` (+ `latest.pt`, `progress.json`, `summary.json`)
  - `experiments/m33_v2/outputs/metrics/vox2tract_teacher_v23.jsonl`
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import copy
import json
import math
import os
from pathlib import Path
import random
import sys

# VoxFigura-Core-Training self-contained path bootstrap
from voxfigura_train.config import bootstrap_paths as _vf_bootstrap_paths
_vf_bootstrap_paths()
import time
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent
REPO_ROOT = ROOT.parents[1]
TT3_SRC = Path(__file__).resolve().parents[1]
ENGINE_DIR = REPO_ROOT / "engine"
M42_DIR = ROOT / "__unused_m42__"
for p in (str(M42_DIR), str(ENGINE_DIR), str(ROOT), str(TT3_SRC)):
    if Path(p).is_dir():
        while p in sys.path:
            sys.path.remove(p)
        sys.path.insert(0, p)

import tt3.models  # noqa: E402
from m33_contract import M33_INDEX as IDX, M33_MAX, M33_MIN  # noqa: E402
from prep_core2_strict_cache import _load_ucla_heldout_speakers  # noqa: E402
from train_m33_inverter import FrozenWavLM25, HOP, Vox2TractM33Teacher, read_shard_clips  # noqa: E402
from train_m33_inverter_core2 import (  # noqa: E402
    AREA_PROXY_CKPT,
    CORPUS_ROOT,
    DEFAULT_FLYWHEEL_V2,
    MANIFEST_PATH,
    OUTPUTS_DIR,
    TorchAcoustic165Core2Frontend,
    _atomic_torch_save,
    _collect_d1_d2_split_shards,
    _collate_t3_batch,
    compute_place_ranking_loss_fp32,
)
from train_tract2area_m33 import Tract2AreaProxyM33  # noqa: E402
from train_vox2tract_core23 import (  # noqa: E402
    ALIGN_MANIFEST,
    D2_V22_MANIFEST,
    PLACE_PALATAL,
    PLACE_RETROFLEX,
    REAL_CONTRACT_CACHE,
    REAL_1000H_MANIFEST,
    REAL_MAX_FRAMES,
    SYNTH_WIDE_F0_DIR,
    _Core22PhysPrefetcher,
    _DirectStrictShardStreamer,
    _M27_SUPERVISED_MASK_33,
    _RealSingingPrefetcher,
    _SynthWideF0Prefetcher,
    _WF_CORE_MASK_33,
    _WF_G2025_AUX_MASK_33,
    _append_jsonl_strict,
    _apply_core23_t1_soft_relabels,
    _atomic_write_json_strict,
    _build_active_tract_weights,
    _build_bg_tract_weights,
    _build_consonant_luts,
    _check_and_sanitize_shard_record,
    _collect_d2_no_fortis_entries,
    _collate_real_batch,
    _compute_full33_phys_loss,
    _passes_core22_leakage_guard,
    _read_d1_or_d2_shard,
    _read_synth_wide_f0_shard,
    _sample_mild_vtln_pairs,
    _update_core23_status,
    apply_vox2tract_v23_student_aug,
    compute_real_human_place_manner_loss,
)
from wide_f0_frontend import compute_pitch_cues_torch  # noqa: E402

TEACHER_R2_BEST = OUTPUTS_DIR / "checkpoints" / "vox2tract_m33_stage4_r2_trill" / "best.pt"
CKPT_DIR = OUTPUTS_DIR / "checkpoints" / "vox2tract_m33_teacher_v23"
METRICS_PATH = OUTPUTS_DIR / "metrics" / "vox2tract_teacher_v23.jsonl"
DEFAULT_D2_V23_MANIFEST = CORPUS_ROOT / "shards_m33_counterfactual_v23" / "manifest_counterfactual.json"


@torch.inference_mode()
def evaluate_teacher_v23(
    teacher: Vox2TractM33Teacher,
    wavlm: FrozenWavLM25,
    ac_fe: TorchAcoustic165Core2Frontend,
    area_proxy: Tract2AreaProxyM33,
    val_real_items: list[dict[str, Any]],
    luts: dict[str, Any],
    dev_shards: list[dict[str, Any]],
    wf_dev_shards: list[Path],
    device: torch.device,
    d2_v23_dev_shards: list[Path] | None = None,
) -> dict[str, float]:
    teacher.eval()
    rng = np.random.default_rng(9999)

    # 1. Synthetic dev 33D R^2 & MAE
    cnt, s_y, s_y2, s_err2 = [np.zeros(33, dtype=np.float64) for _ in range(4)]
    maes: list[float] = []
    for entry in dev_shards:
        clips = read_shard_clips(entry, rng, max_clips=10)
        if not clips:
            continue
        b = _collate_t3_batch(clips, rng, training=False)
        w_t = torch.from_numpy(b["waves"]).to(device)
        vt_t = torch.from_numpy(b["valid_t"]).to(device)
        f0_t = torch.from_numpy(b["f0"]).to(device)
        vf0_t = torch.from_numpy(b["vf0"]).to(device)
        wl = wavlm.extract(w_t)
        ac, _ = ac_fe(w_t, vt_t, vtln_pairs=None)
        pc = compute_pitch_cues_torch(w_t, f0_t, vf0_t)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            p_ctrl, _ = teacher(wl, ac, pc, vt_t)
        pred_np = p_ctrl.float().cpu().numpy().astype(np.float64)
        true_np = b["labels"].astype(np.float64)
        m_np = b["mask"]
        diff_np = np.where(m_np, true_np - pred_np, 0.0)
        y_m = np.where(m_np, true_np, 0.0)
        cnt += m_np.sum(axis=(0, 1))
        s_y += y_m.sum(axis=(0, 1))
        s_y2 += (y_m * y_m).sum(axis=(0, 1))
        s_err2 += (diff_np * diff_np).sum(axis=(0, 1))
        maes.append(float(np.abs(diff_np).sum() / max(1.0, m_np.sum())))
    var = s_y2 - (s_y * s_y) / np.maximum(1.0, cnt)
    r2_all = [float(1.0 - s_err2[i] / var[i]) for i in range(33) if var[i] > 1e-8 and cnt[i] >= 10]
    r2_tr = [float(1.0 - s_err2[i] / var[i]) for i in range(20) if var[i] > 1e-8 and cnt[i] >= 10]
    r2_sr = [float(1.0 - s_err2[i] / var[i]) for i in range(20, 33) if var[i] > 1e-8 and cnt[i] >= 10]

    # 2. Held-out synth_wide_f0_16h >500 Hz & <75 Hz physical MAE
    hi_errs, lo_errs = [], []
    for sp in wf_dev_shards[:8]:
        clips = _read_synth_wide_f0_shard(sp)[:12]
        if not clips:
            continue
        T_max = max(min(150, len(c["f0"])) for c in clips)
        B = len(clips)
        waves = np.zeros((B, T_max * HOP), dtype=np.float32)
        labels = np.zeros((B, T_max, 33), dtype=np.float32)
        f0 = np.full((B, T_max), 125.0, dtype=np.float32)
        vf0 = np.zeros((B, T_max), dtype=bool)
        vt = np.zeros((B, T_max), dtype=bool)
        for bi, c in enumerate(clips):
            t = min(T_max, len(c["f0"]))
            waves[bi, : t * HOP] = c["wav"][: t * HOP]
            labels[bi, :t] = c["labels"][:t]
            f0[bi, :t] = c["f0"][:t]
            vf0[bi, :t] = c["vf0"][:t]
            vt[bi, :t] = True
        w_t = torch.from_numpy(waves).to(device)
        vt_t = torch.from_numpy(vt).to(device)
        wl = wavlm.extract(w_t)
        ac, _ = ac_fe(w_t, vt_t, vtln_pairs=None)
        pc = compute_pitch_cues_torch(w_t, torch.from_numpy(f0).to(device), torch.from_numpy(vf0).to(device))
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            pred, _ = teacher(wl, ac, pc, vt_t)
        abs_err = np.abs(pred.float().cpu().numpy() - labels)[:, :, _M27_SUPERVISED_MASK_33].mean(axis=-1)
        hi_m = vt & vf0 & (f0 >= 500.0)
        lo_m = vt & vf0 & (f0 <= 75.0)
        if hi_m.any():
            hi_errs.append(float(abs_err[hi_m].mean()))
        if lo_m.any():
            lo_errs.append(float(abs_err[lo_m].mean()))

    # 3. Held-out real place accuracy (subset of 240 val clips for fast WavLM eval)
    plc_ok: dict[int, int] = defaultdict(int)
    plc_tot: dict[int, int] = defaultdict(int)
    exp_zone_map = {1: 1, 2: 2, 3: 2, 4: 3, 5: 3, 6: 3}
    for i0 in range(0, min(240, len(val_real_items)), 24):
        sub = val_real_items[i0 : i0 + 24]
        pk = _collate_real_batch(sub, luts, rng=None)
        w_t = torch.from_numpy(pk["waves"]).to(device)
        vt_t = torch.from_numpy(pk["valid_t"]).to(device)
        wl = wavlm.extract(w_t)
        ac, _ = ac_fe(w_t, vt_t, vtln_pairs=None)
        pc = compute_pitch_cues_torch(w_t, torch.from_numpy(pk["f0"]).to(device), torch.from_numpy(pk["vf0"]).to(device))
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            p_ctrl, _ = teacher(wl, ac, pc, vt_t)
        az_np = area_proxy(p_ctrl[..., :20].float())[0].float().clamp_min(0.0).cpu().numpy()
        vt_np = pk["valid_t"]
        for bi in range(len(sub)):
            T = int(vt_np[bi].sum())
            pids, mids = pk["place_tgt"][bi, :T], pk["manner_tgt"][bi, :T]
            s0 = 0
            while s0 < T:
                if pids[s0] == 0:
                    s0 += 1
                    continue
                s1 = s0 + 1
                while s1 < T and pids[s1] == pids[s0] and mids[s1] == mids[s0]:
                    s1 += 1
                plc, man = int(pids[s0]), int(mids[s0])
                ez = exp_zone_map.get(plc, 0)
                if ez > 0 and man > 0:
                    k_min = s0 + int(np.argmin(az_np[bi, s0:s1, 0]))
                    pz = int(np.argmin(az_np[bi, k_min, 1:5])) + 1
                    plc_ok[plc] += int(pz == ez)
                    plc_tot[plc] += 1
                s0 = s1

    # 4. Held-out D2_v23 dev shards: native LH Pearson r & MAE
    lh_true_all, lh_pred_all = [], []
    if d2_v23_dev_shards:
        for sp in d2_v23_dev_shards[:6]:
            clips = _read_d1_or_d2_shard(sp, is_d2=True)
            if not clips:
                continue
            b = _collate_t3_batch(clips, rng, training=False)
            w_d = torch.from_numpy(b["waves"]).to(device)
            vt_d = torch.from_numpy(b["valid_t"]).to(device)
            f0_d = torch.from_numpy(b["f0"]).to(device)
            vf0_d = torch.from_numpy(b["vf0"]).to(device)
            wl_d = wavlm.extract(w_d)
            ac_d, _ = ac_fe(w_d, vt_d, vtln_pairs=None)
            pc_d = compute_pitch_cues_torch(w_d, f0_d, vf0_d)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                p_d, _ = teacher(wl_d, ac_d, pc_d, vt_d)
            m_d = b["valid_t"] & b["vf0"]
            if m_d.any():
                lh_true_all.append(b["labels"][..., IDX["LH"]][m_d])
                lh_pred_all.append(p_d.float().cpu().numpy()[..., IDX["LH"]][m_d])
    d2_lh_r, d2_lh_mae = 0.0, 0.0
    if lh_true_all:
        yt = np.concatenate(lh_true_all); yp = np.concatenate(lh_pred_all)
        d2_lh_mae = float(np.mean(np.abs(yp - yt)))
        if np.std(yt) > 1e-6 and np.std(yp) > 1e-6:
            d2_lh_r = float(np.corrcoef(yt, yp)[0, 1])

    return {
        "dev_mae": round(float(np.mean(maes)) if maes else 0.0, 5),
        "r2_mean_33": round(float(np.mean(r2_all)) if r2_all else 0.0, 4),
        "r2_tract20": round(float(np.mean(r2_tr)) if r2_tr else 0.0, 4),
        "r2_source13": round(float(np.mean(r2_sr)) if r2_sr else 0.0, 4),
        "val_wide_f0_hi500_mae": round(float(np.mean(hi_errs)) if hi_errs else 0.0, 5),
        "val_wide_f0_lo75_mae": round(float(np.mean(lo_errs)) if lo_errs else 0.0, 5),
        "val_real_all_c_place_acc": round(sum(plc_ok.values()) / max(1, sum(plc_tot.values())), 4),
        "val_real_palatal_place_acc": round(plc_ok[PLACE_PALATAL] / max(1, plc_tot[PLACE_PALATAL]), 4),
        "val_real_retroflex_place_acc": round(plc_ok[PLACE_RETROFLEX] / max(1, plc_tot[PLACE_RETROFLEX]), 4),
        "val_d2_v23_lh_r": round(d2_lh_r, 4),
        "val_d2_v23_lh_mae": round(d2_lh_mae, 5),
    }


def run_dry_run_cpu() -> None:
    print("[Vox2Tract-Teacher v23 --dry-run-cpu] Verifying strict=True load of stage4_r2_trill & forward shapes on CPU...", flush=True)
    teacher = Vox2TractM33Teacher(hidden=320, blocks=6, heads=8, conv_k=31)
    assert TEACHER_R2_BEST.is_file(), f"Missing teacher checkpoint: {TEACHER_R2_BEST}"
    ck = torch.load(str(TEACHER_R2_BEST), map_location="cpu", weights_only=False)
    teacher.load_state_dict(ck.get("model", ck), strict=True)
    n_p = sum(p.numel() for p in teacher.parameters())
    B, T = 2, 40
    wl = torch.randn(B, 25, T, 1024)
    ac = torch.randn(B, T, 165)
    pc = torch.randn(B, T, 4)
    vt = torch.ones(B, T, dtype=torch.bool)
    ctrl, areas = teacher(wl, ac, pc, vt)
    assert ctrl.shape == (B, T, 33) and areas.shape == (B, T, 65)
    assert torch.isfinite(ctrl).all() and torch.isfinite(areas).all()
    print(f"  CPU Dry-Run PASS: teacher_params={n_p:,}, ctrl={tuple(ctrl.shape)}, areas={tuple(areas.shape)}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--warmstart", type=Path, default=TEACHER_R2_BEST)
    ap.add_argument("--d2-v23-manifest", type=Path, default=DEFAULT_D2_V23_MANIFEST)
    ap.add_argument("--out-dir", type=Path, default=CKPT_DIR)
    ap.add_argument("--metrics-path", type=Path, default=METRICS_PATH)
    ap.add_argument("--steps", type=int, default=10000)
    ap.add_argument("--batch-size", type=int, default=24)
    ap.add_argument("--lr", type=float, default=6.0e-5)
    ap.add_argument("--eval-every", type=int, default=1000)
    ap.add_argument("--resume", type=Path, default=None)
    ap.add_argument("--seed", type=int, default=20261225)
    ap.add_argument("--dry-run-cpu", action="store_true")
    args = ap.parse_args()

    if args.dry_run_cpu:
        run_dry_run_cpu()
        return

    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark = True
    torch.set_float32_matmul_precision("high")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    ckpt_dir = Path(args.out_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    Path(args.metrics_path).parent.mkdir(parents=True, exist_ok=True)

    _update_core23_status(
        status="running", step=0, total_steps=args.steps,
        note="Phase 2.1A: 启动 WavLM-Large Vox2Tract-Teacher v23 微调（歌唱高音 + wide_f0 + D2_v23 + core23 软重标 + 抗噪）...",
        event_text="启动 Phase 2.1A Vox2Tract-Teacher (vox2tract_m33_teacher_v23) 微调，从源头拔高 Core 2.3 歌唱高音、硬腭与原生 LH 上限。",
        ckpt_dir_override=ckpt_dir, metrics_file_override=Path(args.metrics_path), log_file_override=ckpt_dir / "train.log",
    )

    luts = _build_consonant_luts()
    ucla_heldout = _load_ucla_heldout_speakers()
    man_al = json.loads(ALIGN_MANIFEST.read_text(encoding="utf-8"))
    al_tr_shards = [Path(s["path"]) for s in man_al["shards"]["train"] if Path(s["path"]).is_file()]
    al_va_shards = [Path(s["path"]) for s in man_al["shards"]["val"] if Path(s["path"]).is_file()]

    rc = torch.load(str(REAL_CONTRACT_CACHE), map_location="cpu", weights_only=False)
    clean_tr_meta: dict[str, dict[str, Any]] = {}
    clean_va_meta: dict[str, dict[str, Any]] = {}
    ucla_tr: list[tuple[str, dict[str, Any]]] = []
    for sp_n in ("train", "val"):
        for r in rc[sp_n]:
            uid, src, spk, lid = str(r.get("utt_id", "")).strip(), str(r.get("source", "")).strip().lower(), str(r.get("spk_id", "")).strip(), int(r.get("lang_id", 0))
            if not _passes_core22_leakage_guard(uid, src, spk, lid, split_name=sp_n, ucla_heldout=ucla_heldout):
                continue
            T = int(r["n_frames"])
            ent = {"n_frames": T, "source": src, "spk_id": spk, "lang_id": lid, "top_pids": luts["fortis_lut"][np.asarray(r["phone_ids"][:T], dtype=np.uint8)], "subphase": np.asarray(r["subphase_mask"][:T], dtype=np.uint8), "is_fine": src in ("timit", "user_ref_ipa"), "is_ucla_vowel_only": (src == "ucla_voice")}
            if sp_n == "train":
                if src == "ucla_voice":
                    ucla_tr.append((uid, ent))
                else:
                    clean_tr_meta[uid] = ent
            else:
                clean_va_meta[uid] = ent
    del rc
    for uid, ent in sorted(ucla_tr, key=lambda kv: kv[0])[:: max(1, len(ucla_tr) // 2500)][:2500]:
        clean_tr_meta[uid] = ent
    rel_u, rel_s = _apply_core23_t1_soft_relabels(clean_tr_meta, luts["fortis_lut"])
    print(f"[Teacher-v23] Overlaid Phase 1C Vox2Align v2.3 soft relabels: {rel_u} utts / {rel_s} spans (zero U+0348)", flush=True)

    val_by_src: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for sh_p in al_va_shards:
        for r in torch.load(str(sh_p), map_location="cpu", weights_only=False):
            uid = str(r.get("utt_id", "")).strip()
            me = clean_va_meta.get(uid)
            if me is None:
                continue
            ok, _ = _check_and_sanitize_shard_record(r, split_name="val", ucla_heldout=ucla_heldout, fortis_lut=luts["fortis_lut"], fortis_ids=luts["fortis_ids"])
            if not ok:
                continue
            T = min(int(me["n_frames"]), len(r["wav_i16"]) // HOP, len(r["f0_q16"]))
            if T >= 8:
                val_by_src[me["source"]].append({"uid": uid, "wav_i16": r["wav_i16"][: T * HOP], "f0_q16": r["f0_q16"][:T], "pids": me["top_pids"][:T], "subphase": me["subphase"][:T], "lang_id": int(r.get("lang_id", me.get("lang_id", 0))), "is_fine": bool(me["is_fine"]), "is_ucla_vowel_only": bool(me.get("is_ucla_vowel_only", False))})
    val_real_items: list[dict[str, Any]] = []
    cap_s = max(8, 320 // max(1, len(val_by_src)))
    for src_k in sorted(val_by_src.keys()):
        lst_s = sorted(val_by_src[src_k], key=lambda x: x["uid"])
        val_real_items.extend(lst_s[:: max(1, len(lst_s) // cap_s)][:cap_s])
    val_real_items = val_real_items[:320]

    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    leg_train = [s for s in manifest["shards"] if s["split"] == "train"]
    dev_all = [s for s in manifest["shards"] if s["split"] == "dev"]
    d1_train, _, d2_train_raw, d2_dev_raw = _collect_d1_d2_split_shards(False)
    d2_train_entries, _ = _collect_d2_no_fortis_entries(d2_train_raw, d2_dev_raw)
    d2_v23_shards: list[Path] = []
    d2_v23_dev_shards: list[Path] = []
    if D2_V22_MANIFEST.is_file():
        dm = json.loads(D2_V22_MANIFEST.read_text(encoding="utf-8"))
        for ent in dm.get("shards", ()):
            p_e = Path(ent["path"])
            if p_e.is_file() and ent.get("split", "train") == "train":
                d2_train_entries.append((p_e, None))
    d23_cand = Path(args.d2_v23_manifest)
    if not d23_cand.is_file():
        alt_m = d23_cand.parent / ("manifest.json" if d23_cand.name != "manifest.json" else "manifest_counterfactual.json")
        if alt_m.is_file():
            d23_cand = alt_m
    if d23_cand.is_file():
        dm23 = json.loads(d23_cand.read_text(encoding="utf-8"))
        for ent in dm23.get("shards", ()):
            p_e = Path(ent["path"])
            if not p_e.is_file():
                continue
            sp_e = ent.get("split", "train")
            if sp_e == "train":
                d2_v23_shards.append(p_e)
            elif sp_e == "dev":
                d2_v23_dev_shards.append(p_e)
        print(f"[Teacher-v23] Loaded dedicated D2_v23 pool: {len(d2_v23_shards)} train / {len(d2_v23_dev_shards)} dev shards from {d23_cand}", flush=True)
    fly_shards = json.loads(DEFAULT_FLYWHEEL_V2.read_text(encoding="utf-8"))["shards"]

    by_fam_dev: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for s in dev_all:
        by_fam_dev[s["source_family"]].append(s)
    fixed_dev_shards = []
    for fam, cap in (("m33_g2019_shim_50h", 12), ("m36_g2019_primary", 10), ("m36_matched_pair", 3), ("m27_g2025_180h", 5)):
        lst = sorted(by_fam_dev.get(fam, []), key=lambda x: x["path"])
        if lst:
            fixed_dev_shards.extend(lst[:: max(1, len(lst) // cap)][:cap])

    all_wf_shards = sorted(SYNTH_WIDE_F0_DIR.glob("shard_*.npz"))
    wf_train_shards, wf_dev_shards = all_wf_shards[:-10], all_wf_shards[-10:]

    rm = json.loads(REAL_1000H_MANIFEST.read_text(encoding="utf-8"))
    sing_shards: list[tuple[Path, int]] = []
    for lane, sr_l in (("lane_a_24k", 24000), ("lane_b_16k", 16000)):
        for s in rm["shards"][lane]:
            if any(any(k in str(x).lower() for k in ("gtsinger", "m4_opencpop", "vocalset")) for x in s.get("sources", [])):
                p_s = Path(s["path"])
                if p_s.is_file():
                    sing_shards.append((p_s, sr_l))

    wavlm = FrozenWavLM25()
    ac_fe = TorchAcoustic165Core2Frontend(device)
    area_proxy = Tract2AreaProxyM33(in_dim=20, hidden=384, blocks=5).to(device).eval().requires_grad_(False)
    ck_a = torch.load(str(AREA_PROXY_CKPT), map_location=device, weights_only=False)
    area_proxy.load_state_dict(ck_a.get("model", ck_a), strict=True)

    teacher = Vox2TractM33Teacher(hidden=320, blocks=6, heads=8, conv_k=31).to(device)
    ref_teacher = Vox2TractM33Teacher(hidden=320, blocks=6, heads=8, conv_k=31).to(device).eval().requires_grad_(False)
    ck_w = torch.load(str(args.warmstart), map_location="cpu", weights_only=False)
    sd_w = ck_w.get("model", ck_w)
    teacher.load_state_dict(sd_w, strict=True)
    ref_teacher.load_state_dict(sd_w, strict=True)
    ema_teacher = copy.deepcopy(teacher).eval().requires_grad_(False)

    opt = torch.optim.AdamW(teacher.parameters(), lr=args.lr, weight_decay=1e-4, fused=(device.type == "cuda"))
    start_step = 0
    if args.resume and Path(args.resume).is_file():
        ck_r = torch.load(str(args.resume), map_location="cpu", weights_only=False)
        teacher.load_state_dict(ck_r["model"], strict=True)
        ema_teacher.load_state_dict(ck_r.get("ema_model", ck_r["model"]), strict=True)
        if "optimizer" in ck_r:
            opt.load_state_dict(ck_r["optimizer"])
        start_step = int(ck_r.get("step", 0))
        print(f"[Teacher-v23] Resumed @ step {start_step}", flush=True)

    Path(args.metrics_path).write_text("", encoding="utf-8")
    base_ev = evaluate_teacher_v23(ema_teacher, wavlm, ac_fe, area_proxy, val_real_items, luts, fixed_dev_shards, wf_dev_shards, device, d2_v23_dev_shards=d2_v23_dev_shards)
    _append_jsonl_strict(Path(args.metrics_path), {"step": 0, "lr": args.lr, "train_loss": 0.0, "time": time.time(), **base_ev})
    print(f"[Teacher-v23 Step 0 Baseline] {json.dumps(base_ev, ensure_ascii=False)}", flush=True)

    def _score(ev: dict[str, float]) -> float:
        return (
            1.2 * ev["r2_mean_33"]
            + 0.45 * ev["val_real_all_c_place_acc"]
            + 0.25 * ev["val_real_palatal_place_acc"]
            + 0.30 * ev.get("val_d2_v23_lh_r", 0.0)
            - 2.6 * ev["val_wide_f0_hi500_mae"]
            - 1.2 * ev["val_wide_f0_lo75_mae"]
            - 2.0 * max(0.0, ev["dev_mae"] - 0.078)
        )

    best_score = _score(base_ev)
    best_step = start_step
    best_ev = dict(base_ev)
    _atomic_torch_save(ckpt_dir / "best.pt", {"step": 0, "model": ema_teacher.state_dict(), "metrics": base_ev})

    real_pf = _DirectStrictShardStreamer(al_tr_shards, clean_tr_meta, ucla_heldout, luts, batch_size=args.batch_size, workers=2, seed=args.seed)
    phys_pf = _Core22PhysPrefetcher(d1_train, d2_train_entries, leg_train, fly_shards, d2_v23_shards=d2_v23_shards, batch_size=args.batch_size, workers=3, seed=args.seed + 1)
    wf_pf = _SynthWideF0Prefetcher(wf_train_shards, batch_size=args.batch_size, max_frames=REAL_MAX_FRAMES, seed=args.seed + 2)
    sing_pf = _RealSingingPrefetcher(sing_shards, batch_size=args.batch_size, max_frames=REAL_MAX_FRAMES, seed=args.seed + 3)

    ra_min_n = float(2.0 * (0.72 - M33_MIN[IDX["RA"]]) / (M33_MAX[IDX["RA"]] - M33_MIN[IDX["RA"]]) - 1.0)
    asp_max_n = float(2.0 * (0.11 - M33_MIN[IDX["ASP_G"]]) / (M33_MAX[IDX["ASP_G"]] - M33_MIN[IDX["ASP_G"]]) - 1.0)
    ca_max_n = float(2.0 * (0.036 - M33_MIN[IDX["CA"]]) / (M33_MAX[IDX["CA"]] - M33_MIN[IDX["CA"]]) - 1.0)
    pr_max_n = float(2.0 * (1200.0 - M33_MIN[IDX["PR"]]) / (M33_MAX[IDX["PR"]] - M33_MIN[IDX["PR"]]) - 1.0)
    reg_max_n = float(2.0 * (0.45 - M33_MIN[IDX["REG"]]) / (M33_MAX[IDX["REG"]] - M33_MIN[IDX["REG"]]) - 1.0)

    ema_params = list(ema_teacher.parameters())
    src_params = list(teacher.parameters())
    wf_core_t = torch.from_numpy(_WF_CORE_MASK_33).to(device)
    wf_aux_t = torch.from_numpy(_WF_G2025_AUX_MASK_33).to(device)
    rng_t = np.random.default_rng(args.seed + 77)
    win: dict[str, list[float]] = defaultdict(list)
    t0 = time.perf_counter()

    try:
        for step in range(start_step + 1, args.steps + 1):
            teacher.train()
            warm = min(1.0, step / 400.0)
            lr_now = 2.0e-6 + (args.lr - 2.0e-6) * 0.5 * (1.0 + math.cos(math.pi * step / max(1, args.steps))) * warm
            for pg in opt.param_groups:
                pg["lr"] = lr_now

            # 45% Full-33D Phys (+ D2_v23 palatal/LH), 20% WideF0 (invariant 20D + extreme-F0), 20% Real speech, 15% Real singing
            m20 = step % 20
            lane = "B_phys" if m20 < 9 else ("C_widef0" if m20 < 13 else ("A_real" if m20 < 17 else "D_sing"))
            opt.zero_grad(set_to_none=True)

            if lane == "B_phys":
                pb = phys_pf.next_batch()
                waves_c = torch.from_numpy(pb["waves"]).to(device, non_blocking=True)
                labels = torch.from_numpy(pb["labels"]).to(device, non_blocking=True)
                mask = torch.from_numpy(pb["mask"]).to(device, non_blocking=True)
                vt = torch.from_numpy(pb["valid_t"]).to(device, non_blocking=True)
                f0 = torch.from_numpy(pb["f0"]).to(device, non_blocking=True)
                vf0 = torch.from_numpy(pb["vf0"]).to(device, non_blocking=True)
                areas = torch.from_numpy(pb["areas"]).to(device, non_blocking=True)
                area_mask = torch.from_numpy(pb["area_mask"]).to(device, non_blocking=True)
                is_dpdf = torch.from_numpy(pb["is_dpdfnet"]).to(device, non_blocking=True)
                non_dp = ~is_dpdf
                waves_in = waves_c.clone()
                if bool(non_dp.any()):
                    waves_in[non_dp] = apply_vox2tract_v23_student_aug(waves_c[non_dp], vt[non_dp], p_rir=0.18, p_noise=0.22, p_tel=0.10, p_gain=0.50)
                wl = wavlm.extract(waves_in)
                ac, _ = ac_fe(waves_in, vt, vtln_pairs=None)
                pc = compute_pitch_cues_torch(waves_in, f0, vf0)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    p_ctrl, p_area = teacher(wl, ac, pc, vt)
                l_full33 = _compute_full33_phys_loss(p_ctrl.float(), p_area.float(), labels, mask, vt, areas, area_mask)
                l_pl, _ = compute_place_ranking_loss_fp32(p_ctrl.float(), labels, mask, vt, area_mask, area_proxy)
                loss = 1.25 * l_full33 + 0.45 * l_pl

            elif lane == "C_widef0":
                wb = wf_pf.next_batch()
                waves_c = torch.from_numpy(wb["waves"]).to(device, non_blocking=True)
                labels = torch.from_numpy(wb["labels"]).to(device, non_blocking=True)
                mask = torch.from_numpy(wb["mask"]).to(device, non_blocking=True)
                f0 = torch.from_numpy(wb["f0"]).to(device, non_blocking=True)
                vf0 = torch.from_numpy(wb["vf0"]).to(device, non_blocking=True)
                vt = torch.from_numpy(wb["valid_t"]).to(device, non_blocking=True)
                is_hm = torch.from_numpy(wb["is_hi_modal"]).to(device, non_blocking=True)
                waves_in = apply_vox2tract_v23_student_aug(waves_c, vt, p_rir=0.15, p_noise=0.18, p_tel=0.06, p_gain=0.50)
                wl = wavlm.extract(waves_in)
                ac, _ = ac_fe(waves_in, vt, vtln_pairs=None)
                pc = compute_pitch_cues_torch(waves_in, f0, vf0)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    p_ctrl, _ = teacher(wl, ac, pc, vt)
                pf = p_ctrl.float()
                ext_m = vf0 & ((f0 >= 380.0) | (f0 <= 75.0))
                core_w = torch.where(ext_m, torch.full_like(f0, 2.5), torch.full_like(f0, 0.5)) * vt.float()
                aux_w = torch.where(ext_m, torch.full_like(f0, 0.15), torch.zeros_like(f0)) * vt.float()
                mf = mask.float() * (
                    core_w.unsqueeze(-1) * wf_core_t.float().view(1, 1, 33)
                    + aux_w.unsqueeze(-1) * wf_aux_t.float().view(1, 1, 33)
                )
                l_main = (F.smooth_l1_loss(pf, labels, beta=0.04, reduction="none") * mf).sum() / mf.sum().clamp_min(1.0)
                l_clean = (
                    (F.relu(pf[..., IDX["ASP_G"]] - asp_max_n) * is_hm.float()).sum() / is_hm.float().sum().clamp_min(1.0)
                    + (F.relu(pf[..., IDX["REG"]] - reg_max_n) * is_hm.float()).sum() / is_hm.float().sum().clamp_min(1.0)
                ) if bool(is_hm.any()) else l_main.new_zeros(())
                loss = 1.15 * l_main + 0.65 * l_clean

            elif lane == "A_real":
                rb = real_pf.next_batch()
                waves_c = torch.from_numpy(rb["waves"]).to(device, non_blocking=True)
                f0 = torch.from_numpy(rb["f0"]).to(device, non_blocking=True)
                vf0 = torch.from_numpy(rb["vf0"]).to(device, non_blocking=True)
                vt = torch.from_numpy(rb["valid_t"]).to(device, non_blocking=True)
                place_tgt = torch.from_numpy(rb["place_tgt"]).to(device, non_blocking=True)
                manner_tgt = torch.from_numpy(rb["manner_tgt"]).to(device, non_blocking=True)
                oral_obs_m = torch.from_numpy(rb["oral_obs_m"]).to(device, non_blocking=True)
                vowel_m = torch.from_numpy(rb["vowel_m"]).to(device, non_blocking=True)
                active_m = torch.from_numpy(rb["active_m"]).to(device, non_blocking=True)
                cons_guard_m = torch.from_numpy(rb["cons_guard_m"]).to(device, non_blocking=True)
                velar_vfric_m = torch.from_numpy(rb["velar_vfric_m"]).to(device, non_blocking=True)
                frame_w = torch.from_numpy(rb["frame_w"]).to(device, non_blocking=True)
                waves_in = apply_vox2tract_v23_student_aug(waves_c, vt, p_rir=0.20, p_noise=0.25, p_tel=0.12, p_gain=0.55)
                vtln_p = _sample_mild_vtln_pairs(waves_in.shape[0], 0.20, rng_t)
                with torch.no_grad():
                    wl_c = wavlm.extract(waves_c)
                    ac_c, _ = ac_fe(waves_c, vt, vtln_pairs=None)
                    pc_c = compute_pitch_cues_torch(waves_c, f0, vf0)
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                        ref_ctrl, ref_area = ref_teacher(wl_c, ac_c, pc_c, vt)
                    ref_ctrl, ref_area = ref_ctrl.float().detach(), ref_area.float().detach()
                    wl_s = wavlm.extract(waves_in)
                    ac_s, _ = ac_fe(waves_in, vt, vtln_pairs=vtln_p)
                    pc_s = compute_pitch_cues_torch(waves_in, f0, vf0)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    p_ctrl, p_area = teacher(wl_s, ac_s, pc_s, vt)
                pf = p_ctrl.float()
                l_pl, l_cl, _, l_vo, _ = compute_real_human_place_manner_loss(pf, place_tgt, manner_tgt, oral_obs_m, velar_vfric_m, frame_w, vt, area_proxy)
                bg_w, bg_m = _build_bg_tract_weights(vowel_m, active_m, cons_guard_m, vt)
                act_w, act_m = _build_active_tract_weights(place_tgt, manner_tgt, oral_obs_m, active_m, vt)
                t_err = F.smooth_l1_loss(pf[..., :20], ref_ctrl[..., :20], beta=0.02, reduction="none")
                l_bg = (t_err * bg_w).sum() / (bg_m.float().sum().clamp_min(1.0) * 20.0) if bool(bg_m.any()) else t_err.new_zeros(())
                l_ac = (t_err * act_w).sum() / (act_m.float().sum().clamp_min(1.0) * 20.0) if bool(act_m.any()) else t_err.new_zeros(())
                lo_m = (vt & ((~vf0) | (f0 <= 380.0))).float()
                l_sr = (F.smooth_l1_loss(pf[..., 20:], ref_ctrl[..., 20:], beta=0.015, reduction="none") * lo_m.unsqueeze(-1)).sum() / (lo_m.sum().clamp_min(1.0) * 13.0)
                l_ar = (F.smooth_l1_loss(p_area.float(), ref_area, beta=0.08, reduction="none") * vt.float().unsqueeze(-1)).sum() / (vt.float().sum().clamp_min(1.0) * 65.0)
                loss = 0.65 * l_pl + 0.35 * l_cl + 0.15 * l_vo + 1.30 * l_bg + 0.30 * l_ac + 1.30 * l_sr + 0.20 * l_ar

            else:  # D_sing
                sb = sing_pf.next_batch()
                waves_c = torch.from_numpy(sb["waves"]).to(device, non_blocking=True)
                f0 = torch.from_numpy(sb["f0"]).to(device, non_blocking=True)
                vf0 = torch.from_numpy(sb["vf0"]).to(device, non_blocking=True)
                vt = torch.from_numpy(sb["valid_t"]).to(device, non_blocking=True)
                is_br = torch.from_numpy(sb["is_breathy"]).to(device, non_blocking=True)
                waves_in = apply_vox2tract_v23_student_aug(waves_c, vt, p_rir=0.15, p_noise=0.15, p_tel=0.04, p_gain=0.50)
                with torch.no_grad():
                    wl_c = wavlm.extract(waves_c)
                    ac_c, _ = ac_fe(waves_c, vt, vtln_pairs=None)
                    pc_c = compute_pitch_cues_torch(waves_c, f0, vf0)
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                        ref_ctrl, ref_area = ref_teacher(wl_c, ac_c, pc_c, vt)
                    ref_ctrl, ref_area = ref_ctrl.float().detach(), ref_area.float().detach()
                    wl_s = wavlm.extract(waves_in)
                    ac_s, _ = ac_fe(waves_in, vt, vtln_pairs=None)
                    pc_s = compute_pitch_cues_torch(waves_in, f0, vf0)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    p_ctrl, p_area = teacher(wl_s, ac_s, pc_s, vt)
                pf = p_ctrl.float()
                vm_f = vt.float()
                l_tr = (F.smooth_l1_loss(pf[..., :20], ref_ctrl[..., :20], beta=0.025, reduction="none") * vm_f.unsqueeze(-1)).sum() / (vm_f.sum().clamp_min(1.0) * 20.0)
                l_ar = (F.smooth_l1_loss(p_area.float(), ref_area, beta=0.08, reduction="none") * vm_f.unsqueeze(-1)).sum() / (vm_f.sum().clamp_min(1.0) * 65.0)
                sk = (vt & ((~vf0) | (f0 <= 350.0) | is_br)).float()
                l_sk = (F.smooth_l1_loss(pf[..., 20:], ref_ctrl[..., 20:], beta=0.015, reduction="none") * sk.unsqueeze(-1)).sum() / (sk.sum().clamp_min(1.0) * 13.0) if bool(sk.sum() > 0) else l_tr.new_zeros(())
                hi_clean = vt & vf0 & (f0 > 350.0) & (pc_c[..., 2] > 0.72) & (~is_br)
                if bool(hi_clean.any()):
                    hm = hi_clean.float(); hd = hm.sum().clamp_min(1.0)
                    l_guard = (
                        1.5 * (F.relu(ra_min_n - pf[..., IDX["RA"]]) * hm).sum() / hd
                        + 1.5 * (F.relu(pf[..., IDX["ASP_G"]] - asp_max_n) * hm).sum() / hd
                        + 1.0 * (F.relu(pf[..., IDX["CA"]] - ca_max_n) * hm).sum() / hd
                        + 1.0 * (F.relu(pf[..., IDX["PR"]] - pr_max_n) * hm).sum() / hd
                        + 1.0 * (F.relu(pf[..., IDX["REG"]] - reg_max_n) * hm).sum() / hd
                    )
                else:
                    l_guard = l_tr.new_zeros(())
                loss = 1.0 * l_tr + 0.20 * l_ar + 1.20 * l_sk + 1.40 * l_guard

            if torch.isfinite(loss):
                loss.backward()
                torch.nn.utils.clip_grad_norm_(teacher.parameters(), 1.5)
                opt.step()
                ema_d = min(0.995, (1.0 + step) / (10.0 + step))
                with torch.no_grad():
                    torch._foreach_lerp_(ema_params, src_params, 1.0 - ema_d)
                win["loss"].append(float(loss.detach()))

            if step % 50 == 0 or step == args.steps:
                el = max(1e-3, time.perf_counter() - t0)
                eta_m = ((args.steps - step) / max((step - start_step) / el, 1e-6)) / 60.0
                row: dict[str, Any] = {"step": step, "lr": lr_now, "train_loss": round(float(np.mean(win["loss"])) if win["loss"] else 0.0, 5), "time": time.time()}
                if step % args.eval_every == 0 or step == args.steps:
                    ev = evaluate_teacher_v23(ema_teacher, wavlm, ac_fe, area_proxy, val_real_items, luts, fixed_dev_shards, wf_dev_shards, device, d2_v23_dev_shards=d2_v23_dev_shards)
                    sc = _score(ev)
                    row.update(ev); row["score"] = round(sc, 5)
                    if sc > best_score:
                        best_score, best_step, best_ev = sc, step, dict(ev)
                        _atomic_torch_save(ckpt_dir / "best.pt", {"step": step, "model": ema_teacher.state_dict(), "metrics": best_ev, "score": best_score})
                    _atomic_torch_save(ckpt_dir / "latest.pt", {"step": step, "model": teacher.state_dict(), "ema_model": ema_teacher.state_dict(), "optimizer": opt.state_dict(), "metrics": ev})
                    vram_gb = (torch.cuda.max_memory_allocated(device) / 1024**3) if device.type == "cuda" else 0.0
                    its = (step - start_step) / max(1e-3, time.perf_counter() - t0)
                    print(f"[Teacher-v23 s={step}/{args.steps}] loss={row['train_loss']:.4f} | r2={ev['r2_mean_33']:.4f} (tr={ev['r2_tract20']:.4f} sr={ev['r2_source13']:.4f}) | wf500={ev['val_wide_f0_hi500_mae']:.4f} lh_r={ev['val_d2_v23_lh_r']:.3f} | all_c={ev['val_real_all_c_place_acc']:.3f} pal={ev['val_real_palatal_place_acc']:.3f} | {its:.2f} it/s (VRAM {vram_gb:.1f}G) | ETA {eta_m:.1f}m", flush=True)
                    _update_core23_status(
                        status="running", step=step, total_steps=args.steps, eta_min=eta_m,
                        note=f"Phase 2.1A Teacher s={step}/{args.steps} r2={ev['r2_mean_33']:.4f} wf500={ev['val_wide_f0_hi500_mae']:.4f} lh_r={ev['val_d2_v23_lh_r']:.3f} all_c={ev['val_real_all_c_place_acc']:.3f}",
                        metrics=ev, ckpt_dir_override=ckpt_dir, metrics_file_override=Path(args.metrics_path), log_file_override=ckpt_dir / "train.log",
                    )
                _append_jsonl_strict(Path(args.metrics_path), row)
                _atomic_write_json_strict(ckpt_dir / "progress.json", {"stage": "P2_1_vox2tract", "substage": "teacher_v23", "step": step, "total_steps": args.steps, "train_loss": row["train_loss"], "eta_minutes": round(eta_m, 2), "best_step": best_step, "metrics": best_ev, "updated_at": time.time()})
                win.clear()
    finally:
        real_pf.close(); phys_pf.close(); wf_pf.close(); sing_pf.close()

    summary = {"version": "vox2tract_m33_stage4_v23", "best_step": best_step, "baseline_r2": base_ev, "best_metrics": best_ev, "elapsed_min": round((time.perf_counter() - t0) / 60.0, 2)}
    _atomic_write_json_strict(ckpt_dir / "summary.json", summary)
    print(f"[Teacher-v23 DONE] best_step={best_step} | {json.dumps(best_ev, ensure_ascii=False)}", flush=True)


if __name__ == "__main__":
    main()
