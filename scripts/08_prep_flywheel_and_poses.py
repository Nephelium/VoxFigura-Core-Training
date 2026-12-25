"""Stage 08: Core 2.3 unified teacher flywheel, canonical pose bank purification, and ref_dynamic_m33_bank v23 rebuild.

Modes:
  - `flywheel`         : Run `prep_core23_flywheel.py` to cache v23 teacher trajectories & speaker embeddings.
  - `purify-poses`     : Run `purify_m33_pose_bank_v23.py` to build minimum-area purified `canonical_m33_poses_narrow.json`.
  - `ref-dynamic-bank` : Rebuild `ref_dynamic_m33_bank.json` (16-point normalized M33 dynamic templates) using
                         `Vox2Tract-Lite v23` ONNX over an IPA single-phone reference recording directory (addresses #130).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import runpy
import sys
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
from voxfigura_train.config import bootstrap_paths, out_root

bootstrap_paths()


def rebuild_ref_dynamic_bank_v23(
    index_json: Path,
    vox2tract_onnx: Path,
    out_json: Path,
    *,
    n_points: int = 16,
) -> dict[str, Any]:
    """Rebuild `ref_dynamic_m33_bank.json` with Vox2Tract-Lite v23 ONNX.

    Reads an IPA reference index (`index.json` + aligned WAV spans), runs `Vox2Tract-Lite v23`
    on each phone's target span (including closure + release), resamples every valid take to
    `n_points` (default 16) normalized M33 frames in `[-1, 1]`, and aggregates per-symbol
    median trajectories in the exact schema consumed by `engine/m33_onnx_runtime.py`.
    """
    import onnxruntime as ort
    import soundfile as sf
    from scipy.signal import resample_poly

    from voxfigura_train.pipeline.m33_contract import M33_NAMES, normalize_m33
    from voxfigura_train.pipeline.vox2align_m33_vocab import ALIGN_M33_VOCAB, SYM2ID
    from m33_onnx_runtime import extract_m33_acoustic_165_np, extract_m33_wide_f0_np, run_vox2tract_m33_session

    meta = json.loads(index_json.read_text(encoding="utf-8"))
    entries = meta.get("items") or meta.get("entries") or []
    sess = ort.InferenceSession(str(vox2tract_onnx), providers=["CPUExecutionProvider"])

    per_sym_takes: dict[str, list[np.ndarray]] = {}
    per_sym_lens: dict[str, list[int]] = {}
    for item in entries:
        sym = str(item.get("symbol") or item.get("ipa") or "").strip()
        wav_rel = item.get("wav_path") or item.get("audio_path")
        if not sym or not wav_rel:
            continue
        wav_path = (index_json.parent / wav_rel) if not Path(wav_rel).is_absolute() else Path(wav_rel)
        if not wav_path.is_file():
            continue
        wav, sr = sf.read(str(wav_path), dtype="float32", always_2d=False)
        if wav.ndim > 1:
            wav = wav.mean(axis=1)
        if sr != 16000:
            wav = resample_poly(wav, 16000, sr).astype(np.float32)
        f0_50, v_50, _, _ = extract_m33_wide_f0_np(wav)
        ac165 = extract_m33_acoustic_165_np(wav, f0_50, v_50)
        m33_phys, _ = run_vox2tract_m33_session(sess, ac165, f0_50, v_50)
        t0 = max(0, int(round(float(item.get("start_s", 0.0)) * 50.0)))
        t1 = min(len(m33_phys), int(round(float(item.get("end_s", len(m33_phys) / 50.0)) * 50.0)))
        if t1 - t0 < 2:
            continue
        seg_norm = normalize_m33(m33_phys[t0:t1]).astype(np.float32)
        src_u = np.linspace(0.0, 1.0, seg_norm.shape[0], dtype=np.float32)
        dst_u = np.linspace(0.0, 1.0, n_points, dtype=np.float32)
        resampled = np.stack([np.interp(dst_u, src_u, seg_norm[:, d]) for d in range(33)], axis=-1)
        per_sym_takes.setdefault(sym, []).append(resampled)
        per_sym_lens.setdefault(sym, []).append(t1 - t0)

    templates: dict[str, Any] = {}
    covered_in_vocab = 0
    for sym in sorted(per_sym_takes):
        stack = np.stack(per_sym_takes[sym], axis=0)
        med_traj = np.median(stack, axis=0)
        vid = int(SYM2ID.get(sym, -1))
        if vid >= 0:
            covered_in_vocab += 1
        templates[sym] = {
            "vocab_id": vid,
            "n_takes": int(stack.shape[0]),
            "median_frames_50hz": int(round(float(np.median(per_sym_lens[sym])))),
            "traj_16x33_norm": [[round(float(x), 5) for x in row] for row in med_traj],
        }

    payload = {
        "names_33": list(M33_NAMES),
        "vocab_size": len(ALIGN_M33_VOCAB),
        "covered_symbols": len(templates),
        "covered_in_vocab": covered_in_vocab,
        "source": "rebuilt_with_vox2tract_lite_v23_onnx",
        "templates": templates,
    }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return payload


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--mode", choices=["flywheel", "purify-poses", "ref-dynamic-bank"], default="flywheel")
    ap.add_argument("--index-json", type=Path, default=None)
    ap.add_argument("--vox2tract-onnx", type=Path, default=None)
    ap.add_argument("--out-json", type=Path, default=out_root() / "staging_core23" / "ref_dynamic_m33_bank.json")
    args, rest = ap.parse_known_args()
    if args.mode == "flywheel":
        sys.argv = ["prep_core23_flywheel", *rest]
        runpy.run_module("voxfigura_train.pipeline.prep_core23_flywheel", run_name="__main__")
    elif args.mode == "purify-poses":
        sys.argv = ["purify_m33_pose_bank_v23", *rest]
        runpy.run_module("voxfigura_train.pipeline.purify_m33_pose_bank_v23", run_name="__main__")
    else:
        if not args.index_json or not args.vox2tract_onnx:
            ap.error("--mode ref-dynamic-bank requires --index-json and --vox2tract-onnx")
        res = rebuild_ref_dynamic_bank_v23(args.index_json, args.vox2tract_onnx, args.out_json)
        print(f"Rebuilt {args.out_json}: {res['covered_symbols']} symbols ({res['covered_in_vocab']} in 252 vocab).")


if __name__ == "__main__":
    main()
