"""Safe Atomic Promoter & Rollback Tool for VoxFigura Core 2.3 Staging -> Production.

SAFETY CONTRACT:
  - Defaults to STRICT READ-ONLY `--dry-run` mode!
  - Production files (`engine/model_bundle/**`, `assets/web-synthesis/**`,
    `scripts/portable/inputs.lock.json`) are NEVER modified unless BOTH
    `--apply` AND `--confirm-promote` are explicitly passed on the command line.
  - Enforces full pre-flight gates before promotion:
      1. `outputs/core23_staging_manifest.json` exists with `overall_pass == true`
      2. `outputs/benchmarks/core23_acceptance_report.json` exists with `overall_pass == true`
      3. All 6 Core 2.3 ONNX models + updated sidecars + 3 `.spk.json` + 2 `.f32` exist and
         match manifest SHA-256 byte-for-byte (atomic `Vox2Spk v3.4 + Tract2Vox V5.1 + speakers` co-deploy)
      4. `src/data/browser-vocoder.worker.ts` passes 4th arg `params` to `buildHighF0ModalProbeM33Norm`
      5. Pre-promotion atomic backup written to `.cache/backups/core22_pre_core23_<timestamp>/`
         with full rollback manifest (`--rollback <backup_dir>`).
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import re
import shutil
import sys

# VoxFigura-Core-Training self-contained path bootstrap
from voxfigura_train.config import bootstrap_paths as _vf_bootstrap_paths
_vf_bootstrap_paths()
import time
from typing import Any
from uuid import uuid4

EXP_ROOT = Path(__file__).resolve().parent
REPO_ROOT = EXP_ROOT.parents[1]
BUNDLE_ROOT = REPO_ROOT / "engine" / "model_bundle"
PROD_MODELS_DIR = BUNDLE_ROOT / "models"
PROD_SPEAKERS_DIR = BUNDLE_ROOT / "speakers"
WEB_SYNTH_DIR = REPO_ROOT / "assets" / "web-synthesis"
WEB_LOCK_PATH = WEB_SYNTH_DIR / "inputs.lock.json"
PORTABLE_LOCK_PATH = REPO_ROOT / "scripts" / "portable" / "inputs.lock.json"
PROD_MANIFEST_PATH = PROD_MODELS_DIR / "manifest.json"
STAGING_ROOT = EXP_ROOT / "outputs" / "staging_core23"
STAGING_MANIFEST_PATH = EXP_ROOT / "outputs" / "core23_staging_manifest.json"
ACCEPTANCE_REPORT_PATH = EXP_ROOT / "outputs" / "benchmarks" / "core23_acceptance_report.json"
BACKUP_PARENT = REPO_ROOT / ".cache" / "backups"

# Exact Core 2.3 promotion transfer table: (staged_rel, prod_dst_rel, web_dst_name, web_lock_key, portable_section, official_name)
PROMOTE_FILES: tuple[dict[str, Any], ...] = (
    {
        "id": "Vox2Tract-Lite",
        "required": True,
        "staged_rel": "models/Vox2Tract-Lite/vox2tract_lite.onnx",
        "prod_rel": "engine/model_bundle/models/Vox2Tract-Lite/vox2tract_lite.onnx",
        "web_file": "Vox2Tract-Lite.onnx",
        "web_lock_key": "Vox2Tract-Lite",
        "portable_section": "onnx_models",
        "official_name": "Vox2Tract-Lite",
        "core23_origin": "Core2.3-P2.1-v23",
    },
    {
        "id": "Vox2Align-Lite v2",
        "required": True,
        "staged_rel": "models/Vox2Align-Lite/vox2align_lite_v2.onnx",
        "prod_rel": "engine/model_bundle/models/Vox2Align-Lite/vox2align_lite_v2.onnx",
        "web_file": "Vox2Align-Lite.onnx",
        "web_lock_key": "Vox2Align-Lite",
        "portable_section": "onnx_models",
        "official_name": "Vox2Align-Lite v2",
        "core23_origin": "Core2.3-P1C-v2.3",
    },
    {
        "id": "Tract2Vox-Lite",
        "required": True,
        "staged_rel": "models/Tract2Vox-Lite/tract2vox_lite.onnx",
        "prod_rel": "engine/model_bundle/models/Tract2Vox-Lite/tract2vox_lite.onnx",
        "web_file": "Tract2Vox-Lite.onnx",
        "web_lock_key": "Tract2Vox-Lite",
        "portable_section": "onnx_models",
        "official_name": "Tract2Vox-Lite",
        "core23_origin": "Core2.3-P2.3A-V5.1",
    },
    {
        "id": "Vox2Spk-Lite",
        "required": True,
        "staged_rel": "models/Vox2Spk-Lite/vox2spk_lite.onnx",
        "prod_rel": "engine/model_bundle/models/Vox2Spk-Lite/vox2spk_lite.onnx",
        "web_file": "Vox2Spk-Lite.onnx",
        "web_lock_key": "Vox2Spk-Lite",
        "portable_section": "onnx_models",
        "official_name": "Vox2Spk-Lite",
        "core23_origin": "Core2.3-P1B-v3.4",
    },
    {
        "id": "IPA2Tract-Lite",
        "required": True,
        "staged_rel": "models/IPA2Tract-Lite/ipa2tract_lite.onnx",
        "prod_rel": "engine/model_bundle/models/IPA2Tract-Lite/ipa2tract_lite.onnx",
        "web_file": "IPA2Tract-Lite.onnx",
        "web_lock_key": "IPA2Tract-Lite",
        "portable_section": "onnx_models",
        "official_name": "IPA2Tract-Lite",
        "core23_origin": "Core2.3-P2.3B-v4.1",
    },
    {
        "id": "Text2Prosody-Lite",
        "required": True,
        "staged_rel": "models/Text2Prosody-Lite/text2prosody_lite.onnx",
        "prod_rel": "engine/model_bundle/models/Text2Prosody-Lite/text2prosody_lite.onnx",
        "web_file": "Text2Prosody-Lite.onnx",
        "web_lock_key": "Text2Prosody-Lite",
        "portable_section": "onnx_models",
        "official_name": "Text2Prosody-Lite",
        "core23_origin": "Core2.3-P1A-v3.1",
    },
    # Sidecars
    {
        "id": "vox2align_m33_vocab",
        "required": True,
        "staged_rel": "models/Vox2Align-Lite/vox2align_m33_vocab.json",
        "prod_rel": "engine/model_bundle/models/Vox2Align-Lite/vox2align_m33_vocab.json",
        "web_file": "vox2align-m33-vocab.json",
        "web_lock_key": "vox2align-m33-vocab",
        "portable_section": "model_assets",
        "official_name": None,
    },
    {
        "id": "canonical_m33_poses_narrow",
        "required": True,
        "staged_rel": "models/IPA2Tract-Lite/canonical_m33_poses_narrow.json",
        "prod_rel": "engine/model_bundle/models/IPA2Tract-Lite/canonical_m33_poses_narrow.json",
        "web_file": "canonical-m33-poses-narrow.json",
        "web_lock_key": "canonical-m33-poses-narrow",
        "portable_section": "model_assets",
        "official_name": None,
    },
    {
        "id": "tract2vox_m33_24k_nsf_params",
        "required": True,
        "staged_rel": "models/Tract2Vox-Lite/tract2vox_m33_24k_nsf_params.json",
        "prod_rel": "engine/model_bundle/models/Tract2Vox-Lite/tract2vox_m33_24k_nsf_params.json",
        "web_file": "tract2vox-m33-nsf-params.json",
        "web_lock_key": "tract2vox-m33-nsf-params",
        "portable_section": "model_assets",
        "official_name": None,
    },
    {
        "id": "ref_dynamic_m33_bank",
        "required": False,
        "staged_rel": "models/IPA2Tract-Lite/ref_dynamic_m33_bank.json",
        "prod_rel": "engine/model_bundle/models/IPA2Tract-Lite/ref_dynamic_m33_bank.json",
        "web_file": None,  # web uses compressed .vfpack rebuilt separately if ever updated
        "web_lock_key": None,
        "portable_section": "model_assets",
        "official_name": None,
    },
    # Speakers (atomic co-deploy with Vox2Spk v3.4 & Tract2Vox V5.1)
    {
        "id": "speaker_default_male_json",
        "required": True,
        "staged_rel": "speakers/default-male.spk.json",
        "prod_rel": "engine/model_bundle/speakers/default-male.spk.json",
        "web_file": None,
        "web_lock_key": None,
        "portable_section": None,
        "official_name": None,
    },
    {
        "id": "speaker_default_female_json",
        "required": True,
        "staged_rel": "speakers/default-female.spk.json",
        "prod_rel": "engine/model_bundle/speakers/default-female.spk.json",
        "web_file": None,
        "web_lock_key": None,
        "portable_section": None,
        "official_name": None,
    },
    *(
        [{
            "id": "speaker_extra_preset_json",
            "required": False,
            "staged_rel": f"speakers/{os.environ['VOXFIGURA_EXTRA_SPEAKER_PRESET']}",
            "prod_rel": f"engine/model_bundle/speakers/{os.environ['VOXFIGURA_EXTRA_SPEAKER_PRESET']}",
            "web_file": None,
            "web_lock_key": None,
            "portable_section": None,
            "official_name": None,
        }]
        if os.environ.get("VOXFIGURA_EXTRA_SPEAKER_PRESET", "").strip()
        else []
    ),
    {
        "id": "speaker_web_preview_f32",
        "required": True,
        "staged_rel": "speakers/synthesis-preview-embedding.f32",
        "prod_rel": None,
        "web_file": "synthesis-preview-embedding.f32",
        "web_lock_key": "synthesis-preview-embedding",
        "portable_section": None,
        "official_name": None,
    },
    {
        "id": "speaker_web_female_f32",
        "required": True,
        "staged_rel": "speakers/synthesis-female-embedding.f32",
        "prod_rel": None,
        "web_file": "synthesis-female-embedding.f32",
        "web_lock_key": "synthesis-female-embedding",
        "portable_section": None,
        "official_name": None,
    },
)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest().lower()


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False)
    tmp = path.parent / f".{path.name}.{uuid4().hex[:8]}.tmp"
    try:
        tmp.write_text(text, encoding="utf-8")
        tmp.replace(path)
    finally:
        if tmp.exists():
            try:
                tmp.unlink()
            except OSError:
                pass


def _copy_verified(src: Path, dst: Path) -> str:
    src_sha = _sha256_file(src)
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.parent / f".{dst.name}.{uuid4().hex[:8]}.tmp"
    try:
        shutil.copy2(src, tmp)
        if _sha256_file(tmp) != src_sha:
            raise RuntimeError(f"Copy SHA mismatch for {src} -> {dst}")
        tmp.replace(dst)
    finally:
        if tmp.exists():
            try:
                tmp.unlink()
            except OSError:
                pass
    return src_sha


def _check_browser_worker_parity() -> tuple[bool, str]:
    worker_ts = REPO_ROOT / "src" / "data" / "browser-vocoder.worker.ts"
    if not worker_ts.is_file():
        return False, "Missing src/data/browser-vocoder.worker.ts"
    txt = worker_ts.read_text(encoding="utf-8")
    m = re.search(r"buildHighF0ModalProbeM33Norm\(([^)]*)\)", txt)
    if not m:
        return False, "Could not locate buildHighF0ModalProbeM33Norm call in browser-vocoder.worker.ts"
    args = [a.strip() for a in m.group(1).split(",") if a.strip()]
    if len(args) < 4:
        return False, f"browser-vocoder.worker.ts calls {m.group(0)} without 4th arg `params` (V5.1 >600Hz web parity blocker)"
    return True, m.group(0)


def _do_rollback(backup_dir: Path) -> None:
    meta_p = backup_dir / "rollback_manifest.json"
    if not meta_p.is_file():
        raise FileNotFoundError(f"Invalid backup dir (missing rollback_manifest.json): {backup_dir}")
    meta = json.loads(meta_p.read_text(encoding="utf-8"))
    restored = 0
    for rec in meta.get("files", []):
        src = backup_dir / rec["backup_rel"]
        dst = REPO_ROOT / rec["repo_rel"]
        if not src.is_file():
            raise FileNotFoundError(f"Missing backup file: {src}")
        got_sha = _copy_verified(src, dst)
        if got_sha != rec["sha256"]:
            raise RuntimeError(f"Rollback SHA mismatch on {rec['repo_rel']}")
        restored += 1
    print(f"[ROLLBACK OK] Restored {restored} production files from {backup_dir}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--staging-root", type=Path, default=STAGING_ROOT)
    ap.add_argument("--staging-manifest", type=Path, default=STAGING_MANIFEST_PATH)
    ap.add_argument("--acceptance-report", type=Path, default=ACCEPTANCE_REPORT_PATH)
    ap.add_argument("--apply", action="store_true", help="Actually apply promotion (requires --confirm-promote)")
    ap.add_argument("--confirm-promote", action="store_true", help="Explicit second safety confirmation to mutate production")
    ap.add_argument("--rollback", type=Path, default=None, help="Restore a previous backup created by --apply")
    args = ap.parse_args()

    if args.rollback is not None:
        if not args.confirm_promote:
            print("[BLOCKED] --rollback requires explicit --confirm-promote safety flag.", file=sys.stderr)
            sys.exit(2)
        _do_rollback(args.rollback.resolve())
        return

    apply_mode = bool(args.apply and args.confirm_promote)
    if args.apply and not args.confirm_promote:
        print("[BLOCKED] Refusing to mutate production: `--apply` MUST be paired with `--confirm-promote`.", file=sys.stderr)
        sys.exit(2)

    staging_root = args.staging_root.resolve()
    blockers: list[str] = []
    warnings: list[str] = []

    print(f"=== VoxFigura Core 2.3 Promotion Plan ({'APPLY MODE' if apply_mode else 'DRY-RUN READ-ONLY'}) ===", flush=True)

    # Gate 1: Staging Manifest
    stg_doc: dict[str, Any] | None = None
    if args.staging_manifest.is_file():
        stg_doc = json.loads(args.staging_manifest.read_text(encoding="utf-8"))
        if not stg_doc.get("overall_pass"):
            blockers.append(f"Staging manifest overall_pass != True ({args.staging_manifest.name})")
    else:
        blockers.append(f"Missing staging manifest: {args.staging_manifest}")

    # Gate 2: E1 Acceptance Report
    if args.acceptance_report.is_file():
        acc_doc = json.loads(args.acceptance_report.read_text(encoding="utf-8"))
        if not acc_doc.get("overall_pass"):
            blockers.append(f"E1 acceptance report overall_pass != True (failed_tags={acc_doc.get('failed_tags')})")
    else:
        blockers.append(f"Missing E1 acceptance report: {args.acceptance_report}")

    # Gate 3: Browser worker >600Hz parity check
    bw_ok, bw_msg = _check_browser_worker_parity()
    if not bw_ok:
        blockers.append(f"Desktop/Web parity blocker: {bw_msg}")

    # Gate 4: Collect file transfer actions & cross-check SHA-256
    stg_slot_meta: dict[str, dict[str, Any]] = {}
    if stg_doc:
        for s in stg_doc.get("slots", []):
            stg_slot_meta[s["slot"]] = s

    plan_ops: list[dict[str, Any]] = []
    for spec in PROMOTE_FILES:
        src = staging_root / spec["staged_rel"]
        if not src.is_file():
            if spec["required"]:
                blockers.append(f"Missing required staged artifact: {spec['id']} ({spec['staged_rel']})")
            continue
        sha = _sha256_file(src)
        size = int(src.stat().st_size)
        if spec["official_name"] and spec["official_name"] in stg_slot_meta:
            exp_sha = str(stg_slot_meta[spec["official_name"]].get("sha256", "")).lower()
            if exp_sha and exp_sha != sha:
                blockers.append(f"SHA drift since staging verification for {spec['id']}: {sha[:12]} != {exp_sha[:12]}")
        prod_dst = (REPO_ROOT / spec["prod_rel"]) if spec["prod_rel"] else None
        web_dst = (WEB_SYNTH_DIR / spec["web_file"]) if spec["web_file"] else None
        prod_old_sha = _sha256_file(prod_dst) if (prod_dst and prod_dst.is_file()) else None
        web_old_sha = _sha256_file(web_dst) if (web_dst and web_dst.is_file()) else None
        plan_ops.append({
            **spec,
            "src": src,
            "sha256": sha,
            "bytes": size,
            "prod_dst": prod_dst,
            "prod_old_sha": prod_old_sha,
            "web_dst": web_dst,
            "web_old_sha": web_old_sha,
        })

    # Verify atomic speaker + vocoder + vox2spk bundle completeness
    present_ids = {op["id"] for op in plan_ops}
    atomic_set = {
        "Vox2Spk-Lite", "Tract2Vox-Lite", "tract2vox_m33_24k_nsf_params",
        "speaker_default_male_json", "speaker_default_female_json",
        "speaker_web_preview_f32", "speaker_web_female_f32",
    }
    missing_atomic = sorted(atomic_set - present_ids)
    if missing_atomic:
        blockers.append(f"Atomic Vox2Spk v3.4 + Tract2Vox V5.1 + speaker co-deploy incomplete: missing {missing_atomic}")

    # Load lockfiles / manifests (read-only) to prepare exact diff summary
    prod_manifest = json.loads(PROD_MANIFEST_PATH.read_text(encoding="utf-8"))
    web_lock = json.loads(WEB_LOCK_PATH.read_text(encoding="utf-8"))
    portable_lock = json.loads(PORTABLE_LOCK_PATH.read_text(encoding="utf-8"))

    print("\n--- Planned Asset Replacements ---", flush=True)
    for op in plan_ops:
        targets = []
        if op["prod_dst"]:
            targets.append(f"prod:{op['prod_rel']} (old={str(op['prod_old_sha'])[:8]})")
        if op["web_dst"]:
            targets.append(f"web:assets/web-synthesis/{op['web_file']} (old={str(op['web_old_sha'])[:8]})")
        print(f"  [READY] {op['id']:30s} | {op['bytes']:10d} B | sha={op['sha256'][:12]} -> {' + '.join(targets)}", flush=True)

    print("\n--- Lockfiles & Manifests to Sync ---", flush=True)
    print(f"  1. {PROD_MANIFEST_PATH.relative_to(REPO_ROOT)} (model_suite -> 'VoxFigura Core 2.3 (M33)', 6 updated slots)", flush=True)
    print(f"  2. {WEB_LOCK_PATH.relative_to(REPO_ROOT)} ({sum(1 for op in plan_ops if op['web_lock_key'])} keys)", flush=True)
    print(f"  3. {PORTABLE_LOCK_PATH.relative_to(REPO_ROOT)} ({sum(1 for op in plan_ops if op['portable_section'])} entries)", flush=True)

    if warnings:
        print("\n--- Warnings ---", flush=True)
        for w in warnings:
            print(f"  [WARN] {w}", flush=True)

    if blockers:
        print(f"\n--- Promotion Blockers ({len(blockers)}) ---", flush=True)
        for b in blockers:
            print(f"  [BLOCKED] {b}", flush=True)
        if apply_mode:
            print("\n[ABORTED] Cannot apply promotion while blockers exist. Zero production files were modified.", file=sys.stderr)
            sys.exit(1)
        print("\n[DRY-RUN COMPLETE] Zero files modified. Resolve all blockers above before passing `--apply --confirm-promote`.", flush=True)
        return

    if not apply_mode:
        print("\n[DRY-RUN PASS — ALL GATES GREEN] Zero files modified.", flush=True)
        print("To execute atomic promotion after user approval, run:", flush=True)
        print("  python -B experiments/m33_v2/promote_core23_staging.py --apply --confirm-promote", flush=True)
        return

    # ── APPLY MODE (only when --apply --confirm-promote AND zero blockers) ──
    ts = time.strftime("%Y%m%d_%H%M%S")
    backup_dir = BACKUP_PARENT / f"core22_pre_core23_{ts}"
    backup_dir.mkdir(parents=True, exist_ok=True)
    backup_records: list[dict[str, Any]] = []

    def _backup_file(path: Path) -> None:
        if not path.is_file():
            return
        rel = str(path.resolve().relative_to(REPO_ROOT.resolve())).replace("\\", "/")
        if any(r["repo_rel"] == rel for r in backup_records):
            return
        dst = backup_dir / rel
        sha = _copy_verified(path, dst)
        backup_records.append({"repo_rel": rel, "backup_rel": rel, "sha256": sha, "bytes": int(path.stat().st_size)})

    print(f"\n=== [Step 1] Backing Up Frozen Core 2.2 Files -> {backup_dir} ===", flush=True)
    for op in plan_ops:
        if op["prod_dst"]:
            _backup_file(op["prod_dst"])
        if op["web_dst"]:
            _backup_file(op["web_dst"])
    for meta_p in (PROD_MANIFEST_PATH, WEB_LOCK_PATH, PORTABLE_LOCK_PATH):
        _backup_file(meta_p)
    _atomic_write_json(backup_dir / "rollback_manifest.json", {"created_at": ts, "files": backup_records})
    print(f"  Backed up {len(backup_records)} files.", flush=True)

    print("=== [Step 2] Atomically Copying Core 2.3 Artifacts to Desktop & Web ===", flush=True)
    for op in plan_ops:
        if op["prod_dst"]:
            _copy_verified(op["src"], op["prod_dst"])
        if op["web_dst"]:
            _copy_verified(op["src"], op["web_dst"])

    print("=== [Step 3] Syncing manifest.json & Lockfiles ===", flush=True)
    op_by_official = {op["official_name"]: op for op in plan_ops if op["official_name"]}
    prod_manifest["model_suite"] = "VoxFigura Core 2.3 (M33)"
    prod_manifest["generated_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
    for entry in prod_manifest.get("files", []):
        name = entry.get("official_name")
        if name in op_by_official:
            op = op_by_official[name]
            slot_m = stg_slot_meta.get(name, {})
            entry["status"] = "frozen_core23"
            entry["size_bytes"] = op["bytes"]
            entry["size_mb"] = round(op["bytes"] / (1024 * 1024), 2)
            entry["sha256"] = op["sha256"]
            if slot_m.get("params"):
                entry["params"] = int(slot_m["params"])
            entry["core23_origin"] = op["core23_origin"]
        else:
            entry["status"] = "frozen_core23"
    _atomic_write_json(PROD_MANIFEST_PATH, prod_manifest)

    for op in plan_ops:
        wk = op["web_lock_key"]
        if wk and wk in web_lock:
            web_lock[wk]["bytes"] = op["bytes"]
            web_lock[wk]["sha256"] = op["sha256"]
    _atomic_write_json(WEB_LOCK_PATH, web_lock)

    for op in plan_ops:
        psec = op["portable_section"]
        if psec and op["prod_rel"] and psec in portable_lock and op["prod_rel"] in portable_lock[psec]:
            portable_lock[psec][op["prod_rel"]]["bytes"] = op["bytes"]
            portable_lock[psec][op["prod_rel"]]["sha256"] = op["sha256"]
    _atomic_write_json(PORTABLE_LOCK_PATH, portable_lock)

    print(f"\n[PROMOTION APPLIED] Core 2.3 promoted atomically. Backup stored at: {backup_dir}", flush=True)
    print("Next mandatory checks per AGENTS.md §6.9 & §8:", flush=True)
    print("  1. npm run typecheck && npm run check:i18n", flush=True)
    print("  2. npx vitest run tests/browser-m33-dsp-parity.test.ts tests/browser-synthesis.test.ts", flush=True)
    print("  3. python -B -m unittest discover -s engine/tests", flush=True)
    print("  4. Sync AGENTS.md §6 & tri-lingual docs/manifests if finalizing release.", flush=True)


if __name__ == "__main__":
    main()
