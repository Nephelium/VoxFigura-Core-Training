"""Whitelist-only PyTorch checkpoint scrubber & post-export pickle byte scanner.

Builds clean release `.pt` archives containing ONLY whitelisted weight tensors (`state_dict`)
and primitive-only architecture metadata (`arch_config`, `nsf_params`, `step`, `version`, `metrics`),
stripping optimizer states, discriminators, and any nested local filesystem paths.
"""
from __future__ import annotations

import argparse
import json
import os
import re
from pathlib import Path
import zipfile
from typing import Any

import torch

_GENERIC_PATH_RE = re.compile(r"(?:[C-Zc-z]:[/\\]|(?:/Users/|/home/)[^\s/\"']+)")
_EXTRA_ENV_RE_RAW = (os.environ.get("VOXFIGURA_EXTRA_FORBIDDEN_REGEX") or "").strip()
_EXTRA_ENV_RE = re.compile(_EXTRA_ENV_RE_RAW, re.IGNORECASE) if _EXTRA_ENV_RE_RAW else None

FORBIDDEN_PICKLE_BYTES: list[bytes] = [
    b"Users\\",
    b"Users/",
    b"/home/",
    b"C:\\",
    b"C:/",
    b"D:\\",
    b"D:/",
    b"E:\\",
    b"E:/",
    b"F:\\",
    b"F:/",
]


def sanitize_primitive(obj: Any) -> Any:
    if obj is None or isinstance(obj, (bool, int, float)):
        return obj
    if isinstance(obj, str):
        if _GENERIC_PATH_RE.search(obj) or (_EXTRA_ENV_RE is not None and _EXTRA_ENV_RE.search(obj)):
            return "<redacted>"
        return obj
    if isinstance(obj, dict):
        return {
            (sanitize_primitive(str(k)) if isinstance(k, str) else k): sanitize_primitive(v)
            for k, v in obj.items()
            if isinstance(k, (str, int))
        }
    if isinstance(obj, (list, tuple)):
        return [sanitize_primitive(x) for x in obj]
    return None


def scan_pt_archive_for_leaks(pt_path: Path) -> list[str]:
    hits: list[str] = []
    with zipfile.ZipFile(pt_path, "r") as zf:
        for info in zf.infolist():
            if info.filename.endswith(".pkl") or "version" in info.filename:
                blob = zf.read(info.filename)
                for pat in FORBIDDEN_PICKLE_BYTES:
                    if pat in blob:
                        hits.append(f"{pt_path.name}:{info.filename} matched {pat!r}")
                if _EXTRA_ENV_RE is not None:
                    decoded = blob.decode("utf-8", errors="ignore")
                    m = _EXTRA_ENV_RE.search(decoded)
                    if m:
                        hits.append(f"{pt_path.name}:{info.filename} matched extra_env {m.group(0)!r}")
    return hits


def scrub_checkpoint(src_pt: Path, dst_pt: Path, *, weight_key: str, model_name: str, version: str) -> dict[str, Any]:
    raw = torch.load(str(src_pt), map_location="cpu", weights_only=False)
    if not isinstance(raw, dict) or weight_key not in raw:
        raise KeyError(f"Expected key {weight_key!r} in {src_pt}, got {list(raw.keys()) if isinstance(raw, dict) else type(raw)}")
    sd = {str(k): v.detach().cpu().contiguous() for k, v in raw[weight_key].items() if torch.is_tensor(v)}
    clean_payload: dict[str, Any] = {
        "schema": "voxfigura_core23_clean_pt_v1",
        "model_name": model_name,
        "version": version,
        "step": int(raw.get("step", 0)) if isinstance(raw.get("step"), (int, float)) else 0,
        "state_dict": sd,
    }
    for meta_key in ("arch_config", "nsf_params", "num_speakers", "params"):
        if meta_key in raw and raw[meta_key] is not None:
            clean_payload[meta_key] = sanitize_primitive(raw[meta_key])
    dst_pt.parent.mkdir(parents=True, exist_ok=True)
    torch.save(clean_payload, str(dst_pt))
    leaks = scan_pt_archive_for_leaks(dst_pt)
    if leaks:
        dst_pt.unlink(missing_ok=True)
        raise RuntimeError(f"Pickle leak detected after scrubbing {dst_pt}: {leaks}")
    return {
        "file": dst_pt.name,
        "bytes": dst_pt.stat().st_size,
        "tensors": len(sd),
        "step": clean_payload["step"],
        "leaks": 0,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Whitelist-scrub a PyTorch checkpoint and scan pickle bytes for leaks.")
    ap.add_argument("--src", type=Path, required=True)
    ap.add_argument("--dst", type=Path, required=True)
    ap.add_argument("--weight-key", type=str, default="model")
    ap.add_argument("--model-name", type=str, required=True)
    ap.add_argument("--version", type=str, default="core2.3")
    args = ap.parse_args()
    info = scrub_checkpoint(args.src, args.dst, weight_key=args.weight_key, model_name=args.model_name, version=args.version)
    print(json.dumps(info, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
