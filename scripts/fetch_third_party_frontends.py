"""Fetch and cryptographically verify the two third-party open-source ONNX frontends.

Neither DPDFNet2 (Apache-2.0) nor SwiftF0 (MIT) is trained by VoxFigura. This helper
downloads them directly from their upstream releases and verifies exact SHA-256 digests.
"""
from __future__ import annotations

import argparse
import hashlib
from pathlib import Path
import urllib.request

THIRD_PARTY_MODELS = {
    "dpdfnet2_48khz_hr.onnx": {
        "license": "Apache-2.0",
        "upstream": "https://github.com/ceva-ip/DPDFNet",
        "url": "https://raw.githubusercontent.com/ceva-ip/DPDFNet/main/onnx/dpdfnet2_48khz_hr.onnx",
        "bytes": 10493337,
        "sha256": "7f0575a5cec0ba4ffd8f8bd657e06d007e4ccdd955d76faab922b9d3291dc14b",
    },
    "swift-f0-0.3.0.onnx": {
        "license": "MIT",
        "upstream": "https://github.com/lars76/swift-f0",
        "url": "https://github.com/lars76/swift-f0/raw/main/swift_f0/model.onnx",
        "bytes": 135090,
        "sha256": "6385e8c2ebc3872e82c9ff5946228de44cd3be77a750ea53698b7dbfe94b0a22",
    },
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out-dir", type=Path, default=Path("data/third_party"))
    ap.add_argument("--verify-only", action="store_true")
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    for fname, spec in THIRD_PARTY_MODELS.items():
        target = args.out_dir / fname
        if not args.verify_only and not target.is_file():
            print(f"Downloading {fname} ({spec['license']}) from {spec['url']} ...")
            urllib.request.urlretrieve(spec["url"], str(target))
        if not target.is_file():
            raise FileNotFoundError(f"Missing third-party model: {target}")
        got_bytes = target.stat().st_size
        got_sha = sha256_file(target)
        if got_bytes != spec["bytes"] or got_sha != spec["sha256"]:
            raise RuntimeError(
                f"Checksum mismatch for {fname}: got ({got_bytes}, {got_sha}), expected ({spec['bytes']}, {spec['sha256']})"
            )
        print(f"OK {fname}: {got_bytes} B sha256={got_sha[:16]}...")


if __name__ == "__main__":
    main()
