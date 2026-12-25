"""Repository-wide privacy, path, secret, V6-retirement, and syntax gate for CI."""
from __future__ import annotations

import os
import py_compile
import re
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
SKIP_DIRS = {".git", "outputs", "data", "release_artifacts", "__pycache__", ".venv", ".pytest_cache"}
SELF_ALLOW_FILES = {
    "scripts/verify_sanitization.py",
    "scripts/scrub_pt_weights.py",
    "tests/test_smoke_and_sanitization.py",
}

FORBIDDEN_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("windows_drive_path", re.compile(r"(?<![A-Za-z0-9_])[C-Zc-z]:(?:[/\\](?![nrt0-9\x22\x27\s])|\\{2})")),
    ("posix_user_home_path", re.compile(r"(?:/Users/|/home/)[^\s/\"']+")),
    ("v6_hifigan_import", re.compile(r"tract2vox_m27style_hifigan_24k")),
    ("secret_key_pattern", re.compile(r"(?:sk-[A-Za-z0-9]{20,}|ghp_[A-Za-z0-9]{20,}|BEGIN (?:RSA |OPENSSH )?PRIVATE KEY)")),
]

# Optional runtime-injected private blocklist regex (never hardcoded in public source)
_EXTRA_RX = (os.environ.get("VOXFIGURA_EXTRA_FORBIDDEN_REGEX") or "").strip()
if _EXTRA_RX:
    FORBIDDEN_PATTERNS.append(("extra_env_forbidden", re.compile(_EXTRA_RX, re.IGNORECASE)))


def main() -> int:
    errors: list[str] = []
    py_count = 0
    text_count = 0

    for fp in sorted(REPO_ROOT.rglob("*")):
        if any(part in SKIP_DIRS for part in fp.parts):
            continue
        if not fp.is_file():
            continue
        rel = fp.relative_to(REPO_ROOT).as_posix()
        if fp.suffix in {".pt", ".pth", ".ckpt", ".onnx", ".wav", ".flac", ".mp3", ".npz", ".npy"}:
            errors.append(f"Forbidden binary artifact in git tree: {rel}")
            continue
        if fp.suffix == ".py":
            py_count += 1
            try:
                py_compile.compile(str(fp), doraise=True)
            except py_compile.PyCompileError as exc:
                errors.append(f"py_compile failed for {rel}: {exc}")
        if fp.suffix in {".py", ".md", ".yaml", ".yml", ".toml", ".json", ".txt", ""}:
            text_count += 1
            txt = fp.read_text(encoding="utf-8", errors="replace")
            for name, rx in FORBIDDEN_PATTERNS:
                if rel in SELF_ALLOW_FILES and name != "extra_env_forbidden":
                    continue
                for m in rx.finditer(txt):
                    line_no = txt.count("\n", 0, m.start()) + 1
                    errors.append(f"[{name}] {rel}:{line_no}: {m.group(0)!r}")

    if errors:
        print(f"SANITIZATION FAILED ({len(errors)} issue(s)):")
        for e in errors[:50]:
            print("  -", e)
        return 1
    print(f"SANITIZATION PASS: {py_count} .py compiled cleanly, {text_count} text files scanned, 0 leaks.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
