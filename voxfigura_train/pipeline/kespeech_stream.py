"""Index and stream verified Phase 2 clean recordings from the original KeSpeech gzip volumes."""
from __future__ import annotations

import argparse
from collections import Counter
from contextlib import contextmanager
from hashlib import blake2b
import io
from pathlib import Path, PurePosixPath
import tarfile
import time
import wave

import numpy as np

import json
import os
from uuid import uuid4

ROOT = Path(os.environ.get('VOXFIGURA_OUT_ROOT', str(Path(__file__).resolve().parents[2] / 'outputs')))

def write_snapshot(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    staged = path.with_name(f'.{path.name}.{uuid4().hex}.tmp')
    staged.write_text(json.dumps(payload, ensure_ascii=False, allow_nan=False), encoding='utf-8')
    staged.replace(path)

def read_snapshot(path: Path) -> dict | None:
    try:
        data = json.loads(path.read_text(encoding='utf-8'))
    except (OSError, ValueError):
        return None
    return data if isinstance(data, dict) else None


PARTS_DIR = Path(os.environ.get("VOXFIGURA_KESPEECH_DIR", "data/external_corpora/KeSpeech/KeSpeech.splits"))
INDEX = ROOT / "outputs" / "kespeech_clean_index.json"
STATUS = ROOT / "outputs" / "kespeech_stream_status.json"
AUDIT = ROOT / "outputs" / "kespeech_clean_audit.json"
FIELDS = ("phase2.utt2env", "phase2.wav.scp", "utt2spk")


class SplitReader(io.RawIOBase):
    def __init__(self, parts: list[Path]):
        self.parts = iter(parts)
        self.handle = None
        self.compressed_read = 0

    def readable(self) -> bool:
        return True

    def readinto(self, buffer) -> int:
        while True:
            if self.handle is None:
                path = next(self.parts, None)
                if path is None:
                    return 0
                self.handle = path.open("rb", buffering=0)
            count = self.handle.readinto(buffer)
            if count:
                self.compressed_read += count
                return count
            self.handle.close()
            self.handle = None

    def close(self) -> None:
        if self.handle is not None:
            self.handle.close()
            self.handle = None
        super().close()


@contextmanager
def open_volumes():
    parts = sorted(PARTS_DIR.glob("KeSpeech.tar.gz.a[a-i]"))
    if [path.suffix for path in parts] != [f".a{letter}" for letter in "abcdefghi"]:
        raise RuntimeError("KeSpeech 分卷顺序或数量与本机清单不符")
    total = sum(path.stat().st_size for path in parts)
    with SplitReader(parts) as raw, io.BufferedReader(raw, buffer_size=1 << 20) as stream:
        with tarfile.open(fileobj=stream, mode="r|gz", bufsize=1 << 20) as archive:
            yield archive, raw, total


def members(archive):
    while member := archive.next():
        yield member
        archive.members.clear()


def parse_mapping(content: bytes) -> dict:
    result = {}
    for line in content.decode("utf-8-sig").splitlines():
        key_value = line.split(maxsplit=1)
        if len(key_value) == 2:
            key, value = key_value
            if key in result and result[key] != value:
                raise RuntimeError("KeSpeech 元数据出现不一致的重复说话条目")
            result[key] = value.strip()
    return result


def audio_key(path: str) -> str:
    parts = PurePosixPath(path.replace("\\", "/")).parts
    for i, component in enumerate(parts):
        if component.casefold() == "audio" and ".." not in parts[i:]:
            return "/".join(parts[i:]).casefold()
    return ""


def build_index() -> dict:
    existing = read_snapshot(INDEX)
    if existing and existing.get("schema") == "kespeech_phase2_clean_v1":
        return existing["summary"]
    last = 0.0
    files = {}
    with open_volumes() as (archive, raw, total):
        for member in members(archive):
            path = PurePosixPath(member.name)
            if member.isfile() and path.name in FIELDS and any(part.casefold() == "metadata" for part in path.parts):
                content = archive.extractfile(member)
                files[path.name] = parse_mapping(content.read())
                if all(field in files for field in FIELDS):
                    break
            now = time.monotonic()
            if now - last >= 15:
                write_snapshot(STATUS, {"phase": "indexing", "compressed_bytes": raw.compressed_read,
                                        "total_bytes": total, "found_fields": sorted(files)})
                last = now
    if set(files) != set(FIELDS):
        raise RuntimeError(f"原始 KeSpeech 包缺少本轮需要的元数据 {sorted(set(FIELDS) - set(files))}")
    environment = files["phase2.utt2env"]
    counts = Counter(value.casefold() for value in environment.values())
    entries = {}
    for utterance, env in environment.items():
        if env.casefold() != "clean":
            continue
        path = audio_key(files["phase2.wav.scp"].get(utterance, ""))
        speaker = files["utt2spk"].get(utterance)
        if path and speaker:
            entries[path] = speaker
    if not entries:
        raise RuntimeError("KeSpeech clean 标签与音频路径没有成功对齐")
    summary = {"environment_counts": dict(counts), "clean_indexed": len(entries),
               "speaker_count": len(set(entries.values())), "waveform_written": False}
    write_snapshot(INDEX, {"schema": "kespeech_phase2_clean_v1", "summary": summary, "paths": entries})
    write_snapshot(STATUS, {"phase": "indexed", **summary})
    return summary


def speaker_split(speaker: str) -> str:
    seed = int.from_bytes(blake2b(speaker.encode(), digest_size=4).digest(), "little") % 20
    return "test" if seed == 0 else "dev" if seed == 1 else "train"


def clean_wave(pcm: np.ndarray) -> bool:
    if len(pcm) < 20480 or np.max(np.abs(pcm)) >= 0.999:
        return False
    frames = pcm[:len(pcm) // 320 * 320].reshape(-1, 320)
    amplitude = np.sqrt(np.mean(frames * frames, axis=-1))
    ends = np.r_[amplitude[:8], amplitude[-8:]].reshape(2, 8)
    floor = float(np.min(np.maximum(ends[:, :-1], ends[:, 1:])))
    return floor <= 0.0022 and float(np.quantile(amplitude, 0.8)) >= 32 * max(floor, 1e-7)


def decode_wave(archive, member) -> np.ndarray | None:
    if member.size > 2_000_000:
        return None
    with archive.extractfile(member) as content:
        try:
            with wave.open(io.BytesIO(content.read()), "rb") as audio:
                if (audio.getnchannels(), audio.getsampwidth(), audio.getframerate()) != (1, 2, 16000):
                    return None
                return np.frombuffer(audio.readframes(audio.getnframes()), dtype="<i2").astype(np.float32) / 32768.0
        except (EOFError, wave.Error):
            return None


def iter_clean_waveforms(role: str = "train", *, max_audio_seconds: float | None = None,
                         tagged: bool = False, heartbeat=None):
    index = read_snapshot(INDEX)
    if not index or index.get("schema") != "kespeech_phase2_clean_v1":
        raise RuntimeError("请先完成 KeSpeech clean 元数据索引")
    eligible = {key: speaker for key, speaker in index["paths"].items() if speaker_split(speaker) == role}
    used_seconds = 0.0
    last_update = 0.0
    with open_volumes() as (archive, raw, total):
        for member in members(archive):
            now = time.monotonic()
            if heartbeat and now - last_update >= 15:
                heartbeat(raw.compressed_read, total)
                last_update = now
            speaker = eligible.get(audio_key(member.name)) if member.isfile() else None
            if not speaker:
                continue
            wave_16k = decode_wave(archive, member)
            if wave_16k is not None and clean_wave(wave_16k):
                yield (wave_16k, speaker) if tagged else wave_16k
                used_seconds += len(wave_16k) / 16000
                if max_audio_seconds is not None and used_seconds >= max_audio_seconds:
                    return


def audit_index() -> dict:
    index = read_snapshot(INDEX)
    if not index:
        raise RuntimeError("请先完成 KeSpeech clean 元数据索引")
    counts = {role: Counter() for role in ("train", "dev", "test")}
    checked = set()
    paths = index["paths"]
    last = 0.0
    with open_volumes() as (archive, raw, total):
        for member in members(archive):
            key = audio_key(member.name)
            if member.isfile() and key in paths and key not in checked:
                checked.add(key)
                role = speaker_split(paths[key])
                counts[role]["found"] += 1
                signal = decode_wave(archive, member)
                if signal is not None:
                    counts[role]["raw_audio_samples"] += len(signal)
                    if clean_wave(signal):
                        counts[role]["accepted_by_signal_gate"] += 1
                        counts[role]["accepted_audio_samples"] += len(signal)
                else:
                    counts[role]["unsupported_audio"] += 1
            now = time.monotonic()
            if now - last >= 20:
                write_snapshot(STATUS, {"phase": "auditing", "compressed_bytes": raw.compressed_read,
                                        "total_bytes": total, "checked": len(checked), "indexed": len(paths),
                                        "counts": counts})
                last = now
    rows = {role: {**result, "indexed_audio_hours": result["raw_audio_samples"] / 16000 / 3600,
                   "signal_screened_hours": result["accepted_audio_samples"] / 16000 / 3600}
            for role, result in counts.items()}
    report = {"index": index["summary"], "found": len(checked), "missing": len(paths) - len(checked),
              "roles": rows, "waveform_written": False, "criteria": "phase2 clean, mono 16k PCM16, quiet tail and level contrast"}
    write_snapshot(AUDIT, report)
    write_snapshot(STATUS, {"phase": "audited", **report})
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    work = parser.add_mutually_exclusive_group(required=True)
    work.add_argument("--index", action="store_true")
    work.add_argument("--audit", action="store_true")
    args = parser.parse_args()
    try:
        print(audit_index() if args.audit else build_index(), flush=True)
    except Exception as error:
        write_snapshot(STATUS, {"phase": "failed", "error": str(error)})
        raise


if __name__ == "__main__":
    main()
