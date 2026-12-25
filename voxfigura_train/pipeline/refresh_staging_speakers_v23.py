"""Refresh Core 2.3 staging speaker presets (`Vox2Spk-Lite v3.4` coordinate space) strictly on CPU.

Reads verified local source audios (`assets/source-audio/`, `assets/web-ipa-references/`) and
signed-off `staging_core23/models/Vox2Spk-Lite/vox2spk_lite.onnx`, writing strictly to
`outputs/staging_core23/speakers/`:
  - `default-male.spk.json` + `synthesis-preview-embedding.f32` (exact source: `demo_zh_spkA.wav`, v3.1 cos=1.0000)
  - `default-female.spk.json` + `synthesis-female-embedding.f32` (exact source: `demo_zh_spkB.wav`, v3.1 cos=1.0000)
  - Optional extra preset named by `VOXFIGURA_EXTRA_SPEAKER_PRESET` (skipped when unset)
  - `staging_speakers_audit.json`

NEVER touches `engine/model_bundle/speakers/` or `assets/web-synthesis/`.
"""
from __future__ import annotations

import base64
import hashlib
import json
import os
from pathlib import Path
import sys

# VoxFigura-Core-Training self-contained path bootstrap
from voxfigura_train.config import bootstrap_paths as _vf_bootstrap_paths
_vf_bootstrap_paths()
import time
from typing import Any

import numpy as np
import onnxruntime as ort
from scipy.signal import resample_poly
import soundfile as sf

ROOT = Path(__file__).resolve().parent
REPO_ROOT = ROOT.parents[1]
ENGINE_DIR = REPO_ROOT / "engine"
if str(ENGINE_DIR) not in sys.path:
    sys.path.insert(0, str(ENGINE_DIR))

import m33_onnx_runtime as mor  # noqa: E402

V31_ONNX = ENGINE_DIR / "model_bundle" / "models" / "Vox2Spk-Lite" / "vox2spk_lite.onnx"
V34_ONNX = ROOT / "outputs" / "staging_core23" / "models" / "Vox2Spk-Lite" / "vox2spk_lite.onnx"
BUNDLE_SPK_DIR = ENGINE_DIR / "model_bundle" / "speakers"
OUT_DIR = ROOT / "outputs" / "staging_core23" / "speakers"

DEMO_A_WAV = REPO_ROOT / "assets" / "source-audio" / "onboarding" / "demo_zh_spkA.wav"
DEMO_B_WAV = REPO_ROOT / "assets" / "source-audio" / "onboarding" / "demo_zh_spkB.wav"
SUAN_WAV = REPO_ROOT / "assets" / "source-audio" / "prewarm" / "suan_mandarin.wav"
SWAN_WAV = REPO_ROOT / "assets" / "source-audio" / "prewarm" / "swan_english.wav"
IPA_REF_DIR = REPO_ROOT / "assets" / "web-ipa-references" / "audio"


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    h.update(path.read_bytes())
    return h.hexdigest()


def _decode_spk_json(path: Path) -> tuple[dict[str, Any], np.ndarray]:
    doc = json.loads(path.read_text(encoding="utf-8"))
    arr = np.frombuffer(base64.b64decode(doc["embedding_fp16_b64"]), dtype=np.float16).astype(np.float32)
    arr = arr / (float(np.linalg.norm(arr)) + 1e-12)
    return doc, arr


def _encode_fp16_b64(vec: np.ndarray) -> str:
    v = np.asarray(vec, dtype=np.float32).reshape(512)
    v = v / (float(np.linalg.norm(v)) + 1e-12)
    return base64.b64encode(v.astype(np.float16).tobytes()).decode("ascii")


def _load_16k(path: Path) -> np.ndarray:
    y, sr = sf.read(str(path), dtype="float32")
    if y.ndim > 1:
        y = y.mean(axis=1)
    if sr != 16000:
        g = int(np.gcd(int(sr), 16000))
        y = resample_poly(y, 16000 // g, int(sr) // g).astype(np.float32)
    return np.ascontiguousarray(y, dtype=np.float32)


def _infer_spk(sess: ort.InferenceSession, wav_16k: np.ndarray) -> np.ndarray:
    mel = mor.ofr.extract_cmn_logmel_spk(wav_16k.astype(np.float32))
    emb = sess.run(None, {"log_mel": mel})[0][0].astype(np.float32)
    return emb / (float(np.linalg.norm(emb)) + 1e-12)


def _atomic_write_bytes(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.parent / f".{path.name}.{os.getpid()}.tmp"
    try:
        tmp.write_bytes(data)
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            tmp.unlink(missing_ok=True)


def main() -> None:
    if not V34_ONNX.is_file():
        raise FileNotFoundError(f"Missing signed-off Vox2Spk v3.4 ONNX: {V34_ONNX}")
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    sess_v31 = ort.InferenceSession(str(V31_ONNX), providers=["CPUExecutionProvider"])
    sess_v34 = ort.InferenceSession(str(V34_ONNX), providers=["CPUExecutionProvider"])

    doc_m_old, ref_m_v31 = _decode_spk_json(BUNDLE_SPK_DIR / "default-male.spk.json")
    doc_f_old, ref_f_v31 = _decode_spk_json(BUNDLE_SPK_DIR / "default-female.spk.json")

    w_a = _load_16k(DEMO_A_WAV)
    w_b = _load_16k(DEMO_B_WAV)

    # 1. Exact provenance verification on v3.1 + encoding on v3.4 for default-male & default-female
    m_v31_check = float(np.dot(_infer_spk(sess_v31, w_a), ref_m_v31))
    f_v31_check = float(np.dot(_infer_spk(sess_v31, w_b), ref_f_v31))
    assert m_v31_check >= 0.999, f"default-male source mismatch: cos={m_v31_check}"
    assert f_v31_check >= 0.999, f"default-female source mismatch: cos={f_v31_check}"

    emb_m_v34 = _infer_spk(sess_v34, w_a)
    emb_f_v34 = _infer_spk(sess_v34, w_b)

    doc_m_new = {
        **doc_m_old,
        "model": "Vox2Spk-Lite v3.4",
        "embedding_fp16_b64": _encode_fp16_b64(emb_m_v34),
    }
    doc_f_new = {
        **doc_f_old,
        "model": "Vox2Spk-Lite v3.4",
        "embedding_fp16_b64": _encode_fp16_b64(emb_f_v34),
    }

    p_m = OUT_DIR / "default-male.spk.json"
    p_f = OUT_DIR / "default-female.spk.json"
    p_web_m = OUT_DIR / "synthesis-preview-embedding.f32"
    p_web_f = OUT_DIR / "synthesis-female-embedding.f32"

    _atomic_write_bytes(p_m, (json.dumps(doc_m_new, ensure_ascii=False, indent=2) + "\n").encode("utf-8"))
    _atomic_write_bytes(p_f, (json.dumps(doc_f_new, ensure_ascii=False, indent=2) + "\n").encode("utf-8"))
    _atomic_write_bytes(p_web_m, emb_m_v34.astype("<f4").tobytes())
    _atomic_write_bytes(p_web_f, emb_f_v34.astype("<f4").tobytes())

    audit: dict[str, Any] = {
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "vox2spk_v34_onnx": str(V34_ONNX),
        "vox2spk_v34_sha256": _sha256_file(V34_ONNX),
        "presets": {
            "default-male.spk.json": {
                "source_audio": str(DEMO_A_WAV),
                "v31_provenance_cos": round(m_v31_check, 6),
                "v34_norm": round(float(np.linalg.norm(emb_m_v34)), 6),
                "sha256": _sha256_file(p_m),
                "web_f32_mirror": str(p_web_m),
                "web_f32_sha256": _sha256_file(p_web_m),
                "exact_source_reproduced": True,
            },
            "default-female.spk.json": {
                "source_audio": str(DEMO_B_WAV),
                "v31_provenance_cos": round(f_v31_check, 6),
                "v34_norm": round(float(np.linalg.norm(emb_f_v34)), 6),
                "sha256": _sha256_file(p_f),
                "web_f32_mirror": str(p_web_f),
                "web_f32_sha256": _sha256_file(p_web_f),
                "exact_source_reproduced": True,
            },
        },
        "v34_pairwise_cos": {
            "male_vs_female": round(float(np.dot(emb_m_v34, emb_f_v34)), 4),
        },
        "v34_vs_v31_coord_cos": {
            "default-male": round(float(np.dot(emb_m_v34, ref_m_v31)), 4),
            "default-female": round(float(np.dot(emb_f_v34, ref_f_v31)), 4),
        },
    }

    # 2. Optional extra speaker preset via VOXFIGURA_EXTRA_SPEAKER_PRESET (unset by default in OSS builds)
    extra_preset_name = os.environ.get("VOXFIGURA_EXTRA_SPEAKER_PRESET", "").strip()
    if extra_preset_name and (BUNDLE_SPK_DIR / extra_preset_name).is_file():
        doc_x_old, ref_x_v31 = _decode_spk_json(BUNDLE_SPK_DIR / extra_preset_name)
        w_suan = _load_16k(SUAN_WAV)
        w_swan = _load_16k(SWAN_WAV)
        ipa_candidates: list[tuple[float, float, Path, np.ndarray]] = []
        if IPA_REF_DIR.is_dir():
            for mp in sorted(IPA_REF_DIR.glob("main-*.mp3")):
                stem = mp.stem
                if stem.startswith("main-T"):
                    try:
                        if int(stem.split("T")[1]) >= 249:
                            continue
                    except ValueError:
                        pass
                y = _load_16k(mp)
                dur = len(y) / 16000.0
                if dur < 1.2:
                    continue
                e31 = _infer_spk(sess_v31, y)
                ipa_candidates.append((float(np.dot(e31, ref_x_v31)), dur, mp, y))
        ipa_candidates.sort(reverse=True, key=lambda x: x[0])
        top42 = ipa_candidates[:42]
        demo_items = [(w_a, len(w_a) / 16000.0), (w_suan, len(w_suan) / 16000.0), (w_swan, len(w_swan) / 16000.0)]
        d_w_sum = sum(np.sqrt(d) for _, d in demo_items)
        i_w_sum = sum(d for _, d, _, _ in top42) or 1.0
        x_v31_acc = np.zeros(512, dtype=np.float64)
        x_v34_acc = np.zeros(512, dtype=np.float64)
        for y, dur in demo_items:
            wgt = 0.50 * (np.sqrt(dur) / d_w_sum)
            x_v31_acc += wgt * _infer_spk(sess_v31, y)
            x_v34_acc += wgt * _infer_spk(sess_v34, y)
        for _c31, dur, _p, y in top42:
            wgt = 0.50 * (dur / i_w_sum)
            x_v31_acc += wgt * _infer_spk(sess_v31, y)
            x_v34_acc += wgt * _infer_spk(sess_v34, y)
        x_v31_recon = (x_v31_acc / (np.linalg.norm(x_v31_acc) + 1e-12)).astype(np.float32)
        emb_x_v34 = (x_v34_acc / (np.linalg.norm(x_v34_acc) + 1e-12)).astype(np.float32)
        x_v31_check = float(np.dot(x_v31_recon, ref_x_v31))
        x_tot_dur = sum(d for _, d in demo_items) + sum(d for _, d, _, _ in top42)
        doc_x_new = {
            **doc_x_old,
            "space": "vox2spk_v3_4_512",
            "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            "source_duration_sec": round(float(x_tot_dur), 2),
            "note": "Re-encoded in Vox2Spk-Lite v3.4 space from repository-local modal reference audio.",
            "embedding_fp16_b64": _encode_fp16_b64(emb_x_v34),
        }
        p_x = OUT_DIR / extra_preset_name
        _atomic_write_bytes(p_x, (json.dumps(doc_x_new, ensure_ascii=False, indent=2) + "\n").encode("utf-8"))
        audit["presets"][extra_preset_name] = {
            "source_duration_sec": round(float(x_tot_dur), 2),
            "v31_reconstructed_vs_legacy_cos": round(x_v31_check, 6),
            "v34_norm": round(float(np.linalg.norm(emb_x_v34)), 6),
            "sha256": _sha256_file(p_x),
            "exact_source_reproduced": False,
        }

    _atomic_write_bytes(
        OUT_DIR / "staging_speakers_audit.json",
        (json.dumps(audit, ensure_ascii=False, indent=2) + "\n").encode("utf-8"),
    )
    print(json.dumps(audit, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
