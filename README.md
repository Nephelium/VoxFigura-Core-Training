# VoxFigura-Core-Training (`Core 2.3 · M33`)

> **English** | [简体中文](./README.zh-CN.md) | [日本語](./README.ja.md)

Clean, self-contained open-source training, physical synthetic data generation, ONNX export, and blind evaluation suite for all **7 self-trained neural models** in **VoxFigura Core 2.3 (M33)** (`78.85 M` parameters · `151.44 MiB` FP16s ONNX), aligned 1:1 with the inference repository [`Nephelium/VoxFigura`](https://github.com/Nephelium/VoxFigura) (`v1.2.1`).

---

## Model Family (`Core 2.3 · M33`)

| # | Model | Version | Params | FP16s ONNX | Entry Script |
| :-: | --- | --- | ---: | ---: | --- |
| 1 | **`Tract2Area-Proxy`** | `v2` | 1.51 M | 2.91 MiB | `scripts/03_train_tract2area.py` |
| 2 | **`Text2Prosody-Lite`** | `v3.1` | 6.37 M | 12.31 MiB | `scripts/04_train_text2prosody.py` |
| 3 | **`Vox2Spk-Lite`** | `v3.4` | 4.60 M | 8.79 MiB | `scripts/05_train_vox2spk.py` |
| 4 | **`Vox2Align-Lite v2`** | `v2.3` | 19.29 M | 37.07 MiB | `scripts/06_train_vox2align.py` |
| 5 | **`Vox2Tract-Lite`** | `v23` XL | 12.04 M | 23.17 MiB | `scripts/07_train_vox2tract.py` |
| 6 | **`Tract2Vox-Lite`** | `V5.1-Hybrid-TD-FIR` | 23.93 M | 45.84 MiB | `scripts/09_train_tract2vox_v51.py` |
| 7 | **`IPA2Tract-Lite`** | `v4.2` | 11.11 M | 21.35 MiB | `scripts/10_train_ipa2tract_v42.py` |

Two third-party open-source frontends (**`DPDFNet`** Apache-2.0 and **`SwiftF0`** MIT) are fetched separately via `scripts/fetch_third_party_frontends.py` (see [`THIRD_PARTY_MODELS.md`](./THIRD_PARTY_MODELS.md)).

---

## Quickstart

```bash
pip install -e ".[dev]"
# 1. Verify syntax, zero private paths, and CPU forward passes across all 7 models
python -B scripts/verify_sanitization.py
pytest -q tests/test_smoke_and_sanitization.py

# 2. Configure external paths (zero hardcoded drive letters)
export VOXFIGURA_DATA_ROOT=/path/to/voxfigura_data
export VOXFIGURA_OUT_ROOT=./outputs
export VOXFIGURA_VTL_SRC=/path/to/vtl_2.4_corresponding_source

# 3. Run the end-to-end Core 2.3 DAG (stages 00 -> 12)
python -B scripts/00_build_vtl_native.py --mode build
python -B scripts/01_generate_synthetic.py --mode shim50h
python -B scripts/03_train_tract2area.py
python -B scripts/04_train_text2prosody.py
python -B scripts/05_train_vox2spk.py
python -B scripts/06_train_vox2align.py
python -B scripts/07_train_vox2tract.py --mode teacher
python -B scripts/07_train_vox2tract.py --mode student
python -B scripts/08_prep_flywheel_and_poses.py --mode flywheel
python -B scripts/08_prep_flywheel_and_poses.py --mode purify-poses
python -B scripts/09_train_tract2vox_v51.py
python -B scripts/10_train_ipa2tract_v42.py --mode v42
python -B scripts/11_export_and_verify.py --mode verify_staging
python -B scripts/12_eval_e1_and_qa.py --mode e1
```

## Pretrained Weights (`Release core-2.3`)

Download directly from [GitHub Releases (`core-2.3`)](https://github.com/Nephelium/VoxFigura-Core-Training/releases/tag/core-2.3) and verify with `SHA256SUMS.txt`:
- `voxfigura-core23-onnx-fp16s.zip`: All 7 production FP16s ONNX models (100% SHA-256 identical to `Nephelium/VoxFigura`) + 4 core JSON sidecars + `manifest.json`
- `voxfigura-core23-onnx-fp32.zip`: All 7 full-precision FP32 ONNX exports
- `voxfigura-core23-pt-weights.zip`: 8 clean PyTorch `state_dict` checkpoints (`weights_only=True` verified: all 7 self-trained models + `Vox2Tract-Teacher v23`)

## Licensing & Provenance
- **Code**: [GPL-3.0-or-later](./LICENSE)
- **Model Card & Weight Usage Scope**: See [`MODEL_CARD.md`](./MODEL_CARD.md) and [`docs/DATA_PROVENANCE.md`](./docs/DATA_PROVENANCE.md) (pretrained checkpoints used academic/NC corpora; use `configs/core23_open_only.yaml` to retrain purely on open-license corpora).
