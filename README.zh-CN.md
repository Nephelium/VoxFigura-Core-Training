# VoxFigura-Core-Training（`Core 2.3 · M33`）

> [English](./README.md) | **简体中文** | [日本語](./README.ja.md)

**VoxFigura Core 2.3（M33）** 全系 **7 款自研神经模型**（合计 `78.85 M` 参数 · `151.44 MiB` FP16s ONNX）的脱敏自包含开源训练、物理合成数据生成、ONNX 导出与盲测评估套件，与主推理仓库 [`Nephelium/VoxFigura`](https://github.com/Nephelium/VoxFigura)（`v1.2.1`）逐字节同源对齐。

---

## Core 2.3 自研七模清单

| # | 官方模型名 | 版本 | 参数量 | FP16s ONNX | 训练入口脚本 |
| :-: | --- | --- | ---: | ---: | --- |
| 1 | **`Tract2Area-Proxy`** | `v2` | 1.51 M | 2.91 MiB | `scripts/03_train_tract2area.py` |
| 2 | **`Text2Prosody-Lite`** | `v3.1` | 6.37 M | 12.31 MiB | `scripts/04_train_text2prosody.py` |
| 3 | **`Vox2Spk-Lite`** | `v3.4` | 4.60 M | 8.79 MiB | `scripts/05_train_vox2spk.py` |
| 4 | **`Vox2Align-Lite v2`** | `v2.3` | 19.29 M | 37.07 MiB | `scripts/06_train_vox2align.py` |
| 5 | **`Vox2Tract-Lite`** | `v23` XL | 12.04 M | 23.17 MiB | `scripts/07_train_vox2tract.py` |
| 6 | **`Tract2Vox-Lite`** | `V5.1-Hybrid-TD-FIR` | 23.93 M | 45.84 MiB | `scripts/09_train_tract2vox_v51.py` |
| 7 | **`IPA2Tract-Lite`** | `v4.2` | 11.11 M | 21.35 MiB | `scripts/10_train_ipa2tract_v42.py` |

两款第三方开源前置（**`DPDFNet`** Apache-2.0 与 **`SwiftF0`** MIT）非本项目自训，请通过 `scripts/fetch_third_party_frontends.py` 按官方链接与 SHA-256 获取（详见 [`THIRD_PARTY_MODELS.md`](./THIRD_PARTY_MODELS.md)）。

---

## 快速开始

```bash
pip install -e ".[dev]"
# 1. 运行全仓语法、隐私路径脱敏门禁与 7 模 CPU 前向冒烟测试
python -B scripts/verify_sanitization.py
pytest -q tests/test_smoke_and_sanitization.py

# 2. 配置标准环境变量（全仓零硬编码本地盘符路径）
export VOXFIGURA_DATA_ROOT=/path/to/voxfigura_data
export VOXFIGURA_OUT_ROOT=./outputs
export VOXFIGURA_VTL_SRC=/path/to/vtl_2.4_corresponding_source

# 3. 按上游到下游 DAG 运行 00 -> 12 全流程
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
python -B scripts/08_prep_flywheel_and_poses.py --mode ref-dynamic-bank --help
python -B scripts/09_train_tract2vox_v51.py
python -B scripts/10_train_ipa2tract_v42.py --mode v42
python -B scripts/11_export_and_verify.py --mode verify_staging
python -B scripts/12_eval_e1_and_qa.py --mode e1
```

## 预训练权重下载（`Release core-2.3`）

可从 [GitHub Releases（`core-2.3`）](https://github.com/Nephelium/VoxFigura-Core-Training/releases/tag/core-2.3) 直接下载，并对照 `SHA256SUMS.txt` 逐字节校验：
- `voxfigura-core23-onnx-fp16s.zip`：全部 7 款生产级 FP16s ONNX（与 `Nephelium/VoxFigura` 逐字节 SHA-256 一致）+ 4 份核心 JSON sidecar + `manifest.json`
- `voxfigura-core23-onnx-fp32.zip`：全部 7 款全精度 FP32 ONNX 导出产物
- `voxfigura-core23-pt-weights.zip`：8 份洁净 PyTorch `state_dict` 权重（全量通过 `weights_only=True` 与零路径泄漏校验：7 款自研模型 + `Vox2Tract-Teacher v23`）

## 许可协议与语料边界
- **代码许可**：[GPL-3.0-or-later](./LICENSE)
- **模型卡与权重适用范围**：详见 [`MODEL_CARD.md`](./MODEL_CARD.md) 与 [`docs/DATA_PROVENANCE.md`](./docs/DATA_PROVENANCE.md)（已发布预训练权重使用过含非商用/学术条款的公开语料，仅面向学术研究、语音教学与个人非商业使用；如需商业友好权重，请使用 `configs/core23_open_only.yaml` 基于纯开放语料从头重训）。
