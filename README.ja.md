# VoxFigura-Core-Training（`Core 2.3 · M33`）

> [English](./README.md) | [简体中文](./README.zh-CN.md) | **日本語**

**VoxFigura Core 2.3（M33）** の独自学習ニューラルモデル **全 7 種**（合計 `78.85 M` パラメータ・`151.44 MiB` FP16s ONNX）を対象とした、自己完結型オープンソース学習・物理合成データ生成・ONNX 書き出し・ブラインド評価スイートです。推論本体 [`Nephelium/VoxFigura`](https://github.com/Nephelium/VoxFigura)（`v1.2.1`）とバイト単位で一致します。

---

## Core 2.3 独自学習 7 モデル一覧

| # | モデル名 | バージョン | パラメータ数 | FP16s ONNX | 学習スクリプト |
| :-: | --- | --- | ---: | ---: | --- |
| 1 | **`Tract2Area-Proxy`** | `v2` | 1.51 M | 2.91 MiB | `scripts/03_train_tract2area.py` |
| 2 | **`Text2Prosody-Lite`** | `v3.1` | 6.37 M | 12.31 MiB | `scripts/04_train_text2prosody.py` |
| 3 | **`Vox2Spk-Lite`** | `v3.4` | 4.60 M | 8.79 MiB | `scripts/05_train_vox2spk.py` |
| 4 | **`Vox2Align-Lite v2`** | `v2.3` | 19.29 M | 37.07 MiB | `scripts/06_train_vox2align.py` |
| 5 | **`Vox2Tract-Lite`** | `v23` XL | 12.04 M | 23.17 MiB | `scripts/07_train_vox2tract.py` |
| 6 | **`Tract2Vox-Lite`** | `V5.1-Hybrid-TD-FIR` | 23.93 M | 45.84 MiB | `scripts/09_train_tract2vox_v51.py` |
| 7 | **`IPA2Tract-Lite`** | `v4.2` | 11.11 M | 21.35 MiB | `scripts/10_train_ipa2tract_v42.py` |

サードパーティ製フロントエンド 2 種（**`DPDFNet`** Apache-2.0・**`SwiftF0`** MIT）は本リポジトリで学習されたものではなく、`scripts/fetch_third_party_frontends.py` 経由で公式リリースから SHA-256 検証付きで取得します（[`THIRD_PARTY_MODELS.md`](./THIRD_PARTY_MODELS.md) 参照）。

---

## クイックスタート

```bash
pip install -e ".[dev]"
# 1. 構文検証・パス漏洩チェック・全 7 モデルの CPU 順伝播スモークテスト
python -B scripts/verify_sanitization.py
pytest -q tests/test_smoke_and_sanitization.py

# 2. 環境変数の設定（ローカル絶対パスのハードコードなし）
export VOXFIGURA_DATA_ROOT=/path/to/voxfigura_data
export VOXFIGURA_OUT_ROOT=./outputs
export VOXFIGURA_VTL_SRC=/path/to/vtl_2.4_corresponding_source
```

## 事前学習済み重み（`Release core-2.3`）

[GitHub Releases（`core-2.3`）](https://github.com/Nephelium/VoxFigura-Core-Training/releases/tag/core-2.3) から直接ダウンロードし、`SHA256SUMS.txt` で整合性を検証できます：
- `voxfigura-core23-onnx-fp16s.zip`：本番用 FP16s ONNX 全 7 モデル（`Nephelium/VoxFigura` と SHA-256 完全一致）＋ コア JSON sidecar 4 点 ＋ `manifest.json`
- `voxfigura-core23-onnx-fp32.zip`：FP32 ONNX 全 7 モデル
- `voxfigura-core23-pt-weights.zip`：クリーンな PyTorch `state_dict` 重み 8 点（全件 `weights_only=True` 検証済み：独自学習 7 モデル ＋ `Vox2Tract-Teacher v23`）

## ライセンスとコーパス境界
- **コードライセンス**：[GPL-3.0-or-later](./LICENSE)
- **モデルカードと重みの利用範囲**：[`MODEL_CARD.md`](./MODEL_CARD.md) および [`docs/DATA_PROVENANCE.md`](./docs/DATA_PROVENANCE.md) をご確認ください（公開済み事前学習重みは学術研究・音声学教育・個人非商用用途向けです。商用利用可能な重みが必要な場合は `configs/core23_open_only.yaml` でオープンライセンスコーパスのみから再学習できます）。
