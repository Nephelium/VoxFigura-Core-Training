# VoxFigura Core 2.3 (M33) Model Card

- **Release Tag**: `core-2.3` (aligned with `Nephelium/VoxFigura` `v1.2.1`)
- **Total Self-Trained Suite**: 7 pure-ONNX models · **78.85 M parameters** · **151.44 MiB (FP16s)**
- **Full Runtime Suite (incl. 2 third-party frontends)**: 9 slots · **81.46 M parameters** · **161.58 MiB**
- **Control Space**: M33 33-D physical articulatory & glottal control space @ 50 Hz (20-D R21 vocal tract including `TRX/TRY/LH` + 13-D G2019 glottal/phonation source + external WideF0 `20–1200 Hz` & `voiced`)
- **Vocoder Output**: 24 kHz dual-path decoupled `V5.1-Hybrid-TD-FIR` (Conformer-Vocos complex harmonics + causal time-domain minimum-phase FIR noise branch; V6 HiFiGAN retired)

---

## 1. Model Inventory & Verified Production SHA-256

| # | Official Name | Version | Params | FP16s Size | Production ONNX SHA-256 | Key Blind Evaluation Metrics (Core 2.3) |
| :-: | --- | --- | ---: | ---: | --- | --- |
| 1 | **`Tract2Area-Proxy`** | `v2` (Frozen) | 1.51 M | 2.91 MiB | `436f37835cff3fe89dcf3d34aa4996b009190eb5d4bdb423599250133c9b2073` | 6-zone `R² = 0.99805`, tight-zone MAE `0.00975 cm²` |
| 2 | **`Text2Prosody-Lite`** | `v3.1` | 6.37 M | 12.31 MiB | `cfb7381f0258dc66f11688952c669ee95234c85382179dae3aeac4a0c4d1e0f7` | 7 active languages (`zh/en/ja/ko/ar/fa/ipa`) + 1 silence slot; pause F1 ZH `78.3%` / EN `60.8%` / JA `75.2%`; JA length contrast `2.01x` (GT `1.99x`); CPU `4.35 ms` |
| 3 | **`Vox2Spk-Lite`** | `v3.4` | 4.60 M | 8.79 MiB | `f2954309e8bb88baf2735d581ab586b212e9f904beea5540c5a37bb5bbbe1d67` | 11,317 speakers; EER `2.40%`, cross-phonation margin `+0.6221`, 4-stress mean EER `5.62%` (vs `13.23%` in v3.1), CPU `2.81 ms` |
| 4 | **`Vox2Align-Lite v2`** | `v2.3` | 19.29 M | 37.07 MiB | `d5eddf30abbb7096e0bca26dfd1c321643f6ec8a28b85a9efc4646d168c59bd3` | 252 narrow IPA classes; guided `81.91%`, singing `80.21%`, TIMIT MAE `8.01 ms`, noise-floor false positive `0.0000` |
| 5 | **`Vox2Tract-Lite`** | `v23` XL | 12.04 M | 23.17 MiB | `7951fa45cd94446f6b9c07cc70832d1f717a180cbe0acc4a7621422f6ae8645e` | Zero-WavLM Student XL; IPA-213 palatal `0.5000`, all-consonant `0.7930`, USC-TIMIT EMA LOSO `0.4156`, rtMRI `0.4108`, `>500 Hz` MAE `0.128` |
| 6 | **`Tract2Vox-Lite`** | `V5.1-Hybrid-TD-FIR` | 23.93 M | 45.84 MiB | `605958103bc297d227186b7c991da39eab34db6290877124d7b0e862ba7808e0` | Route A+ decoupled `ASP_G` (`0.000 dB` harmonic crosstalk), 50 Hz ripple `-2.55 dB`, 5-song PESQ `1.860`, WavLM-L24 `0.8868`, CPU RTF `0.0377` |
| 7 | **`IPA2Tract-Lite`** | `v4.2` | 11.11 M | 21.35 MiB | `1186fb9dde411136db9c73a71a85a54729e60c4933f91468ade111dd2adbf496` | 3rd-order qTA + 3-phase stop/affricate alignment; `val_mae33 = 0.0621`, VCV 6 voiceless stops `0.8113`, `apʰa` release `+9.53 dB` |

### Paired Runtime Parameters (`tract2vox_m33_24k_nsf_params.json`)
- `asp_tilt_in_harm`: `false`
- `valley_guard_scale`: `0.45` (max valley attenuation `1.17 Np ≈ 10.16 dB`)
- `runtime_lh_vtln_scale`: `0.25` (effective formant-scaling coefficient `0.055`)

---

## 2. Intended Use, Licensing & Non-Commercial Corpus Disclosure

Please distinguish clearly between **training code licensing** and **pretrained checkpoint usage scope**:

1. **Training, Synthetic Generation & Export Code**: Licensed under **GNU GPL-3.0-or-later** (aligned with `Nephelium/VoxFigura` and VocalTractLab 2.4 C++ patches).
2. **Pretrained Core 2.3 Weights (`voxfigura-core23-*`)**: Trained using a combination of zero-copyright physical VTL 2.4 synthetic packs and public research speech/singing corpora, some of which carry non-commercial or academic-research terms (including Expresso CC BY-NC 4.0, GTSinger/M4Singer CC BY-NC-SA 4.0, JVS, and Opencpop). Accordingly, the released pretrained checkpoints are intended for **academic research, phonetics education, and personal non-commercial use**.
3. **Commercial-Friendly Retraining**: Users requiring weights free of non-commercial training data can retrain cleanly from scratch using `configs/core23_open_only.yaml` (physical VTL 2.4 synthetic packs + CC BY / Apache-2.0 / CC BY-SA corpora only).

---

## 3. Known Limitations & Safety Boundaries
- `Vox2Tract-Lite` outputs acoustic-to-articulatory estimates in JD2 physical space; it is a physical proxy rather than direct MRI/EMA measurement.
- `IPA2Tract-Lite` covers pulmonic egressive consonants, vowels, nasals, trills, and VoQS phonations; ingressive clicks (`ʘ ǀ ǃ ǂ ǁ`) are outside physical egressive training supervision.
- Speaker cloning (`Vox2Spk-Lite` + `Tract2Vox-Lite`) must only be used with explicit speaker consent.
