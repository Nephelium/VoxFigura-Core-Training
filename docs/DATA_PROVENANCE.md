# Data Provenance & Open-Only Reproduction Matrix

This repository distributes **zero third-party raw audio, transcripts, or restricted lexicons**. All training inputs fall into three transparent categories:

## 1. Pure Physical Synthetic Packs (Zero Copyright Constraints)
Generated locally on CPU via `scripts/00_build_vtl_native.py` and `scripts/01_generate_synthetic.py` using VocalTractLab 2.4 (GPL-3.0-or-later):
- `shards_m33_shim_50h` (50 h wide-phonation & shimmer/diplophonia pack)
- `shards_m33_nonuniform_v2` (multi-anatomy vocal-tract length variation pack)
- `shards_m33_narrow_trill_8h` (8 h alveolar/uvular/bilabial trill pack)
- `shards_m33_counterfactual_v22` (`D2_v22` F2b three-way laryngeal contrast pack)
- `shards_m33_counterfactual_v23` (`D2_v23` palatal & larynx-height counterfactual pack)

## 2. Public Research Corpora (Recipes & Cleaners Only — User Downloads Under Original License)

| Corpus | Original License | Role in Core 2.3 | Included in `core23_open_only.yaml`? |
| --- | --- | --- | :---: |
| LibriSpeech (`clean-100`, `dev-clean`) | CC BY 4.0 | Inversion, alignment, prosody, speaker | Yes |
| AISHELL-3 | Apache-2.0 | Mandarin inversion, alignment, prosody, speaker | Yes |
| CommonPhone | CC BY-SA 4.0 | Multilingual narrow IPA alignment & prosody | Yes |
| JSUT | CC BY-SA 4.0 | Japanese vocoding & pitch-accent prosody | Yes |
| VocalSet | CC BY 4.0 | Cross-technique singing speaker & vocoder | Yes |
| Expresso | CC BY-NC 4.0 | Expressive phonation / voice quality (`ex04` held out) | No (NC) |
| GTSinger / M4Singer | CC BY-NC-SA 4.0 | Multilingual singing F0 & alignment | No (NC) |
| JVS / Opencpop | Academic Non-Commercial | Singing & cross-phonation speech (`JVS 086–100` held out) | No (Academic) |
| UCLA Speech / EGG | Research | Held-out multi-language & EGG evaluation | Eval only |
| USC-TIMIT EMA & rtMRI | Research | Zero-training blind articulatory benchmark | Eval only |

## 3. Optional Restricted / Institutional Corpora (Disabled by Default)
All adapters below are strictly optional and skipped automatically when absent:
- **TIMIT (LDC93S1)** -> Open replacement: `LibriSpeech` + `CommonPhone`
- **Seoul Corpus** -> Open replacement: public Korean MFA / Zeroth Korean corpora
- **Extra Monosyllable Pack** (`VOXFIGURA_EXTRA_MONOSYLLABLE_DIR`, unset by default) -> Open replacement: `AISHELL-3` + `Expresso`/`VocalSet`
