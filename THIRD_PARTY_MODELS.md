# Third-Party Pretrained Frontends

VoxFigura's full 9-slot runtime pairs the 7 self-trained Core 2.3 models in this repository with **2 third-party open-source ONNX frontends**. They are **NOT** trained by VoxFigura and are **NOT** bundled inside `voxfigura-core23-*` self-trained weight releases. Use `scripts/fetch_third_party_frontends.py` to download and verify them directly from upstream:

| Slot | Model | Upstream Repository | License | Size | SHA-256 | Role |
| --- | --- | --- | --- | ---: | --- | --- |
| 8 | **`DPDFNet`** (`dpdfnet2_48khz_hr.onnx`) | [ceva-ip/DPDFNet](https://github.com/ceva-ip/DPDFNet) | Apache-2.0 | `10,493,337 B` (`10.01 MiB`) | `7f0575a5cec0ba4ffd8f8bd657e06d007e4ccdd955d76faab922b9d3291dc14b` | 48 kHz real-time broadband speech enhancement & noise suppression |
| 9 | **`SwiftF0`** (`swift-f0-0.3.0.onnx`) | [lars76/swift-f0](https://github.com/lars76/swift-f0) | MIT | `135,090 B` (`0.13 MiB`) | `6385e8c2ebc3872e82c9ff5946228de44cd3be77a750ea53698b7dbfe94b0a22` | Ultra-lightweight 50 Hz pitch frontend (paired with WideF0 LP residual extension for `20–1200 Hz`) |
