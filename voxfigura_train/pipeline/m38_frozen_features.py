"""Extract aligned, frozen speech features for the unchanged 165-input M38 head."""
from __future__ import annotations

from dataclasses import dataclass
import json
import os
from pathlib import Path
import time

import numpy as np
import torch
import torch.nn.functional as F


@dataclass(frozen=True)
class Encoder:
    key: str
    label: str
    repo: str
    revision: str

    @property
    def snapshot(self) -> Path:
        hub = Path(os.environ.get("VOXFIGURA_ENCODER_CACHE", str(Path(__file__).resolve().parents[2] / "outputs" / "encoder-cache" / "hub")))
        return hub / f"models--{self.repo.replace('/', '--')}" / "snapshots" / self.revision


ENCODERS = (
    Encoder("wavlm", "WavLM-Large", "microsoft/wavlm-large", "c1423ed94bb01d80a3f5ce5bc39f6026a0f4828c"),
    Encoder("mms", "MMS-300M", "facebook/mms-300m", "4ee317ce793c53dbc041fc4376c7558292dd38dc"),
)
LAYERS = (6, 12, 18, 24)
COMPONENTS = (42, 41, 41, 41)
HOP = 320
ROLES = ("train", "dev", "test")
BATCH = 24


def load_encoder(encoder: Encoder):
    from transformers import AutoModel

    for filename in ("config.json", "preprocessor_config.json", "pytorch_model.bin"):
        if not (encoder.snapshot / filename).is_file():
            raise RuntimeError(f"{encoder.label} 官方权重快照缺少 {filename}")
    with (encoder.snapshot / "preprocessor_config.json").open(encoding="utf-8") as source:
        preprocessing = json.load(source)
    if preprocessing["sampling_rate"] != 16000 or not preprocessing["do_normalize"]:
        raise RuntimeError(f"{encoder.label} 前处理与 16 kHz 逐句归一化约定不符")

    model, loading = AutoModel.from_pretrained(
        encoder.snapshot, local_files_only=True, use_safetensors=False, trust_remote_code=False,
        weights_only=True, dtype=torch.float32, output_loading_info=True, attn_implementation="eager",
    )
    for key in ("missing_keys", "mismatched_keys", "error_msgs"):
        if loading.get(key):
            raise RuntimeError(f"{encoder.label} 基座加载出现 {key}（{loading[key]}）")
    model.requires_grad_(False).eval().cuda()
    receptive, stride = 1, 1
    for kernel, step in zip(model.config.conv_kernel, model.config.conv_stride, strict=True):
        receptive += (kernel - 1) * stride
        stride *= step
    if stride != HOP or receptive < stride or (receptive - stride) % 2:
        raise RuntimeError(f"{encoder.label} 无法按实验契约居中对齐至 50 Hz")
    if model.config.num_hidden_layers != LAYERS[-1]:
        raise RuntimeError(f"{encoder.label} 的编码器层数与实验约定不符")
    return model, (receptive - stride) // 2


@torch.inference_mode()
def encode_batch(model, waves: np.ndarray, padding: int) -> tuple[np.ndarray, ...]:
    audio = torch.from_numpy(waves).to(device="cuda", dtype=torch.float32)
    audio = (audio - audio.mean(dim=-1, keepdim=True)) / (audio.var(dim=-1, correction=0, keepdim=True) + 1e-7).sqrt()
    audio = F.pad(audio[:, None, :], (padding, padding), mode="reflect")[:, 0, :]
    with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
        output = model(audio, output_hidden_states=True, return_dict=True)
    frames = waves.shape[1] // HOP
    hidden = tuple((output.last_hidden_state if layer == model.config.num_hidden_layers else output.hidden_states[layer]).float().cpu().numpy()
                   for layer in LAYERS)
    if any(layer.shape != (len(waves), frames, model.config.hidden_size) or not np.isfinite(layer).all()
           for layer in hidden):
        raise RuntimeError("冻结特征的帧数、通道数或数值有误")
    return hidden


def encode_items(model, items: list, padding: int, n_frames: int):
    for start in range(0, len(items), BATCH):
        waves = np.stack([item.waveform_16khz for item in items[start:start + BATCH]])
        if waves.shape[1:] != (n_frames * HOP,) or not np.isfinite(waves).all():
            raise RuntimeError("波形缺失或长度异常")
        yield start, encode_batch(model, waves, padding)


@torch.inference_mode()
def project_layer(raw: np.ndarray, center: torch.Tensor, axes: torch.Tensor, scale: torch.Tensor) -> np.ndarray:
    projected = np.empty((*raw.shape[:2], axes.shape[1]), dtype=np.float32)
    for start in range(0, len(raw), 128):
        block = torch.from_numpy(raw[start:start + 128]).cuda()
        projected[start:start + len(block)] = (((block - center) @ axes) / scale).cpu().numpy()
    return projected


@torch.inference_mode()
def reduce_layer(raw: np.ndarray, train_count: int, components: int) -> tuple[np.ndarray, dict]:
    width = raw.shape[-1]
    train = torch.from_numpy(raw[:train_count].reshape(-1, width)).cuda()
    center = train.mean(dim=0)
    train.sub_(center)
    covariance = (train.T @ train) / (len(train) - 1)
    values, vectors = torch.linalg.eigh(covariance)
    top = values[-components:].flip(0)
    axes = vectors[:, -components:].flip(1).contiguous()
    scale = top.clamp_min(1e-6).sqrt()
    return project_layer(raw, center, axes, scale), {
        "center": center.cpu().numpy(), "axes": axes.cpu().numpy(), "scale": scale.cpu().numpy(),
        "explained_variance": float(top.sum() / values.clamp_min(0).sum()),
    }


def extract_features(encoder: Encoder, records: dict, progress) -> tuple[dict, dict]:
    started = time.perf_counter()
    count = sum(len(records[role]) for role in ROLES)
    progress.update(feature_progress={"label": encoder.label, "done": 0, "total": count, "stage": "load"})
    model, padding = load_encoder(encoder)
    n_frames = len(records["train"][0].features)
    layers = [np.empty((count, n_frames, model.config.hidden_size), dtype=np.float32) for _ in LAYERS]
    offset = 0
    spans = {}
    for role in ROLES:
        items = records[role]
        spans[role] = slice(offset, offset + len(items))
        for start, encoded in encode_items(model, items, padding, n_frames):
            begin, end = offset + start, offset + start + len(encoded[0])
            for destination, values in zip(layers, encoded, strict=True):
                destination[begin:end] = values
            progress.update(feature_progress={"label": encoder.label, "done": end, "total": count, "stage": "encode"})
        offset += len(items)
    del model
    progress.update(feature_progress={"label": encoder.label, "done": count, "total": count, "stage": "pca"})
    outputs, variance, projection = [], [], {}
    for layer, raw, dim in zip(LAYERS, layers, COMPONENTS, strict=True):
        reduced, fitted = reduce_layer(raw, len(records["train"]), dim)
        outputs.append(reduced)
        variance.append(fitted.pop("explained_variance"))
        projection.update({f"layer_{layer}_{key}": value for key, value in fitted.items()})
    matrix = np.concatenate(outputs, axis=-1)
    if not np.isfinite(matrix).all():
        raise RuntimeError(f"{encoder.label} PCA 输出包含非有限值")
    np.savez(progress.directory / f"{encoder.key}_pca.npz", **projection)
    progress.update(feature_progress=None)
    return {role: matrix[span] for role, span in spans.items()}, {
        "repo": encoder.repo, "revision": encoder.revision, "layers": LAYERS, "components": COMPONENTS,
        "explained_variance_by_layer": variance, "reflect_padding_samples_each_side": padding,
        "precision": "bfloat16 autocast", "seconds": time.perf_counter() - started,
    }


def restore_test_features(encoder: Encoder, test: list, since_start: int, progress) -> tuple[np.ndarray, dict]:
    count = len(test)
    progress.update(feature_progress={"label": encoder.label, "done": 0, "total": count, "stage": "load"})
    model, padding = load_encoder(encoder)
    n_frames = len(test[0].features)
    # Preserve the shapes at the 128-utterance projection boundaries used before fitting.
    first = since_start % 128
    layers = [np.zeros((first + count, n_frames, model.config.hidden_size), dtype=np.float32) for _ in LAYERS]
    for start, encoded in encode_items(model, test, padding, n_frames):
        for raw, values in zip(layers, encoded, strict=True):
            raw[first + start:first + start + len(values)] = values
        progress.update(feature_progress={"label": encoder.label, "done": start + len(encoded[0]),
                                         "total": count, "stage": "encode"})
    del model
    blocks = []
    with np.load(progress.directory / f"{encoder.key}_pca.npz", allow_pickle=False) as saved:
        for layer, raw in zip(LAYERS, layers, strict=True):
            params = [torch.from_numpy(saved[f"layer_{layer}_{key}"]).cuda() for key in ("center", "axes", "scale")]
            blocks.append(project_layer(raw, *params)[first:])
    restored = np.concatenate(blocks, axis=-1)
    if not np.isfinite(restored).all():
        raise RuntimeError(f"{encoder.label} 恢复后的 PCA 输出包含非有限值")
    progress.update(feature_progress=None)
    return restored, {"repo": encoder.repo, "revision": encoder.revision, "layers": LAYERS,
                      "components": COMPONENTS, "reflect_padding_samples_each_side": padding,
                      "precision": "bfloat16 autocast", "projection": "saved training PCA"}
