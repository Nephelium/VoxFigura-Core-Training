"""Self-contained ECAPA-TDNN speaker encoder (Vox2Spk-Lite) and weight utilities."""
from __future__ import annotations

import hashlib
from pathlib import Path
import queue
import threading
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .models import normalize_waveform_for_wavlm

SAMPLE_RATE_16K = 16000
WAVLM_HOP_SAMPLES = 320


def _hz_to_mel_slaney(hz: np.ndarray) -> np.ndarray:
    f_min = 0.0
    f_sp = 200.0 / 3.0
    min_log_hz = 1000.0
    min_log_mel = (min_log_hz - f_min) / f_sp
    logstep = np.log(6.4) / 27.0
    hz = np.asarray(hz, dtype=np.float64)
    mels = (hz - f_min) / f_sp
    log_mask = hz >= min_log_hz
    mels[log_mask] = min_log_mel + np.log(hz[log_mask] / min_log_hz) / logstep
    return mels


def _mel_to_hz_slaney(mels: np.ndarray) -> np.ndarray:
    f_min = 0.0
    f_sp = 200.0 / 3.0
    min_log_hz = 1000.0
    min_log_mel = (min_log_hz - f_min) / f_sp
    logstep = np.log(6.4) / 27.0
    mels = np.asarray(mels, dtype=np.float64)
    hz = f_min + f_sp * mels
    log_mask = mels >= min_log_mel
    hz[log_mask] = min_log_hz * np.exp(logstep * (mels[log_mask] - min_log_mel))
    return hz


def build_mel_filterbank(
    sr: int = SAMPLE_RATE_16K,
    n_fft: int = 1024,
    n_mels: int = 80,
    f_min: float = 40.0,
    f_max: float = 7600.0,
) -> np.ndarray:
    """Slaney-normalized Mel filterbank of shape (n_mels, n_fft // 2 + 1)."""
    n_freqs = n_fft // 2 + 1
    fft_freqs = np.linspace(0.0, sr / 2.0, n_freqs, dtype=np.float64)
    mel_edges = np.linspace(
        _hz_to_mel_slaney(np.array([f_min]))[0],
        _hz_to_mel_slaney(np.array([f_max]))[0],
        n_mels + 2,
        dtype=np.float64,
    )
    hz_edges = _mel_to_hz_slaney(mel_edges)
    fb = np.zeros((n_mels, n_freqs), dtype=np.float64)
    for i in range(n_mels):
        left, center, right = hz_edges[i], hz_edges[i + 1], hz_edges[i + 2]
        lower = (fft_freqs - left) / max(1e-8, center - left)
        upper = (right - fft_freqs) / max(1e-8, right - center)
        fb[i] = np.maximum(0.0, np.minimum(lower, upper))
        fb[i] *= 2.0 / max(1e-8, right - left)
    return fb.astype(np.float32)


class _SEBlock1D(nn.Module):
    def __init__(self, channels: int, bottleneck: int = 64) -> None:
        super().__init__()
        self.fc1 = nn.Conv1d(channels, bottleneck, kernel_size=1)
        self.fc2 = nn.Conv1d(bottleneck, channels, kernel_size=1)

    def forward(self, x: torch.Tensor, mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        if mask is not None:
            m = mask.unsqueeze(1).to(x.dtype)
            s = (x * m).sum(dim=-1, keepdim=True) / m.sum(dim=-1, keepdim=True).clamp(min=1.0)
        else:
            s = x.mean(dim=-1, keepdim=True)
        w = torch.sigmoid(self.fc2(F.silu(self.fc1(s))))
        return x * w


class _SERes2Block(nn.Module):
    """ECAPA-TDNN Squeeze-and-Excitation Res2Net block."""

    def __init__(self, channels: int, kernel_size: int = 3, dilation: int = 2, scale: int = 4) -> None:
        super().__init__()
        assert channels % scale == 0
        self.scale = int(scale)
        self.width = channels // self.scale
        self.conv1 = nn.Conv1d(channels, channels, kernel_size=1)
        self.bn1 = nn.BatchNorm1d(channels)
        pad = (kernel_size - 1) * dilation // 2
        self.convs = nn.ModuleList(
            [
                nn.Conv1d(self.width, self.width, kernel_size=kernel_size, dilation=dilation, padding=pad)
                for _ in range(self.scale - 1)
            ]
        )
        self.bns = nn.ModuleList([nn.BatchNorm1d(self.width) for _ in range(self.scale - 1)])
        self.conv3 = nn.Conv1d(channels, channels, kernel_size=1)
        self.bn3 = nn.BatchNorm1d(channels)
        self.se = _SEBlock1D(channels, bottleneck=max(32, channels // 4))

    def forward(self, x: torch.Tensor, mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        residual = x
        out = F.silu(self.bn1(self.conv1(x)))
        chunks = torch.split(out, self.width, dim=1)
        ys = [chunks[0]]
        for i in range(1, self.scale):
            sp = chunks[i] if i == 1 else (chunks[i] + ys[-1])
            ys.append(F.silu(self.bns[i - 1](self.convs[i - 1](sp))))
        out = torch.cat(ys, dim=1)
        out = self.bn3(self.conv3(out))
        out = self.se(out, mask=mask)
        out = F.silu(out + residual)
        if mask is not None:
            out = out * mask.unsqueeze(1).to(out.dtype)
        return out


class BrowserLightSpeakerEncoder(nn.Module):
    """Lightweight ECAPA-TDNN speaker encoder (Vox2Spk-Lite v3.4, 4.60M params, 512-d L2 embedding)."""

    def __init__(
        self,
        sr: int = SAMPLE_RATE_16K,
        n_fft: int = 1024,
        win_length: int = 640,
        hop_length: int = WAVLM_HOP_SAMPLES,
        n_mels: int = 80,
        channels: int = 384,
        mfa_dim: int = 512,
        emb_dim: int = 512,
    ) -> None:
        super().__init__()
        self.sr = int(sr)
        self.n_fft = int(n_fft)
        self.win_length = int(win_length)
        self.hop_length = int(hop_length)
        self.n_mels = int(n_mels)
        self.channels = int(channels)
        self.mfa_dim = int(mfa_dim)
        self.emb_dim = int(emb_dim)

        fb = build_mel_filterbank(sr=sr, n_fft=n_fft, n_mels=n_mels, f_min=40.0, f_max=7600.0)
        self.register_buffer("mel_fb", torch.from_numpy(fb), persistent=True)
        self.register_buffer("window", torch.hann_window(self.win_length), persistent=True)

        self.in_conv = nn.Sequential(
            nn.Conv1d(self.n_mels, self.channels, kernel_size=5, padding=2),
            nn.BatchNorm1d(self.channels),
            nn.SiLU(),
        )
        self.layer1 = _SERes2Block(self.channels, kernel_size=3, dilation=2, scale=4)
        self.layer2 = _SERes2Block(self.channels, kernel_size=3, dilation=3, scale=4)
        self.layer3 = _SERes2Block(self.channels, kernel_size=3, dilation=4, scale=4)

        self.mfa = nn.Sequential(
            nn.Conv1d(self.channels * 3, self.mfa_dim, kernel_size=1),
            nn.SiLU(),
        )
        self.attn = nn.Sequential(
            nn.Conv1d(self.mfa_dim * 3, 128, kernel_size=1),
            nn.Tanh(),
            nn.Conv1d(128, self.mfa_dim, kernel_size=1),
        )
        self.bn_pool = nn.BatchNorm1d(self.mfa_dim * 2)
        self.fc = nn.Linear(self.mfa_dim * 2, self.emb_dim)
        self.bn_out = nn.BatchNorm1d(self.emb_dim)

    def get_arch_config(self) -> Dict[str, Any]:
        return {
            "sr": self.sr,
            "n_fft": self.n_fft,
            "win_length": self.win_length,
            "hop_length": self.hop_length,
            "n_mels": self.n_mels,
            "channels": self.channels,
            "mfa_dim": self.mfa_dim,
            "emb_dim": self.emb_dim,
        }

    @classmethod
    def from_arch_config(cls, cfg: Optional[Dict[str, Any]]) -> "BrowserLightSpeakerEncoder":
        if not cfg:
            return cls()
        return cls(
            **{
                k: cfg[k]
                for k in ("sr", "n_fft", "win_length", "hop_length", "n_mels", "channels", "mfa_dim", "emb_dim")
                if k in cfg
            }
        )

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def _extract_cmn_logmel(
        self,
        wav_16k: torch.Tensor,
        valid_samples: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        x = wav_16k.float()
        bsz, n_samples = x.shape
        target_frames = max(1, n_samples // self.hop_length)
        normed = normalize_waveform_for_wavlm(x, valid_samples)

        pad_left = (self.n_fft - self.hop_length) // 2
        pad_right = self.n_fft - self.hop_length - pad_left
        padded = F.pad(
            normed,
            (pad_left, pad_right),
            mode="reflect" if n_samples > max(pad_left, pad_right) else "constant",
        )
        spec = torch.stft(
            padded,
            n_fft=self.n_fft,
            hop_length=self.hop_length,
            win_length=self.win_length,
            window=self.window,
            center=False,
            return_complex=True,
        )
        power = spec.real.square() + spec.imag.square()
        if power.shape[-1] > target_frames:
            power = power[..., :target_frames]
        elif power.shape[-1] < target_frames:
            power = F.pad(power, (0, target_frames - power.shape[-1]))

        mel = torch.matmul(self.mel_fb, power)
        log_mel = torch.log(mel.clamp(min=1e-6))

        frame_mask: Optional[torch.Tensor] = None
        if valid_samples is not None:
            valid_f = (valid_samples // self.hop_length).clamp(min=1, max=target_frames)
            idx = torch.arange(target_frames, device=wav_16k.device).unsqueeze(0)
            frame_mask = (idx < valid_f.unsqueeze(1)).float()
            m = frame_mask.unsqueeze(1)
            mean = (log_mel * m).sum(dim=-1, keepdim=True) / m.sum(dim=-1, keepdim=True).clamp(min=1.0)
            log_mel = (log_mel - mean) * m
        else:
            log_mel = log_mel - log_mel.mean(dim=-1, keepdim=True)
        return log_mel, frame_mask

    def forward(
        self,
        wav_16k: torch.Tensor,
        valid_samples: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        x, fmask = self._extract_cmn_logmel(wav_16k, valid_samples)
        x = self.in_conv(x)
        if fmask is not None:
            x = x * fmask.unsqueeze(1).to(x.dtype)
        x1 = self.layer1(x, mask=fmask)
        x2 = self.layer2(x1, mask=fmask)
        x3 = self.layer3(x2, mask=fmask)
        h = self.mfa(torch.cat([x1, x2, x3], dim=1))

        if fmask is not None:
            m = fmask.unsqueeze(1).to(h.dtype)
            denom = m.sum(dim=-1, keepdim=True).clamp(min=1.0)
            g_mean = (h * m).sum(dim=-1, keepdim=True) / denom
            g_std = torch.sqrt((((h - g_mean) ** 2) * m).sum(dim=-1, keepdim=True) / denom + 1e-5)
        else:
            g_mean = h.mean(dim=-1, keepdim=True)
            g_std = torch.sqrt(h.var(dim=-1, unbiased=False, keepdim=True) + 1e-5)

        t_len = h.shape[-1]
        attn_in = torch.cat([h, g_mean.expand(-1, -1, t_len), g_std.expand(-1, -1, t_len)], dim=1)
        w_logits = self.attn(attn_in)
        if fmask is not None:
            w_logits = w_logits.masked_fill(fmask.unsqueeze(1) < 0.5, -1e4)
        w = torch.softmax(w_logits, dim=-1)

        mu = (h * w).sum(dim=-1)
        sg = torch.sqrt((((h - mu.unsqueeze(-1)) ** 2) * w).sum(dim=-1).clamp(min=1e-6))
        stats = self.bn_pool(torch.cat([mu, sg], dim=1))
        emb = self.bn_out(self.fc(stats))
        return F.normalize(emb.float(), p=2, dim=-1)


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def quantize_state_dict_int8(state_dict: Dict[str, torch.Tensor]) -> Dict[str, Any]:
    q_tensors: Dict[str, torch.Tensor] = {}
    scales: Dict[str, torch.Tensor] = {}
    for k, v in state_dict.items():
        t = v.detach().cpu()
        if t.is_floating_point() and t.ndim >= 2 and t.numel() >= 256:
            t_f = t.float()
            flat = t_f.reshape(t_f.shape[0], -1)
            max_abs = flat.abs().amax(dim=1).clamp(min=1e-8)
            sc = (max_abs / 127.0).to(torch.float16)
            sc_view = sc.float().reshape([t_f.shape[0]] + [1] * (t_f.ndim - 1))
            q = torch.round(t_f / sc_view).clamp(-127, 127).to(torch.int8)
            q_tensors[k] = q
            scales[k] = sc
        elif t.is_floating_point():
            q_tensors[k] = t.half()
        else:
            q_tensors[k] = t
    return {"tensors": q_tensors, "scales": scales}


def dequantize_state_dict_int8(packed: Dict[str, Any]) -> Dict[str, torch.Tensor]:
    q_tensors: Dict[str, torch.Tensor] = packed["tensors"]
    scales: Dict[str, torch.Tensor] = packed["scales"]
    out: Dict[str, torch.Tensor] = {}
    for k, v in q_tensors.items():
        if k in scales:
            sc = scales[k].float()
            sc_view = sc.reshape([v.shape[0]] + [1] * (v.ndim - 1))
            out[k] = v.float() * sc_view
        elif v.is_floating_point():
            out[k] = v.float()
        else:
            out[k] = v
    return out


def export_fp16_weights(
    state_dict: Dict[str, torch.Tensor],
    out_path: Path,
    *,
    schema: str,
    arch_config: Dict[str, Any],
    meta: Dict[str, Any],
) -> Path:
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fp16_sd = {
        k: (v.detach().cpu().half() if v.is_floating_point() else v.detach().cpu())
        for k, v in state_dict.items()
    }
    tmp = out_path.with_suffix(".tmp.pt")
    torch.save({"schema": schema, "config": arch_config, "meta": meta, "state_dict": fp16_sd}, tmp)
    tmp.replace(out_path)
    return out_path


def export_int8_weights(
    state_dict: Dict[str, torch.Tensor],
    out_path: Path,
    *,
    schema: str,
    arch_config: Dict[str, Any],
    meta: Dict[str, Any],
) -> Path:
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    packed = quantize_state_dict_int8(state_dict)
    tmp = out_path.with_suffix(".tmp.pt")
    torch.save({"schema": schema, "config": arch_config, "meta": meta, "quantized": packed}, tmp)
    tmp.replace(out_path)
    return out_path


def load_lite_state_dict(
    weights_path: Path,
    map_location: str = "cpu",
) -> Tuple[Dict[str, torch.Tensor], Dict[str, Any]]:
    raw = torch.load(Path(weights_path), map_location=map_location, weights_only=False)
    if "quantized" in raw:
        return dequantize_state_dict_int8(raw["quantized"]), raw
    if "state_dict" in raw:
        return {k: (v.float() if v.is_floating_point() else v) for k, v in raw["state_dict"].items()}, raw
    if "gen_ema" in raw:
        return raw["gen_ema"], raw
    if "generator" in raw:
        return raw["generator"], raw
    if "model_state" in raw:
        return raw["model_state"], raw
    if "model" in raw:
        return raw["model"], raw
    raise ValueError(f"Unsupported lite weight schema in {weights_path}")


class AsyncBatchPrefetcher:
    """Multi-threaded asynchronous CPU->pinned-memory batch prefetcher."""

    def __init__(
        self,
        make_worker_fn: Callable[[int], Callable[[], Tuple[Any, ...]]],
        *,
        num_workers: int = 2,
        queue_size: int = 8,
        pin_memory: bool = True,
    ) -> None:
        self.make_worker_fn = make_worker_fn
        self.num_workers = max(1, int(num_workers))
        self.pin_memory = bool(pin_memory and torch.cuda.is_available())
        self._q: queue.Queue = queue.Queue(maxsize=max(2, int(queue_size)))
        self._stop = threading.Event()
        self._threads: List[threading.Thread] = []
        self._error: Optional[BaseException] = None

    def _to_pinned_tensors(self, items: Tuple[Any, ...]) -> Tuple[torch.Tensor, ...]:
        out: List[torch.Tensor] = []
        for x in items:
            t = x if isinstance(x, torch.Tensor) else torch.from_numpy(x)
            if self.pin_memory and t.device.type == "cpu":
                t = t.pin_memory()
            out.append(t)
        return tuple(out)

    def _worker(self, wid: int) -> None:
        try:
            sample_fn = self.make_worker_fn(wid)
            while not self._stop.is_set():
                batch = self._to_pinned_tensors(sample_fn())
                while not self._stop.is_set():
                    try:
                        self._q.put(batch, timeout=0.2)
                        break
                    except queue.Full:
                        continue
        except BaseException as exc:
            self._error = exc

    def start(self) -> "AsyncBatchPrefetcher":
        if self._threads:
            return self
        self._stop.clear()
        for wid in range(self.num_workers):
            th = threading.Thread(target=self._worker, args=(wid,), daemon=True)
            th.start()
            self._threads.append(th)
        return self

    def next_batch(self) -> Tuple[torch.Tensor, ...]:
        if not self._threads:
            self.start()
        while True:
            if self._error is not None:
                raise RuntimeError(f"AsyncBatchPrefetcher worker error: {self._error}") from self._error
            try:
                return self._q.get(timeout=0.5)
            except queue.Empty:
                continue

    def stop(self) -> None:
        self._stop.set()
        while not self._q.empty():
            try:
                self._q.get_nowait()
            except queue.Empty:
                break
        for th in self._threads:
            th.join(timeout=2.0)
        self._threads.clear()

    def __enter__(self) -> "AsyncBatchPrefetcher":
        return self.start()

    def __exit__(self, exc_type, exc, tb) -> None:
        self.stop()


Vox2SpkLite = BrowserLightSpeakerEncoder
