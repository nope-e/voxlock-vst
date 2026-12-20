"""Deterministic 48 kHz ERB filterbank aligned with VoxLock's 32 ms streaming step.

STFT: fs=48000, NFFT=1536, HOP=768 (16 ms/frame; 2 frames = 32 ms = STEP_48K in Rust).
Bands: 24 low ERB bands (0..7350 Hz) + 24 high/Air ERB bands (7350..24000 Hz).
High-band triangular weights are normalized across bands per FFT bin so `sum_b W_high[b, f] == 1.0`.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Tuple

import numpy as np
import torch

FS = 48_000
NFFT = 1536
HOP = 768
N_BINS = NFFT // 2 + 1  # 769
AIR_CUTOFF_HZ = 7350.0
N_LOW = 24
N_HIGH = 24
FEAT_DIM = N_LOW * 3 + N_HIGH  # 96


def hz_to_erb(hz: np.ndarray | float) -> np.ndarray | float:
    return 21.4 * np.log10(1.0 + 0.00437 * np.asarray(hz, dtype=np.float64))


def erb_to_hz(erb: np.ndarray | float) -> np.ndarray | float:
    return (10.0 ** (np.asarray(erb, dtype=np.float64) / 21.4) - 1.0) / 0.00437


def _build_triangular_filterbank(
    f_min: float,
    f_max: float,
    n_bands: int,
    freqs_hz: np.ndarray,
    normalize_per_bin: bool = False,
) -> Tuple[np.ndarray, np.ndarray]:
    """Builds `[n_bands, N_BINS]` triangular ERB filterbank matrix."""
    erb_edges = np.linspace(hz_to_erb(f_min), hz_to_erb(f_max), n_bands + 2)
    hz_edges = erb_to_hz(erb_edges)

    weights = np.zeros((n_bands, len(freqs_hz)), dtype=np.float32)
    for b in range(n_bands):
        lo, center, hi = hz_edges[b], hz_edges[b + 1], hz_edges[b + 2]
        up = (freqs_hz - lo) / max(center - lo, 1e-6)
        down = (hi - freqs_hz) / max(hi - center, 1e-6)
        tri = np.clip(np.minimum(up, down), 0.0, 1.0)
        weights[b] = tri.astype(np.float32)

    if normalize_per_bin:
        # Ensure clean unity partition across the Air band bins >= f_min
        mask = freqs_hz >= f_min
        col_sum = weights[:, mask].sum(axis=0, keepdims=True)
        # Assign bins missed by edge triangles to nearest band
        zero_cols = col_sum[0] < 1e-8
        if np.any(zero_cols):
            for idx in np.where(zero_cols)[0]:
                freq = freqs_hz[mask][idx]
                nearest = int(np.argmin(np.abs(hz_edges[1:-1] - freq)))
                weights[nearest, np.where(mask)[0][idx]] = 1.0
            col_sum = weights[:, mask].sum(axis=0, keepdims=True)
        weights[:, mask] /= np.maximum(col_sum, 1e-8)
        weights[:, ~mask] = 0.0
    else:
        # Ensure every band has unit sum energy scaling (area-normalized for feature stability)
        row_sum = weights.sum(axis=1, keepdims=True)
        empty = row_sum[:, 0] < 1e-8
        if np.any(empty):
            for b in np.where(empty)[0]:
                nearest = int(np.argmin(np.abs(freqs_hz - hz_edges[b + 1])))
                weights[b, nearest] = 1.0
            row_sum = weights.sum(axis=1, keepdims=True)
        weights /= np.maximum(row_sum, 1e-8)

    return weights, hz_edges.astype(np.float32)


class ERBFilterbank48k:
    """Deterministic ERB filterbank usable in both NumPy (inference) and PyTorch (training)."""

    def __init__(self) -> None:
        self.freqs_hz = np.linspace(0.0, FS * 0.5, N_BINS, dtype=np.float64)
        self.w_low, self.low_edges_hz = _build_triangular_filterbank(
            f_min=60.0,
            f_max=AIR_CUTOFF_HZ,
            n_bands=N_LOW,
            freqs_hz=self.freqs_hz,
            normalize_per_bin=False,
        )
        # High-band synthesis weights sum to 1.0 per bin for f >= AIR_CUTOFF_HZ
        self.w_high_synth, self.high_edges_hz = _build_triangular_filterbank(
            f_min=AIR_CUTOFF_HZ,
            f_max=FS * 0.5,
            n_bands=N_HIGH,
            freqs_hz=self.freqs_hz,
            normalize_per_bin=True,
        )
        # Area-normalized high-band analysis weights for feature extraction & IRM computation
        self.w_high_ana, _ = _build_triangular_filterbank(
            f_min=AIR_CUTOFF_HZ,
            f_max=FS * 0.5,
            n_bands=N_HIGH,
            freqs_hz=self.freqs_hz,
            normalize_per_bin=False,
        )
        self.air_bin_start = int(np.searchsorted(self.freqs_hz, AIR_CUTOFF_HZ))
        self.air_bin_mask = (self.freqs_hz >= AIR_CUTOFF_HZ).astype(np.float32)
        self.window_np = np.hanning(NFFT).astype(np.float32)

    def torch_tensors(self, device: torch.device) -> dict[str, torch.Tensor]:
        return {
            "w_low": torch.from_numpy(self.w_low).to(device),
            "w_high_ana": torch.from_numpy(self.w_high_ana).to(device),
            "w_high_synth": torch.from_numpy(self.w_high_synth).to(device),
            "air_bin_mask": torch.from_numpy(self.air_bin_mask).to(device),
            "window": torch.from_numpy(np.hanning(NFFT).astype(np.float32)).to(device),
        }

    def save_json(self, path: str | Path) -> None:
        out = {
            "fs": FS,
            "nfft": NFFT,
            "hop": HOP,
            "n_bins": N_BINS,
            "air_cutoff_hz": AIR_CUTOFF_HZ,
            "n_low": N_LOW,
            "n_high": N_HIGH,
            "feat_dim": FEAT_DIM,
            "air_bin_start": self.air_bin_start,
            "low_edges_hz": self.low_edges_hz.tolist(),
            "high_edges_hz": self.high_edges_hz.tolist(),
            "w_low": self.w_low.tolist(),
            "w_high_ana": self.w_high_ana.tolist(),
            "w_high_synth": self.w_high_synth.tolist(),
        }
        Path(path).write_text(json.dumps(out), encoding="utf-8")


def compute_stft_48k(wav: torch.Tensor, window: torch.Tensor) -> torch.Tensor:
    """Computes complex STFT `[B, N_BINS, T]` for waveform `[B, S]` with periodic Hann window."""
    return torch.stft(
        wav,
        n_fft=NFFT,
        hop_length=HOP,
        win_length=NFFT,
        window=window,
        center=True,
        pad_mode="reflect",
        return_complex=True,
    )


def extract_band_features_torch(
    mix_mag: torch.Tensor,
    target_low_mag: torch.Tensor,
    w_low: torch.Tensor,
    w_high_ana: torch.Tensor,
) -> torch.Tensor:
    """Extracts `[B, T, 96]` causal features from magnitude spectra `[B, N_BINS, T]`."""
    # Power/magnitude band averages `[B, T, N_BAND]`
    mix_low = torch.einsum("bf,nft->ntb", w_low, mix_mag)
    tgt_low = torch.einsum("bf,nft->ntb", w_low, target_low_mag)
    mix_high = torch.einsum("bf,nft->ntb", w_high_ana, mix_mag)

    ratio = torch.clamp(tgt_low / (mix_low + 1e-5), 0.0, 1.5)
    feats = torch.cat(
        [
            torch.log1p(mix_low * 10.0),
            torch.log1p(tgt_low * 10.0),
            ratio,
            torch.log1p(mix_high * 10.0),
        ],
        dim=-1,
    )
    return feats


def extract_band_features_np(
    mix_mag: np.ndarray,
    target_low_mag: np.ndarray,
    fb: ERBFilterbank48k,
) -> np.ndarray:
    """NumPy version for streaming eval: accepts `[N_BINS, T]`, returns `[T, 96]` float32."""
    mix_low = (fb.w_low @ mix_mag).T  # [T, 24]
    tgt_low = (fb.w_low @ target_low_mag).T
    mix_high = (fb.w_high_ana @ mix_mag).T
    ratio = np.clip(tgt_low / (mix_low + 1e-5), 0.0, 1.5)
    return np.concatenate(
        [
            np.log1p(mix_low * 10.0),
            np.log1p(tgt_low * 10.0),
            ratio,
            np.log1p(mix_high * 10.0),
        ],
        axis=-1,
    ).astype(np.float32)


def apply_band_mask_to_high_stft_torch(
    mask_bands: torch.Tensor,
    w_high_synth: torch.Tensor,
) -> torch.Tensor:
    """Projects `[B, T, 24]` band mask to `[B, N_BINS, T]` linear-bin mask (zero below 7.35 kHz)."""
    return torch.einsum("ntb,bf->nft", mask_bands, w_high_synth)


def apply_band_mask_to_high_stft_np(
    mask_bands: np.ndarray,
    fb: ERBFilterbank48k,
) -> np.ndarray:
    """NumPy version: `[T, 24]` -> `[N_BINS, T]`."""
    return (fb.w_high_synth.T @ mask_bands.T).astype(np.float32)
