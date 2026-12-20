"""Lightweight causal 2-layer GRU network for 7.35-24 kHz Air-band masking (~250K params)."""

from __future__ import annotations

from pathlib import Path
from typing import Optional, Tuple

import numpy as np
import torch
import torch.nn as nn

from erb import FEAT_DIM, N_HIGH

HIDDEN_DIM = 128
NUM_LAYERS = 2


class CausalAirMaskNet(nn.Module):
    def __init__(
        self,
        in_dim: int = FEAT_DIM,
        hidden_dim: int = HIDDEN_DIM,
        num_layers: int = NUM_LAYERS,
        out_bands: int = N_HIGH,
    ) -> None:
        super().__init__()
        self.in_dim = in_dim
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.out_bands = out_bands

        self.in_proj = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
        )
        self.gru = nn.GRU(
            input_size=hidden_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
        )
        self.head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, out_bands),
            nn.Sigmoid(),
        )

    def forward(
        self,
        feats: torch.Tensor,
        h_in: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            feats: `[B, T, 96]`
            h_in: optional `[2, B, 128]`
        Returns:
            mask_bands: `[B, T, 24]` in `[0, 1]`
            h_out: `[2, B, 128]`
        """
        x = self.in_proj(feats)
        if h_in is None:
            h_in = x.new_zeros(self.num_layers, x.size(0), self.hidden_dim)
        y, h_out = self.gru(x, h_in)
        mask = self.head(y)
        return mask, h_out


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def export_streaming_onnx(
    model: CausalAirMaskNet,
    out_path: str | Path,
    verify: bool = True,
) -> Path:
    """Exports `air_mask.onnx` (opset 17) and checks streaming parity (T=2 chunks vs full sequence)."""
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    cpu_model = model.eval().to("cpu")
    dummy_feats = torch.zeros(1, 2, cpu_model.in_dim, dtype=torch.float32)
    dummy_h = torch.zeros(cpu_model.num_layers, 1, cpu_model.hidden_dim, dtype=torch.float32)

    torch.onnx.export(
        cpu_model,
        (dummy_feats, dummy_h),
        str(out_path),
        opset_version=17,
        input_names=["feats", "h_in"],
        output_names=["mask_bands", "h_out"],
        dynamic_axes={
            "feats": {1: "time"},
            "mask_bands": {1: "time"},
        },
        do_constant_folding=True,
    )

    if verify:
        verify_onnx_streaming_parity(cpu_model, out_path)

    return out_path


def verify_onnx_streaming_parity(model: CausalAirMaskNet, onnx_path: Path) -> None:
    try:
        import onnxruntime as ort
    except ImportError:
        print("[warn] onnxruntime not installed; skipping ONNX parity check.")
        return

    rng = np.random.default_rng(42)
    t_total = 32  # 16 chunks of T=2 frames
    feats_np = rng.standard_normal((1, t_total, model.in_dim)).astype(np.float32)

    with torch.no_grad():
        ref_mask, _ = model(torch.from_numpy(feats_np))
        ref_mask_np = ref_mask.numpy()

    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    h = np.zeros((model.num_layers, 1, model.hidden_dim), dtype=np.float32)
    chunks = []
    for t in range(0, t_total, 2):
        m, h = sess.run(
            ["mask_bands", "h_out"],
            {"feats": feats_np[:, t : t + 2, :], "h_in": h},
        )
        chunks.append(m)
    ort_mask = np.concatenate(chunks, axis=1)
    max_err = float(np.max(np.abs(ref_mask_np - ort_mask)))
    print(f"[onnx] verified streaming parity (T=2 vs full): max_abs_err={max_err:.3e}")
    if max_err > 1e-4:
        raise RuntimeError(f"ONNX streaming parity mismatch: max_abs_err={max_err:.3e}")
