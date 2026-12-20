"""Train the lightweight causal 7.35-24 kHz neural Air mask (Route B).

Supports local RTX 4060M (8 GB) and Google Colab (L4 / A100) with AMP, checkpoint resume,
and automatic streaming ONNX export.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import time
from pathlib import Path
from typing import List, Optional

import numpy as np
import soundfile as sf
import torch
import torch.nn.functional as F
from scipy.signal import lfilter, resample_poly
from torch.utils.data import DataLoader, Dataset

from erb import (
    AIR_CUTOFF_HZ,
    ERBFilterbank48k,
    FS,
    apply_band_mask_to_high_stft_torch,
    compute_stft_48k,
    extract_band_features_torch,
)
from model import CausalAirMaskNet, count_parameters, export_streaming_onnx


def load_crop_48k(path: str, sr: int, duration: float, target_len: int, rng: random.Random) -> np.ndarray:
    approx_frames = int(duration * sr)
    src_len = int(math.ceil(target_len * sr / FS)) + 64
    try:
        if approx_frames > src_len:
            start = rng.randint(0, approx_frames - src_len)
            audio, sr = sf.read(path, start=start, stop=start + src_len, dtype="float32", always_2d=False)
        else:
            audio, sr = sf.read(path, dtype="float32", always_2d=False)
    except Exception:
        audio, sr = sf.read(path, dtype="float32", always_2d=False)

    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    if sr != FS:
        g = math.gcd(FS, sr)
        audio = resample_poly(audio, FS // g, sr // g).astype(np.float32)

    if len(audio) >= target_len:
        off = rng.randint(0, len(audio) - target_len)
        seg = audio[off : off + target_len]
    else:
        reps = int(math.ceil(target_len / max(len(audio), 1)))
        seg = np.tile(audio, reps)[:target_len]
    return np.ascontiguousarray(seg, dtype=np.float32)


def _pick_interferer_indices(spk_ids: torch.Tensor, generator: Optional[torch.Generator]) -> torch.Tensor:
    b = spk_ids.size(0)
    device = spk_ids.device
    if b <= 1:
        return torch.zeros(b, dtype=torch.long, device=device)
    perm = torch.randperm(b, device=device, generator=generator)
    # Fallback roll if any paired item happens to share the same speaker ID
    same = spk_ids[perm] == spk_ids
    if same.any():
        # Try shifting the random permutation up to 3 times to break same-speaker collisions
        for shift in (1, 2, 3):
            alt = torch.roll(perm, shifts=shift, dims=0)
            alt_ok = spk_ids[alt] != spk_ids
            fix = same & alt_ok
            perm = torch.where(fix, alt, perm)
            same = spk_ids[perm] == spk_ids
            if not same.any():
                break
    return perm


def _synth_noise_batch_gpu(
    b: int,
    length: int,
    device: torch.device,
    generator: Optional[torch.Generator],
) -> torch.Tensor:
    """Vectorized GPU noise: white, FFT-shaped pink (1/sqrt(f)), and sparse HF keyboard clicks."""
    white = torch.randn((b, length), device=device, generator=generator, dtype=torch.float32)

    # Pink noise via rfft 1/sqrt(f) shaping
    spec = torch.fft.rfft(white, dim=-1)
    freqs = torch.linspace(1.0, float(spec.size(-1)), spec.size(-1), device=device, dtype=torch.float32)
    pink = torch.fft.irfft(spec / torch.sqrt(freqs), n=length, dim=-1)
    pink_rms = torch.sqrt(pink.pow(2).mean(dim=-1, keepdim=True) + 1e-12)
    pink = pink / pink_rms

    mode = torch.rand((b, 1), device=device, generator=generator)
    noise = torch.where(mode < 0.45, pink, white)

    # Sparse sharp broadband transients (25% of batch items) simulating mechanical clicks
    click_mask = (mode >= 0.75)
    if click_mask.any():
        base = white * 0.08
        n_clicks = 12
        pos = torch.randint(0, max(1, length - 320), (b, n_clicks), device=device, generator=generator)
        offsets = torch.arange(320, device=device, dtype=torch.long)
        decay = torch.exp(-offsets.float() / 55.0)
        bursts = torch.randn((b, n_clicks, 320), device=device, generator=generator) * decay * 3.0
        idx = (pos.unsqueeze(-1) + offsets.view(1, 1, -1)).view(b, -1)
        base.scatter_add_(1, idx, bursts.view(b, -1))
        noise = torch.where(click_mask, base, noise)

    rms = torch.sqrt(noise.pow(2).mean(dim=-1, keepdim=True) + 1e-12)
    return noise / rms


def _rms_norm_batch(x: torch.Tensor, target_db: torch.Tensor) -> torch.Tensor:
    rms = torch.sqrt(x.pow(2).mean(dim=-1, keepdim=True) + 1e-12)
    gain = (10.0 ** (target_db / 20.0)) / torch.clamp(rms, min=1e-6)
    return x * gain


def _random_tilt_batch(x: torch.Tensor, generator: Optional[torch.Generator]) -> torch.Tensor:
    b = x.size(0)
    do_tilt = (torch.rand((b, 1), device=x.device, generator=generator) < 0.60).float()
    alpha = (torch.rand((b, 1), device=x.device, generator=generator) * 0.5 - 0.25) * do_tilt
    y = x.clone()
    y[:, 1:] = x[:, 1:] - alpha * x[:, :-1]
    return y


def mix_batch_on_gpu(
    raw_target: torch.Tensor,
    spk_ids: torch.Tensor,
    generator: Optional[torch.Generator] = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Vectorized dynamic 48 kHz mixing, noise, silence pauses, and TSE-proxy on GPU."""
    device = raw_target.device
    b, length = raw_target.shape

    target_db = -24.0 + torch.rand((b, 1), device=device, generator=generator) * 10.0
    target = _random_tilt_batch(_rms_norm_batch(raw_target, target_db), generator)
    t_rms = torch.sqrt(target.pow(2).mean(dim=-1, keepdim=True) + 1e-12)

    # Interferer #1 (90%) + #2 (25%) from distinct speakers inside the batch
    interferer = torch.zeros_like(target)
    int_base = _random_tilt_batch(
        _rms_norm_batch(raw_target, torch.full((b, 1), -20.0, device=device)),
        generator,
    )
    for prob in (0.90, 0.25):
        use_int = (torch.rand((b, 1), device=device, generator=generator) < prob).float()
        idx = _pick_interferer_indices(spk_ids, generator)
        iw = int_base[idx]
        sir_db = -5.0 + torch.rand((b, 1), device=device, generator=generator) * 17.0
        desired_rms = t_rms / (10.0 ** (sir_db / 20.0))
        iw_rms = torch.sqrt(iw.pow(2).mean(dim=-1, keepdim=True) + 1e-12)
        interferer = interferer + iw * (desired_rms / torch.clamp(iw_rms, min=1e-6)) * use_int

    # Vectorized synthetic noise (85%)
    use_noise = (torch.rand((b, 1), device=device, generator=generator) < 0.85).float()
    nw = _synth_noise_batch_gpu(b, length, device, generator)
    snr_db = torch.rand((b, 1), device=device, generator=generator) * 26.0
    desired_n_rms = t_rms / (10.0 ** (snr_db / 20.0))
    noise = nw * desired_n_rms * use_noise

    # Optional target-silent pause augmentation (10% of batch items)
    pause_mask = torch.rand((b,), device=device, generator=generator) < 0.10
    if pause_mask.any():
        min_p = FS // 2
        max_p = max(min_p + 1, length // 2)
        t_idx = torch.arange(length, device=device).unsqueeze(0)
        p_len = torch.randint(min_p, max_p, (b, 1), device=device, generator=generator)
        p_start = torch.randint(0, max(1, length - min_p), (b, 1), device=device, generator=generator)
        in_pause = pause_mask.unsqueeze(1) & (t_idx >= p_start) & (t_idx < p_start + p_len)
        target = target.masked_fill(in_pause, 0.0)

    mix = target + interferer + noise
    peak = mix.abs().amax(dim=-1, keepdim=True) + 1e-8
    scale = torch.where(peak > 0.98, 0.95 / peak, torch.ones_like(peak))
    mix = mix * scale
    target = target * scale
    interferer = interferer * scale
    noise = noise * scale

    bleed = torch.rand((b, 1), device=device, generator=generator) * 0.12
    atten = 0.85 + torch.rand((b, 1), device=device, generator=generator) * 0.20
    tse_proxy = target * atten + interferer * bleed + noise * (bleed * 0.5)
    return mix, target, tse_proxy


class DynamicAirDataset(Dataset):
    """Lightweight single-read dataset: returns one 4s target clip + speaker ID for GPU mixing."""

    def __init__(
        self,
        speech_manifest: Path,
        noise_manifest: Optional[Path] = None,
        segment_s: float = 4.0,
        epoch_size: int = 2000,
        seed: int = 42,
        deterministic: bool = False,
    ) -> None:
        del noise_manifest
        self.speech = json.loads(speech_manifest.read_text(encoding="utf-8"))
        if not self.speech:
            raise ValueError(f"Empty speech manifest: {speech_manifest}")
        spk_names = sorted({x["speaker"] for x in self.speech})
        self.spk_to_id = {name: i for i, name in enumerate(spk_names)}
        self.target_len = int(segment_s * FS)
        self.epoch_size = epoch_size
        self.seed = seed
        self.deterministic = deterministic

    def __len__(self) -> int:
        return self.epoch_size

    def __getitem__(self, idx: int):
        seed = self.seed + idx if self.deterministic else random.randint(0, 2**31 - 1)
        rng = random.Random(seed)
        item = self.speech[rng.randrange(len(self.speech))]
        wav = load_crop_48k(
            item["path"],
            int(item.get("sr", FS)),
            float(item.get("duration", 4.0)),
            self.target_len,
            rng,
        )
        return torch.from_numpy(wav), self.spk_to_id[item["speaker"]]


def compute_loss(
    model: CausalAirMaskNet,
    mix: torch.Tensor,
    target: torch.Tensor,
    tse_proxy: torch.Tensor,
    fb_t: dict[str, torch.Tensor],
    use_amp: bool,
    amp_dtype: torch.dtype,
) -> tuple[torch.Tensor, dict[str, float]]:
    w_low = fb_t["w_low"]
    w_high_ana = fb_t["w_high_ana"]
    w_high_synth = fb_t["w_high_synth"]
    air_mask_bins = fb_t["air_bin_mask"].view(1, -1, 1)
    window = fb_t["window"]

    mix_stft = compute_stft_48k(mix, window)
    tgt_stft = compute_stft_48k(target, window)
    tse_stft = compute_stft_48k(tse_proxy, window)

    mix_mag = mix_stft.abs()
    tgt_mag = tgt_stft.abs()
    tse_mag = tse_stft.abs()

    feats = extract_band_features_torch(mix_mag, tse_mag, w_low, w_high_ana)

    # Ideal ratio mask target across the 24 Air ERB bands
    mix_high_erb = torch.einsum("bf,nft->ntb", w_high_ana, mix_mag)
    tgt_high_erb = torch.einsum("bf,nft->ntb", w_high_ana, tgt_mag)
    irm = torch.clamp(tgt_high_erb / (mix_high_erb + 1e-6), 0.0, 1.0)

    with torch.amp.autocast(device_type=mix.device.type, enabled=use_amp, dtype=amp_dtype):
        pred_band_mask, _ = model(feats)

    pred_band_mask = pred_band_mask.float()
    pred_bin_mask = apply_band_mask_to_high_stft_torch(pred_band_mask, w_high_synth)

    est_high_mag = mix_mag * pred_bin_mask * air_mask_bins
    tgt_high_mag = tgt_mag * air_mask_bins

    # 1. Log-magnitude L1 on 7.35-24 kHz (perceptually balanced across quiet air & loud sibilants)
    log_l1 = F.l1_loss(
        torch.log1p(est_high_mag * 20.0),
        torch.log1p(tgt_high_mag * 20.0),
    )
    # 2. Linear magnitude L1
    mag_l1 = F.l1_loss(est_high_mag, tgt_high_mag) * 4.0
    # 3. Auxiliary ERB-band IRM loss (keeps mask sharp and calibrated)
    irm_l1 = F.l1_loss(pred_band_mask, irm)
    irm_bce = F.binary_cross_entropy(pred_band_mask.clamp(1e-5, 1.0 - 1e-5), irm)
    # 4. Extra silence-leakage penalty when target has negligible high-band energy
    tgt_frame_energy = tgt_high_mag.pow(2).mean(dim=1)  # [B, T]
    silent_frames = (tgt_frame_energy < 1e-6).float().unsqueeze(-1)  # [B, T, 1]
    silence_leak = (pred_band_mask * silent_frames).mean() * 1.5

    loss = log_l1 + mag_l1 + 0.35 * irm_l1 + 0.15 * irm_bce + silence_leak
    stats = {
        "loss": float(loss.item()),
        "log_l1": float(log_l1.item()),
        "irm_l1": float(irm_l1.item()),
        "sil": float(silence_leak.item()),
    }
    return loss, stats


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Route B causal 7.35-24 kHz Air mask.")
    parser.add_argument("--data-dir", type=Path, default=Path("datasets"))
    parser.add_argument("--out-dir", type=Path, default=Path("checkpoints"))
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--epoch-size", type=int, default=2000)
    parser.add_argument("--val-size", type=int, default=240)
    parser.add_argument("--segment-s", type=float, default=4.0)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--prefetch-factor", type=int, default=4)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda"
    amp_dtype = torch.bfloat16 if (use_amp and torch.cuda.is_bf16_supported()) else torch.float16
    print(f"[train] device={device} amp={use_amp} dtype={amp_dtype}")

    out_dir = args.out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    fb = ERBFilterbank48k()
    fb.save_json(out_dir / "erb_filterbank.json")
    fb_t = fb.torch_tensors(device)

    data_dir = args.data_dir.resolve()
    noise_manifest = data_dir / "noise.json"
    train_ds = DynamicAirDataset(
        data_dir / "train_speech.json",
        noise_manifest if noise_manifest.exists() else None,
        segment_s=args.segment_s,
        epoch_size=args.epoch_size,
        seed=args.seed,
        deterministic=False,
    )
    val_ds = DynamicAirDataset(
        data_dir / "val_speech.json",
        noise_manifest if noise_manifest.exists() else None,
        segment_s=args.segment_s,
        epoch_size=args.val_size,
        seed=args.seed + 10_000,
        deterministic=True,
    )

    val_workers = min(4, max(1, args.workers // 2)) if args.workers > 0 else 0
    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.workers,
        pin_memory=(device.type == "cuda"),
        persistent_workers=(args.workers > 0),
        prefetch_factor=(args.prefetch_factor if args.workers > 0 else None),
        drop_last=True,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=val_workers,
        pin_memory=(device.type == "cuda"),
        persistent_workers=(val_workers > 0),
        prefetch_factor=(args.prefetch_factor if val_workers > 0 else None),
    )

    model = CausalAirMaskNet().to(device)
    print(f"[model] CausalAirMaskNet params={count_parameters(model):,}")

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=args.lr * 0.03)
    scaler = torch.amp.GradScaler("cuda", enabled=(use_amp and amp_dtype == torch.float16))

    start_epoch = 0
    best_val = float("inf")
    last_ckpt = out_dir / "last.pt"
    best_ckpt = out_dir / "best.pt"

    if args.resume and last_ckpt.exists():
        ckpt = torch.load(last_ckpt, map_location=device, weights_only=True)
        model.load_state_dict(ckpt["model"])
        optimizer.load_state_dict(ckpt["optimizer"])
        scheduler.load_state_dict(ckpt["scheduler"])
        start_epoch = ckpt["epoch"] + 1
        best_val = ckpt.get("best_val", float("inf"))
        print(f"[resume] epoch={start_epoch} best_val={best_val:.5f}")

    for epoch in range(start_epoch, args.epochs):
        t0 = time.time()
        model.train()
        tr_sum = {"loss": 0.0, "log_l1": 0.0, "irm_l1": 0.0, "sil": 0.0}
        tr_steps = 0

        for raw_wav, spk_ids in train_loader:
            raw_wav = raw_wav.to(device, non_blocking=True)
            spk_ids = spk_ids.to(device, non_blocking=True)
            with torch.no_grad():
                mix, target, tse_proxy = mix_batch_on_gpu(raw_wav, spk_ids)

            optimizer.zero_grad(set_to_none=True)
            loss, stats = compute_loss(model, mix, target, tse_proxy, fb_t, use_amp, amp_dtype)
            if scaler.is_enabled():
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                optimizer.step()

            for k, v in stats.items():
                tr_sum[k] += v
            tr_steps += 1

        scheduler.step()

        model.eval()
        val_sum = 0.0
        val_steps = 0
        val_gen = torch.Generator(device=device).manual_seed(args.seed + 10_000)
        with torch.no_grad():
            for raw_wav, spk_ids in val_loader:
                raw_wav = raw_wav.to(device, non_blocking=True)
                spk_ids = spk_ids.to(device, non_blocking=True)
                mix, target, tse_proxy = mix_batch_on_gpu(raw_wav, spk_ids, generator=val_gen)
                v_loss, _ = compute_loss(model, mix, target, tse_proxy, fb_t, use_amp, amp_dtype)
                val_sum += float(v_loss.item())
                val_steps += 1

        val_loss = val_sum / max(val_steps, 1)
        dt = time.time() - t0
        tr_loss = tr_sum["loss"] / max(tr_steps, 1)
        print(
            f"ep {epoch + 1:03d}/{args.epochs:03d} | "
            f"tr={tr_loss:.4f} (log={tr_sum['log_l1']/max(tr_steps,1):.4f} "
            f"irm={tr_sum['irm_l1']/max(tr_steps,1):.4f} sil={tr_sum['sil']/max(tr_steps,1):.4f}) | "
            f"val={val_loss:.4f} | lr={optimizer.param_groups[0]['lr']:.2e} | {dt:.1f}s",
            flush=True,
        )

        state = {
            "epoch": epoch,
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "best_val": min(best_val, val_loss),
        }
        torch.save(state, last_ckpt)
        if val_loss < best_val:
            best_val = val_loss
            torch.save(state, best_ckpt)

    # Export best checkpoint to streaming ONNX
    if best_ckpt.exists():
        best_state = torch.load(best_ckpt, map_location="cpu", weights_only=True)
        model.load_state_dict(best_state["model"])
    onnx_path = export_streaming_onnx(model, out_dir / "air_mask.onnx", verify=True)
    print(f"[done] best_val={best_val:.4f} exported={onnx_path}")


if __name__ == "__main__":
    main()
