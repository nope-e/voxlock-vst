"""End-to-end A/B evaluation comparing:
  1. out_16k_only.wav   (AIR = 0%, pure VoxLock TSE-BSRNN)
  2. out_rule_air.wav   (current rule-based energy-ratio AIR gate)
  3. out_neural_air.wav (trained causal air_mask.onnx)

Runs the real `enroll.onnx` + `chunk_q8_mlp.onnx` models from `../Models/` and reports
CPU inference latency per 32 ms streaming step.
"""

from __future__ import annotations

import argparse
import math
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort
import soundfile as sf
from scipy.signal import resample_poly

from erb import (
    AIR_CUTOFF_HZ,
    ERBFilterbank48k,
    FS,
    HOP,
    NFFT,
    apply_band_mask_to_high_stft_np,
    extract_band_features_np,
)

MODEL_SR = 16_000
TSE_NFFT = 512
TSE_HOP = 256
FRAMES_PER_STEP = 2
TSE_STEP_16K = TSE_HOP * FRAMES_PER_STEP  # 512
PHRASE_16K = 3 * MODEL_SR
NETWORK_SCALE_GAIN = -0.5


def load_mono_48k(path: Path) -> np.ndarray:
    audio, sr = sf.read(str(path), dtype="float32", always_2d=False)
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    if sr != FS:
        g = math.gcd(FS, sr)
        audio = resample_poly(audio, FS // g, sr // g).astype(np.float32)
    return audio


def run_voxlock_tse_16k(
    enroll_path: Path,
    chunk_path: Path,
    enroll_48k: np.ndarray,
    mix_48k: np.ndarray,
) -> tuple[np.ndarray, float]:
    so = ort.SessionOptions()
    so.intra_op_num_threads = 1
    so.inter_op_num_threads = 1
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

    enroll_sess = ort.InferenceSession(str(enroll_path), so, providers=["CPUExecutionProvider"])
    chunk_sess = ort.InferenceSession(str(chunk_path), so, providers=["CPUExecutionProvider"])

    # Enroll using loudest 3 s slice @ 16 kHz
    enr16 = resample_poly(enroll_48k, 1, 3).astype(np.float32)
    if len(enr16) < PHRASE_16K:
        enr16 = np.pad(enr16, (0, PHRASE_16K - len(enr16)))
    else:
        win = 1600
        n_blk = len(enr16) // win
        e = np.mean(enr16[: n_blk * win].reshape(n_blk, win) ** 2, axis=1)
        win_blk = PHRASE_16K // win
        sums = np.convolve(e, np.ones(win_blk), mode="valid")
        start = int(np.argmax(sums)) * win
        enr16 = enr16[start : start + PHRASE_16K]

    enr_n, k, v = enroll_sess.run(["enroll_n", "k", "v"], {"enroll": enr16[None, :]})

    h_meta = next(i for i in chunk_sess.get_inputs() if i.name == "h")
    h_shape = [d if isinstance(d, int) and d > 0 else 1 for d in h_meta.shape]
    h = np.zeros(h_shape, dtype=np.float32)
    c = np.zeros(h_shape, dtype=np.float32)

    win2 = (np.hanning(TSE_NFFT) ** 2).astype(np.float32)
    stft_hist = np.zeros(TSE_HOP + TSE_STEP_16K, dtype=np.float32)
    ola = np.zeros(TSE_NFFT + TSE_STEP_16K, dtype=np.float32)
    env = np.zeros(TSE_NFFT + TSE_STEP_16K, dtype=np.float32)
    env[:TSE_HOP] = win2[TSE_HOP:]

    mix16 = resample_poly(mix_48k, 1, 3).astype(np.float32)
    n_steps = int(math.ceil(len(mix16) / TSE_STEP_16K))
    padded = np.pad(mix16, (0, n_steps * TSE_STEP_16K - len(mix16)))
    out16 = np.zeros_like(padded)

    t_total = 0.0
    for s in range(n_steps):
        chunk = padded[s * TSE_STEP_16K : (s + 1) * TSE_STEP_16K]
        stft_hist[:TSE_HOP] = stft_hist[TSE_STEP_16K:]
        stft_hist[TSE_HOP:] = chunk

        t0 = time.perf_counter()
        frames, h, c = chunk_sess.run(
            ["frames", "h_out", "c_out"],
            {
                "wav": stft_hist[None, :],
                "enroll_n": enr_n,
                "k": k,
                "v": v,
                "h": h,
                "c": c,
            },
        )
        t_total += time.perf_counter() - t0

        for j in range(FRAMES_PER_STEP):
            off = j * TSE_HOP
            ola[off : off + TSE_NFFT] += frames[0, j]
            env[off : off + TSE_NFFT] += win2

        denom = np.where(env[:TSE_STEP_16K] > 1e-11, env[:TSE_STEP_16K], 1.0)
        out16[s * TSE_STEP_16K : (s + 1) * TSE_STEP_16K] = (ola[:TSE_STEP_16K] / denom) * NETWORK_SCALE_GAIN
        ola[:-TSE_STEP_16K] = ola[TSE_STEP_16K:]
        ola[-TSE_STEP_16K:] = 0.0
        env[:-TSE_STEP_16K] = env[TSE_STEP_16K:]
        env[-TSE_STEP_16K:] = 0.0

    # Shift back by TSE_HOP (16 ms STFT overlap) to align with original mix
    out16 = np.concatenate([out16[TSE_HOP:], np.zeros(TSE_HOP, dtype=np.float32)])
    out48 = resample_poly(out16[: len(mix16)], 3, 1).astype(np.float32)
    if len(out48) < len(mix_48k):
        out48 = np.pad(out48, (0, len(mix_48k) - len(out48)))
    avg_ms = (t_total * 1000.0) / max(n_steps, 1)
    return out48[: len(mix_48k)], avg_ms


def stft_np(wav: np.ndarray, window: np.ndarray) -> np.ndarray:
    pad = NFFT // 2
    x = np.pad(wav, (pad, pad), mode="reflect")
    n_frames = 1 + (len(x) - NFFT) // HOP
    frames = np.lib.stride_tricks.sliding_window_view(x, NFFT)[::HOP][:n_frames]
    return np.fft.rfft(frames * window[None, :], axis=1).T.astype(np.complex64)


def istft_np(spec: np.ndarray, window: np.ndarray, target_len: int) -> np.ndarray:
    n_frames = spec.shape[1]
    out_len = (n_frames - 1) * HOP + NFFT
    out = np.zeros(out_len, dtype=np.float32)
    win2 = np.zeros(out_len, dtype=np.float32)
    w2 = window * window
    frames = np.fft.irfft(spec.T, n=NFFT, axis=1).astype(np.float32)
    for t in range(n_frames):
        s = t * HOP
        out[s : s + NFFT] += frames[t] * window
        win2[s : s + NFFT] += w2
    out /= np.maximum(win2, 1e-8)
    pad = NFFT // 2
    return out[pad : pad + target_len]


def main() -> None:
    parser = argparse.ArgumentParser(description="A/B evaluate rule-based AIR vs neural air_mask.onnx.")
    parser.add_argument("--enroll", type=Path, required=True, help="Clean reference voice WAV/FLAC")
    parser.add_argument("--mix", type=Path, required=True, help="48 kHz test mixture WAV/FLAC")
    parser.add_argument("--models-dir", type=Path, default=Path("../Models"))
    parser.add_argument("--air-onnx", type=Path, default=Path("checkpoints/air_mask.onnx"))
    parser.add_argument("--out-dir", type=Path, default=Path("eval_out"))
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    fb = ERBFilterbank48k()
    enroll_wav = load_mono_48k(args.enroll)
    mix_wav = load_mono_48k(args.mix)

    tse_48k, tse_ms = run_voxlock_tse_16k(
        args.models_dir / "enroll.onnx",
        args.models_dir / "chunk_q8_mlp.onnx",
        enroll_wav,
        mix_wav,
    )
    print(f"[bench] VoxLock TSE (16 kHz): {tse_ms:.2f} ms / 32 ms step")

    window = fb.window_np
    mix_spec = stft_np(mix_wav, window)
    tse_spec = stft_np(tse_48k, window)
    air_bins = (fb.freqs_hz >= AIR_CUTOFF_HZ).astype(np.float32)[:, None]
    low_bins = 1.0 - air_bins

    # 1. Pure 16 kHz TSE output (no Air)
    sf.write(str(args.out_dir / "out_16k_only.wav"), tse_48k, FS)

    # 2. Rule-based energy-ratio Air gate (current plugin behavior)
    low_mix_e = np.sqrt(np.mean((np.abs(mix_spec) * low_bins) ** 2, axis=0) + 1e-12)
    low_tse_e = np.sqrt(np.mean((np.abs(tse_spec) * low_bins) ** 2, axis=0) + 1e-12)
    presence = np.clip(low_tse_e / low_mix_e, 0.0, 1.0)[None, :]
    rule_spec = tse_spec * low_bins + mix_spec * air_bins * presence
    rule_wav = istft_np(rule_spec, window, len(mix_wav))
    sf.write(str(args.out_dir / "out_rule_air.wav"), rule_wav, FS)

    # 3. Neural causal Air mask (streaming T=2 chunks)
    feats = extract_band_features_np(np.abs(mix_spec), np.abs(tse_spec), fb)  # [T, 96]
    so = ort.SessionOptions()
    so.intra_op_num_threads = 1
    so.inter_op_num_threads = 1
    air_sess = ort.InferenceSession(str(args.air_onnx), so, providers=["CPUExecutionProvider"])
    h = np.zeros((2, 1, 128), dtype=np.float32)

    n_frames = feats.shape[0]
    mask_bands = np.zeros((n_frames, 24), dtype=np.float32)
    t_air = 0.0
    n_chunks = 0
    for t in range(0, n_frames, 2):
        chunk = feats[t : t + 2]
        t0 = time.perf_counter()
        m, h = air_sess.run(["mask_bands", "h_out"], {"feats": chunk[None, :, :], "h_in": h})
        t_air += time.perf_counter() - t0
        n_chunks += 1
        mask_bands[t : t + len(chunk)] = m[0]

    air_ms = (t_air * 1000.0) / max(n_chunks, 1)
    print(f"[bench] Neural Air Mask:      {air_ms:.3f} ms / 32 ms step")

    bin_mask = apply_band_mask_to_high_stft_np(mask_bands, fb)
    neural_spec = tse_spec * low_bins + mix_spec * air_bins * bin_mask
    neural_wav = istft_np(neural_spec, window, len(mix_wav))
    sf.write(str(args.out_dir / "out_neural_air.wav"), neural_wav, FS)
    print(f"[done] wrote A/B wavs to {args.out_dir.resolve()}")


if __name__ == "__main__":
    main()
