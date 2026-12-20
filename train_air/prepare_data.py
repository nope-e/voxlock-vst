"""Prepare true 48 kHz speech and noise manifests for Route B neural Air mask training.

All Hugging Face caches are redirected into `<out_dir>/.hf-cache` so nothing lands in C:\\Users.
Includes a strict bandwidth validator to reject fake upsampled 16 kHz audio files.
"""

from __future__ import annotations

import argparse
import io
import json
import os
import random
from pathlib import Path
from typing import Iterable, List, Optional, Tuple

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly
from tqdm import tqdm

TARGET_SR = 48_000
AUDIO_EXTS = {".wav", ".flac", ".ogg"}


def is_true_48k(
    audio: np.ndarray,
    sr: int,
    min_hf_ratio_db: float = -55.0,
) -> Tuple[bool, float]:
    """Checks 8-16 kHz vs 0.3-4 kHz energy ratio on active speech segments."""
    if sr < 32_000 or audio.size < sr // 2:
        return False, -120.0
    mono = audio if audio.ndim == 1 else audio.mean(axis=1)
    # RMS activity gate: keep 2048-sample frames above -45 dBFS
    win = 2048
    n_frames = len(mono) // win
    if n_frames < 2:
        return False, -120.0
    frames = mono[: n_frames * win].reshape(n_frames, win)
    rms = np.sqrt(np.mean(frames * frames, axis=1) + 1e-12)
    active = frames[rms > 0.0056]  # ~ -45 dBFS
    if len(active) < 2:
        return False, -120.0

    # Sample up to 64 active frames for fast PSD estimation
    if len(active) > 64:
        idx = np.linspace(0, len(active) - 1, 64, dtype=int)
        active = active[idx]
    hann = np.hanning(win).astype(np.float32)
    spec = np.abs(np.fft.rfft(active * hann, axis=1)) ** 2
    psd = spec.mean(axis=0)
    freqs = np.fft.rfftfreq(win, d=1.0 / sr)

    lo_mask = (freqs >= 300.0) & (freqs <= 4000.0)
    hi_mask = (freqs >= 8000.0) & (freqs <= 16000.0)
    lo_e = float(np.mean(psd[lo_mask]) + 1e-18)
    hi_e = float(np.mean(psd[hi_mask]) + 1e-18)
    ratio_db = 10.0 * np.log10(hi_e / lo_e)
    return ratio_db >= min_hf_ratio_db, float(ratio_db)


def infer_speaker_id(path: Path, root: Path) -> str:
    rel = path.relative_to(root)
    if len(rel.parts) >= 2:
        return rel.parts[0]
    stem = path.stem
    for sep in ("_", "-"):
        if sep in stem:
            return stem.split(sep, 1)[0]
    return stem


def scan_local_folder(
    folder: Path,
    min_duration_s: float,
    min_hf_ratio_db: float,
    is_noise: bool,
    max_files: Optional[int] = None,
) -> List[dict]:
    files = sorted(p for p in folder.rglob("*") if p.suffix.lower() in AUDIO_EXTS)
    if max_files is not None:
        files = files[:max_files]

    accepted: List[dict] = []
    rejected_bw = 0
    rejected_short = 0

    for p in tqdm(files, desc=f"Scanning {folder.name}"):
        try:
            info = sf.info(str(p))
            if info.samplerate < 32_000:
                rejected_bw += 1
                continue
            if info.duration < min_duration_s:
                rejected_short += 1
                continue
            audio, sr = sf.read(str(p), dtype="float32", always_2d=False)
            if not is_noise:
                ok, ratio_db = is_true_48k(audio, sr, min_hf_ratio_db=min_hf_ratio_db)
                if not ok:
                    rejected_bw += 1
                    continue
            else:
                ratio_db = 0.0
            spk = "noise" if is_noise else infer_speaker_id(p, folder)
            accepted.append(
                {
                    "path": str(p.resolve()),
                    "sr": int(sr),
                    "duration": round(float(info.duration), 3),
                    "speaker": spk,
                    "hf_ratio_db": round(ratio_db, 2),
                }
            )
        except Exception:
            continue

    print(
        f"[scan] {folder}: kept={len(accepted)}, "
        f"rejected_bw={rejected_bw}, rejected_short={rejected_short}"
    )
    return accepted


def _process_parquet_shard(
    pq_path_str: str,
    out_dir_str: str,
    min_hf_ratio_db: float,
) -> List[dict]:
    import pyarrow.parquet as pq

    out_dir = Path(out_dir_str)
    out_dir.mkdir(parents=True, exist_ok=True)
    table = pq.read_table(pq_path_str, columns=["audio", "name"])
    audios = table.column("audio").to_pylist()
    names = table.column("name").to_pylist()

    items: List[dict] = []
    for idx, (audio_val, raw_name_val) in enumerate(zip(audios, names)):
        raw_bytes = audio_val.get("bytes") if isinstance(audio_val, dict) else audio_val
        if not raw_bytes:
            continue
        raw_name = str(raw_name_val).replace("\\", "/").lstrip("/")
        spk = raw_name.split("/")[0] if "/" in raw_name else f"spk_{idx}"
        try:
            audio, sr = sf.read(io.BytesIO(raw_bytes), dtype="float32", always_2d=False)
        except Exception:
            continue
        if audio.ndim > 1:
            audio = audio.mean(axis=1)
        duration = len(audio) / float(sr)
        if sr < 32_000 or duration < 2.0:
            continue
        ok, ratio_db = is_true_48k(audio, sr, min_hf_ratio_db=min_hf_ratio_db)
        if not ok:
            continue

        safe_stem = Path(raw_name.replace("/", "_")).stem
        dest = out_dir / f"{safe_stem}.ogg"
        if not dest.exists():
            dest.write_bytes(raw_bytes)
        items.append(
            {
                "path": str(dest.resolve()),
                "sr": int(sr),
                "duration": round(duration, 3),
                "speaker": spk,
                "hf_ratio_db": round(ratio_db, 2),
            }
        )
    return items


def download_ears(
    out_dir: Path,
    max_train: Optional[int],
    max_val: Optional[int],
    min_hf_ratio_db: float,
) -> Tuple[List[dict], List[dict]]:
    from concurrent.futures import ProcessPoolExecutor, as_completed
    from huggingface_hub import snapshot_download

    hf_cache = out_dir / ".hf-cache"
    hf_cache.mkdir(parents=True, exist_ok=True)
    os.environ["HF_HOME"] = str(hf_cache)
    os.environ["HF_DATASETS_CACHE"] = str(hf_cache / "datasets")

    pq_dir = hf_cache / "ears_parquet"
    print(f"[download] fetching philgzl/ears parquets (8 threads) -> {pq_dir}", flush=True)
    snapshot_download(
        repo_id="philgzl/ears",
        repo_type="dataset",
        allow_patterns=["data/train-*.parquet", "data/val-*.parquet"],
        local_dir=str(pq_dir),
        max_workers=8,
    )

    def process_split(split_name: str, file_prefix: str, limit: Optional[int]) -> List[dict]:
        split_dir = out_dir / "ears" / split_name
        split_dir.mkdir(parents=True, exist_ok=True)
        shards = sorted((pq_dir / "data").glob(f"{file_prefix}-*.parquet"))
        workers = min(8, os.cpu_count() or 4, max(1, len(shards)))
        print(f"[extract] {split_name}: {len(shards)} parquet shards, {workers} workers -> raw .ogg", flush=True)

        items: List[dict] = []
        with ProcessPoolExecutor(max_workers=workers) as ex:
            futs = {
                ex.submit(_process_parquet_shard, str(s), str(split_dir), min_hf_ratio_db): s.name
                for s in shards
            }
            done = 0
            for fut in as_completed(futs):
                shard_name = futs[fut]
                shard_items = fut.result()
                items.extend(shard_items)
                done += 1
                print(
                    f"[extract] {split_name} [{done}/{len(shards)}] {shard_name}: +{len(shard_items)} (total={len(items)})",
                    flush=True,
                )
        items.sort(key=lambda x: x["path"])
        if limit is not None:
            items = items[:limit]
        return items

    train_items = process_split("train", "train", max_train)
    val_items = process_split("validation", "val", max_val)
    return train_items, val_items


def split_by_speaker(items: Iterable[dict], val_ratio: float, seed: int) -> Tuple[List[dict], List[dict]]:
    items = list(items)
    speakers = sorted({x["speaker"] for x in items})
    rng = random.Random(seed)
    rng.shuffle(speakers)
    n_val_spk = max(1, int(round(len(speakers) * val_ratio))) if len(speakers) > 1 else 0
    val_spks = set(speakers[:n_val_spk])
    train = [x for x in items if x["speaker"] not in val_spks]
    val = [x for x in items if x["speaker"] in val_spks]
    if not val and len(train) > 4:
        rng.shuffle(train)
        cut = max(1, int(len(train) * val_ratio))
        val = train[:cut]
        train = train[cut:]
    return train, val


def save_manifest(path: Path, items: List[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(items, ensure_ascii=False, indent=2), encoding="utf-8")
    total_h = sum(x["duration"] for x in items) / 3600.0
    n_spk = len({x["speaker"] for x in items})
    print(f"[manifest] {path.name}: {len(items)} files, {n_spk} speakers, {total_h:.2f} h")


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare true 48 kHz manifests for VoxLock Air training.")
    parser.add_argument("--source", choices=["ears", "local"], required=True)
    parser.add_argument("--out-dir", type=Path, default=Path("datasets"))
    parser.add_argument("--speech-dir", type=Path, default=None, help="Local 48 kHz speech folder")
    parser.add_argument("--noise-dir", type=Path, default=None, help="Optional local 48 kHz noise folder")
    parser.add_argument("--max-train", type=int, default=None, help="Cap downloaded EARS train utterances")
    parser.add_argument("--max-val", type=int, default=None, help="Cap downloaded EARS validation utterances")
    parser.add_argument("--min-hf-ratio-db", type=float, default=-55.0)
    parser.add_argument("--min-duration", type=float, default=2.0)
    parser.add_argument("--val-ratio", type=float, default=0.05)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    out_dir: Path = args.out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.source == "ears":
        train_items, val_items = download_ears(
            out_dir=out_dir,
            max_train=args.max_train,
            max_val=args.max_val,
            min_hf_ratio_db=args.min_hf_ratio_db,
        )
    else:
        if args.speech_dir is None or not args.speech_dir.exists():
            raise SystemExit("--speech-dir must point to an existing folder when --source local")
        all_speech = scan_local_folder(
            args.speech_dir.resolve(),
            min_duration_s=args.min_duration,
            min_hf_ratio_db=args.min_hf_ratio_db,
            is_noise=False,
        )
        train_items, val_items = split_by_speaker(all_speech, args.val_ratio, args.seed)

    save_manifest(out_dir / "train_speech.json", train_items)
    save_manifest(out_dir / "val_speech.json", val_items)

    noise_items: List[dict] = []
    if args.noise_dir is not None and args.noise_dir.exists():
        noise_items = scan_local_folder(
            args.noise_dir.resolve(),
            min_duration_s=1.0,
            min_hf_ratio_db=-120.0,
            is_noise=True,
        )
    save_manifest(out_dir / "noise.json", noise_items)


if __name__ == "__main__":
    main()
