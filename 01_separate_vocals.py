#!/usr/bin/env python3
"""Offline-first selective vocal/M&E separation using Demucs."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from math import gcd
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

from dub_config import (
    configure_offline_env,
    load_config,
    load_windows_fallback,
)


def ensure_orig_wav(video_path: str, orig_wav: str, sample_rate: int) -> None:
    wav_p = Path(orig_wav)
    if wav_p.is_file() and wav_p.stat().st_size > 100:
        return
    if not video_path or not Path(video_path).is_file():
        raise FileNotFoundError(
            f"Original WAV missing ({orig_wav}) and input video not found ({video_path})."
        )
    wav_p.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-loglevel",
            "error",
            "-i",
            video_path,
            "-vn",
            "-ac",
            "2",
            "-ar",
            str(sample_rate),
            "-c:a",
            "pcm_s16le",
            str(wav_p),
        ],
        check=True,
    )


def resample_audio_2d(audio: np.ndarray, src_sr: int, dst_sr: int) -> np.ndarray:
    if src_sr == dst_sr:
        return audio.astype(np.float32)
    g = gcd(src_sr, dst_sr)
    up, down = dst_sr // g, src_sr // g
    channels = [resample_poly(audio[:, c], up, down).astype(np.float32) for c in range(audio.shape[1])]
    return np.stack(channels, axis=1)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Separate vocals and music/effects stems on selective dialogue windows using Demucs."
    )
    parser.add_argument("--config", help="Path to project JSON config.")
    parser.add_argument("--video", help="Fallback input video if orig WAV is missing.")
    parser.add_argument("--orig-wav", help="Input stereo/mono WAV path.")
    parser.add_argument("--vocals-wav", help="Output vocals stem WAV path.")
    parser.add_argument("--no-vocals-wav", help="Output non-vocals (M&E) stem WAV path.")
    parser.add_argument("--windows", help="Dialogue windows: '10-45,60-90' or JSON list.")
    parser.add_argument("--full-track", action="store_true", help="Separate the entire audio track.")
    parser.add_argument("--model", help="Demucs model name (default htdemucs).")
    parser.add_argument("--device", help="Torch device (cpu or cuda).")
    parser.add_argument("--shifts", type=int, help="Demucs random shifts (0 for fast CPU).")
    parser.add_argument("--overlap", type=float, help="Demucs chunk overlap ratio (default 0.25).")
    parser.add_argument("--fade-ms", type=float, help="Window edge crossfade in ms (default 100).")
    parser.add_argument("--offline", action="store_true", default=None, help="Force offline Hugging Face cache.")
    parser.add_argument("--compact", action="store_true", help="Emit single-line JSON summary.")
    args = parser.parse_args()

    cli_overrides: dict = {}
    if args.video:
        cli_overrides["input_video"] = args.video
    if args.offline is not None:
        cli_overrides["offline"] = args.offline
    path_ov = {}
    if args.orig_wav:
        path_ov["orig_wav"] = args.orig_wav
    if args.vocals_wav:
        path_ov["vocals_wav"] = args.vocals_wav
    if args.no_vocals_wav:
        path_ov["no_vocals_wav"] = args.no_vocals_wav
    if path_ov:
        cli_overrides["paths"] = path_ov
    sep_ov = {}
    if args.model:
        sep_ov["model"] = args.model
    if args.device:
        sep_ov["device"] = args.device
    if args.shifts is not None:
        sep_ov["shifts"] = args.shifts
    if args.overlap is not None:
        sep_ov["overlap"] = args.overlap
    if args.fade_ms is not None:
        sep_ov["fade_ms"] = args.fade_ms
    if sep_ov:
        cli_overrides["separation"] = sep_ov

    cfg = load_config(args.config, cli_overrides)
    configure_offline_env(bool(cfg.get("offline", True)))

    orig_wav = cfg["paths"]["orig_wav"]
    vocals_wav = cfg["paths"]["vocals_wav"]
    no_vocals_wav = cfg["paths"]["no_vocals_wav"]
    target_sr = int(cfg["sample_rate"])
    sep = cfg["separation"]

    ensure_orig_wav(cfg.get("input_video", ""), orig_wav, target_sr)

    t0 = time.time()
    orig, sr = sf.read(orig_wav, dtype="float32", always_2d=True)
    if orig.shape[1] == 1:
        orig = np.repeat(orig, 2, axis=1)
    elif orig.shape[1] > 2:
        orig = orig[:, :2]

    # Lazy import after offline env vars are set.
    import torch
    from demucs.apply import apply_model
    from demucs.pretrained import get_model

    model_name = str(sep["model"])
    device = str(sep["device"])
    shifts = int(sep["shifts"])
    overlap = float(sep["overlap"])
    fade_ms = float(sep["fade_ms"])

    model = get_model(model_name)
    model.eval()
    if device != "cpu" and torch.cuda.is_available():
        model.to(device)
    else:
        device = "cpu"

    if sr != model.samplerate:
        orig = resample_audio_2d(orig, sr, model.samplerate)
        sr = model.samplerate

    n_samples = orig.shape[0]
    duration_s = float(n_samples) / float(sr)

    if args.full_track:
        windows = [[0.0, duration_s]]
    else:
        windows = load_windows_fallback(args.windows, cfg, total_duration_s=duration_s)
    if not windows:
        windows = [[0.0, duration_s]]

    vocal_idx = model.sources.index("vocals")
    non_vocal_indices = [i for i, s in enumerate(model.sources) if s != "vocals"]

    vocals_out = np.zeros_like(orig, dtype=np.float32)
    no_vocals_out = orig.copy().astype(np.float32)
    fade_len = int((fade_ms / 1000.0) * sr)

    window_stats = []
    for w_idx, (s_sec, e_sec) in enumerate(windows, 1):
        tw = time.time()
        s_idx = max(0, int(s_sec * sr))
        e_idx = min(n_samples, int(e_sec * sr))
        if e_idx - s_idx < int(0.1 * sr):
            continue
        seg = orig[s_idx:e_idx]
        seg_len = seg.shape[0]
        if not args.compact:
            print(
                f"[{w_idx:02d}/{len(windows)}] Separating {s_sec:.2f}s -> {e_sec:.2f}s ({seg_len/sr:.1f}s)...",
                flush=True,
            )
        wav_t = torch.from_numpy(seg.T.copy()).unsqueeze(0).to(device)
        with torch.no_grad():
            sources = apply_model(
                model,
                wav_t,
                device=device,
                shifts=shifts,
                split=True,
                overlap=overlap,
                progress=False,
                num_workers=0,
            )[0].cpu()

        voc_np = sources[vocal_idx].numpy().T.astype(np.float32)
        nv_np = sources[non_vocal_indices].sum(dim=0).numpy().T.astype(np.float32)

        fl = min(fade_len, seg_len // 4)
        env = np.ones(seg_len, dtype=np.float32)
        if fl > 0:
            ramp = np.linspace(0.0, 1.0, fl, dtype=np.float32)
            env[:fl] = ramp
            env[-fl:] = ramp[::-1]

        vocals_out[s_idx:e_idx] += voc_np * env[:, None]
        no_vocals_out[s_idx:e_idx] = orig[s_idx:e_idx] * (1.0 - env[:, None]) + nv_np * env[:, None]

        voc_db = float(20.0 * np.log10(np.sqrt(np.mean(voc_np**2) + 1e-12)))
        nv_db = float(20.0 * np.log10(np.sqrt(np.mean(nv_np**2) + 1e-12)))
        window_stats.append(
            {"start": s_sec, "end": e_sec, "elapsed_s": round(time.time() - tw, 2), "voc_db": round(voc_db, 1), "nv_db": round(nv_db, 1)}
        )
        if not args.compact:
            print(f"    done in {time.time()-tw:.1f}s | voc={voc_db:.1f} dB, no_voc={nv_db:.1f} dB", flush=True)

    vocals_out = np.clip(vocals_out, -1.0, 1.0)
    no_vocals_out = np.clip(no_vocals_out, -1.0, 1.0)

    Path(vocals_wav).parent.mkdir(parents=True, exist_ok=True)
    Path(no_vocals_wav).parent.mkdir(parents=True, exist_ok=True)
    sf.write(vocals_wav, vocals_out, sr, subtype="PCM_16")
    sf.write(no_vocals_wav, no_vocals_out, sr, subtype="PCM_16")

    # Keep orig_wav aligned in sample rate/channels if resampled or upmixed.
    if sf.info(orig_wav).samplerate != sr or sf.info(orig_wav).channels != 2:
        sf.write(orig_wav, np.clip(orig, -1.0, 1.0), sr, subtype="PCM_16")

    v_info = sf.info(vocals_wav)
    nv_info = sf.info(no_vocals_wav)
    if v_info.frames != n_samples or nv_info.frames != n_samples:
        print("ERROR: Stem frame count mismatch after writing.", file=sys.stderr)
        return 1

    elapsed = round(time.time() - t0, 2)
    if args.compact:
        print(
            json.dumps(
                {
                    "status": "OK",
                    "model": model_name,
                    "windows": len(window_stats),
                    "sr": sr,
                    "duration_s": round(duration_s, 3),
                    "elapsed_s": elapsed,
                    "vocals_wav": vocals_wav,
                    "no_vocals_wav": no_vocals_wav,
                },
                ensure_ascii=False,
            )
        )
    else:
        print(f"Done in {elapsed:.1f}s | sr={sr} Hz | frames={n_samples} | windows={len(window_stats)}")
        print(f"  vocals:    {vocals_wav}")
        print(f"  no_vocals: {no_vocals_wav}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
