#!/usr/bin/env python3
"""Offline-first video analysis: ffprobe metadata, audio extraction, embedded subtitles,
Silero VAD dialogue windows, and optional Tesseract burned-in subtitle OCR."""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from math import gcd
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

from dub_config import configure_offline_env, load_config, save_json_atomic


def run_ffprobe(video_path: str) -> dict:
    cmd = [
        "ffprobe",
        "-v",
        "error",
        "-print_format",
        "json",
        "-show_format",
        "-show_streams",
        video_path,
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=True)
    return json.loads(proc.stdout)


def extract_stereo_wav(video_path: str, out_wav: str, sample_rate: int, force: bool = False) -> None:
    out_p = Path(out_wav)
    if out_p.is_file() and out_p.stat().st_size > 100 and not force:
        return
    out_p.parent.mkdir(parents=True, exist_ok=True)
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
            str(out_p),
        ],
        check=True,
    )


def extract_embedded_subtitles(video_path: str, probe: dict, workdir: Path) -> list[dict]:
    extracted: list[dict] = []
    sub_streams = [s for s in probe.get("streams", []) if s.get("codec_type") == "subtitle"]
    text_codecs = {"subrip", "srt", "ass", "ssa", "webvtt", "mov_text", "text"}
    for sub_idx, stream in enumerate(sub_streams):
        codec = (stream.get("codec_name") or "").lower()
        tags = stream.get("tags") or {}
        lang = tags.get("language", f"track{sub_idx}")
        out_path = workdir / f"embedded_sub_{sub_idx}_{lang}.srt"
        if codec not in text_codecs:
            extracted.append(
                {
                    "index": stream.get("index"),
                    "codec": codec,
                    "language": lang,
                    "path": None,
                    "note": "bitmap subtitle stream (skipped SRT export)",
                }
            )
            continue
        cmd = [
            "ffmpeg",
            "-y",
            "-loglevel",
            "error",
            "-i",
            video_path,
            "-map",
            f"0:s:{sub_idx}",
            str(out_path),
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True)
        if proc.returncode == 0 and out_path.is_file() and out_path.stat().st_size > 0:
            extracted.append(
                {
                    "index": stream.get("index"),
                    "codec": codec,
                    "language": lang,
                    "path": str(out_path),
                    "size_bytes": out_path.stat().st_size,
                }
            )
    return extracted


def detect_vad_windows(
    wav_path: str,
    threshold: float,
    min_speech_ms: int,
    min_silence_ms: int,
    merge_gap_s: float,
    pad_s: float,
) -> tuple[list[list[float]], float, float]:
    """Run bundled offline Silero VAD to locate dialogue windows."""
    from faster_whisper.vad import VadOptions, get_speech_timestamps

    audio, sr = sf.read(wav_path, dtype="float32", always_2d=True)
    duration_s = float(audio.shape[0]) / float(sr)
    mono = audio.mean(axis=1)
    if sr != 16000:
        g = gcd(sr, 16000)
        mono_16k = resample_poly(mono, 16000 // g, sr // g).astype(np.float32)
    else:
        mono_16k = mono.astype(np.float32)

    opts = VadOptions(
        threshold=threshold,
        min_speech_duration_ms=min_speech_ms,
        min_silence_duration_ms=min_silence_ms,
        speech_pad_ms=200,
    )
    stamps = get_speech_timestamps(mono_16k, vad_options=opts, sampling_rate=16000)
    if not stamps:
        return ([[0.0, round(duration_s, 3)]] if duration_s > 0 else []), duration_s, 0.0

    raw_windows: list[list[float]] = []
    speech_dur = 0.0
    for st in stamps:
        a = float(st["start"]) / 16000.0
        b = float(st["end"]) / 16000.0
        speech_dur += max(0.0, b - a)
        pa = max(0.0, a - pad_s)
        pb = min(duration_s, b + pad_s)
        raw_windows.append([pa, pb])

    raw_windows.sort(key=lambda w: w[0])
    merged: list[list[float]] = [raw_windows[0]]
    for a, b in raw_windows[1:]:
        if a <= merged[-1][1] + merge_gap_s:
            merged[-1][1] = max(merged[-1][1], b)
        else:
            merged.append([a, b])

    rounded = [[round(a, 2), round(b, 2)] for a, b in merged if b > a]
    coverage_pct = round(100.0 * speech_dur / max(duration_s, 1e-6), 1)
    return rounded, duration_s, coverage_pct


def _preprocess_subtitle_crop(img_path: Path, crop_bottom: float, out_path: Path) -> None:
    from PIL import Image, ImageOps

    with Image.open(img_path) as im:
        w, h = im.size
        y0 = max(0, int(h * (1.0 - crop_bottom)))
        crop = im.crop((0, y0, w, h)).convert("L")
        arr = np.asarray(crop, dtype=np.uint8)
        # Upscale small subtitle strips so Tesseract reads crisply.
        if crop.height < 180:
            scale = 2
            crop = crop.resize((crop.width * scale, crop.height * scale), Image.Resampling.BICUBIC)
            arr = np.asarray(crop, dtype=np.uint8)
        # Heuristic: white subtitles on dark background -> invert thresholded light text.
        light_ratio = float(np.mean(arr > 200))
        dark_ratio = float(np.mean(arr < 70))
        if light_ratio > 0.002 and dark_ratio > 0.25:
            bw = np.where(arr > 190, 0, 255).astype(np.uint8)
            proc = Image.fromarray(bw, mode="L")
        else:
            proc = ImageOps.autocontrast(crop)
        proc.save(out_path)


def _normalize_ocr_text(text: str) -> str:
    cleaned = re.sub(r"\s+", " ", text or "").strip()
    cleaned = re.sub(r"[|_~`^]+", "", cleaned).strip()
    return cleaned


def run_ocr_subtitles(
    video_path: str,
    windows: list[list[float]],
    ocr_fps: float,
    ocr_crop_bottom: float,
    ocr_lang: str,
) -> list[dict]:
    if not shutil.which("tesseract"):
        raise RuntimeError("tesseract-ocr binary not found on PATH.")
    results: list[dict] = []
    with tempfile.TemporaryDirectory(prefix="dub_ocr_") as tmpdir:
        tmp = Path(tmpdir)
        for w_idx, (a, b) in enumerate(windows):
            dur = max(0.0, b - a)
            if dur <= 0.1:
                continue
            win_dir = tmp / f"w{w_idx}"
            win_dir.mkdir(parents=True, exist_ok=True)
            subprocess.run(
                [
                    "ffmpeg",
                    "-y",
                    "-loglevel",
                    "error",
                    "-ss",
                    f"{a:.3f}",
                    "-t",
                    f"{dur:.3f}",
                    "-i",
                    video_path,
                    "-vf",
                    f"fps={ocr_fps}",
                    str(win_dir / "frame_%05d.png"),
                ],
                check=True,
            )
            frames = sorted(win_dir.glob("frame_*.png"))
            step_s = 1.0 / max(ocr_fps, 0.05)
            prev_text = ""
            for f_idx, frame_path in enumerate(frames):
                ts = round(a + f_idx * step_s, 2)
                prep_path = win_dir / f"prep_{f_idx:05d}.png"
                _preprocess_subtitle_crop(frame_path, ocr_crop_bottom, prep_path)
                proc = subprocess.run(
                    ["tesseract", str(prep_path), "stdout", "-l", ocr_lang, "--psm", "6"],
                    capture_output=True,
                    text=True,
                )
                txt = _normalize_ocr_text(proc.stdout)
                if len(txt) < 2 or not re.search(r"[A-Za-zÀ-ÿ0-9]", txt):
                    continue
                if txt.lower() == prev_text.lower() and results:
                    results[-1]["end"] = round(ts + step_s, 2)
                else:
                    results.append({"start": ts, "end": round(ts + step_s, 2), "text": txt})
                    prev_text = txt
    return results


def update_project_config_windows(config_path: str, windows: list[list[float]]) -> None:
    cp = Path(config_path)
    if not cp.is_file():
        return
    with open(cp, "r", encoding="utf-8") as f:
        raw = json.load(f)
    raw["dialogue_windows"] = windows
    save_json_atomic(cp, raw)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Analyze a video offline: probe metadata, extract WAV & subtitles, detect Silero VAD windows, and optionally OCR burned-in subtitles."
    )
    parser.add_argument("--config", help="Path to project JSON config.")
    parser.add_argument("--video", help="Input video file path.")
    parser.add_argument("--workdir", help="Working directory for generated files.")
    parser.add_argument("--out-json", help="Output analysis JSON path.")
    parser.add_argument("--orig-wav", help="Output extracted stereo WAV path.")
    parser.add_argument("--sample-rate", type=int, help="Target extraction sample rate (default 44100).")
    parser.add_argument("--offline", action="store_true", default=None, help="Force offline environment.")
    parser.add_argument("--force", action="store_true", help="Re-extract audio even if WAV exists.")
    parser.add_argument("--vad-threshold", type=float, help="Silero VAD speech threshold (default 0.45).")
    parser.add_argument("--vad-merge-gap", type=float, help="Merge adjacent speech segments within N seconds.")
    parser.add_argument("--vad-pad", type=float, help="Pad each speech segment by N seconds on each side.")
    parser.add_argument("--ocr-subtitles", action="store_true", help="Run offline Tesseract OCR on bottom subtitle band.")
    parser.add_argument("--ocr-fps", type=float, help="OCR sampling FPS (default 0.5).")
    parser.add_argument("--ocr-crop-bottom", type=float, help="Bottom frame height fraction to OCR (default 0.22).")
    parser.add_argument("--ocr-lang", help="Tesseract language code (e.g. eng, por).")
    parser.add_argument("--update-config", action="store_true", help="Write detected dialogue_windows back into --config.")
    parser.add_argument("--compact", action="store_true", help="Emit single-line JSON summary.")
    args = parser.parse_args()

    cli_overrides: dict = {}
    if args.workdir:
        cli_overrides["workdir"] = args.workdir
    if args.video:
        cli_overrides["input_video"] = args.video
    if args.sample_rate:
        cli_overrides["sample_rate"] = args.sample_rate
    if args.offline is not None:
        cli_overrides["offline"] = args.offline
    path_ov = {}
    if args.out_json:
        path_ov["analysis_json"] = args.out_json
    if args.orig_wav:
        path_ov["orig_wav"] = args.orig_wav
    if path_ov:
        cli_overrides["paths"] = path_ov
    an_ov = {}
    if args.vad_threshold is not None:
        an_ov["vad_threshold"] = args.vad_threshold
    if args.vad_merge_gap is not None:
        an_ov["vad_merge_gap_s"] = args.vad_merge_gap
    if args.vad_pad is not None:
        an_ov["vad_pad_s"] = args.vad_pad
    if args.ocr_fps is not None:
        an_ov["ocr_fps"] = args.ocr_fps
    if args.ocr_crop_bottom is not None:
        an_ov["ocr_crop_bottom"] = args.ocr_crop_bottom
    if args.ocr_lang:
        an_ov["ocr_lang"] = args.ocr_lang
    if an_ov:
        cli_overrides["analyze"] = an_ov

    cfg = load_config(args.config, cli_overrides)
    configure_offline_env(bool(cfg.get("offline", True)))

    video_path = cfg.get("input_video")
    if not video_path or not Path(video_path).is_file():
        print(f"ERROR: Input video not found: {video_path}", file=sys.stderr)
        return 1

    workdir = Path(cfg["workdir"])
    workdir.mkdir(parents=True, exist_ok=True)
    orig_wav = cfg["paths"]["orig_wav"]
    out_json = cfg["paths"]["analysis_json"]
    sr = int(cfg["sample_rate"])
    an = cfg["analyze"]

    probe = run_ffprobe(video_path)
    fmt = probe.get("format") or {}
    v_streams = [s for s in probe.get("streams", []) if s.get("codec_type") == "video"]
    a_streams = [s for s in probe.get("streams", []) if s.get("codec_type") == "audio"]
    if not a_streams:
        print("ERROR: Input video has no audio stream.", file=sys.stderr)
        return 1

    extract_stereo_wav(video_path, orig_wav, sr, force=args.force)
    embedded_subs = extract_embedded_subtitles(video_path, probe, workdir)
    windows, duration_s, coverage_pct = detect_vad_windows(
        orig_wav,
        threshold=float(an["vad_threshold"]),
        min_speech_ms=int(an["vad_min_speech_ms"]),
        min_silence_ms=int(an["vad_min_silence_ms"]),
        merge_gap_s=float(an["vad_merge_gap_s"]),
        pad_s=float(an["vad_pad_s"]),
    )

    ocr_items: list[dict] = []
    if args.ocr_subtitles:
        ocr_items = run_ocr_subtitles(
            video_path,
            windows=windows or [[0.0, round(duration_s, 2)]],
            ocr_fps=float(an["ocr_fps"]),
            ocr_crop_bottom=float(an["ocr_crop_bottom"]),
            ocr_lang=str(an["ocr_lang"]),
        )

    v0 = v_streams[0] if v_streams else {}
    a0 = a_streams[0]
    report = {
        "input_video": video_path,
        "orig_wav": orig_wav,
        "video_info": {
            "duration_s": round(float(fmt.get("duration") or duration_s), 3),
            "size_bytes": int(fmt.get("size") or os.path.getsize(video_path)),
            "codec": v0.get("codec_name"),
            "width": v0.get("width"),
            "height": v0.get("height"),
            "fps": v0.get("r_frame_rate"),
        },
        "audio_info": {
            "codec": a0.get("codec_name"),
            "sample_rate": int(a0.get("sample_rate") or 0),
            "channels": int(a0.get("channels") or 0),
            "extracted_wav_sr": sr,
            "extracted_wav_ch": 2,
        },
        "embedded_subtitles": embedded_subs,
        "dialogue_windows": windows,
        "speech_coverage_pct": coverage_pct,
        "ocr_subtitles": ocr_items,
    }
    save_json_atomic(out_json, report)

    if args.update_config and args.config:
        update_project_config_windows(args.config, windows)

    if args.compact:
        print(
            json.dumps(
                {
                    "status": "OK",
                    "duration_s": report["video_info"]["duration_s"],
                    "windows": len(windows),
                    "speech_pct": coverage_pct,
                    "embedded_subs": len(embedded_subs),
                    "ocr_lines": len(ocr_items),
                    "report": out_json,
                },
                ensure_ascii=False,
            )
        )
    else:
        print(f"Video: {video_path} ({report['video_info']['duration_s']:.2f}s, {v0.get('width')}x{v0.get('height')}, {v0.get('codec_name')})")
        print(f"Audio: {a0.get('codec_name')} {a0.get('sample_rate')}Hz {a0.get('channels')}ch -> {orig_wav} ({sr}Hz 2ch)")
        print(f"VAD windows: {len(windows)} (speech coverage ~{coverage_pct}%) -> {windows}")
        print(f"Embedded subtitles: {len(embedded_subs)} | OCR lines: {len(ocr_items)}")
        print(f"Saved report: {out_json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
