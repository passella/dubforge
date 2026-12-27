#!/usr/bin/env python3
"""Offline automated quality verification: stream/duration parity, volumedetect loudness,
slot/rubberband audit, offline Whisper back-transcription similarity, and highlight reel."""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
from math import gcd
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

from dub_config import (
    configure_offline_env,
    get_line_text,
    lang_to_iso2,
    load_config,
    save_json_atomic,
)


def ffprobe_summary(path: str) -> dict[str, Any]:
    proc = subprocess.run(
        [
            "ffprobe",
            "-v",
            "error",
            "-print_format",
            "json",
            "-show_entries",
            "format=duration,size",
            "-show_entries",
            "stream=codec_type,codec_name,width,height,sample_rate,channels",
            path,
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    data = json.loads(proc.stdout)
    fmt = data.get("format") or {}
    v_s = next((s for s in data.get("streams", []) if s.get("codec_type") == "video"), {})
    a_s = next((s for s in data.get("streams", []) if s.get("codec_type") == "audio"), {})
    return {
        "duration_s": round(float(fmt.get("duration") or 0.0), 3),
        "size_bytes": int(fmt.get("size") or 0),
        "video_codec": v_s.get("codec_name"),
        "width": v_s.get("width"),
        "height": v_s.get("height"),
        "audio_codec": a_s.get("codec_name"),
        "sample_rate": int(a_s.get("sample_rate") or 0),
        "channels": int(a_s.get("channels") or 0),
    }


def volumedetect(path: str) -> dict[str, float | None]:
    proc = subprocess.run(
        ["ffmpeg", "-i", path, "-af", "volumedetect", "-f", "null", "-"],
        capture_output=True,
        text=True,
    )
    blob = proc.stdout + "\n" + proc.stderr
    mean_m = re.search(r"mean_volume:\s*([-+]?[0-9.]+)\s*dB", blob)
    max_m = re.search(r"max_volume:\s*([-+]?[0-9.]+)\s*dB", blob)
    return {
        "mean_volume_db": float(mean_m.group(1)) if mean_m else None,
        "max_volume_db": float(max_m.group(1)) if max_m else None,
    }


def tokenize(text: str) -> set[str]:
    return {t for t in re.findall(r"[a-zà-ÿ0-9]+", (text or "").lower()) if len(t) > 1}


def auto_clusters(lines: list[dict[str, Any]], total_dur: float, max_items: int, max_total_s: float) -> list[list]:
    if not lines:
        return [[0.0, round(min(total_dur, 30.0), 2)]] if total_dur > 0 else []
    if total_dur <= 30.0:
        return [[0.0, round(total_dur, 2)]]

    # Build simple clusters bridged by <= 3.0s gaps.
    ordered = sorted(lines, key=lambda x: float(x["start"]))
    clusters: list[list[float]] = []
    for ln in ordered:
        a, b = max(0.0, float(ln["start"]) - 0.5), min(total_dur, float(ln["end"]) + 0.5)
        if clusters and a <= clusters[-1][1] + 3.0 and (b - clusters[-1][0]) <= 22.0:
            clusters[-1][1] = max(clusters[-1][1], b)
        else:
            clusters.append([a, b])

    if len(clusters) <= max_items:
        selected = clusters
    else:
        step = (len(clusters) - 1) / float(max(1, max_items - 1))
        idxs = sorted({int(round(i * step)) for i in range(max_items)})
        selected = [clusters[i] for i in idxs]

    out: list[list] = []
    accum = 0.0
    for a, b in selected:
        dur = b - a
        if accum + dur > max_total_s and out:
            break
        out.append([round(a, 2), round(b, 2)])
        accum += dur
    return out


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Verify dubbed MP4 quality offline: ffprobe, volumedetect, script audit, Whisper back-transcription, and highlights."
    )
    parser.add_argument("--config", help="Path to project JSON config.")
    parser.add_argument("--orig-video", help="Original input video path.")
    parser.add_argument("--dub-video", help="Dubbed output video path.")
    parser.add_argument("--master-wav", help="Mastered dubbed WAV path.")
    parser.add_argument("--synth-json", help="Synthesized script metadata JSON path.")
    parser.add_argument("--highlight-mp3", help="Output highlight MP3 path.")
    parser.add_argument("--out-json", help="Output verify_report.json path.")
    parser.add_argument("--whisper-model", help="Whisper model size/path (default small).")
    parser.add_argument("--target-lang", help="Target language code for back-transcription.")
    parser.add_argument("--skip-whisper", action="store_true", help="Skip Whisper back-transcription.")
    parser.add_argument("--skip-highlights", action="store_true", help="Skip highlight MP3 extraction.")
    parser.add_argument("--offline", action="store_true", default=None, help="Force local Whisper cache only.")
    parser.add_argument("--compact", action="store_true", help="Emit single-line JSON summary.")
    args = parser.parse_args()

    cli_overrides: dict[str, Any] = {}
    if args.orig_video:
        cli_overrides["input_video"] = args.orig_video
    if args.dub_video:
        cli_overrides["output_video"] = args.dub_video
    if args.target_lang:
        cli_overrides["target_lang"] = args.target_lang
    if args.offline is not None:
        cli_overrides["offline"] = args.offline
    path_ov = {}
    if args.master_wav:
        path_ov["master_wav"] = args.master_wav
    if args.synth_json:
        path_ov["synth_json"] = args.synth_json
    if args.highlight_mp3:
        path_ov["highlight_mp3"] = args.highlight_mp3
    if args.out_json:
        path_ov["verify_json"] = args.out_json
    if path_ov:
        cli_overrides["paths"] = path_ov
    if args.whisper_model:
        cli_overrides["whisper"] = {"model": args.whisper_model}

    cfg = load_config(args.config, cli_overrides)
    offline = bool(cfg.get("offline", True))
    configure_offline_env(offline)

    orig_video = cfg.get("input_video", "")
    dub_video = cfg.get("output_video", "")
    master_wav = cfg["paths"]["master_wav"]
    synth_json = cfg["paths"]["synth_json"]
    highlight_mp3 = cfg["paths"]["highlight_mp3"]
    out_json = cfg["paths"]["verify_json"]
    vcfg = cfg["verify"]

    warnings: list[str] = []
    orig_probe = ffprobe_summary(orig_video) if orig_video and Path(orig_video).is_file() else {}
    dub_probe = ffprobe_summary(dub_video)
    orig_vol = volumedetect(orig_video) if orig_probe else {}
    dub_vol = volumedetect(dub_video)

    dur_diff_s = None
    if orig_probe:
        dur_diff_s = round(abs(dub_probe["duration_s"] - orig_probe["duration_s"]), 3)
        if dur_diff_s > float(vcfg["max_dur_diff_s"]):
            warnings.append(f"Duration mismatch: {dur_diff_s:.3f}s > {vcfg['max_dur_diff_s']}s")

    rms_diff_db = None
    if orig_vol.get("mean_volume_db") is not None and dub_vol.get("mean_volume_db") is not None:
        rms_diff_db = round(abs(dub_vol["mean_volume_db"] - orig_vol["mean_volume_db"]), 2)
        if rms_diff_db > float(vcfg["max_rms_diff_db"]):
            warnings.append(
                f"Mean volume delta {rms_diff_db:.2f} dB exceeds {vcfg['max_rms_diff_db']} dB"
            )

    if dub_vol.get("max_volume_db") is not None and dub_vol["max_volume_db"] > float(vcfg["max_peak_db"]):
        warnings.append(
            f"Peak volume {dub_vol['max_volume_db']:.2f} dB exceeds ceiling {vcfg['max_peak_db']} dB"
        )

    lines: list[dict[str, Any]] = []
    overflow_ids: list[int] = []
    heavy_rb_ids: list[int] = []
    if Path(synth_json).is_file():
        with open(synth_json, "r", encoding="utf-8") as f:
            sdata = json.load(f)
        lines = sdata.get("lines", [])
        for ln in lines:
            clip = ln.get("clip") or {}
            if clip.get("duration") and clip.get("allowed_dur"):
                if float(clip["duration"]) > float(clip["allowed_dur"]) + 0.15:
                    overflow_ids.append(int(ln["id"]))
            if clip.get("rb_ratio") is not None and float(clip["rb_ratio"]) < 0.80:
                heavy_rb_ids.append(int(ln["id"]))
        if overflow_ids:
            warnings.append(f"Clips exceeding slot +0.15s: {overflow_ids}")
        if heavy_rb_ids:
            warnings.append(f"Clips with heavy rubberband (<0.80): {heavy_rb_ids}")

    audio = None
    sr = 0
    if Path(master_wav).is_file() and (not args.skip_whisper or not args.skip_highlights):
        audio, sr = sf.read(master_wav, dtype="float32", always_2d=True)
    elif (not args.skip_whisper or not args.skip_highlights):
        warnings.append(f"Master WAV missing ({master_wav}); skipped audio checks.")

    spot_checks: list[dict[str, Any]] = []
    if audio is not None and not args.skip_whisper:
        mono = audio.mean(axis=1)
        total_dur = float(len(mono)) / float(sr)
        cfg_spots = vcfg.get("spot_segments") or []
        if cfg_spots:
            spots = [[str(s[0]), float(s[1]), float(s[2])] for s in cfg_spots]
        else:
            raw_spots = auto_clusters(lines, total_dur, max_items=4, max_total_s=90.0)
            spots = [[f"{a:.1f}s-{b:.1f}s", a, b] for a, b in raw_spots]

        from faster_whisper import WhisperModel

        wcfg = cfg["whisper"]
        tgt_iso2 = lang_to_iso2(cfg.get("target_lang", "pt-BR"))
        model = WhisperModel(
            str(wcfg["model"]),
            device=str(wcfg["device"]),
            compute_type=str(wcfg["compute_type"]),
            local_files_only=offline,
        )
        g = gcd(sr, 16000)
        up, down = 16000 // g, sr // g

        for title, a, b in spots:
            seg = mono[max(0, int(a * sr)) : min(len(mono), int(b * sr))]
            if len(seg) < int(0.1 * sr):
                continue
            seg_16k = resample_poly(seg, up, down).astype(np.float32) if sr != 16000 else seg
            segs, _ = model.transcribe(seg_16k, language=tgt_iso2, beam_size=5, vad_filter=False)
            heard = " ".join(s.text.strip() for s in segs).strip()
            expected = " ".join(
                get_line_text(ln, cfg)
                for ln in lines
                if float(ln["end"]) >= a and float(ln["start"]) <= b
            ).strip()
            exp_toks = tokenize(expected)
            hrd_toks = tokenize(heard)
            overlap = round(len(exp_toks & hrd_toks) / max(1, len(exp_toks)), 2) if exp_toks else None
            spot_checks.append(
                {
                    "title": title,
                    "start": a,
                    "end": b,
                    "heard": heard,
                    "expected": expected[:240],
                    "token_overlap": overlap,
                }
            )

    hl_out = ""
    if audio is not None and not args.skip_highlights:
        total_dur = float(audio.shape[0]) / float(sr)
        cfg_hl = vcfg.get("highlight_windows") or []
        hl_wins = [[float(w[0]), float(w[1])] for w in cfg_hl] if cfg_hl else auto_clusters(lines, total_dur, max_items=6, max_total_s=90.0)
        if hl_wins:
            gap = np.zeros((int(0.5 * sr), 2), dtype=np.float32)
            parts = []
            for i, (a, b) in enumerate(hl_wins):
                sl = audio[max(0, int(a * sr)) : min(len(audio), int(b * sr))]
                if len(sl) == 0:
                    continue
                if parts:
                    parts.append(gap)
                parts.append(sl)
            if parts:
                reel = np.concatenate(parts, axis=0)
                tmp_wav = str(Path(highlight_mp3).with_suffix(".tmp.wav"))
                Path(highlight_mp3).parent.mkdir(parents=True, exist_ok=True)
                sf.write(tmp_wav, reel, sr, subtype="PCM_16")
                try:
                    subprocess.run(
                        ["ffmpeg", "-y", "-loglevel", "error", "-i", tmp_wav, "-b:a", "128k", highlight_mp3],
                        check=True,
                    )
                finally:
                    if os.path.exists(tmp_wav):
                        os.remove(tmp_wav)
                hl_out = highlight_mp3

    status = "PASS" if not warnings else "WARN"
    report = {
        "status": status,
        "warnings": warnings,
        "checks": {
            "orig_probe": orig_probe,
            "dub_probe": dub_probe,
            "dur_diff_s": dur_diff_s,
            "orig_volume": orig_vol,
            "dub_volume": dub_vol,
            "rms_diff_db": rms_diff_db,
            "total_lines": len(lines),
            "overflow_ids": overflow_ids,
            "heavy_rb_ids": heavy_rb_ids,
        },
        "spot_checks": spot_checks,
        "highlight_mp3": hl_out,
    }
    save_json_atomic(out_json, report)

    if args.compact:
        print(
            json.dumps(
                {
                    "status": status,
                    "dur_s": dub_probe["duration_s"],
                    "dur_diff_s": dur_diff_s,
                    "mean_db": dub_vol.get("mean_volume_db"),
                    "max_db": dub_vol.get("max_volume_db"),
                    "warnings": warnings,
                    "spot_checks": len(spot_checks),
                    "report": out_json,
                },
                ensure_ascii=False,
            )
        )
    else:
        print(f"=== VERIFY STATUS: {status} ===")
        print(f"Dubbed: {dub_probe['duration_s']:.3f}s | {dub_probe['width']}x{dub_probe['height']} | {dub_probe['audio_codec']} {dub_probe['sample_rate']}Hz {dub_probe['channels']}ch")
        print(f"Volume: mean={dub_vol.get('mean_volume_db')} dB | max={dub_vol.get('max_volume_db')} dB | rms_diff={rms_diff_db} dB")
        print(f"Script audit: lines={len(lines)} | overflow={overflow_ids} | heavy_rb={heavy_rb_ids}")
        for sc in spot_checks:
            print(f"  [{sc['title']}] overlap={sc['token_overlap']} | heard: {sc['heard']}")
        if warnings:
            print("Warnings:")
            for w in warnings:
                print(f"  - {w}")
        if hl_out:
            print(f"Highlight MP3: {hl_out}")
        print(f"Saved report: {out_json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
