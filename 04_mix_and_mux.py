#!/usr/bin/env python3
"""Mix dubbed dialogue clips onto the separated M&E bed with smooth vocal suppression,
contextual ducking, RMS matching, unity-at-center stereo pan, soft limiter, SRT export,
and lossless video remuxing."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf
from scipy.ndimage import maximum_filter1d, uniform_filter1d
from scipy.signal import oaconvolve

from dub_config import get_line_text, load_config, resolve_role


def db_to_lin(db: float) -> float:
    return 10.0 ** (db / 20.0)


def active_rms_db(x: np.ndarray, sr: int, floor_db: float = -45.0) -> float:
    if len(x) == 0:
        return -40.0
    mono = x.mean(axis=1) if x.ndim == 2 else x
    frame = max(1, int(0.020 * sr))
    n = len(mono) // frame
    if n < 1:
        rms = float(np.sqrt(np.mean(mono**2) + 1e-12))
        return float(20.0 * np.log10(rms))
    frames = mono[: n * frame].reshape(n, frame)
    f_rms = np.sqrt(np.mean(frames**2, axis=1) + 1e-12)
    f_db = 20.0 * np.log10(f_rms)
    keep = f_rms[f_db > floor_db]
    rms = float(np.sqrt(np.mean(keep**2) + 1e-12)) if len(keep) else float(np.sqrt(np.mean(mono**2) + 1e-12))
    return float(20.0 * np.log10(rms))


def smooth_envelope_hann(mask: np.ndarray, sr: int, win_ms: float = 80.0) -> np.ndarray:
    k = max(3, int(win_ms * sr / 1000.0))
    if k % 2 == 0:
        k += 1
    win = np.hanning(k).astype(np.float32)
    win /= win.sum()
    out = oaconvolve(mask.astype(np.float32), win, mode="same")
    return np.clip(out, 0.0, 1.0)


def lookahead_soft_limiter(stereo: np.ndarray, sr: int, ceiling_db: float = -1.0) -> np.ndarray:
    ceiling = db_to_lin(ceiling_db)
    peak_curve = np.max(np.abs(stereo), axis=1).astype(np.float32)
    la = max(1, int(0.005 * sr))
    peak_env = maximum_filter1d(peak_curve, size=la * 2 + 1)
    gain = np.minimum(1.0, ceiling / np.maximum(peak_env, 1e-9))
    rel = max(1, int(0.060 * sr))
    gain_s = uniform_filter1d(gain, size=rel)
    gain_final = np.minimum(gain, gain_s)
    out = stereo * gain_final[:, None]
    max_after = float(np.max(np.abs(out)))
    if max_after > ceiling:
        out *= ceiling / max_after
    return out


def fmt_srt_time(sec: float) -> str:
    ms = int(round(max(0.0, sec) * 1000))
    h, ms = divmod(ms, 3600000)
    m, ms = divmod(ms, 60000)
    s, ms = divmod(ms, 1000)
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


def write_srt(lines: list[dict[str, Any]], out_path: str, cfg: dict[str, Any]) -> None:
    ordered = sorted(lines, key=lambda x: float(x["start"]))
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        for i, ln in enumerate(ordered, 1):
            dur = float(ln.get("clip", {}).get("duration", float(ln["end"]) - float(ln["start"])))
            t0 = float(ln["start"])
            t1 = max(float(ln["end"]), t0 + dur)
            role_cfg = resolve_role(str(ln.get("role", "male_adult")), cfg)
            prefix = str(role_cfg.get("srt_prefix", ""))
            txt = get_line_text(ln, cfg)
            f.write(f"{i}\n{fmt_srt_time(t0)} --> {fmt_srt_time(t1)}\n{prefix}{txt}\n\n")


def merge_spans(*span_lists: list) -> list[tuple[float, float]]:
    out: list[tuple[float, float]] = []
    for lst in span_lists:
        for item in lst or []:
            a, b = float(item[0]), float(item[1])
            if b > a:
                out.append((a, b))
    return out


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Mix dubbed clips onto M&E stem, export SRT, and remux lossless video MP4."
    )
    parser.add_argument("--config", help="Path to project JSON config.")
    parser.add_argument("--orig-wav", help="Original stereo WAV path.")
    parser.add_argument("--vocals-wav", help="Separated vocals WAV path.")
    parser.add_argument("--no-vocals-wav", help="Separated M&E WAV path.")
    parser.add_argument("--synth-json", help="Synthesized script metadata JSON.")
    parser.add_argument("--master-wav", help="Output mastered WAV path.")
    parser.add_argument("--srt", help="Output SRT subtitle path.")
    parser.add_argument("--input-video", help="Input video file to remux.")
    parser.add_argument("--output-video", help="Output dubbed video path.")
    parser.add_argument("--keep-original-audio", action="store_true", default=None, help="Keep original audio as secondary track.")
    parser.add_argument("--skip-mux", action="store_true", help="Write master WAV and SRT only.")
    parser.add_argument("--compact", action="store_true", help="Emit single-line JSON summary.")
    args = parser.parse_args()

    cli_overrides: dict[str, Any] = {}
    if args.input_video:
        cli_overrides["input_video"] = args.input_video
    if args.output_video:
        cli_overrides["output_video"] = args.output_video
    path_ov = {}
    if args.orig_wav:
        path_ov["orig_wav"] = args.orig_wav
    if args.vocals_wav:
        path_ov["vocals_wav"] = args.vocals_wav
    if args.no_vocals_wav:
        path_ov["no_vocals_wav"] = args.no_vocals_wav
    if args.synth_json:
        path_ov["synth_json"] = args.synth_json
    if args.master_wav:
        path_ov["master_wav"] = args.master_wav
    if args.srt:
        path_ov["srt_path"] = args.srt
    if path_ov:
        cli_overrides["paths"] = path_ov
    if args.keep_original_audio is not None:
        cli_overrides["mix"] = {"keep_original_audio": args.keep_original_audio}

    cfg = load_config(args.config, cli_overrides)
    mix_cfg = cfg["mix"]

    orig_wav = cfg["paths"]["orig_wav"]
    voc_wav = cfg["paths"]["vocals_wav"]
    nv_wav = cfg["paths"]["no_vocals_wav"]
    synth_json = cfg["paths"]["synth_json"]
    master_wav = cfg["paths"]["master_wav"]
    srt_path = cfg["paths"]["srt_path"]
    input_video = cfg.get("input_video", "")
    output_video = cfg.get("output_video", "")

    orig, sr = sf.read(orig_wav, dtype="float32", always_2d=True)
    voc, sr_v = sf.read(voc_wav, dtype="float32", always_2d=True)
    no_voc, sr_nv = sf.read(nv_wav, dtype="float32", always_2d=True)
    if not (sr == sr_v == sr_nv and orig.shape == voc.shape == no_voc.shape):
        print(
            f"ERROR: Stem shape/SR mismatch orig={orig.shape}@{sr} voc={voc.shape}@{sr_v} nv={no_voc.shape}@{sr_nv}",
            file=sys.stderr,
        )
        return 1
    n_samples = orig.shape[0]

    with open(synth_json, "r", encoding="utf-8") as f:
        script_data = json.load(f)
    lines = script_data.get("lines", [])

    preserve_spans = merge_spans(cfg.get("preserve_spans"), script_data.get("preserve_spans"))
    chime_spans = merge_spans(cfg.get("chime_preserve_spans"), script_data.get("chime_preserve_spans"))
    suppress_spans = merge_spans(
        cfg.get("continuous_suppress_spans"), script_data.get("continuous_suppress_spans")
    )

    mask_pad_s = float(mix_cfg["mask_pad_s"])
    mask_smooth_ms = float(mix_cfg["mask_smooth_ms"])
    raw_mask = np.zeros(n_samples, dtype=np.float32)

    for a, b in suppress_spans:
        raw_mask[max(0, int(a * sr)) : min(n_samples, int(b * sr))] = 1.0

    for ln in lines:
        if not ln.get("suppress_original", True):
            continue
        s_sec = float(ln["start"]) - mask_pad_s
        e_sec = float(ln["end"]) + mask_pad_s
        clip_dur = float(ln.get("clip", {}).get("duration", 0.0))
        e_sec = max(e_sec, float(ln["start"]) + clip_dur + 0.04)
        mask_hard_end = ln.get("mask_hard_end", ln.get("hard_end"))
        if mask_hard_end is not None:
            e_sec = min(e_sec, float(mask_hard_end))
        if e_sec > s_sec:
            raw_mask[max(0, int(s_sec * sr)) : min(n_samples, int(e_sec * sr))] = 1.0

    for a, b in preserve_spans + chime_spans:
        raw_mask[max(0, int(a * sr)) : min(n_samples, int(b * sr))] = 0.0

    mask = smooth_envelope_hann(raw_mask, sr, win_ms=mask_smooth_ms)
    base = orig * (1.0 - mask[:, None]) + no_voc * mask[:, None]

    # Contextual bed ducking on roles where duck_bed=True and local bed exceeds threshold.
    duck_mask = np.zeros(n_samples, dtype=np.float32)
    thresh_lin = db_to_lin(float(mix_cfg["duck_threshold_db"]))
    for ln in lines:
        role_cfg = resolve_role(str(ln.get("role", "male_adult")), cfg)
        if not role_cfg.get("duck_bed", True):
            continue
        dur = max(float(ln["end"]) - float(ln["start"]), float(ln.get("clip", {}).get("duration", 0.0)))
        si = max(0, int((float(ln["start"]) - 0.05) * sr))
        ei = min(n_samples, int((float(ln["start"]) + dur + 0.05) * sr))
        if ei <= si:
            continue
        seg_rms = float(np.sqrt(np.mean(base[si:ei] ** 2) + 1e-12))
        if seg_rms > thresh_lin:
            duck_mask[si:ei] = 1.0
    duck_env = smooth_envelope_hann(duck_mask, sr, win_ms=float(mix_cfg["duck_smooth_ms"]))
    duck_lin = db_to_lin(float(mix_cfg["duck_db"]))
    duck_gain = 1.0 - duck_env * (1.0 - duck_lin)
    base *= duck_gain[:, None]

    shout_bounds = mix_cfg["shout_rms_bounds"]
    max_boost_lin = db_to_lin(float(mix_cfg["max_clip_boost_db"]))
    dub_bus = np.zeros((n_samples, 2), dtype=np.float32)

    for ln in lines:
        clip_info = ln.get("clip")
        if not clip_info or not clip_info.get("wav"):
            print(f"ERROR: Line #{ln['id']} missing synthesized clip metadata.", file=sys.stderr)
            return 1
        lid = int(ln["id"])
        role = str(ln.get("role", "male_adult"))
        emotion = str(ln.get("emotion", "normal"))
        role_cfg = resolve_role(role, cfg)

        clip, csr = sf.read(clip_info["wav"], dtype="float32")
        if int(csr) != sr:
            print(f"ERROR: Clip SR mismatch on #{lid}: {csr} != {sr}", file=sys.stderr)
            return 1

        si_ref = max(0, int(float(ln["start"]) * sr))
        ei_ref = min(n_samples, int(float(ln["end"]) * sr))
        orig_db = active_rms_db(voc[si_ref:ei_ref], sr, floor_db=-45.0)

        if emotion == "shout":
            lo_db, hi_db = float(shout_bounds[0]), float(shout_bounds[1])
        else:
            rb = role_cfg.get("rms_bounds", [-22.0, -12.0])
            lo_db, hi_db = float(rb[0]), float(rb[1])

        target_db = float(np.clip(orig_db, lo_db, hi_db))
        if emotion == "quiet":
            target_db = min(target_db, lo_db + 4.5)
        if ln.get("min_db") is not None:
            target_db = max(target_db, float(ln["min_db"]))
        if ln.get("max_db") is not None:
            target_db = min(target_db, float(ln["max_db"]))
        if ln.get("gain_offset_db") is not None:
            target_db += float(ln["gain_offset_db"])

        clip_db = active_rms_db(clip, sr, floor_db=-45.0)
        gain = min(db_to_lin(target_db - clip_db), max_boost_lin)
        scaled = (clip * gain).astype(np.float32)

        fade_in_s = float(ln.get("fade_in_s") or 0.0)
        if fade_in_s > 0.0:
            fl = min(int(fade_in_s * sr), len(scaled) // 2)
            if fl > 0:
                scaled[:fl] *= np.linspace(0.0, 1.0, fl, dtype=np.float32)

        fade_out_s = float(ln.get("fade_out_s") or 0.0)
        if fade_out_s > 0.0:
            fl = min(int(fade_out_s * sr), len(scaled) // 2)
            if fl > 0:
                scaled[-fl:] *= np.linspace(1.0, 0.0, fl, dtype=np.float32)

        # Constant-power pan normalized to unity at center (pan=0 -> L=1.0, R=1.0).
        pan = float(np.clip(float(role_cfg.get("pan", 0.0)), -1.0, 1.0))
        angle = (pan + 1.0) * (np.pi / 4.0)
        l_gain = float(np.cos(angle) * np.sqrt(2.0))
        r_gain = float(np.sin(angle) * np.sqrt(2.0))

        start_idx = max(0, int(round(float(ln["start"]) * sr)))
        end_idx = min(n_samples, start_idx + len(scaled))
        use_len = end_idx - start_idx
        if use_len > 0:
            dub_bus[start_idx:end_idx, 0] += scaled[:use_len] * l_gain
            dub_bus[start_idx:end_idx, 1] += scaled[:use_len] * r_gain

        if not args.compact:
            print(
                f"  #{lid:02d} [{role:13s}] orig_db={orig_db:5.1f} target={target_db:5.1f} "
                f"clip_db={clip_db:5.1f} gain={20*np.log10(gain+1e-9):+5.1f} dB pan={pan:+.2f}"
            )

    ceiling_db = float(mix_cfg["limiter_ceiling_db"])
    mix = base + dub_bus
    peak_before = float(np.max(np.abs(mix)))
    mix = lookahead_soft_limiter(mix, sr, ceiling_db=ceiling_db)
    peak_after = float(np.max(np.abs(mix)))
    orig_rms = float(20.0 * np.log10(np.sqrt(np.mean(orig**2) + 1e-12)))
    mix_rms = float(20.0 * np.log10(np.sqrt(np.mean(mix**2) + 1e-12)))

    Path(master_wav).parent.mkdir(parents=True, exist_ok=True)
    sf.write(master_wav, mix.astype(np.float32), sr, subtype="PCM_16")
    write_srt(lines, srt_path, cfg)

    muxed = False
    if not args.skip_mux:
        if not input_video or not Path(input_video).is_file():
            print(f"ERROR: Input video not found for muxing: {input_video}", file=sys.stderr)
            return 1
        Path(output_video).parent.mkdir(parents=True, exist_ok=True)
        iso3 = str(cfg.get("target_lang_iso3", "por"))
        title = str(cfg.get("audio_track_title", "Dubbed"))
        bitrate = str(mix_cfg.get("audio_bitrate", "192k"))
        keep_orig = bool(mix_cfg.get("keep_original_audio", False))

        cmd = [
            "ffmpeg",
            "-y",
            "-loglevel",
            "warning",
            "-i",
            input_video,
            "-i",
            master_wav,
            "-map",
            "0:v:0",
            "-map",
            "1:a:0",
        ]
        if keep_orig:
            cmd.extend(["-map", "0:a:0"])
        cmd.extend(
            [
                "-c:v",
                "copy",
                "-c:a:0",
                "aac",
                "-b:a:0",
                bitrate,
                "-ar",
                str(sr),
                "-ac",
                "2",
                "-metadata:s:a:0",
                f"language={iso3}",
                "-metadata:s:a:0",
                f"title={title}",
            ]
        )
        if keep_orig:
            cmd.extend(
                [
                    "-c:a:1",
                    "copy",
                    "-metadata:s:a:1",
                    "title=Original",
                    "-disposition:a:0",
                    "default",
                    "-disposition:a:1",
                    "0",
                ]
            )
        cmd.extend(["-movflags", "+faststart", output_video])
        subprocess.run(cmd, check=True)
        muxed = True

    summary = {
        "status": "OK",
        "lines_mixed": len(lines),
        "peak_before_db": round(float(20.0 * np.log10(peak_before + 1e-9)), 2),
        "peak_after_db": round(float(20.0 * np.log10(peak_after + 1e-9)), 2),
        "orig_rms_db": round(orig_rms, 2),
        "mix_rms_db": round(mix_rms, 2),
        "rms_diff_db": round(mix_rms - orig_rms, 2),
        "master_wav": master_wav,
        "srt": srt_path,
        "output_video": output_video if muxed else "",
    }
    if args.compact:
        print(json.dumps(summary, ensure_ascii=False))
    else:
        print(
            f"Peak before limiter: {summary['peak_before_db']:.2f} dBFS | after: {summary['peak_after_db']:.2f} dBFS"
        )
        print(
            f"Overall RMS: orig={summary['orig_rms_db']:.2f} dBFS | dubbed={summary['mix_rms_db']:.2f} dBFS "
            f"(diff={summary['rms_diff_db']:+.2f} dB)"
        )
        print(f"Master WAV: {master_wav} | SRT: {srt_path}")
        if muxed:
            print(f"Output MP4: {output_video}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
