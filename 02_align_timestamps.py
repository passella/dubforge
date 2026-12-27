#!/usr/bin/env python3
"""Offline-first Whisper word-level transcription/alignment with acoustic speaker
and emotion auto-tagging, draft script JSON export, and compact TSV export."""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from math import gcd
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

from dub_config import (
    configure_offline_env,
    lang_to_iso2,
    load_config,
    load_windows_fallback,
    save_json_atomic,
)


def fmt_ts(sec: float) -> str:
    m, s = divmod(max(0.0, sec), 60.0)
    return f"{int(m):02d}:{s:05.2f}"


def sanitize_tsv_field(text: str) -> str:
    return (text or "").replace("\t", " ").replace("\r", " ").replace("\n", " ").strip()


def compute_active_rms_db(seg: np.ndarray, sr: int, floor_db: float = -45.0) -> float:
    if len(seg) == 0:
        return -50.0
    frame = max(1, int(0.020 * sr))
    n = len(seg) // frame
    if n < 1:
        return float(20.0 * np.log10(np.sqrt(np.mean(seg**2) + 1e-12)))
    frames = seg[: n * frame].reshape(n, frame)
    f_rms = np.sqrt(np.mean(frames**2, axis=1) + 1e-12)
    f_db = 20.0 * np.log10(f_rms)
    keep = f_rms[f_db > floor_db]
    rms = np.sqrt(np.mean(keep**2) + 1e-12) if len(keep) else np.sqrt(np.mean(seg**2) + 1e-12)
    return float(20.0 * np.log10(rms))


def measure_acoustic_features(seg: np.ndarray, sr: int) -> dict:
    import parselmouth

    rms_db = compute_active_rms_db(seg, sr)
    median_f0 = None
    if len(seg) >= int(0.08 * sr):
        try:
            snd = parselmouth.Sound(seg.astype(np.float64), sampling_frequency=float(sr))
            pitch = snd.to_pitch(0.0, 65.0, 550.0)
            val = parselmouth.praat.call(pitch, "Get quantile", 0, 0, 0.5, "Hertz")
            if val is not None and not math.isnan(val) and val > 0:
                median_f0 = float(val)
        except Exception:
            median_f0 = None

    # Spectral high-band ratio (>3800 Hz vs 300-3400 Hz) to flag narrowband radio/phone speech.
    high_ratio = 1.0
    if len(seg) >= 256:
        win = np.hanning(len(seg)).astype(np.float32)
        spec = np.abs(np.fft.rfft(seg * win)) ** 2
        freqs = np.fft.rfftfreq(len(seg), d=1.0 / float(sr))
        mid_e = float(np.sum(spec[(freqs >= 300.0) & (freqs <= 3400.0)]))
        high_e = float(np.sum(spec[freqs >= 3800.0]))
        if mid_e > 1e-12:
            high_ratio = high_e / mid_e

    return {
        "f0_hz": round(median_f0, 1) if median_f0 is not None else None,
        "rms_db": round(rms_db, 1),
        "high_band_ratio": round(high_ratio, 4),
    }


def auto_tag_segments(segments: list[dict], voc_mono: np.ndarray, sr: int) -> None:
    feats = []
    for seg in segments:
        si = max(0, int(seg["start"] * sr))
        ei = min(len(voc_mono), int(seg["end"] * sr))
        f = measure_acoustic_features(voc_mono[si:ei], sr)
        seg["acoustics"] = f
        feats.append(f)

    rms_vals = [f["rms_db"] for f in feats] if feats else [-20.0]
    med_rms = float(np.median(rms_vals))

    for seg, f in zip(segments, feats):
        f0 = f["f0_hz"]
        narrowband = f["high_band_ratio"] < 0.03
        if narrowband:
            role = "radio_female" if (f0 is not None and f0 >= 165.0) else "radio_male"
        elif f0 is not None and f0 >= 265.0:
            role = "child_girl"
        elif f0 is not None and f0 >= 165.0:
            role = "female_adult"
        else:
            role = "male_adult"

        rms = f["rms_db"]
        if rms > med_rms + 6.0 and rms > -14.0:
            emotion = "shout"
        elif rms < med_rms - 6.0 and rms < -26.0:
            emotion = "quiet"
        else:
            emotion = "normal"

        seg["suggested_role"] = role
        seg["suggested_emotion"] = emotion


def compute_rms_bursts(voc_mono: np.ndarray, sr: int, regions: list) -> dict:
    hop = max(1, int(0.020 * sr))
    summary: dict[str, list] = {}
    for item in regions:
        if isinstance(item, dict):
            name, a, b = str(item["name"]), float(item["start"]), float(item["end"])
        else:
            name, a, b = str(item[0]), float(item[1]), float(item[2])
        si = max(0, int(a * sr))
        ei = min(len(voc_mono), int(b * sr))
        seg = voc_mono[si:ei]
        n_frames = len(seg) // hop
        if n_frames <= 0:
            continue
        frames = seg[: n_frames * hop].reshape(n_frames, hop)
        db = 20.0 * np.log10(np.sqrt(np.mean(frames**2, axis=1)) + 1e-9)
        active = db > -40.0
        bursts = []
        i = 0
        while i < n_frames:
            if active[i]:
                st = i
                while i < n_frames:
                    if active[i]:
                        i += 1
                    elif np.any(active[i : min(n_frames, i + 6)]):
                        i += 1
                    else:
                        break
                en = i
                if (en - st) >= 4:
                    peak = float(np.max(db[st:en]))
                    bursts.append([round(a + st * 0.02, 2), round(a + en * 0.02, 2), round(peak, 1)])
            else:
                i += 1
        summary[name] = bursts
    return summary


def export_draft_json(segments: list[dict], out_path: str, source_lang: str, target_field: str) -> None:
    lines = []
    for i, seg in enumerate(segments, 1):
        lines.append(
            {
                "id": i,
                "start": seg["start"],
                "end": seg["end"],
                "role": seg.get("suggested_role", "male_adult"),
                "emotion": seg.get("suggested_emotion", "normal"),
                "suppress_original": True,
                "source_text": seg["text"],
                target_field: "",
            }
        )
    draft = {
        "source_lang": source_lang,
        "preserve_spans": [],
        "chime_preserve_spans": [],
        "lines": lines,
    }
    save_json_atomic(out_path, draft)


def export_tsv_file(segments: list[dict], out_path: str) -> None:
    p = Path(out_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f, delimiter="\t", lineterminator="\n")
        writer.writerow(["id", "start", "end", "role", "emotion", "source_text", "text"])
        for i, seg in enumerate(segments, 1):
            writer.writerow(
                [
                    i,
                    f"{seg['start']:.3f}",
                    f"{seg['end']:.3f}",
                    seg.get("suggested_role", "male_adult"),
                    seg.get("suggested_emotion", "normal"),
                    sanitize_tsv_field(seg["text"]),
                    "",
                ]
            )


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Transcribe and word-align vocal stems offline with faster-whisper and acoustic speaker auto-tagging."
    )
    parser.add_argument("--config", help="Path to project JSON config.")
    parser.add_argument("--vocals-wav", help="Input separated vocals WAV path.")
    parser.add_argument("--out-json", help="Output Whisper JSON path.")
    parser.add_argument("--windows", help="Dialogue windows: '10-45,60-90' or JSON list.")
    parser.add_argument("--source-lang", help="Source ISO language code or 'auto'.")
    parser.add_argument("--whisper-model", help="Whisper model size/path (default small).")
    parser.add_argument("--device", help="Device (cpu or cuda).")
    parser.add_argument("--compute-type", help="CTranslate2 compute type (default int8).")
    parser.add_argument("--beam-size", type=int, help="Beam size (default 5).")
    parser.add_argument("--rms-regions-json", help="Optional JSON file or literal of [name, start, end] regions.")
    parser.add_argument("--export-draft", help="Write draft script JSON to this path.")
    parser.add_argument("--export-tsv", help="Write compact editable TSV to this path.")
    parser.add_argument("--no-tag-speakers", action="store_true", help="Skip Praat/spectral acoustic tagging.")
    parser.add_argument("--offline", action="store_true", default=None, help="Force local Whisper cache only.")
    parser.add_argument("--compact", action="store_true", help="Emit single-line JSON summary.")
    args = parser.parse_args()

    cli_overrides: dict = {}
    if args.source_lang:
        cli_overrides["source_lang"] = args.source_lang
    if args.offline is not None:
        cli_overrides["offline"] = args.offline
    path_ov = {}
    if args.vocals_wav:
        path_ov["vocals_wav"] = args.vocals_wav
    if args.out_json:
        path_ov["whisper_json"] = args.out_json
    if path_ov:
        cli_overrides["paths"] = path_ov
    w_ov = {}
    if args.whisper_model:
        w_ov["model"] = args.whisper_model
    if args.device:
        w_ov["device"] = args.device
    if args.compute_type:
        w_ov["compute_type"] = args.compute_type
    if args.beam_size is not None:
        w_ov["beam_size"] = args.beam_size
    if w_ov:
        cli_overrides["whisper"] = w_ov

    cfg = load_config(args.config, cli_overrides)
    offline = bool(cfg.get("offline", True))
    configure_offline_env(offline)

    vocals_wav = cfg["paths"]["vocals_wav"]
    out_json = cfg["paths"]["whisper_json"]
    wcfg = cfg["whisper"]
    src_lang = lang_to_iso2(cfg.get("source_lang", "auto"))

    voc, sr = sf.read(vocals_wav, dtype="float32", always_2d=True)
    voc_mono = voc.mean(axis=1)
    duration_s = float(len(voc_mono)) / float(sr)

    windows = load_windows_fallback(args.windows, cfg, total_duration_s=duration_s)
    if not windows:
        windows = [[0.0, round(duration_s, 3)]]

    # Lazy import after offline env flags are set.
    from faster_whisper import WhisperModel

    model = WhisperModel(
        str(wcfg["model"]),
        device=str(wcfg["device"]),
        compute_type=str(wcfg["compute_type"]),
        local_files_only=offline,
    )

    g = gcd(sr, 16000)
    up, down = 16000 // g, sr // g

    all_segments: list[dict] = []
    all_words: list[dict] = []
    detected_langs: dict[str, float] = {}

    for w_idx, (s_sec, e_sec) in enumerate(windows, 1):
        s_idx = max(0, int(s_sec * sr))
        e_idx = min(len(voc_mono), int(e_sec * sr))
        if e_idx - s_idx < int(0.1 * sr):
            continue
        slice_mono = voc_mono[s_idx:e_idx]
        slice_16k = resample_poly(slice_mono, up, down).astype(np.float32) if sr != 16000 else slice_mono

        if not args.compact:
            print(f"\n=== WINDOW {w_idx:02d}: {fmt_ts(s_sec)} ({s_sec:.2f}s) -> {fmt_ts(e_sec)} ({e_sec:.2f}s) ===")

        segments, info = model.transcribe(
            slice_16k,
            language=src_lang,
            word_timestamps=True,
            vad_filter=True,
            vad_parameters=dict(
                min_silence_duration_ms=int(wcfg["min_silence_duration_ms"]),
                speech_pad_ms=int(wcfg["speech_pad_ms"]),
            ),
            beam_size=int(wcfg["beam_size"]),
        )
        if getattr(info, "language", None):
            detected_langs[info.language] = max(
                detected_langs.get(info.language, 0.0), float(getattr(info, "language_probability", 0.0))
            )

        for seg in segments:
            text = seg.text.strip()
            if not text:
                continue
            abs_s = float(s_sec) + float(seg.start)
            abs_e = float(s_sec) + float(seg.end)
            words = []
            if seg.words:
                for w in seg.words:
                    ws = round(float(s_sec) + float(w.start), 3)
                    we = round(float(s_sec) + float(w.end), 3)
                    w_obj = {
                        "word": w.word,
                        "start": ws,
                        "end": we,
                        "prob": round(float(w.probability), 3),
                    }
                    words.append(w_obj)
                    all_words.append(w_obj)
            seg_obj = {
                "window": w_idx,
                "start": round(abs_s, 3),
                "end": round(abs_e, 3),
                "text": text,
                "words": words,
            }
            all_segments.append(seg_obj)
            if not args.compact:
                print(f"  [{fmt_ts(abs_s)} -> {fmt_ts(abs_e)}] {text}")

    if not args.no_tag_speakers and all_segments:
        auto_tag_segments(all_segments, voc_mono, sr)

    rms_regions = list(cfg.get("rms_regions") or [])
    if args.rms_regions_json:
        rr = args.rms_regions_json.strip()
        if rr.startswith("["):
            rms_regions = json.loads(rr)
        elif Path(rr).is_file():
            with open(rr, "r", encoding="utf-8") as f:
                rms_regions = json.load(f)
    rms_summary = compute_rms_bursts(voc_mono, sr, rms_regions) if rms_regions else {}

    best_lang = src_lang or (max(detected_langs, key=detected_langs.get) if detected_langs else "en")
    payload = {
        "detected_language": best_lang,
        "language_probabilities": {k: round(v, 3) for k, v in detected_langs.items()},
        "segments": all_segments,
        "words": all_words,
        "rms_bursts": rms_summary,
    }
    save_json_atomic(out_json, payload)

    draft_path = args.export_draft
    script_path = Path(cfg["paths"]["script_json"])
    if not draft_path and not script_path.is_file():
        draft_path = cfg["paths"]["draft_script_json"]
    if draft_path:
        export_draft_json(all_segments, draft_path, best_lang, cfg.get("text_field", "text"))

    if args.export_tsv:
        export_tsv_file(all_segments, args.export_tsv)

    if args.compact:
        print(
            json.dumps(
                {
                    "status": "OK",
                    "detected_language": best_lang,
                    "segments": len(all_segments),
                    "words": len(all_words),
                    "whisper_json": out_json,
                    "draft_json": draft_path or "",
                    "tsv": args.export_tsv or "",
                },
                ensure_ascii=False,
            )
        )
    else:
        print(f"\nSaved {out_json} ({len(all_segments)} segments, {len(all_words)} words, lang={best_lang}).")
        if draft_path:
            print(f"Exported draft script: {draft_path}")
        if args.export_tsv:
            print(f"Exported TSV: {args.export_tsv}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
