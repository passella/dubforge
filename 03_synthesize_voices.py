#!/usr/bin/env python3
"""Multi-engine TTS synthesis (Kokoro ONNX offline, Piper offline, Edge online)
with SHA-256 raw disk cache, Praat shaping, declarative EQ, rubberband fitting,
and partial regeneration (--only-ids / --only-roles)."""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import io
import json
import math
import os
import subprocess
import sys
import wave
from math import gcd
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf
from scipy import signal
from scipy.signal import resample_poly

from dub_config import (
    configure_offline_env,
    get_line_text,
    lang_to_espeak,
    load_config,
    parse_rate_percent,
    rate_percent_to_speed,
    resolve_role,
    save_json_atomic,
)

_KOKORO_CACHE: dict[tuple[str, str], Any] = {}
_PIPER_CACHE: dict[str, Any] = {}


def get_effective_profile(
    role_name: str, emotion: str, cfg: dict[str, Any], rate_override: str | None = None
) -> dict[str, Any]:
    p = resolve_role(role_name, cfg)
    overrides = p.get("emotion_overrides") or {}
    em_ov = overrides.get(emotion)
    rate_set_by_override = False
    if isinstance(em_ov, dict):
        for k, v in em_ov.items():
            p[k] = v
            if k == "tts_rate":
                rate_set_by_override = True

    if not rate_set_by_override:
        base_r = parse_rate_percent(p.get("tts_rate", "+0%"))
        if emotion == "urgent":
            p["tts_rate"] = f"{base_r + 6:+d}%"
        elif emotion == "quiet":
            p["tts_rate"] = f"{base_r - 4:+d}%"

    if rate_override is not None:
        p["tts_rate"] = rate_override
    return p


def choose_engine(requested: str, cfg: dict[str, Any], offline: bool) -> str:
    req = (requested or "auto").strip().lower()
    if req != "auto":
        if offline and req == "edge":
            raise RuntimeError(
                "Engine 'edge' requires internet access and cannot run with --offline. "
                "Use --engine kokoro, --engine piper, or --engine auto."
            )
        return req

    tts = cfg.get("tts", {})
    kokoro_ok = Path(tts.get("kokoro_model", "")).is_file() and Path(tts.get("kokoro_voices", "")).is_file()
    piper_dir = Path(tts.get("piper_dir", ""))
    piper_ok = piper_dir.is_dir() and any(piper_dir.glob("*.onnx"))

    if offline:
        if kokoro_ok:
            return "kokoro"
        if piper_ok:
            return "piper"
        raise RuntimeError(
            "No offline TTS models found locally. Run: dub_pipeline cache-models --all"
        )
    if kokoro_ok:
        return "kokoro"
    if piper_ok:
        return "piper"
    return "edge"


def resample_mono(y: np.ndarray, src_sr: int, dst_sr: int) -> np.ndarray:
    y = np.asarray(y, dtype=np.float32)
    if y.ndim > 1:
        y = y.mean(axis=1)
    if src_sr == dst_sr:
        return y
    g = gcd(src_sr, dst_sr)
    return resample_poly(y, dst_sr // g, src_sr // g).astype(np.float32)


def make_cache_key(
    engine: str, voice: str, lang: str, text: str, rate_str: str, pitch_str: str, target_sr: int
) -> str:
    payload = {
        "engine": engine,
        "voice": voice,
        "lang": lang,
        "text": text,
        "rate": rate_str,
        "pitch": pitch_str if engine == "edge" else "",
        "sr": target_sr,
    }
    raw = json.dumps(payload, ensure_ascii=False, sort_keys=True).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()[:24]


def _get_kokoro(model_path: str, voices_path: str):
    key = (model_path, voices_path)
    if key not in _KOKORO_CACHE:
        from kokoro_onnx import Kokoro

        _KOKORO_CACHE[key] = Kokoro(model_path, voices_path)
    return _KOKORO_CACHE[key]


def _get_piper(voice_name: str, piper_dir: str):
    pdir = Path(piper_dir)
    if voice_name.endswith(".onnx"):
        onnx_path = Path(voice_name) if Path(voice_name).is_absolute() else (pdir / voice_name)
    else:
        onnx_path = pdir / f"{voice_name}.onnx"
    if not onnx_path.is_file():
        candidates = sorted(pdir.glob("*.onnx"))
        if not candidates:
            raise FileNotFoundError(
                f"Piper voice '{voice_name}' not found in {pdir}. "
                f"Run: dub_pipeline cache-models --piper {voice_name}"
            )
        onnx_path = candidates[0]
    key = str(onnx_path)
    if key not in _PIPER_CACHE:
        from piper_tts.voice import PiperVoice

        cfg_path = onnx_path.with_suffix(".onnx.json")
        _PIPER_CACHE[key] = PiperVoice.load(
            onnx_path,
            config_path=cfg_path if cfg_path.is_file() else None,
            use_cuda=False,
        )
    return _PIPER_CACHE[key], onnx_path.stem


def synth_kokoro(
    text: str, voice: str, rate_str: str, target_lang: str, target_sr: int, cfg: dict[str, Any]
) -> np.ndarray:
    tts = cfg["tts"]
    kokoro = _get_kokoro(tts["kokoro_model"], tts["kokoro_voices"])
    speed = rate_percent_to_speed(rate_str)
    lang_code = lang_to_espeak(target_lang)
    avail = set(kokoro.get_voices()) if hasattr(kokoro, "get_voices") else set()
    use_voice = voice
    if avail and use_voice not in avail:
        prefix = lang_code.split("-", 1)[0][:1]
        fallbacks = [v for v in sorted(avail) if v.startswith(f"{prefix}m_") or v.startswith(f"{prefix}f_")]
        use_voice = fallbacks[0] if fallbacks else sorted(avail)[0]
    wav, sr = kokoro.create(text, voice=use_voice, speed=speed, lang=lang_code)
    return resample_mono(wav, int(sr), target_sr)


def synth_piper(
    text: str, voice: str, rate_str: str, target_sr: int, cfg: dict[str, Any]
) -> np.ndarray:
    from piper_tts.config import SynthesisConfig

    tts = cfg["tts"]
    pv, _ = _get_piper(voice, tts["piper_dir"])
    speed = rate_percent_to_speed(rate_str)
    length_scale = 1.0 / max(0.5, speed)
    syn_cfg = SynthesisConfig(length_scale=length_scale)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        pv.synthesize_wav(text, wf, syn_config=syn_cfg)
    buf.seek(0)
    wav, sr = sf.read(buf, dtype="float32")
    return resample_mono(wav, int(sr), target_sr)


async def synth_edge(
    text: str, voice: str, rate_str: str, pitch_str: str, target_sr: int, tmp_prefix: str, retries: int = 3
) -> np.ndarray:
    import edge_tts

    raw_mp3 = f"{tmp_prefix}_raw.mp3"
    raw_wav = f"{tmp_prefix}_raw.wav"
    last_err = None
    try:
        for attempt in range(1, retries + 1):
            try:
                comm = edge_tts.Communicate(text=text, voice=voice, rate=rate_str, pitch=pitch_str)
                await comm.save(raw_mp3)
                if os.path.exists(raw_mp3) and os.path.getsize(raw_mp3) > 200:
                    break
                last_err = RuntimeError("Empty MP3 produced by edge-tts")
            except Exception as exc:
                last_err = exc
                await asyncio.sleep(1.5 * attempt)
        else:
            raise RuntimeError(f"edge-tts failed after {retries} retries: {last_err}")

        subprocess.run(
            [
                "ffmpeg",
                "-y",
                "-loglevel",
                "error",
                "-i",
                raw_mp3,
                "-ac",
                "1",
                "-ar",
                str(target_sr),
                "-c:a",
                "pcm_f32le",
                raw_wav,
            ],
            check=True,
        )
        y, _ = sf.read(raw_wav, dtype="float32")
        return y.astype(np.float32)
    finally:
        for p in (raw_mp3, raw_wav):
            if os.path.exists(p):
                os.remove(p)


def select_voice(prof: dict[str, Any], engine: str) -> str:
    if engine == "kokoro":
        return str(prof.get("kokoro_voice") or "pm_alex")
    if engine == "piper":
        return str(prof.get("piper_voice") or "pt_BR-faber-medium")
    return str(prof.get("edge_voice") or "pt-BR-AntonioNeural")


async def synthesize_raw_cached(
    engine: str,
    text: str,
    prof: dict[str, Any],
    rate_str: str,
    target_lang: str,
    target_sr: int,
    cfg: dict[str, Any],
    cache_dir: Path,
    use_cache: bool,
    tmp_prefix: str,
    onnx_lock: asyncio.Lock,
) -> tuple[np.ndarray, bool]:
    voice = select_voice(prof, engine)
    pitch_str = str(prof.get("tts_pitch", "+0Hz"))
    ckey = make_cache_key(engine, voice, target_lang, text, rate_str, pitch_str, target_sr)
    cache_wav = cache_dir / f"{ckey}.wav"

    if use_cache and cache_wav.is_file() and cache_wav.stat().st_size > 100:
        y, sr = sf.read(cache_wav, dtype="float32")
        if int(sr) == target_sr:
            return y.astype(np.float32), True

    if engine == "kokoro":
        async with onnx_lock:
            y = await asyncio.to_thread(synth_kokoro, text, voice, rate_str, target_lang, target_sr, cfg)
    elif engine == "piper":
        async with onnx_lock:
            y = await asyncio.to_thread(synth_piper, text, voice, rate_str, target_sr, cfg)
    elif engine == "edge":
        y = await synth_edge(text, voice, rate_str, pitch_str, target_sr, tmp_prefix)
    else:
        raise ValueError(f"Unsupported TTS engine: {engine}")

    if use_cache:
        cache_dir.mkdir(parents=True, exist_ok=True)
        sf.write(cache_wav, y.astype(np.float32), target_sr, subtype="FLOAT")
    return y.astype(np.float32), False


def trim_silence(
    y: np.ndarray, sr: int, thresh_db: float = -45.0, pad_ms: float = 15.0, fade_ms: float = 10.0
) -> np.ndarray:
    if len(y) == 0:
        return y
    thresh = 10.0 ** (thresh_db / 20.0)
    idx = np.where(np.abs(y) > thresh)[0]
    if len(idx) == 0:
        return y
    pad = int(pad_ms * sr / 1000.0)
    start = max(0, int(idx[0]) - pad)
    end = min(len(y), int(idx[-1]) + pad)
    out = y[start:end].copy().astype(np.float32)

    fl = min(int(fade_ms * sr / 1000.0), len(out) // 4)
    if fl > 0:
        ramp = np.linspace(0.0, 1.0, fl, dtype=np.float32)
        out[:fl] *= ramp
        out[-fl:] *= ramp[::-1]
    return out


def apply_praat_profile(y: np.ndarray, sr: int, prof: dict[str, Any]) -> np.ndarray:
    if prof.get("skip_praat", False) or len(y) < int(0.05 * sr):
        return y.astype(np.float32)
    import parselmouth

    snd = parselmouth.Sound(y.astype(np.float64), sampling_frequency=float(sr))
    min_p = float(prof.get("min_pitch", 75.0))
    max_p = float(prof.get("max_pitch", 500.0))
    formant = float(prof.get("formant", 1.0))
    pitch_mult = float(prof.get("pitch_mult", 1.0))
    pitch_range = float(prof.get("pitch_range", 1.0))
    default_f0 = float(prof.get("default_f0", 150.0))

    med = float("nan")
    try:
        pitch_obj = snd.to_pitch(0.0, min_p, max_p)
        med = parselmouth.praat.call(pitch_obj, "Get quantile", 0, 0, 0.5, "Hertz")
    except Exception:
        med = float("nan")

    if med is None or math.isnan(med) or med <= 0.0:
        med = default_f0

    new_median = max(65.0, min(480.0, med * pitch_mult))
    try:
        changed = parselmouth.praat.call(
            snd,
            "Change gender",
            min_p,
            max_p,
            formant,
            float(new_median),
            pitch_range,
            1.0,
        )
        out = changed.values[0].astype(np.float32)
    except Exception:
        out = y.astype(np.float32)

    in_rms = float(np.sqrt(np.mean(y**2) + 1e-12))
    out_rms = float(np.sqrt(np.mean(out**2) + 1e-12))
    if out_rms > 1e-6:
        out = out * (in_rms / out_rms)
    return out


def time_compress_rubberband(y: np.ndarray, sr: int, ratio: float, tmp_prefix: str) -> np.ndarray:
    """Use rubberband -t (time ratio < 1.0 shortens duration)."""
    in_wav = f"{tmp_prefix}_rb_in.wav"
    out_wav = f"{tmp_prefix}_rb_out.wav"
    sf.write(in_wav, y, sr, subtype="FLOAT")
    try:
        subprocess.run(
            ["rubberband", "-t", f"{ratio:.4f}", "--formant", "-q", in_wav, out_wav],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        out, _ = sf.read(out_wav, dtype="float32")
        return out.astype(np.float32)
    finally:
        for p in (in_wav, out_wav):
            if os.path.exists(p):
                os.remove(p)


def apply_delay_tap(y: np.ndarray, sr: int, taps: list[list[float]]) -> np.ndarray:
    out = y.copy().astype(np.float32)
    for delay_ms, gain_db in taps:
        d = int(float(delay_ms) * sr / 1000.0)
        if d <= 0 or d >= len(y):
            continue
        g = 10.0 ** (float(gain_db) / 20.0)
        out[d:] += y[:-d] * g
    peak = float(np.max(np.abs(out)))
    if peak > 0.99:
        out *= 0.99 / peak
    return out


def apply_eq(y: np.ndarray, sr: int, eq_cfg: dict[str, Any] | None) -> np.ndarray:
    if not eq_cfg or len(y) < 32:
        return y.astype(np.float32)
    eq_type = str(eq_cfg.get("type", "none")).lower()
    nyq = sr * 0.5
    if eq_type == "none":
        return y.astype(np.float32)
    if eq_type in ("cabin", "clean"):
        hp = min(float(eq_cfg.get("hp_hz", 80.0)), nyq * 0.4)
        lp = min(float(eq_cfg.get("lp_hz", 9500.0)), nyq * 0.95)
        sos_hp = signal.butter(2, hp / nyq, btype="highpass", output="sos")
        sos_lp = signal.butter(2, lp / nyq, btype="lowpass", output="sos")
        y_f = signal.sosfiltfilt(sos_hp, y)
        return signal.sosfiltfilt(sos_lp, y_f).astype(np.float32)
    if eq_type == "bandpass_comp":
        lo, hi = eq_cfg.get("bp_hz", [340.0, 3500.0])
        order = int(eq_cfg.get("order", 4))
        drive = float(eq_cfg.get("drive", 1.5))
        sos = signal.butter(
            order,
            [max(20.0, float(lo)) / nyq, min(nyq * 0.95, float(hi)) / nyq],
            btype="bandpass",
            output="sos",
        )
        y_f = signal.sosfiltfilt(sos, y).astype(np.float32)
        peak = float(np.max(np.abs(y_f))) + 1e-8
        return ((np.tanh(drive * (y_f / peak)) / np.tanh(drive)) * peak).astype(np.float32)
    if eq_type == "bandpass_delay":
        lo, hi = eq_cfg.get("bp_hz", [280.0, 5200.0])
        order = int(eq_cfg.get("order", 4))
        taps = eq_cfg.get("delay_taps", [[18.0, -18.0]])
        sos = signal.butter(
            order,
            [max(20.0, float(lo)) / nyq, min(nyq * 0.95, float(hi)) / nyq],
            btype="bandpass",
            output="sos",
        )
        y_f = signal.sosfiltfilt(sos, y).astype(np.float32)
        if taps:
            y_f = apply_delay_tap(y_f, sr, taps)
        return y_f
    return y.astype(np.float32)


def compute_allowed_dur(lines: list[dict[str, Any]], idx: int, max_slack_s: float = 0.25) -> float:
    cur = lines[idx]
    slot_dur = float(cur["end"]) - float(cur["start"])
    next_start = None
    for j in range(idx + 1, len(lines)):
        nxt = lines[j]
        if float(nxt["start"]) >= float(cur["end"]) - 0.05:
            next_start = float(nxt["start"])
            break
    if next_start is not None:
        gap = max(0.0, next_start - float(cur["end"]) - 0.04)
        slack = min(max_slack_s, gap)
    else:
        slack = max_slack_s

    allowed = slot_dur + slack
    hard_end = cur.get("hard_end")
    if hard_end is not None:
        allowed = min(allowed, max(0.4, float(hard_end) - float(cur["start"])))
    return max(0.35, allowed)


async def process_line(
    line: dict[str, Any],
    allowed_dur: float,
    engine: str,
    cfg: dict[str, Any],
    clips_dir: Path,
    cache_dir: Path,
    use_cache: bool,
    target_sr: int,
    onnx_lock: asyncio.Lock,
    compact: bool,
) -> dict[str, Any]:
    lid = int(line["id"])
    role = str(line.get("role", "male_adult"))
    emotion = str(line.get("emotion", "normal"))
    text = get_line_text(line, cfg)
    rate_hint = line.get("rate_hint")
    target_lang = str(cfg.get("target_lang", "pt-BR"))
    min_rb_ratio = float(cfg["tts"].get("min_rb_ratio", 0.78))

    if not text:
        raise ValueError(f"Line #{lid} has empty target text.")

    prefix = str(clips_dir / f"line_{lid:03d}_{role}")
    final_wav = f"{prefix}.wav"

    prof = get_effective_profile(role, emotion, cfg, rate_hint)
    y, hit = await synthesize_raw_cached(
        engine, text, prof, prof["tts_rate"], target_lang, target_sr, cfg, cache_dir, use_cache, prefix, onnx_lock
    )
    cache_hits = 1 if hit else 0
    y = trim_silence(y, target_sr)
    y = apply_praat_profile(y, target_sr, prof)

    clip_dur = len(y) / float(target_sr)
    used_rate = prof["tts_rate"]
    rb_ratio = 1.0

    if clip_dur > allowed_dur:
        base_rate = parse_rate_percent(prof["tts_rate"])
        if prof.get("prefer_native_speed", False):
            for delta in (8, 15):
                cand_rate = f"{min(25, base_rate + delta):+d}%"
                prof_try = get_effective_profile(role, emotion, cfg, cand_rate)
                y, hit = await synthesize_raw_cached(
                    engine, text, prof_try, cand_rate, target_lang, target_sr, cfg, cache_dir, use_cache, prefix, onnx_lock
                )
                cache_hits += 1 if hit else 0
                y = trim_silence(y, target_sr)
                y = apply_praat_profile(y, target_sr, prof_try)
                used_rate = cand_rate
                if len(y) / float(target_sr) <= allowed_dur:
                    break
            clip_dur_after = len(y) / float(target_sr)
            if clip_dur_after > allowed_dur:
                rb_ratio = max(min_rb_ratio, allowed_dur / clip_dur_after)
                y = time_compress_rubberband(y, target_sr, rb_ratio, prefix)
        else:
            ratio = allowed_dur / clip_dur
            if ratio >= 0.80:
                rb_ratio = max(min_rb_ratio, ratio)
                y = time_compress_rubberband(y, target_sr, rb_ratio, prefix)
            else:
                new_rate = "+25%" if (clip_dur / allowed_dur > 1.45) else "+20%"
                if base_rate >= 20:
                    new_rate = f"{min(35, base_rate + 12):+d}%"
                used_rate = new_rate
                prof2 = get_effective_profile(role, emotion, cfg, new_rate)
                y, hit = await synthesize_raw_cached(
                    engine, text, prof2, new_rate, target_lang, target_sr, cfg, cache_dir, use_cache, prefix, onnx_lock
                )
                cache_hits += 1 if hit else 0
                y = trim_silence(y, target_sr)
                y = apply_praat_profile(y, target_sr, prof2)
                clip_dur2 = len(y) / float(target_sr)
                if clip_dur2 > allowed_dur:
                    rb_ratio = max(min_rb_ratio, allowed_dur / clip_dur2)
                    y = time_compress_rubberband(y, target_sr, rb_ratio, prefix)

    y = trim_silence(y, target_sr, thresh_db=-55.0, pad_ms=10.0, fade_ms=8.0)
    y = apply_eq(y, target_sr, prof.get("eq"))
    sf.write(final_wav, y.astype(np.float32), target_sr, subtype="FLOAT")

    final_dur = len(y) / float(target_sr)
    if not compact:
        status = "OK" if final_dur <= allowed_dur + 0.08 else f"LONG(+{final_dur - allowed_dur:.2f}s)"
        print(
            f"  #{lid:02d} [{role:13s}|{emotion:6s}|{engine}] "
            f"slot={float(line['end'])-float(line['start']):.2f}s (allow={allowed_dur:.2f}s) -> "
            f"clip={final_dur:.2f}s rate={used_rate} rb={rb_ratio:.2f} cache={cache_hits} {status} | {text[:42]}",
            flush=True,
        )
    return {
        "id": lid,
        "wav": final_wav,
        "engine": engine,
        "voice": select_voice(prof, engine),
        "duration": round(final_dur, 3),
        "allowed_dur": round(allowed_dur, 3),
        "rate_used": used_rate,
        "rb_ratio": round(rb_ratio, 3),
        "cache_hits": cache_hits,
    }


def parse_id_set(spec: str | None) -> set[int]:
    if not spec:
        return set()
    ids: set[int] = set()
    for part in spec.split(","):
        p = part.strip()
        if not p:
            continue
        if "-" in p:
            a, b = p.split("-", 1)
            for k in range(int(a), int(b) + 1):
                ids.add(k)
        else:
            ids.add(int(p))
    return ids


async def run_async(args: argparse.Namespace) -> int:
    cli_overrides: dict[str, Any] = {}
    if args.offline is not None:
        cli_overrides["offline"] = args.offline
    if args.sample_rate:
        cli_overrides["sample_rate"] = args.sample_rate
    path_ov = {}
    if args.script:
        path_ov["script_json"] = args.script
    if args.out_meta:
        path_ov["synth_json"] = args.out_meta
    if args.clips_dir:
        path_ov["clips_dir"] = args.clips_dir
    if path_ov:
        cli_overrides["paths"] = path_ov
    tts_ov: dict[str, Any] = {}
    if args.engine:
        tts_ov["engine"] = args.engine
    if args.concurrency:
        tts_ov["concurrency"] = args.concurrency
    if args.no_cache:
        tts_ov["use_cache"] = False
    if tts_ov:
        cli_overrides["tts"] = tts_ov

    cfg = load_config(args.config, cli_overrides)
    offline = bool(cfg.get("offline", True))
    configure_offline_env(offline)

    script_path = Path(cfg["paths"]["script_json"])
    out_meta = Path(cfg["paths"]["synth_json"])
    clips_dir = Path(cfg["paths"]["clips_dir"])
    cache_dir = Path(cfg["paths"]["tts_cache_dir"])
    target_sr = int(cfg["sample_rate"])
    use_cache = bool(cfg["tts"].get("use_cache", True))
    max_slack_s = float(cfg["tts"].get("max_slack_s", 0.25))

    engine = choose_engine(cfg["tts"].get("engine", "auto"), cfg, offline)
    clips_dir.mkdir(parents=True, exist_ok=True)

    with open(script_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    lines = data.get("lines", [])
    if not lines:
        print("ERROR: Script JSON contains no lines.", file=sys.stderr)
        return 1

    only_ids = parse_id_set(args.only_ids)
    only_roles = {r.strip() for r in (args.only_roles or "").split(",") if r.strip()}

    # Preserve existing clip metadata during partial regeneration.
    existing_clips: dict[int, dict[str, Any]] = {}
    if (only_ids or only_roles) and out_meta.is_file():
        try:
            with open(out_meta, "r", encoding="utf-8") as f:
                old_data = json.load(f)
            for old_ln in old_data.get("lines", []):
                if "clip" in old_ln:
                    existing_clips[int(old_ln["id"])] = old_ln["clip"]
        except Exception:
            pass

    selected: list[tuple[int, dict[str, Any]]] = []
    for idx, ln in enumerate(lines):
        lid = int(ln["id"])
        role = str(ln.get("role", "male_adult"))
        if only_ids and lid not in only_ids:
            continue
        if only_roles and role not in only_roles:
            continue
        selected.append((idx, ln))

    if not args.compact:
        print(f"Synthesizing {len(selected)}/{len(lines)} line(s) via engine={engine} (offline={offline}, cache={use_cache})...")

    concurrency = int(cfg["tts"].get("concurrency", 4)) if engine == "edge" else 1
    sem = asyncio.Semaphore(max(1, concurrency))
    onnx_lock = asyncio.Lock()

    async def bound_task(idx: int, ln: dict[str, Any]) -> dict[str, Any]:
        async with sem:
            allowed = compute_allowed_dur(lines, idx, max_slack_s=max_slack_s)
            return await process_line(
                ln, allowed, engine, cfg, clips_dir, cache_dir, use_cache, target_sr, onnx_lock, args.compact
            )

    results = await asyncio.gather(*(bound_task(i, ln) for i, ln in selected))
    res_map = {r["id"]: r for r in results}

    for ln in lines:
        lid = int(ln["id"])
        if lid in res_map:
            ln["clip"] = res_map[lid]
        elif lid in existing_clips:
            ln["clip"] = existing_clips[lid]

    save_json_atomic(out_meta, data)

    long_ones = [r for r in results if r["duration"] > r["allowed_dur"] + 0.08]
    total_cache_hits = sum(r["cache_hits"] for r in results)

    if args.compact:
        print(
            json.dumps(
                {
                    "status": "OK",
                    "engine": engine,
                    "synthesized": len(results),
                    "total_lines": len(lines),
                    "cache_hits": total_cache_hits,
                    "long_clips": [r["id"] for r in long_ones],
                    "out_meta": str(out_meta),
                },
                ensure_ascii=False,
            )
        )
    else:
        print(f"\nDone: {len(results)} clips (cache_hits={total_cache_hits}). Saved {out_meta}.")
        if long_ones:
            print(f"WARNING: {len(long_ones)} clip(s) exceed allowed slot: {[r['id'] for r in long_ones]}")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Synthesize dubbing voice clips using Kokoro (offline), Piper (offline), or Edge (online)."
    )
    parser.add_argument("--config", help="Path to project JSON config.")
    parser.add_argument("--script", help="Input script JSON path.")
    parser.add_argument("--out-meta", help="Output synthesized metadata JSON path.")
    parser.add_argument("--clips-dir", help="Output clips directory.")
    parser.add_argument("--engine", choices=["auto", "kokoro", "piper", "edge"], help="TTS engine.")
    parser.add_argument("--only-ids", help="Regenerate only specific line IDs (e.g. '12,45,60-63').")
    parser.add_argument("--only-roles", help="Regenerate only specific roles (comma-separated).")
    parser.add_argument("--no-cache", action="store_true", help="Disable SHA-256 raw TTS disk cache.")
    parser.add_argument("--sample-rate", type=int, help="Target clip sample rate (default 44100).")
    parser.add_argument("--concurrency", type=int, help="Parallel requests for online engine.")
    parser.add_argument("--offline", action="store_true", default=None, help="Enforce offline TTS engines only.")
    parser.add_argument("--compact", action="store_true", help="Emit single-line JSON summary.")
    args = parser.parse_args()
    try:
        return asyncio.run(run_async(args))
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
