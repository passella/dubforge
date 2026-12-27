#!/usr/bin/env python3
"""Shared configuration, role presets, offline environment setup, and helpers."""

from __future__ import annotations

import copy
import json
import os
from pathlib import Path
from typing import Any

TOOLKIT_DIR = Path(__file__).resolve().parent
DEFAULT_MODELS_DIR = Path(
    os.environ.get("DUB_MODELS_DIR", str(Path.home() / ".cache" / "dub_toolkit"))
)

DEFAULT_ROLE_PRESETS: dict[str, dict[str, Any]] = {
    "male_adult": {
        "edge_voice": "pt-BR-AntonioNeural",
        "kokoro_voice": "pm_alex",
        "piper_voice": "pt_BR-faber-medium",
        "tts_rate": "+0%",
        "tts_pitch": "+0Hz",
        "skip_praat": True,
        "prefer_native_speed": True,
        "min_pitch": 70.0,
        "max_pitch": 300.0,
        "formant": 1.0,
        "pitch_mult": 1.0,
        "pitch_range": 1.0,
        "default_f0": 115.0,
        "eq": {"type": "cabin", "hp_hz": 80.0, "lp_hz": 9500.0},
        "rms_bounds": [-22.0, -12.0],
        "pan": 0.0,
        "duck_bed": True,
        "srt_prefix": "",
        "emotion_overrides": {},
    },
    "female_adult": {
        "edge_voice": "pt-BR-FranciscaNeural",
        "kokoro_voice": "pf_dora",
        "piper_voice": "pt_BR-cadu-medium",
        "tts_rate": "+0%",
        "tts_pitch": "+0Hz",
        "skip_praat": True,
        "prefer_native_speed": True,
        "min_pitch": 100.0,
        "max_pitch": 500.0,
        "formant": 1.0,
        "pitch_mult": 1.0,
        "pitch_range": 1.0,
        "default_f0": 215.0,
        "eq": {"type": "cabin", "hp_hz": 80.0, "lp_hz": 9500.0},
        "rms_bounds": [-22.0, -12.0],
        "pan": 0.0,
        "duck_bed": True,
        "srt_prefix": "",
        "emotion_overrides": {},
    },
    "child_girl": {
        "edge_voice": "pt-BR-FranciscaNeural",
        "kokoro_voice": "pf_dora",
        "piper_voice": "pt_BR-cadu-medium",
        "tts_rate": "+3%",
        "tts_pitch": "+6Hz",
        "skip_praat": False,
        "prefer_native_speed": False,
        "min_pitch": 120.0,
        "max_pitch": 600.0,
        "formant": 1.22,
        "pitch_mult": 1.32,
        "pitch_range": 1.15,
        "default_f0": 215.0,
        "eq": {"type": "cabin", "hp_hz": 80.0, "lp_hz": 9500.0},
        "rms_bounds": [-22.0, -12.0],
        "pan": 0.0,
        "duck_bed": True,
        "srt_prefix": "",
        "emotion_overrides": {
            "shout": {"tts_pitch": "+12Hz", "pitch_mult": 1.38},
            "quiet": {"tts_rate": "-5%"},
        },
    },
    "teen_boy": {
        "edge_voice": "pt-BR-AntonioNeural",
        "kokoro_voice": "pm_alex",
        "piper_voice": "pt_BR-cadu-medium",
        "tts_rate": "+4%",
        "tts_pitch": "+8Hz",
        "skip_praat": False,
        "prefer_native_speed": False,
        "min_pitch": 75.0,
        "max_pitch": 350.0,
        "formant": 1.14,
        "pitch_mult": 1.30,
        "pitch_range": 1.05,
        "default_f0": 115.0,
        "eq": {"type": "cabin", "hp_hz": 80.0, "lp_hz": 9500.0},
        "rms_bounds": [-22.0, -12.0],
        "pan": 0.0,
        "duck_bed": True,
        "srt_prefix": "",
        "emotion_overrides": {
            "shout": {"tts_rate": "+10%", "tts_pitch": "+12Hz", "pitch_mult": 1.35},
        },
    },
    "radio_male": {
        "edge_voice": "pt-BR-AntonioNeural",
        "kokoro_voice": "pm_santa",
        "piper_voice": "pt_BR-faber-medium",
        "tts_rate": "+8%",
        "tts_pitch": "+4Hz",
        "skip_praat": False,
        "prefer_native_speed": False,
        "min_pitch": 75.0,
        "max_pitch": 320.0,
        "formant": 1.06,
        "pitch_mult": 1.10,
        "pitch_range": 0.95,
        "default_f0": 115.0,
        "eq": {"type": "bandpass_comp", "bp_hz": [340.0, 3500.0], "order": 4, "drive": 1.5},
        "rms_bounds": [-28.0, -21.0],
        "pan": 0.0,
        "duck_bed": False,
        "srt_prefix": "[Rádio] ",
        "emotion_overrides": {},
    },
    "radio_female": {
        "edge_voice": "pt-BR-FranciscaNeural",
        "kokoro_voice": "pf_dora",
        "piper_voice": "pt_BR-cadu-medium",
        "tts_rate": "+6%",
        "tts_pitch": "+3Hz",
        "skip_praat": False,
        "prefer_native_speed": False,
        "min_pitch": 100.0,
        "max_pitch": 500.0,
        "formant": 1.06,
        "pitch_mult": 1.06,
        "pitch_range": 0.92,
        "default_f0": 215.0,
        "eq": {"type": "bandpass_comp", "bp_hz": [340.0, 3500.0], "order": 4, "drive": 1.5},
        "rms_bounds": [-23.0, -17.0],
        "pan": 0.0,
        "duck_bed": False,
        "srt_prefix": "[Rádio] ",
        "emotion_overrides": {},
    },
    "intercom_female": {
        "edge_voice": "pt-BR-FranciscaNeural",
        "kokoro_voice": "pf_dora",
        "piper_voice": "pt_BR-cadu-medium",
        "tts_rate": "-4%",
        "tts_pitch": "+0Hz",
        "skip_praat": False,
        "prefer_native_speed": False,
        "min_pitch": 100.0,
        "max_pitch": 500.0,
        "formant": 1.02,
        "pitch_mult": 1.00,
        "pitch_range": 0.60,
        "default_f0": 215.0,
        "eq": {
            "type": "bandpass_delay",
            "bp_hz": [280.0, 5200.0],
            "order": 4,
            "delay_taps": [[18.0, -18.0]],
        },
        "rms_bounds": [-20.0, -15.0],
        "pan": 0.0,
        "duck_bed": False,
        "srt_prefix": "[Sistema] ",
        "emotion_overrides": {},
    },
    "narrator": {
        "edge_voice": "pt-BR-AntonioNeural",
        "kokoro_voice": "pm_alex",
        "piper_voice": "pt_BR-faber-medium",
        "tts_rate": "+0%",
        "tts_pitch": "+0Hz",
        "skip_praat": True,
        "prefer_native_speed": True,
        "min_pitch": 70.0,
        "max_pitch": 300.0,
        "formant": 1.0,
        "pitch_mult": 1.0,
        "pitch_range": 1.0,
        "default_f0": 115.0,
        "eq": {"type": "clean", "hp_hz": 70.0, "lp_hz": 12000.0},
        "rms_bounds": [-20.0, -13.0],
        "pan": 0.0,
        "duck_bed": True,
        "srt_prefix": "",
        "emotion_overrides": {},
    },
}

DEFAULT_CONFIG: dict[str, Any] = {
    "project_name": "dub_project",
    "workdir": ".",
    "input_video": "",
    "output_video": "output_dubbed.mp4",
    "source_lang": "auto",
    "target_lang": "pt-BR",
    "target_lang_iso3": "por",
    "audio_track_title": "Português (Brasil)",
    "offline": True,
    "sample_rate": 44100,
    "text_field": "text",
    "paths": {
        "orig_wav": "orig_full.wav",
        "vocals_wav": "stems_vocals.wav",
        "no_vocals_wav": "stems_no_vocals.wav",
        "analysis_json": "analysis_report.json",
        "whisper_json": "whisper_words.json",
        "draft_script_json": "draft_script.json",
        "script_json": "script.json",
        "synth_json": "script_synth.json",
        "clips_dir": "clips",
        "tts_cache_dir": "tts_cache",
        "master_wav": "dubbed_master.wav",
        "srt_path": "dub.srt",
        "highlight_mp3": "verify_highlights.mp3",
        "verify_json": "verify_report.json",
    },
    "dialogue_windows": [],
    "preserve_spans": [],
    "chime_preserve_spans": [],
    "continuous_suppress_spans": [],
    "rms_regions": [],
    "analyze": {
        "vad_threshold": 0.45,
        "vad_min_speech_ms": 250,
        "vad_min_silence_ms": 400,
        "vad_merge_gap_s": 6.0,
        "vad_pad_s": 2.0,
        "ocr_fps": 0.5,
        "ocr_crop_bottom": 0.22,
        "ocr_lang": "eng",
    },
    "separation": {
        "model": "htdemucs",
        "device": "cpu",
        "shifts": 0,
        "overlap": 0.25,
        "fade_ms": 100.0,
    },
    "whisper": {
        "model": "small",
        "device": "cpu",
        "compute_type": "int8",
        "beam_size": 5,
        "min_silence_duration_ms": 250,
        "speech_pad_ms": 100,
    },
    "translate": {
        "engine": "argos",
        "pivot_lang": "en",
    },
    "tts": {
        "engine": "auto",
        "kokoro_model": str(DEFAULT_MODELS_DIR / "kokoro" / "kokoro-v1.0.int8.onnx"),
        "kokoro_voices": str(DEFAULT_MODELS_DIR / "kokoro" / "voices-v1.0.bin"),
        "piper_dir": str(DEFAULT_MODELS_DIR / "piper"),
        "concurrency": 4,
        "use_cache": True,
        "min_rb_ratio": 0.78,
        "max_slack_s": 0.25,
    },
    "roles": {},
    "mix": {
        "shout_rms_bounds": [-14.0, -9.0],
        "mask_pad_s": 0.06,
        "mask_smooth_ms": 80.0,
        "duck_threshold_db": -20.0,
        "duck_db": -1.5,
        "duck_smooth_ms": 120.0,
        "limiter_ceiling_db": -1.0,
        "max_clip_boost_db": 14.0,
        "audio_bitrate": "192k",
        "keep_original_audio": False,
    },
    "verify": {
        "spot_segments": [],
        "highlight_windows": [],
        "max_dur_diff_s": 0.15,
        "max_rms_diff_db": 3.5,
        "max_peak_db": -0.3,
    },
}


def deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    """Recursively merge override onto a copy of base without mutating inputs."""
    out = copy.deepcopy(base)
    for k, v in (override or {}).items():
        if v is None:
            continue
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = deep_merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def configure_offline_env(offline: bool) -> None:
    """Force offline flags before importing ML/translation libraries."""
    if offline:
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["TRANSFORMERS_OFFLINE"] = "1"
        os.environ["HUB_OFFLINE"] = "1"


def _resolve_relative(base_dir: Path, path_val: str | None) -> str:
    if not path_val:
        return ""
    p = Path(path_val).expanduser()
    if p.is_absolute():
        return str(p)
    return str((base_dir / p).resolve())


def load_config(
    config_path: str | None = None, cli_overrides: dict[str, Any] | None = None
) -> dict[str, Any]:
    """Load default config merged with project JSON and CLI overrides."""
    cfg = copy.deepcopy(DEFAULT_CONFIG)
    cfg_dir = Path.cwd()
    if config_path:
        cp = Path(config_path).expanduser().resolve()
        if not cp.is_file():
            raise FileNotFoundError(f"Config file not found: {cp}")
        with open(cp, "r", encoding="utf-8") as f:
            user_cfg = json.load(f)
        cfg = deep_merge(cfg, user_cfg)
        cfg_dir = cp.parent
        cfg["_config_path"] = str(cp)
    else:
        cfg["_config_path"] = ""

    if cli_overrides:
        cfg = deep_merge(cfg, cli_overrides)

    workdir_raw = cfg.get("workdir") or "."
    wd_path = Path(workdir_raw).expanduser()
    workdir = wd_path.resolve() if wd_path.is_absolute() else (cfg_dir / wd_path).resolve()
    cfg["workdir"] = str(workdir)

    if cfg.get("input_video"):
        cfg["input_video"] = _resolve_relative(workdir, cfg["input_video"])
    if cfg.get("output_video"):
        cfg["output_video"] = _resolve_relative(workdir, cfg["output_video"])

    resolved_paths: dict[str, str] = {}
    for k, v in cfg.get("paths", {}).items():
        resolved_paths[k] = _resolve_relative(workdir, v)
    cfg["paths"] = resolved_paths

    # Resolve model paths cleanly if user overrode them with ~ or relative paths.
    tts_cfg = cfg.get("tts", {})
    for key in ("kokoro_model", "kokoro_voices", "piper_dir"):
        if tts_cfg.get(key):
            tts_cfg[key] = _resolve_relative(workdir, tts_cfg[key])

    return cfg


def resolve_role(role_name: str, cfg: dict[str, Any]) -> dict[str, Any]:
    """Resolve a project role name to an effective profile dict."""
    role_map = cfg.get("roles", {})
    role_override = role_map.get(role_name)
    if isinstance(role_override, dict):
        preset_name = role_override.get("preset", role_name)
        base = DEFAULT_ROLE_PRESETS.get(preset_name, DEFAULT_ROLE_PRESETS["male_adult"])
        merged = deep_merge(base, role_override)
        merged["role_name"] = role_name
        merged["preset"] = preset_name
        return merged
    if role_name in DEFAULT_ROLE_PRESETS:
        merged = copy.deepcopy(DEFAULT_ROLE_PRESETS[role_name])
        merged["role_name"] = role_name
        merged["preset"] = role_name
        return merged
    merged = copy.deepcopy(DEFAULT_ROLE_PRESETS["male_adult"])
    merged["role_name"] = role_name
    merged["preset"] = "male_adult"
    return merged


def normalize_lang_key(lang: str | None) -> str:
    if not lang:
        return "text"
    return lang.strip().lower().replace("-", "_")


def get_line_text(line: dict[str, Any], cfg: dict[str, Any] | None = None) -> str:
    """Read target text from a script line supporting both generic and legacy fields."""
    candidates: list[str] = []
    if cfg:
        tf = cfg.get("text_field")
        if tf:
            candidates.append(tf)
        candidates.append("text")
        tl = cfg.get("target_lang")
        if tl:
            candidates.append(normalize_lang_key(tl))
    else:
        candidates.append("text")
    candidates.append("source_text")
    for key in candidates:
        val = line.get(key)
        if isinstance(val, str) and val.strip():
            return val.strip()
    return ""


def set_line_text(
    line: dict[str, Any],
    value: str,
    cfg: dict[str, Any] | None = None,
    target_field: str | None = None,
) -> str:
    """Write target text to the appropriate field on a script line and return the field name."""
    field = target_field or (cfg.get("text_field") if cfg else None) or "text"
    line[field] = value
    if field != "text" and "text" in line and not line["text"]:
        line["text"] = value
    return field


def parse_window_list(spec: str | None) -> list[list[float]]:
    """Parse windows from '35-132,158-236' or JSON '[[35,132],[158,236]]'."""
    if not spec:
        return []
    s = spec.strip()
    if not s:
        return []
    if s.startswith("["):
        raw = json.loads(s)
        return [[float(a), float(b)] for a, b in raw]
    out: list[list[float]] = []
    for part in s.split(","):
        part = part.strip()
        if not part:
            continue
        sep = ":" if ":" in part and "-" not in part else "-"
        if sep not in part:
            raise ValueError(f"Invalid window specification '{part}'. Expected start-end.")
        a_str, b_str = part.split(sep, 1)
        a, b = float(a_str.strip()), float(b_str.strip())
        if b > a:
            out.append([round(a, 3), round(b, 3)])
    return out


def load_windows_fallback(
    cli_windows: str | None, cfg: dict[str, Any], total_duration_s: float | None = None
) -> list[list[float]]:
    """Resolve dialogue windows: CLI -> config -> analysis_report.json -> full track."""
    if cli_windows:
        parsed = parse_window_list(cli_windows)
        if parsed:
            return parsed
    cfg_wins = cfg.get("dialogue_windows") or []
    if cfg_wins:
        return [[float(a), float(b)] for a, b in cfg_wins]
    analysis_path = Path(cfg["paths"]["analysis_json"])
    if analysis_path.is_file():
        try:
            with open(analysis_path, "r", encoding="utf-8") as f:
                adata = json.load(f)
            awins = adata.get("dialogue_windows") or []
            if awins:
                return [[float(a), float(b)] for a, b in awins]
        except Exception:
            pass
    if total_duration_s and total_duration_s > 0:
        return [[0.0, round(float(total_duration_s), 3)]]
    return []


def lang_to_espeak(lang: str | None) -> str:
    """Convert BCP-47 language tag to an espeak-ng language code for Kokoro."""
    if not lang:
        return "pt-br"
    norm = lang.strip().lower().replace("_", "-")
    mapping = {
        "pt": "pt-br",
        "pt-br": "pt-br",
        "pt-pt": "pt",
        "en": "en-us",
        "en-us": "en-us",
        "en-gb": "en-gb",
        "es": "es",
        "es-es": "es",
        "es-mx": "es-419",
        "fr": "fr-fr",
        "fr-fr": "fr-fr",
        "it": "it",
        "de": "de",
        "ja": "ja",
        "zh": "cmn",
        "hi": "hi",
    }
    return mapping.get(norm, norm)


def lang_to_iso2(lang: str | None) -> str | None:
    """Convert BCP-47 language tag to ISO 639-1 code (None for 'auto')."""
    if not lang:
        return None
    norm = lang.strip().lower().replace("_", "-")
    if norm == "auto":
        return None
    base = norm.split("-", 1)[0]
    if base == "nb" or base == "nn":
        return "no"
    return base


def lang_to_argos(lang: str | None) -> str | None:
    """Convert BCP-47 language tag to Argos Translate language code."""
    code = lang_to_iso2(lang)
    if code == "no":
        return "nb"
    return code


def parse_rate_percent(rate_str: str | int | float | None) -> int:
    """Parse '+8%' / '-4%' / 8 into integer percentage."""
    if rate_str is None:
        return 0
    if isinstance(rate_str, (int, float)):
        return int(round(rate_str))
    s = str(rate_str).strip().replace("%", "").replace("+", "")
    try:
        return int(round(float(s)))
    except ValueError:
        return 0


def rate_percent_to_speed(rate_str: str | int | float | None) -> float:
    """Convert '+10%' rate string into linear speech speed multiplier (1.10)."""
    pct = parse_rate_percent(rate_str)
    return max(0.70, min(1.50, 1.0 + pct / 100.0))


def save_json_atomic(path: str | Path, data: Any) -> None:
    """Write JSON atomically to avoid corrupting state on interruption."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_suffix(target.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    tmp.replace(target)
