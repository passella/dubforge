#!/usr/bin/env python3
"""Unified offline-first dubbing orchestrator: cache-models, init, run, list-presets."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
import urllib.request
from pathlib import Path
from typing import Any

from dub_config import (
    DEFAULT_MODELS_DIR,
    DEFAULT_ROLE_PRESETS,
    TOOLKIT_DIR,
    configure_offline_env,
    save_json_atomic,
)

KOKORO_RELEASE_BASE = (
    "https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0"
)
PIPER_HF_BASE = "https://huggingface.co/rhasspy/piper-voices/resolve/main"


def download_file(url: str, dest: Path) -> None:
    if dest.is_file() and dest.stat().st_size > 1024:
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    print(f"Downloading {url} -> {dest} ...", flush=True)
    req = urllib.request.Request(url, headers={"User-Agent": "dub-toolkit/1.0"})
    with urllib.request.urlopen(req, timeout=180) as resp, open(tmp, "wb") as out:
        while True:
            chunk = resp.read(1024 * 1024)
            if not chunk:
                break
            out.write(chunk)
    if tmp.stat().st_size < 100:
        tmp.unlink(missing_ok=True)
        raise RuntimeError(f"Downloaded file too small: {url}")
    tmp.replace(dest)


def parse_piper_voice_path(voice_id: str) -> tuple[str, str]:
    """Convert 'pt_BR-faber-medium' -> ('pt/pt_BR/faber/medium/pt_BR-faber-medium.onnx', ...)."""
    parts = voice_id.split("-")
    if len(parts) < 3:
        raise ValueError(f"Invalid Piper voice ID '{voice_id}'. Expected locale-speaker-quality.")
    locale = parts[0]
    quality = parts[-1]
    speaker = "-".join(parts[1:-1])
    lang_family = locale.split("_", 1)[0]
    base = f"{lang_family}/{locale}/{speaker}/{quality}/{voice_id}"
    return f"{PIPER_HF_BASE}/{base}.onnx", f"{PIPER_HF_BASE}/{base}.onnx.json"


def dir_size_mb(path: Path) -> float:
    if not path.exists():
        return 0.0
    total = sum(p.stat().st_size for p in path.rglob("*") if p.is_file())
    return round(total / (1024.0 * 1024.0), 1)


def cmd_cache_models(args: argparse.Namespace) -> int:
    models_dir = Path(args.models_dir).expanduser().resolve()
    summary: dict[str, Any] = {"models_dir": str(models_dir)}

    do_kokoro = args.all or args.kokoro
    piper_list = []
    if args.all:
        piper_list = ["pt_BR-faber-medium", "pt_BR-cadu-medium"]
    if args.piper:
        piper_list = [x.strip() for x in args.piper.split(",") if x.strip()]
    argos_pairs = []
    if args.argos_pairs:
        argos_pairs = [x.strip() for x in args.argos_pairs.split(",") if x.strip()]
    elif args.all:
        argos_pairs = ["en-pt"]

    whisper_name = args.whisper or ("small" if args.all else "")
    demucs_name = args.demucs or ("htdemucs" if args.all else "")

    if do_kokoro:
        kdir = models_dir / "kokoro"
        m_path = kdir / "kokoro-v1.0.int8.onnx"
        v_path = kdir / "voices-v1.0.bin"
        download_file(f"{KOKORO_RELEASE_BASE}/kokoro-v1.0.int8.onnx", m_path)
        download_file(f"{KOKORO_RELEASE_BASE}/voices-v1.0.bin", v_path)
        from kokoro_onnx import Kokoro

        k = Kokoro(str(m_path), str(v_path))
        voices = list(k.get_voices()) if hasattr(k, "get_voices") else []
        pt_voices = [v for v in voices if v.startswith("pf_") or v.startswith("pm_")]
        summary["kokoro"] = {
            "model": str(m_path),
            "voices_bin": str(v_path),
            "total_voices": len(voices),
            "pt_voices": pt_voices,
        }
        print(f"[kokoro] cached ({len(voices)} voices; pt={pt_voices})")

    if piper_list:
        pdir = models_dir / "piper"
        cached_piper = []
        for vid in piper_list:
            onnx_url, json_url = parse_piper_voice_path(vid)
            download_file(onnx_url, pdir / f"{vid}.onnx")
            download_file(json_url, pdir / f"{vid}.onnx.json")
            cached_piper.append(vid)
        summary["piper"] = {"dir": str(pdir), "voices": cached_piper}
        print(f"[piper] cached {cached_piper} in {pdir}")

    if argos_pairs:
        import argostranslate.package as ap
        import argostranslate.translate as at

        ap.update_package_index()
        available = ap.get_available_packages()
        installed_results = []
        for pair in argos_pairs:
            if "-" not in pair:
                continue
            src, tgt = [x.strip() for x in pair.split("-", 1)]
            existing = [
                p for p in ap.get_installed_packages() if p.from_code == src and p.to_code == tgt
            ]
            if existing:
                installed_results.append(f"{src}->{tgt} (already)")
                continue
            pkg = next((p for p in available if p.from_code == src and p.to_code == tgt), None)
            if pkg is None:
                installed_results.append(f"{src}->{tgt} (NOT FOUND)")
                continue
            print(f"[argos] installing {src}->{tgt} ...", flush=True)
            ap.install_from_path(pkg.download())
            installed_results.append(f"{src}->{tgt} (installed)")
        all_langs = [l.code for l in at.get_installed_languages()]
        summary["argos"] = {"actions": installed_results, "installed_langs": all_langs}
        print(f"[argos] {installed_results} | langs={all_langs}")

    if whisper_name:
        from faster_whisper import WhisperModel

        WhisperModel(whisper_name, device="cpu", compute_type="int8")
        summary["whisper"] = whisper_name
        print(f"[whisper] cached '{whisper_name}'")

    if demucs_name:
        from demucs.pretrained import get_model

        get_model(demucs_name)
        summary["demucs"] = demucs_name
        print(f"[demucs] cached '{demucs_name}'")

    summary["dub_toolkit_cache_mb"] = dir_size_mb(models_dir)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


def cmd_init(args: argparse.Namespace) -> int:
    video = Path(args.video).expanduser().resolve()
    if not video.is_file():
        print(f"ERROR: Input video not found: {video}", file=sys.stderr)
        return 1
    workdir = Path(args.workdir).expanduser().resolve()
    workdir.mkdir(parents=True, exist_ok=True)
    name = args.name or video.stem
    out_video = Path(args.output).expanduser().resolve() if args.output else (workdir / f"{video.stem}_dubbed.mp4")

    cfg = {
        "project_name": name,
        "workdir": str(workdir),
        "input_video": str(video),
        "output_video": str(out_video),
        "source_lang": args.source_lang,
        "target_lang": args.target_lang,
        "target_lang_iso3": args.target_iso3,
        "audio_track_title": args.audio_title,
        "offline": bool(args.offline),
        "sample_rate": args.sample_rate,
        "text_field": "text",
        "dialogue_windows": [],
        "preserve_spans": [],
        "chime_preserve_spans": [],
        "continuous_suppress_spans": [],
        "tts": {"engine": args.engine},
        "roles": {},
        "mix": {"keep_original_audio": bool(args.keep_original_audio)},
    }
    cfg_path = workdir / "project.json"
    save_json_atomic(cfg_path, cfg)

    if not args.skip_analyze:
        cmd = [
            sys.executable,
            str(TOOLKIT_DIR / "00_analyze_video.py"),
            "--config",
            str(cfg_path),
            "--update-config",
        ]
        if args.offline:
            cmd.append("--offline")
        if args.ocr_subtitles:
            cmd.append("--ocr-subtitles")
        if args.compact:
            cmd.append("--compact")
        rc = subprocess.run(cmd).returncode
        if rc != 0:
            return rc

    print(f"Initialized project config: {cfg_path}")
    return 0


def cmd_run(args: argparse.Namespace) -> int:
    cfg_path = Path(args.config).expanduser().resolve()
    if not cfg_path.is_file():
        print(f"ERROR: Config file not found: {cfg_path}", file=sys.stderr)
        return 1

    steps = [s.strip().lower() for s in args.steps.split(",") if s.strip()]
    valid = {"analyze", "separate", "align", "translate", "synth", "mix", "verify"}
    unknown = [s for s in steps if s not in valid]
    if unknown:
        print(f"ERROR: Unknown steps {unknown}. Valid: {sorted(valid)}", file=sys.stderr)
        return 1

    script_map = {
        "analyze": "00_analyze_video.py",
        "separate": "01_separate_vocals.py",
        "align": "02_align_timestamps.py",
        "translate": "02b_translate_script.py",
        "synth": "03_synthesize_voices.py",
        "mix": "04_mix_and_mux.py",
        "verify": "05_verify.py",
    }

    configure_offline_env(bool(args.offline))
    timings = []
    for step in steps:
        t0 = time.time()
        cmd = [sys.executable, str(TOOLKIT_DIR / script_map[step]), "--config", str(cfg_path)]
        if args.offline and step in {"analyze", "separate", "align", "translate", "synth", "verify"}:
            cmd.append("--offline")
        if args.compact:
            cmd.append("--compact")
        if step == "analyze":
            cmd.append("--update-config")
            if args.ocr_subtitles:
                cmd.append("--ocr-subtitles")
        if step == "synth":
            if args.engine:
                cmd.extend(["--engine", args.engine])
            if args.only_ids:
                cmd.extend(["--only-ids", args.only_ids])
            if args.only_roles:
                cmd.extend(["--only-roles", args.only_roles])
        if step == "mix" and args.keep_original_audio:
            cmd.append("--keep-original-audio")
        if step == "verify":
            if args.skip_whisper:
                cmd.append("--skip-whisper")
            if args.skip_highlights:
                cmd.append("--skip-highlights")

        print(f"\n>>> [{step}] {' '.join(cmd)}", flush=True)
        rc = subprocess.run(cmd).returncode
        dt = round(time.time() - t0, 2)
        timings.append({"step": step, "rc": rc, "elapsed_s": dt})
        if rc != 0:
            print(f"ERROR: Step '{step}' failed with exit code {rc} after {dt:.2f}s.", file=sys.stderr)
            return rc

    if args.compact:
        print(json.dumps({"status": "OK", "timings": timings}, ensure_ascii=False))
    else:
        print("\nPipeline complete:", timings)
    return 0


def cmd_list_presets(args: argparse.Namespace) -> int:
    models_dir = Path(args.models_dir).expanduser().resolve()
    kdir = models_dir / "kokoro"
    pdir = models_dir / "piper"
    kokoro_ok = (kdir / "kokoro-v1.0.int8.onnx").is_file() and (kdir / "voices-v1.0.bin").is_file()
    piper_voices = sorted(p.stem for p in pdir.glob("*.onnx")) if pdir.is_dir() else []

    argos_pairs = []
    try:
        import argostranslate.package as ap

        argos_pairs = [f"{p.from_code}->{p.to_code}" for p in ap.get_installed_packages()]
    except Exception:
        pass

    hf_hub = Path.home() / ".cache" / "huggingface" / "hub"
    hf_models = sorted(p.name for p in hf_hub.glob("models--*")) if hf_hub.is_dir() else []

    payload = {
        "presets": {
            name: {
                "kokoro_voice": p["kokoro_voice"],
                "piper_voice": p["piper_voice"],
                "edge_voice": p["edge_voice"],
                "skip_praat": p["skip_praat"],
                "eq_type": p["eq"]["type"],
                "rms_bounds": p["rms_bounds"],
                "duck_bed": p["duck_bed"],
            }
            for name, p in DEFAULT_ROLE_PRESETS.items()
        },
        "cached_offline": {
            "models_dir": str(models_dir),
            "kokoro_ready": kokoro_ok,
            "piper_voices": piper_voices,
            "argos_pairs": argos_pairs,
            "hf_models": hf_models,
        },
    }
    print(json.dumps(payload, ensure_ascii=False, indent=2))
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Offline-first parameterized video dubbing pipeline.")
    sub = parser.add_subparsers(dest="command", required=True)

    p_cache = sub.add_parser("cache-models", help="Download and verify offline models locally.")
    p_cache.add_argument("--all", action="store_true", help="Cache Kokoro, PT-BR Piper, Argos en->pt, Whisper small, Demucs htdemucs.")
    p_cache.add_argument("--kokoro", action="store_true", help="Download Kokoro v1.0 int8 + voices.")
    p_cache.add_argument("--piper", help="Comma-separated Piper voice IDs.")
    p_cache.add_argument("--argos-pairs", help="Comma-separated Argos pairs (e.g. en-pt,es-en).")
    p_cache.add_argument("--whisper", help="Whisper model size to cache (e.g. small).")
    p_cache.add_argument("--demucs", help="Demucs model name to cache (e.g. htdemucs).")
    p_cache.add_argument("--models-dir", default=str(DEFAULT_MODELS_DIR))

    p_init = sub.add_parser("init", help="Initialize a new project JSON config and analyze video.")
    p_init.add_argument("--video", required=True, help="Source video path.")
    p_init.add_argument("--workdir", required=True, help="Project working directory.")
    p_init.add_argument("--output", help="Output dubbed video path.")
    p_init.add_argument("--name", help="Project name.")
    p_init.add_argument("--source-lang", default="auto")
    p_init.add_argument("--target-lang", default="pt-BR")
    p_init.add_argument("--target-iso3", default="por")
    p_init.add_argument("--audio-title", default="Português (Brasil)")
    p_init.add_argument("--engine", choices=["auto", "kokoro", "piper", "edge"], default="kokoro")
    p_init.add_argument("--sample-rate", type=int, default=44100)
    p_init.add_argument("--offline", action="store_true", default=True)
    p_init.add_argument("--online", dest="offline", action="store_false")
    p_init.add_argument("--ocr-subtitles", action="store_true")
    p_init.add_argument("--keep-original-audio", action="store_true")
    p_init.add_argument("--skip-analyze", action="store_true")
    p_init.add_argument("--compact", action="store_true")

    p_run = sub.add_parser("run", help="Run one or more dubbing pipeline steps.")
    p_run.add_argument("--config", required=True, help="Project JSON config path.")
    p_run.add_argument(
        "--steps",
        default="analyze,separate,align,translate,synth,mix,verify",
        help="Comma-separated steps to execute.",
    )
    p_run.add_argument("--offline", action="store_true", default=False)
    p_run.add_argument("--engine", choices=["auto", "kokoro", "piper", "edge"])
    p_run.add_argument("--only-ids", help="Pass --only-ids to synthesis step.")
    p_run.add_argument("--only-roles", help="Pass --only-roles to synthesis step.")
    p_run.add_argument("--ocr-subtitles", action="store_true")
    p_run.add_argument("--keep-original-audio", action="store_true")
    p_run.add_argument("--skip-whisper", action="store_true")
    p_run.add_argument("--skip-highlights", action="store_true")
    p_run.add_argument("--compact", action="store_true")

    p_list = sub.add_parser("list-presets", help="List role presets and locally cached offline models.")
    p_list.add_argument("--models-dir", default=str(DEFAULT_MODELS_DIR))

    args = parser.parse_args()
    if args.command == "cache-models":
        return cmd_cache_models(args)
    if args.command == "init":
        return cmd_init(args)
    if args.command == "run":
        return cmd_run(args)
    return cmd_list_presets(args)


if __name__ == "__main__":
    raise SystemExit(main())
