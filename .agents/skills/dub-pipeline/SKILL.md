---
name: dub-pipeline
description: >-
  Orchestrates the end-to-end offline-first video dubbing pipeline (cache models,
  initialize project config, run selected stages, list role presets and cached
  offline engines). Use when the user asks to dub a full video, set up a new
  dubbing project, pre-cache offline models, or run multiple dubbing stages in
  sequence.
---

# Dub Pipeline Orchestrator

Coordinates `00_analyze_video.py` through `05_verify.py` via a single `project.json` config while enforcing offline-first execution and low-token `--compact` output.

## Entrypoint

- Wrapper: `./dub_pipeline` (invokes the toolkit `.venv` directly)
- Script: `dub_pipeline.py`

## Common Workflows

### 1. Inspect available role presets and offline caches

```bash
./dub_pipeline list-presets
```

### 2. Pre-cache offline models once (requires internet only during setup)

```bash
./dub_pipeline cache-models --all --argos-pairs en-pt
```

Optional targeted flags: `--kokoro`, `--piper pt_BR-faber-medium,pt_BR-cadu-medium`, `--argos-pairs en-pt,es-en`, `--whisper small`, `--demucs htdemucs`, `--models-dir <dir>`.

### 3. Initialize a new project and detect speech windows offline

```bash
./dub_pipeline init \
  --video /path/to/video.mp4 \
  --workdir /path/to/work \
  --source-lang auto \
  --target-lang pt-BR \
  --engine kokoro \
  --offline \
  --ocr-subtitles \
  --compact
```

Key flags: `--output`, `--name`, `--target-iso3`, `--audio-title`, `--sample-rate`, `--online` (overrides default offline mode), `--keep-original-audio`, `--skip-analyze`.

### 4. Run selected or full pipeline stages offline

```bash
./dub_pipeline run \
  --config /path/to/work/project.json \
  --steps separate,align,translate,synth,mix,verify \
  --offline \
  --compact
```

Supported `--steps`: `analyze`, `separate`, `align`, `translate`, `synth`, `mix`, `verify`.
Extra pass-through flags: `--engine {auto,kokoro,piper,edge}`, `--only-ids 12,45`, `--only-roles speaker_1`, `--ocr-subtitles`, `--keep-original-audio`, `--skip-whisper`, `--skip-highlights`.

## Low-Token & Offline Guidelines

- Always pass `--offline --compact` when models are cached to eliminate network calls and collapse logs to single-line JSON.
- Prefer `kokoro` (default offline) or `piper` (lightweight offline) over `edge` (requires internet).
- Never regenerate the full project to fix one line; pass `--steps synth,mix,verify --only-ids <id>`.
- Edit dialogue via TSV (`dub-translate` skill) instead of rewriting full JSON scripts.

## Verification

Confirm the command exits `0`, prints `"status": "OK"`, and inspect `<workdir>/verify_report.json` (`status: "PASS"`).
