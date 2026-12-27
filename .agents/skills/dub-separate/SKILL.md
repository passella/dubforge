---
name: dub-separate
description: >-
  Separates vocals from music and sound effects (M&E) offline using Demucs
  (htdemucs) on selective dialogue windows or the full audio track, with
  automatic resampling and mono-to-stereo handling. Use when isolating clean
  non-vocal backing tracks and dry vocal stems for dubbing.
---

# Dub Separate (`01_separate_vocals.py`)

Runs Demucs via `soundfile` I/O (avoiding `torchaudio.load/save` pitfalls) and writes frame-aligned `stems_vocals.wav` and `stems_no_vocals.wav`. Windows resolve in order: CLI `--windows` -> config `dialogue_windows` -> `analysis_report.json` -> full track.

## Usage

```bash
.venv/bin/python \
  01_separate_vocals.py \
  --config /path/to/work/project.json \
  --offline \
  --compact
```

Custom windows or full-track fallback:

```bash
.venv/bin/python \
  01_separate_vocals.py \
  --config /path/to/work/project.json \
  --windows "10-45,90-140" \
  --offline \
  --compact
```

## Key Flags

| Flag | Purpose |
| :--- | :--- |
| `--config` | Project JSON config path. |
| `--video` / `--orig-wav` | Input audio source (auto-extracts WAV from `--video` if missing). |
| `--vocals-wav` / `--no-vocals-wav` | Output stem paths. |
| `--windows` | Selective windows `'start-end,start-end'` or JSON list. |
| `--full-track` | Process the entire track instead of windows. |
| `--model` / `--device` | Demucs model (`htdemucs`) and device (`cpu` or `cuda`). |
| `--shifts` / `--overlap` / `--fade-ms` | Quality/speed tuning (`0`, `0.25`, `100.0`). |
| `--offline` / `--compact` | Force `HF_HUB_OFFLINE=1` and emit single-line JSON summary. |

## Notes & Validation

- Mono inputs are automatically duplicated to stereo; mismatched sample rates (e.g., 48 kHz) are resampled to `model.samplerate` (44.1 kHz).
- Requires `htdemucs` cached locally (run `dub_pipeline cache-models --demucs htdemucs` once if missing).
- Confirm `"status": "OK"` and matching frame counts across `orig_full.wav`, `stems_vocals.wav`, and `stems_no_vocals.wav`.
