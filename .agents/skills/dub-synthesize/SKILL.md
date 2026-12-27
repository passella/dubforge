---
name: dub-synthesize
description: >-
  Synthesizes dubbed dialogue clips with pluggable TTS engines (offline Kokoro
  ONNX, offline Piper TTS, or optional online Edge TTS), SHA-256 disk caching,
  Praat formant/pitch shaping, declarative acoustic EQ, rubberband slot fitting,
  and partial line/role regeneration. Use when generating or fixing voice clips
  for a dubbing script.
---

# Dub Synthesize (`03_synthesize_voices.py`)

Synthesizes every line (or a targeted subset) into `clips/line_XXX_<role>.wav` and writes `script_synth.json`.

## Engines (Offline-First)

- **`kokoro` (default offline)**: Kokoro ONNX v1.0 int8 (`pf_dora`, `pm_alex`, `pm_santa` for `pt-BR`). Zero network access.
- **`piper` (lightweight offline)**: Piper ONNX (`pt_BR-faber-medium`, `pt_BR-cadu-medium`). Zero network access.
- **`edge` (online optional)**: Microsoft Edge neural voices. Blocked automatically when `--offline` is set.
- **`auto`**: Picks `kokoro` -> `piper` when offline (or cached), falling back to `edge` only when online.

## Usage

Full offline synthesis:

```bash
.venv/bin/python \
  03_synthesize_voices.py \
  --config /path/to/work/project.json \
  --engine kokoro \
  --offline \
  --compact
```

Targeted fix for specific lines or roles (preserves untouched clips in `script_synth.json`):

```bash
.venv/bin/python \
  03_synthesize_voices.py \
  --config /path/to/work/project.json \
  --only-ids 12,45,60-63 \
  --offline \
  --compact
```

## Key Flags

| Flag | Purpose |
| :--- | :--- |
| `--config` | Project JSON config path. |
| `--script` / `--out-meta` / `--clips-dir` | Override input script, output metadata JSON, or clip directory. |
| `--engine` | `auto`, `kokoro`, `piper`, or `edge`. |
| `--only-ids` | Regenerate selected line IDs/ranges (e.g. `'12,45,60-63'`). |
| `--only-roles` | Regenerate selected roles (comma-separated). |
| `--no-cache` | Bypass SHA-256 raw TTS disk cache (`<workdir>/tts_cache/`). |
| `--sample-rate` | Output WAV sample rate (default `44100`). |
| `--concurrency` | Parallel requests for online `edge` engine (`kokoro`/`piper` serialize safely). |
| `--offline` / `--compact` | Enforce offline engines and print single-line JSON summary. |

## Voice Quality Guardrails

- Adult presets (`male_adult`, `female_adult`, `narrator`) keep `skip_praat: true` and `prefer_native_speed: true` to avoid robotic PSOLA artifacts.
- `cabin` EQ uses clean `80 Hz–9.5 kHz` Butterworth filters (no metallic short delay taps).
- Time compression uses `rubberband -t <ratio> --formant -q` (`-t`, never `-T`).
- Use declarative per-line `"hard_end"` and `"rate_hint"` inside `script.json` instead of editing Python code.

## Validation

Confirm `"status": "OK"`, check `"cache_hits"` and `"long_clips"` in the JSON output; shorten any flagged lines via TSV (`dub-translate`) and rerun with `--only-ids`.
