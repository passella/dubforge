---
name: dub-verify
description: >-
  Runs offline automated quality control on a dubbed MP4: ffprobe stream and
  duration parity, ffmpeg volumedetect loudness and clipping checks, script slot
  overflow and heavy rubberband audit, offline Whisper back-transcription with
  token-overlap similarity, and optional highlight reel MP3 extraction. Use
  after mixing/muxing to verify dubbing quality without listening to the entire
  video.
---

# Dub Verify (`05_verify.py`)

Produces a compact `verify_report.json` with overall status `"PASS"` or `"WARN"`, avoiding heavy token usage by auditing key metrics and auto-selected dialogue clusters offline.

## Usage

```bash
.venv/bin/python \
  05_verify.py \
  --config /path/to/work/project.json \
  --offline \
  --compact
```

Fast check (skip Whisper back-transcription and highlight MP3):

```bash
.venv/bin/python \
  05_verify.py \
  --config /path/to/work/project.json \
  --skip-whisper \
  --skip-highlights \
  --offline \
  --compact
```

## Key Flags

| Flag | Purpose |
| :--- | :--- |
| `--config` | Project JSON config path. |
| `--orig-video` / `--dub-video` | Override source and dubbed video paths. |
| `--master-wav` / `--synth-json` | Override master WAV and synthesized metadata JSON. |
| `--highlight-mp3` / `--out-json` | Override highlight reel MP3 and QC JSON output paths. |
| `--whisper-model` / `--target-lang` | Override back-transcription model/language. |
| `--skip-whisper` / `--skip-highlights` | Skip slower verification steps when iterating. |
| `--offline` / `--compact` | Force local Whisper cache only and emit single-line JSON summary. |

## Outputs & Validation

- `<workdir>/verify_report.json` (`status`, `warnings`, `checks`, `spot_checks`, `highlight_mp3`)
- `<workdir>/verify_highlights.mp3` (up to ~90s reel when not skipped)

If `status` is `"WARN"`, inspect `warnings` (duration delta, peak ceiling, slot overflows, `rb_ratio < 0.80`) and fix only affected lines via `dub-synthesize --only-ids`.
