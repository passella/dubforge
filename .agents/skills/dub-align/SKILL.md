---
name: dub-align
description: >-
  Transcribes and word-aligns separated vocal stems offline with faster-whisper,
  performs offline Praat and spectral acoustic tagging to suggest speaker
  presets and emotions, and exports draft script JSON plus compact TSV files.
  Use when turning separated vocals into timestamped dialogue lines for
  translation and dubbing.
---

# Dub Align (`02_align_timestamps.py`)

Generates word-level timestamps offline (`local_files_only=True` when `--offline`) and automatically tags each line with an estimated speaker preset (`male_adult`, `female_adult`, `child_girl`, `radio_male`, `radio_female`) and emotion (`normal`, `shout`, `quiet`) using Praat median F0, FFT high-band ratio (`>3.8 kHz`), and relative active RMS.

## Usage

```bash
.venv/bin/python \
  02_align_timestamps.py \
  --config /path/to/work/project.json \
  --export-draft /path/to/work/draft_script.json \
  --export-tsv /path/to/work/script.tsv \
  --offline \
  --compact
```

## Key Flags

| Flag | Purpose |
| :--- | :--- |
| `--config` | Project JSON config path. |
| `--vocals-wav` / `--out-json` | Input vocals stem and output Whisper JSON path. |
| `--windows` | Override dialogue windows (`'start-end,...'`). |
| `--source-lang` | Source ISO code (e.g. `en`, `no`, `es`) or `auto` for automatic detection. |
| `--whisper-model` | Model size/path (default `small`). |
| `--device` / `--compute-type` / `--beam-size` | Inference tuning (`cpu`, `int8`, `5`). |
| `--rms-regions-json` | Optional JSON file/literal of `[name, start, end]` windows for 20 ms RMS burst inspection. |
| `--export-draft` | Write editable `draft_script.json` (auto-written if `script.json` does not exist yet). |
| `--export-tsv` | Write low-token TSV (`id`, `start`, `end`, `role`, `emotion`, `source_text`, `text`). |
| `--no-tag-speakers` | Skip Praat/spectral acoustic role and emotion tagging. |
| `--offline` / `--compact` | Use cached model only and emit single-line JSON summary. |

## Outputs & Validation

- `<workdir>/whisper_words.json` (`detected_language`, `segments`, `words`, `rms_bursts`)
- `<workdir>/draft_script.json` and optional `<workdir>/script.tsv`

Verify `"status": "OK"`, check `detected_language` and `segments` count, then hand off to `dub-translate`.
