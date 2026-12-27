---
name: dub-analyze
description: >-
  Analyzes a video offline using ffprobe, extracts stereo WAV audio and embedded
  subtitle tracks, detects dialogue windows via bundled Silero VAD, and
  optionally OCRs burned-in subtitles with Tesseract. Use when starting a new
  dubbing project or inspecting a video's audio streams, speech windows, or
  subtitles without burning tokens reading the full media file.
---

# Dub Analyze (`00_analyze_video.py`)

Produces a compact `analysis_report.json` and extracts `orig_full.wav` completely offline using `ffprobe`, `ffmpeg`, bundled `silero_vad_v6.onnx`, and optional `tesseract-ocr`.

## Usage

```bash
.venv/bin/python \
  00_analyze_video.py \
  --config /path/to/work/project.json \
  --ocr-subtitles \
  --update-config \
  --offline \
  --compact
```

Standalone (no config file):

```bash
.venv/bin/python \
  00_analyze_video.py \
  --video /path/to/video.mp4 \
  --workdir /path/to/work \
  --offline \
  --compact
```

## Key Flags

| Flag | Purpose |
| :--- | :--- |
| `--config` | Project JSON config path. |
| `--video` / `--workdir` | Override input video or working directory. |
| `--sample-rate` | Extracted WAV rate (default `44100`). |
| `--force` | Re-extract WAV even if it already exists. |
| `--vad-threshold` | Silero VAD sensitivity (default `0.45`). |
| `--vad-merge-gap` | Merge speech segments separated by <= N seconds (default `6.0`). |
| `--vad-pad` | Pad each detected segment by N seconds (default `2.0`). |
| `--ocr-subtitles` | Extract frames inside speech windows and run offline Tesseract OCR on the bottom strip. |
| `--ocr-fps` / `--ocr-crop-bottom` / `--ocr-lang` | Tune OCR sampling (`0.5`), bottom crop fraction (`0.22`), and Tesseract language (`eng`). |
| `--update-config` | Write detected `dialogue_windows` back into `--config`. |
| `--offline` / `--compact` | Force offline flags and print a single-line JSON summary. |

## Outputs & Validation

- `<workdir>/orig_full.wav` (stereo PCM_16)
- `<workdir>/embedded_sub_<idx>_<lang>.srt` (if text subtitle streams exist)
- `<workdir>/analysis_report.json` (`video_info`, `audio_info`, `dialogue_windows`, `speech_coverage_pct`, `ocr_subtitles`)

Verify `"status": "OK"`, non-empty `dialogue_windows`, and review `ocr_lines` / `embedded_subs` in the compact JSON output rather than dumping video frames into context.
