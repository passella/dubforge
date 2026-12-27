---
name: dub-mix
description: >-
  Mixes synthesized dubbing clips onto the separated M&E stem using a smooth
  vocal-suppression envelope, preserved non-verbal spans, contextual bed
  ducking, active-RMS loudness matching, unity-at-center stereo panning, and a
  look-ahead soft limiter, then writes SRT subtitles and remuxes the MP4
  without re-encoding video. Use when assembling the final dubbed audio track
  or video file.
---

# Dub Mix & Mux (`04_mix_and_mux.py`)

Runs 100% offline using NumPy/SciPy/`soundfile` and `ffmpeg -c:v copy`. All spans, bounds, fades, panning, and role SRT prefixes come declaratively from `project.json` and `script_synth.json`.

## Usage

```bash
.venv/bin/python \
  04_mix_and_mux.py \
  --config /path/to/work/project.json \
  --compact
```

Generate a dual-audio MP4 (dubbed track default + original track preserved):

```bash
.venv/bin/python \
  04_mix_and_mux.py \
  --config /path/to/work/project.json \
  --keep-original-audio \
  --compact
```

## Key Flags

| Flag | Purpose |
| :--- | :--- |
| `--config` | Project JSON config path. |
| `--orig-wav` / `--vocals-wav` / `--no-vocals-wav` | Override input stems. |
| `--synth-json` | Input synthesized metadata JSON. |
| `--master-wav` / `--srt` | Output mastered stereo WAV and SRT paths. |
| `--input-video` / `--output-video` | Source and target MP4 paths. |
| `--keep-original-audio` | Map original audio stream as secondary track (`a:1`). |
| `--skip-mux` | Output master WAV and SRT only (skip `ffmpeg` remux). |
| `--compact` | Emit single-line JSON summary. |

## Declarative Per-Line Fields Supported

- `suppress_original` (`bool`), `mask_hard_end` / `hard_end` (`float` seconds)
- `fade_in_s` / `fade_out_s` (`float` seconds)
- `min_db` / `max_db` / `gain_offset_db` (`float` dBFS)

## Outputs & Validation

- `<workdir>/dubbed_master.wav`, `<workdir>/dub.srt`, and `<output_video>`
- Confirm `"status": "OK"`, `peak_after_db <= -1.0`, and modest `rms_diff_db` (typically within `+-3.5 dB`). Proceed to `dub-verify`.
