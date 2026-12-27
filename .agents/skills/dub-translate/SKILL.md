---
name: dub-translate
description: >-
  Translates draft dubbing scripts completely offline using Argos Translate
  (supporting direct pairs and automatic English pivot routing) and provides
  low-token TSV export/import round-tripping that preserves all per-line timing
  and mix metadata. Use when translating dialogue scripts offline or editing
  translations, roles, and emotions without rewriting large JSON files.
---

# Dub Translate (`02b_translate_script.py`)

Handles both **100% offline neural translation** via Argos Translate and **compact TSV round-tripping** for token-efficient script refinement.

## Usage

### 1. Offline neural translation (direct or 2-hop English pivot)

```bash
.venv/bin/python \
  02b_translate_script.py \
  --config /path/to/work/project.json \
  --mode argos \
  --offline \
  --compact
```

### 2. Export compact TSV for low-token editing

```bash
.venv/bin/python \
  02b_translate_script.py \
  --config /path/to/work/project.json \
  --mode export-tsv \
  --tsv /path/to/work/script.tsv \
  --compact
```

### 3. Re-import edited TSV (preserves `hard_end`, `fade_out_s`, `max_db`, `preserve_spans`, `clip`)

```bash
.venv/bin/python \
  02b_translate_script.py \
  --config /path/to/work/project.json \
  --mode import-tsv \
  --tsv /path/to/work/script.tsv \
  --compact
```

## Key Flags

| Flag | Purpose |
| :--- | :--- |
| `--mode` | `argos`, `export-tsv`, or `import-tsv`. |
| `--input` / `--output` | Override input/output script JSON paths. |
| `--tsv` | Path to TSV file for export/import modes. |
| `--source-lang` / `--target-lang` | Language codes (`auto`, `en`, `pt-BR`, etc.). |
| `--pivot-lang` | Intermediate pivot language when direct Argos pair is missing (default `en`). |
| `--target-field` | Target JSON field (defaults to config `text_field`). |
| `--overwrite` | Re-translate lines that already have non-empty target text. |
| `--offline` / `--compact` | Enforce offline mode and print single-line JSON summary. |

## Notes & Validation

- Missing Argos pairs can be installed once via `./dub_pipeline cache-models --argos-pairs en-pt`.
- When importing TSV, review `"updated"` and `"added"` counts and proceed to `dub-synthesize`.
