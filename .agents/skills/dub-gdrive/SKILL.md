---
name: dub-gdrive
description: >-
  Downloads, uploads, or updates video deliverables on Google Drive via the
  connected gdrive CLI with automatic exponential backoff retries for transient
  HTTP 403 rateLimitExceeded or 429 quota errors. Use when fetching source
  videos from Google Drive or delivering/updating dubbed videos back to Drive.
---

# Dub Google Drive Sync (`06_gdrive_sync.py`)

Optional online helper wrapping `gdrive` on `PATH` (falling back to `/opt/antigravity/bin/gdrive` in Antigravity VMs) so transient shared OAuth quota errors are retried cleanly with exponential backoff.

## Usage

### Download source video

```bash
.venv/bin/python \
  06_gdrive_sync.py \
  --json download \
  --file-id <DRIVE_FILE_ID> \
  --out /path/to/original.mp4
```

### Upload new dubbed deliverable

```bash
.venv/bin/python \
  06_gdrive_sync.py \
  --json upload \
  --file /path/to/dubbed.mp4 \
  --name "MyVideo_Dublado_PT-BR.mp4"
```

### Update an existing Drive file in place (never overwrite the original source!)

```bash
.venv/bin/python \
  06_gdrive_sync.py \
  --json update \
  --file-id <DUBBED_FILE_ID> \
  --file /path/to/dubbed_v2.mp4
```

## Key Flags

| Flag | Purpose |
| :--- | :--- |
| `--retries` | Max retry attempts on rate-limit errors (default `5`). |
| `--backoff` | Comma-separated wait times in seconds (default `15,30,45,60,60`). |
| `--json` | Emit compact JSON with `status`, `file_id`, `path`, and `url`. |
| `--folder-id` / `--name` | Optional parent Drive folder and remote filename on `upload`. |

## Safety & Validation

- Never pass the **original source** file ID to `update`; upload a new file for dubbed outputs and only update that dubbed file ID on revisions.
- Confirm the `gdrive` plugin is connected (`gdrive auth status`) and verify exit code `0` with a non-empty `file_id` and `url`.
