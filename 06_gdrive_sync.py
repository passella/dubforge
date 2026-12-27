#!/usr/bin/env python3
"""Google Drive download/upload/update wrapper with retry/backoff for HTTP 403 rate limits."""

from __future__ import annotations

import argparse
import json
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

RATE_LIMIT_PATTERNS = ("403", "ratelimitexceeded", "userratelimitexceeded", "429", "quota")


def find_gdrive_bin() -> str:
    found = shutil.which("gdrive")
    if found:
        return found
    default_bin = Path("/opt/antigravity/bin/gdrive")
    if default_bin.is_file():
        return str(default_bin)
    raise FileNotFoundError("gdrive CLI not found on PATH or /opt/antigravity/bin/gdrive.")


def is_rate_limited(output: str) -> bool:
    low = (output or "").lower()
    return any(tok in low for tok in RATE_LIMIT_PATTERNS)


def run_with_backoff(cmd: list[str], retries: int, backoff: list[int]) -> tuple[int, str, str]:
    last_rc, last_out, last_err = 1, "", ""
    for attempt in range(retries + 1):
        proc = subprocess.run(cmd, capture_output=True, text=True)
        last_rc, last_out, last_err = proc.returncode, proc.stdout, proc.stderr
        if proc.returncode == 0:
            return 0, proc.stdout, proc.stderr
        combined = proc.stdout + "\n" + proc.stderr
        if attempt < retries and is_rate_limited(combined):
            wait_s = backoff[min(attempt, len(backoff) - 1)] if backoff else 15
            print(
                f"[retry {attempt + 1}/{retries}] Drive rate limit hit; waiting {wait_s}s...",
                file=sys.stderr,
                flush=True,
            )
            time.sleep(wait_s)
            continue
        break
    return last_rc, last_out, last_err


def parse_file_id(output: str) -> str:
    m_json = None
    try:
        obj = json.loads(output)
        if isinstance(obj, dict) and obj.get("id"):
            return str(obj["id"])
    except Exception:
        pass
    m = re.search(r"(?:id|ID)[\"']?\s*[:=]\s*[\"']?([A-Za-z0-9_-]{20,})", output)
    if m:
        return m.group(1)
    m2 = re.search(r"/file/d/([A-Za-z0-9_-]{20,})", output)
    return m2.group(1) if m2 else ""


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Sync video deliverables with Google Drive using exponential backoff."
    )
    parser.add_argument("--retries", type=int, default=5, help="Max retry attempts on rate limits.")
    parser.add_argument(
        "--backoff",
        default="15,30,45,60,60",
        help="Comma-separated backoff delays in seconds.",
    )
    parser.add_argument("--json", action="store_true", help="Emit JSON result.")
    sub = parser.add_subparsers(dest="action", required=True)

    p_dl = sub.add_parser("download", help="Download a Drive file by ID.")
    p_dl.add_argument("--file-id", required=True)
    p_dl.add_argument("--out", required=True)

    p_up = sub.add_parser("upload", help="Upload a local file to Drive.")
    p_up.add_argument("--file", required=True)
    p_up.add_argument("--folder-id", help="Optional parent Drive folder ID.")
    p_up.add_argument("--name", help="Optional remote filename.")

    p_upd = sub.add_parser("update", help="Update an existing Drive file in place.")
    p_upd.add_argument("--file-id", required=True)
    p_upd.add_argument("--file", required=True)

    args = parser.parse_args()
    backoff = [int(x.strip()) for x in args.backoff.split(",") if x.strip()]
    gdrive = find_gdrive_bin()

    if args.action == "download":
        out_p = Path(args.out).expanduser().resolve()
        out_p.parent.mkdir(parents=True, exist_ok=True)
        cmd = [gdrive, "readonly", "download", args.file_id, "--out", str(out_p)]
        rc, out, err = run_with_backoff(cmd, args.retries, backoff)
        if rc != 0:
            print(err or out, file=sys.stderr)
            return rc
        res = {"status": "OK", "action": "download", "file_id": args.file_id, "path": str(out_p)}
    elif args.action == "upload":
        fp = Path(args.file).expanduser().resolve()
        if not fp.is_file():
            print(f"ERROR: File not found: {fp}", file=sys.stderr)
            return 1
        cmd = [gdrive, "mutate", "upload", str(fp)]
        if args.folder_id:
            cmd.extend(["--parent", args.folder_id])
        if args.name:
            cmd.extend(["--name", args.name])
        rc, out, err = run_with_backoff(cmd, args.retries, backoff)
        if rc != 0:
            print(err or out, file=sys.stderr)
            return rc
        fid = parse_file_id(out + "\n" + err)
        res = {
            "status": "OK",
            "action": "upload",
            "file_id": fid,
            "path": str(fp),
            "url": f"https://drive.google.com/file/d/{fid}/view?usp=drivesdk" if fid else "",
        }
    else:
        fp = Path(args.file).expanduser().resolve()
        if not fp.is_file():
            print(f"ERROR: File not found: {fp}", file=sys.stderr)
            return 1
        cmd = [gdrive, "mutate", "update", args.file_id, str(fp)]
        rc, out, err = run_with_backoff(cmd, args.retries, backoff)
        if rc != 0:
            print(err or out, file=sys.stderr)
            return rc
        res = {
            "status": "OK",
            "action": "update",
            "file_id": args.file_id,
            "path": str(fp),
            "url": f"https://drive.google.com/file/d/{args.file_id}/view?usp=drivesdk",
        }

    if args.json:
        print(json.dumps(res, ensure_ascii=False))
    else:
        print(res)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
