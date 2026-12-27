#!/usr/bin/env python3
"""Offline neural translation (Argos Translate) and low-token TSV export/import."""

from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from pathlib import Path

from dub_config import (
    configure_offline_env,
    get_line_text,
    lang_to_argos,
    load_config,
    save_json_atomic,
    set_line_text,
)


def sanitize_tsv(val: str) -> str:
    return (val or "").replace("\t", " ").replace("\r", " ").replace("\n", " ").strip()


def load_script_json(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def resolve_source_lang(cfg: dict, script_data: dict, cli_src: str | None) -> str:
    candidate = cli_src or script_data.get("source_lang") or cfg.get("source_lang") or "auto"
    code = lang_to_argos(candidate)
    if code:
        return code
    w_path = Path(cfg["paths"]["whisper_json"])
    if w_path.is_file():
        try:
            with open(w_path, "r", encoding="utf-8") as f:
                wdata = json.load(f)
            det = lang_to_argos(wdata.get("detected_language"))
            if det:
                return det
        except Exception:
            pass
    return "en"


class _LocalRegexSentencizer:
    """Zero-network sentence splitter for air-gapped Argos Translate."""

    def split_sentences(self, text: str) -> list[str]:
        parts = [
            p.strip()
            for p in re.split(r"(?<=[.!?…])\s+", (text or "").strip())
            if p.strip()
        ]
        return parts or [text]


def _patch_offline_sentencizer(tr) -> None:
    """Replace Stanza/MiniSBD sentencizer recursively so Argos never makes network calls."""
    if tr is None:
        return
    if hasattr(tr, "sentencizer"):
        tr.sentencizer = _LocalRegexSentencizer()
    if hasattr(tr, "underlying"):
        _patch_offline_sentencizer(tr.underlying)
    if hasattr(tr, "t1"):
        _patch_offline_sentencizer(tr.t1)
    if hasattr(tr, "t2"):
        _patch_offline_sentencizer(tr.t2)


def build_argos_translator(src_code: str, tgt_code: str, pivot_code: str = "en"):
    import argostranslate.translate as at

    installed = at.get_installed_languages()
    lang_map = {lang.code: lang for lang in installed}
    if src_code == tgt_code:
        return lambda s: s, f"identity:{src_code}"

    src_lang = lang_map.get(src_code)
    tgt_lang = lang_map.get(tgt_code)
    if not src_lang or not tgt_lang:
        avail = sorted(lang_map.keys())
        raise RuntimeError(
            f"Argos language pair {src_code}->{tgt_code} not installed (installed: {avail}). "
            f"Run: dub_pipeline cache-models --argos-pairs {src_code}-{tgt_code}"
        )

    direct = src_lang.get_translation(tgt_lang)
    if direct is not None:
        _patch_offline_sentencizer(direct)
        return lambda s: direct.translate(s), f"direct:{src_code}->{tgt_code}"

    piv_lang = lang_map.get(pivot_code)
    if piv_lang and pivot_code not in (src_code, tgt_code):
        hop1 = src_lang.get_translation(piv_lang)
        hop2 = piv_lang.get_translation(tgt_lang)
        if hop1 is not None and hop2 is not None:
            _patch_offline_sentencizer(hop1)
            _patch_offline_sentencizer(hop2)
            return lambda s: hop2.translate(hop1.translate(s)), f"pivot:{src_code}->{pivot_code}->{tgt_code}"

    pairs = []
    for l1 in installed:
        for l2 in installed:
            if l1.code != l2.code and l1.get_translation(l2) is not None:
                pairs.append(f"{l1.code}->{l2.code}")
    raise RuntimeError(
        f"No installed Argos route for {src_code}->{tgt_code} (available pairs: {pairs})."
    )


def mode_export_tsv(in_path: str, tsv_path: str, cfg: dict, target_field: str) -> dict:
    data = load_script_json(in_path)
    lines = data.get("lines", [])
    out_p = Path(tsv_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    with open(out_p, "w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f, delimiter="\t", lineterminator="\n")
        writer.writerow(["id", "start", "end", "role", "emotion", "source_text", "text"])
        for ln in lines:
            src_txt = ln.get("source_text", "")
            cur_txt = ln.get(target_field) or ""
            if not isinstance(cur_txt, str):
                cur_txt = ""
            writer.writerow(
                [
                    ln["id"],
                    f"{float(ln['start']):.3f}",
                    f"{float(ln['end']):.3f}",
                    ln.get("role", "male_adult"),
                    ln.get("emotion", "normal"),
                    sanitize_tsv(src_txt),
                    sanitize_tsv(cur_txt),
                ]
            )
    return {"status": "OK", "mode": "export-tsv", "rows": len(lines), "tsv": str(out_p)}


def mode_import_tsv(in_path: str, tsv_path: str, out_path: str, cfg: dict, target_field: str) -> dict:
    data = load_script_json(in_path) if Path(in_path).is_file() else {"preserve_spans": [], "chime_preserve_spans": [], "lines": []}
    lines = data.get("lines", [])
    by_id = {int(ln["id"]): ln for ln in lines}
    updated = 0
    added = 0
    with open(tsv_path, "r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f, delimiter="\t")
        for row in reader:
            if not row.get("id"):
                continue
            lid = int(row["id"])
            if lid in by_id:
                ln = by_id[lid]
                updated += 1
            else:
                ln = {"id": lid, "suppress_original": True}
                lines.append(ln)
                by_id[lid] = ln
                added += 1
            if row.get("start"):
                ln["start"] = round(float(row["start"]), 3)
            if row.get("end"):
                ln["end"] = round(float(row["end"]), 3)
            if row.get("role"):
                ln["role"] = row["role"].strip()
            if row.get("emotion"):
                ln["emotion"] = row["emotion"].strip()
            if "source_text" in row and row["source_text"] is not None:
                ln["source_text"] = row["source_text"].strip()
            if "text" in row and row["text"] is not None and row["text"].strip():
                set_line_text(ln, row["text"].strip(), cfg, target_field=target_field)

    data["lines"] = sorted(lines, key=lambda x: (float(x["start"]), int(x["id"])))
    save_json_atomic(out_path, data)
    return {
        "status": "OK",
        "mode": "import-tsv",
        "updated": updated,
        "added": added,
        "output": out_path,
    }


def mode_argos(
    in_path: str,
    out_path: str,
    cfg: dict,
    src_override: str | None,
    tgt_override: str | None,
    pivot_lang: str,
    target_field: str,
    overwrite: bool,
) -> dict:
    data = load_script_json(in_path)
    src_code = resolve_source_lang(cfg, data, src_override)
    tgt_code = lang_to_argos(tgt_override or cfg.get("target_lang") or "pt-BR") or "pt"

    translate_fn, route = build_argos_translator(src_code, tgt_code, pivot_code=pivot_lang)
    lines = data.get("lines", [])
    translated = 0
    skipped = 0
    for ln in lines:
        existing = ln.get(target_field)
        if isinstance(existing, str) and existing.strip() and not overwrite:
            skipped += 1
            continue
        source_txt = (ln.get("source_text") or "").strip() or get_line_text(ln, cfg)
        if not source_txt:
            skipped += 1
            continue
        out_txt = translate_fn(source_txt).strip()
        set_line_text(ln, out_txt, cfg, target_field=target_field)
        translated += 1

    data["source_lang"] = src_code
    data["target_lang"] = tgt_override or cfg.get("target_lang") or tgt_code
    save_json_atomic(out_path, data)
    return {
        "status": "OK",
        "mode": "argos",
        "route": route,
        "translated": translated,
        "skipped": skipped,
        "output": out_path,
    }


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Translate script JSON offline using Argos Translate or round-trip via compact TSV."
    )
    parser.add_argument("--config", help="Path to project JSON config.")
    parser.add_argument("--input", help="Input script JSON (defaults to draft_script.json if script.json missing).")
    parser.add_argument("--output", help="Output script JSON (defaults to script.json).")
    parser.add_argument(
        "--mode",
        choices=["argos", "export-tsv", "import-tsv"],
        default="argos",
        help="Operation mode (default argos).",
    )
    parser.add_argument("--tsv", help="TSV path for export-tsv / import-tsv modes.")
    parser.add_argument("--source-lang", help="Source language code (auto, en, es, etc.).")
    parser.add_argument("--target-lang", help="Target language code (default pt-BR).")
    parser.add_argument("--pivot-lang", help="Intermediate pivot language for 2-hop Argos translation (default en).")
    parser.add_argument("--target-field", help="JSON field name for translated text (default config text_field).")
    parser.add_argument("--overwrite", action="store_true", help="Re-translate lines that already have target text.")
    parser.add_argument("--offline", action="store_true", default=None, help="Force offline environment.")
    parser.add_argument("--compact", action="store_true", help="Emit single-line JSON summary.")
    args = parser.parse_args()

    cli_overrides: dict = {}
    if args.offline is not None:
        cli_overrides["offline"] = args.offline
    if args.target_lang:
        cli_overrides["target_lang"] = args.target_lang
    if args.source_lang:
        cli_overrides["source_lang"] = args.source_lang
    if args.pivot_lang:
        cli_overrides["translate"] = {"pivot_lang": args.pivot_lang}

    cfg = load_config(args.config, cli_overrides)
    configure_offline_env(bool(cfg.get("offline", True)))

    target_field = args.target_field or cfg.get("text_field") or "text"
    script_path = cfg["paths"]["script_json"]
    draft_path = cfg["paths"]["draft_script_json"]

    in_path = args.input or (draft_path if args.mode == "argos" and Path(draft_path).is_file() and not Path(script_path).is_file() else script_path)
    out_path = args.output or script_path

    try:
        if args.mode == "export-tsv":
            tsv_path = args.tsv or str(Path(cfg["workdir"]) / "script.tsv")
            res = mode_export_tsv(in_path, tsv_path, cfg, target_field)
        elif args.mode == "import-tsv":
            if not args.tsv:
                print("ERROR: --tsv is required for --mode import-tsv", file=sys.stderr)
                return 1
            res = mode_import_tsv(in_path, args.tsv, out_path, cfg, target_field)
        else:
            pivot = args.pivot_lang or cfg.get("translate", {}).get("pivot_lang", "en")
            res = mode_argos(
                in_path,
                out_path,
                cfg,
                args.source_lang,
                args.target_lang,
                pivot,
                target_field,
                args.overwrite,
            )
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    if args.compact:
        print(json.dumps(res, ensure_ascii=False))
    else:
        print(f"[{res['mode']}] {res}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
