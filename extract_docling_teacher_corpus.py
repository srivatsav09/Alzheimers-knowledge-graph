#!/usr/bin/env python3
"""Extract deterministic paragraph JSONL from a folder of papers (Docling JSON or Markdown).

``--input-format auto`` (default) inspects the folder with paragraph_sources.scan_folder:
Docling JSON is used when present, otherwise Markdown. Docling output is unchanged from
earlier releases; every record also carries ``source_format``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from collections import Counter
from pathlib import Path
from typing import Any

from paragraph_sources import MARKDOWN_SUFFIXES, read_paragraphs, scan_folder


def stable_id(document_id: str, self_ref: str, text: str) -> str:
    value = f"{document_id}|{self_ref}|{text}"
    return hashlib.sha256(value.encode("utf-8")).hexdigest()[:16]


def document_id(payload: dict[str, Any], path: Path) -> str:
    value = str(payload.get("name") or path.stem).strip().upper()
    if value.endswith(".JSON"):
        value = value[:-5]
    return value


def manifest_paths(manifest_path: Path, input_dir: Path, suffix: str = ".json"):
    """Yield canonical JSON paths from the organization manifest without a directory scan."""
    seen: set[str] = set()
    with manifest_path.open(encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON at {manifest_path}:{line_number}") from exc
            pmcid = str(record.get("pmcid") or "").strip().upper()
            if not (pmcid.startswith("PMC") and pmcid[3:].isdigit()) or pmcid in seen:
                continue
            seen.add(pmcid)
            yield input_dir / f"{pmcid}{suffix}"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Extract body paragraphs (Docling JSON or Markdown).")
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--input-format", choices=["auto", "docling", "markdown"], default="auto",
                        help="auto = detect from the folder (Docling JSON preferred over Markdown)")
    parser.add_argument(
        "--document-manifest",
        type=Path,
        help="Organization JSONL containing PMCIDs; avoids scanning the canonical directory",
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--split-manifest", type=Path,
                        help="Reference-data split; its dev/test papers are excluded. Omit only before "
                             "a reference set exists (e.g. when sampling paragraphs for review).")
    parser.add_argument(
        "--exclude-documents-in",
        type=Path,
        action="append",
        default=[],
        help="JSONL whose document_id values are skipped (e.g. the student's training data); repeatable",
    )
    parser.add_argument(
        "--include-protected",
        action="store_true",
        help="Keep dev/test documents (for knowledge-graph inference only, never for training)",
    )
    parser.add_argument("--min-words", type=int, default=20)
    parser.add_argument("--max-chars", type=int, default=5000)
    parser.add_argument("--max-paragraphs-per-document", type=int, default=50)
    parser.add_argument("--limit-documents", type=int, default=0)
    parser.add_argument("--progress-every", type=int, default=10)
    parser.add_argument(
        "--skip-document",
        action="append",
        default=[],
        help="PMCID to skip if a source file is unavailable or blocked; may be repeated",
    )
    parser.add_argument(
        "--recursive",
        action="store_true",
        help="Recursively scan nested directories; canonical Docling input is flat",
    )
    parser.add_argument(
        "--include-label",
        action="append",
        default=["text"],
        help="Docling text label to include; may be repeated (default: text)",
    )
    args = parser.parse_args()
    if args.progress_every < 1:
        parser.error("--progress-every must be positive")
    return args


def main() -> None:
    args = parse_args()
    assignments: dict[str, str] = {}
    if args.split_manifest:
        manifest = json.loads(args.split_manifest.read_text(encoding="utf-8"))
        assignments = {str(k): str(v) for k, v in manifest["document_assignments"].items()}
    input_format = args.input_format
    if input_format == "auto":
        report = scan_folder(args.input_dir, recursive=args.recursive)
        input_format = report["recommended_input_format"]
        for warning in report["warnings"]:
            print(f"[WARN] {warning}", flush=True)
        if not input_format:
            raise SystemExit(f"No Docling JSON or Markdown papers found in {args.input_dir}: {report['counts']}")
        print(f"[INFO] input format: {input_format} ({report['counts']})", flush=True)
    suffixes = {".json"} if input_format == "docling" else MARKDOWN_SUFFIXES
    protected = set() if args.include_protected else {
        pmcid for pmcid, split in assignments.items() if split in {"dev", "test"}
    }
    allowed_labels = set(args.include_label)
    explicitly_skipped = {value.strip().upper() for value in args.skip_document}
    excluded_documents: set[str] = set()
    for exclude_path in args.exclude_documents_in:
        with exclude_path.open(encoding="utf-8") as stream:
            for line in stream:
                if line.strip():
                    excluded_documents.add(str(json.loads(line)["document_id"]).strip().upper())
    stats: Counter[str] = Counter()
    seen_documents: dict[str, str] = {}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    output_stream = args.output.open("w", encoding="utf-8", newline="\n")

    if args.document_manifest:
        paths = manifest_paths(args.document_manifest, args.input_dir,
                               ".json" if input_format == "docling" else ".md")
    elif args.recursive:
        paths = (p for p in args.input_dir.rglob("*") if p.suffix.casefold() in suffixes)
    else:
        # os.scandir streams directory entries. Avoid sorting/materializing all
        # 18k+ canonical paths when a bounded pilot needs only the first 100.
        paths = (
            Path(entry.path)
            for entry in os.scandir(args.input_dir)
            if entry.is_file() and Path(entry.name).suffix.casefold() in suffixes
        )

    try:
        for path in paths:
            if path.stem.upper() in explicitly_skipped:
                stats["documents_explicitly_skipped"] += 1
                continue
            if not path.is_file():
                stats["manifest_json_files_missing"] += 1
                continue
            if args.progress_every == 1:
                print(f"[OPEN] {path.name}", flush=True)
            try:
                pmcid, paragraphs, raw = read_paragraphs(path, input_format, allowed_labels)
            except (OSError, json.JSONDecodeError):
                stats["invalid_json_files"] += 1
                continue
            except ValueError:
                stats["non_docling_json_files"] += 1
                continue
            digest = hashlib.sha256(raw).hexdigest()
            previous_digest = seen_documents.get(pmcid)
            if previous_digest is not None:
                if previous_digest != digest:
                    raise ValueError(f"Conflicting input files found for {pmcid}")
                stats["duplicate_document_files"] += 1
                continue
            if pmcid in excluded_documents:
                stats["documents_excluded_as_training"] += 1
                seen_documents[pmcid] = digest
                continue
            if pmcid in protected:
                stats["protected_documents_excluded"] += 1
                seen_documents[pmcid] = digest
                continue
            if args.limit_documents and stats["documents_included"] >= args.limit_documents:
                break

            document_records: list[dict[str, Any]] = []
            seen_paragraphs: set[str] = set()
            for self_ref, item_label, text in paragraphs:
                if not text or len(text.split()) < args.min_words or len(text) > args.max_chars:
                    stats["paragraphs_excluded_by_length"] += 1
                    continue
                paragraph_digest = hashlib.sha256(text.encode("utf-8")).hexdigest()
                if paragraph_digest in seen_paragraphs:
                    stats["duplicate_paragraphs"] += 1
                    continue
                seen_paragraphs.add(paragraph_digest)
                document_records.append(
                    {
                        "document_id": pmcid,
                        "paragraph_id": stable_id(pmcid, self_ref, text),
                        "text": text,
                        "source_path": str(path.resolve()),
                        "docling_self_ref": self_ref,
                        "docling_label": item_label,
                        "source_format": input_format,
                    }
                )
                if len(document_records) >= args.max_paragraphs_per_document:
                    break
            seen_documents[pmcid] = digest
            if not document_records:
                stats["documents_without_eligible_paragraphs"] += 1
                continue
            for record in document_records:
                output_stream.write(
                    json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n"
                )
            output_stream.flush()
            stats["documents_included"] += 1
            stats["paragraphs_included"] += len(document_records)
            if (
                stats["documents_included"] == 1
                or stats["documents_included"] % args.progress_every == 0
                or (
                    args.limit_documents
                    and stats["documents_included"] == args.limit_documents
                )
            ):
                print(
                    f"[{stats['documents_included']}/{args.limit_documents or '?'}] "
                    f"{pmcid} paragraphs={len(document_records)} "
                    f"total_paragraphs={stats['paragraphs_included']}",
                    flush=True,
                )
    finally:
        output_stream.close()

    summary = {
        "input_dir": str(args.input_dir.resolve()),
        "output": str(args.output.resolve()),
        "input_format": input_format,
        "protected_document_ids": sorted(protected),
        "included_docling_labels": sorted(allowed_labels),
        "statistics": dict(stats),
    }
    args.output.with_suffix(args.output.suffix + ".metadata.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
