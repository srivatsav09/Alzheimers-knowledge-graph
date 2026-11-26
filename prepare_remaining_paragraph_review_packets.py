#!/usr/bin/env python3
"""Package untouched paragraph batches 2--8 with the self-contained V2.1 prompt."""

from __future__ import annotations

import argparse
import csv
import json
import shutil
from datetime import datetime, timezone
from pathlib import Path

from sample_paragraphs_for_exhaustive_review import REVIEW_FIELDS, review_prompt


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def load_csv(path: Path) -> tuple[list[str], list[dict[str, str]]]:
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames is None:
            raise ValueError(f"CSV has no header: {path}")
        return list(reader.fieldnames), list(reader)


def prepare_packets(
    input_dir: Path,
    taxonomy_path: Path,
    output_dir: Path,
    first_batch: int = 2,
    last_batch: int = 8,
) -> dict:
    taxonomy = json.loads(taxonomy_path.read_text(encoding="utf-8"))
    prompt = review_prompt(taxonomy)
    output_dir.mkdir(parents=True, exist_ok=True)

    expected_headers: list[str] | None = None
    packet_records: list[dict] = []
    for batch_number in range(first_batch, last_batch + 1):
        name = f"paragraph_review_batch_{batch_number:03d}.csv"
        source = input_dir / name
        if not source.is_file():
            raise ValueError(f"Missing source batch: {source}")
        headers, rows = load_csv(source)
        if expected_headers is None:
            expected_headers = headers
        elif headers != expected_headers:
            raise ValueError(f"Header mismatch in {source}")
        if len(rows) != 25:
            raise ValueError(f"Expected 25 rows in {source}, found {len(rows)}")
        for row_number, row in enumerate(rows, start=2):
            populated = [field for field in REVIEW_FIELDS if row[field].strip()]
            if populated:
                raise ValueError(
                    f"Review fields already populated in {source} row {row_number}: "
                    + ", ".join(populated)
                )

        packet_dir = output_dir / f"batch_{batch_number:03d}"
        packet_dir.mkdir(parents=True, exist_ok=True)
        destination = packet_dir / name
        shutil.copy2(source, destination)
        prompt_path = packet_dir / "LLM_PARAGRAPH_REVIEW_PROMPT_V2_1.md"
        prompt_path.write_text(prompt, encoding="utf-8")
        packet_records.append(
            {
                "batch": batch_number,
                "rows": len(rows),
                "csv": str(destination.resolve()),
                "prompt": str(prompt_path.resolve()),
                "review_mode": "two independent blind non-expert reviews",
                "status": "ready_for_review",
            }
        )

    manifest = {
        "generated_at": utc_now(),
        "policy_version": "2.1",
        "first_batch": first_batch,
        "last_batch": last_batch,
        "packet_count": len(packet_records),
        "paragraph_count": sum(item["rows"] for item in packet_records),
        "instructions": (
            "Send each batch CSV and its prompt independently to GPT and Claude. "
            "Do not show either model the other model's review."
        ),
        "packets": packet_records,
    }
    (output_dir / "review_packet_manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )
    (output_dir / "README.md").write_text(
        "# Remaining paragraph review packets\n\n"
        "Each batch directory contains one untouched 25-paragraph CSV and the "
        "self-contained V2.1 review prompt. Send both files to GPT and Claude "
        "in separate conversations. Ask each model to return the completed CSV "
        "without changing source columns or row order. These are non-expert "
        "silver reviews.\n",
        encoding="utf-8",
    )
    return manifest


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--taxonomy", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--first-batch", type=int, default=2)
    parser.add_argument("--last-batch", type=int, default=8)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if not args.input_dir.is_dir():
        raise SystemExit(f"Input directory not found: {args.input_dir}")
    if not args.taxonomy.is_file():
        raise SystemExit(f"Taxonomy not found: {args.taxonomy}")
    if args.first_batch < 1 or args.last_batch < args.first_batch:
        raise SystemExit("Invalid batch range")
    manifest = prepare_packets(
        args.input_dir.resolve(),
        args.taxonomy.resolve(),
        args.output_dir.resolve(),
        args.first_batch,
        args.last_batch,
    )
    print(json.dumps(manifest, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
