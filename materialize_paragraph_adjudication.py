#!/usr/bin/env python3
"""Materialize policy-resolved entities as one validated paragraph review CSV."""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from validate_paragraph_review import validate_review


REVIEWER = "GPT + Claude + documented policy adjudication"


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def load_csv(path: Path) -> tuple[list[str], list[dict[str, str]]]:
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames is None:
            raise ValueError(f"CSV has no header: {path}")
        return list(reader.fieldnames), list(reader)


def write_csv(path: Path, headers: list[str], rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=headers)
        writer.writeheader()
        writer.writerows(rows)


def materialize(
    original_rows: list[dict[str, str]],
    entity_rows: list[dict[str, str]],
) -> tuple[list[dict[str, str]], list[dict[str, Any]]]:
    original_by_id = {row["paragraph_id"]: row for row in original_rows}
    entities_by_id: dict[str, list[dict[str, Any]]] = defaultdict(list)
    flat_entities: list[dict[str, Any]] = []

    for row in entity_rows:
        paragraph_id = row["paragraph_id"]
        if paragraph_id not in original_by_id:
            raise ValueError(f"Unknown paragraph_id in resolved entities: {paragraph_id}")
        paragraph = original_by_id[paragraph_id]["paragraph_text"]
        start = int(row["start_char"])
        end = int(row["end_char"])
        text = row["entity_text"]
        actual = paragraph[start:end]
        if actual != text:
            raise ValueError(
                f"Entity text/offset mismatch in {paragraph_id}: "
                f"expected {text!r}, found {actual!r}"
            )
        entity = {
            "text": text,
            "start_char": start,
            "end_char": end,
            "broad_type": row["broad_type"],
            "fine_type": row["fine_type"],
            "concept_id": row["concept_id"],
            "source": row["source"],
        }
        entities_by_id[paragraph_id].append(entity)
        flat_entities.append(
            {
                "paragraph_id": paragraph_id,
                "document_id": row["document_id"],
                **entity,
                "resolution_method": row["resolution_method"],
                "policy_rule_id": row["policy_rule_id"],
                "rationale": row["rationale"],
            }
        )

    output_rows: list[dict[str, str]] = []
    for original in original_rows:
        paragraph_id = original["paragraph_id"]
        entities = sorted(
            entities_by_id.get(paragraph_id, []),
            key=lambda item: (
                item["start_char"], item["end_char"], item["broad_type"],
                item["fine_type"], item["concept_id"],
            ),
        )
        reviewed = dict(original)
        reviewed.update(
            {
                "review_status": "complete",
                "reviewed_entities_json": json.dumps(
                    entities, ensure_ascii=False, separators=(",", ":")
                ),
                "reviewer": REVIEWER,
                "review_notes": (
                    "Non-expert silver annotation created from two independent "
                    "LLM reviews and documented paragraph policy adjudication."
                ),
            }
        )
        output_rows.append(reviewed)
    return output_rows, flat_entities


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--original", type=Path, required=True)
    parser.add_argument("--entities", type=Path, required=True)
    parser.add_argument("--taxonomy", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    for path in (args.original, args.entities, args.taxonomy):
        if not path.is_file():
            raise SystemExit(f"File not found: {path}")
    headers, original_rows = load_csv(args.original)
    _, entity_rows = load_csv(args.entities)
    output_rows, flat_entities = materialize(original_rows, entity_rows)

    output_dir = args.output_dir.resolve()
    review_path = output_dir / "final_adjudicated_review.csv"
    write_csv(review_path, headers, output_rows)
    jsonl_path = output_dir / "final_adjudicated_entities.jsonl"
    with jsonl_path.open("w", encoding="utf-8") as stream:
        for entity in flat_entities:
            stream.write(json.dumps(entity, ensure_ascii=False) + "\n")

    validation = validate_review(args.original, review_path, args.taxonomy)
    summary = {
        "generated_at": utc_now(),
        "status": "complete_nonexpert_silver",
        "original_batch": str(args.original.resolve()),
        "resolved_entities": str(args.entities.resolve()),
        "review_csv": str(review_path),
        "entity_jsonl": str(jsonl_path),
        "validation": validation,
        "expert_gold": False,
    }
    summary_path = output_dir / "final_adjudication_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
