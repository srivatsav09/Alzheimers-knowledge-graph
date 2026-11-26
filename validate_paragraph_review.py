#!/usr/bin/env python3
"""Validate one completed exhaustive paragraph NER review CSV."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

from sample_paragraphs_for_exhaustive_review import REVIEW_FIELDS


ALLOWED_REVIEW_STATUS = {"complete", "defer"}
ALLOWED_ENTITY_SOURCES = {
    "accepted_suggestion",
    "modified_suggestion",
    "added_missed",
}
ENTITY_FIELDS = {
    "text",
    "start_char",
    "end_char",
    "broad_type",
    "fine_type",
    "concept_id",
    "source",
}


def load_csv(path: Path) -> tuple[list[str], list[dict[str, str]]]:
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames is None:
            raise ValueError(f"CSV has no header: {path}")
        return list(reader.fieldnames), list(reader)


def parse_entities(
    raw: str,
    paragraph_text: str,
    paragraph_id: str,
    allowed_types: dict[str, set[str]],
) -> list[dict[str, Any]]:
    try:
        entities = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise ValueError(
            f"Invalid reviewed_entities_json for paragraph_id={paragraph_id}: {exc}"
        ) from exc
    if not isinstance(entities, list):
        raise ValueError(f"Entity review must be a JSON list: {paragraph_id}")
    seen: set[tuple[Any, ...]] = set()
    for position, entity in enumerate(entities, 1):
        if not isinstance(entity, dict):
            raise ValueError(f"Entity {position} is not an object: {paragraph_id}")
        missing = sorted(ENTITY_FIELDS - set(entity))
        extra = sorted(set(entity) - ENTITY_FIELDS)
        if missing or extra:
            raise ValueError(
                f"Entity {position} field mismatch in {paragraph_id}: "
                f"missing={missing}, extra={extra}"
            )
        if not isinstance(entity["start_char"], int) or not isinstance(
            entity["end_char"], int
        ):
            raise ValueError(f"Entity offsets must be integers: {paragraph_id}")
        start = entity["start_char"]
        end = entity["end_char"]
        if start < 0 or end <= start or end > len(paragraph_text):
            raise ValueError(f"Invalid entity offsets [{start}, {end}): {paragraph_id}")
        actual = paragraph_text[start:end]
        if actual != entity["text"]:
            raise ValueError(
                f"Entity text/offset mismatch in {paragraph_id}: "
                f"expected {entity['text']!r}, found {actual!r}"
            )
        broad_type = entity["broad_type"]
        if broad_type not in allowed_types:
            raise ValueError(
                f"Unknown broad_type {broad_type!r}: {paragraph_id}"
            )
        for field in ("fine_type", "concept_id"):
            if not isinstance(entity[field], str) or not entity[field].strip():
                raise ValueError(f"Entity {field} is empty: {paragraph_id}")
        if entity["fine_type"] not in allowed_types[broad_type]:
            raise ValueError(
                f"Invalid fine_type {entity['fine_type']!r} for "
                f"{broad_type!r}: {paragraph_id}"
            )
        if entity["source"] not in ALLOWED_ENTITY_SOURCES:
            raise ValueError(
                f"Invalid entity source {entity['source']!r}: {paragraph_id}"
            )
        key = (
            start,
            end,
            entity["broad_type"],
            entity["fine_type"],
            entity["concept_id"],
        )
        if key in seen:
            raise ValueError(f"Duplicate reviewed entity {key}: {paragraph_id}")
        seen.add(key)
    return entities


def validate_review(
    original_path: Path,
    review_path: Path,
    taxonomy_path: Path,
) -> dict[str, Any]:
    original_headers, original_rows = load_csv(original_path)
    review_headers, review_rows = load_csv(review_path)
    if review_headers != original_headers:
        raise ValueError("Review CSV columns or column order differ from the input batch")
    if len(review_rows) != len(original_rows):
        raise ValueError(
            f"Expected {len(original_rows)} rows, found {len(review_rows)}"
        )
    taxonomy = json.loads(taxonomy_path.read_text(encoding="utf-8"))
    allowed_types = {
        broad_type: set(details.get("fine_labels", []))
        for broad_type, details in taxonomy.get("broad_types", {}).items()
    }
    if not allowed_types:
        raise ValueError("Taxonomy has no broad_types")
    empty_fine_types = sorted(
        broad_type for broad_type, fine_types in allowed_types.items() if not fine_types
    )
    if empty_fine_types:
        raise ValueError(
            "Taxonomy broad types have no fine labels: " + ", ".join(empty_fine_types)
        )

    immutable_fields = [field for field in original_headers if field not in REVIEW_FIELDS]
    status_counts: dict[str, int] = {"complete": 0, "defer": 0}
    entity_count = 0
    for row_number, (original, reviewed) in enumerate(
        zip(original_rows, review_rows, strict=True), start=2
    ):
        for field in immutable_fields:
            if reviewed[field] != original[field]:
                raise ValueError(
                    f"Original field {field!r} changed at CSV row {row_number}"
                )
        status = reviewed["review_status"].strip().casefold()
        if status not in ALLOWED_REVIEW_STATUS:
            raise ValueError(
                f"Invalid review_status {status!r} at CSV row {row_number}"
            )
        if not reviewed["reviewer"].strip():
            raise ValueError(f"Missing reviewer at CSV row {row_number}")
        if status == "defer":
            if reviewed["reviewed_entities_json"].strip():
                raise ValueError(
                    f"Deferred row must leave reviewed_entities_json empty: row {row_number}"
                )
            if not reviewed["review_notes"].strip():
                raise ValueError(f"Deferred row needs review_notes: row {row_number}")
        else:
            if not reviewed["reviewed_entities_json"].strip():
                raise ValueError(
                    f"Complete row needs reviewed_entities_json, including []: row {row_number}"
                )
            entities = parse_entities(
                reviewed["reviewed_entities_json"],
                reviewed["paragraph_text"],
                reviewed["paragraph_id"],
                allowed_types,
            )
            entity_count += len(entities)
        status_counts[status] += 1
    return {
        "rows": len(review_rows),
        "complete": status_counts["complete"],
        "defer": status_counts["defer"],
        "reviewed_entities": entity_count,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--original", type=Path, required=True)
    parser.add_argument("--review", type=Path, required=True)
    parser.add_argument("--taxonomy", type=Path, required=True)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    for path in (args.original, args.review, args.taxonomy):
        if not path.is_file():
            raise SystemExit(f"File not found: {path}")
    result = validate_review(args.original, args.review, args.taxonomy)
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
