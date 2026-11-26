#!/usr/bin/env python3
"""Validate and compare two exhaustive paragraph NER reviews."""

from __future__ import annotations

import argparse
import csv
import json
import shutil
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from validate_paragraph_review import load_csv, validate_review


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def entities(row: dict[str, str]) -> list[dict[str, Any]]:
    if row["review_status"].strip().casefold() != "complete":
        return []
    return json.loads(row["reviewed_entities_json"])


def span_type_key(entity: dict[str, Any]) -> tuple[int, int, str]:
    return (
        int(entity["start_char"]),
        int(entity["end_char"]),
        str(entity["broad_type"]),
    )


def metadata_key(entity: dict[str, Any]) -> tuple[str, str]:
    return str(entity["fine_type"]), str(entity["concept_id"])


def compare_paragraph(
    original: dict[str, str],
    first: dict[str, str],
    second: dict[str, str],
    first_label: str,
    second_label: str,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    first_map = {span_type_key(entity): entity for entity in entities(first)}
    second_map = {span_type_key(entity): entity for entity in entities(second)}
    if len(first_map) != len(entities(first)):
        raise ValueError(f"Duplicate boundary/type in {first_label}: {original['paragraph_id']}")
    if len(second_map) != len(entities(second)):
        raise ValueError(f"Duplicate boundary/type in {second_label}: {original['paragraph_id']}")

    first_keys = set(first_map)
    second_keys = set(second_map)
    shared = first_keys & second_keys
    union = first_keys | second_keys
    metadata_conflicts = sum(
        metadata_key(first_map[key]) != metadata_key(second_map[key]) for key in shared
    )
    paragraph = {
        "paragraph_id": original["paragraph_id"],
        "document_id": original["document_id"],
        "sampling_stratum": original["sampling_stratum"],
        "suggested_entity_count": original["suggested_entity_count"],
        f"{first_label}_entity_count": len(first_map),
        f"{second_label}_entity_count": len(second_map),
        "shared_boundary_type": len(shared),
        f"{first_label}_only": len(first_keys - second_keys),
        f"{second_label}_only": len(second_keys - first_keys),
        "metadata_conflicts": metadata_conflicts,
        "boundary_type_jaccard": round(len(shared) / len(union), 6) if union else 1.0,
        "exact_entity_set_agreement": first_map == second_map,
        "paragraph_text": original["paragraph_text"],
    }

    comparison_rows: list[dict[str, Any]] = []
    for key in sorted(union):
        first_entity = first_map.get(key)
        second_entity = second_map.get(key)
        if first_entity is None:
            status = f"{second_label}_only"
        elif second_entity is None:
            status = f"{first_label}_only"
        elif metadata_key(first_entity) == metadata_key(second_entity):
            status = "exact_metadata_agreement"
        else:
            status = "metadata_conflict"
        entity = first_entity or second_entity
        assert entity is not None
        comparison_rows.append(
            {
                "paragraph_id": original["paragraph_id"],
                "document_id": original["document_id"],
                "sampling_stratum": original["sampling_stratum"],
                "entity_text": entity["text"],
                "start_char": key[0],
                "end_char": key[1],
                "broad_type": key[2],
                "comparison_status": status,
                f"{first_label}_fine_type": (
                    first_entity["fine_type"] if first_entity else ""
                ),
                f"{first_label}_concept_id": (
                    first_entity["concept_id"] if first_entity else ""
                ),
                f"{first_label}_source": (
                    first_entity["source"] if first_entity else ""
                ),
                f"{second_label}_fine_type": (
                    second_entity["fine_type"] if second_entity else ""
                ),
                f"{second_label}_concept_id": (
                    second_entity["concept_id"] if second_entity else ""
                ),
                f"{second_label}_source": (
                    second_entity["source"] if second_entity else ""
                ),
                "context": original["paragraph_text"],
            }
        )
    return paragraph, comparison_rows


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        raise ValueError(f"Refusing to write empty CSV: {path}")
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def parse_review(value: str) -> tuple[str, Path]:
    if "=" not in value:
        raise argparse.ArgumentTypeError("Review must use LABEL=PATH")
    label, path = value.split("=", 1)
    label = label.strip().casefold()
    if not label or not label.replace("_", "").isalnum():
        raise argparse.ArgumentTypeError(f"Invalid label: {label!r}")
    return label, Path(path)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--original", type=Path, required=True)
    parser.add_argument("--taxonomy", type=Path, required=True)
    parser.add_argument("--review", type=parse_review, action="append", required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    if len(args.review) != 2:
        parser.error("Exactly two --review LABEL=PATH values are required")
    if args.review[0][0] == args.review[1][0]:
        parser.error("Reviewer labels must differ")
    return args


def main() -> int:
    args = parse_args()
    original_headers, original_rows = load_csv(args.original)
    validated: list[tuple[str, Path, list[dict[str, str]]]] = []
    for label, path in args.review:
        result = validate_review(args.original, path, args.taxonomy)
        _, rows = load_csv(path)
        validated.append((label, path, rows))
        print(f"validated {label}: {json.dumps(result, sort_keys=True)}")

    first_label, first_path, first_rows = validated[0]
    second_label, second_path, second_rows = validated[1]
    paragraph_rows: list[dict[str, Any]] = []
    entity_rows: list[dict[str, Any]] = []
    for original, first, second in zip(
        original_rows, first_rows, second_rows, strict=True
    ):
        paragraph, comparisons = compare_paragraph(
            original, first, second, first_label, second_label
        )
        paragraph_rows.append(paragraph)
        entity_rows.extend(comparisons)

    output_dir = args.output_dir.resolve()
    received = output_dir / "received_reviews"
    received.mkdir(parents=True, exist_ok=True)
    shutil.copy2(first_path, received / f"{first_label}_review.csv")
    shutil.copy2(second_path, received / f"{second_label}_review.csv")
    write_csv(output_dir / "paragraph_comparison.csv", paragraph_rows)
    write_csv(output_dir / "entity_comparison.csv", entity_rows)

    status_counts = Counter(row["comparison_status"] for row in entity_rows)
    first_total = sum(int(row[f"{first_label}_entity_count"]) for row in paragraph_rows)
    second_total = sum(int(row[f"{second_label}_entity_count"]) for row in paragraph_rows)
    shared = sum(int(row["shared_boundary_type"]) for row in paragraph_rows)
    union = sum(
        int(row["shared_boundary_type"])
        + int(row[f"{first_label}_only"])
        + int(row[f"{second_label}_only"])
        for row in paragraph_rows
    )
    summary = {
        "generated_at": utc_now(),
        "review_unit": "complete_paragraph",
        "paragraphs": len(paragraph_rows),
        "reviewers": {
            first_label: sorted({row["reviewer"] for row in first_rows}),
            second_label: sorted({row["reviewer"] for row in second_rows}),
        },
        "entity_counts": {first_label: first_total, second_label: second_total},
        "paragraphs_with_exact_entity_set_agreement": sum(
            str(row["exact_entity_set_agreement"]).casefold() == "true"
            for row in paragraph_rows
        ),
        "shared_boundary_type_entities": shared,
        "boundary_type_union": union,
        "boundary_type_jaccard": round(shared / union, 6) if union else 1.0,
        "entity_comparison_status": dict(sorted(status_counts.items())),
        "metadata_conflicts_on_shared_spans": status_counts["metadata_conflict"],
        "recommendation": (
            "Do not continue remaining batches until annotation-scope differences "
            "in this pilot are resolved."
        ),
    }
    (output_dir / "comparison_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
