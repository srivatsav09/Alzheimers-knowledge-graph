#!/usr/bin/env python3
"""Select a balanced, risk-aware batch of weak NER candidates for review."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable


RISK_WEIGHTS = {
    "concept_pending_review": 4.0,
    "unverified_concept_id": 3.0,
    "acronym": 2.5,
    "nested_or_overlapping": 2.0,
    "single_token": 1.0,
}
REVIEW_FIELDS = (
    "review_decision",
    "corrected_text",
    "corrected_start_char",
    "corrected_end_char",
    "corrected_broad_type",
    "corrected_fine_type",
    "corrected_concept_id",
    "reviewer",
    "review_notes",
)


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def load_candidates(paths: Iterable[Path]) -> list[dict[str, Any]]:
    unique: dict[tuple[Any, ...], dict[str, Any]] = {}
    for path in paths:
        with path.open(encoding="utf-8-sig") as stream:
            for line_number, line in enumerate(stream, 1):
                if not line.strip():
                    continue
                try:
                    candidate = json.loads(line)
                except json.JSONDecodeError as exc:
                    raise ValueError(f"Invalid JSON at {path}:{line_number}: {exc}") from exc
                required = {
                    "document_id",
                    "start_char",
                    "end_char",
                    "text",
                    "broad_type",
                    "fine_type",
                    "concept_id",
                }
                missing = required - set(candidate)
                if missing:
                    raise ValueError(f"{path}:{line_number} is missing {sorted(missing)}")
                key = (
                    candidate["document_id"],
                    candidate["start_char"],
                    candidate["end_char"],
                    candidate["concept_id"],
                )
                unique[key] = candidate
    return list(unique.values())


def exclude_documents(
    candidates: list[dict[str, Any]], document_ids: Iterable[str]
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Separate candidates belonging to explicitly excluded source documents."""
    excluded_ids = {str(value).strip() for value in document_ids if str(value).strip()}
    retained: list[dict[str, Any]] = []
    excluded: list[dict[str, Any]] = []
    for candidate in candidates:
        destination = (
            excluded
            if str(candidate.get("document_id") or "") in excluded_ids
            else retained
        )
        destination.append(candidate)
    return retained, excluded


def normalized_surface(candidate: dict[str, Any]) -> str:
    return " ".join(str(candidate["text"]).casefold().split())


def risk_score(candidate: dict[str, Any]) -> float:
    flags = candidate.get("risk_flags") or []
    score = sum(RISK_WEIGHTS.get(str(flag), 0.0) for flag in flags)
    confidence = candidate.get("confidence")
    if isinstance(confidence, (int, float)):
        score += max(0.0, 1.0 - float(confidence)) * 5.0
    return round(score, 4)


def review_id(candidate: dict[str, Any]) -> str:
    value = "|".join(
        str(candidate[field])
        for field in ("document_id", "start_char", "end_char", "concept_id")
    )
    return hashlib.sha256(value.encode("utf-8")).hexdigest()[:16]


def prepare(candidate: dict[str, Any]) -> dict[str, Any]:
    result = dict(candidate)
    result["review_id"] = review_id(candidate)
    result["sampling_risk_score"] = risk_score(candidate)
    for field in REVIEW_FIELDS:
        result.setdefault(field, "")
    return result


def select_candidates(
    candidates: list[dict[str, Any]],
    size: int,
    min_per_type: int,
    max_per_surface: int,
    seed: int,
) -> list[dict[str, Any]]:
    if size <= 0 or min_per_type < 0 or max_per_surface < 1:
        raise ValueError("size/max_per_surface must be positive and min_per_type non-negative")
    rng = random.Random(seed)
    prepared = [prepare(candidate) for candidate in candidates]
    rng.shuffle(prepared)
    type_groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for candidate in prepared:
        type_groups[str(candidate["broad_type"])].append(candidate)
    for group in type_groups.values():
        group.sort(key=lambda item: item["sampling_risk_score"], reverse=True)

    selected: list[dict[str, Any]] = []
    selected_ids: set[str] = set()
    type_counts: Counter[str] = Counter()
    document_counts: Counter[str] = Counter()
    surface_counts: Counter[str] = Counter()

    def add(candidate: dict[str, Any]) -> bool:
        identifier = candidate["review_id"]
        surface = normalized_surface(candidate)
        if identifier in selected_ids or surface_counts[surface] >= max_per_surface:
            return False
        selected.append(candidate)
        selected_ids.add(identifier)
        type_counts[str(candidate["broad_type"])] += 1
        document_counts[str(candidate["document_id"])] += 1
        surface_counts[surface] += 1
        return True

    # First guarantee broad-type representation where candidates exist.
    for broad_type in sorted(type_groups):
        for candidate in type_groups[broad_type]:
            if type_counts[broad_type] >= min_per_type or len(selected) >= size:
                break
            add(candidate)

    # Then dynamically favor risk, underrepresented documents/types, and new surfaces.
    while len(selected) < size:
        remaining = [item for item in prepared if item["review_id"] not in selected_ids]
        eligible = [
            item
            for item in remaining
            if surface_counts[normalized_surface(item)] < max_per_surface
        ]
        if not eligible:
            break

        def priority(item: dict[str, Any]) -> tuple[float, str]:
            type_bonus = 3.0 / (1 + type_counts[str(item["broad_type"])])
            document_bonus = 2.0 / (1 + document_counts[str(item["document_id"])])
            surface_bonus = 1.0 / (1 + surface_counts[normalized_surface(item)])
            return (
                item["sampling_risk_score"] + type_bonus + document_bonus + surface_bonus,
                item["review_id"],
            )

        add(max(eligible, key=priority))
    return selected


def write_jsonl(path: Path, records: Iterable[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as stream:
        for record in records:
            stream.write(json.dumps(record, ensure_ascii=False) + "\n")


def write_csv(path: Path, records: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    preferred = [
        "review_id",
        "document_id",
        "text",
        "broad_type",
        "fine_type",
        "concept_id",
        "match_source",
        "confidence",
        "sampling_risk_score",
        "risk_flags",
        "context",
        *REVIEW_FIELDS,
    ]
    all_fields = {key for record in records for key in record}
    fieldnames = [field for field in preferred if field in all_fields]
    fieldnames.extend(sorted(all_fields - set(fieldnames)))
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        writer.writeheader()
        for record in records:
            row = dict(record)
            row["risk_flags"] = ";".join(str(value) for value in row.get("risk_flags", []))
            writer.writerow(row)


def summary(records: list[dict[str, Any]], available: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "generated_at": utc_now(),
        "available_candidates": len(available),
        "selected_candidates": len(records),
        "available_documents": len({item["document_id"] for item in available}),
        "selected_documents": len({item["document_id"] for item in records}),
        "selected_by_broad_type": dict(
            sorted(Counter(str(item["broad_type"]) for item in records).items())
        ),
        "selected_by_risk_flag": dict(
            sorted(
                Counter(
                    str(flag)
                    for item in records
                    for flag in (item.get("risk_flags") or [])
                ).items()
            )
        ),
        "review_instructions": {
            "review_decision": ["accept", "reject", "modify"],
            "accept": "The span boundary, broad type, fine type, and concept ID are correct.",
            "reject": "The text is not an instance of the proposed concept.",
            "modify": (
                "Fill the corrected fields that need to change and explain why. "
                "When changing a boundary, provide corrected_text, "
                "corrected_start_char, and corrected_end_char."
            ),
        },
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, action="append", required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--size", type=int, default=100)
    parser.add_argument("--min-per-type", type=int, default=3)
    parser.add_argument("--max-per-surface", type=int, default=3)
    parser.add_argument("--seed", type=int, default=675)
    parser.add_argument(
        "--exclude-document",
        action="append",
        default=[],
        help="Document ID to exclude; may be supplied more than once",
    )
    args = parser.parse_args()
    missing = [path for path in args.input if not path.is_file()]
    if missing:
        parser.error("Input file(s) not found: " + ", ".join(str(path) for path in missing))
    return args


def main() -> int:
    args = parse_args()
    loaded_candidates = load_candidates(args.input)
    candidates, excluded_candidates = exclude_documents(
        loaded_candidates, args.exclude_document
    )
    if not candidates:
        raise SystemExit("No candidates remain after document exclusions")
    selected = select_candidates(
        candidates,
        size=args.size,
        min_per_type=args.min_per_type,
        max_per_surface=args.max_per_surface,
        seed=args.seed,
    )
    output_dir = args.output_dir.resolve()
    jsonl_path = output_dir / "review_batch.jsonl"
    csv_path = output_dir / "review_batch.csv"
    summary_path = output_dir / "review_summary.json"
    write_jsonl(jsonl_path, selected)
    write_csv(csv_path, selected)
    report = summary(selected, candidates)
    report.update(
        {
            "loaded_candidates_before_exclusion": len(loaded_candidates),
            "excluded_document_ids": sorted(set(args.exclude_document)),
            "excluded_candidate_count": len(excluded_candidates),
            "seed": args.seed,
            "requested_size": args.size,
            "min_per_type": args.min_per_type,
            "max_per_surface": args.max_per_surface,
        }
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(json.dumps(report, indent=2, ensure_ascii=False))
    print(f"jsonl={jsonl_path}")
    print(f"csv={csv_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
