#!/usr/bin/env python3
"""Prepare leakage-safe silver and GLiNER pseudo-label data for the student.

Reviewed silver annotations always take precedence over teacher predictions.
Teacher records belonging to development or test PMCIDs are rejected instead
of silently entering training data.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any, Iterable


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    with path.open(encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON at {path}:{line_number}") from exc
            if not isinstance(record, dict):
                raise ValueError(f"Record at {path}:{line_number} is not an object")
            records.append(record)
    return records


def write_jsonl(path: Path, records: Iterable[dict[str, Any]]) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with path.open("w", encoding="utf-8", newline="\n") as stream:
        for record in records:
            stream.write(json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n")
            count += 1
    return count


def key(record: dict[str, Any]) -> tuple[str, str]:
    return str(record.get("document_id") or ""), str(record.get("paragraph_id") or "")


def validate_entity(entity: dict[str, Any], text: str, location: str) -> None:
    start, end = int(entity["start_char"]), int(entity["end_char"])
    if start < 0 or end <= start or end > len(text):
        raise ValueError(f"{location}: invalid span [{start}, {end})")
    if str(entity.get("text") or text[start:end]) != text[start:end]:
        raise ValueError(f"{location}: entity text does not match offsets")
    if not str(entity.get("broad_type") or ""):
        raise ValueError(f"{location}: broad_type is required")


def normalize_teacher_record(
    record: dict[str, Any],
    *,
    source: Path,
    min_score: float,
    ignore_score: float = 0.0,
    sample_weight: float = 1.0,
) -> dict[str, Any]:
    """Keep confident teacher spans as positives and uncertain ones as ignore spans.

    Spans scored in [ignore_score, min_score) are plausible entities. They must
    not be sampled as negatives, so they are stored as ``ignore_spans``.
    """
    text = str(record.get("text") or "")
    entities: list[dict[str, Any]] = []
    ignore_spans: set[tuple[int, int]] = set()
    for index, prediction in enumerate(record.get("predictions") or []):
        if not isinstance(prediction, dict):
            raise ValueError(f"{source}: prediction {index} is not an object")
        validate_entity(prediction, text, f"{source} prediction {index}")
        score = float(prediction.get("score") or 0.0)
        start, end = int(prediction["start_char"]), int(prediction["end_char"])
        if score < min_score:
            if score >= ignore_score:
                ignore_spans.add((start, end))
            continue
        entities.append(
            {
                "start_char": start,
                "end_char": end,
                "text": text[start:end],
                "broad_type": str(prediction["broad_type"]),
                "target_score": score,
                "annotation_quality": "gliner_teacher_pseudo_label",
                "source": "gliner_teacher",
            }
        )
    entities.sort(key=lambda item: (item["start_char"], -item["end_char"], item["broad_type"]))
    positive_spans = {(item["start_char"], item["end_char"]) for item in entities}
    return {
        "document_id": str(record["document_id"]),
        "paragraph_id": str(record["paragraph_id"]),
        "text": text,
        "entities": entities,
        "ignore_spans": [
            {"start_char": start, "end_char": end}
            for start, end in sorted(ignore_spans - positive_spans)
        ],
        "sample_weight": sample_weight,
        "annotation_quality": "gliner_teacher_pseudo_labels",
        "teacher_prediction_file": str(source.resolve()),
        "split": "train",
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build PubMedBERT teacher/student data.")
    parser.add_argument("--silver-dir", type=Path, required=True)
    parser.add_argument("--split-manifest", type=Path, required=True)
    parser.add_argument(
        "--teacher-predictions",
        type=Path,
        action="append",
        default=[],
        help="GLiNER prediction JSONL; may be repeated",
    )
    parser.add_argument("--min-teacher-score", type=float, default=0.80)
    parser.add_argument(
        "--ignore-teacher-score",
        type=float,
        default=0.50,
        help="Teacher spans scored in [this, --min-teacher-score) are excluded from negatives",
    )
    parser.add_argument(
        "--silver-weight",
        type=float,
        default=3.0,
        help="Loss weight for reviewed silver training records (teacher records use 1.0)",
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    if not 0.0 <= args.min_teacher_score <= 1.0:
        parser.error("--min-teacher-score must be between 0 and 1")
    if not 0.0 <= args.ignore_teacher_score <= args.min_teacher_score:
        parser.error("--ignore-teacher-score must be between 0 and --min-teacher-score")
    if args.silver_weight <= 0.0:
        parser.error("--silver-weight must be positive")
    return args


def main() -> None:
    args = parse_args()
    manifest = json.loads(args.split_manifest.read_text(encoding="utf-8"))
    assignments = {str(k): str(v) for k, v in manifest["document_assignments"].items()}
    protected = {pmcid for pmcid, split in assignments.items() if split in {"dev", "test"}}

    silver: dict[str, list[dict[str, Any]]] = {}
    silver_keys: set[tuple[str, str]] = set()
    for split in ("train", "dev", "test"):
        path = args.silver_dir / f"{split}.jsonl"
        records = read_jsonl(path)
        for record in records:
            record_key = key(record)
            if not all(record_key) or record_key in silver_keys:
                raise ValueError(f"Invalid or duplicate silver key: {record_key}")
            if assignments.get(record_key[0]) != split:
                raise ValueError(f"Silver split disagrees with manifest for {record_key}")
            for index, entity in enumerate(record.get("entities") or []):
                validate_entity(entity, str(record["text"]), f"{path} entity {index}")
                entity.setdefault("target_score", 1.0)
            if split == "train":
                record["sample_weight"] = args.silver_weight
            silver_keys.add(record_key)
        silver[split] = records

    teacher_records: list[dict[str, Any]] = []
    teacher_keys: set[tuple[str, str]] = set()
    skipped = Counter()
    for path in args.teacher_predictions:
        for raw in read_jsonl(path):
            record_key = key(raw)
            if not all(record_key):
                raise ValueError(f"Teacher prediction has invalid key in {path}: {record_key}")
            if record_key[0] in protected:
                raise ValueError(
                    f"Leakage prevented: teacher record {record_key} belongs to protected dev/test PMCID"
                )
            if record_key in silver_keys:
                skipped["reviewed_silver_precedence"] += 1
                continue
            if record_key in teacher_keys:
                raise ValueError(f"Duplicate teacher record key: {record_key}")
            normalized = normalize_teacher_record(
                raw,
                source=path,
                min_score=args.min_teacher_score,
                ignore_score=args.ignore_teacher_score,
            )
            if not normalized["entities"]:
                skipped["zero_entity_training_records"] += 1
            skipped["teacher_ignore_spans"] += len(normalized["ignore_spans"])
            teacher_records.append(normalized)
            teacher_keys.add(record_key)

    output = args.output_dir
    train_records = [*silver["train"], *teacher_records]
    counts = {
        "train": write_jsonl(output / "train.jsonl", train_records),
        "dev": write_jsonl(output / "dev.jsonl", silver["dev"]),
        "test": write_jsonl(output / "test.jsonl", silver["test"]),
    }
    summary = {
        "dataset_version": "alzheimers-pubmedbert-student-v2",
        "ignore_teacher_score": args.ignore_teacher_score,
        "silver_train_weight": args.silver_weight,
        "silver_dir": str(args.silver_dir.resolve()),
        "split_manifest": str(args.split_manifest.resolve()),
        "teacher_prediction_files": [str(path.resolve()) for path in args.teacher_predictions],
        "minimum_teacher_score": args.min_teacher_score,
        "protected_document_ids": sorted(protected),
        "record_counts": counts,
        "silver_train_records": len(silver["train"]),
        "teacher_train_records": len(teacher_records),
        "teacher_entities": sum(len(record["entities"]) for record in teacher_records),
        "teacher_record_notes": dict(skipped),
    }
    output.mkdir(parents=True, exist_ok=True)
    (output / "dataset_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
