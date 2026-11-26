#!/usr/bin/env python3
"""Evaluate NER predictions against the canonical Alzheimer silver dataset.

The evaluator is deliberately model-independent. Predictions from GLiNER,
spaCy, or a rule system use the same character-offset JSONL contract and are
scored with the same exact-match rules.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    with path.open(encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            try:
                value = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON at {path}:{line_number}") from exc
            if not isinstance(value, dict):
                raise ValueError(f"Record at {path}:{line_number} is not an object")
            records.append(value)
    return records


def record_key(record: dict[str, Any]) -> tuple[str, str]:
    return str(record.get("document_id") or ""), str(record.get("paragraph_id") or "")


def span_key(entity: dict[str, Any], *, typed: bool) -> tuple[Any, ...]:
    base: tuple[Any, ...] = (int(entity["start_char"]), int(entity["end_char"]))
    return (*base, str(entity["broad_type"])) if typed else base


def nested_keys(entities: list[dict[str, Any]]) -> set[tuple[Any, ...]]:
    """Return typed spans participating in a proper containment relation."""
    nested: set[tuple[Any, ...]] = set()
    for index, left in enumerate(entities):
        left_start, left_end = int(left["start_char"]), int(left["end_char"])
        for right in entities[index + 1 :]:
            right_start, right_end = int(right["start_char"]), int(right["end_char"])
            if (left_start <= right_start and left_end >= right_end) or (
                right_start <= left_start and right_end >= left_end
            ):
                if (left_start, left_end) != (right_start, right_end):
                    nested.add(span_key(left, typed=True))
                    nested.add(span_key(right, typed=True))
    return nested


def metrics(tp: int, fp: int, fn: int) -> dict[str, float | int]:
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {
        "true_positive": tp,
        "false_positive": fp,
        "false_negative": fn,
        "precision": precision,
        "recall": recall,
        "f1": f1,
    }


def validate_entities(
    *,
    entities: object,
    text: str,
    location: str,
    require_type: bool,
) -> list[dict[str, Any]]:
    if not isinstance(entities, list):
        raise ValueError(f"{location}: entities/predictions must be a list")
    normalized: list[dict[str, Any]] = []
    seen: set[tuple[Any, ...]] = set()
    for index, raw in enumerate(entities):
        if not isinstance(raw, dict):
            raise ValueError(f"{location}: entity {index} is not an object")
        try:
            start, end = int(raw["start_char"]), int(raw["end_char"])
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"{location}: entity {index} has invalid offsets") from exc
        if start < 0 or end <= start or end > len(text):
            raise ValueError(f"{location}: entity {index} offsets [{start}, {end}) are invalid")
        broad_type = str(raw.get("broad_type") or "")
        if require_type and not broad_type:
            raise ValueError(f"{location}: entity {index} lacks broad_type")
        supplied_text = raw.get("text")
        if supplied_text is not None and str(supplied_text) != text[start:end]:
            raise ValueError(f"{location}: entity {index} text does not match its offsets")
        entity = {**raw, "start_char": start, "end_char": end, "broad_type": broad_type}
        key = span_key(entity, typed=True)
        if key in seen:
            raise ValueError(f"{location}: duplicate prediction/entity {key}")
        seen.add(key)
        normalized.append(entity)
    return normalized


def evaluate(
    gold_records: list[dict[str, Any]], prediction_records: list[dict[str, Any]]
) -> dict[str, Any]:
    gold_by_key: dict[tuple[str, str], dict[str, Any]] = {}
    for record in gold_records:
        key = record_key(record)
        if not all(key) or key in gold_by_key:
            raise ValueError(f"Invalid or duplicate gold record key: {key}")
        gold_by_key[key] = record

    predictions_by_key: dict[tuple[str, str], dict[str, Any]] = {}
    for record in prediction_records:
        key = record_key(record)
        if not all(key) or key in predictions_by_key:
            raise ValueError(f"Invalid or duplicate prediction record key: {key}")
        if key not in gold_by_key:
            raise ValueError(f"Prediction has no matching gold paragraph: {key}")
        predictions_by_key[key] = record

    missing = sorted(set(gold_by_key) - set(predictions_by_key))
    if missing:
        raise ValueError(f"Predictions omit {len(missing)} gold paragraphs; first missing={missing[0]}")

    typed_tp = typed_fp = typed_fn = 0
    boundary_tp = boundary_fp = boundary_fn = 0
    nested_tp = nested_fp = nested_fn = 0
    per_type: dict[str, Counter[str]] = defaultdict(Counter)
    source_counts: dict[str, Counter[str]] = defaultdict(Counter)
    paragraph_counts: Counter[str] = Counter()

    for key, gold_record in gold_by_key.items():
        text = str(gold_record.get("text") or "")
        prediction_record = predictions_by_key[key]
        prediction_text = prediction_record.get("text")
        if prediction_text is not None and str(prediction_text) != text:
            raise ValueError(f"Prediction text differs from gold text for {key}")
        gold = validate_entities(
            entities=gold_record.get("entities"), text=text, location=f"gold {key}", require_type=True
        )
        predicted = validate_entities(
            entities=prediction_record.get("predictions"),
            text=text,
            location=f"prediction {key}",
            require_type=True,
        )

        gold_typed = {span_key(entity, typed=True) for entity in gold}
        pred_typed = {span_key(entity, typed=True) for entity in predicted}
        gold_boundary = {span_key(entity, typed=False) for entity in gold}
        pred_boundary = {span_key(entity, typed=False) for entity in predicted}
        typed_tp += len(gold_typed & pred_typed)
        typed_fp += len(pred_typed - gold_typed)
        typed_fn += len(gold_typed - pred_typed)
        boundary_tp += len(gold_boundary & pred_boundary)
        boundary_fp += len(pred_boundary - gold_boundary)
        boundary_fn += len(gold_boundary - pred_boundary)

        gold_nested = nested_keys(gold)
        pred_nested = nested_keys(predicted)
        nested_tp += len(gold_nested & pred_nested)
        nested_fp += len(pred_nested - gold_nested)
        nested_fn += len(gold_nested - pred_nested)

        labels = {str(entity["broad_type"]) for entity in [*gold, *predicted]}
        for label in labels:
            gold_label = {item for item in gold_typed if item[2] == label}
            pred_label = {item for item in pred_typed if item[2] == label}
            per_type[label]["tp"] += len(gold_label & pred_label)
            per_type[label]["fp"] += len(pred_label - gold_label)
            per_type[label]["fn"] += len(gold_label - pred_label)

        for entity in gold:
            source = str(entity.get("source") or "unknown")
            if span_key(entity, typed=True) in pred_typed:
                source_counts[source]["tp"] += 1
            else:
                source_counts[source]["fn"] += 1
        paragraph_counts["paragraphs"] += 1
        paragraph_counts["gold_entities"] += len(gold)
        paragraph_counts["predicted_entities"] += len(predicted)
        paragraph_counts["zero_gold_paragraphs"] += int(not gold)

    return {
        "generated_at": utc_now(),
        "paragraph_counts": dict(paragraph_counts),
        "exact_span_and_type": metrics(typed_tp, typed_fp, typed_fn),
        "exact_boundary_only": metrics(boundary_tp, boundary_fp, boundary_fn),
        "nested_span_and_type": metrics(nested_tp, nested_fp, nested_fn),
        "per_broad_type": {
            label: metrics(values["tp"], values["fp"], values["fn"])
            for label, values in sorted(per_type.items())
        },
        "gold_recall_by_annotation_source": {
            source: {
                **metrics(values["tp"], 0, values["fn"]),
                "gold_count": values["tp"] + values["fn"],
            }
            for source, values in sorted(source_counts.items())
        },
    }


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate standardized NER prediction JSONL.")
    parser.add_argument("--gold", type=Path, required=True)
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    report = evaluate(read_jsonl(args.gold), read_jsonl(args.predictions))
    write_json(args.output, report)
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
