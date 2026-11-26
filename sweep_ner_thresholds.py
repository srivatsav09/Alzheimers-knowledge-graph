#!/usr/bin/env python3
"""Select an NER confidence threshold on development predictions."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from evaluate_ner_predictions import evaluate, read_jsonl, write_json


def filtered_predictions(
    records: list[dict[str, Any]], threshold: float
) -> list[dict[str, Any]]:
    output: list[dict[str, Any]] = []
    for record in records:
        predictions = record.get("predictions")
        if not isinstance(predictions, list):
            raise ValueError("Prediction records must contain a predictions list")
        retained: list[dict[str, Any]] = []
        for prediction in predictions:
            if not isinstance(prediction, dict) or prediction.get("score") is None:
                raise ValueError("Every prediction must contain a numeric score")
            if float(prediction["score"]) >= threshold:
                retained.append(prediction)
        output.append({**record, "predictions": retained})
    return output


def write_jsonl(path: Path, records: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as stream:
        for record in records:
            stream.write(json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gold", type=Path, required=True)
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--thresholds",
        type=float,
        nargs="+",
        default=[0.10, 0.20, 0.30, 0.40, 0.50],
    )
    args = parser.parse_args()
    if any(not 0 <= value <= 1 for value in args.thresholds):
        parser.error("Every threshold must be between 0 and 1")
    return args


def main() -> None:
    args = parse_args()
    gold = read_jsonl(args.gold)
    raw_predictions = read_jsonl(args.predictions)
    results: list[dict[str, Any]] = []
    evaluated: dict[float, tuple[list[dict[str, Any]], dict[str, Any]]] = {}
    for threshold in sorted(set(args.thresholds)):
        predictions = filtered_predictions(raw_predictions, threshold)
        report = evaluate(gold, predictions)
        evaluated[threshold] = (predictions, report)
        exact = report["exact_span_and_type"]
        results.append(
            {
                "threshold": threshold,
                "predicted_entities": report["paragraph_counts"]["predicted_entities"],
                "precision": exact["precision"],
                "recall": exact["recall"],
                "f1": exact["f1"],
                "boundary_f1": report["exact_boundary_only"]["f1"],
                "nested_f1": report["nested_span_and_type"]["f1"],
            }
        )

    best = max(results, key=lambda item: (item["f1"], item["precision"], item["threshold"]))
    best_threshold = float(best["threshold"])
    best_predictions, best_report = evaluated[best_threshold]
    args.output_dir.mkdir(parents=True, exist_ok=True)
    write_json(
        args.output_dir / "threshold_sweep.json",
        {"selection_metric": "exact_span_and_type.f1", "best": best, "results": results},
    )
    write_json(args.output_dir / "best_dev_metrics.json", best_report)
    write_jsonl(args.output_dir / "best_dev_predictions.jsonl", best_predictions)
    print(json.dumps({"best": best, "results": results}, indent=2))


if __name__ == "__main__":
    main()
