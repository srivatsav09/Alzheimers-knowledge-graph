#!/usr/bin/env python3
"""End-to-end relation sweep: P / R / F1 of the NER + relation models together, for reporting.

Compares relations predicted from PREDICTED entities (run_pubmedbert_student.py on dev, then
predict_relations.py --threshold 0.05) with the adjudicated dev reference relations. A predicted
relation matches when its predicate is the same and both entity spans overlap the reference ones.
Prints P / R / F1 per threshold, with and without the predicate-generalization rule, and the best
threshold. This measures the models; the graph itself uses a precision-oriented MIN_CONFIDENCE (0.7).

    python sweep_relation_thresholds.py --gold relation_dev/<d>_dev_relations_silver_v1.jsonl \\
        --predictions audit/dev_rel.jsonl
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from relations_to_ttl import NEGATED_ASSOCIATION

SYMMETRIC = {"associated_with", "interacts_with"}
GENERALIZED = {"causes", "interacts_with", "used_to_diagnose", "has_phenotype", "located_in"}
THRESHOLDS = [0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.open(encoding="utf-8") if line.strip()]


def relation_key(relation: dict[str, Any], predicate: str) -> tuple:
    a = (relation["subject"]["start_char"], relation["subject"]["end_char"])
    b = (relation["object"]["start_char"], relation["object"]["end_char"])
    if predicate in SYMMETRIC and b < a:
        a, b = b, a
    return a, predicate, b


def overlaps(x: tuple[int, int], y: tuple[int, int]) -> bool:
    return x[0] < y[1] and y[0] < x[1]


def score(gold: list[dict[str, Any]], predicted: dict[str, dict[str, Any]], threshold: float,
          generalize_below: float | None = None, typed: bool = True) -> dict[str, float]:
    tp = fp = fn = 0
    for record in gold:
        reference = [relation_key(r, r["predicate"] if typed else "-") for r in record.get("relations") or []]
        keys = []
        for relation in (predicted.get(record["paragraph_id"]) or {}).get("relations") or []:
            value = float(relation["score"])
            if value < threshold or NEGATED_ASSOCIATION.search(relation.get("evidence", "")):
                continue
            predicate = relation["predicate"]
            if generalize_below is not None and predicate in GENERALIZED and value < generalize_below:
                predicate = "associated_with"
            keys.append(relation_key(relation, predicate if typed else "-"))
        used: set[int] = set()
        for a, predicate, b in keys:
            hit = next((i for i, (ga, gp, gb) in enumerate(reference)
                        if i not in used and gp == predicate and overlaps(a, ga) and overlaps(b, gb)), None)
            if hit is None:
                fp += 1
            else:
                used.add(hit)
                tp += 1
        fn += len(reference) - len(used)
    precision, recall = tp / max(1, tp + fp), tp / max(1, tp + fn)
    f1 = 2 * precision * recall / max(1e-9, precision + recall)
    return {"precision": round(precision, 3), "recall": round(recall, 3), "f1": round(f1, 3), "tp": tp, "fp": fp}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--gold", type=Path, required=True, help="adjudicated dev relations JSONL")
    parser.add_argument("--predictions", type=Path, required=True, help="predict_relations.py output on dev")
    parser.add_argument("--generalize-below", type=float, default=0.9)
    parser.add_argument("--output", type=Path, help="optional JSON report")
    args = parser.parse_args()
    gold = read_jsonl(args.gold)
    predicted = {r["paragraph_id"]: r for r in read_jsonl(args.predictions)}
    rows = []
    for threshold in THRESHOLDS:
        rows.append({"threshold": threshold,
                     "strict": score(gold, predicted, threshold),
                     "strict_generalized": score(gold, predicted, threshold, args.generalize_below),
                     "pair_only": score(gold, predicted, threshold, typed=False)})
    print(f"{'thr':>5}  {'strict P/R/F1':>20}  {'generalized P/R/F1':>20}  {'pair-only P/R/F1':>20}")
    for row in rows:
        cells = [f"{row[k]['precision']:.2f}/{row[k]['recall']:.2f}/{row[k]['f1']:.2f}"
                 for k in ("strict", "strict_generalized", "pair_only")]
        print(f"{row['threshold']:>5}  " + "  ".join(f"{c:>20}" for c in cells))
    top = max(rows, key=lambda r: r["strict"]["f1"])
    # Dev sets are small: among thresholds within 0.015 F1 of the best, take the highest (more precise graph).
    best = max((r for r in rows if r["strict"]["f1"] >= top["strict"]["f1"] - 0.015), key=lambda r: r["threshold"])
    best_gen = max(rows, key=lambda r: (r["strict_generalized"]["f1"], r["threshold"]))
    advice = {"best_f1_threshold": top["threshold"], "best_f1": top["strict"],
              "recommended_min_confidence": best["threshold"], "recommended": best["strict"],
              "generalization_helps": best_gen["strict_generalized"]["f1"] > best["strict"]["f1"]}
    print(json.dumps(advice, indent=2))
    if args.output:
        args.output.write_text(json.dumps({"rows": rows, **advice}, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
