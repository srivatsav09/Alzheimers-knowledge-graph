#!/usr/bin/env python3
"""v0 error analysis on the adjudicated dev set: where do entity and relation errors come from?

Inputs (all on dev paragraphs):
  --gold-ner        generated/alzheimers_ner_dataset_v1/dev.jsonl         (adjudicated silver reference entities)
  --ner-low         NER student predictions at a LOW threshold (e.g. 0.3)  (to study score bands)
  --gold-rel        dev_relations_silver_v1.jsonl                          (160 dual-LLM adjudicated reference relations)
  --rel-pred        predict_relations.py output on NER >= 0.8 (the real v0 pipeline)

Answers:
  1. NER by score band: how precise are the spans the 0.8 threshold drops? (Nithish's "send the
     0.5-0.8 band to an LLM" idea is only worth it if that band holds many correct entities.)
  2. NER error types: boundary, wrong type, spurious, missed, per entity type.
  3. End-to-end relations: correct / wrong predicate / wrong direction / entity missed by NER /
     relation missed / spurious, per predicate.
Writes <out>.json, <out>.md and <out>.band_examples.csv (uncertain spans to eyeball).
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

BANDS = [(0.0, 0.5), (0.5, 0.6), (0.6, 0.7), (0.7, 0.8), (0.8, 0.9), (0.9, 1.01)]


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.open(encoding="utf-8") if line.strip()]


def prf(tp: int, fp: int, fn: int) -> dict[str, float]:
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    return {"tp": tp, "fp": fp, "fn": fn, "precision": round(p, 3), "recall": round(r, 3),
            "f1": round(2 * p * r / (p + r), 3) if p + r else 0.0}


def band_of(score: float) -> str:
    for low, high in BANDS:
        if low <= score < high:
            return f"{low:.1f}-{min(high, 1.0):.1f}"
    return "?"


def overlaps(a: tuple[int, int], b: tuple[int, int]) -> bool:
    return a[0] < b[1] and b[0] < a[1]


# ---------------------------------------------------------------- NER
def audit_ner(gold_records, pred_records, threshold: float, band_rows: list) -> dict[str, Any]:
    pred_by_paragraph = {r["paragraph_id"]: r for r in pred_records}
    bands: dict[str, Counter] = defaultdict(Counter)
    errors: Counter = Counter()
    per_type: dict[str, Counter] = defaultdict(Counter)
    confusions: Counter = Counter()
    recovered_by_band: Counter = Counter()  # gold entities found ONLY below the threshold
    for record in gold_records:
        text = record["text"]
        gold = {(int(e["start_char"]), int(e["end_char"])): e["broad_type"] for e in record["entities"]}
        preds = (pred_by_paragraph.get(record["paragraph_id"]) or {}).get("predictions") or []
        found_above: set[tuple[int, int]] = set()
        for p in preds:
            span, kind, score = (int(p["start_char"]), int(p["end_char"])), p["broad_type"], float(p.get("score") or 0)
            band = band_of(score)
            correct = gold.get(span) == kind
            bands[band]["correct" if correct else "wrong"] += 1
            if score >= threshold:
                if correct:
                    found_above.add(span)
                    per_type[kind]["tp"] += 1
                    continue
                per_type[kind]["fp"] += 1
                if span in gold:
                    errors["wrong_type"] += 1
                    confusions[f"{gold[span]} -> {kind}"] += 1
                elif any(overlaps(span, g) and gold[g] == kind for g in gold):
                    errors["boundary_same_type"] += 1
                elif any(overlaps(span, g) for g in gold):
                    errors["boundary_and_type"] += 1
                else:
                    errors["spurious_no_reference_overlap"] += 1
            elif correct:
                recovered_by_band[band] += 1
            if threshold - 0.3 <= score < threshold:
                verdict = "correct" if correct else ("wrong_type" if span in gold else
                          "boundary" if any(overlaps(span, g) for g in gold) else "spurious")
                band_rows.append({"paragraph_id": record["paragraph_id"], "score": round(score, 3),
                                  "type": kind, "span_text": text[span[0]:span[1]], "verdict": verdict,
                                  "context": text[max(0, span[0] - 80):span[1] + 80]})
        for span, kind in gold.items():
            if span not in found_above:
                per_type[kind]["fn"] += 1
                errors["missed_reference_entity"] += 1
    band_table = {}
    for band in sorted(bands):
        c = bands[band]
        band_table[band] = {"predicted": c["correct"] + c["wrong"], "correct": c["correct"],
                            "precision": round(c["correct"] / max(1, c["correct"] + c["wrong"]), 3)}
    tp = sum(c["tp"] for c in per_type.values())
    fp = sum(c["fp"] for c in per_type.values())
    fn = sum(c["fn"] for c in per_type.values())
    return {
        "threshold": threshold,
        "overall_at_threshold": prf(tp, fp, fn),
        "score_bands": band_table,
        "reference_entities_recoverable_below_threshold": dict(sorted(recovered_by_band.items())),
        "error_types_at_threshold": dict(errors.most_common()),
        "top_type_confusions": dict(confusions.most_common(15)),
        "per_type": {k: prf(v["tp"], v["fp"], v["fn"]) for k, v in sorted(per_type.items())},
    }


# ---------------------------------------------------------------- relations
def rel_key(subject, obj, predicate, symmetric: set[str]):
    s = (int(subject["start_char"]), int(subject["end_char"]))
    o = (int(obj["start_char"]), int(obj["end_char"]))
    if predicate in symmetric and o < s:
        s, o = o, s
    return s, o, predicate


def audit_relations(gold_records, pred_records, symmetric: set[str], learned: set[str], examples: list) -> dict[str, Any]:
    pred_by_paragraph = {r["paragraph_id"]: r for r in pred_records}
    outcome: Counter = Counter()
    per_predicate: dict[str, Counter] = defaultdict(Counter)
    for record in gold_records:
        pred = pred_by_paragraph.get(record["paragraph_id"]) or {}
        pred_entities = {(int(e["start_char"]), int(e["end_char"])) for e in pred.get("entities") or []}
        pred_rels = {rel_key(r["subject"], r["object"], r["predicate"], symmetric): r for r in pred.get("relations") or []}
        pred_pairs: dict[frozenset, list] = defaultdict(list)
        for key, r in pred_rels.items():
            pred_pairs[frozenset((key[0], key[1]))].append(key)
        matched: set = set()
        for g in record.get("relations") or []:
            key = rel_key(g["subject"], g["object"], g["predicate"], symmetric)
            s, o, predicate = key
            if predicate not in learned:
                outcome["reference_predicate_not_learned_in_v0"] += 1
                continue
            if key in pred_rels:
                matched.add(key)
                outcome["correct"] += 1
                per_predicate[predicate]["tp"] += 1
                continue
            per_predicate[predicate]["fn"] += 1
            same_pair = pred_pairs.get(frozenset((s, o)), [])
            if s not in pred_entities or o not in pred_entities:
                reason = "missed_entity_by_ner"
            elif any(k[2] == predicate for k in same_pair):
                reason = "wrong_direction"
            elif same_pair:
                reason = "wrong_predicate"
            else:
                reason = "relation_missed"
            outcome[reason] += 1
            if len(examples) < 400:
                examples.append({"paragraph_id": record["paragraph_id"], "kind": f"FN:{reason}",
                                 "subject": g["subject"]["text"], "predicate": predicate, "object": g["object"]["text"],
                                 "predicted_instead": ";".join(k[2] for k in same_pair), "evidence": g.get("evidence", "")})
        gold_spans = {(int(e["start_char"]), int(e["end_char"])) for e in record.get("entities") or []}
        gold_pairs = {frozenset((rel_key(g["subject"], g["object"], g["predicate"], symmetric)[:2]))
                      for g in record.get("relations") or []}
        for key, r in pred_rels.items():
            if key in matched:
                continue
            per_predicate[key[2]]["fp"] += 1
            if key[0] not in gold_spans or key[1] not in gold_spans:
                reason = "spurious_bad_entity"
            elif frozenset(key[:2]) in gold_pairs:
                reason = "spurious_pair_has_other_reference_label"
            else:
                reason = "spurious_no_reference_relation"
            outcome[reason] += 1
            if len(examples) < 400:
                examples.append({"paragraph_id": record["paragraph_id"], "kind": f"FP:{reason}",
                                 "subject": r["subject"]["text"], "predicate": key[2], "object": r["object"]["text"],
                                 "predicted_instead": f"score={r.get('score')}", "evidence": r.get("evidence", "")})
    tp = sum(c["tp"] for c in per_predicate.values())
    fp = sum(c["fp"] for c in per_predicate.values())
    fn = sum(c["fn"] for c in per_predicate.values())
    return {"end_to_end": prf(tp, fp, fn), "outcomes": dict(outcome.most_common()),
            "per_predicate": {k: prf(v["tp"], v["fp"], v["fn"]) for k, v in sorted(per_predicate.items())}}


def to_markdown(report: dict[str, Any]) -> str:
    ner, rel = report["ner"], report["relations"]
    lines = ["# v0 dev audit", "", f"## NER (threshold {ner['threshold']})", "",
             f"Overall: {ner['overall_at_threshold']}", "", "### Score bands (all predictions down to the low threshold)",
             "| band | predicted | correct | precision |", "|---|---|---|---|"]
    lines += [f"| {b} | {v['predicted']} | {v['correct']} | {v['precision']} |" for b, v in ner["score_bands"].items()]
    lines += ["", f"Reference entities only found below the threshold, by band: {ner['reference_entities_recoverable_below_threshold']}",
              "", "### Error types", *[f"- {k}: {v}" for k, v in ner["error_types_at_threshold"].items()],
              "", "### Type confusions (reference -> predicted)", *[f"- {k}: {v}" for k, v in ner["top_type_confusions"].items()],
              "", "### Per type", "| type | P | R | F1 | tp | fp | fn |", "|---|---|---|---|---|---|---|"]
    lines += [f"| {k} | {v['precision']} | {v['recall']} | {v['f1']} | {v['tp']} | {v['fp']} | {v['fn']} |"
              for k, v in ner["per_type"].items()]
    lines += ["", "## Relations, end to end (NER-predicted entities)", "", f"Overall: {rel['end_to_end']}", "",
              "### Outcomes", *[f"- {k}: {v}" for k, v in rel["outcomes"].items()],
              "", "### Per predicate", "| predicate | P | R | F1 | tp | fp | fn |", "|---|---|---|---|---|---|---|"]
    lines += [f"| {k} | {v['precision']} | {v['recall']} | {v['f1']} | {v['tp']} | {v['fp']} | {v['fn']} |"
              for k, v in rel["per_predicate"].items()]
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--gold-ner", type=Path, required=True)
    parser.add_argument("--ner-low", type=Path, required=True)
    parser.add_argument("--gold-rel", type=Path, required=True)
    parser.add_argument("--rel-pred", type=Path, required=True)
    parser.add_argument("--rel-config", type=Path, help="relation_config.json (to know the learned predicates)")
    parser.add_argument("--ner-threshold", type=float, default=0.8)
    parser.add_argument("--schema", type=Path, default=Path(__file__).with_name("relation_schema.json"))
    parser.add_argument("--output", type=Path, required=True, help="report prefix, e.g. audit/v0_dev")
    args = parser.parse_args()

    schema = json.loads(args.schema.read_text(encoding="utf-8"))
    symmetric = {name for name, spec in schema["predicates"].items() if spec.get("symmetric")}
    learned = set(schema["predicates"]) - {"measures", "increases", "decreases"}
    if args.rel_config and args.rel_config.exists():
        learned = set(json.loads(args.rel_config.read_text(encoding="utf-8"))["labels"]) - {"no_relation"}

    band_rows: list = []
    rel_examples: list = []
    report = {
        "ner": audit_ner(read_jsonl(args.gold_ner), read_jsonl(args.ner_low), args.ner_threshold, band_rows),
        "relations": audit_relations(read_jsonl(args.gold_rel), read_jsonl(args.rel_pred), symmetric, learned, rel_examples),
        "learned_predicates": sorted(learned),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    Path(f"{args.output}.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    Path(f"{args.output}.md").write_text(to_markdown(report), encoding="utf-8")
    for suffix, rows in ((".band_examples.csv", band_rows), (".relation_errors.csv", rel_examples)):
        if rows:
            with open(f"{args.output}{suffix}", "w", encoding="utf-8", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
                writer.writeheader()
                writer.writerows(rows)
    print(to_markdown(report))


if __name__ == "__main__":
    main()
