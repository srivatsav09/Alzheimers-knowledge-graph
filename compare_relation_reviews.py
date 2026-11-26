#!/usr/bin/env python3
"""Validate and compare relation reviews (Claude, GPT, Qwen teacher, ...).

Every reviewer is scored on the same candidate pairs from the packet
``*.entities.json`` files. A pair's label is ``none`` or ``predicate`` plus a
direction, so disagreements on direction count as disagreements.

Reviewer inputs:
  --review NAME=DIR      directory of packet replies (JSON with packet_id + relations)
  --teacher NAME=JSONL   run_relation_teacher.py output (one paragraph per line)
"""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path
from typing import Any

from run_relation_teacher import validate_relations

Label = tuple[str, str, str]  # (predicate, subject_id, object_id)


def load_packets(packet_dir: Path) -> dict[str, dict[str, Any]]:
    paragraphs: dict[str, dict[str, Any]] = {}
    for path in sorted(packet_dir.glob("*.entities.json")):
        packet = json.loads(path.read_text(encoding="utf-8"))
        for paragraph in packet["paragraphs"]:
            paragraph["packet_id"] = packet["packet_id"]
            paragraphs[paragraph["paragraph_id"]] = paragraph
    return paragraphs


def candidate_pairs(paragraph: dict[str, Any], schema: dict[str, Any]) -> set[tuple[str, str]]:
    from prepare_relation_review_packets import contains, type_compatible

    entities = {entity["entity_id"]: entity for entity in paragraph["entities"]}
    pairs: set[tuple[str, str]] = set()
    for sentence in paragraph["sentences"]:
        ids = sentence["entity_ids"]
        for first, second in combinations(ids, 2):
            a, b = entities[first], entities[second]
            if contains(a, b) or contains(b, a):
                continue
            if type_compatible(schema, a["broad_type"], b["broad_type"]):
                pairs.add(tuple(sorted((first, second), key=lambda x: int(x[1:]))))
    return pairs


def load_review_dir(
    directory: Path, paragraphs: dict[str, dict[str, Any]], schema: dict[str, Any], stats: Counter
) -> dict[str, list[dict[str, Any]]]:
    by_paragraph: dict[str, list[dict[str, Any]]] = defaultdict(list)
    raw_by_paragraph: dict[str, list[dict[str, Any]]] = defaultdict(list)
    packets_seen: set[str] = set()
    for path in sorted(directory.glob("*.json")):
        reply = json.loads(path.read_text(encoding="utf-8"))
        packets_seen.add(str(reply.get("packet_id")))
        for relation in reply.get("relations") or []:
            raw_by_paragraph[str(relation.get("paragraph_id"))].append(relation)
    unknown = set(raw_by_paragraph) - set(paragraphs)
    stats["relations_with_unknown_paragraph"] += sum(len(raw_by_paragraph[p]) for p in unknown)
    for paragraph_id, paragraph in paragraphs.items():
        if paragraph["packet_id"] not in packets_seen:
            continue
        by_paragraph[paragraph_id] = validate_relations(
            paragraph, {"relations": raw_by_paragraph.get(paragraph_id, [])}, schema, stats
        )
    stats["packets_answered"] = len(packets_seen)
    return by_paragraph


def load_teacher_jsonl(
    path: Path, paragraphs: dict[str, dict[str, Any]], schema: dict[str, Any], stats: Counter
) -> dict[str, list[dict[str, Any]]]:
    by_paragraph: dict[str, list[dict[str, Any]]] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        record = json.loads(line)
        if record["paragraph_id"] not in paragraphs:
            continue
        # Teacher output may come from a different sentence split / entity numbering (e.g. another
        # spaCy version on the cluster). Re-map entities by character offsets and sentences by
        # which local sentence contains both entities, then re-validate against the local packet.
        paragraph = paragraphs[record["paragraph_id"]]
        by_offsets = {(e["start_char"], e["end_char"]): e["entity_id"] for e in paragraph["entities"]}
        raw = []
        for rel in record.get("relations") or []:
            subject = by_offsets.get((rel["subject"]["start_char"], rel["subject"]["end_char"]))
            object_ = by_offsets.get((rel["object"]["start_char"], rel["object"]["end_char"]))
            if subject is None or object_ is None:
                stats["teacher_entity_not_in_packet"] += 1
                continue
            sentence_id = next(
                (s["sentence_id"] for s in paragraph["sentences"]
                 if subject in s["entity_ids"] and object_ in s["entity_ids"]),
                None,
            )
            if sentence_id is None:
                stats["teacher_pair_split_across_local_sentences"] += 1
                continue
            raw.append(
                {
                    "paragraph_id": record["paragraph_id"],
                    "sentence_id": sentence_id,
                    "subject": subject,
                    "object": object_,
                    "predicate": rel["predicate"],
                    "polarity": rel["polarity"],
                    "certainty": rel["certainty"],
                    "evidence": rel.get("evidence", ""),
                }
            )
        by_paragraph[record["paragraph_id"]] = validate_relations(
            paragraphs[record["paragraph_id"]], {"relations": raw}, schema, stats
        )
    return by_paragraph


def pair_labels(relations: list[dict[str, Any]]) -> dict[tuple[str, str], set[Label]]:
    labels: dict[tuple[str, str], set[Label]] = defaultdict(set)
    for relation in relations:
        key = tuple(sorted((relation["subject_id"], relation["object_id"]), key=lambda x: int(x[1:])))
        labels[key].add((relation["predicate"], relation["subject_id"], relation["object_id"]))
    return labels


def prf(tp: int, fp: int, fn: int) -> dict[str, float]:
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"tp": tp, "fp": fp, "fn": fn, "precision": round(precision, 4), "recall": round(recall, 4), "f1": round(f1, 4)}


def cohen_kappa(a: list[str], b: list[str]) -> float:
    n = len(a)
    if n == 0:
        return 0.0
    observed = sum(x == y for x, y in zip(a, b)) / n
    ca, cb = Counter(a), Counter(b)
    expected = sum(ca[k] * cb[k] for k in set(ca) | set(cb)) / (n * n)
    return round((observed - expected) / (1 - expected), 4) if expected < 1 else 1.0


def compare(
    reference: dict[str, list[dict[str, Any]]],
    other: dict[str, list[dict[str, Any]]],
    paragraphs: dict[str, dict[str, Any]],
    schema: dict[str, Any],
) -> dict[str, Any]:
    strict = Counter()
    detection = Counter()
    qualifier = Counter()
    kappa_a: list[str] = []
    kappa_b: list[str] = []
    per_predicate: dict[str, Counter] = defaultdict(Counter)
    shared = sorted(set(reference) & set(other))
    for paragraph_id in shared:
        ref, oth = pair_labels(reference[paragraph_id]), pair_labels(other[paragraph_id])
        ref_full = {(r["predicate"], r["subject_id"], r["object_id"]): r for r in reference[paragraph_id]}
        oth_full = {(r["predicate"], r["subject_id"], r["object_id"]): r for r in other[paragraph_id]}
        for key in set(ref_full) | set(oth_full):
            if key in ref_full and key in oth_full:
                strict["tp"] += 1
                per_predicate[key[0]]["tp"] += 1
                qualifier["compared"] += 1
                a, b = ref_full[key], oth_full[key]
                qualifier["polarity_agree"] += a["polarity"] == b["polarity"]
                qualifier["certainty_agree"] += a["certainty"] == b["certainty"]
            elif key in ref_full:
                strict["fn"] += 1
                per_predicate[key[0]]["fn"] += 1
            else:
                strict["fp"] += 1
                per_predicate[key[0]]["fp"] += 1
        for pair in set(ref) | set(oth):
            if pair in ref and pair in oth:
                detection["tp"] += 1
            elif pair in ref:
                detection["fn"] += 1
            else:
                detection["fp"] += 1
        for pair in candidate_pairs(paragraphs[paragraph_id], schema) | set(ref) | set(oth):
            kappa_a.append("|".join(sorted(f"{p}:{s}>{o}" for p, s, o in ref.get(pair, set()))) or "none")
            kappa_b.append("|".join(sorted(f"{p}:{s}>{o}" for p, s, o in oth.get(pair, set()))) or "none")
    compared = qualifier["compared"]
    return {
        "paragraphs_compared": len(shared),
        "candidate_pairs_scored": len(kappa_a),
        "strict_predicate_and_direction": prf(strict["tp"], strict["fp"], strict["fn"]),
        "pair_detection_any_predicate": prf(detection["tp"], detection["fp"], detection["fn"]),
        "cohen_kappa_over_candidate_pairs": cohen_kappa(kappa_a, kappa_b),
        "polarity_agreement_on_matches": round(qualifier["polarity_agree"] / compared, 4) if compared else None,
        "certainty_agreement_on_matches": round(qualifier["certainty_agree"] / compared, 4) if compared else None,
        "per_predicate": {k: prf(v["tp"], v["fp"], v["fn"]) for k, v in sorted(per_predicate.items())},
    }


def disagreements(
    reviews: dict[str, dict[str, list[dict[str, Any]]]], paragraphs: dict[str, dict[str, Any]]
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    names = sorted(reviews)
    for paragraph_id, paragraph in paragraphs.items():
        if not all(paragraph_id in reviews[name] for name in names):
            continue
        entities = {e["entity_id"]: e for e in paragraph["entities"]}
        sentences = {s["sentence_id"]: s["text"] for s in paragraph["sentences"]}
        per_pair: dict[tuple[str, str], dict[str, list[str]]] = defaultdict(lambda: {n: [] for n in names})
        for name in names:
            for rel in reviews[name][paragraph_id]:
                pair = tuple(sorted((rel["subject_id"], rel["object_id"]), key=lambda x: int(x[1:])))
                per_pair[pair][name].append(
                    f"{rel['subject_id']} -{rel['predicate']}-> {rel['object_id']} "
                    f"[{rel['polarity']}/{rel['certainty']}] \"{rel['evidence']}\""
                )
                per_pair[pair]["_sentence"] = rel["sentence_id"]  # type: ignore[assignment]
        for pair, votes in sorted(per_pair.items()):
            sentence_id = votes.pop("_sentence")  # type: ignore[arg-type]
            normalized = {n: sorted(v.split(" [")[0] for v in votes[n]) for n in names}
            if len({json.dumps(normalized[n]) for n in names}) == 1:
                continue
            rows.append(
                {
                    "packet_id": paragraph["packet_id"],
                    "paragraph_id": paragraph_id,
                    "sentence_id": sentence_id,
                    "sentence": sentences.get(sentence_id, ""),
                    "pair": [f"{eid} \"{entities[eid]['text']}\" [{entities[eid]['broad_type']}]" for eid in pair],
                    "votes": {n: votes[n] or ["none"] for n in names},
                }
            )
    return rows


def parse_named(values: list[str]) -> dict[str, Path]:
    named = {}
    for value in values:
        name, _, path = value.partition("=")
        if not name or not path:
            raise SystemExit(f"Expected NAME=PATH, got {value!r}")
        named[name] = Path(path)
    return named


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--packets", type=Path, required=True)
    parser.add_argument("--review", action="append", default=[])
    parser.add_argument("--teacher", action="append", default=[])
    parser.add_argument("--schema", type=Path, default=Path(__file__).with_name("relation_schema.json"))
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()

    schema = json.loads(args.schema.read_text(encoding="utf-8"))
    paragraphs = load_packets(args.packets)
    reviews: dict[str, dict[str, list[dict[str, Any]]]] = {}
    validation: dict[str, dict[str, int]] = {}
    for name, path in parse_named(args.review).items():
        stats = Counter()
        reviews[name] = load_review_dir(path, paragraphs, schema, stats)
        validation[name] = dict(stats)
    for name, path in parse_named(args.teacher).items():
        stats = Counter()
        reviews[name] = load_teacher_jsonl(path, paragraphs, schema, stats)
        validation[name] = dict(stats)

    report: dict[str, Any] = {"validation": validation, "relation_counts": {}, "pairwise": {}}
    for name, review in reviews.items():
        relations = [r for rels in review.values() for r in rels]
        report["relation_counts"][name] = {
            "relations": len(relations),
            "predicates": dict(Counter(r["predicate"] for r in relations).most_common()),
            "polarity": dict(Counter(r["polarity"] for r in relations)),
            "certainty": dict(Counter(r["certainty"] for r in relations)),
        }
    for first, second in combinations(sorted(reviews), 2):
        report["pairwise"][f"{first}_vs_{second}"] = compare(reviews[first], reviews[second], paragraphs, schema)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "relation_agreement_report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    rows = disagreements(reviews, paragraphs)
    with (args.output_dir / "relation_disagreements.jsonl").open("w", encoding="utf-8", newline="\n") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
    summary = {
        "validation": validation,
        "relation_counts": {k: v["relations"] for k, v in report["relation_counts"].items()},
        "pairwise": {
            k: {
                "strict_f1": v["strict_predicate_and_direction"]["f1"],
                "pair_detection_f1": v["pair_detection_any_predicate"]["f1"],
                "kappa": v["cohen_kappa_over_candidate_pairs"],
                "polarity_agreement": v["polarity_agreement_on_matches"],
                "certainty_agreement": v["certainty_agreement_on_matches"],
            }
            for k, v in report["pairwise"].items()
        },
        "disagreement_rows": len(rows),
    }
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
