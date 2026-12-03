#!/usr/bin/env python3
"""Merge Claude/GPT relation reviews and their adjudication into final silver labels.

Routes (recorded per relation in ``adjudication``):
  claude_gpt_agree            both reviewers gave the identical relation
  cross_verified_accept       one reviewer proposed it, the other accepted it
  cross_verified_modify       the other reviewer corrected it (predicate/direction/qualifier)
  third_model_<name>_<C|G>    both labelled the pair differently; a third model chose one
  third_model_<name>_custom   ...or wrote its own relation
Rejected cross-verification proposals and "none" decisions produce no relation.
Every final relation is re-validated against the schema; invalid ones are dropped and counted.
"""

from __future__ import annotations

import argparse
import csv
import json
import re
from collections import Counter
from pathlib import Path
from typing import Any

from build_relation_adjudication import pair_of
from compare_relation_reviews import load_packets, load_review_dir
from run_relation_teacher import validate_relations

CUSTOM = re.compile(r"^\s*(E\d+)\s*-\s*([a-z_]+)\s*->\s*(E\d+)(?:\s+(positive|negative))?(?:\s+(asserted|hedged|hypothesized))?\s*$")


def load_decisions(directory: Path) -> dict[str, dict[str, Any]]:
    decisions: dict[str, dict[str, Any]] = {}
    for path in sorted(directory.rglob("*.json")):          # flat, or responses/gpt/ + responses/claude/
        for decision in json.loads(path.read_text(encoding="utf-8")).get("decisions") or []:
            item_id = str(decision["item_id"])
            if item_id in decisions:
                raise ValueError(f"Duplicate decision for {item_id} in {path}")
            decisions[item_id] = decision
    return decisions


def raw(relation: dict[str, Any], paragraph_id: str) -> dict[str, Any]:
    return {
        "paragraph_id": paragraph_id,
        "sentence_id": relation["sentence_id"],
        "subject": relation["subject_id"],
        "object": relation["object_id"],
        "predicate": relation["predicate"],
        "polarity": relation["polarity"],
        "certainty": relation["certainty"],
        "evidence": relation.get("evidence", ""),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--packets", type=Path, required=True)
    parser.add_argument("--claude", type=Path, required=True)
    parser.add_argument("--gpt", type=Path, required=True)
    parser.add_argument("--adjudication-dir", type=Path, required=True)
    parser.add_argument("--conflicts-csv", type=Path, required=True)
    parser.add_argument("--conflict-adjudicator", default="gemini")
    parser.add_argument("--schema", type=Path, default=Path(__file__).with_name("relation_schema.json"))
    parser.add_argument("--split", required=True, help="Only packets rel_<split>_* (e.g. dev)")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    schema = json.loads(args.schema.read_text(encoding="utf-8"))
    paragraphs = {
        pid: p for pid, p in load_packets(args.packets).items() if p["packet_id"].startswith(f"rel_{args.split}_")
    }
    reviews = {
        "claude": load_review_dir(args.claude, paragraphs, schema, Counter()),
        "gpt": load_review_dir(args.gpt, paragraphs, schema, Counter()),
    }
    adj = args.adjudication_dir
    decisions = load_decisions(adj / "responses")
    stats = Counter()
    proposals: dict[str, list[tuple[dict[str, Any], str]]] = {pid: [] for pid in paragraphs}

    for relation in json.loads((adj / "agreed_relations.json").read_text(encoding="utf-8")):
        proposals[relation["paragraph_id"]].append((raw(relation, relation["paragraph_id"]), "claude_gpt_agree"))

    for verifier in ("gpt", "claude"):
        items = json.loads((adj / f"verify_items_{verifier}.json").read_text(encoding="utf-8"))
        for item in items:
            decision = decisions.get(item["item_id"])
            if decision is None:
                raise ValueError(f"No verification decision for {item['item_id']}")
            choice = str(decision["decision"]).strip().lower()
            stats[f"verify_{verifier}_{choice}"] += 1
            if choice == "reject":
                continue
            base = {
                "paragraph_id": item["paragraph_id"],
                "sentence_id": item["sentence_id"],
                "subject": item["subject_id"],
                "object": item["object_id"],
                "predicate": item["predicate"],
                "polarity": item["polarity"],
                "certainty": item["certainty"],
                "evidence": item.get("evidence", ""),
            }
            if choice == "modify":
                for field in ("predicate", "subject", "object", "polarity", "certainty"):
                    if decision.get(field):
                        base[field] = str(decision[field])
                route = f"cross_verified_modify_by_{verifier}"
            elif choice == "accept":
                route = f"cross_verified_accept_by_{verifier}"
            else:
                raise ValueError(f"Unknown decision {choice!r} for {item['item_id']}")
            proposals[item["paragraph_id"]].append((base, route))

    with args.conflicts_csv.open(encoding="utf-8-sig", newline="") as stream:
        conflict_rows = list(csv.DictReader(stream))
    name = args.conflict_adjudicator
    for row in conflict_rows:
        paragraph_id = row["paragraph_id"]
        pair = tuple(sorted((row["entity_a"].split()[0], row["entity_b"].split()[0]), key=lambda x: int(x[1:])))
        choice = row["decision"].strip()
        stats[f"conflict_{choice or 'blank'}"] += 1
        if choice in ("C", "G"):
            source = reviews["claude" if choice == "C" else "gpt"].get(paragraph_id, [])
            chosen = [r for r in source if pair_of(r) == pair]
            if not chosen:
                raise ValueError(f"{row['conflict_id']}: option {choice} has no relation for {pair}")
            for relation in chosen:
                proposals[paragraph_id].append((raw(relation, paragraph_id), f"third_model_{name}_{choice}"))
        elif choice.lower() == "custom":
            match = CUSTOM.match(row["custom_relation"])
            if not match:
                raise ValueError(f"{row['conflict_id']}: cannot parse custom_relation {row['custom_relation']!r}")
            subject, predicate, object_, polarity, certainty = match.groups()
            proposals[paragraph_id].append(
                (
                    {
                        "paragraph_id": paragraph_id,
                        "sentence_id": row["sentence_id"],
                        "subject": subject,
                        "object": object_,
                        "predicate": predicate,
                        "polarity": polarity or "positive",
                        "certainty": certainty or "asserted",
                        "evidence": "",
                    },
                    f"third_model_{name}_custom",
                )
            )
        elif choice.lower() != "none":
            raise ValueError(f"{row['conflict_id']}: decision must be C, G, none, or custom; got {choice!r}")

    validation = Counter()
    final_counts = Counter()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8", newline="\n") as stream:
        for paragraph_id, paragraph in paragraphs.items():
            relations: list[dict[str, Any]] = []
            seen: set[tuple[str, str, str]] = set()
            for proposal, route in proposals[paragraph_id]:
                kept = validate_relations(paragraph, {"relations": [proposal]}, schema, validation)
                if not kept:
                    stats[f"dropped_invalid_{route}"] += 1
                    continue
                relation = kept[0]
                key = (relation["predicate"], relation["subject_id"], relation["object_id"])
                if key in seen:
                    stats["dropped_duplicate"] += 1
                    continue
                seen.add(key)
                relation["adjudication"] = route
                relations.append(relation)
                final_counts[route] += 1
            stream.write(
                json.dumps(
                    {
                        "document_id": paragraph["document_id"],
                        "paragraph_id": paragraph_id,
                        "packet_id": paragraph["packet_id"],
                        "text": paragraph["text"],
                        "entities": paragraph["entities"],
                        "sentences": paragraph["sentences"],
                        "relations": relations,
                        "schema_version": schema["schema_version"],
                        "annotation_quality": "non_expert_silver_dual_llm_cross_verified_third_model_adjudicated",
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )
    all_relations = [json.loads(line) for line in args.output.read_text(encoding="utf-8").splitlines()]
    flat = [r for record in all_relations for r in record["relations"]]
    summary = {
        "output": str(args.output),
        "paragraphs": len(all_relations),
        "relations": len(flat),
        "by_adjudication_route": dict(final_counts.most_common()),
        "by_predicate": dict(Counter(r["predicate"] for r in flat).most_common()),
        "by_polarity": dict(Counter(r["polarity"] for r in flat)),
        "by_certainty": dict(Counter(r["certainty"] for r in flat)),
        "decision_counts": dict(sorted(stats.items())),
        "validation_rejections": {k: v for k, v in validation.items() if k.startswith("rejected")},
    }
    args.output.with_suffix(".summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
