#!/usr/bin/env python3
"""Post-filter LLM-teacher relations before they are used to train the student.

Policy ``qwen32b-v2-filter-v1`` (chosen from the dev comparison against adjudicated labels,
where Qwen2.5-32B with prompt v2 was unreliable on these predicates):
  * ``measures`` (5/31 correct on dev), ``increases`` (9/26), ``decreases`` (1/4) are removed
    from ``relations`` and moved to ``ignore_pairs``. The student must NOT treat those pairs as
    ``no_relation`` (they are often truly related, just with an unreliable label); it simply
    skips them, as the NER student skips uncertain spans.
  * Rewriting them to ``associated_with`` was tried and lowered agreement, so it is not used.
Dev effect (v2 prompt): exact precision 0.44 -> 0.64, recall 0.34 -> 0.25.

Because this policy was chosen on dev, dev scores of the filtered teacher are optimistic;
report teacher quality on the held-out test relation labels.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any

POLICY = "qwen32b-v2-filter-v1"
DROP = {"measures", "increases", "decreases"}
TO_ASSOCIATED: set[str] = set()


def filter_relations(
    relations: list[dict[str, Any]], stats: Counter, ignored: list[dict[str, Any]] | None = None
) -> list[dict[str, Any]]:
    kept: list[dict[str, Any]] = []
    seen: set[tuple[str, str, str, str]] = set()
    for relation in relations:
        relation = dict(relation)
        predicate = relation["predicate"]
        if predicate in DROP:
            stats[f"ignored_{predicate}"] += 1
            if ignored is not None:
                ignored.append(
                    {"sentence_id": relation["sentence_id"], "subject_id": relation["subject_id"],
                     "object_id": relation["object_id"], "teacher_predicate": predicate}
                )
            continue
        if predicate in TO_ASSOCIATED:
            stats[f"rewrote_{predicate}_to_associated_with"] += 1
            relation["original_predicate"] = predicate
            relation["predicate"] = "associated_with"
            # associated_with is symmetric: order arguments by entity number, as validate_relations does.
            if int(relation["subject_id"][1:]) > int(relation["object_id"][1:]):
                relation["subject_id"], relation["object_id"] = relation["object_id"], relation["subject_id"]
                relation["subject"], relation["object"] = relation["object"], relation["subject"]
        key = (relation["sentence_id"], relation["predicate"], relation["subject_id"], relation["object_id"])
        if key in seen:
            stats["dropped_duplicate_after_rewrite"] += 1
            continue
        seen.add(key)
        kept.append(relation)
        stats[f"kept_{relation['predicate']}"] += 1
    return kept


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--drop", default=",".join(sorted(DROP)),
                        help="Comma-separated predicates to ignore (default: the Alzheimer's dev choice). "
                             "For a new disease, pick the predicates the teacher gets mostly wrong on dev.")
    args = parser.parse_args()
    DROP.clear()
    DROP.update(p.strip() for p in args.drop.split(",") if p.strip())

    stats = Counter()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.input.open(encoding="utf-8") as source, args.output.open("w", encoding="utf-8", newline="\n") as sink:
        for line in source:
            if not line.strip():
                continue
            record = json.loads(line)
            stats["relations_in"] += len(record.get("relations") or [])
            ignored: list[dict[str, Any]] = []
            record["relations"] = filter_relations(record.get("relations") or [], stats, ignored)
            record["ignore_pairs"] = ignored
            stats["relations_out"] += len(record["relations"])
            record["teacher_filter"] = POLICY
            sink.write(json.dumps(record, ensure_ascii=False) + "\n")
    summary = {"policy": POLICY, "dropped_predicates": sorted(DROP), "input": str(args.input), "output": str(args.output), **dict(sorted(stats.items()))}
    args.output.with_suffix(".summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
