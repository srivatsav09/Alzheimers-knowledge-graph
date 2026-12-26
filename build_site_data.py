#!/usr/bin/env python3
"""Write the data file for the GitHub Pages fact explorer (docs/facts.html).

Reads a graph release's <kg>.facts.csv (written by relations_to_ttl.py) and keeps the facts that are
asserted as edges (supported by at least --min-papers papers). The output is one compact JSON file:

  {"concepts": [[label, type, link], ...],          link = MeSH / NCBI Gene / OMIM page or ""
   "predicates": [...],
   "facts": [[subject, predicate, object, papers, maxConfidence, evidence], ...]}   indexes into the lists

    python build_site_data.py --facts kg_release/v2_year2021/alzheimers_kg.facts.csv --output docs/data/facts.json
"""

from __future__ import annotations

import argparse
import csv
import json
import re
from pathlib import Path

CONCEPT = "https://ai-lab.iu.edu/spacy-graph/alzheimers/concept/"


def link(iri: str) -> str:
    """A public page for a linked concept, if it has one."""
    if not iri.startswith(CONCEPT):
        return ""
    kind, _, key = iri[len(CONCEPT):].partition("/")
    if kind == "mesh":
        return f"https://meshb.nlm.nih.gov/record/ui?ui={key.upper()}"
    if kind == "gene-symbol":
        return f"https://www.ncbi.nlm.nih.gov/gene/?term={key.upper()}%5Bsym%5D+AND+human%5Borgn%5D"
    if kind == "omim":
        return f"https://omim.org/entry/{key}"
    return ""


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--facts", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--min-papers", type=int, default=2)
    parser.add_argument("--max-evidence", type=int, default=320, help="truncate evidence sentences to this many characters")
    args = parser.parse_args()

    concepts: dict[str, int] = {}
    table: list[list[str]] = []
    predicates: dict[str, int] = {}
    facts = []

    def concept(iri: str, label: str, kind: str) -> int:
        if iri not in concepts:
            concepts[iri] = len(table)
            table.append([label, kind, link(iri)])
        return concepts[iri]

    with args.facts.open(encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            if int(row["support_documents"]) < args.min_papers:
                continue
            evidence = re.sub(r"\s+", " ", row["best_evidence"]).strip()
            if len(evidence) > args.max_evidence:
                evidence = evidence[: args.max_evidence - 1].rstrip() + "\u2026"
            facts.append([
                concept(row["subject_iri"], row["subject"], row["subject_type"]),
                predicates.setdefault(row["predicate"], len(predicates)),
                concept(row["object_iri"], row["object"], row["object_type"]),
                int(row["support_documents"]),
                round(float(row["max_confidence"]), 3),
                evidence,
            ])
    facts.sort(key=lambda f: -f[3])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    data = {"concepts": table, "predicates": list(predicates), "facts": facts}
    args.output.write_text(json.dumps(data, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    print(json.dumps({"facts": len(facts), "concepts": len(table), "predicates": len(predicates),
                      "bytes": args.output.stat().st_size}))


if __name__ == "__main__":
    main()
