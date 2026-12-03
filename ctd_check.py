#!/usr/bin/env python3
"""Check graph facts against CTD (Comparative Toxicogenomics Database), an expert-curated resource.

Only facts whose two concepts carry database IDs can be checked: chemical (MeSH) - disease (MeSH) and
gene (symbol) - disease (MeSH). For each, we report the share that CTD lists as curated (a curator read
a paper stating it) and, for chemicals, the share CTD lists at all (curated or inferred via genes).
CTD is incomplete, so "not in CTD" is not "wrong": the share is a floor on precision. A random-pairing
baseline (same concepts, shuffled partners) shows how much of the share is signal.

Download (no login): https://ctdbase.org/reports/CTD_chemicals_diseases.tsv.gz
                     https://ctdbase.org/reports/CTD_curated_genes_diseases.tsv.gz

    python ctd_check.py --facts kg_release/<d>_v1/<d>_kg.facts.csv --ctd-dir ctd/ --output audit/ctd_check.json
"""

from __future__ import annotations

import argparse
import csv
import gzip
import json
import random
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any


def concept_id(iri: str) -> tuple[str, str] | None:
    """IRI -> ('mesh', 'D000544') / ('gene', 'APOE'); other concepts -> None."""
    if "/concept/mesh/" in iri:
        return "mesh", iri.rsplit("/", 1)[1].upper()
    if "/concept/gene-symbol/" in iri:
        return "gene", iri.rsplit("/", 1)[1].upper()
    return None


def read_ctd(path: Path, wanted_a: set[str], wanted_b: set[str], a_col: int, b_col: int,
             evidence_col: int) -> tuple[set, set, set[str], set[str]]:
    curated, anything, a_ids, b_ids = set(), set(), set(), set()
    with gzip.open(path, "rt", encoding="utf-8") as stream:
        for line in stream:
            if line.startswith("#"):
                continue
            parts = line.rstrip("\n").split("\t")
            a, b = parts[a_col].upper(), parts[b_col].replace("MESH:", "").upper()
            a_ids.add(a)
            b_ids.add(b)
            if a in wanted_a and b in wanted_b:
                anything.add((a, b))
                if parts[evidence_col].strip():
                    curated.add((a, b))
    return curated, anything, a_ids, b_ids


def share(pairs: list[tuple[str, str]], truth: set) -> float:
    return round(sum(p in truth for p in pairs) / max(1, len(pairs)), 3)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--facts", type=Path, required=True, help="<kg>.facts.csv from relations_to_ttl.py")
    parser.add_argument("--ctd-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--seed", type=int, default=13)
    args = parser.parse_args()

    csv.field_size_limit(10 ** 8)
    facts = []
    mesh_ids, gene_ids = set(), set()
    with args.facts.open(encoding="utf-8") as stream:
        for row in csv.DictReader(stream):
            s, o = concept_id(row["subject_iri"]), concept_id(row["object_iri"])
            if s and o:
                facts.append((s, o, row))
                for kind, value in (s, o):
                    (mesh_ids if kind == "mesh" else gene_ids).add(value)

    chem_cur, chem_any, chem_ids, dis_ids_c = read_ctd(args.ctd_dir / "CTD_chemicals_diseases.tsv.gz",
                                                       mesh_ids, mesh_ids, 1, 4, 5)
    gene_cur, _, gene_known, dis_ids_g = read_ctd(args.ctd_dir / "CTD_curated_genes_diseases.tsv.gz",
                                                  gene_ids, mesh_ids, 0, 3, 4)
    disease_ids = dis_ids_c | dis_ids_g

    groups: dict[str, list[tuple[tuple[str, str], dict[str, Any]]]] = defaultdict(list)
    for (sk, sv), (ok, ov), row in facts:
        for (ak, av), (bk, bv) in (((sk, sv), (ok, ov)), ((ok, ov), (sk, sv))):
            if bk == "mesh" and bv in disease_ids:
                if ak == "mesh" and av in chem_ids and av not in disease_ids:
                    groups["chemical-disease"].append(((av, bv), row))
                    break
                if ak == "gene" and av in gene_known:
                    groups["gene-disease"].append(((av, bv), row))
                    break

    rng = random.Random(args.seed)
    report: dict[str, Any] = {"facts": sum(1 for _ in open(args.facts, encoding="utf-8")) - 1,
                              "facts_with_ids_on_both_ends": len(facts)}
    for name, items in groups.items():
        curated = chem_cur if name == "chemical-disease" else gene_cur
        lines: dict[str, Any] = {}
        subsets = {"all": items,
                   "2+ papers": [i for i in items if int(i[1]["support_documents"]) >= 2],
                   "5+ papers": [i for i in items if int(i[1]["support_documents"]) >= 5]}
        for label, subset in subsets.items():
            pairs = [p for p, _ in subset]
            lefts, rights = [a for a, _ in pairs], [b for _, b in pairs]
            baseline = []
            for _ in range(5):
                shuffled = rights[:]
                rng.shuffle(shuffled)
                baseline.append(share(list(zip(lefts, shuffled)), curated))
            entry = {"facts": len(pairs), "in_ctd_curated": share(pairs, curated),
                     "random_pairing_baseline": round(sum(baseline) / len(baseline), 3)}
            if name == "chemical-disease":
                entry["in_ctd_curated_or_inferred"] = share(pairs, chem_any)
            lines[label] = entry
        by_predicate = Counter(row["predicate"] for _, row in items)
        hits = Counter(row["predicate"] for p, row in items if p in curated)
        lines["by_predicate"] = {k: {"facts": n, "in_ctd_curated": round(hits[k] / n, 3)}
                                 for k, n in by_predicate.most_common()}
        report[name] = lines
    print(json.dumps(report, indent=2))
    if args.output:
        args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
