#!/usr/bin/env python3
"""Ask questions of the Oxigraph KG store with ready-made SPARQL queries.

Examples (concept names match the concept label, case-insensitive):
    python query_kg.py --store STORE neighbors --concept "apoe"
    python query_kg.py --store STORE neighbors --concept "amyloid" --contains
    python query_kg.py --store STORE top-facts --predicate treats
    python query_kg.py --store STORE evidence --subject "apoe" --predicate increases_risk_of --object "alzheimer's disease"
    python query_kg.py --store STORE sparql --query-file my_query.rq

Every command prints a table and can save it with --csv OUT.csv.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import pyoxigraph as ox

PREFIXES = """
PREFIX ado: <https://ai-lab.iu.edu/spacy-graph/alzheimers/ontology#>
PREFIX rdf: <http://www.w3.org/1999/02/22-rdf-syntax-ns#>
PREFIX skos: <http://www.w3.org/2004/02/skos/core#>
PREFIX dcterms: <http://purl.org/dc/terms/>
"""


def label_filter(variable: str, value: str, contains: bool) -> str:
    value = json.dumps(value.lower())  # quoted, escaped SPARQL string
    if contains:
        return f"FILTER(CONTAINS(LCASE(STR(?{variable})), {value}))"
    return f"FILTER(LCASE(STR(?{variable})) = {value})"


def resolve(store: ox.Store, label: str, contains: bool) -> str:
    """Find matching concept IRIs first (one scan of the labels) and return a SPARQL VALUES list.
    Filtering labels inside the main query makes Oxigraph compare every concept pair, which is very slow."""
    query = PREFIXES + f"SELECT DISTINCT ?c WHERE {{ ?c skos:prefLabel ?l . {label_filter('l', label, contains)} }}"
    iris = [f"<{row['c'].value}>" for row in store.query(query)]
    if not iris:
        raise SystemExit(f"No concept named {label!r}. Try --contains or another spelling.")
    print(f"'{label}' matched {len(iris)} concept(s)")
    return " ".join(iris)


def neighbors(args, store) -> str:
    """Every fact touching the concept, in either direction, by number of supporting papers."""
    return PREFIXES + f"""
SELECT ?direction ?predicate ?other ?other_type ?papers ?max_conf WHERE {{
  VALUES ?concept {{ {resolve(store, args.concept, args.contains)} }}
  {{ ?fact rdf:subject ?concept ; rdf:object ?o . BIND("->" AS ?direction) }}
  UNION
  {{ ?fact rdf:object ?concept ; rdf:subject ?o . BIND("<-" AS ?direction) }}
  ?fact a ado:AggregatedRelation ; rdf:predicate ?p ;
        ado:supportDocuments ?papers ; ado:maxConfidence ?max_conf .
  FILTER(?papers >= {args.min_papers})
  ?o skos:prefLabel ?other ; ado:semanticType ?ot .
  BIND(STRAFTER(STR(?p), "#") AS ?predicate)
  BIND(STRAFTER(STR(?ot), "#") AS ?other_type)
}} ORDER BY DESC(?papers) DESC(?max_conf) LIMIT {args.limit}
"""


def top_facts(args, store) -> str:
    """Best-supported facts overall, or for one predicate."""
    predicate = f"FILTER(?p = ado:{args.predicate})" if args.predicate else ""
    return PREFIXES + f"""
SELECT ?subject ?predicate ?object ?papers ?max_conf WHERE {{
  ?fact a ado:AggregatedRelation ; rdf:subject ?s ; rdf:predicate ?p ; rdf:object ?o ;
        ado:supportDocuments ?papers ; ado:maxConfidence ?max_conf .
  {predicate}
  ?s skos:prefLabel ?subject . ?o skos:prefLabel ?object .
  BIND(STRAFTER(STR(?p), "#") AS ?predicate)
}} ORDER BY DESC(?papers) DESC(?max_conf) LIMIT {args.limit}
"""


def evidence(args, store) -> str:
    """The sentences (and papers) behind one fact."""
    return PREFIXES + f"""
SELECT ?paper ?confidence ?sentence WHERE {{
  VALUES ?s {{ {resolve(store, args.subject, args.contains)} }}
  VALUES ?o {{ {resolve(store, args.object, args.contains)} }}
  ?st a ado:RelationStatement ; rdf:subject ?s ; rdf:predicate ado:{args.predicate} ; rdf:object ?o ;
      ado:evidence ?sentence ; ado:confidence ?confidence ; dcterms:isPartOf ?doc .
  BIND(STRAFTER(STR(?doc), "document/") AS ?paper)
}} ORDER BY DESC(?confidence) LIMIT {args.limit}
"""


def show(store: ox.Store, query: str, csv_path: Path | None) -> None:
    results = store.query(query)
    columns = [variable.value for variable in results.variables]
    rows = [[("" if row[c] is None else row[c].value) for c in columns] for row in results]
    if not rows:
        print("No results. Try --contains, a lower --min-papers, or check the spelling.")
    widths = [min(60, max([len(c)] + [len(str(r[i])) for r in rows])) for i, c in enumerate(columns)]
    print("  ".join(c.ljust(w) for c, w in zip(columns, widths)))
    for row in rows:
        print("  ".join(str(v)[:60].ljust(w) for v, w in zip(row, widths)))
    if csv_path:
        with csv_path.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(columns)
            writer.writerows(rows)
        print(f"Saved {len(rows)} rows to {csv_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--store", type=Path, required=True)
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--limit", type=int, default=30)
    common.add_argument("--csv", type=Path)
    commands = parser.add_subparsers(dest="command", required=True)

    p = commands.add_parser("neighbors", parents=[common], help="facts connected to a concept")
    p.add_argument("--concept", required=True)
    p.add_argument("--contains", action="store_true", help="substring match instead of exact label")
    p.add_argument("--min-papers", type=int, default=1)

    p = commands.add_parser("top-facts", parents=[common], help="best-supported facts")
    p.add_argument("--predicate")

    p = commands.add_parser("evidence", parents=[common], help="sentences supporting one fact")
    p.add_argument("--subject", required=True)
    p.add_argument("--predicate", required=True)
    p.add_argument("--object", required=True)
    p.add_argument("--contains", action="store_true")

    p = commands.add_parser("sparql", parents=[common], help="run your own SPARQL (prefixes ado/rdf/skos/dcterms are added)")
    p.add_argument("--query-file", type=Path, required=True)

    args = parser.parse_args()
    store = ox.Store.read_only(str(args.store))
    if args.command == "neighbors":
        query = neighbors(args, store)
    elif args.command == "top-facts":
        query = top_facts(args, store)
    elif args.command == "evidence":
        query = evidence(args, store)
    else:
        query = PREFIXES + args.query_file.read_text(encoding="utf-8")
    show(store, query, args.csv)


if __name__ == "__main__":
    main()
