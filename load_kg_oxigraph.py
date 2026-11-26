#!/usr/bin/env python3
"""Bulk-load the KG Turtle file into an on-disk Oxigraph store (queryable with SPARQL).

    python load_kg_oxigraph.py --ttl kg_release/v0_year2021/alzheimers_kg.ttl \
        --store kg_release/v0_year2021/oxigraph_store

Requires pyoxigraph >= 0.4 (pip install pyoxigraph). The store directory must not exist yet
(delete it to reload). Query it with query_kg.py.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import pyoxigraph as ox


QUERY_COUNTS = """
PREFIX ado: <https://ai-lab.iu.edu/spacy-graph/alzheimers/ontology#>
PREFIX skos: <http://www.w3.org/2004/02/skos/core#>
SELECT ?type (COUNT(?s) AS ?n) WHERE {
  VALUES ?type { skos:Concept ado:Mention ado:RelationStatement ado:AggregatedRelation ado:Document ado:Paragraph }
  ?s a ?type .
} GROUP BY ?type
"""


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--ttl", type=Path, required=True)
    parser.add_argument("--store", type=Path, required=True)
    args = parser.parse_args()
    if args.store.exists():
        parser.error(f"{args.store} already exists; delete it to reload")

    started = time.time()
    store = ox.Store(str(args.store))
    print(f"Loading {args.ttl} ({args.ttl.stat().st_size / 1e9:.1f} GB) ...", flush=True)
    store.bulk_load(path=str(args.ttl), format=ox.RdfFormat.TURTLE)
    store.optimize()
    loaded = time.time()
    print(f"Loaded in {(loaded - started) / 60:.1f} min; {len(store):,} triples", flush=True)

    counts = {str(row["type"].value).rsplit("#", 1)[-1]: int(row["n"].value) for row in store.query(QUERY_COUNTS)}
    summary = {"ttl": str(args.ttl), "store": str(args.store), "triples": len(store),
               "load_minutes": round((loaded - started) / 60, 1), "instances": counts}
    print(json.dumps(summary, indent=2))
    (args.store.parent / "oxigraph_store.summary.json").write_text(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    main()
