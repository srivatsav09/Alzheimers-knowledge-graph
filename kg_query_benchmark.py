#!/usr/bin/env python3
"""Benchmark the same questions on the knowledge graph as RDF (SPARQL, Oxigraph) and as a property
graph (Cypher, Neo4j).

Fairness rules:
  * Same data: both stores are built from the same <kg>.facts.csv (export-ttl here; kg_to_cypher.py
    for Neo4j). The RDF keeps the release's model (relations_to_ttl.py): each fact is an
    ado:AggregatedRelation record with rdf:subject / rdf:predicate / rdf:object and its counts, plus a
    direct `subject ado:<predicate> object` triple for facts asserted as edges (2+ papers).
  * Same questions: every query exists in both languages, and before timing, both must return the
    same rows (compared as sorted sets). A pair that disagrees is reported and not timed.
  * Same access path: both servers are called over HTTP from this script, one query at a time.
    Times are client wall-clock (request + server + JSON parsing), after warm-up runs.

    python kg_query_benchmark.py export-ttl --facts audit/v2_facts.csv --output facts.ttl
    python kg_query_benchmark.py run --sparql http://localhost:7878/query \\
        --neo4j http://localhost:7474 --neo4j-user neo4j --neo4j-password <pw> --output bench.json
"""

from __future__ import annotations

import argparse
import base64
import csv
import hashlib
import json
import statistics
import time
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any

ADO = "https://ai-lab.iu.edu/spacy-graph/alzheimers/ontology#"
PREFIXES = f"""PREFIX ado: <{ADO}>
PREFIX rdf: <http://www.w3.org/1999/02/22-rdf-syntax-ns#>
PREFIX skos: <http://www.w3.org/2004/02/skos/core#>
"""
FACT_TYPES = "['HAS_TYPE','ONTOLOGY_CLASS','RDF_TRIPLE']"   # Neo4j relationship types that are not facts


# --------------------------------------------------------------------------- RDF export

def lit(value: str) -> str:
    return '"' + value.replace("\\", "\\\\").replace('"', '\\"').replace("\n", " ").replace("\r", " ") + '"'


def db_id(iri: str) -> str:
    if "/concept/mesh/" in iri:
        return "MESH:" + iri.rsplit("/", 1)[1].upper()
    if "/concept/gene-symbol/" in iri:
        return "GENE:" + iri.rsplit("/", 1)[1].upper()
    return ""


def cmd_export_ttl(args: argparse.Namespace) -> None:
    from collections import Counter, defaultdict
    csv.field_size_limit(10 ** 8)
    labels: dict[str, Counter] = defaultdict(Counter)
    types: dict[str, Counter] = defaultdict(Counter)
    facts = 0
    with args.facts.open(encoding="utf-8") as src, args.output.open("w", encoding="utf-8", newline="\n") as out:
        out.write(f"@prefix ado: <{ADO}> .\n@prefix rdf: <http://www.w3.org/1999/02/22-rdf-syntax-ns#> .\n"
                  "@prefix skos: <http://www.w3.org/2004/02/skos/core#> .\n"
                  "@prefix xsd: <http://www.w3.org/2001/XMLSchema#> .\n\n")
        for row in csv.DictReader(src):
            s, o, p = row["subject_iri"], row["object_iri"], row["predicate"]
            for side in ("subject", "object"):
                labels[row[f"{side}_iri"]][row[side]] += 1
                types[row[f"{side}_iri"]][row[f"{side}_type"]] += 1
            fact = "https://ai-lab.iu.edu/spacy-graph/alzheimers/fact/" + hashlib.sha1(f"{s}|{p}|{o}".encode()).hexdigest()[:20]
            out.write(f"<{fact}> a ado:AggregatedRelation ; rdf:subject <{s}> ; rdf:predicate ado:{p} ; rdf:object <{o}> ;\n"
                      f"  ado:supportDocuments {int(row['support_documents'])} ; ado:supportStatements {int(row['support_statements'])} ;\n"
                      f"  ado:maxConfidence \"{float(row['max_confidence'])}\"^^xsd:decimal ; "
                      f"ado:meanConfidence \"{float(row['mean_confidence'])}\"^^xsd:decimal ;\n"
                      f"  ado:evidence {lit(row['best_evidence'])} .\n")
            if row["asserted_as_edge"] == "True":
                out.write(f"<{s}> ado:{p} <{o}> .\n")
            facts += 1
        for iri, counts in labels.items():
            parts = [f"<{iri}> a skos:Concept", f"skos:prefLabel {lit(counts.most_common(1)[0][0])}",
                     f"ado:semanticType ado:{types[iri].most_common(1)[0][0]}"]
            if db_id(iri):
                parts.append(f"ado:databaseId {lit(db_id(iri))}")
            out.write(" ; ".join(parts) + " .\n")
    print(json.dumps({"facts": facts, "concepts": len(labels), "output": str(args.output)}, indent=2))


# --------------------------------------------------------------------------- query pairs
# Each pair returns the same columns. Values are compared as strings after rounding numbers.

AD = "MESH:D000544"
RELS = " ".join("ado:" + p for p in ["causes", "contributes_to", "increases_risk_of", "decreases_risk_of", "treats",
                                     "has_phenotype", "biomarker_for", "used_to_diagnose", "measures", "increases",
                                     "decreases", "interacts_with", "located_in", "associated_with"])
QUERIES: list[dict[str, str]] = [
    {"name": "Q1 lookup by ID",
     "what": "find Alzheimer's disease by its MeSH ID",
     "cypher": f"MATCH (c:Concept {{dbId: '{AD}'}}) RETURN c.iri AS iri, c.label AS label",
     "sparql": f"SELECT ?iri ?label WHERE {{ ?iri ado:databaseId \"{AD}\" ; skos:prefLabel ?label }}"},
    {"name": "Q2 one-hop neighbours",
     "what": "every fact touching Alzheimer's with 5+ papers (both directions)",
     "cypher": f"MATCH (c:Concept {{dbId: '{AD}'}})-[r]-(x:Concept) WHERE NOT type(r) IN {FACT_TYPES} AND r.papers >= 5 "
               "RETURN x.iri AS other, toLower(type(r)) AS relation, r.papers AS papers",
     "sparql": f"SELECT ?other ?relation ?papers WHERE {{ ?c ado:databaseId \"{AD}\" . "
               "{ ?f rdf:subject ?c ; rdf:object ?other } UNION { ?f rdf:object ?c ; rdf:subject ?other } "
               "?f ado:supportDocuments ?papers . FILTER(?papers >= 5) ?f rdf:predicate ?p . "
               "BIND(STRAFTER(STR(?p), \"#\") AS ?relation) }"},
    {"name": "Q3 top-k by relation",
     "what": "the 20 best-supported treatments of Alzheimer's",
     "cypher": f"MATCH (t:Concept)-[r:TREATS]->(c:Concept {{dbId: '{AD}'}}) "
               "RETURN t.iri AS treatment, r.papers AS papers ORDER BY papers DESC, treatment LIMIT 20",
     "sparql": f"SELECT ?treatment ?papers WHERE {{ ?c ado:databaseId \"{AD}\" . "
               "?f rdf:object ?c ; rdf:predicate ado:treats ; rdf:subject ?treatment ; ado:supportDocuments ?papers } "
               "ORDER BY DESC(?papers) ?treatment LIMIT 20"},
    {"name": "Q4 two-hop pattern",
     "what": "things that interact with a risk factor of Alzheimer's",
     "cypher": f"MATCH (g:Concept)-[:INTERACTS_WITH]-(m:Concept)-[:INCREASES_RISK_OF]->(c:Concept {{dbId: '{AD}'}}) "
               "WHERE g <> m RETURN DISTINCT g.iri AS partner, m.iri AS risk_factor",
     # Risk factors first in a subquery: Oxigraph's planner times out (>2 min) on the flat union form.
     "sparql": f"SELECT DISTINCT ?partner ?risk_factor WHERE {{ {{ SELECT DISTINCT ?risk_factor WHERE {{ "
               f"?c ado:databaseId \"{AD}\" . ?f1 rdf:object ?c ; rdf:predicate ado:increases_risk_of ; rdf:subject ?risk_factor }} }} "
               "{ ?f2 rdf:object ?risk_factor ; rdf:predicate ado:interacts_with ; rdf:subject ?partner } UNION "
               "{ ?f2 rdf:subject ?risk_factor ; rdf:predicate ado:interacts_with ; rdf:object ?partner } "
               "FILTER(?partner != ?risk_factor) }"},
    {"name": "Q5 aggregation",
     "what": "number of facts per relation over the whole graph",
     "cypher": f"MATCH ()-[r]->() WHERE NOT type(r) IN {FACT_TYPES} RETURN toLower(type(r)) AS relation, count(*) AS facts",
     "sparql": "SELECT ?relation (COUNT(?f) AS ?facts) WHERE { ?f rdf:predicate ?p . "
               "BIND(STRAFTER(STR(?p), \"#\") AS ?relation) } GROUP BY ?relation"},
    {"name": "Q6 text search",
     "what": "concepts whose name contains 'amyloid'",
     "cypher": "MATCH (c:Concept) WHERE toLower(c.label) CONTAINS 'amyloid' RETURN c.iri AS concept",
     "sparql": "SELECT ?concept WHERE { ?concept skos:prefLabel ?l FILTER(CONTAINS(LCASE(?l), \"amyloid\")) }"},
    {"name": "Q7 two-hop reach",
     "what": "concepts within two edges of APOE (edges = facts with 2+ papers, any direction)",
     "cypher": f"MATCH (a:Concept {{dbId: 'GENE:APOE'}})-[r1]-(m:Concept)-[r2]-(x:Concept) "
               f"WHERE NOT type(r1) IN {FACT_TYPES} AND NOT type(r2) IN {FACT_TYPES} AND r1.papers >= 2 AND r2.papers >= 2 "
               "AND x <> a RETURN count(DISTINCT x) AS reachable",
     "sparql": "SELECT (COUNT(DISTINCT ?x) AS ?reachable) WHERE { ?a ado:databaseId \"GENE:APOE\" . "
               "VALUES ?p1 { " + RELS + " } VALUES ?p2 { " + RELS + " } "
               "{ ?a ?p1 ?m } UNION { ?m ?p1 ?a } { ?m ?p2 ?x } UNION { ?x ?p2 ?m } FILTER(?x != ?a) }"},
]


# --------------------------------------------------------------------------- clients

def post(url: str, body: bytes, headers: dict[str, str]) -> Any:
    request = urllib.request.Request(url, data=body, headers=headers, method="POST")
    with urllib.request.urlopen(request, timeout=600) as response:
        return json.loads(response.read())


def run_sparql(endpoint: str, query: str) -> list[tuple]:
    data = post(endpoint, urllib.parse.urlencode({"query": PREFIXES + query}).encode(),
                {"Content-Type": "application/x-www-form-urlencoded", "Accept": "application/sparql-results+json"})
    names = data["head"]["vars"]
    return [tuple(norm(b.get(n, {}).get("value")) for n in names) for b in data["results"]["bindings"]]


def run_cypher(base: str, auth: str, query: str) -> list[tuple]:
    data = post(base.rstrip("/") + "/db/neo4j/tx/commit", json.dumps({"statements": [{"statement": query}]}).encode(),
                {"Content-Type": "application/json", "Accept": "application/json", "Authorization": "Basic " + auth})
    if data.get("errors"):
        raise RuntimeError(data["errors"])
    return [tuple(norm(v) for v in row["row"]) for row in data["results"][0]["data"]]


def run_arcadedb(base: str, auth: str, database: str, query: str) -> list[tuple]:
    """ArcadeDB runs the same Cypher as Neo4j (language opencypher over its HTTP command API)."""
    data = post(base.rstrip("/") + f"/api/v1/command/{database}",
                json.dumps({"language": "opencypher", "command": query, "limit": -1}).encode(),
                {"Content-Type": "application/json", "Accept": "application/json", "Authorization": "Basic " + auth})
    rows = data.get("result") or []
    return [tuple(norm(v) for v in row.values()) for row in rows]


def norm(value: Any) -> str:
    """Compare values across stores: numbers rounded, everything as a string."""
    if value is None:
        return ""
    try:
        number = float(value)
        return str(int(number)) if number == int(number) else f"{number:.4f}"
    except (TypeError, ValueError):
        return str(value)


def timed(fn, repeats: int, warmup: int) -> dict[str, float]:
    for _ in range(warmup):
        fn()
    times = []
    for _ in range(repeats):
        start = time.perf_counter()
        fn()
        times.append((time.perf_counter() - start) * 1000)
    times.sort()
    return {"median_ms": round(statistics.median(times), 2),
            "p95_ms": round(times[min(len(times) - 1, int(0.95 * len(times)))], 2),
            "min_ms": round(times[0], 2)}


def cmd_run(args: argparse.Namespace) -> None:
    auth = base64.b64encode(f"{args.neo4j_user}:{args.neo4j_password}".encode()).decode()
    arcade_auth = base64.b64encode(f"{args.arcadedb_user}:{args.arcadedb_password}".encode()).decode()
    results = []
    for q in QUERIES:
        sparql_rows = run_sparql(args.sparql, q["sparql"])
        cypher_rows = run_cypher(args.neo4j, auth, q["cypher"])
        same = sorted(sparql_rows) == sorted(cypher_rows)
        entry: dict[str, Any] = {"query": q["name"], "what": q["what"], "rows": len(cypher_rows), "same_results": same}
        if not same:
            entry["sparql_rows"], entry["cypher_rows"] = len(sparql_rows), len(cypher_rows)
            only_s = sorted(set(sparql_rows) - set(cypher_rows))[:3]
            only_c = sorted(set(cypher_rows) - set(sparql_rows))[:3]
            entry["examples"] = {"only_sparql": only_s, "only_cypher": only_c}
        else:
            entry["sparql"] = timed(lambda: run_sparql(args.sparql, q["sparql"]), args.repeats, args.warmup)
            entry["cypher"] = timed(lambda: run_cypher(args.neo4j, auth, q["cypher"]), args.repeats, args.warmup)
            entry["speedup_cypher_vs_sparql"] = round(entry["sparql"]["median_ms"] / max(entry["cypher"]["median_ms"], 1e-6), 2)
        if args.arcadedb:
            arcade = lambda: run_arcadedb(args.arcadedb, arcade_auth, args.arcadedb_database, q["cypher"])
            arcade_rows = arcade()
            entry["arcadedb_same_results"] = sorted(arcade_rows) == sorted(cypher_rows)
            if entry["arcadedb_same_results"]:
                entry["arcadedb"] = timed(arcade, args.repeats, args.warmup)
            else:
                entry["arcadedb_rows"] = len(arcade_rows)
                entry["arcadedb_examples"] = {"only_arcadedb": sorted(set(arcade_rows) - set(cypher_rows))[:3],
                                              "only_neo4j": sorted(set(cypher_rows) - set(arcade_rows))[:3]}
        results.append(entry)
        print(json.dumps(entry), flush=True)
    if args.output:
        args.output.write_text(json.dumps({"repeats": args.repeats, "warmup": args.warmup, "results": results},
                                          indent=2) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("export-ttl")
    e.add_argument("--facts", type=Path, required=True)
    e.add_argument("--output", type=Path, required=True)
    r = sub.add_parser("run")
    r.add_argument("--sparql", required=True, help="SPARQL query endpoint, e.g. http://localhost:7878/query")
    r.add_argument("--neo4j", required=True, help="Neo4j HTTP base URL, e.g. http://localhost:7474")
    r.add_argument("--neo4j-user", default="neo4j")
    r.add_argument("--neo4j-password", required=True)
    r.add_argument("--arcadedb", help="optional ArcadeDB base URL, e.g. http://localhost:2480 (runs the Cypher queries)")
    r.add_argument("--arcadedb-user", default="root")
    r.add_argument("--arcadedb-password", default="")
    r.add_argument("--arcadedb-database", default="kg")
    r.add_argument("--repeats", type=int, default=20)
    r.add_argument("--warmup", type=int, default=3)
    r.add_argument("--output", type=Path)
    args = parser.parse_args()
    {"export-ttl": cmd_export_ttl, "run": cmd_run}[args.cmd](args)


if __name__ == "__main__":
    main()
