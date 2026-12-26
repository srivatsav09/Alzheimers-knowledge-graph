#!/usr/bin/env python3
"""Export a knowledge-graph release as a clean property graph (openCypher), for Neo4j and GNNs.

Reads <kg>.facts.csv (one row per subject-predicate-object fact, written by relations_to_ttl.py) and writes:

  (:Concept:<TYPE> {iri, label, type, dbId})            one node per concept
  (:Concept)-[:<PREDICATE> {papers, statements, maxConfidence, meanConfidence, edge, evidence}]->(:Concept)
  (:EntityType {name, iri})  and  (:Concept)-[:HAS_TYPE]->(:EntityType)

so a fact is ONE edge with its numbers as properties, not a reified RDF record. EntityType.iri is the
class IRI in ado_ontology.ttl, so this graph joins the ontology exported with code/graphs/rdf_to_cypher.py.
(That generic converter is right for the small ontology; the full release TTL has ~51M triples of
mentions and provenance and is too large and too fine-grained for it.)

    python kg_to_cypher.py --facts kg_release/<d>_v1/<d>_kg.facts.csv --output <d>_kg.cypher
    python kg_to_cypher.py --facts ... --min-papers 2          # only the facts asserted as edges (2+ papers)
    cypher-shell -u neo4j -p <password> -f <d>_kg.cypher        # Neo4j 5; MERGE makes re-imports idempotent
    python kg_to_cypher.py --facts ... --neo4j-http http://localhost:7474 --neo4j-password <pw>      # big graphs
    python kg_to_cypher.py --facts ... --arcadedb-http http://localhost:2480 --arcadedb-password <pw> # ArcadeDB
"""

from __future__ import annotations

import argparse
import csv
import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

ADO = "https://ai-lab.iu.edu/spacy-graph/alzheimers/ontology#"


def cypher(value: Any) -> str:
    """A Cypher literal (strings via JSON escaping, which openCypher string literals accept)."""
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, (int, float)):
        return repr(value)
    if isinstance(value, list):
        return "[" + ", ".join(cypher(v) for v in value) + "]"
    if isinstance(value, dict):
        return "{" + ", ".join(f"{k}: {cypher(v)}" for k, v in value.items()) + "}"
    return json.dumps(str(value), ensure_ascii=False)


def safe_name(value: str) -> str:
    """Label / relationship type: letters, digits and underscores only."""
    name = re.sub(r"[^A-Za-z0-9_]", "_", value)
    return name if name and not name[0].isdigit() else "_" + name


def db_id(iri: str) -> str:
    if "/concept/mesh/" in iri:
        return "MESH:" + iri.rsplit("/", 1)[1].upper()
    if "/concept/gene-symbol/" in iri:
        return "GENE:" + iri.rsplit("/", 1)[1].upper()
    return ""


def batches(rows: list[dict[str, Any]], size: int):
    for start in range(0, len(rows), size):
        yield rows[start:start + size]


def load_http(args: argparse.Namespace, schema_ops: list[str], ops: list[tuple[str, list]], link: str) -> None:
    """Run every operation through Neo4j's HTTP API, one transaction per batch, rows as a parameter."""
    import base64
    import time
    import urllib.request
    url = args.neo4j_http.rstrip("/") + f"/db/{args.neo4j_database}/tx/commit"
    auth = base64.b64encode(f"{args.neo4j_user}:{args.neo4j_password}".encode()).decode()

    def send(statement: str, rows: list | None = None) -> None:
        body = {"statements": [{"statement": statement, **({"parameters": {"rows": rows}} if rows is not None else {})}]}
        request = urllib.request.Request(url, data=json.dumps(body).encode(), method="POST", headers={
            "Content-Type": "application/json", "Accept": "application/json", "Authorization": "Basic " + auth})
        with urllib.request.urlopen(request, timeout=600) as response:
            errors = json.loads(response.read()).get("errors")
        if errors:
            raise RuntimeError(errors)

    start = time.time()
    for statement in schema_ops:
        send(statement)
    for number, (query, rows) in enumerate(ops, 1):
        send(query, rows)
        if number % 100 == 0 or number == len(ops):
            print(f"  {number}/{len(ops)} batches, {time.time() - start:.0f}s", flush=True)
    send(link)


# ArcadeDB (open source, Apache 2.0) runs the same Cypher; its indexes are declared in ArcadeDB SQL.
ARCADEDB_SCHEMA = [
    "CREATE VERTEX TYPE Concept IF NOT EXISTS",
    "CREATE VERTEX TYPE EntityType IF NOT EXISTS",
    "CREATE PROPERTY Concept.iri IF NOT EXISTS STRING",
    "CREATE PROPERTY Concept.dbId IF NOT EXISTS STRING",
    "CREATE PROPERTY EntityType.name IF NOT EXISTS STRING",
    "CREATE INDEX IF NOT EXISTS ON Concept (iri) UNIQUE",
    "CREATE INDEX IF NOT EXISTS ON Concept (dbId) NOTUNIQUE",
    "CREATE INDEX IF NOT EXISTS ON EntityType (name) UNIQUE",
]


def load_arcadedb(args: argparse.Namespace, ops: list[tuple[str, list]], link: str) -> None:
    """Load into ArcadeDB over its HTTP API: SQL for the schema, then the same parameterised Cypher."""
    import base64
    import time
    import urllib.error
    import urllib.request
    base = args.arcadedb_http.rstrip("/") + "/api/v1"
    auth = base64.b64encode(f"{args.arcadedb_user}:{args.arcadedb_password}".encode()).decode()
    headers = {"Content-Type": "application/json", "Authorization": "Basic " + auth}

    def post(url: str, body: dict) -> dict:
        request = urllib.request.Request(url, data=json.dumps(body).encode(), method="POST", headers=headers)
        try:
            with urllib.request.urlopen(request, timeout=600) as response:
                return json.loads(response.read() or b"{}")
        except urllib.error.HTTPError as error:
            raise RuntimeError(error.read().decode(errors="replace")[:500]) from None

    exists = urllib.request.Request(f"{base}/exists/{args.arcadedb_database}", headers=headers)
    with urllib.request.urlopen(exists, timeout=60) as response:
        if not json.loads(response.read()).get("result"):
            post(f"{base}/server", {"command": f"create database {args.arcadedb_database}"})
    command = f"{base}/command/{args.arcadedb_database}"
    for statement in ARCADEDB_SCHEMA:
        post(command, {"language": "sql", "command": statement})
    start = time.time()
    for number, (query, rows) in enumerate(ops, 1):
        post(command, {"language": "opencypher", "command": query, "params": {"rows": rows}})
        if number % 100 == 0 or number == len(ops):
            print(f"  {number}/{len(ops)} batches, {time.time() - start:.0f}s", flush=True)
    post(command, {"language": "opencypher", "command": link})


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--facts", type=Path, required=True, help="<kg>.facts.csv from relations_to_ttl.py")
    parser.add_argument("--output", type=Path, help="output .cypher script (data inlined; fine up to ~50k facts)")
    parser.add_argument("--neo4j-http", help="instead of a script, load directly with parameterised batches, e.g. "
                                             "http://localhost:7474 (recommended for the full graph)")
    parser.add_argument("--neo4j-user", default="neo4j")
    parser.add_argument("--neo4j-password", default="")
    parser.add_argument("--neo4j-database", default="neo4j")
    parser.add_argument("--arcadedb-http", help="load directly into ArcadeDB instead, e.g. http://localhost:2480")
    parser.add_argument("--arcadedb-user", default="root")
    parser.add_argument("--arcadedb-password", default="")
    parser.add_argument("--arcadedb-database", default="kg")
    parser.add_argument("--min-papers", type=int, default=1, help="keep facts supported by at least N papers")
    parser.add_argument("--no-evidence", action="store_true", help="leave out the evidence sentence (smaller file)")
    parser.add_argument("--batch-size", type=int, default=1000, help="rows per UNWIND statement")
    parser.add_argument("--no-constraint", action="store_true",
                        help="skip the Neo4j uniqueness constraint (for Apache AGE / ArcadeDB)")
    args = parser.parse_args()
    if not (args.output or args.neo4j_http or args.arcadedb_http):
        parser.error("give --output, --neo4j-http and/or --arcadedb-http")

    csv.field_size_limit(10 ** 8)
    types: dict[str, Counter] = defaultdict(Counter)
    labels: dict[str, Counter] = defaultdict(Counter)
    edges: dict[str, list[dict[str, Any]]] = defaultdict(list)
    with args.facts.open(encoding="utf-8") as stream:
        for row in csv.DictReader(stream):
            if int(row["support_documents"]) < args.min_papers:
                continue
            for side in ("subject", "object"):
                types[row[f"{side}_iri"]][row[f"{side}_type"]] += 1
                labels[row[f"{side}_iri"]][row[side]] += 1
            props: dict[str, Any] = {
                "papers": int(row["support_documents"]), "statements": int(row["support_statements"]),
                "maxConfidence": float(row["max_confidence"]), "meanConfidence": float(row["mean_confidence"]),
                "edge": row["asserted_as_edge"] == "True"}
            if not args.no_evidence:
                props["evidence"] = row["best_evidence"]
            edges[row["predicate"]].append({"s": row["subject_iri"], "o": row["object_iri"], "p": props})

    by_type: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for iri, counts in types.items():
        kind = counts.most_common(1)[0][0]
        by_type[kind].append({"iri": iri, "label": labels[iri].most_common(1)[0][0], "type": kind, "dbId": db_id(iri)})

    # Each operation = (Cypher with $rows, rows). The script inlines rows; the HTTP loader sends them as a
    # parameter, so Neo4j compiles each query once (inlined literals fill its query cache on big graphs).
    schema_ops = [] if args.no_constraint else [
        "CREATE CONSTRAINT concept_iri IF NOT EXISTS FOR (c:Concept) REQUIRE c.iri IS UNIQUE",
        "CREATE CONSTRAINT entity_type IF NOT EXISTS FOR (t:EntityType) REQUIRE t.name IS UNIQUE",
        "CREATE INDEX concept_dbid IF NOT EXISTS FOR (c:Concept) ON (c.dbId)"]
    ops: list[tuple[str, list[dict[str, Any]]]] = [
        ("UNWIND $rows AS row MERGE (t:EntityType {name: row.name}) SET t.iri = row.iri",
         [{"name": t, "iri": ADO + t} for t in sorted(by_type)])]
    for kind, rows in sorted(by_type.items()):
        for chunk in batches(rows, args.batch_size):
            ops.append((f"UNWIND $rows AS row MERGE (c:Concept {{iri: row.iri}}) SET c:{safe_name(kind)}, "
                        "c.label = row.label, c.type = row.type, c.dbId = row.dbId "
                        "WITH c, row MATCH (t:EntityType {name: row.type}) MERGE (c)-[:HAS_TYPE]->(t)", chunk))
    for predicate, rows in sorted(edges.items()):
        for chunk in batches(rows, args.batch_size):
            ops.append((f"UNWIND $rows AS row MATCH (s:Concept {{iri: row.s}}), (o:Concept {{iri: row.o}}) "
                        f"MERGE (s)-[r:{safe_name(predicate.upper())}]->(o) SET r += row.p", chunk))
    # Join to the ontology if it was loaded with code/graphs/rdf_to_cypher.py (matches nothing otherwise).
    link = "MATCH (t:EntityType) MATCH (n:RDFNode {uri: t.iri}) MERGE (t)-[:ONTOLOGY_CLASS]->(n)"

    if args.output:
        with args.output.open("w", encoding="utf-8", newline="\n") as out:
            out.write("// Generated by kg_to_cypher.py from " + args.facts.name + "\n")
            out.write("// (:Concept:<TYPE>)-[:<PREDICATE> {papers, statements, maxConfidence, meanConfidence, edge, evidence}]->(:Concept)\n\n")
            for statement in schema_ops:
                out.write(statement + ";\n")
            for query, rows in ops:
                out.write(query.replace("UNWIND $rows", "UNWIND " + cypher(rows), 1) + ";\n")
            out.write("\n// Link each type to its ontology class (needs ado_ontology.ttl loaded via rdf_to_cypher.py)\n"
                      + link + ";\n")
    if args.neo4j_http:
        load_http(args, schema_ops, ops, link)
    if args.arcadedb_http:
        load_arcadedb(args, ops, link)

    summary = {"facts_csv": str(args.facts), "output": str(args.output), "min_papers": args.min_papers,
               "concepts": sum(len(v) for v in by_type.values()),
               "concepts_by_type": {k: len(v) for k, v in sorted(by_type.items())},
               "edges": sum(len(v) for v in edges.values()),
               "edges_by_predicate": {k: len(v) for k, v in sorted(edges.items(), key=lambda kv: -len(kv[1]))}}
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
