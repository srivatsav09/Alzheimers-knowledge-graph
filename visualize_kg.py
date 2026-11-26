#!/usr/bin/env python3
"""Draw an interactive HTML picture of the strongest KG facts (from alzheimers_kg.facts.csv).

    # top 300 facts supported by >= 3 papers
    python visualize_kg.py --facts kg_release/v0_year2021/alzheimers_kg.facts.csv --output kg_top.html
    # everything around one concept
    python visualize_kg.py --facts ... --focus "alzheimer's disease" --output kg_ad.html

Open the HTML in a browser (needs internet once, to load the vis-network library).
Nodes are coloured by entity type; edge width = number of supporting papers;
hover an edge to see its evidence sentence.
"""

from __future__ import annotations

import argparse
import csv
import html
import json
import sys
from collections import Counter
from pathlib import Path

PALETTE = ["#4e79a7", "#f28e2b", "#e15759", "#76b7b2", "#59a14f", "#edc948", "#b07aa1",
           "#ff9da7", "#9c755f", "#bab0ac", "#86bcb6", "#d37295", "#a0cbe8", "#8cd17d"]

TEMPLATE = """<!doctype html>
<html><head><meta charset="utf-8"><title>Alzheimer's KG</title>
<script src="https://unpkg.com/vis-network@9.1.9/standalone/umd/vis-network.min.js"></script>
<style>
 body {{ margin:0; font-family: system-ui, sans-serif; background:#fff; }}
 #graph {{ width:100vw; height:100vh; }}
 #info {{ position:absolute; top:10px; left:10px; background:#fffe; padding:8px 12px;
         border:1px solid #ccc; border-radius:6px; font-size:13px; max-width:340px; }}
 .dot {{ display:inline-block; width:10px; height:10px; border-radius:50%; margin-right:4px; }}
</style></head><body>
<div id="info"><b>{title}</b><br>{subtitle}<br>{legend}</div>
<div id="graph"></div>
<script>
const nodes = new vis.DataSet({nodes});
const edges = new vis.DataSet({edges});
new vis.Network(document.getElementById("graph"), {{nodes, edges}}, {{
  physics: {{ solver: "forceAtlas2Based", stabilization: {{ iterations: 300 }} }},
  edges: {{ arrows: "to", smooth: false, font: {{ size: 9, align: "middle" }} }},
  nodes: {{ shape: "dot", font: {{ size: 12 }} }},
  interaction: {{ hover: true, tooltipDelay: 100 }}
}});
</script></body></html>
"""


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--facts", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--min-papers", type=int, default=3)
    parser.add_argument("--max-edges", type=int, default=300)
    parser.add_argument("--focus", help="only facts touching this concept label (case-insensitive substring)")
    parser.add_argument("--drop-types", default="PERSON_ROLE_OR_ORGANIZATION,RESEARCH_CONCEPT",
                        help="comma-separated entity types to leave out (noisy, not biomedical)")
    args = parser.parse_args()
    csv.field_size_limit(sys.maxsize if sys.maxsize < 2**31 else 2**31 - 1)

    dropped = {t.strip() for t in args.drop_types.split(",") if t.strip()}
    focus = args.focus.lower() if args.focus else None
    rows = []
    with args.facts.open(encoding="utf-8") as stream:
        for row in csv.DictReader(stream):
            if int(row["support_documents"]) < args.min_papers:
                break  # file is sorted by support_documents, descending
            if row["subject_type"] in dropped or row["object_type"] in dropped:
                continue
            if row["subject"] == row["object"]:
                continue
            if focus and focus not in row["subject"].lower() and focus not in row["object"].lower():
                continue
            rows.append(row)
            if len(rows) >= args.max_edges:
                break
    if not rows:
        sys.exit("No facts matched; lower --min-papers or change --focus.")

    types = sorted({r["subject_type"] for r in rows} | {r["object_type"] for r in rows})
    color = {t: PALETTE[i % len(PALETTE)] for i, t in enumerate(types)}
    degree: Counter = Counter()
    node_type: dict[str, str] = {}
    for r in rows:
        for name, kind in ((r["subject"], r["subject_type"]), (r["object"], r["object_type"])):
            degree[name] += int(r["support_documents"])
            node_type[name] = kind
    ids = {name: i for i, name in enumerate(node_type)}
    nodes = [{"id": ids[n], "label": n, "color": color[t], "value": degree[n],
              "title": f"{n} ({t}), {degree[n]} paper-supports"} for n, t in node_type.items()]
    edges = [{"from": ids[r["subject"]], "to": ids[r["object"]], "label": r["predicate"],
              "width": 1 + min(8, int(r["support_documents"]) / 3),
              "title": f"{r['subject']} {r['predicate']} {r['object']}\n"
                       f"{r['support_documents']} papers, max conf {r['max_confidence']}\n\n"
                       f"{r['best_evidence'][:400]}"} for r in rows]
    legend = " ".join(f'<span class="dot" style="background:{color[t]}"></span>{html.escape(t)}' for t in types)
    title = f"Alzheimer's KG: {'facts about ' + html.escape(args.focus) if args.focus else 'strongest facts'}"
    subtitle = f"{len(edges)} facts, {len(nodes)} concepts, each supported by ≥ {args.min_papers} papers"
    args.output.write_text(TEMPLATE.format(title=title, subtitle=subtitle, legend=legend,
                                           nodes=json.dumps(nodes), edges=json.dumps(edges)), encoding="utf-8")
    print(f"Wrote {args.output}: {len(nodes)} nodes, {len(edges)} edges")


if __name__ == "__main__":
    main()
