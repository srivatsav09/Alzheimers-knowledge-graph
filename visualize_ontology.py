#!/usr/bin/env python3
"""Draw the ado ontology (entity types, relations, provenance) as one self-contained HTML page.

Three views, all read from the TTL (nothing is uploaded; the page works offline):
  1. Entity types: the 14 broad types under ado:Entity, each with its fine types, description and Biolink match.
  2. Relations: the 14 semantic relations. Pick one to see which subject types it can start from (domain)
     and which object types it can point to (range); "All" overlays every allowed pair. A matrix lists the
     relations allowed for each subject/object type pair.
  3. How a fact is stored: Document, Paragraph, Mention, Concept, RelationStatement and AggregatedRelation,
     with the properties that connect them and the values each carries.

    python visualize_ontology.py --ontology ado_ontology.ttl --output ontology_view.html
"""

from __future__ import annotations

import argparse
import html
import json
from pathlib import Path

try:
    from rdflib import Graph, Namespace
    from rdflib.collection import Collection
    from rdflib.namespace import OWL, RDF, RDFS, SKOS
except ImportError:  # only this script needs rdflib
    raise SystemExit("visualize_ontology.py needs rdflib:  pip install rdflib")

ADO_SUFFIX = "ontology#"

# Provenance links that relations_to_ttl.py writes but whose domain/range the TTL leaves open (or that come
# from rdf:/dcterms:). Shown so the "how a fact is stored" view is complete.
EXTRA_LINKS = [
    ("Paragraph", "dcterms:isPartOf", "Document", "The article the paragraph belongs to."),
    ("Mention", "ado:denotes", "Concept", None),
    ("Mention", "ado:semanticType", "EntityType", None),
    ("Concept", "ado:semanticType", "EntityType", None),
    ("Document", "ado:mentionsConcept", "Concept", None),
    ("RelationStatement", "rdf:subject / rdf:object", "Concept", "The two concepts the sentence links."),
    ("RelationStatement", "rdf:predicate", "Relation", "One of the 14 relations."),
    ("RelationStatement", "dcterms:isPartOf", "Document", "The article the evidence sentence is from."),
    ("AggregatedRelation", "rdf:subject / rdf:object", "Concept", "The two concepts of the fact."),
    ("AggregatedRelation", "rdf:predicate", "Relation", "One of the 14 relations."),
]
EXTRA_VALUES = {"Concept": ["skos:prefLabel", "skos:altLabel", "linkingMethod", "databaseId", "meshId", "umlsCui"]}


def local(uri) -> str:
    text = str(uri)
    return text.rsplit("#", 1)[-1].rsplit("/", 1)[-1]


def first(g: Graph, s, p):
    value = g.value(s, p)
    return str(value) if value is not None else None


def class_set(g: Graph, node) -> list[str]:
    """rdfs:domain/range value -> list of class names (a single class or an owl:unionOf list)."""
    if node is None:
        return []
    union = g.value(node, OWL.unionOf)
    if union is not None:
        return [local(c) for c in Collection(g, union)]
    return [local(node)]


def load(path: Path) -> dict:
    g = Graph()
    g.parse(path, format="turtle")
    ontology = next(g.subjects(RDF.type, OWL.Ontology))
    ado = Namespace(str(ontology) + "#")
    entity = ado.Entity

    order = [local(c) for c in Collection(g, g.value(entity, OWL.disjointUnionOf))] \
        if g.value(entity, OWL.disjointUnionOf) is not None else sorted(local(c) for c in g.subjects(RDFS.subClassOf, entity))
    types = []
    for name in order:
        uri = ado[name]
        matches = [f"{'exact' if p == SKOS.exactMatch else 'close'}: {local(o)}"
                   for p in (SKOS.exactMatch, SKOS.closeMatch) for o in g.objects(uri, p)]
        fine = sorted(first(g, c, RDFS.label) or local(c) for c in g.subjects(RDFS.subClassOf, uri))
        types.append({"id": name, "label": first(g, uri, RDFS.label) or name,
                      "comment": first(g, uri, RDFS.comment) or "", "matches": matches, "fine": fine})
    type_ids = {t["id"] for t in types}

    relations, provenance_props = [], []
    for prop in sorted(set(g.subjects(RDF.type, OWL.ObjectProperty)), key=str):
        domain, range_ = class_set(g, g.value(prop, RDFS.domain)), class_set(g, g.value(prop, RDFS.range))
        record = {"id": local(prop), "label": first(g, prop, RDFS.label) or local(prop),
                  "comment": first(g, prop, RDFS.comment) or "", "domain": domain, "range": range_}
        if domain and range_ and set(domain) <= type_ids and set(range_) <= type_ids:
            record["symmetric"] = (prop, RDF.type, OWL.SymmetricProperty) in g
            record["matches"] = [f"{'exact' if p == SKOS.exactMatch else 'close'}: {local(o)}"
                                 for p in (SKOS.exactMatch, SKOS.closeMatch) for o in g.objects(prop, p)]
            record["note"] = first(g, prop, SKOS.note) or ""
            relations.append(record)
        else:
            provenance_props.append(record)
    # keep the schema's order (the order the TTL lists them in)
    text = path.read_text(encoding="utf-8")
    relations.sort(key=lambda r: text.find(f"ado:{r['id']} a owl:ObjectProperty"))

    values: dict[str, list[str]] = {}
    for prop in g.subjects(RDF.type, OWL.DatatypeProperty):
        for cls in class_set(g, g.value(prop, RDFS.domain)) or ["Graph run / other"]:
            values.setdefault(cls, []).append(local(prop))
    for cls, extra in EXTRA_VALUES.items():
        values.setdefault(cls, [])
        values[cls] = extra + [v for v in values[cls] if v not in extra]
    for key in values:
        values[key] = sorted(set(values[key]), key=values[key].index)
    for name in ("linkingMethod", "databaseId", "meshId", "umlsCui"):
        if name in values.get("Graph run / other", []):
            values["Graph run / other"].remove(name)

    links = [{"from": d, "label": f"ado:{p['id']}", "to": r, "comment": p["comment"]}
             for p in provenance_props for d in p["domain"] for r in p["range"]]
    comments = {f"ado:{p['id']}": p["comment"] for p in provenance_props}
    for source, label, target, comment in EXTRA_LINKS:
        links.append({"from": source, "label": label, "to": target, "comment": comment or comments.get(label, "")})
    prov_classes = {local(c): first(g, c, RDFS.comment) or "" for c in g.subjects(RDF.type, OWL.Class)
                    if local(c) not in type_ids and g.value(c, RDFS.subClassOf) not in [ado[t] for t in type_ids]}

    return {"title": first(g, ontology, RDFS.label) or local(ontology), "iri": str(ontology),
            "comment": first(g, ontology, RDFS.comment) or "", "types": types, "relations": relations,
            "links": links, "values": values, "classes": prov_classes,
            "fine_count": sum(len(t["fine"]) for t in types)}


PAGE = r"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>__TITLE__</title>
<style>
:root{--surface:#ffffff;--panel:#f6f6f6;--line:#d9d9d9;--text:#191919;--muted:#666666;--accent:#257de0;--accent2:#f47230;
--accent-soft:#cce3fd;--edge:#b8b8b8;color-scheme:light dark}
@media (prefers-color-scheme:dark){:root{--surface:#191919;--panel:#232323;--line:#3a3a3a;--text:#efefef;--muted:#9c9c9c;
--accent:#338ced;--accent2:#e76624;--accent-soft:#1f3a5c;--edge:#555555}}
*{box-sizing:border-box}body{margin:0;font:14px/1.45 system-ui,-apple-system,"Segoe UI",Arial,sans-serif;background:var(--surface);color:var(--text)}
header{padding:20px 28px 0}h1{font-size:20px;margin:0 0 4px}header p{margin:0;color:var(--muted);max-width:900px}
.tabs{display:flex;gap:4px;padding:16px 28px 0;border-bottom:1px solid var(--line)}
.tabs button{font:inherit;padding:8px 14px;border:1px solid transparent;border-bottom:none;background:none;color:var(--muted);cursor:pointer;border-radius:6px 6px 0 0}
.tabs button.on{color:var(--text);border-color:var(--line);background:var(--surface);margin-bottom:-1px;font-weight:600}
section{display:none;padding:20px 28px 40px}section.on{display:block}
.sub{color:var(--muted);margin:0 0 16px}
.root{display:inline-block;padding:6px 12px;border:1.5px solid var(--text);border-radius:6px;font-weight:600;margin-bottom:14px}
.grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(270px,1fr));gap:12px}
.card{border:1px solid var(--line);border-radius:8px;padding:12px 14px;background:var(--surface)}
.card h3{margin:0 0 2px;font-size:14px}.card code{font-size:11.5px;color:var(--muted)}
.card p{margin:6px 0;color:var(--muted);font-size:13px}
.chips{display:flex;flex-wrap:wrap;gap:4px;margin-top:6px}
.chip{font-size:12px;padding:2px 8px;border-radius:10px;background:var(--panel);border:1px solid var(--line)}
.tag{font-size:11px;color:var(--muted)}
.rel-layout{display:grid;grid-template-columns:300px 1fr;gap:20px;align-items:start}
.rel-list{display:flex;flex-direction:column;gap:4px}
.rel-list button{font:inherit;text-align:left;padding:7px 10px;border:1px solid var(--line);border-radius:6px;background:var(--surface);color:var(--text);cursor:pointer}
.rel-list button:hover{border-color:var(--accent)}
.rel-list button.on{border-color:var(--accent);box-shadow:inset 3px 0 0 var(--accent);font-weight:600}
.badge{font-size:10.5px;padding:1px 6px;border-radius:8px;border:1px solid var(--line);color:var(--muted);margin-left:4px;font-weight:400}
.detail{border:1px solid var(--line);border-radius:8px;padding:10px 14px;margin-bottom:10px;min-height:64px}
.detail h3{margin:0 0 4px;font-size:15px}.detail p{margin:2px 0;color:var(--muted)}
svg text{fill:var(--text);font-size:12.5px}svg .muted{fill:var(--muted)}
.type-label{cursor:pointer}.type-label.dim{opacity:.35}
.edge{fill:none;stroke:var(--edge);stroke-linecap:round}
.edge.sel{stroke:var(--accent);stroke-width:2}
.edge.hot{stroke:var(--accent);opacity:1!important}
.dot{fill:var(--surface);stroke:var(--muted);stroke-width:1.5}
.dot.subj{fill:var(--accent);stroke:var(--accent)}.dot.obj{fill:var(--accent2);stroke:var(--accent2)}
.legend{display:flex;gap:16px;color:var(--muted);font-size:12px;margin:4px 0 0}
.legend i{display:inline-block;width:10px;height:10px;border-radius:50%;margin-right:5px;vertical-align:-1px}
#tip{position:fixed;pointer-events:none;background:var(--text);color:var(--surface);padding:6px 9px;border-radius:6px;font-size:12px;max-width:340px;display:none;z-index:9}
table.matrix{border-collapse:collapse;font-size:11.5px;margin-top:8px}
.matrix th,.matrix td{border:1px solid var(--line);padding:3px 5px;text-align:center;min-width:34px}
.matrix th.rowh{text-align:right;white-space:nowrap}
.matrix thead th{height:150px;vertical-align:bottom;white-space:nowrap}
.matrix thead th span{display:inline-block;transform:rotate(-60deg);transform-origin:left bottom;width:24px}
.matrix td.has{cursor:default}
.prov svg rect{fill:var(--surface);stroke:var(--text);stroke-width:1.3}
.prov svg rect.ext{stroke-dasharray:4 3;stroke:var(--muted)}
.prov .plink{fill:none;stroke:var(--muted);stroke-width:1.3}
.prov .plabel{font-size:11.5px;fill:var(--accent);font-family:ui-monospace,Consolas,monospace}
.prov .vals{font-size:11px;fill:var(--muted);font-family:ui-monospace,Consolas,monospace}
h2{font-size:16px;margin:26px 0 4px}
.gctl{display:flex;gap:18px;align-items:center;color:var(--muted);font-size:13px;margin-bottom:6px;flex-wrap:wrap}
.gctl button{font:inherit;font-size:12.5px;padding:4px 10px;border:1px solid var(--line);border-radius:6px;background:var(--surface);color:var(--text);cursor:pointer}
#gsvg .tlink{fill:none;stroke:var(--edge);stroke-width:1.2}
#gsvg .tlink.hot{stroke:var(--accent);stroke-width:2}
#gsvg .rlink{fill:none;stroke:var(--accent2);stroke-width:1.1;opacity:.28}
#gsvg .rlink.hot{opacity:.95;stroke-width:2}
#gsvg .rlink.cold{opacity:.05}
#gsvg .pill rect{fill:var(--surface);stroke:var(--accent);stroke-width:1.5}
#gsvg .pill.collapsed rect{fill:var(--accent-soft)}
#gsvg .pill{cursor:pointer}#gsvg .pill text{font-size:12px;font-weight:600}
#gsvg .leaf circle{fill:var(--muted)}#gsvg .leaf text{font-size:11.5px}
#gsvg .leaf.dim,#gsvg .pill.dim{opacity:.25}
#gsvg .rootnode rect{fill:var(--text)}#gsvg .rootnode text{fill:var(--surface);font-weight:700}
</style></head><body>
<header><h1>__TITLE__</h1><p>__COMMENT__</p></header>
<div class="tabs"><button class="on" data-tab="types">Entity types</button><button data-tab="graph">Graph</button><button data-tab="rels">Relations</button><button data-tab="prov">How a fact is stored</button></div>

<section id="types" class="on">
<p class="sub"><b id="nt"></b> broad types (what the NER student predicts), each grouping finer glossary/ontology labels (<b id="nf"></b> fine types). The broad types are disjoint: every entity has exactly one.</p>
<div class="root">ado:Entity</div><div class="grid" id="typegrid"></div>
</section>

<section id="rels">
<p class="sub"><b id="nr"></b> relations. Each may only link certain subject types (domain) to certain object types (range). Pick a relation, or hover a type to see every relation it can take part in.</p>
<div class="rel-layout"><div class="rel-list" id="rellist"></div>
<div><div class="detail" id="reldetail"></div><svg id="relsvg" role="img" aria-label="Allowed subject and object types per relation"></svg>
<div class="legend"><span><i style="background:var(--accent)"></i>subject type (domain)</span><span><i style="background:var(--accent2)"></i>object type (range)</span><span>line width in "All" = number of relations allowed for that pair</span></div></div></div>
<h2>Allowed relations per subject / object type</h2>
<p class="sub">Row = subject type, column = object type. A cell lists the relations allowed for that pair; darker = more. Hover a cell for names.</p>
<div style="overflow:auto"><table class="matrix" id="matrix"></table></div>
</section>

<section id="graph">
<p class="sub">The whole entity hierarchy as a graph: <b>entity</b> in the centre, the 14 broad types around it, their fine types on the outer ring. Click a type to collapse or expand it; hover to highlight.</p>
<div class="gctl"><button id="gexpand">Expand all</button><button id="gcollapse">Collapse all</button>
<label><input type="checkbox" id="grel"> show relation links between types (orange = at least one relation allowed)</label></div>
<svg id="gsvg" role="img" aria-label="Entity type hierarchy graph"></svg>
</section>

<section id="prov" class="prov">
<p class="sub">What the knowledge graph stores for one extracted fact, and how each piece points back to its evidence. Solid boxes are ontology classes; dashed boxes are things defined elsewhere (SKOS concepts, the 14 types, the 14 relations). Monospace grey lines are the values each node carries.</p>
<svg id="provsvg" role="img" aria-label="Provenance structure of a fact"></svg>
</section>
<div id="tip"></div>

<script>
const D = __DATA__;
const $ = s => document.querySelector(s), NS = "http://www.w3.org/2000/svg";
const el = (tag, attrs = {}, parent) => { const n = document.createElementNS(NS, tag); for (const k in attrs) n.setAttribute(k, attrs[k]); if (parent) parent.appendChild(n); return n; };
const esc = s => String(s).replace(/[&<>"]/g, c => ({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;"}[c]));
const tip = $("#tip");
function showTip(e, htmlText){ tip.innerHTML = htmlText; tip.style.display = "block"; tip.style.left = Math.min(e.clientX + 14, innerWidth - 350) + "px"; tip.style.top = (e.clientY + 14) + "px"; }
function hideTip(){ tip.style.display = "none"; }
document.querySelectorAll(".tabs button").forEach(b => b.onclick = () => {
  document.querySelectorAll(".tabs button, section").forEach(x => x.classList.remove("on"));
  b.classList.add("on"); $("#" + b.dataset.tab).classList.add("on"); history.replaceState(null, "", "#" + b.dataset.tab); });
addEventListener("load", () => { // #rels or #rels:treats opens that tab (and relation)
  const [tab, rel] = location.hash.slice(1).split(":"); const b = document.querySelector(`.tabs button[data-tab="${tab}"]`);
  if (b) b.click(); if (rel) { const r = document.querySelector(`#rellist button[data-id="${rel}"]`); if (r) r.click(); } scrollTo(0, 0); });
const typeLabel = Object.fromEntries(D.types.map(t => [t.id, t.label]));

// ---- 1. entity types
$("#nt").textContent = D.types.length; $("#nf").textContent = D.fine_count; $("#nr").textContent = D.relations.length;
for (const t of D.types) {
  const c = document.createElement("div"); c.className = "card";
  c.innerHTML = `<h3>${esc(t.label)}</h3><code>ado:${esc(t.id)}</code><p>${esc(t.comment)}</p>` +
    (t.matches.length ? `<div class="tag">Biolink ${esc(t.matches.join(", "))}</div>` : "") +
    `<div class="chips">${t.fine.map(f => `<span class="chip">${esc(f)}</span>`).join("")}</div>`;
  $("#typegrid").appendChild(c);
}

// ---- 2. relations
const svg = $("#relsvg"), W = 760, rowH = 30, topY = 30, H = topY + D.types.length * rowH + 10;
const xL = 230, xR = W - 230;
svg.setAttribute("viewBox", `0 0 ${W} ${H}`); svg.style.width = "100%"; svg.style.maxWidth = W + "px";
el("text", {x: xL, y: 16, "text-anchor": "end", class: "muted"}, svg).textContent = "SUBJECT";
el("text", {x: xR, y: 16, class: "muted"}, svg).textContent = "OBJECT";
const yOf = Object.fromEntries(D.types.map((t, i) => [t.id, topY + i * rowH + rowH / 2]));
const edgeLayer = el("g", {}, svg);
const dotsL = {}, dotsR = {}, labelsL = {}, labelsR = {};
for (const t of D.types) {
  const y = yOf[t.id];
  labelsL[t.id] = el("text", {x: xL - 12, y: y + 4, "text-anchor": "end", class: "type-label"}, svg); labelsL[t.id].textContent = t.label;
  labelsR[t.id] = el("text", {x: xR + 12, y: y + 4, class: "type-label"}, svg); labelsR[t.id].textContent = t.label;
  dotsL[t.id] = el("circle", {cx: xL, cy: y, r: 5, class: "dot"}, svg);
  dotsR[t.id] = el("circle", {cx: xR, cy: y, r: 5, class: "dot"}, svg);
}
const pairRels = {};
for (const r of D.relations) for (const s of r.domain) for (const o of r.range) (pairRels[s + "|" + o] ||= []).push(r);
const curve = (s, o) => { const y1 = yOf[s], y2 = yOf[o], mx = (xL + xR) / 2; return `M${xL + 6},${y1} C${mx},${y1} ${mx},${y2} ${xR - 6},${y2}`; };
let current = null;
function draw(sel) {
  current = sel; edgeLayer.innerHTML = "";
  document.querySelectorAll("#rellist button").forEach(b => b.classList.toggle("on", b.dataset.id === (sel ? sel.id : "ALL")));
  const subj = new Set(), obj = new Set();
  if (sel) {
    for (const s of sel.domain) for (const o of sel.range) { el("path", {d: curve(s, o), class: "edge sel", opacity: .55}, edgeLayer); }
    sel.domain.forEach(x => subj.add(x)); sel.range.forEach(x => obj.add(x));
    $("#reldetail").innerHTML = `<h3>${esc(sel.label)} <code class="tag">ado:${esc(sel.id)}</code>${sel.symmetric ? '<span class="badge">symmetric</span>' : ""}</h3>
      <p>${esc(sel.comment)}</p><p class="tag">${sel.domain.length} subject type(s) &rarr; ${sel.range.length} object type(s)${sel.matches.length ? " &middot; Biolink " + esc(sel.matches.join(", ")) : ""}${sel.note ? " &middot; <b>" + esc(sel.note) + "</b>" : ""}</p>`;
  } else {
    for (const key in pairRels) {
      const [s, o] = key.split("|"), n = pairRels[key].length;
      const p = el("path", {d: curve(s, o), class: "edge", "stroke-width": 0.8 + n * 0.7, opacity: .45, "data-s": s, "data-o": o}, edgeLayer);
      p.addEventListener("mousemove", e => { p.classList.add("hot"); showTip(e, `<b>${esc(typeLabel[s])} &rarr; ${esc(typeLabel[o])}</b><br>${pairRels[key].map(r => esc(r.label)).join(", ")}`); });
      p.addEventListener("mouseleave", () => { p.classList.remove("hot"); hideTip(); });
      subj.add(s); obj.add(o);
    }
    $("#reldetail").innerHTML = `<h3>All relations</h3><p>Every subject/object type pair that at least one relation allows. Hover a line for the relations, or a type to highlight its links.</p>`;
  }
  for (const t of D.types) {
    dotsL[t.id].setAttribute("class", "dot" + (subj.has(t.id) ? " subj" : ""));
    dotsR[t.id].setAttribute("class", "dot" + (obj.has(t.id) ? " obj" : ""));
    labelsL[t.id].classList.toggle("dim", !subj.has(t.id)); labelsR[t.id].classList.toggle("dim", !obj.has(t.id));
  }
}
function hoverType(id, side, on) {
  edgeLayer.querySelectorAll("path").forEach(p => {
    const match = side === "L" ? p.dataset.s === id : p.dataset.o === id;
    if (!current) { p.style.opacity = on ? (match ? 1 : .08) : ""; p.classList.toggle("hot", on && match); }
  });
}
for (const t of D.types) {
  const relsAs = (side) => D.relations.filter(r => (side === "L" ? r.domain : r.range).includes(t.id)).map(r => esc(r.label));
  for (const [side, node] of [["L", labelsL[t.id]], ["R", labelsR[t.id]]]) {
    node.addEventListener("mousemove", e => { hoverType(t.id, side, true); const rs = relsAs(side);
      showTip(e, `<b>${esc(t.label)}</b> as ${side === "L" ? "subject" : "object"} (${rs.length})<br>${rs.join(", ") || "none"}`); });
    node.addEventListener("mouseleave", () => { hoverType(t.id, side, false); hideTip(); });
  }
}
const list = $("#rellist");
const allBtn = document.createElement("button"); allBtn.dataset.id = "ALL"; allBtn.textContent = "All relations"; allBtn.onclick = () => draw(null); list.appendChild(allBtn);
for (const r of D.relations) {
  const b = document.createElement("button"); b.dataset.id = r.id;
  b.innerHTML = esc(r.label) + (r.symmetric ? '<span class="badge">symmetric</span>' : "") + (r.note ? '<span class="badge">not extracted</span>' : "");
  b.onclick = () => draw(r); list.appendChild(b);
}
draw(null);

// matrix
const m = $("#matrix"); const ramp = ["", "#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac"];
let thead = "<thead><tr><th></th>" + D.types.map(t => `<th><span>${esc(t.label)}</span></th>`).join("") + "</tr></thead><tbody>";
for (const s of D.types) {
  thead += `<tr><th class="rowh">${esc(s.label)}</th>`;
  for (const o of D.types) {
    const rs = pairRels[s.id + "|" + o.id] || [], n = rs.length, bg = ramp[Math.min(n, ramp.length - 1)];
    thead += `<td class="${n ? "has" : ""}" ${n ? `data-tip="${esc("<b>" + s.label + " → " + o.label + "</b><br>" + rs.map(r => r.label).join(", "))}"` : ""} style="${bg ? `background:${bg};color:${n >= 4 ? "#fff" : "#191919"}` : ""}">${n || ""}</td>`;
  }
  thead += "</tr>";
}
m.innerHTML = thead + "</tbody>";
m.querySelectorAll("td.has").forEach(td => { td.addEventListener("mousemove", e => showTip(e, td.dataset.tip)); td.addEventListener("mouseleave", hideTip); });

// ---- graph: radial tree of the entity hierarchy
const G = $("#gsvg"), GS = 1100, C = GS / 2, R1 = 215, R2 = 345;
G.setAttribute("viewBox", `0 0 ${GS} ${GS}`); G.style.width = "100%"; G.style.maxWidth = "980px"; G.style.display = "block"; G.style.margin = "0 auto";
const collapsed = new Set();
const pairAny = {};
for (const r of D.relations) for (const a of r.domain) for (const b of r.range) {
  if (a === b) continue; const k = [a, b].sort().join("|"); (pairAny[k] ||= new Set()).add(r.label); }
const pol = (r, a) => [C + r * Math.cos(a), C + r * Math.sin(a)];
function drawGraph() {
  G.innerHTML = "";
  const weights = D.types.map(t => collapsed.has(t.id) ? 2.5 : Math.max(3, t.fine.length));
  const total = weights.reduce((a, b) => a + b, 0), unit = 2 * Math.PI / total, gap = 0.35;
  const linkL = el("g", {}, G), relL = el("g", {}, G), nodeL = el("g", {}, G);
  const typePos = {}, typeR = {}, typeEls = {}, leafEls = {};
  const placed = [], pillText = t => t.label + (collapsed.has(t.id) ? `  (+${t.fine.length})` : "");
  function place(t, ang) { // first radius at which this pill does not overlap one already placed
    const w = pillText(t).length * 6.6 + 18;
    for (const r of [R1, R1 - 36, R1 + 34, R1 - 72, R1 + 66, R1 - 108, R1 - 140]) {
      const [x, y] = pol(r, ang), box = [x - w / 2 - 4, y - 16, x + w / 2 + 4, y + 16];
      if (!placed.some(q => box[0] < q[2] && q[0] < box[2] && box[1] < q[3] && q[1] < box[3])) { placed.push(box); return r; }
    }
    return R1;
  }
  let acc = -Math.PI / 2;
  D.types.forEach((t, i) => {
    const span = weights[i] * unit, mid = acc + span / 2, rT = place(t, mid); typePos[t.id] = mid; typeR[t.id] = rT;
    const [tx, ty] = pol(rT, mid);
    el("path", {d: `M${C},${C} L${tx},${ty}`, class: "tlink"}, linkL);
    leafEls[t.id] = [];
    if (!collapsed.has(t.id)) t.fine.forEach((f, j) => {
      const a = acc + (j + 0.5 + (span / unit - t.fine.length) / 2) * unit, [lx, ly] = pol(R2, a), m = (rT + R2) / 2;
      const [c1x, c1y] = pol(m, mid), [c2x, c2y] = pol(m, a);
      const path = el("path", {d: `M${tx},${ty} C${c1x},${c1y} ${c2x},${c2y} ${lx},${ly}`, class: "tlink"}, linkL);
      const g = el("g", {class: "leaf"}, nodeL);
      el("circle", {cx: lx, cy: ly, r: 3.5}, g);
      const deg = a * 180 / Math.PI, flip = Math.cos(a) < 0;
      const tt = el("text", {x: lx + (flip ? -8 : 8), y: ly + 4, "text-anchor": flip ? "end" : "start",
        transform: `rotate(${flip ? deg + 180 : deg} ${lx} ${ly})`}, g);
      tt.textContent = f;
      g.addEventListener("mousemove", e => showTip(e, `<b>${esc(f)}</b><br>fine type of ${esc(t.label)}`)); g.addEventListener("mouseleave", hideTip);
      leafEls[t.id].push(g, path);
    });
    acc += span;
  });
  if ($("#grel").checked) for (const k in pairAny) {
    const [a, b] = k.split("|"), [x1, y1] = pol(typeR[a] - 14, typePos[a]), [x2, y2] = pol(typeR[b] - 14, typePos[b]);
    const p = el("path", {d: `M${x1},${y1} Q${C},${C} ${x2},${y2}`, class: "rlink", "data-a": a, "data-b": b}, relL);
    p.addEventListener("mousemove", e => showTip(e, `<b>${esc(typeLabel[a])} &harr; ${esc(typeLabel[b])}</b><br>${[...pairAny[k]].map(esc).join(", ")}`));
    p.addEventListener("mouseleave", hideTip);
  }
  // root
  const root = el("g", {class: "rootnode"}, nodeL);
  el("rect", {x: C - 38, y: C - 14, width: 76, height: 28, rx: 14}, root);
  el("text", {x: C, y: C + 5, "text-anchor": "middle"}, root).textContent = "entity";
  // type pills (drawn last so they sit on top)
  for (const t of D.types) {
    const [x, y] = pol(typeR[t.id], typePos[t.id]), label = pillText(t);
    const w = label.length * 6.6 + 18, g = el("g", {class: "pill" + (collapsed.has(t.id) ? " collapsed" : "")}, nodeL);
    el("rect", {x: x - w / 2, y: y - 12, width: w, height: 24, rx: 12}, g);
    el("text", {x, y: y + 4, "text-anchor": "middle"}, g).textContent = label;
    typeEls[t.id] = g;
    g.addEventListener("click", () => { collapsed.has(t.id) ? collapsed.delete(t.id) : collapsed.add(t.id); hideTip(); drawGraph(); });
    g.addEventListener("mousemove", e => {
      showTip(e, `<b>${esc(t.label)}</b> <span style="opacity:.7">ado:${esc(t.id)}</span><br>${esc(t.comment)}<br>${t.fine.length} fine type(s) · click to ${collapsed.has(t.id) ? "expand" : "collapse"}`);
      for (const o of D.types) { const on = o.id === t.id; typeEls[o.id].classList.toggle("dim", !on && !pairAny[[o.id, t.id].sort().join("|")]); (leafEls[o.id] || []).forEach(n => n.classList ? n.classList.toggle(n.tagName === "path" ? "hot" : "dim", n.tagName === "path" ? on : !on) : 0); }
      relL.querySelectorAll("path").forEach(p => { const hit = p.dataset.a === t.id || p.dataset.b === t.id; p.classList.toggle("hot", hit); p.classList.toggle("cold", !hit); });
    });
    g.addEventListener("mouseleave", () => { hideTip(); drawGraph(); });
  }
}
$("#gexpand").onclick = () => { collapsed.clear(); drawGraph(); };
$("#gcollapse").onclick = () => { D.types.forEach(t => collapsed.add(t.id)); drawGraph(); };
$("#grel").onchange = drawGraph;
drawGraph();

// ---- 3. provenance (3 x 3 grid; a few links bend around boxes)
const P = $("#provsvg"), PW = 1080, PH = 610, BW = 260, COL = [20, 410, 800], ROW = [40, 250, 450];
P.setAttribute("viewBox", `0 0 ${PW} ${PH}`); P.style.width = "100%"; P.style.maxWidth = PW + "px";
const boxes = {
  AggregatedRelation: {c: 0, r: 0, title: "AggregatedRelation (fact)"},
  RelationStatement: {c: 1, r: 0, title: "RelationStatement (one sentence)"},
  Document: {c: 2, r: 0, title: "Document (paper)"},
  Relation: {c: 0, r: 1, ext: true, title: "Relation (1 of 14)"},
  Mention: {c: 1, r: 1, title: "Mention (text span)"},
  Paragraph: {c: 2, r: 1, title: "Paragraph"},
  EntityType: {c: 0, r: 2, ext: true, title: "Entity type (1 of 14)"},
  Concept: {c: 1, r: 2, ext: true, title: "Concept (skos:Concept)"},
};
// how to draw particular links: bend = control point of a curve, t = where the label sits (0..1)
const route = {
  "RelationStatement|Concept": {bend: [800, 330], t: 0.25},
  "Document|Concept": {t: 0.3},
  "AggregatedRelation|Concept": {bend: [345, 330], t: 0.6},
  "Mention|EntityType": {t: 0.55},
};
el("defs", {}, P).innerHTML = `<marker id="arr" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path d="M0,0 L10,5 L0,10 z" style="fill:var(--muted)"/></marker>`;
const linkLayer = el("g", {}, P), boxLayer = el("g", {}, P), labelLayer = el("g", {}, P);
for (const [id, b] of Object.entries(boxes)) {
  const vals = b.ext && id !== "Concept" ? [] : (D.values[id] || []);
  Object.assign(b, {x: COL[b.c], y: ROW[b.r], w: BW, h: 34 + Math.ceil(vals.length / 2) * 15 + (vals.length ? 6 : 0)});
  const g = el("g", {}, boxLayer);
  el("rect", {x: b.x, y: b.y, width: b.w, height: b.h, rx: 7, class: b.ext ? "ext" : ""}, g);
  el("text", {x: b.x + 10, y: b.y + 21, "font-weight": 600}, g).textContent = b.title;
  vals.forEach((v, i) => { el("text", {x: b.x + 10 + (i % 2) * 130, y: b.y + 40 + Math.floor(i / 2) * 15, class: "vals"}, g).textContent = v; });
  const comment = D.classes[id]; if (comment) { g.addEventListener("mousemove", e => showTip(e, `<b>${esc(b.title)}</b><br>${esc(comment)}`)); g.addEventListener("mouseleave", hideTip); }
}
function anchor(b, tx, ty) { // point on the box border facing (tx, ty)
  const cx = b.x + b.w / 2, cy = b.y + b.h / 2, dx = tx - cx, dy = ty - cy;
  const s = Math.min(Math.abs((b.w / 2) / (dx || 1e-6)), Math.abs((b.h / 2) / (dy || 1e-6)));
  return [cx + dx * s, cy + dy * s];
}
const centre = b => [b.x + b.w / 2, b.y + b.h / 2];
const grouped = {};
for (const l of D.links) { if (!boxes[l.from] || !boxes[l.to]) continue; (grouped[l.from + "|" + l.to] ||= []).push(l); }
for (const key in grouped) {
  const [f, t] = key.split("|"), A = boxes[f], B = boxes[t], opt = route[key] || {};
  const towardsA = opt.bend || centre(B), towardsB = opt.bend || centre(A);
  let [x1, y1] = anchor(A, ...towardsA), [x2, y2] = anchor(B, ...towardsB);
  if (A.r === B.r && !opt.bend) { // same row: straight horizontal line at the title height
    y1 = y2 = Math.max(A.y, B.y) + 17; x1 = A.x < B.x ? A.x + A.w : A.x; x2 = A.x < B.x ? B.x : B.x + B.w; }
  let d, lx, ly; const tt = opt.t ?? 0.5;
  if (opt.bend) {
    const [cx, cy] = opt.bend; d = `M${x1},${y1} Q${cx},${cy} ${x2},${y2}`;
    lx = (1 - tt) ** 2 * x1 + 2 * (1 - tt) * tt * cx + tt * tt * x2; ly = (1 - tt) ** 2 * y1 + 2 * (1 - tt) * tt * cy + tt * tt * y2;
  } else { d = `M${x1},${y1} L${x2},${y2}`; lx = x1 + (x2 - x1) * tt; ly = y1 + (y2 - y1) * tt; if (Math.abs(y1 - y2) < 1) ly -= 12; }
  const path = el("path", {d, class: "plink", "marker-end": "url(#arr)"}, linkLayer);
  const labels = [...new Set(grouped[key].map(l => l.label))], g = el("g", {}, labelLayer);
  labels.forEach((lab, i) => { el("text", {x: lx, y: ly + (i - (labels.length - 1) / 2) * 14 + 4, "text-anchor": "middle", class: "plabel", "paint-order": "stroke", stroke: "var(--surface)", "stroke-width": 5}, g).textContent = lab; });
  const tipText = grouped[key].map(l => `<b>${esc(l.label)}</b>: ${esc(A.title)} &rarr; ${esc(B.title)}${l.comment ? "<br>" + esc(l.comment) : ""}`).join("<br>");
  for (const n of [g, path]) { n.addEventListener("mousemove", e => showTip(e, tipText)); n.addEventListener("mouseleave", hideTip); }
}
el("text", {x: 30, y: PH - 12, class: "muted", "font-size": 12}, P).textContent =
  "A fact found in 2+ papers is also written as a plain triple (concept —relation→ concept); that is what graph views show as an edge.";
</script></body></html>
"""


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    here = Path(__file__).resolve().parent
    parser.add_argument("--ontology", type=Path, default=here / "ado_ontology.ttl")
    parser.add_argument("--output", type=Path, default=here / "ontology_view.html")
    args = parser.parse_args()
    data = load(args.ontology)
    page = (PAGE.replace("__TITLE__", html.escape(data["title"]))
                .replace("__COMMENT__", html.escape(data["comment"]))
                .replace("__DATA__", json.dumps(data).replace("</", "<\\/")))
    args.output.write_text(page, encoding="utf-8")
    print(f"{len(data['types'])} entity types ({data['fine_count']} fine), {len(data['relations'])} relations, "
          f"{len(data['links'])} provenance links -> {args.output}")


if __name__ == "__main__":
    main()
