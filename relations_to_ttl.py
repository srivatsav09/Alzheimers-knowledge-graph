#!/usr/bin/env python3
"""Write a provenance-rich Turtle (TTL) knowledge-graph release from end-to-end predictions.

Input: JSONL from ``predict_relations.py`` (entities + scored relations per paragraph).

Graph layers (all under BASE = https://ai-lab.iu.edu/spacy-graph/alzheimers/):
  * Concept   (skos:Concept)  one node per concept. Linked to the curated registry when the
              mention text exactly matches a registry term/synonym/acronym of the same type;
              otherwise a local concept keyed by (type, normalised surface text).
  * Mention   (ado:Mention)   every NER span: text, offsets, paragraph, document, NER score,
              ado:denotes -> Concept.
  * Statement (ado:RelationStatement, a reified rdf:Statement) one per extracted sentence-level
              relation: subject/object concepts AND mentions, evidence sentence, document,
              student confidence, confidence tier.
  * Fact      (ado:AggregatedRelation) one per distinct (subject concept, predicate, object
              concept): number of supporting statements and documents, max/mean confidence,
              links to its statements.
  * Direct edges  ``concept ado:<predicate> concept`` are asserted ONLY for facts that pass
              --edge-min-documents or --edge-min-confidence, so plain triple-store queries see
              the better-supported layer; everything else stays reified.
A run node (prov:Activity) records the models, thresholds and measured dev quality.
Also writes ``<output>.facts.csv`` and ``<output>.summary.json``.
"""

from __future__ import annotations

import argparse
import csv
import random
import hashlib
import json
import re
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

BASE = "https://ai-lab.iu.edu/spacy-graph/alzheimers/"   # per-disease instance space (--base-uri)
# The vocabulary (classes and predicates) is shared by every disease graph so they can be merged.
ADO = "https://ai-lab.iu.edu/spacy-graph/alzheimers/ontology#"
PREFIXES = f"""@prefix ado: <{ADO}> .
@prefix rdf: <http://www.w3.org/1999/02/22-rdf-syntax-ns#> .
@prefix rdfs: <http://www.w3.org/2000/01/rdf-schema#> .
@prefix skos: <http://www.w3.org/2004/02/skos/core#> .
@prefix prov: <http://www.w3.org/ns/prov#> .
@prefix dcterms: <http://purl.org/dc/terms/> .
@prefix xsd: <http://www.w3.org/2001/XMLSchema#> .
"""


# Sentences that explicitly deny an association ("were not associated with", "no significant
# correlation"). Kept narrow on purpose: "but not in CA1" or "did not mediate" often sit next to a true
# relation in the same sentence, so general negation words are NOT used.
NEGATED_ASSOCIATION = re.compile(
    r"\b(?:(?:was|were|is|are|be|been)\s+not\s+(?:significantly\s+|independently\s+)?"
    r"(?:associated|correlated|related|linked)"
    r"|not\s+significantly\s+(?:associated|correlated|related|linked)"
    r"|no\s+(?:significant\s+|statistically\s+significant\s+|clear\s+)?"
    r"(?:association|correlation|relationship|relation|link)s?\s+(?:was|were|between|with)"
    r"|did\s+not\s+(?:significantly\s+)?(?:inhibit|prevent|reduce|improve|predict|affect|alter|slow|delay))\b",
    re.IGNORECASE)

_CONTROL_CHARS = re.compile(r"[\x00-\x08\x0B\x0C\x0E-\x1F\x7F]")


def literal(value: Any) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, int):
        return f'"{value}"^^xsd:integer'
    if isinstance(value, float):
        return f'"{value:.4f}"^^xsd:decimal'
    text = str(value).replace("\\", "\\\\").replace('"', '\\"').replace("\n", "\\n").replace("\r", "\\r")
    text = text.replace("\t", "\\t")
    # Other control characters (from PDF text) are invalid raw in Turtle strings: escape as \uXXXX.
    text = _CONTROL_CHARS.sub(lambda match: f"\\u{ord(match.group()):04X}", text)
    return f'"{text}"'


def iri(value: str) -> str:
    return f"<{value}>"


def slug(text: str) -> str:
    value = re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")
    return value[:80] or hashlib.sha1(text.encode("utf-8")).hexdigest()[:12]


def norm(text: str) -> str:
    return " ".join(text.lower().split())


def key(text: str) -> str:
    """Matching key: case, apostrophe style, possessive 's, hyphens and spacing are ignored, so
    "Alzheimer's disease", "alzheimer 's disease" and "Alzheimer disease" share one key."""
    value = text.lower()
    for quote in ("\u2019", "\u2018", "`", "\u00b4"):
        value = value.replace(quote, "'")
    value = re.sub(r"\s*'\s*s\b", "", value)      # possessive 's (also "alzheimer 's")
    value = re.sub(r"(?<=s)'(?=\s|$)", "", value)  # plural possessive s'
    value = re.sub(r"[-\u2010-\u2015/]", " ", value)
    value = re.sub(r"\s+", " ", value).strip(" .,;:()[]{}\"'")
    return value


# PubTator entity types that may name a concept of each of our NER types.
PUBTATOR_COMPATIBLE = {
    "DISEASE_DISORDER": {"Disease"},
    "SIGN_SYMPTOM": {"Disease"},
    "RISK_FACTOR": {"Disease", "Gene", "Chemical", "Variant"},
    # No "Disease" here: v0 linked pathology mentions ("amyloid plaques") to disease IDs.
    "BIOMARKER_PATHOLOGY": {"Gene", "Chemical", "Variant"},
    "GENE_PROTEIN_CHEMICAL": {"Gene", "Chemical", "Variant"},
    "TREATMENT_INTERVENTION": {"Chemical"},
    "DRUG": {"Chemical"},
}
ID_LINKS = {"MESH": "http://id.nlm.nih.gov/mesh/{}", "GENE": "https://www.ncbi.nlm.nih.gov/gene/{}",
            "RS": "https://www.ncbi.nlm.nih.gov/snp/rs{}"}


def split_identifier(kind: str, identifier: str) -> tuple[str, str]:
    """('Disease', 'MESH:D000544') -> ('MESH', 'D000544'); ('Gene', '348') -> ('GENE', '348')."""
    identifier = identifier.split(";")[0].strip()
    if ":" in identifier:
        prefix, local = identifier.split(":", 1)
        return prefix.upper(), local
    if kind == "Gene":
        return "GENE", identifier
    if identifier.lower().startswith("rs") and identifier[2:].isdigit():
        return "RS", identifier[2:]
    return kind.upper(), identifier


class PubTatorLinker:
    """Dictionary built from PubTator3 annotations: (PubTator type, key(text)) -> database ID.
    The same paper's annotations are tried first (so "AD" means what it means in that paper),
    then the whole corpus, where one ID must clearly dominate."""

    def __init__(self, path: Path | None, min_share: float = 0.8, min_count: int = 3,
                 blocked_names: set[str] | None = None):
        self.blocked_names = {name.lower() for name in (blocked_names or set())}
        self.by_doc: dict[str, dict[tuple[str, str], Counter]] = defaultdict(lambda: defaultdict(Counter))
        self.corpus: dict[tuple[str, str], Counter] = defaultdict(Counter)
        self.names: dict[str, Counter] = defaultdict(Counter)
        self.min_share, self.min_count = min_share, min_count
        if not path:
            return
        with path.open(encoding="utf-8") as stream:
            for line in stream:
                if not line.strip():
                    continue
                record = json.loads(line)
                for kind, text, identifier, name, count in record["annotations"]:
                    lookup = (kind, key(text))
                    self.by_doc[record["document_id"].upper()][lookup][identifier] += count
                    self.corpus[lookup][identifier] += count
                    self.names[identifier][name or text] += count

    def link(self, document_id: str, broad_type: str, text: str) -> tuple[str, str] | None:
        kinds = PUBTATOR_COMPATIBLE.get(broad_type)
        if not kinds:
            return None
        text_key = key(text)
        document = self.by_doc.get(document_id.upper(), {})
        for kind in sorted(kinds):
            ids = self._allowed(document.get((kind, text_key)))
            if ids:
                return kind, ids.most_common(1)[0][0]
        best = None
        for kind in sorted(kinds):
            ids = self._allowed(self.corpus.get((kind, text_key)))
            if not ids:
                continue
            identifier, n = ids.most_common(1)[0]
            if n >= self.min_count and n / sum(ids.values()) >= self.min_share and (best is None or n > best[2]):
                best = (kind, identifier, n)
        return (best[0], best[1]) if best else None

    def _allowed(self, ids: Counter | None) -> Counter | None:
        """Drop IDs on the blocklist (known wrong PubTator links, e.g. 'Psychological Distress')."""
        if not ids or not self.blocked_names:
            return ids
        return Counter({i: n for i, n in ids.items() if self.name(i).lower() not in self.blocked_names})

    def name(self, identifier: str) -> str:
        return self.names[identifier].most_common(1)[0][0]


def load_synonyms(path: Path | None) -> tuple[dict[tuple[str, str], dict[str, Any]], set[str], set[str]]:
    """Curated linking fixes (linking_synonyms_v1.json): (NER type, key(name)) -> concept, plus the
    PubTator names to block. Checked before PubTator, so frequent names always link the same way."""
    if not path:
        return {}, set(), set()
    payload = json.loads(path.read_text(encoding="utf-8"))
    lookup: dict[tuple[str, str], dict[str, Any]] = {}
    for concept in payload.get("concepts", []):
        for name in [concept["label"], *concept.get("synonyms", [])]:
            for kind in concept["types"]:
                lookup.setdefault((kind, key(name)), concept)
    never_link = {key(word) for word in payload.get("never_link_pubtator", [])}
    return lookup, set(payload.get("blocked_pubtator_names", [])), never_link


def short_hash(*parts: Any) -> str:
    return hashlib.sha256("|".join(map(str, parts)).encode("utf-8")).hexdigest()[:20]


def predicate_iri(name: str) -> str:
    return f"ado:{name}"


def load_registry(path: Path | None) -> tuple[dict[tuple[str, str], dict[str, Any]], dict[str, dict[str, Any]]]:
    if not path:
        return {}, {}
    payload = json.loads(path.read_text(encoding="utf-8"))
    concepts = payload["concepts"] if isinstance(payload, dict) and "concepts" in payload else payload
    if isinstance(concepts, dict):
        concepts = list(concepts.values())
    lookup: dict[tuple[str, str], dict[str, Any]] = {}
    by_id: dict[str, dict[str, Any]] = {}
    for concept in concepts:
        by_id[concept["concept_id"]] = concept
        for term in [concept.get("preferred_term") or "", *(concept.get("synonyms") or []), *(concept.get("acronyms") or [])]:
            if term:
                lookup.setdefault((concept["broad_type"], key(term)), concept)
    return lookup, by_id


def main() -> None:
    global BASE
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True, help="Output .ttl")
    parser.add_argument("--registry", type=Path, help="alzheimers_concept_registry.json")
    parser.add_argument("--schema", type=Path, default=Path(__file__).with_name("relation_schema.json"))
    parser.add_argument("--exclude-documents-in", type=Path, action="append", default=[],
                        help="JSONL whose document_id values are left out (e.g. student training data); repeatable")
    parser.add_argument("--pubtator", type=Path,
                        help="pubtator_annotations.jsonl from fetch_pubtator.py: link mentions to MeSH/NCBI Gene IDs")
    parser.add_argument("--synonyms", type=Path,
                        help="linking_synonyms_v1.json: curated synonyms (checked first) + blocked PubTator names")
    parser.add_argument("--min-confidence", type=float, default=0.0,
                        help="drop statements below this relation score (v0 audit: 77%% correct at >=0.9, ~40%% below 0.8)")
    parser.add_argument("--generalize-predicates", default="",
                        help="comma list of over-specific predicates rewritten to --generalize-to when the score is "
                             "below --generalize-below; the original is kept as ado:extractedPredicate")
    parser.add_argument("--generalize-below", type=float, default=0.9)
    parser.add_argument("--audit-sample", type=int, default=0,
                        help="write <output>.audit_sample.csv: N random statements KEPT in the graph, to judge")
    parser.add_argument("--audit-seed", type=int, default=13)
    parser.add_argument("--drop-negated", action="store_true",
                        help="drop statements whose evidence sentence explicitly denies an association")
    parser.add_argument("--min-argument-ner-score", type=float, default=0.0,
                        help="drop statements where either entity's NER score is below this (0 = off)")
    parser.add_argument("--sections", type=Path,
                        help="paragraph sections JSONL (paragraph_sources.py add-sections): paragraph_id, section_kind")
    parser.add_argument("--skip-relations-in", default="methods,excluded",
                        help="section kinds whose relations are dropped (entities are kept); needs --sections")
    parser.add_argument("--generalize-to", default="associated_with")
    parser.add_argument("--release", default="v0")
    parser.add_argument("--base-uri", default=BASE,
                        help="IRI prefix for this graph's nodes, one per disease, e.g. "
                             "https://ai-lab.iu.edu/spacy-graph/parkinsons/ (default: Alzheimer's)")
    parser.add_argument("--kg-name", default="Alzheimer KG", help="Run label, e.g. 'Parkinson KG'")
    parser.add_argument("--corpus-label", default="", help="e.g. 'PMC Alzheimer input-year 2023'")
    parser.add_argument("--high-confidence", type=float, default=0.7)
    parser.add_argument("--edge-min-documents", type=int, default=2)
    parser.add_argument("--edge-min-confidence", type=float, default=0.7)
    parser.add_argument("--quality-note", default=(
        "Relation student v1 (dev, gold entities): P0.47/R0.32 at threshold 0.4; ~0.67 precision at "
        ">=0.7. End-to-end precision is lower because NER errors propagate (NER test F1 74.1). "
        "Polarity/certainty are not predicted in v0."))
    args = parser.parse_args()
    BASE = args.base_uri.rstrip("/") + "/"

    schema = json.loads(args.schema.read_text(encoding="utf-8"))
    audit_rows: list[dict[str, Any]] = []
    audit_rng = random.Random(args.audit_seed)
    generalize = {p.strip() for p in args.generalize_predicates.split(",") if p.strip()}
    skip_kinds = {k.strip() for k in args.skip_relations_in.split(",") if k.strip()}
    section_kind: dict[str, str] = {}
    if args.sections:
        with args.sections.open(encoding="utf-8") as stream:
            for line in stream:
                if line.strip():
                    row = json.loads(line)
                    section_kind[row["paragraph_id"]] = row.get("section_kind", "unknown")
    registry, registry_by_id = load_registry(args.registry)
    synonyms, blocked_names, never_link = load_synonyms(args.synonyms)
    pubtator = PubTatorLinker(args.pubtator, blocked_names=blocked_names)
    excluded: set[str] = set()
    for path in args.exclude_documents_in:
        excluded |= {str(json.loads(l)["document_id"]).upper() for l in path.open(encoding="utf-8") if l.strip()}
    records = [json.loads(line) for line in args.input.open(encoding="utf-8") if line.strip()]
    before = len(records)
    records = [r for r in records if str(r["document_id"]).upper() not in excluded]
    excluded_paragraphs = before - len(records)
    run_id = f"{BASE}run/{args.release}-{short_hash(args.input.name, len(records))}"
    meta = records[0] if records else {}

    concepts: dict[str, dict[str, Any]] = {}
    lines: list[str] = [PREFIXES]
    stats = Counter()
    facts: dict[tuple[str, str, str], dict[str, Any]] = defaultdict(
        lambda: {"statements": [], "documents": set(), "scores": [], "evidence": ""})
    doc_concepts: dict[str, set[str]] = defaultdict(set)

    def concept_for(entity: dict[str, Any], document_id: str) -> str:
        broad_type, text = entity["broad_type"], entity["text"]
        curated = synonyms.get((broad_type, key(text)))
        linked = None if curated or key(text) in never_link else pubtator.link(document_id, broad_type, text)
        match = None if curated or linked else registry.get((broad_type, key(text)))
        if curated:
            prefix, local = curated["concept"].split(":", 1)
            prefix = prefix.upper()
            if prefix == "GENE":
                concept_id = f"{BASE}concept/gene-symbol/{slug(local.upper())}"
            elif prefix == "LOCAL":
                concept_id = f"{BASE}concept/curated/{slug(local)}"
            else:
                concept_id = f"{BASE}concept/{prefix.lower()}/{slug(local)}"
            if concept_id not in concepts:
                concepts[concept_id] = {"label": curated["label"], "type": broad_type, "linking": "curated_synonym",
                                        "registry": None, "surfaces": Counter(),
                                        "db_id": None if prefix == "LOCAL" else f"{prefix}:{local}",
                                        "exact_match": ID_LINKS[prefix].format(local) if prefix == "MESH" else None}
            elif concepts[concept_id]["linking"] == "pubtator_dictionary":
                concepts[concept_id]["linking"] = "curated_synonym"
            stats["mentions_linked_to_curated_synonym"] += 1
        elif linked:
            kind, identifier = linked
            prefix, local = split_identifier(kind, identifier)
            if prefix == "GENE":
                # NCBI Gene IDs are per species (human TNF 7124, mouse Tnf 21926): merge by symbol.
                symbol = pubtator.name(identifier).upper()
                concept_id = f"{BASE}concept/gene-symbol/{slug(symbol)}"
            else:
                concept_id = f"{BASE}concept/{prefix.lower()}/{slug(local)}"
            if concept_id not in concepts:
                label = symbol if prefix == "GENE" else pubtator.name(identifier)
                concepts[concept_id] = {"label": label, "type": broad_type,
                                        "linking": "pubtator_dictionary", "registry": None, "surfaces": Counter(),
                                        "db_id": f"{prefix}:{local}",
                                        "exact_match": ID_LINKS[prefix].format(local) if prefix in ID_LINKS else None}
            stats["mentions_linked_to_pubtator"] += 1
        elif match:
            concept_id = match["concept_id"]
            if concept_id not in concepts:
                concepts[concept_id] = {"label": match.get("preferred_term") or text, "type": broad_type,
                                        "linking": "registry_exact", "registry": match, "surfaces": Counter()}
            stats["mentions_linked_to_registry"] += 1
        else:
            concept_id = f"{BASE}concept/local/{slug(broad_type)}/{slug(key(text))}"
            if concept_id not in concepts:
                concepts[concept_id] = {"label": norm(text), "type": broad_type, "linking": "surface_string",
                                        "registry": None, "surfaces": Counter()}
            stats["mentions_local_concept"] += 1
        concepts[concept_id]["surfaces"][text] += 1
        concepts[concept_id].setdefault("types", Counter())[broad_type] += 1
        return concept_id

    # ---- run / provenance
    lines += [
        f"{iri(run_id)} a prov:Activity ;",
        f"    rdfs:label {literal(f'{args.kg_name} extraction {args.release}')} ;",
        f"    dcterms:description {literal(args.corpus_label)} ;",
        f"    prov:endedAtTime \"{datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')}\"^^xsd:dateTime ;",
        f"    ado:relationModel {literal(meta.get('relation_model', ''))} ;",
        f"    ado:relationThreshold {literal(float(meta.get('relation_threshold', 0.0)))} ;",
        f"    ado:highConfidenceThreshold {literal(args.high_confidence)} ;",
        f"    ado:qualityNote {literal(args.quality_note)} .",
        "",
    ]

    # ---- documents, mentions, statements
    for record in records:
        doc = f"{BASE}document/{record['document_id']}"
        paragraph = f"{BASE}paragraph/{record['paragraph_id']}"
        stats["paragraphs"] += 1
        lines.append(f"{iri(paragraph)} a ado:Paragraph ; dcterms:isPartOf {iri(doc)} .")
        mention_iri: dict[str, str] = {}
        mention_concept: dict[str, str] = {}
        entity_score = {e["entity_id"]: e["score"] for e in record.get("entities") or [] if e.get("score") is not None}
        for entity in record.get("entities") or []:
            mention = f"{BASE}mention/{record['paragraph_id']}/{entity['start_char']}-{entity['end_char']}-{slug(entity['broad_type'])}"
            concept_id = concept_for(entity, record["document_id"])
            mention_iri[entity["entity_id"]] = mention
            mention_concept[entity["entity_id"]] = concept_id
            doc_concepts[doc].add(concept_id)
            stats["mentions"] += 1
            parts = [
                f"{iri(mention)} a ado:Mention",
                f"    ado:text {literal(entity['text'])}",
                f"    ado:semanticType ado:{entity['broad_type']}",
                f"    ado:startChar {literal(int(entity['start_char']))}",
                f"    ado:endChar {literal(int(entity['end_char']))}",
                f"    ado:inParagraph {iri(paragraph)}",
                f"    dcterms:isPartOf {iri(doc)}",
                f"    ado:denotes {iri(concept_id)}",
                f"    prov:wasGeneratedBy {iri(run_id)}",
            ]
            if entity.get("score") is not None:
                parts.append(f"    ado:nerScore {literal(float(entity['score']))}")
            lines.append(" ;\n".join(parts) + " .")
        kind = section_kind.get(record["paragraph_id"], "unknown")
        if args.sections:
            stats[f"paragraphs_section_{kind}"] += 1
        for relation in record.get("relations") or []:
            if kind in skip_kinds:
                stats[f"statements_dropped_section_{kind}"] += 1
                continue
            score = float(relation["score"])
            if args.drop_negated and NEGATED_ASSOCIATION.search(relation.get("evidence", "")):
                stats["statements_dropped_negated"] += 1
                continue
            if args.min_argument_ner_score and min(
                    float(entity_score.get(relation["subject_id"], 1.0)),
                    float(entity_score.get(relation["object_id"], 1.0))) < args.min_argument_ner_score:
                stats["statements_dropped_low_ner_score"] += 1
                continue
            subject_c, object_c = mention_concept[relation["subject_id"]], mention_concept[relation["object_id"]]
            if score < args.min_confidence:
                stats["statements_dropped_below_min_confidence"] += 1
                continue
            if subject_c == object_c:
                stats["statements_dropped_self_loop"] += 1
                continue
            extracted = relation["predicate"]
            predicate = extracted
            if extracted in generalize and score < args.generalize_below:
                predicate = args.generalize_to
                stats[f"statements_generalized_{extracted}"] += 1
            relation = {**relation, "predicate": predicate}
            statement = f"{BASE}statement/{short_hash(record['paragraph_id'], relation['subject_id'], relation['predicate'], relation['object_id'])}"
            tier = "high" if score >= args.high_confidence else "standard"
            stats["statements"] += 1
            if args.audit_sample:
                row = {"score": round(score, 3), "document_id": record["document_id"],
                       "paragraph_id": record["paragraph_id"], "section_kind": kind,
                       "subject": relation["subject"]["text"] if isinstance(relation.get("subject"), dict) else "",
                       "subject_type": relation["subject"]["broad_type"] if isinstance(relation.get("subject"), dict) else "",
                       "subject_ner_score": entity_score.get(relation["subject_id"], ""),
                       "predicate": predicate, "extracted_predicate": extracted,
                       "object": relation["object"]["text"] if isinstance(relation.get("object"), dict) else "",
                       "object_type": relation["object"]["broad_type"] if isinstance(relation.get("object"), dict) else "",
                       "object_ner_score": entity_score.get(relation["object_id"], ""),
                       "evidence": relation.get("evidence", ""),
                       "judge_correct(1/0)": "", "error_type": "", "notes": ""}
                seen = stats["statements"]
                if len(audit_rows) < args.audit_sample:
                    audit_rows.append(row)
                else:
                    slot = audit_rng.randrange(seen)
                    if slot < args.audit_sample:
                        audit_rows[slot] = row
            stats[f"statements_{tier}"] += 1
            lines.append(" ;\n".join([
                f"{iri(statement)} a ado:RelationStatement",
                f"    rdf:subject {iri(subject_c)}",
                f"    rdf:predicate {predicate_iri(relation['predicate'])}",
                f"    rdf:object {iri(object_c)}",
                f"    ado:subjectMention {iri(mention_iri[relation['subject_id']])}",
                f"    ado:objectMention {iri(mention_iri[relation['object_id']])}",
                f"    ado:evidence {literal(relation.get('evidence', ''))}",
                f"    dcterms:isPartOf {iri(doc)}",
                f"    ado:confidence {literal(score)}",
                f"    ado:confidenceTier {literal(tier)}",
                *([f"    ado:extractedPredicate {predicate_iri(extracted)}"] if extracted != predicate else []),
                f"    prov:wasGeneratedBy {iri(run_id)}",
            ]) + " .")
            fact = facts[(subject_c, relation["predicate"], object_c)]
            fact["statements"].append(statement)
            fact["documents"].add(doc)
            fact["scores"].append(score)
            if score >= max(fact["scores"]):
                fact["evidence"] = relation.get("evidence", "")
        lines.append("")

    # ---- documents -> concepts
    for doc, ids in doc_concepts.items():
        lines.append(f"{iri(doc)} a ado:Document ;\n    ado:mentionsConcept " + ", ".join(iri(i) for i in sorted(ids)) + " .")
    lines.append("")

    # ---- concepts
    for info in concepts.values():
        info["type"] = info["types"].most_common(1)[0][0]  # a PubTator ID can collect several NER types
    for concept_id, info in concepts.items():
        parts = [
            f"{iri(concept_id)} a skos:Concept",
            f"    skos:prefLabel {literal(info['label'])}",
            f"    ado:semanticType ado:{info['type']}",
            f"    ado:linkingMethod {literal(info['linking'])}",
        ]
        alt = sorted(s for s in info["surfaces"] if norm(s) != norm(info["label"]))
        if alt:
            parts.append("    skos:altLabel " + ", ".join(literal(s) for s in alt[:20]))
        mapping = (info["registry"] or {}).get("ontology_mapping") or {}
        if mapping.get("umls_cui"):
            parts.append(f"    ado:umlsCui {literal(mapping['umls_cui'])}")
        if mapping.get("mesh_id"):
            parts.append(f"    ado:meshId {literal(mapping['mesh_id'])}")
        if info.get("db_id"):
            parts.append(f"    ado:databaseId {literal(info['db_id'])}")
        if info.get("exact_match"):
            parts.append(f"    skos:exactMatch {iri(info['exact_match'])}")
        lines.append(" ;\n".join(parts) + " .")
    lines.append("")

    # ---- aggregated facts + direct edges
    fact_rows = []
    for (subject_c, predicate, object_c), fact in facts.items():
        documents = len(fact["documents"])
        max_score = max(fact["scores"])
        mean_score = sum(fact["scores"]) / len(fact["scores"])
        assert_edge = documents >= args.edge_min_documents or max_score >= args.edge_min_confidence
        node = f"{BASE}fact/{short_hash(subject_c, predicate, object_c)}"
        stats["facts"] += 1
        stats["direct_edges"] += assert_edge
        lines.append(" ;\n".join([
            f"{iri(node)} a ado:AggregatedRelation",
            f"    rdf:subject {iri(subject_c)}",
            f"    rdf:predicate {predicate_iri(predicate)}",
            f"    rdf:object {iri(object_c)}",
            f"    ado:supportStatements {literal(len(fact['statements']))}",
            f"    ado:supportDocuments {literal(documents)}",
            f"    ado:maxConfidence {literal(max_score)}",
            f"    ado:meanConfidence {literal(mean_score)}",
            f"    ado:assertedAsEdge {literal(assert_edge)}",
            "    ado:supportedBy " + ", ".join(iri(s) for s in fact["statements"][:200]),
        ]) + " .")
        if assert_edge:
            lines.append(f"{iri(subject_c)} {predicate_iri(predicate)} {iri(object_c)} .")
        fact_rows.append({
            "subject": concepts[subject_c]["label"], "subject_type": concepts[subject_c]["type"],
            "predicate": predicate,
            "object": concepts[object_c]["label"], "object_type": concepts[object_c]["type"],
            "support_documents": documents, "support_statements": len(fact["statements"]),
            "max_confidence": round(max_score, 4), "mean_confidence": round(mean_score, 4),
            "asserted_as_edge": assert_edge, "best_evidence": fact["evidence"],
            "subject_iri": subject_c, "object_iri": object_c,
        })

    # ---- vocabulary
    lines.append("")
    for name, spec in schema["predicates"].items():
        lines.append(f"ado:{name} a rdf:Property ; rdfs:comment {literal(spec.get('definition', ''))} .")
    for cls, comment in [("Mention", "A text span recognised by the NER student."),
                         ("RelationStatement", "A sentence-level relation extracted by the relation student (reified)."),
                         ("AggregatedRelation", "All statements with the same subject concept, predicate and object concept."),
                         ("Document", "A PMC article."), ("Paragraph", "A Docling paragraph of a PMC article.")]:
        lines.append(f"ado:{cls} a rdfs:Class ; rdfs:comment {literal(comment)} .")
    lines.append("ado:RelationStatement rdfs:subClassOf rdf:Statement .")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text("\n".join(lines) + "\n", encoding="utf-8")
    fact_rows.sort(key=lambda r: (-r["support_documents"], -r["max_confidence"]))
    with args.output.with_suffix(".facts.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(fact_rows[0]) if fact_rows else ["subject"])
        writer.writeheader()
        writer.writerows(fact_rows)
    # Review file: the most-mentioned linked concepts and the names merged into them (spot wrong links,
    # then add them to blocked_pubtator_names or the curated synonyms).
    linked = [(cid, c) for cid, c in concepts.items() if c["linking"] in {"pubtator_dictionary", "curated_synonym"}]
    linked.sort(key=lambda item: -sum(item[1]["surfaces"].values()))
    with args.output.with_suffix(".linked_concepts.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["label", "db_id", "linking", "type", "mentions", "top_surface_forms", "concept_iri"])
        for cid, c in linked[:1000]:
            surfaces = "; ".join(f"{s} ({n})" for s, n in c["surfaces"].most_common(6))
            writer.writerow([c["label"], c.get("db_id") or "", c["linking"], c["type"],
                             sum(c["surfaces"].values()), surfaces, cid])
    summary = {
        "release": args.release, "input": str(args.input), "output": str(args.output),
        "documents": len(doc_concepts), "concepts": len(concepts),
        "paragraphs_excluded_as_training": excluded_paragraphs,
        "concepts_linked_to_registry": sum(1 for c in concepts.values() if c["linking"] == "registry_exact"),
        "concepts_linked_to_pubtator": sum(1 for c in concepts.values() if c["linking"] == "pubtator_dictionary"),
        "concepts_linked_to_curated_synonyms": sum(1 for c in concepts.values() if c["linking"] == "curated_synonym"),
        "min_confidence": args.min_confidence,
        "generalized_predicates": sorted(generalize),
        "generalize_below": args.generalize_below,
        "drop_negated": args.drop_negated,
        "min_argument_ner_score": args.min_argument_ner_score,
        "skip_relations_in_sections": sorted(skip_kinds) if args.sections else [],
        **dict(sorted(stats.items())),
        "facts_supported_by_2plus_documents": sum(1 for r in fact_rows if r["support_documents"] >= 2),
        "predicates": dict(Counter(r["predicate"] for r in fact_rows).most_common()),
    }
    if audit_rows:
        sample_path = args.output.with_suffix(".audit_sample.csv")
        with sample_path.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(audit_rows[0]))
            writer.writeheader()
            writer.writerows(audit_rows)
    args.output.with_suffix(".summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
