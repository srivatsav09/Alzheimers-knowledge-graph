#!/usr/bin/env python3
"""Write the shared OWL ontology (ado_ontology.ttl) for every disease knowledge graph.

Everything comes from the two files the pipeline already uses, so the ontology never drifts from it:
  concept_taxonomy.json  -> 14 broad entity types (owl:Class) with their fine types as subclasses
  relation_schema.json   -> the relations (owl:ObjectProperty) with rdfs:domain / rdfs:range taken from
                            each relation's allowed subject / object types; symmetric ones are
                            owl:SymmetricProperty
plus the provenance vocabulary relations_to_ttl.py writes (Mention, RelationStatement, ...).

Types and relations are aligned to the Biolink Model 4.4.6 with skos:exactMatch / skos:closeMatch, so
the graphs can be compared with other biomedical KGs (e.g. NCATS Translator). Graph instances keep
pointing at types with ado:semanticType, so the ontology can be loaded beside any graph release.

    python build_ado_ontology.py --output ado_ontology.ttl
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

ADO = "https://ai-lab.iu.edu/spacy-graph/alzheimers/ontology#"   # shared vocabulary IRI (see relations_to_ttl.py)
BIOLINK = "https://w3id.org/biolink/vocab/"

# Biolink 4.4.6 alignment, checked against biolink-model.yaml. exact = same meaning; close = overlapping.
TYPE_ALIGNMENT = {
    "DISEASE_DISORDER": ("exactMatch", ["Disease"]),
    "SIGN_SYMPTOM": ("closeMatch", ["PhenotypicFeature", "ClinicalFinding"]),
    "COGNITIVE_BEHAVIORAL": ("closeMatch", ["BehavioralFeature"]),
    "BIOMARKER_PATHOLOGY": ("closeMatch", ["PathologicalProcess", "PhenotypicFeature"]),
    "GENE_PROTEIN_CHEMICAL": ("closeMatch", ["GeneOrGeneProduct", "ChemicalEntity"]),
    "DRUG": ("exactMatch", ["Drug"]),
    "TREATMENT_INTERVENTION": ("closeMatch", ["Treatment", "Procedure"]),
    "DIAGNOSTIC_ASSESSMENT": ("closeMatch", ["DiagnosticAid", "Procedure"]),
    "ANATOMY_CELL": ("closeMatch", ["AnatomicalEntity", "Cell"]),
    "RISK_FACTOR": ("closeMatch", ["ExposureEvent"]),
    "PERSON_ROLE_OR_ORGANIZATION": ("closeMatch", ["Agent"]),
    "RESEARCH_CONCEPT": ("closeMatch", ["Study", "InformationContentEntity"]),
}
PREDICATE_ALIGNMENT = {
    "causes": ("exactMatch", ["causes"]),
    "contributes_to": ("exactMatch", ["contributes_to"]),
    "increases_risk_of": ("closeMatch", ["predisposes_to_condition"]),
    "decreases_risk_of": ("closeMatch", ["preventative_for_condition"]),
    "treats": ("exactMatch", ["treats"]),
    "has_phenotype": ("exactMatch", ["has_phenotype"]),
    "biomarker_for": ("exactMatch", ["biomarker_for"]),
    "used_to_diagnose": ("closeMatch", ["diagnoses"]),
    "increases": ("closeMatch", ["increases_amount_or_activity_of"]),
    "decreases": ("closeMatch", ["decreases_amount_or_activity_of"]),
    "interacts_with": ("closeMatch", ["physically_interacts_with", "interacts_with"]),
    "located_in": ("exactMatch", ["located_in"]),
    "associated_with": ("exactMatch", ["associated_with"]),
    "measures": ("closeMatch", ["related_to"]),
}
NOT_EXTRACTED = {"measures", "increases", "decreases"}   # set aside by filter_teacher_relations.py --drop

# Provenance vocabulary written by relations_to_ttl.py: name -> (kind, domain, range, comment)
CLASSES = {
    "Entity": "Root of the 14 semantic types.",
    "Mention": "A text span recognised by the NER student.",
    "RelationStatement": "A sentence-level relation extracted by the relation student (reified rdf:Statement).",
    "AggregatedRelation": "All statements with the same subject concept, predicate and object concept.",
    "Document": "A source article (PMC / PubMed).",
    "Paragraph": "A paragraph of a source article.",
}
OBJECT_PROPS = {
    "semanticType": ("skos:Concept or ado:Mention", None, "The entity type (one of the 14 ado types)."),
    "denotes": ("Mention", None, "The concept a mention refers to."),
    "inParagraph": ("Mention", "Paragraph", "The paragraph a mention occurs in."),
    "subjectMention": ("RelationStatement", "Mention", "The subject's mention in the evidence sentence."),
    "objectMention": ("RelationStatement", "Mention", "The object's mention in the evidence sentence."),
    "extractedPredicate": ("RelationStatement", None, "The predicate the model chose before any generalization."),
    "supportedBy": ("AggregatedRelation", "RelationStatement", "A statement supporting this fact."),
    "mentionsConcept": ("Document", None, "A concept mentioned in the document."),
}
DATA_PROPS = {
    "text": ("Mention", "xsd:string", "Surface text of the mention."),
    "startChar": ("Mention", "xsd:integer", "Start offset in the paragraph."),
    "endChar": ("Mention", "xsd:integer", "End offset in the paragraph."),
    "nerScore": ("Mention", "xsd:decimal", "NER student probability."),
    "evidence": ("RelationStatement", "xsd:string", "The evidence sentence."),
    "confidence": ("RelationStatement", "xsd:decimal", "Relation student probability."),
    "confidenceTier": ("RelationStatement", "xsd:string", "'high' or 'standard'."),
    "supportDocuments": ("AggregatedRelation", "xsd:integer", "Number of documents supporting the fact."),
    "supportStatements": ("AggregatedRelation", "xsd:integer", "Number of statements supporting the fact."),
    "maxConfidence": ("AggregatedRelation", "xsd:decimal", "Highest statement confidence."),
    "meanConfidence": ("AggregatedRelation", "xsd:decimal", "Mean statement confidence."),
    "assertedAsEdge": ("AggregatedRelation", "xsd:boolean", "Whether a direct concept-to-concept edge is asserted."),
    "linkingMethod": (None, "xsd:string", "How a concept was linked (curated_synonym, pubtator_dictionary, ...)."),
    "databaseId": (None, "xsd:string", "External identifier, e.g. MESH:D000544."),
    "meshId": (None, "xsd:string", "MeSH descriptor id from the concept registry."),
    "umlsCui": (None, "xsd:string", "UMLS CUI from the concept registry."),
    "relationModel": (None, "xsd:string", "Relation model used by an extraction run."),
    "relationThreshold": (None, "xsd:decimal", "Relation threshold of an extraction run."),
    "highConfidenceThreshold": (None, "xsd:decimal", "Score from which a statement is in the 'high' tier."),
    "qualityNote": (None, "xsd:string", "Measured quality of an extraction run."),
}

PREFIXES = f"""@prefix ado: <{ADO}> .
@prefix biolink: <{BIOLINK}> .
@prefix owl: <http://www.w3.org/2002/07/owl#> .
@prefix rdf: <http://www.w3.org/1999/02/22-rdf-syntax-ns#> .
@prefix rdfs: <http://www.w3.org/2000/01/rdf-schema#> .
@prefix skos: <http://www.w3.org/2004/02/skos/core#> .
@prefix xsd: <http://www.w3.org/2001/XMLSchema#> .
@prefix dcterms: <http://purl.org/dc/terms/> .
"""


def lit(text: str) -> str:
    return '"' + str(text).replace("\\", "\\\\").replace('"', '\\"').replace("\n", " ") + '"'


def label(name: str) -> str:
    return name.replace("_", " ").lower()


def union(types: list[str]) -> str:
    if len(types) == 1:
        return f"ado:{types[0]}"
    return "[ a owl:Class ; owl:unionOf ( " + " ".join(f"ado:{t}" for t in types) + " ) ]"


def alignment(spec: tuple[str, list[str]] | None) -> list[str]:
    if not spec:
        return []
    relation, targets = spec
    return [f"    skos:{relation} " + ", ".join(f"biolink:{t}" for t in targets)]


def build(taxonomy: dict, schema: dict, version: str) -> str:
    lines = [PREFIXES,
             f"<{ADO.rstrip('#')}> a owl:Ontology ;",
             f"    rdfs:label {lit('Biomedical literature knowledge-graph ontology (ado)')} ;",
             f"    rdfs:comment {lit('Shared types, relations and provenance vocabulary of the disease knowledge graphs built by the concept pipeline. Generated from concept_taxonomy.json and relation_schema.json.')} ;",
             f"    owl:versionInfo {lit(version)} ;",
             f"    dcterms:source {lit(schema.get('schema_version', ''))} .", ""]

    lines.append("# ---- entity types")
    for name, spec in taxonomy["broad_types"].items():
        parts = [f"ado:{name} a owl:Class", "    rdfs:subClassOf ado:Entity",
                 f"    rdfs:label {lit(label(name))}", f"    rdfs:comment {lit(spec.get('description', ''))}",
                 *alignment(TYPE_ALIGNMENT.get(name))]
        if name in set(schema.get("excluded_argument_types") or []):
            parts.append(f"    skos:note {lit('Recognised by NER but never a relation argument.')}")
        lines.append(" ;\n".join(parts) + " .")
        for fine in spec.get("fine_labels", []):
            lines.append(f"ado:{fine} a owl:Class ; rdfs:subClassOf ado:{name} ; rdfs:label {lit(label(fine))} .")
    names = list(taxonomy["broad_types"])
    lines.append(f"ado:Entity owl:disjointUnionOf ( {' '.join('ado:' + n for n in names)} ) .")
    lines.append("")

    lines.append("# ---- relations between concepts")
    for name, spec in schema["predicates"].items():
        kinds = "owl:ObjectProperty, owl:SymmetricProperty" if spec.get("symmetric") else "owl:ObjectProperty"
        parts = [f"ado:{name} a {kinds}", f"    rdfs:label {lit(label(name))}",
                 f"    rdfs:comment {lit(spec.get('definition', ''))}",
                 f"    rdfs:domain {union(spec['subject_types'])}",
                 f"    rdfs:range {union(spec['object_types'])}",
                 *alignment(PREDICATE_ALIGNMENT.get(name))]
        if name in NOT_EXTRACTED:
            parts.append(f"    skos:note {lit('In the schema but not extracted by the current relation student.')}")
        lines.append(" ;\n".join(parts) + " .")
    lines.append("")

    lines.append("# ---- provenance vocabulary (written by relations_to_ttl.py)")
    for name, comment in CLASSES.items():
        lines.append(f"ado:{name} a owl:Class ; rdfs:label {lit(label(name))} ; rdfs:comment {lit(comment)} .")
    lines.append("ado:RelationStatement rdfs:subClassOf rdf:Statement .")
    for name, (domain, rng, comment) in OBJECT_PROPS.items():
        parts = [f"ado:{name} a owl:ObjectProperty", f"    rdfs:comment {lit(comment)}"]
        if domain and " " not in domain:
            parts.append(f"    rdfs:domain ado:{domain}")
        if rng:
            parts.append(f"    rdfs:range ado:{rng}")
        lines.append(" ;\n".join(parts) + " .")
    for name, (domain, rng, comment) in DATA_PROPS.items():
        parts = [f"ado:{name} a owl:DatatypeProperty", f"    rdfs:comment {lit(comment)}", f"    rdfs:range {rng}"]
        if domain:
            parts.append(f"    rdfs:domain ado:{domain}")
        lines.append(" ;\n".join(parts) + " .")
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    here = Path(__file__).resolve().parent
    parser.add_argument("--taxonomy", type=Path, default=here / "concept_taxonomy.json")
    parser.add_argument("--schema", type=Path, default=here / "relation_schema.json")
    parser.add_argument("--output", type=Path, default=here / "ado_ontology.ttl")
    parser.add_argument("--version", default="1.0")
    args = parser.parse_args()
    taxonomy = json.loads(args.taxonomy.read_text(encoding="utf-8"))
    schema = json.loads(args.schema.read_text(encoding="utf-8"))
    args.output.write_text(build(taxonomy, schema, args.version), encoding="utf-8")
    print(f"Wrote {args.output}")


if __name__ == "__main__":
    main()
