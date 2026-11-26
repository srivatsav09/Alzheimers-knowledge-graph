#!/usr/bin/env python3
"""Build a reviewable Alzheimer concept registry from a glossary.

The builder keeps a small broad NER type and the original fine-grained type.
It only accepts an ontology URI automatically when a preferred term or synonym
has an exact normalized ``rdfs:label`` match. Everything else receives a stable
project URI and is explicitly marked for review.
"""

from __future__ import annotations

import argparse
import json
import re
import unicodedata
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable
from urllib.parse import quote


DEFAULT_BASE_URI = "https://ai-lab.iu.edu/spacy-graph/alzheimers/concept/"
PREFIX_RE = re.compile(r"@prefix\s+:\s+<([^>]+)>\s*\.")
SUBJECT_RE = re.compile(r"^:([A-Za-z_][A-Za-z0-9_-]*)\b")
TYPE_RE = re.compile(r"\ba\s+(?:[A-Za-z_][A-Za-z0-9_-]*:)?([A-Za-z_][A-Za-z0-9_-]*)\b")
LABEL_RE = re.compile(r'rdfs:label\s+"((?:[^"\\]|\\.)*)"')


def normalized_surface(value: str) -> str:
    value = unicodedata.normalize("NFKC", value).casefold()
    value = value.replace("’", "'").replace("–", "-").replace("—", "-")
    return " ".join(value.split())


def slug(value: str) -> str:
    ascii_value = (
        unicodedata.normalize("NFKD", value)
        .encode("ascii", "ignore")
        .decode("ascii")
        .lower()
    )
    clean = re.sub(r"[^a-z0-9]+", "-", ascii_value).strip("-")
    return quote(clean or "concept")


def string_list(value: Any, field: str, location: str) -> list[str]:
    if value is None:
        return []
    if isinstance(value, str):
        value = [value]
    if not isinstance(value, list):
        raise ValueError(f"{location}.{field} must be a string or list")
    result: list[str] = []
    for item in value:
        if not isinstance(item, str) or not item.strip():
            raise ValueError(f"{location}.{field} contains an empty/non-string value")
        clean = item.strip()
        if clean not in result:
            result.append(clean)
    return result


def load_taxonomy(
    path: Path,
) -> tuple[dict[str, str], set[str], dict[str, dict[str, str]]]:
    data = json.loads(path.read_text(encoding="utf-8"))
    broad_types = data.get("broad_types")
    if not isinstance(broad_types, dict):
        raise ValueError(f"{path} must contain a broad_types object")
    reverse: dict[str, str] = {}
    for broad_type, definition in broad_types.items():
        fine_labels = definition.get("fine_labels", [])
        if not isinstance(fine_labels, list):
            raise ValueError(f"{broad_type}.fine_labels must be a list")
        for fine_label in fine_labels:
            previous = reverse.get(fine_label)
            if previous:
                raise ValueError(
                    f"Fine label {fine_label} appears under {previous} and {broad_type}"
                )
            reverse[fine_label] = broad_type
    ontology_mappings = data.get("ontology_type_mappings", {})
    if not isinstance(ontology_mappings, dict):
        raise ValueError(f"{path}.ontology_type_mappings must be an object")
    for ontology_type, mapping in ontology_mappings.items():
        if not isinstance(mapping, dict):
            raise ValueError(f"Ontology mapping {ontology_type} must be an object")
        broad_type = mapping.get("broad_type")
        fine_type = mapping.get("fine_type")
        if broad_type not in broad_types or not isinstance(fine_type, str):
            raise ValueError(f"Invalid ontology mapping for {ontology_type}")
    return reverse, set(broad_types), ontology_mappings


def ttl_statements(text: str) -> Iterable[str]:
    current: list[str] = []
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or line.startswith("@"):
            continue
        if line.startswith(":"):
            if current:
                yield " ".join(current)
            current = [line]
        elif current:
            current.append(line)
        if current and line.endswith("."):
            yield " ".join(current)
            current = []
    if current:
        yield " ".join(current)


def load_ontology_concepts(paths: Iterable[Path]) -> tuple[dict[str, list[str]], list[dict[str, str]]]:
    labels: dict[str, set[str]] = defaultdict(set)
    concepts: list[dict[str, str]] = []
    for path in paths:
        text = path.read_text(encoding="utf-8-sig")
        prefix_match = PREFIX_RE.search(text)
        if not prefix_match:
            raise ValueError(f"Cannot find the default ':' prefix in {path}")
        prefix = prefix_match.group(1)
        for statement in ttl_statements(text):
            subject = SUBJECT_RE.match(statement)
            label = LABEL_RE.search(statement)
            if not subject or not label:
                continue
            label_text = json.loads(f'"{label.group(1)}"')
            concept_uri = prefix + subject.group(1)
            labels[normalized_surface(label_text)].add(concept_uri)
            type_match = TYPE_RE.search(statement)
            concepts.append(
                {
                    "concept_id": concept_uri,
                    "preferred_term": label_text,
                    "ontology_type": type_match.group(1) if type_match else "",
                    "source_file": str(path),
                }
            )
    return {key: sorted(values) for key, values in labels.items()}, concepts


def unique_concept_uri(
    preferred_term: str,
    fine_type: str,
    base_uri: str,
    used: set[str],
) -> str:
    candidate = base_uri.rstrip("/") + "/" + slug(preferred_term)
    if candidate in used:
        candidate += "-" + slug(fine_type)
    counter = 2
    original = candidate
    while candidate in used:
        candidate = f"{original}-{counter}"
        counter += 1
    used.add(candidate)
    return candidate


def build_registry(args: argparse.Namespace) -> dict[str, Any]:
    reverse_taxonomy, _, ontology_type_mappings = load_taxonomy(args.taxonomy)
    glossary = json.loads(args.glossary.read_text(encoding="utf-8-sig"))
    entries = glossary.get("entries") if isinstance(glossary, dict) else None
    if not isinstance(entries, list):
        raise ValueError(f"{args.glossary} must contain an entries list")

    ontology_labels, ontology_concepts = load_ontology_concepts(args.ontology_ttl)
    concepts: list[dict[str, Any]] = []
    used_ids: set[str] = set()
    missing_taxonomy: set[str] = set()

    for index, raw_entry in enumerate(entries):
        location = f"entry {index}"
        if not isinstance(raw_entry, dict):
            raise ValueError(f"{location} must be an object")
        fine_type = str(raw_entry.get("concept_label") or "").strip().upper()
        broad_type = reverse_taxonomy.get(fine_type)
        if not broad_type:
            missing_taxonomy.add(fine_type or "<missing>")
            continue

        terms = string_list(raw_entry.get("term"), "term", location)
        if not terms:
            raise ValueError(f"{location} has no terms")
        acronyms = string_list(raw_entry.get("acronym"), "acronym", location)
        definitions = string_list(raw_entry.get("definition"), "definition", location)
        source_urls = string_list(raw_entry.get("source_url"), "source_url", location)
        preferred_term = terms[0]

        ontology_candidates = sorted(
            {
                uri
                for term in terms
                for uri in ontology_labels.get(normalized_surface(term), [])
            }
        )
        generated_uri = unique_concept_uri(
            preferred_term, fine_type, args.base_uri, used_ids
        )
        review_reasons: list[str] = []
        if len(ontology_candidates) == 1:
            mapping_status = "exact_label"
            primary_uri = ontology_candidates[0]
            used_ids.add(primary_uri)
        elif len(ontology_candidates) > 1:
            mapping_status = "ambiguous"
            primary_uri = generated_uri
            review_reasons.append("multiple_exact_ontology_label_matches")
        else:
            mapping_status = "generated_local"
            primary_uri = generated_uri
            review_reasons.append("no_exact_ontology_label_match")
        if any(len(value) <= 2 for value in acronyms):
            review_reasons.append("short_acronym_requires_context_review")

        concepts.append(
            {
                "concept_id": primary_uri,
                "preferred_term": preferred_term,
                "synonyms": terms[1:],
                "acronyms": acronyms,
                "broad_type": broad_type,
                "fine_type": fine_type,
                "definitions": definitions,
                "ontology_mapping": {
                    "status": mapping_status,
                    "primary_uri": primary_uri,
                    "candidate_uris": ontology_candidates,
                    "umls_cui": None,
                    "mesh_id": None,
                },
                "provenance": {
                    "source_kind": "glossary",
                    "source_file": str(args.glossary),
                    "entry_index": index,
                    "source_urls": source_urls,
                },
                "ai_annotation": {
                    "hypernym": None,
                    "status": "not_run",
                    "model": None,
                    "confidence": None,
                },
                "review": {
                    "status": "pending" if review_reasons else "approved",
                    "reasons": review_reasons,
                },
            }
        )

    if missing_taxonomy:
        raise ValueError(
            "Taxonomy has no mapping for: " + ", ".join(sorted(missing_taxonomy))
        )

    existing_uris = {concept["concept_id"] for concept in concepts}
    existing_surfaces = {
        normalized_surface(value)
        for concept in concepts
        for value in [concept["preferred_term"], *concept["synonyms"]]
    }
    for ontology_concept in ontology_concepts:
        concept_id = ontology_concept["concept_id"]
        preferred_term = ontology_concept["preferred_term"]
        if concept_id in existing_uris or normalized_surface(preferred_term) in existing_surfaces:
            continue
        mapping = ontology_type_mappings.get(ontology_concept["ontology_type"])
        if not mapping:
            continue
        review_reasons: list[str] = []
        if ontology_concept["ontology_type"] == "MedicalEntity":
            review_reasons.append("generic_ontology_type_requires_review")
        concepts.append(
            {
                "concept_id": concept_id,
                "preferred_term": preferred_term,
                "synonyms": [],
                "acronyms": [],
                "broad_type": mapping["broad_type"],
                "fine_type": mapping["fine_type"],
                "definitions": [],
                "ontology_mapping": {
                    "status": "reviewed" if not review_reasons else "exact_label",
                    "primary_uri": concept_id,
                    "candidate_uris": [concept_id],
                    "umls_cui": None,
                    "mesh_id": None,
                },
                "provenance": {
                    "source_kind": "ontology",
                    "source_file": ontology_concept["source_file"],
                    "entry_index": None,
                    "source_urls": [],
                },
                "ai_annotation": {
                    "hypernym": ontology_concept["ontology_type"],
                    "status": "reviewed",
                    "model": None,
                    "confidence": 1.0,
                },
                "review": {
                    "status": "pending" if review_reasons else "approved",
                    "reasons": review_reasons,
                },
            }
        )
        existing_uris.add(concept_id)
        existing_surfaces.add(normalized_surface(preferred_term))

    concepts.sort(key=lambda item: (item["preferred_term"].casefold(), item["concept_id"]))
    return {
        "schema_version": "1.0",
        "generated_at": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
        "base_uri": args.base_uri,
        "source_glossaries": [str(args.glossary)],
        "ontology_sources": [str(path) for path in args.ontology_ttl],
        "concepts": concepts,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--glossary", type=Path, required=True)
    parser.add_argument("--taxonomy", type=Path, required=True)
    parser.add_argument("--ontology-ttl", type=Path, action="append", default=[])
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--base-uri", default=DEFAULT_BASE_URI)
    args = parser.parse_args()
    for path in [args.glossary, args.taxonomy, *args.ontology_ttl]:
        if not path.is_file():
            parser.error(f"File not found: {path}")
    return args


def main() -> int:
    args = parse_args()
    registry = build_registry(args)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(registry, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    exact = sum(
        item["ontology_mapping"]["status"] == "exact_label"
        for item in registry["concepts"]
    )
    print(f"concepts={len(registry['concepts'])}")
    print(f"exact_ontology_matches={exact}")
    print(f"pending_review={sum(c['review']['status'] == 'pending' for c in registry['concepts'])}")
    print(f"output={args.output.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
