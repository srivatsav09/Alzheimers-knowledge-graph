#!/usr/bin/env python3
"""Audit a generated concept registry before weak-label NER construction."""

from __future__ import annotations

import argparse
import json
import unicodedata
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def normalize(value: str) -> str:
    return " ".join(unicodedata.normalize("NFKC", value).casefold().split())


def audit(registry: dict[str, Any]) -> dict[str, Any]:
    concepts = registry.get("concepts")
    if not isinstance(concepts, list):
        raise ValueError("Registry must contain a concepts list")

    broad_counts: Counter[str] = Counter()
    fine_counts: Counter[str] = Counter()
    mapping_counts: Counter[str] = Counter()
    review_counts: Counter[str] = Counter()
    surfaces: dict[str, list[dict[str, str]]] = defaultdict(list)
    short_acronyms: list[dict[str, str]] = []

    for concept in concepts:
        broad_counts[str(concept["broad_type"])] += 1
        fine_counts[str(concept["fine_type"])] += 1
        mapping_counts[str(concept["ontology_mapping"]["status"])] += 1
        review_counts[str(concept["review"]["status"])] += 1
        values = [concept["preferred_term"], *concept["synonyms"], *concept["acronyms"]]
        for value in values:
            surfaces[normalize(value)].append(
                {
                    "surface": value,
                    "concept_id": concept["concept_id"],
                    "broad_type": concept["broad_type"],
                    "fine_type": concept["fine_type"],
                }
            )
        for acronym in concept["acronyms"]:
            if len(acronym) <= 2:
                short_acronyms.append(
                    {
                        "acronym": acronym,
                        "concept_id": concept["concept_id"],
                        "preferred_term": concept["preferred_term"],
                    }
                )

    ambiguous = []
    for normalized, owners in sorted(surfaces.items()):
        concept_ids = {owner["concept_id"] for owner in owners}
        if len(concept_ids) > 1:
            ambiguous.append({"normalized_surface": normalized, "owners": owners})

    return {
        "generated_at": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
        "concept_count": len(concepts),
        "broad_type_counts": dict(sorted(broad_counts.items())),
        "fine_type_counts": dict(sorted(fine_counts.items())),
        "singleton_fine_types": sorted(
            label for label, count in fine_counts.items() if count == 1
        ),
        "ontology_mapping_counts": dict(sorted(mapping_counts.items())),
        "review_status_counts": dict(sorted(review_counts.items())),
        "ambiguous_surfaces": ambiguous,
        "short_acronyms": short_acronyms,
        "missing_definitions": sorted(
            concept["concept_id"] for concept in concepts if not concept["definitions"]
        ),
    }


def markdown(report: dict[str, Any]) -> str:
    lines = [
        "# Concept registry audit",
        "",
        f"- Concepts: {report['concept_count']}",
        f"- Ambiguous normalized surfaces: {len(report['ambiguous_surfaces'])}",
        f"- Short acronyms requiring contextual review: {len(report['short_acronyms'])}",
        f"- Fine types with one glossary entry: {len(report['singleton_fine_types'])}",
        f"- Missing definitions: {len(report['missing_definitions'])}",
        "",
        "## Broad-type counts",
        "",
        "| Broad type | Concepts |",
        "|---|---:|",
    ]
    lines.extend(
        f"| {label} | {count} |"
        for label, count in report["broad_type_counts"].items()
    )
    lines.extend(["", "## Ontology mappings", "", "| Status | Concepts |", "|---|---:|"])
    lines.extend(
        f"| {label} | {count} |"
        for label, count in report["ontology_mapping_counts"].items()
    )
    lines.extend(["", "## Singleton fine types", ""])
    lines.extend(f"- `{label}`" for label in report["singleton_fine_types"])
    lines.extend(["", "## Ambiguous surfaces", ""])
    if not report["ambiguous_surfaces"]:
        lines.append("None detected.")
    else:
        for item in report["ambiguous_surfaces"]:
            owners = ", ".join(
                f"{owner['preferred_term'] if 'preferred_term' in owner else owner['surface']} "
                f"({owner['fine_type']})"
                for owner in item["owners"]
            )
            lines.append(f"- `{item['normalized_surface']}`: {owners}")
    lines.append("")
    return "\n".join(lines)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--registry", type=Path, required=True)
    parser.add_argument("--json-output", type=Path)
    parser.add_argument("--markdown-output", type=Path)
    args = parser.parse_args()
    if not args.registry.is_file():
        parser.error(f"Registry not found: {args.registry}")
    return args


def main() -> int:
    args = parse_args()
    registry = json.loads(args.registry.read_text(encoding="utf-8"))
    report = audit(registry)
    rendered_json = json.dumps(report, indent=2, ensure_ascii=False) + "\n"
    if args.json_output:
        args.json_output.parent.mkdir(parents=True, exist_ok=True)
        args.json_output.write_text(rendered_json, encoding="utf-8")
    if args.markdown_output:
        args.markdown_output.parent.mkdir(parents=True, exist_ok=True)
        args.markdown_output.write_text(markdown(report), encoding="utf-8")
    print(rendered_json, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
