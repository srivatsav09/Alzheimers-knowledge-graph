#!/usr/bin/env python3
"""Build exhaustive sentence-level relation review packets from the silver NER data.

Each packet is a self-contained prompt (Markdown) that a reviewer (Claude or GPT
chat) answers with JSON. A sibling ``*.entities.json`` file records the exact
entity-ID mapping so returned relations can be validated and converted back to
character offsets.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def load_sentence_splitter(model: str) -> Any:
    import spacy

    try:
        nlp = spacy.load(model, exclude=["ner", "lemmatizer", "attribute_ruler"])
    except OSError:
        nlp = spacy.blank("en")
        nlp.add_pipe("sentencizer")
    return nlp


def sentence_bounds(nlp: Any, text: str, entities: list[dict[str, Any]]) -> list[tuple[int, int]]:
    """Split into sentences, merging any boundary that would cut through an entity."""
    bounds = [(sent.start_char, sent.end_char) for sent in nlp(text).sents]
    merged: list[tuple[int, int]] = []
    for start, end in bounds:
        if merged and any(
            int(entity["start_char"]) < merged[-1][1] < int(entity["end_char"])
            for entity in entities
        ):
            merged[-1] = (merged[-1][0], end)
        else:
            merged.append((start, end))
    return merged


def contains(outer: dict[str, Any], inner: dict[str, Any]) -> bool:
    return (
        outer is not inner
        and outer["start_char"] <= inner["start_char"]
        and inner["end_char"] <= outer["end_char"]
    )


def type_compatible(schema: dict[str, Any], first: str, second: str) -> bool:
    for spec in schema["predicates"].values():
        subjects, objects = set(spec["subject_types"]), set(spec["object_types"])
        if (first in subjects and second in objects) or (second in subjects and first in objects):
            return True
    return False


def predicate_table(schema: dict[str, Any]) -> str:
    rows = ["| predicate | meaning | subject types | object types |", "|---|---|---|---|"]
    for name, spec in schema["predicates"].items():
        rows.append(
            f"| `{name}` | {spec['definition']} | {', '.join(spec['subject_types'])} | "
            f"{', '.join(spec['object_types'])} |"
        )
    return "\n".join(rows)


def build_paragraph(
    record: dict[str, Any], nlp: Any, schema: dict[str, Any], stats: Counter
) -> dict[str, Any] | None:
    text = str(record["text"])
    excluded = set(schema["excluded_argument_types"])
    entities = sorted(
        (dict(entity) for entity in record.get("entities") or []),
        key=lambda item: (int(item["start_char"]), -int(item["end_char"]), item["broad_type"]),
    )
    for index, entity in enumerate(entities, 1):
        entity["entity_id"] = f"E{index}"
        entity["start_char"], entity["end_char"] = int(entity["start_char"]), int(entity["end_char"])
    eligible = [entity for entity in entities if entity["broad_type"] not in excluded]
    stats["entities"] += len(entities)
    stats["eligible_entities"] += len(eligible)

    sentences = []
    for number, (start, end) in enumerate(sentence_bounds(nlp, text, entities), 1):
        inside = [e for e in eligible if start <= e["start_char"] and e["end_char"] <= end]
        pairs = 0
        for i, first in enumerate(inside):
            for second in inside[i + 1 :]:
                if contains(first, second) or contains(second, first):
                    continue
                if type_compatible(schema, first["broad_type"], second["broad_type"]):
                    pairs += 1
        stats["sentences"] += 1
        if pairs == 0:
            stats["sentences_without_candidate_pairs"] += 1
            continue
        stats["sentences_in_packets"] += 1
        stats["candidate_pairs"] += pairs
        sentences.append(
            {
                "sentence_id": f"S{number}",
                "start_char": start,
                "end_char": end,
                "text": text[start:end],
                "entity_ids": [entity["entity_id"] for entity in inside],
                "candidate_pairs": pairs,
            }
        )
    if not sentences:
        stats["paragraphs_without_candidates"] += 1
        return None
    return {
        "document_id": record["document_id"],
        "paragraph_id": record["paragraph_id"],
        "split": record.get("split"),
        "text": text,
        "entities": [
            {
                key: entity[key]
                for key in ("entity_id", "start_char", "end_char", "text", "broad_type", "fine_type", "concept_id")
                if key in entity
            }
            for entity in entities
        ],
        "sentences": sentences,
    }


def allowed_by_type_pair(schema: dict[str, Any], subject_type: str, object_type: str) -> list[str]:
    """Specific predicates (not the associated_with fallback) allowed for subject_type -> object_type."""
    return [
        name
        for name, spec in schema["predicates"].items()
        if name != "associated_with"
        and subject_type in spec["subject_types"]
        and object_type in spec["object_types"]
    ]


def render_pair_hints(paragraph: dict[str, Any], sentence: dict[str, Any], schema: dict[str, Any]) -> list[str]:
    by_id = {entity["entity_id"]: entity for entity in paragraph["entities"]}
    types = sorted({by_id[i]["broad_type"] for i in sentence["entity_ids"]})
    lines = []
    for subject_type in types:
        for object_type in types:
            allowed = allowed_by_type_pair(schema, subject_type, object_type)
            if allowed:
                lines.append(f"  - {subject_type} -> {object_type}: {', '.join(allowed)}")
    if not lines:
        return []
    return ["Allowed specific predicates for this sentence (subject type -> object type; "
            "otherwise only associated_with):", *lines]


def render_fewshot(examples: list[dict[str, Any]]) -> list[str]:
    lines = [
        "## Worked examples",
        "",
        "These sentences come from other papers. Entity IDs are local to each example.",
        "Study how predicates, direction, polarity and certainty are chosen, and that",
        "sentences with no stated relation get an empty list.",
    ]
    for number, example in enumerate(examples, 1):
        lines += ["", f"### Example {number}", "", f"**{example['sentence_id']}**: {example['sentence']}", "", "Entities:"]
        for entity in example["entities"]:
            note = f" (nested in {', '.join(entity['nested_in'])})" if entity.get("nested_in") else ""
            lines.append(f"- `{entity['entity_id']}` [{entity['broad_type']}] \"{entity['text']}\"{note}")
        answer = [
            {k: r[k] for k in ("sentence_id", "subject", "predicate", "object", "polarity", "certainty")}
            for r in example["relations"]
        ]
        lines += ["", f"Correct relations: `{json.dumps(answer, ensure_ascii=False)}`", "", f"Why: {example['explanation']}"]
    return lines + [""]


def render_packet(
    packet_id: str,
    paragraphs: list[dict[str, Any]],
    schema: dict[str, Any],
    guidelines: str,
    *,
    fewshot: list[dict[str, Any]] | None = None,
    pair_hints: bool = False,
) -> str:
    lines = [
        f"# Relation review packet `{packet_id}`",
        "",
        "You are annotating biomedical relations for an Alzheimer's knowledge graph.",
        "Follow the guidelines exactly and return **only** the JSON object described in them,",
        f'with `"packet_id": "{packet_id}"`.',
        "",
        "## Guidelines",
        "",
        guidelines.strip(),
        "",
        "## Allowed predicates",
        "",
        predicate_table(schema),
        "",
    ]
    if pair_hints:
        lines += [
            "Type rules are strict: a relation whose subject/object types are not listed for its",
            "predicate is invalid and will be discarded. Check the direction (subject first).",
            "",
            "Additional rules:",
            "- `measures` only when the sentence states what the test measures, quantifies or",
            "  visualizes. A sentence that only says a test was performed, or lists tests and",
            "  findings side by side, has no `measures` relation.",
            "- `increases`/`decreases` only when the sentence states that one entity changes the",
            "  amount or activity of the other. Two things that are both elevated in a group are",
            "  not `increases`; use `associated_with` if the sentence links them.",
            "- Causal wording (\"caused by\", \"leads to\", \"results in\", \"induces\") -> `causes` or",
            "  `contributes_to`, not `associated_with`.",
            "- Judge only what this sentence states, not background knowledge.",
            "",
        ]
    if fewshot:
        lines += render_fewshot(fewshot)
    lines += [
        "## Paragraphs to annotate",
    ]
    for paragraph in paragraphs:
        by_id = {entity["entity_id"]: entity for entity in paragraph["entities"]}
        lines += ["", f"### paragraph_id: `{paragraph['paragraph_id']}`", ""]
        for sentence in paragraph["sentences"]:
            lines += [f"**{sentence['sentence_id']}**: {sentence['text']}", "", "Entities:"]
            for entity_id in sentence["entity_ids"]:
                entity = by_id[entity_id]
                nested_in = [
                    other["entity_id"]
                    for other in paragraph["entities"]
                    if other["entity_id"] in sentence["entity_ids"] and contains(other, entity)
                ]
                note = f" (nested in {', '.join(nested_in)})" if nested_in else ""
                lines.append(f"- `{entity_id}` [{entity['broad_type']}] \"{entity['text']}\"{note}")
            if pair_hints:
                lines += render_pair_hints(paragraph, sentence, schema)
            lines.append("")
    lines += ["", "Return only the JSON object."]
    return "\n".join(lines) + "\n"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-dir", type=Path, required=True)
    parser.add_argument("--splits", default="dev,test")
    parser.add_argument("--schema", type=Path, default=Path(__file__).with_name("relation_schema.json"))
    parser.add_argument(
        "--guidelines",
        type=Path,
        default=Path(__file__).with_name("RELATION_ANNOTATION_GUIDELINES_V1.md"),
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--paragraphs-per-packet", type=int, default=5)
    parser.add_argument("--spacy-model", default="en_core_web_sm")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    schema = json.loads(args.schema.read_text(encoding="utf-8"))
    guidelines = args.guidelines.read_text(encoding="utf-8")
    nlp = load_sentence_splitter(args.spacy_model)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    manifest: dict[str, Any] = {
        "schema_version": schema["schema_version"],
        "dataset_dir": str(args.dataset_dir.resolve()),
        "sentence_splitter": args.spacy_model,
        "packets": [],
    }
    totals = Counter()
    for split in [item.strip() for item in args.splits.split(",") if item.strip()]:
        stats = Counter()
        paragraphs = [
            built
            for record in read_jsonl(args.dataset_dir / f"{split}.jsonl")
            if (built := build_paragraph(record, nlp, schema, stats)) is not None
        ]
        size = args.paragraphs_per_packet
        for number, start in enumerate(range(0, len(paragraphs), size), 1):
            packet_id = f"rel_{split}_{number:03d}"
            batch = paragraphs[start : start + size]
            (args.output_dir / f"{packet_id}.md").write_text(
                render_packet(packet_id, batch, schema, guidelines), encoding="utf-8"
            )
            (args.output_dir / f"{packet_id}.entities.json").write_text(
                json.dumps({"packet_id": packet_id, "paragraphs": batch}, indent=2, ensure_ascii=False) + "\n",
                encoding="utf-8",
            )
            manifest["packets"].append(
                {
                    "packet_id": packet_id,
                    "split": split,
                    "paragraph_ids": [paragraph["paragraph_id"] for paragraph in batch],
                    "sentences": sum(len(paragraph["sentences"]) for paragraph in batch),
                    "candidate_pairs": sum(
                        sentence["candidate_pairs"] for paragraph in batch for sentence in paragraph["sentences"]
                    ),
                }
            )
        manifest[f"{split}_stats"] = dict(stats)
        totals.update(stats)
    manifest["total_stats"] = dict(totals)
    (args.output_dir / "relation_packet_manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(json.dumps({k: v for k, v in manifest.items() if k != "packets"}, indent=2))
    print(f"Wrote {len(manifest['packets'])} packets to {args.output_dir}")


if __name__ == "__main__":
    main()
