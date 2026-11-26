#!/usr/bin/env python3
"""Export one canonical NER dataset to spaCy and GLiNER formats.

Every paragraph is tokenized exactly once with spaCy. The same token boundaries
are then used for both ``DocBin`` span groups and GLiNER's inclusive token-index
annotations. This prevents format-specific preprocessing from silently changing
the reviewed entity boundaries.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

import spacy
from spacy.tokenizer import Tokenizer
from spacy.tokens import DocBin, Span
from spacy.util import compile_infix_regex, compile_prefix_regex, compile_suffix_regex


SPLITS = ("train", "dev", "test")
DEFAULT_SPAN_KEY = "silver_concepts"


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def ensure_extensions() -> None:
    extensions = {
        "fine_type": None,
        "concept_id": None,
        "annotation_source": None,
        "annotation_quality": None,
    }
    for name, default in extensions.items():
        if not Span.has_extension(name):
            Span.set_extension(name, default=default)


def build_biomedical_tokenizer(nlp: Any) -> Tokenizer:
    """Construct the deterministic tokenizer used by export and training.

    These rules are text-pattern based and are applied identically during
    training and inference. They do not use the reviewed entity boundaries.
    """
    extra_infixes = [
        # Brackets are frequently attached to MeSH query terms or expansions.
        r"(?<=[0-9A-Za-z])(?=[\[\]\(\)])",
        r"(?<=[\[\]\(\)])(?=[0-9A-Za-z])",
        # Extraction may fuse adjacent title-cased words (AgingAlzheimer's).
        r"(?<=[a-z])(?=[A-Z])",
        # Mojibake comparison signs/soft hyphens are often attached to names.
        r"(?<=[0-9A-Za-z])(?=â)",
        r"â",
        r"≥",
        # Split attached punctuation/OCR hyphens at the end of entity names.
        r"(?<=[0-9A-Za-z])(?=[\-\.\"])",
    ]
    infix_re = compile_infix_regex([*nlp.Defaults.infixes, *extra_infixes])
    prefix_search = (
        compile_prefix_regex(nlp.Defaults.prefixes).search
        if nlp.Defaults.prefixes
        else None
    )
    suffix_search = (
        compile_suffix_regex(nlp.Defaults.suffixes).search
        if nlp.Defaults.suffixes
        else None
    )
    # Numeric/scientific token matching can otherwise protect malformed OCR
    # strings such as WMHâ‰¥ from the infix rules above. URL recognition remains
    # enabled separately through spaCy's url_match callback.
    token_match = None
    # English abbreviation exceptions keep single letters plus a period as one
    # token. Biomedical names such as "protein A." require A and . to split.
    rules = dict(nlp.Defaults.tokenizer_exceptions)
    for special_case in list(rules):
        if len(special_case) == 2 and special_case[0].isalpha() and special_case[1] == ".":
            rules.pop(special_case, None)

    return Tokenizer(
        nlp.vocab,
        rules=rules,
        prefix_search=prefix_search,
        suffix_search=suffix_search,
        infix_finditer=infix_re.finditer,
        token_match=token_match,
        url_match=nlp.Defaults.url_match,
    )


def configure_biomedical_tokenizer(nlp: Any) -> None:
    """Install the deterministic biomedical tokenizer on a pipeline."""

    nlp.tokenizer = build_biomedical_tokenizer(nlp)


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    with path.open(encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON at {path}:{line_number}") from exc
            if not isinstance(record, dict):
                raise ValueError(f"Record at {path}:{line_number} is not an object")
            records.append(record)
    return records


def load_label_map(path: Path) -> tuple[dict[str, str], dict[str, Any]]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    labels = payload.get("labels")
    if not isinstance(labels, dict) or not labels:
        raise ValueError("GLiNER label map must contain a non-empty labels object")
    normalized = {str(key): str(value).strip() for key, value in labels.items()}
    if any(not value for value in normalized.values()):
        raise ValueError("GLiNER label descriptions cannot be empty")
    if len(set(normalized.values())) != len(normalized):
        raise ValueError("GLiNER label descriptions must be unique")
    return normalized, payload


def overlaps(left: dict[str, Any], right: dict[str, Any]) -> bool:
    return left["start_char"] < right["end_char"] and right["start_char"] < left["end_char"]


def contains(outer: dict[str, Any], inner: dict[str, Any]) -> bool:
    return outer["start_char"] <= inner["start_char"] and outer["end_char"] >= inner["end_char"]


def partial_overlap_pairs(entities: list[dict[str, Any]]) -> list[tuple[dict[str, Any], dict[str, Any]]]:
    pairs: list[tuple[dict[str, Any], dict[str, Any]]] = []
    for index, left in enumerate(entities):
        for right in entities[index + 1 :]:
            if overlaps(left, right) and not contains(left, right) and not contains(right, left):
                pairs.append((left, right))
    return pairs


def token_alignment_failures(
    split_records: dict[str, list[dict[str, Any]]], nlp: Any
) -> list[dict[str, Any]]:
    """Return every reviewed span that is not an exact spaCy token span."""
    failures: list[dict[str, Any]] = []
    for split, records in split_records.items():
        for record in records:
            doc = nlp.make_doc(record["text"])
            for entity in record["entities"]:
                start = int(entity["start_char"])
                end = int(entity["end_char"])
                if doc.char_span(start, end, alignment_mode="strict") is not None:
                    continue
                expanded = doc.char_span(start, end, alignment_mode="expand")
                failures.append(
                    {
                        "split": split,
                        "document_id": record["document_id"],
                        "paragraph_id": record["paragraph_id"],
                        "entity": entity,
                        "expanded_token_span": expanded.text if expanded is not None else None,
                        "expanded_token_codepoints": (
                            [f"U+{ord(character):04X}" for character in expanded.text]
                            if expanded is not None
                            else []
                        ),
                        "context": record["text"][max(0, start - 50) : min(len(record["text"]), end + 50)],
                    }
                )
    return failures


def write_jsonl(path: Path, records: Iterable[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8", newline="\n") as stream:
        for record in records:
            stream.write(json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n")


def export_split(
    *,
    split: str,
    records: list[dict[str, Any]],
    nlp: Any,
    label_map: dict[str, str],
    span_key: str,
    spacy_dir: Path,
    gliner_dir: Path,
    audit_dir: Path,
) -> dict[str, Any]:
    doc_bin = DocBin(store_user_data=True)
    gliner_records: list[dict[str, Any]] = []
    record_manifest: list[dict[str, Any]] = []
    partial_overlap_audit: list[dict[str, Any]] = []
    label_counts: Counter[str] = Counter()
    fine_counts: Counter[str] = Counter()
    maximum_span_tokens = 0
    spans_over_12_tokens = 0
    total_entities = 0

    for record_index, record in enumerate(records):
        text = record.get("text")
        entities = record.get("entities")
        if not isinstance(text, str) or not isinstance(entities, list):
            raise ValueError(
                f"Invalid canonical record {split}:{record_index}; expected text and entities"
            )
        doc = nlp.make_doc(text)
        spans: list[Span] = []
        gliner_entities: list[list[Any]] = []
        for entity in entities:
            broad_type = str(entity["broad_type"])
            if broad_type not in label_map:
                raise ValueError(f"No GLiNER label mapping for {broad_type!r}")
            span = doc.char_span(
                int(entity["start_char"]),
                int(entity["end_char"]),
                label=broad_type,
                kb_id=str(entity["concept_id"]),
                alignment_mode="strict",
            )
            if span is None:
                actual = text[int(entity["start_char"]) : int(entity["end_char"])]
                raise ValueError(
                    f"Entity is not token-aligned in {record['document_id']}/"
                    f"{record['paragraph_id']}: {actual!r}"
                )
            if span.text != entity["text"]:
                raise ValueError(
                    f"spaCy span text mismatch in {record['document_id']}/"
                    f"{record['paragraph_id']}: {span.text!r} != {entity['text']!r}"
                )
            span._.fine_type = str(entity["fine_type"])
            span._.concept_id = str(entity["concept_id"])
            span._.annotation_source = str(entity.get("source") or "adjudicated_silver")
            span._.annotation_quality = str(record["annotation_quality"])
            spans.append(span)
            gliner_entities.append([span.start, span.end - 1, label_map[broad_type]])
            width = span.end - span.start
            maximum_span_tokens = max(maximum_span_tokens, width)
            spans_over_12_tokens += int(width > 12)
            total_entities += 1
            label_counts[broad_type] += 1
            fine_counts[str(entity["fine_type"])] += 1

        doc.spans[span_key] = spans
        doc.user_data.update(
            {
                "dataset_version": record["dataset_version"],
                "disease_id": record["disease_id"],
                "document_id": record["document_id"],
                "paragraph_id": record["paragraph_id"],
                "paragraph_start_char": record["paragraph_start_char"],
                "source_path": record["source_path"],
                "split": split,
                "annotation_quality": record["annotation_quality"],
                "span_key": span_key,
            }
        )
        doc_bin.add(doc)
        gliner_records.append(
            {
                "tokenized_text": [token.text for token in doc],
                # GLiNER uses inclusive word-level start/end indices.
                "ner": gliner_entities,
            }
        )
        record_manifest.append(
            {
                "record_index": record_index,
                "split": split,
                "document_id": record["document_id"],
                "paragraph_id": record["paragraph_id"],
                "text": text,
                "token_offsets": [[token.idx, token.idx + len(token)] for token in doc],
                "entity_count": len(spans),
            }
        )
        for left, right in partial_overlap_pairs(entities):
            partial_overlap_audit.append(
                {
                    "split": split,
                    "document_id": record["document_id"],
                    "paragraph_id": record["paragraph_id"],
                    "left": left,
                    "right": right,
                    "reason": "crossing_partial_overlap_not_strict_nesting",
                }
            )

    spacy_path = spacy_dir / f"{split}.spacy"
    doc_bin.to_disk(spacy_path)
    # Current GLiNER training examples use a JSON list with tokenized_text and
    # inclusive word-level ner triples. JSONL is also retained for inspection.
    gliner_json = gliner_dir / f"{split}.json"
    gliner_json.write_text(
        json.dumps(gliner_records, ensure_ascii=False, separators=(",", ":")) + "\n",
        encoding="utf-8",
    )
    write_jsonl(gliner_dir / f"{split}.jsonl", gliner_records)
    write_jsonl(audit_dir / f"{split}_record_manifest.jsonl", record_manifest)
    write_jsonl(audit_dir / f"{split}_partial_overlaps.jsonl", partial_overlap_audit)
    return {
        "paragraphs": len(records),
        "documents": len({record["document_id"] for record in records}),
        "zero_entity_paragraphs": sum(not record["entities"] for record in records),
        "entities": total_entities,
        "maximum_span_tokens": maximum_span_tokens,
        "spans_over_12_tokens": spans_over_12_tokens,
        "crossing_partial_overlap_pairs": len(partial_overlap_audit),
        "broad_type_counts": dict(sorted(label_counts.items())),
        "fine_type_counts": dict(sorted(fine_counts.items())),
        "spacy_docbin": str(spacy_path),
        "gliner_json": str(gliner_json),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--gliner-label-map", type=Path, required=True)
    parser.add_argument("--span-key", default=DEFAULT_SPAN_KEY)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    dataset_dir = args.dataset_dir.resolve()
    output_dir = args.output_dir.resolve()
    label_map_path = args.gliner_label_map.resolve()
    if not dataset_dir.is_dir():
        raise SystemExit(f"Dataset directory not found: {dataset_dir}")
    if not label_map_path.is_file():
        raise SystemExit(f"GLiNER label map not found: {label_map_path}")
    if not args.span_key.strip():
        raise SystemExit("--span-key cannot be empty")

    label_map, label_payload = load_label_map(label_map_path)
    ensure_extensions()
    nlp = spacy.blank("en")
    configure_biomedical_tokenizer(nlp)
    spacy_dir = output_dir / "spacy"
    gliner_dir = output_dir / "gliner"
    audit_dir = output_dir / "audit"
    for directory in (spacy_dir, gliner_dir, audit_dir):
        directory.mkdir(parents=True, exist_ok=True)

    summaries: dict[str, Any] = {}
    seen_documents: dict[str, str] = {}
    split_records: dict[str, list[dict[str, Any]]] = {}
    for split in SPLITS:
        source = dataset_dir / f"{split}.jsonl"
        if not source.is_file():
            raise SystemExit(f"Canonical split not found: {source}")
        records = read_jsonl(source)
        split_records[split] = records
        for record in records:
            document_id = str(record["document_id"])
            prior = seen_documents.setdefault(document_id, split)
            if prior != split:
                raise ValueError(
                    f"Document leakage: {document_id} occurs in both {prior} and {split}"
                )

    alignment_failures = token_alignment_failures(split_records, nlp)
    write_jsonl(audit_dir / "token_alignment_failures.jsonl", alignment_failures)
    if alignment_failures:
        raise SystemExit(
            f"Found {len(alignment_failures)} entity spans that are not exact spaCy "
            f"token spans. Inspect {audit_dir / 'token_alignment_failures.jsonl'}"
        )

    for split in SPLITS:
        records = split_records[split]
        summaries[split] = export_split(
            split=split,
            records=records,
            nlp=nlp,
            label_map=label_map,
            span_key=args.span_key.strip(),
            spacy_dir=spacy_dir,
            gliner_dir=gliner_dir,
            audit_dir=audit_dir,
        )

    summary = {
        "generated_at": utc_now(),
        "dataset_dir": str(dataset_dir),
        "output_dir": str(output_dir),
        "span_key": args.span_key.strip(),
        "spacy_annotation_attribute": f"doc.spans[{args.span_key.strip()!r}]",
        "gliner_index_semantics": "inclusive_word_token_indices",
        "gliner_minimum_version_for_zero_entity_training": "0.2.29",
        "gliner_label_map": str(label_map_path),
        "gliner_label_map_schema_version": label_payload.get("schema_version"),
        "label_map": dict(sorted(label_map.items())),
        "splits": summaries,
    }
    (output_dir / "export_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
