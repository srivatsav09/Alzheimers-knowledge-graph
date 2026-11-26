#!/usr/bin/env python3
"""Build a validated, document-disjoint NER dataset from paragraph reviews.

The finalized paragraph-review CSVs are exhaustive: every valid entity in a
reviewed paragraph should be present, and an empty entity list is meaningful.
This script combines the independently adjudicated batches into one canonical
JSONL dataset and assigns whole source documents to train/dev/test splits.

The canonical output is model-neutral. Later exporters may create spaCy
``DocBin`` files or GLiNER training data without independently changing the
annotations or split membership.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable


FINAL_REVIEW_NAME = "final_adjudicated_review.csv"
REQUIRED_COLUMNS = {
    "paragraph_id",
    "document_id",
    "source_path",
    "paragraph_start_char",
    "paragraph_end_char",
    "paragraph_text",
    "review_status",
    "reviewed_entities_json",
    "reviewer",
    "review_notes",
}


@dataclass(frozen=True)
class SplitPlan:
    train: int
    dev: int
    test: int

    @property
    def total(self) -> int:
        return self.train + self.dev + self.test

    def as_dict(self) -> dict[str, int]:
        return {"train": self.train, "dev": self.dev, "test": self.test}


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def load_taxonomy(path: Path) -> tuple[dict[str, set[str]], dict[str, Any]]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    broad_types = payload.get("broad_types")
    if not isinstance(broad_types, dict) or not broad_types:
        raise ValueError("Taxonomy must contain a non-empty broad_types object")
    allowed: dict[str, set[str]] = {}
    for broad_type, definition in broad_types.items():
        fine_labels = definition.get("fine_labels") if isinstance(definition, dict) else None
        if not isinstance(fine_labels, list) or not fine_labels:
            raise ValueError(f"Taxonomy broad type {broad_type!r} has no fine_labels")
        allowed[str(broad_type)] = {str(label) for label in fine_labels}
    return allowed, payload


def discover_final_reviews(root: Path) -> list[Path]:
    paths = sorted(root.rglob(FINAL_REVIEW_NAME))
    if not paths:
        raise FileNotFoundError(f"No {FINAL_REVIEW_NAME} files found below {root}")
    return paths


def parse_int(value: str, field: str, context: str) -> int:
    try:
        result = int(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Invalid {field} for {context}: {value!r}") from exc
    return result


def normalize_entity(
    raw: object,
    *,
    text: str,
    paragraph_start: int,
    document_id: str,
    paragraph_id: str,
    allowed_types: dict[str, set[str]],
) -> dict[str, Any]:
    context = f"{document_id}/{paragraph_id}"
    if not isinstance(raw, dict):
        raise ValueError(f"Entity in {context} is not an object")
    required = {"text", "start_char", "end_char", "broad_type", "fine_type", "concept_id"}
    missing = sorted(required - set(raw))
    if missing:
        raise ValueError(f"Entity in {context} is missing: {', '.join(missing)}")

    start = parse_int(str(raw["start_char"]), "entity start_char", context)
    end = parse_int(str(raw["end_char"]), "entity end_char", context)
    if start < 0 or end <= start or end > len(text):
        raise ValueError(f"Invalid entity span [{start}, {end}) in {context}")
    surface = str(raw["text"])
    actual = text[start:end]
    if surface != actual:
        raise ValueError(
            f"Entity text mismatch in {context} at [{start}, {end}): "
            f"expected {surface!r}, found {actual!r}"
        )

    broad_type = str(raw["broad_type"]).strip()
    fine_type = str(raw["fine_type"]).strip()
    if broad_type not in allowed_types:
        raise ValueError(f"Unknown broad type {broad_type!r} in {context}")
    if fine_type not in allowed_types[broad_type]:
        raise ValueError(
            f"Fine type {fine_type!r} is not allowed under {broad_type!r} in {context}"
        )
    concept_id = str(raw["concept_id"]).strip()
    if not concept_id:
        raise ValueError(f"Empty concept_id in {context}")

    return {
        "text": surface,
        "start_char": start,
        "end_char": end,
        "absolute_start_char": paragraph_start + start,
        "absolute_end_char": paragraph_start + end,
        "broad_type": broad_type,
        "fine_type": fine_type,
        "concept_id": concept_id,
        "source": str(raw.get("source") or "adjudicated_silver"),
    }


def load_paragraphs(
    review_paths: Iterable[Path],
    *,
    disease_id: str,
    dataset_version: str,
    allowed_types: dict[str, set[str]],
) -> list[dict[str, Any]]:
    paragraphs: list[dict[str, Any]] = []
    seen_paragraphs: set[str] = set()

    for review_path in review_paths:
        with review_path.open(encoding="utf-8-sig", newline="") as stream:
            reader = csv.DictReader(stream)
            missing_columns = sorted(REQUIRED_COLUMNS - set(reader.fieldnames or []))
            if missing_columns:
                raise ValueError(
                    f"{review_path} is missing columns: {', '.join(missing_columns)}"
                )
            for row_number, row in enumerate(reader, 2):
                paragraph_id = row["paragraph_id"].strip()
                document_id = row["document_id"].strip()
                context = f"{review_path}:{row_number}"
                if not paragraph_id or not document_id:
                    raise ValueError(f"Missing paragraph_id or document_id at {context}")
                if paragraph_id in seen_paragraphs:
                    raise ValueError(f"Duplicate paragraph_id {paragraph_id!r}")
                seen_paragraphs.add(paragraph_id)
                if row["review_status"].strip().casefold() != "complete":
                    raise ValueError(f"Paragraph {paragraph_id} is not complete")

                paragraph_text = row["paragraph_text"]
                paragraph_start = parse_int(
                    row["paragraph_start_char"], "paragraph_start_char", paragraph_id
                )
                paragraph_end = parse_int(
                    row["paragraph_end_char"], "paragraph_end_char", paragraph_id
                )
                if paragraph_start < 0 or paragraph_end <= paragraph_start:
                    raise ValueError(f"Invalid paragraph offsets for {paragraph_id}")
                if paragraph_end - paragraph_start != len(paragraph_text):
                    raise ValueError(
                        f"Paragraph length/offset mismatch for {paragraph_id}: "
                        f"offset length={paragraph_end - paragraph_start}, "
                        f"text length={len(paragraph_text)}"
                    )
                try:
                    raw_entities = json.loads(row["reviewed_entities_json"])
                except json.JSONDecodeError as exc:
                    raise ValueError(f"Invalid reviewed_entities_json at {context}") from exc
                if not isinstance(raw_entities, list):
                    raise ValueError(f"reviewed_entities_json is not a list at {context}")

                entities = [
                    normalize_entity(
                        raw,
                        text=paragraph_text,
                        paragraph_start=paragraph_start,
                        document_id=document_id,
                        paragraph_id=paragraph_id,
                        allowed_types=allowed_types,
                    )
                    for raw in raw_entities
                ]
                unique_keys: set[tuple[Any, ...]] = set()
                for entity in entities:
                    key = (
                        entity["start_char"],
                        entity["end_char"],
                        entity["broad_type"],
                        entity["fine_type"],
                        entity["concept_id"],
                    )
                    if key in unique_keys:
                        raise ValueError(f"Duplicate entity annotation in {document_id}/{paragraph_id}: {key}")
                    unique_keys.add(key)
                entities.sort(
                    key=lambda item: (
                        item["start_char"],
                        item["end_char"],
                        item["broad_type"],
                        item["fine_type"],
                    )
                )
                paragraphs.append(
                    {
                        "dataset_version": dataset_version,
                        "disease_id": disease_id,
                        "document_id": document_id,
                        "paragraph_id": paragraph_id,
                        "source_path": row["source_path"],
                        "paragraph_start_char": paragraph_start,
                        "paragraph_end_char": paragraph_end,
                        "text": paragraph_text,
                        "entities": entities,
                        "annotation_quality": "dual_llm_policy_adjudicated_silver",
                        "reviewer": row["reviewer"],
                        "review_notes": row["review_notes"],
                        "source_adjudication_file": str(review_path.resolve()),
                    }
                )
    return sorted(paragraphs, key=lambda item: (item["document_id"], item["paragraph_id"]))


def document_statistics(paragraphs: Iterable[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    stats: dict[str, dict[str, Any]] = {}
    for paragraph in paragraphs:
        doc = stats.setdefault(
            paragraph["document_id"],
            {"paragraphs": 0, "entities": 0, "broad_types": Counter()},
        )
        doc["paragraphs"] += 1
        doc["entities"] += len(paragraph["entities"])
        doc["broad_types"].update(
            entity["broad_type"] for entity in paragraph["entities"]
        )
    return stats


def apply_dataset_corrections(
    paragraphs: list[dict[str, Any]],
    correction_path: Path | None,
    allowed_types: dict[str, set[str]],
) -> list[dict[str, Any]]:
    if correction_path is None:
        return []
    payload = json.loads(correction_path.read_text(encoding="utf-8"))
    corrections = payload.get("corrections")
    if not isinstance(corrections, list):
        raise ValueError("Dataset correction file must contain a corrections list")
    paragraph_index = {item["paragraph_id"]: item for item in paragraphs}
    applied: list[dict[str, Any]] = []
    for position, correction in enumerate(corrections, 1):
        if not isinstance(correction, dict) or correction.get("action") not in {
            "drop",
            "replace",
        }:
            raise ValueError(f"Unsupported dataset correction #{position}: {correction!r}")
        paragraph_id = str(correction.get("paragraph_id") or "")
        paragraph = paragraph_index.get(paragraph_id)
        if paragraph is None:
            raise ValueError(f"Correction #{position} references unknown paragraph {paragraph_id!r}")
        document_id = str(correction.get("document_id") or "")
        if paragraph["document_id"] != document_id:
            raise ValueError(
                f"Correction #{position} document mismatch: {document_id!r} != "
                f"{paragraph['document_id']!r}"
            )
        key = (
            int(correction["start_char"]),
            int(correction["end_char"]),
            str(correction["text"]),
        )
        matches = [
            entity
            for entity in paragraph["entities"]
            if (entity["start_char"], entity["end_char"], entity["text"]) == key
        ]
        if len(matches) != 1:
            raise ValueError(
                f"Correction #{position} expected one entity match in {document_id}/"
                f"{paragraph_id}; found {len(matches)}"
            )
        original_entity = matches[0]
        paragraph["entities"].remove(original_entity)
        replacement_entity = None
        if correction["action"] == "replace":
            replacement_start = int(correction["replacement_start_char"])
            replacement_end = int(correction["replacement_end_char"])
            replacement_text = str(correction["replacement_text"])
            actual = paragraph["text"][replacement_start:replacement_end]
            if actual != replacement_text:
                raise ValueError(
                    f"Correction #{position} replacement text mismatch: "
                    f"{replacement_text!r} != {actual!r}"
                )
            broad_type = str(correction["replacement_broad_type"])
            fine_type = str(correction["replacement_fine_type"])
            if broad_type not in allowed_types or fine_type not in allowed_types[broad_type]:
                raise ValueError(
                    f"Correction #{position} has invalid taxonomy pair "
                    f"{broad_type}/{fine_type}"
                )
            replacement_entity = {
                "text": replacement_text,
                "start_char": replacement_start,
                "end_char": replacement_end,
                "absolute_start_char": paragraph["paragraph_start_char"] + replacement_start,
                "absolute_end_char": paragraph["paragraph_start_char"] + replacement_end,
                "broad_type": broad_type,
                "fine_type": fine_type,
                "concept_id": str(correction["replacement_concept_id"]),
                "source": "post_adjudication_correction",
            }
            paragraph["entities"].append(replacement_entity)
            paragraph["entities"].sort(
                key=lambda item: (
                    item["start_char"],
                    item["end_char"],
                    item["broad_type"],
                    item["fine_type"],
                )
            )
        applied_record = {
            "correction_number": position,
            **correction,
            "removed_entity": original_entity,
            "replacement_entity": replacement_entity,
        }
        paragraph.setdefault("dataset_corrections", []).append(applied_record)
        applied.append(applied_record)
    return applied


def split_score(
    assignment: dict[str, str],
    stats: dict[str, dict[str, Any]],
    plan: SplitPlan,
) -> float:
    split_names = ("train", "dev", "test")
    targets = plan.as_dict()
    total_documents = plan.total
    global_paragraphs = sum(item["paragraphs"] for item in stats.values())
    global_entities = sum(item["entities"] for item in stats.values())
    global_types: Counter[str] = Counter()
    type_doc_frequency: Counter[str] = Counter()
    for item in stats.values():
        global_types.update(item["broad_types"])
        type_doc_frequency.update(item["broad_types"].keys())

    split_paragraphs: Counter[str] = Counter()
    split_entities: Counter[str] = Counter()
    split_types: dict[str, Counter[str]] = {name: Counter() for name in split_names}
    for document_id, split in assignment.items():
        split_paragraphs[split] += stats[document_id]["paragraphs"]
        split_entities[split] += stats[document_id]["entities"]
        split_types[split].update(stats[document_id]["broad_types"])

    score = 0.0
    for split in split_names:
        fraction = targets[split] / total_documents
        score += abs(split_paragraphs[split] - global_paragraphs * fraction) / max(
            global_paragraphs, 1
        )
        score += abs(split_entities[split] - global_entities * fraction) / max(
            global_entities, 1
        )
        for broad_type, total in global_types.items():
            score += abs(split_types[split][broad_type] - total * fraction) / max(total, 1)
            # Only penalize absence when the label occurs in enough independent
            # documents that coverage across all three splits is possible.
            if type_doc_frequency[broad_type] >= 3 and split_types[split][broad_type] == 0:
                score += 3.0
    return score


def choose_document_split(
    stats: dict[str, dict[str, Any]],
    *,
    plan: SplitPlan,
    seed: int,
    iterations: int,
) -> tuple[dict[str, str], float]:
    document_ids = sorted(stats)
    if len(document_ids) != plan.total:
        raise ValueError(
            f"Split requests {plan.total} documents, but dataset contains {len(document_ids)}"
        )
    if min(plan.train, plan.dev, plan.test) < 1:
        raise ValueError("Every split must contain at least one document")
    if iterations < 1:
        raise ValueError("--split-search-iterations must be at least 1")

    rng = random.Random(seed)
    best_assignment: dict[str, str] | None = None
    best_score = float("inf")
    for _ in range(iterations):
        shuffled = list(document_ids)
        rng.shuffle(shuffled)
        assignment: dict[str, str] = {}
        for document_id in shuffled[: plan.train]:
            assignment[document_id] = "train"
        for document_id in shuffled[plan.train : plan.train + plan.dev]:
            assignment[document_id] = "dev"
        for document_id in shuffled[plan.train + plan.dev :]:
            assignment[document_id] = "test"
        score = split_score(assignment, stats, plan)
        signature = tuple(sorted(assignment.items()))
        best_signature = tuple(sorted(best_assignment.items())) if best_assignment else None
        if score < best_score or (
            score == best_score and (best_signature is None or signature < best_signature)
        ):
            best_assignment = assignment
            best_score = score
    assert best_assignment is not None
    return best_assignment, best_score


def write_jsonl(path: Path, records: Iterable[dict[str, Any]]) -> str:
    digest = hashlib.sha256()
    with path.open("w", encoding="utf-8", newline="\n") as stream:
        for record in records:
            line = json.dumps(record, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
            stream.write(line + "\n")
            digest.update((line + "\n").encode("utf-8"))
    return digest.hexdigest()


def summarize_records(records: Iterable[dict[str, Any]]) -> dict[str, Any]:
    records = list(records)
    broad_types: Counter[str] = Counter()
    fine_types: Counter[str] = Counter()
    source_counts: Counter[str] = Counter()
    unresolved = 0
    nested_or_overlapping = 0
    entities = 0
    for paragraph in records:
        paragraph_entities = paragraph["entities"]
        entities += len(paragraph_entities)
        for entity in paragraph_entities:
            broad_types[entity["broad_type"]] += 1
            fine_types[entity["fine_type"]] += 1
            source_counts[entity["source"]] += 1
            unresolved += int(entity["concept_id"] == "UNRESOLVED")
        for index, left in enumerate(paragraph_entities):
            if any(
                left["start_char"] < right["end_char"]
                and right["start_char"] < left["end_char"]
                for right in paragraph_entities[index + 1 :]
            ):
                nested_or_overlapping += 1
    return {
        "paragraphs": len(records),
        "documents": len({record["document_id"] for record in records}),
        "zero_entity_paragraphs": sum(not record["entities"] for record in records),
        "entities": entities,
        "unresolved_concept_mentions": unresolved,
        "paragraphs_with_overlap": sum(
            any(
                left["start_char"] < right["end_char"]
                and right["start_char"] < left["end_char"]
                for index, left in enumerate(record["entities"])
                for right in record["entities"][index + 1 :]
            )
            for record in records
        ),
        "overlap_anchor_mentions": nested_or_overlapping,
        "broad_type_counts": dict(sorted(broad_types.items())),
        "fine_type_counts": dict(sorted(fine_types.items())),
        "annotation_source_counts": dict(sorted(source_counts.items())),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--adjudication-root", type=Path, required=True)
    parser.add_argument("--taxonomy", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--corrections",
        type=Path,
        help="Optional versioned post-adjudication correction JSON",
    )
    parser.add_argument("--disease-id", default="alzheimers")
    parser.add_argument("--dataset-version", default="alzheimers-silver-v1")
    parser.add_argument("--train-documents", type=int, default=13)
    parser.add_argument("--dev-documents", type=int, default=3)
    parser.add_argument("--test-documents", type=int, default=3)
    parser.add_argument("--seed", type=int, default=675)
    parser.add_argument("--split-search-iterations", type=int, default=25000)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    root = args.adjudication_root.resolve()
    taxonomy_path = args.taxonomy.resolve()
    corrections_path = args.corrections.resolve() if args.corrections else None
    output_dir = args.output_dir.resolve()
    if not root.is_dir():
        raise SystemExit(f"Adjudication root is not a directory: {root}")
    if not taxonomy_path.is_file():
        raise SystemExit(f"Taxonomy is not a file: {taxonomy_path}")
    if corrections_path is not None and not corrections_path.is_file():
        raise SystemExit(f"Corrections file is not a file: {corrections_path}")
    if not args.disease_id.strip() or not args.dataset_version.strip():
        raise SystemExit("--disease-id and --dataset-version cannot be empty")

    allowed_types, taxonomy = load_taxonomy(taxonomy_path)
    review_paths = discover_final_reviews(root)
    paragraphs = load_paragraphs(
        review_paths,
        disease_id=args.disease_id.strip(),
        dataset_version=args.dataset_version.strip(),
        allowed_types=allowed_types,
    )
    applied_corrections = apply_dataset_corrections(
        paragraphs, corrections_path, allowed_types
    )
    stats = document_statistics(paragraphs)
    plan = SplitPlan(args.train_documents, args.dev_documents, args.test_documents)
    assignment, balance_score = choose_document_split(
        stats,
        plan=plan,
        seed=args.seed,
        iterations=args.split_search_iterations,
    )
    for paragraph in paragraphs:
        paragraph["split"] = assignment[paragraph["document_id"]]

    output_dir.mkdir(parents=True, exist_ok=True)
    canonical_sha256 = write_jsonl(output_dir / "canonical_paragraphs.jsonl", paragraphs)
    split_summaries: dict[str, Any] = {}
    for split in ("train", "dev", "test"):
        split_records = [record for record in paragraphs if record["split"] == split]
        write_jsonl(output_dir / f"{split}.jsonl", split_records)
        split_summaries[split] = summarize_records(split_records)
        split_summaries[split]["document_ids"] = sorted(
            {record["document_id"] for record in split_records}
        )

    manifest = {
        "dataset_version": args.dataset_version.strip(),
        "disease_id": args.disease_id.strip(),
        "created_at": utc_now(),
        "seed": args.seed,
        "split_search_iterations": args.split_search_iterations,
        "split_balance_score": balance_score,
        "split_document_targets": plan.as_dict(),
        "document_assignments": dict(sorted(assignment.items())),
    }
    (output_dir / "split_manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )
    summary = {
        "dataset_version": args.dataset_version.strip(),
        "disease_id": args.disease_id.strip(),
        "created_at": utc_now(),
        "annotation_quality": "dual_llm_policy_adjudicated_silver",
        "warning": "Non-expert silver annotations; not biomedical-expert gold data.",
        "adjudication_root": str(root),
        "adjudication_files": [str(path.resolve()) for path in review_paths],
        "taxonomy": str(taxonomy_path),
        "corrections": str(corrections_path) if corrections_path else None,
        "applied_corrections": applied_corrections,
        "taxonomy_schema_version": taxonomy.get("schema_version"),
        "canonical_sha256": canonical_sha256,
        "overall": summarize_records(paragraphs),
        "splits": split_summaries,
    }
    (output_dir / "dataset_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
