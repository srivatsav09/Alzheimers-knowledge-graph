#!/usr/bin/env python3
"""Run the relation student over NER-student predictions (end-to-end inference).

Input : JSONL from ``run_pubmedbert_student.py`` (paragraph records with ``predictions``:
        start_char, end_char, text, broad_type, score).
Output: one JSONL record per paragraph with ``entities`` (E1..En, NER score kept),
        ``sentences`` and ``relations`` (predicate, subject/object ids + offsets, relation
        ``score`` = student probability, evidence sentence). Paragraphs with no candidate pair
        are written with an empty relation list so the entity layer stays complete.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from prepare_relation_review_packets import build_paragraph, load_sentence_splitter
from train_relation_student import build_examples, create_model, predict_probabilities, read_jsonl


def scored_relations(
    examples: list[Any], probabilities: list[list[float]], labels: list[str], symmetric: set[str], threshold: float
) -> dict[str, list[dict[str, Any]]]:
    """At most one relation per unordered entity pair: the most probable label above threshold."""
    best: dict[tuple[str, frozenset[str]], dict[str, Any]] = {}
    for example, probs in zip(examples, probabilities):
        index = max(range(1, len(labels)), key=lambda i: probs[i])
        score = float(probs[index])
        if score < threshold:
            continue
        predicate = labels[index]
        subject, obj = example.subject_id, example.object_id
        if predicate in symmetric and int(subject[1:]) > int(obj[1:]):
            subject, obj = obj, subject
        key = (example.paragraph_id, frozenset((subject, obj)))
        if key not in best or score > best[key]["score"]:
            best[key] = {"sentence_id": example.sentence_id, "subject_id": subject, "object_id": obj,
                         "predicate": predicate, "score": round(score, 4)}
    output: dict[str, list[dict[str, Any]]] = {}
    for (paragraph_id, _), relation in best.items():
        output.setdefault(paragraph_id, []).append(relation)
    return output


def main() -> None:
    import torch
    from transformers import AutoTokenizer

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--ner-predictions", type=Path, required=True)
    parser.add_argument("--model-dir", type=Path, required=True, help="Relation student model-best")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--threshold", type=float, default=0.4, help="Frozen on dev (v1: 0.4)")
    parser.add_argument("--schema", type=Path, default=Path(__file__).with_name("relation_schema.json"))
    parser.add_argument("--spacy-model", default="en_core_web_sm")
    parser.add_argument("--eval-batch-size", type=int, default=128)
    parser.add_argument("--chunk-paragraphs", type=int, default=2000, help="Paragraphs per inference chunk")
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    device = torch.device(args.device if args.device != "cuda" or torch.cuda.is_available() else "cpu")
    schema = json.loads(args.schema.read_text(encoding="utf-8"))
    symmetric = {name for name, spec in schema["predicates"].items() if spec.get("symmetric")}
    config = json.loads((args.model_dir / "relation_config.json").read_text(encoding="utf-8"))
    labels = config["labels"]
    frozen = config.get("encoder_mode") == "frozen_shared_with_ner_student"
    encoder_dir = Path(config["encoder_dir"]) if frozen else args.model_dir / "encoder"
    tokenizer_dir = encoder_dir.parent / "tokenizer" if frozen else args.model_dir / "tokenizer"
    if not tokenizer_dir.exists():
        tokenizer_dir = encoder_dir
    tokenizer = AutoTokenizer.from_pretrained(str(tokenizer_dir), use_fast=True)
    model = create_model(str(encoder_dir), len(labels), freeze_encoder=frozen)
    model.head.load_state_dict(torch.load(args.model_dir / "relation_head.pt", map_location="cpu", weights_only=True))
    model.to(device).eval()
    run_args = SimpleNamespace(eval_batch_size=args.eval_batch_size, max_length=int(config["max_length"]))
    nlp = load_sentence_splitter(args.spacy_model)

    stats = Counter()
    records = read_jsonl(args.ner_predictions)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8", newline="\n") as stream:
        for start in range(0, len(records), args.chunk_paragraphs):
            chunk = records[start : start + args.chunk_paragraphs]
            built: list[tuple[dict[str, Any], dict[str, Any] | None]] = []
            for record in chunk:
                ner = record.get("predictions") or []
                stats["ner_entities"] += len(ner)
                paragraph = build_paragraph({**record, "entities": ner}, nlp, schema, stats)
                built.append((record, paragraph))
            paragraphs = [p for _, p in built if p is not None]
            examples = build_examples(paragraphs, schema, labels, with_labels=False, stats=stats)
            probabilities = predict_probabilities(model, tokenizer, examples, run_args, device)
            relations = scored_relations(examples, probabilities, labels, symmetric, args.threshold)
            for record, paragraph in built:
                ner_scores = {(int(e["start_char"]), int(e["end_char"]), e["broad_type"]): e.get("score")
                              for e in record.get("predictions") or []}
                if paragraph is None:
                    entities = [dict(e, entity_id=f"E{i}") for i, e in enumerate(sorted(
                        record.get("predictions") or [], key=lambda e: (e["start_char"], -e["end_char"], e["broad_type"])), 1)]
                    sentences: list[dict[str, Any]] = []
                    paragraph_relations: list[dict[str, Any]] = []
                else:
                    entities = [dict(e, score=ner_scores.get((e["start_char"], e["end_char"], e["broad_type"])))
                                for e in paragraph["entities"]]
                    sentences = paragraph["sentences"]
                    by_id = {e["entity_id"]: e for e in entities}
                    by_sentence = {s["sentence_id"]: s for s in sentences}
                    paragraph_relations = []
                    for relation in sorted(relations.get(record["paragraph_id"], []),
                                           key=lambda r: (int(r["subject_id"][1:]), int(r["object_id"][1:]))):
                        subject, obj = by_id[relation["subject_id"]], by_id[relation["object_id"]]
                        paragraph_relations.append({
                            **relation,
                            "subject": {k: subject[k] for k in ("start_char", "end_char", "text", "broad_type")},
                            "object": {k: obj[k] for k in ("start_char", "end_char", "text", "broad_type")},
                            "evidence": by_sentence[relation["sentence_id"]]["text"],
                        })
                stats["paragraphs"] += 1
                stats["relations"] += len(paragraph_relations)
                stream.write(json.dumps({
                    "document_id": record["document_id"],
                    "paragraph_id": record["paragraph_id"],
                    "text": record["text"],
                    "entities": entities,
                    "sentences": sentences,
                    "relations": paragraph_relations,
                    "relation_model": str(args.model_dir),
                    "relation_threshold": args.threshold,
                }, ensure_ascii=False) + "\n")
            print(f"[{min(start + args.chunk_paragraphs, len(records))}/{len(records)}] relations={stats['relations']}", flush=True)
    summary = {"input": str(args.ner_predictions), "output": str(args.output), "threshold": args.threshold,
               **{k: stats[k] for k in ("paragraphs", "ner_entities", "relations", "examples", "candidate_pairs")}}
    args.output.with_suffix(".summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
