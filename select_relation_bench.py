#!/usr/bin/env python3
"""Pick random paragraphs from papers nothing was trained or judged on, for a larger relation test bench.

One paragraph per paper, from sections the graph uses, with at least one entity pair that could be related.
The entities are the NER student's own, so the bench measures relations the way the pipeline meets them.
Nothing is chosen by what the relation student predicts, so the bench does not favour it.

    python select_relation_bench.py --ner kg_release/v2_year2021/ner_predictions.jsonl \\
        --sections kg_release/v2_year2021/paragraph_sections.jsonl --size 150 \\
        --exclude-documents-in alzheimers_ner_dataset_v1/train.jsonl ... --output relation_bench/bench.jsonl
    python prepare_relation_review_packets.py --dataset-dir relation_bench --splits bench \\
        --paragraphs-per-packet 25 --output-dir relation_bench/packets
"""

from __future__ import annotations

import argparse
import json
import random
from collections import Counter
from pathlib import Path

from prepare_relation_review_packets import build_paragraph, load_sentence_splitter
from relation_corrections import excluded_documents, read_jsonl


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--ner", type=Path, required=True, help="run_pubmedbert_student.py output of a release")
    parser.add_argument("--sections", type=Path, required=True, help="paragraph_sections.jsonl of the release")
    parser.add_argument("--exclude-documents-in", type=Path, nargs="+", required=True)
    parser.add_argument("--size", type=int, default=150)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--schema", type=Path, default=Path(__file__).with_name("relation_schema.json"))
    parser.add_argument("--spacy-model", default="en_core_web_sm")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    rng, schema = random.Random(args.seed), json.loads(args.schema.read_text(encoding="utf-8"))
    excluded = excluded_documents(args.exclude_documents_in)
    skip = {r["paragraph_id"] for r in read_jsonl(args.sections) if r.get("section_kind") in ("methods", "excluded")}
    chosen, seen = {}, Counter()  # one uniformly random paragraph per paper
    for record in read_jsonl(args.ner):
        document = str(record["document_id"]).upper()
        if document in excluded or record["paragraph_id"] in skip or len(record.get("predictions") or []) < 2:
            continue
        seen[document] += 1
        if rng.randrange(seen[document]) == 0:
            chosen[document] = record
    order = sorted(chosen)
    rng.shuffle(order)
    nlp, kept = load_sentence_splitter(args.spacy_model), []
    for document in order:
        record = chosen[document]
        record = {"document_id": record["document_id"], "paragraph_id": record["paragraph_id"], "split": "bench",
                  "text": record["text"], "entities": record["predictions"]}
        if build_paragraph(record, nlp, schema, Counter()) is not None:
            kept.append(record)
        if len(kept) == args.size:
            break
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8", newline="\n") as stream:
        for record in kept:
            stream.write(json.dumps(record, ensure_ascii=False) + "\n")
    print(json.dumps({"excluded_papers": len(excluded), "eligible_papers": len(chosen), "selected_paragraphs": len(kept)}))


if __name__ == "__main__":
    main()
