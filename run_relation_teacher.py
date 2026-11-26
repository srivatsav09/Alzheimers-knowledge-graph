#!/usr/bin/env python3
"""Label sentence-level relations with a local open LLM (Qwen via vLLM).

The teacher receives the same guidelines, predicate table, and entity listing
as the Claude/GPT review packets, one paragraph per prompt. Its JSON answer is
validated against ``relation_schema.json`` and converted back to character
offsets so it can train the student's relation head.

The GPT/Claude dev/test labels are NEVER given to the teacher; they are only
used afterwards to score it.
"""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from pathlib import Path
from typing import Any

from prepare_relation_review_packets import (
    build_paragraph,
    load_sentence_splitter,
    read_jsonl,
    render_packet,
)

SYSTEM_PROMPT = (
    "You are a careful biomedical relation annotator. "
    "Follow the guidelines exactly and answer with a single JSON object only."
)


def extract_json(text: str) -> dict[str, Any] | None:
    """Return the first top-level JSON object in a model reply, if any."""
    text = re.sub(r"```(?:json)?", "", text)
    start = text.find("{")
    while start != -1:
        depth = 0
        in_string = False
        escaped = False
        for index in range(start, len(text)):
            char = text[index]
            if in_string:
                if escaped:
                    escaped = False
                elif char == "\\":
                    escaped = True
                elif char == '"':
                    in_string = False
                continue
            if char == '"':
                in_string = True
            elif char == "{":
                depth += 1
            elif char == "}":
                depth -= 1
                if depth == 0:
                    try:
                        value = json.loads(text[start : index + 1])
                    except json.JSONDecodeError:
                        break
                    return value if isinstance(value, dict) else None
        start = text.find("{", start + 1)
    return None


def validate_relations(
    paragraph: dict[str, Any], answer: dict[str, Any] | None, schema: dict[str, Any], stats: Counter
) -> list[dict[str, Any]]:
    """Keep only well-formed, schema-consistent relations; count every rejection reason."""
    if answer is None:
        stats["unparseable_answers"] += 1
        return []
    entities = {entity["entity_id"]: entity for entity in paragraph["entities"]}
    sentence_entities = {
        sentence["sentence_id"]: set(sentence["entity_ids"]) for sentence in paragraph["sentences"]
    }
    predicates = schema["predicates"]
    kept: list[dict[str, Any]] = []
    seen: set[tuple[str, str, str]] = set()
    for relation in answer.get("relations") or []:
        stats["raw_relations"] += 1
        if not isinstance(relation, dict):
            stats["rejected_not_object"] += 1
            continue
        if str(relation.get("paragraph_id", paragraph["paragraph_id"])) != paragraph["paragraph_id"]:
            stats["rejected_wrong_paragraph"] += 1
            continue
        subject_id, object_id = str(relation.get("subject")), str(relation.get("object"))
        predicate = str(relation.get("predicate"))
        sentence_id = str(relation.get("sentence_id"))
        if predicate not in predicates:
            stats["rejected_unknown_predicate"] += 1
            continue
        if subject_id not in entities or object_id not in entities or subject_id == object_id:
            stats["rejected_unknown_entity"] += 1
            continue
        allowed = sentence_entities.get(sentence_id)
        if allowed is None:
            # Recover the sentence when the model named it wrongly but both entities share one.
            matches = [sid for sid, ids in sentence_entities.items() if {subject_id, object_id} <= ids]
            if not matches:
                stats["rejected_cross_sentence"] += 1
                continue
            sentence_id, allowed = matches[0], sentence_entities[matches[0]]
        if not {subject_id, object_id} <= allowed:
            stats["rejected_cross_sentence"] += 1
            continue
        subject, object_ = entities[subject_id], entities[object_id]
        spec = predicates[predicate]
        if spec.get("symmetric") and int(object_id[1:]) < int(subject_id[1:]):
            subject_id, object_id, subject, object_ = object_id, subject_id, object_, subject
        types_ok = subject["broad_type"] in spec["subject_types"] and object_["broad_type"] in spec["object_types"]
        if not types_ok and spec.get("symmetric"):
            types_ok = (
                object_["broad_type"] in spec["subject_types"] and subject["broad_type"] in spec["object_types"]
            )
        if not types_ok:
            stats["rejected_type_constraint"] += 1
            continue
        nested = (
            subject["start_char"] <= object_["start_char"] and object_["end_char"] <= subject["end_char"]
        ) or (object_["start_char"] <= subject["start_char"] and subject["end_char"] <= object_["end_char"])
        if nested:
            stats["rejected_nested_pair"] += 1
            continue
        polarity = str(relation.get("polarity") or "positive")
        certainty = str(relation.get("certainty") or "asserted")
        if polarity not in schema["polarity_values"] or certainty not in schema["certainty_values"]:
            stats["rejected_bad_qualifier"] += 1
            continue
        key = (subject_id, predicate, object_id)
        if key in seen:
            stats["duplicate_relations"] += 1
            continue
        seen.add(key)
        stats["kept_relations"] += 1
        kept.append(
            {
                "sentence_id": sentence_id,
                "subject_id": subject_id,
                "object_id": object_id,
                "subject": {k: subject[k] for k in ("start_char", "end_char", "text", "broad_type")},
                "object": {k: object_[k] for k in ("start_char", "end_char", "text", "broad_type")},
                "predicate": predicate,
                "polarity": polarity,
                "certainty": certainty,
                "evidence": str(relation.get("evidence") or ""),
            }
        )
    return kept


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input",
        type=Path,
        action="append",
        required=True,
        help="JSONL with text + entities (repeatable), e.g. silver dev.jsonl or student train.jsonl",
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--schema", type=Path, default=Path(__file__).with_name("relation_schema.json"))
    parser.add_argument(
        "--guidelines", type=Path, default=Path(__file__).with_name("RELATION_ANNOTATION_GUIDELINES_V1.md")
    )
    parser.add_argument("--model", default="Qwen/Qwen2.5-14B-Instruct")
    parser.add_argument("--max-model-len", type=int, default=16384)
    parser.add_argument("--max-new-tokens", type=int, default=2048)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.90)
    parser.add_argument("--spacy-model", default="en_core_web_sm")
    parser.add_argument(
        "--prompt-style",
        choices=["v1", "v2"],
        default="v1",
        help="v1 = guidelines + predicate table; v2 = v1 + worked examples + per-sentence allowed predicates",
    )
    parser.add_argument(
        "--fewshot",
        type=Path,
        default=Path(__file__).with_name("relation_fewshot_v1.json"),
        help="Worked examples (TRAIN split only) used by --prompt-style v2",
    )
    parser.add_argument("--limit", type=int, help="Only process the first N paragraphs (smoke test)")
    parser.add_argument("--dry-run", action="store_true", help="Write prompts only; do not load the LLM")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    schema = json.loads(args.schema.read_text(encoding="utf-8"))
    guidelines = args.guidelines.read_text(encoding="utf-8")
    nlp = load_sentence_splitter(args.spacy_model)

    build_stats = Counter()
    paragraphs: list[dict[str, Any]] = []
    empty_paragraphs: list[dict[str, Any]] = []
    for path in args.input:
        for record in read_jsonl(path):
            built = build_paragraph(record, nlp, schema, build_stats)
            if built is None:
                empty_paragraphs.append(record)
            else:
                built["source_file"] = str(path)
                paragraphs.append(built)
    if args.limit:
        paragraphs = paragraphs[: args.limit]

    fewshot = None
    if args.prompt_style == "v2":
        fewshot_data = json.loads(args.fewshot.read_text(encoding="utf-8"))
        fewshot = fewshot_data["examples"]
        example_ids = {example["source"].split(":")[2] for example in fewshot}
        overlap = example_ids & {p["paragraph_id"] for p in paragraphs}
        if overlap:
            # Being labelled with your own worked example as the answer key would inflate scores.
            print(f"WARNING: {len(overlap)} input paragraph(s) are few-shot examples: {sorted(overlap)}", flush=True)
    prompts = [
        render_packet(
            f"{p['document_id']}:{p['paragraph_id']}",
            [p],
            schema,
            guidelines,
            fewshot=fewshot,
            pair_hints=args.prompt_style == "v2",
        )
        for p in paragraphs
    ]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.dry_run:
        with args.output.with_suffix(".prompts.jsonl").open("w", encoding="utf-8", newline="\n") as stream:
            for paragraph, prompt in zip(paragraphs, prompts):
                stream.write(json.dumps({"paragraph_id": paragraph["paragraph_id"], "prompt": prompt}) + "\n")
        print(json.dumps({"paragraphs": len(paragraphs), "build_stats": dict(build_stats)}, indent=2))
        return

    from vllm import LLM, SamplingParams

    llm = LLM(
        model=args.model,
        dtype="bfloat16",
        max_model_len=args.max_model_len,
        gpu_memory_utilization=args.gpu_memory_utilization,
        seed=675,
    )
    sampling = SamplingParams(temperature=0.0, max_tokens=args.max_new_tokens, seed=675)
    conversations = [
        [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": prompt}] for prompt in prompts
    ]
    outputs = llm.chat(conversations, sampling, use_tqdm=True)

    stats = Counter()
    with args.output.open("w", encoding="utf-8", newline="\n") as stream:
        for paragraph, output in zip(paragraphs, outputs):
            choice = output.outputs[0]
            raw = choice.text
            if choice.finish_reason == "length":
                stats["truncated_answers"] += 1
            answer = extract_json(raw)
            relations = validate_relations(paragraph, answer, schema, stats)
            stats["paragraphs"] += 1
            stream.write(
                json.dumps(
                    {
                        "document_id": paragraph["document_id"],
                        "paragraph_id": paragraph["paragraph_id"],
                        "source_file": paragraph["source_file"],
                        "text": paragraph["text"],
                        "entities": paragraph["entities"],
                        "sentences": paragraph["sentences"],
                        "relations": relations,
                        "teacher_model": args.model,
                        "schema_version": schema["schema_version"],
                        "parse_ok": answer is not None,
                        "raw_output": raw,
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )
        # Paragraphs with no candidate pair have no relations by construction.
        for record in empty_paragraphs:
            stats["paragraphs_without_candidates"] += 1
            stream.write(
                json.dumps(
                    {
                        "document_id": record["document_id"],
                        "paragraph_id": record["paragraph_id"],
                        "text": record["text"],
                        "entities": record.get("entities") or [],
                        "sentences": [],
                        "relations": [],
                        "teacher_model": args.model,
                        "schema_version": schema["schema_version"],
                        "parse_ok": True,
                        "raw_output": "",
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )
    summary = {
        "model": args.model,
        "prompt_style": args.prompt_style,
        "inputs":[str(path) for path in args.input],
        "output": str(args.output),
        "build_stats": dict(build_stats),
        "teacher_stats": dict(stats),
    }
    args.output.with_suffix(".summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
