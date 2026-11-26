#!/usr/bin/env python3
"""Second-pass check of LLM-teacher relations, one relation at a time (v1 label fix).

The v0 audit showed the relation student over-commits: it predicts specific predicates (causes,
located_in, used_to_diagnose, interacts_with, has_phenotype) where the sentence only supports an
association, or does not link the pair at all. The student copies its teacher, so this script asks
the LLM to re-check every teacher relation with the same rules the independent judge used:

  * judge only from the sentence;
  * pick the most specific predicate the sentence EXPLICITLY states;
  * only correlation/association wording -> associated_with;
  * methods text, measurement procedures, or no stated link between these two -> none.

Verdict none -> the relation is removed (the pair becomes a negative example). A different predicate
-> the relation is relabeled (original kept in ``teacher_predicate``). Run it on the RAW teacher
output, then run filter_teacher_relations.py on the result as before.

    python verify_teacher_relations.py --input qwen32b_v2_dev.jsonl --output qwen32b_v2_dev.verified.jsonl
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any

from run_relation_teacher import extract_json

SYSTEM_PROMPT = ("You are a strict biomedical fact checker. Judge only what the sentence explicitly states. "
                 "Answer with a single JSON object only.")

RULES = """Rules:
1. Use only the sentence. No outside knowledge.
2. Choose the MOST SPECIFIC predicate the sentence explicitly states between SUBJECT and OBJECT, in that direction.
3. If the sentence only says they are associated, correlated, linked, related or involved, answer "associated_with".
   A vaguer correct answer is better than a specific wrong one.
4. Answer "none" if: the sentence does not state a relation between these two entities (e.g. they are only listed
   together), it only describes study procedures (who was enrolled, how data were collected or analyzed),
   it is a question or aim, or the relation is between other entities.
5. "located_in" only if the sentence says the subject is found in / accumulates in the object.
   "used_to_diagnose" only if the test is used to diagnose, detect or stage the condition (not just to assess
   or measure people). "causes" only for explicit causal wording (causes, induces, leads to, results in).
   "interacts_with" only for physical binding or direct molecular interaction."""


def candidates(schema: dict[str, Any], subject_type: str, object_type: str) -> list[str]:
    names = [n for n, s in schema["predicates"].items()
             if n != "associated_with" and subject_type in s["subject_types"] and object_type in s["object_types"]]
    return names + ["associated_with", "none"]


def build_prompt(sentence: str, relation: dict[str, Any], schema: dict[str, Any]) -> tuple[str, list[str]]:
    subject, obj = relation["subject"], relation["object"]
    options = candidates(schema, subject["broad_type"], obj["broad_type"])
    definitions = "\n".join(f"- {n}: {schema['predicates'][n]['definition']}" for n in options if n in schema["predicates"])
    prompt = (
        f"Sentence: \"{sentence}\"\n\n"
        f"SUBJECT: \"{subject['text']}\" ({subject['broad_type']})\n"
        f"OBJECT: \"{obj['text']}\" ({obj['broad_type']})\n"
        f"Proposed relation: SUBJECT {relation['predicate']} OBJECT\n\n"
        f"Allowed answers (pick exactly one):\n{definitions}\n- none: no relation between SUBJECT and OBJECT is stated.\n\n"
        f"{RULES}\n\n"
        'Answer as JSON: {"verdict": "<one allowed answer>", "certainty": "asserted|hedged|hypothesized|negated", '
        '"reason": "<at most 12 words>"}'
    )
    return prompt, options


def apply_verdict(relation: dict[str, Any], answer: dict[str, Any] | None, options: list[str],
                  schema: dict[str, Any], stats: Counter) -> dict[str, Any] | None:
    """Return the relation to keep (possibly relabeled), or None to drop it."""
    verdict = str((answer or {}).get("verdict", "")).strip()
    if verdict not in options:
        stats["verdict_unparseable_kept_original"] += 1
        return relation
    certainty = str((answer or {}).get("certainty", "")).strip()
    if verdict == "none" or certainty == "negated":
        stats[f"dropped_{relation['predicate']}"] += 1
        return None
    kept = dict(relation, teacher_predicate=relation["predicate"], verifier_reason=str((answer or {}).get("reason", "")))
    if certainty in schema["certainty_values"]:
        kept["certainty"] = certainty
    if verdict == relation["predicate"]:
        stats[f"confirmed_{verdict}"] += 1
        return kept
    stats[f"relabeled_{relation['predicate']}_to_{verdict}"] += 1
    kept["predicate"] = verdict
    if schema["predicates"][verdict].get("symmetric") and int(kept["object_id"][1:]) < int(kept["subject_id"][1:]):
        kept["subject_id"], kept["object_id"] = kept["object_id"], kept["subject_id"]
        kept["subject"], kept["object"] = kept["object"], kept["subject"]
    return kept


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--input", type=Path, required=True, help="raw teacher JSONL (run_relation_teacher.py output)")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--schema", type=Path, default=Path(__file__).with_name("relation_schema.json"))
    parser.add_argument("--model", default="Qwen/Qwen2.5-32B-Instruct")
    parser.add_argument("--max-model-len", type=int, default=4096)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.90)
    parser.add_argument("--dry-run", action="store_true", help="write the prompts only")
    args = parser.parse_args()

    schema = json.loads(args.schema.read_text(encoding="utf-8"))
    records = [json.loads(line) for line in args.input.open(encoding="utf-8") if line.strip()]
    jobs: list[tuple[int, int, str, list[str]]] = []  # (record index, relation index, prompt, options)
    for ri, record in enumerate(records):
        sentences = {s["sentence_id"]: s["text"] for s in record.get("sentences") or []}
        for li, relation in enumerate(record.get("relations") or []):
            prompt, options = build_prompt(sentences.get(relation["sentence_id"], relation.get("evidence", "")),
                                           relation, schema)
            jobs.append((ri, li, prompt, options))
    print(f"{len(records)} paragraphs, {len(jobs)} relations to verify", flush=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.dry_run:
        with args.output.with_suffix(".prompts.jsonl").open("w", encoding="utf-8", newline="\n") as stream:
            for ri, li, prompt, _ in jobs:
                stream.write(json.dumps({"paragraph_id": records[ri]["paragraph_id"], "relation": li, "prompt": prompt},
                                        ensure_ascii=False) + "\n")
        return

    from vllm import LLM, SamplingParams

    llm = LLM(model=args.model, dtype="bfloat16", max_model_len=args.max_model_len,
              gpu_memory_utilization=args.gpu_memory_utilization, seed=675)
    sampling = SamplingParams(temperature=0.0, max_tokens=200, seed=675)
    outputs = llm.chat([[{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": prompt}]
                        for _, _, prompt, _ in jobs], sampling, use_tqdm=True)

    stats = Counter()
    verdicts: dict[tuple[int, int], dict[str, Any] | None] = {}
    for (ri, li, _, options), output in zip(jobs, outputs):
        relation = records[ri]["relations"][li]
        verdicts[(ri, li)] = apply_verdict(relation, extract_json(output.outputs[0].text), options, schema, stats)
    with args.output.open("w", encoding="utf-8", newline="\n") as stream:
        for ri, record in enumerate(records):
            kept, seen = [], set()
            for li in range(len(record.get("relations") or [])):
                relation = verdicts[(ri, li)]
                if relation is None:
                    continue
                k = (relation["sentence_id"], relation["subject_id"], relation["predicate"], relation["object_id"])
                if k in seen:
                    stats["duplicate_after_relabel"] += 1
                    continue
                seen.add(k)
                kept.append(relation)
            stats["relations_in"] += len(record.get("relations") or [])
            stats["relations_out"] += len(kept)
            stream.write(json.dumps(dict(record, relations=kept, verifier_model=args.model), ensure_ascii=False) + "\n")
    summary = {"input": str(args.input), "output": str(args.output), "model": args.model, **dict(sorted(stats.items()))}
    args.output.with_suffix(".summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
