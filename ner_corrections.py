#!/usr/bin/env python3
"""Teach the NER student from its own mistakes (error-driven span relabelling).

  select  From a release's relation_predictions.jsonl (entities + sentences + relations), pick
          predicted entity spans to check:
            graph       the span is an argument of a relation scored >= 0.7 (what the graph uses)
            lowconf     NER score just above the cutoff (< --lowconf-below)
            random      any other predicted span (keeps the sample honest)
          and write packets for GPT and Claude. The model's type is never shown: reviewers give the
          type themselves, so their labels are independent of it.
  merge   Keep spans both reviewers label identically and write sentence-level training records for
          train_pubmedbert_student.py. Each record has "labelled_spans_only": only its checked span
          (and, if the boundary was wrong, the corrected one) teaches the model; every other span of
          the sentence is left unknown instead of being treated as "not an entity".
          --holdout keeps a share of the papers (default 20%) out of training: ner_corrections.test.jsonl.
  score   Compare a NER model's predictions on those held-out sentences with the agreed labels.

    python ner_corrections.py select --predictions kg_release/v2_year2021/relation_predictions.jsonl \\
        --sections kg_release/v2_year2021/paragraph_sections.jsonl \\
        --exclude-documents-in alzheimers_ner_dataset_v1/dev.jsonl --output-dir ner_corrections_v1
    python ner_corrections.py merge --dir ner_corrections_v1 --gpt ner_corrections_v1/gpt --claude ner_corrections_v1/claude
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from relation_corrections import excluded_documents, load_answers, read_jsonl

SPLIT = {"graph": 0.5, "lowconf": 0.35, "random": 0.15}
NOT_ENTITY = "not_entity"

PROMPT = """# Entity checking packet `{packet_id}`

Each item is one sentence from a biomedical paper about Alzheimer's disease, with one span marked
**[[like this]]**. Decide whether the marked span is a real entity, and of which type.

## Rules

1. Answer with one type from the list below if the marked text names a specific thing of that type.
2. Answer `not_entity` if it is not: a generic word ("patients", "results", "levels", "studies"), a fragment
   ("suh", "gut microbiota-liver"), a whole phrase that is not a name ("drug concentration"), a citation,
   or a number/unit.
3. If it is a real entity but the boundaries are wrong (a word missing or extra), give the type and also
   `text`: the corrected span, copied exactly from the sentence. It must overlap the marked span.
   Keep the shortest complete name: "amyloid-beta plaques", not "the amyloid-beta plaques in the cortex".
4. Use only the sentence and the type definitions. Judge each item on its own; most are not obvious.

## Types

{types}

## Output

Return only JSON, with exactly one answer per item ({count} items), in order:

```json
{{"packet_id": "{packet_id}", "answers": [
  {{"id": "n0001", "label": "DRUG"}},
  {{"id": "n0002", "label": "not_entity"}},
  {{"id": "n0003", "label": "BIOMARKER_PATHOLOGY", "text": "amyloid-beta plaques"}}
]}}
```

## Items
"""


def load_types(path: Path) -> dict[str, str]:
    return dict(json.loads(path.read_text(encoding="utf-8"))["labels"])


def cmd_select(args: argparse.Namespace) -> None:
    rng = random.Random(args.seed)
    excluded = excluded_documents(args.exclude_documents_in)
    skip = set()
    if args.sections:
        skip = {r["paragraph_id"] for r in read_jsonl(args.sections) if r.get("section_kind") in ("methods", "excluded")}
    types = load_types(args.label_map)
    pools: dict[str, list[dict]] = defaultdict(list)
    stats: Counter[str] = Counter()
    for record in read_jsonl(args.predictions):
        stats["paragraphs"] += 1
        if str(record["document_id"]).upper() in excluded or record["paragraph_id"] in skip:
            stats["paragraphs_skipped"] += 1
            continue
        in_graph = {r[k] for r in record.get("relations") or [] if float(r["score"]) >= 0.7 for k in ("subject_id", "object_id")}
        entities = {e["entity_id"]: e for e in record.get("entities") or []}
        for sentence in record.get("sentences") or []:
            text, base = sentence["text"], sentence["start_char"]
            if not 40 <= len(text) <= args.max_chars:
                continue
            for entity_id in sentence.get("entity_ids") or []:
                e = entities.get(entity_id)
                if not e or e["broad_type"] not in types or text[e["start_char"] - base:e["end_char"] - base] != e["text"]:
                    continue
                stratum = ("graph" if entity_id in in_graph
                           else "lowconf" if float(e.get("score", 1.0)) < args.lowconf_below else "random")
                pools[stratum].append({
                    "stratum": stratum, "document_id": record["document_id"], "paragraph_id": record["paragraph_id"],
                    "sentence": {k: sentence[k] for k in ("sentence_id", "start_char", "end_char", "text")},
                    "span": {k: e[k] for k in ("entity_id", "start_char", "end_char", "text", "broad_type")},
                    "score": float(e.get("score", 1.0))})
    # At most one item per sentence and two per paper; graph items spread over the model's types.
    chosen: list[dict] = []
    used_sentences: set[str] = set()
    per_document: Counter[str] = Counter()
    for stratum, fraction in SPLIT.items():
        target, taken = round(args.size * fraction), 0
        by_type: dict[str, list[dict]] = defaultdict(list)
        for item in pools[stratum]:
            by_type[item["span"]["broad_type"]].append(item)
        for items in by_type.values():
            rng.shuffle(items)
        groups = sorted(by_type)
        while taken < target and groups:
            for g in list(groups):
                while by_type[g]:
                    item = by_type[g].pop()
                    key = " ".join(item["sentence"]["text"].lower().split())
                    if key in used_sentences or per_document[item["document_id"]] >= 2:
                        continue
                    used_sentences.add(key)
                    per_document[item["document_id"]] += 1
                    chosen.append(item)
                    taken += 1
                    break
                if not by_type[g]:
                    groups.remove(g)
                if taken >= target:
                    break
        stats[f"selected_{stratum}"] = taken
        stats[f"pool_{stratum}"] = len(pools[stratum])

    rng.shuffle(chosen)
    packets = args.output_dir / "packets"
    packets.mkdir(parents=True, exist_ok=True)
    for name in ("gpt", "claude"):
        (args.output_dir / name).mkdir(exist_ok=True)
    with (args.output_dir / "key.jsonl").open("w", encoding="utf-8", newline="\n") as key:
        for n, item in enumerate(chosen, 1):
            item["id"] = f"n{n:04d}"
            key.write(json.dumps(item, ensure_ascii=False) + "\n")
    type_lines = "\n".join(f"- `{name}`: {description}" for name, description in types.items())
    for number, start in enumerate(range(0, len(chosen), args.per_packet), 1):
        batch = chosen[start:start + args.per_packet]
        packet_id = f"ner_{number:02d}"
        lines = [PROMPT.format(packet_id=packet_id, types=type_lines, count=len(batch))]
        for item in batch:
            s, e = item["sentence"], item["span"]
            a, b = e["start_char"] - s["start_char"], e["end_char"] - s["start_char"]
            marked = s["text"][:a] + "[[" + s["text"][a:b] + "]]" + s["text"][b:]
            lines.append(f"### {item['id']}\n{' '.join(marked.split())}\n")
        (packets / f"{packet_id}.md").write_text("\n".join(lines), encoding="utf-8")
    stats["selected"] = len(chosen)
    stats["packets"] = -(-len(chosen) // args.per_packet)
    stats["excluded_documents"] = len(excluded)
    (args.output_dir / "select_summary.json").write_text(json.dumps(stats, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(stats, indent=2))


def normalise(answer: dict[str, Any], item: dict[str, Any], types: dict[str, str]) -> tuple[str, int, int] | None:
    """(label, start, end) in sentence offsets; None if the answer is unusable."""
    label = str(answer.get("label", "")).strip()
    if label != NOT_ENTITY and label not in types:
        return None
    s, e = item["sentence"], item["span"]
    start, end = e["start_char"] - s["start_char"], e["end_char"] - s["start_char"]
    if label == NOT_ENTITY:
        return label, start, end
    corrected = " ".join(str(answer.get("text") or "").split())
    if not corrected or corrected == e["text"]:
        return label, start, end
    # The corrected text must occur in the sentence overlapping the marked span; take the nearest occurrence.
    text, best, at = s["text"], None, s["text"].find(corrected)
    while at != -1:
        if at < end and at + len(corrected) > start and (best is None or abs(at - start) < abs(best - start)):
            best = at
        at = text.find(corrected, at + 1)
    return None if best is None else (label, best, best + len(corrected))


def held_out_document(document_id: str, share: float) -> bool:
    """Stable per-paper split: a paper is always on the same side."""
    return int(hashlib.sha1(str(document_id).upper().encode()).hexdigest()[:8], 16) / 0xFFFFFFFF < share


def score_test(test: list[dict[str, Any]], predicted: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """Compare NER predictions on the held-out sentences with the agreed labels, per verdict."""
    counts: dict[str, Counter[str]] = defaultdict(Counter)
    for record in test:
        spans = {(int(p["start_char"]), int(p["end_char"])): p["broad_type"]
                 for p in (predicted.get(record["paragraph_id"]) or {}).get("predictions") or []}
        c = counts[record["verdict"]]
        c["items"] += 1
        for negative in record["negative_spans"]:  # the original, wrong span
            c["wrong_span_still_predicted"] += (negative["start_char"], negative["end_char"]) in spans
        for entity in record["entities"]:
            c["right_span_and_type_predicted"] += spans.get((entity["start_char"], entity["end_char"])) == entity["broad_type"]
    report: dict[str, Any] = {}
    for verdict, c in sorted(counts.items()):
        row: dict[str, Any] = {"items": c["items"]}
        if verdict != "model was right" and verdict != "wrong type":
            row["wrong_span_still_predicted"] = round(c["wrong_span_still_predicted"] / c["items"], 3)
        if verdict != "not an entity":
            row["right_span_and_type_predicted"] = round(c["right_span_and_type_predicted"] / c["items"], 3)
        report[verdict] = row
    return report


def cmd_score(args: argparse.Namespace) -> None:
    test = read_jsonl(args.test)
    predicted = {r["paragraph_id"]: r for r in read_jsonl(args.predictions)}
    print(json.dumps(score_test(test, predicted), indent=2))


def cmd_merge(args: argparse.Namespace) -> None:
    types = load_types(args.label_map)
    items = {item["id"]: item for item in read_jsonl(args.dir / "key.jsonl")}
    reviews = {"gpt": load_answers(args.gpt), "claude": load_answers(args.claude)}
    if reviews["gpt"] == reviews["claude"]:
        raise SystemExit("The GPT and Claude answers are identical: one set was probably saved into both folders.")
    for name, answers in reviews.items():
        missing = sorted(set(items) - set(answers))
        print(f"{name}: {len(set(items) & set(answers))}/{len(items)} answered" + (f"; missing {missing[0]}..{missing[-1]}" if missing else ""))
    stats: Counter[str] = Counter()
    outcome: dict[str, Counter[str]] = defaultdict(Counter)
    output, test_output = args.dir / "ner_corrections.train.jsonl", args.dir / "ner_corrections.test.jsonl"
    with output.open("w", encoding="utf-8", newline="\n") as train_sink, \
            test_output.open("w", encoding="utf-8", newline="\n") as test_sink:
        for item_id, item in items.items():
            if not all(item_id in answers for answers in reviews.values()):
                stats["not_answered_by_both"] += 1
                continue
            labels = [normalise(answers[item_id], item, types) for answers in reviews.values()]
            if None in labels:
                stats["invalid_answer"] += 1
                continue
            if labels[0] != labels[1]:
                stats["disagree"] += 1
                continue
            stats["agree"] += 1
            label, start, end = labels[0]
            s, e = item["sentence"], item["span"]
            old = (e["start_char"] - s["start_char"], e["end_char"] - s["start_char"])
            if label == NOT_ENTITY:
                verdict = "not an entity"
            elif (start, end) != old:
                verdict = "wrong boundaries"
            elif label != e["broad_type"]:
                verdict = "wrong type"
            else:
                verdict = "model was right"
            split = "test" if held_out_document(item["document_id"], args.holdout) else "train"
            outcome[f"{split}: {item['stratum']}"][verdict] += 1
            stats[f"{split}_records"] += 1
            stats[verdict] += 1
            entities = [] if label == NOT_ENTITY else [
                {"start_char": start, "end_char": end, "text": s["text"][start:end], "broad_type": label,
                 "annotation_quality": "dual_llm_agreed_correction", "source": "ner_correction"}]
            negatives = [] if (label != NOT_ENTITY and (start, end) == old) else [{"start_char": old[0], "end_char": old[1]}]
            (test_sink if split == "test" else train_sink).write(json.dumps({
                "document_id": item["document_id"], "paragraph_id": f"{item['paragraph_id']}#{item_id}",
                "text": s["text"], "entities": entities, "negative_spans": negatives,
                "labelled_spans_only": True, "sample_weight": args.weight,
                "annotation_quality": "dual_llm_agreed_correction", "split": split, "verdict": verdict},
                ensure_ascii=False) + "\n")
    report = {**stats, "by_stratum": {k: dict(v) for k, v in sorted(outcome.items())},
              "output": str(output), "test_output": str(test_output)}
    (args.dir / "merge_summary.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    s = sub.add_parser("select")
    s.add_argument("--predictions", type=Path, required=True, help="relation_predictions.jsonl of a release")
    s.add_argument("--sections", type=Path, help="paragraph_sections.jsonl: skip Methods and reference paragraphs")
    s.add_argument("--exclude-documents-in", type=Path, action="append", default=[], help="JSONL or CSV; repeatable")
    s.add_argument("--output-dir", type=Path, required=True)
    s.add_argument("--size", type=int, default=2400)
    s.add_argument("--per-packet", type=int, default=120)
    s.add_argument("--max-chars", type=int, default=450, help="longest sentence to use")
    s.add_argument("--lowconf-below", type=float, default=0.9, help="NER score counted as low confidence")
    s.add_argument("--seed", type=int, default=675)
    m = sub.add_parser("merge")
    m.add_argument("--dir", type=Path, required=True, help="the select output folder")
    m.add_argument("--gpt", type=Path, required=True)
    m.add_argument("--claude", type=Path, required=True)
    m.add_argument("--weight", type=float, default=1.0, help="sample_weight of each correction record")
    m.add_argument("--holdout", type=float, default=0.2, help="share of papers kept out of training as a test set")
    c = sub.add_parser("score")
    c.add_argument("--test", type=Path, required=True, help="ner_corrections.test.jsonl")
    c.add_argument("--predictions", type=Path, required=True, help="run_pubmedbert_student.py output on that file")
    for p in (s, m):
        p.add_argument("--label-map", type=Path, default=Path(__file__).with_name("gliner_broad_label_map.json"))
    args = parser.parse_args()
    {"select": cmd_select, "merge": cmd_merge, "score": cmd_score}[args.command](args)


if __name__ == "__main__":
    main()
