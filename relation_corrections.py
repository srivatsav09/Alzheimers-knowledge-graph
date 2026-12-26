#!/usr/bin/env python3
"""Teach the relation student from its own mistakes (error-driven relabelling).

  select  From a release's relation_predictions.jsonl, pick entity pairs where the student struggles:
            accepted    score >= 0.7, weighted towards its weakest relations  -> fixes wrong relations
            borderline  0.1 <= score < 0.7                                    -> fixes both
            unpredicted no prediction, but the sentence has a relation cue    -> fixes missed relations
          and write self-contained packets for GPT and Claude. The student's own answer is never
          shown, so the labels are independent of it.
  merge   Keep the pairs both reviewers label identically and write them as training records for
          train_relation_student.py --reference-train. Each record holds only its one labelled pair,
          so nothing else in the paragraph is assumed to be "no relation".

Documents passed with --exclude-documents-in (train / dev / test, and the judged audit sample) are never
selected, so those stay usable for evaluation.

    python relation_corrections.py select --predictions kg_release/v2_year2021/relation_predictions.jsonl \\
        --sections kg_release/v2_year2021/paragraph_sections.jsonl \\
        --exclude-documents-in alzheimers_ner_dataset_v1/dev.jsonl --output-dir corrections_v1
    python relation_corrections.py merge --dir corrections_v1 --gpt corrections_v1/gpt --claude corrections_v1/claude
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

# Share of the "accepted" items per relation; judged precision on the v2 audit in the comment.
WEAK = {"used_to_diagnose": 5, "treats": 5,                         # 23%, 35%
        "interacts_with": 4, "increases_risk_of": 4,                # 47%, 53%
        "contributes_to": 3, "located_in": 3, "associated_with": 3}  # 59%, 66%, 65%; others 1
CUE = re.compile(r"\b(caus|induc|lead|result|contribut|associat|correlat|link|risk|protect|treat|improv|reduc|"
                 r"allevi|ameliorat|increas|decreas|bind|interact|mediat|regulat|predict|marker|diagnos|detect|"
                 r"characteri[sz]|express|accumulat|affect|impair|promot|inhibit)", re.IGNORECASE)
SPLIT = {"accepted": 0.4, "borderline": 0.4, "unpredicted": 0.2}

PROMPT = """# Relation labelling packet `{packet_id}`

Each item is one sentence from a biomedical paper with two entities marked **[A: ...]** and **[B: ...]**.
Decide which relation, if any, **this sentence states** between A and B.

## Rules

1. Use only the sentence. No background knowledge, even if you know the relation is true.
2. Choose only from the options listed under the item. Direction matters: "A treats B" is not "B treats A".
3. Choose the most specific option the sentence supports. `associated_with` is only for a stated link with no
   causal, risk or other specific wording.
4. Answer `none` if the sentence does not link A and B to each other: they are only listed together, the sentence
   describes methods, participants or study aims, it is a citation, or it denies the link ("was not associated
   with").
5. Answer `bad_entity` if A or B is not a real entity of the type shown (a fragment, typo or wrong type).
6. Most items are not obvious. Judge each one on its own; do not aim for any particular share of `none`.

## What the relations mean

{definitions}

## Output

Return only JSON, with exactly one answer per item ({count} items), in order:

```json
{{"packet_id": "{packet_id}", "answers": [
  {{"id": "c0001", "relation": "treats", "subject": "A"}},
  {{"id": "c0002", "relation": "none"}}
]}}
```

`subject` is the side the relation starts from (`A` or `B`); leave it out for `none` and `bad_entity`.

## Items
"""


def read_jsonl(path: Path):
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            if line.strip():
                yield json.loads(line)


def nested(a: dict[str, Any], b: dict[str, Any]) -> bool:
    return a["start_char"] < b["end_char"] and b["start_char"] < a["end_char"]


def options(schema: dict[str, Any], a: dict[str, Any], b: dict[str, Any]) -> list[str]:
    """Relations the type rules allow between A and B, in each direction."""
    out = []
    for name, spec in schema["predicates"].items():
        forward = a["broad_type"] in spec["subject_types"] and b["broad_type"] in spec["object_types"]
        backward = b["broad_type"] in spec["subject_types"] and a["broad_type"] in spec["object_types"]
        if spec.get("symmetric"):
            if forward or backward:
                out.append(f"A {name} B")
            continue
        out += [f"A {name} B"] if forward else []
        out += [f"B {name} A"] if backward else []
    return out


class Reservoir:
    """Uniform random sample of a stream."""

    def __init__(self, size: int, rng: random.Random):
        self.size, self.rng, self.seen, self.items = size, rng, 0, []

    def add(self, item: Any) -> None:
        self.seen += 1
        if len(self.items) < self.size:
            self.items.append(item)
        else:
            slot = self.rng.randrange(self.seen)
            if slot < self.size:
                self.items[slot] = item


def excluded_documents(paths: list[Path]) -> set[str]:
    out: set[str] = set()
    for path in paths:
        if path.suffix == ".csv":
            with path.open(encoding="utf-8-sig", newline="") as stream:
                out |= {row["document_id"].upper() for row in csv.DictReader(stream)}
        else:
            out |= {str(record["document_id"]).upper() for record in read_jsonl(path)}
    return out


def cmd_select(args: argparse.Namespace) -> None:
    schema = json.loads(args.schema.read_text(encoding="utf-8"))
    argument_types = set().union(*(set(s["subject_types"]) | set(s["object_types"]) for s in schema["predicates"].values()))
    argument_types -= set(schema.get("excluded_argument_types") or [])
    rng = random.Random(args.seed)
    excluded = excluded_documents(args.exclude_documents_in)
    skip = set()
    if args.sections:
        skip = {r["paragraph_id"] for r in read_jsonl(args.sections) if r.get("section_kind") in ("methods", "excluded")}

    pools: dict[tuple[str, str], Reservoir] = defaultdict(lambda: Reservoir(args.size, rng))
    stats: Counter[str] = Counter()

    def offer(stratum: str, group: str, record: dict, sentence: dict, x: dict, y: dict, model: dict | None) -> None:
        a, b = sorted((x, y), key=lambda e: e["start_char"])
        if nested(a, b) or a["text"].lower() == b["text"].lower():
            return
        base = sentence["start_char"]
        # Guard against any offset drift: the marked text must be exactly the entity.
        if any(sentence["text"][e["start_char"] - base:e["end_char"] - base] != e["text"] for e in (a, b)):
            stats["skipped_offset_mismatch"] += 1
            return
        if not options(schema, a, b):
            return
        keep = ("entity_id", "start_char", "end_char", "text", "broad_type")
        pools[(stratum, group)].add({
            "stratum": stratum, "document_id": record["document_id"], "paragraph_id": record["paragraph_id"],
            "sentence": {k: sentence[k] for k in ("sentence_id", "start_char", "end_char", "text")},
            "A": {k: a[k] for k in keep}, "B": {k: b[k] for k in keep}, "model": model})

    for record in read_jsonl(args.predictions):
        stats["paragraphs"] += 1
        if str(record["document_id"]).upper() in excluded:
            stats["paragraphs_in_excluded_documents"] += 1
            continue
        if record["paragraph_id"] in skip:
            stats["paragraphs_in_skipped_sections"] += 1
            continue
        entities = {e["entity_id"]: e for e in record.get("entities") or []}
        sentences = {s["sentence_id"]: s for s in record.get("sentences") or []}
        predicted = set()
        for relation in record.get("relations") or []:
            predicted.add(frozenset((relation["subject_id"], relation["object_id"])))
            sentence = sentences[relation["sentence_id"]]
            if not 40 <= len(sentence["text"]) <= args.max_chars:
                continue
            score = float(relation["score"])
            if score < 0.1:
                continue
            offer("accepted" if score >= 0.7 else "borderline", relation["predicate"], record, sentence,
                  entities[relation["subject_id"]], entities[relation["object_id"]],
                  {k: relation[k] for k in ("predicate", "subject_id", "object_id", "score")})
        for sentence in sentences.values():
            if not 40 <= len(sentence["text"]) <= args.max_chars or not CUE.search(sentence["text"]):
                continue
            ids = [i for i in sentence["entity_ids"] if i in entities and entities[i]["broad_type"] in argument_types]
            pairs = [(i, j) for n, i in enumerate(ids) for j in ids[n + 1:] if frozenset((i, j)) not in predicted
                     and not nested(entities[i], entities[j])
                     and abs(entities[i]["start_char"] - entities[j]["start_char"]) <= 120]
            if pairs:
                i, j = rng.choice(pairs)
                offer("unpredicted", "-", record, sentence, entities[i], entities[j], None)

    # Fill each stratum: weighted over relations, at most one item per sentence and two per paper.
    chosen: list[dict] = []
    used_sentences: set[str] = set()
    per_document: Counter[str] = Counter()
    for stratum, fraction in SPLIT.items():
        target = round(args.size * fraction)
        groups = sorted(g for s, g in pools if s == stratum)
        for g in groups:
            rng.shuffle(pools[(stratum, g)].items)
        weights = {g: (WEAK.get(g, 1) if stratum == "accepted" else 1) for g in groups}
        taken = 0
        while taken < target and groups:
            for g in list(groups):
                for _ in range(weights[g]):
                    items = pools[(stratum, g)].items
                    while items:
                        item = items.pop()
                        key = " ".join(item["sentence"]["text"].lower().split())
                        if key in used_sentences or per_document[item["document_id"]] >= 2:
                            continue
                        used_sentences.add(key)
                        per_document[item["document_id"]] += 1
                        chosen.append(item)
                        taken += 1
                        break
                    if not items or taken >= target:
                        break
                if not pools[(stratum, g)].items:
                    groups.remove(g)
                if taken >= target:
                    break
        stats[f"selected_{stratum}"] = taken

    rng.shuffle(chosen)
    packets = args.output_dir / "packets"
    packets.mkdir(parents=True, exist_ok=True)
    for name in ("gpt", "claude"):
        (args.output_dir / name).mkdir(exist_ok=True)
    definitions = "\n".join(f"- `{n}`: {s['definition'].split(' Use certainty=')[0]}" for n, s in schema["predicates"].items())
    with (args.output_dir / "key.jsonl").open("w", encoding="utf-8", newline="\n") as key:
        for n, item in enumerate(chosen, 1):
            item["id"] = f"c{n:04d}"
            key.write(json.dumps(item, ensure_ascii=False) + "\n")
    for number, start in enumerate(range(0, len(chosen), args.per_packet), 1):
        batch = chosen[start:start + args.per_packet]
        packet_id = f"corr_{number:02d}"
        lines = [PROMPT.format(packet_id=packet_id, definitions=definitions, count=len(batch))]
        for item in batch:
            sentence, a, b = item["sentence"], item["A"], item["B"]
            base, text = sentence["start_char"], sentence["text"]
            marked = (text[:a["start_char"] - base] + f"[A: {a['text']}]" + text[a["end_char"] - base:b["start_char"] - base]
                      + f"[B: {b['text']}]" + text[b["end_char"] - base:])
            lines.append(f"### {item['id']}\n{' '.join(marked.split())}\n"
                         f"A = {a['broad_type']}, B = {b['broad_type']}. Options: "
                         f"{'; '.join(options(schema, a, b))}; none; bad_entity\n")
        (packets / f"{packet_id}.md").write_text("\n".join(lines), encoding="utf-8")
    stats["selected"] = len(chosen)
    stats["packets"] = -(-len(chosen) // args.per_packet)
    stats["excluded_documents"] = len(excluded)
    (args.output_dir / "select_summary.json").write_text(json.dumps(stats, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(stats, indent=2))


def load_answers(directory: Path) -> dict[str, dict[str, Any]]:
    answers: dict[str, dict[str, Any]] = {}
    for path in sorted(p for p in directory.rglob("*") if p.suffix in (".json", ".txt", ".md")):
        text = path.read_text(encoding="utf-8-sig")
        try:
            payload = json.loads(text[text.index("{"):text.rindex("}") + 1])
        except ValueError as error:
            raise SystemExit(f"{path}: not valid JSON ({error}). Was the answer cut off?")
        for answer in payload.get("answers") or []:
            if answer["id"] in answers:
                raise SystemExit(f"{path}: {answer['id']} answered twice")
            answers[answer["id"]] = answer
    return answers


def normalise(answer: dict[str, Any], item: dict[str, Any], schema: dict[str, Any]) -> tuple[str, str] | None:
    """(relation, subject side), or None if the answer is not one of the item's options."""
    relation = str(answer.get("relation", "")).strip()
    swapped = str(answer.get("subject", "")).split()
    if relation.upper() in ("A", "B") and len(swapped) == 2 and swapped[1].upper() in ("A", "B"):
        # Seen from GPT: {"relation": "B", "subject": "causes A"} for "B causes A".
        relation, answer = swapped[0], {"subject": relation}
    if relation in ("none", "bad_entity"):
        return relation, ""
    side = "A" if schema["predicates"].get(relation, {}).get("symmetric") else str(answer.get("subject", "")).strip().upper()
    other = {"A": "B", "B": "A"}.get(side)
    return (relation, side) if f"{side} {relation} {other}" in options(schema, item["A"], item["B"]) else None


def cmd_merge(args: argparse.Namespace) -> None:
    schema = json.loads(args.schema.read_text(encoding="utf-8"))
    items = {item["id"]: item for item in read_jsonl(args.dir / "key.jsonl")}
    reviews = {"gpt": load_answers(args.gpt), "claude": load_answers(args.claude)}
    if reviews["gpt"] == reviews["claude"]:
        raise SystemExit("The GPT and Claude answers are identical: one set was probably saved into both folders.")
    dropped = {name.strip() for name in args.drop.split(",") if name.strip()}
    for name, answers in reviews.items():
        missing, unknown = sorted(set(items) - set(answers)), sorted(set(answers) - set(items))
        print(f"{name}: {len(set(items) & set(answers))}/{len(items)} answered"
              + (f"; missing {missing[0]}..{missing[-1]}" if missing else "") + (f"; unknown {unknown[:3]}" if unknown else ""))
    stats: Counter[str] = Counter()
    outcome: dict[str, Counter[str]] = defaultdict(Counter)
    output = args.dir / "corrections.train.jsonl"
    with output.open("w", encoding="utf-8", newline="\n") as sink:
        for item_id, item in items.items():
            if not all(item_id in answers for answers in reviews.values()):
                stats["not_answered_by_both"] += 1
                continue
            labels = [normalise(answers[item_id], item, schema) for answers in reviews.values()]
            if None in labels:
                stats["invalid_option"] += 1
                continue
            if labels[0] != labels[1]:
                stats["disagree"] += 1
                continue
            stats["agree"] += 1
            relation, side = labels[0]
            model = item["model"]
            if relation == "bad_entity":
                stats["dropped_bad_entity"] += 1
                outcome[item["stratum"]]["bad entity (NER mistake, not trained on)"] += 1
                continue
            subject, obj = (item["A"], item["B"]) if side != "B" else (item["B"], item["A"])
            if relation == "none":
                verdict = "no relation, as the model said" if model is None else "model predicted a relation, there is none"
            elif model is None:
                verdict = "model missed a relation"
            elif model["predicate"] != relation:
                verdict = "model chose the wrong relation"
            elif schema["predicates"][relation].get("symmetric") or model["subject_id"] == subject["entity_id"]:
                verdict = "model was right"
            else:
                verdict = "model had the wrong direction"
            outcome[item["stratum"]][verdict] += 1
            if relation in dropped:
                # The trainer learns every relation it sees, so a set-aside one must not reach it.
                stats["dropped_set_aside_relation"] += 1
                continue
            stats["kept_relation" if relation != "none" else "kept_none"] += 1
            sink.write(json.dumps({
                "document_id": item["document_id"], "paragraph_id": f"{item['paragraph_id']}#{item_id}",
                "entities": [item["A"], item["B"]],
                "sentences": [{**item["sentence"], "entity_ids": [item["A"]["entity_id"], item["B"]["entity_id"]]}],
                "relations": [] if relation == "none" else [{
                    "sentence_id": item["sentence"]["sentence_id"], "subject_id": subject["entity_id"],
                    "object_id": obj["entity_id"], "predicate": relation}],
                "annotation_quality": "dual_llm_agreed_correction"}, ensure_ascii=False) + "\n")
    report = {**stats, "by_stratum": {k: dict(v) for k, v in outcome.items()}, "output": str(output)}
    (args.dir / "merge_summary.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("select")
    s.add_argument("--predictions", type=Path, required=True, help="relation_predictions.jsonl of a release")
    s.add_argument("--sections", type=Path, help="paragraph_sections.jsonl: skip Methods and reference paragraphs")
    s.add_argument("--exclude-documents-in", type=Path, action="append", default=[], help="JSONL or CSV; repeatable")
    s.add_argument("--output-dir", type=Path, required=True)
    s.add_argument("--size", type=int, default=600)
    s.add_argument("--per-packet", type=int, default=120)
    s.add_argument("--max-chars", type=int, default=450, help="longest sentence to use")
    s.add_argument("--seed", type=int, default=675)
    m = sub.add_parser("merge")
    m.add_argument("--dir", type=Path, required=True, help="the select output folder")
    m.add_argument("--gpt", type=Path, required=True)
    m.add_argument("--claude", type=Path, required=True)
    m.add_argument("--drop", default="measures,increases,decreases", help="relations the student does not learn")
    for p in (s, m):
        p.add_argument("--schema", type=Path, default=Path(__file__).with_name("relation_schema.json"))
    args = parser.parse_args()
    {"select": cmd_select, "merge": cmd_merge}[args.cmd](args)


if __name__ == "__main__":
    main()
