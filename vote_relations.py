#!/usr/bin/env python3
"""Soft voting between the PURE student and the spaCy pair classifier: how likely is each relation right?

PURE proposes the relations; spaCy never adds or changes one. For each proposed relation a small logistic
regression combines PURE's score, spaCy's probability for the same relation, spaCy's probability that the pair
is related at all, whether spaCy's first choice agrees, and the relation type. It learns how far to trust each
from PURE predictions that GPT and Claude both judged (relation_corrections.py packets), because the two
models' scores are not on the same scale.

The result is a ranking score, not an exact probability: the judged items over-sample PURE's weak relations.

    # the pair classifier and the voter in one file
    python vote_relations.py fit --train train_relations_silver_v1.filtered.jsonl --teacher qwen32b_v2_train.filtered.jsonl \\
        --judged generated/corrections_v1 --judged generated/corrections_v2 --model relation_voter.joblib
    # adds "vote" to every relation of a release (and drops those below --min-vote, if given)
    python vote_relations.py apply --model relation_voter.joblib --input relation_predictions.jsonl --output voted.jsonl
"""

from __future__ import annotations

import argparse
import json
import math
from collections import Counter
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from relation_corrections import load_answers, normalise
from spacy_pair_relations import PairClassifier, PairReader, labels_of, load_nlp
from train_relation_student import allowed_labels, build_examples, read_jsonl

# The judged items store only the two entities, so features that count the others are left out everywhere.
LEFT_OUT = {"entities between", "entities in sentence"}


def pair_features(reader: PairReader, example: Any) -> dict[str, float]:
    return {k: v for k, v in reader.features(example).items() if k not in LEFT_OUT}


def logit(p: float) -> float:
    p = min(max(p, 1e-4), 1 - 1e-4)
    return math.log(p / (1 - p))


def vote_features(pure_score: float, spacy_probabilities: list[float], predicate: str, labels: list[str]) -> list[float]:
    index = labels.index(predicate)
    first = max(range(1, len(labels)), key=lambda i: spacy_probabilities[i])
    return [logit(pure_score), logit(spacy_probabilities[index]), logit(1 - spacy_probabilities[0]), float(first == index),
            *(float(name == predicate) for name in labels[1:])]


def judged_items(directories: list[Path], schema: dict[str, Any], stats: Counter) -> list[dict[str, Any]]:
    """PURE predictions on which both reviewers gave the same answer, with whether PURE was right."""
    items = []
    for directory in directories:
        gpt, claude = load_answers(directory / "gpt"), load_answers(directory / "claude")
        for item in read_jsonl(directory / "key.jsonl"):
            model = item.get("model")
            if not model or item["id"] not in gpt or item["id"] not in claude:
                continue
            first, second = (normalise(a[item["id"]], item, schema) for a in (gpt, claude))
            if first is None or first != second:
                stats["reviewers disagree or invalid"] += 1
                continue
            side = "A" if model["subject_id"] == item["A"]["entity_id"] else "B"
            symmetric = schema["predicates"][model["predicate"]].get("symmetric")
            right = first[0] == model["predicate"] and (symmetric or first[1] == side)
            stats["right" if right else "wrong"] += 1
            items.append({"document_id": item["document_id"], "paragraph_id": f"{directory.name}#{item['id']}",
                          "entities": [item["A"], item["B"]], "sentences": [item["sentence"]],
                          "relations": [{**model, "sentence_id": item["sentence"]["sentence_id"]}], "right": int(right)})
    return items


def features_for(records: list[dict[str, Any]], saved: dict[str, Any], nlp: Any, schema: dict[str, Any]):
    """Vote features for every relation in the records, in order."""
    used = []
    for r in records:
        ids = {x["sentence_id"] for x in r.get("relations") or []}
        used.append({**r, "sentences": [{**s, "entity_ids": []} for s in r.get("sentences") or [] if s["sentence_id"] in ids]})
    reader, labels = PairReader(nlp, used), saved["labels"]
    examples, relations = [], []
    for r in used:
        for x in r.get("relations") or []:
            subject, obj = (reader.entities[r["paragraph_id"]][x[k]] for k in ("subject_id", "object_id"))
            examples.append(SimpleNamespace(
                paragraph_id=r["paragraph_id"], sentence_id=x["sentence_id"], subject_id=x["subject_id"], object_id=x["object_id"],
                allowed=allowed_labels(schema, labels, subject["broad_type"], obj["broad_type"])))
            relations.append(x)
    if not examples:
        return []
    probabilities = saved["pairs"].probabilities([pair_features(reader, e) for e in examples], examples, len(labels))
    return [vote_features(float(x["score"]), p, x["predicate"], labels) for x, p in zip(relations, probabilities)]


def cmd_fit(args, schema):
    import joblib
    from sklearn.linear_model import LogisticRegression

    reference = read_jsonl(args.train)
    known = {r["paragraph_id"] for r in reference}
    teacher = [r for path in args.teacher for r in read_jsonl(path) if r["paragraph_id"] not in known]
    labels, nlp, rows, examples, weights = labels_of(reference + teacher, schema), load_nlp(args.spacy_model), [], [], []
    for records, weight in ((reference, 5), (teacher, 1)):
        reader = PairReader(nlp, records)
        new = build_examples(records, schema, labels, with_labels=True, stats=Counter())
        rows, examples, weights = rows + [pair_features(reader, e) for e in new], examples + new, weights + [weight] * len(new)
    saved = {"labels": labels, "spacy_model": args.spacy_model, "pairs": PairClassifier(0.1).fit(rows, examples, weights)}

    stats: Counter[str] = Counter()
    items = judged_items(args.judged, schema, stats)
    overlap = {r["document_id"] for r in items} & {r["document_id"] for r in reference + teacher}
    if overlap:
        raise SystemExit(f"{len(overlap)} judged papers were also used to train the pair classifier; the vote would over-trust spaCy")
    saved["voter"] = LogisticRegression(max_iter=1000).fit(features_for(items, saved, nlp, schema), [i["right"] for i in items])
    joblib.dump(saved, args.model)
    print(json.dumps({"judged": dict(stats), "weights": dict(zip(
        ["PURE score", "spaCy same relation", "spaCy any relation", "spaCy agrees", *labels[1:]],
        (round(float(w), 2) for w in saved["voter"].coef_[0])))}, indent=2))


def cmd_apply(args, schema):
    import joblib

    saved = joblib.load(args.model)
    nlp, stats = load_nlp(saved["spacy_model"]), Counter()

    def write(records, stream):
        features = features_for(records, saved, nlp, schema)
        votes = iter(saved["voter"].predict_proba(features)[:, 1] if features else [])
        for r in records:
            out = [{**x, "vote": round(float(next(votes)), 4)} for x in r.get("relations") or []]
            kept = [x for x in out if x["vote"] >= args.min_vote]
            stats["relations"] += len(out)
            stats["kept"] += len(kept)
            stream.write(json.dumps({**r, "relations": kept}, ensure_ascii=False) + "\n")

    batch: list[dict[str, Any]] = []
    with args.input.open(encoding="utf-8") as source, args.output.open("w", encoding="utf-8", newline="\n") as stream:
        for line in source:
            if line.strip():
                batch.append(json.loads(line))
            if len(batch) == 2000:
                write(batch, stream)
                batch = []
        write(batch, stream)
    print(json.dumps(stats))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--schema", type=Path, default=Path(__file__).with_name("relation_schema.json"))
    commands = parser.add_subparsers(dest="command", required=True)
    p = commands.add_parser("fit")
    p.add_argument("--train", type=Path, required=True)
    p.add_argument("--teacher", type=Path, action="append", default=[])
    p.add_argument("--judged", type=Path, action="append", required=True, help="relation_corrections.py directory; repeatable")
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--spacy-model", default="en_core_web_md")
    p = commands.add_parser("apply")
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--input", type=Path, required=True, help="predict_relations.py output")
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--min-vote", type=float, default=0.0)
    args = parser.parse_args()
    schema = json.loads(args.schema.read_text(encoding="utf-8"))
    {"fit": cmd_fit, "apply": cmd_apply}[args.command](args, schema)


if __name__ == "__main__":
    main()
