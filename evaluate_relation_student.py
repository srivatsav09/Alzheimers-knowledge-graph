#!/usr/bin/env python3
"""Re-score a saved relation student (model-best) on adjudicated relations over a threshold grid.

Works for both encoder modes written by ``train_relation_student.py``:
  fine_tuned_separate            -> <model-dir>/encoder + <model-dir>/tokenizer
  frozen_shared_with_ner_student -> encoder_dir from relation_config.json (the NER student's)
Writes ``<output>.json`` (grid + per-predicate at the best threshold) and ``<output>.predictions.jsonl``.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

from train_relation_student import build_examples, create_model, decode, gold_relations, predict_probabilities, read_jsonl, score


def main() -> None:
    import torch
    from transformers import AutoTokenizer

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model-dir", type=Path, required=True, help=".../model-best")
    parser.add_argument("--dev", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True, help="Report path (.json)")
    parser.add_argument("--schema", type=Path, default=Path(__file__).with_name("relation_schema.json"))
    parser.add_argument("--thresholds", default="0.05,0.1,0.15,0.2,0.25,0.3,0.4,0.5,0.6,0.7")
    parser.add_argument("--eval-batch-size", type=int, default=128)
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

    records = read_jsonl(args.dev)
    examples = build_examples(records, schema, labels, with_labels=False, stats=Counter())
    run_args = SimpleNamespace(eval_batch_size=args.eval_batch_size, max_length=int(config["max_length"]))
    probabilities = predict_probabilities(model, tokenizer, examples, run_args, device)

    gold = gold_relations(records, symmetric)
    learnable = set(labels[1:])
    grid = []
    for threshold in [float(x) for x in args.thresholds.split(",")]:
        predicted = decode(examples, probabilities, labels, symmetric, threshold)
        grid.append({"threshold": threshold, "all": score(gold, predicted),
                     "learnable": score(gold, predicted, restrict_to=learnable)})
    best = max(grid, key=lambda g: g["all"]["f1"])
    summary = {
        "model_dir": str(args.model_dir),
        "encoder_mode": config.get("encoder_mode", "fine_tuned_separate"),
        "epoch": config.get("epoch"),
        "best_threshold": best["threshold"],
        "best_all": {k: best["all"][k] for k in ("precision", "recall", "f1", "tp", "fp", "fn")},
        "best_learnable": {k: best["learnable"][k] for k in ("precision", "recall", "f1")},
        "grid": [{"threshold": g["threshold"], **{k: g["all"][k] for k in ("precision", "recall", "f1")}} for g in grid],
        "per_predicate_at_best": best["all"]["per_predicate"],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    predicted = decode(examples, probabilities, labels, symmetric, best["threshold"])
    with args.output.with_suffix(".predictions.jsonl").open("w", encoding="utf-8", newline="\n") as stream:
        for record in records:
            rels = sorted(predicted.get(record["paragraph_id"], set()))
            stream.write(json.dumps({"paragraph_id": record["paragraph_id"],
                                     "relations": [{"predicate": p, "subject_id": s, "object_id": o} for p, s, o in rels]}) + "\n")
    print(json.dumps({k: v for k, v in summary.items() if k != "per_predicate_at_best"}, indent=2))


if __name__ == "__main__":
    main()
