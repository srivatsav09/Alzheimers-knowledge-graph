#!/usr/bin/env python3
"""Train the PubMedBERT relation head (PURE-style, typed punctuation markers).

Method
------
* PURE (Zhong & Chen, NAACL 2021): entities are given; every ordered entity pair inside a
  sentence becomes one example. Both mentions are marked in the text and the encoder states at
  the two start markers are concatenated and classified (relation type or ``no_relation``).
* Marker format from Zhou & Chen (2022, "An Improved Baseline for Sentence-level RE"):
  typed punctuation markers that need no new vocabulary, e.g.
      ``@ * gene protein chemical * APOE e4 @ increases risk of # ^ disease disorder ^ AD #``
* The encoder is initialised from the frozen NER student's encoder (``model-last/encoder``),
  so the relation model starts from PubMedBERT already adapted to this Alzheimer's corpus.
* Partial labels: teacher ``ignore_pairs`` (unreliable predicates) are skipped, never used as
  ``no_relation``. Predicates the schema forbids for a type pair are masked out of the softmax.

Inputs are the relation JSONL records produced by ``run_relation_teacher.py`` (+
``filter_teacher_relations.py``) for training and by ``materialize_relation_adjudication.py``
for dev: each has ``entities`` (entity_id, start_char, end_char, broad_type), ``sentences``
(sentence_id, start_char, end_char, text, entity_ids) and ``relations``.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
from collections import Counter
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

NO_RELATION = "no_relation"
SUBJECT_MARK, SUBJECT_TYPE_MARK = "@", "*"
OBJECT_MARK, OBJECT_TYPE_MARK = "#", "^"


# --------------------------------------------------------------------------- data


@dataclass
class PairExample:
    paragraph_id: str
    sentence_id: str
    subject_id: str
    object_id: str
    text: str
    subject_marker_char: int
    object_marker_char: int
    allowed: list[int]  # label indices allowed for this ordered type pair (always includes 0)
    label: int | None  # None for unlabeled inference examples


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def type_words(broad_type: str) -> str:
    return broad_type.lower().replace("_", " ")


def nested(a: dict[str, Any], b: dict[str, Any]) -> bool:
    return (a["start_char"] <= b["start_char"] and b["end_char"] <= a["end_char"]) or (
        b["start_char"] <= a["start_char"] and a["end_char"] <= b["end_char"]
    )


def allowed_labels(schema: dict[str, Any], labels: list[str], subject_type: str, object_type: str) -> list[int]:
    allowed = [0]
    for index, name in enumerate(labels[1:], 1):
        spec = schema["predicates"][name]
        if subject_type in spec["subject_types"] and object_type in spec["object_types"]:
            allowed.append(index)
    return allowed


def mark_sentence(sentence: dict[str, Any], subject: dict[str, Any], obj: dict[str, Any]) -> tuple[str, int, int]:
    """Insert typed markers; return text and the char positions of the two leading markers."""
    base = int(sentence["start_char"])
    text = sentence["text"]
    inserts = [
        (subject["start_char"] - base, f"{SUBJECT_MARK} {SUBJECT_TYPE_MARK} {type_words(subject['broad_type'])} {SUBJECT_TYPE_MARK} ", "s"),
        (subject["end_char"] - base, f" {SUBJECT_MARK}", None),
        (obj["start_char"] - base, f"{OBJECT_MARK} {OBJECT_TYPE_MARK} {type_words(obj['broad_type'])} {OBJECT_TYPE_MARK} ", "o"),
        (obj["end_char"] - base, f" {OBJECT_MARK}", None),
    ]
    # Insert right-to-left so earlier offsets stay valid; at equal offsets put closers before openers.
    inserts.sort(key=lambda item: (item[0], item[2] is not None), reverse=True)
    positions: dict[str, int] = {}
    for offset, piece, tag in inserts:
        text = text[:offset] + piece + text[offset:]
        for key in positions:
            if positions[key] >= offset:
                positions[key] += len(piece)
        if tag:
            positions[tag] = offset
    return text, positions["s"], positions["o"]


def build_examples(
    records: list[dict[str, Any]],
    schema: dict[str, Any],
    labels: list[str],
    *,
    with_labels: bool,
    stats: Counter,
) -> list[PairExample]:
    label_index = {name: index for index, name in enumerate(labels)}
    symmetric = {name for name, spec in schema["predicates"].items() if spec.get("symmetric")}
    excluded = set(schema.get("excluded_argument_types") or [])
    examples: list[PairExample] = []
    for record in records:
        entities = {e["entity_id"]: e for e in record.get("entities") or [] if "entity_id" in e}
        gold: dict[tuple[str, str], str] = {}
        ignore: set[frozenset[str]] = set()
        for pair in record.get("ignore_pairs") or []:
            ignore.add(frozenset((pair["subject_id"], pair["object_id"])))
        for relation in record.get("relations") or []:
            predicate = relation["predicate"]
            if predicate not in label_index:
                # e.g. a predicate the teacher was not trusted on: unknown, so do not call it negative
                ignore.add(frozenset((relation["subject_id"], relation["object_id"])))
                stats["relations_with_unlearned_predicate"] += 1
                continue
            gold[(relation["subject_id"], relation["object_id"])] = predicate
            if predicate in symmetric:
                gold[(relation["object_id"], relation["subject_id"])] = predicate
        for sentence in record.get("sentences") or []:
            ids = [i for i in sentence.get("entity_ids") or [] if i in entities and entities[i]["broad_type"] not in excluded]
            for subject_id in ids:
                for object_id in ids:
                    if subject_id == object_id:
                        continue
                    subject, obj = entities[subject_id], entities[object_id]
                    if nested(subject, obj):
                        continue
                    if frozenset((subject_id, object_id)) in ignore:
                        stats["ignored_pair_directions"] += 1
                        continue
                    allowed = allowed_labels(schema, labels, subject["broad_type"], obj["broad_type"])
                    if len(allowed) == 1:
                        continue  # no predicate can hold for this type pair
                    label = None
                    if with_labels:
                        predicate = gold.get((subject_id, object_id), NO_RELATION)
                        label = label_index[predicate]
                        if label not in allowed:
                            stats["gold_label_not_type_allowed"] += 1
                            continue
                        stats["positive" if label else "negative"] += 1
                    text, s_char, o_char = mark_sentence(sentence, subject, obj)
                    examples.append(
                        PairExample(
                            paragraph_id=record["paragraph_id"],
                            sentence_id=sentence["sentence_id"],
                            subject_id=subject_id,
                            object_id=object_id,
                            text=text,
                            subject_marker_char=s_char,
                            object_marker_char=o_char,
                            allowed=allowed,
                            label=label,
                        )
                    )
    stats["examples"] += len(examples)
    return examples


def encode_batch(tokenizer: Any, batch: list[PairExample], max_length: int, device: Any) -> dict[str, Any] | None:
    import torch

    encoded = tokenizer(
        [example.text for example in batch],
        max_length=max_length,
        truncation=True,
        padding=True,
        return_offsets_mapping=True,
        return_tensors="pt",
    )
    subject_positions, object_positions = [], []
    for row, example in enumerate(batch):
        offsets = encoded["offset_mapping"][row].tolist()
        lookup = {start: index for index, (start, end) in enumerate(offsets) if end > start}
        subject_positions.append(lookup.get(example.subject_marker_char, -1))
        object_positions.append(lookup.get(example.object_marker_char, -1))
    return {
        "input_ids": encoded["input_ids"].to(device),
        "attention_mask": encoded["attention_mask"].to(device),
        "subject_positions": torch.tensor(subject_positions, device=device),
        "object_positions": torch.tensor(object_positions, device=device),
    }


# --------------------------------------------------------------------------- model


def create_model(encoder_dir: str, num_labels: int, dropout: float = 0.1, freeze_encoder: bool = False) -> Any:
    import torch
    from torch import nn
    from transformers import AutoModel

    class RelationStudent(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.encoder = AutoModel.from_pretrained(encoder_dir)
            hidden = self.encoder.config.hidden_size
            self.head = nn.Sequential(
                nn.Dropout(dropout),
                nn.Linear(2 * hidden, hidden),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(hidden, num_labels),
            )

            self.freeze_encoder = freeze_encoder
            if freeze_encoder:
                for parameter in self.encoder.parameters():
                    parameter.requires_grad_(False)

        def train(self, mode: bool = True) -> Any:
            super().train(mode)
            if self.freeze_encoder:
                self.encoder.eval()  # frozen = exactly the NER student's encoder, no dropout
            return self

        def forward(self, input_ids: Any, attention_mask: Any, subject_positions: Any, object_positions: Any) -> Any:
            with torch.set_grad_enabled(torch.is_grad_enabled() and not self.freeze_encoder):
                hidden = self.encoder(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
            rows = torch.arange(hidden.size(0), device=hidden.device)
            pair = torch.cat([hidden[rows, subject_positions], hidden[rows, object_positions]], dim=-1)
            return self.head(pair)

    return RelationStudent()


def allowed_mask(batch: list[PairExample], num_labels: int, device: Any) -> Any:
    import torch

    mask = torch.full((len(batch), num_labels), float("-inf"), device=device)
    for row, example in enumerate(batch):
        mask[row, example.allowed] = 0.0
    return mask


# --------------------------------------------------------------------------- evaluation


def predict_probabilities(model: Any, tokenizer: Any, examples: list[PairExample], args: Any, device: Any) -> list[list[float]]:
    import torch

    model.eval()
    probabilities: list[list[float]] = []
    with torch.no_grad():
        for start in range(0, len(examples), args.eval_batch_size):
            batch = examples[start : start + args.eval_batch_size]
            inputs = encode_batch(tokenizer, batch, args.max_length, device)
            valid = (inputs["subject_positions"] >= 0) & (inputs["object_positions"] >= 0)
            inputs["subject_positions"] = inputs["subject_positions"].clamp(min=0)
            inputs["object_positions"] = inputs["object_positions"].clamp(min=0)
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
                logits = model(**inputs).float()
            probs = torch.softmax(logits + allowed_mask(batch, logits.size(-1), device), dim=-1)
            probs[~valid] = 0.0
            probs[~valid, 0] = 1.0  # a truncated marker can only be no_relation
            probabilities.extend(probs.cpu().tolist())
    model.train()
    return probabilities


def decode(
    examples: list[PairExample],
    probabilities: list[list[float]],
    labels: list[str],
    symmetric: set[str],
    threshold: float,
) -> dict[str, set[tuple[str, str, str]]]:
    """Keep at most one relation per unordered pair: the most probable non-null label above threshold."""
    best: dict[tuple[str, frozenset[str]], tuple[float, str, str, str]] = {}
    for example, probs in zip(examples, probabilities):
        index = max(range(1, len(labels)), key=lambda i: probs[i])
        score = probs[index]
        if score < threshold:
            continue
        predicate = labels[index]
        subject, obj = example.subject_id, example.object_id
        if predicate in symmetric and int(subject[1:]) > int(obj[1:]):
            subject, obj = obj, subject
        key = (example.paragraph_id, frozenset((subject, obj)))
        if key not in best or score > best[key][0]:
            best[key] = (score, predicate, subject, obj)
    predicted: dict[str, set[tuple[str, str, str]]] = {}
    for (paragraph_id, _), (_, predicate, subject, obj) in best.items():
        predicted.setdefault(paragraph_id, set()).add((predicate, subject, obj))
    return predicted


def gold_relations(records: list[dict[str, Any]], symmetric: set[str]) -> dict[str, set[tuple[str, str, str]]]:
    gold: dict[str, set[tuple[str, str, str]]] = {}
    for record in records:
        for relation in record.get("relations") or []:
            subject, obj, predicate = relation["subject_id"], relation["object_id"], relation["predicate"]
            if predicate in symmetric and int(subject[1:]) > int(obj[1:]):
                subject, obj = obj, subject
            gold.setdefault(record["paragraph_id"], set()).add((predicate, subject, obj))
    return gold


def score(
    gold: dict[str, set[tuple[str, str, str]]],
    predicted: dict[str, set[tuple[str, str, str]]],
    restrict_to: set[str] | None = None,
) -> dict[str, Any]:
    tp = fp = fn = 0
    per_predicate: dict[str, Counter] = {}
    for paragraph_id in set(gold) | set(predicted):
        g = {r for r in gold.get(paragraph_id, set()) if restrict_to is None or r[0] in restrict_to}
        p = predicted.get(paragraph_id, set())
        for relation in p:
            hit = relation in g
            tp += hit
            fp += not hit
            per_predicate.setdefault(relation[0], Counter())["tp" if hit else "fp"] += 1
        for relation in g - p:
            fn += 1
            per_predicate.setdefault(relation[0], Counter())["fn"] += 1
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {
        "tp": tp, "fp": fp, "fn": fn,
        "precision": round(precision, 4), "recall": round(recall, 4), "f1": round(f1, 4),
        "per_predicate": {k: dict(v) for k, v in sorted(per_predicate.items())},
    }


# --------------------------------------------------------------------------- training


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--train", type=Path, required=True, help="Filtered teacher relations JSONL")
    parser.add_argument("--dev", type=Path, required=True, help="Adjudicated dev relations JSONL")
    parser.add_argument("--encoder", required=True, help="NER student encoder dir (model-last/encoder) or HF name")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--schema", type=Path, default=Path(__file__).with_name("relation_schema.json"))
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--eval-batch-size", type=int, default=128)
    parser.add_argument("--encoder-lr", type=float, default=3e-5)
    parser.add_argument("--head-lr", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--warmup-ratio", type=float, default=0.1)
    parser.add_argument("--max-length", type=int, default=256)
    parser.add_argument("--negative-ratio", type=float, default=10.0,
                        help="Resample at most this many negatives per positive each epoch (0 = use all)")
    parser.add_argument("--thresholds", default="0.05,0.1,0.15,0.2,0.25,0.3,0.4,0.5,0.6,0.7")
    parser.add_argument(
        "--freeze-encoder",
        action="store_true",
        help="Keep the NER student's encoder fixed and train only the relation head "
        "(one shared encoder for entities + relations). Use a larger --head-lr, e.g. 1e-3.",
    )
    parser.add_argument("--seed", type=int, default=675)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--limit-train-records", type=int)
    parser.add_argument("--reference-train", type=Path, action="append", default=[],
                        help="Adjudicated GPT/Claude train relations JSONL (filtered like the teacher); "
                             "replaces the teacher's labels for the same paragraphs. Repeatable.")
    parser.add_argument("--reference-weight", type=int, default=5,
                        help="Each reference paragraph is used this many times per epoch (default 5)")
    return parser.parse_args()


def main() -> None:
    import torch
    from transformers import AutoTokenizer, get_linear_schedule_with_warmup

    args = parse_args()
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device(args.device if args.device != "cuda" or torch.cuda.is_available() else "cpu")
    schema = json.loads(args.schema.read_text(encoding="utf-8"))
    symmetric = {name for name, spec in schema["predicates"].items() if spec.get("symmetric")}

    train_records = read_jsonl(args.train)
    if args.limit_train_records:
        train_records = train_records[: args.limit_train_records]
    reference = [record for path in args.reference_train for record in read_jsonl(path)]
    if reference:
        reference_ids = {record["paragraph_id"] for record in reference}
        teacher_count = len(train_records)
        train_records = [r for r in train_records if r["paragraph_id"] not in reference_ids]
        print(json.dumps({"teacher_paragraphs": teacher_count,
                          "teacher_paragraphs_replaced_by_reference": teacher_count - len(train_records),
                          "reference_paragraphs": len(reference), "reference_weight": args.reference_weight}),
              flush=True)
        train_records += reference * max(1, args.reference_weight)
    dev_records = read_jsonl(args.dev)

    # Learn only predicates the (filtered) teacher actually supplies.
    present = Counter(r["predicate"] for record in train_records for r in record.get("relations") or [])
    labels = [NO_RELATION] + [name for name in schema["predicates"] if present[name] > 0]
    unlearned = sorted(set(schema["predicates"]) - set(labels))

    train_stats, dev_stats = Counter(), Counter()
    train_examples = build_examples(train_records, schema, labels, with_labels=True, stats=train_stats)
    dev_examples = build_examples(dev_records, schema, labels, with_labels=False, stats=dev_stats)
    print(json.dumps({"labels": labels, "unlearned_predicates": unlearned, "train": dict(train_stats),
                      "dev": dict(dev_stats), "train_predicates": dict(present)}, indent=2), flush=True)

    tokenizer_dir = Path(args.encoder).parent / "tokenizer"
    tokenizer = AutoTokenizer.from_pretrained(str(tokenizer_dir) if tokenizer_dir.exists() else args.encoder, use_fast=True)
    model = create_model(args.encoder, len(labels), freeze_encoder=args.freeze_encoder).to(device)

    positives = [e for e in train_examples if e.label]
    negatives = [e for e in train_examples if not e.label]

    def epoch_examples() -> list[PairExample]:
        chosen = negatives
        if args.negative_ratio > 0 and len(negatives) > args.negative_ratio * len(positives):
            chosen = random.sample(negatives, int(args.negative_ratio * len(positives)))
        examples = positives + chosen
        random.shuffle(examples)
        return examples

    steps_per_epoch = math.ceil(len(epoch_examples()) / args.batch_size)
    total_steps = steps_per_epoch * args.epochs
    groups = [{"params": model.head.parameters(), "lr": args.head_lr}]
    if not args.freeze_encoder:
        groups.insert(0, {"params": model.encoder.parameters(), "lr": args.encoder_lr})
    optimizer = torch.optim.AdamW(groups, weight_decay=args.weight_decay)
    scheduler = get_linear_schedule_with_warmup(optimizer, int(args.warmup_ratio * total_steps), total_steps)

    gold = gold_relations(dev_records, symmetric)
    learnable = set(labels[1:])
    thresholds = [float(x) for x in args.thresholds.split(",")]
    args.output_dir.mkdir(parents=True, exist_ok=True)
    history: list[dict[str, Any]] = []
    best_f1, best_entry = -1.0, None
    model.train()
    for epoch in range(1, args.epochs + 1):
        examples = epoch_examples()
        total_loss, batches, skipped = 0.0, 0, 0
        for start in range(0, len(examples), args.batch_size):
            batch = examples[start : start + args.batch_size]
            inputs = encode_batch(tokenizer, batch, args.max_length, device)
            valid = (inputs["subject_positions"] >= 0) & (inputs["object_positions"] >= 0)
            if not bool(valid.any()):
                skipped += len(batch)
                continue
            skipped += int((~valid).sum())
            inputs["subject_positions"] = inputs["subject_positions"].clamp(min=0)
            inputs["object_positions"] = inputs["object_positions"].clamp(min=0)
            targets = torch.tensor([e.label for e in batch], device=device)
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
                logits = model(**inputs).float()
            logits = logits + allowed_mask(batch, len(labels), device)
            loss = torch.nn.functional.cross_entropy(logits[valid], targets[valid])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad(set_to_none=True)
            total_loss += float(loss.detach())
            batches += 1
            if batches % 500 == 0:
                print(f"epoch {epoch} step {batches}/{steps_per_epoch} loss {total_loss / batches:.4f}", flush=True)

        probabilities = predict_probabilities(model, tokenizer, dev_examples, args, device)
        grid = []
        for threshold in thresholds:
            predicted = decode(dev_examples, probabilities, labels, symmetric, threshold)
            all_scores = score(gold, predicted)
            learnable_scores = score(gold, predicted, restrict_to=learnable)
            grid.append({"threshold": threshold, "all": all_scores, "learnable_predicates_only": learnable_scores})
        best_here = max(grid, key=lambda g: g["all"]["f1"])
        entry = {
            "epoch": epoch,
            "train_loss": round(total_loss / max(batches, 1), 4),
            "train_examples_skipped_truncated": skipped,
            "best_threshold": best_here["threshold"],
            "dev_all": {k: best_here["all"][k] for k in ("precision", "recall", "f1", "tp", "fp", "fn")},
            "dev_learnable": {k: best_here["learnable_predicates_only"][k] for k in ("precision", "recall", "f1")},
            "grid": [{"threshold": g["threshold"], **{k: g["all"][k] for k in ("precision", "recall", "f1")}} for g in grid],
        }
        history.append(entry)
        print(json.dumps({k: v for k, v in entry.items() if k != "grid"}), flush=True)
        if best_here["all"]["f1"] > best_f1:
            best_f1, best_entry = best_here["all"]["f1"], {**entry, "per_predicate": best_here["all"]["per_predicate"]}
            save_dir = args.output_dir / "model-best"
            save_dir.mkdir(parents=True, exist_ok=True)
            if not args.freeze_encoder:
                # Frozen mode stores only the head; it reuses the NER student's encoder at inference.
                model.encoder.save_pretrained(save_dir / "encoder")
                tokenizer.save_pretrained(save_dir / "tokenizer")
            torch.save(model.head.state_dict(), save_dir / "relation_head.pt")
            (save_dir / "relation_config.json").write_text(
                json.dumps(
                    {
                        "architecture": "pure_typed_punct_marker_pair_classifier_v1",
                        "encoder_mode": "frozen_shared_with_ner_student" if args.freeze_encoder else "fine_tuned_separate",
                        "encoder_dir": (str(Path(args.encoder).resolve()) if Path(args.encoder).exists() else args.encoder) if args.freeze_encoder else "encoder",
                        "labels": labels,
                        "unlearned_predicates": unlearned,
                        "threshold": best_here["threshold"],
                        "max_length": args.max_length,
                        "init_encoder": args.encoder,
                        "schema_version": schema["schema_version"],
                        "epoch": epoch,
                        "markers": {"subject": [SUBJECT_MARK, SUBJECT_TYPE_MARK], "object": [OBJECT_MARK, OBJECT_TYPE_MARK]},
                    },
                    indent=2,
                )
                + "\n",
                encoding="utf-8",
            )

    report = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "args": {k: str(v) for k, v in vars(args).items()},
        "labels": labels,
        "unlearned_predicates": unlearned,
        "train_stats": dict(train_stats),
        "dev_stats": dict(dev_stats),
        "dev_gold_relations": sum(len(v) for v in gold.values()),
        "dev_gold_learnable_relations": sum(1 for v in gold.values() for r in v if r[0] in learnable),
        "history": history,
        "best": best_entry,
        "note": "Dev = 160 adjudicated relations with gold entities (relation classification only, not end-to-end).",
    }
    (args.output_dir / "relation_training_report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"best": {k: v for k, v in (best_entry or {}).items() if k not in ("grid", "per_predicate")}}, indent=2))


if __name__ == "__main__":
    sys.exit(main())
