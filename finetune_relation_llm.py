#!/usr/bin/env python3
"""Fine-tune an LLM (LoRA) to say which relation, if any, a sentence states between two entities.

One question per entity pair, answered with one letter out of the options the type rules allow. Reading the
probability of every letter gives a score for each relation, so the same model can
  * check   how likely is each PURE prediction right? (adds "llm" to every relation)
  * teach   relabel the training pairs for the relation student (later, if checking works)

Training data: the GPT/Claude reference train relations and the judged correction pairs both reviewers agree on.
The papers of one --fold are kept out of training and scored before and after, next to PURE. Run every fold to get a
score on an unseen paper for each judged pair; --fold -1 trains on everything.

    python finetune_relation_llm.py train --reference train_relations_silver_v1.jsonl \\
        --judged corrections_v1 --judged corrections_v2 --output-dir models/relation_llm_v1
    python finetune_relation_llm.py check --adapter models/relation_llm_v1 --input relation_predictions.jsonl --output checked.jsonl
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
from collections import Counter
from pathlib import Path
from typing import Any

from relation_corrections import load_answers, nested, normalise, options, read_jsonl

LETTERS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
NONE, BAD = "none", "bad_entity"
INSTRUCTION = """You label relations in biomedical sentences. Two entities are marked [X: ...] and [Y: ...].
Choose the option this sentence states between X and Y. Use only the sentence, not background knowledge. Direction matters.
Choose "no relation" if they are only listed together, or the sentence describes methods, participants or aims, or denies the link.
Choose the most specific relation the sentence supports; associated_with is only for a stated link without causal, risk or other specific wording."""


# --------------------------------------------------------------------------- data
def choices(schema: dict[str, Any], a: dict[str, Any], b: dict[str, Any]) -> list[str]:
    return [NONE, BAD, *options(schema, a, b)]


def question(schema: dict[str, Any], sentence: dict[str, Any], a: dict[str, Any], b: dict[str, Any]) -> str:
    """a must come before b in the sentence."""
    text, base = sentence["text"], sentence["start_char"]
    for e, mark in ((b, "Y"), (a, "X")):  # right to left, so offsets stay valid
        s, t = e["start_char"] - base, e["end_char"] - base
        text = f"{text[:s]}[{mark}: {text[s:t]}]{text[t:]}"
    listed = choices(schema, a, b)
    names = {o.split()[1] for o in listed[2:]}
    definitions = "\n".join(f"- {n}: {schema['predicates'][n]['definition']}" for n in schema["predicates"] if n in names)
    shown = ["no relation", "X or Y is not a real entity of its type"]
    for option in listed[2:]:
        s, name, o = option.split()
        shown.append(f"{'X' if s == 'A' else 'Y'} {name} {'X' if o == 'A' else 'Y'}")
    lines = "\n".join(f"{letter}. {text_}" for letter, text_ in zip(LETTERS, shown))
    kind = lambda e: e["broad_type"].lower().replace("_", " ")
    return (f"{INSTRUCTION}\n\nRelations:\n{definitions}\n\nSentence: {text}\nX is a {kind(a)}. Y is a {kind(b)}.\n\n"
            f"Options:\n{lines}\n\nAnswer with the letter only.")


def option_of(schema, predicate: str, subject_id: str, a: dict[str, Any], b: dict[str, Any]) -> str:
    side = "A" if schema["predicates"][predicate].get("symmetric") or subject_id == a["entity_id"] else "B"
    return f"{side} {predicate} {'B' if side == 'A' else 'A'}"


def example(schema, sentence, a, b, answer: str, **extra) -> dict[str, Any] | None:
    listed = choices(schema, a, b)
    if answer not in listed or len(listed) > len(LETTERS):
        return None
    return {"prompt": question(schema, sentence, a, b), "options": listed, "target": listed.index(answer), **extra}


def reference_examples(path: Path, schema, negatives: float, rng: random.Random) -> list[dict[str, Any]]:
    positive, negative = [], []
    excluded = set(schema.get("excluded_argument_types") or [])
    for record in read_jsonl(path):
        entities = {e["entity_id"]: e for e in record["entities"]}
        gold = {frozenset((r["subject_id"], r["object_id"])): r for r in record["relations"]}
        for sentence in record["sentences"]:
            inside = sorted((entities[i] for i in sentence["entity_ids"] if entities[i]["broad_type"] not in excluded),
                            key=lambda e: e["start_char"])
            for i, a in enumerate(inside):
                for b in inside[i + 1:]:
                    if nested(a, b) or len(choices(schema, a, b)) == 2:
                        continue
                    r = gold.get(frozenset((a["entity_id"], b["entity_id"])))
                    answer = option_of(schema, r["predicate"], r["subject_id"], a, b) if r else NONE
                    item = example(schema, sentence, a, b, answer, document_id=record["document_id"], source="reference")
                    if item:
                        (positive if r else negative).append(item)
    rng.shuffle(negative)
    return positive + negative[: int(len(positive) * negatives)]


def judged_examples(directories: list[Path], schema, stats: Counter) -> list[dict[str, Any]]:
    out = []
    for directory in directories:
        gpt, claude = load_answers(directory / "gpt"), load_answers(directory / "claude")
        for item in read_jsonl(directory / "key.jsonl"):
            if item["id"] not in gpt or item["id"] not in claude:
                continue
            first, second = (normalise(x[item["id"]], item, schema) for x in (gpt, claude))
            if first is None or first != second:
                stats["judged pairs without agreement"] += 1
                continue
            a, b, model = item["A"], item["B"], item.get("model")
            relation, side = first
            answer = relation if relation in (NONE, BAD) else f"{side} {relation} {'B' if side == 'A' else 'A'}"
            made = example(schema, item["sentence"], a, b, answer, document_id=item["document_id"], source=directory.name,
                           id=f"{directory.name}#{item['id']}", stratum=item["stratum"],
                           pure=option_of(schema, model["predicate"], model["subject_id"], a, b) if model else None,
                           pure_score=model["score"] if model else None)
            if made:
                out.append(made)
    return out


def fold_of(document_id: str, folds: int) -> int:
    return int(hashlib.sha1(document_id.upper().encode()).hexdigest(), 16) % folds


# --------------------------------------------------------------------------- model
def load_model(name: str, adapter: Path | None = None):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(name, padding_side="left")
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(name, torch_dtype=torch.bfloat16)
    model.to("cuda" if torch.cuda.is_available() else "cpu")
    if adapter:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, str(adapter))
    return model, tokenizer


def letter_logits(model, tokenizer, letters: list[int], batch: list[dict[str, Any]], max_length: int):
    """Score of each option letter as the answer; letters beyond an item's options are ruled out."""
    import torch

    texts = [tokenizer.apply_chat_template([{"role": "user", "content": x["prompt"]}], tokenize=False, add_generation_prompt=True)
             for x in batch]
    inputs = tokenizer(texts, return_tensors="pt", padding=True, add_special_tokens=False)
    if inputs["input_ids"].shape[1] > max_length:
        raise SystemExit(f"a prompt has {inputs['input_ids'].shape[1]} tokens, more than --max-length {max_length}")
    causal = model.get_base_model() if hasattr(model, "peft_config") else model  # LoRA layers are inside it
    hidden = causal.model(**inputs.to(causal.device)).last_hidden_state[:, -1]
    logits = causal.lm_head(hidden).float()[:, letters]
    mask = torch.tensor([[i >= len(x["options"]) for i in range(len(letters))] for x in batch], device=logits.device)
    return logits.masked_fill(mask, float("-inf"))


def letter_ids(tokenizer) -> list[int]:
    ids = [tokenizer.encode(letter, add_special_tokens=False) for letter in LETTERS]
    assert all(len(i) == 1 for i in ids), "every option letter must be one token"
    return [i[0] for i in ids]


def probabilities(model, tokenizer, items, batch_size: int, max_length: int) -> list[list[float]]:
    import torch

    model.eval()
    letters, out = letter_ids(tokenizer), [None] * len(items)
    order = sorted(range(len(items)), key=lambda i: len(items[i]["prompt"]))  # similar lengths together
    with torch.no_grad():
        for start in range(0, len(order), batch_size):
            rows = order[start : start + batch_size]
            p = letter_logits(model, tokenizer, letters, [items[i] for i in rows], max_length).softmax(-1).cpu().tolist()
            for i, values in zip(rows, p):
                out[i] = values[: len(items[i]["options"])]
    return out


def auc(scores: list[float], right: list[bool]) -> float | None:
    """Chance that a right item scores above a wrong one."""
    good, bad = [s for s, r in zip(scores, right) if r], [s for s, r in zip(scores, right) if not r]
    if not good or not bad:
        return None
    return round(sum((g > b) + 0.5 * (g == b) for g in good for b in bad) / (len(good) * len(bad)), 4)


def report(items, predicted) -> dict[str, Any]:
    answer_right = [max(range(len(p)), key=p.__getitem__) == x["target"] for x, p in zip(items, predicted)]
    out: dict[str, Any] = {"pairs": len(items), "answer_accuracy": round(sum(answer_right) / max(1, len(items)), 4)}
    for name, keep in (("PURE predictions", ("accepted", "borderline")), ("PURE predictions >= 0.7", ("accepted",))):
        rows = [(x, p) for x, p in zip(items, predicted) if x["pure"] and x["stratum"] in keep]
        right = [x["options"][x["target"]] == x["pure"] for x, _ in rows]
        out[name] = {"n": len(rows), "right": round(sum(right) / max(1, len(rows)), 4),
                     "AUC PURE score": auc([x["pure_score"] for x, _ in rows], right),
                     "AUC LLM": auc([p[x["options"].index(x["pure"])] for x, p in rows], right)}
    return out


# --------------------------------------------------------------------------- commands
def cmd_train(args, schema):
    import torch
    from peft import LoraConfig, get_peft_model

    rng = random.Random(args.seed)
    torch.manual_seed(args.seed)
    stats: Counter[str] = Counter()
    judged = judged_examples(args.judged, schema, stats)
    test = [x for x in judged if fold_of(x["document_id"], args.folds) == args.fold]
    train = judged + reference_examples(args.reference, schema, args.negatives, rng)
    train = [x for x in train if fold_of(x["document_id"], args.folds) != args.fold]
    print(json.dumps({"train": Counter(x["source"] for x in train), "no relation in train": sum(x["target"] == 0 for x in train),
                      "held out": len(test), **stats}, indent=2), flush=True)

    model, tokenizer = load_model(args.model)
    letters, history = letter_ids(tokenizer), {}
    if test:
        history["before training"] = report(test, probabilities(model, tokenizer, test, args.batch_size * 2, args.max_length))
        print("before training", json.dumps(history["before training"], indent=2), flush=True)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    model = get_peft_model(model, LoraConfig(r=args.rank, lora_alpha=2 * args.rank, lora_dropout=0.05, task_type="CAUSAL_LM",
                                             target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "up_proj", "down_proj", "gate_proj"]))
    weights = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(weights, lr=args.lr, weight_decay=0.01)
    steps = math.ceil(len(train) / args.batch_size) * args.epochs
    warmup = max(1, steps // 20)
    schedule = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda s: min(1, (s + 1) / warmup) * 0.5 * (1 + math.cos(math.pi * min(1, s / steps))))
    for epoch in range(1, args.epochs + 1):
        model.train()
        rng.shuffle(train)
        total = 0.0
        for number, start in enumerate(range(0, len(train), args.batch_size), 1):
            batch = train[start : start + args.batch_size]
            logits = letter_logits(model, tokenizer, letters, batch, args.max_length)
            loss = torch.nn.functional.cross_entropy(logits, torch.tensor([x["target"] for x in batch], device=logits.device))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(weights, 1.0)
            optimizer.step()
            schedule.step()
            optimizer.zero_grad(set_to_none=True)
            total += loss.item()
            if number % 50 == 0:
                print(f"epoch {epoch} step {number} loss {total / number:.3f}", flush=True)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(args.output_dir))
    if test:  # scored once, after the last epoch: no epoch is picked on it
        predicted = probabilities(model, tokenizer, test, args.batch_size * 2, args.max_length)
        history["after training"] = report(test, predicted)
        print("after training", json.dumps(history["after training"], indent=2), flush=True)
        with (args.output_dir / "holdout_predictions.jsonl").open("w", encoding="utf-8") as stream:
            for x, p in zip(test, predicted):
                stream.write(json.dumps({**{k: v for k, v in x.items() if k != "prompt"}, "probabilities": p}) + "\n")
    settings = {k: [str(i) for i in v] if isinstance(v, list) else str(v) for k, v in vars(args).items()}
    (args.output_dir / "relation_llm.json").write_text(json.dumps({"base_model": args.model, "args": settings, "results": history}, indent=2), encoding="utf-8")


def cmd_check(args, schema):
    base = json.loads((args.adapter / "relation_llm.json").read_text(encoding="utf-8"))["base_model"]
    model, tokenizer = load_model(base, args.adapter)

    def write(records, stream):
        items, where = [], []
        for record in records:
            entities = {e["entity_id"]: e for e in record["entities"] if "entity_id" in e}
            sentences = {s["sentence_id"]: s for s in record.get("sentences") or []}
            for r in record.get("relations") or []:
                a, b = sorted((entities[r["subject_id"]], entities[r["object_id"]]), key=lambda e: e["start_char"])
                item = example(schema, sentences[r["sentence_id"]], a, b, option_of(schema, r["predicate"], r["subject_id"], a, b))
                if item:
                    items.append(item)
                    where.append(r)
        for r, x, p in zip(where, items, probabilities(model, tokenizer, items, args.batch_size, args.max_length)):
            r["llm"] = round(p[x["target"]], 4)
        for record in records:
            stream.write(json.dumps(record, ensure_ascii=False) + "\n")

    batch: list[dict[str, Any]] = []
    with args.output.open("w", encoding="utf-8", newline="\n") as stream:
        for record in read_jsonl(args.input):
            batch.append(record)
            if len(batch) == 2000:
                write(batch, stream)
                batch = []
        write(batch, stream)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--schema", type=Path, default=Path(__file__).with_name("relation_schema.json"))
    parser.add_argument("--max-length", type=int, default=2048)
    commands = parser.add_subparsers(dest="command", required=True)
    p = commands.add_parser("train")
    p.add_argument("--reference", type=Path, required=True)
    p.add_argument("--judged", type=Path, action="append", required=True, help="relation_corrections.py directory; repeatable")
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--model", default="Qwen/Qwen2.5-32B-Instruct")
    p.add_argument("--folds", type=int, default=4)
    p.add_argument("--fold", type=int, default=0, help="papers held out; -1 trains on everything")
    p.add_argument("--negatives", type=float, default=2.0, help="unrelated pairs per related pair from --reference")
    p.add_argument("--epochs", type=int, default=2)
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--rank", type=int, default=16)
    p.add_argument("--seed", type=int, default=675)
    p = commands.add_parser("check")
    p.add_argument("--adapter", type=Path, required=True)
    p.add_argument("--input", type=Path, required=True, help="predict_relations.py output")
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--batch-size", type=int, default=32)
    args = parser.parse_args()
    schema = json.loads(args.schema.read_text(encoding="utf-8"))
    {"train": cmd_train, "check": cmd_check}[args.command](args, schema)


if __name__ == "__main__":
    main()
