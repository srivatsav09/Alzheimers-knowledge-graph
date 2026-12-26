#!/usr/bin/env python3
"""Train the label-conditioned PubMedBERT student from silver/pseudo labels."""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from evaluate_ner_predictions import evaluate
from pubmedbert_label_span_model import (
    DEFAULT_ENCODER,
    build_training_candidates,
    create_model_class,
    load_label_map,
    predict_records,
    read_jsonl,
    tokenize_records,
)


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def parse_thresholds(value: str) -> list[float]:
    values = [float(item) for item in value.split(",")]
    if not values or any(item <= 0.0 or item >= 1.0 for item in values):
        raise argparse.ArgumentTypeError("thresholds must be comma-separated values between 0 and 1")
    return values


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train the PubMedBERT zero-shot NER student.")
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--label-map", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--encoder", default=DEFAULT_ENCODER)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--gradient-accumulation-steps", type=int, default=4)
    parser.add_argument("--learning-rate", type=float, default=2e-5)
    parser.add_argument("--head-learning-rate", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--warmup-ratio", type=float, default=0.1)
    parser.add_argument("--max-length", type=int, default=384)
    parser.add_argument("--stride", type=int, default=64)
    parser.add_argument("--max-span-tokens", type=int, default=16)
    parser.add_argument("--negative-ratio", type=int, default=20)
    parser.add_argument("--zero-positive-negatives", type=int, default=64)
    parser.add_argument("--positive-weight", type=float, default=5.0)
    parser.add_argument("--projection-size", type=int, default=256)
    parser.add_argument("--seed", type=int, default=675)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument(
        "--dev-thresholds",
        type=parse_thresholds,
        default=parse_thresholds("0.10,0.20,0.30,0.40,0.50,0.60,0.70,0.80,0.90"),
    )
    args = parser.parse_args()
    if args.epochs < 1 or args.batch_size < 1 or args.gradient_accumulation_steps < 1:
        parser.error("epochs, batch size, and gradient accumulation must be positive")
    if args.stride < 0 or args.stride >= args.max_length:
        parser.error("stride must be non-negative and below max length")
    return args


def write_jsonl(path: Path, records: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as stream:
        for record in records:
            stream.write(json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n")


def main() -> None:
    args = parse_args()
    try:
        import torch
        from torch.nn import functional as F
        from transformers import AutoTokenizer, get_linear_schedule_with_warmup
    except ImportError as exc:
        raise SystemExit("Install torch and transformers to train the student") from exc

    if args.device == "cuda" and not torch.cuda.is_available():
        raise SystemExit("CUDA was requested but is unavailable")
    device = torch.device(args.device)
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    labels, descriptions = load_label_map(args.label_map)
    label_to_index = {label: index for index, label in enumerate(labels)}
    train_records = read_jsonl(args.data_dir / "train.jsonl")
    dev_records = read_jsonl(args.data_dir / "dev.jsonl")
    tokenizer = AutoTokenizer.from_pretrained(args.encoder, use_fast=True)
    train_windows, train_stats = tokenize_records(
        train_records,
        tokenizer=tokenizer,
        label_to_index=label_to_index,
        max_length=args.max_length,
        stride=args.stride,
    )

    # Spans wider than --max-span-tokens can never be enumerated as candidates,
    # so they can be neither positives nor negatives. Drop them instead of crashing.
    too_wide_examples: list[str] = []
    for window in train_windows:
        kept = [p for p in window.positives if p[1] - p[0] + 1 <= args.max_span_tokens]
        if len(kept) != len(window.positives):
            for p in window.positives:
                if p[1] - p[0] + 1 > args.max_span_tokens and len(too_wide_examples) < 10:
                    char_start, char_end = window.offsets[p[0]][0], window.offsets[p[1]][1]
                    too_wide_examples.append(
                        f"{window.document_id}/{window.paragraph_id} "
                        f"({p[1] - p[0] + 1} tokens): {window.text[char_start:char_end][:80]!r}"
                    )
            train_stats["too_wide_positives_dropped"] = (
                train_stats.get("too_wide_positives_dropped", 0) + len(window.positives) - len(kept)
            )
            window.positives = kept
    for example in too_wide_examples:
        print(f"WARNING dropped over-long entity {example}", file=sys.stderr, flush=True)
    # A correction window whose only span was too wide has nothing left to learn from.
    train_windows = [
        w for w in train_windows
        if not w.labelled_only or w.positives
        or any(end - start + 1 <= args.max_span_tokens for start, end in w.negative_spans)
    ]

    Model = create_model_class()
    model = Model(
        args.encoder,
        projection_size=args.projection_size,
        max_span_tokens=args.max_span_tokens,
    ).to(device)
    encoder_parameters = list(model.encoder.parameters())
    encoder_parameter_ids = {id(parameter) for parameter in encoder_parameters}
    head_parameters = [
        parameter for parameter in model.parameters() if id(parameter) not in encoder_parameter_ids
    ]
    optimizer = torch.optim.AdamW(
        [
            {"params": encoder_parameters, "lr": args.learning_rate},
            {"params": head_parameters, "lr": args.head_learning_rate},
        ],
        weight_decay=args.weight_decay,
    )
    batches_per_epoch = math.ceil(len(train_windows) / args.batch_size)
    optimizer_steps = math.ceil(batches_per_epoch / args.gradient_accumulation_steps) * args.epochs
    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=round(optimizer_steps * args.warmup_ratio),
        num_training_steps=optimizer_steps,
    )
    label_batch_cpu = tokenizer(
        descriptions, padding=True, truncation=True, max_length=64, return_tensors="pt"
    )
    generator = torch.Generator().manual_seed(args.seed)
    use_bf16 = args.device == "cuda" and torch.cuda.is_bf16_supported()
    output_dir = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    training_log: list[dict[str, Any]] = []
    best_f1 = -1.0
    global_step = 0

    print(
        json.dumps(
            {
                "encoder": args.encoder,
                "train_records": len(train_records),
                "dev_records": len(dev_records),
                "train_tokenization": train_stats,
                "labels": labels,
                "device": str(device),
                "bf16": use_bf16,
                "optimizer_steps": optimizer_steps,
            },
            indent=2,
        ),
        flush=True,
    )

    for epoch in range(1, args.epochs + 1):
        model.train()
        order = list(range(len(train_windows)))
        random.shuffle(order)
        optimizer.zero_grad(set_to_none=True)
        epoch_loss = 0.0
        batch_count = 0
        for batch_number, start in enumerate(range(0, len(order), args.batch_size), 1):
            windows = [train_windows[index] for index in order[start : start + args.batch_size]]
            padded = tokenizer.pad(
                {
                    "input_ids": [window.input_ids for window in windows],
                    "attention_mask": [window.attention_mask for window in windows],
                },
                return_tensors="pt",
            )
            candidate_batches: list[list[tuple[int, int]]] = []
            target_batches: list[Any] = []
            for window in windows:
                candidates, positives = build_training_candidates(
                    window,
                    max_span_tokens=args.max_span_tokens,
                    negative_ratio=args.negative_ratio,
                    zero_positive_negatives=args.zero_positive_negatives,
                    generator=generator,
                )
                too_wide = [span for span in positives if span[1] - span[0] + 1 > args.max_span_tokens]
                if too_wide:
                    raise ValueError(
                        f"Gold span exceeds --max-span-tokens in {window.document_id}/"
                        f"{window.paragraph_id}: {too_wide[0]}"
                    )
                targets = torch.zeros((len(candidates), len(labels)), dtype=torch.float32)
                candidate_index = {span: index for index, span in enumerate(candidates)}
                for span, values in positives.items():
                    for label_index, score in values:
                        targets[candidate_index[span], label_index] = score
                candidate_batches.append(candidates)
                target_batches.append(targets.to(device))

            label_batch = {key: value.to(device) for key, value in label_batch_cpu.items()}
            with torch.autocast(
                device_type=args.device,
                dtype=torch.bfloat16 if use_bf16 else torch.float32,
                enabled=use_bf16,
            ):
                logits = model(
                    input_ids=padded["input_ids"].to(device),
                    attention_mask=padded["attention_mask"].to(device),
                    label_batch=label_batch,
                    candidates=candidate_batches,
                )
                losses = []
                for window, scores, targets in zip(windows, logits, target_batches):
                    raw = F.binary_cross_entropy_with_logits(scores, targets, reduction="none")
                    weights = 1.0 + (args.positive_weight - 1.0) * (targets > 0).float()
                    # Record-level weight upweights reviewed silver over teacher labels.
                    losses.append((raw * weights).mean() * window.weight)
                loss = torch.stack(losses).mean() / args.gradient_accumulation_steps
            loss.backward()
            epoch_loss += float(loss.detach()) * args.gradient_accumulation_steps
            batch_count += 1
            should_step = (
                batch_number % args.gradient_accumulation_steps == 0
                or start + args.batch_size >= len(order)
            )
            if should_step:
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                global_step += 1

        low_threshold = min(args.dev_thresholds)
        dev_predictions = predict_records(
            model,
            tokenizer,
            dev_records,
            labels=labels,
            descriptions=descriptions,
            device=device,
            threshold=low_threshold,
            max_length=args.max_length,
            stride=args.stride,
            max_span_tokens=args.max_span_tokens,
        )
        threshold_results: list[dict[str, Any]] = []
        for threshold in args.dev_thresholds:
            filtered = [
                {
                    **record,
                    "predictions": [
                        entity
                        for entity in record["predictions"]
                        if float(entity["score"]) >= threshold
                    ],
                }
                for record in dev_predictions
            ]
            report = evaluate(dev_records, filtered)
            threshold_results.append(
                {
                    "threshold": threshold,
                    "exact_span_and_type": report["exact_span_and_type"],
                    "exact_boundary_only": report["exact_boundary_only"],
                    "nested_span_and_type": report["nested_span_and_type"],
                }
            )
        best = max(threshold_results, key=lambda item: item["exact_span_and_type"]["f1"])
        epoch_record = {
            "epoch": epoch,
            "global_step": global_step,
            "mean_train_loss": epoch_loss / max(batch_count, 1),
            "best_dev": best,
            "threshold_results": threshold_results,
        }
        training_log.append(epoch_record)
        print(json.dumps(epoch_record, indent=2), flush=True)
        write_jsonl(output_dir / f"dev_predictions_epoch_{epoch:02d}.jsonl", dev_predictions)
        current_f1 = float(best["exact_span_and_type"]["f1"])
        if current_f1 > best_f1:
            best_f1 = current_f1
            model.save_student(
                output_dir / "model-best",
                tokenizer,
                {
                    "created_at": utc_now(),
                    "base_encoder": args.encoder,
                    "labels": labels,
                    "label_descriptions": descriptions,
                    "selected_dev_threshold": best["threshold"],
                    "best_dev_exact_f1": best_f1,
                    "training_epoch": epoch,
                    "max_length": args.max_length,
                    "stride": args.stride,
                },
            )
        (output_dir / "training_log.json").write_text(
            json.dumps(training_log, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )

    model.save_student(
        output_dir / "model-last",
        tokenizer,
        {
            "created_at": utc_now(),
            "base_encoder": args.encoder,
            "labels": labels,
            "label_descriptions": descriptions,
            "selected_dev_threshold": training_log[-1]["best_dev"]["threshold"],
            "best_dev_exact_f1": training_log[-1]["best_dev"]["exact_span_and_type"]["f1"],
            "training_epoch": args.epochs,
            "max_length": args.max_length,
            "stride": args.stride,
        },
    )
    print(f"Best student: {output_dir / 'model-best'} dev_f1={best_f1:.6f}", flush=True)


if __name__ == "__main__":
    main()
