#!/usr/bin/env python3
"""Run a trained label-conditioned PubMedBERT student on canonical JSONL."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from pubmedbert_label_span_model import create_model_class, predict_records, read_jsonl


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the PubMedBERT zero-shot NER student.")
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--threshold", type=float)
    parser.add_argument(
        "--label-map",
        type=Path,
        help="Optional replacement labels for held-out/open-vocabulary evaluation",
    )
    parser.add_argument("--batch-size", type=int, default=4)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    try:
        import torch
        from transformers import AutoTokenizer
    except ImportError as exc:
        raise SystemExit("Install torch and transformers to run the student") from exc
    if args.device == "cuda" and not torch.cuda.is_available():
        raise SystemExit("CUDA was requested but is unavailable")
    device = torch.device(args.device)
    Model = create_model_class()
    model, config = Model.load_student(args.model, device)
    tokenizer = AutoTokenizer.from_pretrained(args.model / "tokenizer", use_fast=True)

    if args.label_map:
        payload = json.loads(args.label_map.read_text(encoding="utf-8"))
        mapping = payload.get("labels")
        if not isinstance(mapping, dict) or not mapping:
            raise ValueError("Replacement label map requires a non-empty labels object")
        labels = [str(item) for item in mapping]
        descriptions = [str(mapping[item]) for item in mapping]
    else:
        labels = list(config["labels"])
        descriptions = list(config["label_descriptions"])

    threshold = (
        float(args.threshold)
        if args.threshold is not None
        else float(config["selected_dev_threshold"])
    )
    records = read_jsonl(args.input)
    predictions = predict_records(
        model,
        tokenizer,
        records,
        labels=labels,
        descriptions=descriptions,
        device=device,
        threshold=threshold,
        max_length=int(config["max_length"]),
        stride=int(config["stride"]),
        max_span_tokens=int(config["max_span_tokens"]),
        batch_size=args.batch_size,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8", newline="\n") as stream:
        for record in predictions:
            stream.write(json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n")
    metadata = {
        "model": str(args.model.resolve()),
        "input": str(args.input.resolve()),
        "output": str(args.output.resolve()),
        "device": args.device,
        "threshold": threshold,
        "labels": dict(zip(labels, descriptions)),
        "paragraphs": len(predictions),
        "predictions": sum(len(record["predictions"]) for record in predictions),
    }
    args.output.with_suffix(args.output.suffix + ".metadata.json").write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(json.dumps(metadata, indent=2), flush=True)


if __name__ == "__main__":
    main()
