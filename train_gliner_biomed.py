#!/usr/bin/env python3
"""Fine-tune GLiNER-BioMed on the exported Alzheimer training split."""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import Any

import numpy as np


DEFAULT_MODEL = "urchade/gliner_large_bio-v0.1"


def load_json(path: Path) -> list[dict[str, Any]]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, list):
        raise ValueError(f"Expected a JSON array in {path}")
    return value


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Fine-tune GLiNER-BioMed.")
    parser.add_argument("--train", type=Path, required=True)
    parser.add_argument("--dev", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--max-steps", type=int, default=1000)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--gradient-accumulation-steps", type=int, default=2)
    parser.add_argument("--learning-rate", type=float, default=1e-5)
    parser.add_argument("--other-learning-rate", type=float, default=5e-5)
    parser.add_argument("--warmup-ratio", type=float, default=0.1)
    parser.add_argument("--save-steps", type=int, default=100)
    parser.add_argument("--seed", type=int, default=13)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    try:
        import torch
        from gliner import GLiNER
    except ImportError as exc:
        raise SystemExit("Install gliner>=0.2.29 before training") from exc

    if not torch.cuda.is_available():
        raise SystemExit("CUDA is required for this training configuration")
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)

    train_data = load_json(args.train)
    dev_data = load_json(args.dev)
    if not train_data or not dev_data:
        raise SystemExit("Training and development datasets must both be non-empty")
    args.output_dir.mkdir(parents=True, exist_ok=True)

    run_config = {
        "base_model": args.model,
        "train_file": str(args.train.resolve()),
        "dev_file": str(args.dev.resolve()),
        "train_examples": len(train_data),
        "dev_examples": len(dev_data),
        "max_steps": args.max_steps,
        "batch_size": args.batch_size,
        "gradient_accumulation_steps": args.gradient_accumulation_steps,
        "learning_rate": args.learning_rate,
        "other_learning_rate": args.other_learning_rate,
        "warmup_ratio": args.warmup_ratio,
        "save_steps": args.save_steps,
        "seed": args.seed,
        "bf16": True,
    }
    (args.output_dir / "training_run.json").write_text(
        json.dumps(run_config, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(run_config, indent=2), flush=True)

    model = GLiNER.from_pretrained(args.model)
    model.train_model(
        train_dataset=train_data,
        eval_dataset=dev_data,
        output_dir=str(args.output_dir),
        max_steps=args.max_steps,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        learning_rate=args.learning_rate,
        others_lr=args.other_learning_rate,
        weight_decay=0.01,
        others_weight_decay=0.01,
        lr_scheduler_type="linear",
        warmup_ratio=args.warmup_ratio,
        save_steps=args.save_steps,
        eval_steps=args.save_steps,
        save_strategy="steps",
        eval_strategy="steps",
        logging_steps=10,
        save_total_limit=3,
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        bf16=True,
        report_to="none",
        dataloader_num_workers=0,
        seed=args.seed,
        data_seed=args.seed,
    )
    # Save a stable final path in addition to any Trainer checkpoints.
    final_dir = args.output_dir / "model-final"
    model.save_pretrained(final_dir)
    print(f"Final GLiNER model: {final_dir}", flush=True)


if __name__ == "__main__":
    main()
