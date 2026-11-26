#!/usr/bin/env python3
"""Run a nested zero-shot GLiNER baseline on canonical NER paragraphs."""

from __future__ import annotations

import argparse
import json
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


DEFAULT_MODEL = "urchade/gliner_large_bio-v0.1"


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    with path.open(encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            try:
                value = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON at {path}:{line_number}") from exc
            if not isinstance(value, dict):
                raise ValueError(f"Record at {path}:{line_number} is not an object")
            records.append(value)
    return records


def load_labels(path: Path) -> tuple[list[str], dict[str, str]]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    mapping = payload.get("labels")
    if not isinstance(mapping, dict) or not mapping:
        raise ValueError("Label map must contain a non-empty 'labels' object")
    broad_to_prompt = {str(key): str(value).strip() for key, value in mapping.items()}
    if len(set(broad_to_prompt.values())) != len(broad_to_prompt):
        raise ValueError("GLiNER prompt labels must be unique")
    return list(broad_to_prompt.values()), {value: key for key, value in broad_to_prompt.items()}


def normalize_prediction(
    raw: dict[str, Any], *, text: str, prompt_to_broad: dict[str, str]
) -> dict[str, Any]:
    try:
        start, end = int(raw["start"]), int(raw["end"])
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError(f"GLiNER returned invalid offsets: {raw!r}") from exc
    label = str(raw.get("label") or "")
    if label not in prompt_to_broad:
        raise ValueError(f"GLiNER returned an unknown prompted label: {label!r}")
    if start < 0 or end <= start or end > len(text):
        raise ValueError(f"GLiNER returned invalid character span [{start}, {end})")
    predicted_text = str(raw.get("text") or text[start:end])
    if predicted_text != text[start:end]:
        raise ValueError(
            f"GLiNER span text mismatch: {predicted_text!r} != {text[start:end]!r}"
        )
    return {
        "start_char": start,
        "end_char": end,
        "text": predicted_text,
        "broad_type": prompt_to_broad[label],
        "score": float(raw.get("score") or 0.0),
        "prompt_label": label,
    }


def word_chunks(text: str, max_words: int, overlap_words: int) -> list[tuple[int, int]]:
    """Return overlapping, whitespace-token-based character windows.

    GLiNER v0.1 truncates inputs above its configured token limit. Conservative
    word windows keep every request below that limit, while overlap preserves
    entities and context near a window boundary.
    """
    words = list(re.finditer(r"\S+", text))
    if not words or len(words) <= max_words:
        return [(0, len(text))]
    stride = max_words - overlap_words
    chunks: list[tuple[int, int]] = []
    for word_start in range(0, len(words), stride):
        word_end = min(word_start + max_words, len(words))
        char_start = words[word_start].start()
        char_end = words[word_end - 1].end()
        chunks.append((char_start, char_end))
        if word_end == len(words):
            break
    return chunks


def predict_text(
    model: Any,
    *,
    text: str,
    prompt_labels: list[str],
    prompt_to_broad: dict[str, str],
    threshold: float,
    chunk_words: int,
    chunk_overlap_words: int,
) -> tuple[list[dict[str, Any]], int]:
    """Predict one paragraph without model-side truncation and merge overlaps."""
    chunks = word_chunks(text, chunk_words, chunk_overlap_words)
    merged: dict[tuple[int, int, str], dict[str, Any]] = {}
    for char_start, char_end in chunks:
        chunk_text = text[char_start:char_end]
        raw_predictions = model.predict_entities(
            chunk_text,
            prompt_labels,
            threshold=threshold,
            flat_ner=False,
            multi_label=False,
        )
        for raw in raw_predictions:
            prediction = normalize_prediction(
                raw, text=chunk_text, prompt_to_broad=prompt_to_broad
            )
            prediction["start_char"] += char_start
            prediction["end_char"] += char_start
            prediction["text"] = text[prediction["start_char"] : prediction["end_char"]]
            key = (
                prediction["start_char"],
                prediction["end_char"],
                prediction["broad_type"],
            )
            previous = merged.get(key)
            if previous is None or prediction["score"] > previous["score"]:
                merged[key] = prediction
    predictions = sorted(
        merged.values(),
        key=lambda item: (item["start_char"], -item["end_char"], item["broad_type"]),
    )
    return predictions, len(chunks)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run nested zero-shot GLiNER-BioMed.")
    parser.add_argument("--input", type=Path, required=True, help="Canonical split JSONL")
    parser.add_argument("--label-map", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument(
        "--chunk-words",
        type=int,
        default=180,
        help="Maximum whitespace-delimited words per inference window",
    )
    parser.add_argument(
        "--chunk-overlap-words",
        type=int,
        default=40,
        help="Overlapping words between consecutive inference windows",
    )
    args = parser.parse_args()
    if not 0.0 <= args.threshold <= 1.0:
        parser.error("--threshold must be between 0 and 1")
    if args.chunk_words < 1:
        parser.error("--chunk-words must be positive")
    if not 0 <= args.chunk_overlap_words < args.chunk_words:
        parser.error("--chunk-overlap-words must be non-negative and below --chunk-words")
    return args


def main() -> None:
    args = parse_args()
    try:
        from gliner import GLiNER
    except ImportError as exc:
        raise SystemExit("GLiNER is not installed; install gliner>=0.2.29") from exc

    records = read_jsonl(args.input)
    prompt_labels, prompt_to_broad = load_labels(args.label_map)
    model = GLiNER.from_pretrained(args.model)
    model = model.to(args.device)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    metadata_path = args.output.with_suffix(args.output.suffix + ".metadata.json")

    entity_count = 0
    total_chunks = 0
    chunked_paragraphs = 0
    with args.output.open("w", encoding="utf-8", newline="\n") as stream:
        for position, record in enumerate(records, 1):
            text = str(record["text"])
            predictions, chunk_count = predict_text(
                model,
                text=text,
                prompt_labels=prompt_labels,
                prompt_to_broad=prompt_to_broad,
                threshold=args.threshold,
                chunk_words=args.chunk_words,
                chunk_overlap_words=args.chunk_overlap_words,
            )
            total_chunks += chunk_count
            chunked_paragraphs += int(chunk_count > 1)
            output_record = {
                "document_id": record["document_id"],
                "paragraph_id": record["paragraph_id"],
                "text": text,
                "predictions": predictions,
            }
            stream.write(json.dumps(output_record, ensure_ascii=False, separators=(",", ":")) + "\n")
            stream.flush()
            entity_count += len(predictions)
            print(
                f"[{position}/{len(records)}] {record['document_id']}/"
                f"{record['paragraph_id']} chunks={chunk_count} predictions={len(predictions)}",
                flush=True,
            )

    metadata = {
        "generated_at": utc_now(),
        "model": args.model,
        "device": args.device,
        "threshold": args.threshold,
        "nested_ner": True,
        "multi_label": False,
        "input": str(args.input.resolve()),
        "label_map": str(args.label_map.resolve()),
        "output": str(args.output.resolve()),
        "paragraph_count": len(records),
        "prediction_count": entity_count,
        "chunk_words": args.chunk_words,
        "chunk_overlap_words": args.chunk_overlap_words,
        "total_chunks": total_chunks,
        "chunked_paragraphs": chunked_paragraphs,
    }
    metadata_path.write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(json.dumps(metadata, indent=2), flush=True)


if __name__ == "__main__":
    main()
