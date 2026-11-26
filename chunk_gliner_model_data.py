#!/usr/bin/env python3
"""Window GLiNER model data without losing annotated entity spans.

GLiNER truncates pre-tokenized examples longer than the checkpoint's
``config.max_len``.  This utility creates overlapping token windows and
rewrites inclusive entity indices relative to each window.  It validates that
every source annotation is represented in at least one output window.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


SPLITS = ("train", "dev", "test")


def load_records(path: Path) -> list[dict[str, Any]]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, list):
        raise ValueError(f"Expected a JSON array in {path}")
    return value


def validate_record(record: dict[str, Any], record_index: int) -> None:
    tokens = record.get("tokenized_text")
    entities = record.get("ner")
    if not isinstance(tokens, list) or not all(isinstance(token, str) for token in tokens):
        raise ValueError(f"Record {record_index}: tokenized_text must be a list of strings")
    if not isinstance(entities, list):
        raise ValueError(f"Record {record_index}: ner must be a list")
    for entity_index, entity in enumerate(entities):
        if not isinstance(entity, list) or len(entity) != 3:
            raise ValueError(
                f"Record {record_index}, entity {entity_index}: expected [start, end, label]"
            )
        start, end, label = entity
        if not isinstance(start, int) or not isinstance(end, int) or not isinstance(label, str):
            raise ValueError(
                f"Record {record_index}, entity {entity_index}: invalid value types"
            )
        if start < 0 or end < start or end >= len(tokens):
            raise ValueError(
                f"Record {record_index}, entity {entity_index}: invalid inclusive span "
                f"[{start}, {end}] for {len(tokens)} tokens"
            )


def base_windows(token_count: int, max_tokens: int, overlap_tokens: int) -> list[tuple[int, int]]:
    if token_count == 0:
        return [(0, 0)]
    step = max_tokens - overlap_tokens
    windows: list[tuple[int, int]] = []
    for start in range(0, token_count, step):
        end = min(start + max_tokens, token_count)
        windows.append((start, end))
        if end == token_count:
            break
    return windows


def recovery_window(
    entity_start: int,
    entity_end: int,
    token_count: int,
    max_tokens: int,
) -> tuple[int, int]:
    width = entity_end - entity_start + 1
    if width > max_tokens:
        raise ValueError(
            f"Entity [{entity_start}, {entity_end}] is {width} tokens wide, "
            f"exceeding --max-tokens={max_tokens}"
        )
    start = min(entity_start, max(0, token_count - max_tokens))
    start = max(start, entity_end - max_tokens + 1)
    end = min(start + max_tokens, token_count)
    return start, end


def chunk_record(
    record: dict[str, Any],
    *,
    max_tokens: int,
    overlap_tokens: int,
) -> tuple[list[dict[str, Any]], int]:
    tokens: list[str] = record["tokenized_text"]
    entities: list[list[Any]] = record["ner"]
    windows = base_windows(len(tokens), max_tokens, overlap_tokens)
    recovery_count = 0

    for entity_start, entity_end, _ in entities:
        if not any(start <= entity_start and entity_end < end for start, end in windows):
            window = recovery_window(entity_start, entity_end, len(tokens), max_tokens)
            if window not in windows:
                windows.append(window)
                recovery_count += 1

    windows.sort()
    covered = [False] * len(entities)
    chunks: list[dict[str, Any]] = []
    for window_start, window_end in windows:
        chunk_entities: list[list[Any]] = []
        for entity_index, (entity_start, entity_end, label) in enumerate(entities):
            if window_start <= entity_start and entity_end < window_end:
                chunk_entities.append(
                    [entity_start - window_start, entity_end - window_start, label]
                )
                covered[entity_index] = True
        chunks.append(
            {
                "tokenized_text": tokens[window_start:window_end],
                "ner": chunk_entities,
            }
        )

    missing = [index for index, is_covered in enumerate(covered) if not is_covered]
    if missing:
        raise AssertionError(f"Chunking lost source entity indices: {missing}")
    return chunks, recovery_count


def write_jsonl(path: Path, records: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--max-tokens", type=int, default=240)
    parser.add_argument("--overlap-tokens", type=int, default=40)
    args = parser.parse_args()
    if args.max_tokens < 1:
        parser.error("--max-tokens must be positive")
    if not 0 <= args.overlap_tokens < args.max_tokens:
        parser.error("--overlap-tokens must be in [0, --max-tokens)")
    return args


def main() -> int:
    args = parse_args()
    input_gliner = args.input_dir.resolve() / "gliner"
    output_gliner = args.output_dir.resolve() / "gliner"
    output_gliner.mkdir(parents=True, exist_ok=True)
    summary: dict[str, Any] = {
        "input_dir": str(args.input_dir.resolve()),
        "output_dir": str(args.output_dir.resolve()),
        "max_tokens": args.max_tokens,
        "overlap_tokens": args.overlap_tokens,
        "splits": {},
    }

    for split in SPLITS:
        source = input_gliner / f"{split}.json"
        if not source.is_file():
            raise SystemExit(f"Input file not found: {source}")
        records = load_records(source)
        chunks: list[dict[str, Any]] = []
        recovery_windows = 0
        for record_index, record in enumerate(records):
            validate_record(record, record_index)
            record_chunks, added = chunk_record(
                record,
                max_tokens=args.max_tokens,
                overlap_tokens=args.overlap_tokens,
            )
            chunks.extend(record_chunks)
            recovery_windows += added

        output_json = output_gliner / f"{split}.json"
        output_json.write_text(
            json.dumps(chunks, ensure_ascii=False, separators=(",", ":")) + "\n",
            encoding="utf-8",
        )
        write_jsonl(output_gliner / f"{split}.jsonl", chunks)
        summary["splits"][split] = {
            "source_examples": len(records),
            "source_entities": sum(len(record["ner"]) for record in records),
            "source_examples_over_limit": sum(
                len(record["tokenized_text"]) > args.max_tokens for record in records
            ),
            "chunk_examples": len(chunks),
            "chunk_entity_occurrences": sum(len(record["ner"]) for record in chunks),
            "maximum_chunk_tokens": max(
                (len(record["tokenized_text"]) for record in chunks), default=0
            ),
            "recovery_windows": recovery_windows,
        }

    summary_path = args.output_dir.resolve() / "chunking_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
