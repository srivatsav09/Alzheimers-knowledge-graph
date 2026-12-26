#!/usr/bin/env python3
"""Label-conditioned nested span model with a shared BiomedBERT encoder.

The model is intentionally not a fixed 14-way token classifier. Text spans
and natural-language label descriptions are embedded in the same space, so a
saved student can be evaluated with new label descriptions.
"""

from __future__ import annotations

import json
import math
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Sequence


DEFAULT_ENCODER = "microsoft/BiomedNLP-BiomedBERT-base-uncased-abstract-fulltext"


def load_label_map(path: Path) -> tuple[list[str], list[str]]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    mapping = payload.get("labels")
    if not isinstance(mapping, dict) or not mapping:
        raise ValueError("Label map requires a non-empty 'labels' object")
    labels = [str(label) for label in mapping]
    descriptions = [str(mapping[label]).strip() for label in mapping]
    if any(not item for item in descriptions):
        raise ValueError("Every label needs a non-empty natural-language description")
    return labels, descriptions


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


def enumerate_spans(valid_tokens: Sequence[int], max_span_tokens: int) -> list[tuple[int, int]]:
    """Enumerate inclusive token spans without crossing special-token gaps."""
    spans: list[tuple[int, int]] = []
    for left_index, start in enumerate(valid_tokens):
        for width, end in enumerate(valid_tokens[left_index : left_index + max_span_tokens], 1):
            if end != start + width - 1:
                break
            spans.append((start, end))
    return spans


def char_entity_to_token_span(
    offsets: Sequence[Sequence[int]], start_char: int, end_char: int
) -> tuple[int, int] | None:
    starts = [index for index, pair in enumerate(offsets) if int(pair[0]) == start_char and pair[1] > pair[0]]
    ends = [index for index, pair in enumerate(offsets) if int(pair[1]) == end_char and pair[1] > pair[0]]
    if not starts or not ends:
        return None
    start, end = starts[0], ends[-1]
    if start > end:
        return None
    return start, end


@dataclass
class TokenWindow:
    document_id: str
    paragraph_id: str
    text: str
    input_ids: list[int]
    attention_mask: list[int]
    offsets: list[tuple[int, int]]
    positives: list[tuple[int, int, int, float]]
    ignore_spans: set[tuple[int, int]] = field(default_factory=set)
    weight: float = 1.0
    # Correction records label only some spans: then only these (plus positives) are negatives.
    labelled_only: bool = False
    negative_spans: set[tuple[int, int]] = field(default_factory=set)


def tokenize_records(
    records: Iterable[dict[str, Any]],
    *,
    tokenizer: Any,
    label_to_index: dict[str, int],
    max_length: int,
    stride: int,
) -> tuple[list[TokenWindow], dict[str, int]]:
    windows: list[TokenWindow] = []
    stats = {"records": 0, "windows": 0, "entities": 0, "aligned_entities": 0}
    for record in records:
        stats["records"] += 1
        text = str(record["text"])
        encoded = tokenizer(
            text,
            truncation=True,
            max_length=max_length,
            stride=stride,
            return_overflowing_tokens=True,
            return_offsets_mapping=True,
        )
        entities = record.get("entities") or []
        stats["entities"] += len(entities)
        recovered: set[int] = set()
        for window_index, (ids, mask, raw_offsets) in enumerate(
            zip(encoded["input_ids"], encoded["attention_mask"], encoded["offset_mapping"])
        ):
            offsets = [(int(pair[0]), int(pair[1])) for pair in raw_offsets]
            positives: list[tuple[int, int, int, float]] = []
            unaligned_overlaps: list[tuple[int, int]] = []
            for entity_index, entity in enumerate(entities):
                label = str(entity.get("broad_type") or "")
                if label not in label_to_index:
                    raise ValueError(f"Unknown broad_type {label!r}")
                token_span = char_entity_to_token_span(
                    offsets, int(entity["start_char"]), int(entity["end_char"])
                )
                if token_span is None:
                    # Boundaries fall inside a token: never a positive, never a negative.
                    overlap = overlapping_token_span(
                        offsets, int(entity["start_char"]), int(entity["end_char"])
                    )
                    if overlap is not None:
                        unaligned_overlaps.append(overlap)
                    continue
                recovered.add(entity_index)
                positives.append(
                    (
                        token_span[0],
                        token_span[1],
                        label_to_index[label],
                        float(entity.get("target_score", 1.0)),
                    )
                )
            ignore_token_spans: set[tuple[int, int]] = set()
            for ignored in record.get("ignore_spans") or []:
                token_span = char_entity_to_token_span(
                    offsets, int(ignored["start_char"]), int(ignored["end_char"])
                )
                if token_span is not None:
                    ignore_token_spans.add(token_span)
            ignore_token_spans.update(unaligned_overlaps)
            stats["ignore_spans"] = stats.get("ignore_spans", 0) + len(ignore_token_spans)
            labelled_only = bool(record.get("labelled_spans_only"))
            negative_token_spans: set[tuple[int, int]] = set()
            for negative in record.get("negative_spans") or []:
                token_span = char_entity_to_token_span(
                    offsets, int(negative["start_char"]), int(negative["end_char"])
                )
                if token_span is not None:
                    negative_token_spans.add(token_span)
            if labelled_only and not positives and not negative_token_spans:
                stats["labelled_only_windows_without_spans"] = stats.get("labelled_only_windows_without_spans", 0) + 1
                continue
            windows.append(
                TokenWindow(
                    document_id=str(record["document_id"]),
                    paragraph_id=str(record["paragraph_id"]),
                    text=text,
                    input_ids=list(ids),
                    attention_mask=list(mask),
                    offsets=offsets,
                    positives=positives,
                    ignore_spans=ignore_token_spans,
                    weight=float(record.get("sample_weight", 1.0)),
                    labelled_only=labelled_only,
                    negative_spans=negative_token_spans,
                )
            )
            stats["windows"] += 1
        stats["aligned_entities"] += len(recovered)
        if len(recovered) != len(entities):
            missing = len(entities) - len(recovered)
            stats["unaligned_entities"] = stats.get("unaligned_entities", 0) + missing
            if stats.get("unaligned_warnings", 0) < 20:
                stats["unaligned_warnings"] = stats.get("unaligned_warnings", 0) + 1
                examples = [
                    repr(text[int(entities[i]["start_char"]) : int(entities[i]["end_char"])])
                    for i in range(len(entities))
                    if i not in recovered
                ][:3]
                print(
                    f"WARNING {record['document_id']}/{record['paragraph_id']}: "
                    f"{missing} entities do not align to token boundaries and were "
                    f"skipped as positives (ignored as negatives): {', '.join(examples)}",
                    file=sys.stderr,
                    flush=True,
                )
    return windows, stats


def overlapping_token_span(
    offsets: Sequence[Sequence[int]], start_char: int, end_char: int
) -> tuple[int, int] | None:
    """Smallest token span covering any character of [start_char, end_char)."""
    covered = [
        index
        for index, pair in enumerate(offsets)
        if pair[1] > pair[0] and int(pair[0]) < end_char and int(pair[1]) > start_char
    ]
    if not covered:
        return None
    return covered[0], covered[-1]


def build_training_candidates(
    window: TokenWindow,
    *,
    max_span_tokens: int,
    negative_ratio: int,
    zero_positive_negatives: int,
    generator: Any,
) -> tuple[list[tuple[int, int]], dict[tuple[int, int], list[tuple[int, float]]]]:
    import torch

    valid = [index for index, (start, end) in enumerate(window.offsets) if end > start]
    all_candidates = enumerate_spans(valid, max_span_tokens)
    positive_by_span: dict[tuple[int, int], list[tuple[int, float]]] = {}
    for start, end, label_index, score in window.positives:
        positive_by_span.setdefault((start, end), []).append((label_index, score))
    positive_spans = list(positive_by_span)
    if window.labelled_only:
        candidate_set = set(all_candidates)
        negatives = sorted(s for s in window.negative_spans if s in candidate_set and s not in positive_by_span)
        # Reviewers confirmed the exact boundaries, so other spans over the same mention are wrong:
        # spans that cross a positive, contain it, or drop its first words ("cognitive complaints"
        # inside "subjective cognitive complaints"). Other inner spans may be nested entities
        # ("Aβ" in "Aβ PET"), so they stay unlabelled.
        def wrong_boundary(span: tuple[int, int], positive: tuple[int, int]) -> bool:
            (s, e), (ps, pe) = span, positive
            if span == positive or e < ps or s > pe:
                return False
            inside = ps <= s and e <= pe
            return not inside or (e == pe and s > ps)
        explicit = set(negatives)
        boundary = [
            span for span in all_candidates
            if span not in positive_by_span and span not in explicit
            and any(wrong_boundary(span, positive) for positive in positive_spans)
        ]
        limit = len(positive_spans) * negative_ratio
        if len(boundary) > limit:
            order = torch.randperm(len(boundary), generator=generator)[:limit]
            boundary = [boundary[int(index)] for index in sorted(order.tolist())]
        return [*positive_spans, *negatives, *boundary], positive_by_span
    # Uncertain teacher spans are neither positives nor negatives.
    negative_spans = [
        span
        for span in all_candidates
        if span not in positive_by_span and span not in window.ignore_spans
    ]
    target_negative_count = (
        max(len(positive_spans) * negative_ratio, 1)
        if positive_spans
        else zero_positive_negatives
    )
    if len(negative_spans) > target_negative_count:
        order = torch.randperm(len(negative_spans), generator=generator)[:target_negative_count]
        negative_spans = [negative_spans[int(index)] for index in order]
    candidates = [*positive_spans, *negative_spans]
    return candidates, positive_by_span


def create_model_class() -> type:
    import torch
    from torch import nn
    from transformers import AutoModel

    class LabelConditionedSpanModel(nn.Module):
        def __init__(
            self,
            encoder_name: str,
            *,
            projection_size: int = 256,
            max_span_tokens: int = 16,
            dropout: float = 0.1,
        ) -> None:
            super().__init__()
            self.encoder_name = encoder_name
            self.encoder = AutoModel.from_pretrained(encoder_name)
            hidden = int(self.encoder.config.hidden_size)
            self.max_span_tokens = max_span_tokens
            self.projection_size = projection_size
            self.width_embedding = nn.Embedding(max_span_tokens + 1, 32)
            self.span_projection = nn.Sequential(
                nn.Linear(hidden * 3 + 32, projection_size),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(projection_size, projection_size),
            )
            self.label_projection = nn.Sequential(
                nn.Linear(hidden, projection_size),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(projection_size, projection_size),
            )
            self.logit_scale = nn.Parameter(torch.tensor(math.log(10.0)))

        def encode_labels(self, label_batch: dict[str, Any]) -> Any:
            encoded = self.encoder(**label_batch).last_hidden_state[:, 0]
            return torch.nn.functional.normalize(self.label_projection(encoded), dim=-1)

        def score_spans(
            self,
            hidden: Any,
            candidates: Sequence[tuple[int, int]],
            label_embeddings: Any,
        ) -> Any:
            if not candidates:
                return hidden.new_zeros((0, label_embeddings.shape[0]))
            starts = torch.tensor([item[0] for item in candidates], device=hidden.device)
            ends = torch.tensor([item[1] for item in candidates], device=hidden.device)
            means = torch.stack([hidden[start : end + 1].mean(dim=0) for start, end in candidates])
            widths = (ends - starts + 1).clamp(max=self.max_span_tokens)
            features = torch.cat(
                [hidden[starts], hidden[ends], means, self.width_embedding(widths)], dim=-1
            )
            spans = torch.nn.functional.normalize(self.span_projection(features), dim=-1)
            scale = self.logit_scale.exp().clamp(max=100.0)
            return scale * spans @ label_embeddings.transpose(0, 1)

        def forward(
            self,
            *,
            input_ids: Any,
            attention_mask: Any,
            label_batch: dict[str, Any],
            candidates: Sequence[Sequence[tuple[int, int]]],
        ) -> list[Any]:
            text_hidden = self.encoder(
                input_ids=input_ids, attention_mask=attention_mask
            ).last_hidden_state
            label_embeddings = self.encode_labels(label_batch)
            return [
                self.score_spans(text_hidden[index], spans, label_embeddings)
                for index, spans in enumerate(candidates)
            ]

        def save_student(self, output_dir: Path, tokenizer: Any, metadata: dict[str, Any]) -> None:
            output_dir.mkdir(parents=True, exist_ok=True)
            self.encoder.save_pretrained(output_dir / "encoder")
            tokenizer.save_pretrained(output_dir / "tokenizer")
            torch.save(
                {
                    "span_projection": self.span_projection.state_dict(),
                    "label_projection": self.label_projection.state_dict(),
                    "width_embedding": self.width_embedding.state_dict(),
                    "logit_scale": self.logit_scale.detach().cpu(),
                },
                output_dir / "span_label_head.pt",
            )
            config = {
                **metadata,
                "encoder_name": str((output_dir / "encoder").resolve()),
                "projection_size": self.projection_size,
                "max_span_tokens": self.max_span_tokens,
                "architecture": "shared_biomedbert_label_conditioned_span_model_v1",
            }
            (output_dir / "student_config.json").write_text(
                json.dumps(config, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
            )

        @classmethod
        def load_student(cls, model_dir: Path, device: Any) -> tuple[Any, dict[str, Any]]:
            config = json.loads((model_dir / "student_config.json").read_text(encoding="utf-8"))
            model = cls(
                str(model_dir / "encoder"),
                projection_size=int(config["projection_size"]),
                max_span_tokens=int(config["max_span_tokens"]),
            )
            head = torch.load(model_dir / "span_label_head.pt", map_location="cpu", weights_only=True)
            model.span_projection.load_state_dict(head["span_projection"])
            model.label_projection.load_state_dict(head["label_projection"])
            model.width_embedding.load_state_dict(head["width_embedding"])
            model.logit_scale.data.copy_(head["logit_scale"])
            return model.to(device), config

    return LabelConditionedSpanModel


def predict_records(
    model: Any,
    tokenizer: Any,
    records: Sequence[dict[str, Any]],
    *,
    labels: Sequence[str],
    descriptions: Sequence[str],
    device: Any,
    threshold: float,
    max_length: int,
    stride: int,
    max_span_tokens: int,
    batch_size: int = 4,
) -> list[dict[str, Any]]:
    """Run nested inference and merge duplicate predictions across windows."""
    import torch

    label_batch = tokenizer(
        list(descriptions), padding=True, truncation=True, max_length=64, return_tensors="pt"
    )
    label_batch = {key: value.to(device) for key, value in label_batch.items()}
    outputs: list[dict[str, Any]] = []
    model.eval()
    with torch.no_grad():
        label_embeddings = model.encode_labels(label_batch)
        for record in records:
            text = str(record["text"])
            encoded = tokenizer(
                text,
                truncation=True,
                max_length=max_length,
                stride=stride,
                return_overflowing_tokens=True,
                return_offsets_mapping=True,
                padding=False,
            )
            merged: dict[tuple[int, int, str], dict[str, Any]] = {}
            for batch_start in range(0, len(encoded["input_ids"]), batch_size):
                batch_ids = encoded["input_ids"][batch_start : batch_start + batch_size]
                batch_masks = encoded["attention_mask"][batch_start : batch_start + batch_size]
                batch_offsets = encoded["offset_mapping"][batch_start : batch_start + batch_size]
                padded = tokenizer.pad(
                    {"input_ids": batch_ids, "attention_mask": batch_masks}, return_tensors="pt"
                )
                hidden = model.encoder(
                    input_ids=padded["input_ids"].to(device),
                    attention_mask=padded["attention_mask"].to(device),
                ).last_hidden_state
                for local_index, raw_offsets in enumerate(batch_offsets):
                    offsets = [(int(pair[0]), int(pair[1])) for pair in raw_offsets]
                    valid = [index for index, (start, end) in enumerate(offsets) if end > start]
                    candidates = enumerate_spans(valid, max_span_tokens)
                    logits = model.score_spans(hidden[local_index], candidates, label_embeddings)
                    probabilities = logits.sigmoid()
                    best_scores, best_labels = probabilities.max(dim=1)
                    for span_index, score_tensor in enumerate(best_scores):
                        score = float(score_tensor)
                        if score < threshold:
                            continue
                        token_start, token_end = candidates[span_index]
                        start_char, end_char = offsets[token_start][0], offsets[token_end][1]
                        label = labels[int(best_labels[span_index])]
                        key = (start_char, end_char, label)
                        prediction = {
                            "start_char": start_char,
                            "end_char": end_char,
                            "text": text[start_char:end_char],
                            "broad_type": label,
                            "score": score,
                        }
                        previous = merged.get(key)
                        if previous is None or score > previous["score"]:
                            merged[key] = prediction
            predictions = sorted(
                merged.values(),
                key=lambda item: (item["start_char"], -item["end_char"], item["broad_type"]),
            )
            outputs.append(
                {
                    "document_id": record["document_id"],
                    "paragraph_id": record["paragraph_id"],
                    "text": text,
                    "predictions": predictions,
                }
            )
    return outputs

