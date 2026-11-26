#!/usr/bin/env python3
"""Create nested weak concept annotations from PMC Markdown or Docling JSON.

Annotations are stored in ``doc.spans["concepts"]`` rather than ``doc.ents``
so overlapping biomedical mentions are retained. The output is suitable for
human review and, after review, SpanCategorizer training.
"""

from __future__ import annotations

import argparse
import glob
import json
import re
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

import spacy
from spacy.matcher import PhraseMatcher
from spacy.tokens import Doc, DocBin, Span


SPAN_GROUP = "concepts"
EXCLUDED_LABELS = {"page_header", "page_footer"}
EXCLUDED_SECTIONS = {
    "acknowledgment",
    "acknowledgments",
    "acknowledgement",
    "acknowledgements",
    "author contributions",
    "bibliography",
    "competing interests",
    "conflict of interest",
    "conflicts of interest",
    "correspondence",
    "funding",
    "references",
}
MARKDOWN_HEADING = re.compile(r"^\s{0,3}#{1,6}\s+(.+?)\s*$")


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def normalize_heading(value: str) -> str:
    value = re.sub(r"[*_`#]", "", value).strip().casefold()
    value = re.sub(r"[^a-z0-9 ]+", " ", value)
    return " ".join(value.split())


def is_excluded_heading(value: str) -> bool:
    heading = normalize_heading(value)
    return any(
        heading == excluded or heading.startswith(excluded + " ")
        for excluded in EXCLUDED_SECTIONS
    )


def extract_markdown_text(path: Path) -> tuple[str, dict[str, Any]]:
    included: list[str] = []
    excluded_section = False
    excluded_lines = 0
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        heading = MARKDOWN_HEADING.match(line)
        if heading:
            excluded_section = is_excluded_heading(heading.group(1))
        if excluded_section:
            excluded_lines += 1
            continue
        included.append(line)
    return "\n".join(included).strip(), {
        "format": "markdown",
        "excluded_lines": excluded_lines,
    }


def extract_docling_text(path: Path) -> tuple[str, dict[str, Any]]:
    data = json.loads(path.read_text(encoding="utf-8-sig"))
    raw_texts = data.get("texts") if isinstance(data, dict) else None
    if not isinstance(raw_texts, list):
        raise ValueError(f"{path} is not a Docling JSON document with a texts list")

    included: list[str] = []
    excluded_section = False
    excluded_items = 0
    included_items = 0
    for item in raw_texts:
        if not isinstance(item, dict):
            continue
        text = item.get("text")
        if not isinstance(text, str) or not text.strip():
            continue
        label = str(item.get("label") or "")
        layer = str(item.get("content_layer") or "")
        if label == "section_header":
            excluded_section = is_excluded_heading(text)
        if layer == "furniture" or label in EXCLUDED_LABELS or excluded_section:
            excluded_items += 1
            continue
        included.append(text.strip())
        included_items += 1
    return "\n\n".join(included).strip(), {
        "format": "docling_json",
        "included_items": included_items,
        "excluded_items": excluded_items,
        "docling_schema": data.get("schema_name"),
        "docling_version": data.get("version"),
    }


def read_document(path: Path) -> tuple[str, dict[str, Any]]:
    suffix = path.suffix.casefold()
    if suffix in {".md", ".markdown", ".txt"}:
        return extract_markdown_text(path)
    if suffix == ".json":
        return extract_docling_text(path)
    raise ValueError(f"Unsupported input format for {path}; use .md, .txt, or Docling .json")


def expand_inputs(patterns: Iterable[str], recursive: bool) -> list[Path]:
    paths: set[Path] = set()
    for pattern in patterns:
        matches = [Path(item) for item in glob.glob(pattern, recursive=recursive)]
        if not matches and Path(pattern).exists():
            matches = [Path(pattern)]
        for match in matches:
            if match.is_dir():
                iterator = match.rglob("*") if recursive else match.iterdir()
                paths.update(
                    path.resolve()
                    for path in iterator
                    if path.is_file() and path.suffix.casefold() in {".md", ".json", ".txt"}
                )
            elif match.is_file():
                paths.add(match.resolve())
    return sorted(paths, key=lambda path: str(path).casefold())


def ensure_extensions() -> None:
    extensions = {
        "concept_id": None,
        "fine_type": None,
        "match_source": None,
        "confidence": None,
        "concept_review_status": None,
        "ontology_mapping_status": None,
        "risk_flags": (),
        "review_status": "unreviewed",
    }
    for name, default in extensions.items():
        if not Span.has_extension(name):
            Span.set_extension(name, default=default)


class ConceptAnnotator:
    def __init__(
        self,
        registry: dict[str, Any],
        include_short_acronyms: bool = False,
        include_stopword_terms: bool = False,
    ):
        self.nlp = spacy.blank("en")
        self.casefold_matcher = PhraseMatcher(self.nlp.vocab, attr="LOWER")
        self.exact_matcher = PhraseMatcher(self.nlp.vocab, attr="ORTH")
        self.metadata: dict[str, dict[str, Any]] = {}
        self.skipped_short_acronyms: list[dict[str, str]] = []
        self.skipped_stopword_terms: list[dict[str, str]] = []
        concepts = registry.get("concepts")
        if not isinstance(concepts, list):
            raise ValueError("Registry must contain a concepts list")
        for index, concept in enumerate(concepts):
            self._add_concept(
                index,
                concept,
                include_short_acronyms,
                include_stopword_terms,
            )
        ensure_extensions()

    def _add_patterns(
        self,
        matcher: PhraseMatcher,
        key: str,
        values: Iterable[str],
        concept: dict[str, Any],
        match_source: str,
        confidence: float,
    ) -> None:
        unique = sorted({value.strip() for value in values if value.strip()}, key=str.casefold)
        if not unique:
            return
        matcher.add(key, [self.nlp.make_doc(value) for value in unique])
        self.metadata[key] = {
            "concept_id": concept["concept_id"],
            "broad_type": concept["broad_type"],
            "fine_type": concept["fine_type"],
            "preferred_term": concept["preferred_term"],
            "match_source": match_source,
            "confidence": confidence,
            "concept_review_status": concept["review"]["status"],
            "ontology_mapping_status": concept["ontology_mapping"]["status"],
        }

    def _add_concept(
        self,
        index: int,
        concept: dict[str, Any],
        include_short_acronyms: bool,
        include_stopword_terms: bool,
    ) -> None:
        preferred = str(concept["preferred_term"])
        synonyms = [str(value) for value in concept.get("synonyms", [])]
        acronyms = [str(value) for value in concept.get("acronyms", [])]
        terms_by_source = {
            "preferred_term": [preferred],
            "synonym": synonyms,
        }
        for match_source, values in terms_by_source.items():
            retained = []
            for value in values:
                candidate = self.nlp.make_doc(value)
                if (
                    len(candidate) == 1
                    and candidate[0].is_stop
                    and not include_stopword_terms
                ):
                    self.skipped_stopword_terms.append(
                        {
                            "term": value,
                            "concept_id": concept["concept_id"],
                            "match_source": match_source,
                        }
                    )
                else:
                    retained.append(value)
            terms_by_source[match_source] = retained
        self._add_patterns(
            self.casefold_matcher,
            f"C{index:06d}_P",
            terms_by_source["preferred_term"],
            concept,
            "preferred_term",
            0.98,
        )
        self._add_patterns(
            self.casefold_matcher,
            f"C{index:06d}_S",
            terms_by_source["synonym"],
            concept,
            "synonym",
            0.94,
        )
        permitted_acronyms = []
        for acronym in acronyms:
            if len(acronym) <= 2 and not include_short_acronyms:
                self.skipped_short_acronyms.append(
                    {"acronym": acronym, "concept_id": concept["concept_id"]}
                )
            else:
                permitted_acronyms.append(acronym)
        self._add_patterns(
            self.exact_matcher,
            f"C{index:06d}_A",
            permitted_acronyms,
            concept,
            "acronym",
            0.88,
        )

    def annotate(self, text: str) -> Doc:
        doc = self.nlp.make_doc(text)
        best: dict[tuple[int, int, str], tuple[Span, dict[str, Any]]] = {}
        for matcher in (self.casefold_matcher, self.exact_matcher):
            for match_id, start, end in matcher(doc):
                key = self.nlp.vocab.strings[match_id]
                metadata = self.metadata[key]
                identity = (start, end, metadata["concept_id"])
                span = Span(
                    doc,
                    start,
                    end,
                    label=metadata["broad_type"],
                    kb_id=metadata["concept_id"],
                )
                previous = best.get(identity)
                if previous and previous[1]["confidence"] >= metadata["confidence"]:
                    continue
                best[identity] = (span, metadata)

        annotated: list[Span] = []
        for span, metadata in sorted(
            best.values(), key=lambda item: (item[0].start, -item[0].end, item[0].kb_id_)
        ):
            span._.concept_id = metadata["concept_id"]
            span._.fine_type = metadata["fine_type"]
            span._.match_source = metadata["match_source"]
            span._.confidence = metadata["confidence"]
            span._.concept_review_status = metadata["concept_review_status"]
            span._.ontology_mapping_status = metadata["ontology_mapping_status"]
            span._.review_status = "unreviewed"
            annotated.append(span)
        doc.spans[SPAN_GROUP] = annotated
        return doc


def context_for(doc: Doc, span: Span, characters: int) -> str:
    start = max(0, span.start_char - characters)
    end = min(len(doc.text), span.end_char + characters)
    return " ".join(doc.text[start:end].split())


def load_candidate_docs(path: Path, vocab: Any | None = None) -> list[Doc]:
    """Reload candidate Docs after registering their custom Span extensions."""
    ensure_extensions()
    if vocab is None:
        vocab = spacy.blank("en").vocab
    return list(DocBin(store_user_data=True).from_disk(path).get_docs(vocab))


def candidate_record(
    doc: Doc,
    span: Span,
    document_id: str,
    source_path: Path,
    context_chars: int,
    all_spans: Iterable[Span],
) -> dict[str, Any]:
    nested = any(
        other is not span
        and (other.start <= span.start and other.end >= span.end)
        and (other.start, other.end) != (span.start, span.end)
        for other in all_spans
    ) or any(
        other is not span
        and (span.start <= other.start and span.end >= other.end)
        and (other.start, other.end) != (span.start, span.end)
        for other in all_spans
    )
    risk_flags: list[str] = []
    if span._.match_source == "acronym":
        risk_flags.append("acronym")
    if span._.concept_review_status != "approved":
        risk_flags.append("concept_pending_review")
    if span._.ontology_mapping_status in {"generated_local", "ambiguous"}:
        risk_flags.append("unverified_concept_id")
    if len(span) == 1:
        risk_flags.append("single_token")
    if nested:
        risk_flags.append("nested_or_overlapping")
    span._.risk_flags = tuple(risk_flags)
    return {
        "document_id": document_id,
        "source_path": str(source_path),
        "text": span.text,
        "start_char": span.start_char,
        "end_char": span.end_char,
        "broad_type": span.label_,
        "fine_type": span._.fine_type,
        "concept_id": span.kb_id_,
        "match_source": span._.match_source,
        "confidence": span._.confidence,
        "concept_review_status": span._.concept_review_status,
        "ontology_mapping_status": span._.ontology_mapping_status,
        "risk_flags": risk_flags,
        "review_status": span._.review_status,
        "context": context_for(doc, span, context_chars),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--registry", type=Path, required=True)
    parser.add_argument("--input", action="append", required=True, help="File, folder, or glob")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--recursive", action="store_true")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--include-short-acronyms", action="store_true")
    parser.add_argument(
        "--include-stopword-terms",
        action="store_true",
        help="Include ambiguous one-token stop-word terms such as 'will'",
    )
    parser.add_argument("--context-chars", type=int, default=120)
    args = parser.parse_args()
    if not args.registry.is_file():
        parser.error(f"Registry not found: {args.registry}")
    if args.limit < 0:
        parser.error("--limit cannot be negative")
    if args.context_chars < 0:
        parser.error("--context-chars cannot be negative")
    return args


def main() -> int:
    args = parse_args()
    paths = expand_inputs(args.input, args.recursive)
    if not paths:
        raise SystemExit("No supported input documents found")
    if args.limit:
        paths = paths[: args.limit]

    registry = json.loads(args.registry.read_text(encoding="utf-8"))
    annotator = ConceptAnnotator(
        registry,
        include_short_acronyms=args.include_short_acronyms,
        include_stopword_terms=args.include_stopword_terms,
    )
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    review_path = output_dir / "candidate_review.jsonl"
    docbin_path = output_dir / "candidate_docs.spacy"
    summary_path = output_dir / "annotation_summary.json"

    doc_bin = DocBin(store_user_data=True)
    counts: Counter[str] = Counter()
    review_lines: list[str] = []
    for position, path in enumerate(paths, 1):
        text, extraction = read_document(path)
        if not text:
            counts["empty_documents"] += 1
            continue
        document_id = path.stem
        doc = annotator.annotate(text)
        doc.user_data["document_id"] = document_id
        doc.user_data["source_path"] = str(path)
        doc.user_data["extraction"] = extraction
        spans = doc.spans[SPAN_GROUP]
        for span in spans:
            counts[f"broad_type:{span.label_}"] += 1
            counts[f"match_source:{span._.match_source}"] += 1
            review_lines.append(
                json.dumps(
                    candidate_record(
                        doc,
                        span,
                        document_id,
                        path,
                        args.context_chars,
                        spans,
                    ),
                    ensure_ascii=False,
                )
            )
        doc_bin.add(doc)
        counts["documents"] += 1
        counts["candidates"] += len(spans)
        print(
            f"[{position}/{len(paths)}] {document_id}: "
            f"characters={len(text)} candidates={len(spans)}",
            flush=True,
        )

    doc_bin.to_disk(docbin_path)
    review_path.write_text("\n".join(review_lines) + ("\n" if review_lines else ""), encoding="utf-8")
    summary = {
        "generated_at": utc_now(),
        "registry": str(args.registry.resolve()),
        "span_group": SPAN_GROUP,
        "input_documents": len(paths),
        "counts": dict(sorted(counts.items())),
        "skipped_short_acronyms": annotator.skipped_short_acronyms,
        "skipped_stopword_terms": annotator.skipped_stopword_terms,
        "docbin": str(docbin_path),
        "review_jsonl": str(review_path),
    }
    summary_path.write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(f"docbin={docbin_path}")
    print(f"review={review_path}")
    print(f"summary={summary_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
