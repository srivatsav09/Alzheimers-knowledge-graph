#!/usr/bin/env python3
"""Detect the input format of a paper folder and read body paragraphs from it.

Supported inputs (one paper per file, file name = document ID, e.g. PMC8180549.json / .md):
  * docling   Docling JSON (``schema_name == "DoclingDocument"``). Paragraphs are the
              ``texts`` items with label ``text`` in the ``body`` layer: the structure is
              explicit, so references, tables, headers and captions are dropped exactly.
  * markdown  Markdown (.md / .markdown), e.g. Docling's Markdown export. Paragraphs are
              blank-line-separated blocks; headings, tables, images, lists, captions and
              everything under References / Acknowledgements / Funding ... headings are
              dropped, and inline Markdown (bold, links, HTML) is stripped.

Both readers yield the same fields, so every later stage (NER, relations, TTL) is
format-independent. Docling JSON is preferred when a folder has both.

Run as a script to inspect a folder before starting a pipeline:
    python paragraph_sources.py /path/to/papers
It prints a JSON report with the detected format and the flag to use.
"""

from __future__ import annotations

import argparse
import html
import json
import os
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Iterator

MARKDOWN_SUFFIXES = {".md", ".markdown"}
# Section headings whose content is not body text (same policy as annotate_concepts.py).
EXCLUDED_SECTIONS = {
    "acknowledgment", "acknowledgments", "acknowledgement", "acknowledgements",
    "author contributions", "bibliography", "competing interests", "conflict of interest",
    "conflicts of interest", "correspondence", "funding", "references", "abbreviations",
    "data availability", "data availability statement", "supplementary material",
    "supplementary materials", "ethics statement", "declaration of competing interest",
    "citation", "author details", "authors contributions", "supporting information", "additional information",
}
_HEADING = re.compile(r"^\s{0,3}#{1,6}\s+(.*?)\s*#*\s*$")
_SETEXT = re.compile(r"^\s{0,3}(=+|-+)\s*$")
_LIST_ITEM = re.compile(r"^\s*(?:[-*+]|\d+[.)])\s+")
_CAPTION = re.compile(r"^\s*(?:\*\*|__)?\s*(?:fig(?:ure)?|table|supplementary (?:fig(?:ure)?|table))\.?\s*S?\d+",
                      re.IGNORECASE)
_IMAGE = re.compile(r"!\[[^\]]*\]\([^)]*\)")
_LINK = re.compile(r"\[([^\]]+)\]\([^)]*\)")
_HTML = re.compile(r"<[^>]+>")
_EMPHASIS = re.compile(r"(\*\*|__)(.+?)\1")
_SINGLE_EMPHASIS = re.compile(r"(?<![\w*])([*_])(?!\s)(.+?)(?<!\s)\1(?![\w*])")
_CODE = re.compile(r"`([^`]*)`")


def normalize_heading(value: str) -> str:
    value = re.sub(r"[*_`#]", "", value).strip().casefold()
    value = re.sub(r"^\d+(?:\.\d+)*\.?\s+", "", value)          # "7. References" -> "references"
    value = re.sub(r"[^a-z0-9 ]+", " ", value)
    return " ".join(value.split())


def is_excluded_heading(value: str) -> bool:
    heading = normalize_heading(value)
    return any(heading == item or heading.startswith(item + " ") for item in EXCLUDED_SECTIONS)


# Main section headings -> section kind. PDF-converted Docling gives every heading the same level,
# so a sub-heading ("Sample Description", "Statistical Analysis") inherits the last main heading.
SECTION_KINDS = [
    ("methods", ("methods", "method", "materials and methods", "material and methods", "patients and methods",
                 "subjects and methods", "participants and methods", "methodology", "experimental procedures",
                 "experimental section", "experimental", "materials", "methods and materials",
                 "research design and methods", "study design and methods")),
    ("results", ("results", "result", "findings", "results and discussion")),
    ("discussion", ("discussion", "conclusion", "conclusions", "general discussion", "summary",
                    "discussion and conclusions", "concluding remarks", "limitations", "study limitations")),
    ("introduction", ("introduction", "background", "abstract", "overview")),
]


def classify_heading(value: str) -> str | None:
    """'2. Materials and Methods' -> 'methods'; 'References' -> 'excluded'; a sub-heading -> None."""
    if is_excluded_heading(value):
        return "excluded"
    heading = normalize_heading(value)
    for kind, names in SECTION_KINDS:
        if heading in names:
            return kind
    return None


# Sub-headings that describe procedures. Under a main Methods heading only these count as methods;
# other sub-headings ("ICA accuracy in detecting MCI") are often results whose heading Docling missed.
_METHODS_SUBHEADING = re.compile(
    r"\b(participants?|subjects?|patients|cohorts?|samples?|recruitment|inclusion|exclusion|design|"
    r"procedures?|protocols?|statistic(s|al)|analys[ie]s|data (collection|acquisition|sources?)|acquisition|"
    r"genotyping|sequencing|assays?|measurements?|measures|immunohistochemistry|immunofluorescence|staining|"
    r"antibod(y|ies)|reagents|animals|mice|rats|cell cultures?|preparation|ethic(s|al)|consent|questionnaires?|"
    r"instruments|materials|settings?|interventions?|outcomes? measures?|image processing|preprocessing|"
    r"segmentation|quality control|western blot|pcr|elisa|microscopy|histolog(y|ical))\b")


class SectionTracker:
    """Follows headings in reading order and reports the current (heading, section kind).

    * A main heading (Introduction, Methods, Results, Discussion) sets the main section.
    * An excluded heading (References, Funding, Citation ...) covers only the text up to the next heading,
      so front matter does not swallow the title and abstract that follow it.
    * Under Methods, a sub-heading is 'methods' only if it names a procedure; otherwise 'methods_topic'
      (kept), because a missed Results heading would otherwise turn real findings into methods.
    """

    def __init__(self) -> None:
        self.heading, self.main, self.kind = "", "unknown", "unknown"

    def see_heading(self, value: str) -> None:
        self.heading = " ".join(value.split())
        kind = classify_heading(value)
        if kind == "excluded":
            self.kind = "excluded"
            if normalize_heading(value) in {"references", "bibliography", "literature cited", "reference"}:
                self.main = "excluded"     # reference lists run to the end; running page headers don't end them
        elif kind:
            self.main = self.kind = kind
        elif self.main == "methods":
            self.kind = "methods" if _METHODS_SUBHEADING.search(normalize_heading(value)) else "methods_topic"
        else:
            self.kind = self.main


def detect_file_format(path: Path) -> str:
    """Return 'docling', 'markdown', 'json_other', 'jats_xml', 'pdf' or 'other'."""
    suffix = path.suffix.casefold()
    if suffix in MARKDOWN_SUFFIXES:
        return "markdown"
    if suffix == ".json":
        try:
            with path.open("rb") as stream:
                head = stream.read(4096).decode("utf-8", "ignore")
            if '"DoclingDocument"' in head:
                return "docling"
            payload = json.loads(path.read_text(encoding="utf-8-sig"))
            return "docling" if isinstance(payload, dict) and payload.get("schema_name") == "DoclingDocument" else "json_other"
        except (OSError, ValueError):
            return "json_other"
    if suffix in {".xml", ".nxml"}:
        return "jats_xml"
    if suffix == ".pdf":
        return "pdf"
    return "other"


def scan_folder(folder: Path, sample: int = 300, recursive: bool = False) -> dict[str, Any]:
    """Inspect up to ``sample`` files and recommend an --input-format value."""
    walker = folder.rglob("*") if recursive else (Path(e.path) for e in os.scandir(folder))
    counts: Counter[str] = Counter()
    examples: dict[str, str] = {}
    for path in walker:
        if not path.is_file():
            continue
        fmt = detect_file_format(path)
        counts[fmt] += 1
        examples.setdefault(fmt, path.name)
        if sum(counts.values()) >= sample:
            break
    warnings: list[str] = []
    if counts["docling"]:
        recommended = "docling"
        if counts["markdown"]:
            warnings.append("Folder mixes Docling JSON and Markdown; Docling JSON will be used and Markdown ignored.")
    elif counts["markdown"]:
        recommended = "markdown"
        warnings.append("Markdown input: section structure is inferred from headings, so check a sample of "
                        "extracted paragraphs (extract_docling_teacher_corpus.py --limit-documents 5).")
    else:
        recommended = None
        if counts["pdf"]:
            warnings.append("Only PDFs found: convert them with Docling first (JSON preferred).")
        if counts["jats_xml"]:
            warnings.append("JATS XML is not read directly: convert to Docling JSON or Markdown first.")
        if counts["json_other"]:
            warnings.append("JSON files are not DoclingDocument JSON.")
    return {
        "folder": str(folder),
        "files_inspected": sum(counts.values()),
        "counts": dict(counts),
        "examples": examples,
        "recommended_input_format": recommended,
        "extractor_flag": f"--input-format {recommended}" if recommended else None,
        "warnings": warnings,
    }


def docling_sections(payload: dict[str, Any]) -> dict[str, tuple[str, str]]:
    """self_ref -> (nearest heading, main section kind) for every Docling text item."""
    tracker, sections = SectionTracker(), {}
    for item in payload.get("texts") or []:
        if not isinstance(item, dict):
            continue
        if str(item.get("label") or "") in {"section_header", "title"}:
            tracker.see_heading(str(item.get("text") or ""))
        sections[str(item.get("self_ref") or "")] = (tracker.heading, tracker.kind)
    return sections


def docling_paragraphs(payload: dict[str, Any], allowed_labels: set[str]) -> Iterator[tuple[str, str, str]]:
    """Yield (reference, label, text) for Docling body-text items, skipping References etc."""
    sections = docling_sections(payload)
    for item in payload.get("texts") or []:
        if not isinstance(item, dict) or str(item.get("label") or "") not in allowed_labels:
            continue
        if str(item.get("content_layer") or "body") != "body":
            continue
        ref = str(item.get("self_ref") or "")
        if sections.get(ref, ("", ""))[1] == "excluded":
            continue
        text = " ".join(str(item.get("text") or "").split())
        if text:
            yield ref, str(item.get("label") or ""), text


def clean_markdown_inline(text: str) -> str:
    text = _IMAGE.sub(" ", text)
    text = _LINK.sub(r"\1", text)
    text = _HTML.sub(" ", text)
    text = _CODE.sub(r"\1", text)
    text = _EMPHASIS.sub(r"\2", text)
    text = _SINGLE_EMPHASIS.sub(r"\2", text)
    text = html.unescape(text.replace("\\", ""))
    return " ".join(text.split())


def _markdown_blocks(markdown: str) -> list[list[str]]:
    blocks: list[list[str]] = []
    current: list[str] = []
    in_fence = False
    for line in markdown.splitlines():
        if line.strip().startswith(("```", "~~~")):
            in_fence = not in_fence
            if current:
                blocks.append(current)
                current = []
            continue
        if in_fence:
            continue
        if not line.strip():
            if current:
                blocks.append(current)
                current = []
            continue
        heading = _HEADING.match(line)
        if heading:                                     # a heading is always its own block
            if current:
                blocks.append(current)
            blocks.append([line])
            current = []
            continue
        if current and _SETEXT.match(line) and len(current) == 1:
            blocks.append(["# " + current[0]])          # setext heading ("Title\n=====")
            current = []
            continue
        current.append(line)
    if current:
        blocks.append(current)
    return blocks


def markdown_sections(markdown: str) -> dict[str, tuple[str, str]]:
    """'#/md/<block index>' -> (nearest heading, main section kind)."""
    tracker, sections = SectionTracker(), {}
    for index, block in enumerate(_markdown_blocks(markdown)):
        heading = _HEADING.match(block[0].strip())
        if heading:
            tracker.see_heading(heading.group(1))
        sections[f"#/md/{index}"] = (tracker.heading, tracker.kind)
    return sections


def markdown_paragraphs(markdown: str) -> Iterator[tuple[str, str, str]]:
    """Yield (reference, label, text) for Markdown body paragraphs.

    The reference is ``#/md/<block index>`` so paragraph IDs are stable for a given file.
    """
    blocks = _markdown_blocks(markdown)
    excluded = False
    for index, block in enumerate(blocks):
        first = block[0].strip()
        heading = _HEADING.match(first)
        if heading:
            excluded = is_excluded_heading(heading.group(1))
            continue
        if excluded:
            continue
        if first.startswith("|") or first.startswith("<!--") or _IMAGE.fullmatch(first):
            continue                                    # table, Docling image placeholder, image
        if all(_LIST_ITEM.match(line) for line in block):
            continue                                    # bullet / numbered list (reference lists)
        if _CAPTION.match(first):
            continue                                    # figure / table caption
        text = clean_markdown_inline(" ".join(line.strip() for line in block))
        if text:
            yield f"#/md/{index}", "paragraph", text


def read_paragraphs(path: Path, input_format: str, allowed_labels: set[str] | None = None
                    ) -> tuple[str, Iterator[tuple[str, str, str]], bytes]:
    """Return (document_id, paragraph iterator, raw bytes) for one file of the given format."""
    raw = path.read_bytes()
    if input_format == "docling":
        payload = json.loads(raw)
        if not isinstance(payload, dict) or payload.get("schema_name") != "DoclingDocument":
            raise ValueError(f"{path} is not DoclingDocument JSON")
        doc_id = str(payload.get("name") or path.stem).strip().upper()
        if doc_id.endswith(".JSON"):
            doc_id = doc_id[:-5]
        return doc_id, docling_paragraphs(payload, allowed_labels or {"text"}), raw
    if input_format == "markdown":
        return path.stem.strip().upper(), markdown_paragraphs(raw.decode("utf-8-sig", "replace")), raw
    raise ValueError(f"Unsupported input format: {input_format}")


# A paragraph that starts with a structured-abstract label belongs to that part, whatever its heading.
_INLINE_LABEL = re.compile(
    r"^\s*(?P<label>(?:patients|subjects|participants|materials)\s+and\s+methods|methods?|methodology|"
    r"design|study design|setting|participants|subjects|results?|findings|conclusions?|"
    r"background|objectives?|aims?|introduction|purpose|discussion|interpretation)\s*[:\u2014-]\s+",
    re.IGNORECASE)
_INLINE_KIND = {"results": "results", "result": "results", "findings": "results", "conclusion": "discussion",
                "conclusions": "discussion", "discussion": "discussion", "interpretation": "discussion",
                "background": "introduction", "objective": "introduction", "objectives": "introduction",
                "aim": "introduction", "aims": "introduction", "introduction": "introduction",
                "purpose": "introduction"}


def inline_section_kind(text: str) -> str | None:
    """'Patients and Methods: A total of 96 subjects ...' -> 'methods'; no label -> None."""
    match = _INLINE_LABEL.match(text or "")
    if not match:
        return None
    label = " ".join(match.group("label").lower().split())
    return _INLINE_KIND.get(label, "methods")


def section_map(path: Path, input_format: str) -> dict[str, tuple[str, str]]:
    """Reference -> (heading, section kind) for one paper file."""
    raw = path.read_bytes()
    if input_format == "docling":
        return docling_sections(json.loads(raw))
    return markdown_sections(raw.decode("utf-8-sig", "replace"))


def add_sections(paragraphs: Path, output: Path) -> Counter:
    """Write paragraph_id, section, section_kind for each record of an extracted paragraphs JSONL
    (from its source_path / docling_self_ref / source_format), so older runs get sections too."""
    counts: Counter[str] = Counter()
    cache: tuple[str, dict[str, tuple[str, str]]] = ("", {})
    with paragraphs.open(encoding="utf-8") as src, output.open("w", encoding="utf-8") as out:
        for line in src:
            if not line.strip():
                continue
            record = json.loads(line)
            source = record.get("source_path", "")
            if source != cache[0]:
                fmt = record.get("source_format") or ("markdown" if source.endswith(".md") else "docling")
                try:
                    cache = (source, section_map(Path(source), fmt))
                except (OSError, ValueError):
                    cache = (source, {})
                    counts["unreadable_source"] += 1
            heading, kind = cache[1].get(record.get("docling_self_ref", ""), ("", "unknown"))
            inline = inline_section_kind(record.get("text", ""))
            if inline and kind != "excluded":
                kind = inline
            counts[kind] += 1
            out.write(json.dumps({"paragraph_id": record["paragraph_id"], "section": heading,
                                  "section_kind": kind}, ensure_ascii=False) + "\n")
    return counts


def main() -> int:
    if len(sys.argv) > 1 and sys.argv[1] == "add-sections":
        sub = argparse.ArgumentParser(description="Write section headings for an extracted paragraphs JSONL.")
        sub.add_argument("cmd")
        sub.add_argument("paragraphs", type=Path)
        sub.add_argument("output", type=Path)
        a = sub.parse_args()
        print(json.dumps(dict(add_sections(a.paragraphs, a.output)), indent=2))
        return 0
    parser = argparse.ArgumentParser(description="Report the input format of a folder of papers. "
                                     "Also: paragraph_sources.py add-sections PARAGRAPHS.jsonl OUT.jsonl")
    parser.add_argument("folder", type=Path)
    parser.add_argument("--sample", type=int, default=300, help="Files to inspect (default 300)")
    parser.add_argument("--recursive", action="store_true")
    parser.add_argument("--show-paragraphs", type=int, default=0,
                        help="Also print the first N extracted paragraphs of the first readable file")
    args = parser.parse_args()
    if not args.folder.is_dir():
        parser.error(f"Not a folder: {args.folder}")
    report = scan_folder(args.folder, args.sample, args.recursive)
    if args.show_paragraphs and report["recommended_input_format"]:
        fmt = report["recommended_input_format"]
        suffixes = {".json"} if fmt == "docling" else MARKDOWN_SUFFIXES
        first = next((p for p in sorted(args.folder.iterdir()) if p.suffix.casefold() in suffixes
                      and detect_file_format(p) == fmt), None)
        if first:
            doc_id, paragraphs, _ = read_paragraphs(first, fmt)
            report["preview"] = {"document_id": doc_id, "paragraphs": [
                text for _, _, text in list(paragraphs)[: args.show_paragraphs]]}
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0 if report["recommended_input_format"] else 2


if __name__ == "__main__":
    sys.exit(main())
