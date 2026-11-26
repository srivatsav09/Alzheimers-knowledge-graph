#!/usr/bin/env python3
"""Download PubTator3 full-text entity annotations (name -> database ID) for the KG papers.

    python fetch_pubtator.py --documents kg_release/v0_year2021/relation_predictions.jsonl \
        --output kg_release/v0_year2021/pubtator_annotations.jsonl

Reads the document_id (PMCID) values from --documents, asks the PubTator3 API for up to 100 papers
per request, and writes one line per paper: {"document_id", "annotations": [[type, text, id, name, count], ...]}.
Only the PMCIDs are sent. Rerunning resumes: papers already in --output are skipped.
PubTator's own offsets refer to its copy of the text, so only (text -> id) is kept; relations_to_ttl.py
uses it as a dictionary to give our NER mentions database IDs (MeSH, NCBI Gene, dbSNP).
Run it on a login node (compute nodes may have no internet).
"""

from __future__ import annotations

import argparse
import json
import time
import urllib.error
import urllib.request
from collections import Counter
from pathlib import Path

API = "https://www.ncbi.nlm.nih.gov/research/pubtator3-api/publications/pmc_export/biocjson?pmcids="
KEEP_TYPES = {"Disease", "Gene", "Chemical", "Variant"}


def fetch(pmcids: list[str], retries: int = 4) -> list[dict]:
    url = API + ",".join(pmcids)
    for attempt in range(retries):
        try:
            request = urllib.request.Request(url, headers={"User-Agent": "kg-pubtator-fetch/1.0"})
            with urllib.request.urlopen(request, timeout=300) as response:
                payload = json.loads(response.read())
            return payload.get("PubTator3", []) if isinstance(payload, dict) else payload
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as exc:
            wait = 10 * (attempt + 1)
            print(f"  request failed ({exc}); retrying in {wait}s", flush=True)
            time.sleep(wait)
    print(f"  giving up on batch starting {pmcids[0]}", flush=True)
    return []


def pmcid_of(document: dict) -> str:
    raw = str(document.get("_id") or document.get("id") or "")
    for part in raw.split("|"):
        if part.upper().startswith("PMC"):
            return part.upper()
    return "PMC" + str(document.get("id", "")).strip()


def summarize(document: dict) -> list[list]:
    counts: Counter = Counter()
    for passage in document.get("passages") or []:
        for annotation in passage.get("annotations") or []:
            infons = annotation.get("infons") or {}
            kind, identifier = infons.get("type"), infons.get("identifier")
            if kind not in KEEP_TYPES or not identifier or identifier in {"-", "None"}:
                continue
            counts[(kind, annotation.get("text") or "", identifier, infons.get("name") or "")] += 1
    return [[*key, n] for key, n in counts.items() if key[1]]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--documents", type=Path, required=True, help="JSONL with a document_id field")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=50)
    parser.add_argument("--pause", type=float, default=1.0, help="seconds between requests (be polite)")
    args = parser.parse_args()

    wanted: list[str] = []
    seen: set[str] = set()
    with args.documents.open(encoding="utf-8") as stream:
        for line in stream:
            if line.strip():
                pmcid = str(json.loads(line)["document_id"]).upper()
                if pmcid not in seen:
                    seen.add(pmcid)
                    wanted.append(pmcid)
    done: set[str] = set()
    if args.output.exists():
        with args.output.open(encoding="utf-8") as stream:
            done = {json.loads(line)["document_id"] for line in stream if line.strip()}
    todo = [p for p in wanted if p not in done]
    print(f"{len(wanted)} papers, {len(done)} already fetched, {len(todo)} to fetch", flush=True)

    stats = Counter()
    with args.output.open("a", encoding="utf-8", newline="\n") as sink:
        for start in range(0, len(todo), args.batch_size):
            batch = todo[start:start + args.batch_size]
            returned = set()
            for document in fetch(batch):
                pmcid = pmcid_of(document)
                if pmcid not in batch or pmcid in returned:
                    continue
                returned.add(pmcid)
                annotations = summarize(document)
                stats["annotation_rows"] += len(annotations)
                sink.write(json.dumps({"document_id": pmcid, "annotations": annotations}, ensure_ascii=False) + "\n")
            stats["papers_found"] += len(returned)
            stats["papers_missing"] += len(batch) - len(returned)
            sink.flush()
            print(f"[{start + len(batch)}/{len(todo)}] found {stats['papers_found']}, "
                  f"missing {stats['papers_missing']}", flush=True)
            time.sleep(args.pause)
    print(json.dumps(dict(stats), indent=2))


if __name__ == "__main__":
    main()
