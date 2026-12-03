#!/usr/bin/env python3
"""Zero-shot evaluation of our NER and relation students on expert-annotated benchmarks.

Benchmarks (PubTator format, test splits):
  ncbi    NCBI-disease   https://www.ncbi.nlm.nih.gov/CBBresearch/Dogan/DISEASE/NCBItestset_corpus.zip
  bc5cdr  BC5CDR         https://ftp.ncbi.nlm.nih.gov/pub/lu/BC5CDR/CDR_Data.zip  (CDR_TestSet.PubTator.txt)
  biored  BioRED         https://ftp.ncbi.nlm.nih.gov/pub/lu/BioRED/BIORED.zip    (Test.PubTator)

Our models were never trained on these, and their 14 types / 11 relations differ, so scores are
"zero-shot transfer": benchmark types are mapped onto ours and only the overlapping part is scored.

  1. prepare         PubTator -> paragraphs.jsonl (NER input), gold.jsonl, gold_entities.jsonl
                     (benchmark entities in our types, as input for predict_relations.py)
  2. run on Quartz   run_pubmedbert_student.py on paragraphs.jsonl; predict_relations.py on
                     gold_entities.jsonl (relations given the benchmark's own entities)
  3. score-ner       entity P/R/F1 per benchmark type, exact and overlapping spans
     score-relations document-level related-pair detection (any predicate) per threshold

    python benchmark_eval.py prepare --benchmark ncbi --pubtator NCBItestset_corpus.txt --output-dir bench/ncbi
    python benchmark_eval.py score-ner --gold bench/ncbi/gold.jsonl --predictions bench/ncbi/ner.jsonl
    python benchmark_eval.py score-relations --gold bench/biored/gold.jsonl --predictions bench/biored/rel.jsonl
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

# Benchmark type -> the scored class name.
BENCH_CLASS = {
    "ncbi": {"SpecificDisease": "Disease", "DiseaseClass": "Disease", "CompositeMention": "Disease",
             "Modifier": "Disease"},
    "bc5cdr": {"Disease": "Disease", "Chemical": "Chemical"},
    "biored": {"DiseaseOrPhenotypicFeature": "Disease", "ChemicalEntity": "Chemical",
               "GeneOrGeneProduct": "Gene", "SequenceVariant": "Variant", "CellLine": "CellLine"},
}
# Our predicted broad types that count as each class. "strict" and a broader "lenient" reading.
OUR_TYPES = {
    "strict": {"Disease": {"DISEASE_DISORDER"}, "Chemical": {"DRUG", "GENE_PROTEIN_CHEMICAL"},
               "Gene": {"GENE_PROTEIN_CHEMICAL"}},
    "lenient": {"Disease": {"DISEASE_DISORDER", "SIGN_SYMPTOM"},
                "Chemical": {"DRUG", "GENE_PROTEIN_CHEMICAL", "TREATMENT_INTERVENTION"},
                "Gene": {"GENE_PROTEIN_CHEMICAL", "BIOMARKER_PATHOLOGY"}},
}
# Benchmark class -> our broad type, when the benchmark's own entities are given to the relation model.
AS_OUR_TYPE = {"Disease": "DISEASE_DISORDER", "Chemical": "GENE_PROTEIN_CHEMICAL", "Gene": "GENE_PROTEIN_CHEMICAL",
               "Variant": "GENE_PROTEIN_CHEMICAL", "CellLine": "ANATOMY_CELL"}


def read_pubtator(path: Path) -> list[dict[str, Any]]:
    docs: dict[str, dict[str, Any]] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        if "|t|" in line[:20] or "|a|" in line[:20]:
            pmid, kind, text = line.split("|", 2)
            doc = docs.setdefault(pmid, {"pmid": pmid, "title": "", "abstract": "", "mentions": [], "relations": []})
            doc["title" if kind == "t" else "abstract"] = text
            continue
        parts = line.split("\t")
        doc = docs.setdefault(parts[0], {"pmid": parts[0], "title": "", "abstract": "", "mentions": [], "relations": []})
        if len(parts) >= 5 and parts[1].isdigit() and parts[2].isdigit():
            doc["mentions"].append({"start_char": int(parts[1]), "end_char": int(parts[2]), "text": parts[3],
                                    "type": parts[4], "concept_id": parts[5] if len(parts) > 5 else ""})
        elif len(parts) >= 4:                       # relation: pmid, type, id1, id2 [, novelty]
            doc["relations"].append({"type": parts[1], "id1": parts[2], "id2": parts[3]})
    return list(docs.values())


def first_id(value: str) -> str:
    return value.replace("|", ",").replace(";", ",").split(",")[0].strip()


def cmd_prepare(args: argparse.Namespace) -> None:
    mapping = BENCH_CLASS[args.benchmark]
    args.output_dir.mkdir(parents=True, exist_ok=True)
    docs = read_pubtator(args.pubtator)
    with (args.output_dir / "paragraphs.jsonl").open("w", encoding="utf-8") as par, \
         (args.output_dir / "gold.jsonl").open("w", encoding="utf-8") as gold, \
         (args.output_dir / "gold_entities.jsonl").open("w", encoding="utf-8") as ents:
        for doc in docs:
            text = doc["title"] + " " + doc["abstract"]
            mentions = []
            for m in doc["mentions"]:
                cls = mapping.get(m["type"])
                if cls is None:
                    continue
                if text[m["start_char"]:m["end_char"]] != m["text"]:
                    continue                          # offset mismatch: skip rather than guess
                mentions.append({**m, "class": cls})
            base = {"document_id": f"PMID{doc['pmid']}", "paragraph_id": f"{args.benchmark}_{doc['pmid']}", "text": text}
            par.write(json.dumps(base, ensure_ascii=False) + "\n")
            gold.write(json.dumps({**base, "benchmark": args.benchmark, "mentions": mentions,
                                   "relations": doc["relations"]}, ensure_ascii=False) + "\n")
            entities = [{"start_char": m["start_char"], "end_char": m["end_char"], "text": m["text"],
                         "broad_type": AS_OUR_TYPE[m["class"]], "score": 1.0, "concept_id": first_id(m["concept_id"])}
                        for m in mentions if m["class"] in AS_OUR_TYPE]
            ents.write(json.dumps({**base, "predictions": entities}, ensure_ascii=False) + "\n")
    print(json.dumps({"benchmark": args.benchmark, "documents": len(docs),
                      "mentions": sum(len(d["mentions"]) for d in docs),
                      "relations": sum(len(d["relations"]) for d in docs), "output_dir": str(args.output_dir)}, indent=2))


def prf(tp: int, fp: int, fn: int) -> dict[str, float]:
    p, r = tp / max(1, tp + fp), tp / max(1, tp + fn)
    return {"precision": round(p, 3), "recall": round(r, 3), "f1": round(2 * p * r / max(1e-9, p + r), 3),
            "tp": tp, "fp": fp, "fn": fn}


def cmd_score_ner(args: argparse.Namespace) -> None:
    gold = {r["paragraph_id"]: r for r in map(json.loads, args.gold.open(encoding="utf-8"))}
    pred = {r["paragraph_id"]: r for r in map(json.loads, args.predictions.open(encoding="utf-8"))}
    classes = sorted({m["class"] for r in gold.values() for m in r["mentions"]} & set(OUR_TYPES["strict"]))
    report: dict[str, Any] = {}
    for reading, our in OUR_TYPES.items():
        for cls in classes:
            for match in ("exact", "overlap"):
                tp = fp = fn = 0
                for pid, g in gold.items():
                    G = [(m["start_char"], m["end_char"]) for m in g["mentions"] if m["class"] == cls]
                    P = [(e["start_char"], e["end_char"]) for e in (pred.get(pid) or {}).get("predictions") or []
                         if e["broad_type"] in our[cls]]
                    used: set[int] = set()
                    for s, e in P:
                        hit = next((i for i, (gs, ge) in enumerate(G) if i not in used and (
                            (gs, ge) == (s, e) if match == "exact" else (s < ge and gs < e))), None)
                        if hit is None:
                            fp += 1
                        else:
                            used.add(hit)
                            tp += 1
                    fn += len(G) - len(used)
                report[f"{cls} / {reading} types / {match} spans"] = prf(tp, fp, fn)
    for name, value in report.items():
        print(f"{name:<45} P {value['precision']:.3f}  R {value['recall']:.3f}  F1 {value['f1']:.3f}")
    if args.output:
        args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


def cmd_score_relations(args: argparse.Namespace) -> None:
    gold = {r["paragraph_id"]: r for r in map(json.loads, args.gold.open(encoding="utf-8"))}
    pred = {r["paragraph_id"]: r for r in map(json.loads, args.predictions.open(encoding="utf-8"))}
    thresholds = [0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
    rows = []
    for thr in thresholds:
        counts = defaultdict(int)
        for pid, g in gold.items():
            G = {frozenset((r["id1"], r["id2"])) for r in g["relations"] if r["id1"] != r["id2"]}
            p = pred.get(pid) or {}
            cid = {e["entity_id"]: e.get("concept_id", "") for e in p.get("entities") or []}
            # Gold pairs a sentence-level model can see: both concepts in one sentence.
            same_sentence = set()
            for sentence in p.get("sentences") or []:
                ids = {cid.get(i, "") for i in sentence.get("entity_ids") or []} - {""}
                same_sentence |= {frozenset((a, b)) for a in ids for b in ids if a != b}
            P = {frozenset((cid.get(r["subject_id"], ""), cid.get(r["object_id"], "")))
                 for r in p.get("relations") or [] if float(r["score"]) >= thr}
            P = {x for x in P if len(x) == 2 and "" not in x}
            for scope, gold_pairs in (("all", G), ("same_sentence", G & same_sentence)):
                counts[scope, "tp"] += len(P & gold_pairs)
                counts[scope, "fn"] += len(gold_pairs - P)
                counts[scope, "fp"] += len(P - G)
        rows.append({"threshold": thr,
                     **{scope: prf(counts[scope, "tp"], counts[scope, "fp"], counts[scope, "fn"])
                        for scope in ("all", "same_sentence")}})
    print(f"{'thr':>5}  {'all gold pairs P/R/F1':>24}  {'same-sentence pairs P/R/F1':>28}")
    for row in rows:
        a, s = row["all"], row["same_sentence"]
        print(f"{row['threshold']:>5}  {a['precision']:.2f}/{a['recall']:.2f}/{a['f1']:.2f}{'':>12}"
              f"{s['precision']:.2f}/{s['recall']:.2f}/{s['f1']:.2f}")
    if args.output:
        args.output.write_text(json.dumps(rows, indent=2) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("prepare")
    p.add_argument("--benchmark", choices=sorted(BENCH_CLASS), required=True)
    p.add_argument("--pubtator", type=Path, required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    for name in ("score-ner", "score-relations"):
        s = sub.add_parser(name)
        s.add_argument("--gold", type=Path, required=True)
        s.add_argument("--predictions", type=Path, required=True)
        s.add_argument("--output", type=Path)
    args = parser.parse_args()
    {"prepare": cmd_prepare, "score-ner": cmd_score_ner, "score-relations": cmd_score_relations}[args.cmd](args)


if __name__ == "__main__":
    main()
