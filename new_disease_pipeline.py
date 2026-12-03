#!/usr/bin/env python3
"""Set up, check and print the full retraining pipeline for a new disease.

    python new_disease_pipeline.py init parkinsons --display-name "Parkinson's disease"
        -> writes disease_configs/parkinsons.json (edit the paths, then:)
    python new_disease_pipeline.py check disease_configs/parkinsons.json
        -> detects Docling JSON vs Markdown, validates the glossary against the taxonomy
    python new_disease_pipeline.py pilot disease_configs/parkinsons.json
        -> copies a fixed random sample of papers (one format only) into <work_dir>/pilot_inputs
    python new_disease_pipeline.py plan disease_configs/parkinsons.json [--stage N]
        -> prints every command, with this disease's paths filled in

See NEW_DISEASE_GUIDE.md for what each stage does and the go / no-go checks.
The 14 entity types (concept_taxonomy.json) and 11 relations (relation_schema.json) are shared
by all diseases so graphs can be merged; only the glossary, papers and trained models change.
"""

from __future__ import annotations

import argparse
import json
import random
import shutil
import sys
from pathlib import Path
from typing import Any

from paragraph_sources import MARKDOWN_SUFFIXES, detect_file_format, scan_folder

HERE = Path(__file__).resolve().parent
TEMPLATE: dict[str, Any] = {
    "disease_id": "DISEASE_ID",
    "display_name": "DISPLAY NAME",
    "papers_dir": "/N/project/ontology_learning/L675/data/<disease>/PMC_CONVERTED/<disease>/docling_json/canonical",
    "input_format": "auto",
    "document_manifest": None,
    "glossary": "code/NER/<Disease>.json",
    "ontology_ttl": [],
    "taxonomy": "concept_taxonomy.json",
    "relation_schema": "relation_schema.json",
    "work_dir": "/N/project/ontology_learning/L675/data/<disease>/<disease>_kg_experiment",
    "base_uri": "https://ai-lab.iu.edu/spacy-graph/DISEASE_ID/",
    "reference": {"pilot_documents": 25, "paragraphs": 200, "train_documents": 13,
                  "dev_documents": 3, "test_documents": 3},
    "teacher_documents": 100,
    "relation_teacher_model": "Qwen/Qwen2.5-32B-Instruct",
    "drop_predicates": ["measures", "increases", "decreases"],
    "ner_threshold": 0.8,
    "relation_threshold": 0.1,
    "min_confidence": 0.7,
    "synonyms": None,
    "environments": {
        "gliner": "/N/slate/$USER/envs/pmc-docling-cu126",
        "pubmedbert": "/N/slate/$USER/envs/alz-spacy-scibert",
        "qwen": "/N/slate/$USER/envs/qwen-vllm",
    },
}


def load_config(path: Path) -> dict[str, Any]:
    config = json.loads(path.read_text(encoding="utf-8"))
    merged = json.loads(json.dumps(TEMPLATE))
    for key, value in config.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key].update(value)
        else:
            merged[key] = value
    if merged["disease_id"] in {"DISEASE_ID", ""}:
        raise SystemExit(f"{path}: set disease_id")
    return merged


def cmd_init(args: argparse.Namespace) -> int:
    disease = args.disease_id.strip().lower().replace(" ", "_")
    out = HERE / "disease_configs" / f"{disease}.json"
    if out.exists() and not args.force:
        print(f"{out} exists (use --force to overwrite)")
        return 1
    config = json.loads(json.dumps(TEMPLATE).replace("DISEASE_ID", disease).replace("<disease>", disease)
                        .replace("<Disease>", disease.capitalize()))
    config["display_name"] = args.display_name or disease.replace("_", " ").title()
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(config, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Wrote {out}\nEdit papers_dir, glossary, work_dir, then run: python {Path(__file__).name} check {out}")
    return 0


def glossary_report(config: dict[str, Any], base: Path) -> dict[str, Any]:
    glossary_path = (base / config["glossary"]) if not Path(config["glossary"]).is_absolute() else Path(config["glossary"])
    taxonomy_path = HERE / config["taxonomy"]
    report: dict[str, Any] = {"glossary": str(glossary_path)}
    if not glossary_path.is_file():
        report["error"] = "glossary not found (needed for stage 1)"
        return report
    glossary = json.loads(glossary_path.read_text(encoding="utf-8-sig"))
    entries = glossary.get("entries") if isinstance(glossary, dict) else None
    if not isinstance(entries, list):
        report["error"] = "glossary must be {\"entries\": [...]} like code/NER/Alzheimers.json"
        return report
    taxonomy = json.loads(taxonomy_path.read_text(encoding="utf-8"))
    known = {label for d in taxonomy["broad_types"].values() for label in d.get("fine_labels", [])}
    labels = [str(e.get("concept_label") or "") for e in entries]
    missing_fields = sum(1 for e in entries if not e.get("concept_label") or not e.get("term"))
    unmapped = sorted({label for label in labels if label and label not in known})
    report.update({"entries": len(entries), "entries_missing_concept_label_or_term": missing_fields,
                   "fine_labels_not_in_taxonomy": unmapped})
    if unmapped:
        report["action"] = ("Add each unmapped fine label to one broad type's fine_labels in "
                            f"{config['taxonomy']} (do not add new broad types: the models share them).")
    if len(entries) < 30:
        report["warning"] = "Fewer than 30 glossary entries: pre-marking will find very little."
    return report


def cmd_check(args: argparse.Namespace) -> int:
    config = load_config(args.config)
    base = Path(args.repo_root).resolve()
    result: dict[str, Any] = {"disease_id": config["disease_id"]}
    papers = Path(config["papers_dir"])
    if papers.is_dir():
        scan = scan_folder(papers)
        result["papers"] = scan
        if config["input_format"] != "auto" and scan["recommended_input_format"] != config["input_format"]:
            result["papers"]["warnings"].append(
                f"config says input_format={config['input_format']} but the folder looks like "
                f"{scan['recommended_input_format']}")
    else:
        result["papers"] = {"error": f"papers_dir not found here: {papers} (run check on the cluster)"}
    result["glossary"] = glossary_report(config, base)
    for name in ("taxonomy", "relation_schema"):
        if not (HERE / config[name]).is_file():
            result.setdefault("errors", []).append(f"{name} not found: {config[name]}")
    if not config["base_uri"].rstrip("/").endswith(config["disease_id"]):
        result.setdefault("warnings", []).append("base_uri does not end with disease_id; graphs may collide")
    print(json.dumps(result, indent=2, ensure_ascii=False))
    ok = (result["papers"].get("recommended_input_format") is not None
          and "error" not in result["glossary"] and not result["glossary"].get("fine_labels_not_in_taxonomy")
          and not result.get("errors"))
    print("\nREADY for stage 1" if ok else "\nNOT READY: fix the items above")
    return 0 if ok else 2


def cmd_pilot(args: argparse.Namespace) -> int:
    config = load_config(args.config)
    papers = Path(config["papers_dir"])
    scan = scan_folder(papers)
    fmt = scan["recommended_input_format"] if config["input_format"] == "auto" else config["input_format"]
    if not fmt:
        raise SystemExit(f"No Docling JSON or Markdown papers in {papers}")
    suffixes = {".json"} if fmt == "docling" else MARKDOWN_SUFFIXES
    candidates = sorted(p for p in papers.iterdir() if p.is_file() and p.suffix.casefold() in suffixes
                        and detect_file_format(p) == fmt)
    count = min(int(config["reference"]["pilot_documents"]), len(candidates))
    chosen = random.Random(675).sample(candidates, count)
    out = Path(config["work_dir"]) / "pilot_inputs"
    out.mkdir(parents=True, exist_ok=True)
    for path in chosen:
        shutil.copy2(path, out / path.name)
    print(json.dumps({"format": fmt, "copied": count, "of": len(candidates), "to": str(out),
                      "documents": [p.stem for p in chosen]}, indent=2))
    return 0


def plan_stages(c: dict[str, Any]) -> list[tuple[str, str, list[str]]]:
    d, ref, env = c["disease_id"], c["reference"], c["environments"]
    ds, md, ts = f"{d}_ner_dataset_v1", f"{d}_ner_model_data_v1", "teacher_student"
    onto = " ".join(f"--ontology-ttl {p}" for p in c["ontology_ttl"])
    manifest = f"--document-manifest {c['document_manifest']} " if c.get("document_manifest") else ""
    drop = ",".join(c["drop_predicates"])
    fmt = c["input_format"]
    return [
        ("0", "Set up the work folder (on Quartz, from the repository root)", [
            f"mkdir -p {c['work_dir']} && cp code/NER/concept_pipeline/*.py code/NER/concept_pipeline/*.slurm "
            f"code/NER/concept_pipeline/*.json code/NER/concept_pipeline/*.md {c['work_dir']}/ "
            f"&& cp -r code/NER/concept_pipeline/disease_configs {c['work_dir']}/",
            f"cp {c['glossary']} {c['work_dir']}/{d}_glossary.json",
            f"cd {c['work_dir']}",
            f"python paragraph_sources.py {c['papers_dir']} --show-paragraphs 5   # confirm the format + clean paragraphs",
        ]),
        ("1", "Concept registry from the glossary", [
            f"python build_concept_registry.py --glossary {d}_glossary.json --taxonomy {c['taxonomy']} {onto} "
            f"--base-uri {c['base_uri'].rstrip('/')}/concept/ --output {d}_concept_registry.json",
            f"python audit_glossary.py --registry {d}_concept_registry.json --json-output generated/{d}_audit.json "
            f"--markdown-output generated/{d}_audit.md",
        ]),
        ("2", "Pilot papers -> pre-marked candidates -> 200 review paragraphs", [
            f"python new_disease_pipeline.py pilot disease_configs/{d}.json",
            f"python annotate_concepts.py --registry {d}_concept_registry.json --input pilot_inputs "
            f"--output-dir generated/{d}_candidates",
            f"python sample_paragraphs_for_exhaustive_review.py --candidates generated/{d}_candidates/candidate_review.jsonl "
            f"--source-root pilot_inputs --taxonomy {c['taxonomy']} --output-dir generated/{d}_paragraph_review "
            f"--size {ref['paragraphs']} --batch-size 25",
            f"python prepare_remaining_paragraph_review_packets.py --input-dir generated/{d}_paragraph_review "
            f"--taxonomy {c['taxonomy']} --output-dir generated/{d}_review_packets --first-batch 1 --last-batch 8",
        ]),
        ("3", "MANUAL: GPT and Claude review every packet independently, then adjudicate (per batch NNN)", [
            "# Send each packet CSV + prompt to GPT and to Claude in separate chats; never show one the other's answer.",
            f"python validate_paragraph_review.py --original generated/{d}_paragraph_review/paragraph_review_batch_NNN.csv "
            f"--review REVIEWED.csv --taxonomy {c['taxonomy']}",
            f"python compare_paragraph_reviews.py --original generated/{d}_paragraph_review/paragraph_review_batch_NNN.csv "
            f"--taxonomy {c['taxonomy']} --review gpt=GPT.csv --review claude=CLAUDE.csv "
            f"--output-dir generated/{d}_adjudication/batch_NNN",
            f"cp paragraph_policy_TEMPLATE.json {d}_policy_batch_NNN.json   # once per batch; starts empty",
            f"python apply_paragraph_policy_adjudication.py --comparison generated/{d}_adjudication/batch_NNN/entity_comparison.csv "
            f"--policy {d}_policy_batch_NNN.json --output-dir generated/{d}_adjudication/batch_NNN/policy_adjudication",
            f"# Read the remaining conflicts, add rules/overrides to {d}_policy_batch_NNN.json, rerun until 0 remain.",
            f"python materialize_paragraph_adjudication.py --original generated/{d}_paragraph_review/paragraph_review_batch_NNN.csv "
            f"--entities generated/{d}_adjudication/batch_NNN/policy_adjudication/policy_resolved_entities.csv "
            f"--taxonomy {c['taxonomy']} --output-dir generated/{d}_adjudication/batch_NNN/final",
        ]),
        ("4", "Reference NER dataset (split by paper) + model formats", [
            f"python build_exhaustive_ner_dataset.py --adjudication-root generated/{d}_adjudication --taxonomy {c['taxonomy']} "
            f"--output-dir {ds} --disease-id {d} --dataset-version {d}-silver-v1 "
            f"--train-documents {ref['train_documents']} --dev-documents {ref['dev_documents']} --test-documents {ref['test_documents']}",
            f"python export_ner_model_formats.py --dataset-dir {ds} --gliner-label-map gliner_broad_label_map.json --output-dir {md}",
            f"python chunk_gliner_model_data.py --input-dir {md} --output-dir {md}_chunked --max-tokens 240 --overlap-tokens 40",
        ]),
        ("5", "NER teacher: fine-tune GLiNER-BioMed, check on dev", [
            f"GLINER_ENV={env['gliner']} sbatch train_gliner_biomed_quartz.slurm ./{md}_chunked ./models/{d}_gliner_biomed_v1",
            f"GLINER_ENV={env['gliner']} sbatch run_gliner_zero_shot_quartz.slurm ./{ds}/dev.jsonl ./gliner_broad_label_map.json "
            f"./experiments/{d}_gliner/dev_predictions.jsonl --model ./models/{d}_gliner_biomed_v1/model-final --threshold 0.50",
            f"python evaluate_ner_predictions.py --gold ./{ds}/dev.jsonl --predictions ./experiments/{d}_gliner/dev_predictions.jsonl "
            f"--output ./experiments/{d}_gliner/dev_metrics.json",
        ]),
        ("6", "NER student: teacher-label more papers, train PubMedBERT, test once", [
            f"python extract_docling_teacher_corpus.py --input-dir {c['papers_dir']} --input-format {fmt} {manifest}"
            f"--split-manifest ./{ds}/split_manifest.json --output ./{ts}/{d}_train_{c['teacher_documents']}.jsonl "
            f"--limit-documents {c['teacher_documents']}",
            f"GLINER_ENV={env['gliner']} sbatch run_gliner_zero_shot_quartz.slurm ./{ts}/{d}_train_{c['teacher_documents']}.jsonl "
            f"./gliner_broad_label_map.json ./{ts}/{d}_train_teacher.jsonl --model ./models/{d}_gliner_biomed_v1/model-final --threshold 0.50",
            f"python prepare_pubmedbert_student_data.py --silver-dir ./{ds} --split-manifest ./{ds}/split_manifest.json "
            f"--teacher-predictions ./{ts}/{d}_train_teacher.jsonl --min-teacher-score 0.80 --output-dir ./{ts}/{d}_pubmedbert_data_v1",
            f"PUBMEDBERT_ENV={env['pubmedbert']} sbatch train_pubmedbert_student_quartz.slurm ./{ts}/{d}_pubmedbert_data_v1 "
            f"./gliner_broad_label_map.json ./models/{d}_pubmedbert_student_v1 --epochs 5",
            "# After choosing the checkpoint/threshold on dev ONLY, score test once:",
            f"PUBMEDBERT_ENV={env['pubmedbert']} sbatch run_pubmedbert_student_quartz.slurm ./models/{d}_pubmedbert_student_v1/model-best "
            f"./{ts}/{d}_pubmedbert_data_v1/test.jsonl ./experiments/{d}_student/test_predictions.jsonl",
            f"python evaluate_ner_predictions.py --gold ./{ts}/{d}_pubmedbert_data_v1/test.jsonl "
            f"--predictions ./experiments/{d}_student/test_predictions.jsonl --output ./experiments/{d}_student/test_metrics.json",
        ]),
        ("7", "MANUAL: reference relations on dev AND train (GPT + Claude, adjudicated)", [
            f"python prepare_relation_review_packets.py --dataset-dir ./{ds} --splits dev,train --paragraphs-per-packet 25 "
            f"--output-dir generated/{d}_relation_review",
            "# Send each packet to GPT and Claude separately (fresh chat each); save their JSON answers in",
            "# CLAUDE_DIR and GPT_DIR. Dev labels score the models; train labels teach the relation student.",
            f"python build_relation_adjudication.py --packets generated/{d}_relation_review --claude CLAUDE_DIR --gpt GPT_DIR "
            f"--output-dir generated/{d}_relation_review/adjudication",
            "# Resolve the conflicts CSV (third model or by hand), then:",
            f"python materialize_relation_adjudication.py --packets generated/{d}_relation_review --claude CLAUDE_DIR --gpt GPT_DIR "
            f"--adjudication-dir generated/{d}_relation_review/adjudication --conflicts-csv CONFLICTS.csv --split dev "
            f"--output relation_dev/{d}_dev_relations_silver_v1.jsonl",
            "# Paste each verify_*.md into the named model; save replies under adjudication/responses/. Same again for train:",
            f"python materialize_relation_adjudication.py --packets generated/{d}_relation_review --claude CLAUDE_DIR --gpt GPT_DIR "
            f"--adjudication-dir generated/{d}_relation_review/adjudication --conflicts-csv CONFLICTS.csv --split train "
            f"--output relation_reference/{d}_train_relations_silver_v1.jsonl",
            f"python filter_teacher_relations.py --input relation_reference/{d}_train_relations_silver_v1.jsonl "
            f"--output relation_reference/{d}_train_relations_silver_v1.filtered.jsonl --drop {drop}",
        ]),
        ("8", "Relation teacher (Qwen): score on dev, choose dropped predicates, label train", [
            f"RELATION_TEACHER_ENV={env['qwen']} sbatch run_relation_teacher_quartz.slurm relation_teacher/{d}_qwen_dev.jsonl "
            f"./{ds}/dev.jsonl -- --model {c['relation_teacher_model']}",
            f"python compare_relation_reviews.py --packets generated/{d}_relation_review "
            f"--teacher qwen=relation_teacher/{d}_qwen_dev.jsonl --output-dir generated/{d}_relation_review/teacher_eval",
            "# Predicates with low precision in teacher_eval -> set drop_predicates in the config. Then label train.",
            "# (A Qwen self-check pass, verify_teacher_relations.py, did not help on Alzheimer's: skip it.)",
            f"RELATION_TEACHER_ENV={env['qwen']} sbatch run_relation_teacher_quartz.slurm relation_teacher/{d}_qwen_train.jsonl "
            f"./{ts}/{d}_pubmedbert_data_v1/train.jsonl -- --model {c['relation_teacher_model']}",
            f"python filter_teacher_relations.py --input relation_teacher/{d}_qwen_train.jsonl "
            f"--output relation_teacher/{d}_qwen_train.filtered.jsonl --drop {drop}",
        ]),
        ("9", "Relation student (PURE-style), evaluated on dev", [
            f"PUBMEDBERT_ENV={env['pubmedbert']} sbatch train_relation_student_quartz.slurm relation_teacher/{d}_qwen_train.filtered.jsonl "
            f"relation_dev/{d}_dev_relations_silver_v1.jsonl models/{d}_pubmedbert_student_v1/model-last/encoder "
            f"models/{d}_relation_student_v1 --reference-train relation_reference/{d}_train_relations_silver_v1.filtered.jsonl "
            "--reference-weight 5",
            "# Use model-best (it keeps the best dev epoch; later epochs overfit).",
            "# Measure end-to-end dev F1 for the model report (predicted entities, then relations at 0.05):",
            f"PUBMEDBERT_ENV={env['pubmedbert']} sbatch run_pubmedbert_student_quartz.slurm models/{d}_pubmedbert_student_v1/model-last "
            f"./{ds}/dev.jsonl audit/{d}_dev_ner.jsonl --threshold {c['ner_threshold']}",
            f"python predict_relations.py --ner-predictions audit/{d}_dev_ner.jsonl --model-dir models/{d}_relation_student_v1/model-best "
            f"--output audit/{d}_dev_rel.jsonl --threshold 0.05   # GPU node",
            f"python sweep_relation_thresholds.py --gold relation_dev/{d}_dev_relations_silver_v1.jsonl "
            f"--predictions audit/{d}_dev_rel.jsonl   # report this F1 for the model; the graph keeps min_confidence 0.7",
        ]),
        ("10", "Build the knowledge graph", [
            f"python extract_docling_teacher_corpus.py --input-dir {c['papers_dir']} --input-format {fmt} {manifest}"
            f"--split-manifest ./{ds}/split_manifest.json --include-protected --max-paragraphs-per-document 100000 "
            f"--output kg_release/{d}_v1/paragraphs.jsonl",
            f"python fetch_pubtator.py --documents kg_release/{d}_v1/paragraphs.jsonl --output kg_release/{d}_v1/pubtator_annotations.jsonl"
            "   # login node (needs internet)",
            f"INPUT_FORMAT={fmt} BASE_URI={c['base_uri']} KG_NAME=\"{c['display_name']} KG\" KG_STEM={d}_kg "
            f"NER_MODEL=models/{d}_pubmedbert_student_v1/model-last NER_THRESHOLD={c['ner_threshold']} "
            f"REL_MODEL=models/{d}_relation_student_v1/model-best REL_THRESHOLD={c['relation_threshold']} "
            f"MIN_CONFIDENCE={c['min_confidence']} REGISTRY={d}_concept_registry.json "
            + (f"SYNONYMS={c['synonyms']} " if c.get("synonyms") else "SYNONYMS=none ")
            + f"TRAINING_FILES=\"{ts}/{d}_pubmedbert_data_v1/train.jsonl {ds}/train.jsonl relation_teacher/{d}_qwen_train.filtered.jsonl\" "
            f"sbatch build_kg_release_quartz.slurm {c['papers_dir']} ./{ds}/split_manifest.json kg_release/{d}_v1 "
            f"\"{c['display_name']} corpus\"",
            f"sbatch load_kg_oxigraph_quartz.slurm kg_release/{d}_v1",
        ]),
    ]


def cmd_plan(args: argparse.Namespace) -> int:
    config = load_config(args.config)
    for number, title, commands in plan_stages(config):
        if args.stage is not None and number != str(args.stage):
            continue
        print(f"\n## Stage {number}: {title}\n")
        for command in commands:
            print(command if command.startswith("#") else f"{command}\n")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("init", help="Write a config template for a disease")
    p.add_argument("disease_id")
    p.add_argument("--display-name")
    p.add_argument("--force", action="store_true")
    p.set_defaults(func=cmd_init)
    p = sub.add_parser("check", help="Detect input format and validate glossary/taxonomy")
    p.add_argument("config", type=Path)
    p.add_argument("--repo-root", default=str(HERE.parents[2]), help="Where relative glossary paths start")
    p.set_defaults(func=cmd_check)
    p = sub.add_parser("pilot", help="Copy a fixed sample of papers (one format) to <work_dir>/pilot_inputs")
    p.add_argument("config", type=Path)
    p.set_defaults(func=cmd_pilot)
    p = sub.add_parser("plan", help="Print every command for this disease")
    p.add_argument("config", type=Path)
    p.add_argument("--stage", type=int)
    p.set_defaults(func=cmd_plan)
    args = parser.parse_args()
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
