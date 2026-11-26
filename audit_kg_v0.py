#!/usr/bin/env python3
"""v0 problem finder on the full release (no gold labels needed): measures how common each suspected
problem is, and writes a stratified sample of statements to judge by hand (-> KG precision).

    python audit_kg_v0.py --release-dir kg_release/v0_year2021 --output audit/v0_kg

Uses relation_predictions.jsonl, alzheimers_kg.facts.csv and (optional) pubtator_annotations.jsonl.
Writes <out>.json, <out>.md, <out>.sample_to_judge.csv, <out>.unlinked_top.csv.
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

from relations_to_ttl import PubTatorLinker, key

NEGATION = re.compile(r"\b(no|not|never|neither|nor|without|absence of|lack of|failed to|did not|does not|"
                      r"do not|was not|were not|is not|are not|cannot|unrelated|independent of)\b", re.I)
HEDGE = re.compile(r"\b(may|might|could|possibly|potential(ly)?|suggest(s|ed|ing)?|likely|putative|"
                   r"whether|hypothes\w+|remains? unclear|appears? to|seems? to)\b", re.I)
CITATION = re.compile(r"(et al\.|\bdoi\b|\(\d{4}\)|\b\d{4};\s*\d+|[A-Z][a-z]+ [A-Z]{1,3}(, [A-Z][a-z]+ [A-Z]{1,3}){2,})")
FRONT_MATTER = re.compile(r"\b(university|department|institute|hospital|school of|college of|"
                          r"funded by|grant|acknowledg\w+|copyright|received:|accepted:|correspondence|"
                          r"conflict of interest|competing interests?|author contributions?)\b", re.I)
GENERIC = {"patients", "patient", "symptoms", "symptom", "disease", "diseases", "study", "studies", "treatment",
           "treatments", "risk", "memory", "cognition", "brain", "participants", "subjects", "individuals",
           "people", "therapy", "therapies", "drugs", "drug", "disorder", "disorders", "condition", "conditions",
           "pathology", "dementia symptoms", "cognitive function", "function", "impairment", "outcomes"}


def citation_like(text: str) -> bool:
    return len(CITATION.findall(text)) >= 2


def front_matter_like(text: str) -> bool:
    return len(FRONT_MATTER.findall(text)) >= 2 or (len(text) < 400 and bool(FRONT_MATTER.search(text)))


def pct(part: int, whole: int) -> float:
    return round(100 * part / whole, 1) if whole else 0.0


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--release-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--sample-size", type=int, default=200)
    parser.add_argument("--seed", type=int, default=13)
    args = parser.parse_args()
    csv.field_size_limit(min(sys.maxsize, 2**31 - 1))
    rd = args.release_dir
    pubtator_path = rd / "pubtator_annotations.jsonl"
    linker = PubTatorLinker(pubtator_path if pubtator_path.exists() else None)

    s: Counter = Counter()
    type_counts, type_linked = Counter(), Counter()
    unlinked: dict[str, Counter] = defaultdict(Counter)
    ner_bands, rel_bands, predicates = Counter(), Counter(), Counter()
    odd_entities = Counter()
    odd_examples: dict[str, list] = defaultdict(list)
    rng = random.Random(args.seed)
    reservoir: dict[str, list] = {"high": [], "low": []}
    seen_by_tier = Counter()
    half = args.sample_size // 2

    with (rd / "relation_predictions.jsonl").open(encoding="utf-8") as stream:
        for line in stream:
            if not line.strip():
                continue
            r = json.loads(line)
            s["paragraphs"] += 1
            text = r["text"]
            noisy_cite, noisy_front = citation_like(text), front_matter_like(text)
            s["paragraphs_citation_like"] += noisy_cite
            s["paragraphs_front_matter_like"] += noisy_front
            for e in r.get("entities") or []:
                s["mentions"] += 1
                kind = e["broad_type"]
                type_counts[kind] += 1
                score = e.get("score")
                if score is not None:
                    ner_bands[f"{int(float(score) * 20) / 20:.2f}"] += 1
                if linker.link(r["document_id"], kind, e["text"]):
                    type_linked[kind] += 1
                else:
                    unlinked[kind][key(e["text"])] += 1
                words = e["text"].split()
                problem = None
                if len(words) >= 7:
                    problem = "very_long_span_7plus_words"
                elif re.fullmatch(r"[\d.,%±\-\s]+", e["text"]):
                    problem = "numeric_only"
                elif e["text"].count("(") != e["text"].count(")"):
                    problem = "unbalanced_parenthesis"
                elif len(e["text"]) <= 2:
                    problem = "one_or_two_characters"
                if problem:
                    odd_entities[problem] += 1
                    if len(odd_examples[problem]) < 8:
                        odd_examples[problem].append(f"{e['text']} [{kind}]")
            for rel in r.get("relations") or []:
                s["statements"] += 1
                score = float(rel.get("score") or 0)
                predicates[rel["predicate"]] += 1
                rel_bands[f"{int(score * 10) / 10:.1f}"] += 1
                evidence = rel.get("evidence", "")
                neg, hedge = bool(NEGATION.search(evidence)), bool(HEDGE.search(evidence))
                s["statements_with_negation_cue"] += neg
                s["statements_with_hedge_cue"] += hedge
                s["statements_in_citation_like_paragraph"] += noisy_cite
                s["statements_in_front_matter_like_paragraph"] += noisy_front
                same = key(rel["subject"]["text"]) == key(rel["object"]["text"])
                s["statements_same_text_both_ends"] += same
                s["statements_evidence_over_600_chars"] += len(evidence) > 600
                sub_generic = key(rel["subject"]["text"]) in GENERIC
                obj_generic = key(rel["object"]["text"]) in GENERIC
                s["statements_with_generic_argument"] += sub_generic or obj_generic
                tier = "high" if score >= 0.7 else "low"
                seen_by_tier[tier] += 1
                row = {"tier": tier, "score": round(score, 3), "document_id": r["document_id"],
                       "subject": rel["subject"]["text"], "subject_type": rel["subject"]["broad_type"],
                       "predicate": rel["predicate"], "object": rel["object"]["text"],
                       "object_type": rel["object"]["broad_type"], "evidence": evidence,
                       "flag_negation": int(neg), "flag_hedge": int(hedge),
                       "flag_noise_paragraph": int(noisy_cite or noisy_front),
                       "judge_correct(1/0)": "", "error_type": "", "notes": ""}
                bucket = reservoir[tier]
                if len(bucket) < half:
                    bucket.append(row)
                else:
                    j = rng.randrange(seen_by_tier[tier])
                    if j < half:
                        bucket[j] = row

    # ---- facts-level checks
    facts = list(csv.DictReader((rd / "alzheimers_kg.facts.csv").open(encoding="utf-8")))
    by_pair = defaultdict(set)
    degree = Counter()
    self_loops = 0
    for f in facts:
        by_pair[(f["subject_iri"], f["object_iri"])].add(f["predicate"])
        if f["subject_iri"] == f["object_iri"]:
            self_loops += 1
        if int(f["support_documents"]) >= 2:
            degree[(f["subject"], f["subject_type"])] += 1
            degree[(f["object"], f["object_type"])] += 1
    contradictions = Counter()
    for preds in by_pair.values():
        if {"increases_risk_of", "decreases_risk_of"} <= preds:
            contradictions["increases_risk_of+decreases_risk_of"] += 1
        if {"causes", "treats"} <= preds:
            contradictions["causes+treats"] += 1
        if len(preds) >= 3:
            contradictions["3plus_predicates_same_pair"] += 1
    edges = [f for f in facts if int(f["support_documents"]) >= 2]
    generic_edges = sum(1 for f in edges if key(f["subject"]) in GENERIC or key(f["object"]) in GENERIC)
    reverse_dupes = sum(1 for (a, b), preds in by_pair.items() if a < b and preds & by_pair.get((b, a), set())
                        and not preds & {"associated_with", "interacts_with"})

    st = s["statements"]
    report = {
        "corpus": {"paragraphs": s["paragraphs"],
                   "citation_like_paragraphs_pct": pct(s["paragraphs_citation_like"], s["paragraphs"]),
                   "front_matter_like_paragraphs_pct": pct(s["paragraphs_front_matter_like"], s["paragraphs"])},
        "entities": {
            "mentions": s["mentions"],
            "by_type": dict(type_counts.most_common()),
            "linked_pct_by_type": {k: pct(type_linked[k], v) for k, v in type_counts.most_common()},
            "ner_score_histogram": dict(sorted(ner_bands.items())),
            "odd_spans": {k: {"count": v, "pct": pct(v, s["mentions"]), "examples": odd_examples[k]}
                          for k, v in odd_entities.most_common()},
        },
        "statements": {
            "total": st,
            "predicates": dict(predicates.most_common()),
            "score_histogram": dict(sorted(rel_bands.items())),
            **{k.replace("statements_", "") + "_pct": pct(v, st) for k, v in s.items() if k.startswith("statements_")},
        },
        "facts": {
            "total": len(facts), "edges_2plus_papers": len(edges),
            "single_paper_facts_pct": pct(len(facts) - len(edges), len(facts)),
            "self_loops": self_loops,
            "same_pair_both_directions_same_directed_predicate": reverse_dupes,
            "contradictory_pairs": dict(contradictions),
            "edges_with_generic_concept_pct": pct(generic_edges, len(edges)),
            "top_hub_concepts_in_edges": [f"{n} [{t}]: {d}" for (n, t), d in degree.most_common(30)],
        },
        "linking": {"pubtator_used": pubtator_path.exists(),
                    "top_unlinked_by_type": {k: unlinked[k].most_common(15) for k in sorted(unlinked)}},
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    Path(f"{args.output}.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    sample = reservoir["high"] + reservoir["low"]
    rng.shuffle(sample)
    with open(f"{args.output}.sample_to_judge.csv", "w", encoding="utf-8", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=list(sample[0]))
        writer.writeheader()
        writer.writerows(sample)
    with open(f"{args.output}.unlinked_top.csv", "w", encoding="utf-8", newline="") as out:
        writer = csv.writer(out)
        writer.writerow(["type", "surface_key", "mentions"])
        for kind in sorted(unlinked):
            for surface, n in unlinked[kind].most_common(100):
                writer.writerow([kind, surface, n])

    md = ["# v0 KG audit", ""]
    for section, values in report.items():
        md.append(f"## {section}")
        for k, v in values.items():
            md.append(f"- **{k}**: {json.dumps(v, ensure_ascii=False) if isinstance(v, (dict, list)) else v}")
        md.append("")
    Path(f"{args.output}.md").write_text("\n".join(md), encoding="utf-8")
    print("\n".join(md))


if __name__ == "__main__":
    main()
