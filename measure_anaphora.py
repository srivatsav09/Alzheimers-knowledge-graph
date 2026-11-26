#!/usr/bin/env python3
"""How many relations does sentence-level extraction lose to cross-sentence anaphora?

PURE and our relation student only pair entities inside one sentence. In
  "APOE e4 is a common variant. It increases the risk of AD."
the fact "APOE e4 increases_risk_of AD" is lost: "It" is not an entity, so the second sentence
has no pair. This script measures how often such sentences occur and samples them for judging.

    python measure_anaphora.py --input kg_release/v0_year2021/relation_predictions.jsonl --output audit/anaphora

Counts (per sentence, paragraphs re-split with spaCy's rule sentencizer):
  * anaphoric sentences: contain a referring pronoun (it/its/they/their/them) or a demonstrative noun
    phrase ("this protein", "these patients", "such drugs"); expletive "it" ("it is likely that",
    "it has been shown") is excluded;
  * candidates: anaphoric sentences whose previous sentence (same paragraph) has an entity, i.e. an
    antecedent is available;
  * split by how many entities the anaphoric sentence itself has (0 / 1 / 2+). With 1+ entities a
    relation to the antecedent can be lost.
Writes <out>.json and <out>.sample.csv (rows to judge: does the anaphor refer to an earlier entity,
and is a relation lost?).
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import re
from collections import Counter
from pathlib import Path

PRONOUN = r"\b(it|its|itself|they|them|their|themselves)\b"
HEADS = (r"protein|proteins|gene|genes|drug|drugs|compound|compounds|agent|agents|molecule|molecules|peptide|peptides|"
         r"receptor|receptors|enzyme|enzymes|kinase|mutation|mutations|variant|variants|allele|alleles|polymorphism|"
         r"pathway|pathways|mechanism|mechanisms|process|processes|cell|cells|disease|diseases|disorder|disorders|"
         r"condition|conditions|patients|subjects|individuals|participants|biomarker|biomarkers|marker|markers|"
         r"region|regions|structure|structures|treatment|treatments|therapy|therapies|intervention|interventions|"
         r"inhibitor|inhibitors|factor|factors|pathology|lesion|lesions|deposits|aggregates|antibody|antibodies|"
         r"model|mice|animals|cytokine|cytokines|isoform|isoforms|fragment|fragments|complex|symptom|symptoms")
DEMONSTRATIVE = rf"\b(this|these|such|both)\s+(?:\w+\s+)?({HEADS})\b"
ANAPHOR = re.compile(f"{PRONOUN}|{DEMONSTRATIVE}", re.I)
EXPLETIVE = re.compile(r"\bit\s+(is|was|has been|had been|remains|seems|appears|would be|will be|could be|may be|"
                       r"might be|should be|can be|must be)\s+(\w+\s+)?(that|to|possible|likely|unlikely|unclear|"
                       r"important|known|thought|believed|suggested|shown|reported|proposed|noteworthy|worth|"
                       r"necessary|difficult|essential|crucial|evident|clear|plausible|interesting|notable)\b", re.I)


def anaphors(text: str) -> list[str]:
    cleaned = EXPLETIVE.sub(" ", text)
    return [m.group(0) for m in ANAPHOR.finditer(cleaned)]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--input", type=Path, required=True, help="relation_predictions.jsonl (entities + relations)")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--sample-size", type=int, default=200)
    parser.add_argument("--seed", type=int, default=13)
    args = parser.parse_args()

    import spacy

    nlp = spacy.blank("en")
    nlp.add_pipe("sentencizer")
    rng = random.Random(args.seed)
    s = Counter()
    anaphor_words = Counter()
    sample: list[dict] = []
    seen_candidates = 0
    with args.input.open(encoding="utf-8") as stream:
        for line in stream:
            if not line.strip():
                continue
            r = json.loads(line)
            s["paragraphs"] += 1
            s["relations_extracted"] += len(r.get("relations") or [])
            text = r["text"]
            entities = r.get("entities") or []
            sentences = [(sent.start_char, sent.end_char) for sent in nlp(text).sents]
            ents_in = [[e for e in entities if a <= int(e["start_char"]) and int(e["end_char"]) <= b] for a, b in sentences]
            for i, (a, b) in enumerate(sentences):
                s["sentences"] += 1
                sentence = text[a:b]
                found = anaphors(sentence)
                if not found:
                    continue
                s["anaphoric_sentences"] += 1
                anaphor_words.update(w.lower().split()[0] for w in found)
                if i == 0 or not ents_in[i - 1]:
                    continue
                n = len(ents_in[i])
                bucket = "0" if n == 0 else "1" if n == 1 else "2plus"
                s["candidates"] += 1
                s[f"candidates_with_{bucket}_entities"] += 1
                if n == 0:
                    continue
                seen_candidates += 1
                row = {"document_id": r["document_id"], "previous_sentence": text[sentences[i - 1][0]:sentences[i - 1][1]],
                       "sentence": sentence, "anaphors": "; ".join(found),
                       "entities_in_previous": "; ".join(f"{e['text']} [{e['broad_type']}]" for e in ents_in[i - 1]),
                       "entities_in_sentence": "; ".join(f"{e['text']} [{e['broad_type']}]" for e in ents_in[i])}
                if len(sample) < args.sample_size:
                    sample.append(row)
                else:
                    j = rng.randrange(seen_candidates)
                    if j < args.sample_size:
                        sample[j] = row
            if s["paragraphs"] % 20000 == 0:
                print(f"{s['paragraphs']} paragraphs", flush=True)

    pct = lambda part, whole: round(100 * part / whole, 1) if whole else 0.0
    report = {
        "paragraphs": s["paragraphs"], "sentences": s["sentences"],
        "relations_extracted": s["relations_extracted"],
        "anaphoric_sentences": s["anaphoric_sentences"],
        "anaphoric_sentences_pct": pct(s["anaphoric_sentences"], s["sentences"]),
        "candidates_antecedent_in_previous_sentence": s["candidates"],
        "candidates_pct_of_sentences": pct(s["candidates"], s["sentences"]),
        "candidates_by_entities_in_sentence": {k: s[f"candidates_with_{k}_entities"] for k in ("0", "1", "2plus")},
        "candidates_that_can_lose_a_relation": s["candidates_with_1_entities"] + s["candidates_with_2plus_entities"],
        "top_anaphor_words": dict(anaphor_words.most_common(20)),
        "how_to_estimate": "judge the sample: lost_relations_per_row x candidates_that_can_lose_a_relation "
                           "= estimated relations lost; compare with relations_extracted",
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    Path(f"{args.output}.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    with open(f"{args.output}.sample.csv", "w", encoding="utf-8", newline="") as out:
        rows = [{"row_id": k, **row} for k, row in enumerate(sample, 1)]
        writer = csv.DictWriter(out, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
