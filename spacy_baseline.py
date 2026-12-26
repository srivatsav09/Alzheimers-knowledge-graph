#!/usr/bin/env python3
"""Glossary + spaCy baseline extractor (the professor's spacy_to_graph approach, made comparable).

Entities: a spaCy EntityRuler built from the concept registry (the team glossary), optionally plus
linking_synonyms_v1.json. Relations: dependency patterns (active, passive, copula) whose verb or noun
is mapped to the same 11 predicates as the transformer pipeline, with the same type rules.
Negation and modality are read from the clause, as in spacy_to_graph_ar_el_ip_neg.ipynb.
Optionally, Coreferee resolves pronoun arguments ("It increases the risk of AD").

The output has the same format as predict_relations.py (plus "predictions" = the entities, so
audit_v0_dev.py can score it), so relations_to_ttl.py, the audits and the judging work unchanged.

    python spacy_baseline.py --input paragraphs.jsonl --output spacy_relations.jsonl \
        --registry alzheimers_concept_registry.json [--synonyms linking_synonyms_v1.json] \
        [--model en_core_web_trf] [--coreferee] [--shard 0 --num-shards 4]
"""

from __future__ import annotations

import argparse
import json
import time
from collections import Counter
from pathlib import Path
from typing import Any

# --------------------------------------------------------------------------- lexicon
# (verb lemma) -> predicate for "SUBJ verb OBJ" (active) and "OBJ is verb-ed by SUBJ" (passive).
VERB_OBJECT = {
    "cause": "causes", "induce": "causes", "trigger": "causes", "provoke": "causes",
    "promote": "contributes_to", "exacerbate": "contributes_to", "aggravate": "contributes_to",
    "accelerate": "contributes_to", "drive": "contributes_to", "worsen": "contributes_to",
    "treat": "treats", "alleviate": "treats", "ameliorate": "treats", "cure": "treats",
    "diagnose": "used_to_diagnose", "detect": "used_to_diagnose",
    "bind": "interacts_with", "phosphorylate": "interacts_with", "cleave": "interacts_with",
    "predict": "biomarker_for", "indicate": "biomarker_for",
}
# Verbs whose grammatical object is the disease and subject the feature: "plaques characterize AD".
VERB_OBJECT_REVERSED = {"characterize": "has_phenotype"}
# (verb lemma, preposition) -> predicate: "SUBJ verb PREP OBJ", active or passive.
VERB_PREP = {
    ("contribute", "to"): "contributes_to", ("lead", "to"): "causes", ("result", "in"): "causes",
    ("give", "rise"): "causes",
    ("associate", "with"): "associated_with", ("correlate", "with"): "associated_with",
    ("link", "to"): "associated_with", ("link", "with"): "associated_with",
    ("relate", "to"): "associated_with", ("involve", "in"): "associated_with",
    ("implicate", "in"): "associated_with",
    ("interact", "with"): "interacts_with", ("bind", "to"): "interacts_with",
    ("accumulate", "in"): "located_in", ("deposit", "in"): "located_in", ("localize", "to"): "located_in",
    ("localize", "in"): "located_in", ("locate", "in"): "located_in", ("find", "in"): "located_in",
    ("express", "in"): "located_in", ("aggregate", "in"): "located_in",
    ("predispose", "to"): "increases_risk_of", ("protect", "against"): "decreases_risk_of",
    ("use", "for"): "treats",
}
RISK_UP = {"increase", "raise", "elevate", "heighten", "double", "enhance"}
RISK_DOWN = {"reduce", "lower", "decrease", "diminish", "lessen"}
# Copula "SUBJ is a NOUN PREP OBJ" -> predicate; reversed = the OBJ is the predicate's subject.
COPULA_NOUN = {
    ("factor", "for"): ("increases_risk_of", False), ("factor", "of"): ("increases_risk_of", False),
    ("biomarker", "for"): ("biomarker_for", False), ("biomarker", "of"): ("biomarker_for", False),
    ("marker", "for"): ("biomarker_for", False), ("marker", "of"): ("biomarker_for", False),
    ("predictor", "of"): ("biomarker_for", False),
    ("cause", "of"): ("causes", False), ("contributor", "to"): ("contributes_to", False),
    ("treatment", "for"): ("treats", False), ("treatment", "of"): ("treats", False),
    ("therapy", "for"): ("treats", False),
    ("hallmark", "of"): ("has_phenotype", True), ("feature", "of"): ("has_phenotype", True),
    ("symptom", "of"): ("has_phenotype", True), ("sign", "of"): ("has_phenotype", True),
    ("characteristic", "of"): ("has_phenotype", True),
}
MODALS = {"can", "could", "may", "might", "must", "should", "would"}
HEDGE_VERBS = {"suggest", "propose", "hypothesize", "speculate"}
SUBJ = {"nsubj", "csubj"}
SUBJ_PASS = {"nsubjpass", "nsubj:pass"}
OBJ = {"dobj", "obj"}


# --------------------------------------------------------------------------- pipeline
def build_nlp(model: str, patterns: list[dict[str, Any]], use_coreferee: bool, gpu: bool):
    import spacy

    if gpu:
        spacy.require_gpu()
    nlp = spacy.load(model, exclude=["ner"] if not use_coreferee else [])
    if "ner" in nlp.pipe_names:
        nlp.disable_pipe("ner")  # entities come only from the glossary ruler
    ruler = nlp.add_pipe("entity_ruler", config={"phrase_matcher_attr": "LOWER", "overwrite_ents": True})
    ruler.add_patterns(patterns)
    if use_coreferee:
        import coreferee  # noqa: F401  (registers the factory)
        nlp.add_pipe("coreferee")
    return nlp


def glossary_patterns(registry_path: Path, synonyms_path: Path | None) -> tuple[list[dict], Counter]:
    payload = json.loads(registry_path.read_text(encoding="utf-8"))
    concepts = payload["concepts"] if isinstance(payload, dict) and "concepts" in payload else payload
    concepts = list(concepts.values()) if isinstance(concepts, dict) else concepts
    terms: dict[tuple[str, str], str] = {}
    source = Counter()
    for concept in concepts:
        for term in [concept.get("preferred_term") or "", *(concept.get("synonyms") or [])]:
            if term.strip():
                terms.setdefault((term.strip().lower(), "LOWER"), concept["broad_type"])
        for acronym in concept.get("acronyms") or []:
            if acronym.strip():
                terms.setdefault((acronym.strip(), "ORTH"), concept["broad_type"])
    source["registry_terms"] = len(terms)
    if synonyms_path:
        for concept in json.loads(synonyms_path.read_text(encoding="utf-8"))["concepts"]:
            for term in [concept["label"], *concept.get("synonyms", [])]:
                terms.setdefault((term.strip().lower(), "LOWER"), concept["types"][0])
        source["with_synonyms_terms"] = len(terms)
    patterns = []
    for (term, attr), label in terms.items():
        # A phrase pattern on LOWER is case-insensitive; short acronyms must match exactly (ORTH).
        if attr == "ORTH" or (len(term) <= 3 and term.isupper()):
            patterns.append({"label": label, "pattern": [{"ORTH": t} for t in term.split()]})
        else:
            patterns.append({"label": label, "pattern": term})
    return patterns, source


# --------------------------------------------------------------------------- extraction
class Extractor:
    def __init__(self, schema: dict[str, Any], use_coreferee: bool):
        self.schema = schema["predicates"]
        self.use_coreferee = use_coreferee

    def type_ok(self, predicate: str, subject_type: str, object_type: str) -> bool:
        spec = self.schema[predicate]
        ok = subject_type in spec["subject_types"] and object_type in spec["object_types"]
        if not ok and spec.get("symmetric"):
            ok = object_type in spec["subject_types"] and subject_type in spec["object_types"]
        return ok

    def entities_for(self, doc, head, stats: Counter) -> list[tuple[Any, str | None]]:
        """Glossary entities an argument head refers to: the entity covering it, or entities in its
        noun phrase ("the accumulation of amyloid plaques" -> amyloid plaques); conjuncts included;
        pronouns resolved with Coreferee when enabled. Returns (entity span, antecedent note)."""
        heads = [head] + [c for c in head.conjuncts]
        found: list[tuple[Any, str | None]] = []
        for h in heads:
            if self.use_coreferee and h.pos_ == "PRON":
                resolved = doc._.coref_chains.resolve(h) or []
                for token in resolved:
                    ent = self.covering(doc, token)
                    if ent is not None:
                        found.append((ent, f"{h.text} -> {ent.text}"))
                        stats["arguments_resolved_by_coreferee"] += 1
                continue
            ent = self.covering(doc, h)
            if ent is not None:
                found.append((ent, None))
                continue
            phrase = [e for e in doc.ents if h.left_edge.i <= e.start and e.end - 1 <= h.right_edge.i]
            if len(phrase) == 1:  # only when unambiguous
                found.append((phrase[0], None))
        return found

    @staticmethod
    def covering(doc, token):
        for ent in doc.ents:
            if ent.start <= token.i < ent.end:
                return ent
        return None

    @staticmethod
    def operators(anchor) -> tuple[str, str]:
        tokens = list(anchor.children) + [anchor]
        negative = any(t.dep_ == "neg" or t.lower_ in {"not", "no", "never"} for t in tokens)
        hedged = any(t.lemma_.lower() in MODALS and t.dep_ in {"aux", "auxpass"} for t in tokens)
        governor = anchor.head
        for _ in range(3):  # "Studies suggest that X causes Y"
            if governor.lemma_.lower() in HEDGE_VERBS:
                hedged = True
            if governor == governor.head:
                break
            governor = governor.head
        return ("negative" if negative else "positive"), ("hedged" if hedged else "asserted")

    def subjects_of(self, verb, children, passive: bool) -> tuple[list, list]:
        """(active subjects, passive subjects) of a verb. spacy_pair_relations.py overrides this to
        give a clause without its own subject the subject of the clause it hangs on."""
        return [c for c in children if c.dep_ in SUBJ], [c for c in children if c.dep_ in SUBJ_PASS]

    def candidates(self, doc):
        """Yield (subject head, object head, predicate, anchor, trigger)."""
        for verb in doc:
            if verb.pos_ not in {"VERB", "AUX"}:
                continue
            lemma = verb.lemma_.lower()
            children = list(verb.children)
            passive = any(c.dep_ in SUBJ_PASS or c.dep_ == "auxpass" for c in children)
            subjects, patients = self.subjects_of(verb, children, passive)
            objects = [c for c in children if c.dep_ in OBJ]
            preps = [c for c in children if c.dep_ in {"prep", "agent"}]
            agents = [p for c in children if c.dep_ == "agent" or (c.dep_ == "prep" and c.lower_ == "by")
                      for p in c.children if p.dep_ == "pobj"]

            # Copula: "X is a risk factor for Y", "plaques are a hallmark of AD"
            if lemma == "be":
                for attr in (c for c in children if c.dep_ == "attr"):
                    for prep in (c for c in attr.children if c.dep_ == "prep"):
                        key = (attr.lemma_.lower(), prep.lower_)
                        if key in COPULA_NOUN:
                            predicate, reverse = COPULA_NOUN[key]
                            for pobj in (c for c in prep.children if c.dep_ == "pobj"):
                                for subj in subjects:
                                    yield ((pobj, subj) if reverse else (subj, pobj)) + (predicate, verb, f"be {key[0]} {key[1]}")
                continue

            # "X increases the risk of Y" / "X reduces the risk of Y"
            for obj in objects:
                if obj.lemma_.lower() == "risk" and lemma in RISK_UP | RISK_DOWN:
                    predicate = "increases_risk_of" if lemma in RISK_UP else "decreases_risk_of"
                    for prep in (c for c in obj.children if c.dep_ == "prep" and c.lower_ in {"of", "for"}):
                        for pobj in (c for c in prep.children if c.dep_ == "pobj"):
                            for subj in subjects:
                                yield subj, pobj, predicate, verb, f"{lemma} risk {prep.lower_}"

            if lemma in VERB_OBJECT:
                predicate = VERB_OBJECT[lemma]
                if not passive:
                    for subj in subjects:
                        for obj in objects:
                            yield subj, obj, predicate, verb, lemma
                else:
                    for agent in agents:
                        for patient in patients:
                            yield agent, patient, predicate, verb, f"{lemma} (passive)"
            if lemma in VERB_OBJECT_REVERSED:
                predicate = VERB_OBJECT_REVERSED[lemma]
                if passive:  # "AD is characterized by plaques": AD has_phenotype plaques
                    for patient in patients:
                        for agent in agents:
                            yield patient, agent, predicate, verb, f"{lemma} (passive)"
                else:
                    for subj in subjects:
                        for obj in objects:
                            yield obj, subj, predicate, verb, lemma

            for prep in preps:
                key = (lemma, prep.lower_)
                if key not in VERB_PREP:
                    continue
                predicate = VERB_PREP[key]
                for pobj in (c for c in prep.children if c.dep_ == "pobj"):
                    for subj in (patients if passive else subjects):
                        yield subj, pobj, predicate, verb, f"{lemma} {prep.lower_}"

    def extract(self, doc, stats: Counter) -> list[dict[str, Any]]:
        out = []
        for subj_head, obj_head, predicate, anchor, trigger in self.candidates(doc):
            stats["pattern_matches"] += 1
            subjects = self.entities_for(doc, subj_head, stats)
            objects = self.entities_for(doc, obj_head, stats)
            if not subjects or not objects:
                stats["pattern_without_glossary_entities"] += 1
                continue
            polarity, certainty = self.operators(anchor)
            for subj, s_note in subjects:
                for obj, o_note in objects:
                    if subj == obj:
                        continue
                    if not self.type_ok(predicate, subj.label_, obj.label_):
                        stats[f"type_rejected_{predicate}"] += 1
                        continue
                    out.append({"subject": subj, "object": obj, "predicate": predicate, "anchor": anchor,
                                "trigger": trigger, "polarity": polarity, "certainty": certainty,
                                "coreference": s_note or o_note})
        return out


def set_given_entities(doc, entities: list[dict[str, Any]], stats: Counter) -> None:
    """Replace doc.ents with externally given entities. spaCy entities cannot overlap, so nested
    entities keep only the longest span (counted in stats)."""
    from spacy.util import filter_spans

    spans = []
    for e in entities:
        span = doc.char_span(int(e["start_char"]), int(e["end_char"]), label=e["broad_type"], alignment_mode="expand")
        if span is not None:
            spans.append(span)
    kept = filter_spans(spans)
    stats["given_entities"] += len(entities)
    stats["given_entities_dropped_nested"] += len(spans) - len(kept)
    doc.ents = kept


def to_record(record: dict[str, Any], doc, relations: list[dict[str, Any]], schema: dict[str, Any],
              model_name: str) -> dict[str, Any]:
    entities, ids = [], {}
    for i, ent in enumerate(doc.ents, 1):
        eid = f"E{i}"
        ids[(ent.start_char, ent.end_char)] = eid
        entities.append({"entity_id": eid, "start_char": ent.start_char, "end_char": ent.end_char,
                         "text": ent.text, "broad_type": ent.label_, "score": 1.0})
    sentences = []
    for k, sent in enumerate(doc.sents, 1):
        sentences.append({"sentence_id": f"S{k}", "start_char": sent.start_char, "end_char": sent.end_char,
                          "text": sent.text, "entity_ids": [ids[(e.start_char, e.end_char)] for e in sent.ents]})
    sentence_of = {s["sentence_id"]: s for s in sentences}
    out_relations, seen = [], set()
    for rel in relations:
        subj, obj = rel["subject"], rel["object"]
        sid, oid = ids[(subj.start_char, subj.end_char)], ids[(obj.start_char, obj.end_char)]
        if schema["predicates"][rel["predicate"]].get("symmetric") and int(oid[1:]) < int(sid[1:]):
            subj, obj, sid, oid = obj, subj, oid, sid
        key = (sid, rel["predicate"], oid)
        if key in seen:
            continue
        seen.add(key)
        sentence_id = f"S{list(doc.sents).index(rel['anchor'].sent) + 1}"
        out_relations.append({
            "sentence_id": sentence_id, "subject_id": sid, "object_id": oid,
            "subject": {"start_char": subj.start_char, "end_char": subj.end_char, "text": subj.text, "broad_type": subj.label_},
            "object": {"start_char": obj.start_char, "end_char": obj.end_char, "text": obj.text, "broad_type": obj.label_},
            "predicate": rel["predicate"], "score": 1.0, "evidence": sentence_of[sentence_id]["text"],
            "polarity": rel["polarity"], "certainty": rel["certainty"], "trigger": rel["trigger"],
            **({"coreference": rel["coreference"]} if rel["coreference"] else {}),
        })
    return {"document_id": record["document_id"], "paragraph_id": record["paragraph_id"], "text": record["text"],
            "entities": entities, "predictions": entities, "sentences": sentences, "relations": out_relations,
            "relation_model": f"spacy-baseline ({model_name})", "relation_threshold": 1.0}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--input", type=Path, required=True, help="paragraph JSONL with document_id, paragraph_id, text")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--registry", type=Path, required=True)
    parser.add_argument("--synonyms", type=Path, help="also add linking_synonyms_v1.json terms to the glossary")
    parser.add_argument("--schema", type=Path, default=Path(__file__).with_name("relation_schema.json"))
    parser.add_argument("--model", default="en_core_web_trf")
    parser.add_argument("--coreferee", action="store_true")
    parser.add_argument("--gpu", action="store_true")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--entities-from", type=Path,
                        help="use these entities instead of the glossary (JSONL with paragraph_id and entities or "
                             "predictions): compares the relation METHODS on the same entities")
    args = parser.parse_args()

    schema = json.loads(args.schema.read_text(encoding="utf-8"))
    patterns, sources = glossary_patterns(args.registry, args.synonyms)
    nlp = build_nlp(args.model, patterns, args.coreferee, args.gpu)
    extractor = Extractor(schema, args.coreferee)
    records = []
    with args.input.open(encoding="utf-8") as stream:
        for i, line in enumerate(stream):
            if line.strip() and i % args.num_shards == args.shard:
                records.append(json.loads(line))
                if args.limit and len(records) >= args.limit:
                    break
    print(f"{len(records)} paragraphs (shard {args.shard}/{args.num_shards}); {len(patterns)} glossary patterns; "
          f"pipeline {nlp.pipe_names}", flush=True)

    stats = Counter(sources)
    given: dict[str, list[dict[str, Any]]] = {}
    if args.entities_from:
        with args.entities_from.open(encoding="utf-8") as stream:
            for line in stream:
                if line.strip():
                    r = json.loads(line)
                    given[r["paragraph_id"]] = r.get("entities") or r.get("predictions") or []
        nlp.disable_pipe("entity_ruler")
    started = time.time()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8", newline="\n") as sink:
        texts = (r["text"] for r in records)
        for n, (record, doc) in enumerate(zip(records, nlp.pipe(texts, batch_size=args.batch_size)), 1):
            if args.entities_from:
                set_given_entities(doc, given.get(record["paragraph_id"], []), stats)
            relations = extractor.extract(doc, stats)
            out = to_record(record, doc, relations, schema, args.model)
            stats["paragraphs"] += 1
            stats["entities"] += len(out["entities"])
            stats["relations"] += len(out["relations"])
            stats["relations_negated"] += sum(r["polarity"] == "negative" for r in out["relations"])
            stats["relations_hedged"] += sum(r["certainty"] == "hedged" for r in out["relations"])
            stats["relations_via_coreferee"] += sum("coreference" in r for r in out["relations"])
            for r in out["relations"]:
                stats[f"predicate_{r['predicate']}"] += 1
            sink.write(json.dumps(out, ensure_ascii=False) + "\n")
            if n % 2000 == 0:
                rate = n / (time.time() - started)
                print(f"[{n}/{len(records)}] {rate:.1f} paragraphs/s relations={stats['relations']}", flush=True)
    summary = {"input": str(args.input), "output": str(args.output), "model": args.model, "coreferee": args.coreferee,
               "minutes": round((time.time() - started) / 60, 1), **dict(sorted(stats.items()))}
    args.output.with_suffix(".summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
