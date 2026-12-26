#!/usr/bin/env python3
"""spaCy relation extraction that starts from entity pairs, with a step-by-step comparison.

spacy_baseline.py starts from a verb and looks for entities around it, so it misses most relations. Here the
entities are given and each step adds one idea:

  rules            spacy_baseline.py unchanged
  + arguments      an argument with several entities in its phrase uses the ones nearest its head word
  + clauses        clause splitting: a clause without its own subject takes the subject of the clause it hangs
                   on ("plaques accumulate in the cortex, leading to X" -> "plaques lead to X")
  triggers         entity pairs first: the words connecting the pair in the parse tree, looked up in a trigger
                   list learned from the training relations
  classifier       entity pairs first: logistic regression on spaCy features of the pair, incl. "no relation"

Pairs, type rules, decoding and scoring are the PURE student's own (train_relation_student.py), so the
numbers are comparable with it. Runs on CPU.

    # compare the steps on train, cross-validated by paper; never reads dev
    python spacy_pair_relations.py compare --train train_relations_silver_v1.filtered.jsonl --output cv.json
    # train the final classifier (add Qwen's labels with --teacher); threshold comes from `compare`
    python spacy_pair_relations.py train --train ... --teacher ... --model model.joblib
    # predict (input needs entities + sentences; adds "relations"); --score if it has reference relations
    python spacy_pair_relations.py predict --model model.joblib --input in.jsonl --output out.jsonl [--score]
"""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict, deque
from pathlib import Path
from typing import Any

from spacy_baseline import SUBJ, SUBJ_PASS, Extractor, set_given_entities
from train_relation_student import NO_RELATION, build_examples, decode, gold_relations, read_jsonl, score

THRESHOLDS = [0.03, 0.05, 0.07, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.5, 0.6, 0.7, 0.8]


# --------------------------------------------------------------------------- rules, step by step
class SteppedExtractor(Extractor):
    def __init__(self, schema: dict[str, Any], arguments: bool, clauses: bool):
        super().__init__(schema, use_coreferee=False)
        self.arguments, self.clauses = arguments, clauses

    def entities_for(self, doc, head, stats):
        found = super().entities_for(doc, head, stats)
        if found or not self.arguments:
            return found
        phrase = [e for e in doc.ents if head.left_edge.i <= e.start and e.end - 1 <= head.right_edge.i]
        depth = {e: next((d for d, t in enumerate([e.root, *e.root.ancestors]) if t == head), 99) for e in phrase}
        return [(e, None) for e in phrase if depth[e] == min(depth.values())]

    def subjects_of(self, verb, children, passive):
        subjects, patients = super().subjects_of(verb, children, passive)
        node = verb
        while self.clauses and not subjects and not patients and node.dep_ in {"conj", "advcl", "acl", "xcomp", "relcl"}:
            node = node.head
            if node.pos_ not in {"VERB", "AUX"}:  # "plaques causing X", "a drug that treats X"
                inherited = [node]
            else:
                inherited = [c for c in node.children if c.dep_ in SUBJ | SUBJ_PASS]
            if inherited:
                return ([], inherited) if passive else (inherited, [])
        # "a drug that treats X": the pronoun stands for the noun the clause modifies
        if self.clauses and verb.dep_ == "relcl":
            swap = lambda ts: [verb.head if t.lower_ in {"that", "which", "who"} else t for t in ts]
            return swap(subjects), swap(patients)
        return subjects, patients


def rule_relations(records, docs, schema, symmetric, arguments: bool, clauses: bool):
    extractor, stats = SteppedExtractor(schema, arguments, clauses), Counter()
    predicted: dict[str, set[tuple[str, str, str]]] = {}
    for record, doc in zip(records, docs):
        set_given_entities(doc, record["entities"], Counter())
        ids = {}
        for e in record["entities"]:
            span = doc.char_span(e["start_char"], e["end_char"], alignment_mode="expand")
            if span is not None:
                ids.setdefault((span.start, span.end), e["entity_id"])
        for rel in extractor.extract(doc, stats):
            s, o = (ids[(x.start, x.end)] for x in (rel["subject"], rel["object"]))
            if rel["predicate"] in symmetric and int(s[1:]) > int(o[1:]):
                s, o = o, s
            predicted.setdefault(record["paragraph_id"], set()).add((rel["predicate"], s, o))
    return predicted


# --------------------------------------------------------------------------- pair features
def tree_path(a, b):
    """Tokens on the dependency path from a to b, both included (None if in different trees)."""
    previous, queue = {a.i: None}, deque([a])
    while queue:
        token = queue.popleft()
        if token.i == b.i:
            path, i = [], b.i
            while i is not None:
                path.append(a.doc[i])
                i = previous[i]
            return path[::-1]
        for nxt in [*token.children, token.head]:
            if nxt.i not in previous:
                previous[nxt.i] = token.i
                queue.append(nxt)
    return None


class PairReader:
    """Parses each sentence once and describes an ordered entity pair with spaCy features."""

    def __init__(self, nlp, records):
        self.sentences, self.entities = {}, {}
        todo = [(r["paragraph_id"], s) for r in records for s in r.get("sentences") or []]
        for (pid, s), doc in zip(todo, nlp.pipe(s["text"] for _, s in todo)):
            self.sentences[(pid, s["sentence_id"])] = (doc, int(s["start_char"]), s.get("entity_ids") or [])
        for r in records:
            self.entities[r["paragraph_id"]] = {e["entity_id"]: e for e in r["entities"] if "entity_id" in e}

    def span(self, pid, sid, eid):
        doc, base, _ = self.sentences[(pid, sid)]
        e = self.entities[pid][eid]
        return doc.char_span(max(0, e["start_char"] - base), min(len(doc.text), e["end_char"] - base), alignment_mode="expand")

    def connection(self, example):
        """(subject span, object span, path tokens outside both entities)"""
        key = (example.paragraph_id, example.sentence_id)
        s, o = self.span(*key, example.subject_id), self.span(*key, example.object_id)
        path = tree_path(s.root, o.root)
        inside = set(range(s.start, s.end)) | set(range(o.start, o.end))
        return s, o, path, [t for t in path or [] if t.i not in inside]

    def triggers(self, example) -> set[str]:
        s, o, path, words = self.connection(example)
        if path is None:
            return set()
        order = ">" if s.start < o.start else "<"
        types = self.entities[example.paragraph_id]
        pair = f'{types[example.subject_id]["broad_type"]}|{types[example.object_id]["broad_type"]}'
        lemmas = [t.lemma_.lower() for t in words]
        out = {f"{order} {w}" for w, t in zip(lemmas, words) if t.pos_ in {"VERB", "NOUN", "ADJ"}}
        return out | {f"{order} path {' '.join(lemmas)}", f"{order} path {' '.join(lemmas)} {pair}"}

    def features(self, example) -> dict[str, float]:
        s, o, path, words = self.connection(example)
        pid, sid = example.paragraph_id, example.sentence_id
        doc, _, ids = self.sentences[(pid, sid)]
        st, ot = (self.entities[pid][i]["broad_type"] for i in (example.subject_id, example.object_id))
        order = ">" if s.start < o.start else "<"
        left, right = (s, o) if order == ">" else (o, s)
        between = doc[left.end:right.start] if left.end <= right.start else doc[0:0]
        f: dict[str, float] = {"order " + order: 1, "stype " + st: 1, "otype " + ot: 1, f"types {st}|{ot}": 1,
                               f"types {order} {st}|{ot}": 1, "shead " + s.root.lemma_.lower(): 1,
                               "ohead " + o.root.lemma_.lower(): 1, "sdep " + s.root.dep_: 1, "odep " + o.root.dep_: 1}
        others = [self.span(pid, sid, i) for i in ids if i not in (example.subject_id, example.object_id)]
        f["entities between"] = min(5, sum(left.end <= x.start and x.end <= right.start for x in others if x is not None)) / 5
        f["distance"] = min(30, len(between)) / 30
        f["entities in sentence"] = min(15, len(ids)) / 15
        if path is None:
            f["no path"] = 1
        else:
            verbs = [t for t in words if t.pos_ == "VERB"]
            f["path length"], f["path verbs"] = min(10, len(words)) / 10, min(4, len(verbs)) / 4
            f[f"path deps {order} " + " ".join(t.dep_ for t in words)] = 1
            for t in words:
                f[f"path {order} {t.lemma_.lower()}"] = 1
                f[f"path dep {t.dep_}"] = 1
                if any(c.dep_ == "neg" for c in t.children):
                    f["negated"] = 1
            f["listed together"] = float(o.root in s.root.conjuncts)
        if len(between) <= 12:
            lemmas = [t.lemma_.lower() for t in between if not t.is_punct]
            f.update({f"between {order} {w}": 1 for w in lemmas})
            f.update({f"between {order} {a} {b}": 1 for a, b in zip(lemmas, lemmas[1:])})
        return f


# --------------------------------------------------------------------------- learned models
class TriggerModel:
    """trigger -> the relation it signalled most often in training, with how often it was right."""

    def fit(self, rows: list[set[str]], examples):
        counts: dict[str, Counter] = defaultdict(Counter)
        for triggers, e in zip(rows, examples):
            for t in triggers:
                counts[t][e.label] += 1
        self.table = {}
        for t, c in counts.items():
            best, n = max(((l, n) for l, n in c.items() if l), key=lambda x: x[1], default=(0, 0))
            if n >= 2:
                self.table[t] = (best, n / (sum(c.values()) + 1))
        return self

    def probabilities(self, rows, examples, size):
        out = []
        for triggers, e in zip(rows, examples):
            p = [0.0] * size
            for t in triggers:
                label, confidence = self.table.get(t, (0, 0.0))
                if label in e.allowed:
                    p[label] = max(p[label], confidence)
            p[0] = 1 - max(p)
            out.append(p)
        return out


class PairClassifier:
    def __init__(self, c: float):
        self.c = c

    def fit(self, rows: list[dict[str, float]], examples, weights=None):
        from sklearn.feature_extraction import DictVectorizer
        from sklearn.linear_model import LogisticRegression

        if isinstance(rows, list):  # `compare` passes a ready feature matrix instead
            self.vectorizer = DictVectorizer()
            rows = self.vectorizer.fit_transform(rows)
        self.model = LogisticRegression(C=self.c, max_iter=300, tol=1e-3)
        self.model.fit(rows, [e.label for e in examples], sample_weight=weights)
        return self

    def probabilities(self, rows, examples, size):
        out = []
        rows = self.vectorizer.transform(rows) if isinstance(rows, list) else rows
        for raw, e in zip(self.model.predict_proba(rows), examples):
            p = [0.0] * size
            for label, value in zip(self.model.classes_, raw):
                if label in e.allowed:  # the schema's type rules
                    p[label] = float(value)
            total = sum(p) or 1.0
            out.append([v / total for v in p])
        return out


# --------------------------------------------------------------------------- commands
def load_nlp(name: str):
    import spacy

    return spacy.load(name, exclude=["ner"])


def labels_of(records, schema) -> list[str]:
    present = {r["predicate"] for record in records for r in record.get("relations") or []}
    return [NO_RELATION] + [name for name in schema["predicates"] if name in present]


def best_threshold(gold, examples, probabilities, labels, symmetric):
    grid = {t: score(gold, decode(examples, probabilities, labels, symmetric, t), set(labels[1:])) for t in THRESHOLDS}
    best = max(grid, key=lambda t: grid[t]["f1"])
    return best, grid


def cmd_compare(args, schema, symmetric):
    from joblib import Parallel, delayed

    records = read_jsonl(args.train)
    labels = labels_of(records, schema)
    gold, nlp = gold_relations(records, symmetric), load_nlp(args.spacy_model)
    docs = list(nlp.pipe(r["text"] for r in records))
    report: dict[str, Any] = {"papers": len({r["document_id"] for r in records}), "steps": {}}

    def show(name, result, threshold=None):
        report["steps"][name] = {"threshold": threshold, **result}
        print(f"{name:34s} P {result['precision']:.3f}  R {result['recall']:.3f}  F1 {result['f1']:.3f}  "
              f"({result['tp']} right, {result['fp']} wrong)" + (f"  cutoff {threshold}" if threshold else ""), flush=True)

    for name, arguments, clauses in [("rules", False, False), ("rules + arguments", True, False),
                                     ("rules + clauses", False, True), ("rules + arguments + clauses", True, True)]:
        predicted = rule_relations(records, docs, schema, symmetric, arguments, clauses)
        show(name, score(gold, predicted, set(labels[1:])))

    reader = PairReader(nlp, records)
    examples = build_examples(records, schema, labels, with_labels=True, stats=Counter())
    paper = {r["paragraph_id"]: r["document_id"] for r in records}
    groups = [paper[e.paragraph_id] for e in examples]
    report["pairs"], report["pairs_with_relation"] = len(examples), sum(bool(e.label) for e in examples)
    trigger_rows = [reader.triggers(e) for e in examples]
    feature_rows = [reader.features(e) for e in examples]
    models = [("triggers", TriggerModel, trigger_rows)]
    tree = ("path", "no path", "sdep", "odep", "listed", "negated")  # features that come from the parse tree
    no_tree = [{k: v for k, v in row.items() if not k.startswith(tree)} for row in feature_rows]
    models += [("classifier without parse tree", lambda: PairClassifier(args.c), no_tree),
               ("classifier", lambda: PairClassifier(args.c), feature_rows)]
    for name, make, rows in models:
        held_out: list[Any] = [None] * len(examples)

        def fold(g):  # leave one paper out
            fit = [i for i, x in enumerate(groups) if x != g]
            test = [i for i, x in enumerate(groups) if x == g]
            model = make().fit([rows[i] for i in fit], [examples[i] for i in fit])
            return test, model.probabilities([rows[i] for i in test], [examples[i] for i in test], len(labels))

        for test, result in Parallel(n_jobs=args.jobs, prefer="threads")(delayed(fold)(g) for g in sorted(set(groups))):
            for i, p in zip(test, result):
                held_out[i] = p
        threshold, grid = best_threshold(gold, examples, held_out, labels, symmetric)
        show(name, grid[threshold], threshold)
        report["steps"][name]["grid"] = {t: [g["precision"], g["recall"], g["f1"]] for t, g in grid.items()}
    if args.teacher:
        compare_teacher(args, schema, symmetric, records, examples, feature_rows, groups, labels, gold, nlp, show)
    if args.output:
        args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


def teacher_fold(x, examples, train_rows, test_rows, weights, c, size):
    model = PairClassifier(c).fit(x[train_rows], [examples[i] for i in train_rows], weights)
    return test_rows, model.probabilities(x[test_rows], [examples[i] for i in test_rows], size)


def compare_teacher(args, schema, symmetric, records, examples, rows, groups, labels, gold, nlp, show):
    """Does adding Qwen's relations help? Every test paper is absent from both training parts."""
    from joblib import Parallel, delayed
    from sklearn.feature_extraction import DictVectorizer

    papers = {r["document_id"] for r in records}
    teacher = [r for path in args.teacher for r in read_jsonl(path) if r["document_id"] not in papers]
    reader = PairReader(nlp, teacher)
    extra = build_examples(teacher, schema, labels, with_labels=True, stats=Counter())
    x = DictVectorizer().fit_transform(rows + [reader.features(e) for e in extra])
    both, n = examples + extra, len(examples)
    print(f"Qwen: {len(teacher)} paragraphs, {len(extra)} pairs, {sum(bool(e.label) for e in extra)} with a relation", flush=True)
    settings = [("Qwen only", 0, 0.3), ("reference x1 + Qwen", 1, 0.3), ("reference x5 + Qwen", 5, 0.1),
                ("reference x5 + Qwen", 5, 0.3), ("reference x5 + Qwen", 5, 1.0), ("reference x10 + Qwen", 10, 0.3)]
    for name, weight, c in settings:
        jobs = []
        for g in sorted(set(groups)):
            own = [i for i in range(n) if groups[i] != g] if weight else []
            train_rows = own + list(range(n, len(both)))
            jobs.append(delayed(teacher_fold)(x, both, train_rows, [i for i in range(n) if groups[i] == g],
                                              [weight] * len(own) + [1] * len(extra), c, len(labels)))
        held_out: list[Any] = [None] * n
        for test_rows, result in Parallel(n_jobs=args.jobs)(jobs):
            for i, probabilities in zip(test_rows, result):
                held_out[i] = probabilities
        threshold, grid = best_threshold(gold, examples, held_out, labels, symmetric)
        show(f"{name} C={c}", {**grid[threshold], "grid": {t: [v["precision"], v["recall"], v["f1"]] for t, v in grid.items()}}, threshold)


def cmd_train(args, schema, symmetric):
    import joblib

    reference = read_jsonl(args.train)
    known = {r["paragraph_id"] for r in reference}
    teacher = [r for path in args.teacher for r in read_jsonl(path) if r["paragraph_id"] not in known]
    labels = labels_of(reference + teacher, schema)
    nlp, rows, examples, weights = load_nlp(args.spacy_model), [], [], []
    for records, weight in ((reference, args.reference_weight if teacher else 1), (teacher, 1)):
        reader = PairReader(nlp, records)
        new = build_examples(records, schema, labels, with_labels=True, stats=Counter())
        rows += [reader.features(e) for e in new]
        examples += new
        weights += [weight] * len(new)
    model = PairClassifier(args.c).fit(rows, examples, weights)
    joblib.dump({"model": model, "labels": labels, "threshold": args.threshold, "spacy_model": args.spacy_model}, args.model)
    print(f"{len(reference)} reference + {len(teacher)} teacher paragraphs, {len(examples)} pairs -> {args.model}")


def cmd_predict(args, schema, symmetric):
    import joblib

    from predict_relations import scored_relations

    saved, records = joblib.load(args.model), read_jsonl(args.input)
    labels, threshold = saved["labels"], saved["threshold"] if args.threshold is None else args.threshold
    reader = PairReader(load_nlp(saved["spacy_model"]), records)
    examples = build_examples(records, schema, labels, with_labels=False, stats=Counter())
    # as for the PURE student: if the input has reference relations with predicates the model never learned
    # (measures, increases, decreases), those pairs are skipped rather than scored
    probabilities = saved["model"].probabilities([reader.features(e) for e in examples], examples, len(labels)) if examples else []
    if args.score:
        gold = gold_relations(records, symmetric)
        result = score(gold, decode(examples, probabilities, labels, symmetric, threshold), set(labels[1:]))
        print(json.dumps({"threshold": threshold, **result}, indent=2))
    relations = scored_relations(examples, probabilities, labels, symmetric, threshold)
    with args.output.open("w", encoding="utf-8", newline="\n") as stream:
        for record in records:
            entities = {e["entity_id"]: e for e in record["entities"]}
            sentences = {s["sentence_id"]: s["text"] for s in record.get("sentences") or []}
            out = [{**r, "subject": entities[r["subject_id"]], "object": entities[r["object_id"]],
                    "evidence": sentences[r["sentence_id"]]} for r in relations.get(record["paragraph_id"], [])]
            stream.write(json.dumps({**record, "relations": out, "relation_model": "spacy-pair-classifier",
                                     "relation_threshold": threshold}, ensure_ascii=False) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--schema", type=Path, default=Path(__file__).with_name("relation_schema.json"))
    commands = parser.add_subparsers(dest="command", required=True)
    p = commands.add_parser("compare")
    p.add_argument("--train", type=Path, required=True)
    p.add_argument("--teacher", type=Path, action="append", default=[], help="Qwen relations (filtered); repeatable")
    p.add_argument("--output", type=Path)
    p.add_argument("--jobs", type=int, default=6)
    p.add_argument("--c", type=float, default=0.1)
    p.add_argument("--spacy-model", default="en_core_web_md")
    p = commands.add_parser("train")
    p.add_argument("--train", type=Path, required=True, help="GPT/Claude reference train relations (filtered)")
    p.add_argument("--teacher", type=Path, action="append", default=[], help="Qwen relations (filtered); repeatable")
    p.add_argument("--reference-weight", type=float, default=5)
    p.add_argument("--c", type=float, default=0.3)
    p.add_argument("--threshold", type=float, default=0.15, help="from `compare` (0.07 without --teacher)")
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--spacy-model", default="en_core_web_md")
    p = commands.add_parser("predict")
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--input", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--threshold", type=float)
    p.add_argument("--score", action="store_true")
    args = parser.parse_args()
    schema = json.loads(args.schema.read_text(encoding="utf-8"))
    symmetric = {name for name, spec in schema["predicates"].items() if spec.get("symmetric")}
    {"compare": cmd_compare, "train": cmd_train, "predict": cmd_predict}[args.command](args, schema, symmetric)


if __name__ == "__main__":
    main()
