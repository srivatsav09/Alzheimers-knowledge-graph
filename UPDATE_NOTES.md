# Pipeline update notes

## v2 (December 2026)

Pull the `ner-pipeline` branch and rerun `python new_disease_pipeline.py plan <your config>`: the stage
commands have changed. On Alzheimer's these changes took judged precision from 55% to 79% (v1.1); the v2
relation model raised end-to-end relation F1 from 0.27 to 0.32.

### Changes that affect your run

1. **Label relations on train as well as dev (stage 7).** Have GPT and Claude review about 100 training
   paragraphs, the same workflow as dev. Packets now hold 25 paragraphs each, so it's about 10 chats. Train
   the relation student with `--reference-train … --reference-weight 5` (stage 9). On Alzheimer's this was the
   biggest quality gain from retraining.
2. **Skip the Qwen self-check** (`verify_teacher_relations.py`). It made no difference on dev.
3. **Graph filters are on by default in the release job:**
   - a 0.7 cutoff;
   - relations dropped from Methods sections, reference lists and front matter (based on the headings);
   - explicitly negated statements dropped ("were not associated with").

   Generalising over-specific relations is now off: it hurt F1 with the new relation model. The guide
   (`NEW_DISEASE_GUIDE.md`) has a table of the filters and how to switch each one off.
4. **Paragraph extraction now skips reference lists and front matter** in Docling JSON. Re-extract if you
   extracted before.
5. **Linking:**
   - **Check that `pubtator_annotations.jsonl` is in your release folder.** If it's missing, the job only
     prints a warning and the graph ends up with almost no links.
   - Add curated synonyms for your disease's frequent short forms (like "AD" or "PD") to a synonyms file
     (see `linking_synonyms_v1.json`); check MeSH IDs at https://id.nlm.nih.gov/mesh/.
6. **New evaluation tools:**
   - every build writes `<kg>.audit_sample.csv` (200 statements to judge in a fresh chat);
   - `sweep_relation_thresholds.py` gives end-to-end F1 on dev;
   - `ctd_check.py` checks facts against CTD;
   - `benchmark_eval.py` runs zero-shot NER/relations on NCBI-disease, BC5CDR and BioRED.
7. **Ontology and Neo4j:**
   - `ado_ontology.ttl` (built by `build_ado_ontology.py`) is the shared OWL ontology: types, relations,
     Biolink-aligned.
   - `kg_to_cypher.py --neo4j-http …` loads a graph into Neo4j (the full Alzheimer's graph takes 42 s).
   - `kg_to_cypher.py --arcadedb-http …` loads the same graph into ArcadeDB (open source, Apache 2.0; same Cypher, indexes made in ArcadeDB SQL; 123 s).
   - Cypher on Neo4j answered graph queries 2–9× faster than SPARQL on Oxigraph, and tied on lookups by ID
     (`kg_query_benchmark.py`, results in `audit/kg_query_benchmark3.json`). Data: the full facts layer of the
     Alzheimer's v2 graph in both stores, 304,364 facts and 120,034 concepts (3.13M triples in Oxigraph);
     not the per-mention records of the release TTL. Q7 follows only facts with 2+ papers.
     A three-way run (`audit/kg_query_benchmark_3way.json`) adds ArcadeDB: it matches Neo4j on lookups, top-k and
     two-hop patterns, is about 1.4–2.6× slower on one-hop and reachability, and 7× slower on whole-graph counts.

8. **How to run the GPT / Claude reviews** is now written out in `NEW_DISEASE_GUIDE.md` ("Running the GPT /
   Claude reviews"): how the paragraphs are split (8 batches of 25 for entities; 25 paragraphs per relation
   packet), what to attach, the prompts (including the tie-break and audit-judging prompts), what comes
   back, and where to save it.

### Correction to the docs (December 9)

`PIPELINE_OVERVIEW.md` said the frozen Alzheimer's NER student ignores teacher spans scored 0.5–0.8. It
doesn't: v1 treats them as negatives. Ignoring that band (plus 3× weight on reference paragraphs) was the v2
experiment, which tied v1. **Nothing to redo:** `prepare_pubmedbert_student_data.py` has always defaulted to
the v2 settings, so if you used `new_disease_pipeline.py plan` your student was trained with them, which is
fine.

### Things that tripped us up

- Run `sed -i 's/\r$//'` on scripts copied from Windows to Quartz.
- Use `readlink -f` when reusing files from an earlier release folder.
- When `interactive` is full, the `debug` partition works for the graph-only step (it has a 1-hour limit).
- Neo4j: load with `--neo4j-http`, not the big `.cypher` script, which runs Neo4j out of memory.
- Oxigraph in Docker: keep the store in a Docker volume, not a Windows folder, which makes it 10–20× slower.

### Expected quality (Alzheimer's)

NER F1 74 on test; judged graph precision 61% overall and 73% for the "high" tier. Treat the graph as a
baseline, and use the high tier or 2+ papers where precision matters.
