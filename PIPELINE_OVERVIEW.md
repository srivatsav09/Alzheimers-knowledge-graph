# Alzheimer's IE → Knowledge Graph: overview

Srivatsav's part of the biomedical IE→KG project. PMC papers on Alzheimer's disease go in; a queryable
knowledge graph comes out. Two fine-tuned PubMedBERT models do the extraction: one finds entities, the
other finds relations.

This file explains **what** was built and **why**. For exact commands, see `SCRIPTS.md` (NER stages)
and the docstrings of each script. **To build the graph for another disease** (retraining included,
Docling JSON or Markdown input), follow [NEW_DISEASE_GUIDE.md](NEW_DISEASE_GUIDE.md).

```
PMC papers (Docling JSON or Markdown)
   │  extract_docling_teacher_corpus.py
   ▼
NER student  (PubMedBERT, 14 entity types)              ← trained on GLiNER-BioMed labels
   │  run_pubmedbert_student.py
   ▼
Relation student  (PubMedBERT, PURE-style, 11 relations) ← trained on Qwen2.5-32B labels
   │  predict_relations.py
   ▼
Entity linking (PubTator → MeSH / NCBI Gene) + RDF       relations_to_ttl.py
   ▼
Oxigraph store (SPARQL) + interactive HTML view          load_kg_oxigraph.py, query_kg.py, visualize_kg.py
```
On Quartz, `build_kg_release_quartz.slurm` runs everything up to the TTL in one job.

---

## 1. Reference labels

- **What:** 200 paragraphs, split **by paper** into 130 train / 38 dev / 32 test. GPT and Claude each
  annotated every paragraph using our guidelines, and disagreements were settled with documented rules.
  The 160 dev relations were labeled the same way (Claude + GPT, with Gemini to break ties).
- **Why:** none of us are domain experts, and a single LLM is unreliable. Two independent reviewers
  plus written rules gives the most trustworthy reference we can make.
  We call it **adjudicated silver**, not gold.
- **Why split by paper:** paragraphs from the same paper share wording. A paragraph-level split would
  inflate the scores.

## 2. Entities (NER)

| Decision | Why |
|---|---|
| 14 **broad** types (disease, gene/protein/chemical, drug, biomarker/pathology, anatomy, …) | Many fine-grained glossary labels occur only once. Broad types give enough examples per class; the fine labels are kept in the concept registry. |
| **Teacher:** GLiNER-BioMed, fine-tuned on the 130 train paragraphs | A strong biomedical NER model that can label thousands of paragraphs automatically. |
| **Student:** PubMedBERT, label-conditioned span model | We need **our own** fine-tuned model. It is small and fast enough to run over the whole corpus (207k paragraphs for the 2021 papers), it is pretrained on biomedical text, and it allows nested spans. |
| Student training data: 4,456 paragraphs from 113 papers | 4,326 paragraphs from 100 papers labelled by the teacher, plus the 130 reference train paragraphs, which override the teacher. The student already beats its teacher on dev, so the limit is label quality rather than data size. |
| Teacher scores → labels: ≥ 0.8 positive, with the teacher's score as a soft target (reference paragraphs 1.0); everything else is a negative | Only the teacher's confident answers are copied. The frozen v1 treats spans scored 0.5–0.8 as negatives. |
| Tried: v2 ignores the 0.5–0.8 band and weights reference paragraphs 3× | So the student is not punished for spans that may be correct. It **tied** v1 on dev, so v1 stayed frozen. These are the current defaults of `prepare_pubmedbert_student_data.py` (`--ignore-teacher-score 0.5`, `--silver-weight 3`), so a new disease built with `new_disease_pipeline.py plan` gets the v2 settings. |
| Decision threshold **0.8**, chosen on dev | It gave the best dev F1. The test set was used only once. |

**Result:** test F1 **74.1** (dev 73.9). Strong on anatomy, genes and diseases; weak on signs/symptoms
(often labeled as diseases) and on treatments.

## 3. Relations

| Decision | Why |
|---|---|
| 11 predicates with type constraints (`relation_schema.json`), e.g. treats: drug → disease | A small, KG-friendly schema. Type rules block nonsense pairs. |
| **Teacher:** Qwen2.5-32B, run locally with vLLM | No API key or cost, and the data stays on Quartz. 32B beat 14B on dev. |
| Prompt v2: 5 few-shot examples + allowed predicates for each type pair | Raised dev recall from 0.27 to 0.34. |
| **Filter:** drop `measures`, `increases`, `decreases` (treated as "unsure", not as negatives) | Qwen was mostly wrong on these. Filtering raised teacher precision from 0.44 to 0.64. |
| **Student:** PURE-style (Zhong & Chen 2021) with typed markers (Zhou & Chen 2022) | Mark the two entities in the sentence, encode with PubMedBERT, and classify the pair. This is a simple, strong, standard pipeline method. |
| **Separate** encoder from the NER model | Dev F1 was 0.38 with a separate encoder vs 0.27 with the frozen NER encoder, in line with PURE's finding. |
| Hard labels (Qwen's answers, not its probabilities) | Qwen outputs text, not per-predicate probabilities. |

**Result:** dev P 0.47 / R 0.32 with reference entities. At inference the student runs on the NER
student's predicted entities, as in PURE.

## 4. Knowledge graph (v0, PMC input-year 2021)

| Decision | Why |
|---|---|
| Exclude the papers used for training | So the graph isn't built on papers the models were trained on. |
| Keep every statement with its **evidence sentence**, paper and confidence (reified `rdf:Statement`) | Every fact can be traced back and checked. |
| **Aggregate** identical facts across papers; plain edges only for facts in **≥ 2 papers** | A fact repeated in several papers is more reliable, and the graph stays readable (40k edges instead of 500k). |
| **Entity linking with PubTator3** (that paper's annotations first, then the whole corpus) | Merges "AD", "Alzheimer's disease" and "alzheimer 's disease" into one MeSH concept. The same paper is tried first because abbreviations depend on context. Genes are merged by symbol across species. |
| Spelling-insensitive matching (case, apostrophes, possessive 's, hyphens) | Cheap; merges trivial variants of names that aren't linked to an ID. |
| **Oxigraph** store | Loads 51M triples in about 10 minutes, runs SPARQL, and stores the graph on disk (rdflib would need too much RAM). |

**Size:** 4,785 papers · 3.3M mentions · 777k statements · 511k facts · 40k edges · 51M triples.
37% of mentions are linked to MeSH or NCBI Gene (diseases 91%, genes/chemicals 53%).

---

## 5. v0 diagnosis: what is actually wrong

Measured with `audit_v0_dev.py` (dev, end to end), `audit_kg_v0.py` (whole graph) and an independent
LLM judge (Claude Sonnet) on 200 randomly sampled statements.

**Overall:** about **57%** of KG statements are correct (±7). With **reference** entities the relation
student reaches P 0.47; end to end on dev it reaches only P 0.27 / R 0.27, because NER errors add up
with relation errors.

| # | Problem | Evidence |
|---|---|---|
| 1 | **Over-specific or unsupported relations**, the main problem | 61 of 91 judged errors. causes 33%, used_to_diagnose 38%, interacts_with 39%, has_phenotype 42%, located_in 47% correct (located_in is 21% of the KG). associated_with is under-predicted. |
| 2 | Relation threshold too low | Correct: 77% at score ≥ 0.9, 69% at 0.8–0.9, about 40% below 0.8. |
| 3 | Wrong PubTator links on pathology terms | Hub nodes such as "Alzheimer's disease without neurofibrillary tangles" and "Psychological Distress". |
| 4 | Frequent names still unlinked | aβ (42k mentions), MRI/MMSE and anatomy are 0% linked. |
| 5 | Methods sentences produce relations | About 6% of judged statements. |
| 6 | NER errors | Symptoms labeled as diseases (SIGN_SYMPTOM recall 0.13); mouse models (5xFAD) as diseases; truncated spans. Entities in the 0.8–0.9 band are only 43% correct on dev. |
| 7 | Certainty not recorded | 14% of statements are hedged or hypothesized. They are mostly correct, but stored as plain facts. |
| 8 | Small logical issues | 1.8k self-loops, 469 "causes + treats" pairs. |
| – | *Not real problems:* citation/front-matter paragraphs, negation | Statements flagged as citation-like were as accurate as others; only 1% are negated. |

**On the idea of sending low-scoring entities (0.5–0.8) to an LLM:** that band is only about 20%
correct on dev, so rescuing entities from it gains little. Verifying the **0.8–0.9** band, which is
accepted today but 57% wrong, is the more useful version of the idea.

## 6. v1 plan (in order)

1. **Quick fixes, no retraining** (done in code; the default in `build_kg_release_quartz.slurm`):
   - drop statements scoring below 0.7 (v0 precision: 55% overall, 67% at 0.7 or higher);
   - below 0.9, rewrite `causes`, `interacts_with`, `used_to_diagnose`, `has_phenotype` and
     `located_in` to `associated_with`, keeping the original as `ado:extractedPredicate`;
     estimated about 73% precision with both, keeping half the statements (from `audit/judgments.csv`,
     assuming the wrong-predicate cases are true associations; re-judge to confirm);
   - pathology mentions no longer link to PubTator disease IDs;
   - self-loops are dropped;
   - relations from Methods sections and reference lists are dropped (entities kept); each paragraph's
     section comes from its Docling / Markdown headings (`paragraph_sources.py add-sections`). Targets the
     "not a finding" errors (8 of the 24 left after v1). Docling reference lists are no longer extracted.
     Rules: an excluded heading (Citation, Funding ...) covers only the text up to the next heading, except
     References, which runs to the next main heading; under Methods only procedure-like sub-headings count
     (others are `methods_topic` and kept, because Docling sometimes misses the Results heading).
   - **Measured on v1.1 (2021 corpus):** 435k statements, 21.5k edges; precision 79% (95% CI 71-87%) on the
     96 judged statements left; the filter removed 4 wrong statements and no correct ones
     (`audit/sample_sections.csv`).
   - still to do: synonyms for the top unlinked names (needs the v1 build's unlinked list).
   - **Measured on the v1 build (2021 corpus):** 455k statements (59% of v0), 22.6k edges, 43% of
     mentions linked. Precision 76% (95% CI 68-84%) on the 100 judged statements scoring 0.7 or more,
     up from 55%; the 31 generalized ones went from 14 to 23 correct (`audit/v1_rejudge_judged.json`).
     Remaining errors: not a finding (8), not stated (6), bad entity (6), negated (2), wrong predicate (2).
2. **Better relation labels:** re-label training data with a stronger teacher, or by two-model agreement,
   prefer `associated_with` when unsure, then retrain the student. This targets problem 1.
3. **LLM verification** of NER mentions in the 0.8–0.9 band and of borderline relations.
4. **Certainty** (asserted / hedged / hypothesized) as an attribute of each statement.
5. **SapBERT linking** for the types PubTator does not cover (anatomy, diagnostics, cognition).
6. **External, expert-based evaluation:** NER on BC5CDR / NCBI-disease, relations on BioRED, and
   KG facts checked against CTD. These give numbers that don't depend on our LLM-made references.
7. Re-run the same audit and the same 200-statement judging to measure the improvement.

## 6b. External benchmarks (zero-shot, never trained on them; `benchmark_eval.py`, scores in `audit/benchmarks/`)

| Benchmark (test split) | What | Our score | Supervised state of the art (for scale) |
|---|---|---|---|
| NCBI-disease | NER, diseases | F1 0.72 exact / 0.76 overlap | ~0.89 |
| BC5CDR | NER, chemicals | F1 0.66 exact / 0.70 overlap | ~0.94 |
| BC5CDR | NER, diseases (diseases + symptoms) | F1 0.62 exact / 0.71 overlap | ~0.87 |
| BioRED | related-pair detection, benchmark entities given, same sentence | P 0.60-0.79; F1 0.42 at 0.05 | doc-level systems ~0.6-0.8 |
| BC5CDR CID | chemical-induced-disease pairs, same sentence | F1 0.49 at 0.3 (P understated: our `treats` etc. count as errors) | doc-level ~0.7 |

Zero-shot: different span conventions and type sets, so these are lower bounds on transfer, not head-to-head.

## 6c. Final v2 graph (2021 corpus) and CTD check (`ctd_check.py`, `audit/v2_ctd_check.json`)

v2 = relation student v2, cutoff 0.7, section + negation filters, no generalization, PubTator + 71 curated
MeSH-verified synonyms ("AD" and "Alzheimer's disease" are now one MeSH node). 432k statements, 304k facts,
21.6k edges (2+ papers); 27k facts have database IDs on both ends.

| Facts checked against CTD curated | All | 2+ papers | 5+ papers | Random-pairing baseline (all / 2+ / 5+) |
|---|---|---|---|---|
| Chemical - disease (3,676) | 25% | 43% | 57% | 15% / 27% / 39% |
| Gene - disease (4,055) | 17% | 41% | 69% | 9% / 24% / 45% |

72% of chemical-disease facts (90% at 5+ papers) are in CTD as curated or inferred. CTD is incomplete, so
these are floors; the gap over the baseline (about 1.5-2x) is the signal. Facts with more supporting papers
agree with CTD more often.

## 7. Where things are

| What | Where |
|---|---|
| Code | this repository |
| Quartz working directory | `/N/project/ontology_learning/L675/data/alzhe/alzheimers_ner_experiment/` |
| Models | `models/alzheimers_pubmedbert_student_v1/model-last` (NER, threshold 0.8), `models/alzheimers_relation_student_v1_finetuned/model-best` (relations, threshold 0.4) |
| KG release v0 | `kg_release/v0_year2021/` (TTL, facts.csv, oxigraph_store, README.md) |
| Audit outputs | `audit/` (`v0_dev.md`, `v0_kg.md`, `v0_kg.sample_to_judge.csv`, `judgments.csv`) |
| Guidelines | `PARAGRAPH_ANNOTATION_GUIDELINES_V2.md`, `RELATION_ANNOTATION_GUIDELINES_V1.md` |
