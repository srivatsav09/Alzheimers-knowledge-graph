# Alzheimer concept pipeline

What changed in the latest version: [UPDATE_NOTES.md](UPDATE_NOTES.md).

> **Start with [PIPELINE_OVERVIEW.md](PIPELINE_OVERVIEW.md)**: a short summary of the whole pipeline
> (NER → relations → knowledge graph), the reasons behind each design decision, the v0 results and
> the v1 plan. This README is the detailed command reference for the NER stages.
> **New disease?** Follow [NEW_DISEASE_GUIDE.md](NEW_DISEASE_GUIDE.md); `new_disease_pipeline.py plan`
> prints every command below with that disease's paths.
> Some sections below record how the Alzheimer's reference set was built (registry review,
> candidate-span pilot, SciBERT experiments). Those one-off scripts now live in `_archive/` (local only).

This directory introduces a reviewable concept layer between the project
glossaries and spaCy NER training. It does not replace the existing NER code.

## Why this layer exists

The glossary's `concept_label` values are useful ontology-level distinctions,
but many occur only once. Training a transformer directly on dozens of sparse
labels encourages memorization. The concept registry therefore stores both:

- `broad_type`: the smaller label set used for span recognition;
- `fine_type`: the original glossary label used for ontology and graph work;
- `concept_id`: a URI placed into spaCy's `Span.kb_id_`/`Span.ent_id_` after
  entity linking.

The professor's graph notebooks already turn URI-valued `ent.kb_id_` values
into `owl:sameAs` links. The registry is designed to supply those values while
retaining provenance and review status.

## Build and audit the registry

From the repository root:

```bash
python code/NER/concept_pipeline/build_concept_registry.py \
  --glossary code/NER/Alzheimers.json \
  --taxonomy code/NER/concept_pipeline/concept_taxonomy.json \
  --ontology-ttl med_rag/data/ontology/alzheimers.ttl \
  --output code/NER/concept_pipeline/generated/alzheimers_concept_registry.json

python code/NER/concept_pipeline/audit_glossary.py \
  --registry code/NER/concept_pipeline/generated/alzheimers_concept_registry.json \
  --json-output code/NER/concept_pipeline/generated/audit.json \
  --markdown-output code/NER/concept_pipeline/generated/audit.md
```

Ontology mapping is intentionally conservative. Only an exact normalized
`rdfs:label` match is automatically accepted. Other concepts receive a stable
project URI and remain pending until reviewed or mapped to UMLS/MeSH/the local
ontology.

Concepts present in the local Alzheimer ontology but absent from the caregiving
glossary are also imported when their ontology type has an explicit mapping in
`concept_taxonomy.json`. This supplies biomedical categories such as drugs,
genes, proteins, biomarkers, pathways, brain regions, and risk factors without
pretending that an LLM generated or verified their identifiers.

## Planned next stages

1. Review the taxonomy and generated mapping queue.
2. Add AI-suggested hypernyms and ontology candidates without allowing the
   model to invent identifiers.
3. Match glossary candidates into `doc.spans["concepts"]` so nested spans are
   retained.
4. Review a PMCID-disjoint sample and serialize train/dev/test `DocBin` files.
5. Train a spaCy `SpanCategorizer`, then link recognized mentions back to this
   registry.
6. Create a flattened, non-overlapping `doc.ents` view only when required by
   the existing graph notebooks.

The Markdown and Docling JSON representations of the same PMC paper must not
both enter the training corpus. Docling JSON should be the structured source;
Markdown is best used for inspection.

## Expand the glossary without contaminating the registry

`source_catalog.json` is the source ledger for the project. It records the
websites already represented in `Alzheimers.json`, the external biomedical
sources selected for expansion, their licensing/terms pages, versions when
known, and the intended import scope. Keep this ledger with any future model or
dataset release.

The existing glossary is strong on caregiving and general clinical language,
but it is not sufficient by itself for a scientific PMC corpus. The first
machine-readable expansion uses the Alzheimer's Disease Ontology (ADO), while
MeSH is queried only to propose stable descriptor links for terms already in
the registry. HPO, RxNorm, HGNC, UniProt, and ChEBI are listed as later,
category-specific normalization sources rather than being imported wholesale.

Run a small, auditable import first:

```bash
python code/NER/concept_pipeline/import_external_glossaries.py \
  --registry code/NER/concept_pipeline/generated/alzheimers_concept_registry.json \
  --output-dir code/NER/concept_pipeline/generated/external_import \
  --source ado \
  --source mesh \
  --mesh-limit 20
```

The command creates:

- `raw/ado/ado.owl`, the exact downloaded ontology snapshot;
- `retrieval_manifest.json`, including the final URL, retrieval time, byte
  count, and SHA-256 checksum;
- `external_concept_proposals.jsonl`, the review queue;
- `import_summary.json`, counts by source, proposed action, and broad type.

Every imported record has `review.status = "proposed"`. The importer never
edits `Alzheimers.json`, the concept registry, or PhraseMatcher patterns.
`suggested_broad_type` is only a keyword-based triage suggestion and may be
null. A reviewer must decide whether a record is a genuinely useful text span,
confirm its boundary/type/concept ID, and explicitly promote it in a separate
step. This prevents a large ontology from silently becoming noisy weak labels.

For a reproducible rerun without downloading ADO again, pass the preserved
snapshot:

```bash
python code/NER/concept_pipeline/import_external_glossaries.py \
  --registry code/NER/concept_pipeline/generated/alzheimers_concept_registry.json \
  --output-dir code/NER/concept_pipeline/generated/external_import_replay \
  --source ado \
  --ado-snapshot code/NER/concept_pipeline/generated/external_import/raw/ado/ado.owl
```

Create the first balanced external-concept review batch with:

```bash
python code/NER/concept_pipeline/sample_external_proposals.py \
  --input code/NER/concept_pipeline/generated/external_import/external_concept_proposals.jsonl \
  --output-dir code/NER/concept_pipeline/generated/external_review_batch \
  --size 100 \
  --min-per-type 3 \
  --max-per-namespace 15
```

The sampler resolves exact links, ambiguous matches, and enrichments first,
then balances novel concepts across proposed broad types and source ontology
namespaces. Its default filter removes relation/property-like ADO records such
as `TM_BIN_isTreatmentFor`; those may be useful in an ontology but are not
entity spans. In the CSV, review `review_decision` and `span_eligible`
separately. A concept can be valid knowledge-graph vocabulary while still being
inappropriate for span-based NER.

## Obtain independent LLM reviews and compare them

An ontology review performed by an LLM is a provisional or silver review, not
biomedical-expert gold data. Before sending a batch to multiple models, enrich
it with the actual registry candidates and definitions:

```bash
python code/NER/concept_pipeline/prepare_external_adjudication.py \
  --batch code/NER/concept_pipeline/generated/external_review_batch/external_review_batch.jsonl \
  --registry code/NER/concept_pipeline/generated/alzheimers_concept_registry.json \
  --output-dir code/NER/concept_pipeline/generated/external_adjudication
```

Send `adjudication_input.csv` and the exact contents of
`LLM_REVIEW_PROMPT.md` independently to two or preferably three different model
families. Do not show any model another model's decisions. Preserve the
returned CSVs and then compare them with:

```bash
python code/NER/concept_pipeline/compare_llm_reviews.py \
  --input reviewer_1.csv \
  --input reviewer_2.csv \
  --input reviewer_3.csv \
  --output-dir code/NER/concept_pipeline/generated/external_adjudication/consensus
```

Unanimous, non-uncertain agreement becomes `high_consensus`. A two-model
majority whose only outlier defers becomes `medium_consensus`. Direct
accept/reject, target-ID, type, equivalence, or span disagreements remain
conflicts. The comparator never updates the registry; consensus still remains
silver evidence and must be kept out of a biomedical-expert gold test set.

With only two reviewers, exact agreement is labeled `two_model_agreement`, not
`high_consensus`. If one reviewer makes a decision and the other defers, the
record remains a single-model proposal. The validator also rejects logically
inconsistent pairs such as `add_new` plus `exact`, or `merge_existing` without
a target registry ID.

After comparing two reviews, create conservative silver resolutions and a
smaller unresolved batch with:

```bash
python code/NER/concept_pipeline/resolve_two_model_reviews.py \
  --consensus code/NER/concept_pipeline/generated/external_adjudication/consensus/review_consensus.jsonl \
  --registry code/NER/concept_pipeline/generated/alzheimers_concept_registry.json \
  --output-dir code/NER/concept_pipeline/generated/external_adjudication/resolution
```

Exact two-model agreements become silver resolutions. When both reviewers
agree on an exact merge, target, span, preferred term, and synonyms but differ
only on broad type, the existing target registry concept supplies the type.
Other action, scope, span, target, name, synonym, or non-merge type conflicts
remain in `remaining_review_batch.csv`. This step still does not mutate the
registry.

The unresolved records are also divided into matching CSV and JSONL queues:
`priority_semantic_review` (action/equivalence/span/target disagreement),
`lexical_type_review` (preferred-term, synonym, or non-resolvable type
differences), and `deferred_review` (one or both models deferred/uncertain).

The first semantic-conflict decisions are documented in
`semantic_conflict_decisions.json`. They use project scope policy and supplied
ontology evidence, remain explicitly non-expert silver decisions, and can be
validated/combined with:

```bash
python code/NER/concept_pipeline/apply_semantic_adjudication.py \
  --semantic-conflicts code/NER/concept_pipeline/generated/external_adjudication/resolution/priority_semantic_review.jsonl \
  --decisions code/NER/concept_pipeline/semantic_conflict_decisions.json \
  --existing-silver code/NER/concept_pipeline/generated/external_adjudication/resolution/silver_resolutions.jsonl \
  --remaining-review code/NER/concept_pipeline/generated/external_adjudication/resolution/remaining_review_batch.jsonl \
  --output-dir code/NER/concept_pipeline/generated/external_adjudication/semantic_adjudication
```

The validator requires the decision IDs to match the semantic-conflict batch
exactly and still does not mutate the registry.

The lexical/type-conflict decisions are documented separately in
`lexical_type_decisions.json`. They align exact merges with the target
registry type, remove broader or collision-prone synonyms, and retain new
concepts only under an existing broad NER category. Apply them after the
semantic round with:

```bash
python code/NER/concept_pipeline/apply_lexical_adjudication.py \
  --lexical-conflicts code/NER/concept_pipeline/generated/external_adjudication/resolution/lexical_type_review.jsonl \
  --decisions code/NER/concept_pipeline/lexical_type_decisions.json \
  --registry code/NER/concept_pipeline/generated/alzheimers_concept_registry.json \
  --existing-silver code/NER/concept_pipeline/generated/external_adjudication/semantic_adjudication/silver_resolutions_after_semantic_review.jsonl \
  --remaining-review code/NER/concept_pipeline/generated/external_adjudication/semantic_adjudication/remaining_after_semantic_review.jsonl \
  --output-dir code/NER/concept_pipeline/generated/external_adjudication/lexical_adjudication
```

The validator requires exact decision coverage, verifies every merge target
and target broad type against the registry, rejects duplicate normalized
synonyms, and produces new silver outputs without changing the registry.

The final deferred decisions are documented in `deferred_decisions.json`.
They resolve only the records left after semantic and lexical adjudication,
preserve authoritative evidence URLs, exclude collision-prone abbreviations,
and remain explicitly non-expert silver labels. Apply the final round with:

```bash
python code/NER/concept_pipeline/apply_deferred_adjudication.py \
  --deferred-conflicts code/NER/concept_pipeline/generated/external_adjudication/lexical_adjudication/remaining_after_lexical_review.jsonl \
  --decisions code/NER/concept_pipeline/deferred_decisions.json \
  --registry code/NER/concept_pipeline/generated/alzheimers_concept_registry.json \
  --existing-silver code/NER/concept_pipeline/generated/external_adjudication/lexical_adjudication/silver_resolutions_after_lexical_review.jsonl \
  --remaining-review code/NER/concept_pipeline/generated/external_adjudication/lexical_adjudication/remaining_after_lexical_review.jsonl \
  --output-dir code/NER/concept_pipeline/generated/external_adjudication/deferred_adjudication
```

This creates a complete `final_silver_resolutions` table plus an explicit
`remaining_unresolved` table. Completion means all reviewed external proposals
have a documented project-policy outcome; it does not make them expert gold
annotations and it still does not edit the concept registry.

## Propose registry updates

Convert the complete silver table into a review-only registry preview before
changing the active registry:

```bash
python code/NER/concept_pipeline/propose_registry_updates.py \
  --resolutions code/NER/concept_pipeline/generated/external_adjudication/deferred_adjudication/final_silver_resolutions.jsonl \
  --registry code/NER/concept_pipeline/generated/alzheimers_concept_registry.json \
  --output-dir code/NER/concept_pipeline/generated/registry_update_proposal
```

The proposal distinguishes existing-concept enrichment, new span-eligible
concepts, rejected records, and concepts held outside phrase-based NER. Every
changed or new preview concept is marked `pending`, even when its original
registry target was approved, because the external additions are silver rather
than expert-reviewed. The command creates a separate preview and never replaces
`alzheimers_concept_registry.json`.

### Apply a secondary Claude review

A returned Claude CSV is treated as additional AI-assisted silver evidence,
never as human or expert review. Free-text `Modify` instructions are encoded in
`claude_registry_review_adjustments.json` so changes are explicit and
reproducible rather than parsed automatically:

```bash
python code/NER/concept_pipeline/apply_claude_registry_review.py \
  --original-proposals code/NER/concept_pipeline/generated/registry_update_proposal/registry_update_proposals.csv \
  --reviewed-proposals PATH_TO_CLAUDE_REVIEWED.csv \
  --resolutions code/NER/concept_pipeline/generated/external_adjudication/deferred_adjudication/final_silver_resolutions.jsonl \
  --adjustments code/NER/concept_pipeline/claude_registry_review_adjustments.json \
  --registry code/NER/concept_pipeline/generated/alzheimers_concept_registry.json \
  --output-dir code/NER/concept_pipeline/generated/claude_registry_review
```

The validator requires identical IDs, row order, and non-review columns; valid
decisions and notes on all rows; and exact structured coverage of every
`Modify` decision. `Defer` rows are excluded from the preview. The active
registry is not changed.

## Create candidate spans

Run a small local pilot against Docling JSON before scheduling the full corpus:

```bash
python code/NER/concept_pipeline/annotate_concepts.py \
  --registry code/NER/concept_pipeline/generated/alzheimers_concept_registry.json \
  --input PMC10002888.json \
  --output-dir code/NER/concept_pipeline/generated/pilot
```

The command creates:

- `candidate_docs.spacy`, with nested annotations in
  `doc.spans["concepts"]`;
- `candidate_review.jsonl`, with offsets, labels, concept IDs, confidence, and
  surrounding context;
- `annotation_summary.json`, with counts by type and match source.

Terms and synonyms are matched case-insensitively. Acronyms are case-sensitive,
and acronyms of two characters or fewer are excluded by default. They can be
enabled for an exploratory run with `--include-short-acronyms`, but they should
not be accepted as training labels without contextual review.

Single-token terms classified as stop words are also excluded by default. This
prevents a glossary entry such as the legal-document sense of `will` from
labeling every auxiliary verb in a research article. Use
`--include-stopword-terms` only for a targeted corpus with appropriate context
review. Every skipped pattern is recorded in `annotation_summary.json`.

Exclude retraction notices, corrections without article content, supplementary
files, and other unusable documents from review sampling while retaining the
raw source and audit trail. For example:

```bash
python code/NER/concept_pipeline/sample_for_review.py \
  --input code/NER/concept_pipeline/generated/claude_pilot_20/candidate_review.jsonl \
  --output-dir code/NER/concept_pipeline/generated/claude_pilot_review_200 \
  --size 200 \
  --min-per-type 5 \
  --max-per-surface 3 \
  --exclude-document PMC10431986
```

Each exclusion is written to `review_summary.json` with the excluded candidate
count. Exclusion affects only the sampled review batch, not the raw annotations.

When loading the DocBin in another script, register the custom span extensions
through the supplied helper:

```python
from pathlib import Path
from annotate_concepts import load_candidate_docs

docs = load_candidate_docs(Path("candidate_docs.spacy"))
```

These are weak candidate annotations, not gold labels. Do not use the generated
DocBin for final evaluation or transformer training until a reviewed subset has
been created and train/dev/test have been split by PMCID.

## Build a balanced review batch

After annotating several documents, combine one or more candidate files into a
deterministic, risk-aware review batch:

```bash
python code/NER/concept_pipeline/sample_for_review.py \
  --input code/NER/concept_pipeline/generated/pilot/candidate_review.jsonl \
  --output-dir code/NER/concept_pipeline/generated/review_batch \
  --size 100 \
  --min-per-type 3 \
  --max-per-surface 3
```

The sampler favors broad-type and document coverage, acronyms, nested spans,
unverified concept IDs, pending concepts, and lower-confidence matches. It caps
repeated surface forms so common terms do not dominate the batch. Selection is
reproducible with `--seed`.

Review either `review_batch.csv` or `review_batch.jsonl`. For every row, set
`review_decision` to `accept`, `reject`, or `modify`. When choosing `modify`,
fill only the applicable `corrected_*` fields and explain the decision in
`review_notes`. A boundary modification must include `corrected_text`,
`corrected_start_char`, and `corrected_end_char` so exact-span scoring remains
possible. Offsets use Python's half-open convention: the start is inclusive
and the end is exclusive. A batch drawn from only one PMCID is useful for
validating the workflow, but it is not sufficient to estimate NER quality.

## Compare two independent span reviews

Keep the original review batch unchanged and send it independently to two
model families. After both CSVs return, validate them and separate exact
two-model agreements from conflicts with:

```bash
python code/NER/concept_pipeline/compare_span_reviews.py \
  --original code/NER/concept_pipeline/generated/claude_pilot_review_200/review_batch.csv \
  --review gpt=PATH_TO_GPT_REVIEW.csv \
  --review claude=PATH_TO_CLAUDE_REVIEW.csv \
  --output-dir code/NER/concept_pipeline/generated/span_review_adjudication
```

The validator requires identical columns, row order, IDs, and non-review
values; valid decisions and notes on every row; complete corrected offsets for
boundary changes; and exact agreement between corrected text and the source
document. Only identical two-model decisions and corrections enter
`consensus_silver`. All action or modification differences remain in
`conflicts_for_adjudication`. Neither output is expert gold data, and this step
does not mutate the registry or any training `DocBin`.
### Two-model span adjudication

The 200-row pilot span batch was independently reviewed by GPT and Claude.
Exact agreements become silver labels directly. Conflicts are resolved with
`span_adjudication_decisions.json` and `apply_span_adjudication.py`. The policy
keeps meaningful nested biomedical mentions but rejects substring collisions
whose outer phrase denotes another entity. Claude's validated boundary and
taxonomy corrections are retained as `modify` decisions.

These outputs are **silver labels, not biomedical-expert gold labels**. The
decision file and per-row rationales preserve the audit trail for later expert
review.

```powershell
python code/NER/concept_pipeline/apply_span_adjudication.py `
  --consensus code/NER/concept_pipeline/generated/span_review_adjudication/consensus_silver.csv `
  --conflicts code/NER/concept_pipeline/generated/span_review_adjudication/conflicts_for_adjudication.csv `
  --decisions code/NER/concept_pipeline/span_adjudication_decisions.json `
  --output-dir code/NER/concept_pipeline/generated/span_review_adjudication/final
```

### Materialize reviewed spans as spaCy Docs

`materialize_silver_docbin.py` loads the original Docling JSON or Markdown,
revalidates every accepted/modified character span, and writes
`silver_pilot_docs.spacy`. All reviewed positives are stored in
`doc.spans["silver_concepts"]`, including nested mentions. A deterministic
non-overlapping subset is also stored in `doc.ents`; omitted overlaps are
listed in `flat_ner_overlap_drops.jsonl`.

The 200-row review batch sampled individual candidates rather than exhaustively
reviewing every mention in each article. The resulting DocBin is therefore a
**sparse non-expert silver pilot** for inspection and pipeline validation. It
must not be used as ordinary supervised NER training data where every
unannotated token is treated as a true negative.

For the present pilot, 162 positive review rows resolve to 158 unique spans in
19 documents. Four duplicate rows merge after boundary correction, and the
flat `doc.ents` view contains 152 entities after six nested overlaps are logged.

```powershell
python code/NER/concept_pipeline/materialize_silver_docbin.py `
  --labels code/NER/concept_pipeline/generated/span_review_adjudication/final/final_silver_labels.csv `
  --source-root code/NER/concept_pipeline/pilot_inputs `
  --output-dir code/NER/concept_pipeline/generated/silver_docbin_pilot
```

On Quartz, copy the Python file, SLURM file, label CSV, and the 20 source JSON
files to accessible project storage. Then submit:

```bash
SILVER_DOCBIN_ENV=/N/slate/$USER/envs/pmc-docling-cu126 \
sbatch materialize_silver_docbin_quartz.slurm \
  ./final_silver_labels.csv \
  ./pilot_inputs \
  ./silver_docbin_pilot
```

### Exhaustive paragraph review before model training

Candidate-level review is useful for auditing matcher precision, but it does
not make the rest of an article negative training evidence. Use
`sample_paragraphs_for_exhaustive_review.py` to create complete-paragraph
review units. Reviewers must return every valid entity in each paragraph,
including entities missing from the registry suggestions.

```powershell
python code/NER/concept_pipeline/sample_paragraphs_for_exhaustive_review.py `
  --candidates code/NER/concept_pipeline/generated/claude_pilot_20/candidate_review.jsonl `
  --source-root code/NER/concept_pipeline/pilot_inputs `
  --taxonomy code/NER/concept_pipeline/concept_taxonomy.json `
  --output-dir code/NER/concept_pipeline/generated/paragraph_review_200 `
  --size 200 `
  --batch-size 25 `
  --candidate-free-fraction 0.20 `
  --exclude-document PMC10431986
```

The output contains a combined CSV/JSONL, eight 25-paragraph CSV batches, a
review prompt, and a reproducibility summary. Twenty percent of the batch is
drawn from paragraphs where the registry found no candidates, specifically to
measure and correct missed entities.

Validate each returned batch before comparison or adjudication:

```powershell
python code/NER/concept_pipeline/validate_paragraph_review.py `
  --original code/NER/concept_pipeline/generated/paragraph_review_200/paragraph_review_batch_001.csv `
  --review PATH_TO_REVIEWED_BATCH_001.csv `
  --taxonomy code/NER/concept_pipeline/concept_taxonomy.json
```

The validator requires unchanged source columns and row order, valid JSON,
allowed broad types, unique entities, and exact text/offset agreement. A
completed paragraph must contain a JSON list even when the correct list is
empty; deferred rows require an explanation.

After two independent reviews pass validation, compare complete entity sets:

```powershell
python code/NER/concept_pipeline/compare_paragraph_reviews.py `
  --original code/NER/concept_pipeline/generated/paragraph_review_200/paragraph_review_batch_001.csv `
  --taxonomy code/NER/concept_pipeline/concept_taxonomy.json `
  --review gpt=PATH_TO_GPT_REVIEW.csv `
  --review claude=PATH_TO_CLAUDE_REVIEW.csv `
  --output-dir code/NER/concept_pipeline/generated/paragraph_review_adjudication/batch_001
```

The comparison reports boundary-plus-broad-type agreement separately from
fine-type and concept-ID conflicts. Large scope disagreement in the pilot must
be resolved before sending the remaining seven batches.

Batch 1 exposed substantial reviewer-policy disagreement, so the original
Batch 1 must be reviewed again from scratch under
`PARAGRAPH_ANNOTATION_GUIDELINES_V2.md` and the regenerated prompt before
batches 2--8 are sent out. Version 2 makes fine labels explicit, annotates
valid mentions regardless of negation, separates assertion from NER, and
forbids registry-maintenance placeholders as final entity types. Prior Batch 1
reviews remain archived for audit but are not consensus training labels.

After V2 comparison, apply only documented high-confidence repeated policies:

```powershell
python code/NER/concept_pipeline/apply_paragraph_policy_adjudication.py `
  --comparison code/NER/concept_pipeline/generated/paragraph_review_adjudication/batch_001_v2/entity_comparison.csv `
  --policy code/NER/concept_pipeline/paragraph_policy_decisions_v2.json `
  --output-dir code/NER/concept_pipeline/generated/paragraph_review_adjudication/batch_001_v2/policy_adjudication
```

Exact two-model agreements, explicit surface policies, and metadata-only
single-ID resolutions are written separately from remaining context-dependent
conflicts. The resolved subset is still non-expert silver evidence. Paragraphs
must not be treated as exhaustively adjudicated training examples while any of
their entity groups remain unresolved.

When the policy pass reports zero remaining conflicts, materialize and strictly
validate the completed non-expert silver paragraph review:

```powershell
python code/NER/concept_pipeline/materialize_paragraph_adjudication.py `
  --original code/NER/concept_pipeline/generated/paragraph_review_200/paragraph_review_batch_001.csv `
  --entities code/NER/concept_pipeline/generated/paragraph_review_adjudication/batch_001_v2/policy_adjudication/policy_resolved_entities.csv `
  --taxonomy code/NER/concept_pipeline/concept_taxonomy.json `
  --output-dir code/NER/concept_pipeline/generated/paragraph_review_adjudication/batch_001_v2/final
```

This preserves the original 25-row batch, records the complete adjudicated
entity list for every paragraph, and verifies offsets and taxonomy. It remains
silver evidence because no biomedical subject-matter expert supplied gold
adjudication.

After Batch 1 is adjudicated, package the untouched remaining batches with the
self-contained V2.1 policy prompt:

```powershell
python code/NER/concept_pipeline/prepare_remaining_paragraph_review_packets.py `
  --input-dir code/NER/concept_pipeline/generated/paragraph_review_200 `
  --taxonomy code/NER/concept_pipeline/concept_taxonomy.json `
  --output-dir code/NER/concept_pipeline/generated/paragraph_review_remaining_v2_1
```

For each packet, send its CSV and prompt to GPT and Claude independently. Do
not share one model's answers with the other before comparison.

### Build the exhaustive Alzheimer NER dataset

After all eight paragraph batches have been independently reviewed, compared,
policy-adjudicated, and materialized with zero remaining conflicts, combine the
final review CSVs with `build_exhaustive_ner_dataset.py`. Unlike the earlier
candidate-level `materialize_silver_docbin.py` pilot, these paragraphs were
reviewed exhaustively, so both positive annotations and zero-entity paragraphs
are valid supervised evidence.

The builder validates offsets and taxonomy, retains nested mentions, preserves
fine types and concept IDs for later ontology linking, and assigns complete
PMC documents to train/dev/test. It writes model-neutral canonical JSONL so
spaCy and GLiNER exporters can consume exactly the same annotations and split.

```powershell
python code/NER/concept_pipeline/build_exhaustive_ner_dataset.py `
  --adjudication-root code/NER/concept_pipeline/generated/paragraph_review_adjudication `
  --taxonomy code/NER/concept_pipeline/concept_taxonomy.json `
  --corrections code/NER/concept_pipeline/alzheimers_dataset_corrections_v1.json `
  --output-dir code/NER/concept_pipeline/generated/alzheimers_ner_dataset_v1 `
  --disease-id alzheimers `
  --dataset-version alzheimers-silver-v1 `
  --train-documents 13 `
  --dev-documents 3 `
  --test-documents 3
```

The primary files are:

- `canonical_paragraphs.jsonl`: all paragraphs and annotations;
- `train.jsonl`, `dev.jsonl`, `test.jsonl`: document-disjoint subsets;
- `split_manifest.json`: the immutable PMCID assignment;
- `dataset_summary.json`: counts, label balance, provenance, and a SHA-256
  fingerprint.

These annotations are dual-LLM, policy-adjudicated **silver** evidence, not
biomedical-expert gold annotations. Do not tune models against the test split.

### Export matching spaCy and GLiNER data

`export_ner_model_formats.py` tokenizes every canonical paragraph once with
spaCy and uses those same token boundaries for both model formats. Nested spans
are stored in `doc.spans["silver_concepts"]`; no lossy `doc.ents` projection is
used for training. GLiNER annotations use inclusive word-token indices.

```powershell
python code/NER/concept_pipeline/export_ner_model_formats.py `
  --dataset-dir code/NER/concept_pipeline/generated/alzheimers_ner_dataset_v1 `
  --gliner-label-map code/NER/concept_pipeline/gliner_broad_label_map.json `
  --output-dir code/NER/concept_pipeline/generated/alzheimers_ner_model_data_v1
```

The exporter produces `spacy/{train,dev,test}.spacy`, GLiNER JSON and JSONL
files, record/token-offset manifests, partial-overlap audits, and an export
summary. Use GLiNER 0.2.29 or newer because that release fixes training on
negative examples with no annotated entities. The human-readable GLiNER label
map is versioned separately so zero-shot and fine-tuned runs use identical
label descriptions.

Before GLiNER fine-tuning, window its model data so examples longer than the
checkpoint limit are not silently reduced to a prefix. This does not alter the
spaCy DocBins or the document-level train/dev/test assignment. Every source
entity is validated to occur in at least one output window.

```powershell
python code/NER/concept_pipeline/chunk_gliner_model_data.py `
  --input-dir code/NER/concept_pipeline/generated/alzheimers_ner_model_data_v1 `
  --output-dir code/NER/concept_pipeline/generated/alzheimers_ner_model_data_v1_chunked `
  --max-tokens 240 `
  --overlap-tokens 40
```

### Run the shared Alzheimer model comparison

All models write the same prediction JSONL contract: one record per paragraph
with `document_id`, `paragraph_id`, unchanged `text`, and a `predictions` list
containing character offsets, broad type, and confidence. Score every model
with `evaluate_ner_predictions.py`. Its primary metric is exact boundary plus
broad-type micro F1; it also reports boundary-only, per-type, nested-span, and
annotation-provenance results.

Do threshold selection and other model choices on `dev.jsonl`. Run the frozen
choice on `test.jsonl` only after that decision is made.

Zero-shot GLiNER-BioMed on Quartz:

```bash
GLINER_ENV=/N/slate/$USER/envs/pmc-docling-cu126 \
sbatch run_gliner_zero_shot_quartz.slurm \
  ./alzheimers_ner_dataset_v1/dev.jsonl \
  ./gliner_broad_label_map.json \
  ./experiments/gliner_zero/dev_predictions.jsonl \
  --threshold 0.50
```

For a small development-set smoke test when the H100 queue is congested, the
same inference can run on a general CPU node. Use a distinct output filename
if a GPU job is also queued so the jobs cannot overwrite one another:

```bash
GLINER_ENV=/N/slate/$USER/envs/pmc-docling-cu126 \
sbatch run_gliner_zero_shot_cpu_quartz.slurm \
  ./alzheimers_ner_dataset_v1/dev.jsonl \
  ./gliner_broad_label_map.json \
  ./experiments/gliner_zero/dev_predictions_t050_cpu.jsonl \
  --threshold 0.50
```

The default checkpoint is the official Apache-2.0 biomedical checkpoint
`urchade/gliner_large_bio-v0.1`. The runner sets `flat_ner=False`, so nested
predictions are retained. Paragraphs are processed with overlapping word
windows by default to prevent the checkpoint's 300-token input limit from
silently truncating long reviewed paragraphs.

For threshold selection, run development inference once at a deliberately low
threshold and filter the saved confidence scores offline:

```bash
GLINER_ENV=/N/slate/$USER/envs/pmc-docling-cu126 \
sbatch run_gliner_zero_shot_cpu_quartz.slurm \
  ./alzheimers_ner_dataset_v1/dev.jsonl \
  ./gliner_broad_label_map.json \
  ./experiments/gliner_zero/dev_predictions_t010_chunked_cpu.jsonl \
  --threshold 0.10

python sweep_ner_thresholds.py \
  --gold ./alzheimers_ner_dataset_v1/dev.jsonl \
  --predictions ./experiments/gliner_zero/dev_predictions_t010_chunked_cpu.jsonl \
  --output-dir ./experiments/gliner_zero/threshold_sweep \
  --thresholds 0.10 0.15 0.20 0.25 0.30 0.35 0.40 0.45 0.50
```

Fine-tune that same checkpoint on the shared split:

```bash
GLINER_ENV=/N/slate/$USER/envs/pmc-docling-cu126 \
sbatch train_gliner_biomed_quartz.slurm \
  ./alzheimers_ner_model_data_v1_chunked \
  ./models/alzheimers_gliner_biomed_v1
```

Train SciBERT with spaCy's `spancat_singlelabel` component:

```bash
SCIBERT_ENV=/N/slate/$USER/envs/alz-spacy-scibert \
sbatch train_spacy_scibert_quartz.slurm \
  ./alzheimers_ner_model_data_v1 \
  ./models/alzheimers_scibert_spancat_v1
```

This configuration uses `allenai/scibert_scivocab_uncased` as the Hugging Face
transformer, the same deterministic tokenizer used for the DocBins, and
`doc.spans["silver_concepts"]`. Its n-gram candidate suggester covers 1--10
tokens, matching the observed maximum gold span length. `allow_overlap=true`
preserves nested entities.

The exhaustive n-gram model is a diagnostic baseline, not the final SciBERT
architecture. On this dataset it generates roughly 93 negative candidates per
gold span and collapses unless negative examples are heavily downweighted. A
weight of `0.001` restores recall, but the resulting development predictions
remain poorly separated. The staged alternative first trains a standalone
SciBERT `SpanFinder` to propose overlapping, unlabeled boundaries:

```bash
SCIBERT_CONFIG=./spacy_scibert_span_finder.cfg \
SCIBERT_ENV=/N/slate/$USER/envs/alz-spacy-scibert \
sbatch train_spacy_scibert_quartz.slurm \
  ./alzheimers_ner_model_data_v1 \
  ./models/alzheimers_scibert_span_finder_v1
```

Select its candidate threshold on development boundaries. Candidate recall is
the primary constraint because a downstream categorizer cannot recover a gold
span that the finder omitted; precision controls how many candidates the
categorizer must inspect.

```bash
SCIBERT_ENV=/N/slate/$USER/envs/alz-spacy-scibert \
sbatch run_spacy_span_finder_eval_quartz.slurm \
  ./models/alzheimers_scibert_span_finder_v1/model-best \
  ./alzheimers_ner_dataset_v1/dev.jsonl \
  ./experiments/scibert_span_finder_v1/dev_boundary_sweep.json \
  --target-recall 0.90 \
  --thresholds 0.05 0.10 0.15 0.20 0.25 0.30 0.35 0.40 0.45 0.50
```

Only after the finder has adequate development recall should it be sourced
into a combined `SpanFinder -> SpanCategorizer` pipeline. This avoids training
the type classifier on random or empty candidate sets. Keep the test split
untouched until the complete two-stage configuration and both thresholds are
frozen.

For the first combined experiment, source both pretrained components from the
standalone SpanFinder's `model-best`, freeze them, and train only the new
14-label classification head. The sourced SpanFinder annotates predicted docs
at the development-selected threshold while the preset suggester passes those
candidates to `spancat_singlelabel`:

```bash
SCIBERT_CONFIG=./spacy_scibert_spanfinder_spancat.cfg \
SCIBERT_ENV=/N/slate/$USER/envs/alz-spacy-scibert \
sbatch train_spacy_scibert_quartz.slurm \
  ./alzheimers_ner_model_data_v1 \
  ./models/alzheimers_scibert_two_stage_v1 \
  --paths.span_finder_model ./models/alzheimers_scibert_span_finder_v1/model-best
```

Freezing stage 1 makes this a controlled classifier test. If it learns useful
types, a later experiment may unfreeze and jointly fine-tune the full pipeline.
The combined saved model remains compatible with `run_spacy_span_model.py` and
the common model-independent evaluator.

After producing predictions, evaluate them identically:

```bash
python evaluate_ner_predictions.py \
  --gold ./alzheimers_ner_dataset_v1/dev.jsonl \
  --predictions ./experiments/gliner_zero/dev_predictions.jsonl \
  --output ./experiments/gliner_zero/dev_metrics.json
```

The Quartz environments must contain `gliner[training]>=0.2.29` for GLiNER or
`spacy-transformers` for SciBERT. Install these without replacing the known
working CUDA 12.6 PyTorch build in `pmc-docling-cu126`.

### Distill GLiNER into a label-conditioned PubMedBERT student

The student is not a fixed 14-way token classifier. It uses a shared
BiomedBERT/PubMedBERT encoder for document text and natural-language label
descriptions, proposes overlapping token spans, and scores each span against
the supplied descriptions. This permits nested output and makes held-out
label-description evaluation possible. The default Microsoft checkpoint is
`microsoft/BiomedNLP-BiomedBERT-base-uncased-abstract-fulltext` (formerly
called PubMedBERT abstracts + full text).

First extract a bounded pseudo-label corpus from the Docling JSON directory.
The extractor deduplicates canonical/year hard links by PMCID and rejects the
six development/test PMCIDs recorded in `split_manifest.json`. Start with 100
documents so the complete teacher/student path can be verified before scaling.

```bash
python extract_docling_teacher_corpus.py \
  --input-dir /N/project/ontology_learning/L675/data/alzhe/PMC_CONVERTED/alzheimers/docling_json/canonical \
  --document-manifest /N/project/ontology_learning/L675/data/alzhe/PMC_PDFS/alzheimers_by_input_year/organization_manifest.jsonl \
  --split-manifest ./alzheimers_ner_dataset_v1/split_manifest.json \
  --output ./teacher_student/docling_train_100.jsonl \
  --limit-documents 100
```

Generate nested teacher predictions at the development-selected GLiNER
threshold. For the first pseudo-label pass, use the fine-tuned teacher's
`model-final` or best checkpoint rather than the original zero-shot checkpoint.

```bash
GLINER_ENV=/N/slate/$USER/envs/pmc-docling-cu126 \
sbatch run_gliner_zero_shot_quartz.slurm \
  ./teacher_student/docling_train_100.jsonl \
  ./gliner_broad_label_map.json \
  ./teacher_student/docling_train_100_teacher.jsonl \
  --model ./models/alzheimers_gliner_biomed_v1/model-final \
  --threshold 0.50
```

Convert the teacher output into confidence-weighted pseudo-labels and combine
it with reviewed silver training data. Reviewed paragraphs override teacher
predictions. Development and test records remain reviewed silver only.

```bash
python prepare_pubmedbert_student_data.py \
  --silver-dir ./alzheimers_ner_dataset_v1 \
  --split-manifest ./alzheimers_ner_dataset_v1/split_manifest.json \
  --teacher-predictions ./teacher_student/docling_train_100_teacher.jsonl \
  --min-teacher-score 0.80 \
  --output-dir ./teacher_student/pubmedbert_data_v1
```

Train the PubMedBERT student on one H100. The trainer selects its inference
threshold on development exact-span-and-type F1 and does not read `test.jsonl`.

```bash
PUBMEDBERT_ENV=/N/slate/$USER/envs/alz-spacy-scibert \
sbatch train_pubmedbert_student_quartz.slurm \
  ./teacher_student/pubmedbert_data_v1 \
  ./gliner_broad_label_map.json \
  ./models/alzheimers_pubmedbert_student_v1 \
  --epochs 5
```

After architecture and threshold selection are frozen, run the best model on
the untouched silver test split and score it once:

```bash
PUBMEDBERT_ENV=/N/slate/$USER/envs/alz-spacy-scibert \
sbatch run_pubmedbert_student_quartz.slurm \
  ./models/alzheimers_pubmedbert_student_v1/model-best \
  ./teacher_student/pubmedbert_data_v1/test.jsonl \
  ./experiments/pubmedbert_student_v1/test_predictions.jsonl

python evaluate_ner_predictions.py \
  --gold ./teacher_student/pubmedbert_data_v1/test.jsonl \
  --predictions ./experiments/pubmedbert_student_v1/test_predictions.jsonl \
  --output ./experiments/pubmedbert_student_v1/test_metrics.json
```

Passing a replacement `--label-map` to `run_pubmedbert_student.py` changes the
labels and descriptions at inference time. A real zero-shot claim still
requires a separately designed evaluation whose target labels or disease
domain were not used for training; document-held-out Alzheimer evaluation by
itself measures in-domain generalization, not unseen-label generalization.

Convert any student prediction JSONL to a qualified Turtle graph with the
tested script derived from `graphs/spacy_to_graph_ar_el_ip_neg.ipynb`:

```bash
python predictions_to_qualified_ttl.py \
  --predictions ./experiments/pubmedbert_student_v1/corpus_predictions.jsonl \
  --registry ./alzheimers_concept_registry.json \
  --output ./graphs/alzheimers_student_v1.ttl \
  --model-id alzheimers-pubmedbert-student-v1
```

This stage requires `spacy`, `rdflib`, and `en_core_web_trf`. It preserves all
nested mentions independently of `doc.ents`, links unambiguous exact aliases
to registry URIs, creates stable local URIs for unresolved concepts, extracts
a conservative dependency-relation baseline, qualifies negated/modal claims,
and reparses the completed Turtle file as a validation check. The generated
relations are automatic extraction evidence, not expert-validated ontology
axioms; the `.summary.json` records graph and linking counts.

