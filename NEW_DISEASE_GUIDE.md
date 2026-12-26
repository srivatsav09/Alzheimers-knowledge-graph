# Building the knowledge graph for a new disease

This guide retrains the Alzheimer's pipeline for another disease and builds its knowledge graph.
It is written for team members **and for the coding agent (Claude Code, Codex, …) they work
with**: every step is a command, and every decision has a rule.

Read [PIPELINE_OVERVIEW.md](PIPELINE_OVERVIEW.md) first if you want to know *why* the pipeline
looks like this.

## What stays the same and what changes

| Shared by every disease (do not change) | Made per disease |
|---|---|
| 14 entity types: [concept_taxonomy.json](concept_taxonomy.json) | Papers (Docling JSON **or** Markdown) |
| 11 relations + type rules: [relation_schema.json](relation_schema.json) | Glossary → concept registry |
| Annotation guidelines and review prompts | 200 reference paragraphs (GPT + Claude) |
| Model architectures and training scripts | Trained NER and relation models |
| Graph vocabulary (`ado:`), so graphs can be merged | Graph IRIs (`base_uri`), e.g. `…/spacy-graph/parkinsons/` |

Keeping the types and relations fixed means every disease graph uses the same vocabulary.
If a glossary has a new fine label (e.g. `MOTOR_SYMPTOM`), add it under an existing broad type
in `concept_taxonomy.json`. Do not add broad types.

## What each person needs (checklist)

Get everything in this list ready before stage 0. Most failed runs come from a missing item here.

### 1. Accounts and access

- [ ] **Quartz (IU) account** in the project allocation. The job scripts use `#SBATCH --account=r00998`.
      If you use a different allocation, change that line in every `*_quartz.slurm` file.
- [ ] Access to the **`h100-multi`** (training) and **`general`** partitions. Check with `sinfo -s`.
- [ ] **About 150 GB free** under `/N/slate/$USER`: three environments (~30 GB), the Qwen model
      (~65 GB) and Hugging Face caches.
- [ ] **Chat access to GPT and Claude**, plus a third model (e.g. Gemini) to break ties. These are
      used in stages 3 and 7. Free tiers are too limited for 200 paragraphs.
- [ ] Internet on a **login node** for PubTator (`fetch_pubtator.py`) and model downloads. Compute nodes have none.

### 2. Inputs for your disease

- [ ] **Papers folder**: one file per paper, **named by PMCID** (`PMC1234567.json` or
      `PMC1234567.md`). Docling JSON is preferred; Markdown works. PubTator linking only works with
      PMCID names. Aim for at least 1,000 papers, so the 100 teacher papers and the graph have enough text.
- [ ] **Glossary** in the format of [code/NER/Alzheimers.json](../Alzheimers.json):
      `{"entries": [{"concept_label", "term": [...], "acronym": [...], "definition", "source_url"}]}`.
      Aim for 100+ entries, including research terms (genes, biomarkers, tests), not only
      patient-facing words. Every `concept_label` must be a fine label in `concept_taxonomy.json`;
      `check` lists any that aren't.
- [ ] *(Optional)* a small disease ontology in Turtle (`ontology_ttl` in the config), like
      `med_rag/data/ontology/alzheimers.ttl`.

### 3. Python environments

All four are listed in [envs/](envs/). On Quartz, run `module load python/gpu/3.12.5` first, then:

```bash
python -m venv /N/slate/$USER/envs/<name> && source /N/slate/$USER/envs/<name>/bin/activate
pip install --upgrade pip && pip install -r envs/requirements_<name>.txt   # see each file's header first
```

| Environment | Requirements file | Default path (config `environments`) | Used in stages |
|---|---|---|---|
| Laptop / login node | [requirements_local.txt](envs/requirements_local.txt) | your own Python 3.11+ | 0–4, 7, queries |
| GLiNER teacher | [requirements_gliner.txt](envs/requirements_gliner.txt) | `/N/slate/$USER/envs/pmc-docling-cu126` | 5, 6 |
| PubMedBERT students + KG | [requirements_pubmedbert.txt](envs/requirements_pubmedbert.txt) | `/N/slate/$USER/envs/alz-spacy-scibert` | 6, 9, 10 |
| Qwen relation teacher | [requirements_qwen.txt](envs/requirements_qwen.txt) | `/N/slate/$USER/envs/qwen-vllm` | 8 |

Set `export HF_HOME=/N/slate/$USER/huggingface` so models are cached in slate, not your home directory.
Run the Qwen download (`huggingface-cli download Qwen/Qwen2.5-32B-Instruct`) inside `tmux` on a login
node. It takes a while.

### 4. Time and people

- **About 2–3 days of work per disease.** Most of it is the manual reviews: stage 3 takes 1–2 days
  and stage 7 about 1 day. GPU jobs add roughly 10 hours, mostly queue time and the Qwen runs.
- **One person** can do it all. Two people can split it: one runs the GPU stages while the other
  does the GPT / Claude reviews.

### 5. What you will produce

| Output | Stage |
|---|---|
| `<d>_concept_registry.json` | 1 |
| `<d>_ner_dataset_v1/` (200 reference paragraphs, split by paper) | 4 |
| `models/<d>_gliner_biomed_v1`, `models/<d>_pubmedbert_student_v1` | 5, 6 |
| `relation_dev/<d>_dev_relations_silver_v1.jsonl` | 7 |
| `models/<d>_relation_student_v1` | 9 |
| `kg_release/<d>_v1/<d>_kg.ttl` (+ `.facts.csv`, `.summary.json`, Oxigraph store) | 10 |

Share the reference data and the `kg_release` folder with the team. Don't put model weights in git;
they stay on Quartz.

## Step 0: create the config and check the input (agents: always do this first)

```bash
cd alzheimers-knowledge-graph
python new_disease_pipeline.py init parkinsons --display-name "Parkinson's disease"
# edit disease_configs/parkinsons.json: papers_dir, glossary, work_dir
python new_disease_pipeline.py check disease_configs/parkinsons.json
```

`check` reads the papers folder and reports the input format. It also checks every glossary label
against the taxonomy. It ends with `READY for stage 1` or `NOT READY` and a list of fixes.

**Input format rules.** The code applies these itself (`--input-format auto`), so nothing has to be guessed:

| Folder contains | Used | What to do |
|---|---|---|
| Docling JSON (`schema_name: DoclingDocument`) | `docling` | Nothing. This is the preferred format. |
| Markdown only | `markdown` | Run `python paragraph_sources.py <papers_dir> --show-paragraphs 5` and check the paragraphs are body text, with no references, tables or captions |
| Both | `docling` | Markdown is ignored (warning printed) |
| PDFs only | none | Convert with Docling first (JSON output) |
| JATS XML only | none | Convert to Docling JSON or Markdown first |

Both readers produce the same paragraph records, so every later stage is format-independent.
On a test paper, the Markdown reader matched the Docling reader on 36 of 37 paragraphs.
Docling JSON is still preferred because it labels references, tables and captions explicitly.
Markdown only marks them through headings and layout.

## The stages

Print every command for your disease, with its paths filled in:

```bash
python new_disease_pipeline.py plan disease_configs/parkinsons.json            # all stages
python new_disease_pipeline.py plan disease_configs/parkinsons.json --stage 5  # one stage
```

| # | Stage | Time | Manual? | Go / no-go check before moving on |
|---|---|---|---|---|
| 0 | Work folder + format check | minutes | | `check` says READY; preview paragraphs are clean body text |
| 1 | Concept registry from the glossary | minutes | | `generated/<d>_audit.md` has no duplicate or ambiguous-acronym errors |
| 2 | Pilot papers → pre-marked candidates → 200 paragraphs in 8 batches | minutes | | 8 batch CSVs of 25 rows exist |
| 3 | GPT and Claude review each batch; compare; adjudicate | 1–2 days | **yes** | Every batch validates; policy adjudication reports **0 remaining conflicts** |
| 4 | Reference NER dataset (split by paper) + model formats | minutes | | `dataset_summary.json`: dev and test each have ≥ 3 papers and ≥ 300 entities |
| 5 | Fine-tune the GLiNER-BioMed teacher; score on dev | ~1 h GPU | | Teacher dev F1 roughly ≥ 0.65 (Alzheimer's: ~0.715) |
| 6 | Teacher labels 100 papers → train the PubMedBERT student → test **once** | ~2 h GPU | | Student dev F1 ≥ teacher dev F1 − 0.03 (Alzheimer's: 0.739 dev, 0.741 test) |
| 7 | Reference relations on dev **and train** (GPT + Claude, cross-checked, third model for conflicts) | 1–2 days | **yes** | ≥ 150 dev relations; ~100 train paragraphs (Alzheimer's: 160 dev, 542 train) |
| 8 | Qwen relation teacher: score on dev, choose dropped predicates, label train | ~4–10 h GPU | | Filtered teacher precision ≥ 0.6 on dev |
| 9 | Train the PURE-style relation student on Qwen labels + the train reference (`--reference-train`) | ~15 min GPU | | Dev P ≥ 0.4 with reference entities (Alzheimer's v2: P 0.52 / R 0.35; P 0.82 at 0.7) |
| 10 | Build the TTL, load into Oxigraph | ~2–6 h | | Judge the 200 statements in `<kg>.audit_sample.csv` (fresh Sonnet chat); Alzheimer's v1.1: 79% |

The thresholds are guides based on the Alzheimer's run, not hard rules. If a check fails badly,
stop and look at the errors before continuing. The fix is usually in the data (glossary,
reference labels), not in the model settings.

### Notes on the stages

- **Stage 3 / 7 (manual reviews).** See [Running the GPT / Claude reviews](#running-the-gpt--claude-reviews-stages-3-and-7)
  below: what each packet contains, what to send, the prompts, and where to save the answers.
  Agents: you cannot do this step. Prepare the packets, then ask the person to run the reviews and
  tell you where the answers are.
- **Stage 3 (adjudication policy).** The Alzheimer's policy files list Alzheimer's terms and
  paragraph IDs, so they don't carry over. For each batch, copy
  [paragraph_policy_TEMPLATE.json](paragraph_policy_TEMPLATE.json) and run the adjudication with it
  empty. Then add one **rule** per recurring disagreement (e.g. "plural disease classes →
  DISEASE_TYPE") and one **override** per one-off, and rerun until 0 conflicts remain. Every
  rule needs a rationale based on
  [PARAGRAPH_ANNOTATION_GUIDELINES_V2.md](PARAGRAPH_ANNOTATION_GUIDELINES_V2.md). An agent may
  draft rules, but a person approves them.
- **Test split.** Score the test split exactly once, after the model and threshold are chosen on
  dev (stage 6). Never tune on test.
- **Stage 8 (`drop_predicates`).** The Alzheimer's teacher was unreliable on `measures`,
  `increases` and `decreases`. Another disease may differ. Read the per-predicate precision in
  `teacher_eval`, put the predicates below ~0.4 precision into `drop_predicates` in the config,
  and re-run `plan`.
- **Stage 10 (linking).** `SYNONYMS=none` uses PubTator and the registry only. The Alzheimer's
  [linking_synonyms_v1.json](linking_synonyms_v1.json) is mostly Alzheimer's-specific, but its
  `never_link_pubtator` and `blocked_pubtator_names` lists are general. Copy them into a new
  `linking_synonyms_<d>.json` and set `synonyms` in the config.
- **Training papers are excluded from the graph automatically** (`TRAINING_FILES` in the stage 10 command).

## Running the GPT / Claude reviews (stages 3 and 7)

The scripts prepare every packet with its prompt built in. A person pastes them into chat apps (ChatGPT,
Claude, Gemini), saves the answers, and the scripts compare and merge them. No API key is needed. Agents
cannot do this part: they prepare the packets and wait.

**Rules for every review chat**
- One **fresh chat** per packet per model. Don't reuse a chat across packets.
- GPT and Claude review **independently**: never show one model the other's answer.
- Send the packet files exactly as generated. Don't add schema files, earlier answers or your own notes.
- Opening line: `Review this packet exactly as instructed in the attached prompt. Return only the requested output.`
- If an answer stops partway (long packets), reply `continue` and join the parts before saving.
- Save answers as plain files (CSV or JSON) under the names below; the scripts read the `packet_id` /
  `paragraph_id` inside, so copy the content exactly.

### Stage 3: entity review (NER reference paragraphs)

**How the paragraphs are split.** Stage 2 samples 200 paragraphs from the pilot papers
(`sample_paragraphs_for_exhaustive_review.py --size 200 --batch-size 25`): 120–2,500 characters each,
at most 15 per paper, about 20% with no pre-marked candidates. They are split into **8 batches of 25**.
`prepare_remaining_paragraph_review_packets.py` writes one folder per batch:

```
generated/<d>_review_packets/batch_NNN/
    paragraph_review_batch_NNN.csv          # 25 rows: paragraph_text + pre-marked candidate entities
    LLM_PARAGRAPH_REVIEW_PROMPT_V2_1.md     # the full prompt: task, 14 types, span rules, output format
```

The prompt is generated from `concept_taxonomy.json` and `PARAGRAPH_ANNOTATION_GUIDELINES_V2.md`, so it
already names your disease's types; you don't write a prompt yourself.

**What to send:** attach **both files** of a batch (the CSV and the prompt `.md`) to a fresh chat, with
the opening line above. That is 8 batches × 2 models = 16 chats.

**What comes back:** the same CSV, same rows and order, with four columns filled:
`review_status` (`complete` or `defer`), `reviewed_entities_json` (the **complete** list of entities in
the paragraph, with exact character offsets; `[]` if there are none), `reviewer` (model name) and
`review_notes`. Ask the model to return the whole CSV as a file or a code block.

**Save as** `generated/<d>_reviews/gpt/paragraph_review_batch_NNN.csv` and
`generated/<d>_reviews/claude/paragraph_review_batch_NNN.csv`.

**Check each answer straight away** (catches wrong offsets, changed rows, invalid types):
```
python validate_paragraph_review.py --original generated/<d>_review_packets/batch_NNN/paragraph_review_batch_NNN.csv \
    --review generated/<d>_reviews/gpt/paragraph_review_batch_NNN.csv --taxonomy concept_taxonomy.json
```
If it fails, paste the validator's error lines back into the **same** chat and ask for a corrected CSV.
Then compare and adjudicate as `plan --stage 3` prints (policy file per batch, rerun until 0 conflicts).

### Stage 7: relation review (dev and train)

**How the paragraphs are split.** `prepare_relation_review_packets.py --splits dev,train
--paragraphs-per-packet 25` takes the reference paragraphs (entities already fixed) and writes one
**self-contained Markdown packet per 25 paragraphs**: `rel_dev_NNN.md`, `rel_train_NNN.md` (guidelines,
the allowed relations and type rules, every sentence with its entity IDs, and the JSON answer format all
inside). Paragraphs with no possible entity pair are left out. The `.entities.json` files beside them are
for the scripts only; don't send them.

**What to send:** paste or attach the whole `.md` packet, nothing else. Alzheimer's: 2 dev packets
(37 paragraphs) and 5 train packets (112 paragraphs), so 14 chats.

**Save as** `generated/<d>_relation_review/responses/gpt/<packet>.json` and `.../responses/claude/<packet>.json`
(the JSON object the model returns; any file name works, the `packet_id` inside is what counts).

**Cross-check and tie-break.** `build_relation_adjudication.py --items-per-packet 160` writes:
- `verify_gpt_NN.md` → paste into a **fresh GPT chat** (GPT checks Claude's extra relations);
- `verify_claude_NN.md` → paste into a **fresh Claude chat**;

  save each answer as `adjudication/responses/gpt/verify_gpt_NN_decisions.json` (or `claude/…`).
- `human_conflicts.csv` → pairs both models labelled differently. Give it to a **third model** (Gemini)
  with this prompt, and save the returned CSV as `adjudication/human_conflicts_resolved.csv`:

```
Each row is a sentence with two entities and two candidate relations
(option_C_claude, option_G_gpt). Using only what the sentence states, fill in
the "decision" column with C, G, none, or custom. Prefer the more specific
predicate when the sentence supports it; use none if neither is stated.
If custom, write custom_relation as: E1 -predicate-> E2 positive asserted
Add a one-line reason in "note". Return the full CSV with the same columns.
```

Then `materialize_relation_adjudication.py` (once with `--split dev`, once with `--split train`) merges
everything; it stops and names the item if a decision is missing.

### Judging the graph's audit sample (after stage 10)

Attach `<kg>.audit_sample.csv` and `RELATION_ANNOTATION_GUIDELINES_V1.md` to a **fresh** chat (we used
Claude Sonnet) with this prompt, and save the result as `audit/<d>_audit_sample_judged.csv`:

```
You are checking statements extracted from biomedical papers into a knowledge graph.
Use the attached relation guidelines for what each predicate means.

For each of the 200 rows in the CSV, read the evidence sentence and decide whether
"subject  predicate  object" is supported by that sentence.

Fill in, for every row:
- judge_correct(1/0): 1 if the sentence supports the statement (both entities are real
  and correctly typed, and the predicate is stated or clearly implied), else 0.
- error_type (only when 0): one of bad_entity, not_stated, wrong_predicate,
  wrong_direction, negated, not_a_finding, other.
- notes: one short reason.

Judge only the "predicate" column. Ignore score, section_kind, the NER score columns
and extracted_predicate. Return the full table as CSV with the same columns, nothing else.
```
Precision = share of rows with `judge_correct = 1`.

## Graph-build filters (on by default in stage 10)

`build_kg_release_quartz.slurm` applies these, chosen on the Alzheimer's audit (precision 55% in v0 to 79% in v1.1) and the end-to-end dev F1 sweep.
Keep them for every disease; each can be switched off with the variable shown.

| Filter | Default | Off |
|---|---|---|
| Drop statements scoring below 0.7 (precision-oriented graph; scores are kept, so users can query lower). Report the model's F1 separately with `sweep_relation_thresholds.py` | `MIN_CONFIDENCE=0.7` | `MIN_CONFIDENCE=0` |
| Rewrite over-specific predicates to `associated_with` below a score (original kept as `ado:extractedPredicate`). Helped the v1 student, hurts v2's F1 | off | `GENERALIZE_PREDICATES=causes,interacts_with,used_to_diagnose,has_phenotype,located_in` |
| Drop relations in Methods sections, reference lists and front matter (entities kept); sections come from the headings | on | `SKIP_RELATIONS_IN=` |
| Drop statements whose sentence explicitly denies an association ("were not associated with") | on | `DROP_NEGATED=0` |
| Drop statements whose entities have a low NER score | off | set `MIN_ARGUMENT_NER_SCORE=0.85` to try it |

Each build also writes `<kg>.audit_sample.csv`: 200 random statements kept in the graph, with blank
`judge_correct` / `error_type` columns. Judge them in a fresh chat to measure precision.

## Shared ontology

`ado_ontology.ttl` (generated by `build_ado_ontology.py` from `concept_taxonomy.json` and `relation_schema.json`)
declares the 14 types as OWL classes (fine types as subclasses), the relations with domain and range, and the
provenance vocabulary, aligned to the Biolink Model 4.4.6. It is the same for every disease: load it beside a
graph release, or convert it for a property-graph database with a generic RDF-to-Cypher converter (the course repository's `code/graphs/rdf_to_cypher.py`).
Rerun the script if either JSON file changes.

For Neo4j (or a GNN), export the graph itself with `kg_to_cypher.py --facts <kg>.facts.csv --output <kg>.cypher`:
one `:Concept` node per concept, one typed edge per fact (`papers`, `confidence`, `evidence` as edge properties),
and `HAS_TYPE` links to the ontology types. `--min-papers 2` keeps only the facts asserted as edges.
For ArcadeDB use `--arcadedb-http http://localhost:2480 --arcadedb-password <pw>` instead (same graph, same Cypher).
Load the ontology first with that converter (`python code/graphs/rdf_to_cypher.py ado_ontology.ttl` in the course repository),
then the graph: its last statement links each `EntityType` to its ontology class (`ONTOLOGY_CLASS`).

## Rules for coding agents

1. Start with Step 0. Do not pick the input format yourself; use `check`, or `--input-format auto`.
2. Run stages in order and report each go / no-go check result to the person before moving on.
3. Don't edit `relation_schema.json` or the broad types in `concept_taxonomy.json`. You may add
   fine labels under existing broad types.
4. Never use the test split for choices (thresholds, epochs, dropped predicates).
5. The GPT / Claude reviews (stages 3 and 7) are done by the person. Prepare the packets and wait.
6. Every Quartz job writes `*.out` / `*.err`. If a job fails, read the `.err` file before
   re-submitting. Each stage skips work whose output already exists, so delete a bad output to
   rerun it.
7. Call the labels "dual-LLM adjudicated silver", never "gold".

## Files

| File | Purpose |
|---|---|
| [new_disease_pipeline.py](new_disease_pipeline.py) | `init` / `check` / `pilot` / `plan` |
| [paragraph_sources.py](paragraph_sources.py) | Format detection; Docling JSON and Markdown paragraph readers |
| [disease_configs/alzheimers.json](disease_configs/alzheimers.json) | Reference config with the settings of the Alzheimer's release |
| [envs/](envs/) | One requirements file per Python environment |
| [paragraph_policy_TEMPLATE.json](paragraph_policy_TEMPLATE.json) | Empty adjudication policy to copy for each review batch |
| [PARAGRAPH_ANNOTATION_GUIDELINES_V2.md](PARAGRAPH_ANNOTATION_GUIDELINES_V2.md), [RELATION_ANNOTATION_GUIDELINES_V1.md](RELATION_ANNOTATION_GUIDELINES_V1.md) | Rules the GPT / Claude reviewers follow |
| [build_kg_release_quartz.slurm](build_kg_release_quartz.slurm) | Graph build. Per-disease settings: `INPUT_FORMAT`, `BASE_URI`, `KG_NAME`, `KG_STEM` |
| [SCRIPTS.md](SCRIPTS.md) | Detailed notes on each script, from the Alzheimer's run |
