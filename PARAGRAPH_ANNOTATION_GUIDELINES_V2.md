# Paragraph annotation guidelines, version 2.1

These guidelines define the project policy for exhaustive paragraph-level
silver annotation. They exist because the first independent review exposed
large differences in entity scope and type interpretation. They apply to both
human and LLM reviewers.

## What to annotate

- Review the entire paragraph and return every biomedical entity covered by
  the project taxonomy, including valid entities absent from the suggestions.
- Annotate a valid mention even when it is negated, historical, hypothetical,
  or belongs to a comparison/control condition. Negation and assertion status
  are separate downstream tasks.
- Use the smallest complete span that names the concept. Do not include
  surrounding determiners, punctuation, explanatory prose, or parentheses.
- When a long form and its parenthetical acronym both appear, annotate them as
  separate mentions. Do not create one oversized span containing both.
- Annotate an acronym only when its meaning is locally expanded or is
  unambiguous in that paragraph. Resolve ambiguous forms such as `AD` from the
  local text; it may mean Alzheimer disease or atopic dermatitis.
- Nested or overlapping mentions are allowed only when both spans independently
  name valid concepts. Do not keep a substring whose containing term names a
  different concept, such as `Assessment` inside a named assessment scale,
  `amyloid` inside `amyloid precursor protein`, or `EEG` only as part of a
  dataset/corpus title.
- Exclude generic prose words, isolated statistics, sample sizes, generic model
  names, database/dataset names, control-group abbreviations, and OCR fragments.
  Named research designs may be annotated as `RESEARCH_CONCEPT/RESEARCH_STUDY`.
- For a complete radiotracer name, annotate the full compound rather than a
  bare isotope prefix.

## Broad and fine type policy

- `DISEASE_DISORDER/DISEASE`: named diseases such as Alzheimer disease,
  atopic dermatitis, epilepsy, and vascular dementia.
- `DISEASE_DISORDER/DISORDER`: named disorders or syndromes that are not better
  represented as a disease. Do not use it merely for a functional impairment.
- `SIGN_SYMPTOM/IMPAIRMENT`: loss or reduction of an ability or function, such
  as cognitive impairment.
- `SIGN_SYMPTOM/SYMPTOM`: an observed clinical symptom.
- `COGNITIVE_BEHAVIORAL/COGNITIVE_FUNCTION`: an intact cognitive domain or
  process, not its impairment.
- `BIOMARKER_PATHOLOGY/BIOMARKER`: a measured biological indicator.
- `BIOMARKER_PATHOLOGY/PATHOLOGICAL_PROCESS`: a disease mechanism or abnormal
  biological process.
- `BIOMARKER_PATHOLOGY/PATHOLOGICAL_STRUCTURE`: an abnormal deposit, lesion,
  inclusion, or other pathological structure.
- `GENE_PROTEIN_CHEMICAL/GENE` and `/PROTEIN`: distinguish a gene from its
  protein product using the local context. Do not type a disease as pathology.
- `DRUG/DRUG`: a named drug or radiotracer compound. Use `DRUG/DRUG_CLASS` for
  a pharmacologic class.
- `ANATOMY_CELL/ANATOMICAL_STRUCTURE`: a specific anatomical structure or
  region. Do not invent a generic `brain structure` mention that is not present.
- `DIAGNOSTIC_ASSESSMENT/DIAGNOSTIC_TEST`: a diagnostic procedure or test.
- `DIAGNOSTIC_ASSESSMENT/CLINICAL_ASSESSMENT`: a named clinical instrument or
  assessment.
- `DIAGNOSTIC_ASSESSMENT/QUALITY_MEASURE`: a named quality or bias scale.

Only fine labels listed beneath the chosen broad type in
`concept_taxonomy.json` are valid. `EXTERNAL_ONTOLOGY_CONCEPT_PENDING` is a
registry-maintenance placeholder and is never a valid final annotation type.

## Concept IDs and provenance

- Reuse a registry or ontology concept ID only when the mention is an exact
  semantic match for that concept. Related concepts do not share an ID.
- Use `UNRESOLVED` when the supplied evidence cannot establish an exact ID. Do
  not guess an external ontology identifier.
- Set `source` to `accepted_suggestion` only when the suggestion is unchanged,
  `modified_suggestion` when its boundary or labels are corrected, and
  `added_missed` for entities absent from the suggestions.

These annotations remain non-expert silver labels. Model agreement increases
confidence but does not turn them into biomedical-expert gold data.

## Calibrated decisions from the Batch 1 pilot

These are general annotation rules learned from the independently reviewed
pilot. Apply the principle to equivalent unseen text; do not treat the examples
as a closed vocabulary.

- Prefer the complete named disease or disorder. Do not also retain an inner
  substring when it is only part of that longer concept, such as `dementia`
  inside `vascular dementia` or `Alzheimer type` inside `dementia of the
  Alzheimer type`.
- Keep a nested mention only when it independently denotes a second concept.
  For example, a separately stated protein can coexist with a disease mention,
  but `Assessment` inside a named scale is not a second entity.
- `cognitive impairment`, `mild cognitive impairment`, and contextual
  abbreviations such as MCI, ADCI, or SVCI are
  `SIGN_SYMPTOM/IMPAIRMENT`, not intact cognitive functions.
- Use `BIOMARKER_PATHOLOGY/PATHOLOGICAL_PROCESS` for abnormal biological or
  tissue changes such as atrophy, cortical thinning, ischemia, and neuronal
  loss. Use `/BIOMARKER` when the text names a measured indicator, such as
  cortical thickness. Use `/PATHOLOGICAL_STRUCTURE` for deposits, lesions, or
  imaging-visible abnormalities such as plaques and white-matter
  hyperintensities.
- Standalone PET, MRI, EEG, and their expanded forms are
  `DIAGNOSTIC_ASSESSMENT/DIAGNOSTIC_TEST`. Do not extract them from a dataset or
  corpus title unless the modality itself is independently mentioned.
- Named instruments and neuropsychological tests are
  `DIAGNOSTIC_ASSESSMENT/CLINICAL_ASSESSMENT`; named study-quality scales are
  `/QUALITY_MEASURE`. Retain the complete scale name and treat a separately
  written parenthetical acronym as its own mention.
- Use `GENE_PROTEIN_CHEMICAL/GENE` for APOE in genotype, allele, or carrier
  contexts. Use `/PROTEIN` only when the protein product is meant.
- Annotate the complete radiotracer compound as `DRUG/DRUG`; use `/DRUG_CLASS`
  for an explicit tracer class. Do not keep a bare isotope prefix or an
  oversized descriptive phrase around the compound.
- Include the anatomical head noun when needed for a complete span, such as
  `medial parietal areas`, rather than the adjective phrase alone.
- Named study designs such as cohort studies, systematic reviews, and
  meta-analyses are `RESEARCH_CONCEPT/RESEARCH_STUDY`. Preserve qualifiers that
  change the design, such as `non-prospective`.
- Named organizations and institutions are eligible
  `PERSON_ROLE_OR_ORGANIZATION/ORGANIZATION` mentions.
- Do not label bare generic words such as `brain`, `biomarkers`, `risk factor`,
  `therapeutics`, `interventions`, or `preventive strategies` without a more
  specific named concept in the span.
