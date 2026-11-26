# Alzheimer's knowledge graph — release v0 (PMC input-year 2021)

Machine-extracted. Read "Quality" before building on it.

## Files
| File | What it is |
|---|---|
| `alzheimers_kg.ttl` (`.gz`) | The graph in Turtle. RDF tools (rdflib, Jena, GraphDB) can load the `.gz` directly. |
| `alzheimers_kg.facts.csv` (`.gz`) | One row per distinct fact (subject, predicate, object), sorted by number of supporting papers. Best place to start looking. |
| `alzheimers_kg.summary.json` | Counts for this release. |
| `relation_predictions.jsonl` | Per-paragraph model output (entities + relations + scores). The TTL is built from this. |
| `ner_predictions.jsonl`, `paragraphs.jsonl` | Earlier pipeline stages. |

## Corpus
PMC Alzheimer's papers returned by the **2021 input query** (the query year, not necessarily the
publication year). Of 4,798 papers, the 10 used to train the models were excluded; 4,785 papers
have at least one extracted entity in the graph.

## How it was made
Docling paragraphs → **NER student** (fine-tuned PubMedBERT, threshold 0.8) → **relation student**
(fine-tuned PubMedBERT, PURE-style typed entity markers, threshold 0.4) → entity linking → TTL.
Entity linking uses PubTator3 annotations of the same papers as a dictionary, so "AD", "Alzheimer's
disease" and "alzheimer 's disease" all become MeSH D000544. See `PIPELINE_OVERVIEW.md` for why each step
was designed this way.

## Graph structure
Namespace `ado:` = `https://ai-lab.iu.edu/spacy-graph/alzheimers/ontology#`

- `skos:Concept`: an entity concept. `ado:semanticType` (e.g. `ado:DISEASE_DISORDER`),
  `ado:linkingMethod` = `pubtator_dictionary` (has `ado:databaseId` and `skos:exactMatch` to MeSH or
  NCBI Gene), `registry_exact` (a curated project concept) or `surface_string` (unlinked; spelling
  variants merged).
- `ado:Mention`: one recognised text span, with `ado:text`, offsets, `ado:inParagraph`,
  `dcterms:isPartOf` (paper), `ado:nerScore`, and `ado:denotes` (the concept).
- `ado:RelationStatement` (an `rdf:Statement`): one relation extracted from one sentence, with
  `rdf:subject`/`rdf:predicate`/`rdf:object` (concepts), `ado:subjectMention`/`ado:objectMention`,
  `ado:evidence` (the sentence), `dcterms:isPartOf` (paper), `ado:confidence`, and
  `ado:confidenceTier` (`high` if ≥ 0.7).
- `ado:AggregatedRelation`: all statements with the same subject, predicate and object, with
  `ado:supportDocuments`, `ado:supportStatements`, `ado:maxConfidence`, `ado:meanConfidence`
  and `ado:supportedBy` (the statements).
- **Plain edges** `concept ado:<predicate> concept` exist **only for facts supported by ≥ 2 papers**.
- `ado:Document`: `ado:mentionsConcept` lists every concept mentioned in a paper.

Predicates: causes, contributes_to, increases_risk_of, decreases_risk_of, treats, has_phenotype,
biomarker_for, used_to_diagnose, interacts_with, located_in, associated_with (definitions are in the
TTL as `rdfs:comment`). `measures`, `increases` and `decreases` are not extracted in v0.

## Quality (please read)
- **About 57% of statements are correct**: an independent LLM judge checked 200 random statements
  against their evidence sentences. Confidence helps: **77% are correct at confidence ≥ 0.9** and
  about 40% below 0.8. Filter on `ado:confidence` (≥ 0.8 or ≥ 0.9) if you need precision.
- **Treat single-paper statements as candidates.** Facts supported by several papers are more reliable.
- Weakest predicates: causes, used_to_diagnose, interacts_with, has_phenotype, located_in (often too
  specific). The most reliable are associated_with, biomarker_for, contributes_to and treats.
- Entities: NER test F1 74.1. Symptoms are often typed as diseases.
- Linking: 37% of mentions have a MeSH or NCBI Gene ID (diseases 91%). Anatomy, tests and many
  protein names (e.g. "Aβ") are not linked yet. A few pathology terms were linked to wrong
  disease IDs (e.g. "Psychological Distress").
- Certainty is not recorded: about 14% of statements are hedged ("may contribute"). Negation is
  rare (~1%). Check `ado:evidence` when it matters.

## Planned for v1
Higher relation threshold, better relation training labels, certainty labels, linking fixes and
SapBERT linking for the remaining types, and evaluation against expert benchmarks (see
`PIPELINE_OVERVIEW.md`, sections 5–6).
