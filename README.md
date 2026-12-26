# Alzheimer's Knowledge Graph

A pipeline that reads open-access Alzheimer's disease papers and builds a **knowledge graph in which every fact
links back to its evidence sentence**. Large language models create the training labels, and two compact
PubMedBERT models fine-tuned on those labels do the extraction at corpus scale.

**Live site:** https://srivatsav09.github.io/Alzheimers-knowledge-graph/ ·
[Fact explorer](https://srivatsav09.github.io/Alzheimers-knowledge-graph/facts.html) ·
[Ontology](https://srivatsav09.github.io/Alzheimers-knowledge-graph/ontology.html)

```
PMC papers ─► Markdown ─► entity model ─► relation model ─► concept linking ─► RDF + OWL ─► SPARQL / Cypher
              (Docling)   PubMedBERT,     PURE-style,       PubTator 3.0,      provenance   Oxigraph, Neo4j,
                          14 types        11 predicates     MeSH, NCBI Gene    per fact     ArcadeDB
                ▲               ▲
       GLiNER-BioMed labels   Qwen2.5-32B labels (vLLM)
```

## Results

| | |
|---|---|
| Corpus | 4,783 papers, 207K paragraphs |
| Graph | 304K facts; 21.6K are supported by 2+ papers |
| Entity F1 (held-out papers) | **74.1** (the GLiNER-BioMed teacher scores 71.5 on dev) |
| Zero-shot NCBI-disease F1 | **0.72** (GPT-4: 0.58) |
| Relation F1 | 0.42 with reference entities, 0.32 end to end (Qwen teacher 0.39; spaCy rules 0.06) |
| Judged precision of graph statements | 61% for random statements, 73% at confidence ≥ 0.9 |
| Agreement with CTD | 69% of gene–disease facts with 5+ papers (random pairs: 45%) |
| Cypher vs SPARQL | 2–12× faster on graph traversal |

There were no expert annotations. The reference data is **dual-LLM adjudicated silver**: GPT and Claude labeled
the same paragraphs independently, and written rules settled their disagreements. The split is by paper.
GPT and Claude themselves agree at only 0.54 relation F1, which caps what the relation scores can show.

## Repository layout

| Path | What it is |
|---|---|
| `PIPELINE_OVERVIEW.md` | Start here: every stage, why it was designed that way, and the results |
| `SCRIPTS.md` | Command reference for each script |
| `NEW_DISEASE_GUIDE.md`, `new_disease_pipeline.py`, `disease_configs/` | Running the pipeline for another disease |
| `relation_schema.json`, `concept_taxonomy.json` | The 11 predicates and the 14 entity types with 68 subtypes |
| `ado_ontology.ttl`, `build_ado_ontology.py` | OWL ontology with provenance classes and Biolink alignment |
| `train_*.py`, `run_*.py`, `*.slurm` | Training and inference scripts, with Slurm jobs for IU's Quartz cluster (H100) |
| `relations_to_ttl.py`, `kg_to_cypher.py`, `load_kg_oxigraph.py` | Building the graph and exporting it |
| `audit/` | Small result files: audit samples, benchmarks, CTD checks |
| `docs/` | The GitHub Pages site; `build_site_data.py` makes `docs/data/facts.json` |
| `test_pipeline.py` | Unit tests: `python -m unittest discover -p "test_*.py"` |

## What is not included

The paper corpus, the generated training data, the model weights and the full graph files are not in this
repository: they are too large, and the papers have their own licenses. The site's fact explorer contains the
21.6K facts supported by at least two papers.

## Built with

Python, PyTorch, Hugging Face Transformers, PubMedBERT, GLiNER-BioMed, Qwen2.5-32B with vLLM, spaCy, scikit-learn,
PubTator 3.0, rdflib, RDF/OWL/SKOS, Oxigraph, Neo4j, ArcadeDB and Slurm.

This began as a project for a graduate course at Indiana University Bloomington.

## License

MIT, see [LICENSE](LICENSE).
