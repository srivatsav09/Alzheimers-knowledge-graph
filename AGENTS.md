# Notes for coding agents

This folder is a biomedical information-extraction pipeline: papers → NER → PURE-style
relations → linking → RDF knowledge graph.

- **Building or retraining for a new disease:** follow [NEW_DISEASE_GUIDE.md](NEW_DISEASE_GUIDE.md).
  Always start with `python new_disease_pipeline.py check <config>`. It detects whether the papers
  are Docling JSON or Markdown, so don't decide the format yourself.
- **Why it is designed this way:** [PIPELINE_OVERVIEW.md](PIPELINE_OVERVIEW.md).
- **Per-script details:** [SCRIPTS.md](SCRIPTS.md).

Hard rules:
1. Never tune on, or repeatedly score, a test split.
2. Don't change `relation_schema.json` or the broad types in `concept_taxonomy.json`; they are shared by all disease graphs.
3. GPT / Claude reference reviews are done by a person in separate chats. Prepare the packets and wait.
4. Reference labels are "dual-LLM adjudicated silver", not gold.
5. Run `python -m unittest discover -p "test_*.py"` after code changes.
