"""All tests for the concept pipeline. Run: python -m unittest test_pipeline.py"""
from __future__ import annotations
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import json
import sys
import tempfile
import unittest
from pathlib import Path
import spacy
from spacy.tokens import DocBin
HERE = Path(__file__).resolve().parent
from annotate_concepts import (  # noqa: E402
    ConceptAnnotator,
    extract_docling_text,
    extract_markdown_text,
    load_candidate_docs,
)
from chunk_gliner_model_data import base_windows, chunk_record
import argparse
from build_concept_registry import DEFAULT_BASE_URI, build_registry  # noqa: E402
import csv
from collections import Counter
from build_exhaustive_ner_dataset import (
    SplitPlan,
    apply_dataset_corrections,
    choose_document_split,
    document_statistics,
    load_paragraphs,
    load_taxonomy,
)
from run_gliner_zero_shot import predict_text, word_chunks
from materialize_paragraph_adjudication import materialize
from evaluate_ner_predictions import evaluate
from export_ner_model_formats import (
    build_biomedical_tokenizer,
    configure_biomedical_tokenizer,
    ensure_extensions,
    export_split,
)
from apply_paragraph_policy_adjudication import apply_policy, write_csv  # noqa: E402
from compare_paragraph_reviews import compare_paragraph  # noqa: E402
from sample_paragraphs_for_exhaustive_review import (  # noqa: E402
    paragraph_segments,
    relative_candidate,
    review_prompt,
    select_paragraphs,
)
from validate_paragraph_review import parse_entities  # noqa: E402
from paragraph_sources import (
    clean_markdown_inline,
    detect_file_format,
    markdown_paragraphs,
    read_paragraphs,
    scan_folder,
)
from prepare_remaining_paragraph_review_packets import prepare_packets
from prepare_pubmedbert_student_data import normalize_teacher_record
from pubmedbert_label_span_model import (
    TokenWindow,
    build_training_candidates,
    char_entity_to_token_span,
    enumerate_spans,
)
from train_relation_student import NO_RELATION, build_examples, decode, gold_relations, mark_sentence, score
SCHEMA = json.loads(Path(__file__).with_name("relation_schema.json").read_text(encoding="utf-8"))
from run_relation_teacher import extract_json, validate_relations
from sample_for_review import exclude_documents, select_candidates  # noqa: E402


# ======================================================================
# From test_candidate_annotator.py
# ======================================================================



def concept(
    concept_id: str,
    preferred_term: str,
    broad_type: str,
    fine_type: str,
    synonyms: list[str] | None = None,
    acronyms: list[str] | None = None,
) -> dict:
    return {
        "concept_id": concept_id,
        "preferred_term": preferred_term,
        "synonyms": synonyms or [],
        "acronyms": acronyms or [],
        "broad_type": broad_type,
        "fine_type": fine_type,
        "ontology_mapping": {"status": "reviewed"},
        "review": {"status": "approved", "reasons": []},
    }


class CandidateAnnotatorTest(unittest.TestCase):
    def setUp(self) -> None:
        self.registry = {
            "concepts": [
                concept(
                    "https://example.org/alzheimers",
                    "Alzheimer's disease",
                    "DISEASE_DISORDER",
                    "DISEASE",
                    acronyms=["AD"],
                ),
                concept(
                    "https://example.org/early-onset",
                    "early-onset Alzheimer's disease",
                    "DISEASE_DISORDER",
                    "DISEASE_TYPE",
                ),
                concept(
                    "https://example.org/mmse",
                    "Mini-Mental State Examination",
                    "DIAGNOSTIC_ASSESSMENT",
                    "CLINICAL_ASSESSMENT",
                    acronyms=["MMSE"],
                ),
                concept(
                    "https://example.org/will",
                    "will",
                    "ADMINISTRATIVE_LEGAL",
                    "LEGAL_DOCUMENT",
                ),
            ]
        }

    def test_nested_mentions_are_preserved(self) -> None:
        doc = ConceptAnnotator(self.registry).annotate(
            "Early-onset Alzheimer's disease was assessed with MMSE."
        )
        spans = list(doc.spans["concepts"])
        texts = [span.text.casefold() for span in spans]
        self.assertIn("early-onset alzheimer's disease", texts)
        self.assertIn("alzheimer's disease", texts)
        outer = next(span for span in spans if span.kb_id_.endswith("early-onset"))
        inner = next(span for span in spans if span.kb_id_.endswith("alzheimers"))
        self.assertLessEqual(outer.start, inner.start)
        self.assertGreaterEqual(outer.end, inner.end)

    def test_long_acronyms_are_case_sensitive(self) -> None:
        doc = ConceptAnnotator(self.registry).annotate("MMSE differed from mmse.")
        matches = [span.text for span in doc.spans["concepts"] if span.kb_id_.endswith("mmse")]
        self.assertEqual(matches, ["MMSE"])

    def test_short_acronyms_are_excluded_by_default(self) -> None:
        doc = ConceptAnnotator(self.registry).annotate("AD was reported.")
        self.assertEqual(list(doc.spans["concepts"]), [])

    def test_short_acronyms_can_be_enabled_explicitly(self) -> None:
        doc = ConceptAnnotator(self.registry, include_short_acronyms=True).annotate(
            "AD was reported."
        )
        self.assertEqual([span.text for span in doc.spans["concepts"]], ["AD"])

    def test_single_token_stopword_term_is_excluded_by_default(self) -> None:
        annotator = ConceptAnnotator(self.registry)
        doc = annotator.annotate("The intervention will continue.")
        self.assertNotIn("will", [span.text.casefold() for span in doc.spans["concepts"]])
        self.assertTrue(any(item["term"] == "will" for item in annotator.skipped_stopword_terms))

    def test_stopword_term_can_be_enabled_explicitly(self) -> None:
        doc = ConceptAnnotator(self.registry, include_stopword_terms=True).annotate(
            "The legal will was signed."
        )
        self.assertIn("will", [span.text.casefold() for span in doc.spans["concepts"]])

    def test_docbin_round_trip_preserves_nested_spans_and_metadata(self) -> None:
        doc = ConceptAnnotator(self.registry).annotate(
            "Early-onset Alzheimer's disease was assessed with MMSE."
        )
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "candidate.spacy"
            doc_bin = DocBin(store_user_data=True)
            doc_bin.add(doc)
            doc_bin.to_disk(path)
            loaded = load_candidate_docs(path, spacy.blank("en").vocab)
        spans = list(loaded[0].spans["concepts"])
        self.assertGreaterEqual(len(spans), 3)
        self.assertTrue(all(span._.fine_type for span in spans))
        self.assertTrue(all(span.kb_id_.startswith("https://") for span in spans))

    def test_docling_extraction_drops_furniture_and_references(self) -> None:
        payload = {
            "schema_name": "DoclingDocument",
            "version": "1",
            "texts": [
                {"text": "Running header", "content_layer": "furniture", "label": "page_header"},
                {"text": "Methods", "content_layer": "body", "label": "section_header"},
                {"text": "Useful body.", "content_layer": "body", "label": "text"},
                {"text": "References", "content_layer": "body", "label": "section_header"},
                {"text": "Citation noise.", "content_layer": "body", "label": "text"},
            ],
        }
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "sample.json"
            path.write_text(json.dumps(payload), encoding="utf-8")
            text, metadata = extract_docling_text(path)
        self.assertIn("Useful body.", text)
        self.assertNotIn("Running header", text)
        self.assertNotIn("Citation noise", text)
        self.assertEqual(metadata["format"], "docling_json")

    def test_markdown_extraction_drops_reference_section(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "sample.md"
            path.write_text("# Study\nUseful body.\n## References\nCitation noise.\n", encoding="utf-8")
            text, metadata = extract_markdown_text(path)
        self.assertIn("Useful body.", text)
        self.assertNotIn("Citation noise", text)
        self.assertEqual(metadata["format"], "markdown")


# ======================================================================
# From test_chunk_gliner_model_data.py
# ======================================================================

class ChunkGlinerModelDataTests(unittest.TestCase):
    def test_short_record_is_unchanged(self):
        record = {
            "tokenized_text": ["amyloid", "beta"],
            "ner": [[0, 1, "protein"]],
        }
        chunks, recovery_count = chunk_record(
            record, max_tokens=6, overlap_tokens=2
        )
        self.assertEqual(chunks, [record])
        self.assertEqual(recovery_count, 0)

    def test_crossing_entity_gets_recovery_window(self):
        record = {
            "tokenized_text": [str(index) for index in range(12)],
            "ner": [[3, 6, "disease"]],
        }
        self.assertEqual(base_windows(12, 6, 2), [(0, 6), (4, 10), (8, 12)])
        chunks, recovery_count = chunk_record(
            record, max_tokens=6, overlap_tokens=2
        )
        self.assertEqual(recovery_count, 1)
        represented = [
            entity
            for chunk in chunks
            for entity in chunk["ner"]
            if entity[2] == "disease"
        ]
        self.assertTrue(represented)
        self.assertTrue(all(len(chunk["tokenized_text"]) <= 6 for chunk in chunks))

    def test_overlap_can_repeat_entity_without_losing_it(self):
        record = {
            "tokenized_text": [str(index) for index in range(10)],
            "ner": [[4, 4, "gene"]],
        }
        chunks, recovery_count = chunk_record(
            record, max_tokens=6, overlap_tokens=2
        )
        self.assertEqual(recovery_count, 0)
        self.assertEqual(sum(len(chunk["ner"]) for chunk in chunks), 2)


# ======================================================================
# From test_concept_pipeline.py
# ======================================================================

REPOSITORY = HERE.parents[2]




class ConceptPipelineTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        if not (REPOSITORY / "code" / "NER" / "Alzheimers.json").exists():
            raise unittest.SkipTest("glossary code/NER/Alzheimers.json not available (it lives in the course repository)")
        cls.registry = build_registry(
            argparse.Namespace(
                glossary=REPOSITORY / "code" / "NER" / "Alzheimers.json",
                taxonomy=HERE / "concept_taxonomy.json",
                ontology_ttl=[
                    REPOSITORY / "med_rag" / "data" / "ontology" / "alzheimers.ttl"
                ],
                base_uri=DEFAULT_BASE_URI,
            )
        )
        cls.concepts = cls.registry["concepts"]

    def test_every_concept_has_a_unique_uri(self) -> None:
        identifiers = [concept["concept_id"] for concept in self.concepts]
        self.assertEqual(len(identifiers), len(set(identifiers)))
        self.assertTrue(all(identifier.startswith(("http://", "https://")) for identifier in identifiers))

    def test_biomedical_ontology_categories_are_imported(self) -> None:
        broad_types = {concept["broad_type"] for concept in self.concepts}
        self.assertIn("DRUG", broad_types)
        self.assertIn("GENE_PROTEIN_CHEMICAL", broad_types)
        self.assertIn("BIOMARKER_PATHOLOGY", broad_types)
        self.assertIn("RISK_FACTOR", broad_types)

    def test_expected_drug_is_linked_to_local_ontology(self) -> None:
        donepezil = next(
            concept
            for concept in self.concepts
            if concept["preferred_term"].casefold() == "donepezil"
        )
        self.assertEqual(donepezil["broad_type"], "DRUG")
        self.assertEqual(donepezil["fine_type"], "DRUG")
        self.assertEqual(donepezil["ontology_mapping"]["status"], "reviewed")
        self.assertTrue(donepezil["concept_id"].endswith("#Donepezil"))

    def test_provenance_distinguishes_glossary_and_ontology(self) -> None:
        kinds = {concept["provenance"]["source_kind"] for concept in self.concepts}
        self.assertEqual(kinds, {"glossary", "ontology"})

    def test_generated_registry_matches_declared_taxonomy(self) -> None:
        taxonomy = json.loads((HERE / "concept_taxonomy.json").read_text(encoding="utf-8"))
        allowed = set(taxonomy["broad_types"])
        used = {concept["broad_type"] for concept in self.concepts}
        self.assertLessEqual(used, allowed)


# ======================================================================
# From test_exhaustive_ner_dataset.py
# ======================================================================

class ExhaustiveNerDatasetTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)
        self.taxonomy = self.root / "taxonomy.json"
        self.taxonomy.write_text(
            json.dumps(
                {
                    "schema_version": "test",
                    "broad_types": {
                        "DISEASE_DISORDER": {"fine_labels": ["DISEASE"]},
                        "ANATOMY_CELL": {"fine_labels": ["ANATOMICAL_STRUCTURE"]},
                    },
                }
            ),
            encoding="utf-8",
        )

    def tearDown(self):
        self.temporary.cleanup()

    def write_review(self, rows):
        path = self.root / "batch" / "final" / "final_adjudicated_review.csv"
        path.parent.mkdir(parents=True)
        fieldnames = [
            "paragraph_id",
            "document_id",
            "source_path",
            "paragraph_start_char",
            "paragraph_end_char",
            "paragraph_text",
            "review_status",
            "reviewed_entities_json",
            "reviewer",
            "review_notes",
        ]
        with path.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows)
        return path

    def test_loads_nested_and_zero_entity_paragraphs(self):
        text = "vascular dementia"
        nested = [
            {
                "text": text,
                "start_char": 0,
                "end_char": len(text),
                "broad_type": "DISEASE_DISORDER",
                "fine_type": "DISEASE",
                "concept_id": "DOID:8725",
                "source": "accepted_suggestion",
            },
            {
                "text": "dementia",
                "start_char": 9,
                "end_char": 17,
                "broad_type": "DISEASE_DISORDER",
                "fine_type": "DISEASE",
                "concept_id": "LOCAL:dementia",
                "source": "added_missed",
            },
        ]
        review = self.write_review(
            [
                {
                    "paragraph_id": "p1",
                    "document_id": "PMC1",
                    "source_path": "PMC1.json",
                    "paragraph_start_char": 100,
                    "paragraph_end_char": 117,
                    "paragraph_text": text,
                    "review_status": "complete",
                    "reviewed_entities_json": json.dumps(nested),
                    "reviewer": "two reviewers",
                    "review_notes": "",
                },
                {
                    "paragraph_id": "p2",
                    "document_id": "PMC2",
                    "source_path": "PMC2.json",
                    "paragraph_start_char": 0,
                    "paragraph_end_char": 16,
                    "paragraph_text": "No entities here",
                    "review_status": "complete",
                    "reviewed_entities_json": "[]",
                    "reviewer": "two reviewers",
                    "review_notes": "",
                },
            ]
        )
        allowed, _ = load_taxonomy(self.taxonomy)
        paragraphs = load_paragraphs(
            [review],
            disease_id="alzheimers",
            dataset_version="test-v1",
            allowed_types=allowed,
        )
        self.assertEqual(len(paragraphs), 2)
        self.assertEqual(len(paragraphs[0]["entities"]), 2)
        self.assertEqual(paragraphs[0]["entities"][1]["absolute_start_char"], 109)
        self.assertEqual(paragraphs[1]["entities"], [])

        corrections = self.root / "corrections.json"
        corrections.write_text(
            json.dumps(
                {
                    "corrections": [
                        {
                            "action": "drop",
                            "paragraph_id": "p1",
                            "document_id": "PMC1",
                            "text": "dementia",
                            "start_char": 9,
                            "end_char": 17,
                            "reason": "test correction",
                        },
                        {
                            "action": "replace",
                            "paragraph_id": "p1",
                            "document_id": "PMC1",
                            "text": "vascular dementia",
                            "start_char": 0,
                            "end_char": 17,
                            "replacement_text": "vascular dementia",
                            "replacement_start_char": 0,
                            "replacement_end_char": 17,
                            "replacement_broad_type": "DISEASE_DISORDER",
                            "replacement_fine_type": "DISEASE",
                            "replacement_concept_id": "LOCAL:revised",
                            "reason": "test replacement",
                        }
                    ]
                }
            ),
            encoding="utf-8",
        )
        applied = apply_dataset_corrections(paragraphs, corrections, allowed)
        self.assertEqual(len(applied), 2)
        self.assertEqual([item["text"] for item in paragraphs[0]["entities"]], [text])
        self.assertEqual(paragraphs[0]["entities"][0]["concept_id"], "LOCAL:revised")

    def test_split_is_document_disjoint_and_deterministic(self):
        paragraphs = []
        for index in range(6):
            paragraphs.append(
                {
                    "document_id": f"PMC{index}",
                    "entities": [
                        {"broad_type": "DISEASE_DISORDER"},
                        *(
                            [{"broad_type": "ANATOMY_CELL"}]
                            if index % 2 == 0
                            else []
                        ),
                    ],
                }
            )
        stats = document_statistics(paragraphs)
        plan = SplitPlan(train=4, dev=1, test=1)
        first, _ = choose_document_split(stats, plan=plan, seed=7, iterations=100)
        second, _ = choose_document_split(stats, plan=plan, seed=7, iterations=100)
        self.assertEqual(first, second)
        self.assertEqual(Counter(first.values()), Counter({"train": 4, "dev": 1, "test": 1}))
        self.assertEqual(set(first), set(stats))


# ======================================================================
# From test_gliner_zero_shot.py
# ======================================================================

class FakeModel:
    def predict_entities(self, text, labels, **kwargs):
        target = "target"
        start = text.find(target)
        if start < 0:
            return []
        return [
            {
                "start": start,
                "end": start + len(target),
                "text": target,
                "label": labels[0],
                "score": 0.9,
            }
        ]


class GlinerChunkingTests(unittest.TestCase):
    def test_short_text_is_one_chunk(self) -> None:
        self.assertEqual(word_chunks("one two three", 4, 1), [(0, 13)])

    def test_overlapping_chunks_merge_duplicate_global_span(self) -> None:
        text = "zero one two target four five six seven"
        predictions, chunk_count = predict_text(
            FakeModel(),
            text=text,
            prompt_labels=["biological target"],
            prompt_to_broad={"biological target": "GENE_PROTEIN_CHEMICAL"},
            threshold=0.1,
            chunk_words=5,
            chunk_overlap_words=3,
        )
        self.assertGreater(chunk_count, 1)
        self.assertEqual(len(predictions), 1)
        self.assertEqual(predictions[0]["text"], "target")
        self.assertEqual(text[predictions[0]["start_char"] : predictions[0]["end_char"]], "target")


# ======================================================================
# From test_materialize_paragraph_adjudication.py
# ======================================================================

class MaterializeParagraphAdjudicationTests(unittest.TestCase):
    def setUp(self):
        self.original = [{
            "paragraph_id": "p1", "document_id": "d1",
            "paragraph_text": "Alzheimer disease", "review_status": "",
            "reviewed_entities_json": "", "reviewer": "", "review_notes": "",
        }]

    def entity(self):
        return {
            "paragraph_id": "p1", "document_id": "d1",
            "entity_text": "Alzheimer disease", "start_char": "0", "end_char": "17",
            "broad_type": "DISEASE_DISORDER", "fine_type": "DISEASE",
            "concept_id": "TEST:1", "source": "accepted_suggestion",
            "resolution_method": "test", "policy_rule_id": "", "rationale": "test",
        }

    def test_materializes_exact_entity(self):
        rows, entities = materialize(self.original, [self.entity()])
        self.assertEqual(rows[0]["review_status"], "complete")
        self.assertEqual(len(entities), 1)
        self.assertIn('"text":"Alzheimer disease"', rows[0]["reviewed_entities_json"])

    def test_rejects_offset_mismatch(self):
        entity = self.entity()
        entity["start_char"] = "1"
        with self.assertRaisesRegex(ValueError, "text/offset mismatch"):
            materialize(self.original, [entity])


# ======================================================================
# From test_ner_evaluator.py
# ======================================================================

class NerEvaluatorTests(unittest.TestCase):
    def test_exact_boundary_type_and_nested_metrics(self) -> None:
        gold = [
            {
                "document_id": "PMC1",
                "paragraph_id": "p1",
                "text": "amyloid beta plaque",
                "entities": [
                    {"start_char": 0, "end_char": 19, "broad_type": "PATH", "source": "added"},
                    {"start_char": 0, "end_char": 12, "broad_type": "PROTEIN", "source": "accepted"},
                ],
            }
        ]
        predictions = [
            {
                "document_id": "PMC1",
                "paragraph_id": "p1",
                "predictions": [
                    {"start_char": 0, "end_char": 19, "broad_type": "PATH"},
                    {"start_char": 0, "end_char": 12, "broad_type": "WRONG"},
                ],
            }
        ]
        report = evaluate(gold, predictions)
        self.assertAlmostEqual(report["exact_span_and_type"]["f1"], 0.5)
        self.assertEqual(report["exact_boundary_only"]["f1"], 1.0)
        self.assertAlmostEqual(report["nested_span_and_type"]["f1"], 0.5)
        self.assertEqual(
            report["gold_recall_by_annotation_source"]["accepted"]["recall"], 0.0
        )

    def test_requires_one_prediction_record_per_gold_paragraph(self) -> None:
        gold = [{"document_id": "PMC1", "paragraph_id": "p1", "text": "x", "entities": []}]
        with self.assertRaisesRegex(ValueError, "omit"):
            evaluate(gold, [])


# ======================================================================
# From test_ner_model_format_export.py
# ======================================================================

class NerModelFormatExportTests(unittest.TestCase):
    def test_tokenizer_builds_before_nlp_tokenizer_assignment(self):
        nlp = spacy.blank("en")
        del nlp.tokenizer
        tokenizer = build_biomedical_tokenizer(nlp)
        self.assertEqual(
            [token.text for token in tokenizer("protein A.")],
            ["protein", "A", "."],
        )

    def test_biomedical_tokenizer_splits_mojibake_suffix(self):
        nlp = spacy.blank("en")
        configure_biomedical_tokenizer(nlp)
        tokens = [token.text for token in nlp.make_doc("deep WMHâ‰¥ 25mm")]
        self.assertEqual(tokens[1], "WMH")
        unicode_tokens = [token.text for token in nlp.make_doc("deep WMH\u2265 25mm")]
        self.assertEqual(unicode_tokens[1], "WMH")

    def test_exports_identical_nested_boundaries(self):
        ensure_extensions()
        nlp = spacy.blank("en")
        configure_biomedical_tokenizer(nlp)
        text = "vascular dementia"
        record = {
            "dataset_version": "test-v1",
            "disease_id": "alzheimers",
            "document_id": "PMC1",
            "paragraph_id": "p1",
            "source_path": "PMC1.json",
            "paragraph_start_char": 10,
            "text": text,
            "annotation_quality": "silver",
            "entities": [
                {
                    "text": text,
                    "start_char": 0,
                    "end_char": len(text),
                    "broad_type": "DISEASE_DISORDER",
                    "fine_type": "DISEASE",
                    "concept_id": "DOID:8725",
                    "source": "accepted_suggestion",
                },
                {
                    "text": "dementia",
                    "start_char": 9,
                    "end_char": 17,
                    "broad_type": "DISEASE_DISORDER",
                    "fine_type": "DISEASE",
                    "concept_id": "LOCAL:dementia",
                    "source": "added_missed",
                },
            ],
        }
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            for child in ("spacy", "gliner", "audit"):
                (root / child).mkdir()
            summary = export_split(
                split="train",
                records=[record],
                nlp=nlp,
                label_map={"DISEASE_DISORDER": "disease or disorder"},
                span_key="silver_concepts",
                spacy_dir=root / "spacy",
                gliner_dir=root / "gliner",
                audit_dir=root / "audit",
            )
            self.assertEqual(summary["entities"], 2)
            gliner = json.loads((root / "gliner" / "train.json").read_text())
            self.assertEqual(gliner[0]["tokenized_text"], ["vascular", "dementia"])
            self.assertEqual(
                gliner[0]["ner"],
                [[0, 1, "disease or disorder"], [1, 1, "disease or disorder"]],
            )
            vocab = spacy.blank("en").vocab
            docs = list(DocBin().from_disk(root / "spacy" / "train.spacy").get_docs(vocab))
            self.assertEqual([span.text for span in docs[0].spans["silver_concepts"]], [text, "dementia"])


# ======================================================================
# From test_paragraph_policy_adjudication.py
# ======================================================================



def row(**updates: str) -> dict[str, str]:
    base = {
        "paragraph_id": "p1",
        "document_id": "PMC1",
        "entity_text": "ADCI",
        "start_char": "0",
        "end_char": "4",
        "broad_type": "DISEASE_DISORDER",
        "comparison_status": "gpt_only",
        "gpt_fine_type": "DISORDER",
        "gpt_concept_id": "UNRESOLVED",
        "gpt_source": "added_missed",
        "claude_fine_type": "",
        "claude_concept_id": "",
        "claude_source": "",
        "context": "ADCI participants",
    }
    base.update(updates)
    return base


class ParagraphPolicyAdjudicationTest(unittest.TestCase):
    def policy_file(self, directory: str) -> Path:
        path = Path(directory) / "policy.json"
        path.write_text(
            json.dumps(
                {
                    "policy_name": "test",
                    "rules": [
                        {
                            "rule_id": "P1",
                            "surfaces": ["adci"],
                            "decision": "accept",
                            "broad_type": "SIGN_SYMPTOM",
                            "fine_type": "IMPAIRMENT",
                            "rationale": "impairment policy",
                        }
                    ],
                    "overrides": [],
                }
            ),
            encoding="utf-8",
        )
        return path

    def test_surface_policy_collapses_type_disagreement(self) -> None:
        rows = [
            row(),
            row(
                broad_type="SIGN_SYMPTOM",
                comparison_status="claude_only",
                gpt_fine_type="",
                gpt_concept_id="",
                gpt_source="",
                claude_fine_type="IMPAIRMENT",
                claude_concept_id="UNRESOLVED",
                claude_source="added_missed",
            ),
        ]
        with tempfile.TemporaryDirectory() as directory:
            _, accepted, remaining, summary = apply_policy(
                rows, self.policy_file(directory)
            )
        self.assertEqual(len(accepted), 1)
        self.assertFalse(remaining)
        self.assertEqual(accepted[0]["broad_type"], "SIGN_SYMPTOM")
        self.assertEqual(accepted[0]["fine_type"], "IMPAIRMENT")
        self.assertEqual(summary["rule_counts"], {"P1": 1})

    def test_unknown_surface_remains_for_context_review(self) -> None:
        rows = [row(entity_text="ambiguous term")]
        with tempfile.TemporaryDirectory() as directory:
            _, accepted, remaining, summary = apply_policy(
                rows, self.policy_file(directory)
            )
        self.assertFalse(accepted)
        self.assertEqual(len(remaining), 1)
        self.assertEqual(summary["training_readiness"], "not_ready")

    def test_multiple_policy_files_are_combined(self) -> None:
        rows = [
            row(),
            row(
                paragraph_id="p2",
                entity_text="depression",
                start_char="0",
                end_char="10",
                context="depression",
                broad_type="DISEASE_DISORDER",
                gpt_fine_type="MENTAL_DISORDER",
            ),
        ]
        with tempfile.TemporaryDirectory() as directory:
            first = self.policy_file(directory)
            second = Path(directory) / "policy2.json"
            second.write_text(
                json.dumps(
                    {
                        "policy_name": "test2",
                        "rules": [
                            {
                                "rule_id": "P2",
                                "surfaces": ["depression"],
                                "decision": "accept",
                                "broad_type": "DISEASE_DISORDER",
                                "fine_type": "MENTAL_DISORDER",
                                "rationale": "mental disorder policy",
                            }
                        ],
                        "overrides": [],
                    }
                ),
                encoding="utf-8",
            )
            _, accepted, remaining, summary = apply_policy(rows, [first, second])
        self.assertEqual(len(accepted), 2)
        self.assertFalse(remaining)
        self.assertEqual(summary["policy_name"], "test + test2")

    def test_explicit_override_can_modify_boundary(self) -> None:
        rows = [
            row(
                entity_text="medial parietal",
                start_char="0",
                end_char="15",
                context="medial parietal areas",
            )
        ]
        with tempfile.TemporaryDirectory() as directory:
            policy = self.policy_file(directory)
            content = json.loads(policy.read_text(encoding="utf-8"))
            content["overrides"] = [
                {
                    "paragraph_id": "p1",
                    "start_char": 0,
                    "end_char": 15,
                    "decision": "modify",
                    "rule_id": "O1",
                    "replacement_text": "medial parietal areas",
                    "replacement_start_char": 0,
                    "replacement_end_char": 21,
                    "broad_type": "ANATOMY_CELL",
                    "fine_type": "ANATOMICAL_STRUCTURE",
                    "concept_id": "UNRESOLVED",
                    "rationale": "complete boundary",
                }
            ]
            policy.write_text(json.dumps(content), encoding="utf-8")
            _, accepted, remaining, _ = apply_policy(rows, policy)
        self.assertFalse(remaining)
        self.assertEqual(accepted[0]["entity_text"], "medial parietal areas")
        self.assertEqual(accepted[0]["end_char"], 21)

    def test_empty_remaining_csv_keeps_header(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "remaining.csv"
            write_csv(path, [], fieldnames=["paragraph_id", "decision"])
            self.assertEqual(path.read_text(encoding="utf-8-sig"), "paragraph_id,decision\n")


# ======================================================================
# From test_paragraph_review_comparison.py
# ======================================================================



def entity(concept_id: str = "C1", fine_type: str = "DISEASE") -> dict[str, object]:
    return {
        "text": "Alzheimer disease",
        "start_char": 0,
        "end_char": 17,
        "broad_type": "DISEASE_DISORDER",
        "fine_type": fine_type,
        "concept_id": concept_id,
        "source": "accepted_suggestion",
    }


def review(items: list[dict[str, object]]) -> dict[str, str]:
    return {
        "review_status": "complete",
        "reviewed_entities_json": json.dumps(items),
    }


class ParagraphReviewComparisonTest(unittest.TestCase):
    def setUp(self) -> None:
        self.original = {
            "paragraph_id": "p1",
            "document_id": "PMC1",
            "sampling_stratum": "registry_candidates",
            "suggested_entity_count": "1",
            "paragraph_text": "Alzheimer disease",
        }

    def test_exact_entity_agreement(self) -> None:
        paragraph, rows = compare_paragraph(
            self.original, review([entity()]), review([entity()]), "a", "b"
        )
        self.assertTrue(paragraph["exact_entity_set_agreement"])
        self.assertEqual(rows[0]["comparison_status"], "exact_metadata_agreement")

    def test_metadata_conflict_is_separate_from_boundary_agreement(self) -> None:
        paragraph, rows = compare_paragraph(
            self.original,
            review([entity("C1")]),
            review([entity("C2")]),
            "a",
            "b",
        )
        self.assertEqual(paragraph["shared_boundary_type"], 1)
        self.assertEqual(paragraph["metadata_conflicts"], 1)
        self.assertEqual(rows[0]["comparison_status"], "metadata_conflict")

    def test_one_sided_entity_is_reported(self) -> None:
        paragraph, rows = compare_paragraph(
            self.original, review([entity()]), review([]), "a", "b"
        )
        self.assertEqual(paragraph["a_only"], 1)
        self.assertEqual(rows[0]["comparison_status"], "a_only")


# ======================================================================
# From test_paragraph_review_sampler.py
# ======================================================================



class ParagraphReviewSamplerTest(unittest.TestCase):
    def test_paragraph_segments_preserve_offsets(self) -> None:
        text = "  First paragraph.  \n\nSecond paragraph.\n\n"
        segments = paragraph_segments(text)
        self.assertEqual([item["text"] for item in segments], ["First paragraph.", "Second paragraph."])
        for item in segments:
            self.assertEqual(text[item["start_char"] : item["end_char"]], item["text"])

    def test_relative_candidate_offsets(self) -> None:
        candidate = {
            "text": "tau",
            "start_char": 110,
            "end_char": 113,
            "broad_type": "GENE_PROTEIN_CHEMICAL",
            "fine_type": "PROTEIN",
            "concept_id": "C1",
            "risk_flags": [],
        }
        result = relative_candidate(candidate, 100)
        self.assertEqual((result["start_char"], result["end_char"]), (10, 13))

    def test_selection_includes_candidate_free_review_units(self) -> None:
        pool = []
        for index in range(10):
            has_candidate = index < 8
            pool.append(
                {
                    "paragraph_id": str(index),
                    "document_id": f"D{index % 2}",
                    "paragraph_text": "x" * 500,
                    "paragraph_start_char": index * 10,
                    "suggested_entity_count": int(has_candidate),
                    "suggested_broad_types": ["DISEASE_DISORDER"] if has_candidate else [],
                    "paragraph_risk_score": float(index),
                    "sampling_stratum": (
                        "registry_candidates" if has_candidate else "registry_candidate_free"
                    ),
                }
            )
        selected = select_paragraphs(pool, 5, 0.2, 675, 5)
        self.assertEqual(len(selected), 5)
        self.assertEqual(
            sum(row["sampling_stratum"] == "registry_candidate_free" for row in selected),
            1,
        )

    def test_review_prompt_includes_fine_types_and_policy(self) -> None:
        prompt = review_prompt(
            {
                "broad_types": {
                    "DRUG": {
                        "description": "Named drugs.",
                        "fine_labels": ["DRUG", "DRUG_CLASS"],
                    }
                }
            }
        )
        self.assertIn("Allowed fine types: DRUG, DRUG_CLASS", prompt)
        self.assertIn("EXTERNAL_ONTOLOGY_CONCEPT_PENDING", prompt)
        self.assertIn("negated", prompt)
        self.assertIn("policy V2.1", prompt)
        self.assertIn("Cognitive impairment, MCI, ADCI, and SVCI", prompt)
        self.assertIn("Review this batch\nindependently", prompt)


# ======================================================================
# From test_paragraph_review_validation.py
# ======================================================================



class ParagraphReviewValidationTest(unittest.TestCase):
    def test_nested_entities_and_exact_offsets_are_valid(self) -> None:
        text = "familial Alzheimer disease"
        raw = (
            '[{"text":"familial Alzheimer disease","start_char":0,'
            '"end_char":26,"broad_type":"DISEASE_DISORDER",'
            '"fine_type":"DISEASE","concept_id":"C1",'
            '"source":"accepted_suggestion"},'
            '{"text":"Alzheimer disease","start_char":9,"end_char":26,'
            '"broad_type":"DISEASE_DISORDER","fine_type":"DISEASE",'
            '"concept_id":"C2","source":"added_missed"}]'
        )
        entities = parse_entities(
            raw, text, "p1", {"DISEASE_DISORDER": {"DISEASE"}}
        )
        self.assertEqual(len(entities), 2)

    def test_bad_offset_is_rejected(self) -> None:
        raw = (
            '[{"text":"tau","start_char":1,"end_char":4,'
            '"broad_type":"GENE_PROTEIN_CHEMICAL","fine_type":"PROTEIN",'
            '"concept_id":"C1","source":"accepted_suggestion"}]'
        )
        with self.assertRaisesRegex(ValueError, "text/offset mismatch"):
            parse_entities(
                raw,
                "tau protein",
                "p1",
                {"GENE_PROTEIN_CHEMICAL": {"PROTEIN"}},
            )

    def test_placeholder_fine_type_is_rejected(self) -> None:
        raw = (
            '[{"text":"Alzheimer disease","start_char":0,"end_char":17,'
            '"broad_type":"DISEASE_DISORDER",'
            '"fine_type":"EXTERNAL_ONTOLOGY_CONCEPT_PENDING",'
            '"concept_id":"C1","source":"modified_suggestion"}]'
        )
        with self.assertRaisesRegex(ValueError, "Invalid fine_type"):
            parse_entities(
                raw,
                "Alzheimer disease",
                "p1",
                {"DISEASE_DISORDER": {"DISEASE", "DISORDER"}},
            )


# ======================================================================
# From test_paragraph_sources.py
# ======================================================================

MARKDOWN = """# A study of tau

**Authors:** A. B.

## Introduction

Amyloid-beta accumulates in the **hippocampus** and is linked to
[Alzheimer disease](https://example.org) (AD &lt; 65).

<!-- image -->

Figure 1. Tau levels by group.

| marker | value |
|--------|-------|
| tau    | 3     |

- a bullet list item
- another item

## References

1. Smith J. Tau and amyloid. Nature. 2020.

Some text under references that must be skipped.
"""


def docling_payload(texts: list[dict]) -> dict:
    return {"schema_name": "DoclingDocument", "name": "PMC1", "texts": texts}


class MarkdownReaderTest(unittest.TestCase):
    def test_body_paragraphs_only(self):
        paragraphs = [text for _, _, text in markdown_paragraphs(MARKDOWN)]
        self.assertIn("Authors: A. B.", paragraphs)
        self.assertIn(
            "Amyloid-beta accumulates in the hippocampus and is linked to Alzheimer disease (AD < 65).",
            paragraphs,
        )
        joined = " ".join(paragraphs)
        for dropped in ("Figure 1", "marker", "bullet", "Smith", "under references", "A study of tau"):
            self.assertNotIn(dropped, joined)

    def test_numbered_reference_heading(self):
        text = "## 1. Intro\n\nBody text here.\n\n## 7. References\n\nRef text.\n"
        self.assertEqual([t for _, _, t in markdown_paragraphs(text)], ["Body text here."])

    def test_inline_cleanup_keeps_identifiers(self):
        self.assertEqual(clean_markdown_inline("APOE_e4 and *italic* and `code`"), "APOE_e4 and italic and code")

    def test_references_are_stable(self):
        first = [ref for ref, _, _ in markdown_paragraphs(MARKDOWN)]
        self.assertEqual(first, [ref for ref, _, _ in markdown_paragraphs(MARKDOWN)])


class DetectionTest(unittest.TestCase):
    def test_folder_detection(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "PMC1.json").write_text(json.dumps(docling_payload([])), encoding="utf-8")
            (root / "other.json").write_text(json.dumps({"a": 1}), encoding="utf-8")
            (root / "PMC2.md").write_text("Body.", encoding="utf-8")
            self.assertEqual(detect_file_format(root / "PMC1.json"), "docling")
            self.assertEqual(detect_file_format(root / "other.json"), "json_other")
            self.assertEqual(detect_file_format(root / "PMC2.md"), "markdown")
            report = scan_folder(root)
            self.assertEqual(report["recommended_input_format"], "docling")
            self.assertTrue(report["warnings"])

    def test_markdown_only_and_empty(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self.assertIsNone(scan_folder(root)["recommended_input_format"])
            (root / "PMC2.md").write_text("Body.", encoding="utf-8")
            self.assertEqual(scan_folder(root)["recommended_input_format"], "markdown")


class DoclingReaderTest(unittest.TestCase):
    def test_body_text_items(self):
        payload = docling_payload([
            {"self_ref": "#/texts/0", "label": "text", "text": "Body  text.", "content_layer": "body"},
            {"self_ref": "#/texts/1", "label": "text", "text": "Page header", "content_layer": "furniture"},
            {"self_ref": "#/texts/2", "label": "caption", "text": "Figure 1."},
        ])
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "PMC1.json"
            path.write_text(json.dumps(payload), encoding="utf-8")
            doc_id, paragraphs, _ = read_paragraphs(path, "docling", {"text"})
            self.assertEqual(doc_id, "PMC1")
            self.assertEqual(list(paragraphs), [("#/texts/0", "text", "Body text.")])

    def test_markdown_document_id_from_file_name(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "pmc42.md"
            path.write_text("Body.", encoding="utf-8")
            doc_id, paragraphs, _ = read_paragraphs(path, "markdown")
            self.assertEqual((doc_id, [t for _, _, t in paragraphs]), ("PMC42", ["Body."]))


# ======================================================================
# From test_prepare_remaining_paragraph_review_packets.py
# ======================================================================

class PrepareRemainingParagraphReviewPacketsTest(unittest.TestCase):
    def test_packages_untouched_batch(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            inputs = root / "inputs"
            inputs.mkdir()
            batch = inputs / "paragraph_review_batch_002.csv"
            headers = [
                "paragraph_id", "paragraph_text", "review_status",
                "reviewed_entities_json", "reviewer", "review_notes",
            ]
            with batch.open("w", encoding="utf-8-sig", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=headers)
                writer.writeheader()
                for index in range(25):
                    writer.writerow({
                        "paragraph_id": str(index), "paragraph_text": "text",
                        "review_status": "", "reviewed_entities_json": "",
                        "reviewer": "", "review_notes": "",
                    })
            taxonomy = root / "taxonomy.json"
            taxonomy.write_text(
                json.dumps({"broad_types": {"DRUG": {
                    "description": "Named drugs.",
                    "fine_labels": ["DRUG", "DRUG_CLASS"],
                }}}),
                encoding="utf-8",
            )
            output = root / "output"
            manifest = prepare_packets(inputs, taxonomy, output, 2, 2)
            self.assertEqual(manifest["paragraph_count"], 25)
            self.assertTrue(
                (output / "batch_002" / "paragraph_review_batch_002.csv").is_file()
            )
            prompt = (output / "batch_002" / "LLM_PARAGRAPH_REVIEW_PROMPT_V2_1.md").read_text()
            self.assertIn("policy V2.1", prompt)

    def test_rejects_prepopulated_review(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            inputs = root / "inputs"
            inputs.mkdir()
            batch = inputs / "paragraph_review_batch_002.csv"
            headers = [
                "paragraph_id", "review_status", "reviewed_entities_json",
                "reviewer", "review_notes",
            ]
            with batch.open("w", encoding="utf-8-sig", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=headers)
                writer.writeheader()
                for index in range(25):
                    writer.writerow({
                        "paragraph_id": str(index),
                        "review_status": "complete" if index == 0 else "",
                        "reviewed_entities_json": "", "reviewer": "",
                        "review_notes": "",
                    })
            taxonomy = root / "taxonomy.json"
            taxonomy.write_text('{"broad_types": {}}', encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "already populated"):
                prepare_packets(inputs, taxonomy, root / "output", 2, 2)


# ======================================================================
# From test_pubmedbert_student.py
# ======================================================================

class PubMedBertStudentTests(unittest.TestCase):
    def test_span_enumeration_respects_width_and_gaps(self) -> None:
        self.assertEqual(
            enumerate_spans([1, 2, 3], 2),
            [(1, 1), (1, 2), (2, 2), (2, 3), (3, 3)],
        )
        self.assertEqual(enumerate_spans([1, 2, 4], 3), [(1, 1), (1, 2), (2, 2), (4, 4)])

    def test_character_entity_maps_to_inclusive_token_span(self) -> None:
        offsets = [(0, 0), (0, 7), (7, 12), (13, 25), (0, 0)]
        self.assertEqual(char_entity_to_token_span(offsets, 0, 12), (1, 2))
        self.assertEqual(char_entity_to_token_span(offsets, 13, 25), (3, 3))
        self.assertIsNone(char_entity_to_token_span(offsets, 1, 12))

    def test_uncertain_teacher_spans_become_ignore_spans(self) -> None:
        text = "APOE and tau and CSF"
        record = {
            "document_id": "PMC1",
            "paragraph_id": "p1",
            "text": text,
            "predictions": [
                {"start_char": 0, "end_char": 4, "broad_type": "GENE_PROTEIN_CHEMICAL", "score": 0.9},
                {"start_char": 9, "end_char": 12, "broad_type": "GENE_PROTEIN_CHEMICAL", "score": 0.6},
                {"start_char": 17, "end_char": 20, "broad_type": "ANATOMY_CELL", "score": 0.3},
            ],
        }
        result = normalize_teacher_record(
            record, source=Path("t.jsonl"), min_score=0.8, ignore_score=0.5
        )
        self.assertEqual([(e["start_char"], e["end_char"]) for e in result["entities"]], [(0, 4)])
        self.assertEqual(result["ignore_spans"], [{"start_char": 9, "end_char": 12}])
        self.assertEqual(result["sample_weight"], 1.0)

    def test_ignore_spans_are_never_sampled_as_negatives(self) -> None:
        import torch

        window = TokenWindow(
            document_id="PMC1",
            paragraph_id="p1",
            text="APOE and tau",
            input_ids=[0, 1, 2, 3, 4],
            attention_mask=[1] * 5,
            offsets=[(0, 0), (0, 4), (5, 8), (9, 12), (0, 0)],
            positives=[(1, 1, 0, 1.0)],
            ignore_spans={(3, 3)},
        )
        candidates, positives = build_training_candidates(
            window,
            max_span_tokens=3,
            negative_ratio=100,
            zero_positive_negatives=100,
            generator=torch.Generator().manual_seed(0),
        )
        self.assertIn((1, 1), positives)
        self.assertNotIn((3, 3), candidates)
        self.assertIn((2, 2), candidates)

    def test_unaligned_entity_is_skipped_and_ignored_instead_of_crashing(self) -> None:
        from pubmedbert_label_span_model import tokenize_records

        class FakeTokenizer:
            def __call__(self, text, **_: object) -> dict:
                # "tauopathy" is one token; the entity "tau" starts and ends inside it.
                return {
                    "input_ids": [[0, 1, 2, 3]],
                    "attention_mask": [[1, 1, 1, 1]],
                    "offset_mapping": [[(0, 0), (0, 4), (5, 14), (0, 0)]],
                }

        record = {
            "document_id": "PMC1",
            "paragraph_id": "p1",
            "text": "APOE tauopathy",
            "entities": [
                {"start_char": 0, "end_char": 4, "broad_type": "GENE"},
                {"start_char": 5, "end_char": 8, "broad_type": "GENE"},
            ],
        }
        windows, stats = tokenize_records(
            [record], tokenizer=FakeTokenizer(), label_to_index={"GENE": 0},
            max_length=16, stride=0,
        )
        self.assertEqual(stats["unaligned_entities"], 1)
        self.assertEqual(windows[0].positives, [(1, 1, 0, 1.0)])
        self.assertIn((2, 2), windows[0].ignore_spans)

    def test_correction_record_teaches_only_its_labelled_spans(self) -> None:
        import torch
        from pubmedbert_label_span_model import tokenize_records

        class FakeTokenizer:
            def __call__(self, text, **_: object) -> dict:
                return {"input_ids": [[0, 1, 2, 3, 4]], "attention_mask": [[1] * 5],
                        "offset_mapping": [[(0, 0), (0, 4), (5, 8), (9, 12), (0, 0)]]}

        # "APOE and tau": reviewers said "and tau" is not an entity, nothing about APOE.
        record = {"document_id": "PMC1", "paragraph_id": "p1#n0001", "text": "APOE and tau", "entities": [],
                  "negative_spans": [{"start_char": 5, "end_char": 12}], "labelled_spans_only": True}
        windows, _ = tokenize_records([record], tokenizer=FakeTokenizer(), label_to_index={"GENE": 0},
                                      max_length=16, stride=0)
        candidates, positives = build_training_candidates(
            windows[0], max_span_tokens=3, negative_ratio=100, zero_positive_negatives=100,
            generator=torch.Generator().manual_seed(0))
        self.assertEqual((candidates, positives), ([(2, 3)], {}))
        # A record with nothing alignable to learn from produces no window at all.
        empty = {**record, "negative_spans": [{"start_char": 6, "end_char": 12}]}
        self.assertEqual(tokenize_records([empty], tokenizer=FakeTokenizer(), label_to_index={"GENE": 0},
                                          max_length=16, stride=0)[0], [])
        # Reviewers confirmed "and tau" exactly: spans crossing it, containing it, or dropping its
        # first word become negatives; "and" (a possible nested entity) and "APOE" stay unlabelled.
        confirmed = {**record, "negative_spans": [],
                     "entities": [{"start_char": 5, "end_char": 12, "broad_type": "GENE"}]}
        windows, _ = tokenize_records([confirmed], tokenizer=FakeTokenizer(), label_to_index={"GENE": 0},
                                      max_length=16, stride=0)
        candidates, _ = build_training_candidates(
            windows[0], max_span_tokens=3, negative_ratio=100, zero_positive_negatives=100,
            generator=torch.Generator().manual_seed(0))
        self.assertEqual(candidates, [(2, 3), (1, 2), (1, 3), (3, 3)])


class NerCorrectionsTests(unittest.TestCase):
    ITEM = {"sentence": {"start_char": 100, "text": "Plasma p-tau217 levels rose in AD."},
            "span": {"start_char": 107, "end_char": 115, "text": "p-tau217", "broad_type": "GENE_PROTEIN_CHEMICAL"}}
    TYPES = {"BIOMARKER_PATHOLOGY": "", "GENE_PROTEIN_CHEMICAL": ""}

    def test_answers_become_sentence_offsets(self):
        from ner_corrections import normalise
        self.assertEqual(normalise({"label": "BIOMARKER_PATHOLOGY"}, self.ITEM, self.TYPES), ("BIOMARKER_PATHOLOGY", 7, 15))
        self.assertEqual(normalise({"label": "not_entity"}, self.ITEM, self.TYPES), ("not_entity", 7, 15))
        fixed = normalise({"label": "BIOMARKER_PATHOLOGY", "text": "Plasma p-tau217"}, self.ITEM, self.TYPES)
        self.assertEqual(fixed, ("BIOMARKER_PATHOLOGY", 0, 15))
        # Unknown type, or corrected text that is not in the sentence / does not overlap: unusable.
        self.assertIsNone(normalise({"label": "DRUG"}, self.ITEM, self.TYPES))
        self.assertIsNone(normalise({"label": "BIOMARKER_PATHOLOGY", "text": "plasma tau"}, self.ITEM, self.TYPES))
        self.assertIsNone(normalise({"label": "DISEASE_DISORDER", "text": "AD"}, self.ITEM, {**self.TYPES, "DISEASE_DISORDER": ""}))

    def test_holdout_split_is_per_paper_and_scored(self):
        from ner_corrections import held_out_document, score_test
        papers = [f"PMC{i}" for i in range(1000)]
        share = sum(held_out_document(p, 0.2) for p in papers) / len(papers)
        self.assertTrue(0.15 < share < 0.25)
        self.assertEqual(held_out_document("pmc7", 0.2), held_out_document("PMC7", 0.2))
        test = [{"paragraph_id": "a#n1", "verdict": "not an entity", "entities": [],
                 "negative_spans": [{"start_char": 0, "end_char": 4}]},
                {"paragraph_id": "b#n2", "verdict": "wrong boundaries",
                 "entities": [{"start_char": 0, "end_char": 9, "broad_type": "DRUG"}],
                 "negative_spans": [{"start_char": 5, "end_char": 9}]}]
        predicted = {"a#n1": {"predictions": [{"start_char": 0, "end_char": 4, "broad_type": "DRUG"}]},
                     "b#n2": {"predictions": [{"start_char": 0, "end_char": 9, "broad_type": "DRUG"}]}}
        report = score_test(test, predicted)
        self.assertEqual(report["not an entity"], {"items": 1, "wrong_span_still_predicted": 1.0})
        self.assertEqual(report["wrong boundaries"],
                         {"items": 1, "wrong_span_still_predicted": 0.0, "right_span_and_type_predicted": 1.0})


# ======================================================================
# From test_relation_student.py
# ======================================================================

LABELS = [NO_RELATION, "increases_risk_of", "associated_with", "interacts_with"]


SYMMETRIC = {n for n, s in SCHEMA["predicates"].items() if s.get("symmetric")}


TEXT = "Intro. APOE e4 raises risk of AD and binds TREM2."


def record(**extra) -> dict:
    entities = [
        {"entity_id": "E1", "start_char": 7, "end_char": 14, "broad_type": "GENE_PROTEIN_CHEMICAL"},  # APOE e4
        {"entity_id": "E2", "start_char": 7, "end_char": 11, "broad_type": "GENE_PROTEIN_CHEMICAL"},  # APOE (nested)
        {"entity_id": "E3", "start_char": 30, "end_char": 32, "broad_type": "DISEASE_DISORDER"},  # AD
        {"entity_id": "E4", "start_char": 43, "end_char": 48, "broad_type": "GENE_PROTEIN_CHEMICAL"},  # TREM2
    ]
    sentence = {"sentence_id": "S2", "start_char": 7, "end_char": 49, "text": TEXT[7:49],
                "entity_ids": ["E1", "E2", "E3", "E4"]}
    base = {"paragraph_id": "p1", "entities": entities, "sentences": [sentence], "relations": []}
    base.update(extra)
    return base


class RelationStudentTests(unittest.TestCase):
    def test_markers_wrap_mentions_and_positions_point_at_markers(self) -> None:
        rec = record()
        ents = {e["entity_id"]: e for e in rec["entities"]}
        text, s, o = mark_sentence(rec["sentences"][0], ents["E3"], ents["E1"])  # object before subject
        self.assertEqual(text[s], "@")
        self.assertEqual(text[o], "#")
        self.assertIn("@ * disease disorder * AD @", text)
        self.assertIn("# ^ gene protein chemical ^ APOE e4 #", text)

    def test_labels_negatives_nested_and_symmetric(self) -> None:
        rec = record(relations=[
            {"subject_id": "E1", "object_id": "E3", "predicate": "increases_risk_of"},
            {"subject_id": "E1", "object_id": "E4", "predicate": "interacts_with"},
        ])
        stats = Counter()
        examples = build_examples([rec], SCHEMA, LABELS, with_labels=True, stats=stats)
        by_pair = {(e.subject_id, e.object_id): LABELS[e.label] for e in examples}
        self.assertEqual(by_pair[("E1", "E3")], "increases_risk_of")
        self.assertEqual(by_pair[("E3", "E1")], NO_RELATION)          # direction matters
        self.assertEqual(by_pair[("E4", "E1")], "interacts_with")     # symmetric: both directions
        self.assertNotIn(("E1", "E2"), by_pair)                      # nested pair never built

    def test_ignore_pairs_and_untrusted_predicates_are_skipped_not_negative(self) -> None:
        rec = record(
            relations=[{"subject_id": "E2", "object_id": "E3", "predicate": "measures"}],  # not in LABELS
            ignore_pairs=[{"subject_id": "E1", "object_id": "E3"}],
        )
        examples = build_examples([rec], SCHEMA, LABELS, with_labels=True, stats=Counter())
        pairs = {frozenset((e.subject_id, e.object_id)) for e in examples}
        self.assertNotIn(frozenset(("E1", "E3")), pairs)
        self.assertNotIn(frozenset(("E2", "E3")), pairs)

    def test_decode_keeps_one_label_per_pair_and_scores(self) -> None:
        rec = record(relations=[{"subject_id": "E1", "object_id": "E3", "predicate": "increases_risk_of"}])
        examples = [e for e in build_examples([rec], SCHEMA, LABELS, with_labels=False, stats=Counter())
                    if {e.subject_id, e.object_id} == {"E1", "E3"}]
        probs = [[0.1, 0.8, 0.1, 0.0] if e.subject_id == "E1" else [0.4, 0.3, 0.3, 0.0] for e in examples]
        predicted = decode(examples, probs, LABELS, SYMMETRIC, threshold=0.5)
        self.assertEqual(predicted, {"p1": {("increases_risk_of", "E1", "E3")}})
        result = score(gold_relations([rec], SYMMETRIC), predicted)
        self.assertEqual((result["precision"], result["recall"]), (1.0, 1.0))


# ======================================================================
# From test_relation_teacher.py
# ======================================================================

def paragraph() -> dict:
    return {
        "paragraph_id": "p1",
        "entities": [
            {"entity_id": "E1", "start_char": 0, "end_char": 17, "text": "Alzheimer disease", "broad_type": "DISEASE_DISORDER"},
            {"entity_id": "E2", "start_char": 47, "end_char": 55, "text": "dementia", "broad_type": "DISEASE_DISORDER"},
            {"entity_id": "E3", "start_char": 60, "end_char": 67, "text": "APOE e4", "broad_type": "GENE_PROTEIN_CHEMICAL"},
            {"entity_id": "E4", "start_char": 60, "end_char": 64, "text": "APOE", "broad_type": "GENE_PROTEIN_CHEMICAL"},
            {"entity_id": "E5", "start_char": 80, "end_char": 90, "text": "donepezil", "broad_type": "DRUG"},
        ],
        "sentences": [
            {"sentence_id": "S1", "entity_ids": ["E1", "E2"]},
            {"sentence_id": "S2", "entity_ids": ["E3", "E4", "E5"]},
        ],
    }


def rel(**kwargs) -> dict:
    base = {"paragraph_id": "p1", "sentence_id": "S1", "subject": "E1", "predicate": "causes",
            "object": "E2", "polarity": "positive", "certainty": "asserted"}
    base.update(kwargs)
    return base


class RelationTeacherTests(unittest.TestCase):
    def test_extract_json_handles_fences_and_prose(self) -> None:
        text = 'Sure:\n```json\n{"relations": [{"evidence": "a } b"}]}\n```\nDone.'
        self.assertEqual(extract_json(text), {"relations": [{"evidence": "a } b"}]})
        self.assertIsNone(extract_json("no json here"))

    def test_valid_relation_is_kept_with_offsets(self) -> None:
        stats = Counter()
        kept = validate_relations(paragraph(), {"relations": [rel()]}, SCHEMA, stats)
        self.assertEqual(len(kept), 1)
        self.assertEqual(kept[0]["subject"]["start_char"], 0)
        self.assertEqual(kept[0]["object"]["text"], "dementia")

    def test_invalid_relations_are_rejected_and_counted(self) -> None:
        stats = Counter()
        answer = {"relations": [
            rel(predicate="cures"),                                   # unknown predicate
            rel(object="E9"),                                         # unknown entity
            rel(sentence_id="S1", object="E5"),                       # cross-sentence
            rel(sentence_id="S2", subject="E3", object="E4",
                predicate="interacts_with"),                          # nested pair
            rel(sentence_id="S2", subject="E3", object="E5",
                predicate="treats"),                                  # gene cannot treat
            rel(polarity="maybe"),                                    # bad qualifier
            rel(), rel(),                                             # duplicate
        ]}
        kept = validate_relations(paragraph(), answer, SCHEMA, stats)
        self.assertEqual(len(kept), 1)
        for reason in ("rejected_unknown_predicate", "rejected_unknown_entity", "rejected_cross_sentence",
                       "rejected_nested_pair", "rejected_type_constraint", "rejected_bad_qualifier",
                       "duplicate_relations"):
            self.assertEqual(stats[reason], 1, reason)

    def test_symmetric_predicate_is_ordered_by_entity_id(self) -> None:
        kept = validate_relations(
            paragraph(),
            {"relations": [rel(sentence_id="S2", subject="E5", object="E3", predicate="interacts_with")]},
            SCHEMA, Counter(),
        )
        self.assertEqual((kept[0]["subject_id"], kept[0]["object_id"]), ("E3", "E5"))

    def test_unparseable_answer_yields_no_relations(self) -> None:
        stats = Counter()
        self.assertEqual(validate_relations(paragraph(), None, SCHEMA, stats), [])
        self.assertEqual(stats["unparseable_answers"], 1)


# ======================================================================
# From test_review_sampler.py
# ======================================================================



def candidate(index: int, broad_type: str, document: str, text: str, flags=None) -> dict:
    return {
        "document_id": document,
        "source_path": f"{document}.json",
        "text": text,
        "start_char": index * 10,
        "end_char": index * 10 + len(text),
        "broad_type": broad_type,
        "fine_type": broad_type + "_FINE",
        "concept_id": f"https://example.org/{broad_type}/{index}",
        "match_source": "preferred_term",
        "confidence": 0.9,
        "risk_flags": flags or [],
        "context": f"Context containing {text}",
    }


class ReviewSamplerTest(unittest.TestCase):
    def setUp(self) -> None:
        self.candidates = []
        index = 0
        for broad_type in ("DISEASE", "DRUG", "SYMPTOM"):
            for document in ("PMC1", "PMC2", "PMC3"):
                for surface in ("shared", f"{broad_type.lower()}-{document.lower()}"):
                    self.candidates.append(
                        candidate(
                            index,
                            broad_type,
                            document,
                            surface,
                            ["concept_pending_review"] if document == "PMC3" else [],
                        )
                    )
                    index += 1

    def test_sampling_is_deterministic(self) -> None:
        first = select_candidates(self.candidates, 9, 2, 2, 675)
        second = select_candidates(self.candidates, 9, 2, 2, 675)
        self.assertEqual(
            [item["review_id"] for item in first],
            [item["review_id"] for item in second],
        )

    def test_each_available_type_is_represented(self) -> None:
        selected = select_candidates(self.candidates, 9, 2, 2, 675)
        counts = Counter(item["broad_type"] for item in selected)
        self.assertTrue(all(counts[label] >= 2 for label in ("DISEASE", "DRUG", "SYMPTOM")))

    def test_surface_frequency_cap_is_respected(self) -> None:
        selected = select_candidates(self.candidates, 12, 1, 2, 675)
        counts = Counter(item["text"].casefold() for item in selected)
        self.assertLessEqual(max(counts.values()), 2)

    def test_reviewer_fields_are_present_and_blank(self) -> None:
        selected = select_candidates(self.candidates, 3, 1, 2, 675)
        for item in selected:
            self.assertIn("review_decision", item)
            self.assertEqual(item["review_decision"], "")
            self.assertIn("corrected_start_char", item)
            self.assertEqual(item["corrected_start_char"], "")
            self.assertIn("corrected_end_char", item)
            self.assertEqual(item["corrected_end_char"], "")
            self.assertIn("review_notes", item)

    def test_explicit_document_exclusion_preserves_other_candidates(self) -> None:
        retained, excluded = exclude_documents(self.candidates, ["PMC2"])
        self.assertTrue(retained)
        self.assertTrue(excluded)
        self.assertTrue(all(item["document_id"] != "PMC2" for item in retained))
        self.assertTrue(all(item["document_id"] == "PMC2" for item in excluded))
        self.assertEqual(len(retained) + len(excluded), len(self.candidates))

# ======================================================================
# relations_to_ttl.py (v1 quick fixes)
# ======================================================================

class RelationsToTtlV1Tests(unittest.TestCase):
    def _run(self, relations, extra):
        import subprocess, tempfile
        record = {"document_id": "PMC1", "paragraph_id": "p1", "entities": [
            {"entity_id": "e1", "text": "tau", "broad_type": "GENE_PROTEIN_CHEMICAL", "start_char": 0, "end_char": 3},
            {"entity_id": "e2", "text": "memory loss", "broad_type": "SIGN_SYMPTOM", "start_char": 10, "end_char": 21}],
            "relations": relations}
        with tempfile.TemporaryDirectory() as tmp:
            src, out = Path(tmp) / "in.jsonl", Path(tmp) / "out.ttl"
            src.write_text(json.dumps(record) + "\n", encoding="utf-8")
            subprocess.run([sys.executable, str(Path(__file__).with_name("relations_to_ttl.py")),
                            "--input", str(src), "--output", str(out), *extra],
                           check=True, capture_output=True)
            return out.read_text(encoding="utf-8")

    def test_low_score_specific_predicate_is_generalized(self):
        rel = [{"subject_id": "e1", "object_id": "e2", "predicate": "causes", "score": 0.75}]
        ttl = self._run(rel, ["--generalize-predicates", "causes", "--generalize-below", "0.9"])
        self.assertIn("rdf:predicate ado:associated_with", ttl)
        self.assertIn("ado:extractedPredicate ado:causes", ttl)

    def test_high_score_predicate_kept(self):
        rel = [{"subject_id": "e1", "object_id": "e2", "predicate": "causes", "score": 0.95}]
        ttl = self._run(rel, ["--generalize-predicates", "causes"])
        self.assertIn("rdf:predicate ado:causes", ttl)
        self.assertNotIn("extractedPredicate", ttl)

    def test_min_confidence_drops_statement(self):
        rel = [{"subject_id": "e1", "object_id": "e2", "predicate": "causes", "score": 0.5}]
        self.assertNotIn("a ado:RelationStatement ;", self._run(rel, ["--min-confidence", "0.7"]))

    def test_pathology_never_links_to_disease_ids(self):
        from relations_to_ttl import PUBTATOR_COMPATIBLE
        self.assertNotIn("Disease", PUBTATOR_COMPATIBLE["BIOMARKER_PATHOLOGY"])


# ======================================================================
# Section headings (paragraph_sources.py) and the section filter (relations_to_ttl.py)
# ======================================================================

class SectionTests(unittest.TestCase):
    DOC = {"schema_name": "DoclingDocument", "name": "PMC9", "texts": [
        {"self_ref": "#/texts/0", "label": "section_header", "text": "1. Introduction"},
        {"self_ref": "#/texts/1", "label": "text", "text": "Tau causes neurodegeneration in many patients."},
        {"self_ref": "#/texts/2", "label": "section_header", "text": "2. Materials and Methods"},
        {"self_ref": "#/texts/3", "label": "section_header", "text": "2.1 Participants"},
        {"self_ref": "#/texts/4", "label": "text", "text": "We enrolled 96 subjects with memory complaints."},
        {"self_ref": "#/texts/5", "label": "section_header", "text": "Results"},
        {"self_ref": "#/texts/6", "label": "text", "text": "APOE4 increased the risk of dementia here."},
        {"self_ref": "#/texts/7", "label": "section_header", "text": "References"},
        {"self_ref": "#/texts/8", "label": "text", "text": "Xu M, Cooper E C (2015) An ankyrin-G gate. Biochem J."}]}

    def test_subheading_inherits_main_section(self):
        from paragraph_sources import docling_sections
        sections = docling_sections(self.DOC)
        self.assertEqual(sections["#/texts/1"][1], "introduction")
        self.assertEqual(sections["#/texts/4"], ("2.1 Participants", "methods"))
        self.assertEqual(sections["#/texts/6"][1], "results")
        self.assertEqual(sections["#/texts/8"][1], "excluded")

    def test_docling_reference_list_is_not_a_paragraph(self):
        from paragraph_sources import docling_paragraphs
        texts = [t for _, _, t in docling_paragraphs(self.DOC, {"text"})]
        self.assertEqual(len(texts), 3)
        self.assertFalse(any("Biochem" in t for t in texts))

    def test_markdown_sections(self):
        from paragraph_sources import markdown_sections, markdown_paragraphs
        md = "# Methods\n\n## Statistical analysis\n\nWe used t-tests on all groups.\n\n# Results\n\nTau rose with age.\n"
        sections = markdown_sections(md)
        kinds = [sections[ref][1] for ref, _, _ in markdown_paragraphs(md)]
        self.assertEqual(kinds, ["methods", "results"])

    def test_add_sections_and_ttl_skip(self):
        import subprocess, tempfile
        from paragraph_sources import add_sections
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            (tmp / "PMC9.json").write_text(json.dumps(self.DOC), encoding="utf-8")
            paragraphs = tmp / "paragraphs.jsonl"
            paragraphs.write_text("".join(json.dumps({"paragraph_id": pid, "source_path": str(tmp / "PMC9.json"),
                                                      "docling_self_ref": ref, "source_format": "docling"}) + "\n"
                                          for pid, ref in [("pm", "#/texts/4"), ("pr", "#/texts/6")]), encoding="utf-8")
            sections = tmp / "sections.jsonl"
            add_sections(paragraphs, sections)
            ents = [{"entity_id": "e1", "text": "tau", "broad_type": "GENE_PROTEIN_CHEMICAL", "start_char": 0, "end_char": 3},
                    {"entity_id": "e2", "text": "dementia", "broad_type": "DISEASE_DISORDER", "start_char": 9, "end_char": 17}]
            rel = [{"subject_id": "e1", "object_id": "e2", "predicate": "contributes_to", "score": 0.95}]
            src = tmp / "in.jsonl"
            src.write_text("".join(json.dumps({"document_id": "PMC9", "paragraph_id": pid, "entities": ents,
                                               "relations": rel}) + "\n" for pid in ("pm", "pr")), encoding="utf-8")
            out = tmp / "out.ttl"
            subprocess.run([sys.executable, str(Path(__file__).with_name("relations_to_ttl.py")), "--input", str(src),
                            "--output", str(out), "--sections", str(sections)], check=True, capture_output=True)
            summary = json.loads(out.with_suffix(".summary.json").read_text(encoding="utf-8"))
            self.assertEqual(summary["statements"], 1)
            self.assertEqual(summary["statements_dropped_section_methods"], 1)


class SectionRuleTests(unittest.TestCase):
    def _kinds(self, headings):
        from paragraph_sources import SectionTracker
        tracker, out = SectionTracker(), []
        for heading in headings:
            tracker.see_heading(heading)
            out.append(tracker.kind)
        return out

    def test_front_matter_does_not_swallow_title_and_abstract(self):
        self.assertEqual(self._kinds(["Correspondence", "Citation:", "A Paper Title", "INTRODUCTION"]),
                         ["excluded", "excluded", "unknown", "introduction"])

    def test_methods_topic_subheadings_are_kept(self):
        self.assertEqual(self._kinds(["MATERIALS AND METHODS", "Study Design", "ICA Accuracy in Detecting MCI"]),
                         ["methods", "methods", "methods_topic"])

    def test_reference_list_survives_running_header(self):
        self.assertEqual(self._kinds(["DISCUSSION", "REFERENCES", "iScience Article"]),
                         ["discussion", "excluded", "excluded"])


class FinalFilterTests(unittest.TestCase):
    def test_negated_association_pattern(self):
        from relations_to_ttl import NEGATED_ASSOCIATION as neg
        self.assertTrue(neg.search("APOE e4 and sex were not associated with CMH change."))
        self.assertTrue(neg.search("There was no significant association between tau and age."))
        self.assertTrue(neg.search("IFNb-1 did not inhibit disease progression."))
        self.assertFalse(neg.search("Ab burden correlated with CD54 in CA3 but not in CA1."))
        self.assertFalse(neg.search("ABT-736 bound to human PF-4, but not to mouse PF-4."))

    def test_inline_structured_abstract_label(self):
        from paragraph_sources import inline_section_kind as kind
        self.assertEqual(kind("Patients and Methods: A total of 96 subjects were seen."), "methods")
        self.assertEqual(kind("Results: Tau rose with age."), "results")
        self.assertEqual(kind("Conclusions: Tau matters."), "discussion")
        self.assertIsNone(kind("Methods were described previously."))

    def test_audit_sample_and_ner_floor(self):
        import subprocess, tempfile
        ents = [{"entity_id": "e1", "text": "tau", "broad_type": "GENE_PROTEIN_CHEMICAL", "start_char": 0,
                 "end_char": 3, "score": 0.95},
                {"entity_id": "e2", "text": "dementia", "broad_type": "DISEASE_DISORDER", "start_char": 9,
                 "end_char": 17, "score": 0.82}]
        rel = [{"subject_id": "e1", "object_id": "e2", "predicate": "contributes_to", "score": 0.95,
                "subject": {"text": "tau", "broad_type": "GENE_PROTEIN_CHEMICAL"},
                "object": {"text": "dementia", "broad_type": "DISEASE_DISORDER"}, "evidence": "Tau drives dementia."}]
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            src = tmp / "in.jsonl"
            src.write_text(json.dumps({"document_id": "PMC9", "paragraph_id": "p", "entities": ents,
                                       "relations": rel}) + "\n", encoding="utf-8")
            script = str(Path(__file__).with_name("relations_to_ttl.py"))
            out = tmp / "a.ttl"
            subprocess.run([sys.executable, script, "--input", str(src), "--output", str(out), "--audit-sample", "5"],
                           check=True, capture_output=True)
            sample = out.with_suffix(".audit_sample.csv").read_text(encoding="utf-8")
            self.assertIn("contributes_to", sample)
            self.assertIn("0.82", sample)
            out2 = tmp / "b.ttl"
            subprocess.run([sys.executable, script, "--input", str(src), "--output", str(out2),
                            "--min-argument-ner-score", "0.9"], check=True, capture_output=True)
            summary = json.loads(out2.with_suffix(".summary.json").read_text(encoding="utf-8"))
            self.assertEqual(summary["statements_dropped_low_ner_score"], 1)


class BenchmarkEvalTests(unittest.TestCase):
    def test_pubtator_prepare(self):
        import tempfile
        from benchmark_eval import cmd_prepare
        sample = ("1|t|Tau causes dementia.\n1|a|Donepezil treats AD.\n"
                  "1\t0\t3\tTau\tGeneOrGeneProduct\t4137\n1\t11\t19\tdementia\tDiseaseOrPhenotypicFeature\tD003704\n"
                  "1\tAssociation\t4137\tD003704\tNovel\n")
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            (tmp / "in.txt").write_text(sample, encoding="utf-8")
            cmd_prepare(argparse.Namespace(benchmark="biored", pubtator=tmp / "in.txt", output_dir=tmp / "out"))
            gold = json.loads((tmp / "out/gold.jsonl").read_text(encoding="utf-8"))
            self.assertEqual([m["class"] for m in gold["mentions"]], ["Gene", "Disease"])
            self.assertEqual(gold["relations"][0]["id2"], "D003704")
            ents = json.loads((tmp / "out/gold_entities.jsonl").read_text(encoding="utf-8"))["predictions"]
            self.assertEqual([e["broad_type"] for e in ents], ["GENE_PROTEIN_CHEMICAL", "DISEASE_DISORDER"])


class CtdCheckTests(unittest.TestCase):
    def test_concept_id(self):
        from ctd_check import concept_id
        self.assertEqual(concept_id("https://x/alzheimers/concept/mesh/d000544"), ("mesh", "D000544"))
        self.assertEqual(concept_id("https://x/alzheimers/concept/gene-symbol/apoe"), ("gene", "APOE"))
        self.assertIsNone(concept_id("https://x/alzheimers/concept/local/disease-disorder/ad"))


class AdoOntologyTests(unittest.TestCase):
    def test_ontology_matches_schema(self):
        import rdflib
        from rdflib.namespace import OWL, RDF, RDFS
        from build_ado_ontology import build
        here = Path(__file__).resolve().parent
        taxonomy = json.loads((here / "concept_taxonomy.json").read_text(encoding="utf-8"))
        schema = json.loads((here / "relation_schema.json").read_text(encoding="utf-8"))
        graph = rdflib.Graph().parse(data=build(taxonomy, schema, "test"), format="turtle")
        ado = rdflib.Namespace("https://ai-lab.iu.edu/spacy-graph/alzheimers/ontology#")
        for name in taxonomy["broad_types"]:
            self.assertIn((ado[name], RDFS.subClassOf, ado.Entity), graph)
        for name, spec in schema["predicates"].items():
            self.assertIn((ado[name], RDF.type, OWL.ObjectProperty), graph)
            self.assertIsNotNone(graph.value(ado[name], RDFS.domain))
            self.assertEqual(spec.get("symmetric", False), (ado[name], RDF.type, OWL.SymmetricProperty) in graph)


class KgToCypherTests(unittest.TestCase):
    def test_export_one_fact(self):
        import subprocess, tempfile
        cols = ["subject", "subject_type", "predicate", "object", "object_type", "support_documents",
                "support_statements", "max_confidence", "mean_confidence", "asserted_as_edge", "best_evidence",
                "subject_iri", "object_iri"]
        row = ["APOE", "GENE_PROTEIN_CHEMICAL", "increases_risk_of", "Alzheimer Disease", "DISEASE_DISORDER", "324",
               "400", "0.99", "0.95", "True", 'APOE "e4" raises AD risk.',
               "https://x/concept/gene-symbol/apoe", "https://x/concept/mesh/d000544"]
        with tempfile.TemporaryDirectory() as tmp:
            facts, out = Path(tmp) / "f.csv", Path(tmp) / "kg.cypher"
            import csv as _csv
            with facts.open("w", newline="", encoding="utf-8") as f:
                w = _csv.writer(f); w.writerow(cols); w.writerow(row)
            subprocess.run([sys.executable, str(Path(__file__).with_name("kg_to_cypher.py")), "--facts", str(facts),
                            "--output", str(out)], check=True, capture_output=True)
            text = out.read_text(encoding="utf-8")
            self.assertIn("MERGE (s)-[r:INCREASES_RISK_OF]->(o)", text)
            self.assertIn('dbId: "MESH:D000544"', text)
            self.assertIn("SET c:GENE_PROTEIN_CHEMICAL", text)
            self.assertIn('evidence: "APOE \\"e4\\" raises AD risk."', text)
            self.assertIn("UNWIND [{name:", text)


class RelationCorrectionsTests(unittest.TestCase):
    def test_options_and_answers(self):
        from relation_corrections import normalise, options
        schema = json.loads(Path(__file__).with_name("relation_schema.json").read_text(encoding="utf-8"))
        item = {"A": {"broad_type": "DISEASE_DISORDER"}, "B": {"broad_type": "DRUG"}}
        self.assertIn("B treats A", options(schema, item["A"], item["B"]))
        self.assertNotIn("A treats B", options(schema, item["A"], item["B"]))
        self.assertEqual(normalise({"relation": "treats", "subject": "B"}, item, schema), ("treats", "B"))
        self.assertIsNone(normalise({"relation": "treats", "subject": "A"}, item, schema))
        # A symmetric relation means the same whichever side the reviewer names.
        self.assertEqual(normalise({"relation": "associated_with", "subject": "B"}, item, schema),
                         normalise({"relation": "associated_with", "subject": "A"}, item, schema))
        self.assertEqual(normalise({"relation": "none"}, item, schema), ("none", ""))
        # GPT sometimes swaps the fields: "B treats A" written as relation "B", subject "treats A".
        self.assertEqual(normalise({"relation": "B", "subject": "treats A"}, item, schema), ("treats", "B"))
        self.assertIsNone(normalise({"relation": "A", "subject": "treats B"}, item, schema))



class SpacyPairRelationTests(unittest.TestCase):
    def test_trigger_model_learns_repeated_triggers_and_respects_type_rules(self):
        from types import SimpleNamespace

        from spacy_pair_relations import TriggerModel

        pair = lambda label, allowed: SimpleNamespace(label=label, allowed=allowed)
        model = TriggerModel().fit([{"> treat"}, {"> treat"}, {"> once"}, {"> study"}],
                                   [pair(1, [0, 1]), pair(1, [0, 1]), pair(1, [0, 1]), pair(0, [0, 1])])
        self.assertEqual(set(model.table), {"> treat"})
        allowed, forbidden = model.probabilities([{"> treat"}, {"> treat"}], [pair(None, [0, 1]), pair(None, [0, 2])], 3)
        self.assertAlmostEqual(allowed[1], 2 / 3)
        self.assertEqual(forbidden, [1.0, 0.0, 0.0])

    def test_clause_without_subject_inherits_it_only_when_enabled(self):
        import spacy
        from spacy.tokens import Doc

        from spacy_pair_relations import SteppedExtractor

        words = ["plaques", "accumulate", "causing", "atrophy"]
        doc = Doc(spacy.blank("en").vocab, words=words, heads=[1, 1, 1, 2], deps=["nsubj", "ROOT", "advcl", "dobj"],
                  pos=["NOUN", "VERB", "VERB", "NOUN"], lemmas=["plaque", "accumulate", "cause", "atrophy"])
        pairs = lambda clauses: [(s.text, p, o.text) for s, o, p, *_ in
                                 SteppedExtractor({"predicates": {}}, False, clauses).candidates(doc)]
        self.assertEqual(pairs(False), [])
        self.assertEqual(pairs(True), [("plaques", "causes", "atrophy")])


class VoteRelationTests(unittest.TestCase):
    def test_vote_features_mark_agreement_and_relation(self):
        from vote_relations import vote_features

        labels = ["no_relation", "treats", "causes"]
        agree = vote_features(0.9, [0.2, 0.7, 0.1], "treats", labels)
        differ = vote_features(0.9, [0.2, 0.1, 0.7], "treats", labels)
        self.assertEqual((agree[3], differ[3]), (1.0, 0.0))
        self.assertGreater(agree[1], differ[1])
        self.assertEqual(agree[2], differ[2])
        self.assertEqual(agree[4:], [1.0, 0.0])


class RelationLlmTests(unittest.TestCase):
    def setUp(self):
        self.schema = json.loads((Path(__file__).parent / "relation_schema.json").read_text(encoding="utf-8"))
        self.sentence = {"text": "Donepezil treats AD.", "start_char": 10}
        self.drug = {"entity_id": "E1", "start_char": 10, "end_char": 19, "broad_type": "DRUG"}
        self.disease = {"entity_id": "E2", "start_char": 27, "end_char": 29, "broad_type": "DISEASE_DISORDER"}

    def test_question_marks_both_entities_and_lists_every_option(self):
        from finetune_relation_llm import LETTERS, example, option_of

        answer = option_of(self.schema, "treats", "E1", self.drug, self.disease)
        item = example(self.schema, self.sentence, self.drug, self.disease, answer)
        self.assertIn("[X: Donepezil] treats [Y: AD].", item["prompt"])
        self.assertEqual(item["options"][item["target"]], "A treats B")
        self.assertIn(f"{LETTERS[item['target']]}. X treats Y", item["prompt"])
        self.assertIsNone(example(self.schema, self.sentence, self.drug, self.disease, "B treats A"))

    def test_symmetric_relation_has_one_option_whichever_way_it_is_stored(self):
        from finetune_relation_llm import option_of

        ways = {option_of(self.schema, "associated_with", i, self.drug, self.disease) for i in ("E1", "E2")}
        self.assertEqual(ways, {"A associated_with B"})

    def test_auc(self):
        from finetune_relation_llm import auc

        self.assertEqual(auc([0.9, 0.8, 0.1], [True, True, False]), 1.0)
        self.assertEqual(auc([0.5, 0.5], [True, False]), 0.5)
        self.assertIsNone(auc([0.5], [True]))


if __name__ == "__main__":
    unittest.main()
