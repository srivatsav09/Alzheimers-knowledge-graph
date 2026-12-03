#!/bin/bash
#SBATCH --job-name=alz-kg-release
#SBATCH --account=r00998
#SBATCH --partition=h100-single
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:h100:1
#SBATCH --mem=64G
#SBATCH --time=08:00:00
#SBATCH --output=alz-kg-release-%j.out
#SBATCH --error=alz-kg-release-%j.err

# End-to-end KG release: Docling paragraphs -> NER student -> relation student -> TTL.
# Usage:
#   sbatch build_kg_release_quartz.slurm DOCLING_DIR SPLIT_MANIFEST OUT_DIR "CORPUS LABEL"
# Example (input-year 2023; the year view is a flat folder of hard links, so no duplicates):
#   sbatch build_kg_release_quartz.slurm \
#       /path/to/PMC_CONVERTED/alzheimers/docling_json/year=2023 \
#       path/to/split_manifest.json kg_release/v0_year2023 "PMC Alzheimer input-year 2023"
# Each step is skipped if its output already exists (delete the file to rerun that step).
# EXCLUDE_TRAINING=1 (default) skips every paper used to train the students
# (NER/relation training JSONL); EXCLUDE_TRAINING=0 keeps all papers.

set -euo pipefail
if (( $# < 4 )); then
    echo "Usage: sbatch $0 DOCLING_DIR SPLIT_MANIFEST OUT_DIR \"CORPUS LABEL\"" >&2
    exit 2
fi
DOCLING_DIR="$1"; SPLIT_MANIFEST="$2"; OUT_DIR="$3"; CORPUS_LABEL="$4"

NER_MODEL="${NER_MODEL:-models/alzheimers_pubmedbert_student_v1/model-last}"
NER_THRESHOLD="${NER_THRESHOLD:-0.8}"
REL_MODEL="${REL_MODEL:-models/alzheimers_relation_student_v2/model-best}"
REL_THRESHOLD="${REL_THRESHOLD:-0.1}"   # keep candidates; MIN_CONFIDENCE below decides
REGISTRY="${REGISTRY:-alzheimers_concept_registry.json}"
PYTHON_ENV="${PUBMEDBERT_ENV:-/N/slate/${USER}/envs/alz-spacy-scibert}"
EXCLUDE_TRAINING="${EXCLUDE_TRAINING:-1}"
# Per-disease settings (see NEW_DISEASE_GUIDE.md). The defaults reproduce the Alzheimer's release.
INPUT_FORMAT="${INPUT_FORMAT:-auto}"          # auto | docling | markdown (auto prefers Docling JSON)
BASE_URI="${BASE_URI:-https://ai-lab.iu.edu/spacy-graph/alzheimers/}"
KG_NAME="${KG_NAME:-Alzheimer KG}"
KG_STEM="${KG_STEM:-alzheimers_kg}"           # output file name stem
TRAINING_FILES="${TRAINING_FILES:-teacher_student/pubmedbert_data_v1/train.jsonl alzheimers_ner_dataset_v1/train.jsonl relation_teacher/qwen32b_v2_train.filtered.jsonl}"

module purge
module load gnu/12.2.0
module load python/gpu/3.12.5
cd "${SLURM_SUBMIT_DIR}"
for required in extract_docling_teacher_corpus.py paragraph_sources.py run_pubmedbert_student.py predict_relations.py \
    relations_to_ttl.py relation_schema.json "${SPLIT_MANIFEST}" "${NER_MODEL}/student_config.json" \
    "${REL_MODEL}/relation_config.json"; do
    [[ -f "${required}" ]] || { echo "Required file not found: ${required}" >&2; exit 2; }
done
[[ -d "${DOCLING_DIR}" ]] || { echo "Docling dir not found: ${DOCLING_DIR}" >&2; exit 2; }
source "${PYTHON_ENV}/bin/activate"
export HF_HOME="${HF_HOME:-/N/slate/${USER}/huggingface}"
export TOKENIZERS_PARALLELISM=false
PYTHON_SITE_PACKAGES=$(python -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])')
export LD_LIBRARY_PATH="${PYTHON_SITE_PACKAGES}/nvidia/cudnn/lib:${LD_LIBRARY_PATH:-}"
python -c "import spacy; spacy.load('en_core_web_sm')" 2>/dev/null \
    || echo "WARNING: en_core_web_sm missing; sentence splitting falls back to spaCy's rule sentencizer" >&2

mkdir -p "${OUT_DIR}"
PARAGRAPHS="${OUT_DIR}/paragraphs.jsonl"
NER_OUT="${OUT_DIR}/ner_predictions.jsonl"
REL_OUT="${OUT_DIR}/relation_predictions.jsonl"
TTL_OUT="${OUT_DIR}/${KG_STEM}.ttl"

EXCLUDE_ARGS=()
if [[ "${EXCLUDE_TRAINING}" == "1" ]]; then
    for training_file in ${TRAINING_FILES}; do
        [[ -f "${training_file}" ]] || { echo "Training file not found: ${training_file}" >&2; exit 2; }
        EXCLUDE_ARGS+=(--exclude-documents-in "${training_file}")
    done
    echo "Excluding papers listed in: ${TRAINING_FILES}"
fi

if [[ ! -s "${PARAGRAPHS}" ]]; then
    echo "== 1/4 extracting paragraphs"
    python -u extract_docling_teacher_corpus.py --input-dir "${DOCLING_DIR}" --input-format "${INPUT_FORMAT}" \
        --split-manifest "${SPLIT_MANIFEST}" \
        --output "${PARAGRAPHS}" --include-protected --max-paragraphs-per-document 100000 --progress-every 200 \
        "${EXCLUDE_ARGS[@]}"
fi
if [[ ! -s "${NER_OUT}" ]]; then
    echo "== 2/4 NER student (threshold ${NER_THRESHOLD})"
    python -u run_pubmedbert_student.py --model "${NER_MODEL}" --input "${PARAGRAPHS}" --output "${NER_OUT}" \
        --threshold "${NER_THRESHOLD}" --batch-size 16
fi
if [[ ! -s "${REL_OUT}" ]]; then
    echo "== 3/4 relation student (threshold ${REL_THRESHOLD})"
    python -u predict_relations.py --ner-predictions "${NER_OUT}" --model-dir "${REL_MODEL}" --output "${REL_OUT}" \
        --threshold "${REL_THRESHOLD}"
fi
echo "== 4/4 TTL"
REGISTRY_ARGS=()
[[ -f "${REGISTRY}" ]] && REGISTRY_ARGS=(--registry "${REGISTRY}") || echo "WARNING: registry ${REGISTRY} not found; no registry linking" >&2
# PubTator IDs (from fetch_pubtator.py, run on a login node) merge synonyms into MeSH/NCBI Gene concepts.
PUBTATOR="${PUBTATOR:-${OUT_DIR}/pubtator_annotations.jsonl}"
if [[ -s "${PUBTATOR}" ]]; then
    REGISTRY_ARGS+=(--pubtator "${PUBTATOR}")
    echo "Linking with PubTator: ${PUBTATOR}"
else
    echo "WARNING: ${PUBTATOR} not found; no PubTator linking (run fetch_pubtator.py first)" >&2
fi
# Curated synonyms + blocked PubTator links (v1 quick fixes; checked before PubTator).
SYNONYMS="${SYNONYMS:-linking_synonyms_v1.json}"
[[ -f "${SYNONYMS}" ]] && REGISTRY_ARGS+=(--synonyms "${SYNONYMS}") || echo "WARNING: ${SYNONYMS} not found" >&2
# v1 defaults, chosen on the 200 judged v0 statements (audit/judgments.csv):
#   MIN_CONFIDENCE=0.7 keeps the graph precision-oriented (people read it as facts; facts repeated in
#   many papers are still found). Every statement keeps ado:confidence, so users can query lower.
#   The F1-optimal threshold from sweep_relation_thresholds.py (0.15-0.25) is for reporting the model.
#   GENERALIZE_PREDICATES (off for v2): rewrite to associated_with below GENERALIZE_BELOW. It helped the v1
#   student (audit 55% -> 76%) but lowers v2's dev F1 at every threshold (0.30 -> 0.27), so it is off.
#   Relations in Methods sections and reference lists are dropped (entities are kept), using the
#   section of each paragraph from SECTIONS. SKIP_RELATIONS_IN= keeps them.
#   Set MIN_CONFIDENCE=0 GENERALIZE_PREDICATES= SKIP_RELATIONS_IN= to reproduce v0.
SECTIONS="${OUT_DIR}/paragraph_sections.jsonl"
if [[ ! -s "${SECTIONS}" ]]; then
    echo "== section headings for each paragraph"
    python -u paragraph_sources.py add-sections "${PARAGRAPHS}" "${SECTIONS}"
fi
# Exclusion is applied again here so outputs from an earlier unfiltered extraction are cleaned too.
python -u relations_to_ttl.py --input "${REL_OUT}" --output "${TTL_OUT}" "${REGISTRY_ARGS[@]}" \
    --release "${RELEASE:-v2}" --corpus-label "${CORPUS_LABEL}" "${EXCLUDE_ARGS[@]}" \
    --base-uri "${BASE_URI}" --kg-name "${KG_NAME}" \
    --min-confidence "${MIN_CONFIDENCE:-0.7}" \
    --generalize-predicates "${GENERALIZE_PREDICATES-}" \
    --generalize-below "${GENERALIZE_BELOW:-0.9}" \
    --high-confidence "${HIGH_CONFIDENCE:-0.9}" \
    --sections "${SECTIONS}" --skip-relations-in "${SKIP_RELATIONS_IN-methods,excluded}" \
    $([[ "${DROP_NEGATED:-1}" == "1" ]] && echo --drop-negated) \
    --min-argument-ner-score "${MIN_ARGUMENT_NER_SCORE:-0}" \
    --audit-sample "${AUDIT_SAMPLE:-200}" \
    --edge-min-documents "${EDGE_MIN_DOCUMENTS:-2}" --edge-min-confidence "${EDGE_MIN_CONFIDENCE:-1.01}"
gzip -kf "${TTL_OUT}" "${TTL_OUT%.ttl}.facts.csv"
ls -lh "${OUT_DIR}"
