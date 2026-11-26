#!/bin/bash
#SBATCH --job-name=alz-spacy-baseline
#SBATCH --account=r00998
#SBATCH --partition=h100-single
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:h100:1
#SBATCH --mem=64G
#SBATCH --time=06:00:00
#SBATCH --output=alz-spacy-baseline-%A_%a.out
#SBATCH --error=alz-spacy-baseline-%A_%a.err

# Glossary + spaCy baseline (en_core_web_trf + Coreferee), same output format as the transformer pipeline.
# Usage:
#   dev:     sbatch --partition=h100-debug --time=01:00:00 spacy_baseline_quartz.slurm \
#                alzheimers_ner_dataset_v1/dev.jsonl spacy_baseline/dev
#   corpus:  sbatch --array=0-3 spacy_baseline_quartz.slurm \
#                kg_release/v0_year2021/paragraphs.jsonl spacy_baseline/year2021
#            (4 shards in parallel; then: cat spacy_baseline/year2021.shard*.jsonl > spacy_baseline/year2021.relations.jsonl)
# Extra spacy_baseline.py options after "--", e.g. -- --entities-from alzheimers_ner_dataset_v1/dev.jsonl
set -euo pipefail
INPUT="${1:?paragraph JSONL}"; PREFIX="${2:?output prefix}"; shift 2
[[ "${1:-}" == "--" ]] && shift
SHARD="${SLURM_ARRAY_TASK_ID:-0}"
NUM_SHARDS="${SLURM_ARRAY_TASK_COUNT:-1}"
MODEL="${SPACY_MODEL:-en_core_web_trf}"
PYTHON_ENV="${SPACY_ENV:-/N/slate/${USER}/envs/spacy-coref}"
COREF_FLAG=(); [[ "${COREFEREE:-1}" == "1" ]] && COREF_FLAG=(--coreferee)

module purge
module load gnu/12.2.0
module load python/gpu/3.12.5
cd "${SLURM_SUBMIT_DIR}"
[[ -f "${INPUT}" ]] || { echo "Input not found: ${INPUT}" >&2; exit 2; }
source "${PYTHON_ENV}/bin/activate"
mkdir -p "$(dirname "${PREFIX}")"
OUT="${PREFIX}.jsonl"; (( NUM_SHARDS > 1 )) && OUT="${PREFIX}.shard${SHARD}.jsonl"
python -u spacy_baseline.py --input "${INPUT}" --output "${OUT}" --registry alzheimers_concept_registry.json \
    --model "${MODEL}" --gpu "${COREF_FLAG[@]}" --shard "${SHARD}" --num-shards "${NUM_SHARDS}" "$@"
