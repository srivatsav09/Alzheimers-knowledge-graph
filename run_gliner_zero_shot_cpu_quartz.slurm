#!/bin/bash
#SBATCH --job-name=alz-gliner-cpu
#SBATCH --account=r00998
#SBATCH --partition=general
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --output=alz-gliner-cpu-%j.out
#SBATCH --error=alz-gliner-cpu-%j.err

set -euo pipefail

if (( $# < 3 )); then
    echo "Usage: sbatch $0 INPUT_JSONL LABEL_MAP_JSON OUTPUT_JSONL [runner options]" >&2
    exit 2
fi

INPUT_JSONL="$1"
LABEL_MAP_JSON="$2"
OUTPUT_JSONL="$3"
shift 3

RUNNER="${GLINER_RUNNER_SCRIPT:-${SLURM_SUBMIT_DIR}/run_gliner_zero_shot.py}"
PYTHON_ENV="${GLINER_ENV:-/N/slate/${USER}/envs/pmc-docling-cu126}"

module purge
module load gnu/12.2.0
module load python/gpu/3.12.5

if [[ ! -f "${RUNNER}" ]]; then
    echo "GLiNER runner not found: ${RUNNER}" >&2
    exit 2
fi
if [[ ! -f "${INPUT_JSONL}" ]]; then
    echo "Input JSONL not found: ${INPUT_JSONL}" >&2
    exit 2
fi
if [[ ! -f "${LABEL_MAP_JSON}" ]]; then
    echo "Label map not found: ${LABEL_MAP_JSON}" >&2
    exit 2
fi
if [[ ! -f "${PYTHON_ENV}/bin/activate" ]]; then
    echo "Python environment not found: ${PYTHON_ENV}" >&2
    exit 2
fi
source "${PYTHON_ENV}/bin/activate"

python -c 'import gliner, torch, google.protobuf, sentencepiece' || {
    echo "GLiNER or its tokenizer dependencies are unavailable in ${PYTHON_ENV}." >&2
    echo "Install gliner>=0.2.29, protobuf, and sentencepiece." >&2
    exit 2
}

export HF_HOME="${HF_HOME:-/N/slate/${USER}/huggingface}"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-16}"
export MKL_NUM_THREADS="${SLURM_CPUS_PER_TASK:-16}"
export OPENBLAS_NUM_THREADS="${SLURM_CPUS_PER_TASK:-16}"
export TOKENIZERS_PARALLELISM=false

echo "Running GLiNER on CPU with ${SLURM_CPUS_PER_TASK:-16} allocated cores."
echo "HF_HOME=${HF_HOME}"

python "${RUNNER}" \
    --input "${INPUT_JSONL}" \
    --label-map "${LABEL_MAP_JSON}" \
    --output "${OUTPUT_JSONL}" \
    --device cpu \
    "$@"
