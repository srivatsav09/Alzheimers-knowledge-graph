#!/bin/bash
#SBATCH --job-name=alz-pubmedbert-run
#SBATCH --account=r00998
#SBATCH --partition=h100-multi
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:h100:1
#SBATCH --mem=32G
#SBATCH --time=12:00:00
#SBATCH --output=alz-pubmedbert-run-%j.out
#SBATCH --error=alz-pubmedbert-run-%j.err

set -euo pipefail

if (( $# < 3 )); then
    echo "Usage: sbatch $0 MODEL_DIR INPUT_JSONL OUTPUT_JSONL [inference options]" >&2
    exit 2
fi

MODEL_DIR="$1"
INPUT_JSONL="$2"
OUTPUT_JSONL="$3"
shift 3

RUNNER="${PUBMEDBERT_RUNNER:-${SLURM_SUBMIT_DIR}/run_pubmedbert_student.py}"
PYTHON_ENV="${PUBMEDBERT_ENV:-/N/slate/${USER}/envs/alz-spacy-scibert}"

module purge
module load gnu/12.2.0
module load python/gpu/3.12.5

for required in "${RUNNER}" "${INPUT_JSONL}" \
    "${MODEL_DIR}/student_config.json" "${MODEL_DIR}/span_label_head.pt"; do
    if [[ ! -f "${required}" ]]; then
        echo "Required file not found: ${required}" >&2
        exit 2
    fi
done
source "${PYTHON_ENV}/bin/activate"
PYTHON_SITE_PACKAGES=$(python -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])')
export LD_LIBRARY_PATH="${PYTHON_SITE_PACKAGES}/nvidia/cudnn/lib:${LD_LIBRARY_PATH:-}"

python "${RUNNER}" \
    --model "${MODEL_DIR}" \
    --input "${INPUT_JSONL}" \
    --output "${OUTPUT_JSONL}" \
    --device cuda \
    "$@"
