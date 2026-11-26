#!/bin/bash
#SBATCH --job-name=alz-rel-teacher
#SBATCH --account=r00998
#SBATCH --partition=h100-multi
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:h100:1
#SBATCH --mem=96G
#SBATCH --time=10:00:00
#SBATCH --output=alz-rel-teacher-%j.out
#SBATCH --error=alz-rel-teacher-%j.err

# Usage: sbatch run_relation_teacher_quartz.slurm OUTPUT_JSONL INPUT_JSONL [INPUT_JSONL ...] [-- extra options]
# Example extra options: -- --limit 20   (smoke test)   or   -- --model Qwen/Qwen2.5-32B-Instruct

set -euo pipefail

if (( $# < 2 )); then
    echo "Usage: sbatch $0 OUTPUT_JSONL INPUT_JSONL [INPUT_JSONL ...] [-- extra options]" >&2
    exit 2
fi

OUTPUT_JSONL="$1"
shift
INPUT_ARGS=()
while (( $# > 0 )) && [[ "$1" != "--" ]]; do
    if [[ ! -f "$1" ]]; then
        echo "Input not found: $1" >&2
        exit 2
    fi
    INPUT_ARGS+=(--input "$1")
    shift
done
[[ "${1:-}" == "--" ]] && shift

RUNNER="${SLURM_SUBMIT_DIR}/run_relation_teacher.py"
PYTHON_ENV="${RELATION_TEACHER_ENV:-/N/slate/${USER}/envs/qwen-vllm}"

module purge
module load gnu/12.2.0
module load python/gpu/3.12.5

for required in "${RUNNER}" "${SLURM_SUBMIT_DIR}/prepare_relation_review_packets.py" \
    "${SLURM_SUBMIT_DIR}/relation_schema.json" \
    "${SLURM_SUBMIT_DIR}/RELATION_ANNOTATION_GUIDELINES_V1.md"; do
    if [[ ! -f "${required}" ]]; then
        echo "Required file not found: ${required}" >&2
        exit 2
    fi
done
if [[ ! -f "${PYTHON_ENV}/bin/activate" ]]; then
    echo "Python environment not found: ${PYTHON_ENV} (see setup steps)" >&2
    exit 2
fi
source "${PYTHON_ENV}/bin/activate"

export HF_HOME="${HF_HOME:-/N/slate/${USER}/huggingface}"
export TOKENIZERS_PARALLELISM=false
export VLLM_WORKER_MULTIPROC_METHOD=spawn

echo "CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-<unset>}"
nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader

cd "${SLURM_SUBMIT_DIR}"
python "${RUNNER}" "${INPUT_ARGS[@]}" --output "${OUTPUT_JSONL}" "$@"
