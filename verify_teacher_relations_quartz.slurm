#!/bin/bash
#SBATCH --job-name=alz-rel-verify
#SBATCH --account=r00998
#SBATCH --partition=h100-debug
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:h100:1
#SBATCH --mem=96G
#SBATCH --time=01:00:00
#SBATCH --output=alz-rel-verify-%j.out
#SBATCH --error=alz-rel-verify-%j.err

# Second-pass check of teacher relations, then the usual filter.
# Usage: sbatch verify_teacher_relations_quartz.slurm RAW_TEACHER_JSONL OUTPUT_PREFIX [-- extra options]
#   dev:   sbatch verify_teacher_relations_quartz.slurm relation_teacher_v1/qwen32b_v2_dev.jsonl relation_teacher_v1/dev_v3
#   train: sbatch --partition=h100-single --time=04:00:00 verify_teacher_relations_quartz.slurm \
#              relation_teacher/qwen32b_v2_train.jsonl relation_teacher_v1/train_v3
# Writes OUTPUT_PREFIX.verified.jsonl and OUTPUT_PREFIX.verified.filtered.jsonl
set -euo pipefail
INPUT="${1:?raw teacher JSONL}"; PREFIX="${2:?output prefix}"; shift 2
[[ "${1:-}" == "--" ]] && shift
PYTHON_ENV="${RELATION_TEACHER_ENV:-/N/slate/${USER}/envs/qwen-vllm}"
module purge
module load gnu/12.2.0
module load python/gpu/3.12.5
cd "${SLURM_SUBMIT_DIR}"
[[ -f "${INPUT}" ]] || { echo "Input not found: ${INPUT}" >&2; exit 2; }
source "${PYTHON_ENV}/bin/activate"
export HF_HOME="${HF_HOME:-/N/slate/${USER}/huggingface}" TOKENIZERS_PARALLELISM=false VLLM_WORKER_MULTIPROC_METHOD=spawn
mkdir -p "$(dirname "${PREFIX}")"
python -u verify_teacher_relations.py --input "${INPUT}" --output "${PREFIX}.verified.jsonl" "$@"
python -u filter_teacher_relations.py --input "${PREFIX}.verified.jsonl" --output "${PREFIX}.verified.filtered.jsonl"
