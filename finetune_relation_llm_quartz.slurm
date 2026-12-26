#!/bin/bash
#SBATCH --job-name=alz-rel-llm
#SBATCH --account=r00998
#SBATCH --partition=h100-single
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:h100:1
#SBATCH --mem=160G
#SBATCH --time=04:00:00
#SBATCH --array=0-3
#SBATCH --output=alz-rel-llm-%A_%a.out
#SBATCH --error=alz-rel-llm-%A_%a.err

# Fine-tune Qwen2.5-32B (LoRA) to judge relations. Four tasks, each holding out a different quarter of the papers.
# Once, on the login node (kept outside the vLLM environment, so that stays as it is):
#   source /N/slate/$USER/envs/qwen-vllm/bin/activate
#   pip install --no-deps --target /N/slate/$USER/pylibs/peft peft accelerate
# Usage: sbatch finetune_relation_llm_quartz.slurm     (try one first: sbatch --array=0 ...)
set -euo pipefail
OUT="${OUT:-models/relation_llm_v1}"
MODEL="${MODEL:-Qwen/Qwen2.5-32B-Instruct}"
REFERENCE="${REFERENCE:-relation_reference/train_relations_silver_v1.jsonl}"
FOLD="${SLURM_ARRAY_TASK_ID:-0}"
module purge
module load gnu/12.2.0
module load python/gpu/3.12.5
cd "${SLURM_SUBMIT_DIR}"
for f in "${REFERENCE}" corrections_v1/key.jsonl corrections_v2/key.jsonl corrections_v1/gpt corrections_v1/claude \
    corrections_v2/gpt corrections_v2/claude finetune_relation_llm.py relation_corrections.py relation_schema.json; do
    [[ -e "$f" ]] || { echo "Missing: $f" >&2; exit 2; }
done
source "${QWEN_ENV:-/N/slate/${USER}/envs/qwen-vllm}/bin/activate"
export PYTHONPATH="${PEFT_LIB:-/N/slate/${USER}/pylibs/peft}:${PYTHONPATH:-}"
export HF_HOME="${HF_HOME:-/N/slate/${USER}/huggingface}" HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
python -c 'import torch, transformers, peft; print(torch.__version__, transformers.__version__, peft.__version__); assert torch.cuda.is_available()'
python finetune_relation_llm.py train --model "${MODEL}" --fold "${FOLD}" --folds 4 --reference "${REFERENCE}" \
    --judged corrections_v1 --judged corrections_v2 --output-dir "${OUT}/fold${FOLD}"
echo "ALL DONE"
