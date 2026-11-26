#!/bin/bash
#SBATCH --job-name=alz-audit-v0
#SBATCH --account=r00998
#SBATCH --partition=h100-debug
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:h100:1
#SBATCH --mem=96G
#SBATCH --time=01:00:00
#SBATCH --output=alz-audit-v0-%j.out
#SBATCH --error=alz-audit-v0-%j.err

# v0 problem audit: (1) dev error analysis with the real pipeline, (2) full-KG problem counts + sample.
# Usage: sbatch audit_v0_quartz.slurm [RELEASE_DIR]
set -euo pipefail
RELEASE_DIR="${1:-kg_release/v0_year2021}"
NER_MODEL="${NER_MODEL:-models/alzheimers_pubmedbert_student_v1/model-last}"
REL_MODEL="${REL_MODEL:-models/alzheimers_relation_student_v1_finetuned/model-best}"
DEV_NER="${DEV_NER:-alzheimers_ner_dataset_v1/dev.jsonl}"
DEV_REL="${DEV_REL:-relation_review_v1_final/dev_relations_silver_v1.jsonl}"
PYTHON_ENV="${PUBMEDBERT_ENV:-/N/slate/${USER}/envs/alz-spacy-scibert}"
OUT=audit
module purge
module load gnu/12.2.0
module load python/gpu/3.12.5
cd "${SLURM_SUBMIT_DIR}"
for f in "${DEV_NER}" "${DEV_REL}" "${NER_MODEL}/student_config.json" "${REL_MODEL}/relation_config.json" \
    "${RELEASE_DIR}/relation_predictions.jsonl" "${RELEASE_DIR}/alzheimers_kg.facts.csv"; do
    [[ -f "$f" ]] || { echo "Missing: $f" >&2; exit 2; }
done
source "${PYTHON_ENV}/bin/activate"
export HF_HOME="${HF_HOME:-/N/slate/${USER}/huggingface}" TOKENIZERS_PARALLELISM=false
SITE=$(python -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])')
export LD_LIBRARY_PATH="${SITE}/nvidia/cudnn/lib:${LD_LIBRARY_PATH:-}"
mkdir -p "${OUT}"

echo "== 1. NER on dev at a low threshold (0.3) to study score bands"
python -u run_pubmedbert_student.py --model "${NER_MODEL}" --input "${DEV_NER}" \
    --output "${OUT}/dev_ner_low.jsonl" --threshold 0.3 --batch-size 16
python - "${OUT}/dev_ner_low.jsonl" "${OUT}/dev_ner_08.jsonl" <<'EOF'
import json, sys
with open(sys.argv[1], encoding="utf-8") as src, open(sys.argv[2], "w", encoding="utf-8") as dst:
    for line in src:
        r = json.loads(line)
        r["predictions"] = [p for p in r.get("predictions") or [] if float(p.get("score") or 0) >= 0.8]
        dst.write(json.dumps(r, ensure_ascii=False) + "\n")
EOF
echo "== 2. relation student on the NER>=0.8 entities (the real v0 pipeline)"
python -u predict_relations.py --ner-predictions "${OUT}/dev_ner_08.jsonl" --model-dir "${REL_MODEL}" \
    --output "${OUT}/dev_rel_pred.jsonl" --threshold 0.4
echo "== 3. dev error analysis"
python -u audit_v0_dev.py --gold-ner "${DEV_NER}" --ner-low "${OUT}/dev_ner_low.jsonl" --gold-rel "${DEV_REL}" \
    --rel-pred "${OUT}/dev_rel_pred.jsonl" --rel-config "${REL_MODEL}/relation_config.json" --output "${OUT}/v0_dev"
echo "== 4. full-KG problem audit"
python -u audit_kg_v0.py --release-dir "${RELEASE_DIR}" --output "${OUT}/v0_kg"
ls -lh "${OUT}"
