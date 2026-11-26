#!/bin/bash
#SBATCH --job-name=alz-kg-oxigraph
#SBATCH --account=r00998
#SBATCH --partition=general
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=03:00:00
#SBATCH --output=alz-kg-oxigraph-%j.out
#SBATCH --error=alz-kg-oxigraph-%j.err

# Load the KG TTL into an Oxigraph store (CPU only).
# Usage: sbatch load_kg_oxigraph_quartz.slurm kg_release/v0_year2021
set -euo pipefail
RELEASE_DIR="${1:?Usage: sbatch $0 RELEASE_DIR}"
PYTHON_ENV="${PUBMEDBERT_ENV:-/N/slate/${USER}/envs/alz-spacy-scibert}"

module purge
module load gnu/12.2.0
module load python/gpu/3.12.5
cd "${SLURM_SUBMIT_DIR}"
source "${PYTHON_ENV}/bin/activate"
python -c "import pyoxigraph" 2>/dev/null || pip install --quiet "pyoxigraph>=0.4"

python -u load_kg_oxigraph.py --ttl "${RELEASE_DIR}/alzheimers_kg.ttl" --store "${RELEASE_DIR}/oxigraph_store"
python -u query_kg.py --store "${RELEASE_DIR}/oxigraph_store" top-facts --limit 15
