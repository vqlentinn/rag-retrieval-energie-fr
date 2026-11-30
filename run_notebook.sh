#!/bin/zsh
# Exécute le notebook complet en réutilisant le cache (embeddings, tokens spaCy, réécritures LLM).
# Usage : ./run_notebook.sh   (depuis la racine du dépôt). Journal : run.log
# Variables optionnelles : JUPYTER (chemin de jupyter), KERNEL (noyau Jupyter, défaut python3).
cd "$(dirname "$0")"
export HF_HUB_DOWNLOAD_TIMEOUT=120 HF_HUB_ETAG_TIMEOUT=60
if [ -z "$JUPYTER" ]; then
  for c in .venv/bin/jupyter ../.venv/bin/jupyter; do [ -x "$c" ] && JUPYTER=$c && break; done
  JUPYTER=${JUPYTER:-jupyter}
fi
echo "[$(date +%T)] exécution du notebook"
"$JUPYTER" nbconvert --to notebook --execute --inplace \
  --ExecutePreprocessor.kernel_name="${KERNEL:-python3}" --ExecutePreprocessor.timeout=7200 RAG_Energie_FR.ipynb
rc=$?
echo "[$(date +%T)] TERMINÉ code=$rc"
