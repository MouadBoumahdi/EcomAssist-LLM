#!/usr/bin/env bash
# Lance tout le travail GPU sur une machine louée (Vast.ai) :
#   1. préparer les données
#   2. entraîner LoRA
#   3. entraîner QLoRA
#   4. évaluer les modèles (BLEU, ROUGE, BERTScore)
#   5. mettre les résultats dans un fichier zip à télécharger
#
# Utilisation (depuis le dossier du projet) :
#   QUICK_TEST=1 bash scripts/vast_train.sh   # petit essai, ~5-10 minutes
#   bash scripts/vast_train.sh                # entraînement complet
#   RESUME=1 bash scripts/vast_train.sh       # reprendre après une coupure

set -euo pipefail  # s'arrêter à la première erreur

cd "$(dirname "$0")/.."

QUICK_TEST="${QUICK_TEST:-0}"
RESUME="${RESUME:-0}"

# Sur Vast, la commande s'appelle souvent "python3" et pas "python".
if command -v python3 >/dev/null 2>&1; then
    PY=python3
else
    PY=python
fi

# Lire le fichier .env s'il existe (HF_TOKEN facultatif).
if [ -f .env ]; then
    set -a
    # shellcheck disable=SC1091
    source .env
    set +a
fi

# Vérifier qu'il y a bien un GPU avant de commencer.
"$PY" -c "import torch, sys; ok = torch.cuda.is_available(); print('GPU :', torch.cuda.get_device_name(0) if ok else 'AUCUN'); sys.exit(0 if ok else 1)" \
    || { echo "Pas de GPU NVIDIA détecté : arrêt."; exit 1; }

if [ "$QUICK_TEST" = "1" ]; then
    echo "=== MODE ESSAI RAPIDE (QUICK_TEST=1) ==="
    OUT="outputs/quick_test"
    TRAIN_ARGS=(--max-train-samples 400 --max-eval-samples 50 --max-steps 25 --eval-steps 10)
    EVAL_ARGS=(--num-samples 20 --human-eval-questions 5)
else
    echo "=== ENTRAÎNEMENT COMPLET ==="
    OUT="outputs"
    TRAIN_ARGS=()
    EVAL_ARGS=()
fi

RESUME_ARGS=()
if [ "$RESUME" = "1" ]; then
    RESUME_ARGS=(--resume)
fi

LORA_DIR="$OUT/lora_qwen2.5_1.5b"
QLORA_DIR="$OUT/qlora_qwen2.5_1.5b"
EVAL_DIR="$OUT/evaluation"

echo "=== 1/5 Préparation des données ==="
if [ -f data/processed/train.jsonl ]; then
    echo "Données déjà prêtes, on passe."
else
    "$PY" src/customer_support_llm/data/prepare_dataset.py
fi

echo "=== 2/5 Entraînement LoRA ==="
if [ -f "$LORA_DIR/adapter/adapter_config.json" ]; then
    echo "Adaptateur LoRA déjà présent, on passe."
else
    "$PY" src/customer_support_llm/training/train_lora.py \
        --output-dir "$LORA_DIR" "${TRAIN_ARGS[@]}" "${RESUME_ARGS[@]}"
fi

echo "=== 3/5 Entraînement QLoRA ==="
if [ -f "$QLORA_DIR/adapter/adapter_config.json" ]; then
    echo "Adaptateur QLoRA déjà présent, on passe."
else
    "$PY" src/customer_support_llm/training/train_qlora.py \
        --output-dir "$QLORA_DIR" "${TRAIN_ARGS[@]}" "${RESUME_ARGS[@]}"
fi

echo "=== 4/5 Évaluation ==="
"$PY" src/customer_support_llm/evaluation/evaluate_models.py \
    --output-dir "$EVAL_DIR" \
    --lora-adapter "$LORA_DIR/adapter" \
    --qlora-adapter "$QLORA_DIR/adapter" \
    "${EVAL_ARGS[@]}"

echo "=== 5/5 Création du zip des résultats ==="
# On garde les adaptateurs, les résumés et l'évaluation, pas les checkpoints
# (lourds et inutiles une fois l'entraînement fini).
ZIP_NAME="results_$(date +%Y%m%d_%H%M).zip"
"$PY" - "$OUT" "$ZIP_NAME" <<'PY'
import sys
import zipfile
from pathlib import Path

out_dir, zip_name = Path(sys.argv[1]), sys.argv[2]
with zipfile.ZipFile(zip_name, "w", zipfile.ZIP_DEFLATED) as archive:
    for path in sorted(out_dir.rglob("*")):
        if path.is_file() and "checkpoints" not in path.parts:
            archive.write(path)
print(f"Résultats : {Path(zip_name).resolve()}")
PY

echo "Terminé. Télécharge $ZIP_NAME AVANT de détruire la machine."
