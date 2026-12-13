#!/usr/bin/env bash
# Installe les dépendances d'entraînement SANS toucher au PyTorch déjà présent
# sur la machine Vast.ai (il est déjà construit pour le bon CUDA).
#
# Utilisation (depuis le dossier du projet) :
#   bash scripts/vast_setup.sh

set -euo pipefail
cd "$(dirname "$0")/.."

# Sur Vast, la commande s'appelle souvent "python3" et pas "python".
if command -v python3 >/dev/null 2>&1; then
    PY=python3
else
    PY=python
fi
echo "Python utilisé : $(command -v "$PY") ($("$PY" --version))"

TORCH_VERSION="$("$PY" -c 'import torch; print(torch.__version__)' 2>/dev/null || true)"
if [ -z "$TORCH_VERSION" ]; then
    echo "PyTorch n'est pas installé pour $PY. Choisis le template PyTorch sur Vast.ai."
    exit 1
fi
echo "PyTorch déjà installé : $TORCH_VERSION (il ne sera pas modifié)"

# Un fichier de "contraintes" interdit à pip de changer la version de torch.
CONSTRAINTS="$(mktemp)"
echo "torch==$TORCH_VERSION" > "$CONSTRAINTS"

# "$PY -m pip" installe bien pour le même Python que celui qui a torch.
"$PY" -m pip install -r requirements-train.txt -c "$CONSTRAINTS"
rm -f "$CONSTRAINTS"

"$PY" -c "import torch; print('Après installation : torch', torch.__version__, '| GPU :', torch.cuda.is_available())"
