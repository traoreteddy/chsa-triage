#!/usr/bin/env bash
# À exécuter sur un serveur Linux avec GPU NVIDIA, depuis le dossier décompressé.
#
#   bash scripts/serveur.sh installer
#   bash scripts/serveur.sh essai
#   bash scripts/serveur.sh finir            # essais de réglages, choix, puis entraînements, en arrière-plan
#   bash scripts/serveur.sh lancer 43 44     # entraînements seulement, sans essais de réglages
#   bash scripts/serveur.sh suivre
#   bash scripts/serveur.sh emballer         # crée resultats.tar.gz à rapatrier
set -euo pipefail
cd "$(dirname "$0")/.."
export PATH="$HOME/.local/bin:$PATH"
OUTIL=.venv/bin/chsa-entrainer

# Deux entraînements en même temps saturent le GPU et écrivent dans les mêmes dossiers.
refuser_doublon() {
    if pgrep -f "$OUTIL" >/dev/null; then
        echo "Un entraînement tourne déjà. Pour suivre : bash scripts/serveur.sh suivre"
        exit 1
    fi
}

case "${1:-}" in
installer)
    command -v uv >/dev/null || curl -LsSf https://astral.sh/uv/install.sh | sh
    uv sync --locked --no-dev --group entrainement
    .venv/bin/python - <<'PY'
import sys
import torch
if not torch.cuda.is_available():
    sys.exit("PyTorch ne voit pas le GPU : le pilote NVIDIA est sans doute trop ancien. "
             f"Choisissez un serveur compatible CUDA {torch.version.cuda}.")
gpu = torch.cuda.get_device_properties(0)
print(f"GPU prêt : {gpu.name}, {gpu.total_memory / 2**30:.0f} Go")
PY
    ;;
essai)
    refuser_doublon
    $OUTIL tout --config configs/essai.toml
    ;;
lancer)
    shift
    [ $# -gt 0 ] || { echo "Indiquez au moins une graine, par exemple : lancer 43 44"; exit 1; }
    refuser_doublon
    # Une fois lancé, l'entraînement continue même si votre connexion est coupée.
    nohup $OUTIL tout --config configs/complet.toml --graines "$@" > entrainement.log 2>&1 &
    echo "Lancé (processus $!). Pour suivre : bash scripts/serveur.sh suivre"
    ;;
finir)
    refuser_doublon
    nohup $OUTIL finir --config configs/complet.toml --graines 43 44 > entrainement.log 2>&1 &
    echo "Lancé (processus $!). Pour suivre : bash scripts/serveur.sh suivre"
    ;;
suivre)
    tail -n 40 -f entrainement.log
    ;;
emballer)
    # Sans les checkpoints. La base MLflow garde un autre nom pour ne pas écraser celle du Mac.
    rm -rf mlflow-serveur && cp -r mlflow mlflow-serveur
    tar --exclude='checkpoint-*' -czf resultats.tar.gz models/complet* configs mlflow-serveur entrainement.log
    ls -lh resultats.tar.gz
    ;;
*)
    sed -n '2,9p' "$0"
    exit 1
    ;;
esac
