#!/usr/bin/env bash
# Test du vrai modèle avec vLLM sur le serveur GPU, en arrière-plan. À lancer après l'entraînement.
# Placez 04_vllm_colab.ipynb dans le même dossier que ce script.
#
#   bash vllm_serveur.sh lancer <adaptateur>   # dossier « final » d'un modèle
#   bash vllm_serveur.sh etat
#   bash vllm_serveur.sh emballer              # crée resultats-vllm.tar.gz
set -euo pipefail
ICI=$(cd "$(dirname "$0")" && pwd)
export PATH="$HOME/.local/bin:$PATH"
TRAVAIL="$ICI/vllm-test"

case "${1:-}" in
lancer)
    [ -f "${2:-}/adapter_model.safetensors" ] || { echo "Adaptateur introuvable : ${2:-}"; exit 1; }
    if pgrep -f "[n]bconvert.*04_vllm" >/dev/null; then echo "Le test tourne déjà"; exit 1; fi
    mkdir -p "$TRAVAIL/sortie" "$TRAVAIL/travail"
    CHSA_ADAPTATEUR=$(cd "$2" && pwd)
    export CHSA_ADAPTATEUR CHSA_DRIVE="$TRAVAIL/sortie" CHSA_TRAVAIL="$TRAVAIL/travail"
    export CHSA_LIEU="${CHSA_LIEU:-RunPod}" CHSA_PRECISION="${CHSA_PRECISION:-bfloat16}"
    nohup uv run --no-project --python 3.12 --with pip --with ipykernel --with nbconvert \
        jupyter nbconvert --to notebook --execute "$ICI/04_vllm_colab.ipynb" \
        --output "$TRAVAIL/sortie/04_execute.ipynb" --ExecutePreprocessor.timeout=3600 >"$TRAVAIL/test.log" 2>&1 &
    echo "Lancé. Pour suivre : bash vllm_serveur.sh etat"
    ;;
etat)
    if pgrep -f "[n]bconvert.*04_vllm" >/dev/null; then
        echo "EN COURS"
    elif [ -f "$TRAVAIL/sortie/04_execute.ipynb" ]; then
        echo "TERMINÉ"
    else
        echo "ÉCHEC"
        tail -n 40 "$TRAVAIL/test.log"
        tail -n 40 "$TRAVAIL/travail/vllm.log" 2>/dev/null || true
        exit 1
    fi
    find "$TRAVAIL/sortie" -name "*.md" | sort
    ;;
emballer)
    tar -C "$TRAVAIL/sortie" -czf "$ICI/resultats-vllm.tar.gz" .
    ls -lh "$ICI/resultats-vllm.tar.gz"
    ;;
*)
    sed -n '2,7p' "$0"
    exit 1
    ;;
esac
