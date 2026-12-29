#!/usr/bin/env bash
# Partie exécutée sur le serveur GPU, appelée par gpu.sh. Ne supprime jamais rien : le serveur est jetable.
#   activer <base> <dossier reçu> <version> : installe, démarre, vérifie, et revient en arrière en cas d'échec
#   etat <base>
set -euo pipefail
action="$1" BASE="$2" RUN="$2/run"
export PATH="$HOME/.local/bin:$PATH" HF_HOME="${HF_HOME:-$BASE/hf}" VLLM_NO_USAGE_STATS=1 DO_NOT_TRACK=1

vivant() { # nom : le processus enregistré existe, et c'est bien le nôtre
    local pid
    pid="$(cat "$RUN/$1.pid" 2>/dev/null)" || return 1
    [ -n "$pid" ] && [ -r "/proc/$pid/cmdline" ] || return 1
    [[ "$(tr '\0' ' ' <"/proc/$pid/cmdline")" == *"$(cat "$RUN/$1.cmd")"* ]]
}

arreter() { # nom : arrête le processus et ses enfants
    local pid
    vivant "$1" || return 0
    pid="$(cat "$RUN/$1.pid")"
    kill -TERM -- "-$pid" 2>/dev/null || true
    for _ in $(seq 30); do
        kill -0 -- "-$pid" 2>/dev/null || return 0
        sleep 1
    done
    kill -KILL -- "-$pid" 2>/dev/null || true
}

demarrer() { # nom, adresse à attendre, délai, commande...
    local nom="$1" url="$2" delai="$3" debut=$SECONDS pid
    shift 3
    echo "$*" >"$RUN/$nom.cmd"
    setsid nohup "$@" >"$RUN/$nom.log" 2>&1 </dev/null 9>&- &
    pid=$!
    echo "$pid" >"$RUN/$nom.pid"
    until curl -fsS --max-time 5 -o /dev/null "$url" 2>/dev/null; do
        if ! kill -0 "$pid" 2>/dev/null || [ $((SECONDS - debut)) -gt "$delai" ]; then
            echo "ÉCHEC : $nom ne démarre pas" >&2
            tail -n 30 "$RUN/$nom.log" >&2
            return 1
        fi
        sleep 2
    done
    echo "$nom prêt en $((SECONDS - debut)) s"
}

preparer() { # version : outils et modèle fusionné ; ne touche pas au service en marche
    local v="$BASE/versions/$1" outils sha modele
    outils="$BASE/outils/$(sha256sum "$v/deploiement/exigences-gpu.txt" | cut -c1-12)"
    if [ -z "${CHSA_PYTHON:-}" ] && [ ! -f "$outils/complet" ]; then
        command -v uv >/dev/null || curl -LsSf https://astral.sh/uv/install.sh | sh
        uv venv -q --allow-existing --python 3.12 "$outils" || return 1
        uv pip install -q --python "$outils/bin/python" -r "$v/deploiement/exigences-gpu.txt" || return 1
        touch "$outils/complet"
    fi
    echo "${CHSA_PYTHON:-$outils/bin/python}" >"$v/PYTHON"
    sha="$(cut -d/ -f1 "$v/ADAPTATEUR")"
    modele="$BASE/modeles/$sha"
    if [ ! -f "$modele/version.json" ]; then
        PYTHONPATH="$v/src" "$(cat "$v/PYTHON")" -m chsa_triage.entrainement.fusion \
            "$BASE/adaptateurs/$(cat "$v/ADAPTATEUR")" "$modele.$1" || return 1
        mv "$modele.$1" "$modele"
    fi
}

servir() { # version : vLLM ne redémarre que si le modèle ou les outils changent
    local v="$BASE/versions/$1" python modele voulu commande
    python="$(cat "$v/PYTHON")"
    modele="$BASE/modeles/$(cut -d/ -f1 "$v/ADAPTATEUR")"
    voulu="$python $modele"
    CHSA_VERSION_MODELE="$("$python" -c 'import json, sys; print(json.load(open(sys.argv[1]))["version"])' "$modele/version.json")" || return 1
    export CHSA_VERSION_MODELE PYTHONPATH="$v/src" CHSA_URL_VLLM=http://127.0.0.1:8000/v1
    export CHSA_CLE_API_FICHIER="$BASE/secrets/cle_api" CHSA_CLE_VLLM_FICHIER="$BASE/secrets/cle_vllm"
    export CHSA_JOURNAL="$BASE/donnees/audit.jsonl"
    arreter api
    if ! vivant vllm || [ "$(cat "$RUN/vllm.modele" 2>/dev/null)" != "$voulu" ]; then
        arreter vllm
        commande=("$python" -m vllm.entrypoints.cli.main serve "$modele" --served-model-name chsa-triage
            --max-model-len 4096 --gpu-memory-utilization 0.80 --host 127.0.0.1 --port 8000)
        [ -z "${CHSA_COMMANDE_VLLM:-}" ] || read -ra commande <<<"$CHSA_COMMANDE_VLLM"
        VLLM_API_KEY="$(cat "$BASE/secrets/cle_vllm")" demarrer vllm http://127.0.0.1:8000/health 900 "${commande[@]}" || return 1
        echo "$voulu" >"$RUN/vllm.modele"
    fi
    demarrer api http://127.0.0.1:8080/pret 90 "$python" -m uvicorn chsa_triage.api.application:creer --factory \
        --host 127.0.0.1 --port 8080 --no-access-log || return 1
    CHSA_CLE_API="$(cat "$BASE/secrets/cle_api")" bash "$v/deploiement/verifier.sh" http://127.0.0.1:8080 || return 1
}

case "$action" in
activer)
    recu="$3" nouvelle="$4" ancienne=""
    mkdir -p "$RUN" "$BASE"/{versions,outils,modeles,secrets,donnees}
    chmod 700 "$BASE/secrets" "$BASE/donnees"
    exec 9>"$RUN/verrou"
    flock -n 9 || { echo "Un déploiement est déjà en cours" >&2; exit 1; }
    for nom in cle_api cle_vllm; do
        [ -s "$BASE/secrets/$nom" ] ||
            (umask 077 && head -c 32 /dev/urandom | base64 | tr '+/' '-_' | tr -d '=\n' >"$BASE/secrets/$nom")
    done
    [ ! -L "$BASE/actuel" ] || ancienne="$(basename "$(readlink -f "$BASE/actuel")")"
    mv "$recu" "$BASE/versions/$nouvelle"
    cp "$BASE/adaptateur" "$BASE/versions/$nouvelle/ADAPTATEUR"
    preparer "$nouvelle" || { echo "ÉCHEC de la préparation : le service en marche n'a pas été touché" >&2; exit 1; }
    if servir "$nouvelle"; then
        ln -sfn "$BASE/versions/$nouvelle" "$BASE/actuel"
        echo "Déployé : $nouvelle"
        exit 0
    fi
    echo "ÉCHEC de $nouvelle" >&2
    if [ -n "$ancienne" ]; then
        echo "Retour à $ancienne" >&2
        servir "$ancienne" && echo "Ancienne version rétablie" >&2
    else
        arreter api
    fi
    exit 1
    ;;
etat)
    echo "Version : $(basename "$(readlink -f "$BASE/actuel")")"
    for nom in vllm api; do
        if vivant "$nom"; then echo "$nom : en marche"; else echo "$nom : ARRÊTÉ"; fi
    done
    curl -sS --max-time 5 -o /dev/null -w 'Service prêt : %{http_code}\n' http://127.0.0.1:8080/pret || true
    df -h "$BASE" | tail -n 1
    ;;
esac
