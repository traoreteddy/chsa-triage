#!/usr/bin/env bash
# Crée les clés du service, une seule fois. Elles ne quittent pas cette machine.
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p secrets
for nom in cle_api cle_vllm; do
    if [ ! -s "secrets/$nom" ]; then
        python3 -c 'import secrets; print(secrets.token_urlsafe(32))' > "secrets/$nom"
        echo "secrets/$nom créée"
    fi
done
# Le dossier protège les clés ; les fichiers doivent rester lisibles par l'utilisateur du conteneur.
chmod 700 secrets && chmod 644 secrets/*
echo "Pour lire la clé à donner aux testeurs : cat deploiement/secrets/cle_api"
