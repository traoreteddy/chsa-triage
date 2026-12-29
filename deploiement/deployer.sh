#!/usr/bin/env bash
# Déploie une image sur le serveur et revient à la précédente si la vérification échoue.
#   bash deploiement/deployer.sh ghcr.io/compte/chsa-triage-api@sha256:...
set -euo pipefail
cd "$(dirname "$0")"
nouvelle="${1:?image à déployer}"
ancienne="$(sed -n 's/^CHSA_IMAGE=//p' .env)"

activer() {
    sed -i "s|^CHSA_IMAGE=.*|CHSA_IMAGE=$1|" .env
    docker compose pull --quiet api && docker compose up -d --wait --wait-timeout 420
}
verifier() {
    port="$(sed -n 's/^CHSA_PORT_LOCAL=//p' .env)"
    bash verifier.sh "http://127.0.0.1:${port:-8080}"
}

if activer "$nouvelle" && verifier; then
    echo "Déployé : $nouvelle"
else
    echo "Échec. Retour à $ancienne" >&2
    activer "$ancienne" && verifier
    exit 1
fi
