#!/usr/bin/env bash
# Vérifie un endpoint en marche, avec des cas fictifs.
set -euo pipefail
url="${1:-http://127.0.0.1:8080}"
cle="${CHSA_CLE_API:-$(cat "$(dirname "$0")/secrets/cle_api")}"
appeler() { curl -sS --max-time 40 -o /tmp/reponse.json -w '%{http_code}' -H "X-API-Key: $1" -H 'Content-Type: application/json' -d "$3" "$url$2"; }
attendre() { [ "$1" = "$2" ] || { echo "ÉCHEC $3 : $1 au lieu de $2"; cat /tmp/reponse.json; exit 1; }; echo "ok    $3"; }

attendre "$(curl -sS --max-time 10 -o /tmp/reponse.json -w '%{http_code}' "$url/pret")" 200 "service prêt"
attendre "$(appeler mauvaise /v1/triage '{"symptomes":"Rhume."}')" 401 "accès refusé sans la bonne clé"
attendre "$(appeler "$cle" /v1/triage '{"symptomes":"Rhume depuis deux jours, sans gêne."}')" 200 "triage d'un cas bénin"
attendre "$(appeler "$cle" /v1/triage '{"symptomes":"Bouche de travers, ne peut plus parler."}')" 200 "triage d'un AVC probable"
grep -q '"niveau":"urgence maximale"' /tmp/reponse.json || { echo "ÉCHEC : AVC non reconnu"; exit 1; }
echo "ok    signe d'alerte reconnu"
