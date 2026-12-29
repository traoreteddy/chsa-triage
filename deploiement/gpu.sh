#!/usr/bin/env bash
# Déploie l'API et le modèle sur un serveur GPU jetable, sans Docker (RunPod, par exemple).
# Lit .env à la racine, ou les mêmes variables dans l'environnement (GitHub Actions).
#
#   bash deploiement/gpu.sh installer    # nouveau serveur : envoie le modèle, puis déploie
#   bash deploiement/gpu.sh deployer     # met à jour le code ; le modèle reste sur le serveur
#   bash deploiement/gpu.sh etat
#   bash deploiement/gpu.sh tunnel       # ouvre http://127.0.0.1:8080 sur cette machine
#   bash deploiement/gpu.sh cle          # affiche la clé à donner aux testeurs
#   bash deploiement/gpu.sh github       # active le déploiement continu depuis GitHub
#   bash deploiement/gpu.sh desactiver   # à faire avant de supprimer le serveur
set -euo pipefail
cd "$(dirname "$0")/.."
if [ -f .env ]; then
    if git ls-files --error-unmatch .env >/dev/null 2>&1; then
        echo "ARRÊT : .env est suivi par Git. Retirez-le avec : git rm --cached .env" >&2
        exit 1
    fi
    set -a
    # shellcheck disable=SC1091
    . ./.env
    set +a
fi

action="${1:-}"
case "$action" in
installer | deployer | etat | tunnel | cle | github) ;;
desactiver)
    gh variable set DEPLOIEMENT_GPU --body non
    exit
    ;;
*)
    sed -n '2,11p' "$0"
    exit 1
    ;;
esac

: "${SERVEUR_HOTE:?absent : copiez deploiement/exemple-gpu.env en .env et remplissez-le}"
PORT="${SERVEUR_PORT:-22}"
CIBLE="${SERVEUR_UTILISATEUR:-root}@$SERVEUR_HOTE"
BASE="${CHSA_BASE:-/workspace/chsa}"
MOMENT="$(date -u +%Y%m%d-%H%M%S)"
SSH=(ssh -p "$PORT" -i "${SERVEUR_CLE_SSH:?chemin de la clé SSH}" -o BatchMode=yes -o IdentitiesOnly=yes
    -o ServerAliveInterval=30 -o ConnectTimeout=20 -o "StrictHostKeyChecking=${SERVEUR_VERIFICATION:-accept-new}")
distant() { "${SSH[@]}" "$CIBLE" "$1"; }
empreinte() { if command -v sha256sum >/dev/null; then sha256sum "$1"; else shasum -a 256 "$1"; fi | cut -c1-12; }

envoyer_modele() {
    local dossier="${ADAPTATEUR:?dossier final du modèle}" nom sha depot recu
    [ -f "$dossier/adapter_model.safetensors" ] || { echo "Modèle introuvable : $dossier" >&2; exit 1; }
    nom="$(basename "$dossier")"
    [ "$nom" != final ] || nom="$(basename "$(dirname "$dossier")")"
    sha="$(empreinte "$dossier/adapter_model.safetensors")"
    depot="$BASE/adaptateurs/$sha"
    recu="$BASE/recus/modele-$MOMENT"
    if distant "[ -d '$depot/$nom' ]"; then
        echo "Le modèle $nom-$sha est déjà sur le serveur"
    else
        echo "Envoi du modèle $nom-$sha"
        COPYFILE_DISABLE=1 tar -C "$dossier" -czf - . | distant "set -e; mkdir -p '$recu/$nom' '$BASE/adaptateurs'
            tar --warning=no-unknown-keyword -xzf - -C '$recu/$nom'
            [ \"\$(sha256sum '$recu/$nom/adapter_model.safetensors' | cut -c1-12)\" = '$sha' ]
            mv '$recu' '$depot'"
    fi
    distant "echo '$sha/$nom' > '$BASE/adaptateur'"
}

envoyer_code() {
    local commit recu
    commit="$(git rev-parse --short=12 HEAD)"
    recu="$BASE/recus/code-$MOMENT"
    [ -z "$(git status --porcelain -- src deploiement)" ] ||
        echo "Attention : seul le dernier commit est déployé, pas vos modifications en cours"
    if ! distant "[ -s '$BASE/adaptateur' ]"; then
        echo "Serveur injoignable ou sans modèle. Nouveau serveur : lancez « installer » depuis le Mac" >&2
        exit 1
    fi
    git archive HEAD src deploiement | distant "set -e; mkdir -p '$recu'; tar -xf - -C '$recu'
        bash '$recu/deploiement/gpu_distant.sh' activer '$BASE' '$recu' '$MOMENT-$commit'"
}

case "$action" in
installer)
    envoyer_modele
    envoyer_code
    ;;
deployer) envoyer_code ;;
etat) distant "bash '$BASE/actuel/deploiement/gpu_distant.sh' etat '$BASE'" ;;
cle) distant "cat '$BASE/secrets/cle_api'; echo" ;;
tunnel)
    echo "Ouvrez http://127.0.0.1:8080 (Ctrl + C pour fermer)"
    "${SSH[@]}" -N -o ExitOnForwardFailure=yes -L 8080:127.0.0.1:8080 "$CIBLE"
    ;;
github)
    # Clé réservée au déploiement : votre clé personnelle ne part jamais sur GitHub.
    cle="$HOME/.ssh/chsa_deploiement"
    [ -f "$cle" ] || ssh-keygen -q -t ed25519 -N "" -C chsa-deploiement -f "$cle"
    publique="$(cat "$cle.pub")"
    distant "mkdir -p ~/.ssh; grep -qxF '$publique' ~/.ssh/authorized_keys || echo '$publique' >> ~/.ssh/authorized_keys"
    hote="$SERVEUR_HOTE"
    [ "$PORT" = 22 ] || hote="[$SERVEUR_HOTE]:$PORT"
    connus="$(ssh-keygen -F "$hote" | grep -v '^#')"
    gh api --silent -X PUT "repos/{owner}/{repo}/environments/pilote"
    printf '%s' "$SERVEUR_HOTE" | gh secret set SERVEUR_HOTE --env pilote
    printf '%s' "$PORT" | gh secret set SERVEUR_PORT --env pilote
    printf '%s' "${SERVEUR_UTILISATEUR:-root}" | gh secret set SERVEUR_UTILISATEUR --env pilote
    gh secret set SERVEUR_CLE --env pilote <"$cle"
    printf '%s\n' "$connus" | gh secret set SERVEUR_CONNUS --env pilote
    gh variable set DEPLOIEMENT_GPU --body oui
    echo "Déploiement continu activé : chaque push sur main sera déployé si la CI est verte"
    ;;
esac
