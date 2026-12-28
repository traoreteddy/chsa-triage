# Justification du processus RGPD

> Document de travail à faire valider par le délégué à la protection des données (DPO) du CHSA. Il ne constitue pas un avis juridique.

## 1. Traitement

| Élément | Description |
|---|---|
| Finalité | Entraîner et évaluer un prototype d'aide au triage |
| Données | Questions d'examen, cas cliniques pédagogiques, fiches de santé, réponses de modèles |
| Origine | Quatre corpus publics ; aucune donnée de patient du CHSA |
| Personnes concernées | Aucune visée ; présence résiduelle possible de noms ou de coordonnées |
| Responsable du traitement, base légale | À compléter par le CHSA |
| Conservation | À fixer par le CHSA ; proposition : durée du POC |

**Minimisation.** Trois sous-corpus d'UltraMedical (ChatDoctor, MedInstruct-52k, Medical-Instruct-120k) contiennent des messages de patients avec noms, e-mails ou dates de naissance. Ils ont été écartés entièrement, plutôt que masqués.

## 2. Pourquoi anonymiser des corpus publics

Un texte public peut contenir un nom, une adresse ou un cas trop précis. Dans le domaine de la santé, une donnée rattachée à une personne serait une donnée sensible (article 9 du RGPD). Par ailleurs, un modèle de langage peut mémoriser et restituer ce qu'il a vu.

## 3. Anonymisation ou pseudonymisation

La [CNIL](https://www.cnil.fr/fr/lanonymisation-des-donnees-un-traitement-cle-pour-lopen-data) distingue les deux : des données pseudonymisées restent des données personnelles. Remplacer un nom par une étiquette ne suffit donc pas à prouver l'anonymat. Trois critères servent à le tester :

| Critère | Situation du corpus | Risque restant |
|---|---|---|
| Individualisation : isoler une personne | Noms, contacts et dates complètes masqués | Cas clinique rare et très détaillé |
| Corrélation : relier deux jeux | L'identifiant d'origine est conservé pour l'audit, et la source est publique | Lien possible avec le corpus source |
| Inférence : déduire une information | Âge et antécédents conservés, car utiles au triage | Faible si le cas est fictif |

Le Comité européen de la protection des données a adopté de nouvelles lignes directrices sur l'anonymisation le 7 juillet 2026 ([annonce de la CNIL](https://cnil.fr/fr/cepd-ia-generative-chaines-blocs)). Le délégué doit vérifier le dossier au regard de ce texte.

**Position proposée :** traiter le corpus comme potentiellement personnel tant que la relecture humaine et la validation du délégué n'ont pas eu lieu.

## 4. Méthode

| Niveau | Outil | Cible |
|---|---|---|
| 1 | Expressions régulières | E-mail, téléphone, NIR, date complète, adresse, nom après un titre |
| 2 | Presidio, `fr_core_news_md` et `en_core_web_md` | Noms de personnes, e-mail, IBAN |
| 3 | Filtre médical | Évite de masquer « Parkinson » ou « Augmentin » |
| 4 | Contrôle final | Retire toute ligne où un motif du niveau 1 subsiste |
| 5 | Relecture humaine | Cas douteux de `noms_a_relire.csv` |

**Pourquoi un filtre.** Utilisé seul, Presidio a pris pour des personnes « Babinski », « Modopar » et « A. Hépatite B ». Un nom suivi d'un terme comme « syndrome », ou présent dans `eponymes.txt`, est conservé. Un prénom connu, ou un nom inconnu du vocabulaire courant et précédé de « patient », « fils »..., est masqué, puis masqué partout dans le même texte. Un mot que les corpus écrivent aussi en minuscules (« thrombosis ») n'est pas traité comme un nom. Les autres cas sont laissés en l'état et signalés pour relecture.

**Stratégie retenue : `replace`.**

| Stratégie | Résultat | Avis |
|---|---|---|
| replace | Le patient [NOM], 54 ans | Retenue : phrase lisible, masquage visible |
| mask | Le patient \*\*\*\*\*\*\*\*\*\*\*, 54 ans | Révèle la longueur du nom |
| redact | Le patient , 54 ans | Casse la phrase, masquage invisible |

## 5. Qualité mesurée

**Sur des phrases inventées** (`make qualite`) : premier essai à 92,1 % d'identifiants masqués et 100 % de phrases médicales intactes, puis 100 % et 100 % après correction. Ce résultat est optimiste, car les règles ont été ajustées sur ces phrases.

**Sur les vraies données.** La version 1.0.0 obtenait 100 % sur ce banc, mais masquait à tort de nombreux termes médicaux. La relecture de tous les masquages a conduit à la version 1.1.0. Il reste quelques masquages à tort, surtout des noms de scientifiques. Le nombre de noms manqués n'est pas connu : seule la relecture humaine peut l'estimer.

## 6. Limites connues

- Un nom isolé, sans contexte, peut être signalé sans être masqué.
- Un nom que spaCy ne détecte pas n'est ni masqué ni signalé.
- Les lieux, établissements et professions ne sont pas masqués.

## 7. Mesures de protection

- `data/` est exclu de Git.
- `noms_a_relire.csv` contient des noms en clair (la colonne `priorite` indique quoi relire d'abord) : à garder en local et **à supprimer après relecture**. Il en va de même pour `data/raw`, qui contient les textes d'origine.
- Le journal d'audit ne contient que des empreintes et des comptes.
- Aucune publication avant vérification des licences et accord du délégué.

## 8. À valider

- [ ] Relecture de `noms_a_relire.csv` et de `relecture.csv`
- [ ] Licences de MedQuAD et de la copie de FrenchMedMCQA
- [ ] Base légale, responsable du traitement, durée de conservation
- [ ] Avis du délégué à la protection des données

Avant tout usage de données réelles de patients : examiner avec le délégué la nécessité d'une analyse d'impact (article 35) et d'un hébergement certifié HDS.
