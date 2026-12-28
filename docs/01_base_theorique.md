# Base théorique : post-training d'un LLM (POC triage CHSA)

Source principale : [Post-training 101](https://tokens-for-thoughts.notion.site/post-training-101), Fang et Sankararaman, 2025. La section LoRA et la formule DPO complètent le cours.

## 1. Vue d'ensemble

| Étape | Ce que le modèle apprend | Données | Au CHSA |
|---|---|---|---|
| Pré-entraînement | Prédire le token suivant | Textes bruts | Déjà fait (Qwen3-1.7B-Base) |
| SFT | Imiter une bonne réponse | (instruction, réponse) | Semaine 2 |
| DPO | Préférer une réponse à une autre | (prompt, chosen, rejected) | Semaine 3 |
| RL (PPO, GRPO) | Maximiser une récompense | Prompts + récompense | Hors périmètre |

## 2. SFT

$$L_{SFT} = -\frac{1}{T}\sum_{t=1}^{T} \log p_\theta(y_t \mid x, y_{<t})$$

Exemple : probabilités 0,5 / 0,8 / 0,9 sur les bons tokens, donc perte = (0,69 + 0,22 + 0,11) / 3 ≈ 0,34.

- Même perte qu'au pré-entraînement : seules les données changent.
- Masque d'attention : cache le padding. Masque de perte : exclut des tokens de la perte (padding, souvent prompt).
- Token de fin : nécessaire pour que le modèle apprenne à s'arrêter.
- Surapprentissage et oubli : petit learning rate, early stopping, jeu de validation.

## 3. LoRA

$$W' = W + \frac{\alpha}{r} B A$$

W est gelée, seules A et B sont entraînées. Pour une matrice 2048 x 2048 et r = 16 : 65 536 paramètres au lieu de 4 194 304 (1,6 %).
LoRA est une façon d'entraîner, compatible avec le SFT comme avec le DPO.

## 4. DPO

$$m = [\log\pi(y_w) - \log\pi_{ref}(y_w)] - [\log\pi(y_l) - \log\pi_{ref}(y_l)]$$
$$L_{DPO} = -\log\sigma(\beta\, m)$$

- y_w = chosen, y_l = rejected ; pi_ref = copie gelée du modèle SFT.
- beta grand = modèle plus proche de la référence.
- Exemple (beta = 0,1) : m = 0 donne 0,69 ; m = 5 donne 0,47.
- Limite : la préférence est relative. Si les deux réponses sont fausses, la moins mauvaise est renforcée.

## 5. RL

- RLHF : préférences humaines. RLAIF : préférences d'une IA. RLVR : vérification automatique.
- PPO utilise un critique ; GRPO le remplace par la moyenne d'un groupe de réponses.
- DPO : ni critique, ni modèle de récompense.

## 6. Évaluation

- Vérité terrain : QCM, niveau de triage.
- LLM juge : clarté des explications (biais possible vers les réponses longues).
- Experts humains : sécurité clinique.
- Métrique à surveiller en priorité : rappel sur les urgences maximales (sous-triage).

## 7. Points de vigilance du projet

1. UltraMedical-Preference : préférences classées par GPT-4, seul le test est corrigé par des experts.
2. Ce corpus est en anglais : prévoir des paires DPO en français.
3. Les corpus cités ne sont pas des données de triage : créer des cas sur 3 niveaux, validés par un clinicien.
4. UltraMedical reprend des prompts de MedQuAD : dédupliquer avant la séparation train/test.

## 8. Mes réponses

1. Pourquoi faire le SFT avant le DPO, et pas l'inverse ?

2. La perte DPO reste à 0,69 : que se passe-t-il ?

3. « Douleur thoracique irradiant dans le bras gauche, sueurs » : une réponse chosen, une rejected, et ce qui rend la seconde instructive.
