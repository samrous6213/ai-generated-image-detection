# Réponse à la review — EfficientNet-B0 Baseline

> **Échange technique suite à la review de Nezha (C) sur la PR de la seconde approche.**
> Date : 07-12-2026

## 1. Contexte
La PR d'EfficientNet-B0 a soulevé des questions légitimes de la part de Nezha concernant la `Val Loss` plus basse que la `Train Loss` et le score très élevé de 99,43%. Voici les clarifications apportées par Amrous Sara (A).

## 2. Réponses aux points d'attention

### 2.1. Risque de fuite de données (split)
**Question :** Le split est-il fait par image ou par source ?
**Réponse :** Le split est fait **par source** (générateur). Le script `genimage_split.py` isole d'abord toutes les images de GLIDE dans `test_ood`. Ensuite, les images réelles et synthétiques de SD v1.4 et BigGAN sont réparties en train/val/test_std. Le script `audit_split.py` garantit qu'aucun `original_id` n'est présent dans deux ensembles. **Il n'y a pas de fuite de données entre train et val.**

### 2.2. Pattern `Val Loss < Train Loss`
**Question :** Pourquoi la perte de validation est-elle plus faible que la perte d'entraînement ?
**Réponse :** C'est un comportement normal dans PyTorch. 
- Pendant l'entraînement (`model.train()`), le `Dropout` est actif (ce qui pénalise le modèle) et le `BatchNorm` utilise les statistiques du batch courant.
- Pendant la validation (`model.eval()`), le `Dropout` est désactivé et le `BatchNorm` utilise les statistiques globales accumulées.
Le modèle est donc "plus complet" et plus performant en validation, ce qui explique une loss plus basse. L'écart s'explique aussi par le fait que la `Train Loss` est une moyenne calculée sur des batchs successifs où le modèle est encore en train d'apprendre.

### 2.3. Score élevé (99,43%)
**Question :** Ce score est-il réaliste ?
**Réponse :** Ce score est élevé, mais cohérent avec la tâche. Les générateurs SD v1.4 et BigGAN laissent des artefacts de génération très marqués. De plus, le fait que les sources d'entraînement et de validation soient les mêmes rend la tâche plus facile. 
**C'est précisément pour cette raison que le test OOD sur GLIDE (Phase 6) est crucial.** Il déterminera si ce score reflète une réelle capacité de généralisation ou un simple apprentissage d'artefacts spécifiques.

## 3. Note sur le matériel
L'entraînement a été réalisé sur le Mac M1 Pro d'Amrous Sara (via MPS) et non sur le PC de Bellarha Salma, en raison de contraintes matérielles (absence de GPU). Cependant, **les conditions d'expérimentation (28k images, 10 époques, mêmes hyperparamètres) sont strictement identiques** à celles prévues pour la baseline.

## 4. Conclusion
Les points soulevés sont des questions de validation légitimes, mais le code et le protocole sont corrects. La PR est approuvée pour merge, en attendant les résultats de l'évaluation OOD de la Phase 6.
