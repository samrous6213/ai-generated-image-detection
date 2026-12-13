# Contribution Membre C à `literature_review.md` : métriques, robustesse, évaluation

> Section à fusionner dans `docs/literature_review.md`. Les passages marqués **[À LIRE/COMPLÉTER]** demandent de
> consulter l'article cité et de noter : problématique, données, modèle, protocole, métriques, résultats, limites.
> Ne jamais présenter un résultat publié comme un résultat du projet.

## 1. Métriques de classification binaire
Convention du projet : 0 = real, 1 = fake (classe positive).

| Métrique | Définition | Lecture dans ce projet |
|---|---|---|
| Accuracy | (TP+TN)/N | Trompeuse si classes déséquilibrées ; sur un test OOD ne contenant que des fakes, elle égale le recall |
| Precision | TP/(TP+FP) | Parmi les images prédites « IA », part réellement générée |
| Recall | TP/(TP+FN) | Part des images IA détectées ; **métrique clé sur un générateur inconnu** |
| F1 | moyenne harmonique precision/recall | Compromis ; dépend du seuil |
| Matrice de confusion | TN, FP, FN, TP | Distingue faux positifs (réel→IA) et faux négatifs (IA→réel), qui n'ont pas le même coût |
| ROC-AUC | aire sous la courbe TPR(FPR) | Indépendante du seuil ; mesure la **séparabilité** des scores. Non définie si une seule classe |

Points d'attention :
- ROC-AUC et seuil : un AUC élevé avec une accuracy faible indique souvent un **seuil mal calibré** sur le nouveau générateur (scores bien ordonnés mais décalés). À distinguer d'un vrai échec de séparation (AUC ≈ 0,5).
- Le seuil se choisit sur la validation uniquement (Youden ou F1), jamais sur le test ni sur le générateur C.
- Rapporter les métriques **par source** et par condition, pas seulement une moyenne globale.
- Avec peu d'images, ajouter un intervalle de confiance (bootstrap) pour ne pas sur-interpréter de petites différences.
- Ressources : scikit-learn (`sklearn.metrics`, guide « Model evaluation »), Matplotlib.

## 2. Évaluation hors distribution (OOD)
- Principe : tester sur un générateur absent de l'entraînement **et** de la validation ; le choix du modèle et du seuil ne doit pas voir ce générateur.
- Le test OOD n'est confirmatoire qu'une seule fois : toute modification après consultation le rend exploratoire.
- Risques de biais : artefacts de dataset (résolution, format, compression différents entre réel et fake), doublons entre splits.
- **[À LIRE/COMPLÉTER]** GenImage (protocole cross-generator), travaux NeurIPS 2024 sur la généralisation des détecteurs, AIGIBench (NeurIPS 2025, Datasets & Benchmarks) : relever les protocoles, métriques et limites.

## 3. Robustesse aux transformations
- Transformations courantes en ligne : compression JPEG, redimensionnement, flou, bruit, recadrage.
- Protocole : copies transformées des images de test, mêmes paramètres pour les deux classes, modèle figé, comparaison à la condition originale (Δ accuracy, Δ AUC).
- Une transformation appliquée à une seule classe créerait un raccourci artificiel (le modèle apprendrait la transformation).
- Hypothèse à tester (non acquise) : la compression et la réduction de taille effacent des traces haute fréquence utilisées par le détecteur.

## 4. Explicabilité et limites des scores de confiance
- Un score softmax n'est **pas** une probabilité calibrée, et reste souvent confiant hors distribution.
- Grad-CAM montre des régions influentes pour un CNN ; il ne prouve pas l'existence d'une signature universelle de génération.
- Pistes : courbe de calibration (reliability diagram) sur la validation, mention « score proche du seuil = décision peu fiable » dans l'app.

## 5. Tableau comparatif des articles (à remplir)
| Article | Données | Modèle | Protocole | Métriques | Résultat publié | Limites |
|---|---|---|---|---|---|---|
| GenImage | | | | | | |
| NeurIPS 2024 (généralisation) | | | | | | |
| AIGIBench (NeurIPS 2025) | | | | | | |
