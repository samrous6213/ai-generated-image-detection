# Protocole OOD — Généralisation à un générateur inconnu

> Document produit par la Personne A - Amrous Sara (Data & Protocole).
> Dernière mise à jour : le 28 novembre 2026.

## 1. Principe
Le générateur C (GLIDE) est **réservé au test OOD**. Il n'est jamais utilisé 
pour l'entraînement, la validation, le choix des hyperparamètres, l'early 
stopping, ou le choix du seuil de décision.

## 2. Règles
- [ ] Aucune image GLIDE dans `train`, `val` ou `test_std`.
- [ ] GLIDE apparaît uniquement dans `test_ood`.
- [ ] B ne charge jamais `test_ood` dans son code d'entraînement.
- [ ] Le checkpoint est choisi sur `val_acc` (validation), pas sur `test_acc` ni `test_ood_acc`.
- [ ] Le seuil de décision est choisi sur la validation uniquement.
- [ ] L'évaluation sur `test_ood` est **unique** et se fait **après** que le modèle est figé.
- [ ] C est le seul à exécuter l'évaluation OOD.
- [ ] Les résultats OOD ne sont partagés qu'après confirmation par A et B que le modèle est figé.

## 3. Vérifications avant l'évaluation OOD
- [ ] `genimage_splits.csv` ne contient GLIDE que dans `test_ood` (relancer `audit_split.py`).
- [ ] B confirme que son code d'entraînement ne charge pas `test_ood`.
- [ ] B confirme que le checkpoint final est figé (pas de réentraînement prévu).
- [ ] Le hash du checkpoint est enregistré dans `results/tables/hyperparameters.csv`.
- [ ] A donne un feu vert écrit à C.

## 4. Après l'évaluation OOD
- [ ] C partage les résultats avec A et B.
- [ ] A vérifie qu'il n'y a pas eu de réglage post-hoc.
- [ ] A et C rédigent la section « Résultats OOD » du rapport.

## 5. Signatures
- [ ] A : [À COMPLÉTER]
- [ ] B : [À COMPLÉTER]
- [ ] C : [À COMPLÉTER]
