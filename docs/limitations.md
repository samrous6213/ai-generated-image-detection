# Limites du projet

> Document produit par la Personne A (Data & Protocole), avec relecture de B et C.
> Dernière mise à jour : 14-11-2026

## 1. Limites des données
- **CIFAKE** : résolution 32×32, un seul générateur → non représentatif des images réalistes.
- **GenImage** : sous-ensemble seulement (pas le dataset complet) → diversité limitée.
- **Biais contrôlés mais non éliminés** : malgré l'uniformisation format/résolution, des artefacts résiduels peuvent subsister.
- **DeepShield non utilisé** (extension facultative) → pas de test en conditions réelles de diffusion.

## 2. Limites du protocole
- Un seul générateur OOD (C) → la généralisation est mesurée sur un seul point, pas sur une distribution complète.
- Transformations de robustesse limitées (JPEG, resize, éventuellement flou/bruit) → ne couvrent pas toutes les conditions réelles.
- Le seuil de décision est choisi sur la validation → peut ne pas être optimal pour le test OOD.

## 3. Limites du modèle
- [À COMPLÉTER PHASE 8 — dépend du modèle retenu]
- Le modèle ne prouve pas l'origine d'une image, il produit une estimation.
- Le modèle ne garantit pas une fiabilité universelle sur tous les générateurs futurs.

## 4. Limites d'interprétation
- Une probabilité élevée n'est pas une preuve.
- Grad-CAM (si utilisé) montre des régions d'intérêt, pas une signature de génération.
- Les résultats publiés dans la littérature ne sont pas directement comparables aux nôtres (protocoles différents).

## 5. Biais identifiés et analysés
[À COMPLÉTER PHASE 8 — analyse des faux positifs/faux négatifs par source et condition]

## 6. Ce que le projet ne prétend pas faire
- Prouver avec certitude l'origine d'une image.
- Identifier systématiquement l'outil exact ayant généré une image.
- Détecter toutes les images synthétiques existantes.
- Remplacer les systèmes de provenance ou de vérification cryptographique.
