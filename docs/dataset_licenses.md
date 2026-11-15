# Registre des licences et conditions d'utilisation des datasets

> Document produit par la Personne A (Data & Protocole).
> Ce registre doit être complété AVANT tout téléchargement de dataset.
> Dernière mise à jour : le 14-11-2026

## Règles générales
- Aucun dataset n'est téléchargé sans fiche de licence validée.
- Les citations requises sont notées et seront incluses dans le rapport final.
- Les restrictions de redistribution sont respectées : aucun dataset n'est poussé sur GitHub.
- Les conditions d'accès (formulaire, accord de recherche, etc.) sont vérifiées.

## Fiche 1 — CIFAKE

| Champ | Valeur |
|-------|--------|
| URL source | https://www.kaggle.com/datasets/birdy654/cifake-real-and-ai-generated-synthetic-images/data |
| Licence | MIT |
| Usage autorisé | Recherche, enseignement, usage commercial autorisé (licence MIT permissive) |
| Redistribution autorisée | Oui (licence MIT) |
| Citation requise | Deux citations obligatoires : (1) Krizhevsky & Hinton (2009) pour CIFAR-10 ; (2) Bird, J.J. & Lotfi, A. (2024). CIFAKE: Image Classification and Explainable Identification of AI-Generated Synthetic Images. IEEE Access, vol. 12, pp. 15642–15650. DOI: 10.1109/ACCESS.2024.3356122  |
| Conditions d'accès | Compte Kaggle requis pour le téléchargement  |
| Taille du téléchargement | ~100 Mo (120 000 images 32×32)  |
| Décision | Utilisé — prototype uniquement |
| Date de vérification | le 14-11-2026 |

## Fiche 2 — GenImage

| Champ | Valeur |
|-------|--------|
| URL source | https://github.com/GenImage-Dataset/GenImage/tree/main |
| Licence | CC BY-NC-SA 4.0 (Creative Commons Attribution-NonCommercial-ShareAlike 4.0 International)  |
| Usage autorisé | Recherche, enseignement (usage non commercial) |
| Redistribution autorisée | Oui, mais uniquement sous la même licence CC BY-NC-SA 4.0, avec attribution, et pas pour un usage commercial |
| Citation requise | Zhu, M., Chen, H., Yan, Q., Huang, X., Lin, G., Li, W., Tu, Z., Hu, H., Hu, J., & Wang, Y. (2023). GenImage: A Million-Scale Benchmark for Detecting AI-Generated Image. Advances in Neural Information Processing Systems (NeurIPS 2023). arXiv:2306.08571 |
| Conditions d'accès | Téléchargement via le dépôt GitHub (liens Drive/Baidu). Pas de formulaire, mais licence à respecter.  |
| Taille du téléchargement | > 1,3 million de paires. Télécharger uniquement les sous-ensembles nécessaires (générateurs A, B, C). |
| Décision | Utilisé — expérience principale (OOD) |
| Date de vérification | le 14-11-2026 |

## Fiche 3 — DeepShield

| Champ | Valeur |
|-------|--------|
| URL source | https://zenodo.org/records/15648378 |
| Licence | CC BY 4.0 (Creative Commons Attribution 4.0 International)  |
| Usage autorisé | Recherche, enseignement, usage commercial autorisé (CC BY 4.0 permissive), avec attribution |
| Redistribution autorisée | Oui, avec attribution, y compris pour un usage commercial  |
| Citation requise | Dataset créé par Truebees Srl. Référence : DeepShield: A Dataset of Real and AI-Generated Images also Shared on Social Networks. Zenodo, 2025. DOI: 10.5281/zenodo.15648377  |
| Conditions d'accès | Compte Zenodo requis pour le téléchargement  |
| Taille du téléchargement | ~100 Mo (100 000 images)  |
| Décision | Facultatif — non nécessaire pour le protocole principal |
| Date de vérification | le 14-11-2026 |

## Journal des vérifications
| Date | Dataset | Action | Résultat |
|------|---------|--------|----------|
| 14-11-2026 | CIFAKE | Vérification licence sur Kaggle + HuggingFace | MIT confirmée. Citations identifiées. Décision : utilisé (prototype) |
| 14-11-2026 | GenImage | Vérification licence sur GitHub | CC BY-NC-SA 4.0 confirmée. Citations identifiées. Décision : utilisé (expérience principale) |
| 14-11-2026 | DeepShield | Vérification licence sur Zenodo | CC BY 4.0 confirmée. Citations identifiées. Décision : facultatif |

---