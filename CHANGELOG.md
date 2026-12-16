# Changelog

Toutes les modifications notables du projet sont documentées ici.

## Semaine 5 — Modèle Midjourney/DALL-E corrigé (2026-12-16)

### Ajouté
- Extraction des images Parquet : 5 000 images train et 1 000 images test.
- EfficientNet-B0 réentraîné sur les labels corrigés; checkpoint conservé sous `models/efficientnet_b0_midjourney_dalle_corrected.pth`.
- Seuil recalibré à 0,6795; accuracy exploratoire de 94,30 % sur le test.
- Application Streamlit et documentation mises à jour pour les trois modèles finaux.

### Corrigé
- Labels Parquet inversés lors de l'extraction afin de conserver `real=0`, `fake=1` dans le projet.
- Mapping ImageFolder fixé explicitement à `real=0`, `fake=1`.

### Supprimé
- Ancien checkpoint `efficientnet_b0_midjourney_dalle.pth` et son seuil, entraînés avec les labels inversés.

### Limite
- Le test a servi au choix du meilleur epoch et à la calibration du seuil; les résultats sont exploratoires et potentiellement optimistes.

## [Etape 5] — 2026-12-07

### Ajouté
- `docs/decision_model.md` : compte-rendu de la décision collégiale (EfficientNet-B0 retenu comme candidat principal, ResNet-18 conservé comme baseline).
- `docs/methodology.md` : section 4.5 (comparaison des architectures et protocole identique).
- `docs/review_efficientnet_response.md` : réponse à la review de Nezha sur la PR d'EfficientNet (traçabilité).
- `calibrate_threshold.py` : script de calibration du seuil de décision sur la validation (méthode de Youden's J).

### Résultats finaux (entraînement sur 10 époques)
- ResNet-18 : Val Acc = 98.57 % (seuil optimal = 0.4390)
- EfficientNet-B0 : Val Acc = 99.43 % (seuil optimal = 0.5499)

### Vérifié
- Early stopping : le meilleur modèle a été sauvegardé sur la validation (convergence atteinte à l'époque 10).
- Reproductibilité : seeds fixées à 42, hashes des checkpoints consignés dans `hyperparameters.csv`.

### Mergé
- PR #7 : documentation des Phases 4 et 5 (méthodologie, décision, hyperparamètres).


## [Etape 4] — 2026-11-29

### Mergé
- PR #6: Entraînement baseline ResNet-18 sur les 28 000 images (MPS, 10 époques, Val Acc: 98.57%).
- PR #5 : Entraînement EfficientNet-B0 sur les 28 000 images (MPS, 10 époques, Val Acc: 99.43%). En attente de merge.
- PR #4 : baseline ResNet-18 de B (dataset loader, training loop, seeds, checkpoint sélectionné sur validation)
- PR #3 : GenImage OOD split (GLIDE réservé)

### Résultats
- Meilleure validation accuracy : 98.57 % (checkpoint figé).

### Ajouté
- `docs/ood_protocol.md` : protocole de verrouillage du test OOD (GLIDE, seuil sur validation).
- `src/models/efficientnet.py` et `train_efficientnet.py` : seconde approche (EfficientNet-B0).
- `docs/methodology.md` : section 4.4 (résultats d'entraînement) et fichier `hyperparameters.csv`.
- `results/tables/hyperparameters.csv` : suivi des hyperparamètres des deux modèles.

### Vérifié
- Checklist 4.5 validée pour la PR de B (seeds, checkpoint, `dataset.py` restauré, `test_ood` absent)

## [Etape 3] — 2026-11-18

### Ajouté (B — modèles)
- `docs/state_of_the_art_models.md` : état de l'art des modèles
- `src/data/dataset.py` : dataset loader
- `src/data/preprocessing.py` : preprocessing
- `src/models/resnet.py` : ResNet-18
- `src/models/train.py` : training loop
- `train_baseline.py` : baseline script

### Ajouté (A — données)
- `data/processed/genimage_metadata.csv` : métadonnées des 60 000 images GenImage
- `data/processed/genimage_splits.csv` : split avec `test_ood` (GLIDE réservé)
- `src/data/genimage_split.py` : génération du split OOD
- `notebooks/02_genimage_exploration.ipynb` : exploration GenImage

### Corrigé
- `src/data/audit_split.py` : chemin racine `data/raw/` au lieu de `data/raw/cifake/`
- `src/data/split.py` : pointe vers `cifake_metadata.csv` / `cifake_splits.csv`

### Renommé
- `data/processed/metadata.csv` → `cifake_metadata.csv`
- `data/processed/splits.csv` → `cifake_splits.csv`
- `notebooks/01_dataset_exploration.ipynb` → `01_cifake_exploration.ipynb`

### Vérifié
- Split GenImage : aucun `glide` dans train/val/test_std, ratio 50/50, pas de fuite

## [Etape 2] — 2026-11-16

### Ajouté
- `data/processed/metadata.csv` : métadonnées des 120 000 images CIFAKE (chemin, label, source, résolution, format, original_id déterministe, transform)
- `data/processed/splits.csv` : split train/val/test_std stratifié par classe (70/15/15)
- `src/data/split.py` : script de génération du split avec vérification des invariants
- `src/data/audit_split.py` : script d'audit indépendant (fuite, équilibre, chemins, transforms)
- `notebooks/01_dataset_exploration.ipynb` : exploration CIFAKE (visualisation, statistiques, détection de doublons et corrompus)
- `docs/methodology.md` : sections 3.1, 3.2, 4.1 complétées (PNG, 224×224, générateurs A=SD v1.4, B=BigGAN, C=GLIDE)

### Corrigé
- `data/processed/metadata.csv` : collision d'`original_id` (UUID tronqués) remplacée par un index déterministe `cifake_{i:06d}`
- `docs/methodology.md` : encodage UTF-8 des caractères accentués

### Vérifié
- `audit_split.py` : aucune fuite d'`original_id`, classes équilibrées, chemins cohérents
- Relecture du split par C (audit croisé)

## [Etape 1] — 2026-11-15

### Ajouté
- Structure initiale du dépôt (README, .gitignore, requirements.txt)
- `docs/literature_review.md` : revue de littérature (datasets, biais, protocoles OOD)
- `docs/dataset_licenses.md` : registre des licences (CIFAKE MIT, GenImage CC BY-NC-SA 4.0, DeepShield CC BY 4.0)
- `docs/methodology.md` : méthodologie initiale + convention Git (section 8)
- `docs/limitations.md` : limites initiales du projet
- `data/README.md` : instructions de téléchargement des datasets

