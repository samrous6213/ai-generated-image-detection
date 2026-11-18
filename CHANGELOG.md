# Changelog

Toutes les modifications notables du projet sont documentées ici.

## [Semaine 2] — 2026-11-16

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

## [Semaine 1] — 2026-11-15

### Ajouté
- Structure initiale du dépôt (README, .gitignore, requirements.txt)
- `docs/literature_review.md` : revue de littérature (datasets, biais, protocoles OOD)
- `docs/dataset_licenses.md` : registre des licences (CIFAKE MIT, GenImage CC BY-NC-SA 4.0, DeepShield CC BY 4.0)
- `docs/methodology.md` : méthodologie initiale + convention Git (section 8)
- `docs/limitations.md` : limites initiales du projet
- `data/README.md` : instructions de téléchargement des datasets

