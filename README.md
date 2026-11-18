# Détection d'images générées par IA — Évaluation de la généralisation

Projet de module Machine Learning & Deep Learning.

## Sujet

Évaluation de la généralisation des modèles de Deep Learning pour la détection d'images générées par l'intelligence artificielle.

## Objectif

Étudier la capacité d'un détecteur entraîné sur certains générateurs à reconnaître des images issues de générateurs inconnus, et à résister aux transformations courantes (compression JPEG, redimensionnement).

## Équipe

- Personne A : Amrous Sara — Data & Protocole
- Personne B : Bellarha Salma — Modélisation & Entraînement
- Personne C : Ait Elhad Nezha — Évaluation & Application

## Structure du dépôt

```text 

ai-generated-image-detection/

├── README.md

├── requirements.txt

├── .gitignore

├── data/

│ ├── raw/ # datasets téléchargés (non versionnés)

│ ├── processed/ # CSV de métadonnées et splits

│ └── README.md # instructions de téléchargement

├── notebooks/ # exploration, entraînement, évaluation

├── src/

│ ├── data/ # dataset.py, preprocessing.py, split.py

│ ├── models/ # resnet.py, train.py

│ ├── evaluation/ # metrics.py, generalization.py, robustness.py

│ └── utils/ # reproducibility.py

├── app/ # streamlit_app.py

├── models/ # checkpoints (non versionnés)

├── results/ # figures, tables, reports

└── docs/ # literature_review.md, methodology.md, limitations.md

```

## Installation


``` text 
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt
``` 

## Données

Les datasets ne sont pas versionnés. Voir `data/README.md` pour les instructions de téléchargement et les licences.

- **CIFAKE** : placer les images dans `data/raw/cifake/` après téléchargement.
	Structure attendue : `data/raw/cifake/train/REAL/`, `data/raw/cifake/train/FAKE/`,
	`data/raw/cifake/test/REAL/`, `data/raw/cifake/test/FAKE/`.
- **GenImage** (à venir) : placer les sous-ensembles dans `data/raw/genimage/`.

## Statut

Phase 1 — Revue de littérature en cours.

## Licence

La licence du code du projet n'est pas définie. Les datasets utilisés sont soumis à leurs propres licences : CIFAKE (MIT), GenImage (CC BY-NC-SA 4.0) et DeepShield (CC BY 4.0). Voir [docs/dataset_licenses.md](docs/dataset_licenses.md).
