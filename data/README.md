# Données du projet

> Les datasets ne sont pas versionnés sur GitHub (voir `.gitignore`). Consultez
> les licences avant tout téléchargement et respectez leurs conditions d'usage.

## Règles

- Aucun dataset n'est poussé sur GitHub.
- Avant tout téléchargement, consulter [docs/dataset_licenses.md](../docs/dataset_licenses.md).
- Les citations requises sont indiquées dans [docs/literature_review.md](../docs/literature_review.md).

## Structure

```text
data/
├── raw/                 # datasets téléchargés tels quels, non versionnés
│   ├── cifake/          # prototype
│   ├── genimage/        # expérience principale
│   └── midjourney_dalle_sd/ # test additionnel Midjourney / DALL-E
│   └── deepshield/      # facultatif
├── processed/
│   ├── metadata.csv
│   ├── splits.csv
│   └── transformations/ # images de test transformées
└── README.md
```

## Datasets

### CIFAKE (prototype)

- **Sources** : [Kaggle](https://www.kaggle.com/datasets/birdy654/cifake-real-and-ai-generated-synthetic-images/data) et [Hugging Face](https://huggingface.co/datasets/Imagenette/cifake)
- **Licence** : MIT
- **Taille** : environ 100 Mo (120 000 images en 32 × 32)
- **Accès** : compte Kaggle requis pour le téléchargement depuis Kaggle.
- **Téléchargement depuis Kaggle** : installer et configurer l'outil Kaggle, puis exécuter depuis la racine du dépôt :

	```bash
	kaggle datasets download -d birdy654/cifake-real-and-ai-generated-synthetic-images -p data/raw/cifake --unzip
	```

- **Placement** : `data/raw/cifake/`
- **Usage dans le projet** : prototype et validation du pipeline uniquement.

### GenImage (expérience principale)

- **URL** : [dépôt officiel GenImage](https://github.com/GenImage-Dataset/GenImage)
- **Licence** : CC BY-NC-SA 4.0 (attribution, partage dans les mêmes conditions, usage non commercial).
- **Taille** : plus de 1,3 million de paires ; télécharger uniquement les sous-ensembles nécessaires.
- **Accès** : liens Google Drive ou Baidu indiqués dans le dépôt officiel ; code Baidu : `ztf1`.
- **Sous-ensembles** : deux générateurs (A et B) sont prévus pour l'entraînement et la validation ; un générateur C, différent architecturalement de A et B, est réservé au test OOD. Le choix de leurs noms reste à définir en phase 3.
- **Téléchargement** : récupérer uniquement les sous-ensembles retenus depuis les liens du dépôt officiel ; aucune commande automatisée n'est définie dans les documents du projet.
- **Placement** : `data/raw/genimage/`

### DeepShield (facultatif)

- **URL** : [Zenodo, enregistrement 15648378](https://zenodo.org/records/15648378)
- **Licence** : CC BY 4.0 (attribution requise).
- **Taille** : environ 100 Mo (100 000 images).
- **Accès** : compte Zenodo requis pour le téléchargement.
- **Statut** : facultatif, non nécessaire au protocole principal.
- **Placement** : `data/raw/deepshield/` si le dataset est utilisé.

### Midjourney / DALL-E (évaluation additionnelle)

- **Format source** : Parquet Hugging Face, dans `data/raw/midjourney_dalle_sd/data/`.
- **Extraction** : lancer `python src/data/extract_midjourney_dalle.py` depuis la racine du dépôt. Les images sont écrites dans `images/{train,test}/{real,fake}/`.
- **Labels** : le Parquet source utilise `0=fake`, `1=real`; l'extraction inverse ces labels pour écrire `real=0`, `fake=1`, convention attendue par `ImageFolder` et les métriques du projet.
- **Entraînement et comparaison** : lancer `python train_midjourney_dalle.py`. Le checkpoint corrigé est sauvegardé sous `models/efficientnet_b0_midjourney_dalle_corrected.pth`; l'ancien checkpoint et les anciens splits ne sont pas modifiés.
- **Protocole** : les scripts conservent les labels `real=0`, `fake=1`. Le jeu `test` est utilisé pour sélectionner le meilleur epoch et recalibrer le seuil selon la demande; les résultats sont donc exploratoires et ne représentent pas une évaluation indépendante.

## Fichiers produits (dans `data/processed/`)

- `metadata.csv` : métadonnées des images (chemin, label, source, résolution, format, `original_id`).
- `splits.csv` : attribution à un split (`train`, `val`, `test_std`, `test_ood`, `test_robust`).
- `transformations/` : copies transformées des images de test (JPEG, redimensionnement).

## Vérifications avant utilisation

- [ ] Licence et conditions d'utilisation vérifiées dans [docs/dataset_licenses.md](../docs/dataset_licenses.md).
- [ ] Citation notée dans [docs/literature_review.md](../docs/literature_review.md).
- [ ] Taille du téléchargement confirmée.
- [ ] Fichiers placés dans le dossier correspondant.
    
