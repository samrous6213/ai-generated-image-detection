# Détection d'images générées par IA

Projet de Machine Learning & Deep Learning consacré à la détection d'images
générées par IA, à la généralisation entre générateurs et à la robustesse aux
transformations courantes.

## Objectifs

- Entraîner et comparer ResNet-18 et EfficientNet-B0 sur Stable Diffusion v1.4
  et BigGAN.
- Mesurer la généralisation à des générateurs inconnus (protocole GenImage/GLIDE).
- Évaluer séparément un modèle EfficientNet-B0 entraîné sur un jeu
  Midjourney/DALL-E/Stable Diffusion.
- Présenter les prédictions dans une application Streamlit. Un score est une
  estimation, pas une preuve de provenance.

## Modèles disponibles

Les seuils déterminent la décision binaire à partir de la probabilité prédite
pour la classe IA. Les checkpoints baseline ont des seuils choisis sur leur
validation GenImage. Le seuil du modèle corrigé a été calibré sur son test
Midjourney/DALL-E.

| Modèle | Architecture | Dataset d'entraînement | Seuil | Accuracy (jeu indiqué) |
|--------|--------------|------------------------|-------|------------------------|
| ResNet-18 | ResNet-18 | SD v1.4 + BigGAN (GenImage) | 0.4390 | 98,57 % (validation) |
| EfficientNet-B0 baseline | EfficientNet-B0 | SD v1.4 + BigGAN (GenImage) | 0.5499 | 99,43 % (validation) |
| EfficientNet-B0 Midjourney/DALL-E | EfficientNet-B0 | Midjourney + DALL-E + Stable Diffusion | 0.6795 | 94,30 % (test) |

Les scores baseline ci-dessus sont des scores de **validation**, pas de test.
Le résultat du troisième modèle est mesuré sur 1 000 images, mais cet ensemble a
également servi à choisir le meilleur epoch et à calibrer le seuil. Il s'agit
donc d'une mesure exploratoire, potentiellement optimiste, et non d'une
évaluation indépendante. Ces chiffres ne doivent pas être comparés comme s'ils
provenaient du même split.

Pour les baselines, les accuracies reportées sont issues de l'évaluation standard
par argmax (seuil 0,5), alors que les seuils affichés sont calibrés séparément
sur validation. L'accuracy corrigée de 94,30 % est calculée au seuil calibré
0,6795. Ces détails sont aussi consignés dans `results/tables/hyperparameters.csv`.

### Checkpoints

- `models/resnet18_baseline.pth` — ResNet-18, GenImage SD v1.4 + BigGAN.
- `models/efficientnet_b0_baseline.pth` — EfficientNet-B0, GenImage SD v1.4 +
  BigGAN.
- `models/efficientnet_b0_midjourney_dalle_corrected.pth` — EfficientNet-B0,
  labels corrigés, jeu Midjourney/DALL-E/SD.

Les poids ne sont pas versionnés. Les rapports de gel dans
`results/reports/` documentent les seuils des deux modèles baseline. Le modèle
Midjourney/DALL-E/SD utilise le fichier adjacent
`models/efficientnet_b0_midjourney_dalle_corrected_threshold.json`.

## Installation

Depuis la racine du dépôt, créer un environnement Python puis installer les
dépendances :

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Pour les Mac Apple Silicon, installer une version compatible de PyTorch et
torchvision pour MPS. Les scripts d'entraînement utilisent MPS lorsqu'il est
disponible et sinon se rabattent sur CPU.

## Données et licences

Les datasets bruts et les checkpoints ne sont pas distribués avec le dépôt.
Consulter [data/README.md](data/README.md) et
[docs/dataset_licenses.md](docs/dataset_licenses.md) avant de télécharger ou
d'utiliser des données. Respecter les licences et citations applicables.

Le dataset Midjourney/DALL-E est fourni sous forme de fichiers Parquet dans
`data/raw/midjourney_dalle_sd/data/`. L'extraction est effectuée avec :

```bash
python src/data/extract_midjourney_dalle.py
```

Les labels source sont `0 = fake`, `1 = real`. Le script inverse cette
convention à l'écriture : les images réelles vont dans `images/{train,test}/real`
et les images IA dans `images/{train,test}/fake`. Le Dataset du projet fixe
explicitement `real = 0`, `fake = 1`, quel que soit l'ordre alphabétique
d'ImageFolder.

## Entraînement et évaluation

Pour réentraîner EfficientNet-B0 avec les labels corrigés et recalibrer le
seuil :

```bash
python train_midjourney_dalle.py
```

Le script entraîne 10 époques (Adam, taux d'apprentissage 0,0001, batch 32),
utilise les transformations d'évaluation communes et sauvegarde le modèle
corrigé sans écraser les autres checkpoints. L'évaluation du test et le seuil
Youden sont exécutés par `calibrate_midjourney_dalle.py`.

## Application Streamlit

Lancer depuis la racine du projet :

```bash
python -m streamlit run app/app.py
```

Le sélecteur propose les trois checkpoints disponibles. Le seuil d'un modèle
est chargé depuis le fichier JSON adjacent lorsqu'il existe ; pour les modèles
baseline, l'application utilise les seuils associés aux rapports de gel dans
`results/reports/`. La page Détection indique les données d'entraînement et
présente le score avec la décision au seuil sélectionné.

## Structure du projet

```text
app/                    Application Streamlit
data/
  raw/                  Datasets téléchargés ou extraits (non versionnés)
  processed/            Manifestes et fichiers de split
docs/                   Méthodologie, licences et limites
models/                 Checkpoints et seuils (non versionnés)
notebooks/              Exploration et analyses
results/                Métriques, prédictions, figures et rapports
src/
  data/                 Chargement, extraction et preprocessing
  evaluation/           Métriques et protocoles d'évaluation
  models/               Architectures, entraînement et inférence
train_midjourney_dalle.py
```

## Limites d'interprétation

- Un seuil choisi sur un jeu de données n'est pas universel.
- Le test Midjourney/DALL-E a été utilisé pour la sélection du checkpoint et du
  seuil : ses métriques sont exploratoires.
- Le dataset regroupe plusieurs générateurs ; la performance agrégée ne prouve
  pas une performance identique sur chaque générateur individuel.
- Compression JPEG, redimensionnement, flou et autres transformations peuvent
  modifier les prédictions.
- Le modèle n'identifie pas l'outil exact qui a produit une image et ne fournit
  pas une preuve d'origine.

## Documentation complémentaire

- [Méthodologie](docs/methodology.md)
- [Limites](docs/limitations.md)
- [Licences des datasets](docs/dataset_licenses.md)
- [Revue de littérature](docs/literature_review.md)

## Équipe

- Personne A : Amrous Sara — données et protocole
- Personne B : Bellarha Salma — modélisation et entraînement
- Personne C : Ait El Had Nezha — évaluation et application

## Licence

La licence du code du projet n'est pas définie. Les datasets utilisés restent
soumis à leurs licences respectives.
