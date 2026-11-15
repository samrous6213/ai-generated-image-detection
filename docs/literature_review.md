# Revue de littérature — Datasets, biais et protocoles OOD

> Document produit par la Personne A (Data & Protocole) dans le cadre du projet
> « Évaluation de la généralisation des modèles de Deep Learning pour la détection 
> d'images générées par l'IA ».
> Dernière mise à jour : 14-11-2026

## 1. Datasets de détection d'images générées

### 1.1 CIFAKE
- **Source** : HuggingFace (`Imagenette/cifake`) et [Kaggle](https://www.kaggle.com/datasets/birdy654/cifake-real-and-ai-generated-synthetic-images/data)
- **Taille** : 120 000 images (60 000 réelles issues de CIFAR-10 + 60 000 synthétiques générées par Stable Diffusion v1.4)
- **Résolution** : 32×32 pixels
- **Générateur** : Stable Diffusion v1.4 uniquement
- **Licence** : MIT (identique à CIFAR-10)
- **Citation requise** :/ 

  - Images réelles : Krizhevsky, A., & Hinton, G. (2009). Learning multiple layers of features from tiny images.

  - Images synthétiques & dataset : Bird, J. J., & Lotfi, A. (2024). CIFAKE: Image Classification and Explainable Identification of AI-Generated Synthetic Images. IEEE Access.
- **Avantages** : léger (110,72 Mo), rapide à télécharger, parfait pour valider le pipeline PyTorch sur Mac M1
- **Limites** : résolution trop faible (32×32), un seul générateur → impossible de faire un vrai test OOD
- **Usage dans le projet** : prototype uniquement (validation du pipeline, pas de conclusion scientifique)

### 1.2 GenImage
- **Source** : dépôt GitHub officiel (`GenImage-Dataset/GenImage`)— téléchargeable via Google Drive ou Baidu Yunpan (code : ztf1)
- **Taille** : > 1,3 million de paires d'images réelles et synthétiques (couvrant les 1 000 classes d'ImageNet)
- **Résolution** : variable selon le générateur (128×128 à 1024×1024)
- **Générateurs disponibles** : Midjourney, Stable Diffusion v1.4, Stable Diffusion v1.5, ADM, GLIDE, Wukong, VQDM, BigGAN
- **Licence** : CC BY-NC-SA 4.0 (usage strictement non commercial : recherche académique, enseignement ou publications scientifiques uniquement ; voir le fichier [License](https://github.com/GenImage-Dataset/GenImage/blob/main/License) du dépôt)
- **Citation requise** : Zhu, M., Chen, H., Yan, Q., Huang, X., Lin, G., Li, W., Tu, Z., Hu, H., Hu, J., & Wang, Y. (2023). GenImage: A Million-Scale Benchmark for Detecting AI-Generated Image. Advances in Neural Information Processing Systems (NeurIPS 2023). arXiv:2306.08571
- **Structure** : organisé par générateur, avec dossiers `train/` et `val/`, contenant `ai/` et `nature/`
- **Avantages** : conçu pour le test cross-generator, diversité GAN + diffusion
- **Limites** : très volumineux (téléchargement partiel nécessaire), biais JPEG/taille documentés (voir section 2)
- **Usage dans le projet** : expérience principale (générateurs A et B pour l'entraînement, générateur C pour le test OOD)

### 1.3 DeepShield
- **Source** : Zenodo (record 15648378)
- **Taille** : 100 000 images (dont 30 000 ré-collectées après partage sur réseaux sociaux)
- **Générateurs** : StyleGAN 1/2/3, Stable Diffusion 1.5/2.1/3/XL, Flux 1.0
- **Licence** : Creative Commons Attribution 4.0 International (CC BY 4.0)
- **Citation requise** : Truebees Srl. (2025). DeepShield: A Dataset of Real and AI-Generated Images also Shared on Social Networks (Version 1.0) [Data set]. Zenodo. https://doi.org/10.5281/zenodo.15648378
- **Usage dans le projet** : extension facultative (tests de robustesse en conditions réelles), non nécessaire pour le protocole principal

## 2. Biais connus dans les datasets

### 2.1 Biais de compression (JPEG vs PNG)
- **Source** : étude « Fake or JPEG? Revealing Common Biases in Generated Image Detection Datasets » (2025)
- **Constat** : dans GenImage, les images réelles (ImageNet) sont en JPEG, les images synthétiques en PNG
- **Conséquence** : les détecteurs apprennent à reconnaître la compression, pas la génération
- **Impact mesuré** : suppression du biais → +11 points de performance en cross-generator
- **Action dans notre projet** : uniformiser le format de TOUTES les images (réelles et synthétiques) avant entraînement

### 2.2 Biais de taille d'image
- **Constat** : les générateurs produisent des tailles fixes (128, 256, 512, 1024), les images réelles ont des tailles diverses
- **Conséquence** : un détecteur peut apprendre à distinguer réel/faux uniquement par la résolution
- **Action dans notre projet** : redimensionner toutes les images à la même résolution

### 2.3 Semantic artifacts
- **Source** : « Breaking Semantic Artifacts for Generalized AI-generated Image Detection » (NeurIPS 2024)
- **Constat** : les détecteurs apprennent des artefacts spécifiques au dataset d'entraînement
- **Conséquence** : chute de performance sur d'autres datasets ou générateurs
- **Action dans notre projet** : séparation stricte par générateur, test OOD sur un générateur entièrement réservé

## 3. Protocoles de généralisation dans la littérature

### 3.1 Approche standard (benchmark GenImage)
- Entraîner sur un générateur, tester sur les 7 autres
- Mesurer la matrice cross-generator
- Métrique principale : accuracy par générateur de test

### 3.2 Protocole adapté à notre projet
- Entraîner sur générateurs A + B
- Valider sur A + B (images distinctes)
- Tester sur A + B (test standard) ET sur C (test OOD)
- **C n'est jamais vu avant l'évaluation finale**
- Le seuil de décision est choisi sur la validation uniquement

### 3.3 Métriques à rapporter
- Accuracy, Precision, Recall, F1-score, ROC-AUC
- **Par source** (pas seulement la moyenne globale)
- **Par condition** (standard, JPEG, resize)

## 4. Références bibliographiques

- https://www.researchgate.net/publication/397817983_Detection_of_AI-Generated_Images_Using_Deep_Learning

## 5. Tableau comparatif des datasets

| Dataset | Taille | Résolution | Générateurs | Licence | Usage prévu |
|---------|--------|------------|-------------|---------|-------------|
| CIFAKE | 120 000 | 32×32 | 1 (SD v1.4) | MIT | Prototype |
| GenImage | > 1,3M paires | 128→1024 | 8 | CC BY-NC-SA 4.0 | Expérience principale |
| DeepShield | 100 000 | variable | StyleGAN 1/2/3, SD 1.5/2.1/3/XL, Flux | CC BY 4.0 | Facultatif |

---
