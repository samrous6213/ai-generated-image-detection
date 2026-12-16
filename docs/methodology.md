# Méthodologie du projet

> Document produit par la Personne A (Data & Protocole), avec relecture de B et C.
> Dernière mise à jour : 16-12-2026

## 1. Principes directeurs
- Séparation stricte des données par source (générateur), jamais par image individuelle.
- Contrôle des biais connus (compression, taille, format) avant tout entraînement.
- Le générateur C (test OOD) n'est jamais consulté avant l'évaluation finale.
- Le seuil de décision est choisi sur la validation uniquement.
- Toute expérience doit être reproductible par un autre membre de l'équipe.

## 2. Datasets retenus
- **CIFAKE** : prototype uniquement (validation du pipeline).
- **GenImage** : expérience principale (séparation par générateur).
- **DeepShield** : extension facultative, non nécessaire au protocole principal.

## 3. Contrôle des biais (règles imposées par A)

### 3.1 Uniformisation du format
- Toutes les images (réelles et synthétiques) seront converties dans le **même format** avant entraînement.
- Format retenu : **PNG**.
- **Source CIFAKE** : les images CIFAKE sont nativement en **JPEG 32×32** (format de stockage du dataset). Le pipeline les **convertit en PNG 224×224** avant entraînement. Cette conversion est sans perte pour le redimensionnement (interpolation), mais le JPEG source introduit déjà une compression avec perte dans les images originales. Ce biais est **documenté** et **contrôlé** : il est identique pour les deux classes (réelles et synthétiques), donc il ne peut pas être exploité par le modèle pour distinguer réel/faux.
- Justification : éviter que le modèle apprenne le format au lieu de la génération. PNG est sans perte, contrairement à JPEG qui introduit une compression susceptible de détruire les artefacts de génération (cf. biais documenté dans la littérature, section 2.1 de `literature_review.md`).

### 3.2 Uniformisation de la résolution
- Toutes les images seront redimensionnées à la **même résolution** avant entraînement.
- Résolution retenue : **224×224**.
- Justification : éviter que le modèle apprenne la taille au lieu de la génération. 224×224 est la résolution d'entrée standard de ResNet-18 préentraîné sur ImageNet.

### 3.3 Absence de transformation différenciée
- Les transformations (augmentation, normalisation) sont **identiques** pour les images réelles et synthétiques.
- Justification : éviter que le modèle apprenne la transformation au lieu de l'origine.

## 4. Protocole de séparation des données

### 4.1 Choix des générateurs
- Générateur A (entraînement) : **Stable Diffusion v1.4** (diffusion)
- Générateur B (entraînement) : **BigGAN** (GAN)
- Générateur C (test OOD) : **GLIDE** (diffusion, OpenAI)
- Critère de choix de C : différent de A par son architecture, son entraînement et ses données, jamais utilisé pour le choix des hyperparamètres. GLIDE est retenu plutôt que Midjourney car il est disponible dans GenImage et plus accessible, tandis que les images de Midjourney sont commerciales et soumises à une licence plus restrictive.
- Justification : A et B couvrent deux familles de génération (diffusion et GAN). C est une diffusion d'un autre laboratoire (OpenAI), ce qui teste la généralisation à un générateur inconnu et architecturalement distinct.

### 4.2 Répartition des ensembles
| Ensemble | Sources | Rôle |
|----------|---------|------|
| Entraînement | Réelles + générateurs A et B | Apprendre les paramètres |
| Validation | Réelles + A et B (images distinctes) | Choisir hyperparamètres et seuil |
| Test standard | Réelles + A et B (images distinctes) | Mesurer les performances habituelles |
| Test OOD | Réelles + générateur C uniquement | Mesurer la généralisation |
| Test robustesse | Copies transformées de test standard et test OOD | Mesurer la sensibilité aux transformations |

### 4.3 Règles anti-fuite
- Une image et toutes ses variantes (doublons, recadrages, transformations) partagent le même `original_id` et restent dans le même split.
- Aucun `original_id` n'apparaît dans deux splits.
- Aucun générateur C dans `train` ou `val`.
- Les classes sont équilibrées dans chaque split (ratio ~50/50).

### 4.4 Résultats de l'entraînement (Phase 4)
- Deux architectures ont été entraînées pour comparer leur capacité à détecter les images générées : ResNet-18 (baseline) et EfficientNet-B0 (seconde approche). 
- Les deux modèles ont été entraînés dans des conditions strictement identiques pour garantir une comparaison équitable : 28 000 images d'entraînement, 6 000 images de validation, un batch size de 32, l'optimiseur Adam avec un learning rate de 0,001, et 10 époques. 
- L'accélération matérielle MPS (Apple Silicon) a été utilisée pour accélérer les calculs.

-Les hyperparamètres exacts et les durées d'entraînement sont consignés dans le fichier results/tables/hyperparameters.csv. Le tableau suivant résume les résultats obtenus sur l'ensemble de validation :


| Modèle	| Paramètres	| Val Accuracy	| Checkpoint |
|---------|----------------|----------------|-------------|
| ResNet-18	| ~11,2 M	| 98,57 %	| models/resnet18_baseline.pth |
| EfficientNet-B0	| ~5,3 M	| 99,43 %	| models/efficientnet_b0_baseline.pth |

>⚠️ Note : Le résultat d'EfficientNet-B0 (99.43%) présente un pattern Val Loss < Train Loss non encore expliqué (dû au Dropout/BatchNorm ou à un artefact du dataset). Ce chiffre est donc provisoire et devra être confirmé par l'évaluation OOD.

- Vérification de la reproductibilité : les graines aléatoires sont fixées à 42 via `src/utils/reproducibility.py`, garantissant que les résultats sont reproductibles.
- Le meilleur modèle est sélectionné sur l'accuracy de validation (et non à la fin de l'entraînement), conformément aux bonnes pratiques. 
- Les deux checkpoints ont été figés et sont prêts pour l'évaluation OOD (Phase 6).

### 4.5 Comparaison des architectures (Phase 5)

Afin de répondre à la question secondaire portant sur le meilleur compromis entre performance et coût de calcul, deux architectures ont été comparées : ResNet-18 (baseline) et EfficientNet-B0 (seconde approche). 

Pour garantir une comparaison scientifique valide, **toutes les conditions d'expérimentation ont été maintenues identiques**, à l'exception de l'architecture :
- **Ce qui reste identique** : le split de données (`genimage_splits.csv` avec 28 000 images en entraînement et 6 000 en validation), les transformations d'images (`get_train_transforms` et `get_eval_transforms`), le batch size (32), l'optimiseur (Adam), le learning rate (0.001), la fonction de perte (CrossEntropyLoss), le nombre d'époques (5) et la sélection du checkpoint (meilleure accuracy de validation).
- **Ce qui change** : l'architecture du réseau (ResNet-18 vs EfficientNet-B0), le nombre de paramètres (~11,2 M vs ~5,3 M) et la stratégie de remplacement de la couche de classification finale.

Cette rigueur méthodologique garantit que toute différence de performance observée est attribuable à l'architecture du modèle et non à un biais expérimental.

## 5. Protocole OOD (Phase 6)

[À COMPLÉTER PHASE 6 — sera rédigé dans un document séparé `docs/ood_protocol.md`]

## 6. Tests de robustesse (Phase 7)

[À COMPLÉTER PHASE 7 — transformations exactes et paramètres]

## 7. Reproductibilité

- Seeds fixées dans `src/utils/reproducibility.py`.
- Chaque expérience est documentée dans `results/tables/hyperparameters.csv`.
- Les checkpoints sont sauvegardés dans `models/` avec un nom explicite.
- Les résultats sont reproductibles par un autre membre de l'équipe.

## 8. Convention Git et gestion des versions

### 8.1 Principes généraux
- Le dépôt est **public** (ou privé avec accès aux 3 membres + professeur).
- La branche `main` contient **uniquement du code fonctionnel et validé**.
- Chaque membre travaille sur une **branche dédiée** à son rôle.
- Toute modification passe par une **Pull Request (PR)** relue par un autre membre avant merge sur `main`.
- Les **données brutes** (`data/raw/`), les **poids de modèles** (`models/*.pth`) et les **checkpoints** ne sont **jamais** commités (voir `.gitignore`).

### 8.2 Branches

| Branche | Rôle | Propriétaire principal |
|---------|------|------------------------|
| `main` | Version stable, code validé | Tous (via PR) |
| `data/protocol` | Travail de la Personne A (datasets, splits, protocole) | A |
| `model/training` | Travail de la Personne B (modèles, entraînement) | B |
| `eval/app` | Travail de la Personne C (évaluation, robustesse, Streamlit) | C |
| `report/` | Rédaction finale du rapport (créée en semaine 7) | Tous |

**Règles** :
- Une branche = **un objectif clair** (ex. `data/exploration-cifake`, pas `data/stuff`).
- Une branche ne vit pas plus de **2 semaines** : si elle traîne, la découper.
- Après merge, la branche est **supprimée** (locale et distante).
- Ne jamais travailler directement sur `main`.

### 8.3 Convention de nommage des commits

Format imposé (inspiré de **Conventional Commits**) :

```text
<type>(<scope>): <description courte à l'impératif>
```
**Types autorisés** :

| Type | Usage | Exemple |
|------|-------|---------|
| `feat` | Nouvelle fonctionnalité | `feat(dataset): add CIFAKE loader` |
| `fix` | Correction de bug | `fix(split): correct original_id grouping` |
| `docs` | Documentation uniquement | `docs(literature): add GenImage biases` |
| `data` | Ajout/modification de données ou CSV | `data(metadata): generate CIFAKE metadata.csv` |
| `exp` | Expérience (entraînement, évaluation) | `exp(baseline): train ResNet-18 10 epochs` |
| `refactor` | Réorganisation sans changement de comportement | `refactor(eval): move metrics to src/evaluation` |
| `test` | Ajout/modification de tests | `test(split): add anti-leak audit test` |
| `chore` | Tâche annexe (config, dépendances) | `chore(deps): add torchvision to requirements` |
| `style` | Formatage (pas de changement de logique) | `style: apply black formatting` |

**Scopes recommandés** (entre parenthèses) :
- `dataset`, `split`, `metadata`, `preprocessing` (A)
- `model`, `train`, `baseline`, `ood` (B)
- `eval`, `metrics`, `robustness`, `app`, `streamlit` (C)
- `docs`, `literature`, `methodology`, `limitations` (tous)
- `deps`, `config`, `ci` (transversal)

**Règles de rédaction** :
- Description **à l'impératif présent** (« add », pas « added » ni « adds »).
- **Pas de point final**.
- **Maximum 72 caractères** pour la première ligne.
- En anglais (cohérence avec le code et les bibliothèques).
- Si le commit nécessite une explication, ajouter un **corps** après une ligne vide :

```text

feat(split): add anti-leak audit for OOD generator

The audit script checks that:

- no original_id appears in two splits
- generator C only appears in test_ood
- class balance is respected in each split

```
**Exemples valides** :

```text 

docs(literature): add dataset licenses section
data(metadata): generate CIFAKE metadata.csv
exp(baseline): train ResNet-18 with frozen backbone
fix(metrics): correct F1-score for imbalanced batches
test(split): verify no leakage between train and val
chore(deps): pin torch to 2.2.0 for MPS compatibility
```
**Exemples invalides** :

```text 

update stuff # pas de type, pas de scope, vague
Added new file. # passé, point final, pas de type
fix: bug # description trop vague
FEAT(DATASET): ADD LOADER # majuscules interdites

```
### 8.4 Messages de Pull Request

Format du titre de PR (identique aux commits) :

```

<type>(<scope>): <résumé de la PR>

```
Le corps de la PR doit contenir :
1. **Contexte** : pourquoi cette PR existe.
2. **Changements** : liste des modifications.
3. **Tests effectués** : comment tu as vérifié que ça marche.
4. **Points d'attention pour le relecteur** : ce sur quoi il doit se concentrer.
5. **Références** : issues liées, notebooks concernés, phases du plan.

**Exemple** :
```markdown
## Contexte
Phase 3 : construction du split train/val/test par générateur.

## Changements
- Ajout de `src/data/split.py`
- Ajout de `src/data/audit_split.py`
- Génération de `data/processed/splits.csv`
- Mise à jour de `docs/methodology.md` (section 4)

## Tests effectués
- [x] `audit_split.py` ne détecte aucune fuite
- [x] Générateur C absent de train et val
- [x] Ratio 50/50 respecté dans chaque split
- [x] Relecture croisée par C

## Points d'attention
Vérifier que `original_id` est bien propagé aux images transformées.

## Références
Phase 3 du plan, section 5.4 et 5.5.
```

### 8.5 Règles de merge

- **Squash and merge** pour garder un historique linéaire sur `main`.
- **Rebase** la branche sur `main` avant d'ouvrir la PR (pas de merge commit inutile).
- **1 approbation minimum** avant merge (2 pour les phases critiques : Phase 3 split, Phase 6 OOD, Phase 8 résultats).
- **Pas de merge le vendredi soir** : si quelque chose casse, personne ne debug jusqu'à lundi.
- Après merge : **supprimer la branche** et **mettre à jour le `CHANGELOG.md`**.

### 8.6 Fichiers à ne jamais commiter

- `data/raw/` et `data/processed/` (sauf `.gitkeep` et `README.md`).
- `models/*.pth`, `*.pt`, `*.ckpt`.
- `results/figures/*.png` volumineux (préférer les régénérer via scripts).
- Environnements virtuels (`venv/`, `.venv/`).
- Fichiers macOS (`.DS_Store`).
- Notebooks avec outputs volumineux (nettoyer avant commit : `jupyter nbconvert --clear-output`).

### 8.7 Commandes Git utiles (mémo équipe)
```bash
# Cloner le dépôt
git clone https://github.com/<org>/ai-generated-image-detection.git
cd ai-generated-image-detection

# Créer sa branche (une seule fois par objectif)
git checkout -b data/exploration-cifake

# Vérifier l'état avant de commiter
git status
git diff

# Ajouter des fichiers précis (pas de git add . aveugle)
git add src/data/split.py src/data/audit_split.py docs/methodology.md

# Commit avec convention
git commit -m "data(split): add source-based train/val/test split"

# Pousser la branche
git push -u origin data/exploration-cifake

# Se mettre à jour avec main (avant PR)
git fetch origin
git rebase origin/main

# Nettoyer les notebooks avant commit
jupyter nbconvert --clear-output --inplace notebooks/*.ipynb

# Voir l'historique lisible
git log --oneline --graph --decorate -20

# Annuler un fichier ajouté par erreur (avant commit)
git restore --staged fichier.py

# Annuler les modifications locales d'un fichier (attention)
git restore fichier.py
```

### 8.8 Synchronisation hebdomadaire
Chaque **samedi** :

1. Chaque membre merge ses PR en attente.
2. Mise à jour de `CHANGELOG.md` (section « Semaine N »).
3. Tag éventuel : `git tag -a v0.N -m "Fin semaine N"`.
4. Message dans le canal d'équipe : « Semaine N clôturée, branche main à jour. »

### 8.9 Que faire en cas de conflit

1. **Ne pas paniquer** : un conflit est normal.
2. `git fetch origin && git rebase origin/main` sur sa branche.
3. Résoudre les conflits **fichier par fichier**, pas en masse.
4. Tester **après** résolution (le code doit toujours tourner).
5. `git rebase --continue` puis `git push --force-with-lease` (jamais `--force` seul).
6. Si c'est trop complexe : **demander de l'aide** à un autre membre avant de tout casser.

### 8.10 Règle d'or

> **Un commit = une idée. Une PR = un objectif. Une branche = un rôle.**
> Si tu hésites sur le nom d'un commit, c'est que tu fais trop de choses à la fois : découpe.

## 9. Modèles finaux

Trois checkpoints sont conservés dans `models/` :

| Modèle | Architecture | Entraînement | Seuil | Accuracy enregistrée |
|---|---|---|---:|---:|
| `resnet18_baseline.pth` | ResNet-18 | GenImage : SD v1.4 + BigGAN | 0,4390 | 98,57 % (validation) |
| `efficientnet_b0_baseline.pth` | EfficientNet-B0 | GenImage : SD v1.4 + BigGAN | 0,5499 | 99,43 % (validation) |
| `efficientnet_b0_midjourney_dalle_corrected.pth` | EfficientNet-B0 | Midjourney + DALL-E + Stable Diffusion | 0,6795 | 94,30 % (test exploratoire) |

Dans `results/tables/hyperparameters.csv`, `accuracy_reference` indique le split
et le score reporté, tandis que `seuil_mesure` précise le seuil appliqué pour ce
score. Les accuracies baseline sont les résultats d'entraînement/validation à
la décision standard (argmax, équivalente au seuil 0,5) ; les seuils 0,4390 et
0,5499 sont les seuils distinctement calibrés sur validation. Pour le modèle
corrigé, l'accuracy de 94,30 % correspond au seuil test de 0,6795.

### 9.1 Correction des labels Midjourney/DALL-E

Dans le dataset Parquet d'origine, `0 = fake` et `1 = real`. Pour conserver la
convention commune au projet (`0 = real`, `1 = fake / IA`), le script
`src/data/extract_midjourney_dalle.py` inverse le label à l'extraction
(`label = 1 - row["label"]`). Les images sont ensuite rangées sous
`images/{train,test}/real/` et `images/{train,test}/fake/`. Le Dataset utilise
explicitement `class_to_idx = {"real": 0, "fake": 1}` ; il ne dépend donc pas de
l'ordre alphabétique par défaut d'ImageFolder.

Après correction, le corpus extrait comporte 5 000 images d'entraînement et
1 000 images de test, équilibrées entre les deux classes. Le modèle corrigé est
enregistré dans un nouveau checkpoint afin de préserver les modèles antérieurs.

### 9.2 Résultats Midjourney/DALL-E/SD

Sur les 1 000 images de test, au seuil calibré de 0,6795 :

- Accuracy : **94,30 %**
- F1 : **94,26 %**
- ROC-AUC : **0,9820**
- Matrice de confusion (réel puis prédit, ordre `real`, `fake`) :
  `[[475, 25], [32, 468]]`

Au seuil standard de 0,5, l'accuracy est de 93,90 %. L'ancien modèle entraîné
avec l'ordre de labels inversé obtient 93,30 % d'accuracy après inversion de ses
sorties sur ce même test corrigé. Son ancien score de 93,9 % utilisait des
labels incohérents et n'est pas comparable.

**Limite importante :** le jeu de test Midjourney/DALL-E a été utilisé pour
choisir le meilleur epoch et pour calibrer le seuil. Ces résultats sont
exploratoires et probablement optimistes ; ils ne constituent pas une mesure
indépendante de généralisation. Les accuracies baseline ci-dessus sont des
résultats de validation GenImage, pas des résultats du même test.

