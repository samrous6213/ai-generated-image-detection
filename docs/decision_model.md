# Décision sur le modèle retenu

> **Compte-rendu — Phase 5 : sélection du modèle**  
> Dernière mise à jour : 07-12-2026

## 1. Participants

| Rôle | Responsable |
|------|-------------|
| Data & protocole | Amrous Sara (A) |
| Modèles & entraînement | Bellarha Salma (B) |
| Évaluation, robustesse & application | Ait El Had Nezha (C) |

## 2. Question de décision

Quel modèle constitue le meilleur compromis entre **performance de validation**,
**capacité de généralisation** et **coût de déploiement** pour la détection
d'images générées par intelligence artificielle ?

## 3. Modèles comparés

| Modèle | Rôle dans l'étude | Paramètres | Accuracy validation |
|--------|-------------------|-----------:|--------------------:|
| **EfficientNet-B0** | Candidat principal | ~5,3 M | **99,43 %** |
| **ResNet-18** | Modèle de référence | ~11,2 M | 98,57 % |

>⚠️ Note : Le résultat d'EfficientNet-B0 (99.43%) présente un pattern Val Loss < Train Loss non encore expliqué (dû au Dropout/BatchNorm ou à un artefact du dataset). Ce chiffre est donc provisoire et devra être confirmé par l'évaluation OOD.

Les deux modèles ont été entraînés avec le même split GenImage, les mêmes
transformations, le même batch size (32), l'optimiseur Adam, un learning rate
de 0,001, une perte CrossEntropyLoss et cinq époques. Seule l'architecture change
entre les deux expériences.

## 4. Critères de comparaison

| Critère | EfficientNet-B0 | ResNet-18 | Lecture |
|---------|-----------------|-----------|---------|
| Accuracy de validation | **99,53 %** | 97,07 % | Avantage EfficientNet-B0 |
| Nombre de paramètres | **~5,3 M** | ~11,2 M | Modèle plus léger |
| Mémoire et coût d'inférence | **Plus faible** | Plus élevé | Avantage EfficientNet-B0 |
| Rôle scientifique | Candidat | Baseline | Comparaison directe possible |
| Généralisation OOD | À mesurer | À mesurer | Critère encore non décidé |

## 5. Décision

**EfficientNet-B0 est retenu comme candidat principal, sous réserve de l'évaluation OOD pour l'application de
démonstration Streamlit**, en raison de sa meilleure accuracy de validation et
de son nombre réduit de paramètres.

**ResNet-18 est conservé comme baseline de référence** afin de contrôler
l'apport de l'architecture EfficientNet-B0 et de permettre une comparaison
scientifique sur les ensembles de test standard, OOD et de robustesse.

Cette décision porte sur la **performance observée en distribution**.
Elle ne constitue pas une conclusion sur la généralisation du modèle à des
générateurs inconnus.

## 6. Arguments retenus

### 6.1 Reproductibilité de la comparaison

- Les deux architectures utilisent le même split de données.
- Les transformations d'entraînement et d'évaluation sont identiques.
- Les hyperparamètres sont strictement comparables.
- Les graines aléatoires sont fixées à 42.
- Les checkpoints les plus performants sur la validation ont été conservés.

Ces garanties permettent d'attribuer les différences observées principalement
à l'architecture, et non à une différence de protocole.

### 6.2 Performance et efficacité

EfficientNet-B0 présente une avance de **0,86 points d'accuracy** sur ResNet-18
sur la validation. Avec environ deux fois moins de paramètres, il constitue
également le choix le plus adapté à une application locale ou interactive.

### 6.3 Limite importante

Une accuracy élevée sur la validation ne garantit pas une bonne généralisation
hors distribution. Les artefacts spécifiques aux générateurs présents
pendant l'entraînement peuvent être appris à la place de caractéristiques
générales de génération d'image.

## 7. Scénarios d'évaluation OOD

Les deux modèles seront évalués une seule fois sur **GLIDE**, générateur
réservé au test hors distribution.

| Résultat attendu | Interprétation |
|------------------|----------------|
| EfficientNet-B0 reste nettement supérieur | Son gain en validation semble se transmettre à l'OOD |
| Les deux modèles obtiennent des performances proches | La complexité supérieure ne garantit pas une meilleure généralisation |
| ResNet-18 résiste mieux | La performance de validation surestime le potentiel d'EfficientNet-B0 |
| Les deux modèles s'effondrent | Le séparateur appris dépend fortement des générateurs connus |

La sélection du modèle final devra tenir compte du résultat OOD, des
faux positifs et des faux négatifs, ainsi que du coût d'inférence.

## 8. Décisions associées

- Le seuil de décision sera déterminé sur la **validation uniquement**.
- GLIDE restera exclu de l'entraînement et de la validation.
- Les checkpoints seront figés avant l'évaluation OOD.
- EfficientNet-B0 sera utilisé dans l'application **avant** toute conclusion
  définitive sur sa généralisation.
- Les limitations du modèle retenu seront décrites dans
  [`limitations.md`](./limitations.md).

## 9. Conclusion

> Le choix d'EfficientNet-B0 repose sur une meilleure accuracy de validation,
> un modèle plus compact et une capacité à répondre au compromis demandé entre
> performance et déploiement. Cette décision reste provisoire au regard de
> l'hypothèse centrale du projet : la qualité sur les générateurs connus doit
> être confrontée à la capacité de généralisation sur GLIDE.

## 10. Traçabilité

- **Données et split** : [`methodology.md`](./methodology.md)
- **Protocole OOD** : [`ood_protocol.md`](./ood_protocol.md)
- **Limites et interprétation** : [`limitations.md`](./limitations.md)
- **Checkpoints** : `models/resnet18_baseline.pth`,
  `models/efficientnet_b0_baseline.pth`
- **Comparaison détaillée** : `results/tables/hyperparameters.csv`