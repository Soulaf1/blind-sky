# Blind Sky : classification d'images de galaxies

Classification de galaxies en 10 types morphologiques avec un CNN, puis avec du transfer learning (ResNet18), en PyTorch.

> Ce projet prépare le challenge Blind Sky (computer vision). Il utilise un dataset public de galaxies pour construire et valider le pipeline.

## Objectif

Entraîner un modèle capable de reconnaître le type d'une galaxie à partir de son image, puis analyser où il se trompe.

## Données

Galaxy10 DECaLS : 17 736 images de galaxies (256×256), 10 classes.

- 15 962 images pour l'entraînement et la validation (85 % / 15 %, découpage stratifié)
- 1 774 images de test, jamais vues pendant l'entraînement

Le dataset est déséquilibré : de 306 images (Cigar Shaped Smooth) à 2 395 images (Round Smooth) dans le jeu d'entraînement initial.

## Méthode

1. **Baseline** : petit CNN de 4 blocs convolutifs (391 946 paramètres), entraîné de zéro, 15 époques, Adam (lr = 1e-3).
2. **Transfer learning** : ResNet18 pré-entraîné sur ImageNet, dernière couche remplacée (10 classes), 15 époques, Adam (lr = 1e-4) avec décroissance cosinus.
3. **Prétraitement** : redimensionnement 128×128, normalisation, augmentation (retournements horizontal et vertical, rotation aléatoire) sur l'entraînement uniquement.
4. **Évaluation** : accuracy, F1 par classe, F1 macro et matrice de confusion sur le jeu de test.

## Résultats (jeu de test)

| Modèle | Accuracy | F1 macro |
|---|---|---|
| Baseline CNN | 71,9 % | 0,666 |
| ResNet18 (transfer learning) | **84,7 %** | **0,837** |

Le transfer learning apporte environ +13 points d'accuracy et +0,17 de F1 macro.

### F1 par classe

| Classe | Baseline | ResNet18 |
|---|---|---|
| Disturbed | 0,230 | 0,516 |
| Merging | 0,664 | 0,897 |
| Round Smooth | 0,876 | 0,930 |
| In-between Round Smooth | 0,820 | 0,916 |
| Cigar Shaped Smooth | 0,444 | 0,897 |
| Barred Spiral | 0,737 | 0,847 |
| Unbarred Tight Spiral | 0,668 | 0,762 |
| Unbarred Loose Spiral | 0,605 | 0,746 |
| Edge-on without Bulge | 0,793 | 0,921 |
| Edge-on with Bulge | 0,819 | 0,938 |

### Courbes d'entraînement

![Courbes baseline](images/courbes_baseline.png)
![Courbes ResNet18](images/courbes_resnet18.png)

### Matrices de confusion

![Matrice de confusion baseline](images/matrice_baseline.png)
![Matrice de confusion ResNet18](images/matrice_resnet18.png)

## Analyse des erreurs

- **Disturbed** est la classe la plus difficile (F1 0,516 avec ResNet18, 0,230 avec la baseline) : ces galaxies déformées n'ont pas de forme nette et sont le plus souvent prédites Unbarred Loose Spiral. Cette confusion apparaît dans tous les entraînements réalisés.
- **Unbarred Tight Spiral et Unbarred Loose Spiral** sont confondues entre elles (environ 26 à 29 images dans chaque sens) : la différence, le serrage des bras, est subtile à 128×128 pixels.
- **Cigar Shaped Smooth** passe de 0,444 à 0,897 de F1, mais avec seulement 28 images de test ce score est très sensible à quelques images.
- La **baseline** est instable (validation qui oscille d'une époque à l'autre), alors que le ResNet18 est stable grâce au pré-entraînement et à la décroissance du learning rate.
- Les résultats varient de quelques points d'un entraînement à l'autre (la baseline a donné entre 67,6 % et 71,9 % sur deux exécutions).

## Pistes d'amélioration

- Poids de classes dans la loss pour mieux traiter Disturbed
- Résolution plus grande (224×224) pour distinguer les spirales
- Modèles plus gros (ResNet50, EfficientNet)
- Démo web : upload d'une image et prédiction de la classe

## Structure du repo

```
blind-sky/
├── notebooks/
│   └── blind_sky_galaxy_classification.ipynb
├── images/
├── requirements.txt
└── README.md
```

## Lancer le projet

1. Ouvrir le notebook dans Google Colab.
2. Activer un GPU (*Exécution → Modifier le type d'environnement d'exécution → T4 GPU*).
3. Exécuter les cellules dans l'ordre (*Restart session and run all*). Le notebook utilise Google Drive pour sauvegarder les modèles et les figures.

Durée totale : environ 30 minutes sur un GPU T4.

## Technologies

Python, PyTorch, torchvision, Hugging Face Datasets, scikit-learn, matplotlib, seaborn
