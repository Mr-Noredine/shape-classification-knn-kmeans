# Classification de formes avec KNN et K-means

Projet académique de reconnaissance de formes sur la base **BDshape**. Il compare une approche supervisée (**K-Nearest Neighbors**) et une approche non supervisée (**K-means**) à partir de cinq familles de descripteurs : E34, F0, F2, GFD et SA.

Le prétraitement combine une normalisation Min-Max et, selon l'expérience, une réduction de dimension par analyse en composantes principales (PCA). Les évaluations comprennent des matrices de confusion, le taux de reconnaissance, la précision, le rappel et les F-mesures.

## Structure

```text
.
├── BDshape/                              # Images et descripteurs source
├── kmean/                                # Pipeline K-means et figures générées
├── knn/                                  # Pipeline KNN
├── ProjetM1RF2025.pdf                    # Sujet du projet
├── Rapport Reconnaissance des Formes.pdf # Rapport complet
└── requirements.txt                      # Dépendances Python testées
```

Les copies locales `kmean/BDshape/` et `knn/BDshape/` sont conservées sur la machine d'origine, mais ignorées par Git car elles sont identiques au dossier `BDshape/` situé à la racine.

## Installation

Python 3.11 ou une version ultérieure est nécessaire.

```bash
git clone https://github.com/VOTRE-UTILISATEUR/shape-classification-knn-kmeans.git
cd shape-classification-knn-kmeans

python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Sous Windows PowerShell, la commande d'activation est `.venv\Scripts\Activate.ps1`.

## Exécution

Toutes les commandes ci-dessous peuvent être lancées depuis la racine du dépôt.

### K-means

Les CSV nécessaires sont déjà fournis. Pour les reconstruire à partir de `BDshape/`, puis exécuter l'analyse :

```bash
python kmean/generate_csv.py
python kmean/decoupage_donnee.py
python kmean/kmean.py
```

Les graphiques sont enregistrés dans `kmean/figures_kmeans/` et les classifications d'apprentissage dans `kmean/kmeans_classified_csv.csv`.

### KNN

```bash
python knn/generate_csv_knn.py
python knn/knn.py
```

Le script affiche dans la console les métriques pour 9 classes, puis pour les 5 premières classes et pour chaque descripteur. Les graphiques s'ouvrent avec Matplotlib.

## Protocole expérimental

- Jeu de données : 9 classes de 11 échantillons.
- K-means : 7 échantillons d'apprentissage, 2 de validation et 2 de test par classe.
- KNN : 8 échantillons d'apprentissage et 3 de test par classe.
- Aléa K-means/PCA fixé avec `random_state=42` lorsque l'algorithme le permet.

Le détail de la méthodologie, des résultats et de leur interprétation se trouve dans [le rapport](./Rapport%20Reconnaissance%20des%20Formes.pdf).

## Auteurs

- ZOUAUOI Azouaou
- MOHAMMEDI Noureddine

Projet de M1 Informatique, année universitaire 2025-2026, encadré par Laurent Wendling.

## Données et licence

Aucune licence de redistribution n'est fournie avec le projet. Avant de rendre le dépôt public, vérifiez les droits applicables au jeu de données BDshape, au sujet et au rapport. Un dépôt privé est recommandé tant que ce point n'est pas confirmé.
