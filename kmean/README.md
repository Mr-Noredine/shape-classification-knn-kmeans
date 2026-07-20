# Pipeline K-means

Les commandes peuvent être lancées depuis la racine du dépôt.

## Préparation des données

Pour reconstruire les CSV depuis `BDshape/` :

```bash
python kmean/generate_csv.py
python kmean/decoupage_donnee.py
```

Les fichiers `donnees.csv`, `apprentissage_data.csv`, `validation_data.csv` et `test_data.csv` sont créés dans ce dossier.

## Exécution

```bash
python kmean/kmean.py
```

Les clusters 2D, matrices de confusion et courbes du coude sont enregistrés dans `figures_kmeans/`. La console affiche le taux de reconnaissance, la précision macro, le rappel macro et la F2-mesure.
