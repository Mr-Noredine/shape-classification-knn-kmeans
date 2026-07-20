# Pipeline KNN

Les commandes peuvent être lancées depuis la racine du dépôt.

## Préparation des données

Pour reconstruire `mon_fichier_csv.csv` depuis `BDshape/` :

```bash
python knn/generate_csv_knn.py
```

## Exécution

```bash
python knn/knn.py
```

La console affiche le taux de reconnaissance, la précision, le rappel, la F1-mesure et les matrices de confusion. Les graphiques sont affichés avec Matplotlib.
