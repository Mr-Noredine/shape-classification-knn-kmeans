import csv
from pathlib import Path

import numpy as np

BASE_DIR = Path(__file__).resolve().parent
DATASET_DIR = BASE_DIR.parent / "BDshape"


## il faut faire une boucle sur tous les fichiers, chaque fichier: recuperer son contenu et le stocker dans un vecteur et mettre le vecteur dans la bonne ligne et colonne separer avec des points vergule.
## format SxxNyyy.pgm des images
listeDossier = ["E34", "F0", "F2", "GFD","SA"]
fieldnames = (
    [f"E34_{i:02d}" for i in range(1, 17)] +
    [f"F0_{i:03d}"  for i in range(1, 129)] +
    [f"F2_{i:03d}"  for i in range(1, 129)] +
    [f"GFD_{i:03d}" for i in range(1, 101)] +
    [f"SA_{i:02d}"  for i in range(1, 91)] +
    ["Classe"]
)


with open(BASE_DIR / "donnees.csv", "w", newline="", encoding="utf-8") as fichier_csv:
    csv_writer = csv.writer(fichier_csv, delimiter=',')
    csv_writer.writerow(fieldnames)

    ## avec la boucle i on va itérer sur les 9 classes
    for i in range (1, 10):
        ## la boucle j va itérer sur tous les 11 échantillons de la classe i,
        for j in range (1, 12):
            ## le bute est de calculer le vecteur pour chaque fichier S{i}N{j}.[E34|SA|F0|F2|GFD], puis écrire le contenue de vecteur dans la meme ligne dans le fichier .csv
            ligne_csv = np.array([])
            for dossier in listeDossier:
                filepath = DATASET_DIR / dossier / f"s{i:02d}n{j:03d}.{dossier}"
                with open(filepath, "r", encoding="utf-8") as fichier:
                    lignes = fichier.readlines()
                # creer un vecteur pour stocker le contenu de fichier
                vecteur = np.array([])
                for ligne_image in lignes:
                    vecteur = np.append(vecteur, float(ligne_image.strip()))
                ligne_csv = np.append(ligne_csv,vecteur)

            ligne_csv = np.append(ligne_csv,int(i-1))    # ajout de numéro de classe 1 à 9
            csv_writer.writerow(ligne_csv)
