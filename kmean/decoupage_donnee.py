import csv
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent

fieldnames = (
    [f"E34_{i:02d}" for i in range(1, 17)] +
    [f"F0_{i:03d}"  for i in range(1, 129)] +
    [f"F2_{i:03d}"  for i in range(1, 129)] +
    [f"GFD_{i:03d}" for i in range(1, 101)] +
    [f"SA_{i:02d}"  for i in range(1, 91)] +
    ["Classe"]
)

# le bute est de partager les données: on a 11 échantillons/Classe
# On va prendre 7 échantillons pour l'entrainement et 2 pour la validation et 2 pour le teste
# 63 images pour l'apprentissage
# 18 images pour la validation
# 18 images pour le teste

learning_data = open(
    BASE_DIR / "apprentissage_data.csv", "w", newline="", encoding="utf-8"
)
validation_data = open(
    BASE_DIR / "validation_data.csv", "w", newline="", encoding="utf-8"
)
test_data = open(BASE_DIR / "test_data.csv", "w", newline="", encoding="utf-8")

data = open(BASE_DIR / "donnees.csv", "r", newline="", encoding="utf-8")


learning_csv_writer = csv.writer(learning_data, delimiter=',')
learning_csv_writer.writerow(fieldnames)

validation_csv_writer = csv.writer(validation_data, delimiter=',')
validation_csv_writer.writerow(fieldnames)

test_csv_writer = csv.writer(test_data, delimiter=',')
test_csv_writer.writerow(fieldnames)

data_csv_reader = csv.reader(data, delimiter=',')

i = 0
header=True
for row in data_csv_reader:
    if header:              ## pour sauter la premiere ligne (les headers) de fichier data
        header=False
        continue
    i+=1
    if (i < 8):
       learning_csv_writer.writerow(row)
       continue
    elif(i < 10):
        validation_csv_writer.writerow(row)
        continue
    elif(i < 12):
        if (i ==11):
            i=0
        test_csv_writer.writerow(row)
        continue


learning_data.close()
validation_data.close()
test_data.close()
data.close()
