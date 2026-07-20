"""# Utilisation des KNN

application de l'algorithme knn sur les 9 classes
"""

import ast
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.decomposition import PCA
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import MinMaxScaler

BASE_DIR = Path(__file__).resolve().parent

df = pd.read_csv(BASE_DIR / "mon_fichier_csv.csv")
# la devision des données de train et de test va se faire manuelement

df_train = df.groupby("classes").head(8) # il faut prendre que les 8 premieres de chaque classes
df_test = df.drop(df_train.index) # recuperer ce qui reste du dataset cad les trois dernieres lignes de chaque classe

# diviser les données de test en entrées et sorties
# données de train
X_train = df_train.drop("classes", axis=1)  # axis=1 (agit sur les colonnes quand egale a 1 et sur les lignes quand egale a 0) pour dire prend tout sauf la derniere colonne
y_train = df_train["classes"]

# données de test
X_test = df_test.drop("classes", axis = 1)
y_test = df_test["classes"]

"""conversion et reduction de dimentionnalité"""

X_train_1 = X_train.apply(lambda col: col.map(lambda x: ast.literal_eval(x)))
X_test_1  = X_test.apply(lambda col: col.map(lambda x: ast.literal_eval(x)))


# transformer les valeurs de "classes" en valeurs entieres
y_train = y_train.astype(int)
y_test  = y_test.astype(int)

# Définir le nombre de composantes pour réduire la dimension
pca = PCA(n_components = 16)

# transformation en des tableau numpy
# train
X_train_E34 = [np.array(x)for x in X_train_1["E34"]]
X_train_GFD = [np.array(x)for x in X_train_1["GFD"]]
X_train_F0 = [np.array(x)for x in X_train_1["F0"]]
X_train_F2 = [np.array(x)for x in X_train_1["F2"]]
X_train_SA = [np.array(x)for x in X_train_1["SA"]]

#test
X_test_E34 = [np.array(x)for x in X_test_1["E34"]]
X_test_GFD = [np.array(x)for x in X_test_1["GFD"]]
X_test_F0 = [np.array(x)for x in X_test_1["F0"]]
X_test_F2 = [np.array(x)for x in X_test_1["F2"]]
X_test_SA = [np.array(x)for x in X_test_1["SA"]]

# application du pca sur les données de train et de test
X_train_apres_pca = []
X_test_apres_pca = []

for X_train_feat, X_test_feat in zip(
        [X_train_E34, X_train_GFD, X_train_F0, X_train_F2, X_train_SA],
        [X_test_E34, X_test_GFD, X_test_F0, X_test_F2, X_test_SA]):

    pca = PCA(n_components=16)
    X_train_apres_pca.append(pca.fit_transform(X_train_feat))  # fit_transform car il ca recalculer les parametres a chaque fois
    X_test_apres_pca.append(pca.transform(X_test_feat))        # transform seulement utilise les derniers parametre calculer dans les données de train

# Chaque ligne est la concaténation de toute les colonnes poour avoir un seul vecteur
# dans chaque ligne cela est fait pour combiner toute les features de mon dataset et les utilisées tous dans le knn
X_train_final = np.hstack(X_train_apres_pca)
X_test_final = np.hstack(X_test_apres_pca)

print(X_train_final.shape)
print(X_test_final.shape)

"""# Application de l'algorithme knn"""

scaler = MinMaxScaler()  # applique la normalisation sur nos données
X_train_scaled = scaler.fit_transform(X_train_final)
X_test_scaled  = scaler.transform(X_test_final)

# implementation de l'algo
knn = KNeighborsClassifier(n_neighbors=3)
knn.fit(X_train_scaled, y_train) # dans le knn ce bout de code ne fait rien en réalité car cet algorithme ne s'entraine pas il fait juste des calcul
                                 # et ces calcul se font dont le predict pour les nouvelle données ( en gros c'est pas un probleme qui a besoin d'entrainement)

y_pred = knn.predict(X_test_scaled)

# 5️⃣ Matrice de confusion
print("Matrice de confusion :")
print(confusion_matrix(y_test, y_pred))

# 6️⃣ Rapport de classification (précision, rappel, F1-score)
print("\nRapport de classification :")
print(classification_report(y_test, y_pred, digits=3, zero_division=0))

# 7️⃣ Métriques séparées si tu veux les afficher individuellement
precision = precision_score(y_test, y_pred, average='weighted', zero_division=0)
recall = recall_score(y_test, y_pred, average='weighted', zero_division=0)
f1 = f1_score(y_test, y_pred, average='weighted', zero_division=0)

print(f"Précision : {precision:.3f}")
print(f"Rappel : {recall:.3f}")
print(f"F1-score : {f1:.3f}")

# exemple pour afficher la matrice de confusion
plt.figure("Matrice de confusion (9 classes) - Tous critères")
sns.heatmap(confusion_matrix(y_test, y_pred), annot=True, fmt='d', cmap='Blues')
plt.xlabel('Clusters prédits')
plt.ylabel('Classes réelles')
plt.show()
plt.close()

# --- Critères d’évaluation
def eval_from_cm(cm, label=""):
      nbe_elements_testés = np.sum(cm)
      nbe_elements_bien_reconnus = np.sum(np.diag(cm))
      T_rec = nbe_elements_bien_reconnus/ nbe_elements_testés
      T_conf = 1 - T_rec

      print(f"Évaluation: << {label} >>")
      print("- Taux de reconnaissance: {:.2%}".format(T_rec))
      print("- Taux de confusion:      {:.2%}".format(T_conf))

eval_from_cm(confusion_matrix(y_test, y_pred))

plt.figure(figsize=(8,6))

# données d'entraînement
plt.scatter(X_train_scaled[:,0], X_train_scaled[:,1],
            c=y_train, cmap="viridis", marker='o', s=50, alpha=0.5, label="Train")

# données test (prédictions)
plt.scatter(X_test_scaled[:,0], X_test_scaled[:,1],
            c=y_pred, cmap="viridis", marker='s', s=80, edgecolor='k', label="Test")

plt.title("Visualisation KNN (Train + Test Prédits)")
plt.xlabel("Feature 1")
plt.ylabel("Feature 2")
plt.legend()
plt.grid(True)
plt.show()
plt.close()

precision = []
rappel = []
mes_f1_score = []
ks = [int(i) for i in range(1,20)]
for k in ks:
  knn = KNeighborsClassifier(n_neighbors=k)
  knn.fit(X_train_scaled, y_train)
  y_pred = knn.predict(X_test_scaled)

  precision.append(precision_score(y_test, y_pred, average='weighted', zero_division=0))
  rappel.append(recall_score(y_test, y_pred, average='weighted', zero_division=0))
  #mes_f1_score.append(f1_score(y_test, y_pred, average='weighted'))

plt.figure(figsize=(10,6))

plt.plot(ks, precision, marker='o', label="Précision")
plt.plot(ks, rappel, marker='s', label="Rappel")
#plt.plot(ks, f1_score, marker='^', label="F1-score")

plt.title("Évolution des métriques KNN selon k")
plt.xlabel("Nombre de voisins (k)")
plt.ylabel("Score")
plt.grid(True)
plt.legend()
plt.show()
plt.close()

"""# application sur les 5 premieres classes seulement"""

df = pd.read_csv(BASE_DIR / "mon_fichier_csv.csv")
# la devision des données de train et de test va se faire manuelement

# prendre que les 5 premiere classes
df = df[:55]

df_train = df.groupby("classes").head(8) # il faut prendre que les 8 premieres de chaque classes
df_test = df.drop(df_train.index) # recuperer ce qui reste du dataset cad les trois dernieres lignes de chaque classe

# diviser les données de test en entrées et sorties
# données de train
X_train = df_train.drop("classes", axis=1)  # axis=1 (agit sur les colonnes quand egale a 1 et sur les lignes quand egale a 0) pour dire prend tout sauf la derniere colonne
y_train = df_train["classes"]

# données de test
X_test = df_test.drop("classes", axis = 1)
y_test = df_test["classes"]

# convertir string en liste de float car avant on j'avais liste de strings , maintenant liste de liste de float
X_train_1 = X_train.apply(lambda col: col.map(lambda x: ast.literal_eval(x)))
X_test_1  = X_test.apply(lambda col: col.map(lambda x: ast.literal_eval(x)))

# transformer les valeurs de "classes" en valeurs entieres
y_train = y_train.astype(int)
y_test  = y_test.astype(int)

# Définir le nombre de composantes pour réduire la dimension
pca = PCA(n_components = 16)

# transformation en des tableau numpy
# train
X_train_E34 = [np.array(x)for x in X_train_1["E34"]]
X_train_GFD = [np.array(x)for x in X_train_1["GFD"]]
X_train_F0 = [np.array(x)for x in X_train_1["F0"]]
X_train_F2 = [np.array(x)for x in X_train_1["F2"]]
X_train_SA = [np.array(x)for x in X_train_1["SA"]]

#test
X_test_E34 = [np.array(x)for x in X_test_1["E34"]]
X_test_GFD = [np.array(x)for x in X_test_1["GFD"]]
X_test_F0 = [np.array(x)for x in X_test_1["F0"]]
X_test_F2 = [np.array(x)for x in X_test_1["F2"]]
X_test_SA = [np.array(x)for x in X_test_1["SA"]]

X_train_apres_pca = []
X_test_apres_pca = []

for X_train_feat, X_test_feat in zip(
        [X_train_E34, X_train_GFD, X_train_F0, X_train_F2, X_train_SA],
        [X_test_E34, X_test_GFD, X_test_F0, X_test_F2, X_test_SA]):

    pca = PCA(n_components=16)
    X_train_apres_pca.append(pca.fit_transform(X_train_feat))
    X_test_apres_pca.append(pca.transform(X_test_feat))

# Chaque ligne est la concaténation de toute les colonne pooour avoir un seul vecteur
# dans chaque ligne
X_train_final = np.hstack(X_train_apres_pca)
X_test_final = np.hstack(X_test_apres_pca)

print(X_train_final.shape)
print(X_test_final.shape)

scaler = MinMaxScaler()
X_train_scaled = scaler.fit_transform(X_train_final)
X_test_scaled  = scaler.transform(X_test_final)

knn = KNeighborsClassifier(n_neighbors=3)
knn.fit(X_train_scaled, y_train)

y_pred = knn.predict(X_test_scaled)

# 5️⃣ Matrice de confusion
print("Matrice de confusion :")
print(confusion_matrix(y_test, y_pred))

# 6️⃣ Rapport de classification (précision, rappel, F1-score)
print("\nRapport de classification :")
print(classification_report(y_test, y_pred, digits=3, zero_division=0))

# 7️⃣ Métriques séparées si tu veux les afficher individuellement
precision = precision_score(y_test, y_pred, average='weighted', zero_division=0)
recall = recall_score(y_test, y_pred, average='weighted', zero_division=0)
f1 = f1_score(y_test, y_pred, average='weighted', zero_division=0)

print(f"Précision : {precision:.3f}")
print(f"Rappel : {recall:.3f}")
print(f"F1-score : {f1:.3f}")


# exemple pour afficher la matrice de confusion
plt.figure("Matrice de confusion (5 classes) - Tous critères")
sns.heatmap(confusion_matrix(y_test, y_pred), annot=True, fmt='d', cmap='Blues')
plt.xlabel('Clusters prédits')
plt.ylabel('Classes réelles')
plt.show()
plt.close()

# --- Critères d’évaluation
def eval_from_cm(cm, label=""):
      nbe_elements_testés = np.sum(cm)
      nbe_elements_bien_reconnus = np.sum(np.diag(cm))
      T_rec = nbe_elements_bien_reconnus/ nbe_elements_testés
      T_conf = 1 - T_rec

      print(f"Évaluation: << {label} >>")
      print("- Taux de reconnaissance: {:.2%}".format(T_rec))
      print("- Taux de confusion:      {:.2%}".format(T_conf))

eval_from_cm(confusion_matrix(y_test, y_pred))

plt.figure(figsize=(8,6))

# données d'entraînement
plt.scatter(X_train_scaled[:,0], X_train_scaled[:,1],
            c=y_train, cmap="viridis", marker='o', s=50, alpha=0.5, label="Train")

# données test (prédictions)
plt.scatter(X_test_scaled[:,0], X_test_scaled[:,1],
            c=y_pred, cmap="viridis", marker='s', s=80, edgecolor='k', label="Test")

plt.title("Visualisation KNN (Train + Test Prédits)")
plt.xlabel("Feature 1")
plt.ylabel("Feature 2")
plt.legend()
plt.grid(True)
plt.show()
plt.close()

precision = []
rappel = []
mes_f1_score = []
ks = [int(i) for i in range(1,20)]
for k in ks:
  knn = KNeighborsClassifier(n_neighbors=k)
  knn.fit(X_train_scaled, y_train)
  y_pred = knn.predict(X_test_scaled)

  precision.append(precision_score(y_test, y_pred, average='weighted', zero_division=0))
  rappel.append(recall_score(y_test, y_pred, average='weighted', zero_division=0))
  #mes_f1_score.append(f1_score(y_test, y_pred, average='weighted'))

plt.figure(figsize=(10,6))

plt.plot(ks, precision, marker='o', label="Précision")
plt.plot(ks, rappel, marker='s', label="Rappel")
#plt.plot(ks, f1_score, marker='^', label="F1-score")

plt.title("Évolution des métriques KNN selon k")
plt.xlabel("Nombre de voisins (k)")
plt.ylabel("Score")
plt.grid(True)
plt.legend()
plt.show()
plt.close()

"""# KNN sur E34"""

# diviser les données de test en entrées et sorties
# données de train
X_train_E34 = df_train["E34"]
y_train_E34 = df_train["classes"]

# données de test
X_test_E34 = df_test["E34"]
y_test_E34 = df_test["classes"]

# convertir string en liste de float car avant on j'avais liste de strings , maintenant liste de liste de float
X_train_E34 = X_train_E34.apply(lambda x: [float(v) for v in ast.literal_eval(x)])
X_test_E34  = X_test_E34.apply(lambda x: [float(v) for v in ast.literal_eval(x)])

# aplatir pour avoir a la fin des tableaux 2D necessaire pour l'algo knn
X_train_E34 = np.vstack(X_train_E34.values)
X_test_E34  = np.vstack(X_test_E34.values)

# transformer les valeurs de classes en valeurs entieres
y_train_E34 = y_train_E34.astype(int)
y_test_E34  = y_test_E34.astype(int)

# prendre que les valeurs initiales sans les zeros
X_train_E34 = [X_train_E34[i][0:16] for i in range(len(X_train_E34))]
X_test_E34 = [X_test_E34[i][0:16] for i in range(len(X_test_E34))]

print(np.shape(X_train_E34))

scaler = MinMaxScaler()
X_train_scaled_E34 = scaler.fit_transform(X_train_E34)
X_test_scaled_E34  = scaler.transform(X_test_E34)

knn = KNeighborsClassifier(n_neighbors=3)
knn.fit(X_train_scaled_E34, y_train_E34)

# tester le resultat
print("Score :", knn.score(X_test_scaled_E34, y_test_E34))

y_pred = knn.predict(X_test_scaled_E34)

# 5️⃣ Matrice de confusion
print("Matrice de confusion :")
cm_E34 = confusion_matrix(y_test_E34, y_pred)
print(cm_E34)

# 6️⃣ Rapport de classification (précision, rappel, F1-score)
print("\nRapport de classification :")
print(classification_report(y_test_E34, y_pred, digits=3, zero_division=0))

# 7️⃣ Métriques séparées si tu veux les afficher individuellement
precision = precision_score(y_test_E34, y_pred, average='weighted', zero_division=0)
recall = recall_score(y_test_E34, y_pred, average='weighted', zero_division=0)
f1 = f1_score(y_test_E34, y_pred, average='weighted', zero_division=0)

print(f"Précision : {precision:.3f}")
print(f"Rappel : {recall:.3f}")
print(f"F1-score : {f1:.3f}")

# exemple pour afficher la matrice de confusion
plt.figure("Matrice de confusion (E34)")
sns.heatmap(cm_E34, annot=True, fmt='d', cmap='Blues')
plt.xlabel('Clusters prédits')
plt.ylabel('Classes réelles')
plt.show()
plt.close()

# --- Critères d’évaluation
def eval_from_cm(cm, label=""):
      nbe_elements_testés = np.sum(cm)
      nbe_elements_bien_reconnus = np.sum(np.diag(cm))
      T_rec = nbe_elements_bien_reconnus/ nbe_elements_testés
      T_conf = 1 - T_rec

      print(f"Évaluation: << {label} >>")
      print("- Taux de reconnaissance: {:.2%}".format(T_rec))
      print("- Taux de confusion:      {:.2%}".format(T_conf))

eval_from_cm(confusion_matrix(y_test_E34, y_pred))

plt.figure(figsize=(8,6))

# données d'entraînement
plt.scatter(X_train_scaled_E34[:,0], X_train_scaled_E34[:,1],
            c=y_train_E34, cmap="viridis", marker='o', s=50, alpha=0.5, label="Train")

# données test (prédictions)
plt.scatter(X_test_scaled_E34[:,0], X_test_scaled_E34[:,1],
            c=y_pred, cmap="viridis", marker='s', s=80, edgecolor='k', label="Test")

plt.title("Visualisation KNN (Train + Test Prédits)")
plt.xlabel("Feature 1")
plt.ylabel("Feature 2")
plt.legend()
plt.grid(True)
plt.show()
plt.close()

precision = []
rappel = []
mes_f1_score = []
ks = [int(i) for i in range(1,20)]
for k in ks:
  knn = KNeighborsClassifier(n_neighbors=k)
  knn.fit(X_train_scaled_E34, y_train_E34)
  y_pred = knn.predict(X_test_scaled_E34)

  precision.append(precision_score(y_test_E34, y_pred, average='weighted', zero_division=0))
  rappel.append(recall_score(y_test_E34, y_pred, average='weighted', zero_division=0))
  #mes_f1_score.append(f1_score(y_test, y_pred, average='weighted'))

plt.figure(figsize=(10,6))

plt.plot(ks, precision, marker='o', label="Précision")
plt.plot(ks, rappel, marker='s', label="Rappel")
#plt.plot(ks, f1_score, marker='^', label="F1-score")

plt.title("Évolution des métriques KNN selon k")
plt.xlabel("Nombre de voisins (k)")
plt.ylabel("Score")
plt.grid(True)
plt.legend()
plt.show()
plt.close()

"""# KNN sur GFD"""

# diviser les données de test en entrées et sorties
# données de train
X_train_GFD = df_train["GFD"]
y_train_GFD = df_train["classes"]

# données de test
X_test_GFD = df_test["GFD"]
y_test_GFD = df_test["classes"]

# convertir string en liste de float car avant on j'avais liste de strings , maintenant liste de liste de float
X_train_GFD = X_train_GFD.apply(lambda x: [float(v) for v in ast.literal_eval(x)])
X_test_GFD  = X_test_GFD.apply(lambda x: [float(v) for v in ast.literal_eval(x)])

# aplatir pour avoir a la fin des tableaux 2D necessaire pour l'algo knn
X_train_GFD = np.vstack(X_train_GFD.values)
X_test_GFD  = np.vstack(X_test_GFD.values)

# transformer les valeurs de classes en valeurs entieres
y_train_GFD = y_train_GFD.astype(int)
y_test_GFD  = y_test_GFD.astype(int)

# prendre que les valeurs initiales sans les zeros
X_train_GFD = [X_train_GFD[i][0:100] for i in range(len(X_train_GFD))]
X_test_GFD = [X_test_GFD[i][0:100] for i in range(len(X_test_GFD))]

print(np.shape(X_train_GFD))

scaler = MinMaxScaler()
X_train_scaled_GFD = scaler.fit_transform(X_train_GFD)
X_test_scaled_GFD  = scaler.transform(X_test_GFD)

knn = KNeighborsClassifier(n_neighbors=3)
knn.fit(X_train_scaled_GFD, y_train_GFD)

# tester le resultat
print("Score :", knn.score(X_test_scaled_GFD, y_test_GFD))

y_pred = knn.predict(X_test_scaled_GFD)

# 5️⃣ Matrice de confusion
print("Matrice de confusion :")
cm_GFD = confusion_matrix(y_test_GFD, y_pred)
print(cm_GFD)

# 6️⃣ Rapport de classification (précision, rappel, F1-score)
print("\nRapport de classification :")
print(classification_report(y_test_GFD, y_pred, digits=3, zero_division=0))

# 7️⃣ Métriques séparées si tu veux les afficher individuellement
precision = precision_score(y_test_GFD, y_pred, average='weighted', zero_division=0)
recall = recall_score(y_test_GFD, y_pred, average='weighted', zero_division=0)
f1 = f1_score(y_test_GFD, y_pred, average='weighted', zero_division=0)

print(f"Précision : {precision:.3f}")
print(f"Rappel : {recall:.3f}")
print(f"F1-score : {f1:.3f}")

# exemple pour afficher la matrice de confusion
plt.figure("Matrice de confusion (GFD)")
sns.heatmap(cm_GFD, annot=True, fmt='d', cmap='Blues')
plt.xlabel('Clusters prédits')
plt.ylabel('Classes réelles')
plt.show()
plt.close()

# --- Critères d’évaluation
def eval_from_cm(cm, label=""):
      nbe_elements_testés = np.sum(cm)
      nbe_elements_bien_reconnus = np.sum(np.diag(cm))
      T_rec = nbe_elements_bien_reconnus/ nbe_elements_testés
      T_conf = 1 - T_rec

      print(f"Évaluation: << {label} >>")
      print("- Taux de reconnaissance: {:.2%}".format(T_rec))
      print("- Taux de confusion:      {:.2%}".format(T_conf))

eval_from_cm(confusion_matrix(y_test_GFD, y_pred))

plt.figure(figsize=(8,6))

# données d'entraînement
plt.scatter(X_train_scaled_GFD[:,0], X_train_scaled_GFD[:,1],
            c=y_train_GFD, cmap="viridis", marker='o', s=50, alpha=0.5, label="Train")

# données test (prédictions)
plt.scatter(X_test_scaled_GFD[:,0], X_test_scaled_GFD[:,1],
            c=y_pred, cmap="viridis", marker='s', s=80, edgecolor='k', label="Test")

plt.title("Visualisation KNN (Train + Test Prédits)")
plt.xlabel("Feature 1")
plt.ylabel("Feature 2")
plt.legend()
plt.grid(True)
plt.show()
plt.close()

precision = []
rappel = []
mes_f1_score = []
ks = [int(i) for i in range(1,20)]
for k in ks:
  knn = KNeighborsClassifier(n_neighbors=k)
  knn.fit(X_train_scaled_GFD, y_train_GFD)
  y_pred = knn.predict(X_test_scaled_GFD)

  precision.append(precision_score(y_test_GFD, y_pred, average='weighted', zero_division=0))
  rappel.append(recall_score(y_test_GFD, y_pred, average='weighted', zero_division=0))
  #mes_f1_score.append(f1_score(y_test, y_pred, average='weighted'))

plt.figure(figsize=(10,6))

plt.plot(ks, precision, marker='o', label="Précision")
plt.plot(ks, rappel, marker='s', label="Rappel")
#plt.plot(ks, f1_score, marker='^', label="F1-score")

plt.title("Évolution des métriques KNN selon k")
plt.xlabel("Nombre de voisins (k)")
plt.ylabel("Score")
plt.grid(True)
plt.legend()
plt.show()
plt.close()

"""# KNN sur F0"""

# diviser les données de test en entrées et sorties
# données de train
X_train_F0 = df_train["F0"]
y_train_F0 = df_train["classes"]

# données de test
X_test_F0 = df_test["F0"]
y_test_F0 = df_test["classes"]

# convertir string en liste de float car avant on j'avais liste de strings , maintenant liste de liste de float
X_train_F0 = X_train_F0.apply(lambda x: [float(v) for v in ast.literal_eval(x)])
X_test_F0  = X_test_F0.apply(lambda x: [float(v) for v in ast.literal_eval(x)])

# aplatir pour avoir a la fin des tableaux 2D necessaire pour l'algo knn
X_train_F0 = np.vstack(X_train_F0.values)
X_test_F0  = np.vstack(X_test_F0.values)

# transformer les valeurs de classes en valeurs entieres
y_train_F0 = y_train_F0.astype(int)
y_test_F0  = y_test_F0.astype(int)

# prendre que les valeurs initiales sans les zeros
X_train_F0 = [X_train_F0[i][0:128] for i in range(len(X_train_F0))]
X_test_F0 = [X_test_F0[i][0:128] for i in range(len(X_test_F0))]

print(np.shape(X_train_F0))

scaler = MinMaxScaler()
X_train_scaled_F0 = scaler.fit_transform(X_train_F0)
X_test_scaled_F0  = scaler.transform(X_test_F0)

knn = KNeighborsClassifier(n_neighbors=3)
knn.fit(X_train_scaled_F0, y_train_F0)

# tester le resultat
print("Score :", knn.score(X_test_scaled_F0, y_test_F0))

y_pred = knn.predict(X_test_scaled_F0)

# 5️⃣ Matrice de confusion
print("Matrice de confusion :")
cm_F0 = confusion_matrix(y_test_F0, y_pred)
print(cm_F0)

# 6️⃣ Rapport de classification (précision, rappel, F1-score)
print("\nRapport de classification :")
print(classification_report(y_test_F0, y_pred, digits=3, zero_division=0))

# 7️⃣ Métriques séparées si tu veux les afficher individuellement
precision = precision_score(y_test_F0, y_pred, average='weighted', zero_division=0)
recall = recall_score(y_test_F0, y_pred, average='weighted', zero_division=0)
f1 = f1_score(y_test_F0, y_pred, average='weighted', zero_division=0)

print(f"Précision : {precision:.3f}")
print(f"Rappel : {recall:.3f}")
print(f"F1-score : {f1:.3f}")

# exemple pour afficher la matrice de confusion
plt.figure("Matrice de confusion (F0)")
sns.heatmap(cm_F0, annot=True, fmt='d', cmap='Blues')
plt.xlabel('Clusters prédits')
plt.ylabel('Classes réelles')
plt.show()
plt.close()

# --- Critères d’évaluation
def eval_from_cm(cm, label=""):
      nbe_elements_testés = np.sum(cm)
      nbe_elements_bien_reconnus = np.sum(np.diag(cm))
      T_rec = nbe_elements_bien_reconnus/ nbe_elements_testés
      T_conf = 1 - T_rec

      print(f"Évaluation: << {label} >>")
      print("- Taux de reconnaissance: {:.2%}".format(T_rec))
      print("- Taux de confusion:      {:.2%}".format(T_conf))

eval_from_cm(confusion_matrix(y_test_F0, y_pred))

plt.figure(figsize=(8,6))

# données d'entraînement
plt.scatter(X_train_scaled_F0[:,0], X_train_scaled_F0[:,1],
            c=y_train_F0, cmap="viridis", marker='o', s=50, alpha=0.5, label="Train")

# données test (prédictions)
plt.scatter(X_test_scaled_F0[:,0], X_test_scaled_F0[:,1],
            c=y_pred, cmap="viridis", marker='s', s=80, edgecolor='k', label="Test")

plt.title("Visualisation KNN (Train + Test Prédits)")
plt.xlabel("Feature 1")
plt.ylabel("Feature 2")
plt.legend()
plt.grid(True)
plt.show()
plt.close()

precision = []
rappel = []
mes_f1_score = []
ks = [int(i) for i in range(1,20)]
for k in ks:
  knn = KNeighborsClassifier(n_neighbors=k)
  knn.fit(X_train_scaled_F0, y_train_F0)
  y_pred = knn.predict(X_test_scaled_F0)

  precision.append(precision_score(y_test_F0, y_pred, average='weighted', zero_division=0))
  rappel.append(recall_score(y_test_F0, y_pred, average='weighted', zero_division=0))
  #mes_f1_score.append(f1_score(y_test, y_pred, average='weighted'))

plt.figure(figsize=(10,6))

plt.plot(ks, precision, marker='o', label="Précision")
plt.plot(ks, rappel, marker='s', label="Rappel")
#plt.plot(ks, f1_score, marker='^', label="F1-score")

plt.title("Évolution des métriques KNN selon k")
plt.xlabel("Nombre de voisins (k)")
plt.ylabel("Score")
plt.grid(True)
plt.legend()
plt.show()
plt.close()


"""# KNN sur F2"""

# diviser les données de test en entrées et sorties
# données de train
X_train_F2 = df_train["F2"]
y_train_F2 = df_train["classes"]

# données de test
X_test_F2 = df_test["F2"]
y_test_F2 = df_test["classes"]

# convertir string en liste de float car avant on j'avais liste de strings , maintenant liste de liste de float
X_train_F2 = X_train_F2.apply(lambda x: [float(v) for v in ast.literal_eval(x)])
X_test_F2  = X_test_F2.apply(lambda x: [float(v) for v in ast.literal_eval(x)])

# aplatir pour avoir a la fin des tableaux 2D necessaire pour l'algo knn
X_train_F2 = np.vstack(X_train_F2.values)
X_test_F2  = np.vstack(X_test_F2.values)

# transformer les valeurs de classes en valeurs entieres
y_train_F2 = y_train_F2.astype(int)
y_test_F2  = y_test_F2.astype(int)

# prendre que les valeurs initiales sans les zeros
X_train_F2 = [X_train_F2[i][0:128] for i in range(len(X_train_F2))]
X_test_F2 = [X_test_F2[i][0:128] for i in range(len(X_test_F2))]

print(np.shape(X_train_F2))

scaler = MinMaxScaler()
X_train_scaled_F2 = scaler.fit_transform(X_train_F2)
X_test_scaled_F2  = scaler.transform(X_test_F2)

knn = KNeighborsClassifier(n_neighbors=3)
knn.fit(X_train_scaled_F2, y_train_F2)

# tester le resultat
print("Score :", knn.score(X_test_scaled_F2, y_test_F2))

y_pred = knn.predict(X_test_scaled_F2)

# 5️⃣ Matrice de confusion
print("Matrice de confusion :")
cm_F2 = confusion_matrix(y_test_F2, y_pred)
print(cm_F2)

# 6️⃣ Rapport de classification (précision, rappel, F1-score)
print("\nRapport de classification :")
print(classification_report(y_test_F2, y_pred, digits=3, zero_division=0))

# 7️⃣ Métriques séparées si tu veux les afficher individuellement
precision = precision_score(y_test_F2, y_pred, average='weighted', zero_division=0)
recall = recall_score(y_test_F2, y_pred, average='weighted', zero_division=0)
f1 = f1_score(y_test_F2, y_pred, average='weighted', zero_division=0)

print(f"Précision : {precision:.3f}")
print(f"Rappel : {recall:.3f}")
print(f"F1-score : {f1:.3f}")

# exemple pour afficher la matrice de confusion
plt.figure("Matrice de confusion (F2)")
sns.heatmap(cm_F2, annot=True, fmt='d', cmap='Blues')
plt.xlabel('Clusters prédits')
plt.ylabel('Classes réelles')
plt.show()
plt.close()

# --- Critères d’évaluation
def eval_from_cm(cm, label=""):
      nbe_elements_testés = np.sum(cm)
      nbe_elements_bien_reconnus = np.sum(np.diag(cm))
      T_rec = nbe_elements_bien_reconnus/ nbe_elements_testés
      T_conf = 1 - T_rec

      print(f"Évaluation: << {label} >>")
      print("- Taux de reconnaissance: {:.2%}".format(T_rec))
      print("- Taux de confusion:      {:.2%}".format(T_conf))

eval_from_cm(confusion_matrix(y_test_F2, y_pred))

plt.figure(figsize=(8,6))

# données d'entraînement
plt.scatter(X_train_scaled_F2[:,0], X_train_scaled_F2[:,1],
            c=y_train_F2, cmap="viridis", marker='o', s=50, alpha=0.5, label="Train")

# données test (prédictions)
plt.scatter(X_test_scaled_F2[:,0], X_test_scaled_F2[:,1],
            c=y_pred, cmap="viridis", marker='s', s=80, edgecolor='k', label="Test")

plt.title("Visualisation KNN (Train + Test Prédits)")
plt.xlabel("Feature 1")
plt.ylabel("Feature 2")
plt.legend()
plt.grid(True)
plt.show()
plt.close()

precision = []
rappel = []
mes_f1_score = []
ks = [int(i) for i in range(1,20)]
for k in ks:
  knn = KNeighborsClassifier(n_neighbors=k)
  knn.fit(X_train_scaled_F2, y_train_F2)
  y_pred = knn.predict(X_test_scaled_F2)

  precision.append(precision_score(y_test_F2, y_pred, average='weighted', zero_division=0))
  rappel.append(recall_score(y_test_F2, y_pred, average='weighted', zero_division=0))
  #mes_f1_score.append(f1_score(y_test, y_pred, average='weighted'))

plt.figure(figsize=(10,6))

plt.plot(ks, precision, marker='o', label="Précision")
plt.plot(ks, rappel, marker='s', label="Rappel")
#plt.plot(ks, f1_score, marker='^', label="F1-score")

plt.title("Évolution des métriques KNN selon k")
plt.xlabel("Nombre de voisins (k)")
plt.ylabel("Score")
plt.grid(True)
plt.legend()
plt.show()
plt.close()


"""# KNN sur SA"""

# diviser les données de test en entrées et sorties
# données de train
X_train_SA = df_train["SA"]
y_train_SA = df_train["classes"]

# données de test
X_test_SA = df_test["SA"]
y_test_SA = df_test["classes"]

# convertir string en liste de float car avant on j'avais liste de strings , maintenant liste de liste de float
X_train_SA = X_train_SA.apply(lambda x: [float(v) for v in ast.literal_eval(x)])
X_test_SA  = X_test_SA.apply(lambda x: [float(v) for v in ast.literal_eval(x)])

# aplatir pour avoir a la fin des tableaux 2D necessaire pour l'algo knn
X_train_SA = np.vstack(X_train_SA.values)
X_test_SA  = np.vstack(X_test_SA.values)

# transformer les valeurs de classes en valeurs entieres
y_train_SA = y_train_SA.astype(int)
y_test_SA  = y_test_SA.astype(int)

# prendre que les valeurs initiales sans les zeros
X_train_SA = [X_train_SA[i][0:90] for i in range(len(X_train_SA))]
X_test_SA = [X_test_SA[i][0:90] for i in range(len(X_test_SA))]

print(np.shape(X_train_SA))

scaler = MinMaxScaler()
X_train_scaled_SA = scaler.fit_transform(X_train_SA)
X_test_scaled_SA  = scaler.transform(X_test_SA)

knn = KNeighborsClassifier(n_neighbors=3)
knn.fit(X_train_scaled_SA, y_train_SA)

# tester le resultat
print("Score :", knn.score(X_test_scaled_SA, y_test_SA))

y_pred = knn.predict(X_test_scaled_SA)

# 5️⃣ Matrice de confusion
print("Matrice de confusion :")
cm_SA = confusion_matrix(y_test_SA, y_pred)
print(cm_SA)

# 6️⃣ Rapport de classification (précision, rappel, F1-score)
print("\nRapport de classification :")
print(classification_report(y_test_SA, y_pred, digits=3, zero_division=0))

# 7️⃣ Métriques séparées si tu veux les afficher individuellement
precision = precision_score(y_test_SA, y_pred, average='weighted', zero_division=0)
recall = recall_score(y_test_SA, y_pred, average='weighted', zero_division=0)
f1 = f1_score(y_test_SA, y_pred, average='weighted', zero_division=0)

print(f"Précision : {precision:.3f}")
print(f"Rappel : {recall:.3f}")
print(f"F1-score : {f1:.3f}")

# exemple pour afficher la matrice de confusion
plt.figure("Matrice de confusion (SA)")
sns.heatmap(cm_SA, annot=True, fmt='d', cmap='Blues')
plt.xlabel('Clusters prédits')
plt.ylabel('Classes réelles')
plt.show()
plt.close()

# --- Critères d’évaluation
def eval_from_cm(cm, label=""):
      nbe_elements_testés = np.sum(cm)
      nbe_elements_bien_reconnus = np.sum(np.diag(cm))
      T_rec = nbe_elements_bien_reconnus/ nbe_elements_testés
      T_conf = 1 - T_rec

      print(f"Évaluation: << {label} >>")
      print("- Taux de reconnaissance: {:.2%}".format(T_rec))
      print("- Taux de confusion:      {:.2%}".format(T_conf))

eval_from_cm(confusion_matrix(y_test_SA, y_pred))

plt.figure(figsize=(8,6))

# données d'entraînement
plt.scatter(X_train_scaled_SA[:,0], X_train_scaled_SA[:,1],
            c=y_train_SA, cmap="viridis", marker='o', s=50, alpha=0.5, label="Train")

# données test (prédictions)
plt.scatter(X_test_scaled_SA[:,0], X_test_scaled_SA[:,1],
            c=y_pred, cmap="viridis", marker='s', s=80, edgecolor='k', label="Test")

plt.title("Visualisation KNN (Train + Test Prédits)")
plt.xlabel("Feature 1")
plt.ylabel("Feature 2")
plt.legend()
plt.grid(True)
plt.show()
plt.close()

precision = []
rappel = []
mes_f1_score = []
ks = [int(i) for i in range(1,20)]
for k in ks:
  knn = KNeighborsClassifier(n_neighbors=k)
  knn.fit(X_train_scaled_SA, y_train_SA)
  y_pred = knn.predict(X_test_scaled_SA)

  precision.append(precision_score(y_test_SA, y_pred, average='weighted', zero_division=0))
  rappel.append(recall_score(y_test_SA, y_pred, average='weighted', zero_division=0))
  #mes_f1_score.append(f1_score(y_test, y_pred, average='weighted'))

plt.figure(figsize=(10,6))

plt.plot(ks, precision, marker='o', label="Précision")
plt.plot(ks, rappel, marker='s', label="Rappel")
#plt.plot(ks, f1_score, marker='^', label="F1-score")

plt.title("Évolution des métriques KNN selon k")
plt.xlabel("Nombre de voisins (k)")
plt.ylabel("Score")
plt.grid(True)
plt.legend()
plt.show()
plt.close()
