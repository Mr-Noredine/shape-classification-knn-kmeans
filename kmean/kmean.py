from pathlib import Path

import pandas as pd
import numpy as np
from sklearn.preprocessing import MinMaxScaler
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import confusion_matrix
import matplotlib.pyplot as plt

import seaborn as sns
from mapping_utils import build_cluster_mapping  # j'ai crée un script python mapping_utils où j'ai définie la fonction build_cluster_mapping

BASE_DIR = Path(__file__).resolve().parent

#------  Lecteur des données
df_train = pd.read_csv(BASE_DIR / "apprentissage_data.csv")
df_validation = pd.read_csv(BASE_DIR / "validation_data.csv")
df_test = pd.read_csv(BASE_DIR / "test_data.csv")

x_tr_e34 = df_train.iloc[:,0:16]
x_tr_f0 = df_train.iloc[:,16:144]
x_tr_f2 = df_train.iloc[:,144:272]
x_tr_gfd = df_train.iloc[:,272:372]
x_tr_sa = df_train.iloc[:,372:462]
y_tr = df_train['Classe'].astype(int)


x_val_e34 = df_validation.iloc[:,0:16]
x_val_f0 = df_validation.iloc[:,16:144]
x_val_f2 = df_validation.iloc[:,144:272]
x_val_gfd = df_validation.iloc[:,272:372]
x_val_sa = df_validation.iloc[:,372:462]
y_val = df_validation['Classe'].astype(int)

x_te_e34 = df_test.iloc[:,0:16]
x_te_f0 = df_test.iloc[:,16:144]
x_te_f2 = df_test.iloc[:,144:272]
x_te_gfd = df_test.iloc[:,272:372]
x_te_sa = df_test.iloc[:,372:462]
y_te = df_test['Classe'].astype(int)

#------  Normalisation des blocks puis
sc_e34 = MinMaxScaler().fit(x_tr_e34)
sc_f0 = MinMaxScaler().fit(x_tr_f0)
sc_f2 = MinMaxScaler().fit(x_tr_f2)
sc_gfd = MinMaxScaler().fit(x_tr_gfd)
sc_sa = MinMaxScaler().fit(x_tr_sa)

x_tr_e34_s= sc_e34.transform(x_tr_e34)
x_tr_f0_s = sc_f0.transform(x_tr_f0)
x_tr_f2_s= sc_f2.transform(x_tr_f2)
x_tr_gfd_s= sc_gfd.transform(x_tr_gfd)
x_tr_sa_s = sc_sa.transform(x_tr_sa)

x_val_e34_s = sc_e34.transform(x_val_e34)
x_val_f0_s = sc_f0.transform(x_val_f0)
x_val_f2_s = sc_f2.transform(x_val_f2)
x_val_gfd_s = sc_gfd.transform(x_val_gfd)
x_val_sa_s = sc_sa.transform(x_val_sa)

x_te_e34_s = sc_e34.transform(x_te_e34)
x_te_f0_s = sc_f0.transform(x_te_f0)
x_te_f2_s = sc_f2.transform(x_te_f2)
x_te_gfd_s = sc_gfd.transform(x_te_gfd)
x_te_sa_s = sc_sa.transform(x_te_sa)

x_tr_scaled = np.hstack([x_tr_e34_s, x_tr_f0_s, x_tr_f2_s, x_tr_gfd_s, x_tr_sa_s])
x_val_scaled = np.hstack([x_val_e34_s, x_val_f0_s, x_val_f2_s, x_val_gfd_s, x_val_sa_s])
x_te_scaled = np.hstack([x_te_e34_s, x_te_f0_s, x_te_f2_s, x_te_gfd_s, x_te_sa_s])

mask_val_5   = y_val < 5
mask_te_5 = y_te < 5

mask_train_5 = y_tr < 5                        # crée un masque booléen de même taille que y_tr
x_tr_5 = x_tr_scaled[mask_train_5, :]          # garde seulement les lignes où mask_train_5 vaut True, et garde toutes les colonnes (:)
y_tr_5 = y_tr[mask_train_5]                    # garde seulement les lignes où mask_train_5 vaut True
x_val_5 = x_val_scaled[mask_val_5, :]
y_val_5 = y_val[mask_val_5]
x_te_5 = x_te_scaled[mask_te_5, :]
y_te_5 = y_te[mask_te_5]

# Réduction de dimension en 15D avec PCA
pca_15 = PCA(n_components=15, svd_solver="auto", random_state=42).fit(x_tr_scaled)
tr_pca_15 = pca_15.transform(x_tr_scaled)
val_pca_15 = pca_15.transform(x_val_scaled)
te_pca_15 = pca_15.transform(x_te_scaled)

pca_15_5 = PCA(n_components=15, svd_solver="auto", random_state=42).fit(x_tr_5)
tr_5_pca_15 = pca_15_5.transform(x_tr_5)
val_5_pca_15 = pca_15_5.transform(x_val_5)
te_5_pca_15 = pca_15_5.transform(x_te_5)

pca_15_e34 = PCA(n_components=15, svd_solver="auto", random_state=42).fit(x_tr_e34_s)
tr_e34_pca_15 = pca_15_e34.transform(x_tr_e34_s)
val_e34_pca_15 = pca_15_e34.transform(x_val_e34_s)
te_e34_pca_15 = pca_15_e34.transform(x_te_e34_s)

pca_15_f0 = PCA(n_components=15, svd_solver="auto", random_state=42).fit(x_tr_f0_s)
tr_f0_pca_15 = pca_15_f0.transform(x_tr_f0_s)
val_f0_pca_15 = pca_15_f0.transform(x_val_f0_s)
te_f0_pca_15 = pca_15_f0.transform(x_te_f0_s)


pca_15_f2 = PCA(n_components=15, svd_solver="auto", random_state=42).fit(x_tr_f2_s)
tr_f2_pca_15 = pca_15_f2.transform(x_tr_f2_s)
val_f2_pca_15 = pca_15_f2.transform(x_val_f2_s)
te_f2_pca_15 = pca_15_f2.transform(x_te_f2_s)

pca_15_gfd = PCA(n_components=15, svd_solver="auto", random_state=42).fit(x_tr_gfd_s)
tr_gfd_pca_15 = pca_15_gfd.transform(x_tr_gfd_s)
val_gfd_pca_15 = pca_15_gfd.transform(x_val_gfd_s)
te_gfd_pca_15 = pca_15_gfd.transform(x_te_gfd_s)

pca_15_sa = PCA(n_components=15, svd_solver="auto", random_state=42).fit(x_tr_sa_s)
tr_sa_pca_15 = pca_15_sa.transform(x_tr_sa_s)
val_sa_pca_15 = pca_15_sa.transform(x_val_sa_s)
te_sa_pca_15 = pca_15_sa.transform(x_te_sa_s)


OUTPUT_DIR = BASE_DIR / "figures_kmeans"
OUTPUT_DIR.mkdir(exist_ok=True)

def save_current_fig(filename, show=False):
    """
    Sauvegarde la figure courante dans OUTPUT_DIR sous 'filename'.
    Si show=False : on ferme la figure (elle ne s'affichera pas à l'écran).
    Si show=True  : on la laisse ouverte pour plt.show().
    """
    filepath = OUTPUT_DIR / filename
    plt.savefig(filepath, dpi=300, bbox_inches="tight")
    if not show:
        plt.close()



def compute_inertia_for_k(X, k_values, random_state=42):
    inertias = []
    for k_tmp in k_values:
        km_tmp = KMeans(
            n_clusters=k_tmp,
            init="k-means++",
            n_init=50,
            max_iter=500,
            random_state=random_state
        ).fit(X)
        inertias.append(km_tmp.inertia_)
    return inertias

k_values = range(2, 16)  # par exemple de 2 à 15
inertias = compute_inertia_for_k(tr_pca_15, k_values)

plt.figure()
plt.plot(list(k_values), inertias, marker='o')
plt.xlabel("Nombre de clusters k")
plt.ylabel("Inertie intra-classe (SSE)")
plt.title("Méthode du coude pour la fusion (PCA 15D)")
save_current_fig("kmeans_elbow_fusion.png", show=False)

''' On observe que la décroissance de l’inertie se stabilise à partir de k ≈ 9.
            Ce qui est cohérent avec le nombre réel de classes
'''
#------  KMeans (fit sur TRAIN 9 classes)
k = 9
km = KMeans(
    n_clusters=k,
    init="k-means++",
    n_init=200,         # plus d'essais => centres plus stables
    max_iter=1000,
    random_state=42
).fit(tr_pca_15)

#------  KMeans (fit sur TRAIN 5 classes)

km_5 = KMeans(
    n_clusters=5,
    init="k-means++",
    n_init=200,         # plus d'essais => centres plus stables
    max_iter=1000,
    random_state=42
).fit(tr_5_pca_15)


#------  KMeans (fit sur E34 TRAIN )
km_e34 = KMeans(
    n_clusters=k,
    init="k-means++",
    n_init=200,         # plus d'essais => centres plus stables
    max_iter=1000,
    random_state=42
).fit(tr_e34_pca_15)

#------  KMeans (fit sur F0 TRAIN )
km_f0 = KMeans(
    n_clusters=k,
    init="k-means++",
    n_init=200,         # plus d'essais => centres plus stables
    max_iter=1000,
    random_state=42
).fit(tr_f0_pca_15)

#------  KMeans (fit sur F2 TRAIN )
km_f2 = KMeans(
    n_clusters=k,
    init="k-means++",
    n_init=200,         # plus d'essais => centres plus stables
    max_iter=1000,
    random_state=42
).fit(tr_f2_pca_15)

#------  KMeans (fit sur GFD TRAIN )
km_gfd = KMeans(
    n_clusters=k,
    init="k-means++",
    n_init=200,         # plus d'essais => centres plus stables
    max_iter=1000,
    random_state=42
).fit(tr_gfd_pca_15)

#------  KMeans (fit sur SA TRAIN )
km_sa = KMeans(
    n_clusters=k,
    init="k-means++",
    n_init=200,         # plus d'essais => centres plus stables
    max_iter=1000,
    random_state=42
).fit(tr_sa_pca_15)

tr_labels = km.predict(tr_pca_15)
val_labels = km.predict(val_pca_15)
te_labels = km.predict(te_pca_15)
centers = km.cluster_centers_

tr_5_labels = km_5.predict(tr_5_pca_15)
val_5_labels = km_5.predict(val_5_pca_15)
te_5_labels = km_5.predict(te_5_pca_15)
centers_5 = km_5.cluster_centers_

tr_e34_labels = km_e34.predict(tr_e34_pca_15)
val_e34_labels = km_e34.predict(val_e34_pca_15)
te_e34_labels = km_e34.predict(te_e34_pca_15)
centers_e34 = km_e34.cluster_centers_

tr_f0_labels = km_f0.predict(tr_f0_pca_15)
val_f0_labels = km_f0.predict(val_f0_pca_15)
te_f0_labels = km_f0.predict(te_f0_pca_15)
centers_f0= km_f0.cluster_centers_

tr_f2_labels = km_f2.predict(tr_f2_pca_15)
val_f2_labels = km_f2.predict(val_f2_pca_15)
te_f2_labels = km_f2.predict(te_f2_pca_15)
centers_f2 = km_f2.cluster_centers_

tr_gfd_labels = km_gfd.predict(tr_gfd_pca_15)
val_gfd_labels = km_gfd.predict(val_gfd_pca_15)
te_gfd_labels = km_gfd.predict(te_gfd_pca_15)
centers_gfd = km_gfd.cluster_centers_

tr_sa_labels = km_sa.predict(tr_sa_pca_15)
val_sa_labels = km_sa.predict(val_sa_pca_15)
te_sa_labels = km_sa.predict(te_sa_pca_15)
centers_sa = km_sa.cluster_centers_

# Réduction de dimension en 2D avec PCA (9 classes)
pca_2 = PCA(n_components=2, random_state=42).fit(tr_pca_15)
tr_pca_2 = pca_2.transform(tr_pca_15)
val_pca_2 = pca_2.transform(val_pca_15)
te_pca_2 = pca_2.transform(te_pca_15)
centers_pca = pca_2.transform(centers)

# Réduction de dimension en 2D avec PCA (5 classes)
pca_5_2 = PCA(n_components=2, random_state=42).fit(tr_5_pca_15)
tr_5_pca_2 = pca_5_2.transform(tr_5_pca_15)
val_5_pca_2 = pca_5_2.transform(val_5_pca_15)
te_5_pca_2 = pca_5_2.transform(te_5_pca_15)
centers_pca_5 = pca_5_2.transform(centers_5)

# Réduction de dimension en 2D avec PCA (E34)
pca_e34_2 = PCA(n_components=2, random_state=42).fit(tr_e34_pca_15)
tr_e34_pca_2 = pca_e34_2.transform(tr_e34_pca_15)
val_e34_pca_2 = pca_e34_2.transform(val_e34_pca_15)
te_e34_pca_2 = pca_e34_2.transform(te_e34_pca_15)
centers_pca_e34 = pca_e34_2.transform(centers_e34)

# Réduction de dimension en 2D avec PCA (F0)
pca_f0_2 = PCA(n_components=2, random_state=42).fit(tr_f0_pca_15)
tr_f0_pca_2 = pca_f0_2.transform(tr_f0_pca_15)
val_f0_pca_2 = pca_f0_2.transform(val_f0_pca_15)
te_f0_pca_2 = pca_f0_2.transform(te_f0_pca_15)
centers_pca_f0 = pca_f0_2.transform(centers_f0)

# Réduction de dimension en 2D avec PCA (F2)
pca_f2_2 = PCA(n_components=2, random_state=42).fit(tr_f2_pca_15)
tr_f2_pca_2 = pca_f2_2.transform(tr_f2_pca_15)
val_f2_pca_2 = pca_f2_2.transform(val_f2_pca_15)
te_f2_pca_2 = pca_f2_2.transform(te_f2_pca_15)
centers_pca_f2 = pca_f2_2.transform(centers_f2)

# Réduction de dimension en 2D avec PCA (GFD)
pca_gfd_2 = PCA(n_components=2, random_state=42).fit(tr_gfd_pca_15)
tr_gfd_pca_2 = pca_gfd_2.transform(tr_gfd_pca_15)
val_gfd_pca_2 = pca_gfd_2.transform(val_gfd_pca_15)
te_gfd_pca_2 = pca_gfd_2.transform(te_gfd_pca_15)
centers_pca_gfd = pca_gfd_2.transform(centers_gfd)

# Réduction de dimension en 2D avec PCA (SA)
pca_sa_2 = PCA(n_components=2, random_state=42).fit(tr_sa_pca_15)
tr_sa_pca_2 = pca_sa_2.transform(tr_sa_pca_15)
val_sa_pca_2 = pca_sa_2.transform(val_sa_pca_15)
te_sa_pca_2 = pca_sa_2.transform(te_sa_pca_15)
centers_pca_sa = pca_sa_2.transform(centers_sa)



# ------ Visualisation TRAIN sur tous les critères (fusion 9 classes)
plt.figure("Clusters (PCA 2D) - Tous critères (9 classes)")
plt.scatter(tr_pca_2[:, 0], tr_pca_2[:, 1], c=tr_labels, cmap='tab20', alpha=0.95, label='Points')
plt.scatter(centers_pca[:, 0], centers_pca[:, 1], c='black', marker='*', s=120, label='Centres')
plt.xlabel("Composante principale 1")
plt.ylabel("Composante principale 2")
plt.colorbar(label='Numéro de cluster')
plt.legend()
save_current_fig("clusters_fusion_9_train.png", show=True) # Sauvegarder + AFFICHER dans le rapport


# ------ Visualisation TRAIN sur tous les critères (fusion 5 classes)
plt.figure("Clusters (PCA 2D) - Tous critères (5 classes)")
plt.scatter(tr_5_pca_2[:, 0], tr_5_pca_2[:, 1], c=tr_5_labels, cmap='tab20', alpha=0.95, label='Points')
plt.scatter(centers_pca_5[:, 0], centers_pca_5[:, 1], c='black', marker='*', s=120, label='Centres')
plt.xlabel("Composante principale 1")
plt.ylabel("Composante principale 2")
plt.colorbar(label='Numéro de cluster')
plt.legend()
save_current_fig("clusters_fusion_5_train.png", show=False) # Sauvegarder mais NE PAS afficher (juste pour archive)

# ------ Visualisation TRAIN pour E34
plt.figure("Clusters (PCA 2D) - E34")
plt.scatter(tr_e34_pca_2[:, 0], tr_e34_pca_2[:, 1], c=tr_e34_labels, cmap='tab20', alpha=0.95, label='Points')
plt.scatter(centers_pca_e34[:, 0], centers_pca_e34[:, 1], c='black', marker='*', s=120, label='Centres')
plt.xlabel("Composante principale 1")
plt.ylabel("Composante principale 2")
plt.colorbar(label='Numéro de cluster')
plt.legend()
save_current_fig("clusters_E34_train.png", show=False)

# ------ Visualisation TRAIN pour F0
plt.figure("Clusters (PCA 2D) - F0")
plt.scatter(tr_f0_pca_2[:, 0], tr_f0_pca_2[:, 1], c=tr_f0_labels, cmap='tab20', alpha=0.95, label='Points')
plt.scatter(centers_pca_f0[:, 0], centers_pca_f0[:, 1], c='black', marker='*', s=120, label='Centres')
plt.xlabel("Composante principale 1")
plt.ylabel("Composante principale 2")
plt.colorbar(label='Numéro de cluster')
plt.legend()
save_current_fig("clusters_F0_train.png", show=True)

# ------ Visualisation TRAIN pour F2
plt.figure("Clusters (PCA 2D) - F2")
plt.scatter(tr_f2_pca_2[:, 0], tr_f2_pca_2[:, 1], c=tr_f2_labels, cmap='tab20', alpha=0.95, label='Points')
plt.scatter(centers_pca_f2[:, 0], centers_pca_f2[:, 1], c='black', marker='*', s=120, label='Centres')
plt.xlabel("Composante principale 1")
plt.ylabel("Composante principale 2")
plt.colorbar(label='Numéro de cluster')
plt.legend()
save_current_fig("clusters_F2_train.png", show=False)

# ------ Visualisation TRAIN pour GFD
plt.figure("Clusters (PCA 2D) - GFD")
plt.scatter(tr_gfd_pca_2[:, 0], tr_gfd_pca_2[:, 1], c=tr_gfd_labels, cmap='tab20', alpha=0.95, label='Points')
plt.scatter(centers_pca_gfd[:, 0], centers_pca_gfd[:, 1], c='black', marker='*', s=120, label='Centres')
plt.xlabel("Composante principale 1")
plt.ylabel("Composante principale 2")
plt.colorbar(label='Numéro de cluster')
plt.legend()
save_current_fig("clusters_GFD_train.png", show=False)

# ------ Visualisation TRAIN pour SA
plt.figure("Clusters (PCA 2D) - SA")
plt.scatter(tr_sa_pca_2[:, 0], tr_sa_pca_2[:, 1], c=tr_sa_labels, cmap='tab20', alpha=0.95, label='Points')
plt.scatter(centers_pca_sa[:, 0], centers_pca_sa[:, 1], c='black', marker='*', s=120, label='Centres')
plt.xlabel("Composante principale 1")
plt.ylabel("Composante principale 2")
plt.colorbar(label='Numéro de cluster')
plt.legend()
save_current_fig("clusters_SA_train.png", show=False)

# --- Construction d'un DataFrame pour l'analyse (TRAIN + VALIDATION + TESTE)
# On stocke les coordonnées PCA 2D, le numéro de cluster K-means et la classe réelle.
# FUSION (9 CLASSES)
df_tr_pca = pd.DataFrame(tr_pca_2, columns=['PCA1', 'PCA2'])
df_val_pca = pd.DataFrame(val_pca_2, columns=['PCA1','PCA2'])
df_te_pca = pd.DataFrame(te_pca_2, columns=['PCA1','PCA2'])

df_tr_pca['Cluster'] = tr_labels    # étiquette de cluster (prédite par K-means)
df_tr_pca['Classe'] = y_tr    # classe réelle (vérité terrain)
df_val_pca['Cluster'] = val_labels
df_val_pca['Classe'] = y_val
df_te_pca['Cluster'] = te_labels
df_te_pca['Classe'] = y_te

# FUSION (5 CLASSES)
df_tr_5_pca = pd.DataFrame(tr_5_pca_2, columns=['PCA1', 'PCA2'])
df_val_5_pca = pd.DataFrame(val_5_pca_2, columns=['PCA1','PCA2'])
df_te_5_pca = pd.DataFrame(te_5_pca_2, columns=['PCA1', 'PCA2'])

df_tr_5_pca['Cluster'] = tr_5_labels    # étiquette de cluster (prédite par K-means)
df_tr_5_pca['Classe'] = y_tr_5    # classe réelle (vérité terrain)
df_val_5_pca['Cluster'] = val_5_labels
df_val_5_pca['Classe'] = y_val_5
df_te_5_pca['Cluster'] = te_5_labels
df_te_5_pca['Classe'] = y_te_5

# E34
df_tr_e34_pca = pd.DataFrame(tr_e34_pca_2, columns=['PCA1', 'PCA2'])
df_val_e34_pca = pd.DataFrame(val_e34_pca_2, columns=['PCA1', 'PCA2'])
df_te_e34_pca = pd.DataFrame(te_e34_pca_2, columns=['PCA1', 'PCA2'])

df_tr_e34_pca['Cluster'] = tr_e34_labels
df_tr_e34_pca['Classe'] = y_tr
df_val_e34_pca['Cluster'] = val_e34_labels
df_val_e34_pca['Classe'] = y_val
df_te_e34_pca['Cluster'] = te_e34_labels
df_te_e34_pca['Classe'] = y_te

# F0
df_tr_f0_pca = pd.DataFrame(tr_f0_pca_2, columns=['PCA1', 'PCA2'])
df_val_f0_pca = pd.DataFrame(val_f0_pca_2, columns=['PCA1', 'PCA2'])
df_te_f0_pca = pd.DataFrame(te_f0_pca_2, columns=['PCA1', 'PCA2'])

df_tr_f0_pca['Cluster'] = tr_f0_labels
df_tr_f0_pca['Classe'] = y_tr
df_val_f0_pca['Cluster'] = val_f0_labels
df_val_f0_pca['Classe'] = y_val
df_te_f0_pca['Cluster'] = te_f0_labels
df_te_f0_pca['Classe'] = y_te

# F2
df_tr_f2_pca = pd.DataFrame(tr_f2_pca_2, columns=['PCA1', 'PCA2'])
df_val_f2_pca = pd.DataFrame(val_f2_pca_2, columns=['PCA1', 'PCA2'])
df_te_f2_pca = pd.DataFrame(te_f2_pca_2, columns=['PCA1', 'PCA2'])

df_tr_f2_pca['Cluster'] = tr_f2_labels
df_tr_f2_pca['Classe'] = y_tr
df_val_f2_pca['Cluster'] = val_f2_labels
df_val_f2_pca['Classe'] = y_val
df_te_f2_pca['Cluster'] = te_f2_labels
df_te_f2_pca['Classe'] = y_te

# GFD
df_tr_gfd_pca = pd.DataFrame(tr_gfd_pca_2, columns=['PCA1', 'PCA2'])
df_val_gfd_pca = pd.DataFrame(val_gfd_pca_2, columns=['PCA1', 'PCA2'])
df_te_gfd_pca = pd.DataFrame(te_gfd_pca_2, columns=['PCA1', 'PCA2'])

df_tr_gfd_pca['Cluster'] = tr_gfd_labels
df_tr_gfd_pca['Classe'] = y_tr
df_val_gfd_pca['Cluster'] = val_gfd_labels
df_val_gfd_pca['Classe'] = y_val
df_te_gfd_pca['Cluster'] = te_gfd_labels
df_te_gfd_pca['Classe'] = y_te

# SA
df_tr_sa_pca = pd.DataFrame(tr_sa_pca_2, columns=['PCA1', 'PCA2'])
df_val_sa_pca = pd.DataFrame(val_sa_pca_2, columns=['PCA1', 'PCA2'])
df_te_sa_pca = pd.DataFrame(te_sa_pca_2, columns=['PCA1', 'PCA2'])

df_tr_sa_pca['Cluster'] = tr_sa_labels
df_tr_sa_pca['Classe'] = y_tr
df_val_sa_pca['Cluster'] = val_sa_labels
df_val_sa_pca['Classe'] = y_val
df_te_sa_pca['Cluster'] = te_sa_labels
df_te_sa_pca['Classe'] = y_te

# Remappage des clusters selon la classe majoritaire afin d’aligner
# les numéros de clusters avec les classes réelles pour la matrice de confusion


# ================== FUSION (9 CLASSES) ==================
# Mapping cluster -> classe majoritaire (sur TRAIN)
mapping = build_cluster_mapping(df_tr_pca, n_labels=9, block_size=7, cluster_col=2)

# Remapping des clusters
df_tr_pca['Cluster_remap'] = df_tr_pca['Cluster'].map(mapping)
df_val_pca['Cluster_remap'] = df_val_pca['Cluster'].map(mapping)
df_te_pca['Cluster_remap'] = df_te_pca['Cluster'].map(mapping)

# Résultats (classe réelle, cluster brut, cluster remappé)
df_train_result = df_tr_pca[['Classe', 'Cluster', 'Cluster_remap']]
df_validation_result = df_val_pca[['Classe', 'Cluster', 'Cluster_remap']]
df_teste_result = df_te_pca[['Classe', 'Cluster', 'Cluster_remap']]
# ================== FUSION  (5 CLASSES) ==================
mapping_5 = build_cluster_mapping(df_tr_5_pca, n_labels=5, block_size=7, cluster_col=2)

df_tr_5_pca['Cluster_remap']  = df_tr_5_pca['Cluster'].map(mapping_5)
df_val_5_pca['Cluster_remap'] = df_val_5_pca['Cluster'].map(mapping_5)
df_te_5_pca['Cluster_remap']  = df_te_5_pca['Cluster'].map(mapping_5)

df_train_result_5 = df_tr_5_pca[['Classe', 'Cluster', 'Cluster_remap']]
df_validation_result_5 = df_val_5_pca[['Classe', 'Cluster', 'Cluster_remap']]
df_teste_result_5 = df_te_5_pca[['Classe', 'Cluster', 'Cluster_remap']]

# ================== E34 ==================
mapping_e34 = build_cluster_mapping(df_tr_e34_pca, n_labels=9, block_size=7, cluster_col=2)   # colonne 'Cluster'

df_tr_e34_pca['Cluster_remap']  = df_tr_e34_pca['Cluster'].map(mapping_e34)
df_val_e34_pca['Cluster_remap'] = df_val_e34_pca['Cluster'].map(mapping_e34)
df_te_e34_pca['Cluster_remap']  = df_te_e34_pca['Cluster'].map(mapping_e34)

df_train_result_e34 = df_tr_e34_pca[['Classe', 'Cluster', 'Cluster_remap']]
df_validation_result_e34 = df_val_e34_pca[['Classe', 'Cluster', 'Cluster_remap']]
df_teste_result_e34 = df_te_e34_pca[['Classe', 'Cluster', 'Cluster_remap']]


# ================== F0 ==================
mapping_f0 = build_cluster_mapping(df_tr_f0_pca, n_labels=9, block_size=7, cluster_col=2)

df_tr_f0_pca['Cluster_remap']  = df_tr_f0_pca['Cluster'].map(mapping_f0)
df_val_f0_pca['Cluster_remap'] = df_val_f0_pca['Cluster'].map(mapping_f0)
df_te_f0_pca['Cluster_remap'] = df_te_f0_pca['Cluster'].map(mapping_f0)

df_train_result_f0      = df_tr_f0_pca[['Classe', 'Cluster', 'Cluster_remap']]
df_validation_result_f0 = df_val_f0_pca[['Classe', 'Cluster', 'Cluster_remap']]
df_teste_result_f0 = df_te_f0_pca[['Classe', 'Cluster', 'Cluster_remap']]

# ================== F2 ==================
mapping_f2 = build_cluster_mapping(df_tr_f2_pca, n_labels=9, block_size=7, cluster_col=2)

df_tr_f2_pca['Cluster_remap']  = df_tr_f2_pca['Cluster'].map(mapping_f2)
df_val_f2_pca['Cluster_remap'] = df_val_f2_pca['Cluster'].map(mapping_f2)
df_te_f2_pca['Cluster_remap']  = df_te_f2_pca['Cluster'].map(mapping_f2)

df_train_result_f2      = df_tr_f2_pca[['Classe', 'Cluster', 'Cluster_remap']]
df_validation_result_f2 = df_val_f2_pca[['Classe', 'Cluster', 'Cluster_remap']]
df_teste_result_f2      = df_te_f2_pca[['Classe', 'Cluster', 'Cluster_remap']]

# ================== GFD ==================
mapping_gfd = build_cluster_mapping(df_tr_gfd_pca, n_labels=9, block_size=7, cluster_col=2)

df_tr_gfd_pca['Cluster_remap']  = df_tr_gfd_pca['Cluster'].map(mapping_gfd)
df_val_gfd_pca['Cluster_remap'] = df_val_gfd_pca['Cluster'].map(mapping_gfd)
df_te_gfd_pca['Cluster_remap']  = df_te_gfd_pca['Cluster'].map(mapping_gfd)

df_train_result_gfd      = df_tr_gfd_pca[['Classe', 'Cluster', 'Cluster_remap']]
df_validation_result_gfd = df_val_gfd_pca[['Classe', 'Cluster', 'Cluster_remap']]
df_teste_result_gfd      = df_te_gfd_pca[['Classe', 'Cluster', 'Cluster_remap']]

# ================== SA ==================
mapping_sa = build_cluster_mapping(df_tr_sa_pca, n_labels=9,block_size=7, cluster_col=2)

df_tr_sa_pca['Cluster_remap']  = df_tr_sa_pca['Cluster'].map(mapping_sa)
df_val_sa_pca['Cluster_remap'] = df_val_sa_pca['Cluster'].map(mapping_sa)
df_te_sa_pca['Cluster_remap']  = df_te_sa_pca['Cluster'].map(mapping_sa)

df_train_result_sa      = df_tr_sa_pca[['Classe', 'Cluster', 'Cluster_remap']]
df_validation_result_sa = df_val_sa_pca[['Classe', 'Cluster', 'Cluster_remap']]
df_teste_result_sa      = df_te_sa_pca[['Classe', 'Cluster', 'Cluster_remap']]

# --- Matrices de confusion
# ================== TOUS CRITÈRES (fusion 9 classes) ==================
cm_tr = confusion_matrix(df_train_result['Classe'], df_train_result['Cluster_remap'])
cm_val = confusion_matrix(df_validation_result['Classe'], df_validation_result['Cluster_remap'])
cm_te = confusion_matrix(df_teste_result['Classe'], df_teste_result['Cluster_remap'])

plt.figure("Matrice de confusion (TRAIN 9 classes) - Tous critères")
sns.heatmap(cm_tr, annot=True, fmt='d', cmap='Blues')
plt.xlabel('Clusters prédits')
plt.ylabel('Classes réelles')
save_current_fig("cm_fusion_9_train.png", show=True)

plt.figure("Matrice de confusion (VALIDATION 9 classes) - Tous critères")
sns.heatmap(cm_val, annot=True, fmt='d', cmap='Blues')
plt.xlabel('Clusters prédits')
plt.ylabel('Classes réelles')
save_current_fig("cm_fusion_9_val.png", show=True)

plt.figure("Matrice de confusion (TESTE 9 classes) - Tous critères")
sns.heatmap(cm_te, annot=True, fmt='d', cmap='Blues')
plt.xlabel('Clusters prédits')
plt.ylabel('Classes réelles')
save_current_fig("cm_fusion_9_teste.png", show=True)

# ================== TOUS CRITÈRES (fusion 5 classes) ==================
cm_tr_5 = confusion_matrix(df_train_result_5['Classe'], df_train_result_5['Cluster_remap'])
cm_val_5 = confusion_matrix(df_validation_result_5['Classe'], df_validation_result_5['Cluster_remap'])
cm_te_5 = confusion_matrix(df_teste_result_5['Classe'], df_teste_result_5['Cluster_remap'])

plt.figure("Matrice de confusion (TRAIN 5 classes) - Tous critères")
sns.heatmap(cm_tr_5, annot=True, fmt='d', cmap='Blues')
plt.xlabel('Clusters prédits')
plt.ylabel('Classes réelles')
save_current_fig("cm_fusion_5_train.png", show=False)

plt.figure("Matrice de confusion (VALIDATION 5 classes) - Tous critères")
sns.heatmap(cm_val_5, annot=True, fmt='d', cmap='Blues')
plt.xlabel('Clusters prédits')
plt.ylabel('Classes réelles')
save_current_fig("cm_fusion_5_val.png", show=False)

plt.figure("Matrice de confusion (TESTE 5 classes) - Tous critères")
sns.heatmap(cm_te_5, annot=True, fmt='d', cmap='Blues')
plt.xlabel('Clusters prédits')
plt.ylabel('Classes réelles')
save_current_fig("cm_fusion_5_teste.png", show=False)

# ================== E34 ==================
cm_tr_e34 = confusion_matrix(df_train_result_e34['Classe'],df_train_result_e34['Cluster_remap'])
cm_val_e34 = confusion_matrix(df_validation_result_e34['Classe'], df_validation_result_e34['Cluster_remap'])
cm_te_e34 = confusion_matrix(df_teste_result_e34['Classe'],df_teste_result_e34['Cluster_remap'])

plt.figure("Matrice de confusion (TRAIN) - E34")
sns.heatmap(cm_tr_e34, annot=True, fmt='d', cmap='Blues')
plt.xlabel('Clusters prédits')
plt.ylabel('Classes réelles')
save_current_fig("cm_E34_train.png", show=False)

plt.figure("Matrice de confusion (VALIDATION) - E34")
sns.heatmap(cm_val_e34, annot=True, fmt='d', cmap='Blues')
plt.xlabel('Clusters prédits')
plt.ylabel('Classes réelles')
save_current_fig("cm_E34_val.png", show=False)

plt.figure("Matrice de confusion (TESTE) - E34")
sns.heatmap(cm_te_e34, annot=True, fmt='d', cmap='Blues')
plt.xlabel('Clusters prédits')
plt.ylabel('Classes réelles')
save_current_fig("cm_E34_teste.png", show=False)

# ================== F0 ==================
cm_tr_f0 = confusion_matrix(df_train_result_f0['Classe'], df_train_result_f0['Cluster_remap'])
cm_val_f0 = confusion_matrix(df_validation_result_f0['Classe'], df_validation_result_f0['Cluster_remap'])
cm_te_f0 = confusion_matrix(df_teste_result_f0['Classe'], df_teste_result_f0['Cluster_remap'])

plt.figure("Matrice de confusion (TRAIN) - F0")
sns.heatmap(cm_tr_f0, annot=True, fmt='d', cmap='Blues')
plt.xlabel('Clusters prédits')
plt.ylabel('Classes réelles')
save_current_fig("cm_F0_train.png", show=True)

plt.figure("Matrice de confusion (VALIDATION) - F0")
sns.heatmap(cm_val_f0, annot=True, fmt='d', cmap='Blues')
plt.xlabel('Clusters prédits')
plt.ylabel('Classes réelles')
save_current_fig("cm_F0_val.png", show=True)

plt.figure("Matrice de confusion (TESTE) - F0")
sns.heatmap(cm_te_f0, annot=True, fmt='d', cmap='Blues')
plt.xlabel('Clusters prédits')
plt.ylabel('Classes réelles')
save_current_fig("cm_F0_teste.png", show=True)

# ================== F2 ==================
cm_tr_f2 = confusion_matrix(df_train_result_f2['Classe'], df_train_result_f2['Cluster_remap'])
cm_val_f2 = confusion_matrix(df_validation_result_f2['Classe'], df_validation_result_f2['Cluster_remap'])
cm_te_f2 = confusion_matrix(df_teste_result_f2['Classe'], df_teste_result_f2['Cluster_remap'])

plt.figure("Matrice de confusion (TRAIN) - F2")
sns.heatmap(cm_tr_f2, annot=True, fmt='d', cmap='Blues')
plt.xlabel('Clusters prédits')
plt.ylabel('Classes réelles')
save_current_fig("cm_F2_train.png", show=False)

plt.figure("Matrice de confusion (VALIDATION) - F2")
sns.heatmap(cm_val_f2, annot=True, fmt='d', cmap='Blues')
plt.xlabel('Clusters prédits')
plt.ylabel('Classes réelles')
save_current_fig("cm_F2_val.png", show=False)

plt.figure("Matrice de confusion (TESTE) - F2")
sns.heatmap(cm_te_f2, annot=True, fmt='d', cmap='Blues')
plt.xlabel('Clusters prédits')
plt.ylabel('Classes réelles')
save_current_fig("cm_F2_teste.png", show=False)

# ================== GFD ==================
cm_tr_gfd = confusion_matrix(df_train_result_gfd['Classe'], df_train_result_gfd['Cluster_remap'])
cm_val_gfd = confusion_matrix(df_validation_result_gfd['Classe'], df_validation_result_gfd['Cluster_remap'])
cm_te_gfd = confusion_matrix(df_teste_result_gfd['Classe'], df_teste_result_gfd['Cluster_remap'])

plt.figure("Matrice de confusion (TRAIN) - GFD")
sns.heatmap(cm_tr_gfd, annot=True, fmt='d', cmap='Blues')
plt.xlabel('Clusters prédits')
plt.ylabel('Classes réelles')
save_current_fig("cm_GFD_train.png", show=False)

plt.figure("Matrice de confusion (VALIDATION) - GFD")
sns.heatmap(cm_val_gfd, annot=True, fmt='d', cmap='Blues')
plt.xlabel('Clusters prédits')
plt.ylabel('Classes réelles')
save_current_fig("cm_GFD_val.png", show=False)

plt.figure("Matrice de confusion (TESTE) - GFD")
sns.heatmap(cm_te_gfd, annot=True, fmt='d', cmap='Blues')
plt.xlabel('Clusters prédits')
plt.ylabel('Classes réelles')
save_current_fig("cm_GFD_teste.png", show=False)

# ================== SA ==================
cm_tr_sa = confusion_matrix(df_train_result_sa['Classe'], df_train_result_sa['Cluster_remap'])
cm_val_sa = confusion_matrix(df_validation_result_sa['Classe'], df_validation_result_sa['Cluster_remap'])
cm_te_sa = confusion_matrix(df_teste_result_sa['Classe'], df_teste_result_sa['Cluster_remap'])

plt.figure("Matrice de confusion (TRAIN) - SA")
sns.heatmap(cm_tr_sa, annot=True, fmt='d', cmap='Blues')
plt.xlabel('Clusters prédits')
plt.ylabel('Classes réelles')
save_current_fig("cm_SA_train.png", show=False)

plt.figure("Matrice de confusion (VALIDATION) - SA")
sns.heatmap(cm_val_sa, annot=True, fmt='d', cmap='Blues')
plt.xlabel('Clusters prédits')
plt.ylabel('Classes réelles')
save_current_fig("cm_SA_val.png", show=False)

plt.figure("Matrice de confusion (TESTE) - SA")
sns.heatmap(cm_te_sa, annot=True, fmt='d', cmap='Blues')
plt.xlabel('Clusters prédits')
plt.ylabel('Classes réelles')
save_current_fig("cm_SA_teste.png", show=False)

# --- Critères d’évaluation
def eval_from_cm(cm, label=""):
      nbe_elements_testés = np.sum(cm)
      nbe_elements_bien_reconnus = np.sum(np.diag(cm))
      T_rec = nbe_elements_bien_reconnus/ nbe_elements_testés
      T_conf = 1 - T_rec


      print(f"Évaluation: << {label} >>")
      print("- Taux de reconnaissance: {:.2%}".format(T_rec))
      print("- Taux de confusion:      {:.2%}".format(T_conf))

# --- Fonction pour calculer le rappelle et la precision
def calcule_rappelle_precision(matrice):
      somme_p_i = 0
      somme_r_i = 0
      for i in range(len(matrice)):
            VP_i = matrice[i,i]
            FP_i = matrice[:, i].sum() - matrice[i, i]
            FN_i = matrice[i, :].sum() - matrice[i, i]

            if (VP_i + FP_i != 0):
                  somme_p_i += VP_i / (VP_i + FP_i)
            else:
                  somme_p_i += 0

            if (VP_i + FN_i != 0):
                  somme_r_i += VP_i / (VP_i + FN_i)
            else:
                  somme_r_i += 0
      P = somme_p_i / len(matrice)
      R = somme_r_i / len(matrice)
      return R,P

def eval_prf_from_cm(cm, beta=2):
      # TRAIN
      R, P = calcule_rappelle_precision(cm)
      if P + R != 0:
            F = (1 + beta**2) * P * R / (beta**2 * P + R)
      else:
            F = 0.0

      print("- La précision (macro):   {:.2%}".format(P))
      print("- Le rappel (macro):      {:.2%}".format(R))
      print("- F{}-mesure:              {:.2%}".format(beta, F))
      print("\n")

beta = 2

# Fusion (tous critères) - 9 classes
print("="*80)
print("==== {:^70} ====".format("FUSION (TOUS CRITÈRES) - 9 CLASSES"))
print("="*80)
eval_from_cm(cm_tr, label="Train")
eval_prf_from_cm(cm_tr, beta=beta)
eval_from_cm(cm_val, label="Validation")
eval_prf_from_cm(cm_val, beta=beta)
eval_from_cm(cm_te, label="Teste")
eval_prf_from_cm(cm_te, beta=beta)


# Fusion (tous critères) - 5 classes
print("\n" + "="*80)
print("==== {:^70} ====".format("FUSION (TOUS CRITÈRES) - 5 CLASSES"))
print("="*80)
eval_from_cm(cm_tr_5, label="Train")
eval_prf_from_cm(cm_tr_5, beta=beta)
eval_from_cm(cm_val_5, label="Validation")
eval_prf_from_cm(cm_val_5, beta=beta)
eval_from_cm(cm_te_5, label="Teste")
eval_prf_from_cm(cm_te_5, beta=beta)


# E34
print("\n" + "="*80)
print("==== {:^70} ====".format("DESCRIPTEUR E34"))
print("="*80)
eval_from_cm(cm_tr_e34, label="Train")
eval_prf_from_cm(cm_tr_e34, beta=beta)
eval_from_cm(cm_val_e34, label="Validation")
eval_prf_from_cm(cm_val_e34, beta=beta)
eval_from_cm(cm_te_e34, label="Teste")
eval_prf_from_cm(cm_te_e34, beta=beta)


# F0
print("\n" + "="*80)
print("==== {:^70} ====".format("DESCRIPTEUR F0"))
print("="*80)
eval_from_cm(cm_tr_f0, label="Train")
eval_prf_from_cm(cm_tr_f0, beta=beta)
eval_from_cm(cm_val_f0, label="Validation")
eval_prf_from_cm(cm_val_f0, beta=beta)
eval_from_cm(cm_te_f0, label="Teste")
eval_prf_from_cm(cm_te_f0, beta=beta)


# F2
print("\n" + "="*80)
print("==== {:^70} ====".format("DESCRIPTEUR F2"))
print("="*80)
eval_from_cm(cm_tr_f2, label="Train")
eval_prf_from_cm(cm_tr_f2, beta=beta)
eval_from_cm(cm_val_f2, label="Validation")
eval_prf_from_cm(cm_val_f2, beta=beta)
eval_from_cm(cm_te_f2, label="Teste")
eval_prf_from_cm(cm_te_f2, beta=beta)


# GFD
print("\n" + "="*80)
print("==== {:^70} ====".format("DESCRIPTEUR GFD"))
print("="*80)
eval_from_cm(cm_tr_gfd, label="Train")
eval_prf_from_cm(cm_tr_gfd, beta=beta)
eval_from_cm(cm_val_gfd, label="Validation")
eval_prf_from_cm(cm_val_gfd, beta=beta)
eval_from_cm(cm_te_gfd, label="Teste")
eval_prf_from_cm(cm_te_gfd, beta=beta)


# SA
print("\n" + "="*80)
print("==== {:^70} ====".format("DESCRIPTEUR SA"))
print("="*80)
eval_from_cm(cm_tr_sa, label="Train")
eval_prf_from_cm(cm_tr_sa, beta=beta)
eval_from_cm(cm_val_sa, label="Validation")
eval_prf_from_cm(cm_val_sa, beta=beta)
eval_from_cm(cm_te_sa, label="Teste")
eval_prf_from_cm(cm_te_sa, beta=beta)
print("="*80+ "\n")

plt.show()
df_train_result.to_csv(BASE_DIR / "kmeans_classified_csv.csv", index=False)
