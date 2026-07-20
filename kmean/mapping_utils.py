def build_cluster_mapping(df_tr_pca, n_labels=9, block_size=7, cluster_col=2):
    """
    Construit une bijection {0..n_labels-1} (clusters) -> {0..n_labels-1} (classes vraies),
    en utilisant des blocs de 'block_size' lignes par classe, dans l'ordre.

    df_tr_pca : DataFrame
    n_labels  : nombre de classes / clusters (par défaut 9 -> 0..8)
    block_size: nombre de lignes par classe vraie (par défaut 7)
    cluster_col: index de la colonne contenant le cluster prédit
    """

    # (1) On calcule les "votes" : pour chaque classe vraie, combien de fois
    # chaque cluster apparaît dans son bloc de 7 lignes.
    scores = []  # liste de tuples (count, true_class, cluster)

    for true_class in range(n_labels):
        start = true_class * block_size
        end = start + block_size

        block_clusters = df_tr_pca.iloc[start:end, cluster_col]
        counts = block_clusters.value_counts()

        for cluster, cnt in counts.items():
            # on ne garde que les clusters dans 0..n_labels-1
            if 0 <= cluster < n_labels:
                scores.append((cnt, true_class, int(cluster)))

    # (2) On trie par nombre d’occurrences décroissant (clusters dominants en premier)
    scores.sort(reverse=True, key=lambda x: x[0])

    mapping = {}          # cluster -> vraie classe
    used_true = set()     # classes vraies déjà prises
    used_clusters = set() # clusters déjà utilisés

    # (3) Greedy : on prend les meilleurs couples (cnt, true_class, cluster)
    for cnt, true_class, cluster in scores:
        if true_class not in used_true and cluster not in used_clusters:
            mapping[cluster] = true_class
            used_true.add(true_class)
            used_clusters.add(cluster)

    # (4) S’il reste des classes / clusters non affectés, on les associe entre eux
    remaining_true = [t for t in range(n_labels) if t not in used_true]
    remaining_clusters = [c for c in range(n_labels) if c not in used_clusters]

    for true_class, cluster in zip(remaining_true, remaining_clusters):
        mapping[cluster] = true_class
        used_true.add(true_class)
        used_clusters.add(cluster)

    # À ce stade, mapping est une bijection sur {0..n_labels-1}
    return mapping
