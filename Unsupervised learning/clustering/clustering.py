# 2.3. Clustering
# 2.3.1. Overview of clustering methods
# 2.3.2. K-means
# 2.3.2.1. Low-level parallelism
# 2.3.2.2. MiniBatch K-Means
# 2.3.3. Affinity Propagation
# 2.3.4. Mean Shift
# 2.3.5. Spectral clustering
# 2.3.5.1. Different label assignment strategies
# 2.3.5.2. Spectral Clustering Graphs
from sklearn.cluster import SpectralClustering
sc = SpectralClustering(3, affinity='precomputed', n_init=100,
                        assign_labels='discretize')
sc.fit_predict(adjacency_matrix)

# 2.3.6. Hierarchical clustering
# 2.3.6.1. Different linkage type: Ward, complete, average, and single linkage

# 2.3.6.2. Visualization of cluster hierarchy
# 2.3.6.3. Adding connectivity constraints
# 2.3.6.4. Varying the metric
# 2.3.6.5. Bisecting K-Means
# 2.3.7. DBSCAN
# 2.3.8. HDBSCAN
# 2.3.8.1. Mutual Reachability Graph
# 2.3.8.2. Hierarchical Clustering
# 2.3.9. Optics
# 2.3.10. BIRCH
# 2.3.11. Clustering performance evaluation
# 2.3.11.1. Rand Index
from sklearn import metrics
labels_true = [0, 0, 0, 1, 1, 1]
labels_pred = [0, 0, 1, 1, 2, 2]
metrics.rand_score(labels_true, labels_pred)

metrics.adjusted_rand_score(labels, true, labels_pred)

labels_pred = [1, 1, 0, 0, 3, 3]
metrics.rand_score(labels_true, labels_pred)
metrics.adjusted_rand_score(labels_true, labels_pred)

metrics.rand_score(labels_pred, labels_true)
metrics.adjusted_rand_score(labels_pred, labels_true)

labels_pred = labels_true[:]
metrics.rand_score(labels_true, labels_pred)
metrics.adjusted_rand_score(labels_true, labels_pred)

labels_true = [0, 0, 0, 0, 0, 0, 1, 1]
labels_pred = [0, 1, 2, 3, 4, 5, 5, 6]
metrics.rand_score(labels_true, labels_pred)
metrics.adjusted_rand_score(labels_true, labels_pred)

# 2.3.11.2. Mutual Information based scores
from sklearn import metrics
labels_true = [0, 0, 0, 1, 1, 1]
labels_pred = [0, 0, 1, 1, 2, 2]

metrics.adjusted_mutual_info_score(labels_true, labels_pred)

metrics.adjusted_mutual_info_score(labels_pred, labels_true)

labels_pred = labels_true[:]
metrics.adjusted_mutual_info_score(labels_true, labels_pred)
metrics.adjusted_mutual_info_score(labels_true, labels_pred)

metrics.mutual_info_score(labels_true, labels_pred)

labels_true = [0, 1, 2, 0, 3, 4, 5, 1]
labels_pred = [1, 1, 0, 0, 2, 2, 2, 2]
metrics.adjusted_mutual_info_score(labels_true, labels_pred)


# 2.3.11.3. Homogeneity, completness and V-measure
from sklearn import metrics
labels_true = [0, 0, 0, 1, 1, 1]
labels_pred = [0, 0, 1, 1, 2, 2]

metrics.homogeneity_score(labels_true, labels_pred)
metrics.completeness_score(labels_true, labels_pred)

metrics.v_measure_score(labels_true, labels_pred)

metrics.v_measure_score(labels_true, labels_pred, beta=0.6)
metrics.v_measure_score(labels_true, labels_pred, beta=1.8)

metrics.homogeneity_completeness_v_measure(labels_true, labels_pred)

labels_pred = [0, 0, 0, 1, 2, 2]
metrics.homogeneity_completeness_v_measure(labels_true, labels_pred)

# 2.3.11.4. Fowlkes-Mallows scores
from sklearn import metrics
labels_true = [0, 0, 0, 1, 1, 1]
labels_pred = [0, 0, 1, 1, 2, 2]

metrics.fowlkes_mallows_score(labels_true, labels_pred)
labels_pred = [1, 1, 0, 0, 3, 3]
metrics.fowlkes_mallows_score(labels_true, labels_pred)

labels_pred = labels_true[:]
metrics.fowlkes_mallows_score(labels_true, labels_pred)

labels_true = [0, 1, 2, 0, 3, 4, 5, 1]
labels_pred = [1, 1, 0, 0, 2, 2, 2, 2]
metrics.fowlkes_mallows_score(labels_true, labels_pred)

# 2.3.11.5. Silhouette Coefficient
from sklearn import metrics
from sklearn.metrics import pairwise_distances
from sklearn import datasets
X, y = datasets.load_iris(return_X_y=True)

import numpy as np
from sklearn.cluster import KMeans
kmeans_model = KMeans(n_clusters=3, random_state=1).fit(X)
labels = kmeans_model.labels_
metrics.silhouette_score(X, labels, metric='euclidean')

# 2.3.11.6. Calinski_Harabasz Index
from sklearn import metrics
from sklearn.metrics import pairwise_distances
from sklearn import datasets
X, y = datasets.load_iris(return_X_y=True)

import numpy as np
from sklearn.cluster import KMeans
kmeans_model = KMeans(n_clusters=3, random_state=1).fit(X)
labels = kmeans_model.labels_
metrics.calinski_harabasz_score(X, labels)

# 2.3.11.7. Davies-Bouldin Index
from sklearn import datasets
iris = datasets.load_iris()
X = iris.data
from sklearn.cluster import KMeans
from sklearn.metrics import davies_bouldin_score
kmeans = KMeans(n_clusters=3, random_state=1).fit(X)
labels = kmeans.labels_
davies_bouldin_score(X, labels)

# 2.3.11.8. Contingency Matrix
from sklearn.metrics.cluster import contingency_matrix
x = ["a", "a", "a", "b", "b", "b"]
y = [0, 0, 1, 1, 2, 2]
contingency_matrix(x, y)

# 2.3.11.9. Pair Confusion Matrix
from sklearn.metrics.cluster import pair_confusion_matrix
pair_confusion_matrix([0, 0, 1, 1], [0, 0, 1, 1])
pair_confusion_matrix([0, 0, 1, 1], [1, 1, 0, 0])
pair_confusion_matrix([0, 0, 1, 2], [0, 0, 1, 1])
pair_confusion_matrix([0, 0, 1, 1], [0, 0, 1, 2])
pair_confusion_matrix([0, 0, 0, 0], [0, 1, 2, 3])