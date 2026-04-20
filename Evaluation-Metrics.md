# Evaluation Metrics

Three clustering evaluation metrics, all implemented in Rust for performance.

## Silhouette Score

```python
from rustcluster import silhouette_score
score = silhouette_score(X, labels)  # [-1, 1]
```

Measures how similar each point is to its own cluster vs the nearest neighbor cluster.

| Range | Interpretation |
|-------|---------------|
| 0.71 - 1.0 | Strong structure |
| 0.51 - 0.70 | Reasonable structure |
| 0.26 - 0.50 | Weak structure |
| < 0.25 | No structure |

## Calinski-Harabasz Score

```python
from rustcluster import calinski_harabasz_score
score = calinski_harabasz_score(X, labels)  # higher = better
```

Ratio of between-cluster to within-cluster variance. No bounded range -- compare across K values.

## Davies-Bouldin Score

```python
from rustcluster import davies_bouldin_score
score = davies_bouldin_score(X, labels)  # lower = better
```

Average similarity between each cluster and its most similar cluster. 0 = perfect separation.

## Finding the Right K

### Elbow Method

```python
from rustcluster import KMeans

for k in range(5, 55, 5):
    model = KMeans(n_clusters=k, random_state=42, n_init=3).fit(X)
    print(f"k={k:3d}  inertia={model.inertia_:.0f}")
# Look for the "elbow" where inertia stops decreasing sharply
```

### Silhouette Sweep

```python
from rustcluster import KMeans, silhouette_score

for k in [10, 20, 30, 50, 75, 100]:
    model = KMeans(n_clusters=k, random_state=42, n_init=3).fit(X)
    score = silhouette_score(X, model.labels_)
    print(f"k={k:3d}  silhouette={score:.3f}")
```

### BIC from vMF (Embeddings)

```python
from rustcluster.experimental import EmbeddingCluster

for k in [20, 50, 98, 150]:
    m = EmbeddingCluster(n_clusters=k, reduction_dim=None).fit(X_reduced)
    m.refine_vmf()
    print(f"K={k:3d}  BIC={m.bic_:.0f}")
# Lower BIC = better (penalizes complexity)
```
