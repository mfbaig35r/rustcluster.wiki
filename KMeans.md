# KMeans

K-Means clustering with Lloyd and Hamerly algorithms. Auto-selects Hamerly for euclidean distance (2-8x fewer distance computations via triangle inequality).

## Parameters

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `n_clusters` | int | 8 | Number of clusters |
| `metric` | str | `"euclidean"` | Distance metric: `"euclidean"`, `"cosine"`, `"manhattan"` |
| `max_iter` | int | 300 | Maximum iterations |
| `tol` | float | 1e-4 | Convergence tolerance (centroid shift) |
| `random_state` | int | 0 | Seed for reproducibility |
| `n_init` | int | 10 | Number of initializations (best objective wins) |
| `algorithm` | str | `"auto"` | `"auto"`, `"lloyd"`, or `"hamerly"`. Auto selects Hamerly for euclidean. |

## Methods

| Method | Description |
|--------|-------------|
| `fit(X)` | Fit K-Means. X is (n, d) float32 or float64. Returns self. |
| `predict(X)` | Assign new data to nearest cluster. Returns int array (m,). |

## Properties (after fit)

| Property | Type | Description |
|----------|------|-------------|
| `labels_` | int array (n,) | Cluster assignment for each point |
| `cluster_centers_` | float array (k, d) | Centroid locations |
| `inertia_` | float | Sum of squared distances to nearest centroid |
| `n_iter_` | int | Iterations in the best run |

## Examples

### Basic Usage

```python
from rustcluster import KMeans
import numpy as np

X = np.random.randn(1000, 8).astype(np.float32)

model = KMeans(n_clusters=5, random_state=42)
model.fit(X)

print(f"Clusters: {len(set(model.labels_))}")
print(f"Inertia: {model.inertia_:.1f}")
print(f"Iterations: {model.n_iter_}")
```

### Cosine Distance (for Embeddings)

```python
model = KMeans(n_clusters=50, metric="cosine", random_state=42)
model.fit(embeddings)  # embeddings should be L2-normalized
```

### Predict New Data

```python
model = KMeans(n_clusters=5).fit(X_train)
labels = model.predict(X_test)
```

### Pickle Serialization

```python
import pickle

data = pickle.dumps(model)
model_restored = pickle.loads(data)  # fitted state preserved
model_restored.predict(X_test)       # works immediately
```

## Notes

- **Hamerly's algorithm** is auto-selected for euclidean distance. It uses triangle inequality bounds to skip distance computations for points that cannot change assignment, providing 2-8x speedup once centroids stabilize.
- **Cosine and manhattan** force Lloyd's algorithm (no Hamerly bounds available).
- **f32 is recommended** for embedding data -- half the memory, no quality loss.
- **GIL is released** during all compute -- safe to use in threaded or async applications.
- Initialization uses k-means++ for all metrics.
