# MiniBatchKMeans

Mini-Batch K-Means for large datasets. Processes random batches instead of full data each iteration, trading slight quality for significant speed improvement.

## Parameters

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `n_clusters` | int | 8 | Number of clusters |
| `batch_size` | int | 256 | Points per batch |
| `metric` | str | `"euclidean"` | `"euclidean"`, `"cosine"`, `"manhattan"` |
| `max_iter` | int | 100 | Maximum iterations |
| `tol` | float | 1e-4 | Convergence tolerance |
| `random_state` | int | 0 | Seed for reproducibility |
| `n_init` | int | 3 | Number of initializations |
| `max_no_improvement` | int | 10 | Early stopping: stop after this many iterations without improvement |

## Methods

| Method | Description |
|--------|-------------|
| `fit(X)` | Fit MiniBatch K-Means. Returns self. |
| `predict(X)` | Assign new data to nearest cluster. |

## Properties (after fit)

| Property | Type | Description |
|----------|------|-------------|
| `labels_` | int array (n,) | Cluster assignments |
| `cluster_centers_` | float array (k, d) | Centroids |
| `inertia_` | float | Sum of squared distances |
| `n_iter_` | int | Iterations run |

## Example

```python
from rustcluster import MiniBatchKMeans

model = MiniBatchKMeans(
    n_clusters=50,
    batch_size=1024,
    random_state=42,
    max_no_improvement=10,
)
model.fit(X_large)  # 1M+ points

print(f"Inertia: {model.inertia_:.1f}")
print(f"Iterations: {model.n_iter_}")
```

## When to Use

- **Use MiniBatchKMeans** when n > 100K and you need fast iteration on cluster count.
- **Use KMeans** when quality matters more than speed and n < 100K.
- **Batch size**: 256-1024 for most cases. Larger = better quality but slower per iteration.
