# EmbeddingReducer

Standalone dimensionality reducer for embedding vectors. Fit PCA once, save it, then iterate on clustering for free.

**Import:** `from rustcluster.experimental import EmbeddingReducer`

## Parameters

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `target_dim` | int | 128 | Output dimensionality |
| `method` | str | `"pca"` | `"pca"` (randomized PCA) or `"matryoshka"` (prefix truncation) |
| `random_state` | int | 0 | Seed for reproducibility (PCA only) |

## Methods

| Method | Description |
|--------|-------------|
| `fit(X)` | Fit the reducer. X is (n, d) float32 or float64. Returns self. |
| `transform(X)` | Project X using fitted components. Returns (n, target_dim) float64, L2-normalized. |
| `fit_transform(X)` | Fit and transform in one call. |
| `save(path)` | Save fitted state to binary file. |
| `EmbeddingReducer.load(path)` | Load fitted reducer from binary file. Class method. |

## Output

All output is **L2-normalized** -- every row has unit norm. This preserves cosine geometry for downstream clustering.

## Examples

### Fit Once, Cluster Many

```python
from rustcluster.experimental import EmbeddingReducer, EmbeddingCluster
import numpy as np

# Pay PCA cost once (~56s for 323K x 1536)
reducer = EmbeddingReducer(target_dim=128)
X_reduced = reducer.fit_transform(embeddings)
np.save("reduced_128.npy", X_reduced)

# Iterate for free
X_reduced = np.load("reduced_128.npy")
EmbeddingCluster(n_clusters=50,  reduction_dim=None).fit(X_reduced)  #  4s
EmbeddingCluster(n_clusters=100, reduction_dim=None).fit(X_reduced)  #  8s
EmbeddingCluster(n_clusters=200, reduction_dim=None).fit(X_reduced)  # 15s
```

### Save and Load

```python
reducer.save("pca_128.bin")       # 1.5 KB
reducer = EmbeddingReducer.load("pca_128.bin")
X_new = reducer.transform(new_embeddings)  # ~3s for 323K points
```

### Matryoshka

```python
reducer = EmbeddingReducer(target_dim=128, method="matryoshka")
X_reduced = reducer.fit_transform(embeddings)  # instant
```

## Binary Format

```
[magic: 4 bytes "RCPC"]  [version: u32]  [input_dim: u64]  [target_dim: u64]
[method_len: u32]  [method: UTF-8]
[mean: input_dim x f64]              (PCA only)
[components: input_dim x target_dim x f64]  (PCA only)
```

## See Also

- [Embedding Clustering Guide](Embedding-Clustering)
- [EmbeddingCluster](EmbeddingCluster)
- [Performance Tuning](Performance-Tuning)
