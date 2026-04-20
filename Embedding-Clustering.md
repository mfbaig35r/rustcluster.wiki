# Embedding Clustering Guide

How to cluster dense embedding vectors from OpenAI, Cohere, Voyage, and similar models.

## Quick Start

```python
from rustcluster.experimental import EmbeddingCluster

model = EmbeddingCluster(n_clusters=50, reduction_dim=128)
model.fit(embeddings)  # L2-normalize -> PCA -> spherical K-means
```

## Choosing a Reduction Method

### Option A: Matryoshka -- Skip PCA Entirely (Fastest)

Request low-dimensional embeddings at API call time:

```python
from openai import OpenAI
client = OpenAI()

response = client.embeddings.create(
    input=texts,
    model="text-embedding-3-small",
    dimensions=128  # returns 128d instead of 1536d
)
```

Then cluster with no PCA:

```python
model = EmbeddingCluster(n_clusters=50, reduction_dim=None)
model.fit(embeddings_128d)  # ~5s for 323K points
```

**Supported models:** OpenAI text-embedding-3-small/large, Cohere embed-v3.

For existing Matryoshka embeddings:

```python
from rustcluster.experimental import EmbeddingReducer
reducer = EmbeddingReducer(target_dim=128, method="matryoshka")
X_reduced = reducer.fit_transform(embeddings)  # instant
```

### Option B: PCA -- Works with Any Embeddings

```python
model = EmbeddingCluster(n_clusters=50, reduction_dim=128)
model.fit(embeddings)  # ~58s for 323K x 1536
```

Uses faer's SIMD-accelerated GEMM (11x faster than naive matmul).

### Option C: No Reduction

For embeddings already <=256d:

```python
model = EmbeddingCluster(n_clusters=50, reduction_dim=None)
model.fit(embeddings_128d)
```

## EmbeddingReducer: Fit Once, Cluster Many

PCA is 99% of pipeline runtime. Separate it:

```python
from rustcluster.experimental import EmbeddingReducer
import numpy as np

reducer = EmbeddingReducer(target_dim=128)
X_reduced = reducer.fit_transform(embeddings)  # ~56s
np.save("reduced_128.npy", X_reduced)

# Iterate for free
X_reduced = np.load("reduced_128.npy")  # 0.03s
EmbeddingCluster(n_clusters=50,  reduction_dim=None).fit(X_reduced)  #  4s
EmbeddingCluster(n_clusters=98,  reduction_dim=None).fit(X_reduced)  #  7s
EmbeddingCluster(n_clusters=200, reduction_dim=None).fit(X_reduced)  # 15s
```

### Persistence Strategies

| Strategy | File Size | Load Time | Best For |
|----------|-----------|-----------|----------|
| Save reduced data (`np.save`) | 316 MB | 0.03s | Same data, iterating on K |
| Save reducer model (`.save()`) | 1.5 KB | 0.001s + 3s transform | New data, same projection |

### Access Reduced Data from EmbeddingCluster

```python
model = EmbeddingCluster(n_clusters=50, reduction_dim=128).fit(embeddings)
X_reduced = model.reduced_data_  # (n, 128) or None
```

## Using Reduced Data with Any Algorithm

```python
from rustcluster import KMeans, DBSCAN, HDBSCAN

X_reduced = np.load("reduced_128.npy")
KMeans(n_clusters=50, metric="cosine").fit(X_reduced)
DBSCAN(eps=0.5, metric="cosine").fit(X_reduced)
HDBSCAN(min_cluster_size=100, metric="cosine").fit(X_reduced)
```

## vMF Refinement

```python
model.fit(X_reduced)
model.refine_vmf()
print(model.probabilities_)    # (n, k) soft membership
print(model.concentrations_)   # per-cluster kappa
print(model.bic_)              # lower = better
```

### Finding the Right K

```python
for k in [20, 50, 98, 150, 200]:
    m = EmbeddingCluster(n_clusters=k, reduction_dim=None).fit(X_reduced)
    m.refine_vmf()
    print(f"K={k:3d}  obj={m.objective_:.0f}  BIC={m.bic_:.0f}")
```

## Performance

| Workflow | Time | vs Baseline |
|----------|------|-------------|
| Full pipeline (PCA + cluster) | 58s | 1x |
| Subsequent run (cached .npy) | 7.5s | 82x faster |
| 5 configs on cached data | 74s | 42x faster |
| Matryoshka (no PCA) | ~5s | ~120x faster |

## Decision Tree

```
Do you control the embedding pipeline?
+-- YES: Matryoshka supported?
|   +-- YES -> Request 128d at API time (Option A)
|   +-- NO  -> EmbeddingReducer(method="pca") (Option B)
+-- NO (existing embeddings):
    +-- Already <=256d? -> Skip reduction (Option C)
    +-- Matryoshka model? -> EmbeddingReducer(method="matryoshka")
    +-- Other -> EmbeddingReducer(method="pca") (Option B)

Multiple configs? -> Save reduced data, cluster with reduction_dim=None
```
