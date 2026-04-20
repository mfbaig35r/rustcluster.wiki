# rustcluster

Fast, Rust-backed clustering for Python. Six algorithms, sklearn-compatible API, purpose-built embedding clustering with faer-accelerated PCA.

## Getting Started

```bash
pip install rustcluster
```

```python
from rustcluster import KMeans

model = KMeans(n_clusters=3, random_state=42)
model.fit(X)
print(model.labels_)
```

For embedding vectors (OpenAI, Cohere, Voyage):

```python
from rustcluster.experimental import EmbeddingCluster

model = EmbeddingCluster(n_clusters=50, reduction_dim=128)
model.fit(embeddings)
```

## Algorithms

| Algorithm | Best For | Key Feature |
|-----------|----------|-------------|
| [KMeans](KMeans) | General-purpose, known K | Hamerly acceleration (2-8x) |
| [MiniBatchKMeans](MiniBatchKMeans) | Large datasets (1M+) | Streaming batches |
| [DBSCAN](DBSCAN) | Arbitrary-shape clusters | KD-tree (10-200x on low-d) |
| [HDBSCAN](HDBSCAN) | Unknown K, noise handling | Soft membership + persistence |
| [Agglomerative Clustering](Agglomerative-Clustering) | Hierarchical structure | Merge history + dendrograms |
| [EmbeddingCluster](EmbeddingCluster) | Dense embeddings | Spherical K-means + PCA + vMF |

## Embedding Clustering

- [Embedding Clustering Guide](Embedding-Clustering) -- full workflow for clustering embeddings
- [EmbeddingCluster API](EmbeddingCluster) -- all-in-one pipeline
- [EmbeddingReducer API](EmbeddingReducer) -- standalone PCA with save/load

## Reference

- [Distance Metrics](Distance-Metrics) -- euclidean, cosine, manhattan
- [Evaluation Metrics](Evaluation-Metrics) -- silhouette, Calinski-Harabasz, Davies-Bouldin
- [Performance Tuning](Performance-Tuning) -- f32 vs f64, caching, batch sizes
- [Architecture](Architecture) -- three-layer kernel design

## Quick Reference

### Installation

```bash
pip install rustcluster           # from PyPI
pip install rustcluster==0.3.2    # specific version
```

From source:

```bash
git clone https://github.com/mfbaig35r/rustcluster.git
cd rustcluster
pip install maturin
maturin develop --release
```

Requires Python 3.10+ and a Rust toolchain for source builds.

### All Imports

```python
# Core algorithms
from rustcluster import KMeans, MiniBatchKMeans, DBSCAN, HDBSCAN, AgglomerativeClustering

# Evaluation metrics
from rustcluster import silhouette_score, calinski_harabasz_score, davies_bouldin_score

# Embedding clustering (experimental)
from rustcluster.experimental import EmbeddingCluster, EmbeddingReducer
```

### Changelog

See [Changelog](Changelog) for version history.
