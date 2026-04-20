# Performance Tuning

Practical tips for getting the best performance from rustcluster.

## Data Types: f32 vs f64

**Use f32 for embeddings.** Half the memory, no quality loss. f64 only for scientific data with wide dynamic range.

```python
embeddings = np.array(data, dtype=np.float32)  # recommended
```

## n_init (Number of Initializations)

Each initialization runs K-means from scratch with different random centers.

| Context | Recommended n_init |
|---------|-------------------|
| Exploration / iteration | 1 |
| Good results | 3 |
| Final / production | 5-10 |

## PCA Dimensions

128 is a good default for 1536d embeddings. Below 64 loses information, above 256 has diminishing returns.

## Caching Reduced Data

Always cache when iterating on clustering parameters:

```python
# Save reduced data (same data, many configs)
np.save("reduced_128.npy", X_reduced)

# Save reducer model (new data, same projection)
reducer.save("pca_128.bin")
```

## Batch Size (MiniBatchKMeans)

| Batch Size | Speed | Quality |
|-----------|-------|---------|
| 256 | Fastest | Good enough for exploration |
| 1024 | Fast | Good |
| 4096 | Moderate | Near full K-means quality |

## KD-tree Acceleration

Automatic for DBSCAN/HDBSCAN with euclidean/manhattan when d <= 16. Provides 10-200x speedup. No configuration needed.

## Threading

GIL is released during all compute. Multiple clusterings can run concurrently:

```python
from concurrent.futures import ThreadPoolExecutor

def cluster(k):
    return KMeans(n_clusters=k).fit(X)

with ThreadPoolExecutor(max_workers=4) as pool:
    models = list(pool.map(cluster, [10, 20, 50, 100]))
```

## Performance Reference (323K embeddings)

| Operation | Time |
|-----------|------|
| PCA 1536->128 (faer) | 56s |
| K-means 50 iters, K=98, 128d | 3s |
| EmbeddingReducer transform | 3s |
| EmbeddingReducer save/load | <0.01s |
| np.save/load 323K x 128 | 0.04s |
