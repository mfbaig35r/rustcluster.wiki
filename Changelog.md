# Changelog

## v0.3.2 (2026-04-20)

- Updated README with embedding clustering documentation and performance tables

## v0.3.1 (2026-04-20)

- Added README to PyPI listing

## v0.3.0 (2026-04-20)

### New Features

- **EmbeddingReducer** -- standalone PCA transformer with fit/transform/save/load
  - Binary serialization format (RCPC) for fitted state
  - Matryoshka method for instant prefix truncation
  - 82x speedup on subsequent clustering runs

- **faer PCA backend** -- replaced hand-rolled matmul with faer SIMD-accelerated GEMM + thin SVD
  - PCA on 323K x 1536 embeddings: 615s -> 56s (11x speedup)
  - Full pipeline hits 60-second target

- **`reduced_data_` property** on EmbeddingCluster

- **Embedding clustering guide** with Matryoshka documentation

### CI/CD

- Rust build caching (Swatinem/rust-cache)
- Fixed Windows test paths
- Job timeouts (20 min test, 10 min lint)
- Dropped Python 3.9 (EOL)

## v0.2.0 (2026-04-19)

- **EmbeddingCluster** pipeline (L2-normalize, PCA, spherical K-means, vMF)
- Spherical K-means (Lloyd, Hamerly, mini-batch)
- von Mises-Fisher refinement
- Multi-view fusion
- GIL interruptibility

## v0.1.0 (2026-04-19)

- Initial release
- KMeans, DBSCAN, HDBSCAN, AgglomerativeClustering
- Three distance metrics, three evaluation metrics
- Pickle serialization
