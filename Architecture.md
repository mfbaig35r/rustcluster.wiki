# Architecture

rustcluster uses a three-layer kernel design separating concerns for performance and maintainability.

## Layer 1: PyO3 Boundary

**File:** `src/lib.rs`

- Input validation and error conversion
- GIL release via `py.allow_threads()`
- Dtype dispatch (f32/f64) -- extracts numpy arrays to flat `Vec<F>`
- Returns results as numpy arrays

## Layer 2: Algorithm Logic

**Files:** `src/kmeans.rs`, `src/dbscan.rs`, `src/embedding/*.rs`, etc.

- Pure Rust, generic over `<F: Scalar, D: Distance<F>>`
- Iteration loops, convergence detection
- No Python dependency -- can be used as a standalone Rust library

## Layer 3: Hot Kernels

**Files:** `src/utils.rs`, `src/distance.rs`

- Raw `&[F]` slices for LLVM auto-vectorization
- Distance computations, nearest-centroid assignment, centroid updates
- faer GEMM for PCA matrix multiplication

## Embedding Module

| File | Purpose |
|------|---------|
| `src/embedding/reduction.rs` | Randomized PCA via faer GEMM + thin SVD |
| `src/embedding/reducer.rs` | Standalone reducer with binary serialization |
| `src/embedding/spherical_kmeans.rs` | Cosine-optimized K-means on unit sphere |
| `src/embedding/spherical_hamerly.rs` | Hamerly acceleration for spherical K-means |
| `src/embedding/vmf.rs` | von Mises-Fisher mixture model refinement |
| `src/embedding/normalize.rs` | L2 row normalization |
| `src/embedding/evaluation.rs` | Representatives, intra-similarity, resultant lengths |
| `src/embedding/fusion.rs` | Multi-view embedding fusion |

## Key Design Decisions

- **Generic `F: Scalar`** -- compile-time specialization for f32/f64, no runtime dispatch
- **Runtime `Metric` enum** -- user-facing metric selection with match arms in each algorithm
- **KD-tree (`BBoxDistance` trait)** -- spatial pruning for euclidean/manhattan, d <= 16
- **Rayon** -- data-parallel distance computations and row processing
- **faer** -- pure Rust dense linear algebra (no system BLAS dependency)
