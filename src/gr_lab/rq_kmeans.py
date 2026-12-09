"""Multi-layer Residual Quantized K-Means (RQ-Kmeans) with 4th-digit disambiguation.

Fixes from the single-layer prototype:
  1. Residual direction: residual = X - X_hat (not X_hat - X).
  2. Memory-safe chunked distance calculation (avoids [N, K, D] broadcast OOM).
  3. NumPy 1.x / 2.x compatibility (np.square instead of np.pow).
"""

from __future__ import annotations

from collections import defaultdict
import numpy as np


def assign_nearest(
    X: np.ndarray,
    centers: np.ndarray,
    batch_size: int = 2048,
) -> np.ndarray:
    """Assign each vector in X [N, D] to its nearest center in centers [K, D]."""
    X = np.asarray(X, dtype=np.float32)
    centers = np.asarray(centers, dtype=np.float32)
    n = X.shape[0]
    labels = np.empty(n, dtype=np.int64)
    c_norm = np.sum(np.square(centers), axis=1)  # [K]

    for start in range(0, n, batch_size):
        end = min(start + batch_size, n)
        chunk = X[start:end]
        x_norm = np.sum(np.square(chunk), axis=1, keepdims=True)  # [B, 1]
        # ||x - c||^2 = ||x||^2 + ||c||^2 - 2 x @ c^T
        sq_dists = x_norm + c_norm[None, :] - 2.0 * (chunk @ centers.T)
        labels[start:end] = np.argmin(sq_dists, axis=1)
    return labels


def _fit_kmeans_numpy(
    X: np.ndarray,
    n_clusters: int,
    max_iter: int = 100,
    tol: float = 1e-4,
    random_state: int = 42,
) -> np.ndarray:
    """Fallback k-means++ implementation in pure NumPy if scikit-learn is absent."""
    rng = np.random.default_rng(random_state)
    n, d = X.shape
    k = min(n_clusters, n)
    centers = np.empty((k, d), dtype=np.float32)

    # k-means++ seeding
    first = int(rng.integers(0, n))
    centers[0] = X[first]
    min_sq_dist = np.sum(np.square(X - centers[0]), axis=1)
    for i in range(1, k):
        total = float(min_sq_dist.sum())
        if total <= 1e-12:
            idx = int(rng.integers(0, n))
        else:
            probs = min_sq_dist / total
            idx = int(rng.choice(n, p=probs))
        centers[i] = X[idx]
        new_sq = np.sum(np.square(X - centers[i]), axis=1)
        min_sq_dist = np.minimum(min_sq_dist, new_sq)

    for _ in range(max_iter):
        labels = assign_nearest(X, centers)
        new_centers = centers.copy()
        for c in range(k):
            mask = labels == c
            if np.any(mask):
                new_centers[c] = X[mask].mean(axis=0)
            else:
                new_centers[c] = X[int(rng.integers(0, n))]
        shift = float(np.linalg.norm(new_centers - centers))
        centers = new_centers
        if shift < tol:
            break
    return centers


def assign_disambiguation_codes(codes: np.ndarray) -> np.ndarray:
    """Append a 4th disambiguation digit so every item gets a unique Semantic ID."""
    codes = np.asarray(codes, dtype=np.int64)
    counter: dict[tuple[int, ...], int] = defaultdict(int)
    suffix = np.empty((codes.shape[0], 1), dtype=np.int64)
    for idx, row in enumerate(codes):
        key = tuple(int(v) for v in row)
        suffix[idx, 0] = counter[key]
        counter[key] += 1
    return np.concatenate([codes, suffix], axis=1)


class RQKMeans:
    """Multi-layer Residual Quantized K-Means (default: 3 layers x 256 + 1 disambiguation digit)."""

    def __init__(
        self,
        n_layers: int = 3,
        codebook_size: int = 256,
        max_iter: int = 100,
        n_init: int = 10,
        random_state: int = 42,
    ) -> None:
        self.n_layers = n_layers
        self.codebook_size = codebook_size
        self.max_iter = max_iter
        self.n_init = n_init
        self.random_state = random_state
        self.codebooks_: list[np.ndarray] = []

    def fit(self, X: np.ndarray) -> "RQKMeans":
        X = np.asarray(X, dtype=np.float32)
        residual = X.copy()
        self.codebooks_ = []

        try:
            from sklearn.cluster import KMeans
            use_sklearn = True
        except ImportError:
            use_sklearn = False

        for layer in range(self.n_layers):
            k = min(self.codebook_size, residual.shape[0])
            if use_sklearn:
                km = KMeans(
                    n_clusters=k,
                    random_state=self.random_state + layer,
                    n_init=self.n_init,
                    max_iter=self.max_iter,
                ).fit(residual)
                centers = km.cluster_centers_.astype(np.float32)
            else:
                centers = _fit_kmeans_numpy(
                    residual,
                    n_clusters=k,
                    max_iter=self.max_iter,
                    random_state=self.random_state + layer,
                )
            self.codebooks_.append(centers)
            labels = assign_nearest(residual, centers)
            # Residual quantization: subtract reconstructed center from current residual
            residual = residual - centers[labels]

        return self

    def encode(self, X: np.ndarray, add_disambiguation: bool = True) -> np.ndarray:
        if not self.codebooks_:
            raise RuntimeError("请先调用 fit() 训练码本")
        X = np.asarray(X, dtype=np.float32)
        residual = X.copy()
        layer_codes: list[np.ndarray] = []
        for centers in self.codebooks_:
            labels = assign_nearest(residual, centers)
            layer_codes.append(labels)
            residual = residual - centers[labels]
        codes = np.stack(layer_codes, axis=1)  # [N, n_layers]
        if add_disambiguation:
            return assign_disambiguation_codes(codes)
        return codes

    def reconstruct(self, codes: np.ndarray) -> np.ndarray:
        if not self.codebooks_:
            raise RuntimeError("请先调用 fit() 训练码本")
        codes = np.asarray(codes, dtype=np.int64)
        recon = np.zeros((codes.shape[0], self.codebooks_[0].shape[1]), dtype=np.float32)
        for layer, centers in enumerate(self.codebooks_):
            recon += centers[codes[:, layer]]
        return recon

    def fit_encode(self, X: np.ndarray, add_disambiguation: bool = True) -> tuple[np.ndarray, np.ndarray]:
        self.fit(X)
        full_codes = self.encode(X, add_disambiguation=add_disambiguation)
        recon = self.reconstruct(full_codes[:, : self.n_layers])
        return full_codes, recon
