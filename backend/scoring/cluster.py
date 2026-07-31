"""Similarity, random projection, and complete-linkage clustering.

Two similarity paths are maintained deliberately (decision A7):

* **Exact cosine** over the full ``d``-dimensional update — the reference.
* **Random projection** to ``k = 256`` dimensions — the scalable path.

Both are computed and the approximation error is reported. At ``n = 10`` the
projection buys nothing computationally (45 pairs over 61,706 dimensions is
microseconds); it exists for the scalability argument docs/PLAN.md §11 requires
the paper to make, and keeping the exact path alongside turns that argument
from a promise into a measurement.

**Zero-norm updates are real.** A client whose Dirichlet shard is empty
produces ``Delta_i = 0``, and cosine is then ``0/0``. Phase 1 confirmed empty
shards occur at small alpha. Every similarity here defines that case as
similarity ``0`` rather than allowing a NaN to propagate silently into
``rho_i`` and the settlement rule.
"""

from __future__ import annotations

import numpy as np
import numpy.typing as npt
import torch
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import squareform

__all__ = [
    "DEFAULT_PROJECTION_DIM",
    "agglomerative_clusters",
    "cosine_similarity_matrix",
    "projection_error",
    "random_projection",
    "random_projection_matrix",
]

DEFAULT_PROJECTION_DIM = 256

_ZERO_NORM_TOLERANCE = 1e-12


def cosine_similarity_matrix(updates: torch.Tensor) -> npt.NDArray[np.float64]:
    """Pairwise cosine similarity, with zero vectors defined as similarity 0.

    Args:
        updates: Update matrix of shape ``(n, d)``.

    Returns:
        Symmetric ``(n, n)`` similarity matrix with unit diagonal. Rows and
        columns belonging to zero-norm updates are zero off the diagonal.

    Raises:
        ValueError: If ``updates`` is not two-dimensional.
    """
    if updates.ndim != 2:
        raise ValueError(f"updates must be 2-D, got shape {tuple(updates.shape)}")

    matrix = updates.detach().to(torch.float64).numpy()
    norms = np.linalg.norm(matrix, axis=1)
    nonzero = norms > _ZERO_NORM_TOLERANCE

    normalised = np.zeros_like(matrix)
    normalised[nonzero] = matrix[nonzero] / norms[nonzero, None]

    similarity: npt.NDArray[np.float64] = normalised @ normalised.T
    # Floating-point drift can push a self-similarity fractionally past 1.
    np.clip(similarity, -1.0, 1.0, out=similarity)
    np.fill_diagonal(similarity, 1.0)
    return similarity


def random_projection_matrix(
    n_features: int, n_components: int, seed: int
) -> npt.NDArray[np.float64]:
    """Build a Johnson-Lindenstrauss Gaussian projection matrix.

    The matrix is derived from the run seed and must be built **once per run**.
    Redrawing it per round would make cluster identities incomparable across
    rounds.

    Args:
        n_features: Input dimension ``d``.
        n_components: Output dimension ``k``.
        seed: Run seed.

    Returns:
        A ``(n_features, n_components)`` matrix with ``N(0, 1/k)`` entries.

    Raises:
        ValueError: If any argument is non-positive or the seed is negative.
    """
    if n_features <= 0:
        raise ValueError(f"n_features must be positive, got {n_features}")
    if n_components <= 0:
        raise ValueError(f"n_components must be positive, got {n_components}")
    if seed < 0:
        raise ValueError(f"seed must be non-negative, got {seed}")

    rng = np.random.default_rng(seed)
    scale = 1.0 / np.sqrt(n_components)
    return rng.normal(loc=0.0, scale=scale, size=(n_features, n_components))


def random_projection(
    updates: torch.Tensor, matrix: npt.NDArray[np.float64]
) -> torch.Tensor:
    """Project updates through a fixed projection matrix.

    Args:
        updates: Update matrix of shape ``(n, d)``.
        matrix: Projection matrix of shape ``(d, k)``.

    Returns:
        Projected updates of shape ``(n, k)``, float64.

    Raises:
        ValueError: If the dimensions do not conform.
    """
    if updates.ndim != 2:
        raise ValueError(f"updates must be 2-D, got shape {tuple(updates.shape)}")
    if updates.shape[1] != matrix.shape[0]:
        raise ValueError(
            f"dimension mismatch: updates have {updates.shape[1]} features, "
            f"projection matrix expects {matrix.shape[0]}"
        )
    projected = updates.detach().to(torch.float64).numpy() @ matrix
    return torch.from_numpy(projected)


def projection_error(
    exact: npt.NDArray[np.float64], projected: npt.NDArray[np.float64]
) -> tuple[float, float]:
    """Compare an approximate similarity matrix against the exact one.

    Args:
        exact: Reference similarity matrix.
        projected: Similarity matrix computed from projected updates.

    Returns:
        ``(max_absolute_error, mean_absolute_error)`` over the off-diagonal
        entries. Returns ``(0.0, 0.0)`` when there are no off-diagonal entries.

    Raises:
        ValueError: If the two matrices differ in shape.
    """
    if exact.shape != projected.shape:
        raise ValueError(
            f"shape mismatch: {exact.shape} vs {projected.shape}"
        )
    n = exact.shape[0]
    if n < 2:
        return 0.0, 0.0
    off_diagonal = ~np.eye(n, dtype=bool)
    difference = np.abs(exact[off_diagonal] - projected[off_diagonal])
    return float(difference.max()), float(difference.mean())


def agglomerative_clusters(
    similarity: npt.NDArray[np.float64], tau: float
) -> npt.NDArray[np.int64]:
    """Cluster by complete-linkage agglomeration on cosine distance.

    Complete linkage is chosen over single linkage deliberately: single linkage
    chains, and one moderately similar path through the population would merge
    every client into a single cluster, which would trip the "cluster
    containing every client" edge case routinely and void the cluster cap's
    meaning (docs/PLAN.md §6.2).

    Args:
        similarity: Symmetric ``(n, n)`` cosine similarity matrix.
        tau: Cosine **distance** threshold; clusters merge below it. A larger
            ``tau`` merges more aggressively.

    Returns:
        Zero-based cluster label per client, shape ``(n,)``.

    Raises:
        ValueError: If ``similarity`` is not square or ``tau`` is negative.
    """
    if similarity.ndim != 2 or similarity.shape[0] != similarity.shape[1]:
        raise ValueError(f"similarity must be square, got {similarity.shape}")
    if tau < 0:
        raise ValueError(f"tau must be non-negative, got {tau}")

    n = similarity.shape[0]
    if n == 0:
        return np.empty(0, dtype=np.int64)
    if n == 1:
        return np.zeros(1, dtype=np.int64)

    distance = 1.0 - similarity
    np.fill_diagonal(distance, 0.0)
    # Enforce exact symmetry and non-negativity; squareform rejects otherwise.
    distance = np.clip((distance + distance.T) / 2.0, 0.0, None)

    labels = fcluster(
        linkage(squareform(distance, checks=False), method="complete"),
        t=tau,
        criterion="distance",
    )
    zero_based: npt.NDArray[np.int64] = (np.asarray(labels) - 1).astype(np.int64)
    return zero_based
