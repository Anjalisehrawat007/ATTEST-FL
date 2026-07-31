"""Redundancy discount ``rho_i``.

docs/PLAN.md §6.2:

    rho_i = (1 + sum_{j != i} sim(i,j)^gamma)^(-1)

Two implementation decisions, both approved 2026-07-30:

* ``gamma = 2`` by default. The discount's job is to catch near-duplicates —
  it is "the penalty-side analogue of latent-player attribution" (§6.2) — not
  to tax ordinary non-IID heterogeneity. Squaring suppresses moderate
  similarity (0.4^2 = 0.16) while leaving near-duplicates close to 1.
* Similarity is clamped to ``sim+ = max(sim, 0)`` **before** exponentiation.
  A negative cosine means an update points away from another client's, which
  is not redundancy; and a negative base raised to a fractional exponent is
  undefined. This is a correctness requirement, not a tuning choice.
"""

from __future__ import annotations

import numpy as np
import numpy.typing as npt

__all__ = ["DEFAULT_GAMMA", "redundancy_discount"]

DEFAULT_GAMMA = 2.0


def redundancy_discount(
    similarity: npt.NDArray[np.float64], gamma: float = DEFAULT_GAMMA
) -> npt.NDArray[np.float64]:
    """Compute the redundancy discount for every client.

    Args:
        similarity: Symmetric ``(n, n)`` cosine similarity matrix.
        gamma: Redundancy exponent; larger values narrow the penalty toward
            near-exact duplicates.

    Returns:
        Discounts in ``(0, 1]``, shape ``(n,)``. A client similar to nobody
        receives 1.0; a client identical to many receives a value approaching
        ``1/n``.

    Raises:
        ValueError: If ``similarity`` is not square or ``gamma`` is negative.
    """
    if similarity.ndim != 2 or similarity.shape[0] != similarity.shape[1]:
        raise ValueError(f"similarity must be square, got {similarity.shape}")
    if gamma < 0:
        raise ValueError(f"gamma must be non-negative, got {gamma}")

    n = similarity.shape[0]
    if n == 0:
        return np.empty(0, dtype=np.float64)

    clamped = np.clip(similarity, 0.0, None) ** gamma
    # Exclude self-similarity: the sum in §6.2 runs over j != i.
    np.fill_diagonal(clamped, 0.0)
    return 1.0 / (1.0 + clamped.sum(axis=1))
