"""Statistical misbehaviour detectors — the Tier-2 signal.

Every detector here produces a **statistically inferred** verdict. Under
docs/PLAN.md §2 (N2) such a verdict may route a payout to escrow but must
**never** slash a bond. Nothing in this package is attributable evidence, and
no caller may treat a flag as proof.

**Provenance, stated plainly.** These are reimplementations written from the
published descriptions of FoolsGold, cosine-threshold auditing, weight-evolving
-frequency detection and PASS-style parameter auditing (docs/PLAN.md §3). They
are **not** the original authors' code, and no claim is made that they
reproduce the authors' reported numbers. Any paper text describing them as
baselines must say so — this is tracked in SUMMARY.md as a known risk.

The shared :class:`Detector` protocol lives here rather than in a separate
``base.py`` because docs/PLAN.md §10 enumerates exactly four detector modules
(decision A9).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol, runtime_checkable

import numpy as np
import numpy.typing as npt
import torch

__all__ = ["Detector", "RoundObservation", "robust_z_scores"]

_MAD_TO_SIGMA = 1.4826
# Consistency constant for the mean absolute deviation under normality:
# E|X - mu| = sigma * sqrt(2/pi), so sigma = meanAD / 0.7979.
_MEAN_AD_TO_SIGMA = 1.2533
_MAD_TOLERANCE = 1e-12


@dataclass(frozen=True)
class RoundObservation:
    """What every detector sees at the end of a round.

    Attributes:
        updates: Client update vectors ``Delta_i``, shape ``(n, d)``.
        sample_counts: Shard size per client, aligned with ``updates``.
        round_idx: Zero-based round index.
    """

    updates: torch.Tensor
    sample_counts: tuple[int, ...]
    round_idx: int

    @property
    def n_clients(self) -> int:
        """Number of clients in this round."""
        return int(self.updates.shape[0])


@runtime_checkable
class Detector(Protocol):
    """A statistical detector over per-round client updates.

    Detectors are stateful: FoolsGold accumulates update history and the
    weight-evolving-frequency detector compares against the previous round.
    :meth:`reset` must restore a detector to its pre-run state so that runs are
    independent and reproducible.
    """

    @property
    def name(self) -> str:
        """Stable identifier used in result rows and figures."""
        ...

    def detect(self, observation: RoundObservation) -> npt.NDArray[np.bool_]:
        """Flag clients for this round.

        Args:
            observation: This round's updates and shard sizes.

        Returns:
            Boolean array of length ``n_clients``; ``True`` means flagged.
        """
        ...

    def reset(self) -> None:
        """Discard all accumulated state."""
        ...


def robust_z_scores(values: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
    """Median/MAD robust z-scores, with a mean-deviation fallback.

    The median absolute deviation is preferred over the standard deviation
    because a single extreme client would otherwise inflate the scale and mask
    itself.

    **MAD alone is not sufficient.** When a majority of observations are
    identical the MAD collapses to zero, and a naive implementation then scores
    every client zero — going blind in exactly the case with one unambiguous
    outlier (``[1, 1, 1, 1, 50]`` has MAD 0). The mean absolute deviation is
    used as a fallback scale, with the standard ``1/0.7979`` consistency
    constant for the normal distribution. Only when *all* values coincide, and
    there is genuinely no outlier to find, are zeros returned.

    Args:
        values: Observations, shape ``(n,)``.

    Returns:
        Robust z-scores, shape ``(n,)``.
    """
    if values.size == 0:
        return np.empty(0, dtype=np.float64)

    median = np.median(values)
    deviations = np.abs(values - median)

    scale = _MAD_TO_SIGMA * np.median(deviations)
    if scale < _MAD_TOLERANCE:
        scale = _MEAN_AD_TO_SIGMA * deviations.mean()
    if scale < _MAD_TOLERANCE:
        # Every observation is identical: no dispersion, hence no outliers.
        return np.zeros_like(values)

    scores: npt.NDArray[np.float64] = (values - median) / scale
    return scores
