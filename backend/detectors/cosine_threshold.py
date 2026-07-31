"""Cosine-threshold detector.

The simplest statistical audit in the family and the one that most directly
embodies the failure docs/PLAN.md §2 (N1) predicts: it flags whatever diverges
from the aggregate. A specialist client holding rare classes diverges from the
mean precisely *because* its data is not redundant, so this detector's error
mode should be aligned with client value rather than orthogonal to it.

Reimplementation from published description — see the package docstring.
"""

from __future__ import annotations

import numpy as np
import numpy.typing as npt
import torch

from backend.detectors import Detector, RoundObservation

__all__ = ["DEFAULT_SIMILARITY_FLOOR", "CosineThresholdDetector"]

DEFAULT_SIMILARITY_FLOOR = 0.5

_ZERO_NORM_TOLERANCE = 1e-12


class CosineThresholdDetector(Detector):
    """Flag clients whose update is insufficiently aligned with the mean.

    Args:
        similarity_floor: Flag when cosine similarity to the mean update falls
            below this value.
    """

    def __init__(self, similarity_floor: float = DEFAULT_SIMILARITY_FLOOR) -> None:
        self._floor = similarity_floor

    @property
    def name(self) -> str:
        """Stable identifier."""
        return "cosine_threshold"

    def detect(self, observation: RoundObservation) -> npt.NDArray[np.bool_]:
        """Flag clients below the similarity floor.

        Args:
            observation: This round's updates.

        Returns:
            Boolean flags, shape ``(n_clients,)``.
        """
        updates = observation.updates.detach().to(torch.float64)
        n = updates.shape[0]
        if n == 0:
            return np.empty(0, dtype=np.bool_)

        mean_update = updates.mean(dim=0)
        mean_norm = float(torch.linalg.norm(mean_update))
        if mean_norm < _ZERO_NORM_TOLERANCE:
            # No aggregate direction exists; there is nothing to diverge from.
            return np.zeros(n, dtype=np.bool_)

        norms = torch.linalg.norm(updates, dim=1)
        similarity = np.zeros(n, dtype=np.float64)
        nonzero = (norms > _ZERO_NORM_TOLERANCE).numpy()
        if nonzero.any():
            dots = (updates @ mean_update).numpy()
            similarity[nonzero] = dots[nonzero] / (
                norms.numpy()[nonzero] * mean_norm
            )

        return similarity < self._floor

    def reset(self) -> None:
        """No accumulated state to discard."""
        return None
