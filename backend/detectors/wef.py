"""Weight-evolving-frequency detector.

The published idea: an honest client's parameters keep evolving as it learns,
while a free-rider that recycles, rescales or fabricates an update produces a
characteristically different evolution pattern. The signal used here is the
fraction of coordinates whose update sign flips between consecutive rounds; a
client whose flip frequency is a robust outlier against the population is
flagged.

Reimplementation from published description — see the package docstring.
"""

from __future__ import annotations

import numpy as np
import numpy.typing as npt
import torch

from backend.detectors import Detector, RoundObservation, robust_z_scores

__all__ = ["DEFAULT_Z_THRESHOLD", "WeightEvolvingFrequencyDetector"]

DEFAULT_Z_THRESHOLD = 2.5


class WeightEvolvingFrequencyDetector(Detector):
    """Flag clients whose sign-flip frequency is an outlier.

    Args:
        z_threshold: Absolute robust z-score above which a client is flagged.
    """

    def __init__(self, z_threshold: float = DEFAULT_Z_THRESHOLD) -> None:
        self._threshold = z_threshold
        self._previous_signs: torch.Tensor | None = None

    @property
    def name(self) -> str:
        """Stable identifier."""
        return "wef"

    def detect(self, observation: RoundObservation) -> npt.NDArray[np.bool_]:
        """Compare sign-flip frequency against the population.

        Args:
            observation: This round's updates.

        Returns:
            Boolean flags, shape ``(n_clients,)``. The first round of a run
            flags nobody: there is no previous round to compare against, and
            inventing a verdict from no evidence is exactly the behaviour this
            project argues against.
        """
        updates = observation.updates.detach()
        n = updates.shape[0]
        if n == 0:
            return np.empty(0, dtype=np.bool_)

        signs = torch.sign(updates)
        if self._previous_signs is None or self._previous_signs.shape != signs.shape:
            self._previous_signs = signs
            return np.zeros(n, dtype=np.bool_)

        flipped = (signs != self._previous_signs).to(torch.float64)
        frequency = flipped.mean(dim=1).numpy().astype(np.float64)
        self._previous_signs = signs

        return np.abs(robust_z_scores(frequency)) > self._threshold

    def reset(self) -> None:
        """Discard the previous round's signs."""
        self._previous_signs = None
