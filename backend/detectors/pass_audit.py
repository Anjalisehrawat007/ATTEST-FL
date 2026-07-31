"""PASS-style parameter audit.

The published approach audits statistical properties of a submitted update
rather than its direction: a fabricated or rescaled update tends to have an
anomalous magnitude or dispersion relative to the population. This
implementation combines two robust signals — the L2 norm of the update and its
coordinate-wise standard deviation — and flags a client when either is a robust
outlier.

Reimplementation from published description — see the package docstring.
"""

from __future__ import annotations

import numpy as np
import numpy.typing as npt
import torch

from backend.detectors import Detector, RoundObservation, robust_z_scores

__all__ = ["DEFAULT_Z_THRESHOLD", "PassAuditDetector"]

DEFAULT_Z_THRESHOLD = 2.5


class PassAuditDetector(Detector):
    """Flag clients whose update magnitude or dispersion is an outlier.

    Args:
        z_threshold: Absolute robust z-score above which a client is flagged.
    """

    def __init__(self, z_threshold: float = DEFAULT_Z_THRESHOLD) -> None:
        self._threshold = z_threshold

    @property
    def name(self) -> str:
        """Stable identifier."""
        return "pass_audit"

    def detect(self, observation: RoundObservation) -> npt.NDArray[np.bool_]:
        """Audit update norm and dispersion against the population.

        Args:
            observation: This round's updates.

        Returns:
            Boolean flags, shape ``(n_clients,)``.
        """
        updates = observation.updates.detach().to(torch.float64)
        n = updates.shape[0]
        if n == 0:
            return np.empty(0, dtype=np.bool_)
        if n < 3:
            # Two points have no meaningful notion of an outlier: the MAD is
            # their half-separation and both sit exactly on it.
            return np.zeros(n, dtype=np.bool_)

        norms = torch.linalg.norm(updates, dim=1).numpy().astype(np.float64)
        dispersion = updates.std(dim=1, unbiased=False).numpy().astype(np.float64)

        outlying_norm = np.abs(robust_z_scores(norms)) > self._threshold
        outlying_dispersion = np.abs(robust_z_scores(dispersion)) > self._threshold
        return outlying_norm | outlying_dispersion

    def reset(self) -> None:
        """No accumulated state to discard."""
        return None
