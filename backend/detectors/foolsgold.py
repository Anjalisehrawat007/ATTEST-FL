"""FoolsGold-style reputation detector.

FoolsGold targets Sybil groups: colluding identities submit mutually similar
updates, so a client whose *cumulative history* is highly similar to another's
is down-weighted. The published procedure computes pairwise cosine similarity
over accumulated histories, applies a pardoning step so that one client's high
similarity does not unfairly penalise an otherwise dissimilar peer, then maps
the result through a logit to a weight in ``[0, 1]``.

Reimplementation from published description — see the package docstring.

Note the mechanism this detector shares with the N1 hypothesis: similarity to
*other clients* drives the verdict. In a non-IID federation the clients whose
data overlaps least are the specialists, and they are also the most valuable.
"""

from __future__ import annotations

import numpy as np
import numpy.typing as npt
import torch

from backend.detectors import Detector, RoundObservation
from backend.scoring.cluster import cosine_similarity_matrix

__all__ = ["DEFAULT_WEIGHT_FLOOR", "FoolsGoldDetector"]

DEFAULT_WEIGHT_FLOOR = 0.5

_EPSILON = 1e-12
_LOGIT_CENTRE = 0.5
_MAX_WEIGHT = 0.99


class FoolsGoldDetector(Detector):
    """Flag clients whose cumulative update history resembles a peer's.

    Args:
        weight_floor: Flag when the derived FoolsGold weight falls below this.
    """

    def __init__(self, weight_floor: float = DEFAULT_WEIGHT_FLOOR) -> None:
        self._floor = weight_floor
        self._history: torch.Tensor | None = None

    @property
    def name(self) -> str:
        """Stable identifier."""
        return "foolsgold"

    def detect(self, observation: RoundObservation) -> npt.NDArray[np.bool_]:
        """Accumulate history and flag low-weight clients.

        Args:
            observation: This round's updates.

        Returns:
            Boolean flags, shape ``(n_clients,)``.
        """
        updates = observation.updates.detach().to(torch.float64)
        n = updates.shape[0]
        if n == 0:
            return np.empty(0, dtype=np.bool_)

        self._accumulate(updates)
        assert self._history is not None  # established by _accumulate

        if n == 1:
            # A lone client has no peer to resemble.
            return np.zeros(1, dtype=np.bool_)

        similarity = cosine_similarity_matrix(self._history)
        np.fill_diagonal(similarity, -np.inf)

        max_similarity = similarity.max(axis=1)
        pardoned = self._pardon(similarity, max_similarity)
        weights = self._to_weights(pardoned.max(axis=1))
        return weights < self._floor

    def reset(self) -> None:
        """Discard accumulated history."""
        self._history = None

    def _accumulate(self, updates: torch.Tensor) -> None:
        """Add this round's updates to the running history."""
        if self._history is None or self._history.shape != updates.shape:
            self._history = updates.clone()
        else:
            self._history = self._history + updates

    @staticmethod
    def _pardon(
        similarity: npt.NDArray[np.float64],
        max_similarity: npt.NDArray[np.float64],
    ) -> npt.NDArray[np.float64]:
        """Rescale so a low-similarity client is not penalised by a peer.

        If client ``i`` is globally less similar than client ``j``, the pair's
        similarity is scaled down in proportion — the published pardoning step.
        """
        n = similarity.shape[0]
        scaled = similarity.copy()
        for i in range(n):
            for j in range(n):
                if i == j:
                    continue
                if max_similarity[i] < max_similarity[j]:
                    denominator = max_similarity[j]
                    if abs(denominator) > _EPSILON:
                        scaled[i, j] *= max_similarity[i] / denominator
        return scaled

    @staticmethod
    def _to_weights(
        peak_similarity: npt.NDArray[np.float64],
    ) -> npt.NDArray[np.float64]:
        """Map peak similarity to a FoolsGold weight in ``[0, 1]``."""
        weights = 1.0 - peak_similarity
        np.clip(weights, 0.0, 1.0, out=weights)

        largest = weights.max()
        if largest > _EPSILON:
            weights = weights / largest
        weights[weights >= 1.0] = _MAX_WEIGHT

        # Logit rescaling, with the published centring constant.
        safe = np.clip(weights, _EPSILON, 1.0 - _EPSILON)
        weights = np.log(safe / (1.0 - safe)) + _LOGIT_CENTRE
        weights[~np.isfinite(weights)] = 1.0
        return np.clip(weights, 0.0, 1.0)
