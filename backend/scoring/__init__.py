"""Off-chain scorer: leave-one-out utility, clustering, redundancy discount.

This package is the component ADR-001 exists to justify. It computes the triple
``(u_i, rho_i, clusterId_i)`` that docs/PLAN.md §6.1 phase 6 posts on-chain
alongside ``inputSetHash``, and that §6.2 feeds into the settlement rule

    pi_i = B * rho_i * u_i / sum_j rho_j * u_j

Nothing here touches the chain and nothing here settles. Scoring is off-chain
by design; the system is **auditable, not trustless** (docs/PLAN.md §3).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import numpy as np
import torch
from torch import nn

from backend.detectors import Detector, RoundObservation
from backend.scoring.cluster import (
    DEFAULT_PROJECTION_DIM,
    agglomerative_clusters,
    cosine_similarity_matrix,
    projection_error,
    random_projection,
    random_projection_matrix,
)
from backend.scoring.loo import leave_one_out_utilities
from backend.scoring.redundancy import DEFAULT_GAMMA, redundancy_discount

if TYPE_CHECKING:
    import numpy.typing as npt

__all__ = ["ClientRoundScore", "RoundScoring", "Scorer", "flatten_state"]

# Cosine-distance threshold for clustering, calibrated against the honest
# baseline on 2026-07-31 (decision A7) rather than guessed.
#
# Measured maximum off-diagonal similarity over 12 rounds, MNIST/LeNet-5,
# 10 clients, seed 0:
#     alpha = 0.05  -> 0.9188  (tau ceiling 0.0812)
#     alpha = 0.5   -> 0.8043  (tau ceiling 0.1957)
#     alpha = 100   -> 0.9549  (tau ceiling 0.0451)  <- binding constraint
#
# All-honest clients must remain singletons, so tau must stay below 0.0451.
# 0.04 leaves ~10% margin. An initial guess of 0.10 was measurably wrong: it
# would have merged honest clients at alpha = 100 and voided the cluster cap.
# Exact duplicates sit at distance 0 and merge under any positive tau, so the
# duplicate check is the lower bound and this ceiling the upper one.
DEFAULT_CLUSTER_TAU = 0.04


@dataclass(frozen=True)
class ClientRoundScore:
    """Everything the scorer produces about one client in one round.

    Attributes:
        client_id: Zero-based client index.
        n_samples: Size of the client's shard.
        u_loss: Leave-one-out utility measured on validation loss — the
            **primary** utility metric. Positive means removing this client
            makes the global model worse, i.e. the client is valuable.
        u_acc: Leave-one-out utility measured on validation accuracy.
            Supplementary record only.
        rho: Redundancy discount in ``(0, 1]``.
        cluster_id: Cluster assignment from complete-linkage agglomeration.
        flags: Detector name to flag. Every client here is honest, so a ``True``
            entry is by construction a **false** flag.
    """

    client_id: int
    n_samples: int
    u_loss: float
    u_acc: float
    rho: float
    cluster_id: int
    flags: dict[str, bool]


@dataclass(frozen=True)
class RoundScoring:
    """Scorer output for one round.

    Attributes:
        scores: Per-client scores in client order.
        val_loss: Validation loss of the full aggregate.
        val_accuracy: Validation accuracy of the full aggregate.
        n_clusters: Number of distinct clusters detected.
        projection_max_error: Largest absolute deviation between projected and
            exact cosine similarity, over off-diagonal pairs.
        projection_mean_error: Mean absolute deviation, same support.
        max_similarity: Largest off-diagonal cosine similarity this round. The
            statistic tau is calibrated against: on an all-honest population
            every client must stay a singleton, which requires
            ``tau < 1 - max_similarity``.
    """

    scores: tuple[ClientRoundScore, ...]
    val_loss: float
    val_accuracy: float
    n_clusters: int
    projection_max_error: float
    projection_mean_error: float
    max_similarity: float


def flatten_state(
    state: dict[str, torch.Tensor], keys: tuple[str, ...]
) -> torch.Tensor:
    """Flatten the floating-point entries of a state dict into one vector.

    Keys are consumed in the caller-supplied order so that flattening is
    deterministic and comparable across clients and rounds.

    Args:
        state: A model state dict.
        keys: Ordered floating-point keys to include.

    Returns:
        A 1-D float32 tensor.
    """
    return torch.cat([state[key].reshape(-1).to(torch.float32) for key in keys])


@dataclass
class Scorer:
    """Computes ``(u_i, rho_i, clusterId_i, flag_i)`` for each round.

    Args:
        model: Scratch model instance, mutated in place during leave-one-out
            evaluation. Never the caller's live model.
        val_x: Validation images, carved from the training split (decision A4).
        val_y: Validation labels.
        detectors: Detectors to run. Each is reset by :meth:`reset`.
        seed: Run seed; fixes the projection matrix for the whole run.
        gamma: Redundancy exponent.
        cluster_tau: Cosine-distance threshold for complete-linkage clustering.
        projection_dim: Random-projection output dimension.
        eval_batch_size: Batch size for validation evaluation.
    """

    model: nn.Module
    val_x: torch.Tensor
    val_y: torch.Tensor
    detectors: list[Detector]
    seed: int
    gamma: float = DEFAULT_GAMMA
    cluster_tau: float = DEFAULT_CLUSTER_TAU
    projection_dim: int = DEFAULT_PROJECTION_DIM
    eval_batch_size: int = 512
    _projection: npt.NDArray[np.float64] | None = field(default=None, init=False)
    _float_keys: tuple[str, ...] | None = field(default=None, init=False)

    def reset(self) -> None:
        """Reset all detectors and cached run state."""
        for detector in self.detectors:
            detector.reset()
        self._projection = None
        self._float_keys = None

    def score_round(
        self,
        client_states: list[dict[str, torch.Tensor]],
        sample_counts: list[int],
        global_state: dict[str, torch.Tensor],
        round_idx: int,
    ) -> RoundScoring:
        """Score every client for one round.

        Args:
            client_states: Post-training state dict per client.
            sample_counts: Shard size per client.
            global_state: Global state at the *start* of the round, against
                which updates are differenced.
            round_idx: Zero-based round index.

        Returns:
            The round's scoring output.
        """
        updates = self._updates(client_states, global_state)
        exact_similarity = cosine_similarity_matrix(updates)

        projected = random_projection(updates, self._projection_matrix(updates))
        projected_similarity = cosine_similarity_matrix(projected)
        max_error, mean_error = projection_error(
            exact_similarity, projected_similarity
        )

        rho = redundancy_discount(exact_similarity, self.gamma)
        clusters = agglomerative_clusters(exact_similarity, self.cluster_tau)

        observation = RoundObservation(
            updates=updates,
            sample_counts=tuple(sample_counts),
            round_idx=round_idx,
        )
        flags = {d.name: d.detect(observation) for d in self.detectors}

        utilities = leave_one_out_utilities(
            model=self.model,
            client_states=client_states,
            sample_counts=sample_counts,
            val_x=self.val_x,
            val_y=self.val_y,
            batch_size=self.eval_batch_size,
        )

        scores = tuple(
            ClientRoundScore(
                client_id=i,
                n_samples=sample_counts[i],
                u_loss=utilities.u_loss[i],
                u_acc=utilities.u_acc[i],
                rho=float(rho[i]),
                cluster_id=int(clusters[i]),
                flags={name: bool(values[i]) for name, values in flags.items()},
            )
            for i in range(len(client_states))
        )

        n = exact_similarity.shape[0]
        off_diagonal = ~np.eye(n, dtype=bool)
        max_similarity = (
            float(exact_similarity[off_diagonal].max()) if n > 1 else 0.0
        )

        return RoundScoring(
            scores=scores,
            val_loss=utilities.full_loss,
            val_accuracy=utilities.full_accuracy,
            n_clusters=int(np.unique(clusters).size),
            projection_max_error=max_error,
            projection_mean_error=mean_error,
            max_similarity=max_similarity,
        )

    def _updates(
        self,
        client_states: list[dict[str, torch.Tensor]],
        global_state: dict[str, torch.Tensor],
    ) -> torch.Tensor:
        """Stack per-client update vectors ``Delta_i`` into an ``(n, d)`` matrix."""
        if self._float_keys is None:
            self._float_keys = tuple(
                key
                for key in global_state
                if global_state[key].is_floating_point()
            )
        base = flatten_state(global_state, self._float_keys)
        return torch.stack(
            [flatten_state(state, self._float_keys) - base for state in client_states]
        )

    def _projection_matrix(self, updates: torch.Tensor) -> npt.NDArray[np.float64]:
        """Build the projection matrix once per run and cache it."""
        if self._projection is None:
            self._projection = random_projection_matrix(
                n_features=int(updates.shape[1]),
                n_components=self.projection_dim,
                seed=self.seed,
            )
        return self._projection
