"""Leave-one-out marginal utility ``u_i``.

docs/PLAN.md §2 (N1) defines ``u_i`` as the client's leave-one-out validation
utility. Decision A5 fixes the metric as **validation loss**, with accuracy
recorded as supplementary information only.

Utility is defined so that *larger means more valuable*:

    u_i = loss(A(S \\ {i})) - loss(A(S))

Removing a valuable client makes the aggregate worse, so its loss rises and
``u_i`` is positive. ``u_i`` may legitimately be **negative** — that is a
client whose removal *improves* the model, which is exactly the harmful-update
case docs/PLAN.md §11 requires be handled rather than clipped away.

Cost is ``n + 1`` aggregations and evaluations per round.
"""

from __future__ import annotations

import torch
from torch import nn

from backend.fl.simulator import evaluate, federated_average

__all__ = ["LeaveOneOutResult", "leave_one_out_utilities"]


class LeaveOneOutResult:
    """Per-client leave-one-out utilities under both metrics.

    Attributes:
        u_loss: Loss-based utility per client — the primary metric.
        u_acc: Accuracy-based utility per client — supplementary.
        full_loss: Validation loss of the full aggregate.
        full_accuracy: Validation accuracy of the full aggregate.
    """

    __slots__ = ("full_accuracy", "full_loss", "u_acc", "u_loss")

    def __init__(
        self,
        u_loss: tuple[float, ...],
        u_acc: tuple[float, ...],
        full_loss: float,
        full_accuracy: float,
    ) -> None:
        self.u_loss = u_loss
        self.u_acc = u_acc
        self.full_loss = full_loss
        self.full_accuracy = full_accuracy


def leave_one_out_utilities(
    model: nn.Module,
    client_states: list[dict[str, torch.Tensor]],
    sample_counts: list[int],
    val_x: torch.Tensor,
    val_y: torch.Tensor,
    batch_size: int,
) -> LeaveOneOutResult:
    """Compute each client's leave-one-out utility on the validation shard.

    A client contributing no samples has zero aggregation weight, so removing
    it cannot change the aggregate; its utility is exactly ``0.0`` and the
    evaluation is skipped.

    Args:
        model: Scratch model instance, mutated in place.
        client_states: One state dict per client.
        sample_counts: Sample count per client, aligned with ``client_states``.
        val_x: Validation images.
        val_y: Validation labels.
        batch_size: Evaluation batch size.

    Returns:
        The per-client utilities together with the full-aggregate baseline.

    Raises:
        ValueError: If inputs are empty, mismatched, or the total weight is
            zero.
    """
    if not client_states:
        raise ValueError("cannot compute utilities for an empty client set")
    if len(client_states) != len(sample_counts):
        raise ValueError(
            f"states and counts differ in length: "
            f"{len(client_states)} vs {len(sample_counts)}"
        )
    if val_y.numel() == 0:
        raise ValueError("validation shard is empty")
    if sum(sample_counts) <= 0:
        raise ValueError("total sample weight must be positive")

    model.load_state_dict(federated_average(client_states, sample_counts))
    full_loss, full_accuracy = evaluate(model, val_x, val_y, batch_size)

    n_clients = len(client_states)
    u_loss: list[float] = []
    u_acc: list[float] = []

    for held_out in range(n_clients):
        remaining_states = [
            state for i, state in enumerate(client_states) if i != held_out
        ]
        remaining_counts = [
            count for i, count in enumerate(sample_counts) if i != held_out
        ]

        # A zero-weight client cannot move the aggregate; likewise a single
        # client cannot be removed without emptying the federation.
        if sample_counts[held_out] == 0 or sum(remaining_counts) <= 0:
            u_loss.append(0.0)
            u_acc.append(0.0)
            continue

        model.load_state_dict(federated_average(remaining_states, remaining_counts))
        without_loss, without_accuracy = evaluate(model, val_x, val_y, batch_size)
        u_loss.append(without_loss - full_loss)
        u_acc.append(full_accuracy - without_accuracy)

    return LeaveOneOutResult(
        u_loss=tuple(u_loss),
        u_acc=tuple(u_acc),
        full_loss=full_loss,
        full_accuracy=full_accuracy,
    )
