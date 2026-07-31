"""Recomputation fraud proof (ADR-002, docs/PLAN.md §6.1 phase 9).

A Tier-2 flag is a suspicion, not evidence. This module is what converts it
into evidence *or* clears it: the flagged client reveals ``seed_i``, any party
replays a bounded prefix of its SGD, and the resulting hash is compared to the
commitment. One hash comparison decides the dispute.

ADR-002 records why this is recomputation rather than a zero-knowledge proof:
ZK proof-of-training is infeasible on 8 GB with no GPU, whereas a recomputation
fraud proof buys attributability for the price of one hash.

**Bit-for-bit reproducibility is a precondition, not a nicety.** If replay were
non-deterministic, an honest client would be indistinguishable from a tampering
one and the mechanism would slash at random. That is why CLAUDE.md §4 disables
MPS and why :mod:`backend.fl.seedctl` is the sole owner of device selection.

The replay loop below **mirrors** :func:`backend.fl.simulator.local_train`
exactly — same optimizer, same criterion, same generator, same permutation,
same batch slicing. A regression test asserts the two agree bit-for-bit over a
full local epoch; if that test ever fails, the dispute mechanism is unsound and
no amount of contract correctness can rescue it.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn

from backend.fl import seedctl
from backend.fl.simulator import SimConfig
from backend.protocol import ProtocolError
from backend.protocol.commitments import hash_tensor

__all__ = ["DisputeOutcome", "RecomputationResult", "recompute_prefix", "resolve"]


@dataclass(frozen=True)
class RecomputationResult:
    """Outcome of replaying a bounded prefix of a client's local training.

    Attributes:
        state: Model state after the replayed steps.
        checkpoint_hash: Hash of the flattened state, comparable to a
            commitment's ``checkpoint_hash``.
        steps_executed: How many optimizer steps actually ran.
        sampled_indices: The sample indices consumed, in order — what a
            disputant discloses alongside the seed.
    """

    state: dict[str, torch.Tensor]
    checkpoint_hash: bytes
    steps_executed: int
    sampled_indices: tuple[int, ...]


@dataclass(frozen=True)
class DisputeOutcome:
    """Verdict of a recomputation dispute.

    Attributes:
        matches: Whether the recomputed hash equals the committed one.
        recomputed_hash: What replay produced.
        committed_hash: What the client committed to.
        steps_executed: Steps replayed.
    """

    matches: bool
    recomputed_hash: bytes
    committed_hash: bytes
    steps_executed: int


def _float_keys(state: dict[str, torch.Tensor]) -> tuple[str, ...]:
    """Floating-point keys in state-dict order, for deterministic flattening."""
    return tuple(k for k, v in state.items() if v.is_floating_point())


def _flatten(state: dict[str, torch.Tensor]) -> torch.Tensor:
    """Flatten a state dict deterministically into one vector."""
    keys = _float_keys(state)
    return torch.cat([state[k].reshape(-1).to(torch.float32) for k in keys])


def recompute_prefix(
    model: nn.Module,
    global_state: dict[str, torch.Tensor],
    features: torch.Tensor,
    labels: torch.Tensor,
    indices: torch.Tensor,
    config: SimConfig,
    seed: int,
    n_steps: int | None = 1,
) -> RecomputationResult:
    """Replay the first ``n_steps`` optimizer steps of a client's local training.

    Mirrors :func:`backend.fl.simulator.local_train` exactly. Any divergence
    between the two is a defect in this function, not a licence to slash.

    Args:
        model: Scratch model instance, mutated in place.
        global_state: Global parameters at the start of the round.
        features: Shared training images.
        labels: Shared training labels.
        indices: The client's sample indices.
        config: The run configuration used originally.
        seed: The client's disclosed ``seed_i`` for this round.
        n_steps: Steps to replay; ``None`` replays the full local training.

    Returns:
        The replay result, including the checkpoint hash.

    Raises:
        ProtocolError: If ``n_steps`` is non-positive, or the client's shard is
            empty so there is nothing to replay.
    """
    if n_steps is not None and n_steps <= 0:
        raise ProtocolError(f"n_steps must be positive or None, got {n_steps}")
    if indices.numel() == 0:
        raise ProtocolError(
            "cannot recompute a client with an empty shard: it performed no "
            "optimizer steps, so there is nothing to prove"
        )

    model.load_state_dict(global_state)
    model.train()
    optimizer = torch.optim.SGD(
        model.parameters(), lr=config.learning_rate, momentum=config.momentum
    )
    criterion = nn.CrossEntropyLoss()
    generator = seedctl.make_generator(seed)

    consumed: list[int] = []
    steps = 0
    stop = False

    for _ in range(config.local_epochs):
        if stop:
            break
        permutation = torch.randperm(indices.numel(), generator=generator)
        shuffled = indices[permutation]
        for start in range(0, shuffled.numel(), config.batch_size):
            batch_indices = shuffled[start : start + config.batch_size]
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(features[batch_indices]), labels[batch_indices])
            loss.backward()
            optimizer.step()

            consumed.extend(int(i) for i in batch_indices)
            steps += 1
            if n_steps is not None and steps >= n_steps:
                stop = True
                break

    state = {k: v.detach().clone() for k, v in model.state_dict().items()}
    return RecomputationResult(
        state=state,
        checkpoint_hash=hash_tensor(_flatten(state)),
        steps_executed=steps,
        sampled_indices=tuple(consumed),
    )


def resolve(
    result: RecomputationResult, committed_checkpoint_hash: bytes
) -> DisputeOutcome:
    """Compare a replay against the client's commitment.

    Args:
        result: What replay produced.
        committed_checkpoint_hash: What the client committed to.

    Returns:
        The verdict. A match releases the escrow in full; a mismatch is
        attributable and is the only statistical-origin path that may reach a
        bond.
    """
    return DisputeOutcome(
        matches=result.checkpoint_hash == committed_checkpoint_hash,
        recomputed_hash=result.checkpoint_hash,
        committed_hash=committed_checkpoint_hash,
        steps_executed=result.steps_executed,
    )
