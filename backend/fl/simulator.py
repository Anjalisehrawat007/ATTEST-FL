"""FedAvg simulation loop.

Runs the federated round protocol's *training* half only. Commitments,
scoring, settlement and disputes belong to later phases; nothing here touches
the chain, and nothing here scores a client.

Every run is reproducible from ``(seed, config_hash, git_sha)``, which
CLAUDE.md §3 requires on every result row.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import numpy.typing as npt
import torch
from torch import nn

from backend.fl import seedctl
from backend.fl.models import build_model
from backend.fl.partition import (
    PARTITIONERS,
    DatasetBundle,
    holdout_validation,
    load_dataset,
)

if TYPE_CHECKING:
    # Imported for typing only: backend.scoring depends on this module, so a
    # runtime import here would be circular.
    from backend.scoring import RoundScoring, Scorer

__all__ = [
    "NO_COMMIT_SENTINEL",
    "RoundMetrics",
    "RunResult",
    "SimConfig",
    "evaluate",
    "federated_average",
    "git_sha",
    "local_train",
    "run_simulation",
]

NO_COMMIT_SENTINEL = "no-commits"


@dataclass(frozen=True)
class SimConfig:
    """Immutable configuration for one simulation run.

    Attributes:
        dataset: ``"mnist"`` or ``"fashion_mnist"``.
        model: ``"lenet5"`` or ``"simplecnn"``.
        n_clients: Number of federated clients.
        alpha: Dirichlet concentration for the non-IID partition.
        n_rounds: Number of federated rounds.
        seed: Base seed for the entire run.
        learning_rate: Local SGD learning rate.
        momentum: Local SGD momentum.
        batch_size: Local mini-batch size.
        local_epochs: Local epochs per client per round.
        eval_batch_size: Batch size used for evaluation.
        n_val: Validation examples carved from the **training** split for
            leave-one-out scoring (decision A4). ``0`` disables the split
            entirely, which reproduces Phase 1 behaviour exactly.
        partition: Partitioner key — ``"dirichlet"`` (Phases 1-2) or
            ``"size_balanced"`` (Phase 2B, equal shard sizes). The default
            preserves earlier behaviour exactly. ``alpha`` is **not**
            numerically comparable between the two.
    """

    dataset: str = "mnist"
    model: str = "lenet5"
    n_clients: int = 10
    alpha: float = 0.5
    n_rounds: int = 100
    seed: int = 0
    learning_rate: float = 0.01
    momentum: float = 0.9
    batch_size: int = 64
    local_epochs: int = 1
    eval_batch_size: int = 512
    n_val: int = 0
    partition: str = "dirichlet"

    def __post_init__(self) -> None:
        """Validate the configuration.

        Raises:
            ValueError: If any field is outside its permitted range.
        """
        if self.n_clients <= 0:
            raise ValueError(f"n_clients must be positive, got {self.n_clients}")
        if self.n_rounds <= 0:
            raise ValueError(f"n_rounds must be positive, got {self.n_rounds}")
        if self.alpha <= 0:
            raise ValueError(f"alpha must be positive, got {self.alpha}")
        if self.seed < 0:
            raise ValueError(f"seed must be non-negative, got {self.seed}")
        if self.batch_size <= 0:
            raise ValueError(f"batch_size must be positive, got {self.batch_size}")
        if self.local_epochs <= 0:
            raise ValueError(
                f"local_epochs must be positive, got {self.local_epochs}"
            )
        if self.n_val < 0:
            raise ValueError(f"n_val must be non-negative, got {self.n_val}")
        if self.partition not in PARTITIONERS:
            known = ", ".join(sorted(PARTITIONERS))
            raise ValueError(
                f"unknown partition '{self.partition}'; known: {known}"
            )

    @property
    def config_hash(self) -> str:
        """Stable SHA-256 over the canonical JSON form of this config.

        Returns:
            The 64-character hex digest recorded on every result row.
        """
        canonical = json.dumps(asdict(self), sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class RoundMetrics:
    """Global-model metrics observed at the end of one round.

    Attributes:
        round_idx: Zero-based round index.
        test_loss: Mean cross-entropy on the held-out test split.
        test_accuracy: Top-1 accuracy on the held-out test split, in ``[0, 1]``.
        client_losses: Mean local training loss per client, in client order.
        scoring: Scorer output for this round, or ``None`` when no scorer was
            supplied. Phase 1 runs carry ``None``.
    """

    round_idx: int
    test_loss: float
    test_accuracy: float
    client_losses: tuple[float, ...]
    scoring: RoundScoring | None = None


@dataclass
class RunResult:
    """Outcome of a complete simulation run.

    Attributes:
        config: The configuration that produced this run.
        git_sha: Repository SHA at run time, or ``NO_COMMIT_SENTINEL``.
        client_sample_counts: Number of training samples held by each client.
        rounds: Per-round metrics in round order.
        elapsed_seconds: Wall-clock duration of the run.
    """

    config: SimConfig
    git_sha: str
    client_sample_counts: tuple[int, ...]
    rounds: list[RoundMetrics] = field(default_factory=list)
    elapsed_seconds: float = 0.0

    @property
    def final_accuracy(self) -> float:
        """Test accuracy after the last round.

        Returns:
            Accuracy in ``[0, 1]``, or ``0.0`` if no round completed.
        """
        return self.rounds[-1].test_accuracy if self.rounds else 0.0


def git_sha() -> str:
    """Return the current git commit SHA.

    Returns:
        The full SHA, or :data:`NO_COMMIT_SENTINEL` when the repository has no
        commits or git is unavailable. Callers must treat the sentinel as a
        reproducibility gap, not as a valid provenance record.
    """
    try:
        completed = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            check=False,
            timeout=10,
        )
    except (OSError, subprocess.SubprocessError):
        return NO_COMMIT_SENTINEL
    if completed.returncode != 0:
        return NO_COMMIT_SENTINEL
    return completed.stdout.strip() or NO_COMMIT_SENTINEL


def local_train(
    model: nn.Module,
    global_state: dict[str, torch.Tensor],
    features: torch.Tensor,
    labels: torch.Tensor,
    indices: torch.Tensor,
    config: SimConfig,
    seed: int,
) -> tuple[dict[str, torch.Tensor], float]:
    """Train one client locally for ``config.local_epochs`` epochs.

    The model is reset to ``global_state`` first, so the caller may reuse a
    single model instance across clients — ten LeNet-5 instances would be
    wasteful under the 2 GB ceiling.

    Args:
        model: Scratch model instance, mutated in place.
        global_state: Global model parameters at the start of the round.
        features: Shared training images.
        labels: Shared training labels.
        indices: This client's sample indices into ``features``.
        config: Run configuration.
        seed: Seed for this ``(round, client)`` pair.

    Returns:
        A tuple of the client's updated state dict (detached CPU clones) and
        its mean training loss. Loss is ``0.0`` for a client with no samples.
    """
    model.load_state_dict(global_state)

    if indices.numel() == 0:
        # A legitimate outcome of a small-alpha partition, not an error.
        return {k: v.detach().clone() for k, v in model.state_dict().items()}, 0.0

    model.train()
    optimizer = torch.optim.SGD(
        model.parameters(),
        lr=config.learning_rate,
        momentum=config.momentum,
    )
    criterion = nn.CrossEntropyLoss()
    generator = seedctl.make_generator(seed)

    total_loss = 0.0
    n_batches = 0
    for _ in range(config.local_epochs):
        permutation = torch.randperm(indices.numel(), generator=generator)
        shuffled = indices[permutation]
        for start in range(0, shuffled.numel(), config.batch_size):
            batch_indices = shuffled[start : start + config.batch_size]
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(features[batch_indices]), labels[batch_indices])
            loss.backward()
            optimizer.step()
            total_loss += float(loss.item())
            n_batches += 1

    mean_loss = total_loss / n_batches if n_batches else 0.0
    return {k: v.detach().clone() for k, v in model.state_dict().items()}, mean_loss


def federated_average(
    states: list[dict[str, torch.Tensor]],
    weights: list[int],
) -> dict[str, torch.Tensor]:
    """Aggregate client states by FedAvg, weighted by sample count.

    Weighting is by ``n_i``, not uniform: a client holding ten times the data
    moves the global model ten times as much. Accumulation follows client order
    so the result is deterministic.

    Args:
        states: One state dict per client, all sharing the same keys.
        weights: Sample count per client, aligned with ``states``.

    Returns:
        The averaged state dict.

    Raises:
        ValueError: If the inputs are empty, mismatched in length, or the
            weights sum to zero.
    """
    if not states:
        raise ValueError("cannot average an empty list of client states")
    if len(states) != len(weights):
        raise ValueError(
            f"states and weights differ in length: {len(states)} vs {len(weights)}"
        )
    total_weight = sum(weights)
    if total_weight <= 0:
        raise ValueError("total sample weight must be positive")

    averaged: dict[str, torch.Tensor] = {}
    for key, reference in states[0].items():
        if not reference.is_floating_point():
            # Integer buffers (e.g. batch-count trackers) are not averaged.
            averaged[key] = reference.detach().clone()
            continue
        accumulator = torch.zeros_like(reference, dtype=torch.float32)
        for state, weight in zip(states, weights, strict=True):
            accumulator += state[key].to(torch.float32) * float(weight)
        averaged[key] = (accumulator / float(total_weight)).to(reference.dtype)
    return averaged


def evaluate(
    model: nn.Module,
    features: torch.Tensor,
    labels: torch.Tensor,
    batch_size: int,
) -> tuple[float, float]:
    """Evaluate a model on a held-out split.

    Args:
        model: Model to evaluate.
        features: Evaluation images.
        labels: Evaluation labels.
        batch_size: Evaluation batch size.

    Returns:
        A tuple of mean cross-entropy loss and top-1 accuracy in ``[0, 1]``.
    """
    model.eval()
    criterion = nn.CrossEntropyLoss(reduction="sum")
    total_loss = 0.0
    correct = 0
    n_samples = int(labels.numel())

    with torch.no_grad():
        for start in range(0, n_samples, batch_size):
            batch_x = features[start : start + batch_size]
            batch_y = labels[start : start + batch_size]
            logits = model(batch_x)
            total_loss += float(criterion(logits, batch_y).item())
            correct += int((logits.argmax(dim=1) == batch_y).sum().item())

    return total_loss / n_samples, correct / n_samples


def run_simulation(
    config: SimConfig,
    bundle: DatasetBundle,
    progress: bool = False,
    scorer: Scorer | None = None,
) -> RunResult:
    """Run a complete FedAvg simulation.

    When ``config.n_val > 0`` a validation shard is carved from the training
    split and excluded from partitioning, so no client ever trains on data used
    to score it. **This function owns that split**: if a ``scorer`` is given,
    its ``val_x``/``val_y`` are overwritten from the split computed here, which
    is what guarantees the disjointness centrally rather than trusting each
    caller to arrange it.

    Args:
        config: Run configuration.
        bundle: Loaded dataset.
        progress: Whether to print per-round progress to stdout.
        scorer: Optional scorer invoked after each round's aggregation. When
            ``None`` the behaviour is exactly Phase 1's.

    Returns:
        The run result, including per-round metrics and, when a scorer was
        supplied, per-client scores.
    """
    seedctl.set_global_seed(config.seed)
    device = seedctl.device()

    train_indices, val_indices = holdout_validation(
        bundle.n_train, config.n_val, config.seed
    )
    if scorer is not None:
        scorer.reset()
        if val_indices.size:
            scorer.val_x = bundle.train_x[torch.from_numpy(val_indices).long()]
            scorer.val_y = bundle.train_y[torch.from_numpy(val_indices).long()]

    labels_np: npt.NDArray[np.int64] = bundle.train_y.numpy().astype(np.int64)
    pool_labels = labels_np[train_indices]
    local_shards = PARTITIONERS[config.partition](
        pool_labels, config.n_clients, config.alpha, seed=config.seed
    )
    # Map shard positions back to indices into the full training tensors.
    shards = [train_indices[shard] for shard in local_shards]
    shard_tensors = [torch.from_numpy(shard).long() for shard in shards]
    sample_counts = tuple(int(shard.size) for shard in shards)

    model = build_model(config.model, num_classes=bundle.num_classes).to(device)
    global_state = {k: v.detach().clone() for k, v in model.state_dict().items()}

    result = RunResult(
        config=config,
        git_sha=git_sha(),
        client_sample_counts=sample_counts,
    )

    started = time.perf_counter()
    for round_idx in range(config.n_rounds):
        client_states: list[dict[str, torch.Tensor]] = []
        client_losses: list[float] = []

        for client_id in range(config.n_clients):
            state, loss = local_train(
                model=model,
                global_state=global_state,
                features=bundle.train_x,
                labels=bundle.train_y,
                indices=shard_tensors[client_id],
                config=config,
                seed=seedctl.derive_seed(config.seed, round_idx, client_id),
            )
            client_states.append(state)
            client_losses.append(loss)

        # Scoring happens before aggregation replaces the global state: the
        # update Delta_i is differenced against the state the round started in.
        scoring = (
            scorer.score_round(
                client_states=client_states,
                sample_counts=list(sample_counts),
                global_state=global_state,
                round_idx=round_idx,
            )
            if scorer is not None
            else None
        )

        # A client with no samples must not drag the average toward the stale
        # global state, so it receives zero weight.
        global_state = federated_average(client_states, list(sample_counts))
        model.load_state_dict(global_state)

        test_loss, test_accuracy = evaluate(
            model, bundle.test_x, bundle.test_y, config.eval_batch_size
        )
        result.rounds.append(
            RoundMetrics(
                round_idx=round_idx,
                test_loss=test_loss,
                test_accuracy=test_accuracy,
                client_losses=tuple(client_losses),
                scoring=scoring,
            )
        )
        if progress:
            print(
                f"round {round_idx + 1:>4}/{config.n_rounds}  "
                f"loss {test_loss:.4f}  acc {test_accuracy:.4f}",
                flush=True,
            )

    result.elapsed_seconds = time.perf_counter() - started
    return result


def _build_arg_parser() -> argparse.ArgumentParser:
    """Construct the command-line interface."""
    defaults = SimConfig()
    parser = argparse.ArgumentParser(
        prog="python -m backend.fl.simulator",
        description="Run one ATTEST-FL FedAvg simulation (Phase 1: no chain).",
    )
    parser.add_argument("--dataset", default=defaults.dataset)
    parser.add_argument("--model", default=defaults.model)
    parser.add_argument("--clients", type=int, default=defaults.n_clients)
    parser.add_argument("--alpha", type=float, default=defaults.alpha)
    parser.add_argument("--rounds", type=int, default=defaults.n_rounds)
    parser.add_argument("--seed", type=int, default=defaults.seed)
    parser.add_argument("--lr", type=float, default=defaults.learning_rate)
    parser.add_argument("--momentum", type=float, default=defaults.momentum)
    parser.add_argument("--batch-size", type=int, default=defaults.batch_size)
    parser.add_argument("--local-epochs", type=int, default=defaults.local_epochs)
    parser.add_argument("--data-root", type=Path, default=Path("data"))
    parser.add_argument(
        "--db",
        type=Path,
        default=None,
        help="SQLite path; when given, the run is logged to the database.",
    )
    parser.add_argument("--quiet", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> int:
    """Command-line entry point.

    Args:
        argv: Argument vector; defaults to ``sys.argv[1:]``.

    Returns:
        Process exit code.
    """
    args = _build_arg_parser().parse_args(argv)
    config = SimConfig(
        dataset=args.dataset,
        model=args.model,
        n_clients=args.clients,
        alpha=args.alpha,
        n_rounds=args.rounds,
        seed=args.seed,
        learning_rate=args.lr,
        momentum=args.momentum,
        batch_size=args.batch_size,
        local_epochs=args.local_epochs,
    )

    bundle = load_dataset(config.dataset, args.data_root)
    result = run_simulation(config, bundle, progress=not args.quiet)

    print(
        f"\nseed={config.seed} config_hash={config.config_hash} "
        f"git_sha={result.git_sha}"
    )
    print(f"client_sample_counts={result.client_sample_counts}")
    print(
        f"final_accuracy={result.final_accuracy:.4f} "
        f"elapsed_seconds={result.elapsed_seconds:.1f}"
    )

    if args.db is not None:
        from backend.db.repo import RunRepository, session_scope

        with session_scope(args.db) as session:
            RunRepository(session).save_run(result)
        print(f"logged to {args.db}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
