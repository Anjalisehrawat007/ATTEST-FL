"""Dataset loading and Dirichlet non-IID partitioning.

Per docs/PLAN.md §10 the ``fl`` package is ``{simulator, partition, models,
seedctl}``; dataset loading lives here rather than in a separate module because
loading and partitioning form one pipeline whose only consumer is the
simulator.

**Memory contract.** The dataset is materialised exactly once and clients hold
*index arrays* into that shared tensor. Copying MNIST per client would cost
roughly 1.9 GB at ten clients and breach the 2 GB peak-RSS ceiling
(CLAUDE.md §4) before a single round had run.

Non-IID partitioning is the substrate for the project's primary claim: the
Dirichlet concentration ``alpha`` controls how unusual a client's data looks,
and docs/PLAN.md §2 (N1) predicts that the most unusual clients are also the
most valuable ones.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import numpy.typing as npt
import torch
from torchvision import datasets

__all__ = [
    "DATASET_STATS",
    "PARTITIONERS",
    "DatasetBundle",
    "dirichlet_partition",
    "holdout_validation",
    "label_distribution",
    "load_dataset",
    "size_balanced_dirichlet_partition",
]

# Independent RNG stream so that carving a validation shard cannot perturb the
# Dirichlet partition draw for a given seed.
_VALIDATION_STREAM = 1_000_003

# (mean, std) per dataset, computed over the training split by the dataset
# authors and standard in the literature.
DATASET_STATS: dict[str, tuple[float, float]] = {
    "mnist": (0.1307, 0.3081),
    "fashion_mnist": (0.2860, 0.3530),
}

_LOADERS = {
    "mnist": datasets.MNIST,
    "fashion_mnist": datasets.FashionMNIST,
}

_IMAGE_SIDE = 28


@dataclass(frozen=True)
class DatasetBundle:
    """A loaded, normalised dataset held as dense CPU tensors.

    Attributes:
        name: Dataset key, e.g. ``"mnist"``.
        train_x: Training images, shape ``(n_train, 1, 28, 28)``, float32.
        train_y: Training labels, shape ``(n_train,)``, int64.
        test_x: Test images, shape ``(n_test, 1, 28, 28)``, float32.
        test_y: Test labels, shape ``(n_test,)``, int64.
    """

    name: str
    train_x: torch.Tensor
    train_y: torch.Tensor
    test_x: torch.Tensor
    test_y: torch.Tensor

    @property
    def num_classes(self) -> int:
        """Number of distinct labels in the training split."""
        return int(self.train_y.max().item()) + 1

    @property
    def n_train(self) -> int:
        """Number of training examples."""
        return int(self.train_x.shape[0])

    @property
    def n_test(self) -> int:
        """Number of test examples."""
        return int(self.test_x.shape[0])


def _normalise(raw: torch.Tensor, mean: float, std: float) -> torch.Tensor:
    """Scale uint8 images to normalised float32 with a channel dimension."""
    return ((raw.float() / 255.0 - mean) / std).unsqueeze(1)


def load_dataset(name: str, root: Path, download: bool = True) -> DatasetBundle:
    """Load and normalise a torchvision dataset.

    Args:
        name: One of ``"mnist"`` or ``"fashion_mnist"``.
        root: Directory for the raw dataset files. Gitignored.
        download: Whether to fetch the data if absent.

    Returns:
        The loaded dataset as CPU tensors.

    Raises:
        ValueError: If ``name`` is not a supported dataset.
    """
    key = name.lower()
    if key not in _LOADERS:
        known = ", ".join(sorted(_LOADERS))
        raise ValueError(f"unknown dataset '{name}'; supported: {known}")

    mean, std = DATASET_STATS[key]
    loader = _LOADERS[key]
    train = loader(root=str(root), train=True, download=download)
    test = loader(root=str(root), train=False, download=download)

    return DatasetBundle(
        name=key,
        train_x=_normalise(train.data, mean, std),
        train_y=train.targets.long(),
        test_x=_normalise(test.data, mean, std),
        test_y=test.targets.long(),
    )


def holdout_validation(
    n_train: int, n_val: int, seed: int
) -> tuple[npt.NDArray[np.int64], npt.NDArray[np.int64]]:
    """Carve a validation shard out of the **training** split.

    Decision A4: the validation shard used for leave-one-out utility comes from
    the training data, never from the test split. Reusing test data would
    contaminate the accuracy figures already recorded for Gate 1 and would make
    the reported test accuracy an optimistic estimate.

    Args:
        n_train: Size of the training split.
        n_val: Number of examples to hold out for validation.
        seed: Run seed. The draw uses an independent RNG stream, so adding a
            validation shard does not perturb the Dirichlet partition.

    Returns:
        ``(train_indices, val_indices)``, both sorted and disjoint, together
        covering ``range(n_train)``.

    Raises:
        ValueError: If sizes are negative, the seed is negative, or the
            validation shard would consume the whole training split.
    """
    if n_train <= 0:
        raise ValueError(f"n_train must be positive, got {n_train}")
    if n_val < 0:
        raise ValueError(f"n_val must be non-negative, got {n_val}")
    if seed < 0:
        raise ValueError(f"seed must be non-negative, got {seed}")
    if n_val >= n_train:
        raise ValueError(
            f"n_val ({n_val}) must leave training data behind (n_train={n_train})"
        )

    if n_val == 0:
        return np.arange(n_train, dtype=np.int64), np.empty(0, dtype=np.int64)

    rng = np.random.default_rng([seed, _VALIDATION_STREAM])
    permutation = rng.permutation(n_train)
    val_indices = np.sort(permutation[:n_val]).astype(np.int64)
    train_indices = np.sort(permutation[n_val:]).astype(np.int64)
    return train_indices, val_indices


def dirichlet_partition(
    labels: npt.NDArray[np.int64],
    n_clients: int,
    alpha: float,
    seed: int,
) -> list[npt.NDArray[np.int64]]:
    """Split sample indices across clients by a per-class Dirichlet draw.

    For each class the indices of that class are shuffled and divided between
    clients in proportions drawn from ``Dirichlet(alpha, ..., alpha)``. Small
    ``alpha`` concentrates each class on few clients (strongly non-IID); large
    ``alpha`` approaches a uniform, IID split.

    The result is a true partition: every index appears exactly once across all
    clients, and no index is dropped. A client may legitimately receive zero
    samples when ``alpha`` is small — that is a real regime, not an error, and
    callers must handle it.

    Args:
        labels: Integer class label per training sample, shape ``(n,)``.
        n_clients: Number of clients; must be positive.
        alpha: Dirichlet concentration; must be positive.
        seed: Seed for the partition RNG.

    Returns:
        One sorted index array per client, in client order.

    Raises:
        ValueError: If ``n_clients`` or ``alpha`` is non-positive, if ``seed``
            is negative, or if ``labels`` is not one-dimensional.
    """
    if n_clients <= 0:
        raise ValueError(f"n_clients must be positive, got {n_clients}")
    if alpha <= 0:
        raise ValueError(f"alpha must be positive, got {alpha}")
    if seed < 0:
        raise ValueError(f"seed must be non-negative, got {seed}")
    if labels.ndim != 1:
        raise ValueError(f"labels must be 1-D, got shape {labels.shape}")

    rng = np.random.default_rng(seed)
    per_client: list[list[npt.NDArray[np.int64]]] = [[] for _ in range(n_clients)]

    for class_label in np.unique(labels):
        class_indices = np.where(labels == class_label)[0]
        rng.shuffle(class_indices)

        proportions = rng.dirichlet(np.repeat(alpha, n_clients))
        # Cut points into the shuffled class indices. Using cumulative
        # proportions guarantees the splits tile the class exactly.
        cut_points = (np.cumsum(proportions)[:-1] * len(class_indices)).astype(int)
        for client_id, chunk in enumerate(np.split(class_indices, cut_points)):
            if chunk.size:
                per_client[client_id].append(chunk)

    return [
        np.sort(np.concatenate(chunks)).astype(np.int64)
        if chunks
        else np.empty(0, dtype=np.int64)
        for chunks in per_client
    ]


def _largest_remainder(
    raw: npt.NDArray[np.float64], total: int
) -> npt.NDArray[np.int64]:
    """Integerise a real-valued vector so it sums to exactly ``total``.

    Floors every entry, then hands the surplus to the largest fractional parts.
    Ties break by index via a stable sort, so the result is deterministic.

    Args:
        raw: Non-negative real counts.
        total: Required integer sum.

    Returns:
        Integer counts summing to exactly ``total``.
    """
    base = np.floor(raw).astype(np.int64)
    shortfall = total - int(base.sum())
    if shortfall > 0:
        order = np.argsort(-(raw - base), kind="stable")
        base[order[:shortfall]] += 1
    return base


def size_balanced_dirichlet_partition(
    labels: npt.NDArray[np.int64],
    n_clients: int,
    alpha: float,
    seed: int,
) -> list[npt.NDArray[np.int64]]:
    """Partition into **equal-sized** shards with Dirichlet-skewed label mixes.

    The standard :func:`dirichlet_partition` makes shard size and label
    specialisation two projections of one random vector: a client that wins a
    single class draw and loses the rest is simultaneously the *smallest* and
    the *most specialised*. Measured in Phase 2, that coupling gave
    ``rho(top_class_share, n_i) = -0.259`` while ``rho(n_i, u_i) = +0.60..0.88``,
    so specialisation could not be separated from data poverty.

    This partitioner inverts what is random and what is fixed:

    1. Every client receives exactly ``m = len(labels) // n_clients`` samples —
       a hard constraint, not an expectation.
    2. Each client's *composition* is drawn independently from
       ``Dirichlet(alpha)`` over classes, so ``alpha`` controls skew alone.
    3. Requested counts are made feasible against class supply by proportional
       scaling of over-subscribed classes, then residual deficits are filled
       from the classes with most remaining supply.

    Shard size therefore has zero variance and the confound is eliminated by
    construction rather than controlled for.

    **``alpha`` does not mean the same thing here as in**
    :func:`dirichlet_partition`. There it governs how a class is split across
    clients; here it governs how concentrated one client's label mix is. Small
    is still specialised and large still uniform, but values are **not
    numerically comparable between the two partitioners**.

    **Achievable skew is bounded by class supply.** If several clients draw
    near-identical one-hot targets they cannot all be satisfied, and the repair
    step smooths them. Callers should report *achieved* skew, never requested.

    Args:
        labels: Integer class label per sample, shape ``(n,)``.
        n_clients: Number of clients; must be positive.
        alpha: Dirichlet concentration over classes; must be positive.
        seed: Seed for composition draws, client ordering and pool shuffles.

    Returns:
        One sorted index array per client, each of length exactly ``m``. Note
        that ``len(labels) - n_clients * m`` samples are left unassigned when
        the pool does not divide evenly; this is the price of exact equality.

    Raises:
        ValueError: If ``n_clients`` or ``alpha`` is non-positive, ``seed`` is
            negative, ``labels`` is not one-dimensional, or there are fewer
            samples than clients.
    """
    if n_clients <= 0:
        raise ValueError(f"n_clients must be positive, got {n_clients}")
    if alpha <= 0:
        raise ValueError(f"alpha must be positive, got {alpha}")
    if seed < 0:
        raise ValueError(f"seed must be non-negative, got {seed}")
    if labels.ndim != 1:
        raise ValueError(f"labels must be 1-D, got shape {labels.shape}")
    if labels.size < n_clients:
        raise ValueError(
            f"cannot give {n_clients} clients a sample each from {labels.size}"
        )

    rng = np.random.default_rng(seed)
    per_client = labels.size // n_clients
    classes = np.unique(labels)
    n_classes = int(classes.size)

    pools = [rng.permutation(np.where(labels == k)[0]) for k in classes]
    supply = np.array([pool.size for pool in pools], dtype=np.int64)

    # Composition targets, drawn independently of any size consideration.
    targets = rng.dirichlet(np.repeat(alpha, n_classes), size=n_clients)
    requested = np.vstack(
        [_largest_remainder(row * per_client, per_client) for row in targets]
    )

    # Feasibility: scale over-subscribed classes proportionally, so no client
    # is penalised merely for being processed later.
    allocation = requested.copy()
    demand = allocation.sum(axis=0)
    oversubscribed = demand > supply
    for class_idx in np.where(oversubscribed)[0]:
        allocation[:, class_idx] = np.floor(
            allocation[:, class_idx] * (supply[class_idx] / demand[class_idx])
        ).astype(np.int64)

    remaining = supply - allocation.sum(axis=0)
    repaired = 0

    # Fill residual deficits from the most plentiful classes. Client order is
    # seeded rather than 0..n-1 so no client id is systematically favoured.
    for client_id in rng.permutation(n_clients):
        deficit = per_client - int(allocation[client_id].sum())
        repaired += max(deficit, 0)
        while deficit > 0:
            k = int(np.argmax(remaining))
            take = min(deficit, int(remaining[k]))
            allocation[client_id, k] += take
            remaining[k] -= take
            deficit -= take

    shards: list[npt.NDArray[np.int64]] = []
    cursors = np.zeros(n_classes, dtype=np.int64)
    for client_id in range(n_clients):
        picked = []
        for k in range(n_classes):
            count = int(allocation[client_id, k])
            if count:
                start = int(cursors[k])
                picked.append(pools[k][start : start + count])
                cursors[k] += count
        shards.append(
            np.sort(np.concatenate(picked)).astype(np.int64)
            if picked
            else np.empty(0, dtype=np.int64)
        )
    return shards


PARTITIONERS = {
    "dirichlet": dirichlet_partition,
    "size_balanced": size_balanced_dirichlet_partition,
}


def label_distribution(
    labels: npt.NDArray[np.int64],
    indices: npt.NDArray[np.int64],
    num_classes: int,
) -> npt.NDArray[np.int64]:
    """Count occurrences of each class within a client's shard.

    Args:
        labels: Integer class label per training sample.
        indices: The client's sample indices.
        num_classes: Total number of classes.

    Returns:
        Counts per class, shape ``(num_classes,)``.
    """
    return np.bincount(labels[indices], minlength=num_classes).astype(np.int64)
