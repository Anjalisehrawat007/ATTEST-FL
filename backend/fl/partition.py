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
    "DatasetBundle",
    "dirichlet_partition",
    "holdout_validation",
    "label_distribution",
    "load_dataset",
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
