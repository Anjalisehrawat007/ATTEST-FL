"""Model architectures for the FL simulation.

Two architectures, per docs/PLAN.md §12 Phase 1: LeNet-5 and a 2-convolution
CNN. Both are deliberately small — docs/PLAN.md §7 fixes LeNet-5 at roughly
61.7K parameters precisely because the hardware envelope is a CPU-only
MacBook Air M2 with a 2 GB peak-RSS ceiling (CLAUDE.md §4).
"""

from __future__ import annotations

import torch
from torch import nn

__all__ = ["LeNet5", "SimpleCNN", "build_model", "count_parameters"]

_NUM_CLASSES = 10
_INPUT_CHANNELS = 1


class LeNet5(nn.Module):
    """LeNet-5 adapted to 1x28x28 inputs.

    Padding of 2 on the first convolution restores the 32x32 receptive field
    the original architecture assumes, so the classic channel and unit counts
    carry over unchanged. Parameter count is 61,706 — the ~61.7K figure quoted
    in docs/PLAN.md §7.

    Args:
        num_classes: Number of output logits.
    """

    def __init__(self, num_classes: int = _NUM_CLASSES) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(_INPUT_CHANNELS, 6, kernel_size=5, padding=2)
        self.conv2 = nn.Conv2d(6, 16, kernel_size=5)
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)
        self.fc1 = nn.Linear(16 * 5 * 5, 120)
        self.fc2 = nn.Linear(120, 84)
        self.fc3 = nn.Linear(84, num_classes)
        self.activation = nn.ReLU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Compute class logits.

        Args:
            x: Input batch of shape ``(batch, 1, 28, 28)``.

        Returns:
            Logits of shape ``(batch, num_classes)``.
        """
        x = self.pool(self.activation(self.conv1(x)))
        x = self.pool(self.activation(self.conv2(x)))
        x = torch.flatten(x, start_dim=1)
        x = self.activation(self.fc1(x))
        x = self.activation(self.fc2(x))
        # nn.Module.__call__ is untyped; bind explicitly so strict mypy holds.
        logits: torch.Tensor = self.fc3(x)
        return logits


class SimpleCNN(nn.Module):
    """Two-convolution CNN over 1x28x28 inputs.

    A second architecture lets later phases check that findings are not an
    artefact of one model. Kept small for the same hardware reason as
    :class:`LeNet5`.

    Args:
        num_classes: Number of output logits.
    """

    def __init__(self, num_classes: int = _NUM_CLASSES) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(_INPUT_CHANNELS, 16, kernel_size=5, padding=2)
        self.conv2 = nn.Conv2d(16, 32, kernel_size=5, padding=2)
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)
        self.fc1 = nn.Linear(32 * 7 * 7, 64)
        self.fc2 = nn.Linear(64, num_classes)
        self.activation = nn.ReLU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Compute class logits.

        Args:
            x: Input batch of shape ``(batch, 1, 28, 28)``.

        Returns:
            Logits of shape ``(batch, num_classes)``.
        """
        x = self.pool(self.activation(self.conv1(x)))
        x = self.pool(self.activation(self.conv2(x)))
        x = torch.flatten(x, start_dim=1)
        x = self.activation(self.fc1(x))
        logits: torch.Tensor = self.fc2(x)
        return logits


_REGISTRY: dict[str, type[nn.Module]] = {
    "lenet5": LeNet5,
    "simplecnn": SimpleCNN,
}


def build_model(name: str, num_classes: int = _NUM_CLASSES) -> nn.Module:
    """Instantiate an architecture by name.

    Args:
        name: Architecture key, one of ``"lenet5"`` or ``"simplecnn"``.
        num_classes: Number of output logits.

    Returns:
        An un-trained model on the CPU.

    Raises:
        ValueError: If ``name`` is not a known architecture.
    """
    key = name.lower()
    if key not in _REGISTRY:
        known = ", ".join(sorted(_REGISTRY))
        raise ValueError(f"unknown model '{name}'; known architectures: {known}")
    return _REGISTRY[key](num_classes=num_classes)


def count_parameters(model: nn.Module) -> int:
    """Count trainable parameters.

    Args:
        model: The model to inspect.

    Returns:
        Total number of elements across trainable parameters.
    """
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
