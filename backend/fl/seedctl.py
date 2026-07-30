"""Centralized determinism and CPU-only enforcement.

This module is the single place where device selection and seeding happen.
Nothing else in the codebase may call ``torch.manual_seed`` or choose a device.

Two invariants are enforced here, both load-bearing well beyond Phase 1:

*CPU only.* CLAUDE.md §4 and docs/PLAN.md §7 disable MPS deliberately — not for
convenience, but because MPS float behaviour differs from CPU. ADR-002 settles
Tier-2 disputes by recomputing one SGD step and comparing hashes bit-for-bit; a
non-deterministic backend makes an honest client indistinguishable from a
tampering one.

*Reproducibility.* CLAUDE.md §3 requires every experiment to be seeded and
every result row to carry ``seed``, ``config_hash`` and the git SHA.
"""

from __future__ import annotations

import os
import random

import numpy as np
import torch

__all__ = [
    "CPU",
    "assert_cpu_tensor",
    "derive_seed",
    "device",
    "make_generator",
    "seed_worker",
    "set_global_seed",
]

CPU: torch.device = torch.device("cpu")

_UINT32_MODULUS = 2**32

# Knuth LCG constants; the odd multiplier keeps seed derivation injective.
_MIXER_MULTIPLIER = 6_364_136_223_846_793_005
_MIXER_INCREMENT = 1_442_695_040_888_963_407


def device() -> torch.device:
    """Return the only device this project uses.

    Always CPU. MPS and CUDA are rejected by construction rather than by
    configuration, so no call site can opt into a non-deterministic backend.

    Returns:
        The CPU device.
    """
    return CPU


def assert_cpu_tensor(tensor: torch.Tensor, name: str = "tensor") -> None:
    """Raise if a tensor has escaped onto a non-CPU device.

    Args:
        tensor: The tensor to check.
        name: Label used in the error message.

    Raises:
        RuntimeError: If ``tensor`` is not on the CPU.
    """
    if tensor.device.type != "cpu":
        raise RuntimeError(
            f"{name} is on device '{tensor.device}'; this project is CPU-only "
            "for float determinism (CLAUDE.md §4, ADR-002)."
        )


def set_global_seed(seed: int) -> None:
    """Seed every RNG this project touches and enable deterministic kernels.

    Determinism is never traded for speed (CLAUDE.md §13: under time pressure
    cut scope, not verification).

    Args:
        seed: Non-negative base seed.

    Raises:
        ValueError: If ``seed`` is negative.
    """
    if seed < 0:
        raise ValueError(f"seed must be non-negative, got {seed}")

    # Affects child processes only; the current interpreter's hash seed is
    # already fixed. Set for the benefit of any subprocess we spawn.
    os.environ["PYTHONHASHSEED"] = str(seed)

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True)


def derive_seed(base_seed: int, *parts: int) -> int:
    """Derive a stable child seed from a base seed and integer coordinates.

    Used to seed a specific ``(round, client)`` pair so that a client's local
    training is reproducible in isolation — the property ADR-002's
    recomputation dispute depends on. Mixing is order-sensitive, so
    ``derive_seed(s, 1, 2)`` and ``derive_seed(s, 2, 1)`` differ.

    Args:
        base_seed: The run's base seed.
        *parts: Non-negative integer coordinates, e.g. round index, client id.

    Returns:
        A seed in ``[0, 2**32)``.

    Raises:
        ValueError: If ``base_seed`` or any part is negative.
    """
    if base_seed < 0:
        raise ValueError(f"base_seed must be non-negative, got {base_seed}")
    if any(part < 0 for part in parts):
        raise ValueError(f"seed parts must be non-negative, got {parts}")

    value = base_seed
    for part in parts:
        # Odd multiplier keeps the map injective modulo 2**32.
        value = (
            value * _MIXER_MULTIPLIER + part * _MIXER_INCREMENT
        ) % _UINT32_MODULUS
    return value


def make_generator(seed: int) -> torch.Generator:
    """Create a CPU ``torch.Generator`` seeded explicitly.

    An explicit generator keeps shuffling reproducible without depending on
    global RNG consumption order elsewhere in the process.

    Args:
        seed: Non-negative seed.

    Returns:
        A CPU generator seeded with ``seed``.

    Raises:
        ValueError: If ``seed`` is negative.
    """
    if seed < 0:
        raise ValueError(f"seed must be non-negative, got {seed}")
    generator = torch.Generator(device="cpu")
    generator.manual_seed(seed)
    return generator


def seed_worker(worker_id: int) -> None:
    """Seed a ``DataLoader`` worker process deterministically.

    Args:
        worker_id: Worker index supplied by ``DataLoader``.
    """
    worker_seed = (torch.initial_seed() + worker_id) % _UINT32_MODULUS
    random.seed(worker_seed)
    np.random.seed(worker_seed)
