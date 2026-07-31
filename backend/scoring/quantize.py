"""Fixed-point boundary: ``int64`` scaled by ``1e6`` (ADR-003).

docs/PLAN.md §6.4 fixes the convention and names the failure mode it exists to
prevent: Solidity has no floating-point type, and passing floats is the single
most common source of *silent* settlement drift in this class of system. Silent
is the operative word — the drift raises no error, it just changes who gets
paid.

Two rules, both enforced here rather than by convention:

* Quantization happens in **Python, before** the chain boundary. Nothing
  downstream of this module sees a float.
* Python's integers are unbounded; Solidity's are not. Every value crossing the
  boundary is range-checked against ``int64``, so a Python test cannot pass
  where the contract would revert (risk R1).

Rounding is **half away from zero**, chosen for symmetry about zero so that
``q(-x) == -q(x)`` exactly. Banker's rounding would break that symmetry and
make negative utilities behave differently from positive ones.
"""

from __future__ import annotations

import math

import numpy as np
import numpy.typing as npt

__all__ = [
    "FLOAT64_EPS",
    "INT64_MAX",
    "INT64_MIN",
    "MAX_ROUNDTRIP_ERROR",
    "QUANTUM_ERROR",
    "SAFE_ABS_RANGE",
    "SCALE",
    "QuantizationError",
    "assert_int64",
    "dequantize",
    "dequantize_many",
    "quantize",
    "quantize_many",
    "roundtrip_error",
    "roundtrip_error_bound",
]

SCALE = 1_000_000
INT64_MIN = -(2**63)
INT64_MAX = 2**63 - 1

#: Half a quantum — the round-trip error bound in **exact** arithmetic.
#: This is *not* a valid absolute bound in float64; see
#: :func:`roundtrip_error_bound`.
QUANTUM_ERROR = 0.5 / SCALE

#: Machine epsilon for float64 (2**-52).
FLOAT64_EPS = 2.0**-52

#: Retained name for the quantum term. Prefer :func:`roundtrip_error_bound`,
#: which is the bound that actually holds for a given magnitude.
MAX_ROUNDTRIP_ERROR = QUANTUM_ERROR

#: Largest ``|x|`` for which :data:`QUANTUM_ERROR` alone is a valid bound at
#: the resolution the project reports. Measured, not assumed — see
#: ``test_quantize.py``.
SAFE_ABS_RANGE = 1.0e4


def roundtrip_error_bound(x: float) -> float:
    """Worst-case round-trip error for a value of this magnitude.

    Quantization itself contributes at most half a quantum. Float64 arithmetic
    contributes a *relative* term: both ``x * SCALE`` and ``value / SCALE`` are
    rounded to the nearest representable double, and that error grows with
    ``|x|``. At ``|x| ~ 7e5`` the measured error already exceeds half a quantum
    (5.00004e-07 against 5e-07), so the naive bound is not merely loose — it is
    false.

        |q^-1(q(x)) - x|  <=  0.5/SCALE + |x| * eps

    docs/PLAN.md §6.4 folds this into the reported ``epsilon``; reporting the
    quantum term alone would understate it for large magnitudes.

    Args:
        x: The value in question.

    Returns:
        The bound applicable at ``|x|``.
    """
    return QUANTUM_ERROR + abs(x) * FLOAT64_EPS


class QuantizationError(ValueError):
    """Raised when a value cannot cross the fixed-point boundary safely."""


def assert_int64(value: int, name: str = "value") -> int:
    """Range-check an integer against Solidity's ``int64``.

    Args:
        value: The integer to check.
        name: Label used in the error message.

    Returns:
        ``value`` unchanged.

    Raises:
        QuantizationError: If ``value`` is outside ``int64``.
    """
    if not INT64_MIN <= value <= INT64_MAX:
        raise QuantizationError(
            f"{name}={value} is outside int64 [{INT64_MIN}, {INT64_MAX}]; "
            "Solidity would revert here"
        )
    return value


def quantize(x: float, name: str = "value") -> int:
    """Convert a float to ``int64`` scaled by :data:`SCALE`.

    Args:
        x: The value to quantize. Must be finite.
        name: Label used in error messages.

    Returns:
        ``round(x * SCALE)`` with halves rounded away from zero.

    Raises:
        QuantizationError: If ``x`` is NaN or infinite, or the result exceeds
            ``int64``.
    """
    if not math.isfinite(x):
        raise QuantizationError(f"{name}={x} is not finite; cannot quantize")

    scaled = x * SCALE
    # Half away from zero, so that q(-x) == -q(x) exactly.
    quantized = math.floor(scaled + 0.5) if scaled >= 0 else math.ceil(scaled - 0.5)
    return assert_int64(int(quantized), name)


def dequantize(value: int) -> float:
    """Convert a fixed-point integer back to a float.

    Args:
        value: Fixed-point integer.

    Returns:
        ``value / SCALE``.
    """
    return value / SCALE


def quantize_many(
    values: npt.NDArray[np.float64], name: str = "values"
) -> list[int]:
    """Quantize an array elementwise.

    Args:
        values: Finite values.
        name: Label used in error messages.

    Returns:
        Fixed-point integers in input order.

    Raises:
        QuantizationError: If any element is non-finite or out of range.
    """
    return [quantize(float(v), f"{name}[{i}]") for i, v in enumerate(values)]


def dequantize_many(values: list[int]) -> npt.NDArray[np.float64]:
    """Dequantize a list elementwise.

    Args:
        values: Fixed-point integers.

    Returns:
        Float array in input order.
    """
    return np.array([dequantize(v) for v in values], dtype=np.float64)


def roundtrip_error(x: float) -> float:
    """Absolute error introduced by one quantize/dequantize round trip.

    Args:
        x: The original value.

    Returns:
        ``abs(dequantize(quantize(x)) - x)``.

    Raises:
        QuantizationError: If ``x`` cannot be quantized.
    """
    return abs(dequantize(quantize(x)) - x)
