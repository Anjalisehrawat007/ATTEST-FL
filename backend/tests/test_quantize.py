"""Tests for the fixed-point boundary (ADR-003)."""

from __future__ import annotations

import math

import numpy as np
import pytest

from backend.scoring.quantize import (
    INT64_MAX,
    INT64_MIN,
    QUANTUM_ERROR,
    SCALE,
    QuantizationError,
    assert_int64,
    dequantize,
    dequantize_many,
    quantize,
    quantize_many,
    roundtrip_error,
    roundtrip_error_bound,
)


class TestQuantize:
    def test_scale_is_one_million(self) -> None:
        assert SCALE == 1_000_000

    @pytest.mark.parametrize(
        ("value", "expected"),
        [(0.0, 0), (1.0, 1_000_000), (-1.0, -1_000_000), (0.5, 500_000)],
    )
    def test_known_values(self, value: float, expected: int) -> None:
        assert quantize(value) == expected

    def test_result_is_an_int(self) -> None:
        assert isinstance(quantize(1.234567), int)

    def test_rounds_half_away_from_zero(self) -> None:
        # Symmetry about zero: q(-x) == -q(x) exactly.
        assert quantize(0.0000005) == 1
        assert quantize(-0.0000005) == -1

    def test_is_sign_symmetric(self) -> None:
        for x in (0.1, 1.5, 3.14159, 1e-6, 12345.6789):
            assert quantize(-x) == -quantize(x)

    def test_nan_rejected(self) -> None:
        with pytest.raises(QuantizationError, match="not finite"):
            quantize(math.nan)

    @pytest.mark.parametrize("value", [math.inf, -math.inf])
    def test_infinity_rejected(self, value: float) -> None:
        with pytest.raises(QuantizationError, match="not finite"):
            quantize(value)

    def test_overflow_rejected(self) -> None:
        with pytest.raises(QuantizationError, match="outside int64"):
            quantize(1e18)

    def test_negative_overflow_rejected(self) -> None:
        with pytest.raises(QuantizationError, match="outside int64"):
            quantize(-1e18)


class TestRoundTrip:
    @pytest.mark.parametrize(
        "value", [0.0, 1.0, -1.0, 0.123456, -0.987654, 3.14159265, 1e-7, 12345.6789]
    )
    def test_error_is_within_the_documented_bound(self, value: float) -> None:
        assert roundtrip_error(value) <= roundtrip_error_bound(value)

    def test_quantum_term_is_half_a_quantum(self) -> None:
        assert pytest.approx(0.5 / SCALE) == QUANTUM_ERROR

    def test_bound_holds_across_a_seeded_sweep(self) -> None:
        # Deterministic sweep in place of property-based testing (decision B8).
        rng = np.random.default_rng(0)
        for value in rng.uniform(-1000.0, 1000.0, size=5000):
            assert roundtrip_error(float(value)) <= QUANTUM_ERROR

    def test_bound_includes_a_relative_float64_term(self) -> None:
        # Half a quantum is exact only in real arithmetic; float64 adds a term
        # proportional to |x|, which becomes decisive above ~1e5.
        assert pytest.approx(QUANTUM_ERROR) == roundtrip_error_bound(0.0)
        assert roundtrip_error_bound(1e6) > QUANTUM_ERROR

    def test_exactly_representable_values_round_trip_exactly(self) -> None:
        for units in (0, 1, -1, 999_999, -999_999):
            assert quantize(dequantize(units)) == units

    def test_dequantize_inverts_quantize_on_the_grid(self) -> None:
        assert dequantize(quantize(2.5)) == 2.5


class TestInt64Boundary:
    def test_accepts_the_extremes(self) -> None:
        assert assert_int64(INT64_MAX) == INT64_MAX
        assert assert_int64(INT64_MIN) == INT64_MIN

    @pytest.mark.parametrize("value", [INT64_MAX + 1, INT64_MIN - 1])
    def test_rejects_just_outside(self, value: int) -> None:
        # Python ints are unbounded; Solidity's are not. Without this check a
        # Python test would pass where the contract reverts (risk R1).
        with pytest.raises(QuantizationError, match="outside int64"):
            assert_int64(value)

    def test_error_names_the_offending_value(self) -> None:
        with pytest.raises(QuantizationError, match="budget"):
            assert_int64(INT64_MAX + 1, "budget")

    def test_int64_bounds_are_correct(self) -> None:
        assert INT64_MAX == 2**63 - 1
        assert INT64_MIN == -(2**63)


class TestVectorised:
    def test_quantize_many_preserves_order(self) -> None:
        assert quantize_many(np.array([1.0, 2.0, 3.0])) == [
            1_000_000,
            2_000_000,
            3_000_000,
        ]

    def test_empty_input(self) -> None:
        assert quantize_many(np.empty(0)) == []

    def test_round_trip_many(self) -> None:
        values = np.array([0.5, -0.25, 1.75])
        assert np.allclose(dequantize_many(quantize_many(values)), values)

    def test_error_identifies_the_offending_element(self) -> None:
        with pytest.raises(QuantizationError, match=r"values\[1\]"):
            quantize_many(np.array([1.0, math.nan, 3.0]))
