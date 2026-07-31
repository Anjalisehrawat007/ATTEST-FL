"""Executable protocol invariants.

CLAUDE.md §3 states these as properties that hold *always*, and is explicit
that budget balance and the cluster cap are "an invariant test, not a comment".
This module is where that requirement is discharged for the Python protocol
layer; Foundry fuzz and invariant suites repeat it against Solidity in Phase 4.

Randomised cases use seeded generators rather than a property-based framework
(decision B8), so every failure is reproducible from the seed printed in the
test name or body.
"""

from __future__ import annotations

import numpy as np
import pytest

from backend.protocol.state_machine import (
    PPM,
    BondLedger,
    ClientRound,
    EconomicParams,
    SettlementInput,
    SettlementState,
    SlashReason,
    Tier1Fault,
    compute_payouts,
)
from backend.scoring.quantize import (
    INT64_MAX,
    QUANTUM_ERROR,
    SAFE_ABS_RANGE,
    QuantizationError,
    quantize,
    roundtrip_error,
    roundtrip_error_bound,
)

PARAMS = EconomicParams(
    budget=1_000_000_000,
    bond=100_000_000,
    min_bond=10_000_000,
    slash_fraction_ppm=100_000,
    escrow_window=3,
    delay_cost_ppm=1_000,
    challenge_bond=5_000_000,
)


def random_entries(rng: np.random.Generator, n: int) -> list[SettlementInput]:
    """Random non-negative settlement inputs."""
    return [
        SettlementInput(
            client_id=i,
            u=int(rng.integers(0, 10_000_000)),
            rho=int(rng.integers(1, 1_000_000)),
            cluster_id=int(rng.integers(0, max(n // 2, 1))),
        )
        for i in range(n)
    ]


class TestBudgetBalance:
    """INVARIANT: sum of payouts never exceeds the fixed round budget."""

    def test_holds_for_equal_clients(self) -> None:
        entries = [SettlementInput(i, 1_000_000, 1_000_000, 0) for i in range(7)]
        assert sum(compute_payouts(entries, PARAMS).values()) <= PARAMS.budget

    @pytest.mark.parametrize("n_clients", [1, 2, 3, 10, 50])
    def test_holds_across_client_counts(self, n_clients: int) -> None:
        rng = np.random.default_rng(n_clients)
        entries = random_entries(rng, n_clients)
        total = sum(compute_payouts(entries, PARAMS).values())
        assert total <= PARAMS.budget

    def test_holds_across_a_seeded_random_sweep(self) -> None:
        for seed in range(300):
            rng = np.random.default_rng(seed)
            entries = random_entries(rng, int(rng.integers(1, 20)))
            total = sum(compute_payouts(entries, PARAMS).values())
            assert total <= PARAMS.budget, f"budget exceeded at seed {seed}"

    def test_holds_at_extreme_skew(self) -> None:
        entries = [
            SettlementInput(0, 1, 1, 0),
            SettlementInput(1, 10_000_000, 1_000_000, 1),
        ]
        assert sum(compute_payouts(entries, PARAMS).values()) <= PARAMS.budget

    def test_holds_at_a_zero_budget(self) -> None:
        params = EconomicParams(0, 100, 0, 0, 1, 0, 0)
        entries = [SettlementInput(i, 1_000_000, 1_000_000, 0) for i in range(3)]
        assert sum(compute_payouts(entries, params).values()) == 0

    def test_floor_division_is_what_guarantees_it(self) -> None:
        # Three clients cannot split a budget of 10 evenly; the remainder must
        # stay unallocated rather than round the total above B.
        params = EconomicParams(10, 100, 0, 0, 1, 0, 0)
        entries = [SettlementInput(i, 1_000_000, 1_000_000, 0) for i in range(3)]
        assert sum(compute_payouts(entries, params).values()) <= 10


class TestBondConservation:
    """INVARIANT: total bonds never decrease except by Tier-1 slash or lost dispute."""

    def test_settlement_of_honest_clients_leaves_bonds_untouched(self) -> None:
        ledger = BondLedger()
        for i in range(5):
            ledger.post(i, PARAMS.bond, PARAMS)
        before = ledger.total()

        for i in range(5):
            record = ClientRound(client_id=i, round_id=0)
            record.reveal()
            record.score(flagged=False, payout=1000, current_round=0)
        assert ledger.total() == before

    def test_every_decrease_has_a_recorded_reason(self) -> None:
        ledger = BondLedger()
        ledger.post(0, PARAMS.bond, PARAMS)
        before = ledger.total()

        record = ClientRound(client_id=0, round_id=0)
        record.record_tier1_fault(Tier1Fault.STALE_ROUND, ledger, PARAMS)

        assert ledger.total() < before
        assert len(ledger.slash_log) == 1
        assert ledger.slash_log[0][2] in {
            SlashReason.TIER1_FAULT,
            SlashReason.LOST_DISPUTE,
        }

    def test_decrease_equals_the_logged_slashes(self) -> None:
        ledger = BondLedger()
        for i in range(4):
            ledger.post(i, PARAMS.bond, PARAMS)
        before = ledger.total()

        for i in range(2):
            record = ClientRound(client_id=i, round_id=0)
            record.record_tier1_fault(Tier1Fault.COMMITMENT_MISMATCH, ledger, PARAMS)

        logged = sum(amount for _, amount, _ in ledger.slash_log)
        assert before - ledger.total() == logged

    def test_bonds_never_increase_through_settlement(self) -> None:
        ledger = BondLedger()
        ledger.post(0, PARAMS.bond, PARAMS)
        before = ledger.total()
        record = ClientRound(client_id=0, round_id=0)
        record.reveal()
        record.score(flagged=False, payout=PARAMS.budget, current_round=0)
        assert ledger.total() == before


class TestTier2NeverTouchesBonds:
    """INVARIANT: the paper's thesis. A statistical flag may not reach a bond."""

    def test_escrow_leaves_the_bond_untouched(self) -> None:
        ledger = BondLedger()
        ledger.post(0, PARAMS.bond, PARAMS)
        before = ledger.balance(0)

        record = ClientRound(client_id=0, round_id=0)
        record.reveal()
        record.score(flagged=True, payout=5000, current_round=0)

        assert record.state is SettlementState.ESCROW
        assert ledger.balance(0) == before

    def test_forfeiture_leaves_the_bond_untouched(self) -> None:
        ledger = BondLedger()
        ledger.post(0, PARAMS.bond, PARAMS)
        before = ledger.balance(0)

        record = ClientRound(client_id=0, round_id=0)
        record.reveal()
        record.score(flagged=True, payout=5000, current_round=0)
        forfeited = record.expire_escrow(current_round=99, params=PARAMS)

        assert forfeited == 5000
        assert ledger.balance(0) == before
        assert ledger.slash_log == []

    def test_forfeiture_takes_the_payout_and_burns_nothing(self) -> None:
        record = ClientRound(client_id=0, round_id=0)
        record.reveal()
        record.score(flagged=True, payout=777, current_round=0)
        assert record.expire_escrow(current_round=99, params=PARAMS) == 777
        assert record.payout == 0

    def test_winning_a_dispute_leaves_the_bond_untouched(self) -> None:
        ledger = BondLedger()
        ledger.post(0, PARAMS.bond, PARAMS)
        before = ledger.balance(0)

        record = ClientRound(client_id=0, round_id=0)
        record.reveal()
        record.score(flagged=True, payout=1000, current_round=0)
        record.open_dispute(current_round=1, params=PARAMS)
        record.resolve_dispute(True, ledger, PARAMS)

        assert ledger.balance(0) == before
        assert ledger.slash_log == []

    def test_score_cannot_reach_a_ledger_at_all(self) -> None:
        # Structural, not behavioural: score() takes no ledger argument, so no
        # Tier-2 path can reduce a bond even by mistake.
        import inspect

        assert "ledger" not in inspect.signature(ClientRound.score).parameters

    def test_no_tier2_slash_reason_exists(self) -> None:
        assert not any("tier2" in r.value for r in SlashReason)

    def test_flagged_client_loses_only_delay_cost(self) -> None:
        # L = c*W under ATTEST-FL, independent of the bond (N2).
        loss = PARAMS.tier2_delay_cost(PARAMS.escrow_window)
        assert loss == PARAMS.escrow_window * PARAMS.delay_cost_ppm
        assert loss != PARAMS.tier1_slash_amount


class TestQuantizationErrorBound:
    """INVARIANT: round-trip error never exceeds the documented bound.

    The bound is magnitude-dependent. Half a quantum alone is exact only in
    real arithmetic; float64 adds a relative term that becomes visible above
    roughly ``|x| ~ 1e5``.
    """

    def test_magnitude_dependent_bound_holds_over_a_wide_sweep(self) -> None:
        rng = np.random.default_rng(42)
        for value in rng.uniform(-1e6, 1e6, size=20_000):
            x = float(value)
            assert roundtrip_error(x) <= roundtrip_error_bound(x)

    def test_quantum_bound_alone_holds_within_the_operating_range(self) -> None:
        # Utilities and redundancies live far inside this range, so the simple
        # bound is the one the paper reports for them.
        rng = np.random.default_rng(11)
        for value in rng.uniform(-SAFE_ABS_RANGE, SAFE_ABS_RANGE, size=20_000):
            assert roundtrip_error(float(value)) <= QUANTUM_ERROR

    def test_quantum_bound_holds_near_zero(self) -> None:
        rng = np.random.default_rng(7)
        for value in rng.uniform(-1e-5, 1e-5, size=5000):
            assert roundtrip_error(float(value)) <= QUANTUM_ERROR

    def test_naive_bound_is_genuinely_violated_at_large_magnitude(self) -> None:
        # Regression guard for the defect this suite found: asserting the
        # quantum bound alone at large |x| is false, not merely tight.
        offender = -728691.6839285
        assert roundtrip_error(offender) > QUANTUM_ERROR
        assert roundtrip_error(offender) <= roundtrip_error_bound(offender)

    def test_bound_grows_with_magnitude(self) -> None:
        assert roundtrip_error_bound(1e6) > roundtrip_error_bound(1.0)


class TestIntegerBoundary:
    """INVARIANT: nothing crosses the boundary that Solidity could not hold."""

    def test_payouts_stay_within_int64(self) -> None:
        params = EconomicParams(INT64_MAX // 2, 100, 0, 0, 1, 0, 0)
        entries = [SettlementInput(i, 1_000_000, 1_000_000, 0) for i in range(4)]
        for payout in compute_payouts(entries, params).values():
            assert payout <= INT64_MAX

    def test_overflow_at_maximum_budget_is_caught_not_silent(self) -> None:
        # Python integers are unbounded; without an explicit check this would
        # pass here and revert on-chain.
        with pytest.raises(QuantizationError, match="outside int64"):
            EconomicParams(INT64_MAX + 1, 100, 0, 0, 1, 0, 0)

    def test_quantize_rejects_values_beyond_int64(self) -> None:
        with pytest.raises(QuantizationError):
            quantize(float(INT64_MAX))

    def test_ppm_constant_matches_the_quantization_scale(self) -> None:
        assert PPM == 1_000_000
