"""Tests for the settlement/escrow/dispute state machine."""

from __future__ import annotations

import numpy as np
import pytest

from backend.protocol import ProtocolError
from backend.protocol.state_machine import (
    PPM,
    BondLedger,
    ClientRound,
    ClusterInput,
    EconomicParams,
    SettlementInput,
    SettlementState,
    SlashReason,
    Tier1Fault,
    compute_capped_payouts,
    compute_payouts,
)

# No defaults exist in EconomicParams by design (decision B2); tests must state
# their parameters explicitly, exactly as any reported result must.
PARAMS = EconomicParams(
    budget=1_000_000_000,
    bond=100_000_000,
    min_bond=10_000_000,
    slash_fraction_ppm=100_000,  # sigma = 10%
    escrow_window=3,
    delay_cost_ppm=1_000,
    challenge_bond=5_000_000,
)


def fresh_ledger(n_clients: int = 3) -> BondLedger:
    """A ledger with bonds posted for the first ``n_clients`` clients."""
    ledger = BondLedger()
    for client_id in range(n_clients):
        ledger.post(client_id, PARAMS.bond, PARAMS)
    return ledger


def revealed(client_id: int = 0, round_id: int = 0) -> ClientRound:
    """A client round advanced to REVEALED."""
    record = ClientRound(client_id=client_id, round_id=round_id)
    record.reveal()
    return record


class TestEconomicParams:
    def test_every_field_is_required(self) -> None:
        with pytest.raises(TypeError):
            EconomicParams()  # type: ignore[call-arg]

    def test_tier1_slash_amount_is_sigma_times_bond(self) -> None:
        assert PARAMS.tier1_slash_amount == 100_000_000 * 100_000 // PPM

    def test_tier2_delay_cost_scales_with_rounds(self) -> None:
        assert PARAMS.tier2_delay_cost(3) == 3 * PARAMS.delay_cost_ppm

    def test_tier2_delay_cost_is_independent_of_bond(self) -> None:
        bigger = EconomicParams(
            budget=PARAMS.budget,
            bond=PARAMS.bond * 1000,
            min_bond=PARAMS.min_bond,
            slash_fraction_ppm=PARAMS.slash_fraction_ppm,
            escrow_window=PARAMS.escrow_window,
            delay_cost_ppm=PARAMS.delay_cost_ppm,
            challenge_bond=PARAMS.challenge_bond,
        )
        assert bigger.tier2_delay_cost(3) == PARAMS.tier2_delay_cost(3)

    @pytest.mark.parametrize("sigma", [-1, PPM + 1])
    def test_invalid_slash_fraction_rejected(self, sigma: int) -> None:
        with pytest.raises(ProtocolError, match="slash_fraction_ppm"):
            EconomicParams(1, 1, 0, sigma, 1, 1, 1)

    def test_negative_budget_rejected(self) -> None:
        with pytest.raises(ProtocolError, match="budget"):
            EconomicParams(-1, 1, 0, 0, 1, 1, 1)

    def test_negative_escrow_window_rejected(self) -> None:
        with pytest.raises(ProtocolError, match="escrow_window"):
            EconomicParams(1, 1, 0, 0, -1, 1, 1)

    def test_negative_rounds_rejected_in_delay_cost(self) -> None:
        with pytest.raises(ProtocolError, match="rounds"):
            PARAMS.tier2_delay_cost(-1)


class TestLegalTransitions:
    def test_happy_path_to_paid(self) -> None:
        record = revealed()
        record.score(flagged=False, payout=1000, current_round=0)
        assert record.state is SettlementState.PAID

    def test_flagged_path_to_escrow(self) -> None:
        record = revealed()
        record.score(flagged=True, payout=1000, current_round=0)
        assert record.state is SettlementState.ESCROW

    def test_dispute_won_releases_to_paid(self) -> None:
        ledger = fresh_ledger()
        record = revealed()
        record.score(flagged=True, payout=1000, current_round=0)
        record.open_dispute(current_round=1, params=PARAMS)
        assert record.resolve_dispute(True, ledger, PARAMS) == 0
        assert record.state is SettlementState.PAID

    def test_dispute_lost_slashes(self) -> None:
        ledger = fresh_ledger()
        record = revealed()
        record.score(flagged=True, payout=1000, current_round=0)
        record.open_dispute(current_round=1, params=PARAMS)
        assert record.resolve_dispute(False, ledger, PARAMS) > 0
        assert record.state is SettlementState.SLASHED

    def test_undisputed_escrow_forfeits_the_payout(self) -> None:
        record = revealed()
        record.score(flagged=True, payout=1000, current_round=0)
        forfeited = record.expire_escrow(current_round=10, params=PARAMS)
        assert forfeited == 1000
        assert record.state is SettlementState.FORFEITED

    @pytest.mark.parametrize("fault", list(Tier1Fault))
    def test_every_tier1_fault_slashes(self, fault: Tier1Fault) -> None:
        ledger = fresh_ledger()
        record = ClientRound(client_id=0, round_id=0)
        assert record.record_tier1_fault(fault, ledger, PARAMS) > 0
        assert record.state is SettlementState.SLASHED
        assert record.tier1_fault is fault


class TestIllegalTransitions:
    def test_double_reveal_rejected(self) -> None:
        record = revealed()
        with pytest.raises(ProtocolError, match="illegal transition"):
            record.reveal()

    def test_scoring_before_reveal_rejected(self) -> None:
        record = ClientRound(client_id=0, round_id=0)
        with pytest.raises(ProtocolError, match="illegal transition"):
            record.score(flagged=False, payout=1, current_round=0)

    def test_dispute_without_escrow_rejected(self) -> None:
        record = revealed()
        record.score(flagged=False, payout=1, current_round=0)
        with pytest.raises(ProtocolError, match="illegal transition"):
            record.open_dispute(current_round=1, params=PARAMS)

    def test_resolving_without_a_dispute_rejected(self) -> None:
        ledger = fresh_ledger()
        record = revealed()
        record.score(flagged=True, payout=1, current_round=0)
        with pytest.raises(ProtocolError, match="illegal transition"):
            record.resolve_dispute(True, ledger, PARAMS)

    def test_scoring_after_terminal_state_rejected(self) -> None:
        record = revealed()
        record.score(flagged=False, payout=1, current_round=0)
        with pytest.raises(ProtocolError, match="illegal transition"):
            record.score(flagged=False, payout=1, current_round=0)

    def test_negative_payout_rejected(self) -> None:
        record = revealed()
        with pytest.raises(ProtocolError, match="payout must be non-negative"):
            record.score(flagged=False, payout=-1, current_round=0)

    def test_tier1_fault_after_settlement_rejected(self) -> None:
        ledger = fresh_ledger()
        record = revealed()
        record.score(flagged=False, payout=1, current_round=0)
        with pytest.raises(ProtocolError, match="illegal transition"):
            record.record_tier1_fault(Tier1Fault.STALE_ROUND, ledger, PARAMS)


class TestBondLedger:
    def test_posting_below_the_floor_is_rejected(self) -> None:
        ledger = BondLedger()
        with pytest.raises(ProtocolError, match="below the floor"):
            ledger.post(0, PARAMS.min_bond - 1, PARAMS)

    def test_posting_exactly_the_floor_is_allowed(self) -> None:
        ledger = BondLedger()
        ledger.post(0, PARAMS.min_bond, PARAMS)
        assert ledger.balance(0) == PARAMS.min_bond

    def test_double_posting_rejected(self) -> None:
        ledger = fresh_ledger(1)
        with pytest.raises(ProtocolError, match="already posted"):
            ledger.post(0, PARAMS.bond, PARAMS)

    def test_balance_of_unknown_client_rejected(self) -> None:
        with pytest.raises(ProtocolError, match="no posted bond"):
            BondLedger().balance(99)

    def test_slash_is_capped_at_the_remaining_bond(self) -> None:
        ledger = fresh_ledger(1)
        taken = ledger.slash(0, PARAMS.bond * 10, SlashReason.TIER1_FAULT)
        assert taken == PARAMS.bond
        assert ledger.balance(0) == 0

    def test_negative_slash_rejected(self) -> None:
        ledger = fresh_ledger(1)
        with pytest.raises(ProtocolError, match="non-negative"):
            ledger.slash(0, -1, SlashReason.TIER1_FAULT)

    def test_slash_log_records_the_reason(self) -> None:
        ledger = fresh_ledger(1)
        ledger.slash(0, 5, SlashReason.LOST_DISPUTE)
        assert ledger.slash_log == [(0, 5, SlashReason.LOST_DISPUTE)]

    def test_only_two_slash_reasons_exist(self) -> None:
        # There is deliberately no Tier-2 reason: the type system is what
        # prevents a statistical verdict from reaching a bond.
        assert {r.value for r in SlashReason} == {"tier1_fault", "lost_dispute"}


class TestEscrowWindow:
    def test_dispute_inside_the_window_is_allowed(self) -> None:
        record = revealed()
        record.score(flagged=True, payout=1, current_round=0)
        record.open_dispute(current_round=PARAMS.escrow_window, params=PARAMS)
        assert record.state is SettlementState.DISPUTED

    def test_dispute_after_expiry_rejected(self) -> None:
        record = revealed()
        record.score(flagged=True, payout=1, current_round=0)
        with pytest.raises(ProtocolError, match="expired"):
            record.open_dispute(
                current_round=PARAMS.escrow_window + 1, params=PARAMS
            )

    def test_dispute_opened_twice_rejected(self) -> None:
        ledger = fresh_ledger()
        record = revealed()
        record.score(flagged=True, payout=1, current_round=0)
        record.open_dispute(current_round=1, params=PARAMS)
        record.resolve_dispute(True, ledger, PARAMS)
        with pytest.raises(ProtocolError, match="illegal transition"):
            record.open_dispute(current_round=2, params=PARAMS)

    def test_expiring_before_the_window_closes_rejected(self) -> None:
        record = revealed()
        record.score(flagged=True, payout=1, current_round=0)
        with pytest.raises(ProtocolError, match="has not expired"):
            record.expire_escrow(current_round=1, params=PARAMS)

    def test_zero_window_expires_immediately(self) -> None:
        params = EconomicParams(
            budget=1000,
            bond=100,
            min_bond=0,
            slash_fraction_ppm=0,
            escrow_window=0,
            delay_cost_ppm=0,
            challenge_bond=0,
        )
        record = revealed()
        record.score(flagged=True, payout=50, current_round=0)
        assert record.expire_escrow(current_round=1, params=params) == 50


class TestComputePayouts:
    def test_equal_inputs_split_the_budget_equally(self) -> None:
        entries = [SettlementInput(i, 1_000_000, 1_000_000, i) for i in range(4)]
        payouts = compute_payouts(entries, PARAMS)
        assert len(set(payouts.values())) == 1
        assert sum(payouts.values()) <= PARAMS.budget

    def test_payout_is_proportional_to_rho_times_u(self) -> None:
        entries = [
            SettlementInput(0, 1_000_000, 1_000_000, 0),
            SettlementInput(1, 3_000_000, 1_000_000, 1),
        ]
        payouts = compute_payouts(entries, PARAMS)
        assert payouts[1] == pytest.approx(3 * payouts[0], rel=1e-6)

    def test_zero_utility_client_receives_nothing(self) -> None:
        entries = [
            SettlementInput(0, 0, 1_000_000, 0),
            SettlementInput(1, 1_000_000, 1_000_000, 1),
        ]
        assert compute_payouts(entries, PARAMS)[0] == 0

    def test_empty_input_gives_empty_payouts(self) -> None:
        assert compute_payouts([], PARAMS) == {}

    def test_single_client_receives_the_whole_budget(self) -> None:
        entries = [SettlementInput(0, 1_000_000, 1_000_000, 0)]
        assert compute_payouts(entries, PARAMS)[0] == PARAMS.budget

    def test_negative_utility_is_rejected_not_clamped(self) -> None:
        # Decision B3: clamping would silently redistribute other clients'
        # payouts; the rule is undefined here and must say so.
        entries = [
            SettlementInput(0, -1, 1_000_000, 0),
            SettlementInput(1, 1_000_000, 1_000_000, 1),
        ]
        with pytest.raises(ProtocolError, match="negative utility"):
            compute_payouts(entries, PARAMS)

    def test_negative_redundancy_rejected(self) -> None:
        entries = [SettlementInput(0, 1_000_000, -1, 0)]
        with pytest.raises(ProtocolError, match="negative redundancy"):
            compute_payouts(entries, PARAMS)

    def test_zero_denominator_rejected(self) -> None:
        entries = [SettlementInput(i, 0, 1_000_000, i) for i in range(3)]
        with pytest.raises(ProtocolError, match="divides by it"):
            compute_payouts(entries, PARAMS)


class TestComputeCappedPayouts:
    """The D5 cluster cap (C1 resolution, 2026-07-31)."""

    def _clusters(self, **scores: int) -> list[ClusterInput]:
        return [ClusterInput(int(k[1:]), v) for k, v in scores.items()]

    def test_singleton_cap_equals_raw_payout(self) -> None:
        # D5's defining consistency property: for |C| = 1 the merged player is
        # the player, so pi(C) == pi^_i exactly and the cap cannot bind.
        entries = [SettlementInput(i, 1_000_000, 1_000_000, i) for i in range(3)]
        clusters = [ClusterInput(i, 1_000_000 * 1_000_000) for i in range(3)]
        result = compute_capped_payouts(entries, clusters, PARAMS)
        for i in range(3):
            assert result.caps[i] == result.raw[i]
            assert result.payouts[i] == result.raw[i]
        assert result.residual == 0

    def test_generous_cap_does_not_bind(self) -> None:
        entries = [
            SettlementInput(0, 1_000_000, 1_000_000, 0),
            SettlementInput(1, 1_000_000, 1_000_000, 0),
        ]
        clusters = [ClusterInput(0, 10_000_000 * 1_000_000)]
        result = compute_capped_payouts(entries, clusters, PARAMS)
        assert result.payouts == result.raw
        assert result.residual == 0

    def test_tight_cap_binds_and_scales_members(self) -> None:
        entries = [
            SettlementInput(0, 1_000_000, 1_000_000, 0),
            SettlementInput(1, 1_000_000, 1_000_000, 0),
        ]
        clusters = [ClusterInput(0, 500_000 * 1_000_000)]
        result = compute_capped_payouts(entries, clusters, PARAMS)
        assert sum(result.payouts.values()) <= result.caps[0]
        assert result.payouts[0] < result.raw[0]
        assert result.payouts[0] == result.payouts[1]

    def test_capping_never_increases_a_payout(self) -> None:
        # Assumption A3: the residual is not redistributed within the round.
        entries = [
            SettlementInput(0, 1_000_000, 1_000_000, 0),
            SettlementInput(1, 1_000_000, 1_000_000, 0),
            SettlementInput(2, 1_000_000, 1_000_000, 1),
        ]
        clusters = [
            ClusterInput(0, 100_000 * 1_000_000),
            ClusterInput(1, 1_000_000 * 1_000_000),
        ]
        result = compute_capped_payouts(entries, clusters, PARAMS)
        for i in range(3):
            assert result.payouts[i] <= result.raw[i]
        assert result.residual > 0

    def test_budget_balance_survives_capping(self) -> None:
        entries = [SettlementInput(i, 1_000_000, 1_000_000, 0) for i in range(5)]
        clusters = [ClusterInput(0, 1_000_000 * 1_000_000)]
        result = compute_capped_payouts(entries, clusters, PARAMS)
        assert sum(result.payouts.values()) <= PARAMS.budget

    def test_cluster_cap_holds_across_a_seeded_sweep(self) -> None:
        rng = np.random.default_rng(0)
        for seed in range(200):
            n = int(rng.integers(1, 8))
            n_clusters = int(rng.integers(1, n + 1))
            entries = [
                SettlementInput(
                    i,
                    int(rng.integers(0, 5_000_000)),
                    int(rng.integers(1, 1_000_000)),
                    i % n_clusters,
                )
                for i in range(n)
            ]
            if sum(e.u * e.rho for e in entries) == 0:
                continue
            clusters = [
                ClusterInput(c, int(rng.integers(0, 6_000_000_000_000)))
                for c in range(n_clusters)
            ]
            result = compute_capped_payouts(entries, clusters, PARAMS)

            assert sum(result.payouts.values()) <= PARAMS.budget, f"seed {seed}"
            for c in range(n_clusters):
                members = sum(
                    result.payouts[e.client_id] for e in entries if e.cluster_id == c
                )
                assert members <= result.caps[c], f"cap violated at seed {seed}"

    def test_negative_cluster_score_rejected(self) -> None:
        entries = [SettlementInput(0, 1_000_000, 1_000_000, 0)]
        with pytest.raises(ProtocolError, match="negative merged score"):
            compute_capped_payouts(entries, [ClusterInput(0, -1)], PARAMS)

    def test_missing_cluster_score_rejected(self) -> None:
        entries = [
            SettlementInput(0, 1_000_000, 1_000_000, 0),
            SettlementInput(1, 1_000_000, 1_000_000, 1),
        ]
        with pytest.raises(ProtocolError, match="no cluster score posted"):
            compute_capped_payouts(entries, [ClusterInput(0, 1)], PARAMS)

    def test_score_for_empty_cluster_rejected(self) -> None:
        entries = [SettlementInput(0, 1_000_000, 1_000_000, 0)]
        clusters = [ClusterInput(0, 1_000_000 * 1_000_000), ClusterInput(7, 1)]
        with pytest.raises(ProtocolError, match="empty cluster"):
            compute_capped_payouts(entries, clusters, PARAMS)

    def test_duplicate_cluster_score_rejected(self) -> None:
        entries = [SettlementInput(0, 1_000_000, 1_000_000, 0)]
        clusters = [ClusterInput(0, 1), ClusterInput(0, 2)]
        with pytest.raises(ProtocolError, match="duplicate cluster score"):
            compute_capped_payouts(entries, clusters, PARAMS)

    def test_negative_utility_still_rejected(self) -> None:
        entries = [
            SettlementInput(0, -1, 1_000_000, 0),
            SettlementInput(1, 1_000_000, 1_000_000, 0),
        ]
        with pytest.raises(ProtocolError, match="negative utility"):
            compute_capped_payouts(entries, [ClusterInput(0, 1)], PARAMS)

    def test_empty_entries_give_empty_result(self) -> None:
        result = compute_capped_payouts([], [], PARAMS)
        assert result.payouts == {}
        assert result.residual == 0
