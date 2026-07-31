"""Tests for the individual-rationality predicate (docs/IR-PROPOSITION.md)."""

from __future__ import annotations

import pytest

from backend.protocol import ProtocolError
from backend.protocol.ir import (
    Mechanism,
    ir_margin,
    loss_on_false_flag,
    satisfies_ir,
)
from backend.protocol.state_machine import PPM, EconomicParams

# Explicit parameters, no defaults (decision B2). sigma*b = 10,000,000 while
# c*W = 3,000, so this parameter set sits in the region where Proposition 3's
# condition c*W < sigma*b holds.
PARAMS = EconomicParams(
    budget=1_000_000_000,
    bond=100_000_000,
    min_bond=10_000_000,
    slash_fraction_ppm=100_000,
    escrow_window=3,
    delay_cost_ppm=1_000,
    challenge_bond=5_000_000,
)


class TestLossOnFalseFlag:
    def test_threshold_slashing_loss_is_sigma_times_bond(self) -> None:
        assert loss_on_false_flag(Mechanism.THRESHOLD_SLASHING, PARAMS) == (
            PARAMS.tier1_slash_amount
        )

    def test_attest_loss_is_delay_cost_times_window(self) -> None:
        assert loss_on_false_flag(Mechanism.ATTEST_FL, PARAMS) == (
            PARAMS.delay_cost_ppm * PARAMS.escrow_window
        )

    def test_attest_loss_is_independent_of_the_bond(self) -> None:
        # Proposition 2: the ATTEST-FL bound does not involve b. This is the
        # structural reason IR is restored.
        huge_bond = EconomicParams(
            budget=PARAMS.budget,
            bond=PARAMS.bond * 10_000,
            min_bond=PARAMS.min_bond,
            slash_fraction_ppm=PARAMS.slash_fraction_ppm,
            escrow_window=PARAMS.escrow_window,
            delay_cost_ppm=PARAMS.delay_cost_ppm,
            challenge_bond=PARAMS.challenge_bond,
        )
        assert loss_on_false_flag(Mechanism.ATTEST_FL, huge_bond) == (
            loss_on_false_flag(Mechanism.ATTEST_FL, PARAMS)
        )

    def test_threshold_loss_scales_with_the_bond(self) -> None:
        bigger = EconomicParams(
            budget=PARAMS.budget,
            bond=PARAMS.bond * 2,
            min_bond=PARAMS.min_bond,
            slash_fraction_ppm=PARAMS.slash_fraction_ppm,
            escrow_window=PARAMS.escrow_window,
            delay_cost_ppm=PARAMS.delay_cost_ppm,
            challenge_bond=PARAMS.challenge_bond,
        )
        assert loss_on_false_flag(Mechanism.THRESHOLD_SLASHING, bigger) == (
            2 * loss_on_false_flag(Mechanism.THRESHOLD_SLASHING, PARAMS)
        )


class TestIRMargin:
    def test_zero_false_flag_rate_reduces_to_payout_minus_cost(self) -> None:
        assert (
            ir_margin(1000, 400, 0, Mechanism.ATTEST_FL, PARAMS) == 600
        )

    def test_margin_decreases_as_the_false_flag_rate_rises(self) -> None:
        low = ir_margin(10_000_000, 0, 100_000, Mechanism.THRESHOLD_SLASHING, PARAMS)
        high = ir_margin(10_000_000, 0, 500_000, Mechanism.THRESHOLD_SLASHING, PARAMS)
        assert high < low

    def test_negative_payout_rejected(self) -> None:
        with pytest.raises(ProtocolError, match="expected_payout"):
            ir_margin(-1, 0, 0, Mechanism.ATTEST_FL, PARAMS)

    def test_negative_training_cost_rejected(self) -> None:
        with pytest.raises(ProtocolError, match="training_cost"):
            ir_margin(0, -1, 0, Mechanism.ATTEST_FL, PARAMS)

    @pytest.mark.parametrize("rate", [-1, PPM + 1])
    def test_out_of_range_flag_rate_rejected(self, rate: int) -> None:
        with pytest.raises(ProtocolError, match="false_flag_rate_ppm"):
            ir_margin(0, 0, rate, Mechanism.ATTEST_FL, PARAMS)


class TestSeparation:
    """Proposition 3: ATTEST-FL admits a larger feasible region iff c*W < sigma*b."""

    def test_attest_survives_a_flag_rate_that_breaks_threshold_slashing(self) -> None:
        # docs/PLAN.md §2 cites FPR ~ 0.3 as the empirically observed regime.
        # At fpr = 0.3, threshold slashing costs 0.3 * sigma*b = 3,000,000
        # in expectation, so any payout below that breaks IR; ATTEST-FL costs
        # 0.3 * c*W = 900 and survives by three orders of magnitude.
        payout, cost, fpr = 2_000_000, 0, 300_000

        threshold = satisfies_ir(
            payout, cost, fpr, Mechanism.THRESHOLD_SLASHING, PARAMS
        )
        attest = satisfies_ir(payout, cost, fpr, Mechanism.ATTEST_FL, PARAMS)

        assert not threshold.satisfied
        assert attest.satisfied

    def test_attest_holds_even_at_certain_false_flagging(self) -> None:
        # Corollary 2.1: the ATTEST-FL condition does not involve p_i, so it
        # holds regardless of detector error rate.
        assessment = satisfies_ir(
            1_000_000, 0, PPM, Mechanism.ATTEST_FL, PARAMS
        )
        assert assessment.satisfied

    def test_threshold_fails_at_certain_false_flagging(self) -> None:
        assessment = satisfies_ir(
            1_000_000, 0, PPM, Mechanism.THRESHOLD_SLASHING, PARAMS
        )
        assert not assessment.satisfied

    def test_separation_vanishes_when_delay_cost_exceeds_the_slash(self) -> None:
        # Recorded honestly in the proposition: the comparison is a statement
        # about parameters. Reverse them and the advantage reverses too.
        reversed_params = EconomicParams(
            budget=PARAMS.budget,
            bond=PARAMS.bond,
            min_bond=PARAMS.min_bond,
            slash_fraction_ppm=1,
            escrow_window=1000,
            delay_cost_ppm=1_000_000,
            challenge_bond=PARAMS.challenge_bond,
        )
        assert loss_on_false_flag(Mechanism.ATTEST_FL, reversed_params) > (
            loss_on_false_flag(Mechanism.THRESHOLD_SLASHING, reversed_params)
        )


class TestAssessmentReporting:
    def test_reports_every_input_alongside_the_verdict(self) -> None:
        # CLAUDE.md §14: a number may never be quoted without the parameters
        # that produced it.
        assessment = satisfies_ir(
            1000, 100, 50_000, Mechanism.ATTEST_FL, PARAMS
        )
        assert assessment.expected_payout == 1000
        assert assessment.training_cost == 100
        assert assessment.false_flag_rate_ppm == 50_000
        assert assessment.mechanism is Mechanism.ATTEST_FL
        assert assessment.loss_on_flag == loss_on_false_flag(
            Mechanism.ATTEST_FL, PARAMS
        )

    def test_satisfied_matches_the_margin_sign(self) -> None:
        for payout in (0, 1_000, 10_000_000):
            assessment = satisfies_ir(
                payout, 5_000, 200_000, Mechanism.THRESHOLD_SLASHING, PARAMS
            )
            assert assessment.satisfied == (assessment.margin >= 0)

    def test_zero_margin_counts_as_participating(self) -> None:
        assessment = satisfies_ir(500, 500, 0, Mechanism.ATTEST_FL, PARAMS)
        assert assessment.margin == 0
        assert assessment.satisfied
