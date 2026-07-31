"""Individual-rationality predicate (docs/PLAN.md §2, N2).

Executable form of the IR constraint only. The proposition, its assumptions and
its proof obligations are stated in ``docs/IR-PROPOSITION.md``; the
interpretation and significance of the result belong to the paper, which Claude
does not write (CLAUDE.md §1, decision B1).

An honest client participates iff

    E[pi_i] - c_train - Pr[false flag] * L >= 0

The mechanism enters only through ``L``:

* **Threshold slashing:** ``L = sigma * b`` — a fraction of the posted bond,
  unrecoverable.
* **ATTEST-FL:** ``L = c * W`` — the opportunity cost of a ``W``-round
  settlement delay, fully recoverable by winning a dispute, and independent of
  the bond.

All quantities are fixed-point integers (ADR-003); no float enters this module.
No economic parameter has a default (decision B2), so every evaluation is
explicitly parameterised and reportable as such.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum

from backend.protocol import ProtocolError
from backend.protocol.state_machine import PPM, EconomicParams

__all__ = [
    "IRAssessment",
    "Mechanism",
    "ir_margin",
    "loss_on_false_flag",
    "satisfies_ir",
]


class Mechanism(Enum):
    """The two settlement mechanisms compared by N2."""

    THRESHOLD_SLASHING = "threshold_slashing"
    ATTEST_FL = "attest_fl"


@dataclass(frozen=True)
class IRAssessment:
    """Result of evaluating the IR constraint for one client.

    Attributes:
        mechanism: Which mechanism was evaluated.
        expected_payout: ``E[pi_i]``, fixed-point.
        training_cost: ``c_train``, fixed-point.
        false_flag_rate_ppm: ``Pr[false flag]`` in parts per million.
        loss_on_flag: ``L`` under this mechanism, fixed-point.
        margin: Left-hand side of the constraint; non-negative means the client
            participates.
        satisfied: Whether the constraint holds.
    """

    mechanism: Mechanism
    expected_payout: int
    training_cost: int
    false_flag_rate_ppm: int
    loss_on_flag: int
    margin: int
    satisfied: bool


def loss_on_false_flag(mechanism: Mechanism, params: EconomicParams) -> int:
    """Return ``L``, the loss an honest client suffers when falsely flagged.

    Args:
        mechanism: The mechanism in force.
        params: Economic parameters.

    Returns:
        ``sigma * b`` under threshold slashing; ``c * W`` under ATTEST-FL.

    Raises:
        ProtocolError: If the mechanism is unknown.
    """
    if mechanism is Mechanism.THRESHOLD_SLASHING:
        return params.tier1_slash_amount
    if mechanism is Mechanism.ATTEST_FL:
        return params.tier2_delay_cost(params.escrow_window)
    raise ProtocolError(f"unknown mechanism {mechanism!r}")


def ir_margin(
    expected_payout: int,
    training_cost: int,
    false_flag_rate_ppm: int,
    mechanism: Mechanism,
    params: EconomicParams,
) -> int:
    """Evaluate ``E[pi_i] - c_train - Pr[false flag] * L``.

    Args:
        expected_payout: ``E[pi_i]``, fixed-point, non-negative.
        training_cost: ``c_train``, fixed-point, non-negative.
        false_flag_rate_ppm: ``Pr[false flag]`` in ppm, within ``[0, 1e6]``.
        mechanism: The mechanism in force.
        params: Economic parameters.

    Returns:
        The margin. Non-negative means the client participates.

    Raises:
        ProtocolError: If any argument is outside its permitted range.
    """
    if expected_payout < 0:
        raise ProtocolError(
            f"expected_payout must be non-negative, got {expected_payout}"
        )
    if training_cost < 0:
        raise ProtocolError(
            f"training_cost must be non-negative, got {training_cost}"
        )
    if not 0 <= false_flag_rate_ppm <= PPM:
        raise ProtocolError(
            f"false_flag_rate_ppm must be in [0, {PPM}], got {false_flag_rate_ppm}"
        )

    loss = loss_on_false_flag(mechanism, params)
    expected_loss = false_flag_rate_ppm * loss // PPM
    return expected_payout - training_cost - expected_loss


def satisfies_ir(
    expected_payout: int,
    training_cost: int,
    false_flag_rate_ppm: int,
    mechanism: Mechanism,
    params: EconomicParams,
) -> IRAssessment:
    """Evaluate the IR constraint and report every term.

    Every input is returned alongside the verdict so that a result can never be
    quoted without the parameters that produced it (CLAUDE.md §14).

    Args:
        expected_payout: ``E[pi_i]``, fixed-point.
        training_cost: ``c_train``, fixed-point.
        false_flag_rate_ppm: ``Pr[false flag]`` in ppm.
        mechanism: The mechanism in force.
        params: Economic parameters.

    Returns:
        The full assessment.
    """
    margin = ir_margin(
        expected_payout, training_cost, false_flag_rate_ppm, mechanism, params
    )
    return IRAssessment(
        mechanism=mechanism,
        expected_payout=expected_payout,
        training_cost=training_cost,
        false_flag_rate_ppm=false_flag_rate_ppm,
        loss_on_flag=loss_on_false_flag(mechanism, params),
        margin=margin,
        satisfied=margin >= 0,
    )
