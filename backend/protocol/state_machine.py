"""Settlement, escrow and dispute state machine (docs/PLAN.md §6.3).

The asymmetry encoded here is the project's thesis, so it is worth stating
before the code:

* A **Tier-1** fault is provable from public data. It slashes the bond.
* A **Tier-2** flag is a statistical inference. It moves the round's *payout*
  to escrow and **never touches the bond**. Failing to dispute within ``W``
  rounds forfeits that payout to the pool — redistributed, never burned, never
  taken from the bond.

That bounded loss ``L = c*W`` in place of ``L = sigma*b`` is the mechanical
reason individual rationality is restored (docs/PLAN.md §2, N2). A single line
that let a Tier-2 path reach the bond would invalidate the paper, so the bond
ledger refuses such calls structurally rather than by convention.

**Scope.** Phase 3 implements budget-balanced integer settlement. The
**cluster cap** (``sum_{i in C} pi_i <= pi(C)``) is deliberately *not*
implemented here: docs/PLAN.md §12 assigns it to Phase 4's ``SettleC``, and
§6.2 does not define ``pi(C)`` precisely enough to implement without inventing
a mechanism rule. Recorded in SUMMARY.md.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum

from backend.protocol import ProtocolError
from backend.scoring.quantize import assert_int64

__all__ = [
    "PPM",
    "BondLedger",
    "ClientRound",
    "ClusterInput",
    "EconomicParams",
    "SettlementInput",
    "SettlementResult",
    "SettlementState",
    "SlashReason",
    "Tier1Fault",
    "compute_capped_payouts",
    "compute_payouts",
]

#: Parts per million — the fixed-point unit for fractional parameters, so no
#: float ever reaches a settlement calculation (ADR-003).
PPM = 1_000_000


class SettlementState(Enum):
    """States of one client in one round (docs/PLAN.md §6.3)."""

    SUBMITTED = "submitted"
    REVEALED = "revealed"
    SCORED = "scored"
    PAID = "paid"
    ESCROW = "escrow"
    DISPUTED = "disputed"
    SLASHED = "slashed"
    FORFEITED = "forfeited"


class Tier1Fault(Enum):
    """Cryptographically attributable faults (docs/PLAN.md §2)."""

    COMMITMENT_MISMATCH = "T1.1"
    STALE_ROUND = "T1.2"
    DUPLICATE_COMMITMENT = "T1.3"
    SIZE_MERKLE_INCONSISTENT = "T1.4"


class SlashReason(Enum):
    """The only two grounds on which a bond may ever be reduced."""

    TIER1_FAULT = "tier1_fault"
    LOST_DISPUTE = "lost_dispute"


@dataclass(frozen=True)
class EconomicParams:
    """Economic parameters of the mechanism.

    Every field is **required**: docs/PLAN.md fixes no numeric values for these,
    and inventing defaults would smuggle an unjustified mechanism choice into
    the results (decision B2). Callers must supply them explicitly, and results
    must be reported against the parameters used.

    Attributes:
        budget: Fixed round budget ``B``, fixed-point.
        bond: Posted bond ``b`` per client, fixed-point.
        min_bond: Floor bond ``bMin``; below it a client may not participate.
        slash_fraction_ppm: ``sigma`` in parts per million.
        escrow_window: ``W``, rounds a client has to open a dispute.
        delay_cost_ppm: ``c`` in parts per million, the per-round opportunity
            cost of delayed settlement.
        challenge_bond: Posted by a disputant, forfeited on loss.
    """

    budget: int
    bond: int
    min_bond: int
    slash_fraction_ppm: int
    escrow_window: int
    delay_cost_ppm: int
    challenge_bond: int

    def __post_init__(self) -> None:
        """Validate the parameter set.

        Raises:
            ProtocolError: If any parameter is outside its permitted range.
        """
        if self.budget < 0:
            raise ProtocolError(f"budget must be non-negative, got {self.budget}")
        if self.bond < 0:
            raise ProtocolError(f"bond must be non-negative, got {self.bond}")
        if self.min_bond < 0:
            raise ProtocolError(f"min_bond must be non-negative, got {self.min_bond}")
        if not 0 <= self.slash_fraction_ppm <= PPM:
            raise ProtocolError(
                f"slash_fraction_ppm must be in [0, {PPM}], "
                f"got {self.slash_fraction_ppm}"
            )
        if self.escrow_window < 0:
            raise ProtocolError(
                f"escrow_window must be non-negative, got {self.escrow_window}"
            )
        if self.delay_cost_ppm < 0:
            raise ProtocolError(
                f"delay_cost_ppm must be non-negative, got {self.delay_cost_ppm}"
            )
        if self.challenge_bond < 0:
            raise ProtocolError(
                f"challenge_bond must be non-negative, got {self.challenge_bond}"
            )
        for name in ("budget", "bond", "min_bond", "challenge_bond"):
            assert_int64(getattr(self, name), name)

    @property
    def tier1_slash_amount(self) -> int:
        """Bond reduction for a Tier-1 fault: ``sigma * b``."""
        return self.bond * self.slash_fraction_ppm // PPM

    def tier2_delay_cost(self, rounds: int) -> int:
        """Opportunity cost of ``rounds`` rounds of delayed settlement.

        This is the *entire* loss a Tier-2 flag can inflict on an honest
        client, and it never touches the bond.

        Args:
            rounds: Number of rounds delayed.

        Returns:
            ``c * rounds`` in fixed point.

        Raises:
            ProtocolError: If ``rounds`` is negative.
        """
        if rounds < 0:
            raise ProtocolError(f"rounds must be non-negative, got {rounds}")
        return self.delay_cost_ppm * rounds


@dataclass(frozen=True)
class SettlementInput:
    """Quantized scorer output for one client.

    Attributes:
        client_id: Zero-based client index.
        u: Leave-one-out utility, fixed-point ``int64``.
        rho: Redundancy discount, fixed-point ``int64``.
        cluster_id: Detected cluster.
    """

    client_id: int
    u: int
    rho: int
    cluster_id: int


def compute_payouts(
    entries: list[SettlementInput], params: EconomicParams
) -> dict[int, int]:
    """Compute budget-balanced integer payouts (docs/PLAN.md §6.2).

        pi_i = B * rho_i * u_i / sum_j rho_j * u_j

    Floor division guarantees ``sum_i pi_i <= B`` exactly, which is the budget
    balance invariant — not an approximation of it.

    **Negative utility is rejected, not clamped** (decision B3). A negative
    ``u_i`` means removing that client *improves* the model, and the settlement
    rule is undefined for it: the payout share would be negative, and clamping
    would silently redistribute another client's money. docs/PLAN.md §11 lists
    negative ``u_i`` as an edge case to handle; handling it means refusing it
    explicitly.

    Args:
        entries: Quantized scorer output, one per client.
        params: Economic parameters.

    Returns:
        Payout per client id. Empty when ``entries`` is empty.

    Raises:
        ProtocolError: If any utility or redundancy is negative, or if
            ``sum_j rho_j * u_j`` is zero, which leaves the rule undefined.
    """
    if not entries:
        return {}

    for entry in entries:
        if entry.u < 0:
            raise ProtocolError(
                f"client {entry.client_id} has negative utility u={entry.u}; "
                "the settlement rule is undefined for negative utility and "
                "clamping would redistribute other clients' payouts silently"
            )
        if entry.rho < 0:
            raise ProtocolError(
                f"client {entry.client_id} has negative redundancy "
                f"rho={entry.rho}"
            )

    numerators = {e.client_id: e.rho * e.u for e in entries}
    total = sum(numerators.values())
    if total == 0:
        raise ProtocolError(
            "sum of rho_i * u_i is zero; the settlement rule divides by it"
        )

    payouts = {
        client_id: assert_int64(
            params.budget * numerator // total, f"payout[{client_id}]"
        )
        for client_id, numerator in numerators.items()
    }
    return payouts


@dataclass(frozen=True)
class ClusterInput:
    """Quantized scorer output for one detected cluster (definition D5).

    Attributes:
        cluster_id: Cluster identifier, matching ``SettlementInput.cluster_id``.
        nu: ``rho_C * u_C`` for the merged player, fixed-point ``int64``, where
            ``u_C = V(A(N)) - V(A(N\\C))`` is the leave-cluster-out utility and
            ``rho_C`` discounts redundancy against **outsiders only**.
    """

    cluster_id: int
    nu: int


@dataclass(frozen=True)
class SettlementResult:
    """Full settlement outcome, retaining every intermediate the cap depends on.

    Attributes:
        raw: Uncapped payout ``pi_hat_i`` per client.
        payouts: Final payout ``pi_i`` per client, after cap enforcement.
        caps: ``pi(C)`` per cluster id.
        cluster_totals: ``T_C`` per cluster id, before capping.
        denominator: ``S = sum_j rho_j * u_j``.
        residual: Value removed by capping. **Not redistributed this round**
            (assumption A3); its long-term disposition is outside the spec.
    """

    raw: dict[int, int]
    payouts: dict[int, int]
    caps: dict[int, int]
    cluster_totals: dict[int, int]
    denominator: int
    residual: int


def compute_capped_payouts(
    entries: list[SettlementInput],
    clusters: list[ClusterInput],
    params: EconomicParams,
) -> SettlementResult:
    """Settlement with the D5 cluster cap (docs/PLAN.md §6.2).

    Definition D5, as approved 2026-07-31::

        nu_i   = rho_i * u_i
        S      = sum_j nu_j
        pi^_i  = B * nu_i / S
        pi(C)  = B * nu_C / S            same denominator S (assumption A1)
        T_C    = sum_{i in C} pi^_i
        pi_i   = pi^_i                   if T_C <= pi(C)
        pi_i   = pi^_i * pi(C) / T_C     otherwise

    All divisions floor, which is what makes budget balance exact rather than
    approximate.

    **Nothing is clamped.** An invalid posted value raises; recovery behaviour
    is not invented.

    Guaranteed on return:

    * ``sum_{i in C} pi_i <= pi(C)`` for every cluster (Enforcement Lemma),
    * ``sum_i pi_i <= B`` (capping only reduces),
    * ``pi_i <= pi^_i`` for every client — the machine-checkable form of
      "no in-round redistribution" (assumption A3),
    * ``pi(C) == pi^_i`` exactly when ``|C| == 1``, so the cap is
      non-binding on singletons.

    Args:
        entries: Per-client quantized scores.
        clusters: Per-cluster merged-player scores; one per distinct cluster id.
        params: Economic parameters.

    Returns:
        The settlement result.

    Raises:
        ProtocolError: If any utility or redundancy is negative, if a cluster
            score is negative, if ``sum_j rho_j * u_j`` is zero, if a client's
            cluster has no posted score, or if a cluster score is posted for a
            cluster no client belongs to.
    """
    if not entries:
        return SettlementResult({}, {}, {}, {}, 0, 0)

    raw = compute_payouts(entries, params)
    denominator = sum(e.rho * e.u for e in entries)

    posted: dict[int, int] = {}
    for cluster in clusters:
        if cluster.nu < 0:
            raise ProtocolError(
                f"cluster {cluster.cluster_id} has negative merged score "
                f"nu_C={cluster.nu}; assumption A5 requires u_C >= 0"
            )
        if cluster.cluster_id in posted:
            raise ProtocolError(
                f"duplicate cluster score posted for id {cluster.cluster_id}"
            )
        posted[cluster.cluster_id] = cluster.nu

    members: dict[int, list[int]] = {}
    for e in entries:
        members.setdefault(e.cluster_id, []).append(e.client_id)

    missing = set(members) - set(posted)
    if missing:
        raise ProtocolError(f"no cluster score posted for cluster(s) {sorted(missing)}")
    extra = set(posted) - set(members)
    if extra:
        raise ProtocolError(
            f"cluster score posted for empty cluster(s) {sorted(extra)}"
        )

    caps: dict[int, int] = {
        cid: assert_int64(params.budget * nu // denominator, f"cap[{cid}]")
        for cid, nu in posted.items()
    }
    cluster_totals = {
        cid: sum(raw[client_id] for client_id in ids) for cid, ids in members.items()
    }

    payouts: dict[int, int] = dict(raw)
    for cid, ids in members.items():
        total = cluster_totals[cid]
        cap = caps[cid]
        if total <= cap:
            continue
        # Scale members proportionally. Floor keeps the sum at or below the cap.
        for client_id in ids:
            payouts[client_id] = raw[client_id] * cap // total

    return SettlementResult(
        raw=raw,
        payouts=payouts,
        caps=caps,
        cluster_totals=cluster_totals,
        denominator=denominator,
        residual=sum(raw.values()) - sum(payouts.values()),
    )


class BondLedger:
    """Tracks posted bonds and enforces bond conservation.

    The ledger is the structural guarantee behind CLAUDE.md §3: *total bonds
    never decrease except through an explicit Tier-1 slash or a lost dispute.*
    :meth:`slash` demands a :class:`SlashReason`, so there is no code path by
    which a Tier-2 escrow can reduce a bond even by mistake.
    """

    def __init__(self) -> None:
        self._bonds: dict[int, int] = {}
        self._slash_log: list[tuple[int, int, SlashReason]] = []

    def post(self, client_id: int, amount: int, params: EconomicParams) -> None:
        """Post a bond for a client.

        Args:
            client_id: The client.
            amount: Bond amount, fixed-point.
            params: Economic parameters supplying ``bMin``.

        Raises:
            ProtocolError: If the bond is below ``bMin`` or already posted.
        """
        if client_id in self._bonds:
            raise ProtocolError(f"client {client_id} has already posted a bond")
        if amount < params.min_bond:
            raise ProtocolError(
                f"bond {amount} is below the floor bMin={params.min_bond}"
            )
        self._bonds[client_id] = assert_int64(amount, "bond")

    def balance(self, client_id: int) -> int:
        """Return a client's current bond.

        Args:
            client_id: The client.

        Returns:
            The bond amount.

        Raises:
            ProtocolError: If the client has not posted a bond.
        """
        if client_id not in self._bonds:
            raise ProtocolError(f"client {client_id} has no posted bond")
        return self._bonds[client_id]

    def total(self) -> int:
        """Total bonds held across all clients."""
        return sum(self._bonds.values())

    def slash(self, client_id: int, amount: int, reason: SlashReason) -> int:
        """Reduce a bond. **The only method that may do so.**

        Args:
            client_id: The client.
            amount: Amount to confiscate; capped at the remaining bond.
            reason: Must be a Tier-1 fault or a lost dispute. There is
                deliberately no Tier-2 reason.

        Returns:
            The amount actually confiscated.

        Raises:
            ProtocolError: If the client has no bond or the amount is negative.
        """
        if amount < 0:
            raise ProtocolError(f"slash amount must be non-negative, got {amount}")
        current = self.balance(client_id)
        confiscated = min(amount, current)
        self._bonds[client_id] = current - confiscated
        self._slash_log.append((client_id, confiscated, reason))
        return confiscated

    @property
    def slash_log(self) -> list[tuple[int, int, SlashReason]]:
        """Immutable view of every slash, for invariant auditing."""
        return list(self._slash_log)


@dataclass
class ClientRound:
    """One client's settlement lifecycle within one round.

    Attributes:
        client_id: Zero-based client index.
        round_id: The round this record belongs to.
        state: Current settlement state.
        payout: Payout assigned at scoring time.
        escrow_opened_round: Round in which escrow began, if any.
        tier1_fault: The fault recorded, if any.
    """

    client_id: int
    round_id: int
    state: SettlementState = SettlementState.SUBMITTED
    payout: int = 0
    escrow_opened_round: int | None = None
    tier1_fault: Tier1Fault | None = None
    _dispute_opened: bool = field(default=False, repr=False)

    def _require(self, *allowed: SettlementState) -> None:
        """Reject an illegal transition explicitly."""
        if self.state not in allowed:
            permitted = ", ".join(s.value for s in allowed)
            raise ProtocolError(
                f"client {self.client_id}: illegal transition from "
                f"'{self.state.value}'; expected one of [{permitted}]"
            )

    def reveal(self) -> None:
        """Move SUBMITTED -> REVEALED.

        Raises:
            ProtocolError: If the client has not submitted, or has revealed
                already — a reveal after the round closed is not a legal
                transition (docs/PLAN.md §11).
        """
        self._require(SettlementState.SUBMITTED)
        self.state = SettlementState.REVEALED

    def record_tier1_fault(
        self, fault: Tier1Fault, ledger: BondLedger, params: EconomicParams
    ) -> int:
        """Record an attributable fault and slash deterministically.

        Args:
            fault: Which Tier-1 check failed.
            ledger: Bond ledger to slash against.
            params: Economic parameters supplying ``sigma * b``.

        Returns:
            The amount confiscated.

        Raises:
            ProtocolError: If the round has already reached a terminal state.
        """
        self._require(
            SettlementState.SUBMITTED,
            SettlementState.REVEALED,
            SettlementState.SCORED,
        )
        self.tier1_fault = fault
        self.state = SettlementState.SLASHED
        return ledger.slash(
            self.client_id, params.tier1_slash_amount, SlashReason.TIER1_FAULT
        )

    def score(self, flagged: bool, payout: int, current_round: int) -> None:
        """Apply the scorer's verdict.

        A clean client is paid. A flagged client's **payout** moves to escrow;
        its bond is untouched, and no ledger is passed to this method precisely
        so that it cannot be.

        Args:
            flagged: Whether a Tier-2 detector flagged this client.
            payout: The client's settled payout.
            current_round: Round in which scoring occurs.

        Raises:
            ProtocolError: If the client has not revealed, or the payout is
                negative.
        """
        self._require(SettlementState.REVEALED)
        if payout < 0:
            raise ProtocolError(f"payout must be non-negative, got {payout}")

        self.payout = assert_int64(payout, "payout")
        if flagged:
            self.state = SettlementState.ESCROW
            self.escrow_opened_round = current_round
        else:
            self.state = SettlementState.PAID

    def open_dispute(self, current_round: int, params: EconomicParams) -> None:
        """Open a recomputation dispute against a Tier-2 escrow.

        Args:
            current_round: Round in which the dispute is opened.
            params: Economic parameters supplying ``W``.

        Raises:
            ProtocolError: If not in escrow, if a dispute was already opened,
                or if the escrow window has expired.
        """
        self._require(SettlementState.ESCROW)
        if self._dispute_opened:
            raise ProtocolError(
                f"client {self.client_id}: dispute already opened for round "
                f"{self.round_id}"
            )
        assert self.escrow_opened_round is not None  # set on entering ESCROW
        elapsed = current_round - self.escrow_opened_round
        if elapsed > params.escrow_window:
            raise ProtocolError(
                f"client {self.client_id}: escrow window of "
                f"{params.escrow_window} rounds expired {elapsed} rounds after "
                "escrow opened"
            )
        self._dispute_opened = True
        self.state = SettlementState.DISPUTED

    def resolve_dispute(
        self, hash_matches: bool, ledger: BondLedger, params: EconomicParams
    ) -> int:
        """Resolve a dispute by the recomputation verdict.

        A match releases the escrow in full — the honest client loses only the
        delay. A mismatch is now *attributable*, and only then may the bond be
        touched.

        Args:
            hash_matches: Whether recomputation reproduced the commitment.
            ledger: Bond ledger.
            params: Economic parameters.

        Returns:
            Amount confiscated; ``0`` when the client wins.

        Raises:
            ProtocolError: If no dispute is open.
        """
        self._require(SettlementState.DISPUTED)
        if hash_matches:
            self.state = SettlementState.PAID
            return 0
        self.state = SettlementState.SLASHED
        return ledger.slash(
            self.client_id, params.tier1_slash_amount, SlashReason.LOST_DISPUTE
        )

    def expire_escrow(self, current_round: int, params: EconomicParams) -> int:
        """Forfeit an undisputed escrow to the pool.

        The forfeited amount is the round's **payout**. It is redistributed,
        never burned, and never taken from the bond (docs/PLAN.md §6.3).

        Args:
            current_round: Current round.
            params: Economic parameters supplying ``W``.

        Returns:
            The payout forfeited to the pool.

        Raises:
            ProtocolError: If not in escrow, or the window has not yet expired.
        """
        self._require(SettlementState.ESCROW)
        assert self.escrow_opened_round is not None
        elapsed = current_round - self.escrow_opened_round
        if elapsed <= params.escrow_window:
            raise ProtocolError(
                f"client {self.client_id}: escrow window has not expired "
                f"({elapsed} of {params.escrow_window} rounds elapsed)"
            )
        forfeited = self.payout
        self.payout = 0
        self.state = SettlementState.FORFEITED
        return forfeited
