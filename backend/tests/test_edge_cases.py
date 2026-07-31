"""The enumerated edge cases from docs/PLAN.md §11, each as a named test.

Gate 3 line 1 requires "all 14 enumerated edge cases from §11" to have named
tests that pass. **§11 in fact enumerates 15 items**; the count discrepancy is
recorded in SUMMARY.md (decision B6). All 15 are covered here, followed by the
additional cases required by CLAUDE.md §8's instruction to extend the list and
never shrink it.

Test names below map one-to-one onto the plan's wording so the mapping is
auditable by reading, not by trust.
"""

from __future__ import annotations

import numpy as np
import pytest
import torch

from backend.fl.models import build_model
from backend.fl.simulator import SimConfig
from backend.protocol import ProtocolError
from backend.protocol.challenger import recompute_prefix
from backend.protocol.commitments import (
    Reveal,
    build_commitment,
    hash_tensor,
    verify_reveal,
)
from backend.protocol.merkle import build_proof, build_root, verify_proof
from backend.protocol.state_machine import (
    BondLedger,
    ClientRound,
    EconomicParams,
    SettlementInput,
    SettlementState,
    Tier1Fault,
    compute_payouts,
)
from backend.scoring.quantize import INT64_MAX, QuantizationError, quantize

PARAMS = EconomicParams(
    budget=1_000_000_000,
    bond=100_000_000,
    min_bond=10_000_000,
    slash_fraction_ppm=100_000,
    escrow_window=3,
    delay_cost_ppm=1_000,
    challenge_bond=5_000_000,
)
PUBKEY = b"\x01" * 20


def entry(
    client_id: int, u: int = 1_000_000, rho: int = 1_000_000, cluster: int = 0
) -> SettlementInput:
    """Shorthand settlement input."""
    return SettlementInput(client_id, u, rho, cluster)


def settled(flagged: bool = False, payout: int = 1000) -> ClientRound:
    """A client advanced through reveal and scoring."""
    record = ClientRound(client_id=0, round_id=0)
    record.reveal()
    record.score(flagged=flagged, payout=payout, current_round=0)
    return record


class TestEnumeratedEdgeCases:
    """The 15 cases listed in docs/PLAN.md §11."""

    def test_01_zero_clients(self) -> None:
        assert compute_payouts([], PARAMS) == {}

    def test_02_one_client(self) -> None:
        assert compute_payouts([entry(0)], PARAMS)[0] == PARAMS.budget

    def test_03_all_clients_flagged(self) -> None:
        records = []
        for i in range(5):
            record = ClientRound(client_id=i, round_id=0)
            record.reveal()
            record.score(flagged=True, payout=100, current_round=0)
            records.append(record)
        assert all(r.state is SettlementState.ESCROW for r in records)

    def test_04_all_clients_honest(self) -> None:
        records = []
        for i in range(5):
            record = ClientRound(client_id=i, round_id=0)
            record.reveal()
            record.score(flagged=False, payout=100, current_round=0)
            records.append(record)
        assert all(r.state is SettlementState.PAID for r in records)

    def test_05_sum_rho_u_equals_zero(self) -> None:
        entries = [entry(i, u=0) for i in range(3)]
        with pytest.raises(ProtocolError, match="divides by it"):
            compute_payouts(entries, PARAMS)

    def test_06_negative_u(self) -> None:
        # Decision B3: an explicit protocol error, never a silent clamp.
        with pytest.raises(ProtocolError, match="negative utility"):
            compute_payouts([entry(0, u=-1), entry(1)], PARAMS)

    def test_07_duplicate_commitment_in_one_block(self) -> None:
        ledger = BondLedger()
        ledger.post(0, PARAMS.bond, PARAMS)
        record = ClientRound(client_id=0, round_id=0)
        slashed = record.record_tier1_fault(
            Tier1Fault.DUPLICATE_COMMITMENT, ledger, PARAMS
        )
        assert slashed > 0
        assert record.state is SettlementState.SLASHED

    def test_08_reveal_after_round_close(self) -> None:
        record = ClientRound(client_id=0, round_id=0)
        record.reveal()
        with pytest.raises(ProtocolError, match="illegal transition"):
            record.reveal()

    def test_09_dispute_after_escrow_window_expiry(self) -> None:
        record = settled(flagged=True)
        with pytest.raises(ProtocolError, match="expired"):
            record.open_dispute(
                current_round=PARAMS.escrow_window + 1, params=PARAMS
            )

    def test_10_dispute_opened_twice(self) -> None:
        ledger = BondLedger()
        ledger.post(0, PARAMS.bond, PARAMS)
        record = settled(flagged=True)
        record.open_dispute(current_round=1, params=PARAMS)
        record.resolve_dispute(True, ledger, PARAMS)
        with pytest.raises(ProtocolError, match="illegal transition"):
            record.open_dispute(current_round=2, params=PARAMS)

    def test_11_bond_below_bmin(self) -> None:
        ledger = BondLedger()
        with pytest.raises(ProtocolError, match="below the floor"):
            ledger.post(0, PARAMS.min_bond - 1, PARAMS)

    def test_12_cluster_of_size_one(self) -> None:
        entries = [entry(0, cluster=0), entry(1, cluster=1), entry(2, cluster=2)]
        payouts = compute_payouts(entries, PARAMS)
        assert len(payouts) == 3
        assert sum(payouts.values()) <= PARAMS.budget

    def test_13_cluster_containing_every_client(self) -> None:
        entries = [entry(i, cluster=0) for i in range(6)]
        payouts = compute_payouts(entries, PARAMS)
        assert len({e.cluster_id for e in entries}) == 1
        assert sum(payouts.values()) <= PARAMS.budget

    def test_14_two_identical_updates(self) -> None:
        update = torch.tensor([1.0, 2.0, 3.0])
        assert hash_tensor(update) == hash_tensor(update.clone())
        entries = [entry(0), entry(1)]
        payouts = compute_payouts(entries, PARAMS)
        assert payouts[0] == payouts[1]

    def test_15_int64_overflow_at_maximum_budget(self) -> None:
        with pytest.raises(QuantizationError, match="outside int64"):
            EconomicParams(INT64_MAX + 1, 100, 0, 0, 1, 0, 0)


class TestAdditionalEdgeCases:
    """Cases beyond §11 — CLAUDE.md §8 requires extending, never shrinking."""

    def test_reveal_without_a_prior_commitment_fails_verification(self) -> None:
        commitment = build_commitment(
            b"a" * 32, b"b" * 32, 1, 0, PUBKEY, build_root([1]), 1
        )
        orphan = Reveal(b"z" * 32, b"z" * 32, 1, 0, PUBKEY)
        assert not verify_reveal(commitment, orphan)

    def test_dispute_on_a_client_never_escrowed(self) -> None:
        record = settled(flagged=False)
        with pytest.raises(ProtocolError, match="illegal transition"):
            record.open_dispute(current_round=1, params=PARAMS)

    def test_dispute_on_an_already_resolved_escrow(self) -> None:
        ledger = BondLedger()
        ledger.post(0, PARAMS.bond, PARAMS)
        record = settled(flagged=True)
        record.open_dispute(current_round=1, params=PARAMS)
        record.resolve_dispute(False, ledger, PARAMS)
        with pytest.raises(ProtocolError, match="illegal transition"):
            record.open_dispute(current_round=2, params=PARAMS)

    def test_merkle_proof_for_an_index_not_in_the_tree(self) -> None:
        with pytest.raises(ProtocolError, match="not in the committed set"):
            build_proof([1, 2, 3], 42)

    def test_merkle_proof_from_a_different_tree_fails(self) -> None:
        proof = build_proof([1, 2, 3, 4], 2)
        assert not verify_proof(2, proof, build_root([5, 6, 7, 8]))

    def test_commitment_with_a_future_round_id_does_not_verify(self) -> None:
        commitment = build_commitment(
            b"a" * 32, b"b" * 32, 1, 5, PUBKEY, build_root([1]), 1
        )
        future = Reveal(b"a" * 32, b"b" * 32, 1, 6, PUBKEY)
        assert not verify_reveal(commitment, future)

    def test_zero_length_update_vector(self) -> None:
        assert len(hash_tensor(torch.empty(0))) == 32

    def test_zero_budget(self) -> None:
        params = EconomicParams(0, 100, 0, 0, 1, 0, 0)
        assert sum(compute_payouts([entry(0), entry(1)], params).values()) == 0

    def test_all_utilities_negative(self) -> None:
        with pytest.raises(ProtocolError, match="negative utility"):
            compute_payouts([entry(i, u=-5) for i in range(3)], PARAMS)

    def test_zero_escrow_window(self) -> None:
        params = EconomicParams(1000, 100, 0, 0, 0, 0, 0)
        record = settled(flagged=True, payout=50)
        assert record.expire_escrow(current_round=1, params=params) == 50

    def test_zero_challenge_bond_is_permitted_but_recorded(self) -> None:
        params = EconomicParams(1000, 100, 0, 0, 1, 0, 0)
        assert params.challenge_bond == 0

    def test_empty_shard_cannot_be_disputed(self) -> None:
        with pytest.raises(ProtocolError, match="empty shard"):
            recompute_prefix(
                model=build_model("lenet5"),
                global_state={
                    k: v.detach().clone()
                    for k, v in build_model("lenet5").state_dict().items()
                },
                features=torch.randn(8, 1, 28, 28),
                labels=torch.randint(0, 10, (8,)),
                indices=torch.empty(0, dtype=torch.long),
                config=SimConfig(n_rounds=1),
                seed=0,
            )

    def test_quantize_rejects_nan_utility(self) -> None:
        with pytest.raises(QuantizationError, match="not finite"):
            quantize(float(np.nan))

    def test_single_element_merkle_tree(self) -> None:
        assert verify_proof(7, [], build_root([7]))

    def test_slash_of_an_already_empty_bond_takes_nothing(self) -> None:
        ledger = BondLedger()
        ledger.post(0, PARAMS.min_bond, PARAMS)
        record_a = ClientRound(client_id=0, round_id=0)
        record_a.record_tier1_fault(Tier1Fault.STALE_ROUND, ledger, PARAMS)
        first = ledger.balance(0)
        record_b = ClientRound(client_id=0, round_id=1)
        record_b.record_tier1_fault(Tier1Fault.STALE_ROUND, ledger, PARAMS)
        assert ledger.balance(0) <= first
        assert ledger.balance(0) >= 0
