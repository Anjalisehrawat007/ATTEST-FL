"""Tests for commit-reveal and fault T1.1/T1.2."""

from __future__ import annotations

import pytest
import torch
from eth_hash.auto import keccak

from backend.protocol import ProtocolError
from backend.protocol.commitments import (
    Commitment,
    Reveal,
    build_commitment,
    hash_seed,
    hash_tensor,
    verify_dispute_commitment,
    verify_reveal,
)
from backend.protocol.merkle import build_root

PUBKEY = b"\x01" * 20
OTHER_PUBKEY = b"\x02" * 20


def make(
    round_id: int = 5, seed: int = 7, update: float = 1.0
) -> tuple[Commitment, Reveal]:
    """Build a matching commitment/reveal pair."""
    update_hash = hash_tensor(torch.full((4,), update))
    checkpoint_hash = hash_tensor(torch.full((4,), update * 2))
    commitment = build_commitment(
        update_hash=update_hash,
        checkpoint_hash=checkpoint_hash,
        seed=seed,
        round_id=round_id,
        pubkey=PUBKEY,
        merkle_root=build_root([1, 2, 3]),
        declared_size=3,
    )
    reveal = Reveal(
        update_hash=update_hash,
        checkpoint_hash=checkpoint_hash,
        seed=seed,
        round_id=round_id,
        pubkey=PUBKEY,
    )
    return commitment, reveal


class TestHashTensor:
    def test_is_thirty_two_bytes(self) -> None:
        assert len(hash_tensor(torch.zeros(3))) == 32

    def test_is_deterministic(self) -> None:
        t = torch.tensor([1.0, 2.0, 3.0])
        assert hash_tensor(t) == hash_tensor(t.clone())

    def test_depends_on_values(self) -> None:
        assert hash_tensor(torch.zeros(3)) != hash_tensor(torch.ones(3))

    def test_is_layout_independent(self) -> None:
        # A non-contiguous view must hash like its contiguous equivalent.
        base = torch.arange(12, dtype=torch.float32).reshape(3, 4)
        assert hash_tensor(base.t().contiguous().t()) == hash_tensor(base)

    def test_shape_change_changes_nothing_if_values_match(self) -> None:
        # The digest covers the value sequence, which is what a commitment
        # needs to bind.
        flat = torch.arange(6, dtype=torch.float32)
        assert hash_tensor(flat) == hash_tensor(flat.reshape(2, 3))


class TestHashSeed:
    def test_is_deterministic(self) -> None:
        assert hash_seed(11) == hash_seed(11)

    def test_distinct_seeds_differ(self) -> None:
        assert hash_seed(1) != hash_seed(2)

    def test_negative_seed_rejected(self) -> None:
        with pytest.raises(ProtocolError, match="non-negative"):
            hash_seed(-1)


class TestCommitmentConstruction:
    def test_digest_is_thirty_two_bytes(self) -> None:
        commitment, _ = make()
        assert len(commitment.digest) == 32

    def test_is_deterministic(self) -> None:
        assert make()[0].digest == make()[0].digest

    def test_negative_round_rejected(self) -> None:
        with pytest.raises(ProtocolError, match="round_id must be non-negative"):
            build_commitment(b"a" * 32, b"b" * 32, 1, -1, PUBKEY, b"c" * 32, 3)

    @pytest.mark.parametrize("size", [0, -5])
    def test_non_positive_declared_size_rejected(self, size: int) -> None:
        with pytest.raises(ProtocolError, match="declared_size must be positive"):
            build_commitment(b"a" * 32, b"b" * 32, 1, 0, PUBKEY, b"c" * 32, size)


class TestVerifyReveal:
    def test_matching_reveal_verifies(self) -> None:
        commitment, reveal = make()
        assert verify_reveal(commitment, reveal)

    def test_tampered_update_fails(self) -> None:
        # T1.1: committed one update, revealed another. Attributable.
        commitment, reveal = make()
        tampered = Reveal(
            update_hash=hash_tensor(torch.full((4,), 99.0)),
            checkpoint_hash=reveal.checkpoint_hash,
            seed=reveal.seed,
            round_id=reveal.round_id,
            pubkey=reveal.pubkey,
        )
        assert not verify_reveal(commitment, tampered)

    def test_tampered_checkpoint_does_not_affect_t1_1(self) -> None:
        # O-17 ruling: the extension is an addition, not a replacement. The
        # §6.1 commitment binds the update, so altering the checkpoint must
        # leave T1.1's verdict untouched.
        commitment, reveal = make()
        tampered = Reveal(
            update_hash=reveal.update_hash,
            checkpoint_hash=hash_tensor(torch.full((4,), 42.0)),
            seed=reveal.seed,
            round_id=reveal.round_id,
            pubkey=reveal.pubkey,
        )
        assert verify_reveal(commitment, tampered)
        assert not verify_dispute_commitment(commitment, tampered)

    def test_wrong_seed_fails(self) -> None:
        commitment, reveal = make(seed=7)
        wrong = Reveal(
            update_hash=reveal.update_hash,
            checkpoint_hash=reveal.checkpoint_hash,
            seed=8,
            round_id=reveal.round_id,
            pubkey=reveal.pubkey,
        )
        assert not verify_reveal(commitment, wrong)

    def test_replay_at_a_later_round_fails(self) -> None:
        # T1.2: the round id is inside the commitment, so a commitment cannot
        # be replayed at another round. This is the replay defence.
        commitment, reveal = make(round_id=5)
        replayed = Reveal(
            update_hash=reveal.update_hash,
            checkpoint_hash=reveal.checkpoint_hash,
            seed=reveal.seed,
            round_id=6,
            pubkey=reveal.pubkey,
        )
        assert not verify_reveal(commitment, replayed)

    def test_wrong_identity_fails(self) -> None:
        commitment, reveal = make()
        impostor = Reveal(
            update_hash=reveal.update_hash,
            checkpoint_hash=reveal.checkpoint_hash,
            seed=reveal.seed,
            round_id=reveal.round_id,
            pubkey=OTHER_PUBKEY,
        )
        assert not verify_reveal(commitment, impostor)

    def test_protocol_digest_matches_plan_section_6_1_exactly(self) -> None:
        # The §6.1 formula is c_i = keccak256(H(delta) || H(seed) || t || pk),
        # recomputed here independently of the implementation.
        commitment, reveal = make()
        expected = keccak(
            reveal.update_hash
            + hash_seed(reveal.seed)
            + reveal.round_id.to_bytes(32, byteorder="big")
            + reveal.pubkey
        )
        assert commitment.digest == expected

    def test_dispute_digest_is_a_separate_commitment(self) -> None:
        commitment, _ = make()
        assert commitment.dispute_digest != commitment.digest
        assert len(commitment.dispute_digest) == 32

    def test_dispute_commitment_verifies_for_an_honest_reveal(self) -> None:
        commitment, reveal = make()
        assert verify_dispute_commitment(commitment, reveal)

    def test_dispute_commitment_is_round_bound(self) -> None:
        commitment, reveal = make(round_id=5)
        replayed = Reveal(
            update_hash=reveal.update_hash,
            checkpoint_hash=reveal.checkpoint_hash,
            seed=reveal.seed,
            round_id=6,
            pubkey=reveal.pubkey,
        )
        assert not verify_dispute_commitment(commitment, replayed)

    def test_tampered_update_does_not_affect_the_dispute_commitment(self) -> None:
        # The separation runs both ways: the two commitments are independent.
        commitment, reveal = make()
        tampered = Reveal(
            update_hash=hash_tensor(torch.full((4,), 99.0)),
            checkpoint_hash=reveal.checkpoint_hash,
            seed=reveal.seed,
            round_id=reveal.round_id,
            pubkey=reveal.pubkey,
        )
        assert not verify_reveal(commitment, tampered)
        assert verify_dispute_commitment(commitment, tampered)

    def test_commitment_does_not_disclose_the_update(self) -> None:
        # The mempool is public (CLAUDE.md §9): the commitment must not let an
        # observer recover or recognise the update before reveal.
        update = torch.tensor([1.0, 2.0, 3.0, 4.0])
        commitment, _ = make()
        assert commitment.digest != hash_tensor(update)
        assert update.numpy().tobytes() not in commitment.digest
