"""Tests for the Merkle tree backing fault T1.4."""

from __future__ import annotations

import pytest

from backend.protocol import ProtocolError
from backend.protocol.merkle import build_proof, build_root, leaf_hash, verify_proof


class TestLeafHash:
    def test_is_thirty_two_bytes(self) -> None:
        assert len(leaf_hash(0)) == 32

    def test_is_deterministic(self) -> None:
        assert leaf_hash(42) == leaf_hash(42)

    def test_distinct_indices_give_distinct_leaves(self) -> None:
        assert leaf_hash(1) != leaf_hash(2)

    def test_negative_index_rejected(self) -> None:
        with pytest.raises(ProtocolError, match="non-negative"):
            leaf_hash(-1)

    def test_index_beyond_uint256_rejected(self) -> None:
        with pytest.raises(ProtocolError, match="uint256"):
            leaf_hash(2**256)


class TestBuildRoot:
    def test_single_leaf_root_is_the_leaf(self) -> None:
        assert build_root([7]) == leaf_hash(7)

    def test_is_deterministic(self) -> None:
        assert build_root([1, 2, 3, 4]) == build_root([1, 2, 3, 4])

    def test_is_order_independent(self) -> None:
        # The root is a function of the set, not of insertion order.
        assert build_root([4, 1, 3, 2]) == build_root([1, 2, 3, 4])

    def test_is_duplicate_independent(self) -> None:
        assert build_root([1, 2, 2, 3]) == build_root([1, 2, 3])

    def test_different_sets_give_different_roots(self) -> None:
        assert build_root([1, 2, 3]) != build_root([1, 2, 4])

    def test_empty_set_rejected(self) -> None:
        with pytest.raises(ProtocolError, match="empty index set"):
            build_root([])

    @pytest.mark.parametrize("size", [1, 2, 3, 5, 8, 13, 64, 100])
    def test_odd_and_even_sizes_all_produce_a_root(self, size: int) -> None:
        assert len(build_root(list(range(size)))) == 32


class TestProofs:
    @pytest.mark.parametrize("size", [1, 2, 3, 5, 8, 13, 33, 100])
    def test_every_member_verifies(self, size: int) -> None:
        indices = list(range(size))
        root = build_root(indices)
        for target in indices:
            assert verify_proof(target, build_proof(indices, target), root)

    def test_proof_length_is_logarithmic(self) -> None:
        indices = list(range(1024))
        # O(log n): ~10 siblings for 1024 leaves, generously bounded.
        assert len(build_proof(indices, 500)) <= 12

    def test_non_member_cannot_be_proved(self) -> None:
        with pytest.raises(ProtocolError, match="not in the committed set"):
            build_proof([1, 2, 3], 99)

    def test_non_member_fails_verification(self) -> None:
        indices = [1, 2, 3, 4]
        root = build_root(indices)
        assert not verify_proof(99, build_proof(indices, 2), root)

    def test_proof_for_wrong_index_fails(self) -> None:
        indices = list(range(8))
        root = build_root(indices)
        assert not verify_proof(3, build_proof(indices, 5), root)

    def test_tampered_proof_fails(self) -> None:
        indices = list(range(8))
        root = build_root(indices)
        proof = build_proof(indices, 3)
        proof[0] = bytes(32)
        assert not verify_proof(3, proof, root)

    def test_proof_against_wrong_root_fails(self) -> None:
        indices = list(range(8))
        proof = build_proof(indices, 3)
        assert not verify_proof(3, proof, build_root(list(range(9))))

    def test_empty_proof_verifies_only_a_singleton(self) -> None:
        assert verify_proof(7, [], build_root([7]))
        assert not verify_proof(7, [], build_root([7, 8]))


class TestSizeConsistency:
    def test_declared_size_matching_the_tree_is_checkable(self) -> None:
        # T1.4: a size claim inconsistent with the committed root is
        # attributable. The set size is what the root commits to.
        indices = list(range(500))
        root = build_root(indices)
        assert build_root(list(range(500))) == root
        assert build_root(list(range(499))) != root
