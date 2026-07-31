"""Merkle tree over a client's sample indices (fault T1.4).

docs/PLAN.md §2 lists T1.4 as *declared dataset size inconsistent with the
committed Merkle root over sample indices*, verifiable on-chain in ``O(log n)``.
A client commits the root at submission; any party can later demand a proof
that a specific index is in the committed set, and the size claim is checkable
against the tree.

**Conventions, fixed here because Phase 4 must match them byte-for-byte:**

* Leaves are ``keccak256`` of the index encoded as a 32-byte big-endian word —
  the ABI encoding of ``uint256``.
* Internal nodes hash the **sorted** pair, ``keccak256(min ‖ max)``. Sorting
  makes a proof independent of sibling order, which is the OpenZeppelin
  ``MerkleProof`` convention and avoids shipping direction bits.
* An odd node at any level is **promoted unchanged** to the next level rather
  than duplicated. Duplicating a node admits second-preimage forgeries on
  unbalanced trees.

Indices are sorted and de-duplicated before the tree is built, so the root is a
function of the *set*, not of insertion order.
"""

from __future__ import annotations

from eth_hash.auto import keccak

from backend.protocol import ProtocolError

__all__ = ["build_proof", "build_root", "leaf_hash", "verify_proof"]

_WORD_BYTES = 32


def leaf_hash(index: int) -> bytes:
    """Hash a sample index into a Merkle leaf.

    Args:
        index: Non-negative sample index.

    Returns:
        The 32-byte leaf hash.

    Raises:
        ProtocolError: If ``index`` is negative or exceeds a 256-bit word.
    """
    if index < 0:
        raise ProtocolError(f"sample index must be non-negative, got {index}")
    if index >= 2**256:
        raise ProtocolError(f"sample index {index} exceeds uint256")
    return keccak(index.to_bytes(_WORD_BYTES, byteorder="big"))


def _hash_pair(left: bytes, right: bytes) -> bytes:
    """Hash two nodes in sorted order."""
    return keccak(left + right) if left <= right else keccak(right + left)


def _levels(indices: list[int]) -> list[list[bytes]]:
    """Build every level of the tree, leaves first."""
    level = [leaf_hash(i) for i in indices]
    levels = [level]
    while len(level) > 1:
        nxt: list[bytes] = []
        for pos in range(0, len(level) - 1, 2):
            nxt.append(_hash_pair(level[pos], level[pos + 1]))
        if len(level) % 2 == 1:
            # Promote the odd node rather than duplicating it.
            nxt.append(level[-1])
        level = nxt
        levels.append(level)
    return levels


def _normalise(indices: list[int]) -> list[int]:
    """Sort and de-duplicate, so the root depends on the set alone."""
    if not indices:
        raise ProtocolError("cannot build a Merkle tree over an empty index set")
    return sorted(set(indices))


def build_root(indices: list[int]) -> bytes:
    """Compute the Merkle root over a set of sample indices.

    Args:
        indices: Sample indices; order and duplicates are irrelevant.

    Returns:
        The 32-byte root.

    Raises:
        ProtocolError: If ``indices`` is empty or contains a negative value.
    """
    return _levels(_normalise(indices))[-1][0]


def build_proof(indices: list[int], target: int) -> list[bytes]:
    """Build an inclusion proof for one index.

    Args:
        indices: The committed index set.
        target: The index to prove membership of.

    Returns:
        Sibling hashes from leaf level upward, ``O(log n)`` of them.

    Raises:
        ProtocolError: If ``target`` is not in ``indices``.
    """
    ordered = _normalise(indices)
    if target not in ordered:
        raise ProtocolError(f"index {target} is not in the committed set")

    levels = _levels(ordered)
    position = ordered.index(target)
    proof: list[bytes] = []

    for level in levels[:-1]:
        sibling = position ^ 1
        if sibling < len(level):
            proof.append(level[sibling])
        # An odd promoted node has no sibling at this level and contributes
        # nothing to the proof.
        position //= 2
    return proof


def verify_proof(index: int, proof: list[bytes], root: bytes) -> bool:
    """Verify an inclusion proof.

    Args:
        index: The claimed member index.
        proof: Sibling hashes from :func:`build_proof`.
        root: The committed root.

    Returns:
        ``True`` if the proof reconstructs ``root``.
    """
    node = leaf_hash(index)
    for sibling in proof:
        node = _hash_pair(node, sibling)
    return node == root
