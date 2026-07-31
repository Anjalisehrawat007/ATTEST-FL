"""Commit-reveal construction and the Tier-1 attributable faults.

docs/PLAN.md §6.1 phase 2 fixes the commitment as

    c_i = keccak256( H(Delta_i) || H(seed_i) || t || pk_i )

**The round id is inside the commitment.** That is not incidental — it is the
entire replay defence (T1.2). A commitment from round ``t`` cannot be replayed
at ``t+1`` because the hash would not match.

**The mempool is public** (CLAUDE.md §9). The commitment discloses only a hash
of the update, never the update, so an observer cannot copy a submission before
its reveal.

----

**Protocol extension — an addition, never a replacement (ruling on O-17).**

``c_i`` above is exactly docs/PLAN.md §6.1 and its semantics are **unchanged**:
it binds the final update, the seed, the round and the identity, and it alone
is what :func:`verify_reveal` checks for fault T1.1.

Separately, §2 and ADR-002 resolve a dispute by recomputing **one** SGD step.
A one-step result cannot be checked against ``c_i``, which binds only the
finished multi-step update. A *second, independent* commitment therefore exists
solely for dispute verification:

    d_i = keccak256( H(checkpoint_i) || H(seed_i) || t || pk_i )

``d_i`` is an **additional** commitment posted alongside ``c_i``. It does not
alter, weaken or reinterpret ``c_i``. Settlement and T1.1 continue to depend on
``c_i`` only; ``d_i`` is consulted exclusively when a Tier-2 escrow is
disputed. Verified by separate functions — :func:`verify_reveal` for the
protocol commitment, :func:`verify_dispute_commitment` for the extension — so
neither can be mistaken for the other at a call site.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from eth_hash.auto import keccak

from backend.protocol import ProtocolError

__all__ = [
    "Commitment",
    "Reveal",
    "build_commitment",
    "hash_seed",
    "hash_tensor",
    "verify_dispute_commitment",
    "verify_reveal",
]

_WORD_BYTES = 32


def hash_tensor(tensor: torch.Tensor) -> bytes:
    """Hash a tensor canonically.

    The tensor is cast to ``float32`` and serialised C-contiguously in
    little-endian order, so the digest depends on the values alone and not on
    stride, layout or view history. CPU-only execution (CLAUDE.md §4) is what
    makes this reproducible across machines.

    Args:
        tensor: Any CPU tensor.

    Returns:
        The 32-byte digest.

    Raises:
        ProtocolError: If the tensor is not on the CPU.
    """
    if tensor.device.type != "cpu":
        raise ProtocolError(
            f"tensor is on '{tensor.device}'; commitments are CPU-only for "
            "reproducibility (CLAUDE.md §4)"
        )
    payload = np.ascontiguousarray(
        tensor.detach().to(torch.float32).numpy(), dtype="<f4"
    )
    return keccak(payload.tobytes())


def hash_seed(seed: int) -> bytes:
    """Hash a training seed as a 256-bit word.

    Args:
        seed: Non-negative seed.

    Returns:
        The 32-byte digest.

    Raises:
        ProtocolError: If ``seed`` is negative.
    """
    if seed < 0:
        raise ProtocolError(f"seed must be non-negative, got {seed}")
    return keccak(seed.to_bytes(_WORD_BYTES, byteorder="big"))


@dataclass(frozen=True)
class Commitment:
    """A client's on-chain commitment for one round.

    Attributes:
        digest: The protocol commitment ``c_i``, exactly as docs/PLAN.md §6.1
            defines it. This is what T1.1 checks.
        dispute_digest: The **extension** commitment ``d_i``, used only when a
            Tier-2 escrow is disputed. Never consulted by T1.1 or settlement.
        merkle_root: Root over the client's sample indices (T1.4).
        declared_size: Sample count the client claims to hold.
        round_id: Round the commitment is bound to (T1.2).
        pubkey: Client identity.
    """

    digest: bytes
    dispute_digest: bytes
    merkle_root: bytes
    declared_size: int
    round_id: int
    pubkey: bytes


@dataclass(frozen=True)
class Reveal:
    """What a client discloses at reveal time.

    Attributes:
        update_hash: ``H(Delta_i)``.
        checkpoint_hash: Hash of the model state after the committed prefix of
            SGD steps; what a dispute recomputes.
        seed: The training seed, disclosed so any party can replay.
        round_id: Round being revealed for.
        pubkey: Client identity.
    """

    update_hash: bytes
    checkpoint_hash: bytes
    seed: int
    round_id: int
    pubkey: bytes


def build_commitment(
    update_hash: bytes,
    checkpoint_hash: bytes,
    seed: int,
    round_id: int,
    pubkey: bytes,
    merkle_root: bytes,
    declared_size: int,
) -> Commitment:
    """Construct a commitment for one client-round.

    Args:
        update_hash: ``H(Delta_i)``.
        checkpoint_hash: Hash of the state after the committed step prefix.
        seed: Training seed.
        round_id: Current round; must be non-negative.
        pubkey: Client identity bytes.
        merkle_root: Root over the client's sample indices.
        declared_size: Claimed sample count; must be positive.

    Returns:
        The commitment, carrying the §6.1 protocol digest and the separate
        dispute-extension digest.

    Raises:
        ProtocolError: If the round id is negative or the declared size is
            non-positive.
    """
    if round_id < 0:
        raise ProtocolError(f"round_id must be non-negative, got {round_id}")
    if declared_size <= 0:
        raise ProtocolError(
            f"declared_size must be positive, got {declared_size}"
        )

    seed_digest = hash_seed(seed)
    round_bytes = round_id.to_bytes(_WORD_BYTES, byteorder="big")

    # docs/PLAN.md §6.1, verbatim and unmodified.
    digest = keccak(update_hash + seed_digest + round_bytes + pubkey)
    # Extension, posted alongside; consulted only on dispute.
    dispute_digest = keccak(checkpoint_hash + seed_digest + round_bytes + pubkey)

    return Commitment(
        digest=digest,
        dispute_digest=dispute_digest,
        merkle_root=merkle_root,
        declared_size=declared_size,
        round_id=round_id,
        pubkey=pubkey,
    )


def verify_reveal(commitment: Commitment, reveal: Reveal) -> bool:
    """Check a reveal against the **protocol** commitment (fault T1.1).

    Checks ``c_i`` as docs/PLAN.md §6.1 defines it, and nothing else. The
    dispute extension is deliberately not consulted here: T1.1's semantics are
    exactly what the plan specifies.

    A mismatch is *cryptographically attributable*: the client committed one
    thing and revealed another, and the proof is public. That is what makes
    T1.1 slashable where a statistical flag is not.

    Args:
        commitment: The previously posted commitment.
        reveal: The disclosed values.

    Returns:
        ``True`` if the reveal reproduces ``c_i`` exactly.
    """
    if reveal.round_id != commitment.round_id:
        return False
    if reveal.pubkey != commitment.pubkey:
        return False

    recomputed = keccak(
        reveal.update_hash
        + hash_seed(reveal.seed)
        + reveal.round_id.to_bytes(_WORD_BYTES, byteorder="big")
        + reveal.pubkey
    )
    return recomputed == commitment.digest


def verify_dispute_commitment(commitment: Commitment, reveal: Reveal) -> bool:
    """Check a reveal against the **dispute extension** commitment ``d_i``.

    Consulted only when a Tier-2 escrow is disputed. A failure here says the
    client's disclosed checkpoint does not match what it committed for dispute
    purposes; it says nothing about T1.1, which
    :func:`verify_reveal` decides independently.

    Args:
        commitment: The previously posted commitment.
        reveal: The disclosed values.

    Returns:
        ``True`` if the reveal reproduces ``d_i`` exactly.
    """
    if reveal.round_id != commitment.round_id:
        return False
    if reveal.pubkey != commitment.pubkey:
        return False

    recomputed = keccak(
        reveal.checkpoint_hash
        + hash_seed(reveal.seed)
        + reveal.round_id.to_bytes(_WORD_BYTES, byteorder="big")
        + reveal.pubkey
    )
    return recomputed == commitment.dispute_digest
