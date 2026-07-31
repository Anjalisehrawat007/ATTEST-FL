"""Golden-vector generator for Python/Solidity differential testing.

CLAUDE.md §3 requires a boundary test asserting Python and Solidity agree
**bit-for-bit** on identical inputs. This module is the Python half: it emits
vectors that Foundry reads with ``vm.readFile`` and re-derives on-chain.

**Why golden vectors rather than ``vm.ffi``** (decision C7): FFI requires
``ffi = true`` in ``foundry.toml``, which lets any test execute arbitrary host
commands, and it makes CI depend on a live Python environment. Committed
vectors are reproducible, reviewable in a diff, and safe.

The vectors are the *specification*, not a convenience. If Solidity disagrees
with one, the two implementations have diverged and settlement would drift
silently — the failure mode ADR-003 exists to prevent.

Regenerate with::

    python -m backend.protocol.golden
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from backend.protocol.commitments import build_commitment, hash_seed
from backend.protocol.merkle import build_proof, build_root, leaf_hash
from backend.protocol.state_machine import (
    ClusterInput,
    EconomicParams,
    SettlementInput,
    compute_capped_payouts,
)

__all__ = ["DEFAULT_OUTPUT", "build_vectors", "main"]

DEFAULT_OUTPUT = Path("contracts/test/golden/vectors.json")

# Deterministic, human-checkable inputs. Addresses are 20-byte values so they
# encode exactly as Solidity's `address` under abi.encodePacked.
_CLIENTS = [
    "0x0000000000000000000000000000000000000001",
    "0x00000000000000000000000000000000000000ff",
    "0xdeadbeefdeadbeefdeadbeefdeadbeefdeadbeef",
]
_ROUNDS = [0, 1, 7, 4_294_967_295]
_SEEDS = [0, 1, 42, 2**32 - 1]
_INDEX_SETS = [
    [0],
    [0, 1],
    [1, 2, 3],
    [0, 1, 2, 3],
    [5, 3, 1, 9, 7],
    list(range(8)),
    list(range(13)),
    [10, 20, 30, 40, 50, 60, 70, 80, 90, 100],
]


def _hex(value: bytes) -> str:
    """Render bytes as a 0x-prefixed hex string."""
    return "0x" + value.hex()


def _fake_hash(tag: int) -> bytes:
    """A deterministic stand-in for a real update or checkpoint digest."""
    return bytes([tag % 256]) * 32


#: Settlement scenarios exercised by the differential suite. Each entry is
#: ``(budget, [(u, rho, cluster_id), ...], {cluster_id: nu_C})``.
#:
#: Chosen to cover both sides of the cap: scenarios where ``nu_C`` exceeds the
#: members' combined score (cap inactive — the ordinary case under submodular
#: valuation) and scenarios where it does not (cap binds, which is the residual
#: estimation-error regime the cap exists for).
_SETTLEMENT_SCENARIOS: list[tuple[int, list[tuple[int, int, int]], dict[int, int]]] = [
    # 1. Singletons, equal scores. Cap exactly non-binding by construction.
    (1_000_000_000, [(1_000_000, 1_000_000, i) for i in range(4)],
     dict.fromkeys(range(4), 1_000_000 * 1_000_000)),
    # 2. Singletons, unequal scores.
    (1_000_000_000,
     [(1_000_000, 1_000_000, 0), (3_000_000, 1_000_000, 1), (500_000, 800_000, 2)],
     {0: 1_000_000 * 1_000_000, 1: 3_000_000 * 1_000_000, 2: 500_000 * 800_000}),
    # 3. Cluster of two, cap generous — does not bind.
    (1_000_000_000,
     [(1_000_000, 500_000, 0), (1_000_000, 500_000, 0), (2_000_000, 1_000_000, 1)],
     {0: 4_000_000 * 1_000_000, 1: 2_000_000 * 1_000_000}),
    # 4. Cluster of two, cap tight — binds and scales both members down.
    (1_000_000_000,
     [(1_000_000, 1_000_000, 0), (1_000_000, 1_000_000, 0), (1_000_000, 1_000_000, 1)],
     {0: 500_000 * 1_000_000, 1: 1_000_000 * 1_000_000}),
    # 5. Cluster of three, cap binds hard.
    (1_000_000_000,
     [(2_000_000, 900_000, 0), (1_500_000, 900_000, 0), (1_000_000, 900_000, 0),
      (3_000_000, 1_000_000, 1)],
     {0: 1_000_000 * 900_000, 1: 3_000_000 * 1_000_000}),
    # 6. Every client in one cluster (docs/PLAN.md §11 edge case).
    (1_000_000_000, [(1_000_000, 1_000_000, 0) for _ in range(5)],
     {0: 2_000_000 * 1_000_000}),
    # 7. A zero-utility client alongside contributors.
    (1_000_000_000,
     [(0, 1_000_000, 0), (1_000_000, 1_000_000, 1), (2_000_000, 1_000_000, 2)],
     {0: 0, 1: 1_000_000 * 1_000_000, 2: 2_000_000 * 1_000_000}),
    # 8. Asymmetric cluster: one large member, one small.
    (500_000_000,
     [(5_000_000, 1_000_000, 0), (100_000, 1_000_000, 0), (1_000_000, 1_000_000, 1)],
     {0: 2_000_000 * 1_000_000, 1: 1_000_000 * 1_000_000}),
]


def _settlement_vectors() -> dict[str, Any]:
    """Compute settlement vectors with Python as the reference implementation."""
    budgets: list[int] = []
    us: list[list[int]] = []
    rhos: list[list[int]] = []
    cluster_ids: list[list[int]] = []
    cluster_id_lists: list[list[int]] = []
    cluster_nus: list[list[int]] = []
    raws: list[list[int]] = []
    caps: list[list[int]] = []
    payouts: list[list[int]] = []

    for budget, clients, cluster_scores in _SETTLEMENT_SCENARIOS:
        params = EconomicParams(
            budget=budget,
            bond=1,
            min_bond=0,
            slash_fraction_ppm=0,
            escrow_window=1,
            delay_cost_ppm=0,
            challenge_bond=0,
        )
        entries = [
            SettlementInput(client_id=i, u=u, rho=rho, cluster_id=cid)
            for i, (u, rho, cid) in enumerate(clients)
        ]
        ordered_clusters = sorted(cluster_scores)
        clusters = [ClusterInput(cid, cluster_scores[cid]) for cid in ordered_clusters]
        result = compute_capped_payouts(entries, clusters, params)

        budgets.append(budget)
        us.append([c[0] for c in clients])
        rhos.append([c[1] for c in clients])
        cluster_ids.append([c[2] for c in clients])
        cluster_id_lists.append(ordered_clusters)
        cluster_nus.append([cluster_scores[cid] for cid in ordered_clusters])
        raws.append([result.raw[i] for i in range(len(clients))])
        caps.append([result.caps[cid] for cid in ordered_clusters])
        payouts.append([result.payouts[i] for i in range(len(clients))])

    return {
        "settleCount": len(_SETTLEMENT_SCENARIOS),
        "settleBudgets": budgets,
        "settleU": us,
        "settleRho": rhos,
        "settleClusterIds": cluster_ids,
        "settleClusterIdList": cluster_id_lists,
        "settleClusterNu": cluster_nus,
        "settleRaw": raws,
        "settleCaps": caps,
        "settlePayouts": payouts,
    }


def build_vectors() -> dict[str, Any]:
    """Construct every differential vector.

    Returns:
        A JSON-serialisable mapping with one list per vector family.
    """
    commit_clients: list[str] = []
    commit_rounds: list[int] = []
    commit_update_hashes: list[str] = []
    commit_checkpoint_hashes: list[str] = []
    commit_seed_hashes: list[str] = []
    commit_digests: list[str] = []
    commit_dispute_digests: list[str] = []

    for i, client in enumerate(_CLIENTS):
        for j, round_id in enumerate(_ROUNDS):
            seed = _SEEDS[(i + j) % len(_SEEDS)]
            update_hash = _fake_hash(i + 1)
            checkpoint_hash = _fake_hash(i + 100)
            commitment = build_commitment(
                update_hash=update_hash,
                checkpoint_hash=checkpoint_hash,
                seed=seed,
                round_id=round_id,
                pubkey=bytes.fromhex(client[2:]),
                merkle_root=build_root([1, 2, 3]),
                declared_size=3,
            )
            commit_clients.append(client)
            commit_rounds.append(round_id)
            commit_update_hashes.append(_hex(update_hash))
            commit_checkpoint_hashes.append(_hex(checkpoint_hash))
            commit_seed_hashes.append(_hex(hash_seed(seed)))
            commit_digests.append(_hex(commitment.digest))
            commit_dispute_digests.append(_hex(commitment.dispute_digest))

    leaf_indices = [0, 1, 2, 255, 256, 2**32, 2**64]

    merkle_targets: list[int] = []
    merkle_roots: list[str] = []
    merkle_proofs: list[list[str]] = []
    for indices in _INDEX_SETS:
        root = build_root(indices)
        for target in sorted(set(indices)):
            merkle_targets.append(target)
            merkle_roots.append(_hex(root))
            merkle_proofs.append(
                [_hex(node) for node in build_proof(indices, target)]
            )

    # Flat parallel arrays: forge-std's JSON reader resolves a path to exactly
    # one value, so arrays-of-objects with a `[*]` wildcard are not usable.
    return {
        "_comment": (
            "Generated by backend.protocol.golden. Python is the reference "
            "implementation; Solidity must reproduce every value bit-for-bit. "
            "Do not hand-edit."
        ),
        "seeds": _SEEDS,
        "seedHashes": [_hex(hash_seed(seed)) for seed in _SEEDS],
        "commitClients": commit_clients,
        "commitRounds": commit_rounds,
        "commitUpdateHashes": commit_update_hashes,
        "commitCheckpointHashes": commit_checkpoint_hashes,
        "commitSeedHashes": commit_seed_hashes,
        "commitDigests": commit_digests,
        "commitDisputeDigests": commit_dispute_digests,
        "leafIndices": leaf_indices,
        "leafHashes": [_hex(leaf_hash(index)) for index in leaf_indices],
        "merkleTargets": merkle_targets,
        "merkleRoots": merkle_roots,
        "merkleProofs": merkle_proofs,
        **_settlement_vectors(),
    }


def main(output: Path = DEFAULT_OUTPUT) -> int:
    """Write the vector file.

    Args:
        output: Destination path.

    Returns:
        Process exit code.
    """
    vectors = build_vectors()
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(vectors, indent=2, sort_keys=True) + "\n")

    counts = {k: len(v) for k, v in vectors.items() if isinstance(v, list)}
    print(f"wrote {output}")
    for name, count in sorted(counts.items()):
        print(f"  {name}: {count}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
