# ADR-001 — Scoring runs off-chain; the contract settles only

**Status:** Accepted (recorded Phase 0, 2026-07-30)
**Source:** `docs/PLAN.md` §3 (gas evidence), §5 (architecture invariant), §6.1
(round protocol), §6.2 (settlement rule). This ADR records a decision already
fixed in the plan; it introduces nothing new.

---

## Context

The settlement mechanism needs three per-client quantities each round: marginal
utility `u_i`, redundancy discount `ρ_i`, and a latent cluster assignment. All
three are floating-point machine-learning computations over full update vectors.

The obvious blockchain-native design computes them on-chain, so that no party
has to be trusted. `docs/PLAN.md` §3 records the measured gas cost of that
design:

| Work | Gas |
|---|---|
| On-chain aggregation, 10 parameters | ~393 K |
| On-chain aggregation, 100 parameters | ~2.4 M |
| On-chain aggregation, 1 000 parameters | ~22.9 M |
| On-chain aggregation, 100 000 parameters | ~2.4 **billion** |
| Registration / staking | flat ~45 373 |
| Reward distribution | flat ~219 961 |

The block gas limit is ~30 M. Prior BCFL systems report ~1.39 M gas for a
weight-hash submission and ~2.15 M for contract deployment.

LeNet-5 is ≈61.7 K parameters (`docs/PLAN.md` §7). On-chain aggregation at that
scale sits far past the block gas limit — not expensive, but impossible.

## Options considered

1. **Score on-chain.** Ruled out by the table above: the parameter counts this
   project actually uses exceed the block gas limit by orders of magnitude.
2. **Score off-chain, prove correctness with a ZK proof of training.** Ruled
   out on hardware grounds — see `ADR-002`.
3. **Score off-chain, commit the scorer to its inputs, and make the result
   challengeable on-chain.** Chosen.

## Decision

Scoring runs off-chain in Python. The contracts perform **no machine learning**:
integer arithmetic and `keccak256` equality only (`docs/PLAN.md` §5, stated
there as an architectural invariant).

The scorer posts `(u_i, ρ_i, clusterId_i, flag_i, inputSetHash)` on-chain
(`docs/PLAN.md` §6.1 phase 6). `inputSetHash` commits the scorer to the exact
set of revealed updates it scored.

Settlement itself stays on-chain, in the flat-cost region: integer payout under
a fixed round budget `B` with the cluster cap applied (`docs/PLAN.md` §6.2).

## Consequences

**The system is auditable, not trustless.** `docs/PLAN.md` §3 states this as a
mandatory honesty clause: any party can recompute `(u, ρ, cluster)` from public
commitments and CAS blobs and challenge a settlement on-chain. Claiming
trustlessness is identified in §3 and §11 (reviewer perspective) as the
overclaim reviewers catch first. This constraint propagates to CLAUDE.md §14
and to the paper's limitations section (`docs/PLAN.md` §12 Gate 10).

**`inputSetHash` is load-bearing.** It is the difference between "auditable" and
"trusted" (`docs/PLAN.md` §6.1). Without it a malicious scorer could post a
fabricated score set over an undisclosed input set, which `docs/PLAN.md` §11
lists under the attacker perspective.

**Settlement cost stays flat in `n`.** The mechanism lives in the ~45 K/~220 K
region of the table, not the aggregation region. Gas-vs-`n` is RQ5
(`docs/PLAN.md` §13) and is measured, not assumed.

**A float boundary now exists** between the off-chain scorer and on-chain
settlement. That boundary is governed by `ADR-003`.

**Collusion between the scorer and a client is mitigated, not eliminated** —
`docs/PLAN.md` §4 lists it as explicitly out of scope and requires it be named
rather than hidden.
