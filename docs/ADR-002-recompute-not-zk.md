# ADR-002 — Disputes resolve by one-step recomputation, not ZK proofs

**Status:** Accepted (recorded Phase 0, 2026-07-30)
**Source:** `docs/PLAN.md` §2 (N2), §6.1 (round protocol phase 9), §6.3
(slashing state machine), §7 (excluded technologies). This ADR records a
decision already fixed in the plan; it introduces nothing new.

---

## Context

`ADR-001` puts scoring off-chain, so a Tier-2 (statistically inferred) flag
carries no cryptographic proof of misbehaviour. The mechanism therefore needs a
way for a flagged client to establish that its update was genuine — otherwise
the escrow decision is final on the strength of a statistic alone, which is
exactly the failure this project exists to attack.

The cryptographically complete answer is a zero-knowledge proof of training:
the client proves it ran the claimed computation. `docs/PLAN.md` §2 (N2) records
why that is not available here — ZK proof-of-training is infeasible on 8 GB with
no GPU. Purpose-built work in this area required anomaly-aware client sampling
*plus* recursive proofs *plus* pruning-based layer selection just to make
proving affordable on real hardware.

The hardware envelope is fixed and non-negotiable: MacBook Air M2, 8 GB unified
memory, CPU only, peak RSS under 2 GB (`docs/PLAN.md` §7, CLAUDE.md §4).

## Options considered

1. **ZK proof of training.** Hardware-infeasible per above. `docs/PLAN.md` §7
   lists ZK-SNARK proving under explicitly excluded technologies.
2. **Trust the detector; slash on a statistical flag.** This is the baseline the
   project is arguing against. `docs/PLAN.md` §2 (N1, N2) is the case that it
   evicts the highest-value honest clients.
3. **Interactive fraud proof by recomputation.** Chosen.

## Decision

Tier-2 flags route the payout to a time-locked escrow for `W` rounds and
**never** touch the bond (`docs/PLAN.md` §2 N2, §6.3). The flagged client may
open a **recomputation dispute**: it reveals `seed_i` plus a sampled minibatch
index set; any party recomputes **one** SGD step and submits the resulting hash;
the contract compares it to the original commitment. The loser forfeits a
challenge bond.

Cost on-chain is one hash comparison. `docs/PLAN.md` §2 states the trade
directly: a recomputation fraud proof buys attributability for the price of one
hash comparison.

**Design precedent** recorded in `docs/PLAN.md` §2 for citation: optimistic-
rollup fraud-proof windows — Arbitrum uses a 6.4-day challenge period, Optimism
uses 7 days; both resolve by interactive verification with the losing asserter's
bond slashed. This project imports that semantics into FL settlement.

## Consequences

**The escrow window `W` is a real latency cost, and it is the whole point.**
`docs/PLAN.md` §2 (N2) sets the honest client's loss term to `L = c·W`, the
opportunity cost of a `W`-round settlement delay, fully recoverable by winning a
dispute — as against `L = σ·b` under threshold slashing. `docs/PLAN.md` §6.3
flags the asymmetry as deliberate: failing to dispute within `W` costs the
round's *payout*, which is redistributed to the pool, **not** burned and **not**
taken from the bond. This bounded `L` is the mechanical reason individual
rationality is restored.

**One-step recomputation must be bit-for-bit reproducible.** This is why MPS is
disabled deliberately for float determinism (`docs/PLAN.md` §7, CLAUDE.md §4),
and it is Gate 3's second line: recomputation from `seed_i` reproduces the
committed hash bit-for-bit on an honest client, and fails on a tampered update
(`docs/PLAN.md` §12).

**Griefing via mass frivolous disputes** is handled by the challenge bond,
forfeited on loss (`docs/PLAN.md` §11, attacker perspective).

**No ZK dependency enters the repository.** CLAUDE.md §14 states this as a
standing prohibition referencing this ADR.
