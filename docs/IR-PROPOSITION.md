# IR Proposition — formal statement and assumptions

Mathematical statement and proof obligations only. Interpretation, motivation
and significance belong to the paper and are deliberately absent (CLAUDE.md §1,
decision B1). Executable form: `backend/protocol/ir.py`.

---

## Notation

| Symbol | Meaning | Domain |
|---|---|---|
| `n` | number of registered clients | `n ≥ 1` |
| `π_i` | round payout to client `i` | `int64`, scaled `1e6` |
| `B` | fixed round budget | `int64`, `B ≥ 0` |
| `b` | posted bond per client | `int64`, `b ≥ bMin` |
| `bMin` | floor bond | `int64 ≥ 0` |
| `σ` | slash fraction | ppm, `σ ∈ [0, 1e6]` |
| `W` | escrow window, in rounds | `int ≥ 0` |
| `c` | per-round opportunity cost of delayed settlement | ppm `≥ 0` |
| `c_train` | client's local training cost | `int64 ≥ 0` |
| `p_i` | `Pr[client i is falsely flagged]` | ppm, `∈ [0, 1e6]` |
| `L` | loss suffered by an honest client when falsely flagged | `int64 ≥ 0` |

No numeric values are fixed here. `docs/PLAN.md` specifies none, and defaults
are not invented (decision B2).

## Definition 1 — Fault attributability

A fault is **attributable** iff a verifier holding only public data
(commitments, reveals, round ids, Merkle roots) can decide it with a
deterministic predicate. `docs/PLAN.md` §2 fixes the attributable set as
`{T1.1, T1.2, T1.3, T1.4}`.

A fault is **inferred** iff its verdict is produced by a statistical detector
over submitted update vectors.

## Definition 2 — Mechanism loss

For an honest client falsely flagged:

```
L_threshold = σ · b            (bond confiscation, unrecoverable)
L_attest    = c · W            (settlement delay, recoverable on dispute)
```

`L_attest` is independent of `b`.

## Definition 3 — Individual rationality

Client `i` participates iff

```
E[π_i] − c_train − p_i · L ≥ 0                                        (IR)
```

## Proposition 1 — IR failure under threshold slashing

If `L = σ·b` and `b ≥ bMin`, then (IR) fails whenever

```
p_i > (E[π_i] − c_train) / (σ · b)
```

Since the right-hand side is decreasing in `b`, and `b` is bounded below by
`bMin`, the admissible false-flag rate is bounded above by
`(E[π_i] − c_train) / (σ · bMin)`.

**Proof obligation:** algebraic rearrangement of (IR). No empirical input.

## Proposition 2 — IR under ATTEST-FL

If `L = c·W`, then (IR) fails whenever

```
p_i > (E[π_i] − c_train) / (c · W)
```

and the bound is **independent of `b`**.

**Corollary 2.1.** For any `p_i ∈ [0, 1]`, (IR) holds whenever
`c·W ≤ E[π_i] − c_train`. The condition does not involve `p_i`, so it holds
*regardless of detector error rate*.

**Proof obligation:** algebraic rearrangement, plus `p_i ≤ 1`.

## Proposition 3 — Separation

Under identical `E[π_i]`, `c_train` and `p_i`, ATTEST-FL admits a strictly
larger feasible region than threshold slashing iff

```
c · W < σ · b
```

**Recorded honestly:** this is a statement about chosen parameters, not an
empirical finding. Its empirical content lies entirely in `p_i`, which is
measured, and in the value-weighting of `p_i` across clients. Consistent with
the A2 decision, any reported comparison is a curve over `σb : cW`, never a
single invented parameter point.

## Assumptions (all load-bearing)

| # | Assumption | Where enforced or checked |
|---|---|---|
| A1 | Tier-2 verdicts never reduce a bond | `BondLedger.slash` requires a `SlashReason`; no Tier-2 reason exists |
| A2 | An honest client always wins a recomputation dispute | Requires bit-for-bit replay — `challenger.py`, Gate 3 line 2 |
| A3 | Disputes are opened within `W`; otherwise the *payout* only is forfeited | `ClientRound.open_dispute` / `expire_escrow` |
| A4 | Registration is permissioned; identities are legitimate but may be strategically partitioned | `docs/PLAN.md` §4, stated as a limitation |
| A5 | Clients are rational, not merely Byzantine | `docs/PLAN.md` §4 |
| A6 | `E[π_i]` is computed under budget balance `Σ π_i ≤ B` | `compute_payouts`, invariant test |
| A7 | All quantities are `int64` scaled `1e6`; no float crosses the boundary | ADR-003, `quantize.py`, invariant test |
| A8 | `p_i` is estimated from an all-honest population, so every flag is false | Phase 2 / 2B measurement design (decision A3) |

**A2 is the sharpest.** If replay were non-deterministic, an honest client
could lose a dispute, `L_attest` would silently include `σ·b`, and Proposition 2
would be false. Gate 3 line 2 is therefore a precondition of the proposition,
not a routine test.

## Open

`E[π_i]` and `c_train` are not yet measured; `p_i` is measured in Phases 2/2B.
Numeric evaluation of Propositions 1–3 is deferred until those exist. No
numbers appear in this document, by design.
