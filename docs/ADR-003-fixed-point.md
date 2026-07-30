# ADR-003 — All scores cross the chain boundary as `int64` scaled by `1e6`

**Status:** Accepted (recorded Phase 0, 2026-07-30)
**Source:** `docs/PLAN.md` §6.4 (fixed-point convention), §6.2 (settlement
rule), §11 (developer perspective), §19 risk 9. This ADR records a decision
already fixed in the plan; it introduces nothing new.

> **Numbering note.** `docs/PLAN.md` §10 and CLAUDE.md §10 name this file
> `ADR-003-fixed-point.md`, while CLAUDE.md §14 and `docs/PLAN.md` §16 cite
> "ADR-003" for a *different* decision — TMC-Shapley vs exact Shapley. That
> second decision is scheduled for Week 3 (`docs/PLAN.md` §13, §19 risk 8),
> i.e. Phase 1, and is **not** recorded here. The collision is logged in
> SUMMARY.md under Open issues and needs Anushka's ruling on a number.

---

## Context

`ADR-001` places scoring off-chain in Python and settlement on-chain in
Solidity. That creates a numeric boundary. The scorer produces floating-point
quantities:

```
u_i  = leave-one-out utility on the held-out validation shard
ρ_i  = (1 + Σ_{j≠i} sim(i,j)^γ)^(-1)          redundancy discount
π_i  = B · ρ_i·u_i / Σ_j ρ_j·u_j
```

Solidity has no floating-point type. `docs/PLAN.md` §6.4 names the failure mode:
passing floats is the single most common source of silent settlement drift in
this class of system. §19 lists float drift between Python scoring and Solidity
settlement as risk 9, likelihood ~25%, impact High.

Silent is the operative word. The drift does not raise an error; it changes who
gets paid.

## Options considered

1. **Pass floats across the boundary and round in Solidity.** Not possible —
   Solidity has no float type — and the encoding workarounds reintroduce the
   drift this decision exists to remove.
2. **Fixed-point, quantized on the Solidity side.** Puts conversion logic in the
   contract, which conflicts with the `docs/PLAN.md` §5 invariant that
   contracts do integer arithmetic and hash equality only.
3. **Fixed-point, quantized in Python before the boundary.** Chosen.

## Decision

All scores are `int64` scaled by `1e6`. Quantization happens in Python
**before** the chain boundary (`docs/PLAN.md` §6.4). No float ever crosses into
Solidity — stated as an architectural invariant in `docs/PLAN.md` §5 and as a
standing prohibition in CLAUDE.md §3 and §14.

Rounding error is folded into `ε` and reported (`docs/PLAN.md` §6.4). Gate 3
requires the quantization round-trip error to be bounded and logged, with the
bound appearing in the paper as part of `ε` (`docs/PLAN.md` §12).

A boundary test asserts Python and Solidity agree **bit-for-bit** on identical
inputs (`docs/PLAN.md` §11 developer perspective, CLAUDE.md §3).

## Consequences

**Quantization error is not eliminated, it is accounted.** It enters the
reported `ε` rather than being hidden. `docs/PLAN.md` §12 Gate 10 requires
quantization error to be named in the paper's limitations section.

**`int64` overflow becomes an enumerated edge case.** `docs/PLAN.md` §11 lists
`int64` overflow at maximum budget among the edge cases that must each become a
named test before coding; Gate 3 requires all of them to pass. Solidity 0.8
checked arithmetic plus explicit bounds plus fuzz coverage on the settlement
math is the mitigation (`docs/PLAN.md` §11, attacker perspective).

**Division by zero is a live case, not a theoretical one.** The settlement rule
divides by `Σ_j ρ_j·u_j`; `docs/PLAN.md` §11 lists `Σ ρ_i u_i == 0` explicitly,
alongside negative `u_i` for a genuinely harmful update.

**The boundary test is the trigger for risk 9.** `docs/PLAN.md` §19 names the
boundary test failing as the trigger condition — it is the detector for a class
of bug that is otherwise silent.
