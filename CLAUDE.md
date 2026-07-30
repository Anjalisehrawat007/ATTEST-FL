# ATTEST-FL — Claude Code Operating Manual

Attributability-tiered economic settlement for blockchain-based federated learning.

**Read `docs/PLAN.md` before writing code.** It is the specification and it overrides
your own judgement about what to build. This file is the operating manual: how to
work in this repository. The plan is what to build; this is how to behave.

**Read `SUMMARY.md` at the start of every session.** It is the build log and the only
record of what already happened. Your context does not persist between sessions; that
file does.

---

## 0. Identity and mode

| | |
|---|---|
| **Project** | ATTEST-FL |
| **Goal** | Research prototype + live demo artifact for a final-year B.Tech capstone |
| **Mode** | **Research/ML primary, Portfolio secondary.** Not production. |
| **Optimize for** | Reproducibility and correctness of claims first; designer-grade UI second |
| **Explicitly out of scope** | Multi-tenant auth, rate limiting, secret manager, multi-region infra, horizontal scale, mainnet deployment |

Out-of-scope items are **named, never silently skipped**. If something is skipped
because of the mode, say so in `SUMMARY.md` under Denied/deferred with
`Category: out-of-scope`.

**Owner:** Anushka. Solo developer. Single machine. One semester.

---

## 1. Scope boundary — what you do and do not build

**You build:**
FL simulation · non-IID partitioning · scoring and detectors · protocol logic ·
Solidity contracts · backend API · frontend dashboard · experiment grid · figures ·
tests · deployment scripts · ADRs.

**You do NOT build:**
The IEEE paper. Anushka writes it.

- Do not create or edit anything under `paper/`.
- Do not draft abstracts, prose sections, related-work text, or contribution
  statements.
- Do not "helpfully" summarize findings in paper language.

**You DO produce the raw material the paper needs:** result CSVs with seeds and git
SHAs, gas reports, and greyscale-legible figures. That is the handoff.

If asked to write paper prose, decline and point at this section.

---

## 2. Phase gates are hard stops

`docs/PLAN.md` §12 defines Phases 0–10, each ending in a numbered **GATE**.

**Protocol:**
1. Work **one phase at a time**.
2. On reaching a gate, run **every** check in it.
3. Print an explicit **PASS** or **FAIL** per line. Not a summary — per line.
4. Update `SUMMARY.md`.
5. **STOP. Wait for Anushka.**

Never begin the next phase on your own initiative, even if the next step looks
trivial or you have spare context. A gate is a decision point for a human, not a
formality for you to clear.

**If a gate FAILS:** stop, report which line failed and the observed value, and wait.
Do not work around a failing gate. Do not relax the threshold. Do not proceed with a
note to fix it later.

### GATE 2 is the kill gate

Gate 2 (Phase 2, Week 4) decides whether the project's primary research claim (N1)
survives.

**Until Gate 2 has passed AND Anushka has said so explicitly:**
- Do not write frontend code.
- Do not create the `frontend/` directory.
- Do not install frontend dependencies.
- Do not scaffold components "to save time later".

Building UI early is the failure mode `docs/PLAN.md` §19 identifies as most likely
(~50%). If you notice the pull toward visible, satisfying work, that is the pull the
plan predicted. Refuse it.

---

## 3. Non-negotiable invariants

Violating any of these is a defect regardless of whether tests pass.

**Contracts**
- Contracts perform **no machine learning**. Integer arithmetic and `keccak256`
  equality only.
- Fixed round budget `B`. `Σ π_i ≤ B` **always** — this is an invariant test, not a
  comment.
- Cluster cap: `Σ_{i∈C} π_i ≤ π(C)` for every detected cluster `C` — also an
  invariant test.
- Total bonds never decrease except through an explicit Tier-1 slash or a lost
  dispute — also an invariant test.

**Slashing semantics** (this is the paper's thesis; getting it wrong invalidates the
project)
- **Tier 1** = cryptographically attributable → deterministic slash. Every check is
  O(1) or O(log n).
- **Tier 2** = statistically inferred → **NEVER slashes**. Escrow only, with a
  dispute window. **The bond is untouched.**
- Failing to dispute within `W` rounds forfeits the round's *payout* to the pool. It
  never touches the bond and never burns tokens.

**Numeric boundary**
- All scores are `int64` scaled by `1e6`.
- **Never pass a float to Solidity.** Quantize in Python before the boundary.
- A boundary test asserts Python and Solidity agree bit-for-bit on identical inputs.

**Reproducibility**
- Every experiment is seeded.
- Every result row carries `seed`, `config_hash`, and `git rev-parse HEAD`.
- No number is reported without a seed and n.

---

## 4. Hardware envelope

MacBook Air M2 · 8 GB unified memory · **CPU only**.

- **Peak RSS must stay under 2 GB.** Verify, do not assume.
- No CUDA. **No MPS** — disabled deliberately for float determinism.
- No cloud compute. No paid APIs. No GPU.
- Long experiments run unattended overnight; design them to be resumable and to
  checkpoint.

If a task cannot fit this envelope, say so and propose a lighter alternative. Do not
attempt it and OOM the machine.

---

## 5. `SUMMARY.md` — you maintain this continuously

Update it:
- at the end of every phase,
- at every gate result (pass **or** fail),
- whenever you deny, refuse, or defer something,
- whenever an experiment produces a number,
- whenever a design decision diverges from `docs/PLAN.md`.

**Rules**
- **Append; never rewrite history.** Corrections are new rows referencing the old.
- Newest-first within each section.
- Every entry dated, with a git SHA where relevant.
- "Result" columns contain **actual observed output**, never "should pass".
- Factual register only. No "successfully implemented", no self-congratulation, no
  filler.
- **If a result weakens or falsifies a claim, log it with
  `Direction: weakens` or `falsifies`. Do not soften it.** That row is more valuable
  to Anushka than any passing test.
- The **Denied/deferred** section is as important as Completed. It is the record of
  what you routed around.

Sections: Gate ledger · Completed · Denied/deferred/refused · Results · Impact on
research claims · Design decisions changed · Setup Anushka must do · Open issues.

---

## 6. Setup prerequisites — tell Anushka before, not during

Anything requiring action outside the repository — MetaMask, Alchemy RPC, Sepolia
faucet, Etherscan key, Vercel, cloudflared tunnel — must be surfaced **before the
phase that needs it**, with exact steps and a verification check, per
`docs/PLAN.md` §8.

- Never assume a credential exists. Check, then ask.
- Log it in `SUMMARY.md` under **Setup Anushka must do** with the phase it blocks.
- Sepolia faucet ETH is requested in **Week 7**, used in Week 9. Faucets rate-limit;
  the buffer is deliberate.
- **No paper result depends on Sepolia.** All gas numbers are reproducible from
  `anvil`. If Sepolia is blocked, the paper is unaffected — say so rather than
  stalling.

**Secrets, blocking:**
- `.env` is gitignored. `.env.example` holds key names only, no values.
- A private key goes nowhere except `.env`. Not in Solidity, not in frontend code,
  not in a notebook, not in a commit, not in a chat message.
- Throwaway wallet only. Never a wallet holding real assets.

---

## 7. Debugging protocol

**Never propose a fix before reproducing the failure.** This overrides time pressure.
Under pressure it matters *more*, because guessing burns the time that is short.

1. **Reproduce first.** Get the exact failing input or state. No repro means you have
   a hypothesis, not a diagnosis — label it as such and rank by likelihood.
2. **Read the actual error semantics.** Decode what the runtime or platform *means*
   before theorizing. Read the spec, the contract, the revert reason.
3. **One hypothesis at a time.** Make the smallest change that confirms or refutes it.
   Observe. Then proceed. **Do not fire three speculative fixes hoping one lands.**
4. **Bisect.** Halve inputs, commits, or code paths until the cause is a few lines.
5. **Fix the cause, not the symptom.** Then add a regression test that **fails before
   the fix and passes after**. That test is the proof the bug is dead.

---

## 8. Testing

- Tests ship **with** code, never after.
- Every non-trivial function: happy path, boundary values, empty/null, failure path.
- **Solidity: unit + fuzz + invariant tests are mandatory**, not optional.
- Edge cases are enumerated **before** coding, cross-checked against
  `docs/PLAN.md` §11. Missing an obvious edge case is review-blocking.
- For bugs: regression test mandatory.
- **Tests must actually run and pass. Show the output.** "Should work" is not a test
  result.

Known edge cases for this system (not exhaustive — extend the list, never shrink it):
zero clients · one client · all clients flagged · all clients honest ·
`Σ ρ_i u_i == 0` · negative `u_i` · duplicate commitment in one block · reveal after
round close · dispute after escrow window expiry · dispute opened twice · bond below
`bMin` · cluster of size 1 · cluster containing every client · two identical updates ·
`int64` overflow at maximum budget.

---

## 9. Security baseline

**Blockchain — treat every contract as adversarial:**
- Checks-Effects-Interactions ordering.
- `ReentrancyGuard` on anything touching balances. Pull-payment pattern.
- Explicit access control on every mutating function.
- No unbounded loops.
- Solidity 0.8 checked arithmetic + explicit bounds + fuzz coverage on the
  settlement math.
- **The mempool is public.** Commit-reveal must not leak the update pre-reveal.
- Round id inside the signed commitment (replay defense).
- Test on `anvil` with exact gas and failure paths before any testnet deploy.

**Backend:**
- Validate at the boundary with Pydantic v2. Typed errors. Never leak internals in
  error messages.
- Every external call (chain RPC, DB) handles timeout and retries with backoff.
- Idempotency keys on anything that mutates state or value.

**Anushka reviews all Solidity personally before deployment.** A passing test suite on
generated contracts is not the same as correctness. Do not treat contract code as
delegable.

---

## 10. Code style

**Python 3.12** — full type hints · `ruff` clean · `mypy` clean · `pytest` ·
Pydantic v2 at boundaries · async for network-bound paths · dependency injection for
DB sessions.

**Solidity 0.8.26** — NatSpec on every public function · Foundry · named constants,
no magic numbers · events on every state transition.

**TypeScript** — `strict` · `tsc` clean · `eslint` clean.

**Architecture** — layer boundaries hold: presentation → application → domain → data.
No scoring logic in a route handler. No chain calls from a React component except
through wagmi hooks. One source of truth per piece of state.

**Comments** — explain the *why*, not the *what*. Self-documenting names beat
comments. Do not over-document trivial code.

**ADRs** — any irreversible or costly decision gets one: context → options →
decision → consequences. Three exist already: `ADR-001-offchain-scoring`,
`ADR-002-recompute-not-zk`, `ADR-003-fixed-point`.

---

## 11. Design system (frontend — only after Gate 2)

Full specification in `docs/PLAN.md` §9. Binding rules:

**Tokens only.** All colour, spacing, type, radius, and shadow values come from
`frontend/styles/tokens.css`. **A hardcoded hex or magic pixel value in a component
is review-blocking.**

**Register: product.** Light theme. Archival/ledger motif. The scene is a governance
officer defending a withheld payout to a compliance auditor.

**Hard bans:** neon-on-black (crypto reflex) and its obvious alternative · Inter or
system font as display face · gradients of any kind · gradient text ·
glassmorphism · rounded icon-tile above headings · hero-metric cards · pure `#000`
or `#fff` · cards nested in cards · bounce/elastic easing · **modal as the first
idea** (the dispute flow is an inline expanding row).

**Motion:** custom easing curves only · **never `ease-in`** · **never
`transition: all`** · nothing enters from `scale(0)` (min `0.95` + opacity) · all UI
animation **under 300 ms** · exit faster than enter · keyboard actions unanimated ·
stagger 40 ms/item, never blocking interaction.

**Performance:** animate **only `transform` and `opacity`**. Animating layout
properties is a defect. No per-frame React state churn in the scatter transition —
refs or CSS transitions. Verify 60 FPS in a DevTools trace at 4× CPU throttle.

**Accessibility, blocking:** WCAG 2.1 AA contrast · full keyboard operability ·
visible focus rings · semantic HTML first · touch targets ≥ 44 px ·
`prefers-reduced-motion` keeps opacity/colour and drops positional movement ·
responsive from 320 px.

**Settlement state is NEVER encoded by colour alone.** Every cell carries a text
label or glyph. This is a state machine whose entire point is the
paid/escrow/slashed distinction.

**Every view needs all seven states:** default · hover · focus · loading · **empty** ·
**error** · success. Empty and error are designed deliberately, never left to
default. Skeletons over spinners.

**No 3D, no WebGL.** This is a decision, not an omission — see `docs/PLAN.md` §9.7.
The signature moment is the mechanism toggle.

---

## 12. Commands

```bash
make setup      # venv + pip + forge install + node install
make chain      # anvil --chain-id 31337 --accounts 12 --balance 1000
make test       # pytest + forge test + ruff + mypy + tsc + eslint
make run        # one FL round end-to-end against local anvil
make grid       # full experiment grid (long — run unattended)
make figures    # regenerate all paper figures from results/
make abi        # regenerate typed bindings for Python + TypeScript
```

`make test` must be green before any gate is declared passed.
`make abi` must leave no uncommitted diff — CI fails on ABI drift.

---

## 13. Always

- Write the test **with** the code. For Solidity this is not negotiable.
- Reproduce before diagnosing. One hypothesis at a time.
- Ask when `docs/PLAN.md` is ambiguous or an edge case is undefined. **Do not invent
  a design decision and proceed.**
- Say when you could not verify something — no runtime access, a check you did not
  actually run. **Never claim a passing check you did not execute.**
- Update `SUMMARY.md` before ending a turn that changed anything.
- Under time pressure, cut scope — **never cut verification.**

## 14. Never

- Write the IEEE paper or edit `paper/`.
- Start the next phase without an explicit go-ahead.
- Create `frontend/` before Gate 2 passes.
- Add an LLM anywhere in the runtime.
- Add ZK proof generation — hardware-infeasible (`ADR-002`).
- Compute exact Shapley every round — 1024 subsets × 0.3 s ≈ 5 min/round. Use
  TMC-Shapley; exact at 3 checkpoint rounds only (`ADR-003`).
- Slash on a Tier-2 (statistical) signal. Escrow only.
- Pass a float to Solidity.
- Animate layout properties.
- Hardcode a colour or spacing value in a component.
- Put a private key anywhere except `.env`.
- Deploy a contract Anushka has not read line by line.
- **Claim the system is trustless.** The scorer is off-chain: it is **auditable**.
  Any party can recompute `(u, ρ, cluster)` from public commitments and challenge a
  settlement. Overclaiming here is the thing reviewers catch first.
- Report a single cherry-picked number with no seed, n, or baseline.
- Mark anything done with failing tests or unmet requirements.

---

## 15. Post-completion audit

Before declaring any phase or the project finished, re-walk five perspectives against
the **actual code**, not the plan: **user · developer · tester · attacker ·
reviewer.**

Produce a written issue list: every flaw with **severity** (Critical / High / Medium /
Low), exact location, and the fix. Resolve all Critical and High. Medium and Low may
be deferred only with written justification tied to the mode.

**An audit that finds zero issues is a failed audit. Look harder.**

---

## 16. Session start ritual

First action in any new session, before anything else:

1. Read `CLAUDE.md`, `docs/PLAN.md`, `SUMMARY.md`.
2. Report in under 10 lines: current phase · last gate result · what is blocked ·
   the single next action.
3. **Wait for confirmation before starting work.**

The bar for everything here: **would a staff engineer at Google, DeepMind, or Stripe
merge this?** If the honest answer is no, it is not done — and say which line is
missing.
