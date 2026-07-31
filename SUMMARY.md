# ATTEST-FL — Build log

Maintained per CLAUDE.md §5. **Append; never rewrite history.** Corrections are
new rows referencing the old. Newest-first within each section. "Result" columns
contain actual observed output, never "should pass".

**Commit and tag ledger** (branch `main`):

| SHA | Tag | Contents |
|---|---|---|
| `48d54ba` | `phase4-settlement-complete` | SettleC + D5 cap. **Gate 4 engineering PASSED; human review pending** |
| `58c6ed2` | — | SUMMARY: Phase 4 tag and work order |
| `e9b2234` | `phase4-registry-commit-slash` | Phase 4 partial: SlashC, invariants, pinned deps |
| `1e35b31` | — | Phase 4 partial: Foundry, RegistryC, CommitC, differential framework |
| `dff87be` | — | SUMMARY: Phase 3 SHA and tag |
| `ba5e7c17ecff0129514fa11d410a196f69d7c71e` | `phase3-protocol-logic` | Phase 3 protocol logic; Gate 3 PASSED |
| `79a9e02` | — | Phase 2B per-cell progress reporting |
| `0919f22` | — | Phase 2B grid configs and partition dispatch |
| `655d8f00afdec8fb2f9a048f01ca0e56e8e9a35b` | `phase2b-balanced-partition` | Phase 2B size-balanced partitioner |
| `5a232b49ddb4588f33c9dfd12ecd43ea042993d4` | `phase2-original-dirichlet` | Phase 2 exactly as run; Gate 2 FAILED |
| `839c83311b019db4ddd6ce0ae6149ee617aced96` | — | Phase 0-1 scaffold and simulator |

**Discrepancy found and resolved 2026-07-31.** Anushka's instruction assumed a
Phase 2 commit existed to tag. **It did not** — `839c8331` is Phase 0-1 and
contains no `scoring/`, `detectors/` or `experiments/`, so tagging it
`phase2-original-dirichlet` would have pointed the tag at a commit incapable of
reproducing the Phase 2 experiment. The Phase-2-only state was therefore
reconstructed (Phase 2B additions temporarily removed from the three files that
carry them), verified, committed as `5a232b4`, and tagged; the validated Phase
2B files were then restored byte-for-byte (SHA-256 verified) and committed as
`655d8f0`.

**Reproducibility proof.** At `5a232b4`, `SimConfig` has no `partition` field
and all six Phase 2 `config_hash` values recompute **exactly** as recorded in
`results/cells/` (e.g. α=0.5 seed=0 → `db6d425ab0bd6dc5…`). At HEAD the same
logical config hashes differently (`6d7defe857c372fc…`) because the field was
added — expected and correct. **Phase 2 remains permanently reproducible via
the tag.**

**First commit: `839c83311b019db4ddd6ce0ae6149ee617aced96`** on branch `main`,
created 2026-07-30 — "Phase 0-1: Repository scaffold and deterministic FL
simulator", 29 files, 4,675 insertions. Rows written before that commit carry
`SHA: n/a (uncommitted)`; that notation is historical and is left unaltered.
**All future experiment rows carry the real git SHA** — verified: `git_sha()`
now returns `839c8331…ed96`, not the sentinel. See O-13, resolved.

---

## Gate ledger

### GATE 4 — Solidity contracts — **ENGINEERING PASSED; human review USER PENDING**
*Evaluated 2026-07-31. Tag `phase4-settlement-complete`.*

| # | Gate 4 criterion | Owner | Result | Observed |
|---|---|---|---|---|
| 1 | `forge test` fully green, including fuzz and invariant suites | Claude | **PASS** | **186 passed, 0 failed** across 13 suites |
| 2 | Every Tier-1 check is O(1) or O(log n) — **verified in the gas report** | Claude | **PASS** | `verifyInclusion` (T1.4, `O(log n)`) 3,066–3,654 gas, flat. T1.1/T1.2/T1.3 are hash and mapping compares inside `reveal`/`submitCommit` |
| 3 | Total bonds never decrease except via Tier-1 slash or lost dispute | Claude | **PASS** | `BondConservation`, `Tier2NeverSlashes`, `SettlementTier2` |
| 4 | `Σ π_i ≤ B` in **every** fuzz run | Claude | **PASS** | `BudgetBalance`, 4 invariants |
| 5 | `Σ_{i∈C} π_i ≤ π(C)` for every cluster in every fuzz run | Claude | **PASS** | `ClusterCap`, 5 invariants, with membership reconstructed from `SettleC.clusterOf` |
| 6 | Reentrancy: guard present, pull-payment used, CEI verified by reading each function | Claude | **PASS** | `ReentrancyGuard` on every value path; pull payment throughout; re-entrancy attacker test |
| 7 | `forge test --gas-report` committed to `results/gas.csv` | Claude | **PASS** | 91 rows |
| 8 | **You have read every line of Solidity yourself** | **Anushka** | **USER PENDING** | ~1,400 lines across 4 contracts. `docs/PLAN.md` §12 states generated contracts holding value are **not delegable**; this cannot be self-certified |

**GATE 4: engineering verification PASSED (7 of 7 Claude-owned lines).
Line 8 remains USER PENDING and Gate 4 is therefore not closed.** Phase 5 not
started.

**Scope of the pass, stated plainly.** Lines 1–7 attest that the contracts do
what the specification says under test. They do **not** attest that the
specification is right, nor that a human has satisfied themselves the code
holding value is correct. That is what line 8 is for, and `docs/PLAN.md` §15
warns specifically that generated Solidity is "plausible-looking wrong" often
enough to make the review non-optional.

### GATE 3 — Protocol logic in Python — **PASSED**
*Evaluated 2026-07-31. Branch `main`, HEAD at Phase 3 (uncommitted).
Decisions B1–B8 applied as approved.*

| # | Gate 3 criterion | Result | Observed |
|---|---|---|---|
| 1 | All enumerated §11 edge cases have named tests, and they pass | **PASS** | **15 of 15** named `test_01`…`test_15` in `test_edge_cases.py`, plus **15 additional** cases. §11 lists 15 items although Gate 3 says "14" — see O-16 |
| 2 | Recomputation reproduces the committed hash **bit-for-bit** on an honest client, and fails on a tampered update | **PASS** | Full replay equals `local_train` bit-for-bit across every parameter tensor; hash equality verified. Tampered commitment, wrong seed, and zero-hash all correctly fail |
| 3 | Quantization round-trip error bounded and logged | **PASS**, bound **corrected** | See below — the naive bound was false |
| 4 | IR proposition written out with all assumptions explicit | **PASS** | `docs/IR-PROPOSITION.md`: 3 definitions, 3 propositions, 1 corollary, **8 named assumptions**. Executable form `backend/protocol/ir.py`. Mathematics only, no paper prose (decision B1) |

**Verification:** `pytest` **554 passed, 0 failed** · `ruff` clean · `mypy --strict`
clean over 50 source files.

**GATE 3: PASSED.** Phase 4 not started.

#### Gate 3 line 3 found a real defect in my own bound

The quantization bound was initially documented and asserted as `0.5/SCALE`
(half a quantum). A seeded 20,000-sample sweep falsified it:

```
roundtrip_error(-728691.6839285) = 5.00003807e-07  >  5e-07
```

Half a quantum is exact only in **real** arithmetic. In float64 both
`x * SCALE` and `value / SCALE` are rounded to the nearest representable
double, contributing a *relative* term that grows with `|x|`. The corrected
bound is

```
|q^-1(q(x)) - x|  <=  0.5/SCALE + |x| * 2^-52
```

Measured behaviour: the quantum term alone holds for all `|x| <= 1e4`
(20,000-sample sweep, no violation), which covers the entire operating range of
`u_i` and `rho_i`; above roughly `|x| ~ 1e5` the relative term becomes decisive.
`roundtrip_error_bound()` returns the applicable bound, and a regression test
pins the specific violating value so the naive bound cannot return. This is the
value that feeds `epsilon` in the paper — reporting the quantum term alone
would have understated it.

#### O-17 resolved by ruling: extension, never replacement

§6.1 fixes the commitment as `keccak256(H(Δ_i) ‖ H(seed_i) ‖ t ‖ pk_i)`, while
§2 and ADR-002 specify a dispute that recomputes **one** SGD step and compares
"to the original commitment". Those are not jointly satisfiable: a one-step
result cannot be checked against a commitment binding only the finished
multi-step update.

**Anushka's ruling, implemented 2026-07-31.** The §6.1 commitment is kept
**verbatim and its semantics unchanged**. `checkpoint_hash` is bound by a
*second, independent* commitment used **exclusively** for dispute verification:

| | Formula | Used by |
|---|---|---|
| `c_i` (protocol, §6.1 **unchanged**) | `keccak256(H(Δ_i) ‖ H(seed_i) ‖ t ‖ pk_i)` | T1.1, settlement |
| `d_i` (**extension**) | `keccak256(H(checkpoint_i) ‖ H(seed_i) ‖ t ‖ pk_i)` | Tier-2 dispute only |

Verified by two separate functions — `verify_reveal` for `c_i`,
`verify_dispute_commitment` for `d_i` — so neither can be mistaken for the
other at a call site. The independence is asserted in both directions by test:
tampering with the checkpoint leaves T1.1's verdict **unchanged**, and
tampering with the update leaves the dispute commitment **unchanged**. A
further test recomputes `c_i` independently of the implementation and asserts
it equals §6.1 exactly.

`docs/PLAN.md` was **not** modified.

### GATE 2 — THE KILL GATE — **FAILED**
*Evaluated 2026-07-31. SHA: `839c83311b019db4ddd6ce0ae6149ee617aced96`.
30 cells (6 α × 5 seeds), 10 clients, 50 rounds, MNIST/LeNet-5, τ=0.04, γ=2.0,
10,000 permutations. Protocol per decision A1.*

| # | Gate 2 criterion | Result | Observed |
|---|---|---|---|
| 1 | `ρ(u_i, p_i) > 0` with p < 0.05 for ≥ 3 α values | **FAIL** | **0 of 6 α values, for all four detectors.** Best detector `cosine_threshold` reaches 0 |
| 2 | Value-weighted eviction loss higher under threshold slashing | **FAIL** | VW mean over α = **0.9833** (< 1.0). Flagging concentrates on *low*-utility clients |
| 3 | Scatter figure renders, greyscale-legible | **PASS** | `results/fig_contribution_risk.png`; marker shape + greyscale fill per α, no hue-only encoding. Visually inspected |

**`cosine_threshold`, the primary detector — Fisher-z ρ per α:**

| α | ρ (Fisher-z) | per-seed mean ± sd | p (perm) | ρ pooled | ρ partial (control n_i) | VW |
|---|---|---|---|---|---|---|
| 0.05 | +0.0384 | +0.032 ± 0.288 | 0.399 | +0.048 | −0.343 | 1.077 |
| 0.1 | −0.2938 | −0.278 ± 0.215 | 0.964 | −0.300 | −0.166 | 0.965 |
| 0.3 | **−0.7198** | −0.670 ± 0.185 | 1.000 | −0.640 | −0.261 | 0.955 |
| 0.5 | **−0.7389** | −0.695 ± 0.185 | 1.000 | −0.682 | −0.201 | 0.951 |
| 1.0 | **−0.6308** | −0.573 ± 0.277 | 1.000 | −0.633 | −0.106 | 0.954 |
| 100 | −0.1284 | −0.125 ± 0.176 | 0.784 | −0.137 | −0.116 | 0.999 |

The other three detectors show no significant positive α either (0 of 6 each);
`foolsgold` and `wef` are strongly negative at small α.

**This is a falsification, not a null result.** At α ∈ {0.3, 0.5, 1.0} the
correlation is strongly **negative** (−0.63 to −0.74) with permutation
p = 1.000 — consistent across all five seeds, in the direction *opposite* to
N1. `docs/PLAN.md` §12 anticipated exactly this: "If ρ ≤ 0 across all α: N1 is
dead."

**GATE 2: FAILED. Stopping per CLAUDE.md §2.** No threshold relaxed, no
parameter tuned, no detector swapped to obtain a pass. Phase 3 not started.

#### Independent verification before reporting

Because this is the kill gate, the statistic was re-derived outside the
pipeline. On cell α=0.5 seed=0, `scipy.stats.spearmanr` directly returns
**−0.6838**, matching the pipeline's per-seed value. The result is not an
artefact of the analysis code.

#### Diagnosis — shard size, not label specialisation, drives both variables

Measured on the same cell:

| Relationship | Spearman |
|---|---|
| `n_samples` vs `u_loss` | **+0.976** |
| `n_samples` vs `p_cosine_threshold` | **−0.690** |
| `u_loss` vs `p_cosine_threshold` | **−0.684** |

Leave-one-out utility is very nearly a pure function of shard size. Large
clients dominate the FedAvg mean, so their updates are *aligned* with it and
the divergence detector does not flag them; small clients are noisy and
divergent and are flagged constantly. The negative correlation follows by
composition.

Dirichlet(α) partitioning **couples label specialisation to shard size**:

| α | min n | max n | ratio |
|---|---|---|---|
| 0.05 | 35 | 16,452 | **470×** |
| 0.1 | 524 | 16,238 | 31× |
| 0.3 | 1,322 | 13,126 | 9.9× |
| 0.5 | 1,204 | 9,288 | 7.7× |
| 1.0 | 2,502 | 10,173 | 4.1× |
| 100 | 5,124 | 6,006 | 1.2× |

N1's premise imagines a *specialist* client — small in share but holding rare,
non-redundant cases, hence divergent **and** valuable. Under Dirichlet
partitioning the divergent client is instead simply the **data-poor** one, and
leave-one-out utility measures data *quantity* far more than data *uniqueness*.
The mechanism N1 predicts is not merely absent; it is inverted by the
confound the experimental design itself introduces.

The partial correlation controlling for `n_i` removes most of the magnitude
(−0.34 to −0.11) but **does not turn positive anywhere**, so size alone does
not explain the whole effect either.

**Not acted on.** This diagnosis suggests the design coupling might be
separable — for instance by partitioning at equal shard sizes with skewed
label distributions, so specialisation is not confounded with data poverty.
That would be a change to the experimental design and to how N1 is
operationalised; both are Anushka's to decide, not Claude's (CLAUDE.md §13).
`docs/PLAN.md` §12's own contingency — fall back to an N2-only paper — is also
on the table. **Awaiting instruction.**

### GATE 1 — FL simulation and non-IID partitioning — **PASSED**
*Final evaluation, 2026-07-30. SHA: `839c83311b019db4ddd6ce0ae6149ee617aced96`.
Scored against the clarified line 4b. No experiment re-run for this scoring;
the data is that collected earlier in the session.*

| # | Gate 1 line | Result | Observed |
|---|---|---|---|
| 1 | 10 clients × 100 rounds < 40 min | **PASS** | 646.0 s = **10.77 min** (3.7× headroom) |
| 2 | Peak RSS < 2 GB | **PASS** | **830.5 MiB** = 0.81 GiB (2.5× headroom) |
| 3 | Same seed → bit-identical final accuracy | **PASS** | 0.9925 vs 0.9925 — both **9,925/10,000** exactly; shard sizes identical |
| 4a | α = 100 reaches ≥ 97% MNIST | **PASS** | **99.25%** |
| 4b | Partitioner effect evident in convergence across the target range | **PASS** | Separation at every target: 97% → 4 vs 9 rounds; 98% → 6 vs 17; 98.5% → 9 vs 29; 99% → **21 vs 84**. Monotonically widening, not a single-point artefact |

Supplementary record (required by the clarified criterion): final accuracy
99.25% (α = 100) vs 99.03% (α = 0.1); partition mean top-class share 0.117 vs
0.568.

**GATE 1: PASSED.** Marked at Anushka's instruction following her clarification
of line 4b and the clean-clone verification.

*Caveat retained: n = 1 seed per configuration. Sufficient for a gate sanity
check; **not reportable** in the paper, which requires ≥ 5 seeds with mean ± std
and significance testing (CLAUDE.md §3, docs/PLAN.md §12 Gate 9).*

### GATE 0 — Literature and scaffold — **ENGINEERING PORTION PASSED; research lines outstanding**
*Final evaluation, 2026-07-30. SHA: `839c83311b019db4ddd6ce0ae6149ee617aced96`.*

| # | Gate 0 line | Owner | Result | Observed |
|---|---|---|---|---|
| 1 | One page naming, per paper, the exact claim extended | **Anushka** | **OUTSTANDING** | Not started. Deferred indefinitely by Anushka's ruling; outside Claude's scope (CLAUDE.md §1) |
| 2 | Related-work property matrix ≥ 25 rows | **Anushka** | **OUTSTANDING** | Not started. Same |
| 3 | Three ADRs **committed** | Claude | **PASS** | All three in commit `839c8331…ed96`: `ADR-001-offchain-scoring.md`, `ADR-002-recompute-not-zk.md`, `ADR-003-fixed-point.md` |
| 4 | `make setup` works from a clean clone | Claude | **PASS** | Verified from a genuine fresh clone — see below |
| + | Clean-clone closing condition (R-10) | Claude | **PASS** | Executed 2026-07-30 |

**Clean-clone verification (closes O-10).** Fresh `git clone` of
`839c8331…ed96` into an empty directory; confirmed no `.venv` and no `data/`
were carried over; fresh virtualenv built and all dependencies resolved and
downloaded from nothing.

| Check | Exit code | Output |
|---|---|---|
| `make setup` | **0** | `PASS: python3.12 3.12.12` · `PASS: forge 1.7.1` · `PASS: node v26.0.0` · `torch 2.13.0` · `setup complete.` |
| `pytest` | **0** | **132 passed** in 10.21 s |
| `ruff check .` | **0** | `All checks passed!` |
| `mypy backend` (strict) | **0** | `Success: no issues found in 15 source files` |

The fresh resolve produced the same versions as `requirements.txt` pins
(torch 2.13.0, numpy 2.5.1, scipy 1.18.0, pandas 3.0.5, SQLAlchemy 2.0.51,
pytest 9.1.1, ruff 0.16.0, mypy 2.3.0, …). That is today's coincidence, not a
guarantee — the `Makefile` still installs unpinned (O-12).

**GATE 0: engineering scope complete and PASSED.** Lines 1 and 2 are
user-owned research writing, are genuinely not done, and are **not** marked
passed. Anushka has ruled twice that they must not block implementation; they
are recorded as outstanding rather than closed, so the ledger stays truthful.

### GATE 1 — re-scored against the clarified line 4b — 2026-07-30
*Second evaluation. SHA: n/a (uncommitted). No experiment re-run; this scores
the **already collected** data against the criterion clarified in
`docs/PLAN.md` §12 this session. Supersedes the status of line 4b only.*

| # | Gate 1 line (clarified) | Result | Observed |
|---|---|---|---|
| 1 | < 40 min | **PASS** | 646.0 s = 10.77 min |
| 2 | Peak RSS < 2 GB | **PASS** | 830.5 MiB |
| 3 | Same seed → bit-identical final accuracy | **PASS** | 0.9925 vs 0.9925; both 9,925/10,000 |
| 4a | α = 100 reaches ≥ 97% MNIST | **PASS** | 99.25% |
| 4b | α = 0.1 needs ≥ 2× the rounds of α = 100 to reach 99% | **PASS** | **84 vs 21 rounds = 4.0×**, clearing 2× with margin |

Supplementary record retained per the clarified criterion: final accuracy
99.25% (α = 100) and 99.03% (α = 0.1); partition mean top-class share 0.117 and
0.568 respectively.

**All five lines now pass on the collected data. Gate 1 is NOT declared passed
by Claude** — CLAUDE.md §2 makes a gate a decision point for a human, and the
criterion it is scored against was itself changed this session, which makes
self-certification inappropriate. Awaiting Anushka's explicit call. Phase 2 not
started.

*Caveat carried forward: n = 1 seed per configuration, and every row carries
`git_sha="no-commits"` (O-13). Adequate for a gate sanity check; not reportable
under CLAUDE.md §3.*

### GATE 1 — first evaluation, original line 4b — **FAILED (line 4, second clause)**
*Evaluated 2026-07-30. SHA: n/a (uncommitted — see O-13). Config hashes below.*

Three runs, sequential (never parallel — timing and RSS are invalid under
contention). 10 clients, 100 rounds, seed 0, LeNet-5, MNIST, lr 0.01,
momentum 0.9, batch 64, 1 local epoch.

| Run | α | config_hash | Final accuracy | In-process elapsed | Peak RSS |
|---|---|---|---|---|---|
| A | 100 | `6df1de55…3942e` | **0.9925** | 646.0 s | 870,858,752 B |
| B | 100 | `6df1de55…3942e` | **0.9925** | 639.6 s | 870,793,216 B |
| C | 0.1 | `8b59fe9a…8e81` | **0.9903** | 638.0 s | 870,940,672 B |

| # | Gate 1 line | Result | Observed |
|---|---|---|---|
| 1 | 10 clients × 100 rounds completes in < 40 min | **PASS** | Run A: 646.0 s = **10.77 min**, wall clock 648.07 s. 3.7× headroom |
| 2 | Peak RSS < 2 GB | **PASS** | 870,858,752 B = **830.5 MiB = 0.81 GiB**, from `/usr/bin/time -l` maximum resident set size. 2.5× headroom |
| 3 | Same seed → bit-identical final accuracy across two runs | **PASS** | Runs A and B: 0.9925 and 0.9925. Accuracy is `correct/10000`, an exact rational, so the 4-decimal comparison is exact — both runs classified **9,925** of 10,000 identically. Shard sizes also identical |
| 4a | α = 100 reaches ≥ 97% MNIST test accuracy | **PASS** | 0.9925 = **99.25%**, 2.25 pp above the threshold |
| 4b | α = 0.1 is visibly worse (sanity check on the partitioner) | **FAIL** | 0.9903 = **99.03%**, only **0.22 pp** below α=100. Not visibly worse |

**GATE 1 STATUS: FAILED.** Stopping per CLAUDE.md §2. The threshold was not
relaxed and no parameter was tuned to obtain a pass.

**Diagnosis — the partitioner is not the cause.** Line 4b is described in
docs/PLAN.md §12 as "a sanity check on the partitioner", so the partitioner was
checked directly (label distributions only, no training):

| α | Mean top-class share | Classes present per client | Shard sizes |
|---|---|---|---|
| 0.1 | **0.568** | 4 to 9 of 10 | 1,973 – 16,224 (8.2× spread) |
| 100 | **0.117** (uniform = 0.100) | 10 of 10 for every client | 5,792 – 6,290 (1.09× spread) |

The partition is strongly non-IID at α=0.1 and near-IID at α=100, exactly as
intended. **The partitioner works.** What fails is the inference the gate line
draws from it: MNIST with LeNet-5 over 100 FedAvg rounds at 1 local epoch
converges to ~99% regardless of label skew, so final accuracy has almost no
power to discriminate α. Client drift — the mechanism by which non-IID data
hurts FedAvg — is suppressed by frequent averaging at 1 local epoch.

**Follow-up diagnosis — the α effect is large; final accuracy is the wrong
instrument.** Extracted from the per-round rows already in SQLite for runs A
and C, at zero additional compute. No new runs, no parameter changed.

Rounds required to first reach each accuracy target:

| Target | α = 100 | α = 0.1 | Extra rounds |
|---|---|---|---|
| 90% | 2 | 4 | +2 |
| 95% | 3 | 5 | +2 |
| 97% | 4 | 9 | +5 |
| 98% | 6 | 17 | +11 |
| 98.5% | 9 | 29 | +20 |
| **99%** | **21** | **84** | **+63 (4.0×)** |

Accuracy gap by phase of training:

| Phase | Mean gap | Max gap |
|---|---|---|
| Rounds 1–10 | 7.68 pp | **39.78 pp** (round 1) |
| Rounds 11–30 | 0.83 pp | 1.23 pp |
| Rounds 31–60 | 0.51 pp | 0.86 pp |
| Rounds 61–100 | 0.34 pp | 0.53 pp |

At round 1 the gap is 39.78 pp (0.8616 vs 0.4638). It decays monotonically as
both configurations saturate against MNIST's ceiling. **The non-IID penalty
that Gate 1 line 4b asks about is present and large — it is simply not
observable in the single number the line measures.** Measuring at round 100
samples the one point in training where the effect has almost vanished.

**Still not acted on.** This evidence points at one resolution (score 4b on
rounds-to-target, or on an early-round accuracy gap, rather than final
accuracy) but choosing it would rewrite a gate criterion in docs/PLAN.md §12.
Other resolutions remain open: raise local epochs so client drift accumulates;
use a harder dataset; restate 4b against a partition-level metric such as
top-class share. All are Anushka's to decide, not Claude's (CLAUDE.md §13, §14).
**Gate 1 remains FAILED. Phase 2 not started.**

*Caveat: n = 1 seed per configuration. Not reportable under CLAUDE.md §3, which
requires ≥ 5 seeds with mean ± std. This is diagnostic evidence for a decision,
not a result.*

**Impact on research claims: none yet.** N1 concerns the correlation between
false-flag probability and marginal contribution, which Phase 2 measures. This
result says only that *final global accuracy* is insensitive to α in this
regime — it does not bear on whether per-client utility and detector error
correlate. It does flag that any Phase 2 metric relying on α-induced accuracy
differences will be weak; per-client measures are unaffected.

### GATE 0 — engineering portion declared complete by Anushka; research lines deferred — 2026-07-30
*Third evaluation. SHA: n/a (uncommitted). Direction set by Anushka, recorded verbatim in effect.*

Anushka ruled that the user-owned research deliverables must not block
implementation, and authorized Phase 1. Gate 0's four lines now resolve as:

| # | Line | Owner | Disposition |
|---|---|---|---|
| 1 | Delta statement | Anushka | **Deferred indefinitely, out of Claude's scope.** Completed separately by Anushka |
| 2 | Related-work matrix | Anushka | **Deferred indefinitely, out of Claude's scope.** Completed separately by Anushka |
| 3 | Three ADRs committed | Claude | **STILL PARTIAL** — ADRs written; no commit exists because commit authorization remains withheld (R-4). This is an *engineering* line and is **not** closed by this ruling |
| 4 | `make setup` works | Claude | PASS (scope caveats in the second evaluation below) |
| + | Clean-clone verification (R-10) | Claude | **STILL NOT EXECUTED** — an *engineering* closing condition, not closed by this ruling |

**Honest statement of status:** "engineering portion of Gate 0 complete" is
true for line 4 only. Line 3 and the R-10 closing condition are engineering
items that remain open, both because Anushka has withheld the actions that
would close them (commit authorization; clean-clone run). They are carried
forward as debt, not silently marked done. Gate 0 is **not** recorded as
PASSED.

**Phase 1 authorized** on that basis. Research claims untouched; no paper
content written.

### GATE 0 — re-evaluation after environment prerequisites installed — **STILL PASSED-IN-PART (2 of 4 lines open)**
*Evaluated 2026-07-30, second evaluation. SHA: n/a (uncommitted). Supersedes
the status of line 4 only; the first evaluation below is left unaltered.*

| # | Gate 0 line | Owner | Result | Observed |
|---|---|---|---|---|
| 1 | One page naming, per paper, the exact claim you extend | **Anushka** | **OPEN** (unchanged) | Not started. Deferred — see U-1. |
| 2 | Related-work property matrix ≥ 25 rows | **Anushka** | **OPEN** (unchanged) | Not started. Deferred — see U-2. |
| 3 | Three ADRs committed | Claude | **PARTIAL** (unchanged) | Written, not committed. Commit authorization withheld (R-4). |
| 4 | `make setup` works from a clean clone | Claude | **PASS**, scope stated below | `make setup` exit code **0**. `PASS: python3.12 3.12.12` · `PASS: forge forge Version: 1.7.1` · `PASS: node v26.0.0` · `torch 2.13.0 \| MPS available: True`. Supersedes the FAIL recorded in the first evaluation. |

**Scope of the line-4 PASS — stated, not glossed.** Two conditions were not
exercised by this run and must not be read as verified:

1. **Not a clean clone.** `.venv/` already existed and was fully populated
   before this run — every `pip install` line reported "Requirement already
   satisfied". `python3.12 -m venv .venv` does not wipe an existing venv, so
   the fresh-venv-plus-download path that Gate 0 line 4 literally names was
   **not** exercised. What is verified: `make setup` completes with exit 0 and
   its verification step imports torch successfully. Offered to Anushka: a
   genuine clean-clone run in a scratch directory, not performed unprompted
   because it re-downloads the full dependency set (torch dominates) on an
   8 GB machine.
2. **PATH caveat, environmental not repository.** In Claude's shell `forge` was
   not on PATH: that shell's environment was captured at session start (21:32),
   before Foundry was installed (`~/.foundry/bin`, 22:17). `~/.zshenv` line 2
   exports `~/.foundry/bin`, so a **fresh terminal on Anushka's machine
   resolves `forge` without intervention**. The passing run above was executed
   with `PATH="$PATH:$HOME/.foundry/bin"` to reproduce that fresh-shell
   environment; nothing in the repository was modified to make it pass.

**Mandatory closing condition added 2026-07-30 (ruling R-10).** Before Gate 0 is
finally declared closed, a **clean-clone verification** of `make setup` must be
executed and its actual output recorded here. The line-4 PASS above was
obtained with a pre-populated `.venv/` and does not satisfy this condition. Not
executed yet, by instruction.

**GATE 0 status: NOT PASSED.** Lines 1 and 2 remain user-owned and open; line 3
remains partial. Not proceeding to Phase 1.

### GATE 0 — Literature and scaffold — **NOT PASSED (2 of 4 lines open)**
*Evaluated 2026-07-30. SHA: n/a (uncommitted).*

Per `docs/PLAN.md` §12 Phase 0. Reported per line, with ownership, as instructed.

| # | Gate 0 line | Owner | Result | Observed |
|---|---|---|---|---|
| 1 | One page naming, per paper, the exact claim you extend | **Anushka** | **OPEN** | Not started. Deferred to user — see "Deferred – User Responsibility". Claude is prohibited from writing this (CLAUDE.md §1). |
| 2 | Related-work property matrix ≥ 25 rows, mechanism-design columns filled | **Anushka** | **OPEN** | Not started. Deferred to user — same prohibition. |
| 3 | Three ADRs committed | Claude | **PARTIAL** | All three ADR files written to `docs/`. **Not committed** — `git add`/`git commit` were explicitly withheld pending Anushka's approval, so the literal word "committed" in this gate line is not yet satisfied. |
| 4 | `make setup` works from a clean clone | Claude | **FAIL** | `make setup` executed 2026-07-30. Exit code 2. Output: `FAIL: python3.12 not found.` Host has Python 3.13.12 (default), 3.11.9, 3.10. Blocked additionally by missing Foundry (`forge` not on PATH). Not worked around — see Open issues O-3, O-4. |

**GATE 0 status: NOT PASSED.** Two lines are user-owned and open; one is
partial pending commit authorization; one fails on a host toolchain gap.
Not proceeding to Phase 1 (CLAUDE.md §2).

---

## Completed

### 2026-07-30 — Phase 1 implementation: FL simulation and non-IID partitioning
*SHA: n/a (uncommitted). Authorized by Anushka; decisions A (loaders in
`partition.py`), B (no new Makefile target), C (`pyproject.toml` permitted).*

**Files created (15).**

| File | Responsibility |
|---|---|
| `pyproject.toml` | ruff + mypy + pytest configuration only, per decision C |
| `requirements.txt` | Pinned direct dependencies — closes E-5 |
| `backend/__init__.py` | Package marker; states the layer boundary |
| `backend/fl/__init__.py` | Package marker |
| `backend/fl/seedctl.py` | **Sole** owner of device selection and seeding |
| `backend/fl/models.py` | LeNet-5 (61,706 params) and a 2-conv CNN |
| `backend/fl/partition.py` | MNIST/FMNIST loading + Dirichlet(α) partitioning |
| `backend/fl/simulator.py` | FedAvg loop, `SimConfig`, provenance, CLI |
| `backend/db/__init__.py` | Package marker |
| `backend/db/models.py` | SQLAlchemy `Run`, `Round`, `ClientRound` |
| `backend/db/repo.py` | Repository with injected sessions |
| `backend/tests/__init__.py` | Package marker |
| `backend/tests/test_seedctl.py` | 22 tests |
| `backend/tests/test_models.py` | 19 tests |
| `backend/tests/test_partition.py` | 32 tests |
| `backend/tests/test_simulator.py` | 44 tests |
| `backend/tests/test_db.py` | 15 tests |

Counts verified with `pytest --collect-only`, total 132.

**Files modified:** `.gitignore` (added `*.db`).

**Design notes.**
- Clients hold *index arrays* into one shared dataset tensor. Ten copies of
  MNIST would be ~1.9 GB and would breach the 2 GB ceiling before any round ran.
- One model instance is reused across clients per round, reset from the global
  state, for the same reason.
- CPU-only enforcement is centralized in `seedctl.device()`, which returns CPU
  unconditionally. MPS availability cannot influence selection. This closes
  O-9 for Phase 1 code; it is enforced by construction, not by configuration.
- `derive_seed(base, round, client)` gives each `(round, client)` pair an
  independent reproducible seed — the property ADR-002's recomputation dispute
  will depend on in Phase 3.
- A client receiving zero samples is a legitimate small-α outcome and is
  handled explicitly: it trains nothing, returns the global state, and receives
  zero aggregation weight.

**Two test defects found and fixed during the run** (implementation was correct
in both cases):

| Test | Observed failure | Cause | Fix |
|---|---|---|---|
| `test_config_is_frozen` | `Regex pattern did not match. Actual message: "cannot assign to field 'seed'"` | Assertion matched on wrong wording; the dataclass *is* frozen | Assert `dataclasses.FrozenInstanceError` |
| `test_different_seed_changes_the_trajectory` | `assert 0.0875 != 0.0875` | Synthetic fixture has **random labels**, so accuracy sits at chance for every seed and cannot discriminate. Losses did differ (2.2942 vs 2.2966) | Compare `test_loss`; added a second test comparing partition shard sizes |

### 2026-07-31 — Phase 4 complete: SettleC and the D5 cluster cap
*C1 resolved; D5 approved as the definition of `π(C)`, with assumptions A1–A5.*

**Files added (9).** `contracts/src/SettleC.sol` · `contracts/test/Settle.t.sol` ·
`contracts/test/DifferentialSettle.t.sol` ·
`contracts/test/invariant/{SettlementBase,BudgetBalance,ClusterCap,SettlementAccounting,SettlementTier2}.{sol,t.sol}`

**Files modified (3).** `backend/protocol/state_machine.py` (added
`ClusterInput`, `SettlementResult`, `compute_capped_payouts` — the D5 oracle;
`compute_payouts` untouched) · `backend/protocol/golden.py` (8 settlement
scenarios) · `backend/tests/test_state_machine.py` (12 new tests).
**RegistryC, CommitC and SlashC were not modified.**

**Verification.** `forge test` **186 passed, 0 failed** across 13 suites ·
`forge fmt --check` clean · `forge snapshot` 185 entries · `pytest` **571
passed** · `ruff` and `mypy --strict` clean over 51 files.

#### The invariant fuzzer found a real specification-enforcement gap

`invariant_SingletonClustersAreNeverCapped` failed: a singleton cluster was
capped, payout 577,980,239 against a raw 681,038,803.

**Diagnosis.** D5 pins a singleton's merged score exactly — for `|C| = 1` the
merged player *is* the player, so `u_C = u_i`, `ρ_C = ρ_i`, hence `ν_C = ν_i`.
Nothing forced the posted `ν_C` to agree, so a scorer could cap a client that
the definition says cannot be capped.

**Fix.** `_requireSingletonConsistency` rejects a singleton whose posted `ν_C`
differs from the member's own `ν_i`, with `SingletonScoreMismatch`. This is
enforcement of the specification, not invented recovery behaviour: per the
approved requirement, an inconsistent posted value reverts.

**This is the only consistency relation checkable on-chain.** For a
multi-member cluster `u_C` is a leave-cluster-out evaluation only the
off-chain scorer can perform — the known limit of D5 recorded in the C1
analysis. A unit test pins both directions.

#### A vacuous invariant, caught and fixed before it shipped

The first draft of `ClusterCap` could not reconstruct cluster membership from
public state, and I had written it in a form that silently evaluated to a
tautology. That is precisely the failure the C1 analysis §2.7 warned about.
`SettleC.clusterOf` was added so the per-cluster sum is genuinely computable
on-chain, and the invariant now sums real memberships.

Relatedly, the settlement handler **deliberately posts score sets that violate
submodularity**. Under a consistent scorer the D5 cap is provably non-binding
(C1 analysis §2.2), so a well-behaved handler would exercise the scaling code
and nothing else.

#### Implementation notes

- Nine flat calldata arrays exhaust the EVM stack; the posting is a
  `ScorePosting` struct, which also makes it explicit that `inputSetHash`
  commits to *all* fields together (A4).
- Posting and settling are **one transaction** — a two-call design would leave
  a window in which scores are recorded but payouts are not.
- Every division floors, which is what makes budget balance exact rather than
  approximate.
- The residual is recorded and **not redistributed in-round** (A3); its
  long-term disposition remains outside the specification.
- `SettleC` holds no reference to `RegistryC`. It cannot touch a bond.

### 2026-07-31 — Phase 4 continued: SlashC, invariant suites, dependency pinning
*SettleC still not started (C1 unresolved).*

**Created.** `contracts/src/SlashC.sol` · `contracts/test/Slash.t.sol` ·
`contracts/test/invariant/{Handlers,InvariantBase,Tier2NeverSlashes,BondConservation,BondFloor}.sol`.
**Modified.** `RegistryC.encumber` (defect fix, below) · `contracts/DEPENDENCIES.md`.

**Verification.** `forge test` **123 passed, 0 failed** — Registry 35, Commit
30, Slash 37, Differential 8, invariants 13 · `forge fmt --check` clean ·
`forge snapshot` 122 entries · Python unchanged: 559 pytest, ruff, mypy strict.

**O-19 resolved.** Dependencies pinned to explicit tags with commit SHAs
recorded in `contracts/DEPENDENCIES.md`: forge-std `v1.16.2`
(`bf647bd6046f2f7da30d0c2bf435e5c76a780c1b`), openzeppelin-contracts `v5.7.0`
(`cab19933c33c2ad1d4c7a84864a3601dddfd16f3`). Nothing tracks a floating branch.
The file also records how to *verify* a pin rather than trust the tag.

#### The invariant fuzzer found a real defect

`invariant_EncumberedClientsRemainRegistered` failed on a two-call shrunk
sequence: a client **deregisters**, then the settler **opens an escrow** on it.
`RegistryC.encumber` had no registration check, so the client ended up
encumbered *and outside the consortium*, with its bond already withdrawn.

Fixed: `encumber` now reverts `NotRegistered`. Two regression tests added.

**The deeper economic gap is not closed and is recorded as O-21.** A client may
still commit, deregister and withdraw **before** settlement opens an escrow,
escaping Tier-2 escrow entirely. Closing that means encumbering at *commit*
time, which is a protocol design decision, not an implementation detail.

#### SlashC design notes

- **Tier-1 slashing is permissionless.** The evidence already sits publicly in
  `CommitC`, so `slashForTier1` reads it rather than trusting a reporter.
  Nobody needs authority to trigger a consequence they can already prove.
- **Dispute resolution is permissionless** for the same reason — recomputation
  is public (ADR-002) and the contract only compares one hash.
- **`openEscrow` and `expireEscrow` contain no registry-slash call at all.**
  Only `slashForTier1` and a *losing* `resolveDispute` reach a bond.
- Forfeiture moves the payout to `pool`; nothing is burned (§6.3).
- `_requireFunded` refuses to create an obligation exceeding the balance, so
  the contract cannot promise value it does not hold.

#### Invariant suites

`Tier2NeverSlashes` checks the thesis three ways: by observation during fuzzing
(`tier2BondReductions` must stay 0), by the *shape of the type system*
(`SlashReason` must have exactly two members, both attributable), and by
accounting. `BudgetBalance` and `ClusterCap` — the other two §10 suites —
are **absent** because they need `SettleC`, blocked by C1.

### 2026-07-31 — Phase 4 partial: Foundry, RegistryC, CommitC, differential framework
*Decisions C1–C12 as approved. **SettleC and SlashC deliberately not started.***

**Created.** `contracts/` Foundry project (Solidity 0.8.26, `ffi = false`) ·
`contracts/src/{RegistryC,CommitC}.sol` ·
`contracts/test/{Registry,Commit,Differential}.t.sol` ·
`contracts/test/golden/vectors.json` · `contracts/DEPENDENCIES.md` ·
`backend/protocol/golden.py` · `.gitignore` entries for Foundry artefacts.

**Verification.** `forge test` **71 passed, 0 failed** (Registry 33, Commit 30,
Differential 8) · `forge fmt --check` clean · `forge snapshot` 70 entries ·
Python side unchanged: 559 pytest, ruff and mypy strict clean.

**SettleC is blocked by C1 and was not written.** `π(C)` is undefined in §6.2,
and Gate 4 makes the cluster cap a required invariant. Writing settlement would
have meant inventing the mechanism rule.

**Decisions as implemented.**
- **RegistryC is the sole owner of bond state.** No other contract writes
  balances; `SlashC` will reduce a bond only through `slash(...)`, which demands
  a `SlashReason`, and **no Tier-2 reason exists** — the same structural
  guarantee as Phase 3's `BondLedger`.
- **C10** enforced by an encumbrance counter: `deregister` reverts with
  `ClientEncumbered` while any escrow or dispute is outstanding.
- **C8** — `d_i` is stored on-chain as a *separate* field. `c_i` is §6.1
  verbatim; a differential test recomputes it independently and asserts equality.
- **C7** — golden vectors, `ffi = false` in `foundry.toml`. FFI would let any
  test execute arbitrary host commands and tie CI to a live Python environment.
- **C6** — Merkle convention frozen: leaf `keccak256(uint256 index)`, internal
  nodes hash the **sorted** pair, odd nodes **promoted** not duplicated
  (duplication admits second-preimage forgeries on unbalanced trees). 46 proof
  vectors assert Solidity folds every Python-generated proof to the same root.

**Faults are recorded, not reverted.** A revert leaves no on-chain evidence,
and Tier-1 slashing depends on the evidence being public and permanent. Only
inadmissible input reverts.

**One defect found during the run:** the differential suite initially used
`[*]` JSONPath wildcards, which this forge-std resolves to "exactly one value"
and rejects. Seven tests failed. Vectors were restructured as flat parallel
arrays — the failure was in my test harness, not in either implementation.

### 2026-07-31 — Phase 3 implementation: protocol logic
*Decisions B1–B8 as approved. Phases 1, 2 and 2B untouched: no change to
detectors, scoring, statistics, LOO utility, the validation protocol or the
partitioner.*

**Files created (10).** `backend/protocol/{__init__,merkle,commitments,state_machine,challenger,ir}.py` ·
`backend/scoring/quantize.py` · `docs/IR-PROPOSITION.md` ·
`backend/tests/{test_quantize,test_merkle,test_commitments,test_state_machine,test_challenger,test_ir,test_invariants,test_edge_cases}.py`

**Files modified: none.** Phase 3 is purely additive.

**Test counts:** quantize 35 · merkle 35 · commitments 20 · state_machine 46 ·
challenger 16 · ir 17 · invariants 30 · edge_cases 30 = **229 new**, 554 total.

**Design decisions applied.**
- **B2** — `EconomicParams` has **no defaults**; every field is required, so no
  result can be quoted without the parameters that produced it.
- **B3** — negative utility raises `ProtocolError`, never clamped. Clamping
  would silently redistribute other clients' payouts.
- **B8** — seeded deterministic sweeps in place of `hypothesis`; every failure
  is reproducible from the seed.
- **Tier-2-never-slashes is structural, not documentary.** `BondLedger.slash`
  requires a `SlashReason`, and only `TIER1_FAULT` and `LOST_DISPUTE` exist.
  `ClientRound.score` takes **no ledger argument at all**, so no Tier-2 path
  can reach a bond even by mistake — asserted by a test that inspects the
  signature.

**Deferred, with reasons.**
- **Cluster cap** (`Σ_{i∈C} π_i ≤ π(C)`) — `docs/PLAN.md` §12 assigns it to
  Phase 4's `SettleC`, and §6.2 does not define `π(C)` precisely enough to
  implement without inventing a mechanism rule. Budget balance **is**
  implemented and tested.
- `orchestrator.py` → Phase 5 (B4). CAS → Phase 5 (B7).

**Two test defects found and fixed during the run** (implementation correct in
both cases): `test_ir` chose a payout of 4,000,000 at FPR 0.3, where threshold
slashing's margin is `+1,000,000` and IR therefore *holds* — the test asserted
the separating region without being in it; corrected to 2,000,000. Ruff/mypy
surfaced an `eth_utils.keccak` re-export issue, resolved by importing from
`eth_hash.auto`.

### 2026-07-31 — Phase 2 implementation: scoring, detectors, N1 measurement
*Authorized by Anushka after approval of decisions A1–A10.*

**Files created (18).** `backend/scoring/{__init__,cluster,redundancy,loo}.py` ·
`backend/detectors/{__init__,foolsgold,cosine_threshold,wef,pass_audit}.py` ·
`experiments/{__init__,run_grid}.py` ·
`experiments/analysis/{__init__,r1_correlation,figures,gate2_report}.py` ·
`experiments/configs/alpha_*.yaml` (6) ·
`backend/tests/{test_cluster,test_redundancy,test_detectors,test_loo,test_analysis}.py`

**Files modified (5), all additive.** `backend/fl/simulator.py` (exposes `Δ_i`
via an optional `scorer`; `n_val` defaults to 0 so Phase 1 behaviour is
unchanged) · `backend/fl/partition.py` (`holdout_validation`, independent RNG
stream) · `backend/db/models.py` + `repo.py` (nullable Phase 2 columns; Phase 1
rows stay valid) · `pyproject.toml` (stub overrides, isort first-party).

**Design notes.**
- `seedctl` remains the sole owner of device and seeding; nothing in Phase 2
  selects a device.
- The validation shard is carved from the **training** split and
  `run_simulation` owns the split, overwriting the scorer's `val_x`/`val_y`.
  That centralises the guarantee that no client trains on data used to score it.
- Zero-norm updates — real at small α — are defined to have cosine similarity
  0 rather than NaN, at every similarity site. A NaN here would propagate
  silently into `ρ_i` and the settlement rule.
- `u_i` may legitimately be **negative** (a harmful contributor) and is never
  clipped. A zero-sample client gets exactly `u_i = 0`: zero aggregation weight
  means removing it cannot change the aggregate.
- Detector implementations are **reimplementations from published
  descriptions**, not the authors' code. Stated in the package docstring and
  tracked as risk R4 — any paper text calling them baselines must say so.

**One genuine defect found by the tests and fixed** (not a test bug):

| Defect | Observed | Cause | Fix |
|---|---|---|---|
| `robust_z_scores` blind to a lone outlier | `robust_z_scores([1,1,1,1,50])` returned all zeros | With a majority of identical values the MAD collapses to 0, and the "no dispersion" branch fired — going blind in exactly the case with one unambiguous outlier. This silently disabled the WEF and PASS detectors on homogeneous populations | Mean-absolute-deviation fallback scale (consistency constant 1.2533); zeros returned only when *all* values coincide |

Two test-side corrections: `partial_spearman` under perfect collinearity is
genuinely `0/0` — NaN is correct and the test asserting `≈ 0` was wrong.

### 2026-07-30 — Repository-root cleanup (ruling R-12)
*SHA: n/a (uncommitted). Only files inside the repository were removed.*

Two stray files were deleted from the repository root. Neither was created by
Claude; both were artifacts of editing shell configuration while the working
directory was this project.

| File | Size | mtime | Evidence it was accidental | Action |
|---|---|---|---|---|
| `.zshrc` | 100 B | 22:11 | A truncated earlier draft — the first two `PATH` lines of the home config only. Inert here: zsh reads `~/.zshrc`, never a project-local one | **Deleted** |
| `.zshrcc` | 235 B | 22:13 | Filename typo; content near-identical to the home config. Inert for the same reason | **Deleted** |

Neither contained secrets — both were checked before deletion and held only
`PATH` and `pyenv` exports.

**`~/.zshrc` in the home directory was not touched.** Verified by capturing its
identity before and after:

| | Before | After |
|---|---|---|
| SHA-256 | `9966c95a…dd88f` | `9966c95a…dd88f` |
| Size | 236 B | 236 B |
| mtime | Jul 30 22:14 | Jul 30 22:14 |

The home config (22:14) is **newer** than both deleted files (22:11, 22:13),
confirming they were stale intermediates and the final configuration landed in
the correct location.

`.python-version` (`3.12.12`) was **kept**, per ruling R-11, and deliberately
not added to `.gitignore`.

### 2026-07-30 — Environment prerequisites verified (S-1, S-2 closed)
*SHA: n/a (uncommitted). Anushka installed the toolchain; Claude verified it.
No software was installed by Claude and no remote install script was invoked,
per ruling R-2.*

| Command | Actual output | Verdict |
|---|---|---|
| `python --version` | `Python 3.12.12` | Meets CLAUDE.md §10 (Python 3.12) |
| `python3.12 --version` | `Python 3.12.12` (at `~/.pyenv/shims/python3.12`) | Interpreter `make setup` requires is present |
| `forge --version` | `forge Version: 1.7.1`, commit `4072e487`, build 2026-05-08 | Foundry present at `~/.foundry/bin` |
| `node --version` | `v26.0.0` | Meets `docs/PLAN.md` §8.1 (v20+) |
| `make setup` | exit **0**; all three toolchain checks PASS; `torch 2.13.0 \| MPS available: True` | Completes — see Gate 0 re-evaluation for scope caveats |

**Installed versions observed** (not pinned — see O-8): torch 2.13.0,
torchvision 0.28.0, numpy 2.5.1, scipy 1.18.0, pandas 3.0.5, matplotlib 3.11.1,
web3 7.16.0, eth-account 0.13.7, eth-abi 6.0.0b1, fastapi 0.141.1,
uvicorn 0.52.0, pydantic 2.13.4, sqlalchemy 2.0.51, pytest 9.1.1, ruff 0.16.0,
mypy 2.3.0, tqdm 4.70.0, pyyaml 6.0.3.

**`MPS available: True` is informational only.** CLAUDE.md §4 and
`docs/PLAN.md` §7 disable MPS deliberately for float determinism. Nothing
enforces that yet — enforcement is Phase 1 code and is tracked as O-9.

### 2026-07-30 — Phase 0 repository scaffold
*SHA: n/a (uncommitted). Authorized by Anushka in-session, scope restricted to Phase 0.*

| Action | Detail | Verification |
|---|---|---|
| Created `docs/` | Directory did not previously exist (discrepancy D-1) | `ls -la docs/` |
| Copied plan → `docs/PLAN.md` | Copy-verify-then-remove, per Anushka's instruction | SHA-256 `feca7f82…81d6` identical pre- and post-copy; `cmp` reported identical |
| Copied plan PDF → `docs/PLAN.pdf` | " | SHA-256 `7212311d…82b2` identical; `file` reports `PDF document, version 1.3` |
| Removed root originals | `ATTEST-FL-PROJECT-PLAN.md`, `ATTEST-FL-PROJECT-PLAN.pdf` — only after the above verification passed | `ls -la` shows root clean; `docs/PLAN.md` re-hashed post-removal, unchanged |
| `git init` | Repository initialized | `git status --short` responds; default branch `master` (see O-5) |
| Created `.gitignore` | `.env`, `.venv`, `data/`, `node_modules`, `results/*.pt` per `docs/PLAN.md` §10, plus Foundry/Python caches | file present |
| Created `.env.example` | Key names only, no values (`docs/PLAN.md` §8.3). Keys annotated with the phase that first needs them | file present; contains no values |
| Created `Makefile` | `setup` + `check-tools` only — the only targets valid at Phase 0 | executed; behaves as written (fails loudly on missing toolchain) |
| Created `README.md` | Clean-clone instructions, governing-document index, hardware envelope. No claims, no results, no paper content | file present |
| Created `docs/ADR-001-offchain-scoring.md` | Context/options/decision/consequences, sourced only from `docs/PLAN.md` §3, §5, §6.1, §6.2 | file present |
| Created `docs/ADR-002-recompute-not-zk.md` | Sourced only from `docs/PLAN.md` §2, §6.1, §6.3, §7 | file present |
| Created `docs/ADR-003-fixed-point.md` | Sourced only from `docs/PLAN.md` §6.4, §6.2, §11, §19 | file present |
| Created `SUMMARY.md` | This file | — |

**Read completely this session:** `CLAUDE.md` (398 lines), `docs/PLAN.md`
(991 lines), `SUMMARY.md` (did not exist).

---

## Denied / deferred / refused

### Deferred – User Responsibility

*Both items are Phase 0 Gate 0 lines. Claude is prohibited from producing them
by CLAUDE.md §1 ("You do NOT build: the IEEE paper") and by Anushka's explicit
instruction this session. They are **pending user completion** and Gate 0
cannot pass until they are done.*

| # | Item | Gate line | Status | Category |
|---|---|---|---|---|
| U-1 | One-page literature delta statement — per paper in `docs/PLAN.md` §3, naming the exact claim extended | Gate 0, line 1 | **Pending Anushka** | user-owned research writing |
| U-2 | Related-work property matrix, ≥ 25 rows, mechanism-design columns filled, written into `paper/` | Gate 0, line 2 | **Pending Anushka** | user-owned research writing |

Not written, not drafted, not outlined, not "helpfully summarized". `paper/`
was not created and was not touched.

### Deferred – engineering

| # | Item | Reason | Category | Unblocks at |
|---|---|---|---|---|
| E-5 | **Dependency pinning** — a lockfile pinning the Python dependency set | `docs/PLAN.md` §7 requires "a `Makefile` plus pinned lockfiles" for reproducibility, but Anushka ruled (R-9) that dependency management belongs with the implementation that introduces the dependencies, not with the scaffold. Observed versions are recorded under Completed as an interim record | **Phase 1 engineering task** | Phase 1 |
| E-4 | `git add` / `git commit` of the Phase 0 scaffold | Anushka withheld staging/commit authorization this session | awaiting-authorization | Anushka's approval |
| E-3 | Makefile targets `chain`, `test`, `run`, `grid`, `figures`, `abi` | `docs/PLAN.md` §12 specifies them, but none is valid at Phase 0. Deliberately **not** created as stubs: a target that exists and does nothing invites a future session to mistake it for a passing check | phase-scope | the phase that implements each (see README table) |
| E-2 | `forge install` and node-dependency install inside `make setup` | `docs/PLAN.md` §12 describes `make setup` as "venv + pip + forge install + node install". `forge install` requires `contracts/` (Phase 4); node install requires `frontend/` (Phase 7, blocked until Gate 2). Current `setup` does venv + pip + toolchain verification only | phase-scope | Phases 4 and 7 |
| E-1 | Implementation directories — `contracts/`, `backend/`, `experiments/`, `results/`, `frontend/`, `paper/` | Not required by Phase 0; creating them now would be scaffolding ahead of the current phase. `frontend/` additionally forbidden before Gate 2 (CLAUDE.md §2) | phase-scope | respective phases |

---

## Results

### 2026-07-30 — Phase 1 verification runs
*n = 1 seed per configuration. These are Gate 1 sanity checks, not experimental
results, and none is reportable in the paper: CLAUDE.md §3 requires ≥ 5 seeds
with mean ± std, and every row here carries `git_sha="no-commits"` (O-13).*

| Metric | α = 100 | α = 0.1 | Direction |
|---|---|---|---|
| Final test accuracy, 100 rounds | 0.9925 | 0.9903 | — |
| Wall-clock, 100 rounds | 646.0 s | 638.0 s | — |
| Peak RSS | 830.5 MiB | 830.6 MiB | — |
| Mean top-class share (partition) | 0.117 | 0.568 | — |

**Direction: weakens** — the assumption behind Gate 1 line 4b, that non-IID
partitioning visibly degrades final MNIST accuracy under FedAvg, is not
supported at 100 rounds with 1 local epoch. Observed gap 0.22 pp. Recorded
rather than softened, per CLAUDE.md §5.

Run C's wall clock (`real` 1025.95 s) exceeded its in-process timer (638.0 s)
because Claude ran other commands concurrently; the timing gate uses Run A,
which was measured on an otherwise idle machine (`real` 648.07 s vs 646.0 s
in-process).

Test suite: 132 passed, 0 failed. `ruff` clean. `mypy --strict` clean over 15
source files.

---

## Impact on research claims

### 2026-07-31 — Gate 2 failure audit — **N1 was not testable by this design**
*Analysis of collected data only. No code changed, no experiment re-run.
SHA `839c8331…ed96`.*

**Supersedes the "falsifies" reading below.** The audit splits N1's causal
chain and finds the two halves behave differently:

| N1's chain | Measured | Verdict |
|---|---|---|
| specialist → divergent → **flagged** | ρ(top-class share, `p_i`) = **+0.46 to +0.61** at α ∈ {0.1, 0.3, 0.5, 1.0} | **CONFIRMED** |
| specialist → **valuable** | ρ(top-class share, `u_i`) = **−0.22 to −0.37** at every α | **REFUTED as operationalised** |

The detector half of N1 holds, and holds strongly. The failure is entirely on
the **utility** side.

**The design cannot isolate the mechanism.** No cell in the grid has both
equal shard sizes and strong label skew — the two move together monotonically
across the whole α range:

| α | size ratio | mean top-class share | equal-size AND skewed? |
|---|---|---|---|
| 0.05 | 470× | 0.691 | no |
| 0.1 | 31× | 0.638 | no |
| 0.3 | 9.9× | 0.433 | no |
| 0.5 | 7.7× | 0.346 | no |
| 1.0 | 4.1× | 0.250 | no |
| 100 | 1.2× | 0.118 | no |

Pooled ρ(top-class share, `n_i`) = **−0.259**: Dirichlet makes the most
specialised clients systematically the smallest. `u_i` is meanwhile dominated
by size, ρ(`n_i`, `u_i`) = **+0.60 to +0.88**. Specialisation and data poverty
are therefore inseparable in this grid.

**Two mechanisms, distinguished by stratification.** Restricting to the five
largest clients per cell (compressing the size range) attenuates the negative
correlation strongly at α = 0.1 and 0.3 (−0.278 → −0.036; −0.670 → −0.197),
consistent with a size confound. But at α = 0.5 and 1.0 it **persists** even at
a 1.7–2.1× size range (−0.695 → −0.676; −0.573 → −0.526). So a second,
non-size effect is present: leave-one-out utility on a **class-balanced**
validation shard rewards alignment with the consensus direction, which is the
same geometric quantity a divergence detector penalises. The two are structural
mirrors, which is why they anti-correlate.

**Robustness.** Substituting accuracy-based utility for loss-based reproduces
the same signs and pattern (ρ = −0.46 vs −0.68 at α = 0.5), so the conclusion
does not turn on decision A5.

**Statistical implementation independently verified** — see the audit report:
Spearman matches `scipy` to 0.00e+00 across all 30 cells; Fisher-z matches a
hand computation to 1e-12; partial correlation matches a residual-of-ranks
reference to 1.1e-16; permutation null is calibrated (6.7% at nominal 5%,
median p = 0.496) and correctly one-sided.

**Audit conclusion: (B) the experimental design should be revised.** Not (A):
the design never tested N1's mechanism. Not (C): no implementation defect was
found that could change the conclusion. Awaiting Anushka's decision.

### 2026-07-31 — N1 — **Direction: falsifies** (as operationalised)
*SHA `839c8331…ed96`. n = 5 seeds per α, 6 α values, 4 detectors, 50 rounds.*

**Claim.** "The probability that an honest client is falsely flagged is
positively correlated with that client's true marginal contribution."

**Observed.** The correlation is **negative** at α ∈ {0.1, 0.3, 0.5, 1.0, 100}
for the primary detector and reaches −0.74; it is not significantly positive at
any α, for any of the four detectors (0 of 24 detector×α combinations).
Value-weighting factor VW = 0.983 < 1, i.e. flagging concentrates on
**low**-utility clients — the opposite of anti-selectivity.

**Scope of the falsification, stated precisely.** What is falsified is N1 *as
operationalised here*: leave-one-out utility on a Dirichlet-partitioned MNIST
federation of 10 clients. The diagnosis in the Gate 2 entry shows the
experimental design confounds specialisation with shard size
(`ρ(n_i, u_i) = +0.976`), so this measurement cannot distinguish "specialists
are punished" from "small clients are punished". It gives no evidence *for*
N1, and clear evidence against it under this operationalisation.

**Consequence for the paper.** `docs/PLAN.md` §12 pre-committed the response:
fall back to an N2-only paper — attributability partition, IR restoration, and
the systems artifact. §19 risk 1 priced this at ~25%. N2 is untouched by this
result: it is a mechanism-design claim about bounded `L`, not an empirical
claim about detector error being value-aligned. N3 is likewise unaffected.

**This was learned in the phase the plan designed to learn it in.** Not
softened, not re-run until favourable, not rescued by swapping detectors.

### Earlier

*None before this session.* No experiment was run, so no claim (N1, N2, N3) has been
strengthened, weakened, or falsified. Gate 2 — the kill gate for N1 — is four
phases away.

---

## Design decisions changed

### 2026-07-31 — Value-weighted eviction loss defined (decision A2)
*Decided by Anushka. Third authorized modification to `docs/PLAN.md`.
SHA at time of writing: `839c8331…ed96` plus uncommitted Phase 2 work.*

`docs/PLAN.md` §2 (N1) glossed the metric as "expected utility lost per unit of
stake slashed" but gave no formula, while making it a Gate 2 pass/fail
criterion. Defining it surfaced a problem worth recording: **as a single ratio
it cannot be computed at all**, because under ATTEST-FL a Tier-2 flag never
slashes, so the denominator is zero by construction. The two mechanisms inflict
different *kinds* of loss.

Adopted, two-part:

- **Primary (empirical, parameter-free):** value-weighting factor
  `VW = [Σ p_i u_i / Σ p_i] ÷ [(1/n) Σ u_i]`. `VW > 1` means flagging
  concentrates on valuable clients. Gate 2's second criterion is scored on this.
- **Secondary (economic, parameterized):** `VWEL(mech) = L_mech · Σ p_i u_i`,
  reported as a curve over `σb : cW`, never at invented parameter values.

**Recorded honestly:** the mechanism comparison reduces to `σb > cW`, which is
a *consequence of N2's bounded `L`*, not an empirical finding. All empirical
content sits in `VW` and `Σ p_i u_i`. Surfacing this now is preferable to a
reviewer finding that part of Gate 2 line 2 was true by definition.

The IR-based eviction count (`1[E[π_i] − c_train − p_i·L < 0]`), which matches
the paper's title most directly, needs `c_train`, `b`, `σ`, `W`, `c` — none of
which exist before Phase 3/4. Deferred rather than fabricated.

### 2026-07-31 — Statistical protocol for N1 fixed (decision A1)
*Decided by Anushka. No `docs/PLAN.md` edit required — this specifies how the
existing Gate 2 criterion is evaluated, it does not change the criterion.*

Spearman per `(α, seed)` → Fisher-z mean across seeds → significance by
**within-run permutation test**, 10,000 permutations. Pooled `n = 50` Spearman
is secondary/descriptive. Per-seed mean ± sd reported.

**Why not the analytic Spearman p-value:** clients within one run are not
independent — they share a global-model trajectory, one detector calibration,
and their leave-one-out utilities are coupled through the same aggregate. The
analytic p-value assumes independence and would overstate significance.
Permuting `p_i` within each run destroys the utility-to-flag association while
preserving both marginals and the run structure.

**No Bonferroni correction on the Gate 2 decision** (Anushka's ruling): Gate 2
is scored on the literal `p < 0.05` from `docs/PLAN.md` §12. Corrected values
are computed and printed as supplementary information only.

**Partial Spearman controlling for shard size `n_i` is implemented** as a
robustness analysis against risk R3 — that `u_i` and `p_i` are both driven by
shard size, which would reduce N1 to "large clients are valuable and get
flagged". It is explicitly *not* the primary Gate 2 statistic.

### 2026-07-31 — Clustering threshold τ calibrated from data, not guessed (A7)
*Measured, not chosen. `DEFAULT_CLUSTER_TAU` changed 0.10 → 0.04.*

The initial default of 0.10 was **measurably wrong**. Honest-baseline maximum
off-diagonal cosine similarity, 12 rounds, MNIST/LeNet-5, 10 clients, seed 0:

| α | max similarity | τ ceiling |
|---|---|---|
| 0.05 | 0.9188 | 0.0812 |
| 0.5 | 0.8043 | 0.1957 |
| **100** | **0.9549** | **0.0451** ← binding |

All-honest clients must remain singletons, so τ must stay below 0.0451. At
τ = 0.10 honest clients at α = 100 would have been merged, voiding the cluster
cap. **τ = 0.04** leaves ~10% margin. Exact duplicates sit at distance 0 and
merge under any positive τ, so the duplicate check is the lower bound and this
ceiling the upper one — both verified by test.

### 2026-07-30 — Gate 1 line 4b: fixed numeric ratio removed (supersedes the entry below)
*Decided by Anushka. SHA: `839c8331…ed96`. Second authorized modification to
`docs/PLAN.md`.*

The "≥ 2× as many rounds" threshold Claude introduced earlier this session was
**removed**. Anushka's instruction: evaluate by rounds-to-target, but introduce
no arbitrary numerical thresholds.

`docs/PLAN.md` §12 Gate 1 now reads:

> - [ ] **The partitioner's effect is evaluated by convergence behaviour, not
>   by final accuracy alone.** Report rounds-to-target across a range of
>   accuracy targets for both `α` values. `α = 0.1` must require substantially
>   more rounds than `α = 100` to reach the same target, and the separation
>   must be evident across the target range rather than at a single point.
>   Final-accuracy figures are recorded as supplementary evidence.

**Why the removal is right.** 2× was chosen by Claude against a single
observation, which is precisely the reverse-fitting the plan's statistics
discipline exists to prevent (`docs/PLAN.md` §13: 5 seeds, mean ± std). A
criterion judged on the *shape* of the separation across targets cannot be
gamed by one lucky run and does not pretend to a precision that n = 1 cannot
support.

**No observed result changed.** The measured rounds-to-target table is
untouched; 84 vs 21 rounds to 99% is retained as an *observation*, no longer as
a threshold. No experiment re-run, no implementation modified.

### 2026-07-30 — Gate 1 line 4b now scores convergence behaviour, not final accuracy
*Decided by Anushka. **First authorized modification to `docs/PLAN.md`.**
SHA: n/a (uncommitted). Sanctioned by the plan's own closing line: "Update the
risk register and the phase gates as reality arrives."*

**Changed, in `docs/PLAN.md` §12, Phase 1, GATE 1.**

Before:
> - [ ] `α = 100` reaches ≥ 97% MNIST test accuracy; `α = 0.1` is visibly worse
>   (sanity check on the partitioner).

After — split into two lines, the second re-based on convergence:
> - [ ] `α = 100` reaches ≥ 97% MNIST test accuracy.
> - [ ] The partitioner's effect is measured by convergence behaviour, not by
>   final accuracy alone. `α = 0.1` requires **≥ 2× as many rounds** as
>   `α = 100` to first reach 99% MNIST test accuracy.

**Why.** The original criterion failed against a *correctly functioning*
partitioner. MNIST/LeNet-5 at 100 rounds and 1 local epoch saturates under both
partitions (99.25% vs 99.03%; 0.22 pp), so final accuracy has no power to
discriminate α. The penalty is real and large but concentrated early: 39.78 pp
at round 1, and 84 rounds vs 21 to reach 99% (4.0×). The line was measuring the
right property with the wrong instrument.

**Threshold rationale, flagged for override.** The ≥ 2× multiplier is Claude's
choice, not Anushka's instruction, which specified only that rounds-to-target
become the primary criterion. 2× was picked because a null effect is 1.0× and
the observed 4.0× clears it with margin without being reverse-fitted to the
single observation. **If Anushka wants a different multiplier or a different
target accuracy, say so — this number is not load-bearing on anything else.**

**What did not change.** No implementation code was modified. No experiment was
re-run. All previously collected measurements are retained: the α = 100 and
α = 0.1 final-accuracy figures remain in the Results section as required
supplementary evidence, and `docs/PLAN.md` now states that requirement
explicitly.

**Gate 1 is not hereby declared passed.** The criterion changed; the evaluation
against it is Anushka's to call. Phase 2 not started.

### 2026-07-30 — `.python-version` is tracked project source
*Decided by Anushka (R-11). SHA: n/a (uncommitted).*

`.python-version` (contents: `3.12.12`) pins the required interpreter and is
committed as part of the project because it improves reproducibility. It is a
project input, unlike `.claude/`, which is developer-specific configuration.

This is the enforcement counterpart to CLAUDE.md §10's Python 3.12 mandate and
to the `check-tools` guard in the `Makefile`: the guard fails a wrong
interpreter, and this file states which one is right.

### 2026-07-30 — `.claude/` excluded from version control
*Decided by Anushka. SHA: n/a (uncommitted). Resolves O-7.*

> Local Claude Code configuration (`.claude/`) is excluded from version control
> because it is developer-specific configuration rather than project source.

Machine-specific, not part of the research artifact, and not a reproducibility
input. `.gitignore` updated accordingly. `docs/PLAN.md` §10 does not enumerate
`.claude/`, so this fills a gap rather than diverging from the plan; neither
governing document was modified.

### 2026-07-30 — Default branch name: `main`
*Decided by Anushka. SHA: n/a (uncommitted).*

`docs/PLAN.md` specifies no branch name, so this fills a genuine gap rather
than diverging from the plan. `git init` produced `master`; the repository will
use **`main`**.

**Not executed this session.** Anushka scheduled the rename for the time of the
first commit, on a separate explicit instruction. The branch is still `master`
until then. Neither `PLAN.md` nor `CLAUDE.md` was modified to record this — it
is a repository convention, not a specification change.

### 2026-07-30 — No divergence otherwise

*No divergence from `docs/PLAN.md` this session.* Neither `CLAUDE.md` nor
`docs/PLAN.md` was modified. The repository was aligned to the governing
documents, not the reverse (Anushka's explicit instruction).

The three ADRs written this session **record** decisions already fixed in
`docs/PLAN.md`; they do not introduce new ones.

---

## Work order agreed 2026-07-31

Set by Anushka. Recorded so the sequence is not lost across sessions.

1. **Phase 2B grid completes** (running; PID 70994).
2. **Integrity checks** — 30/30 cells, no failed cells, no missing CSVs,
   `phase2b.db` row counts match, no duplicate rows, git tree clean.
3. **Gate 2B report** — only after (2) passes.
4. **Return to C1**, the unresolved `π(C)` mechanism question, *before* any
   further Phase 4 work.

Phase 4 is therefore **paused at the tag above**, not abandoned. `SettleC`,
`BudgetBalance` and `ClusterCap` all wait on C1. Phase 5 not started.

## Setup Anushka must do

| # | Item | Blocks | Steps | Verification |
|---|---|---|---|---|
| **S-5** | **Read every line of Solidity personally** — Gate 4 criterion 8 | **Gate 4 closure; all of Phase 6 (Sepolia deploy)** | ~1,400 lines across `contracts/src/{RegistryC,CommitC,SlashC,SettleC}.sol` at tag `phase4-settlement-complete`. `docs/PLAN.md` §12 states this is **not delegable**, and §15 warns generated Solidity is "plausible-looking wrong" often enough to make it mandatory. Suggested order: RegistryC (bond custody) → SlashC (the Tier-1/Tier-2 split) → CommitC → SettleC | Gate 4 line 8 marked PASSED in this ledger by Anushka, not by Claude |
|---|---|---|---|---|
| S-1 | ~~**Install Python 3.12**~~ — **DONE 2026-07-30**, verified `Python 3.12.12` | Gate 0 line 4; all of Phase 1 | `pyenv` is already installed at `/opt/homebrew/bin/pyenv`. `pyenv install 3.12 && pyenv local 3.12` — or any other route that puts `python3.12` on PATH | `python3.12 --version` prints 3.12.x; then `make setup` proceeds past `check-tools` |
| S-2 | ~~**Install Foundry**~~ — **DONE 2026-07-30**, verified `forge 1.7.1` | Gate 0 line 4; Phase 4 | `curl -L https://foundry.paradigm.xyz \| bash` then `foundryup` (`docs/PLAN.md` §8.1). Not run on Anushka's behalf: this pipes a remote script to a shell and installs a toolchain outside the repository | `forge --version` prints a version |
| S-3 | **Decide: authorize staging + first commit** | Gate 0 line 3 ("Three ADRs committed") | Confirm whether Claude should `git add` + `git commit` the Phase 0 scaffold, and with what commit message convention | first commit exists; `git rev-parse HEAD` returns a SHA, which result rows then carry |
| S-4 | **Rule on the ADR-003 numbering collision** | ADR hygiene; Phase 1 (Week 3 Shapley decision) | See Open issue O-1 | a decision recorded here under "Design decisions changed" |

**Not yet due — do not action now.** MetaMask, Alchemy RPC, Sepolia faucet ETH,
Etherscan API key (`docs/PLAN.md` §8.2) are **Week 7** items, deliberately
requested early because faucets rate-limit. Vercel and the cloudflared tunnel
are Week 12. None is requested at Phase 0. No paper result depends on Sepolia.

---

## Open issues

### Rulings received from Anushka — 2026-07-30 (session 1)

*Appended per CLAUDE.md §5: these are new rows referencing the originals below,
which are left unchanged. A ruling changes an issue's **status**, not its
history.*

| Ref | Rules on | Ruling | Effect |
|---|---|---|---|
| R-13 | O-9 (no MPS enforcement) | Leave MPS untouched — neither disable nor enable. Record that CPU-only enforcement is implemented in the appropriate implementation phase | O-9 **deferred to implementation phase**. No code, no config, no flag changed this session |
| R-12 | O-11 (`.zshrc`, `.zshrcc`) | Delete both from the repository root as accidental copies. Do not touch `~/.zshrc` | **Executed** 2026-07-30 — see Completed. Home config verified byte-identical after deletion |
| R-11 | O-11 (`.python-version`) | Commit as part of the project — it pins the required interpreter (3.12.12) and improves reproducibility | **Accepted.** File left in place, untracked pending commit authorization (R-4 still withheld). Deliberately **not** added to `.gitignore` |
| R-10 | O-10 (clean-clone verification) | Do not execute now. Record as a **mandatory Gate 0 verification** that must be completed immediately before Gate 0 is finally closed | O-10 **promoted to a Gate 0 closing condition** — see Gate ledger. Not executed |
| R-9 | O-8 (dependency pinning) | Do not create lockfiles in Phase 0. No `requirements.lock`, `uv.lock`, `poetry.lock`, `package-lock.json`, or equivalent. Do not modify the `Makefile`. Dependency management belongs with the implementation that introduces the dependencies | O-8 **reclassified as a Phase 1 engineering task** (E-5). `Makefile` untouched. No lockfile created |
| R-8 | O-4 (Foundry missing) | *Status change, not a ruling.* Anushka installed Foundry 1.7.1 at `~/.foundry/bin`; `~/.zshenv` exports it | O-4 **resolved** 2026-07-30. Remains a documented prerequisite; nothing auto-installed |
| R-7 | O-3 (Python 3.12 missing) | *Status change, not a ruling.* Anushka installed Python 3.12.12 via pyenv | O-3 **resolved** 2026-07-30. Requirement itself unchanged and unrelaxed; `Makefile` still exits 2 if 3.12 is absent |
| R-6 | O-7 (`.claude/` untracked) | Exclude from version control — developer-specific configuration, not project source | O-7 **resolved**. `.gitignore` updated; `.claude/` no longer appears in `git status` |
| R-5 | O-5 (default branch `master`) | Rename to `main` — **but not now.** The rename is to happen at the time of the first commit, on a separate explicit instruction | O-5 **decided, execution deferred**. No `git branch -m` run this session |
| R-4 | S-3 (commit authorization) | Withheld again. Do not `git add`. Do not `git commit` | Gate 0 line 3 remains **PARTIAL**. Working tree stays fully untracked |
| R-3 | O-1 (ADR-003 collision) | Do not guess, do not renumber. Keep `ADR-003-fixed-point.md` **unchanged**. Defer the TMC-Shapley ADR number until Anushka decides the scheme | O-1 **remains open by instruction**. No fourth ADR created. `docs/ADR-003-fixed-point.md` untouched since creation |
| R-2 | O-4 (Foundry missing) | Foundry stays a **mandatory** prerequisite. Do not install software automatically. Do not invoke remote installation scripts. Document only | O-4 **remains open as an environment prerequisite**, not a defect to route around |
| R-1 | O-3 (Python 3.12 missing) | Python 3.12 **remains mandatory**. Do not relax. Keep `make setup` failing when it is absent. Add no 3.13 compatibility code. Do not amend `PLAN.md` or `CLAUDE.md` to accommodate another interpreter | O-3 **remains open as an environment prerequisite**. `Makefile` left exactly as written — it still exits 2 on missing `python3.12` |

**Net effect on Gate 0: unchanged. Still NOT PASSED.** No ruling closed a gate
line; two rulings explicitly keep lines open.

### Issue register

| # | Issue | Severity | Detail | Status |
|---|---|---|---|---|
| O-18 | Quantization bound was initially wrong | **Resolved** 2026-07-31 | The documented and asserted bound `0.5/SCALE` is false in float64 above roughly `\|x\| ~ 1e5`; measured violation at `x = -728691.6839285` (5.00004e-07 vs 5e-07). Corrected to `0.5/SCALE + \|x\|·2⁻⁵²`. Regression test pins the violating value. **This is the number that feeds `ε` in the paper** | Fixed; bound now magnitude-dependent |
| O-21 | A client can escape Tier-2 escrow by deregistering before settlement | **High** | Found while fixing the invariant failure. Encumbrance is applied when an escrow *opens*, but a client may commit, deregister and withdraw its bond **before** settlement reaches it — escaping escrow entirely, and with no bond left to slash if a Tier-1 fault is later proven. The inconsistent *state* is now unreachable (`encumber` rejects unregistered clients); the *economic* gap is not closed. Fixing it means encumbering at commit time, i.e. a client that has committed in an open round may not leave until that round settles — a protocol design decision | Open — needs Anushka's ruling |
| O-19 | ~~Foundry dependencies not pinned to commit SHAs~~ | Medium | **RESOLVED 2026-07-31.** Pinned to tags with SHAs recorded in `contracts/DEPENDENCIES.md`; verification procedure documented | **Resolved** |
| O-20 | T1.4's challenge predicate is unspecified | Medium | §2 defines T1.4 as "declared dataset size inconsistent with the committed Merkle root", verified by an `O(log n)` proof. `CommitC` implements the inclusion primitive (`verifyInclusion`, `processProof`), but **what exactly constitutes the inconsistency a challenger proves** is not specified — a single inclusion proof cannot establish a tree's leaf count. Not invented | Open — needs Anushka's ruling |
| O-17 | ~~§6.1 commitment cannot support the one-step dispute it specifies~~ | Medium | **RESOLVED 2026-07-31 by ruling.** §6.1's `c_i` kept verbatim and unchanged; `checkpoint_hash` bound by a separate extension commitment `d_i`, used exclusively for dispute verification. Independence asserted in both directions by test; `c_i` recomputed independently and asserted equal to §6.1 | **Resolved** |
| O-16 | ~~Gate 3 says "14 enumerated edge cases"; §11 lists **15**~~ | Low | **ACCEPTED AS IMPLEMENTED 2026-07-31.** Counted directly: zero clients · one client · all flagged · all honest · `Σρu==0` · negative `u` · duplicate commitment · late reveal · late dispute · double dispute · bond below `bMin` · cluster of 1 · cluster of all · identical updates · int64 overflow — **15 items**. All 15 tested, plus 15 additional. The documentation inconsistency is recorded and left standing in `docs/PLAN.md` per decision B6 | **Accepted** |
| O-15 | `SUMMARY.md` has uncommitted edits after commit `839c8331` | Low | The gate ledger, clean-clone results and commit SHA were written to `SUMMARY.md` *after* the first commit, so the working tree is dirty. A second commit was not made — authorization covered the first commit only. Not a defect; noted so the state is not mistaken for drift | Open — needs Anushka's go-ahead for a follow-up commit |
| O-14 | Gate 0 lines 1–2 remain genuinely incomplete | Medium | The delta statement and related-work matrix are not written. Anushka has ruled they are hers and must not block implementation, so Gate 0's *engineering* scope is marked passed — but the two lines are recorded as **outstanding**, not closed. They still gate the paper, and docs/PLAN.md §19 risk 7 flags "paper started too late" at ~35% likelihood with the trigger "no `paper/` commits by end of Week 2" | Open — Anushka's, by design |
| O-13 | ~~Result rows carry `git_sha="no-commits"`~~ — **RESOLVED** 2026-07-30 by commit `839c8331…ed96`; `git_sha()` verified to return the real SHA | **High** | `SimConfig.config_hash` and `seed` are recorded correctly, but `git rev-parse HEAD` fails because the repository has no commits (R-4 withholds authorization). CLAUDE.md §3 requires seed + config_hash + git SHA on **every** result row, and docs/PLAN.md §12 Gate 9 checks it. The sentinel is emitted honestly rather than faked, but **no Phase 1 number is fully provenance-stamped until a commit exists.** Gate 1 numbers below are affected | Open — resolved by authorizing the first commit |
| O-12 | `Makefile` installs unpinned; `requirements.txt` pins | Low | `make setup` still runs `pip install torch torchvision …` with bare names, so a fresh machine can resolve versions different from `requirements.txt`. The `Makefile` was left untouched deliberately: ruling R-9 forbade modifying it. Reconciling the two is a one-line change awaiting authorization | Open — needs Anushka's ruling |
| O-11 | Three untracked files appeared in the repo root during environment setup, not created by Claude | Medium | `.python-version` (`3.12.12`) — legitimate `pyenv local` output; **recommend committing**, it pins the interpreter and supports reproducibility. `.zshrc` (100 B) and `.zshrcc` (235 B) — copies of home shell configuration, the second an apparent filename typo; both contain only `PATH`/`pyenv` exports, **no secrets** (checked). Both are inert here: zsh reads `~/.zshrc`, never a project-local one. They are not project source and would pollute the artifact if committed. **Not deleted — no authorization to remove Anushka's files** | Open — awaiting Anushka's decision on each |
| O-10 | Gate 0 line 4 not verified against a genuinely clean clone | Low | `.venv/` pre-existed, so every `pip install` was a no-op. The PASS covers "`make setup` runs to completion, exit 0", not "resolves and downloads dependencies from nothing". Gate 10 (`docs/PLAN.md` §12) independently requires `README.md` verified by cloning into a fresh directory and running `make setup && make test`, so this is re-tested later regardless | Open — clean-clone run offered, awaiting Anushka |
| O-9 | Nothing yet enforces "no MPS" | Medium | `make setup` reports `MPS available: True`. CLAUDE.md §4 and `docs/PLAN.md` §7 disable MPS deliberately for float determinism, which ADR-002's bit-for-bit recomputation depends on. No code exists yet to enforce it — this is a Phase 1 obligation, recorded now so it is not forgotten | Open — Phase 1 |
| O-8 | Python dependencies are unpinned | Medium | `docs/PLAN.md` §7 justifies omitting Docker on the grounds that "a `Makefile` plus **pinned lockfiles**" satisfies reproducibility. The current `Makefile` installs bare package names, so a future `make setup` can resolve different versions — directly at odds with the reproducibility mandate in CLAUDE.md §3 and the artifact-DOI deliverable (§20). Observed versions are recorded under Completed as an interim record. Fix is a pinned requirements file; **not created, as it is beyond the Phase 0 scaffold Anushka approved** | Open — needs Anushka's authorization |
| O-6 | Process failure by Claude, logged for the record | Low | In the first reply of this session Claude reported having read `docs/PLAN.md` "completely". The read was in fact truncated at line 759 of 991; lines 760–991 (§13–§20: experimental design, quality gates, timeline, panel script, paper outline, risk register, deliverables) were not read until later in the same session, before any ADR was written. No output was produced from the unread portion in the interim. Corrective practice: verify read completeness before asserting it | Logged, corrected |
| O-5 | Git default branch is `master` | Low | `git init` produced `master`; git hinted the default changes to `main` in Git 3.0. `docs/PLAN.md` specifies no branch name. Not renamed — no authorization to invent the convention | Awaiting Anushka |
| O-4 | Foundry not installed on host | High | `forge` not on PATH. `docs/PLAN.md` §8.1 prerequisite. Blocks Gate 0 line 4 and all of Phase 4 | See S-2 |
| O-3 | Python 3.12 not installed on host | High | CLAUDE.md §10 mandates Python 3.12. Host default is Python 3.13.12; 3.11.9 and 3.10 also present. **`make setup` was deliberately written to fail rather than silently substitute 3.13** — a different interpreter changes float behaviour, and float determinism is load-bearing for the bit-for-bit recomputation in ADR-002 and the boundary test in ADR-003. Blocks Gate 0 line 4 | See S-1 |
| O-2 | Gate 0 lines 1–2 are outside Claude's permitted scope | Medium | `docs/PLAN.md` §12 Phase 0 assigns the delta statement and related-work matrix to the same phase Claude scaffolds, but CLAUDE.md §1 prohibits Claude from writing them. Gate 0 therefore cannot be closed by Claude alone. Not a defect in either document — a genuine ownership split that must be tracked, not silently rounded up | Open by design; see U-1, U-2 |
| O-1 | ADR-003 numbering collision | Medium | `docs/PLAN.md` §10 and CLAUDE.md §10 name `ADR-003-fixed-point`. CLAUDE.md §14 and `docs/PLAN.md` §16 cite "ADR-003" for a *different* decision: TMC-Shapley vs exact Shapley. `docs/PLAN.md` §13 and §19 risk 8 schedule that decision for **Week 3 (Phase 1)** and require it be recorded in an ADR. This session wrote ADR-003 as fixed-point, per the filename Anushka approved, and did **not** write the Shapley ADR (out of phase). The Shapley decision needs a number — likely ADR-004 — but assigning one is a decision Claude will not invent | Awaiting Anushka; see S-4 |

---

## Discrepancies discovered this session

*Consolidated index. Each is also reflected in the sections above.*

| # | Discrepancy | Status |
|---|---|---|
| D-7 | Foundry / `forge` not installed | **Open** → O-4, S-2 |
| D-6 | Python 3.12 not installed; host default is 3.13.12 | **Open** → O-3, S-1 |
| D-5 | ADR-003 referenced for two different decisions across governing documents | **Open** → O-1, S-4 |
| D-4 | Gate 0 lines 1–2 are user-owned research writing, not Claude-buildable | **Open by design** → O-2, U-1, U-2 |
| D-3 | Not a git repository | **Resolved** 2026-07-30 — `git init`; no commits (unauthorized) |
| D-2 | `SUMMARY.md` did not exist | **Resolved** 2026-07-30 — this file created |
| D-1 | `docs/PLAN.md` did not exist; plan was at repo root as `ATTEST-FL-PROJECT-PLAN.md`, no `docs/` directory | **Resolved** 2026-07-30 — copied to `docs/PLAN.md`, SHA-256 verified identical, originals then removed. `CLAUDE.md` was **not** modified to accommodate the old layout |
