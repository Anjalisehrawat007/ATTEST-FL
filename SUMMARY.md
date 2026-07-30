# ATTEST-FL — Build log

Maintained per CLAUDE.md §5. **Append; never rewrite history.** Corrections are
new rows referencing the old. Newest-first within each section. "Result" columns
contain actual observed output, never "should pass".

**Repository git SHA at time of writing: none.** `git init` was run this
session; staging and committing were explicitly not authorized. Rows below
carry `SHA: n/a (uncommitted)` until the first commit exists.

---

## Gate ledger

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

*None this session.* No experiment was run, so no claim (N1, N2, N3) has been
strengthened, weakened, or falsified. Gate 2 — the kill gate for N1 — is four
phases away.

---

## Design decisions changed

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

## Setup Anushka must do

| # | Item | Blocks | Steps | Verification |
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
| O-13 | Result rows carry `git_sha="no-commits"` | **High** | `SimConfig.config_hash` and `seed` are recorded correctly, but `git rev-parse HEAD` fails because the repository has no commits (R-4 withholds authorization). CLAUDE.md §3 requires seed + config_hash + git SHA on **every** result row, and docs/PLAN.md §12 Gate 9 checks it. The sentinel is emitted honestly rather than faked, but **no Phase 1 number is fully provenance-stamped until a commit exists.** Gate 1 numbers below are affected | Open — resolved by authorizing the first commit |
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
