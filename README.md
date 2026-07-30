# ATTEST-FL

Attributability-tiered economic settlement for blockchain-based federated
learning.

**Status: Phase 0 (repository scaffold). Gate 0 not passed.** See `SUMMARY.md`
for the build log, gate ledger, and open issues.

---

## Governing documents

| File | Role |
|---|---|
| `docs/PLAN.md` | The specification. Overrides implementation judgement. |
| `CLAUDE.md` | The operating manual: how work proceeds in this repository. |
| `SUMMARY.md` | The build log. Gate results, deferrals, and open issues. |
| `docs/ADR-*.md` | Architecture decision records. |

`docs/PLAN.pdf` is a rendered copy of the plan; `docs/PLAN.md` is the source of
truth.

## Hardware envelope

MacBook Air M2, 8 GB unified memory, **CPU only**. Peak RSS must stay under
2 GB. No CUDA. No MPS — disabled deliberately for float determinism. No cloud
compute, no paid APIs, no GPU. (`docs/PLAN.md` §7, CLAUDE.md §4.)

## Setup

Prerequisites, per `docs/PLAN.md` §8.1 — `make setup` verifies each and fails
with the install command if one is missing:

- **Python 3.12** (CLAUDE.md §10)
- **Foundry** — `curl -L https://foundry.paradigm.xyz | bash && foundryup`
- **Node** v20 or newer

```bash
make setup
```

Local development needs no MetaMask, no faucet, and no RPC provider: `anvil`
prints twelve pre-funded accounts on startup (`docs/PLAN.md` §8.1). External
accounts are first needed in Week 7 for the Sepolia deployment (§8.2) — and no
paper result depends on Sepolia, since every gas number is reproducible from
`anvil`.

## Secrets

`.env` is gitignored and never committed. `.env.example` carries key names only.
A private key goes nowhere except `.env`. Throwaway wallet only — never one
holding real assets. (`docs/PLAN.md` §8.3.)

## Make targets

Only targets valid at the current phase exist. Later targets
(`chain`, `test`, `run`, `grid`, `figures`, `abi` — `docs/PLAN.md` §12) are
added by the phase that implements them, rather than existing as stubs that
could be mistaken for passing checks.

| Target | Status |
|---|---|
| `setup` | Implemented (Phase 0) |
| `chain` | Phase 1 |
| `test` | Phase 1 onward |
| `run` | Phase 5 |
| `grid` | Phase 9 |
| `figures` | Phase 9 |
| `abi` | Phase 4 |

## Repository layout

Implementation directories are created by the phase that needs them
(`docs/PLAN.md` §10 gives the target structure). `frontend/` must not exist
before Gate 2 passes and Anushka says so explicitly (CLAUDE.md §2).

```
.
├── CLAUDE.md
├── README.md
├── SUMMARY.md
├── Makefile
├── .env.example
├── .gitignore
└── docs/
    ├── PLAN.md
    ├── PLAN.pdf
    ├── ADR-001-offchain-scoring.md
    ├── ADR-002-recompute-not-zk.md
    └── ADR-003-fixed-point.md
```
