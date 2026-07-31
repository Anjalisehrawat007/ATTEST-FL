# ATTEST-FL — Full Project Plan

**Paper title (for IEEE submission)**

> **Unattributable Slashing Evicts High-Value Clients: Attributability-Tiered Economic Settlement for Blockchain-Based Federated Learning**

**Short name:** ATTEST-FL — *Attributability-Tiered Economic SettlemenT for Federated Learning*

**Mode (per engineering playbook §1):** **Research/ML primary + Portfolio secondary.**
Optimize for reproducibility and correctness of claims first; designer-grade UI second.
Production-mode gates (multi-tenant auth, rate limiting, multi-region) are explicitly **out of scope** and named as such — not silently skipped.

**Deliverables**
1. IEEE conference paper (6–8 pages, IEEEtran) with experimental results and statistics.
2. Deployed full-stack prototype (Sepolia testnet contracts + Vercel dashboard) for live VIT faculty panel demonstration.
3. Public artifact repository with a DOI, seeded experiment grid, and committed result CSVs.

**Hard constraints**
MacBook Air M2, 8 GB unified memory, CPU only. Free/open-source only. No paid GPU, no paid cloud, no paid API. All third-party accounts used are free-tier.

---

## Table of contents

1. [Problem statement — plain language](#1-problem-statement--plain-language)
2. [Novelty](#2-novelty)
3. [Related work and exact pre-emption boundaries](#3-related-work-and-exact-pre-emption-boundaries)
4. [Threat model](#4-threat-model)
5. [System architecture](#5-system-architecture)
6. [Protocol and algorithms](#6-protocol-and-algorithms)
7. [Technology stack](#7-technology-stack)
8. [Prerequisites and account setup — read before Phase 0](#8-prerequisites-and-account-setup--read-before-phase-0)
9. [UI/UX design specification](#9-uiux-design-specification)
10. [Repository structure](#10-repository-structure)
11. [Pre-mortem (five perspectives)](#11-pre-mortem-five-perspectives)
12. [Implementation plan — phases with hard gates](#12-implementation-plan--phases-with-hard-gates)
13. [Experimental design](#13-experimental-design)
14. [Quality gates](#14-quality-gates)
15. [Timeline and honest effort estimate](#15-timeline-and-honest-effort-estimate)
16. [CLAUDE.md for the repository](#16-claudemd-for-the-repository)
17. [Panel demonstration script](#17-panel-demonstration-script)
18. [Paper outline](#18-paper-outline)
19. [Risk register](#19-risk-register)
20. [Final deliverables checklist](#20-final-deliverables-checklist)

---

## 1. Problem statement — plain language

Hospitals want a shared diagnostic model without handing over patient records. Federated learning (FL) allows this: each hospital trains on its own data and transmits only model updates. A central aggregator averages them.

Two problems break this in practice.

**Free-riding.** A participant submits a fake or recycled update, contributes nothing, and still collects its share of the reward.

**Poisoning.** A participant deliberately submits a harmful update to degrade or backdoor the shared model.

The standard fix in the literature is to add a blockchain: commit a hash of every update on-chain, score each update's quality, pay good contributors from a reward pool, and **confiscate part of the deposit — "slash" — from bad ones**.

**Here is the flaw this project attacks.**

The system cannot *prove* that a client misbehaved. It has no access to the client's data. All it can do is run a statistical detector over the submitted update vector and ask: *does this look unusual compared to everyone else's?*

In real cross-silo settings, data is non-IID — every hospital has a different case mix. And the hospital whose updates look **most unusual** is very often the hospital holding the **rarest and most clinically valuable cases**. A specialist oncology centre looks like an outlier precisely *because* its data is not redundant with everyone else's.

So when you attach real money to that detector, you build a mechanism that financially punishes your most valuable participants. They fail the individual-rationality test first, and they exit first. The mechanism destroys the value it was built to protect.

**Blockchains already solved this for themselves.** Ethereum's Casper slashes a validator only for faults it can *prove* — signing two conflicting blocks (equivocation). It never slashes because a validator "looked suspicious." The cryptoeconomic literature states this precisely: safety violations are fully attributable in BFT-based proof-of-stake protocols, whereas liveness violations are not attributable in *any* protocol.

**No blockchain-FL paper has carried that distinction over.** This project does, measures the damage caused by ignoring it, and provides the mechanism that fixes it.

---

## 2. Novelty

Three claims, in dependency order. **N1 and N2 are the paper. N3 is upside and is explicitly cuttable.**

### N1 — Anti-selectivity of statistical slashing (primary; empirical)

**Claim.** In non-IID federated learning, the probability that an honest client is falsely flagged by a standard misbehaviour detector is **positively correlated with that client's true marginal contribution**.

**Why it should hold.** Detectors flag divergence from the aggregate. A client holding rare classes both (a) diverges most from the mean update and (b) has the highest leave-one-out utility. The detector's error mode is *aligned with value*, not orthogonal to it.

**Measurement.** For each honest client `i`: compute true marginal utility `u_i` (leave-one-out validation utility) and empirical false-flag rate `p_i` across rounds, sweeping Dirichlet concentration `α ∈ {0.05, 0.1, 0.3, 0.5, 1.0, 100}`. Report Spearman `ρ(u_i, p_i)` with p-values, plus **value-weighted eviction loss**.

*Value-weighted eviction loss, defined 2026-07-31.* The original gloss —
"expected utility lost per unit of stake slashed" — cannot be evaluated as a
single ratio, because under ATTEST-FL a Tier-2 flag **never** slashes: the
denominator is zero by construction. The two mechanisms inflict different
*kinds* of loss (`L_thr = σ·b` from the bond; `L_att = c·W` in recoverable
delay), so the quantity is split in two:

- **Primary, empirical, parameter-free — the value-weighting factor**

  ```
  VW = [ Σ_i p_i·u_i / Σ_i p_i ] ÷ [ (1/n) Σ_i u_i ]
  ```

  `VW > 1` means flagging concentrates on high-utility clients; `VW = 1` means
  flagging is value-neutral. This is the anti-selectivity of N1 as a scale-free
  number, and it is what Gate 2's second criterion is scored on.

- **Secondary, economic, explicitly parameterized**

  ```
  VWEL(mech) = L_mech · Σ_i p_i·u_i
  ```

  reported as a **curve over the `σb : cW` ratio**, never at a single invented
  parameter point. Note honestly that the mechanism comparison reduces to
  `σb > cW`, which is a consequence of N2's bounded `L` rather than an
  empirical finding; the empirical content lives entirely in `VW` and in
  `Σ_i p_i·u_i`. Economic parameters do not exist until Phase 3/4, so the
  IR-based eviction count is deferred to Phase 3.

  See SUMMARY.md, "Design decisions changed", 2026-07-31.

**Why this is novel.** Detector papers report AUC/precision/recall. None of them ask what the *identity of the false positives* is, and none connect it to an economic mechanism. Existing evidence supports the premise but stops short of the claim: statistics-based free-riding detection is documented to misclassify honest clients once the attacker fraction exceeds roughly 40%, and weak detectors sit at false-positive rates around 0.31–0.38 while the strongest reach 0.00–0.11. Nobody has correlated those false positives with contribution value.

**Status:** no pre-emption found.

### N2 — Attributability partition and IR restoration (primary; mechanism + proposition)

**Claim.** Partitioning faults by *attributability* and confining deterministic penalties to the attributable class is **necessary** for honest-client individual rationality at empirically observed detector error rates.

**Individual-rationality constraint.** An honest client participates only if

```
E[π_i] − c_train − Pr[false flag] · L ≥ 0
```

- **Threshold slashing:** `L = σ·b` (a fraction of the posted bond is confiscated). With FPR ≈ 0.3, IR fails — and by N1 it fails *first* for the highest-`u_i` clients.
- **ATTEST-FL:** `L = c·W` (opportunity cost of a `W`-round settlement delay, fully recoverable by winning a dispute). IR holds for every honest client regardless of FPR.

**Fault partition.**

*Tier 1 — cryptographically attributable → deterministic slash. All checks O(1) or O(log n) on-chain:*

| # | Fault | On-chain check |
|---|---|---|
| T1.1 | Commitment/reveal mismatch | `keccak256` inequality |
| T1.2 | Stale round id in signed commitment | integer compare vs current round |
| T1.3 | Duplicate commitment within a round | mapping membership |
| T1.4 | Declared dataset size inconsistent with committed Merkle root over sample indices | Merkle proof verify, O(log n) |

*Tier 2 — statistically inferred → **never slash**.* Payout routes to a time-locked escrow for `W` rounds. The flagged client may open a **recomputation dispute**: reveal `seed_i` plus a sampled minibatch index set; any party recomputes **one** SGD step and submits the resulting hash; the contract compares it to the original commitment. Loser forfeits a challenge bond.

**Design precedent to cite:** optimistic-rollup fraud-proof windows — Arbitrum uses a 6.4-day challenge period, Optimism uses 7 days; both resolve by interactive verification with the losing asserter's bond slashed. This project imports that semantics into FL settlement.

**Critical engineering choice:** the dispute uses **recomputation, not zero-knowledge proofs**. ZK proof-of-training is infeasible on 8 GB with no GPU — even purpose-built work in this area required anomaly-aware client sampling plus recursive proofs plus pruning-based layer selection just to make proving affordable on real hardware. A recomputation fraud proof buys attributability for the price of one hash comparison.

**Status:** no pre-emption found. This is the cleanest gap in the space.

### N3 — Cluster-capped bonded settlement (secondary; cut if not converging by end of Week 11)

Score **latent clusters** rather than reported identities: partition updates by similarity on random projections, cap total payout to any cluster at what that cluster would receive as a single player, and require a floor bond `b ≥ b*(k, ε)`.

Split-gain `≤ O(kεB)`; split-cost `≥ (k−1)(cb + g)`. Therefore splitting into `k ≥ 2` identities is unprofitable when `b ≥ O(εB)/c`.

**Positioning is mandatory here** (see §3): this *extends* existing false-name-resistant attribution work along the economic-bond and on-chain-cost dimensions those papers do not address. Do not present it as the first treatment of identity splitting — it is not.

---

## 3. Related work and exact pre-emption boundaries

Read these in Week 1–2 **before writing any code**. For each, write one sentence naming the exact claim you extend. If you cannot write that sentence, you do not yet understand your own contribution.

| Paper | What it does | What it does NOT do — your opening |
|---|---|---|
| **Quotient Semivalues for False-Name-Resistant Data Attribution** (arXiv 2605.07663) | Proves exact reported-identity Shapley fairness is incompatible with unrestricted false-name-proofness; gives closed-form Shapley split-gain `G_Sh(n,k) = nk/(n+k−1)`; constructs quotient semivalues over evidence-backed clusters; ships **DataMarket-Gym** | Uses **no bond/stake**. Not federated learning. Not on-chain — quotient clustering is not integer-computable within block gas limits. No slashing, no dispute, no settlement finality |
| **Faithful Group Shapley Value** (arXiv 2505.19013, NeurIPS 2025) | Names the "shell company attack" — splitting data among subsidiaries; faithfulness axiom (valuation invariant to subdivision) | Data-valuation setting only. No FL loop, no chain, no bond, no penalty mechanism |
| **Data Overvaluation Attack / Truth-Shapley** (arXiv 2502.00494) | First data-overvaluation attack **in FL**; Bayesian-truthful valuation metric | Attacks value *misreporting at a fixed identity*, not partitioning across multiple registered identities. No bond, no slashing |
| **KFCA** (arXiv 2605.04747) and **Blockchain + Multi-Task Peer Prediction** (arXiv 2603.28434) | On-chain-friendly, integer-computable, real-time peer-prediction reward; strongly truthful under honest majority | Targets truthfulness under honest majority. No false-name/splitting analysis. No bond. No attributability partition. **Use as your strongest baseline** |
| **STAKESURE** (arXiv 2401.05797) | Cryptoeconomic safety; states plainly that safety violations are attributable and slashable while liveness violations are not attributable in any protocol | Not FL. Supplies the *concept* you import — cite as the conceptual anchor for N2 |
| **Replication-robustness lineage** — Agarwal/Dahleh/Sarkar (ACM EC 2019); Han et al. (arXiv 2006.14583, Shapley not replication-robust in submodular games, Banzhaf/LOO are); Xu et al. (NeurIPS 2021 robust volume); arXiv 2310.06000 | Robustness-to-replication definitions and constructions | All generic data/analytics markets. None is an on-chain FL settlement rule. None derives a bond |
| **Sybil-proof mechanism design** — arXiv 2407.14485; arXiv 2306.17024 (no operator satisfies efficiency + symmetry + null-player + additivity + Sybil-proofness); Yokoo et al. (GEB 2004, VCG is not false-name-proof); Wagman & Conitzer (AAAI 2008 / IJGT 2013 — an *exogenous* per-identity cost restores false-name-proofness) | Impossibility results and the costly-identity feasibility result | Wagman–Conitzer is over 2-alternative voting, not FL, and does not derive a magnitude. Your `b*(ε)` inverts a split-gain bound into a *required* bond in FL — this is the confirmed open step |
| **BCFL papers with deposits** — arXiv 2307.10492 ("collateral deposit … forfeited"); arXiv 2307.00543 (a "fixed sum" stake); FLARE (Sensors 2026) | Assert a fixed deposit as Sybil friction | Assert, never derive. No relation between deposit magnitude and detector error or split-gain |
| **Detector baselines** — FoolsGold; PASS (arXiv 2207.07292); weight-evolving-frequency detection (Inf. Sci. 668, 2024); ZeTFRI (IEEE JSAC 43(6), 2025); FRIDA | Free-rider/poisoning detection | Report AUC/precision. **Do not identify who the false positives are.** This is the N1 opening |

**Gas evidence that justifies the off-chain scorer** (cite in the systems section): on-chain aggregation costs roughly 393 K gas at 10 parameters, 2.4 M at 100, 22.9 M at 1 000, and about 2.4 **billion** at 100 000 — far beyond the ~30 M block gas limit — while registration/staking is a flat ~45 373 gas and reward distribution a flat ~219 961. Prior BCFL systems report ~1.39 M gas for a weight-hash submission and ~2.15 M for contract deployment. **Your settlement rule lives in the cheap, flat region; anything that scores on-chain does not.**

**Honesty clause you must write into the paper.** The scorer is off-chain, therefore the system is **auditable, not trustless**: any party can recompute `(u, ρ, cluster)` from public commitments and CAS blobs and challenge a settlement on-chain. Claiming trustlessness here is the overclaim reviewers catch immediately.

**Re-run this literature search the week before submission.** Five of the constraining papers are 2026 preprints; pre-emption risk is live and concentrated in this window.

---

## 4. Threat model

Participants are **rational**, not merely Byzantine — they deviate when deviation is profitable.

**Deviation space**

| ID | Deviation | Detectable as |
|---|---|---|
| D1 | Shirk effort (free-ride: recycle, scale, or fabricate an update) | statistical (Tier 2) |
| D2 | Split one dataset across `k` **legitimately registered** identities | statistical + structural (N3) |
| D3 | Replicate/duplicate updates across identities | statistical (redundancy) |
| D4 | Collude across identities to game similarity scoring | statistical |
| D5 | Replay a stale-round update | **attributable (T1.2)** |
| D6 | Misreport declared dataset size | **attributable (T1.4)** |
| D7 | Commit one vector, reveal another | **attributable (T1.1)** |
| D8 | Double-submit within a round | **attributable (T1.3)** |
| D9 | Poison the model (targeted or untargeted) | statistical (Tier 2) |

**Explicitly assumed, and stated as a limitation:** registration is permissioned via a consortium CA, so D2 uses *legitimate* identities — this is exactly what certificate-based identity management and on-chain identity registration do **not** prevent. Registration stops *fake* identities; it does not stop strategic partitioning of a *real* one. That conflation is pervasive in the literature and you should name it.

**Out of scope (name these, do not hide them):** gradient-inversion privacy attacks; consensus-layer attacks on the underlying chain; collusion between the scorer and a client (mitigated by public recomputability, not eliminated); adaptive attackers who learn the clustering threshold online.

---

## 5. System architecture

```
┌──────────────── FRONTEND — Next.js on Vercel ─────────────────────────────┐
│  Consortium Settlement Console                                            │
│   • Round timeline with per-client settlement lane                         │
│   • Contribution × false-flag-risk scatter          ◀── THE MONEY CHART    │
│   • Mechanism toggle:  [Threshold Slashing] ⇄ [ATTEST-FL]  ◀── live A/B    │
│   • Escrow queue + "Open Dispute" (real MetaMask transaction)              │
│   • Gas ledger, per contract function                                      │
└────────────┬────────────────────────────────────┬─────────────────────────┘
             │ REST + WebSocket                   │ JSON-RPC (wagmi/viem)
             ▼                                    ▼
┌──── BACKEND — FastAPI (Python) ────────┐  ┌──── CHAIN — Solidity 0.8.26 ──────┐
│                                         │  │                                   │
│  Orchestrator    round state machine    │  │  RegistryC   identity ↔ bond,     │
│  FLSimulator     PyTorch, 10 clients    │  │              bMin enforcement,    │
│  Partitioner     Dirichlet(α)           │  │              deregistration       │
│  Scorer          u_i (leave-one-out)    │─▶│  CommitC     commit / reveal,     │
│  Clusterer       random-proj + cosine   │  │              duplicate + stale    │
│  Detectors       FoolsGold, cosine-thr, │  │  SettleC     integer payout,      │
│                  WEF-style, PASS-style  │  │              cluster cap,         │
│  Challenger      1-step SGD recompute   │  │              fixed budget B       │
│  Repository      SQLite (runs, metrics) │  │  SlashC      Tier-1 slash |       │
│                                         │  │              Tier-2 escrow +      │
│  Boundary rule: int64 × 1e6 only.       │  │              dispute window       │
│  No float ever crosses into Solidity.   │  │                                   │
└─────────────────────────────────────────┘  └───────────────────────────────────┘
                    Anvil (development)  →  Sepolia (demo deployment)

INVARIANT: the contract performs no machine learning.
           Integer arithmetic and hash equality only.
```

**Layer boundaries (playbook §A1).** presentation (Next.js) → application (FastAPI routes/orchestrator) → domain (scoring, clustering, detectors, protocol rules) → data (SQLite, CAS, chain). No scoring logic in a route handler. No chain calls from a React component except via wagmi hooks.

---

## 6. Protocol and algorithms

### 6.1 Round protocol

| Phase | Actor | Action | On-chain cost |
|---|---|---|---|
| 1 Train | Client | local SGD → `Δ_i`, record `seed_i`, build `MerkleRoot(sample_idx_i)` | — |
| 2 Commit | Client | `submitCommit(c_i, merkleRoot, n_i)` where `c_i = keccak256(H(Δ_i) ‖ H(seed_i) ‖ t ‖ pk_i)` | flat |
| 3 Store | Client | write `Δ_i` to CAS keyed by `H(Δ_i)` | 0 |
| 4 Reveal | Client | `reveal(H(Δ_i))`; contract recomputes and verifies `c_i` | flat |
| 5 Tier-1 audit | Contract | T1.1–T1.4 checks | O(1)–O(log n) |
| 6 Score | Scorer | post `(u_i, ρ_i, clusterId_i, flag_i, inputSetHash)` | O(n) |
| 7 Settle | Contract | integer payout with cluster cap and fixed budget | O(n) |
| 8 Escrow | Contract | flagged clients → time-lock for `W` rounds | O(1) |
| 9 Dispute | Client / Challenger | seed reveal → 1-step recompute → hash compare → escrow release or bond forfeit | O(1) |

`inputSetHash` commits the scorer to the exact set of revealed updates it scored. This is what makes the off-chain scorer challengeable and is the difference between "auditable" and "trusted".

### 6.2 Settlement rule

Fixed round budget `B` (budget balance — this alone kills pool-level inflation).

```
u_i  = leave-one-out utility on the held-out validation shard      → int64 × 1e6
ρ_i  = (1 + Σ_{j≠i} sim(i,j)^γ)^(-1)          redundancy discount   → int64 × 1e6
π_i  = B · ρ_i·u_i / Σ_j ρ_j·u_j
subject to:   Σ_{i ∈ C} π_i  ≤  π(C)     for every detected cluster C
```

The cluster cap is the penalty-side analogue of latent-player attribution: a set of near-duplicate identities collectively receives no more than they would as one player.

### 6.3 Slashing state machine

```
                       ┌──────────── Tier-1 fault detected ───────────┐
                       │                                              ▼
  submit ──▶ revealed ─┼──▶ scored ──▶ [flag == 0] ──▶ PAID       SLASHED (bond −σb)
                       │                    │                          │
                       │                    └─ [flag == 1] ──▶ ESCROW ─┤
                       │                                        │      │
                       │                          openDispute   │      │
                       │                                        ▼      │
                       │                              recompute 1 step │
                       │                                   │           │
                       │                    hash match ────┴── mismatch│
                       │                        │                 │    │
                       │                        ▼                 ▼    │
                       │                       PAID          SLASHED ◀──┘
                       └──── no dispute within W rounds ──▶ FORFEIT-TO-POOL
                                                            (redistributed, NOT burned,
                                                             NOT taken from bond)
```

**Note the deliberate asymmetry:** failing to dispute costs you the round's payout, not your bond. This keeps `L` bounded and is the mechanical reason IR is restored.

### 6.4 Fixed-point convention

All scores are `int64` scaled by `1e6`. Quantization happens in Python **before** the chain boundary. Rounding error is folded into `ε` and reported. Rationale: Solidity has no floats; passing floats is the single most common source of silent settlement drift in this class of system.

---

## 7. Technology stack

| Layer | Choice | Version | Rationale |
|---|---|---|---|
| ML / FL | PyTorch, CPU only | 2.x | LeNet-5 ≈ 61.7 K params; no GPU needed. **MPS disabled** for float determinism |
| Datasets | MNIST, Fashion-MNIST (CIFAR-10 optional) | torchvision | Dirichlet(α) non-IID partitioning |
| Valuation baselines | **OpenDataVal**, pyDVL | latest | TMC-Shapley, KNN-Shapley, Data-OOB, CS-Shapley. Do not reimplement Shapley |
| Attack harness | **DataMarket-Gym** (from arXiv 2605.07663) | — | Reuse split / duplicate / near-duplicate attacks. Largest single time saving in the project |
| Backend | FastAPI + uvicorn | 0.11x | async round loop, WebSocket push to UI |
| Validation | Pydantic v2 | — | typed boundary contracts (playbook §A4) |
| Persistence | SQLite + SQLAlchemy | — | file-based, zero setup, trivially reproducible |
| Contracts | **Solidity 0.8.26** | — | built-in overflow checks |
| Chain toolchain | **Foundry** (`forge`, `anvil`, `cast`) | latest | `forge test --gas-report` **is** your gas table; fuzz + invariant testing built in |
| Python ↔ chain | web3.py + eth-account | 7.x | integers only across the boundary |
| Local chain | anvil | — | 12 pre-funded accounts, no faucet, deterministic |
| Testnet | **Sepolia** | — | for the "deployed" claim and the panel demo |
| RPC provider | Alchemy free tier | — | 300 M compute units/month; far more than needed |
| Frontend | **Next.js 15** (App Router) + TypeScript | — | one-command Vercel deploy |
| Web3 UI | **wagmi + viem + RainbowKit** | latest | MetaMask connection, typed contract calls |
| Charts | **Recharts** | — | the scatter plot is the paper's key figure |
| Motion | **Motion** (framer-motion successor) | — | interruptible transitions, spring control |
| Styling | Tailwind CSS + shadcn/ui (Radix) | — | Radix gives correct popover transform-origin and keyboard semantics for free |
| Statistics | scipy (`spearmanr`, `wilcoxon`), pandas | — | significance testing |
| Lint / types | ruff, mypy, eslint, tsc | — | CI gate |
| Paper | LaTeX, IEEEtran, Overleaf | — | |

**Explicitly excluded, with reasons:** no LLM anywhere in the runtime (adds no research value and invites "why is this here?"); no ZK-SNARK proving (hardware-infeasible); no Docker (unnecessary complexity for a single-machine artifact — a `Makefile` plus pinned lockfiles satisfies reproducibility); no IPFS daemon required (local content-addressed directory is sufficient and honest — state which you used).

---

## 8. Prerequisites and account setup — read before Phase 0

**Total cost: ₹0. Every service below is free-tier. No credit card required for any of them.**

### 8.1 What you need immediately (Phase 0, Week 3)

Nothing but local tooling. `anvil` prints twelve pre-funded accounts with their private keys on startup, so **local development needs no MetaMask, no faucet, and no RPC provider**.

```bash
# 1. Foundry (Solidity toolchain)
curl -L https://foundry.paradigm.xyz | bash
foundryup
forge --version          # CHECK: prints a version

# 2. Python environment
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install torch torchvision numpy scipy pandas matplotlib \
            web3 eth-account eth-abi fastapi uvicorn \
            pydantic sqlalchemy pytest ruff mypy tqdm pyyaml
python -c "import torch; print(torch.__version__, torch.backends.mps.is_available())"
# CHECK: prints a version. MPS availability is informational — you will NOT use MPS.

# 3. Node (frontend, Phase 5)
node --version           # CHECK: v20 or newer
```

Start the local chain:

```bash
anvil --chain-id 31337 --accounts 12 --balance 1000
# Copy the printed private keys into .env  (which MUST be gitignored)
```

```python
from web3 import Web3
w3 = Web3(Web3.HTTPProvider("http://127.0.0.1:8545"))
assert w3.is_connected()                       # CHECK
acct = w3.eth.account.from_key(ANVIL_PRIVKEY)  # done — no wallet, no faucet
```

### 8.2 What you must set up by Week 7 — start early, faucets are slow

**These are needed for the Sepolia deployment (Phase 6) and the panel demo. Request testnet ETH in Week 7 even though you deploy in Week 9 — faucets are rate-limited and some gate requests on prior mainnet activity. Do not leave this to the week you need it.**

**Step 1 — MetaMask (~10 min)**
1. Install the MetaMask browser extension from the official site.
2. Create a wallet. **Write the seed phrase on paper.** Never commit it, never paste it into any file in the repo, never paste it into a chat.
3. Enable test networks: Settings → Advanced → *Show test networks* → on.
4. Switch the network selector to **Sepolia**.
5. Copy your account address (`0x…`).
   *CHECK: the network selector reads "Sepolia" and your balance shows 0 SepoliaETH.*

**Step 2 — Alchemy RPC endpoint (~5 min)**
1. Sign up at alchemy.com (free tier, GitHub login works).
2. Create App → chain **Ethereum**, network **Sepolia**.
3. Copy the HTTPS URL (`https://eth-sepolia.g.alchemy.com/v2/<KEY>`).
4. Put it in `.env` as `SEPOLIA_RPC_URL`. **`.env` is gitignored; commit `.env.example` with the key names only.**
   *CHECK:* `cast block-number --rpc-url $SEPOLIA_RPC_URL` prints a number.

**Step 3 — Sepolia test ETH (~10 min, may need retries)**
1. Use a Sepolia faucet (Alchemy's own faucet, Google Cloud's Web3 faucet, or the QuickNode faucet). Some require a signed-in account or minimal mainnet history — try more than one.
2. Request to your MetaMask address. 0.05–0.5 SepoliaETH is ample for all deployments plus demo transactions.
   *CHECK: MetaMask shows a non-zero Sepolia balance.*
   *If all faucets fail:* the paper does **not** depend on Sepolia. Every gas number is reproducible from `anvil` via `forge test --gas-report`, and prior published work routinely reports Ganache/local numbers. Sepolia is for demo credibility only — do not let it block you.

**Step 4 — Etherscan API key (~5 min, optional but worth it)**
1. Sign up at etherscan.io → API Keys → create.
2. `.env` → `ETHERSCAN_API_KEY`.
3. Enables `forge script … --verify`, so the panel can click through to verified source. This lands well with a faculty panel.
   *CHECK:* deployed contract page on sepolia.etherscan.io shows a green verified-source tick.

**Step 5 — Vercel (~5 min, Week 12)**
1. Sign up with GitHub. Import the repo, set root directory to `frontend/`.
2. Add environment variables: `NEXT_PUBLIC_SEPOLIA_RPC_URL`, `NEXT_PUBLIC_CONTRACT_ADDRESSES`, `NEXT_PUBLIC_API_URL`.
3. Deploy.
   *CHECK: the live URL loads and MetaMask connects on Sepolia.*

**Step 6 — Backend hosting for the demo (~15 min, Week 12)**
The FastAPI backend runs experiments and cannot live on Vercel. Two options:
- **Recommended for the panel:** run the backend locally on your Mac during the demo and expose it via a tunnel (`cloudflared tunnel --url http://localhost:8000`, free, no account needed). Set `NEXT_PUBLIC_API_URL` to the tunnel URL.
- **Alternative:** deploy to a free-tier container host. Cold starts and the 8 GB-class memory ceiling make this fragile for live training — prefer the tunnel.
  *CHECK: the Vercel frontend fetches live data through the tunnel; kill the tunnel and confirm the UI shows a designed error state, not a blank screen.*

### 8.3 Secrets discipline (blocking — playbook §A6, §Dp2)

```
.env                 → gitignored, never committed
.env.example         → committed, key names only, no values
```

Never place a private key in Solidity, in frontend code, in a notebook, or in a commit. Use a **throwaway MetaMask wallet** created solely for this project — never a wallet holding real assets. Add a pre-commit grep for `0x[a-fA-F0-9]{64}` to catch leaked keys before they reach history.

---

## 9. UI/UX design specification

Applying the design system. Every decision below is traceable to a rule in it.

### 9.1 Register and scene

**Register: product.** Design serves the product; the dashboard is a tool, not a campaign. This caps how loud the visual language is allowed to be.

**Scene sentence (§3):** *"A hospital consortium's data-governance officer, mid-morning in a bright office, reviewing why a specific payout was withheld — because she has to defend that decision to a compliance auditor in twenty minutes."*

This forces **light theme**, high legibility, dense-but-scannable tabular information, and an audit-trail motif. It also rules out the reflex: a light, archival, document-like blockchain dashboard is the opposite of the category default.

### 9.2 Anti-generic compliance (§2 hard bans)

| Ban | How this project complies |
|---|---|
| Category-reflex palette (crypto → neon-on-black) | Light, warm-tinted archival neutrals. No neon, no black background |
| Second-order reflex (the obvious "alternative" for crypto) | Not dark-mode-with-pastels either; the reference is a **ledger document**, not a trading terminal |
| Inter / system font as display | Display face is a serif (see §9.4) |
| Purple→blue gradients, gradient text | None. Zero gradients in the token file |
| Glassmorphism as default | None |
| Rounded icon-tile above every heading | Banned in review |
| Hero-metric template (big number + gradient accent) | Metrics live in a dense audit table, not hero cards |
| Pure `#000` / `#fff` | All neutrals tinted toward the ochre hue |
| Cards nested in cards | Max one level of surface elevation |
| Bounce/elastic easing in product UI | Banned. `ease-out` / `ease-in-out` custom curves only |
| Modal as the first idea | Dispute flow is an **inline expanding row**, not a modal |

### 9.3 Color strategy — Restrained-plus-semantic, OKLCH tokens

Strategy chosen deliberately, not by reflex: **Restrained** base (tinted neutrals) **plus three committed semantic roles** — because settlement state is the entire point of the interface and must be readable at a glance.

```css
/* tokens.css — OKLCH, chroma reduced near lightness extremes */
:root {
  /* Neutrals tinted toward ochre (h 85) — archival paper, never pure white */
  --surface-0:  oklch(98.6%  0.006  85);   /* page */
  --surface-1:  oklch(96.8%  0.009  85);   /* panel */
  --surface-2:  oklch(93.4%  0.013  85);   /* raised row */
  --border:     oklch(87.0%  0.016  85);
  --text-1:     oklch(24.0%  0.018  85);   /* primary */
  --text-2:     oklch(46.0%  0.014  85);   /* secondary */
  --text-3:     oklch(62.0%  0.011  85);   /* tertiary / units */

  /* Semantic settlement roles — the committed colors */
  --state-paid:      oklch(52.0%  0.108 152);  /* resolved, released      */
  --state-escrow:    oklch(58.0%  0.072 285);  /* provisional, unresolved */
  --state-slashed:   oklch(48.0%  0.148  32);  /* definitive, attributable */
  --state-disputing: oklch(66.0%  0.118  72);  /* in flight               */

  --focus-ring:  oklch(45.0%  0.150 255);

  --space-1: 4px;  --space-2: 8px;  --space-3: 12px;
  --space-4: 16px; --space-6: 24px; --space-8: 32px; --space-12: 48px;
  --radius-sm: 3px; --radius-md: 6px; --radius-lg: 10px;
  --shadow-1: 0 1px 2px oklch(24% 0.02 85 / 0.06);
  --shadow-2: 0 4px 12px oklch(24% 0.02 85 / 0.08);

  --ease-out:    cubic-bezier(0.23, 1, 0.32, 1);
  --ease-in-out: cubic-bezier(0.77, 0, 0.175, 1);
  --dur-press: 140ms; --dur-tooltip: 160ms;
  --dur-row: 220ms;   --dur-panel: 280ms;
}
```

**Semantic rationale, not decoration.** `--state-slashed` is the highest-chroma token in the system because a deterministic, irreversible confiscation is the most consequential state in the mechanism. `--state-escrow` is deliberately *low* chroma at a cool hue: escrow is **provisional and reversible**, and the colour must not read as punishment. That distinction is the paper's thesis rendered in the palette — this is the answer to "name the one thing a visitor will remember" (§10.11).

**Zero hardcoded colour or spacing in any component. Review-blocking.**

### 9.4 Typography

| Role | Face | Use |
|---|---|---|
| Display | **Instrument Serif** | Page titles, section headings, the one hero statement |
| Body | **Geist Sans** (or IBM Plex Sans) | UI text, labels, tables |
| Mono | **IBM Plex Mono** | Addresses, hashes, gas figures, `int64` scores |

Scale ratio 1.25: `12 / 14 / 16 / 20 / 25 / 31 / 39 px`. Hierarchy through **size *and* weight** contrast — never a flat scale. Body line length capped at 68ch. Mono is functionally required (hash comparison by eye) and doubles as the archival cue.

### 9.5 Views and all seven states (§8, §U3)

Every view specifies default, hover, focus, loading, **empty**, **error**, success.

**V1 — Round Timeline (primary view)**
- Horizontal lane per client, one cell per round, cell fill = settlement state token.
- Loading → skeleton lanes, never a spinner.
- **Empty** → *"No rounds yet. Start a run to populate the ledger."* + primary action `Start run`.
- **Error** → *"Backend unreachable. The chain state is intact — reconnect to resume streaming."* + `Retry`. Never a blank panel.

**V2 — Contribution × Risk scatter (the money chart)**
- x = true marginal utility `u_i`; y = false-flag probability `p_i`; point size = dataset size; colour = settlement state.
- Regression line + Spearman `ρ` and p-value rendered in mono.
- **Empty** → axes drawn with an inline explanation of what will appear. Never an empty box.

**V3 — Mechanism toggle (the signature interaction)**
- Segmented control: `Threshold Slashing` ⇄ `ATTEST-FL`. Same data, same detector, different mechanism.
- On switch: points animate to new positions (`transform`/`opacity` only), regression line re-slopes, an "honest clients evicted" counter counts down to zero.
- One primary action per view (§U2) — this is it on V2/V3.

**V4 — Escrow queue**
- Table: client, round, withheld amount, rounds remaining, `Open Dispute`.
- `Open Dispute` expands the row **inline** to reveal the seed, the sampled minibatch indices, the recomputed hash, and the committed hash side by side in mono, with a match/mismatch verdict. **No modal** (§2).

**V5 — Gas ledger**
- Function, calls, min/mean/max gas, straight from `forge --gas-report`. Real numbers only, never placeholder.

### 9.6 Motion (Kowalski framework, in order)

- **Q1 — should it animate?** Round-state changes are occasional → *standard*. The mechanism toggle is rare and consequential → *delight allowed*. Keyboard actions and tab switches → **never animated**.
- **Q2 — purpose.** Scatter re-layout = spatial continuity (you must be able to track a point through the change). Row expansion = explanation. State fill = feedback. No motion exists for its own sake.
- **Q3 — easing.** Enter/exit → `--ease-out`. On-screen move/morph (the scatter re-layout) → `--ease-in-out`. Hover/colour → `ease`. **No `ease-in` anywhere. No `transition: all`.**
- **Q4 — duration.** Press 140 ms · tooltip 160 ms · row expand 220 ms · panel 280 ms. **All UI under 300 ms.** Exit faster than enter. Timeline lanes stagger 40 ms/item and never block interaction.
- Pressables `scale(0.97)` on `:active`, 160 ms ease-out. Nothing enters from `scale(0)` — minimum `0.95` plus opacity. Popovers scale from their trigger via the Radix transform-origin variable; modals (there are none) would stay centre-origin. First tooltip delayed, subsequent ones instant.

### 9.7 The signature moment — deliberately not 3D

**Design system §5 requires that immersive 3D be *earned*, one per project maximum, and cut if it does not communicate or differentiate. It is not earned here, and adding it would violate §9.1 (usability beats aesthetics on functional surfaces).** A WebGL scene would compete with the scatter plot for attention and reduce the legibility of the one figure the whole paper rests on. There is no WebGL in this project, and that is a decision, not an omission.

**The signature moment is the mechanism toggle in V3.** Flipping the segmented control, watching the correlation collapse in 280 ms while the eviction counter drops to zero, is the memorable artefact — and it is also the paper's central result. Cheap (transform/opacity only), trivially 60 FPS, and reduced-motion-safe.

### 9.8 Performance budget (§6, blocking)

- Animate **only `transform` and `opacity`**. Animating layout properties is a defect.
- No per-frame React state churn in the scatter transition — refs plus Motion's `useSpring`, or a CSS transition on `transform`.
- Targets: Lighthouse Performance ≥ 90, Accessibility ≥ 95, LCP < 2.5 s, CLS < 0.1, INP < 200 ms, initial-route JS < 200 KB gzipped.
- Verify with a DevTools performance trace at **4× CPU throttle** on the heaviest view (Round Timeline at 10 clients × 100 rounds). No dropped frames.
- Skeletons over spinners everywhere.

### 9.9 Accessibility (blocking, §7)

- WCAG 2.1 AA: text contrast ≥ 4.5:1 (≥ 3:1 for large). **Verify every semantic token against both `--surface-0` and `--surface-1`** — the escrow violet is the one most likely to fail; adjust lightness, not chroma, if it does.
- Settlement state is **never encoded by colour alone** — every cell carries a text label or glyph. This is non-negotiable for a state machine whose whole point is the paid/escrow/slashed distinction.
- Full keyboard operability; visible focus rings using `--focus-ring`; semantic HTML first, ARIA only where semantics fall short; touch targets ≥ 44 px.
- `prefers-reduced-motion`: keep opacity and colour transitions, remove all positional movement — the scatter re-layout becomes a crossfade, not a translation.
- Hover effects gated behind `@media (hover: hover) and (pointer: fine)`.
- Responsive from 320 px; content-driven breakpoints. Check 320 / 768 / 1440 with no horizontal scroll and no truncated critical UI.

### 9.10 Copy

Real microcopy, never "Click here". Error messages state what happened and what to do next. Example — escrow explanation, which must be legible to a faculty panel in one read:

> **Payment withheld, not confiscated.** The detector flagged this update, but statistical suspicion is not proof. Your bond is untouched. Open a dispute to reveal your training seed and have one step recomputed — if it matches your commitment, the payment releases in full.

---

## 10. Repository structure

```
attest-fl/
├── CLAUDE.md                      # see §16 — highest-leverage file in the repo
├── README.md                      # clean-clone run instructions that actually work
├── Makefile                       # make setup | chain | test | run | grid | figures
├── .env.example                   # key names only, no values
├── .gitignore                     # .env, .venv, data/, node_modules, results/*.pt
├── docs/
│   ├── ADR-001-offchain-scoring.md      # why scoring is off-chain (gas evidence)
│   ├── ADR-002-recompute-not-zk.md      # why recomputation, not SNARKs
│   ├── ADR-003-fixed-point.md           # int64 × 1e6 boundary convention
│   └── THREAT-MODEL.md                  # §4, expanded
├── contracts/                     # Foundry
│   ├── src/{RegistryC,CommitC,SettleC,SlashC}.sol
│   ├── test/{Registry,Commit,Settle,Slash}.t.sol
│   ├── test/invariant/{BudgetBalance,ClusterCap,BondFloor}.t.sol
│   ├── script/Deploy.s.sol
│   └── foundry.toml
├── backend/
│   ├── fl/{simulator,partition,models,seedctl}.py
│   ├── scoring/{loo,cluster,redundancy,quantize}.py
│   ├── detectors/{foolsgold,cosine_threshold,wef,pass_audit}.py
│   ├── protocol/{orchestrator,state_machine,challenger}.py
│   ├── chain/{client,abi,tx}.py
│   ├── api/{routes,ws,schemas}.py
│   ├── db/{models,repo}.py
│   └── tests/
├── frontend/
│   ├── app/{page,timeline,scatter,escrow,gas}/
│   ├── components/{RoundTimeline,ContributionScatter,MechanismToggle,
│   │               EscrowQueue,DisputeRow,GasLedger,states/}/
│   ├── styles/tokens.css          # §9.3 — single source of design truth
│   └── lib/{wagmi,contracts,api}.ts
├── experiments/
│   ├── configs/*.yaml             # one file per grid cell, seeds explicit
│   ├── run_grid.py
│   └── analysis/{r1_correlation,r2_ir,r3_split,gas_table,figures}.py
├── results/                       # committed CSVs — reproducibility artifact
└── paper/                         # IEEEtran LaTeX + figures
```

---

## 11. Pre-mortem (five perspectives)

Mandatory before coding (playbook §P6). Every risk maps to an implemented mitigation, not a promise.

**User (governance officer)**
- *Cannot tell escrow from slashing* → distinct semantic tokens + explicit text label + the microcopy in §9.10.
- *Cannot explain a withheld payout to an auditor* → dispute row shows committed hash vs recomputed hash side by side in mono, plus an Etherscan link.
- *Blank screen when the backend dies* → designed error state on every view (§9.5).

**Developer**
- *Float drift between Python scoring and Solidity settlement* → quantize to `int64 × 1e6` before the boundary; a boundary test asserts Python and Solidity agree bit-for-bit on the same inputs.
- *ABI drift after a contract edit* → `make abi` regenerates typed bindings for both Python and TypeScript; CI fails on an uncommitted diff.
- *Experiment results unreproducible* → every config carries an explicit seed list; runs write `git rev-parse HEAD` and the config hash into the result CSV.

**Tester**
- *Edge cases enumerated before coding (§T2):* zero clients; one client; all clients flagged; all clients honest; `Σ ρ_i u_i == 0` (division by zero in settlement); negative `u_i` (a genuinely harmful update); duplicate commitment in the same block; reveal after the round closes; dispute opened after the escrow window expires; dispute opened twice; bond below `bMin`; cluster of size 1; cluster containing every client; identical updates from two clients; `int64` overflow at maximum budget.
- Each becomes a named test. **Missing an obvious edge case is review-blocking.**

**Attacker**
- *Reentrancy on escrow release / bond withdrawal* → Checks-Effects-Interactions, `ReentrancyGuard`, pull-payment pattern. An invariant test asserts total bonds never decrease except through an explicit slash.
- *Scorer posts a fabricated score set* → `inputSetHash` commits the scorer to the exact scored set; any party recomputes and challenges.
- *Griefing via mass frivolous disputes* → challenge bond, forfeited on loss.
- *Front-running a reveal to copy an update* → commit-reveal with a per-client secret; **the mempool is public — state this in the threat model.**
- *Replay across rounds* → round id inside the signed commitment (T1.2).
- *Integer overflow in settlement* → Solidity 0.8 checked arithmetic + explicit bounds + fuzz tests.

**Reviewer (paper and code)**
- *"Blockchain-FL is saturated"* → lead with the eviction finding, not the framework. The title states a result.
- *"n ≤ 10 is a toy"* → cross-silo consortia are the declared regime; report the O(n²) clustering cost curve; cite sketching as future work. State limits before the reviewer finds them.
- *"You claim trustlessness but the scorer is off-chain"* → the honesty clause in §3 is in the paper, in the abstract's contribution list, and in ADR-001.
- *"Single number, no seeds"* → 5 seeds minimum, mean ± std, Wilcoxon signed-rank, Bonferroni correction across the metric family.

---

## 12. Implementation plan — phases with hard gates

Each phase has an explicit, testable exit gate. **Do not begin the next phase until the gate passes.** State pass/fail out loud.

### Phase 0 — Literature and scaffold (Weeks 1–2, ~28 h)

Tasks: read the eight papers in §3; write the one-page delta statement; create the repo, `CLAUDE.md`, `Makefile`, `.env.example`; write ADR-001/002/003; write the related-work table into `paper/` (this is ~30% of the paper, written before any code).

**GATE 0** — all must pass:
- [ ] One page naming, per paper, the exact claim you extend.
- [ ] Related-work property matrix has ≥ 25 rows with the mechanism-design columns filled.
- [ ] Three ADRs committed.
- [ ] `make setup` works from a clean clone on your machine.

*Fail → you do not yet understand your contribution. Do not code.*

### Phase 1 — FL simulation and non-IID partitioning (Week 3, ~16 h)

Tasks: LeNet-5 and a 2-conv CNN; MNIST/FMNIST loaders; Dirichlet(α) partitioner; FedAvg loop; seed control; SQLite run logging.

**GATE 1**
- [ ] 10 clients × 100 rounds completes in **< 40 min** on your Mac.
- [ ] **Peak RSS < 2 GB** (verify with `/usr/bin/time -l` or Activity Monitor).
- [ ] Same seed → bit-identical final accuracy across two runs.
- [ ] `α = 100` reaches ≥ 97% MNIST test accuracy.
- [ ] **The partitioner's effect is evaluated by convergence behaviour, not by final accuracy alone.** Report rounds-to-target across a range of accuracy targets for both `α` values. `α = 0.1` must require substantially more rounds than `α = 100` to reach the same target, and the separation must be evident across the target range rather than at a single point. Final-accuracy figures are recorded as supplementary evidence.

  *Clarified 2026-07-30 after the original criterion — "`α = 0.1` is visibly
  worse" scored on final accuracy — failed against a correctly functioning
  partitioner. At 100 rounds with 1 local epoch, MNIST/LeNet-5 saturates under
  both partitions (99.25% vs 99.03%, a 0.22 pp gap), so the final number cannot
  discriminate `α`. The non-IID penalty is real and large but concentrated
  early in training: the round-1 gap is 39.78 pp, and `α = 0.1` needs 84 rounds
  to reach 99% against 21 for `α = 100`. Measuring at round 100 samples the one
  point where the effect has all but vanished. No fixed numeric ratio is
  imposed here deliberately — the criterion is the shape of the separation
  across targets, judged against the reported curve, not a threshold reverse-
  fitted to one observation. See SUMMARY.md, "Design decisions changed",
  2026-07-30.*

### Phase 2 — Scoring, detectors, and the N1 measurement (Week 4, ~13 h) ⟵ **THE DECISION POINT**

Tasks: leave-one-out utility; random-projection cosine clustering; redundancy discount `ρ_i`; four detector baselines (FoolsGold, cosine-threshold, WEF-style, PASS-style); the α sweep; Spearman correlation and figure.

**GATE 2 — the project's kill gate**
- [ ] `ρ(u_i, p_i) > 0` with p < 0.05 for at least three α values.
- [ ] Value-weighted eviction loss is measurably higher under threshold slashing.
- [ ] Scatter figure renders and is legible in greyscale (IEEE print).

**If `ρ ≤ 0` across all α: N1 is dead.** Fall back immediately to an N2-only paper — attributability partition plus IR restoration plus the systems artifact. That is still a workshop paper. **You learn this in Week 4, not Week 12. This gate is the single most valuable line in this document.**

### Phase 3 — Protocol logic in Python (Weeks 5–6, ~14 h)

Tasks: fault partition (T1.1–T1.4); escrow state machine; `Challenger` performing one-step SGD recomputation; IR proposition written formally; fixed-point quantization module.

**GATE 3**
- [ ] All 14 enumerated edge cases from §11 have named tests, and they pass.
- [ ] Recomputation from `seed_i` reproduces the committed hash **bit-for-bit** on an honest client, and fails on a tampered update.
- [ ] Quantization round-trip error is bounded and logged; the bound appears in the paper as part of `ε`.
- [ ] IR proposition written out with all assumptions explicit.

### Phase 4 — Solidity contracts (Weeks 7–8, ~22 h + review)

Tasks: four contracts; unit tests; **fuzz tests** on settlement arithmetic; **invariant tests** for budget balance, cluster cap, and bond floor; gas report.

**GATE 4**
- [ ] `forge test` fully green, including fuzz and invariant suites.
- [ ] Every Tier-1 check is O(1) or O(log n) — verified in the gas report, not assumed.
- [ ] Invariant: total bonds never decrease except via an explicit Tier-1 slash or a lost dispute.
- [ ] Invariant: `Σ π_i ≤ B` in **every** fuzz run (budget balance).
- [ ] Invariant: `Σ_{i∈C} π_i ≤ π(C)` for every cluster in every fuzz run.
- [ ] Reentrancy: guard present, pull-payment used, Checks-Effects-Interactions verified by reading each function.
- [ ] `forge test --gas-report` committed to `results/gas.csv`.
- [ ] **You have read every line of Solidity yourself.** Generated contracts that hold value and carry your name are not exempt from review.

### Phase 5 — Backend API and orchestrator (Weeks 9–10, ~13 h)

Tasks: FastAPI routes; Pydantic boundary schemas; WebSocket round streaming; web3.py chain client with timeout/retry/backoff and idempotency keys on mutating calls; end-to-end round through the API against `anvil`.

**GATE 5**
- [ ] One complete round executes end-to-end via HTTP against `anvil`, including a Tier-1 slash and a Tier-2 escrow.
- [ ] Every external call (chain RPC, DB) handles timeout and retries with backoff.
- [ ] A dispute opened through the API releases the escrow on-chain.
- [ ] `ruff` + `mypy` clean.

### Phase 6 — Sepolia deployment (Week 9, parallel, ~8 h)

**Prerequisites from §8.2 must already be done.** Tasks: `Deploy.s.sol`; deploy; Etherscan verification; record addresses; post-deploy smoke test.

**GATE 6**
- [ ] All four contracts deployed to Sepolia; addresses in `README.md`.
- [ ] Source verified — green tick on sepolia.etherscan.io.
- [ ] Smoke test: one full round on Sepolia, transaction hashes recorded.
- [ ] Gas costs from Sepolia agree with local `anvil` figures within a stated tolerance.

### Phase 7 — Frontend (Weeks 11–12, ~20 h)

Tasks: `tokens.css`; five views with all seven states each; wagmi/MetaMask integration; the mechanism toggle; motion pass; accessibility pass; Vercel deploy.

**GATE 7** — the design-system checklist (§10 of the UI/UX skill), pass/fail per line:
- [ ] AI-slop test passed; no §2 ban present; theme not guessable from category.
- [ ] Zero hardcoded colours or spacing in components.
- [ ] Motion audit: no `transition: all`, no `ease-in`, no `scale(0)` entries, nothing over 300 ms, exit ≠ enter, keyboard actions unanimated.
- [ ] 60 FPS verified in a DevTools trace at 4× CPU throttle on the Round Timeline.
- [ ] Lighthouse Performance ≥ 90, Accessibility ≥ 95; LCP/CLS/INP within budget.
- [ ] Keyboard-only walkthrough of the critical path (connect → view → dispute) succeeds.
- [ ] Every semantic token contrast-checked against both surface tokens.
- [ ] Settlement state never encoded by colour alone.
- [ ] `prefers-reduced-motion` verified by actually toggling it.
- [ ] All seven states present on every interactive view; empty and error designed, not default.
- [ ] 320 / 768 / 1440 px checked.
- [ ] Fresh-eyes review: re-watch the toggle animation next day in DevTools slow motion.
- [ ] You can name the one thing a visitor will remember. *(Answer: the escrow-violet vs slash-rust distinction, and the correlation collapsing on toggle.)*

### Phase 8 — N3 attempt (Week 11, parallel, ~10 h) — **CUTTABLE**

Tasks: cluster cap in `SettleC`; derive `b*(k, ε)`; measure split-inflation `ρ_infl(k)` for `k = 1…6` using DataMarket-Gym; compare derived vs measured `b*`.

**GATE 8**
- [ ] `ρ_infl(k) > 1` measured under baseline reward rules (otherwise the bond has no bite).
- [ ] Derived `b*` and measured `b*` agree within one order of magnitude.

*Not passing by end of Week 11 → move N3 to Future Work and continue. Non-blocking by design.*

### Phase 9 — Experiment grid (Weeks 13–14, ~10 h attended + ~30 h unattended)

Tasks: 5 seeds × 8 configurations; all ablations; Wilcoxon signed-rank; Bonferroni correction; final figures.

**GATE 9**
- [ ] Every result CSV carries seed, config hash, and git SHA.
- [ ] Every reported number has mean ± std over ≥ 5 seeds. **No single cherry-picked numbers.**
- [ ] Primary comparisons carry a significance test and a corrected p-value.
- [ ] All figures legible in greyscale at IEEE column width.

### Phase 10 — Paper and demo (Weeks 15–16, ~53 h)

**GATE 10 — final**
- [ ] 6–8 pages, IEEEtran, references complete.
- [ ] Limitations section written **before** the conclusion, naming: n ≤ 10 scale, off-chain scorer (auditable not trustless), permissioned registration assumption, O(n²) clustering, quantization error.
- [ ] Post-completion technical audit run (playbook §9.0): five perspectives re-walked against the **actual code**; written issue list with severity; all Critical and High resolved.
- [ ] `README.md` verified by cloning into a fresh directory and running `make setup && make test`.
- [ ] No secrets, no debug prints, no dead code, no silent TODOs.
- [ ] Artifact DOI minted.
- [ ] Demo rehearsed three times, including the failure path (kill the tunnel mid-demo and confirm the error state).

---

## 13. Experimental design

**Research questions**

| RQ | Question | Claim |
|---|---|---|
| RQ1 | Is false-flag probability correlated with true marginal contribution? | N1 |
| RQ2 | Does attributability-tiering restore IR where threshold slashing violates it? | N2 |
| RQ3 | Does cluster-capped bonded settlement bound split-inflation, and at what `b*`? | N3 |
| RQ4 | What accuracy is lost to the redundancy discount? | utility cost |
| RQ5 | How does gas scale per round and per function with `n`? | systems |

**Baselines** — FedAvg (no incentive) · size-proportional reward · TMC-Shapley reward (OpenDataVal) · FoolsGold reputation · PASS-style parameter audit · naive stake-and-slash-on-threshold · **KFCA-style peer-prediction settlement** · ATTEST-FL · ablations.

**Metrics**
- Spearman `ρ(u_i, p_i)` with p-value *(primary, N1)*
- Honest false-slash rate vs α *(primary, N1)*
- Value-weighted eviction loss *(primary, N1)*
- IR violation rate per client *(primary, N2)*
- Free-rider payout share; poisoned-update acceptance rate
- Split-inflation `ρ_infl(k)`, `k = 1…6`; derived vs measured `b*(ε)` *(N3)*
- Global test accuracy; rounds-to-target
- Gas per round, per function, vs `n`; deployment gas

**Ablations** — remove cluster cap · remove bond · remove budget balance (proportional payout instead of fixed pool) · remove dispute window · inject ε-noise into the redundancy estimator · sweep α · sweep escrow window `W` · swap detector.

**Statistics** — 5 seeds minimum; mean ± std everywhere; Wilcoxon signed-rank for paired comparisons; Bonferroni correction across the metric family. Most papers in this space do none of this; doing it is cheap differentiation and it is also the playbook's ML rule.

**Compute-budget trap you must plan for.** Exact Shapley at n = 10 is 1024 subsets × ≈0.3 s per validation pass ≈ **5 minutes per round** — over 8 hours for one 100-round run, per seed, per config. **Decide in Week 3:** use TMC-Shapley throughout and compute exact Shapley at three checkpoint rounds only, for calibration. Record this decision in an ADR.

**Do not touch CIFAR-10 until Gates 2 and 3 have passed.** It is a robustness nice-to-have, and at 30 clients it will consume the time you need for the paper.

---

## 14. Quality gates

Consolidated from the engineering playbook §9. State pass/fail per line before declaring the project done. Skips allowed only per the declared mode, and must be named.

1. [ ] All requirements met and checked against the written "done" list.
2. [ ] Everything runs; every bug fixed is proven dead by a test that failed before the fix.
3. [ ] Edge cases from §11 enumerated and handled, or explicitly deferred in writing.
4. [ ] Security baseline satisfied for Research/Portfolio mode: no secrets in code; reentrancy guards; access control on every mutating contract function; input validation at every boundary; **production items (multi-tenant auth, rate limiting, secret manager) explicitly named as out of scope**.
5. [ ] UI states and accessibility satisfied — the full Gate 7 checklist.
6. [ ] `ruff`, `mypy`, `eslint`, `tsc`, `forge test`, `pytest` all green.
7. [ ] No secrets, no debug prints, no dead code, no silent TODOs.
8. [ ] `README.md` works from a clean clone.
9. [ ] Post-completion audit (§9.0) run; issue list written with severities; Critical and High resolved. **An audit finding zero issues is a failed audit — look harder.**
10. [ ] Would a staff engineer merge this? If not, list what is missing.

---

## 15. Timeline and honest effort estimate

**What Claude Code actually accelerates.** Roughly 2.5–3× on greenfield code (Solidity scaffolding, React components, FastAPI routes, plotting). Roughly 1.3× on integration debugging — it cannot see your terminal state, your MetaMask popup, or your `anvil` logs. Roughly 1× on reading papers, running experiments, and writing the paper. It also produces **plausible-looking wrong Solidity**, so budget review time and never deploy unreviewed contracts.

| Block | Solo | With Claude Code | Speedup |
|---|---|---|---|
| Literature + delta statement + related-work table | 30 h | **28 h** | — |
| FL sim + partitioning + detectors | 45 h | **16 h** | 2.8× |
| Scorer + clusterer + N1 measurement | 30 h | **13 h** | 2.3× |
| Protocol logic + challenger (Python) | 20 h | **14 h** | 1.4× |
| Solidity ×4 + fuzz/invariant tests + review | 55 h | **22 h** | 2.5× |
| Backend API + orchestrator + WebSocket | 35 h | **13 h** | 2.7× |
| Frontend, all states, motion, a11y | 60 h | **20 h** | 3× |
| Sepolia + Vercel + tunnel deployment | 12 h | **8 h** | 1.5× |
| **Integration debugging** | 40 h | **30 h** | 1.3× ← where projects die |
| Experiment grid (attended) | 12 h | **10 h** | ~1× |
| Analysis + figures | 20 h | **9 h** | 2.2× |
| **Paper writing** | 50 h | **45 h** | 1.1× |
| Panel prep + rehearsal | 10 h | **8 h** | — |
| **Total attended** | **419 h** | **236 h** | **1.8×** |

Plus **~30 h unattended compute** — overnight experiment batches; your Mac runs while you sleep.

**236 h ÷ 15 weeks ≈ 16 h/week.** Realistic alongside coursework. Budget **16 weeks** with one week of slack.

**Do not expect 3× overall.** The 1.8× is dragged down by the three blocks Claude Code cannot compress — reading, integration debugging, and paper writing — which together are 103 of the 236 hours.

**Schedule**

| Week | Phase | Milestone |
|---|---|---|
| 1–2 | 0 | Delta statement, ADRs, related-work table → **GATE 0** |
| 3 | 1 | FL sim reproducible under 40 min → **GATE 1** |
| 4 | 2 | **N1 measured → GATE 2 (KILL GATE)** |
| 5–6 | 3 | Protocol logic, edge cases, IR proposition → **GATE 3** |
| **7** | — | **Request Sepolia faucet ETH now** (§8.2) |
| 7–8 | 4 | Contracts, fuzz + invariant tests, gas report → **GATE 4** |
| 9 | 5, 6 | Backend end-to-end; Sepolia deploy + verify → **GATES 5, 6** |
| 10 | 5 | WebSocket streaming, retry/backoff hardening |
| 11 | 8 | N3 attempt → **GATE 8 or cut** |
| 11–12 | 7 | Frontend + Vercel → **GATE 7** |
| 13–14 | 9 | Full grid, ablations, statistics → **GATE 9** |
| 15 | 10 | Paper draft |
| 16 | 10 | Audit, artifact DOI, 3× demo rehearsal → **GATE 10** |

---

## 16. CLAUDE.md for the repository

Place this at the repo root. It loads automatically every Claude Code session and is the highest-leverage file in the project.

```markdown
# ATTEST-FL

Attributability-tiered economic settlement for blockchain-based federated learning.
Mode: Research/ML primary, Portfolio secondary. Not production.

## Non-negotiable invariants
- Contracts perform NO machine learning. Integer arithmetic and keccak equality only.
- All scores are int64 scaled by 1e6. NEVER pass a float to Solidity.
- Tier-1 slashing is deterministic and O(1)/O(log n).
- Tier-2 NEVER slashes. Escrow only, with a dispute window. Bond is untouched.
- Fixed round budget B. Sum of payouts <= B, always. This is an invariant test.
- Cluster cap: sum of payouts within a detected cluster <= that cluster's
  single-player payout. Also an invariant test.
- Every experiment is seeded; every result row carries seed + config hash + git SHA.

## Hardware
MacBook Air M2, 8 GB, CPU only. Peak RSS must stay under 2 GB.
No CUDA. No MPS (float determinism). No cloud. No paid APIs.

## Style
Python 3.12, full type hints, ruff + mypy clean, pytest.
Solidity 0.8.26, NatSpec, Checks-Effects-Interactions, ReentrancyGuard,
pull-payment. Foundry unit + fuzz + invariant tests are mandatory, not optional.
TypeScript strict. Zero hardcoded colours or spacing in components — tokens only.

## Design system
All colour/space/type/radius/shadow values come from frontend/styles/tokens.css.
Motion: custom easing curves only, never ease-in, never transition: all,
all UI animations under 300 ms, exit faster than enter.
Settlement state is NEVER encoded by colour alone — always a text label too.
Every view needs all seven states: default, hover, focus, loading, empty,
error, success.

## Always
- Write the test WITH the code, never after. For Solidity this is not negotiable.
- Reproduce a bug before proposing a fix. No repro means it is a hypothesis,
  and it must be labelled as one.
- One hypothesis at a time. Do not fire three speculative fixes at once.

## Never
- Add an LLM anywhere in the runtime.
- Add ZK proof generation (infeasible on this hardware — see ADR-002).
- Compute exact Shapley every round (1024 subsets x 0.3 s = 5 min/round).
  Use TMC-Shapley; exact only at 3 checkpoint rounds — see ADR-003.
- Animate layout properties. transform and opacity only.
- Put a private key anywhere except .env (which is gitignored).
- Claim the system is trustless. The scorer is off-chain: it is AUDITABLE.
```

**How to task Claude Code effectively.** Give one file or one contract per session with the interface fixed in advance. *"Write `SlashC.sol` implementing Tier-1 checks {commitment mismatch, stale round, duplicate commit, size-Merkle inconsistency}, plus `escrow(client, rounds)`, `openDispute`, `resolveDispute`; include Foundry fuzz tests for the escrow release condition and an invariant test that total bonds never decrease except through an explicit slash"* works. *"Build the slashing system"* does not.

---

## 17. Panel demonstration script (7 minutes)

1. **The problem, on screen (60 s).** V2 scatter under `Threshold Slashing`. Positive slope, Spearman `ρ` in mono beside it. *"Under the standard design, the more useful you are, the more likely you are to be punished."*
2. **The signature moment (90 s).** Flip the toggle to `ATTEST-FL`. Same data, same detector, different mechanism. The slope collapses in 280 ms; the honest-eviction counter drops to zero.
3. **Real chain, attributable fault (90 s).** Replay a stale-round commitment → instant Tier-1 slash → MetaMask transaction → Etherscan link with verified source.
4. **Real chain, statistical suspicion (60 s).** Flagged client → escrow, **not** slashed. Show the microcopy from §9.10 on screen. This is where the panel understands the thesis.
5. **The dispute (90 s).** Click `Open Dispute`. Row expands inline: seed, sampled indices, recomputed hash, committed hash, verdict. Escrow releases. **This is the moment they remember.**
6. **Gas ledger (30 s).** Flat per-round cost; note that the on-chain-aggregation alternative exceeds the block gas limit by orders of magnitude.
7. **Limitations, volunteered first (30 s).** 10 clients, cross-silo regime, scorer is auditable not trustless, O(n²) clustering, permissioned registration assumed. Naming your own limits reads as competence; being caught hiding them does not.

**Rehearse the failure path.** Kill the tunnel mid-demo once during rehearsal and confirm the UI shows the designed error state. A blank white screen in front of the panel is avoidable and unforgivable.

---

## 18. Paper outline (6–8 pages, IEEEtran)

| § | Content | Pages |
|---|---|---|
| I | **Introduction** — the eviction problem, the Ethereum contrast, three contributions | 1 |
| II | **Background and related work** — the property matrix from §3; the empty mechanism-design cells | 1.25 |
| III | **Threat model** — rational deviations D1–D9; attributable vs inferred; assumptions stated | 0.5 |
| IV | **Anti-selectivity of statistical slashing** — formalization, α sweep, Spearman result, the money figure | 1.25 |
| V | **ATTEST-FL** — fault partition, escrow + recomputation dispute, IR proposition, cluster cap and `b*(ε)` if N3 survives | 1.5 |
| VI | **Implementation** — integer settlement, contract set, gas characterization, why scoring is off-chain and what auditability means | 0.75 |
| VII | **Evaluation** — baselines, metrics, ablations, statistics | 1.25 |
| VIII | **Limitations** — written *before* the conclusion, all five named | 0.25 |
| IX | **Conclusion and future work** — N3 if cut, sketched clustering, larger n | 0.25 |

**Abstract hook:** *"Existing slashing mechanisms evict your most valuable hospital."*

**Title discipline:** never begin with "A Blockchain-Based Framework for…". Lead with the finding.

**Venue staging.** Submit N1 + N2 to an FL workshop at NeurIPS/ICML/AAAI first — fast, forgiving of scope, usually non-archival. Then the full systems paper with artifact to **IEEE DAPPS** (most realistic archival fit for a solo undergraduate with working code), **IEEE Blockchain**, or **IEEE ICBC 2027**. ICBC 2026's full-paper deadline has passed. Verify current CFP dates yourself before committing — do not trust any date from memory.

---

## 19. Risk register

| # | Risk | Likelihood | Impact | Mitigation | Trigger |
|---|---|---|---|---|---|
| 1 | N1 correlation comes back flat | ~25% | High | Gate 2 in Week 4; fall back to N2-only paper | `ρ ≤ 0` across all α |
| 2 | N3 theorem does not converge | ~40% | Low | Non-blocking by design; move to Future Work | Not converging by end of Week 11 |
| 3 | A 2026 preprint pre-empts N2 | ~15% | High | Re-run the literature search the week before submission | New arXiv hit in the intersection |
| 4 | Sepolia faucet blocks deployment | ~20% | Medium | Request in Week 7; all gas numbers reproducible from `anvil`; Sepolia is demo-only | No faucet succeeds by Week 8 |
| 5 | You build the frontend early because it is fun | **~50%** | **Critical** | Gate 2 must pass before any Phase 7 work. This is the most likely failure and is entirely self-inflicted | Any `frontend/` commit before Gate 2 passes |
| 6 | Unreviewed Solidity bug surfaces during the demo | ~15% | Critical | `forge test` including fuzz/invariant; read every line; rehearse 3× | Any contract deployed without a personal line-by-line read |
| 7 | Paper started too late | ~35% | High | Related-work table written in Weeks 1–2 — 30% of the paper before any code | No `paper/` commits by end of Week 2 |
| 8 | Exact-Shapley compute blowup | ~30% | Medium | TMC-Shapley throughout; exact at 3 checkpoints only; decided in Week 3 via ADR | A single run exceeding 2 h |
| 9 | Float drift between Python and Solidity settlement | ~25% | High | `int64 × 1e6` boundary; a bit-for-bit agreement test | Boundary test failing |

**The single most important line in this document:** Gate 2, in Week 4. It converts the project's largest uncertainty from a Week-12 catastrophe into a Week-4 decision.

---

## 20. Final deliverables checklist

- [ ] IEEE paper, 6–8 pages, IEEEtran, limitations section written before the conclusion
- [ ] Public GitHub repository with artifact DOI
- [ ] Four contracts deployed and **verified** on Sepolia; addresses in `README.md`
- [ ] Live Vercel dashboard; MetaMask connects; all seven states present on every view
- [ ] `results/` — all CSVs with seed, config hash, and git SHA per row
- [ ] `results/gas.csv` from `forge test --gas-report`
- [ ] Figures: contribution × risk scatter (greyscale-legible), IR-vs-FPR curve, gas-vs-`n` curve, split-inflation curve if N3 survived
- [ ] Three ADRs: off-chain scoring, recomputation-not-ZK, fixed-point convention
- [ ] `THREAT-MODEL.md`
- [ ] Post-completion audit issue list with severities; Critical and High resolved
- [ ] `README.md` verified from a clean clone: `make setup && make test`
- [ ] Demo rehearsed three times, including the failure path
- [ ] Literature search re-run in the submission week

---

*Document version 1.0. Update the risk register and the phase gates as reality arrives — a plan that never changes was never being followed.*
