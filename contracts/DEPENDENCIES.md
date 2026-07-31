# Foundry dependencies — pinned

`contracts/lib/` is gitignored and **not vendored**. Every dependency is pinned
to an explicit tag whose commit SHA is recorded below, so a clean clone
resolves to exactly the code this project was built and tested against. **No
dependency tracks a floating upstream branch** (resolves O-19).

| Dependency | Tag | Commit SHA | Used for |
|---|---|---|---|
| `foundry-rs/forge-std` | `v1.16.2` | `bf647bd6046f2f7da30d0c2bf435e5c76a780c1b` | Test harness, `stdJson`, cheatcodes |
| `OpenZeppelin/openzeppelin-contracts` | `v5.7.0` | `cab19933c33c2ad1d4c7a84864a3601dddfd16f3` | `ReentrancyGuard` only |

*Recorded 2026-07-31; tags resolved with `git ls-remote`.*

## Reinstall from a clean clone

```bash
cd contracts
forge install foundry-rs/forge-std@v1.16.2 --no-git
forge install OpenZeppelin/openzeppelin-contracts@v5.7.0 --no-git
forge build
```

## Verify the pin rather than trusting the tag

```bash
git ls-remote https://github.com/foundry-rs/forge-std refs/tags/v1.16.2
git ls-remote https://github.com/OpenZeppelin/openzeppelin-contracts refs/tags/v5.7.0
```

Both must print the SHAs in the table above. A tag that has been moved upstream
will print something different — treat that as a supply-chain event, not a
routine update.

## Why the OpenZeppelin surface is deliberately minimal

Only `ReentrancyGuard` is imported. In particular the Merkle verifier is
implemented directly in `CommitC` rather than taken from OZ, because the
tree-construction convention must match `backend/protocol/merkle.py` exactly
(decision C6) — leaf `keccak256(uint256 index)`, sorted-pair internal nodes,
odd nodes **promoted** rather than duplicated. That agreement is asserted by 46
Merkle vectors in `test/Differential.t.sol`; depending on a library whose
construction convention could shift across versions would put that agreement
outside our control.
