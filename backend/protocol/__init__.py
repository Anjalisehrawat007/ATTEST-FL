"""Protocol logic: attributability partition, escrow, and dispute resolution.

This package is N2 made executable. docs/PLAN.md §2 claims that partitioning
faults by *attributability* — and confining deterministic penalties to the
attributable class — is necessary for honest-client individual rationality at
empirically observed detector error rates.

The partition is absolute and is enforced here, not documented here:

* **Tier 1** is cryptographically attributable. Commitment/reveal mismatch,
  stale round id, duplicate commitment, and a dataset size inconsistent with
  the committed Merkle root are all provable from public data, so they carry a
  deterministic slash.
* **Tier 2** is statistically inferred and **never slashes**. A flagged payout
  routes to a time-locked escrow; the bond is untouched. Failing to dispute
  within ``W`` rounds forfeits the round's *payout* to the pool — never the
  bond, and nothing is burned.

Nothing in this package performs machine learning beyond the single SGD step a
dispute recomputes, and nothing here touches a chain. Phase 4 transcribes these
rules into Solidity; this is the specification it is transcribed from.
"""

from __future__ import annotations

__all__ = ["ProtocolError"]


class ProtocolError(Exception):
    """Raised when a protocol rule is violated.

    Distinct from ``ValueError``: a ``ProtocolError`` means the *protocol* was
    misused — an illegal state transition, a settlement input the mechanism
    does not define, a dispute out of window — rather than a merely malformed
    argument.
    """
