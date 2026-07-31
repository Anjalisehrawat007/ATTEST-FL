// SPDX-License-Identifier: MIT
pragma solidity 0.8.26;

import {SettlementBase} from "./SettlementBase.sol";

/// @title INVARIANT — the cluster cap, and no in-round redistribution
/// @notice docs/PLAN.md §6.2: `sum_{i in C} pi_i <= pi(C)` for every detected
///         cluster, with `pi(C)` fixed by the C1 resolution (definition D5).
///         Gate 4 requires this in every fuzz run.
/// @dev Two things make this invariant non-vacuous, and both were deliberate:
///
///      1. The handler posts score sets that **violate submodularity**. Under a
///         consistent scorer the cap is provably non-binding (C1 analysis
///         §2.2), so a well-behaved handler would exercise the scaling code and
///         nothing else.
///      2. `SettleC.clusterOf` exposes membership, so the per-cluster sum is
///         reconstructible from public state. Without it this invariant could
///         only be asserted in a form that is trivially true.
contract ClusterCapInvariant is SettlementBase {
    /// @notice Members of a cluster never collectively exceed its cap.
    function invariant_ClusterCapHolds() public view {
        uint32 rounds = handler.roundsSettled();
        uint256 count = handler.actorCount();

        for (uint32 r = 0; r < rounds; ++r) {
            for (uint32 cid = 0; cid < MAX_CLIENTS; ++cid) {
                if (!settleC.clusterPosted(r, cid)) continue;

                uint256 members;
                for (uint256 i = 0; i < count; ++i) {
                    address actor = handler.actorAt(i);
                    (uint32 actorCluster, bool known) = settleC.clusterOf(r, actor);
                    if (known && actorCluster == cid) {
                        members += settleC.payoutOf(r, actor);
                    }
                }
                assertLe(members, settleC.capOf(r, cid), "cluster cap violated");
            }
        }
    }

    /// @notice Singletons are never capped — D5's defining consistency property.
    /// @dev For `|C| = 1` the merged player *is* the player, so `pi(C) = pi^_i`
    ///      exactly and the cap cannot bind. Combined with the calibrated
    ///      tau = 0.04, this is what keeps the cap off honest clients.
    function invariant_SingletonClustersAreNeverCapped() public view {
        uint32 rounds = handler.roundsSettled();
        uint256 count = handler.actorCount();

        for (uint32 r = 0; r < rounds; ++r) {
            for (uint32 cid = 0; cid < MAX_CLIENTS; ++cid) {
                if (!settleC.clusterPosted(r, cid)) continue;

                address only;
                uint256 members;
                for (uint256 i = 0; i < count; ++i) {
                    address actor = handler.actorAt(i);
                    (uint32 actorCluster, bool known) = settleC.clusterOf(r, actor);
                    if (known && actorCluster == cid) {
                        only = actor;
                        ++members;
                    }
                }
                if (members != 1) continue;
                assertEq(
                    settleC.payoutOf(r, only),
                    settleC.rawPayoutOf(r, only),
                    "a singleton cluster was capped"
                );
            }
        }
    }

    /// @notice **No in-round redistribution** (assumption A3).
    /// @dev Capping may only reduce. A payout above its uncapped value would
    ///      mean value removed from one cluster was handed to someone else in
    ///      the same round.
    function invariant_CappingNeverIncreasesAPayout() public view {
        assertEq(
            handler.payoutIncreases(),
            0,
            "a payout rose above its raw value: residual was redistributed in-round"
        );
    }

    /// @notice Every settled client's payout is bounded by its raw payout.
    function invariant_PayoutNeverExceedsRaw() public view {
        uint32 rounds = handler.roundsSettled();
        uint256 count = handler.actorCount();
        for (uint32 r = 0; r < rounds; ++r) {
            for (uint256 i = 0; i < count; ++i) {
                address actor = handler.actorAt(i);
                assertLe(settleC.payoutOf(r, actor), settleC.rawPayoutOf(r, actor));
            }
        }
    }

    /// @notice The residual is exactly what capping removed, and never negative.
    function invariant_ResidualAccountsForTheDifference() public view {
        uint32 rounds = handler.roundsSettled();
        uint256 count = handler.actorCount();
        for (uint32 r = 0; r < rounds; ++r) {
            uint256 rawTotal;
            uint256 paidTotal;
            for (uint256 i = 0; i < count; ++i) {
                address actor = handler.actorAt(i);
                rawTotal += settleC.rawPayoutOf(r, actor);
                paidTotal += settleC.payoutOf(r, actor);
            }
            assertGe(rawTotal, paidTotal);
            assertEq(
                uint256(settleC.summaryOf(r).residual),
                rawTotal - paidTotal,
                "residual does not account for the capped value"
            );
        }
    }
}
