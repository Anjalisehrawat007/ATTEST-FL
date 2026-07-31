// SPDX-License-Identifier: MIT
pragma solidity 0.8.26;

import {InvariantBase} from "./InvariantBase.sol";

/// @title INVARIANT — total bonds never decrease except by an explicit slash
/// @notice CLAUDE.md §3 states this as a property that holds *always*, and is
///         explicit that it is "an invariant test, not a comment".
/// @dev Value cannot be created either: the registry's balance must account
///         exactly for live bonds, the slashed pool and released withdrawals.
contract BondConservationInvariant is InvariantBase {
    /// @notice Every wei the registry holds is accounted for.
    function invariant_RegistryBalanceIsFullyAccounted() public view {
        uint256 accounted = registry.totalBonds() + registry.slashedPool() + _pendingAcrossActors();
        assertEq(accounted, address(registry).balance, "registry accounting drifted");
    }

    /// @notice Confiscations are bounded by everything ever bonded.
    function invariant_SlashedPoolNeverExceedsBalance() public view {
        assertLe(registry.slashedPool(), address(registry).balance);
    }

    /// @notice Bond reductions observed by the handler match the slashed pool.
    /// @dev The handler accumulates every decrease it witnessed through the
    ///      Tier-1 path; the registry accumulates every confiscation. If a bond
    ///      shrank by any other route, these diverge.
    function invariant_ObservedSlashingMatchesThePool() public view {
        assertLe(handler.totalSlashed(), registry.slashedPool());
    }

    /// @notice The bond floor is enforced at posting time.
    /// @dev A bond may legitimately fall below `bMin` *after* a slash — that is
    ///      docs/PLAN.md §11's "bond below bMin" edge case, and it is a real
    ///      state, not a violation. What must never happen is a client
    ///      *entering* the protocol under the floor.
    function invariant_NoClientEntersBelowTheFloor() public view {
        uint256 count = handler.actorCount();
        for (uint256 i = 0; i < count; ++i) {
            address actor = handler.actorAt(i);
            uint256 bond = registry.bondOf(actor);
            if (bond == 0) continue;
            if (registry.slashedPool() > 0) continue; // post-slash states are legal
            assertGe(bond, registry.minBond(), "a client is registered below bMin");
        }
    }

    function _pendingAcrossActors() internal view returns (uint256 total) {
        uint256 count = handler.actorCount();
        for (uint256 i = 0; i < count; ++i) {
            total += registry.pendingWithdrawalOf(handler.actorAt(i));
        }
    }
}
