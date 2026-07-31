// SPDX-License-Identifier: MIT
pragma solidity 0.8.26;

import {InvariantBase} from "./InvariantBase.sol";
import {RegistryC} from "../../src/RegistryC.sol";
import {SlashC} from "../../src/SlashC.sol";

/// @title INVARIANT — a Tier-2 verdict may never reduce a bond
/// @notice This is the paper's thesis expressed as a machine-checkable
///         property. docs/PLAN.md §2 (N2) claims that confining deterministic
///         penalties to the *attributable* class is what restores individual
///         rationality; if a statistical flag could reach a bond, the claim is
///         false and the mechanism is just threshold slashing with extra steps.
/// @dev Checked three ways, because one way is not enough for a claim this
///      load-bearing: by observation during fuzzing, by the absence of a
///      Tier-2 slash reason in the type system, and by accounting.
contract Tier2NeverSlashesInvariant is InvariantBase {
    /// @notice No escrow, forfeiture or payout credit ever reduced total bonds.
    function invariant_Tier2ActionsNeverReduceBonds() public view {
        assertEq(
            handler.tier2BondReductions(),
            0,
            "a Tier-2 action reduced a bond: N2 is falsified as implemented"
        );
    }

    /// @notice Every bond reduction carries an attributable reason.
    /// @dev `SlashReason` has exactly two members, both attributable. The
    ///      enum's shape is the structural guarantee; this asserts it has not
    ///      grown a third.
    function invariant_OnlyAttributableSlashReasonsExist() public pure {
        assertEq(uint8(type(RegistryC.SlashReason).max), 1, "a third slash reason appeared");
        assertEq(uint8(RegistryC.SlashReason.Tier1Fault), 0);
        assertEq(uint8(RegistryC.SlashReason.LostDispute), 1);
    }

    /// @notice Total bonds never exceed what was ever posted.
    function invariant_BondsNeverExceedDeposits() public view {
        assertLe(registry.totalBonds(), address(registry).balance);
    }

    /// @notice Confiscated value is retained, never burned.
    /// @dev docs/PLAN.md §6.3 is explicit that forfeiture redistributes rather
    ///      than burns. Bonds plus the slashed pool must account for every wei
    ///      the registry holds.
    function invariant_SlashedValueIsRetainedNotBurned() public view {
        assertEq(
            registry.totalBonds() + registry.slashedPool() + _pendingAcrossActors(),
            address(registry).balance,
            "registry balance unaccounted: value was created or destroyed"
        );
    }

    function _pendingAcrossActors() internal view returns (uint256 total) {
        uint256 count = handler.actorCount();
        for (uint256 i = 0; i < count; ++i) {
            total += registry.pendingWithdrawalOf(handler.actorAt(i));
        }
    }
}
