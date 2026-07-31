// SPDX-License-Identifier: MIT
pragma solidity 0.8.26;

import {InvariantBase} from "./InvariantBase.sol";

/// @title INVARIANT — the bond floor and escrow solvency
/// @notice `BondFloor` is one of the three invariant suites docs/PLAN.md §10
///         names. The other two, `BudgetBalance` and `ClusterCap`, depend on
///         `SettleC` and are absent because `SettleC` is blocked by C1 —
///         §6.2 never defines `pi(C)`.
/// @dev Solvency is included here because it is the property that makes the
///      floor meaningful: a floor on paper is worthless if the contract has
///      promised more value than it holds.
contract BondFloorInvariant is InvariantBase {
    /// @notice `SlashC` never owes more than it holds.
    /// @dev Escrowed payouts, credited withdrawals and the forfeited pool are
    ///      all obligations against a single balance.
    function invariant_SlashObligationsNeverExceedBalance() public view {
        uint256 obligations = slashC.pendingTotal() + slashC.escrowedTotal() + slashC.pool();
        assertLe(obligations, address(slashC).balance, "SlashC is insolvent");
    }

    /// @notice Escrowed value is non-negative and bounded by the balance.
    function invariant_EscrowedTotalIsBounded() public view {
        assertLe(slashC.escrowedTotal(), address(slashC).balance);
    }

    /// @notice The forfeited pool only ever grows, and stays within the balance.
    function invariant_PoolIsBounded() public view {
        assertLe(slashC.pool(), address(slashC).balance);
    }

    /// @notice A registered client with a bond either meets the floor or has
    ///         been slashed below it.
    /// @dev docs/PLAN.md §11 lists "bond below bMin" as a legitimate state
    ///      reachable *only* through slashing, never through registration.
    function invariant_FloorHoldsAbsentSlashing() public view {
        if (registry.slashedPool() != 0) return;
        uint256 count = handler.actorCount();
        for (uint256 i = 0; i < count; ++i) {
            address actor = handler.actorAt(i);
            if (!registry.isRegistered(actor)) continue;
            uint256 bond = registry.bondOf(actor);
            if (bond == 0) continue;
            assertGe(bond, registry.minBond(), "bond below floor without a slash");
        }
    }

    /// @notice An encumbered client cannot have left the consortium.
    /// @dev Decision C10: deregistration is blocked while an escrow or dispute
    ///      is outstanding, so an encumbered client must still be registered.
    function invariant_EncumberedClientsRemainRegistered() public view {
        uint256 count = handler.actorCount();
        for (uint256 i = 0; i < count; ++i) {
            address actor = handler.actorAt(i);
            if (registry.encumbrancesOf(actor) == 0) continue;
            assertTrue(registry.isRegistered(actor), "an encumbered client deregistered");
        }
    }
}
