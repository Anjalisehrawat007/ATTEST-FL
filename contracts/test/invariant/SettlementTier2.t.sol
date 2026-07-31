// SPDX-License-Identifier: MIT
pragma solidity 0.8.26;

import {RegistryC} from "../../src/RegistryC.sol";
import {SettlementBase} from "./SettlementBase.sol";

/// @title INVARIANT — settlement never reaches a bond
/// @notice The paper's thesis, applied to the settlement path. `SettleC`
///         computes payouts and routes them; a Tier-2 flag sends a payout to
///         escrow. Neither may reduce a bond.
/// @dev `SettleC` holds no reference to `RegistryC` at all — the guarantee is
///      structural, and this suite confirms the structure holds under fuzzing
///      rather than merely asserting it in a comment.
contract SettlementTier2Invariant is SettlementBase {
    /// @notice No settlement, capped or uncapped, flagged or not, reduced a bond.
    function invariant_SettlementNeverReducesBonds() public view {
        assertEq(
            handler.settlementBondReductions(),
            0,
            "settlement reduced a bond: N2 is falsified as implemented"
        );
    }

    /// @notice Total bonds equal what the actors posted, less nothing.
    /// @dev The settlement handler performs no Tier-1 action, so every bond
    ///      must still be intact regardless of how many rounds were settled or
    ///      how many caps bound.
    function invariant_BondsAreUntouchedThroughoutSettlement() public view {
        uint256 count = handler.actorCount();
        for (uint256 i = 0; i < count; ++i) {
            assertEq(
                registry.bondOf(handler.actorAt(i)), MIN_BOND, "a bond changed during settlement"
            );
        }
        assertEq(registry.totalBonds(), count * MIN_BOND);
    }

    /// @notice Nothing was confiscated: the slashed pool stays empty.
    function invariant_NoConfiscationDuringSettlement() public view {
        assertEq(registry.slashedPool(), 0, "settlement confiscated value");
    }

    /// @notice Only attributable slash reasons exist.
    /// @dev Repeated here because the settlement path is where a Tier-2 reason
    ///      would most plausibly be added by a future change.
    function invariant_NoTier2SlashReasonExists() public pure {
        assertEq(uint8(type(RegistryC.SlashReason).max), 1, "a third slash reason appeared");
    }
}
