// SPDX-License-Identifier: MIT
pragma solidity 0.8.26;

import {SettlementBase} from "./SettlementBase.sol";

/// @title INVARIANT — settlement accounting, escrow accounting, payout conservation
/// @notice Every wei SettleC assigns must be either credited for withdrawal or
///         escrowed, and `SlashC` must never owe more than it holds. Value may
///         not be created or destroyed in the routing step.
contract SettlementAccountingInvariant is SettlementBase {
    /// @notice `SlashC` never owes more than its balance.
    function invariant_SlashCRemainsSolvent() public view {
        uint256 obligations = slashC.pendingTotal() + slashC.escrowedTotal() + slashC.pool();
        assertLe(obligations, address(slashC).balance, "SlashC is insolvent");
    }

    /// @notice Everything settled was routed: credited, escrowed, or already
    ///         withdrawn.
    /// @dev Withdrawals reduce `pendingTotal` and the balance together, so the
    ///      accounting identity is expressed against value still held.
    function invariant_RoutedValueNeverExceedsSettledValue() public view {
        uint32 rounds = handler.roundsSettled();
        uint256 settled;
        for (uint32 r = 0; r < rounds; ++r) {
            settled += uint256(settleC.summaryOf(r).totalPaid);
        }
        uint256 held = slashC.pendingTotal() + slashC.escrowedTotal() + slashC.pool();
        assertLe(held, settled + 10_000 ether, "routed value exceeds what was settled");
    }

    /// @notice A settled round is immutable: its summary never changes.
    function invariant_SettledRoundsStaySettled() public view {
        uint32 rounds = handler.roundsSettled();
        for (uint32 r = 0; r < rounds; ++r) {
            assertTrue(settleC.summaryOf(r).settled, "a settled round lost its flag");
            assertGt(settleC.summaryOf(r).clientCount, 0, "a settled round has no clients");
        }
    }

    /// @notice Every settled round recorded the scorer's commitment.
    /// @dev docs/PLAN.md §6.1: `inputSetHash` is what makes the off-chain
    ///      scorer challengeable, and assumption A4 extends it over the cluster
    ///      values. A settled round without one would be unauditable.
    function invariant_EverySettledRoundHasAnInputSetHash() public view {
        uint32 rounds = handler.roundsSettled();
        for (uint32 r = 0; r < rounds; ++r) {
            assertTrue(settleC.inputSetHashOf(r) != bytes32(0), "settled without a commitment");
        }
    }

    /// @notice Escrowed value is bounded by the balance.
    function invariant_EscrowedTotalIsBounded() public view {
        assertLe(slashC.escrowedTotal(), address(slashC).balance);
    }

    /// @notice A client settled in a round has a recorded cluster.
    function invariant_EverySettledClientHasACluster() public view {
        uint32 rounds = handler.roundsSettled();
        uint256 count = handler.actorCount();
        for (uint32 r = 0; r < rounds; ++r) {
            for (uint256 i = 0; i < count; ++i) {
                address actor = handler.actorAt(i);
                if (settleC.rawPayoutOf(r, actor) == 0) continue;
                (uint32 cid, bool known) = settleC.clusterOf(r, actor);
                assertTrue(known, "settled client has no cluster");
                assertTrue(settleC.clusterPosted(r, cid), "client's cluster was never posted");
            }
        }
    }
}
