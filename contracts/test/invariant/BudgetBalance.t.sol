// SPDX-License-Identifier: MIT
pragma solidity 0.8.26;

import {SettlementBase} from "./SettlementBase.sol";

/// @title INVARIANT — budget balance
/// @notice docs/PLAN.md §6.2: a fixed round budget `B`, with `sum_i pi_i <= B`
///         **always**. CLAUDE.md §3 is explicit that this is "an invariant
///         test, not a comment", and Gate 4 requires it in *every* fuzz run.
/// @dev The guarantee is structural rather than probabilistic: every division
///      in settlement floors, so `sum_i floor(B*nu_i/S) <= B` exactly. Capping
///      only reduces further.
contract BudgetBalanceInvariant is SettlementBase {
    /// @notice No settled round ever pays out more than the budget.
    function invariant_TotalPayoutsNeverExceedBudget() public view {
        uint32 rounds = handler.roundsSettled();
        for (uint32 r = 0; r < rounds; ++r) {
            assertLe(_totalPayouts(r), BUDGET, "budget balance violated");
        }
    }

    /// @notice The recorded summary agrees with the per-client payouts.
    function invariant_SummaryMatchesPayouts() public view {
        uint32 rounds = handler.roundsSettled();
        for (uint32 r = 0; r < rounds; ++r) {
            assertEq(
                uint256(settleC.summaryOf(r).totalPaid),
                _totalPayouts(r),
                "summary diverged from payouts"
            );
        }
    }

    /// @notice Raw payouts alone already respect the budget, before any cap.
    function invariant_RawPayoutsAlsoRespectTheBudget() public view {
        uint32 rounds = handler.roundsSettled();
        uint256 count = handler.actorCount();
        for (uint32 r = 0; r < rounds; ++r) {
            uint256 rawTotal;
            for (uint256 i = 0; i < count; ++i) {
                rawTotal += settleC.rawPayoutOf(r, handler.actorAt(i));
            }
            assertLe(rawTotal, BUDGET, "uncapped payouts exceeded the budget");
        }
    }

    /// @notice Payouts are non-negative by type and never exceed the budget.
    function invariant_NoSinglePayoutExceedsBudget() public view {
        uint32 rounds = handler.roundsSettled();
        uint256 count = handler.actorCount();
        for (uint32 r = 0; r < rounds; ++r) {
            for (uint256 i = 0; i < count; ++i) {
                assertLe(settleC.payoutOf(r, handler.actorAt(i)), BUDGET);
            }
        }
    }
}
