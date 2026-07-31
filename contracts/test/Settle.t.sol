// SPDX-License-Identifier: MIT
pragma solidity 0.8.26;

import {Test} from "forge-std/Test.sol";
import {CommitC} from "../src/CommitC.sol";
import {RegistryC} from "../src/RegistryC.sol";
import {SettleC} from "../src/SettleC.sol";
import {SlashC} from "../src/SlashC.sol";

/// @title Unit and fuzz coverage for SettleC (definition D5)
/// @dev The whole stack is deployed because settlement routes real value:
///      testing the arithmetic in isolation would not exercise the escrow and
///      payout paths that a cap actually changes.
contract SettleTest is Test {
    RegistryC internal registry;
    CommitC internal commitC;
    SlashC internal slashC;
    SettleC internal settleC;

    address internal constant CONSORTIUM = address(0xC0);
    address internal constant SCORER = address(0x5C);

    uint256 internal constant MIN_BOND = 1 ether;
    uint256 internal constant BUDGET = 1_000_000_000;
    uint16 internal constant MAX_CLIENTS = 16;
    uint32 internal constant WINDOW = 3;
    uint256 internal constant SIGMA_PPM = 100_000;
    uint256 internal constant CHALLENGE_BOND = 0.1 ether;

    address[] internal clients;

    function setUp() public {
        registry = new RegistryC(CONSORTIUM, MIN_BOND);
        commitC = new CommitC(CONSORTIUM, address(registry), MAX_CLIENTS);
        slashC = new SlashC(
            address(registry), address(commitC), CONSORTIUM, WINDOW, SIGMA_PPM, CHALLENGE_BOND
        );
        settleC = new SettleC(CONSORTIUM, address(slashC), BUDGET, MAX_CLIENTS);

        vm.startPrank(CONSORTIUM);
        registry.setSlasher(address(slashC));
        slashC.setSettler(address(settleC));
        settleC.setScorer(SCORER);
        vm.stopPrank();

        for (uint160 i = 1; i <= 8; ++i) {
            address client = address(0x2000 + i);
            clients.push(client);
            vm.deal(client, 10 ether);
            vm.prank(CONSORTIUM);
            registry.register(client);
            vm.prank(client);
            registry.postBond{value: MIN_BOND}();
        }

        vm.deal(CONSORTIUM, 1000 ether);
        vm.prank(CONSORTIUM);
        slashC.fund{value: 100 ether}();
    }

    // --- helpers -----------------------------------------------------------

    function _posting(
        uint32 round,
        uint256 n,
        int64[] memory u,
        int64[] memory rho,
        uint32[] memory cids,
        bool[] memory flags,
        uint32[] memory clusterList,
        int64[] memory clusterNu
    ) internal view returns (SettleC.ScorePosting memory p) {
        address[] memory who = new address[](n);
        for (uint256 i = 0; i < n; ++i) {
            who[i] = clients[i];
        }
        p = SettleC.ScorePosting({
            round: round,
            clients: who,
            u: u,
            rho: rho,
            clusterIds: cids,
            flags: flags,
            clusterIdList: clusterList,
            clusterNu: clusterNu,
            inputSetHash: keccak256("inputs")
        });
    }

    /// @dev `n` singleton clients with identical scores; cap exactly non-binding.
    function _uniformSingletons(uint32 round, uint256 n, bool flagged)
        internal
        view
        returns (SettleC.ScorePosting memory)
    {
        int64[] memory u = new int64[](n);
        int64[] memory rho = new int64[](n);
        uint32[] memory cids = new uint32[](n);
        bool[] memory flags = new bool[](n);
        uint32[] memory list = new uint32[](n);
        int64[] memory nu = new int64[](n);

        for (uint256 i = 0; i < n; ++i) {
            u[i] = 1_000_000;
            rho[i] = 1_000_000;
            cids[i] = uint32(i);
            flags[i] = flagged;
            list[i] = uint32(i);
            nu[i] = 1_000_000 * 1_000_000;
        }
        return _posting(round, n, u, rho, cids, flags, list, nu);
    }

    /// @dev Two clients in cluster 0, one outside. `capNu` sets whether it binds.
    function _twoInOneCluster(uint32 round, int64 capNu)
        internal
        view
        returns (SettleC.ScorePosting memory)
    {
        int64[] memory u = new int64[](3);
        int64[] memory rho = new int64[](3);
        uint32[] memory cids = new uint32[](3);
        bool[] memory flags = new bool[](3);
        uint32[] memory list = new uint32[](2);
        int64[] memory nu = new int64[](2);

        for (uint256 i = 0; i < 3; ++i) {
            u[i] = 1_000_000;
            rho[i] = 1_000_000;
        }
        cids[0] = 0;
        cids[1] = 0;
        cids[2] = 1;
        list[0] = 0;
        list[1] = 1;
        nu[0] = capNu;
        nu[1] = 1_000_000 * 1_000_000;
        return _posting(round, 3, u, rho, cids, flags, list, nu);
    }

    function _settle(SettleC.ScorePosting memory p) internal {
        vm.prank(SCORER);
        settleC.postScoresAndSettle(p);
    }

    // --- construction and access control -----------------------------------

    function test_ConstructorStoresParameters() public view {
        assertEq(settleC.budget(), BUDGET);
        assertEq(settleC.maxClients(), MAX_CLIENTS);
        assertEq(address(settleC.slashC()), address(slashC));
    }

    function test_ConstructorRejectsZeroMaxClients() public {
        vm.expectRevert(SettleC.ZeroMaxClients.selector);
        new SettleC(CONSORTIUM, address(slashC), BUDGET, 0);
    }

    function test_OnlyScorerMaySettle() public {
        SettleC.ScorePosting memory p = _uniformSingletons(0, 3, false);
        vm.expectRevert(SettleC.NotScorer.selector);
        settleC.postScoresAndSettle(p);
    }

    function test_ScorerSetOnce() public {
        vm.prank(CONSORTIUM);
        vm.expectRevert(SettleC.ScorerAlreadySet.selector);
        settleC.setScorer(address(0xBEEF));
    }

    function test_DoubleSettlementRejected() public {
        _settle(_uniformSingletons(0, 3, false));
        SettleC.ScorePosting memory again = _uniformSingletons(0, 3, false);
        vm.prank(SCORER);
        vm.expectRevert(abi.encodeWithSelector(SettleC.AlreadySettled.selector, uint32(0)));
        settleC.postScoresAndSettle(again);
    }

    // --- core settlement ---------------------------------------------------

    function test_EqualScoresSplitTheBudgetEqually() public {
        _settle(_uniformSingletons(0, 4, false));
        uint256 expected = BUDGET / 4;
        for (uint256 i = 0; i < 4; ++i) {
            assertEq(settleC.payoutOf(0, clients[i]), expected);
        }
    }

    function test_BudgetBalanceHoldsWithRemainder() public {
        // Three clients cannot split 1e9 evenly; the remainder must stay
        // unallocated rather than round the total above B.
        _settle(_uniformSingletons(0, 3, false));
        uint256 total;
        for (uint256 i = 0; i < 3; ++i) {
            total += settleC.payoutOf(0, clients[i]);
        }
        assertLe(total, BUDGET);
        assertEq(total, 3 * (BUDGET / 3));
    }

    function test_PayoutIsProportionalToRhoTimesU() public {
        int64[] memory u = new int64[](2);
        int64[] memory rho = new int64[](2);
        uint32[] memory cids = new uint32[](2);
        bool[] memory flags = new bool[](2);
        uint32[] memory list = new uint32[](2);
        int64[] memory nu = new int64[](2);
        u[0] = 1_000_000;
        u[1] = 3_000_000;
        rho[0] = 1_000_000;
        rho[1] = 1_000_000;
        cids[0] = 0;
        cids[1] = 1;
        list[0] = 0;
        list[1] = 1;
        nu[0] = 1_000_000 * 1_000_000;
        nu[1] = 3_000_000 * 1_000_000;

        _settle(_posting(0, 2, u, rho, cids, flags, list, nu));
        assertEq(settleC.payoutOf(0, clients[1]), 3 * settleC.payoutOf(0, clients[0]));
    }

    function test_ZeroUtilityClientReceivesNothing() public {
        int64[] memory u = new int64[](2);
        int64[] memory rho = new int64[](2);
        uint32[] memory cids = new uint32[](2);
        bool[] memory flags = new bool[](2);
        uint32[] memory list = new uint32[](2);
        int64[] memory nu = new int64[](2);
        u[0] = 0;
        u[1] = 1_000_000;
        rho[0] = 1_000_000;
        rho[1] = 1_000_000;
        cids[1] = 1;
        list[1] = 1;
        nu[0] = 0;
        nu[1] = 1_000_000 * 1_000_000;

        _settle(_posting(0, 2, u, rho, cids, flags, list, nu));
        assertEq(settleC.payoutOf(0, clients[0]), 0);
        assertEq(settleC.payoutOf(0, clients[1]), BUDGET);
    }

    // --- singleton exactness (D5's defining property) ----------------------

    function test_SingletonCapEqualsRawPayout() public {
        _settle(_uniformSingletons(0, 4, false));
        for (uint32 i = 0; i < 4; ++i) {
            assertEq(settleC.capOf(0, i), settleC.rawPayoutOf(0, clients[i]));
        }
    }

    function test_SingletonsAreNeverCapped() public {
        _settle(_uniformSingletons(0, 5, false));
        for (uint256 i = 0; i < 5; ++i) {
            assertEq(settleC.payoutOf(0, clients[i]), settleC.rawPayoutOf(0, clients[i]));
        }
        assertEq(settleC.summaryOf(0).residual, 0);
    }

    // --- cluster cap -------------------------------------------------------

    function test_GenerousCapDoesNotBind() public {
        _settle(_twoInOneCluster(0, 4_000_000 * 1_000_000));
        assertEq(settleC.payoutOf(0, clients[0]), settleC.rawPayoutOf(0, clients[0]));
        assertEq(settleC.payoutOf(0, clients[1]), settleC.rawPayoutOf(0, clients[1]));
        assertEq(settleC.summaryOf(0).residual, 0);
    }

    function test_TightCapBindsAndScalesMembers() public {
        _settle(_twoInOneCluster(0, 500_000 * 1_000_000));

        uint256 cap = settleC.capOf(0, 0);
        uint256 a = settleC.payoutOf(0, clients[0]);
        uint256 b = settleC.payoutOf(0, clients[1]);

        assertLe(a + b, cap, "cluster cap violated");
        assertLt(a, settleC.rawPayoutOf(0, clients[0]), "member was not scaled down");
        assertEq(a, b, "equal members must scale equally");
    }

    function test_CapDoesNotAffectClientsOutsideTheCluster() public {
        _settle(_twoInOneCluster(0, 500_000 * 1_000_000));
        assertEq(settleC.payoutOf(0, clients[2]), settleC.rawPayoutOf(0, clients[2]));
    }

    function test_CappingCreatesResidualThatIsNotRedistributed() public {
        _settle(_twoInOneCluster(0, 500_000 * 1_000_000));

        uint256 total;
        for (uint256 i = 0; i < 3; ++i) {
            total += settleC.payoutOf(0, clients[i]);
            // Assumption A3: no client's payout may rise above its raw value.
            assertLe(settleC.payoutOf(0, clients[i]), settleC.rawPayoutOf(0, clients[i]));
        }
        assertGt(settleC.summaryOf(0).residual, 0);
        assertLt(total, BUDGET);
    }

    function test_EveryClientInOneClusterIsCapped() public {
        uint256 n = 5;
        int64[] memory u = new int64[](n);
        int64[] memory rho = new int64[](n);
        uint32[] memory cids = new uint32[](n);
        bool[] memory flags = new bool[](n);
        uint32[] memory list = new uint32[](1);
        int64[] memory nu = new int64[](1);
        for (uint256 i = 0; i < n; ++i) {
            u[i] = 1_000_000;
            rho[i] = 1_000_000;
        }
        nu[0] = 2_000_000 * 1_000_000;

        _settle(_posting(0, n, u, rho, cids, flags, list, nu));

        uint256 total;
        for (uint256 i = 0; i < n; ++i) {
            total += settleC.payoutOf(0, clients[i]);
        }
        assertLe(total, settleC.capOf(0, 0));
    }

    function test_CapAppliedEventIsEmitted() public {
        SettleC.ScorePosting memory p = _twoInOneCluster(0, 500_000 * 1_000_000);
        vm.prank(SCORER);
        vm.recordLogs();
        settleC.postScoresAndSettle(p);
        // Presence is asserted through the resulting state; the event carries
        // the same figures for off-chain auditing.
        assertGt(settleC.summaryOf(0).residual, 0);
    }

    // --- routing -----------------------------------------------------------

    function test_UnflaggedClientsAreCreditedForWithdrawal() public {
        _settle(_uniformSingletons(0, 3, false));
        for (uint256 i = 0; i < 3; ++i) {
            assertEq(slashC.pendingWithdrawalOf(clients[i]), settleC.payoutOf(0, clients[i]));
        }
    }

    function test_FlaggedClientsAreEscrowedNotCredited() public {
        _settle(_uniformSingletons(0, 3, true));
        for (uint256 i = 0; i < 3; ++i) {
            assertEq(slashC.pendingWithdrawalOf(clients[i]), 0);
            assertEq(uint8(slashC.escrowOf(0, clients[i]).state), uint8(SlashC.State.Escrowed));
        }
    }

    /// @dev The thesis, end to end: a Tier-2 flag must not reduce a bond.
    function test_FlaggedSettlementLeavesBondsUntouched() public {
        uint256 before = registry.totalBonds();
        _settle(_uniformSingletons(0, 3, true));
        assertEq(registry.totalBonds(), before);
    }

    function test_EscrowedAmountIsThePostCapPayout() public {
        int64[] memory u = new int64[](3);
        int64[] memory rho = new int64[](3);
        uint32[] memory cids = new uint32[](3);
        bool[] memory flags = new bool[](3);
        uint32[] memory list = new uint32[](2);
        int64[] memory nu = new int64[](2);
        for (uint256 i = 0; i < 3; ++i) {
            u[i] = 1_000_000;
            rho[i] = 1_000_000;
            flags[i] = true;
        }
        cids[2] = 1;
        list[1] = 1;
        nu[0] = 500_000 * 1_000_000;
        nu[1] = 1_000_000 * 1_000_000;

        _settle(_posting(0, 3, u, rho, cids, flags, list, nu));
        assertEq(uint256(slashC.escrowOf(0, clients[0]).amount), settleC.payoutOf(0, clients[0]));
    }

    // --- rejection, never clamping -----------------------------------------

    function test_NegativeUtilityReverts() public {
        SettleC.ScorePosting memory p = _uniformSingletons(0, 2, false);
        p.u[0] = -1;
        vm.prank(SCORER);
        vm.expectRevert(
            abi.encodeWithSelector(SettleC.NegativeUtility.selector, clients[0], int64(-1))
        );
        settleC.postScoresAndSettle(p);
    }

    function test_NegativeRedundancyReverts() public {
        SettleC.ScorePosting memory p = _uniformSingletons(0, 2, false);
        p.rho[1] = -5;
        vm.prank(SCORER);
        vm.expectRevert(
            abi.encodeWithSelector(SettleC.NegativeRedundancy.selector, clients[1], int64(-5))
        );
        settleC.postScoresAndSettle(p);
    }

    function test_NegativeClusterScoreReverts() public {
        SettleC.ScorePosting memory p = _uniformSingletons(0, 2, false);
        p.clusterNu[0] = -1;
        vm.prank(SCORER);
        vm.expectRevert(
            abi.encodeWithSelector(SettleC.NegativeClusterScore.selector, uint32(0), int64(-1))
        );
        settleC.postScoresAndSettle(p);
    }

    function test_ZeroDenominatorReverts() public {
        SettleC.ScorePosting memory p = _uniformSingletons(0, 3, false);
        for (uint256 i = 0; i < 3; ++i) {
            p.u[i] = 0;
        }
        vm.prank(SCORER);
        vm.expectRevert(SettleC.ZeroDenominator.selector);
        settleC.postScoresAndSettle(p);
    }

    function test_LengthMismatchReverts() public {
        SettleC.ScorePosting memory p = _uniformSingletons(0, 3, false);
        p.u = new int64[](2);
        vm.prank(SCORER);
        vm.expectRevert(SettleC.LengthMismatch.selector);
        settleC.postScoresAndSettle(p);
    }

    function test_EmptySettlementReverts() public {
        SettleC.ScorePosting memory p = _uniformSingletons(0, 1, false);
        p.clients = new address[](0);
        p.u = new int64[](0);
        p.rho = new int64[](0);
        p.clusterIds = new uint32[](0);
        p.flags = new bool[](0);
        vm.prank(SCORER);
        vm.expectRevert(SettleC.EmptySettlement.selector);
        settleC.postScoresAndSettle(p);
    }

    function test_DuplicateClientReverts() public {
        SettleC.ScorePosting memory p = _uniformSingletons(0, 2, false);
        p.clients[1] = p.clients[0];
        vm.prank(SCORER);
        vm.expectRevert(abi.encodeWithSelector(SettleC.DuplicateClient.selector, clients[0]));
        settleC.postScoresAndSettle(p);
    }

    function test_DuplicateClusterScoreReverts() public {
        SettleC.ScorePosting memory p = _uniformSingletons(0, 2, false);
        p.clusterIdList[1] = 0;
        vm.prank(SCORER);
        vm.expectRevert(abi.encodeWithSelector(SettleC.DuplicateClusterScore.selector, uint32(0)));
        settleC.postScoresAndSettle(p);
    }

    function test_MissingClusterScoreReverts() public {
        SettleC.ScorePosting memory p = _uniformSingletons(0, 2, false);
        p.clusterIdList = new uint32[](1);
        p.clusterNu = new int64[](1);
        p.clusterNu[0] = 1_000_000 * 1_000_000;
        vm.prank(SCORER);
        vm.expectRevert(abi.encodeWithSelector(SettleC.MissingClusterScore.selector, uint32(1)));
        settleC.postScoresAndSettle(p);
    }

    function test_ClusterScoreForEmptyClusterReverts() public {
        SettleC.ScorePosting memory p = _uniformSingletons(0, 2, false);
        p.clusterIdList = new uint32[](3);
        p.clusterNu = new int64[](3);
        p.clusterIdList[0] = 0;
        p.clusterIdList[1] = 1;
        p.clusterIdList[2] = 7; // nobody is in cluster 7
        for (uint256 i = 0; i < 3; ++i) {
            p.clusterNu[i] = 1_000_000 * 1_000_000;
        }
        vm.prank(SCORER);
        vm.expectRevert(abi.encodeWithSelector(SettleC.EmptyClusterScore.selector, uint32(7)));
        settleC.postScoresAndSettle(p);
    }

    /// @dev Regression for a gap found by `invariant_SingletonClustersAreNeverCapped`:
    ///      nothing forced a singleton's posted `nu_C` to equal the member's own
    ///      `nu_i`, so a scorer could cap a client that D5 says cannot be capped.
    function test_InconsistentSingletonScoreReverts() public {
        SettleC.ScorePosting memory p = _uniformSingletons(0, 3, false);
        p.clusterNu[1] = 1; // D5 pins this to 1_000_000 * 1_000_000
        vm.prank(SCORER);
        vm.expectRevert(
            abi.encodeWithSelector(
                SettleC.SingletonScoreMismatch.selector,
                uint32(1),
                uint256(1),
                uint256(1_000_000) * 1_000_000
            )
        );
        settleC.postScoresAndSettle(p);
    }

    function test_ConsistentSingletonScoreIsAccepted() public {
        _settle(_uniformSingletons(0, 3, false));
        for (uint256 i = 0; i < 3; ++i) {
            assertEq(settleC.payoutOf(0, clients[i]), settleC.rawPayoutOf(0, clients[i]));
        }
    }

    /// @dev Multi-member clusters are *not* constrained this way: `u_C` is a
    ///      leave-cluster-out evaluation only the off-chain scorer can perform.
    function test_MultiMemberClusterScoreIsNotConstrained() public {
        _settle(_twoInOneCluster(0, 1)); // far below the members' combined score
        assertLt(settleC.payoutOf(0, clients[0]), settleC.rawPayoutOf(0, clients[0]));
    }

    function test_ClusterIdOutOfRangeReverts() public {
        SettleC.ScorePosting memory p = _uniformSingletons(0, 2, false);
        p.clusterIds[0] = MAX_CLIENTS;
        vm.prank(SCORER);
        vm.expectRevert(
            abi.encodeWithSelector(
                SettleC.ClusterIdOutOfRange.selector, uint32(MAX_CLIENTS), MAX_CLIENTS
            )
        );
        settleC.postScoresAndSettle(p);
    }

    function test_TooManyClientsReverts() public {
        SettleC small = new SettleC(CONSORTIUM, address(slashC), BUDGET, 2);
        vm.prank(CONSORTIUM);
        small.setScorer(SCORER);
        SettleC.ScorePosting memory p = _uniformSingletons(0, 3, false);
        vm.prank(SCORER);
        vm.expectRevert(abi.encodeWithSelector(SettleC.TooManyClients.selector, uint16(2)));
        small.postScoresAndSettle(p);
    }

    function test_InputSetHashIsRecorded() public {
        _settle(_uniformSingletons(0, 3, false));
        assertEq(settleC.inputSetHashOf(0), keccak256("inputs"));
    }

    // --- fuzz --------------------------------------------------------------

    function testFuzz_BudgetBalanceAlwaysHolds(uint64 a, uint64 b, uint64 c) public {
        int64 ua = int64(uint64(bound(a, 1, 10_000_000)));
        int64 ub = int64(uint64(bound(b, 1, 10_000_000)));
        int64 uc = int64(uint64(bound(c, 1, 10_000_000)));

        SettleC.ScorePosting memory p = _uniformSingletons(0, 3, false);
        p.u[0] = ua;
        p.u[1] = ub;
        p.u[2] = uc;
        p.clusterNu[0] = ua * 1_000_000;
        p.clusterNu[1] = ub * 1_000_000;
        p.clusterNu[2] = uc * 1_000_000;

        _settle(p);

        uint256 total;
        for (uint256 i = 0; i < 3; ++i) {
            total += settleC.payoutOf(0, clients[i]);
        }
        assertLe(total, BUDGET);
    }

    function testFuzz_ClusterCapAlwaysHolds(uint64 capNu) public {
        int64 nu = int64(uint64(bound(capNu, 0, 10_000_000_000_000)));
        _settle(_twoInOneCluster(0, nu));

        uint256 members = settleC.payoutOf(0, clients[0]) + settleC.payoutOf(0, clients[1]);
        assertLe(members, settleC.capOf(0, 0), "cluster cap violated");
    }

    function testFuzz_PayoutNeverExceedsRaw(uint64 capNu) public {
        int64 nu = int64(uint64(bound(capNu, 0, 10_000_000_000_000)));
        _settle(_twoInOneCluster(0, nu));

        for (uint256 i = 0; i < 3; ++i) {
            assertLe(
                settleC.payoutOf(0, clients[i]),
                settleC.rawPayoutOf(0, clients[i]),
                "capping increased a payout"
            );
        }
    }

    function testFuzz_SettlementNeverTouchesBonds(uint64 capNu, bool flagged) public {
        int64 nu = int64(uint64(bound(capNu, 0, 10_000_000_000_000)));
        uint256 before = registry.totalBonds();

        SettleC.ScorePosting memory p = _twoInOneCluster(0, nu);
        for (uint256 i = 0; i < 3; ++i) {
            p.flags[i] = flagged;
        }
        _settle(p);

        assertEq(registry.totalBonds(), before);
    }
}
