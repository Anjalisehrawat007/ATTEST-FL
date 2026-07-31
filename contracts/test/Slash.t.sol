// SPDX-License-Identifier: MIT
pragma solidity 0.8.26;

import {Test} from "forge-std/Test.sol";
import {CommitC} from "../src/CommitC.sol";
import {RegistryC} from "../src/RegistryC.sol";
import {ICommitC, SlashC} from "../src/SlashC.sol";

contract SlashTest is Test {
    RegistryC internal registry;
    CommitC internal commitC;
    SlashC internal slashC;

    address internal constant CONSORTIUM = address(0xC0);
    address internal constant SETTLER = address(0x5E);
    address internal constant ALICE = address(0xA1);
    address internal constant BOB = address(0xB0);

    uint256 internal constant MIN_BOND = 1 ether;
    uint256 internal constant BOND = 10 ether;
    uint16 internal constant MAX_CLIENTS = 16;
    uint32 internal constant WINDOW = 3;
    uint256 internal constant SIGMA_PPM = 100_000; // 10%
    uint256 internal constant CHALLENGE_BOND = 0.1 ether;

    bytes32 internal constant UPDATE_HASH = keccak256("update");
    bytes32 internal constant SEED_HASH = keccak256("seed");
    bytes32 internal constant CHECKPOINT_HASH = keccak256("checkpoint");
    bytes32 internal constant MERKLE_ROOT = keccak256("root");

    function setUp() public {
        registry = new RegistryC(CONSORTIUM, MIN_BOND);
        commitC = new CommitC(CONSORTIUM, address(registry), MAX_CLIENTS);
        slashC = new SlashC(
            address(registry), address(commitC), CONSORTIUM, WINDOW, SIGMA_PPM, CHALLENGE_BOND
        );

        vm.startPrank(CONSORTIUM);
        registry.setSlasher(address(slashC));
        slashC.setSettler(SETTLER);
        registry.register(ALICE);
        registry.register(BOB);
        vm.stopPrank();

        vm.deal(ALICE, 100 ether);
        vm.deal(BOB, 100 ether);
        vm.deal(CONSORTIUM, 1000 ether);

        vm.prank(ALICE);
        registry.postBond{value: BOND}();
        vm.prank(BOB);
        registry.postBond{value: BOND}();

        vm.prank(CONSORTIUM);
        slashC.fund{value: 100 ether}();
    }

    function _commit(address client, uint32 roundId) internal {
        bytes32 digest = commitC.commitmentDigest(UPDATE_HASH, SEED_HASH, roundId, client);
        bytes32 disputeDigest = commitC.disputeDigestOf(CHECKPOINT_HASH, SEED_HASH, roundId, client);
        vm.prank(client);
        commitC.submitCommit(roundId, digest, disputeDigest, MERKLE_ROOT, 100);
    }

    function _causeTier1Fault(address client) internal {
        _commit(client, 0);
        vm.prank(client);
        commitC.reveal(keccak256("tampered"), SEED_HASH);
    }

    function _escrow(address client, uint256 amount) internal {
        vm.prank(SETTLER);
        slashC.openEscrow(0, client, amount);
    }

    // --- construction ------------------------------------------------------

    function test_ConstructorStoresParameters() public view {
        assertEq(address(slashC.registry()), address(registry));
        assertEq(slashC.escrowWindow(), WINDOW);
        assertEq(slashC.slashFractionPpm(), SIGMA_PPM);
        assertEq(slashC.challengeBond(), CHALLENGE_BOND);
    }

    function test_ConstructorRejectsSlashFractionAboveOne() public {
        // PPM() is read before expectRevert: the cheatcode applies to the very
        // next call, and a view call here would consume the expectation.
        uint256 tooLarge = slashC.PPM() + 1;
        vm.expectRevert(abi.encodeWithSelector(SlashC.InvalidSlashFraction.selector, tooLarge));
        new SlashC(address(registry), address(commitC), CONSORTIUM, WINDOW, tooLarge, 0);
    }

    function test_SettlerSetOnce() public {
        vm.prank(CONSORTIUM);
        vm.expectRevert(SlashC.SettlerAlreadySet.selector);
        slashC.setSettler(BOB);
    }

    // --- Tier 1 ------------------------------------------------------------

    function test_Tier1SlashRequiresRecordedFault() public {
        _commit(ALICE, 0);
        vm.expectRevert(SlashC.NoTier1Fault.selector);
        slashC.slashForTier1(0, ALICE);
    }

    function test_Tier1SlashTakesSigmaTimesBond() public {
        _causeTier1Fault(ALICE);
        uint256 expected = (BOND * SIGMA_PPM) / slashC.PPM();

        uint256 taken = slashC.slashForTier1(0, ALICE);

        assertEq(taken, expected);
        assertEq(registry.bondOf(ALICE), BOND - expected);
    }

    /// @dev The evidence is already public in CommitC, so no privileged
    ///      reporter is needed.
    function test_Tier1SlashIsPermissionless() public {
        _causeTier1Fault(ALICE);
        vm.prank(address(0xDEAD));
        assertGt(slashC.slashForTier1(0, ALICE), 0);
    }

    function test_Tier1SlashIsIdempotentPerRound() public {
        _causeTier1Fault(ALICE);
        slashC.slashForTier1(0, ALICE);
        vm.expectRevert(SlashC.AlreadySlashedForRound.selector);
        slashC.slashForTier1(0, ALICE);
    }

    function test_Tier1SlashRecordsTheFaultKind() public {
        _causeTier1Fault(ALICE);
        vm.expectEmit(true, true, false, false);
        emit SlashC.Tier1Slashed(0, ALICE, 0, ICommitC.Tier1Fault.CommitmentMismatch);
        slashC.slashForTier1(0, ALICE);
    }

    function test_DuplicateCommitmentIsSlashable() public {
        _commit(ALICE, 0);
        _commit(ALICE, 0); // records DuplicateCommitment
        assertGt(slashC.slashForTier1(0, ALICE), 0);
    }

    // --- Tier 2: escrow does not touch the bond ----------------------------

    function test_EscrowLeavesBondUntouched() public {
        uint256 before = registry.bondOf(ALICE);
        _escrow(ALICE, 5 ether);
        assertEq(registry.bondOf(ALICE), before);
        assertEq(uint8(slashC.escrowOf(0, ALICE).state), uint8(SlashC.State.Escrowed));
    }

    function test_EscrowEncumbersTheClient() public {
        _escrow(ALICE, 1 ether);
        assertEq(registry.encumbrancesOf(ALICE), 1);

        vm.prank(ALICE);
        vm.expectRevert(abi.encodeWithSelector(RegistryC.ClientEncumbered.selector, 1));
        registry.deregister();
    }

    function test_OnlySettlerMayOpenEscrow() public {
        vm.prank(ALICE);
        vm.expectRevert(SlashC.NotSettler.selector);
        slashC.openEscrow(0, ALICE, 1 ether);
    }

    function test_DoubleEscrowRejected() public {
        _escrow(ALICE, 1 ether);
        vm.prank(SETTLER);
        vm.expectRevert(SlashC.EscrowAlreadyOpen.selector);
        slashC.openEscrow(0, ALICE, 1 ether);
    }

    function test_EscrowBeyondFundingRejected() public {
        vm.prank(SETTLER);
        vm.expectRevert();
        slashC.openEscrow(0, ALICE, 1000 ether);
    }

    // --- forfeiture --------------------------------------------------------

    function test_ForfeitureTakesPayoutNotBond() public {
        uint256 bondBefore = registry.bondOf(ALICE);
        _escrow(ALICE, 4 ether);

        uint256 forfeited = slashC.expireEscrow(0, ALICE, WINDOW + 1);

        assertEq(forfeited, 4 ether);
        assertEq(registry.bondOf(ALICE), bondBefore, "bond must be untouched");
        assertEq(slashC.pool(), 4 ether, "forfeited value is pooled, not burned");
        assertEq(uint8(slashC.escrowOf(0, ALICE).state), uint8(SlashC.State.Forfeited));
    }

    function test_ForfeitureReleasesEncumbrance() public {
        _escrow(ALICE, 1 ether);
        slashC.expireEscrow(0, ALICE, WINDOW + 1);
        assertEq(registry.encumbrancesOf(ALICE), 0);
    }

    function test_ForfeitureBeforeWindowRejected() public {
        _escrow(ALICE, 1 ether);
        vm.expectRevert(abi.encodeWithSelector(SlashC.EscrowWindowActive.selector, WINDOW, WINDOW));
        slashC.expireEscrow(0, ALICE, WINDOW);
    }

    function test_ForfeitureWithoutEscrowRejected() public {
        vm.expectRevert(SlashC.NoEscrow.selector);
        slashC.expireEscrow(0, ALICE, 99);
    }

    // --- dispute -----------------------------------------------------------

    function test_HonestDisputeReleasesEscrowAndRefundsBond() public {
        _commit(ALICE, 0);
        _escrow(ALICE, 6 ether);

        vm.prank(ALICE);
        slashC.openDispute{value: CHALLENGE_BOND}(0, 1);

        uint256 bondBefore = registry.bondOf(ALICE);
        assertTrue(slashC.resolveDispute(0, ALICE, CHECKPOINT_HASH, SEED_HASH));

        assertEq(registry.bondOf(ALICE), bondBefore, "winning must not touch the bond");
        assertEq(slashC.pendingWithdrawalOf(ALICE), 6 ether + CHALLENGE_BOND);
        assertEq(uint8(slashC.escrowOf(0, ALICE).state), uint8(SlashC.State.Paid));
    }

    function test_LostDisputeSlashesAndForfeitsChallengeBond() public {
        _commit(ALICE, 0);
        _escrow(ALICE, 6 ether);

        vm.prank(ALICE);
        slashC.openDispute{value: CHALLENGE_BOND}(0, 1);

        uint256 bondBefore = registry.bondOf(ALICE);
        assertFalse(slashC.resolveDispute(0, ALICE, keccak256("wrong"), SEED_HASH));

        assertLt(registry.bondOf(ALICE), bondBefore, "losing is attributable and slashable");
        assertEq(slashC.pool(), 6 ether + CHALLENGE_BOND);
        assertEq(slashC.pendingWithdrawalOf(ALICE), 0);
    }

    function test_DisputeRequiresExactChallengeBond() public {
        _commit(ALICE, 0);
        _escrow(ALICE, 1 ether);
        vm.prank(ALICE);
        vm.expectRevert(
            abi.encodeWithSelector(SlashC.IncorrectChallengeBond.selector, 0, CHALLENGE_BOND)
        );
        slashC.openDispute{value: 0}(0, 1);
    }

    function test_DisputeAfterWindowRejected() public {
        _commit(ALICE, 0);
        _escrow(ALICE, 1 ether);
        vm.prank(ALICE);
        vm.expectRevert(
            abi.encodeWithSelector(SlashC.EscrowWindowExpired.selector, WINDOW + 1, WINDOW)
        );
        slashC.openDispute{value: CHALLENGE_BOND}(0, WINDOW + 1);
    }

    function test_DisputeAtWindowBoundaryAllowed() public {
        _commit(ALICE, 0);
        _escrow(ALICE, 1 ether);
        vm.prank(ALICE);
        slashC.openDispute{value: CHALLENGE_BOND}(0, WINDOW);
        assertEq(uint8(slashC.escrowOf(0, ALICE).state), uint8(SlashC.State.Disputed));
    }

    function test_DisputeOpenedTwiceRejected() public {
        _commit(ALICE, 0);
        _escrow(ALICE, 1 ether);
        vm.startPrank(ALICE);
        slashC.openDispute{value: CHALLENGE_BOND}(0, 1);
        vm.expectRevert(
            abi.encodeWithSelector(SlashC.IllegalTransition.selector, SlashC.State.Disputed)
        );
        slashC.openDispute{value: CHALLENGE_BOND}(0, 1);
        vm.stopPrank();
    }

    function test_DisputeWithoutEscrowRejected() public {
        vm.prank(ALICE);
        vm.expectRevert(SlashC.NoEscrow.selector);
        slashC.openDispute{value: CHALLENGE_BOND}(0, 1);
    }

    function test_ResolveWithoutDisputeRejected() public {
        _escrow(ALICE, 1 ether);
        vm.expectRevert(
            abi.encodeWithSelector(SlashC.IllegalTransition.selector, SlashC.State.Escrowed)
        );
        slashC.resolveDispute(0, ALICE, CHECKPOINT_HASH, SEED_HASH);
    }

    function test_ExpiringADisputedEscrowRejected() public {
        _commit(ALICE, 0);
        _escrow(ALICE, 1 ether);
        vm.prank(ALICE);
        slashC.openDispute{value: CHALLENGE_BOND}(0, 1);
        vm.expectRevert(
            abi.encodeWithSelector(SlashC.IllegalTransition.selector, SlashC.State.Disputed)
        );
        slashC.expireEscrow(0, ALICE, 99);
    }

    /// @dev Recomputation is public; anyone may submit the verdict.
    function test_ResolutionIsPermissionless() public {
        _commit(ALICE, 0);
        _escrow(ALICE, 1 ether);
        vm.prank(ALICE);
        slashC.openDispute{value: CHALLENGE_BOND}(0, 1);

        vm.prank(address(0xDEAD));
        assertTrue(slashC.resolveDispute(0, ALICE, CHECKPOINT_HASH, SEED_HASH));
    }

    function test_DisputeResolutionReleasesEncumbrance() public {
        _commit(ALICE, 0);
        _escrow(ALICE, 1 ether);
        vm.prank(ALICE);
        slashC.openDispute{value: CHALLENGE_BOND}(0, 1);
        slashC.resolveDispute(0, ALICE, CHECKPOINT_HASH, SEED_HASH);
        assertEq(registry.encumbrancesOf(ALICE), 0);
    }

    // --- payout / withdrawal ------------------------------------------------

    function test_CreditPayoutAllowsWithdrawal() public {
        vm.prank(SETTLER);
        slashC.creditPayout(0, ALICE, 3 ether);

        uint256 before = ALICE.balance;
        vm.prank(ALICE);
        slashC.withdraw();

        assertEq(ALICE.balance, before + 3 ether);
        assertEq(slashC.pendingWithdrawalOf(ALICE), 0);
    }

    function test_OnlySettlerMayCreditPayout() public {
        vm.prank(ALICE);
        vm.expectRevert(SlashC.NotSettler.selector);
        slashC.creditPayout(0, ALICE, 1 ether);
    }

    function test_WithdrawWithNothingPendingRejected() public {
        vm.prank(ALICE);
        vm.expectRevert(SlashC.NothingToWithdraw.selector);
        slashC.withdraw();
    }

    function test_DoubleWithdrawRejected() public {
        vm.prank(SETTLER);
        slashC.creditPayout(0, ALICE, 1 ether);
        vm.startPrank(ALICE);
        slashC.withdraw();
        vm.expectRevert(SlashC.NothingToWithdraw.selector);
        slashC.withdraw();
        vm.stopPrank();
    }

    function test_CreditBeyondFundingRejected() public {
        vm.prank(SETTLER);
        vm.expectRevert();
        slashC.creditPayout(0, ALICE, 1000 ether);
    }

    // --- fuzz --------------------------------------------------------------

    function testFuzz_EscrowNeverReducesTheBond(uint96 amount) public {
        amount = uint96(bound(amount, 1, 50 ether));
        uint256 before = registry.bondOf(ALICE);
        _escrow(ALICE, amount);
        slashC.expireEscrow(0, ALICE, WINDOW + 1);
        assertEq(registry.bondOf(ALICE), before);
    }

    function testFuzz_Tier1SlashNeverExceedsTheBond(uint96 bondAmount) public {
        bondAmount = uint96(bound(bondAmount, MIN_BOND, 90 ether));
        vm.deal(BOB, bondAmount);
        vm.prank(BOB);
        registry.postBond{value: bondAmount}();

        _causeTier1Fault(BOB);
        uint256 before = registry.bondOf(BOB);
        uint256 taken = slashC.slashForTier1(0, BOB);

        assertLe(taken, before);
        assertEq(registry.bondOf(BOB), before - taken);
    }

    function testFuzz_ObligationsNeverExceedBalance(uint96 payout, uint96 escrowAmount) public {
        payout = uint96(bound(payout, 1, 40 ether));
        escrowAmount = uint96(bound(escrowAmount, 1, 40 ether));

        vm.startPrank(SETTLER);
        slashC.creditPayout(0, ALICE, payout);
        slashC.openEscrow(0, BOB, escrowAmount);
        vm.stopPrank();

        assertLe(
            slashC.pendingTotal() + slashC.escrowedTotal() + slashC.pool(), address(slashC).balance
        );
    }
}
