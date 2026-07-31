// SPDX-License-Identifier: MIT
pragma solidity 0.8.26;

import {Test} from "forge-std/Test.sol";
import {RegistryC} from "../src/RegistryC.sol";

/// @dev Rejects incoming ETH, to exercise the transfer-failure path.
contract RejectingReceiver {
    RegistryC private immutable registry;

    constructor(RegistryC registry_) {
        registry = registry_;
    }

    function postBond() external payable {
        registry.postBond{value: msg.value}();
    }

    function deregister() external {
        registry.deregister();
    }

    function withdraw() external {
        registry.withdraw();
    }
}

/// @dev Re-enters `withdraw` to prove the guard and CEI ordering hold.
contract ReentrantReceiver {
    RegistryC private immutable registry;
    bool private entered;

    constructor(RegistryC registry_) {
        registry = registry_;
    }

    function postBond() external payable {
        registry.postBond{value: msg.value}();
    }

    function deregister() external {
        registry.deregister();
    }

    function withdraw() external {
        registry.withdraw();
    }

    receive() external payable {
        if (!entered) {
            entered = true;
            registry.withdraw();
        }
    }
}

contract RegistryTest is Test {
    RegistryC internal registry;

    address internal constant CONSORTIUM = address(0xC0);
    address internal constant SLASHER = address(0x5A);
    address internal constant ALICE = address(0xA1);
    address internal constant BOB = address(0xB0);
    uint256 internal constant MIN_BOND = 1 ether;

    function setUp() public {
        registry = new RegistryC(CONSORTIUM, MIN_BOND);
        vm.prank(CONSORTIUM);
        registry.setSlasher(SLASHER);
        vm.deal(ALICE, 100 ether);
        vm.deal(BOB, 100 ether);
    }

    function _registerAndBond(address client, uint256 amount) internal {
        vm.prank(CONSORTIUM);
        registry.register(client);
        vm.prank(client);
        registry.postBond{value: amount}();
    }

    // --- construction ------------------------------------------------------

    function test_ConstructorStoresParameters() public view {
        assertEq(registry.consortium(), CONSORTIUM);
        assertEq(registry.minBond(), MIN_BOND);
    }

    function test_ConstructorRejectsZeroConsortium() public {
        vm.expectRevert(RegistryC.ZeroAddress.selector);
        new RegistryC(address(0), MIN_BOND);
    }

    // --- access control ----------------------------------------------------

    function test_OnlyConsortiumMayRegister() public {
        vm.prank(ALICE);
        vm.expectRevert(RegistryC.NotConsortium.selector);
        registry.register(ALICE);
    }

    function test_OnlyConsortiumMaySetSlasher() public {
        vm.prank(ALICE);
        vm.expectRevert(RegistryC.NotConsortium.selector);
        registry.setSlasher(ALICE);
    }

    function test_SlasherIsSetOnce() public {
        vm.prank(CONSORTIUM);
        vm.expectRevert(RegistryC.SlasherAlreadySet.selector);
        registry.setSlasher(BOB);
    }

    function test_OnlySlasherMaySlash() public {
        _registerAndBond(ALICE, MIN_BOND);
        vm.prank(ALICE);
        vm.expectRevert(RegistryC.NotSlasher.selector);
        registry.slash(ALICE, 1, RegistryC.SlashReason.Tier1Fault);
    }

    function test_OnlySlasherMayEncumber() public {
        vm.prank(ALICE);
        vm.expectRevert(RegistryC.NotSlasher.selector);
        registry.encumber(ALICE);
    }

    // --- registration ------------------------------------------------------

    function test_RegisterMarksClient() public {
        vm.prank(CONSORTIUM);
        registry.register(ALICE);
        assertTrue(registry.isRegistered(ALICE));
    }

    function test_DoubleRegistrationRejected() public {
        vm.startPrank(CONSORTIUM);
        registry.register(ALICE);
        vm.expectRevert(RegistryC.AlreadyRegistered.selector);
        registry.register(ALICE);
        vm.stopPrank();
    }

    function test_RegisterRejectsZeroAddress() public {
        vm.prank(CONSORTIUM);
        vm.expectRevert(RegistryC.ZeroAddress.selector);
        registry.register(address(0));
    }

    // --- bonding -----------------------------------------------------------

    function test_PostBondRequiresRegistration() public {
        vm.prank(ALICE);
        vm.expectRevert(RegistryC.NotRegistered.selector);
        registry.postBond{value: MIN_BOND}();
    }

    function test_PostBondBelowFloorRejected() public {
        vm.prank(CONSORTIUM);
        registry.register(ALICE);
        vm.prank(ALICE);
        vm.expectRevert(
            abi.encodeWithSelector(RegistryC.BondBelowFloor.selector, MIN_BOND - 1, MIN_BOND)
        );
        registry.postBond{value: MIN_BOND - 1}();
    }

    function test_PostBondExactlyAtFloorAccepted() public {
        _registerAndBond(ALICE, MIN_BOND);
        assertEq(registry.bondOf(ALICE), MIN_BOND);
        assertTrue(registry.meetsFloor(ALICE));
    }

    function test_ZeroValueBondRejected() public {
        vm.prank(CONSORTIUM);
        registry.register(ALICE);
        vm.prank(ALICE);
        vm.expectRevert(RegistryC.ZeroAmount.selector);
        registry.postBond{value: 0}();
    }

    function test_BondMayBeReachedAcrossDeposits() public {
        _registerAndBond(ALICE, MIN_BOND);
        vm.prank(ALICE);
        registry.postBond{value: 0.5 ether}();
        assertEq(registry.bondOf(ALICE), MIN_BOND + 0.5 ether);
    }

    function test_TotalBondsTracksDeposits() public {
        _registerAndBond(ALICE, MIN_BOND);
        _registerAndBond(BOB, 2 * MIN_BOND);
        assertEq(registry.totalBonds(), 3 * MIN_BOND);
    }

    // --- slashing ----------------------------------------------------------

    function test_SlashReducesBondAndTotal() public {
        _registerAndBond(ALICE, 4 ether);
        vm.prank(SLASHER);
        uint256 taken = registry.slash(ALICE, 1 ether, RegistryC.SlashReason.Tier1Fault);
        assertEq(taken, 1 ether);
        assertEq(registry.bondOf(ALICE), 3 ether);
        assertEq(registry.totalBonds(), 3 ether);
        assertEq(registry.slashedPool(), 1 ether);
    }

    function test_SlashIsCappedAtRemainingBond() public {
        _registerAndBond(ALICE, MIN_BOND);
        vm.prank(SLASHER);
        uint256 taken = registry.slash(ALICE, 100 ether, RegistryC.SlashReason.LostDispute);
        assertEq(taken, MIN_BOND);
        assertEq(registry.bondOf(ALICE), 0);
    }

    function test_SlashOfEmptyBondTakesNothing() public {
        _registerAndBond(ALICE, MIN_BOND);
        vm.startPrank(SLASHER);
        registry.slash(ALICE, MIN_BOND, RegistryC.SlashReason.Tier1Fault);
        uint256 second = registry.slash(ALICE, MIN_BOND, RegistryC.SlashReason.Tier1Fault);
        vm.stopPrank();
        assertEq(second, 0);
    }

    function test_SlashedValueIsHeldNotBurned() public {
        _registerAndBond(ALICE, 4 ether);
        uint256 balanceBefore = address(registry).balance;
        vm.prank(SLASHER);
        registry.slash(ALICE, 1 ether, RegistryC.SlashReason.Tier1Fault);
        assertEq(address(registry).balance, balanceBefore);
        assertEq(registry.slashedPool(), 1 ether);
    }

    // --- encumbrance / deregistration (decision C10) ------------------------

    function test_DeregisterReleasesBond() public {
        _registerAndBond(ALICE, 3 ether);
        vm.prank(ALICE);
        registry.deregister();
        assertFalse(registry.isRegistered(ALICE));
        assertEq(registry.bondOf(ALICE), 0);
        assertEq(registry.pendingWithdrawalOf(ALICE), 3 ether);
        assertEq(registry.totalBonds(), 0);
    }

    function test_DeregisterBlockedWhileEncumbered() public {
        _registerAndBond(ALICE, MIN_BOND);
        vm.prank(SLASHER);
        registry.encumber(ALICE);

        vm.prank(ALICE);
        vm.expectRevert(abi.encodeWithSelector(RegistryC.ClientEncumbered.selector, 1));
        registry.deregister();
    }

    function test_DeregisterAllowedAfterRelease() public {
        _registerAndBond(ALICE, MIN_BOND);
        vm.startPrank(SLASHER);
        registry.encumber(ALICE);
        registry.release(ALICE);
        vm.stopPrank();

        vm.prank(ALICE);
        registry.deregister();
        assertFalse(registry.isRegistered(ALICE));
    }

    function test_EncumbrancesNest() public {
        _registerAndBond(ALICE, MIN_BOND);
        vm.startPrank(SLASHER);
        registry.encumber(ALICE);
        registry.encumber(ALICE);
        registry.release(ALICE);
        vm.stopPrank();
        assertEq(registry.encumbrancesOf(ALICE), 1);

        vm.prank(ALICE);
        vm.expectRevert(abi.encodeWithSelector(RegistryC.ClientEncumbered.selector, 1));
        registry.deregister();
    }

    /// @dev Regression for a defect found by the invariant fuzzer: a client
    ///      that deregistered could still be encumbered by a later escrow,
    ///      leaving it encumbered yet outside the consortium with no bond at
    ///      stake.
    function test_EncumberingAnUnregisteredClientRejected() public {
        vm.prank(SLASHER);
        vm.expectRevert(RegistryC.NotRegistered.selector);
        registry.encumber(ALICE);
    }

    function test_EncumberingAfterDeregistrationRejected() public {
        _registerAndBond(ALICE, MIN_BOND);
        vm.prank(ALICE);
        registry.deregister();

        vm.prank(SLASHER);
        vm.expectRevert(RegistryC.NotRegistered.selector);
        registry.encumber(ALICE);
    }

    function test_ReleaseWithoutEncumbranceRejected() public {
        vm.prank(SLASHER);
        vm.expectRevert(RegistryC.NoEncumbranceToRelease.selector);
        registry.release(ALICE);
    }

    function test_DeregisterRequiresRegistration() public {
        vm.prank(ALICE);
        vm.expectRevert(RegistryC.NotRegistered.selector);
        registry.deregister();
    }

    // --- withdrawal --------------------------------------------------------

    function test_WithdrawTransfersAndClears() public {
        _registerAndBond(ALICE, 3 ether);
        vm.startPrank(ALICE);
        registry.deregister();
        uint256 before = ALICE.balance;
        registry.withdraw();
        vm.stopPrank();

        assertEq(ALICE.balance, before + 3 ether);
        assertEq(registry.pendingWithdrawalOf(ALICE), 0);
    }

    function test_WithdrawWithNothingPendingRejected() public {
        vm.prank(ALICE);
        vm.expectRevert(RegistryC.NothingToWithdraw.selector);
        registry.withdraw();
    }

    function test_DoubleWithdrawRejected() public {
        _registerAndBond(ALICE, MIN_BOND);
        vm.startPrank(ALICE);
        registry.deregister();
        registry.withdraw();
        vm.expectRevert(RegistryC.NothingToWithdraw.selector);
        registry.withdraw();
        vm.stopPrank();
    }

    function test_WithdrawRevertsWhenRecipientRejectsEther() public {
        RejectingReceiver receiver = new RejectingReceiver(registry);
        vm.deal(address(receiver), 10 ether);
        vm.prank(CONSORTIUM);
        registry.register(address(receiver));
        receiver.postBond{value: MIN_BOND}();
        receiver.deregister();

        vm.expectRevert(RegistryC.TransferFailed.selector);
        receiver.withdraw();
    }

    /// @dev The balance is zeroed before the external call, so re-entry finds
    ///      nothing pending; the guard then rejects the nested call outright.
    function test_ReentrantWithdrawIsBlocked() public {
        ReentrantReceiver attacker = new ReentrantReceiver(registry);
        vm.deal(address(attacker), 10 ether);
        vm.prank(CONSORTIUM);
        registry.register(address(attacker));
        attacker.postBond{value: 2 ether}();
        attacker.deregister();

        vm.expectRevert();
        attacker.withdraw();
        assertEq(registry.pendingWithdrawalOf(address(attacker)), 2 ether);
    }

    // --- fuzz --------------------------------------------------------------

    function testFuzz_BondAccountingIsConsistent(uint96 first, uint96 second) public {
        first = uint96(bound(first, MIN_BOND, 1000 ether));
        second = uint96(bound(second, 1, 1000 ether));
        vm.deal(ALICE, uint256(first) + uint256(second));

        vm.prank(CONSORTIUM);
        registry.register(ALICE);
        vm.startPrank(ALICE);
        registry.postBond{value: first}();
        registry.postBond{value: second}();
        vm.stopPrank();

        assertEq(registry.bondOf(ALICE), uint256(first) + uint256(second));
        assertEq(registry.totalBonds(), registry.bondOf(ALICE));
    }

    function testFuzz_SlashNeverExceedsBond(uint96 bondAmount, uint96 slashAmount) public {
        bondAmount = uint96(bound(bondAmount, MIN_BOND, 1000 ether));
        vm.deal(ALICE, bondAmount);
        _registerAndBond(ALICE, bondAmount);

        vm.prank(SLASHER);
        uint256 taken = registry.slash(ALICE, slashAmount, RegistryC.SlashReason.Tier1Fault);

        assertLe(taken, bondAmount);
        assertEq(registry.bondOf(ALICE), bondAmount - taken);
        assertEq(registry.totalBonds(), registry.bondOf(ALICE));
    }
}
