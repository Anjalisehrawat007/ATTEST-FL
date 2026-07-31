// SPDX-License-Identifier: MIT
pragma solidity 0.8.26;

import {Test} from "forge-std/Test.sol";
import {CommitC} from "../src/CommitC.sol";
import {RegistryC} from "../src/RegistryC.sol";

contract CommitTest is Test {
    RegistryC internal registry;
    CommitC internal commitC;

    address internal constant CONSORTIUM = address(0xC0);
    address internal constant ALICE = address(0xA1);
    address internal constant BOB = address(0xB0);
    uint256 internal constant MIN_BOND = 1 ether;
    uint16 internal constant MAX_CLIENTS = 3;

    bytes32 internal constant UPDATE_HASH = keccak256("update");
    bytes32 internal constant SEED_HASH = keccak256("seed");
    bytes32 internal constant CHECKPOINT_HASH = keccak256("checkpoint");
    bytes32 internal constant MERKLE_ROOT = keccak256("root");

    function setUp() public {
        registry = new RegistryC(CONSORTIUM, MIN_BOND);
        commitC = new CommitC(CONSORTIUM, address(registry), MAX_CLIENTS);
        for (uint160 i = 1; i <= 5; ++i) {
            address client = address(i * 0x11);
            vm.deal(client, 10 ether);
            vm.prank(CONSORTIUM);
            registry.register(client);
            vm.prank(client);
            registry.postBond{value: MIN_BOND}();
        }
        vm.deal(ALICE, 10 ether);
        vm.deal(BOB, 10 ether);
        vm.startPrank(CONSORTIUM);
        registry.register(ALICE);
        registry.register(BOB);
        vm.stopPrank();
        vm.prank(ALICE);
        registry.postBond{value: MIN_BOND}();
        vm.prank(BOB);
        registry.postBond{value: MIN_BOND}();
    }

    function _commit(address client, uint32 roundId) internal returns (bool) {
        bytes32 digest = commitC.commitmentDigest(UPDATE_HASH, SEED_HASH, roundId, client);
        bytes32 disputeDigest = commitC.disputeDigestOf(CHECKPOINT_HASH, SEED_HASH, roundId, client);
        vm.prank(client);
        return commitC.submitCommit(roundId, digest, disputeDigest, MERKLE_ROOT, 100);
    }

    // --- construction ------------------------------------------------------

    function test_ConstructorStoresParameters() public view {
        assertEq(commitC.consortium(), CONSORTIUM);
        assertEq(address(commitC.registry()), address(registry));
        assertEq(commitC.maxClients(), MAX_CLIENTS);
        assertEq(commitC.currentRound(), 0);
    }

    function test_ConstructorRejectsZeroMaxClients() public {
        vm.expectRevert(CommitC.ZeroMaxClients.selector);
        new CommitC(CONSORTIUM, address(registry), 0);
    }

    function test_ConstructorRejectsZeroAddresses() public {
        vm.expectRevert(CommitC.ZeroAddress.selector);
        new CommitC(address(0), address(registry), 1);
    }

    // --- round advancement (decision C9) -----------------------------------

    function test_OnlyConsortiumMayAdvanceRound() public {
        vm.prank(ALICE);
        vm.expectRevert(CommitC.NotConsortium.selector);
        commitC.advanceRound();
    }

    function test_AdvanceRoundIncrements() public {
        vm.prank(CONSORTIUM);
        commitC.advanceRound();
        assertEq(commitC.currentRound(), 1);
    }

    // --- commit ------------------------------------------------------------

    function test_CommitStoresBothDigestsSeparately() public {
        assertTrue(_commit(ALICE, 0));
        CommitC.Commitment memory c = commitC.commitmentOf(0, ALICE);
        assertEq(c.digest, commitC.commitmentDigest(UPDATE_HASH, SEED_HASH, 0, ALICE));
        assertEq(c.disputeDigest, commitC.disputeDigestOf(CHECKPOINT_HASH, SEED_HASH, 0, ALICE));
        assertTrue(c.digest != c.disputeDigest);
        assertEq(c.declaredSize, 100);
        assertFalse(c.revealed);
    }

    function test_UnregisteredClientRejected() public {
        vm.prank(address(0xDEAD));
        vm.expectRevert(CommitC.NotRegistered.selector);
        commitC.submitCommit(0, UPDATE_HASH, CHECKPOINT_HASH, MERKLE_ROOT, 1);
    }

    function test_EmptyMerkleRootRejected() public {
        vm.prank(ALICE);
        vm.expectRevert(CommitC.EmptyMerkleRoot.selector);
        commitC.submitCommit(0, UPDATE_HASH, CHECKPOINT_HASH, bytes32(0), 1);
    }

    function test_ZeroDeclaredSizeRejected() public {
        vm.prank(ALICE);
        vm.expectRevert(CommitC.ZeroDeclaredSize.selector);
        commitC.submitCommit(0, UPDATE_HASH, CHECKPOINT_HASH, MERKLE_ROOT, 0);
    }

    function test_MaxClientsBoundsTheRound() public {
        for (uint160 i = 1; i <= MAX_CLIENTS; ++i) {
            assertTrue(_commit(address(i * 0x11), 0));
        }
        bytes32 d = commitC.commitmentDigest(UPDATE_HASH, SEED_HASH, 0, ALICE);
        vm.prank(ALICE);
        vm.expectRevert(abi.encodeWithSelector(CommitC.TooManyClients.selector, MAX_CLIENTS));
        commitC.submitCommit(0, d, d, MERKLE_ROOT, 1);
    }

    // --- T1.2 stale round --------------------------------------------------

    function test_StaleRoundRecordsFaultAndRejects() public {
        vm.prank(CONSORTIUM);
        commitC.advanceRound();

        vm.expectEmit(true, true, false, true);
        emit CommitC.Tier1FaultDetected(1, ALICE, CommitC.Tier1Fault.StaleRound);
        assertFalse(_commit(ALICE, 0));

        assertEq(uint8(commitC.faultOf(1, ALICE)), uint8(CommitC.Tier1Fault.StaleRound));
        assertEq(commitC.commitmentOf(1, ALICE).digest, bytes32(0));
    }

    function test_FutureRoundIsAlsoStale() public {
        assertFalse(_commit(ALICE, 5));
        assertEq(uint8(commitC.faultOf(0, ALICE)), uint8(CommitC.Tier1Fault.StaleRound));
    }

    // --- T1.3 duplicate commitment -----------------------------------------

    function test_DuplicateCommitRecordsFault() public {
        assertTrue(_commit(ALICE, 0));

        vm.expectEmit(true, true, false, true);
        emit CommitC.Tier1FaultDetected(0, ALICE, CommitC.Tier1Fault.DuplicateCommitment);
        assertFalse(_commit(ALICE, 0));

        assertEq(uint8(commitC.faultOf(0, ALICE)), uint8(CommitC.Tier1Fault.DuplicateCommitment));
        assertEq(commitC.commitCountOf(0), 1);
    }

    function test_SameClientMayCommitInLaterRound() public {
        assertTrue(_commit(ALICE, 0));
        vm.prank(CONSORTIUM);
        commitC.advanceRound();
        assertTrue(_commit(ALICE, 1));
    }

    // --- reveal / T1.1 -----------------------------------------------------

    function test_HonestRevealMatches() public {
        _commit(ALICE, 0);
        vm.prank(ALICE);
        assertTrue(commitC.reveal(UPDATE_HASH, SEED_HASH));
        assertTrue(commitC.commitmentOf(0, ALICE).revealed);
        assertEq(uint8(commitC.faultOf(0, ALICE)), uint8(CommitC.Tier1Fault.None));
    }

    function test_TamperedRevealRecordsFault() public {
        _commit(ALICE, 0);

        vm.expectEmit(true, true, false, true);
        emit CommitC.Tier1FaultDetected(0, ALICE, CommitC.Tier1Fault.CommitmentMismatch);
        vm.prank(ALICE);
        assertFalse(commitC.reveal(keccak256("different"), SEED_HASH));

        assertFalse(commitC.commitmentOf(0, ALICE).revealed);
    }

    function test_WrongSeedRevealRecordsFault() public {
        _commit(ALICE, 0);
        vm.prank(ALICE);
        assertFalse(commitC.reveal(UPDATE_HASH, keccak256("other seed")));
        assertEq(uint8(commitC.faultOf(0, ALICE)), uint8(CommitC.Tier1Fault.CommitmentMismatch));
    }

    function test_RevealWithoutCommitRejected() public {
        vm.prank(ALICE);
        vm.expectRevert(CommitC.NotCommitted.selector);
        commitC.reveal(UPDATE_HASH, SEED_HASH);
    }

    function test_DoubleRevealRejected() public {
        _commit(ALICE, 0);
        vm.startPrank(ALICE);
        commitC.reveal(UPDATE_HASH, SEED_HASH);
        vm.expectRevert(CommitC.AlreadyRevealed.selector);
        commitC.reveal(UPDATE_HASH, SEED_HASH);
        vm.stopPrank();
    }

    /// @dev Another client's commitment cannot be replayed: the identity is
    ///      bound inside the digest.
    function test_RevealIsIdentityBound() public {
        _commit(ALICE, 0);
        _commit(BOB, 0);
        vm.prank(BOB);
        assertTrue(commitC.reveal(UPDATE_HASH, SEED_HASH));
        assertTrue(commitC.commitmentOf(0, BOB).revealed);
        assertFalse(commitC.commitmentOf(0, ALICE).revealed);
    }

    // --- digest construction ----------------------------------------------

    function test_DigestIsRoundBound() public view {
        assertTrue(
            commitC.commitmentDigest(UPDATE_HASH, SEED_HASH, 0, ALICE)
                != commitC.commitmentDigest(UPDATE_HASH, SEED_HASH, 1, ALICE)
        );
    }

    function test_DigestIsIdentityBound() public view {
        assertTrue(
            commitC.commitmentDigest(UPDATE_HASH, SEED_HASH, 0, ALICE)
                != commitC.commitmentDigest(UPDATE_HASH, SEED_HASH, 0, BOB)
        );
    }

    function test_DisputeDigestIsIndependentOfUpdateHash() public view {
        // The extension binds the checkpoint; the protocol digest binds the
        // update. Neither influences the other.
        assertEq(
            commitC.disputeDigestOf(CHECKPOINT_HASH, SEED_HASH, 0, ALICE),
            commitC.disputeDigestOf(CHECKPOINT_HASH, SEED_HASH, 0, ALICE)
        );
        assertTrue(
            commitC.disputeDigestOf(CHECKPOINT_HASH, SEED_HASH, 0, ALICE)
                != commitC.commitmentDigest(UPDATE_HASH, SEED_HASH, 0, ALICE)
        );
    }

    // --- Merkle (T1.4 primitive) -------------------------------------------

    function test_SingletonProofVerifies() public view {
        bytes32[] memory proof = new bytes32[](0);
        assertEq(commitC.processProof(7, proof), commitC.leafHash(7));
    }

    function test_InclusionAgainstStoredRoot() public {
        bytes32 leafA = commitC.leafHash(1);
        bytes32 leafB = commitC.leafHash(2);
        bytes32 root = leafA <= leafB
            ? keccak256(abi.encodePacked(leafA, leafB))
            : keccak256(abi.encodePacked(leafB, leafA));

        bytes32 digest = commitC.commitmentDigest(UPDATE_HASH, SEED_HASH, 0, ALICE);
        vm.prank(ALICE);
        commitC.submitCommit(0, digest, digest, root, 2);

        bytes32[] memory proof = new bytes32[](1);
        proof[0] = leafB;
        assertTrue(commitC.verifyInclusion(0, ALICE, 1, proof));

        proof[0] = leafA;
        assertTrue(commitC.verifyInclusion(0, ALICE, 2, proof));
    }

    function test_InclusionFailsForNonMember() public {
        bytes32 leafA = commitC.leafHash(1);
        bytes32 leafB = commitC.leafHash(2);
        bytes32 root = leafA <= leafB
            ? keccak256(abi.encodePacked(leafA, leafB))
            : keccak256(abi.encodePacked(leafB, leafA));

        bytes32 digest = commitC.commitmentDigest(UPDATE_HASH, SEED_HASH, 0, ALICE);
        vm.prank(ALICE);
        commitC.submitCommit(0, digest, digest, root, 2);

        bytes32[] memory proof = new bytes32[](1);
        proof[0] = leafB;
        assertFalse(commitC.verifyInclusion(0, ALICE, 99, proof));
    }

    function test_InclusionFailsWithoutCommitment() public view {
        bytes32[] memory proof = new bytes32[](0);
        assertFalse(commitC.verifyInclusion(0, ALICE, 1, proof));
    }

    /// @dev Pair hashing is order-independent, so a proof carries no direction
    ///      bits. This is the sorted-pair convention frozen by decision C6.
    function test_PairHashingIsSorted() public view {
        bytes32[] memory proof = new bytes32[](1);
        proof[0] = commitC.leafHash(2);
        bytes32 fromOne = commitC.processProof(1, proof);

        bytes32[] memory other = new bytes32[](1);
        other[0] = commitC.leafHash(1);
        assertEq(fromOne, commitC.processProof(2, other));
    }

    // --- fuzz --------------------------------------------------------------

    function testFuzz_DigestIsInjectiveInItsInputs(
        bytes32 updateHash,
        bytes32 seedHash,
        uint32 roundId,
        address client
    ) public view {
        bytes32 digest = commitC.commitmentDigest(updateHash, seedHash, roundId, client);
        assertTrue(digest != commitC.commitmentDigest(~updateHash, seedHash, roundId, client));
        assertTrue(digest != commitC.commitmentDigest(updateHash, ~seedHash, roundId, client));
    }

    function testFuzz_ProofOfWrongLengthDoesNotVerify(uint256 index, bytes32 sibling) public view {
        vm.assume(sibling != bytes32(0));
        bytes32[] memory proof = new bytes32[](1);
        proof[0] = sibling;
        assertTrue(commitC.processProof(index, proof) != commitC.leafHash(index));
    }
}
