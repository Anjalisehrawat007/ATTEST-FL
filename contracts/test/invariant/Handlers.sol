// SPDX-License-Identifier: MIT
pragma solidity 0.8.26;

import {CommonBase} from "forge-std/Base.sol";
import {StdCheats} from "forge-std/StdCheats.sol";
import {StdUtils} from "forge-std/StdUtils.sol";
import {CommitC} from "../../src/CommitC.sol";
import {RegistryC} from "../../src/RegistryC.sol";
import {SlashC} from "../../src/SlashC.sol";

/// @title ProtocolHandler — bounded actor for the invariant suites
/// @notice Drives the protocol through legal and illegal sequences, absorbing
///         expected reverts so the fuzzer explores state rather than stalling.
/// @dev Every action is bounded to a small actor set, so runs stay dense enough
///      to reach deep states. The handler records the ground truth each
///      invariant checks against — notably {tier2BondReductions}, which must
///      remain zero for the paper's thesis to hold.
contract ProtocolHandler is CommonBase, StdCheats, StdUtils {
    RegistryC public immutable registry;
    CommitC public immutable commitC;
    SlashC public immutable slashC;

    address public immutable consortium;
    address public immutable settler;

    address[] public actors;

    /// @notice Bond total observed immediately before each Tier-2 action.
    uint256 public bondsBeforeTier2Action;

    /// @notice Times a Tier-2 action was observed to reduce total bonds.
    /// @dev **Must always be zero.** Any non-zero value falsifies N2's
    ///      mechanism as implemented.
    uint256 public tier2BondReductions;

    /// @notice Cumulative value confiscated through the registry.
    uint256 public totalSlashed;

    constructor(
        RegistryC registry_,
        CommitC commitC_,
        SlashC slashC_,
        address consortium_,
        address settler_,
        address[] memory actors_
    ) {
        registry = registry_;
        commitC = commitC_;
        slashC = slashC_;
        consortium = consortium_;
        settler = settler_;
        actors = actors_;
    }

    function _actor(uint256 seed) internal view returns (address) {
        return actors[bound(seed, 0, actors.length - 1)];
    }

    // --- registration and bonding -----------------------------------------

    function postBond(uint256 actorSeed, uint96 amount) external {
        address actor = _actor(actorSeed);
        amount = uint96(bound(amount, registry.minBond(), 20 ether));
        vm.deal(actor, amount);
        vm.prank(actor);
        try registry.postBond{value: amount}() {} catch {}
    }

    function deregister(uint256 actorSeed) external {
        address actor = _actor(actorSeed);
        vm.prank(actor);
        try registry.deregister() {} catch {}
    }

    function withdrawBond(uint256 actorSeed) external {
        address actor = _actor(actorSeed);
        vm.prank(actor);
        try registry.withdraw() {} catch {}
    }

    // --- commit / reveal ---------------------------------------------------

    function commit(uint256 actorSeed, bytes32 updateHash, bytes32 seedHash) external {
        address actor = _actor(actorSeed);
        uint32 round = commitC.currentRound();
        bytes32 digest = commitC.commitmentDigest(updateHash, seedHash, round, actor);
        bytes32 disputeDigest = commitC.disputeDigestOf(updateHash, seedHash, round, actor);
        vm.prank(actor);
        try commitC.submitCommit(round, digest, disputeDigest, keccak256("root"), 1) {} catch {}
    }

    /// @dev Deliberately reveals arbitrary values, so roughly every other call
    ///      produces a genuine T1.1 fault for the Tier-1 path to consume.
    function reveal(uint256 actorSeed, bytes32 updateHash, bytes32 seedHash) external {
        address actor = _actor(actorSeed);
        vm.prank(actor);
        try commitC.reveal(updateHash, seedHash) {} catch {}
    }

    function advanceRound() external {
        vm.prank(consortium);
        try commitC.advanceRound() {} catch {}
    }

    // --- Tier 1: the only bond-touching path -------------------------------

    function slashTier1(uint256 actorSeed, uint32 round) external {
        address actor = _actor(actorSeed);
        round = uint32(bound(round, 0, commitC.currentRound()));
        uint256 before = registry.totalBonds();
        try slashC.slashForTier1(round, actor) {
            totalSlashed += before - registry.totalBonds();
        } catch {}
    }

    // --- Tier 2: must never reduce a bond ----------------------------------

    function openEscrow(uint256 actorSeed, uint96 amount) external {
        address actor = _actor(actorSeed);
        amount = uint96(bound(amount, 1, 5 ether));
        uint32 round = commitC.currentRound();

        uint256 before = registry.totalBonds();
        vm.prank(settler);
        try slashC.openEscrow(round, actor, amount) {
            if (registry.totalBonds() < before) tier2BondReductions += 1;
        } catch {}
        bondsBeforeTier2Action = before;
    }

    function expireEscrow(uint256 actorSeed, uint32 round, uint32 later) external {
        address actor = _actor(actorSeed);
        round = uint32(bound(round, 0, commitC.currentRound()));
        later = uint32(bound(later, round, round + 1000));

        uint256 before = registry.totalBonds();
        try slashC.expireEscrow(round, actor, later) {
            if (registry.totalBonds() < before) tier2BondReductions += 1;
        } catch {}
    }

    function creditPayout(uint256 actorSeed, uint96 amount) external {
        address actor = _actor(actorSeed);
        amount = uint96(bound(amount, 1, 5 ether));

        uint256 before = registry.totalBonds();
        vm.prank(settler);
        try slashC.creditPayout(commitC.currentRound(), actor, amount) {
            if (registry.totalBonds() < before) tier2BondReductions += 1;
        } catch {}
    }

    function withdrawPayout(uint256 actorSeed) external {
        address actor = _actor(actorSeed);
        vm.prank(actor);
        try slashC.withdraw() {} catch {}
    }

    function actorCount() external view returns (uint256) {
        return actors.length;
    }

    function actorAt(uint256 index) external view returns (address) {
        return actors[index];
    }
}
