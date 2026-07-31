// SPDX-License-Identifier: MIT
pragma solidity 0.8.26;

import {Test} from "forge-std/Test.sol";
import {CommonBase} from "forge-std/Base.sol";
import {StdCheats} from "forge-std/StdCheats.sol";
import {StdUtils} from "forge-std/StdUtils.sol";
import {CommitC} from "../../src/CommitC.sol";
import {RegistryC} from "../../src/RegistryC.sol";
import {SettleC} from "../../src/SettleC.sol";
import {SlashC} from "../../src/SlashC.sol";

/// @title SettlementHandler — bounded actor driving SettleC under fuzzing
/// @dev **The handler deliberately posts score sets that violate submodularity.**
///      Under a consistent scorer the D5 cap is provably non-binding (C1
///      analysis §2.2), so a handler restricted to consistent inputs would make
///      the ClusterCap invariant vacuous — it would exercise the scaling code
///      and nothing else. Adversarial and noisy `nu_C` values are what give the
///      invariant something to constrain.
contract SettlementHandler is CommonBase, StdCheats, StdUtils {
    RegistryC public immutable registry;
    SettleC public immutable settleC;
    SlashC public immutable slashC;
    address public immutable scorer;

    address[] public actors;

    /// @notice Rounds settled so far.
    uint32 public roundsSettled;

    /// @notice Times a settlement was observed to reduce total bonds.
    /// @dev **Must always be zero.** SettleC has no path to a bond.
    uint256 public settlementBondReductions;

    /// @notice Times a capped payout was observed to exceed its raw value.
    /// @dev **Must always be zero** — assumption A3, no in-round redistribution.
    uint256 public payoutIncreases;

    constructor(
        RegistryC registry_,
        SettleC settleC_,
        SlashC slashC_,
        address scorer_,
        address[] memory actors_
    ) {
        registry = registry_;
        settleC = settleC_;
        slashC = slashC_;
        scorer = scorer_;
        actors = actors_;
    }

    /// @notice Settle a round with fuzzer-chosen scores and cluster structure.
    function settleRound(
        uint256 clientSeed,
        uint256 scoreSeed,
        uint256 clusterSeed,
        uint256 capSeed,
        bool flagged
    ) external {
        SettleC.ScorePosting memory p = _build(clientSeed, scoreSeed, clusterSeed, capSeed, flagged);
        if (p.clients.length == 0) return; // zero denominator is rejected by design

        uint256 bondsBefore = registry.totalBonds();
        vm.prank(scorer);
        try settleC.postScoresAndSettle(p) {
            _observe(p, bondsBefore);
        } catch {}
    }

    /// @dev Builds a posting. Returns an empty client list when the draw would
    ///      produce a zero denominator, which settlement rejects by design.
    function _build(
        uint256 clientSeed,
        uint256 scoreSeed,
        uint256 clusterSeed,
        uint256 capSeed,
        bool flagged
    ) private view returns (SettleC.ScorePosting memory p) {
        uint256 n = bound(clientSeed, 1, actors.length);
        // Cluster count between 1 and n, so both all-singletons and
        // everyone-in-one-cluster are reachable.
        uint32 clusterCount = uint32(bound(clusterSeed, 1, n));

        p.round = roundsSettled;
        p.clients = new address[](n);
        p.u = new int64[](n);
        p.rho = new int64[](n);
        p.clusterIds = new uint32[](n);
        p.flags = new bool[](n);
        p.inputSetHash = keccak256(abi.encode(p.round, scoreSeed));

        uint256 nonZero;
        for (uint256 i = 0; i < n; ++i) {
            p.clients[i] = actors[i];
            p.u[i] =
                int64(uint64(bound(uint256(keccak256(abi.encode(scoreSeed, i))), 0, 5_000_000)));
            p.rho[i] = int64(
                uint64(bound(uint256(keccak256(abi.encode(scoreSeed, i, "r"))), 1, 1_000_000))
            );
            p.clusterIds[i] = uint32(i) % clusterCount;
            p.flags[i] = flagged;
            if (p.u[i] > 0) ++nonZero;
        }
        if (nonZero == 0) {
            p.clients = new address[](0);
            return p;
        }

        p.clusterIdList = new uint32[](clusterCount);
        p.clusterNu = new int64[](clusterCount);
        for (uint256 c = 0; c < clusterCount; ++c) {
            p.clusterIdList[c] = uint32(c);

            // A singleton's merged score is pinned by D5 to the member's own
            // score, and SettleC now enforces that. Post it correctly so the
            // fuzzer explores settlement rather than bouncing off the check.
            (uint256 members, int64 soleNu) = _clusterShape(p, uint32(c));
            if (members == 1) {
                p.clusterNu[c] = soleNu;
                continue;
            }

            // Multi-member clusters stay deliberately unconstrained: the cap
            // may sit far below or far above the members' combined score, which
            // is what keeps the ClusterCap invariant non-vacuous.
            p.clusterNu[c] = int64(
                uint64(bound(uint256(keccak256(abi.encode(capSeed, c))), 0, 6_000_000_000_000))
            );
        }
    }

    /// @dev Member count for a cluster, and the sole member's `nu` when there
    ///      is exactly one.
    function _clusterShape(SettleC.ScorePosting memory p, uint32 cid)
        private
        pure
        returns (uint256 members, int64 soleNu)
    {
        for (uint256 i = 0; i < p.clients.length; ++i) {
            if (p.clusterIds[i] != cid) continue;
            ++members;
            soleNu = int64(uint64(uint256(uint64(p.u[i])) * uint256(uint64(p.rho[i]))));
        }
    }

    /// @dev Records the two properties the invariants read.
    function _observe(SettleC.ScorePosting memory p, uint256 bondsBefore) private {
        if (registry.totalBonds() < bondsBefore) ++settlementBondReductions;
        for (uint256 i = 0; i < p.clients.length; ++i) {
            if (
                settleC.payoutOf(p.round, p.clients[i]) > settleC.rawPayoutOf(p.round, p.clients[i])
            ) {
                ++payoutIncreases;
            }
        }
        roundsSettled = p.round + 1;
    }

    function withdrawPayout(uint256 actorSeed) external {
        address actor = actors[bound(actorSeed, 0, actors.length - 1)];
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

/// @title Shared deployment for the settlement invariant suites
abstract contract SettlementBase is Test {
    RegistryC internal registry;
    CommitC internal commitC;
    SlashC internal slashC;
    SettleC internal settleC;
    SettlementHandler internal handler;

    address internal constant CONSORTIUM = address(0xC0);
    address internal constant SCORER = address(0x5C);

    uint256 internal constant MIN_BOND = 1 ether;
    uint256 internal constant BUDGET = 1_000_000_000;
    uint16 internal constant MAX_CLIENTS = 16;
    uint256 internal constant ACTOR_COUNT = 6;

    function setUp() public virtual {
        registry = new RegistryC(CONSORTIUM, MIN_BOND);
        commitC = new CommitC(CONSORTIUM, address(registry), MAX_CLIENTS);
        slashC = new SlashC(address(registry), address(commitC), CONSORTIUM, 3, 100_000, 0);
        settleC = new SettleC(CONSORTIUM, address(slashC), BUDGET, MAX_CLIENTS);

        vm.startPrank(CONSORTIUM);
        registry.setSlasher(address(slashC));
        slashC.setSettler(address(settleC));
        settleC.setScorer(SCORER);
        vm.stopPrank();

        address[] memory actors = new address[](ACTOR_COUNT);
        for (uint256 i = 0; i < ACTOR_COUNT; ++i) {
            actors[i] = address(uint160(0x4000 + i));
            vm.deal(actors[i], 100 ether);
            vm.prank(CONSORTIUM);
            registry.register(actors[i]);
            vm.prank(actors[i]);
            registry.postBond{value: MIN_BOND}();
        }

        vm.deal(CONSORTIUM, 100_000 ether);
        vm.prank(CONSORTIUM);
        slashC.fund{value: 10_000 ether}();

        handler = new SettlementHandler(registry, settleC, slashC, SCORER, actors);
        targetContract(address(handler));
    }

    function _totalPayouts(uint32 round) internal view returns (uint256 total) {
        uint256 count = handler.actorCount();
        for (uint256 i = 0; i < count; ++i) {
            total += settleC.payoutOf(round, handler.actorAt(i));
        }
    }
}
