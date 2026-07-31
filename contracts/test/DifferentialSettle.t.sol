// SPDX-License-Identifier: MIT
pragma solidity 0.8.26;

import {Test} from "forge-std/Test.sol";
import {stdJson} from "forge-std/StdJson.sol";
import {CommitC} from "../src/CommitC.sol";
import {RegistryC} from "../src/RegistryC.sol";
import {SettleC} from "../src/SettleC.sol";
import {SlashC} from "../src/SlashC.sol";

/// @title Differential: Python is the settlement oracle
/// @notice CLAUDE.md §3 requires Python and Solidity to agree **bit-for-bit**
///         on identical inputs. `backend.protocol.state_machine` computes the
///         D5 settlement; these vectors are its output, and Solidity must
///         reproduce every raw payout, every cap and every final payout
///         exactly.
/// @dev A divergence here is the silent settlement drift ADR-003 exists to
///      prevent: it would not raise an error, it would just change who gets
///      paid. Regenerate with `python -m backend.protocol.golden`.
contract DifferentialSettleTest is Test {
    using stdJson for string;

    RegistryC internal registry;
    CommitC internal commitC;
    SlashC internal slashC;

    address internal constant CONSORTIUM = address(0xC0);
    address internal constant SCORER = address(0x5C);
    uint256 internal constant MIN_BOND = 1 ether;
    uint16 internal constant MAX_CLIENTS = 32;

    string internal vectors;
    address[] internal clients;

    function setUp() public {
        registry = new RegistryC(CONSORTIUM, MIN_BOND);
        commitC = new CommitC(CONSORTIUM, address(registry), MAX_CLIENTS);
        slashC = new SlashC(address(registry), address(commitC), CONSORTIUM, 3, 100_000, 0);

        vm.prank(CONSORTIUM);
        registry.setSlasher(address(slashC));

        for (uint160 i = 1; i <= 12; ++i) {
            address client = address(0x3000 + i);
            clients.push(client);
            vm.deal(client, 10 ether);
            vm.prank(CONSORTIUM);
            registry.register(client);
            vm.prank(client);
            registry.postBond{value: MIN_BOND}();
        }

        vm.deal(CONSORTIUM, 10_000 ether);
        vectors = vm.readFile("./test/golden/vectors.json");
    }

    function _uintArray(string memory key, uint256 index) internal view returns (uint256[] memory) {
        return vectors.readUintArray(string.concat(key, "[", vm.toString(index), "]"));
    }

    function _toInt64(uint256[] memory values) internal pure returns (int64[] memory out) {
        out = new int64[](values.length);
        for (uint256 i = 0; i < values.length; ++i) {
            out[i] = int64(uint64(values[i]));
        }
    }

    function _toUint32(uint256[] memory values) internal pure returns (uint32[] memory out) {
        out = new uint32[](values.length);
        for (uint256 i = 0; i < values.length; ++i) {
            out[i] = uint32(values[i]);
        }
    }

    function test_SettlementMatchesPythonBitForBit() public {
        uint256 scenarios = vectors.readUint(".settleCount");
        assertGt(scenarios, 0, "no settlement vectors loaded");

        for (uint256 s = 0; s < scenarios; ++s) {
            _checkScenario(s);
        }
    }

    /// @dev One scenario's inputs and Python's expected outputs.
    struct Scenario {
        uint256 budget;
        uint256[] u;
        uint256[] rho;
        uint256[] cids;
        uint256[] clusterList;
        uint256[] clusterNu;
        uint256[] expectedRaw;
        uint256[] expectedCaps;
        uint256[] expectedPayouts;
    }

    function _load(uint256 s) internal view returns (Scenario memory sc) {
        sc.budget = vectors.readUintArray(".settleBudgets")[s];
        sc.u = _uintArray(".settleU", s);
        sc.rho = _uintArray(".settleRho", s);
        sc.cids = _uintArray(".settleClusterIds", s);
        sc.clusterList = _uintArray(".settleClusterIdList", s);
        sc.clusterNu = _uintArray(".settleClusterNu", s);
        sc.expectedRaw = _uintArray(".settleRaw", s);
        sc.expectedCaps = _uintArray(".settleCaps", s);
        sc.expectedPayouts = _uintArray(".settlePayouts", s);
    }

    /// @dev A fresh stack per scenario: budgets differ, and escrow state from
    ///      an earlier scenario must not leak into a later one.
    function _run(Scenario memory sc, uint256 salt) internal returns (SettleC settleC) {
        SlashC slash = new SlashC(address(registry), address(commitC), CONSORTIUM, 3, 100_000, 0);
        settleC = new SettleC(CONSORTIUM, address(slash), sc.budget, MAX_CLIENTS);

        vm.startPrank(CONSORTIUM);
        slash.setSettler(address(settleC));
        settleC.setScorer(SCORER);
        slash.fund{value: 1000 ether}();
        vm.stopPrank();

        address[] memory who = new address[](sc.u.length);
        for (uint256 i = 0; i < sc.u.length; ++i) {
            who[i] = clients[i];
        }

        vm.prank(SCORER);
        settleC.postScoresAndSettle(
            SettleC.ScorePosting({
                round: 0,
                clients: who,
                u: _toInt64(sc.u),
                rho: _toInt64(sc.rho),
                clusterIds: _toUint32(sc.cids),
                flags: new bool[](sc.u.length),
                clusterIdList: _toUint32(sc.clusterList),
                clusterNu: _toInt64(sc.clusterNu),
                inputSetHash: keccak256(abi.encodePacked(salt))
            })
        );
    }

    function _checkScenario(uint256 s) internal {
        Scenario memory sc = _load(s);
        SettleC settleC = _run(sc, s);

        for (uint256 i = 0; i < sc.u.length; ++i) {
            assertEq(
                settleC.rawPayoutOf(0, clients[i]),
                sc.expectedRaw[i],
                "raw payout diverged from Python"
            );
            assertEq(
                settleC.payoutOf(0, clients[i]),
                sc.expectedPayouts[i],
                "final payout diverged from Python"
            );
        }
        for (uint256 c = 0; c < sc.clusterList.length; ++c) {
            assertEq(
                settleC.capOf(0, uint32(sc.clusterList[c])),
                sc.expectedCaps[c],
                "cluster cap diverged from Python"
            );
        }
    }

    /// @dev The vectors themselves must exercise both sides of the cap,
    ///      otherwise the differential suite proves only that the uncapped path
    ///      agrees.
    function test_VectorsCoverBothBindingAndNonBindingCaps() public view {
        uint256 scenarios = vectors.readUint(".settleCount");
        uint256 binding;
        uint256 nonBinding;

        for (uint256 s = 0; s < scenarios; ++s) {
            uint256[] memory raw = _uintArray(".settleRaw", s);
            uint256[] memory payouts = _uintArray(".settlePayouts", s);
            bool capped = false;
            for (uint256 i = 0; i < raw.length; ++i) {
                if (payouts[i] < raw[i]) capped = true;
            }
            if (capped) ++binding;
            else ++nonBinding;
        }

        assertGt(binding, 0, "no vector exercises a binding cap");
        assertGt(nonBinding, 0, "no vector exercises a non-binding cap");
    }

    /// @dev Python's own output must satisfy the invariants, or the oracle is
    ///      wrong and Solidity agreeing with it proves nothing.
    function test_PythonVectorsSatisfyTheInvariants() public view {
        uint256 scenarios = vectors.readUint(".settleCount");
        uint256[] memory budgets = vectors.readUintArray(".settleBudgets");

        for (uint256 s = 0; s < scenarios; ++s) {
            uint256[] memory raw = _uintArray(".settleRaw", s);
            uint256[] memory payouts = _uintArray(".settlePayouts", s);
            uint256[] memory cids = _uintArray(".settleClusterIds", s);
            uint256[] memory clusterList = _uintArray(".settleClusterIdList", s);
            uint256[] memory caps = _uintArray(".settleCaps", s);

            uint256 total;
            for (uint256 i = 0; i < payouts.length; ++i) {
                total += payouts[i];
                assertLe(payouts[i], raw[i], "python: payout exceeded raw");
            }
            assertLe(total, budgets[s], "python: budget balance violated");

            for (uint256 c = 0; c < clusterList.length; ++c) {
                uint256 members;
                for (uint256 i = 0; i < payouts.length; ++i) {
                    if (cids[i] == clusterList[c]) members += payouts[i];
                }
                assertLe(members, caps[c], "python: cluster cap violated");
            }
        }
    }
}
