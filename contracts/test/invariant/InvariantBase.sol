// SPDX-License-Identifier: MIT
pragma solidity 0.8.26;

import {Test} from "forge-std/Test.sol";
import {CommitC} from "../../src/CommitC.sol";
import {RegistryC} from "../../src/RegistryC.sol";
import {SlashC} from "../../src/SlashC.sol";
import {ProtocolHandler} from "./Handlers.sol";

/// @title Shared deployment for the invariant suites
/// @dev The suites that depend on `SettleC` — BudgetBalance and ClusterCap
///      (docs/PLAN.md §10) — are **not** present: `SettleC` is blocked by C1,
///      because §6.2 never defines `pi(C)`. They arrive with it.
abstract contract InvariantBase is Test {
    RegistryC internal registry;
    CommitC internal commitC;
    SlashC internal slashC;
    ProtocolHandler internal handler;

    address internal constant CONSORTIUM = address(0xC0);
    address internal constant SETTLER = address(0x5E);

    uint256 internal constant MIN_BOND = 1 ether;
    uint16 internal constant MAX_CLIENTS = 32;
    uint32 internal constant WINDOW = 3;
    uint256 internal constant SIGMA_PPM = 100_000;
    uint256 internal constant CHALLENGE_BOND = 0.1 ether;
    uint256 internal constant ACTOR_COUNT = 5;

    function setUp() public virtual {
        registry = new RegistryC(CONSORTIUM, MIN_BOND);
        commitC = new CommitC(CONSORTIUM, address(registry), MAX_CLIENTS);
        slashC = new SlashC(
            address(registry), address(commitC), CONSORTIUM, WINDOW, SIGMA_PPM, CHALLENGE_BOND
        );

        vm.startPrank(CONSORTIUM);
        registry.setSlasher(address(slashC));
        slashC.setSettler(SETTLER);
        vm.stopPrank();

        address[] memory actors = new address[](ACTOR_COUNT);
        for (uint256 i = 0; i < ACTOR_COUNT; ++i) {
            actors[i] = address(uint160(0x1000 + i));
            vm.prank(CONSORTIUM);
            registry.register(actors[i]);
            vm.deal(actors[i], 100 ether);
        }

        vm.deal(CONSORTIUM, 10_000 ether);
        vm.prank(CONSORTIUM);
        slashC.fund{value: 1000 ether}();

        handler = new ProtocolHandler(registry, commitC, slashC, CONSORTIUM, SETTLER, actors);
        targetContract(address(handler));
    }
}
