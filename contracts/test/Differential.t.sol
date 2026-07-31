// SPDX-License-Identifier: MIT
pragma solidity 0.8.26;

import {Test} from "forge-std/Test.sol";
import {stdJson} from "forge-std/StdJson.sol";
import {CommitC} from "../src/CommitC.sol";
import {RegistryC} from "../src/RegistryC.sol";

/// @title Differential tests: Solidity must reproduce Python bit-for-bit
/// @notice CLAUDE.md §3 requires a boundary test asserting the two
///         implementations agree on identical inputs. Python is the reference;
///         these vectors are the specification.
/// @dev Vectors are read from a committed JSON file rather than generated over
///      `vm.ffi` (decision C7). FFI would let any test run arbitrary host
///      commands and would tie CI to a live Python environment.
///
///      Regenerate with `python -m backend.protocol.golden`. A failure here
///      means the two implementations have diverged and settlement would drift
///      silently — the failure mode ADR-003 exists to prevent.
///
///      Vectors are stored as flat parallel arrays: forge-std resolves a JSON
///      path to exactly one value, so `[*]` wildcards over arrays-of-objects
///      are not usable.
contract DifferentialTest is Test {
    using stdJson for string;

    CommitC internal commitC;
    string internal vectors;

    function setUp() public {
        RegistryC registry = new RegistryC(address(0xC0), 1 ether);
        commitC = new CommitC(address(0xC0), address(registry), 64);
        vectors = vm.readFile("./test/golden/vectors.json");
    }

    // --- seed hashes -------------------------------------------------------

    /// @dev Python: `keccak256(seed.to_bytes(32, "big"))`.
    ///      Solidity: `keccak256(abi.encodePacked(uint256(seed)))`.
    function test_SeedHashesMatchPython() public view {
        uint256[] memory seeds = vectors.readUintArray(".seeds");
        bytes32[] memory hashes = vectors.readBytes32Array(".seedHashes");
        assertEq(seeds.length, hashes.length);
        assertGt(seeds.length, 0, "no seed vectors loaded");

        for (uint256 i = 0; i < seeds.length; ++i) {
            assertEq(keccak256(abi.encodePacked(seeds[i])), hashes[i], "seed hash diverged");
        }
    }

    // --- commitment digests ------------------------------------------------

    /// @dev The protocol commitment `c_i`, docs/PLAN.md §6.1 verbatim.
    function test_CommitmentDigestsMatchPython() public view {
        address[] memory clients = vectors.readAddressArray(".commitClients");
        uint256[] memory rounds = vectors.readUintArray(".commitRounds");
        bytes32[] memory updateHashes = vectors.readBytes32Array(".commitUpdateHashes");
        bytes32[] memory seedHashes = vectors.readBytes32Array(".commitSeedHashes");
        bytes32[] memory digests = vectors.readBytes32Array(".commitDigests");

        assertGt(clients.length, 0, "no commitment vectors loaded");
        assertEq(clients.length, digests.length);

        for (uint256 i = 0; i < clients.length; ++i) {
            assertEq(
                commitC.commitmentDigest(
                    updateHashes[i], seedHashes[i], uint32(rounds[i]), clients[i]
                ),
                digests[i],
                "commitment digest diverged"
            );
        }
    }

    /// @dev The dispute extension `d_i`, which must stay independent of `c_i`.
    function test_DisputeDigestsMatchPython() public view {
        address[] memory clients = vectors.readAddressArray(".commitClients");
        uint256[] memory rounds = vectors.readUintArray(".commitRounds");
        bytes32[] memory checkpoints = vectors.readBytes32Array(".commitCheckpointHashes");
        bytes32[] memory seedHashes = vectors.readBytes32Array(".commitSeedHashes");
        bytes32[] memory disputeDigests = vectors.readBytes32Array(".commitDisputeDigests");

        for (uint256 i = 0; i < clients.length; ++i) {
            assertEq(
                commitC.disputeDigestOf(
                    checkpoints[i], seedHashes[i], uint32(rounds[i]), clients[i]
                ),
                disputeDigests[i],
                "dispute digest diverged"
            );
        }
    }

    function test_ProtocolAndDisputeDigestsAreDistinct() public view {
        bytes32[] memory digests = vectors.readBytes32Array(".commitDigests");
        bytes32[] memory disputeDigests = vectors.readBytes32Array(".commitDisputeDigests");
        for (uint256 i = 0; i < digests.length; ++i) {
            assertTrue(digests[i] != disputeDigests[i], "digests collided");
        }
    }

    // --- Merkle ------------------------------------------------------------

    /// @dev Leaf convention frozen by decision C6.
    function test_LeafHashesMatchPython() public view {
        uint256[] memory indices = vectors.readUintArray(".leafIndices");
        bytes32[] memory hashes = vectors.readBytes32Array(".leafHashes");
        assertGt(indices.length, 0, "no leaf vectors loaded");

        for (uint256 i = 0; i < indices.length; ++i) {
            assertEq(commitC.leafHash(indices[i]), hashes[i], "leaf hash diverged");
        }
    }

    /// @dev Every proof generated by the Python builder must fold to the same
    ///      root under the Solidity verifier. This is what proves the two tree
    ///      conventions — sorted pairs, odd-node promotion — agree.
    function test_MerkleProofsMatchPython() public view {
        uint256[] memory targets = vectors.readUintArray(".merkleTargets");
        bytes32[] memory roots = vectors.readBytes32Array(".merkleRoots");
        assertGt(targets.length, 0, "no merkle vectors loaded");
        assertEq(targets.length, roots.length);

        for (uint256 i = 0; i < targets.length; ++i) {
            bytes32[] memory proof = _proofAt(i);
            assertEq(commitC.processProof(targets[i], proof), roots[i], "merkle proof diverged");
        }
    }

    /// @dev A proof must not verify against a foreign root.
    function test_MerkleProofsAreRootSpecific() public view {
        uint256[] memory targets = vectors.readUintArray(".merkleTargets");
        bytes32[] memory roots = vectors.readBytes32Array(".merkleRoots");

        for (uint256 i = 1; i < targets.length; ++i) {
            if (roots[i] == roots[i - 1]) continue;
            assertTrue(
                commitC.processProof(targets[i], _proofAt(i)) != roots[i - 1],
                "proof verified against a foreign root"
            );
        }
    }

    /// @dev Singleton trees carry an empty proof and the leaf is the root.
    function test_SingletonProofsAreEmpty() public view {
        uint256[] memory targets = vectors.readUintArray(".merkleTargets");
        bytes32[] memory roots = vectors.readBytes32Array(".merkleRoots");

        uint256 singletons;
        for (uint256 i = 0; i < targets.length; ++i) {
            if (_proofAt(i).length != 0) continue;
            assertEq(commitC.leafHash(targets[i]), roots[i], "singleton root mismatch");
            ++singletons;
        }
        assertGt(singletons, 0, "no singleton vector present");
    }

    function _proofAt(uint256 index) internal view returns (bytes32[] memory) {
        return vectors.readBytes32Array(string.concat(".merkleProofs[", vm.toString(index), "]"));
    }
}
