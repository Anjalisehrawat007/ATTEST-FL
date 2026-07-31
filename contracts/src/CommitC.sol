// SPDX-License-Identifier: MIT
pragma solidity 0.8.26;

/// @dev Minimal view of RegistryC; CommitC never mutates bond state.
interface IRegistry {
    function isRegistered(address client) external view returns (bool);
}

/// @title CommitC — commit, reveal, and the cryptographically attributable faults
/// @notice Holds no value and performs no machine learning. Integer comparison
///         and `keccak256` only (docs/PLAN.md §5).
/// @dev **The mempool is public** (CLAUDE.md §9). A commitment is a hash, so an
///      observer cannot recover or recognise an update before its reveal.
///
///      **Faults are recorded, not reverted.** A revert would leave no on-chain
///      evidence, and Tier-1 slashing depends on the evidence being public and
///      permanent. Only genuinely inadmissible input reverts.
contract CommitC {
    /// @notice Cryptographically attributable faults (docs/PLAN.md §2).
    enum Tier1Fault {
        None,
        CommitmentMismatch, // T1.1
        StaleRound, // T1.2
        DuplicateCommitment, // T1.3
        SizeMerkleInconsistent // T1.4
    }

    /// @param digest The protocol commitment `c_i`, exactly docs/PLAN.md §6.1.
    /// @param disputeDigest The extension commitment `d_i`, consulted only on
    ///        dispute. Stored separately so §6.1's semantics are untouched.
    /// @param merkleRoot Root over the client's sample indices (T1.4).
    /// @param declaredSize Sample count the client claims to hold.
    /// @param roundId Round the commitment is bound to.
    /// @param revealed Whether a matching reveal has been accepted.
    struct Commitment {
        bytes32 digest;
        bytes32 disputeDigest;
        bytes32 merkleRoot;
        uint64 declaredSize;
        uint32 roundId;
        bool revealed;
    }

    /// @notice Consortium CA; controls round advancement (decision C9).
    address public immutable consortium;

    /// @notice Identity registry. Read-only from here.
    IRegistry public immutable registry;

    /// @notice Upper bound on commitments per round (decision C11, configurable).
    uint16 public immutable maxClients;

    /// @notice Current round id.
    uint32 public currentRound;

    mapping(uint32 round => mapping(address client => Commitment)) private _commitments;
    mapping(uint32 round => uint16 count) private _commitCount;
    mapping(uint32 round => mapping(address client => Tier1Fault)) private _faults;

    event RoundAdvanced(uint32 indexed newRound);
    event Committed(uint32 indexed round, address indexed client, bytes32 digest);
    event Revealed(uint32 indexed round, address indexed client, bytes32 updateHash);
    event Tier1FaultDetected(uint32 indexed round, address indexed client, Tier1Fault fault);

    error NotConsortium();
    error NotRegistered();
    error TooManyClients(uint16 limit);
    error NotCommitted();
    error AlreadyRevealed();
    error ZeroAddress();
    error ZeroMaxClients();
    error EmptyMerkleRoot();
    error ZeroDeclaredSize();

    modifier onlyConsortium() {
        if (msg.sender != consortium) revert NotConsortium();
        _;
    }

    /// @param consortium_ Address permitted to advance rounds.
    /// @param registry_ Identity registry.
    /// @param maxClients_ Per-round commitment cap; bounds every loop.
    constructor(address consortium_, address registry_, uint16 maxClients_) {
        if (consortium_ == address(0) || registry_ == address(0)) revert ZeroAddress();
        if (maxClients_ == 0) revert ZeroMaxClients();
        consortium = consortium_;
        registry = IRegistry(registry_);
        maxClients = maxClients_;
    }

    /// @notice Advance to the next round.
    function advanceRound() external onlyConsortium {
        unchecked {
            // A uint32 round counter cannot realistically overflow; one round
            // per block for 4 billion blocks exceeds any deployment lifetime.
            currentRound += 1;
        }
        emit RoundAdvanced(currentRound);
    }

    /// @notice Submit a commitment for the current round.
    /// @dev Detects T1.2 (stale round) and T1.3 (duplicate). Both are recorded
    ///      as faults and the commitment is rejected, rather than reverting, so
    ///      the evidence persists on-chain for `SlashC`.
    /// @param roundId Round the client claims to commit for.
    /// @param digest The protocol commitment `c_i`.
    /// @param disputeDigest The dispute-extension commitment `d_i`.
    /// @param merkleRoot Root over the client's sample indices.
    /// @param declaredSize Claimed sample count.
    /// @return accepted Whether the commitment was stored.
    function submitCommit(
        uint32 roundId,
        bytes32 digest,
        bytes32 disputeDigest,
        bytes32 merkleRoot,
        uint64 declaredSize
    ) external returns (bool accepted) {
        if (!registry.isRegistered(msg.sender)) revert NotRegistered();
        if (merkleRoot == bytes32(0)) revert EmptyMerkleRoot();
        if (declaredSize == 0) revert ZeroDeclaredSize();

        uint32 round = currentRound;

        // T1.2 — the round id is bound inside `digest`; a mismatch here is a
        // replay of another round's commitment.
        if (roundId != round) {
            _recordFault(round, msg.sender, Tier1Fault.StaleRound);
            return false;
        }

        // T1.3 — mapping membership, O(1).
        if (_commitments[round][msg.sender].digest != bytes32(0)) {
            _recordFault(round, msg.sender, Tier1Fault.DuplicateCommitment);
            return false;
        }

        uint16 count = _commitCount[round];
        if (count >= maxClients) revert TooManyClients(maxClients);
        _commitCount[round] = count + 1;

        _commitments[round][msg.sender] = Commitment({
            digest: digest,
            disputeDigest: disputeDigest,
            merkleRoot: merkleRoot,
            declaredSize: declaredSize,
            roundId: round,
            revealed: false
        });

        emit Committed(round, msg.sender, digest);
        return true;
    }

    /// @notice Reveal against a prior commitment.
    /// @dev Recomputes `c_i` and compares (T1.1). A mismatch is *attributable*:
    ///      the client committed one thing and revealed another, and the proof
    ///      is public. Recorded rather than reverted, for the same reason.
    /// @param updateHash `H(Delta_i)`.
    /// @param seedHash `H(seed_i)`.
    /// @return matched Whether the reveal reproduced the commitment.
    function reveal(bytes32 updateHash, bytes32 seedHash) external returns (bool matched) {
        uint32 round = currentRound;
        Commitment storage commitment = _commitments[round][msg.sender];
        if (commitment.digest == bytes32(0)) revert NotCommitted();
        if (commitment.revealed) revert AlreadyRevealed();

        bytes32 recomputed = commitmentDigest(updateHash, seedHash, round, msg.sender);
        if (recomputed != commitment.digest) {
            _recordFault(round, msg.sender, Tier1Fault.CommitmentMismatch);
            return false;
        }

        commitment.revealed = true;
        emit Revealed(round, msg.sender, updateHash);
        return true;
    }

    /// @notice Recompute the protocol commitment `c_i`.
    /// @dev docs/PLAN.md §6.1, verbatim:
    ///      `c_i = keccak256(H(Delta_i) || H(seed_i) || t || pk_i)`.
    ///      Every operand is fixed-size, so `encodePacked` cannot produce the
    ///      ambiguity collisions it permits for dynamic types.
    function commitmentDigest(bytes32 updateHash, bytes32 seedHash, uint32 roundId, address client)
        public
        pure
        returns (bytes32)
    {
        return keccak256(abi.encodePacked(updateHash, seedHash, uint256(roundId), client));
    }

    /// @notice Recompute the dispute-extension commitment `d_i`.
    /// @dev An **addition** to §6.1, never a replacement. Consulted only when a
    ///      Tier-2 escrow is disputed; T1.1 and settlement use `c_i` alone.
    function disputeDigestOf(
        bytes32 checkpointHash,
        bytes32 seedHash,
        uint32 roundId,
        address client
    ) public pure returns (bytes32) {
        return keccak256(abi.encodePacked(checkpointHash, seedHash, uint256(roundId), client));
    }

    /// @notice Hash a sample index into a Merkle leaf.
    /// @dev Frozen convention (decision C6), matching `backend/protocol/merkle.py`:
    ///      the leaf is `keccak256` of the index as a 32-byte big-endian word.
    function leafHash(uint256 index) public pure returns (bytes32) {
        return keccak256(abi.encodePacked(index));
    }

    /// @notice Verify that a sample index is in a client's committed set (T1.4).
    /// @dev `O(log n)`. Internal nodes hash the **sorted** pair, so a proof
    ///      carries no direction bits. The off-chain builder promotes an odd
    ///      node unchanged rather than duplicating it — duplication admits
    ///      second-preimage forgeries on unbalanced trees.
    /// @param round Round the commitment belongs to.
    /// @param client The committing client.
    /// @param index Sample index claimed to be a member.
    /// @param proof Sibling hashes, leaf level upward.
    /// @return Whether the proof reconstructs the committed root.
    function verifyInclusion(uint32 round, address client, uint256 index, bytes32[] calldata proof)
        external
        view
        returns (bool)
    {
        bytes32 root = _commitments[round][client].merkleRoot;
        if (root == bytes32(0)) return false;
        return processProof(index, proof) == root;
    }

    /// @notice Fold a proof to its root, independent of any stored commitment.
    /// @param index Sample index.
    /// @param proof Sibling hashes, leaf level upward.
    /// @return node The reconstructed root.
    function processProof(uint256 index, bytes32[] calldata proof)
        public
        pure
        returns (bytes32 node)
    {
        node = leafHash(index);
        uint256 length = proof.length;
        for (uint256 i = 0; i < length;) {
            node = _hashPair(node, proof[i]);
            unchecked {
                // Bounded by calldata array length.
                ++i;
            }
        }
    }

    /// @notice Read a stored commitment.
    function commitmentOf(uint32 round, address client) external view returns (Commitment memory) {
        return _commitments[round][client];
    }

    /// @notice Recorded Tier-1 fault for a client-round, if any.
    function faultOf(uint32 round, address client) external view returns (Tier1Fault) {
        return _faults[round][client];
    }

    /// @notice Number of accepted commitments in a round.
    function commitCountOf(uint32 round) external view returns (uint16) {
        return _commitCount[round];
    }

    function _recordFault(uint32 round, address client, Tier1Fault fault) private {
        _faults[round][client] = fault;
        emit Tier1FaultDetected(round, client, fault);
    }

    function _hashPair(bytes32 a, bytes32 b) private pure returns (bytes32) {
        return a <= b ? keccak256(abi.encodePacked(a, b)) : keccak256(abi.encodePacked(b, a));
    }
}
