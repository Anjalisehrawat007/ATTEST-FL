// SPDX-License-Identifier: MIT
pragma solidity 0.8.26;

/// @dev Payout routing. SettleC computes; SlashC custodies and pays.
interface ISlashC {
    function creditPayout(uint32 round, address client, uint256 amount) external;
    function openEscrow(uint32 round, address client, uint256 amount) external;
}

/// @title SettleC — integer settlement with the D5 cluster cap
/// @notice Implements docs/PLAN.md §6.2 with `pi(C)` fixed by the C1 resolution
///         of 2026-07-31 (definition D5):
///
///             nu_i  = rho_i * u_i
///             S     = sum_j nu_j
///             pi^_i = B * nu_i / S
///             pi(C) = B * nu_C / S            same denominator S      (A1)
///             T_C   = sum_{i in C} pi^_i
///             pi_i  = pi^_i                   if T_C <= pi(C)
///             pi_i  = pi^_i * pi(C) / T_C     otherwise
///
///         `nu_C = rho_C * u_C` is the *merged player's* score: `u_C` is the
///         leave-cluster-out utility and `rho_C` discounts redundancy against
///         outsiders only, because redundancy inside `C` ceases to exist once
///         its members are one entity.
/// @dev **Every division floors.** That is what makes budget balance exact
///      rather than approximate: `sum_i floor(B*nu_i/S) <= B` always.
///
///      **Nothing is clamped.** A posted value that violates the specification
///      reverts with a specific error; recovery behaviour is not invented.
///
///      This contract performs no machine learning and holds no value: integer
///      arithmetic and routing only (CLAUDE.md §3). `RegistryC` remains the
///      sole owner of bond state and is never called from here.
contract SettleC {
    /// @notice One round's complete posted score set.
    /// @dev Grouped into a struct rather than passed flat: nine calldata arrays
    ///      exhaust the EVM stack, and the grouping also makes it explicit that
    ///      `inputSetHash` commits to *all* of these fields together (A4).
    /// @param round Round being settled.
    /// @param clients Client addresses.
    /// @param u Leave-one-out utilities, fixed-point.
    /// @param rho Redundancy discounts, fixed-point.
    /// @param clusterIds Cluster assignment per client.
    /// @param flags Tier-2 detector verdicts per client.
    /// @param clusterIdList Distinct cluster ids, one entry per cluster.
    /// @param clusterNu Merged-player scores `nu_C`, aligned with the list.
    /// @param inputSetHash Scorer's commitment to the whole posted set.
    struct ScorePosting {
        uint32 round;
        address[] clients;
        int64[] u;
        int64[] rho;
        uint32[] clusterIds;
        bool[] flags;
        uint32[] clusterIdList;
        int64[] clusterNu;
        bytes32 inputSetHash;
    }

    /// @param clientCount Number of clients settled in the round.
    /// @param totalPaid Sum of final payouts.
    /// @param residual Value removed by cap enforcement. **Not redistributed
    ///        this round** (assumption A3); long-term disposition is outside
    ///        the specification.
    /// @param settled Whether the round has been settled.
    struct RoundSummary {
        uint32 clientCount;
        uint128 totalPaid;
        uint128 residual;
        bool settled;
    }

    /// @notice Fixed round budget `B`, constructor-configurable (C5).
    uint256 public immutable budget;

    /// @notice Upper bound on clients and clusters per round (C11).
    uint16 public immutable maxClients;

    address public immutable consortium;
    ISlashC public immutable slashC;

    /// @notice The single authorised scorer (C4).
    address public scorer;

    mapping(uint32 round => bytes32) private _inputSetHashes;
    mapping(uint32 round => RoundSummary) private _summaries;
    mapping(uint32 round => mapping(address client => uint256)) private _payouts;
    mapping(uint32 round => mapping(address client => uint256)) private _rawPayouts;
    /// @dev Stored as `cap + 1`, so a legitimately zero cap stays distinguishable
    ///      from "no cluster score posted".
    mapping(uint32 round => mapping(uint32 clusterId => uint256)) private _capsPlusOne;
    /// @dev Cluster membership, stored as `clusterId + 1` for the same reason.
    ///      Exposed so the ClusterCap invariant can be evaluated from public
    ///      state; without it the per-cluster sum is not reconstructible
    ///      on-chain and the invariant could only be asserted vacuously.
    mapping(uint32 round => mapping(address client => uint32)) private _clusterPlusOne;

    event ScorerSet(address indexed scorer);
    event ScoresPosted(uint32 indexed round, bytes32 inputSetHash, uint32 clientCount);
    event ClusterCapApplied(
        uint32 indexed round, uint32 indexed clusterId, uint256 uncapped, uint256 cap
    );
    event PayoutSettled(uint32 indexed round, address indexed client, uint256 amount, bool flagged);
    event Settled(uint32 indexed round, uint256 totalPaid, uint256 residual);

    error NotConsortium();
    error NotScorer();
    error ScorerAlreadySet();
    error ZeroAddress();
    error ZeroMaxClients();
    error LengthMismatch();
    error TooManyClients(uint16 limit);
    error AlreadySettled(uint32 round);
    error NegativeUtility(address client, int64 u);
    error NegativeRedundancy(address client, int64 rho);
    error NegativeClusterScore(uint32 clusterId, int64 nu);
    error ZeroDenominator();
    error DuplicateClient(address client);
    error DuplicateClusterScore(uint32 clusterId);
    error MissingClusterScore(uint32 clusterId);
    error EmptyClusterScore(uint32 clusterId);
    error ClusterIdOutOfRange(uint32 clusterId, uint16 limit);
    error SingletonScoreMismatch(uint32 clusterId, uint256 postedNu, uint256 memberNu);
    error Int64Overflow(uint256 value);
    error EmptySettlement();

    modifier onlyConsortium() {
        if (msg.sender != consortium) revert NotConsortium();
        _;
    }

    /// @param consortium_ Address permitted to set the scorer.
    /// @param slashC_ Payout custodian and escrow contract.
    /// @param budget_ Fixed round budget `B`.
    /// @param maxClients_ Per-round bound on clients and clusters.
    constructor(address consortium_, address slashC_, uint256 budget_, uint16 maxClients_) {
        if (consortium_ == address(0) || slashC_ == address(0)) revert ZeroAddress();
        if (maxClients_ == 0) revert ZeroMaxClients();
        consortium = consortium_;
        slashC = ISlashC(slashC_);
        budget = budget_;
        maxClients = maxClients_;
    }

    /// @notice Authorise the single scorer (C4). Settable once.
    function setScorer(address scorer_) external onlyConsortium {
        if (scorer_ == address(0)) revert ZeroAddress();
        if (scorer != address(0)) revert ScorerAlreadySet();
        scorer = scorer_;
        emit ScorerSet(scorer_);
    }

    /// @notice Post scores and settle one round in a single transaction.
    /// @dev Posting and settling are one call deliberately: a two-call design
    ///      would leave a window in which scores are recorded but payouts are
    ///      not, and the round's state would be ambiguous to any observer.
    /// @param p The round's complete posted score set.
    function postScoresAndSettle(ScorePosting calldata p) external {
        if (msg.sender != scorer) revert NotScorer();
        if (_summaries[p.round].settled) revert AlreadySettled(p.round);

        _checkShape(p);
        _inputSetHashes[p.round] = p.inputSetHash;
        emit ScoresPosted(p.round, p.inputSetHash, uint32(p.clients.length));

        uint256 denominator = _validateAndSum(p);
        _recordCaps(p, denominator);
        _settle(p, denominator);
    }

    /// @dev Array-shape and bound checks.
    function _checkShape(ScorePosting calldata p) private view {
        uint256 n = p.clients.length;
        if (n == 0) revert EmptySettlement();
        if (n != p.u.length || n != p.rho.length || n != p.clusterIds.length || n != p.flags.length)
        {
            revert LengthMismatch();
        }
        if (p.clusterIdList.length != p.clusterNu.length) revert LengthMismatch();
        if (n > maxClients || p.clusterIdList.length > maxClients) {
            revert TooManyClients(maxClients);
        }
    }

    /// @dev Validates every posted client value and returns `S`. Reverts rather
    ///      than clamping: a negative utility leaves the settlement rule
    ///      undefined, and silently zeroing it would redistribute another
    ///      client's payout.
    function _validateAndSum(ScorePosting calldata p) private view returns (uint256 denominator) {
        uint256 n = p.clients.length;
        for (uint256 i = 0; i < n; ++i) {
            if (p.u[i] < 0) revert NegativeUtility(p.clients[i], p.u[i]);
            if (p.rho[i] < 0) revert NegativeRedundancy(p.clients[i], p.rho[i]);
            if (p.clusterIds[i] >= maxClients) {
                revert ClusterIdOutOfRange(p.clusterIds[i], maxClients);
            }
            for (uint256 j = 0; j < i; ++j) {
                if (p.clients[j] == p.clients[i]) revert DuplicateClient(p.clients[i]);
            }
            denominator += uint256(uint64(p.u[i])) * uint256(uint64(p.rho[i]));
        }
        if (denominator == 0) revert ZeroDenominator();
    }

    /// @dev Computes and stores `pi(C) = B * nu_C / S` for every posted cluster.
    function _recordCaps(ScorePosting calldata p, uint256 denominator) private {
        uint256 m = p.clusterIdList.length;
        for (uint256 c = 0; c < m; ++c) {
            uint32 cid = p.clusterIdList[c];
            if (p.clusterNu[c] < 0) revert NegativeClusterScore(cid, p.clusterNu[c]);
            if (cid >= maxClients) revert ClusterIdOutOfRange(cid, maxClients);
            for (uint256 d = 0; d < c; ++d) {
                if (p.clusterIdList[d] == cid) revert DuplicateClusterScore(cid);
            }
            uint256 cap = budget * uint256(uint64(p.clusterNu[c])) / denominator;
            _checkInt64(cap);
            _capsPlusOne[p.round][cid] = cap + 1;
        }
    }

    /// @dev Two passes: raw payouts and cluster totals, then cap enforcement
    ///      and routing. Both bounded by `maxClients`, so neither loop is
    ///      unbounded (CLAUDE.md §9).
    function _settle(ScorePosting calldata p, uint256 denominator) private {
        uint256 n = p.clients.length;
        uint256[] memory raw = new uint256[](n);
        uint256[] memory totals = new uint256[](maxClients);
        uint256[] memory counts = new uint256[](maxClients);
        uint256[] memory memberNu = new uint256[](maxClients);
        uint256 rawTotal;

        for (uint256 i = 0; i < n; ++i) {
            uint32 cid = p.clusterIds[i];
            if (_capsPlusOne[p.round][cid] == 0) revert MissingClusterScore(cid);

            uint256 nu = uint256(uint64(p.u[i])) * uint256(uint64(p.rho[i]));
            uint256 payout = budget * nu / denominator;
            _checkInt64(payout);

            raw[i] = payout;
            rawTotal += payout;
            totals[cid] += payout;
            counts[cid] += 1;
            memberNu[cid] = nu; // only read when counts[cid] == 1
            _rawPayouts[p.round][p.clients[i]] = payout;
            _clusterPlusOne[p.round][p.clients[i]] = cid + 1;
        }

        _requireSingletonConsistency(p, counts, memberNu);
        _requireEveryClusterPopulated(p, totals);
        uint256 totalPaid = _routePayouts(p, raw, totals);

        _summaries[p.round] = RoundSummary({
            clientCount: uint32(n),
            totalPaid: uint128(totalPaid),
            residual: uint128(rawTotal - totalPaid),
            settled: true
        });
        emit Settled(p.round, totalPaid, rawTotal - totalPaid);
    }

    /// @dev Applies the cap and routes each payout to `SlashC`.
    function _routePayouts(ScorePosting calldata p, uint256[] memory raw, uint256[] memory totals)
        private
        returns (uint256 totalPaid)
    {
        for (uint256 i = 0; i < p.clients.length; ++i) {
            uint32 cid = p.clusterIds[i];
            uint256 cap = _capsPlusOne[p.round][cid] - 1;
            uint256 total = totals[cid];
            uint256 payout = raw[i];

            if (total > cap) {
                payout = payout * cap / total;
            }

            _payouts[p.round][p.clients[i]] = payout;
            totalPaid += payout;

            if (payout != 0) {
                if (p.flags[i]) {
                    slashC.openEscrow(p.round, p.clients[i], payout);
                } else {
                    slashC.creditPayout(p.round, p.clients[i], payout);
                }
            }
            emit PayoutSettled(p.round, p.clients[i], payout, p.flags[i]);
        }

        for (uint256 c = 0; c < p.clusterIdList.length; ++c) {
            uint32 cid = p.clusterIdList[c];
            uint256 cap = _capsPlusOne[p.round][cid] - 1;
            if (totals[cid] > cap) {
                emit ClusterCapApplied(p.round, cid, totals[cid], cap);
            }
        }
    }

    /// @dev For a cluster of one, definition D5 pins the merged score exactly:
    ///      the merged player *is* the player, so `u_C = u_i` and
    ///      `rho_C = rho_i`, hence `nu_C = nu_i`. A scorer posting anything else
    ///      has violated the specification, and the contract rejects it rather
    ///      than settling against an inconsistent set.
    ///
    ///      This is the only consistency relation checkable on-chain: for a
    ///      multi-member cluster `u_C` is a leave-cluster-out evaluation that
    ///      only the off-chain scorer can perform, which is the known limit of
    ///      D5 recorded in the C1 analysis.
    ///
    ///      Found by `invariant_SingletonClustersAreNeverCapped`, which capped a
    ///      singleton because nothing forced the posted `nu_C` to agree.
    function _requireSingletonConsistency(
        ScorePosting calldata p,
        uint256[] memory counts,
        uint256[] memory memberNu
    ) private pure {
        for (uint256 c = 0; c < p.clusterIdList.length; ++c) {
            uint32 cid = p.clusterIdList[c];
            if (counts[cid] != 1) continue;
            uint256 posted = uint256(uint64(p.clusterNu[c]));
            if (posted != memberNu[cid]) {
                revert SingletonScoreMismatch(cid, posted, memberNu[cid]);
            }
        }
    }

    /// @dev Every posted cluster must contain at least one client; a score for
    ///      an empty cluster would consume budget on behalf of nobody.
    function _requireEveryClusterPopulated(ScorePosting calldata p, uint256[] memory totals)
        private
        pure
    {
        for (uint256 c = 0; c < p.clusterIdList.length; ++c) {
            uint32 cid = p.clusterIdList[c];
            if (totals[cid] != 0) continue;
            bool populated = false;
            for (uint256 i = 0; i < p.clients.length; ++i) {
                if (p.clusterIds[i] == cid) {
                    populated = true;
                    break;
                }
            }
            if (!populated) revert EmptyClusterScore(cid);
        }
    }

    function _checkInt64(uint256 value) private pure {
        if (value > uint256(uint64(type(int64).max))) revert Int64Overflow(value);
    }

    /// @notice Final payout for a client in a round.
    function payoutOf(uint32 round, address client) external view returns (uint256) {
        return _payouts[round][client];
    }

    /// @notice Uncapped payout `pi^_i` for a client in a round.
    function rawPayoutOf(uint32 round, address client) external view returns (uint256) {
        return _rawPayouts[round][client];
    }

    /// @notice Cap `pi(C)` recorded for a cluster; 0 if none was posted.
    function capOf(uint32 round, uint32 clusterId) external view returns (uint256) {
        uint256 stored = _capsPlusOne[round][clusterId];
        return stored == 0 ? 0 : stored - 1;
    }

    /// @notice Whether a cluster score was posted for this round.
    function clusterPosted(uint32 round, uint32 clusterId) external view returns (bool) {
        return _capsPlusOne[round][clusterId] != 0;
    }

    /// @notice Cluster a client was settled under.
    /// @return clusterId The cluster id, meaningful only when `known` is true.
    /// @return known Whether the client was settled in this round at all.
    function clusterOf(uint32 round, address client)
        external
        view
        returns (uint32 clusterId, bool known)
    {
        uint32 stored = _clusterPlusOne[round][client];
        return stored == 0 ? (0, false) : (stored - 1, true);
    }

    /// @notice Round summary.
    function summaryOf(uint32 round) external view returns (RoundSummary memory) {
        return _summaries[round];
    }

    /// @notice The scorer's commitment to the scored set for a round.
    function inputSetHashOf(uint32 round) external view returns (bytes32) {
        return _inputSetHashes[round];
    }
}
