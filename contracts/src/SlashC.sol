// SPDX-License-Identifier: MIT
pragma solidity 0.8.26;

import {ReentrancyGuard} from "@openzeppelin/contracts/utils/ReentrancyGuard.sol";

/// @dev Bond custody lives in RegistryC. This contract never writes balances;
///      it may only request a reduction through {IRegistryC-slash}.
interface IRegistryC {
    enum SlashReason {
        Tier1Fault,
        LostDispute
    }

    function bondOf(address client) external view returns (uint256);
    function slash(address client, uint256 amount, SlashReason reason) external returns (uint256);
    function encumber(address client) external;
    function release(address client) external;
}

/// @dev Read-only view of the commitment record; the Tier-1 evidence and the
///      dispute commitment both live there.
interface ICommitC {
    enum Tier1Fault {
        None,
        CommitmentMismatch,
        StaleRound,
        DuplicateCommitment,
        SizeMerkleInconsistent
    }

    struct Commitment {
        bytes32 digest;
        bytes32 disputeDigest;
        bytes32 merkleRoot;
        uint64 declaredSize;
        uint32 roundId;
        bool revealed;
    }

    function faultOf(uint32 round, address client) external view returns (Tier1Fault);
    function commitmentOf(uint32 round, address client) external view returns (Commitment memory);
    function disputeDigestOf(
        bytes32 checkpointHash,
        bytes32 seedHash,
        uint32 roundId,
        address client
    ) external pure returns (bytes32);
}

/// @title SlashC — the attributability partition, on-chain
/// @notice **This is the contract the paper's thesis lives or dies in.**
///
///         A **Tier-1** fault is provable from public data and slashes the bond.
///         A **Tier-2** flag is a statistical inference: it moves the round's
///         *payout* to escrow and **never touches the bond**. Failing to
///         dispute within `W` rounds forfeits that payout to the pool —
///         redistributed, never burned, never taken from the bond.
///
///         That bounded loss `L = c*W` in place of `L = sigma*b` is the
///         mechanical reason individual rationality is restored
///         (docs/PLAN.md §2, N2).
/// @dev The guarantee is structural, not documentary. Only two functions ever
///      reach {IRegistryC-slash}: {slashForTier1}, which requires an on-chain
///      fault recorded by `CommitC`, and {resolveDispute} on a *mismatch*,
///      which is attributable by recomputation (ADR-002). {openEscrow} and
///      {expireEscrow} contain no call to the registry's slash path at all.
///
///      Tier-1 slashing is **permissionless**: the evidence is already public
///      in `CommitC`, so anyone may trigger the consequence. Nobody needs to be
///      trusted to report a fault they can already prove.
contract SlashC is ReentrancyGuard {
    /// @notice Lifecycle of one client's settlement in one round.
    enum State {
        None,
        Escrowed,
        Disputed,
        Paid,
        Slashed,
        Forfeited
    }

    /// @param amount Escrowed payout, in wei.
    /// @param openedRound Round in which escrow began.
    /// @param state Current settlement state.
    /// @param disputeOpened Whether a dispute has ever been opened.
    struct Escrow {
        uint128 amount;
        uint32 openedRound;
        State state;
        bool disputeOpened;
    }

    /// @notice Parts per million, the fixed-point unit for fractions.
    uint256 public constant PPM = 1_000_000;

    IRegistryC public immutable registry;
    ICommitC public immutable commitC;
    address public immutable consortium;

    /// @notice Escrow window `W`, in rounds.
    uint32 public immutable escrowWindow;

    /// @notice Slash fraction `sigma`, in parts per million.
    uint256 public immutable slashFractionPpm;

    /// @notice Challenge bond a disputant must post, forfeited on loss.
    uint256 public immutable challengeBond;

    /// @notice Contract permitted to open escrows and credit payouts (`SettleC`).
    address public settler;

    /// @notice Forfeited payouts awaiting redistribution. Never burned.
    uint256 public pool;

    /// @notice Total currently held in escrow.
    uint256 public escrowedTotal;

    /// @notice Total credited to clients and awaiting withdrawal.
    uint256 public pendingTotal;

    mapping(uint32 round => mapping(address client => Escrow)) private _escrows;
    mapping(uint32 round => mapping(address client => bool)) private _tier1Slashed;
    mapping(address client => uint256 amount) private _pendingWithdrawals;
    mapping(uint32 round => mapping(address client => uint256 amount)) private _challengeBonds;

    event SettlerSet(address indexed settler);
    event Funded(address indexed from, uint256 amount);
    event PayoutCredited(uint32 indexed round, address indexed client, uint256 amount);
    event EscrowOpened(uint32 indexed round, address indexed client, uint256 amount);
    event Tier1Slashed(
        uint32 indexed round, address indexed client, uint256 amount, ICommitC.Tier1Fault fault
    );
    event DisputeOpened(uint32 indexed round, address indexed client, uint256 challengeBond);
    event DisputeResolved(uint32 indexed round, address indexed client, bool matched);
    event EscrowForfeited(uint32 indexed round, address indexed client, uint256 amount);
    event Withdrawn(address indexed client, uint256 amount);

    error NotConsortium();
    error NotSettler();
    error NotClient();
    error SettlerAlreadySet();
    error ZeroAddress();
    error ZeroAmount();
    error InvalidSlashFraction(uint256 provided);
    error NoTier1Fault();
    error AlreadySlashedForRound();
    error EscrowAlreadyOpen();
    error NoEscrow();
    error IllegalTransition(State current);
    error DisputeAlreadyOpened();
    error EscrowWindowExpired(uint32 elapsed, uint32 window);
    error EscrowWindowActive(uint32 elapsed, uint32 window);
    error IncorrectChallengeBond(uint256 provided, uint256 required);
    error NothingToWithdraw();
    error TransferFailed();
    error InsufficientFunding(uint256 available, uint256 required);
    error AmountTooLarge();

    modifier onlyConsortium() {
        if (msg.sender != consortium) revert NotConsortium();
        _;
    }

    modifier onlySettler() {
        if (msg.sender != settler) revert NotSettler();
        _;
    }

    /// @param registry_ Bond custodian.
    /// @param commitC_ Commitment record supplying Tier-1 evidence.
    /// @param consortium_ Address permitted to fund and to set the settler.
    /// @param escrowWindow_ `W`, in rounds.
    /// @param slashFractionPpm_ `sigma`, in ppm.
    /// @param challengeBond_ Challenge bond required to open a dispute.
    constructor(
        address registry_,
        address commitC_,
        address consortium_,
        uint32 escrowWindow_,
        uint256 slashFractionPpm_,
        uint256 challengeBond_
    ) {
        if (registry_ == address(0) || commitC_ == address(0) || consortium_ == address(0)) {
            revert ZeroAddress();
        }
        if (slashFractionPpm_ > PPM) revert InvalidSlashFraction(slashFractionPpm_);
        registry = IRegistryC(registry_);
        commitC = ICommitC(commitC_);
        consortium = consortium_;
        escrowWindow = escrowWindow_;
        slashFractionPpm = slashFractionPpm_;
        challengeBond = challengeBond_;
    }

    /// @notice Authorise the contract permitted to open escrows and credit payouts.
    /// @dev Settable once; without upgradeability (C12) this is the only moment
    ///      the trust relationship is established.
    function setSettler(address settler_) external onlyConsortium {
        if (settler_ == address(0)) revert ZeroAddress();
        if (settler != address(0)) revert SettlerAlreadySet();
        settler = settler_;
        emit SettlerSet(settler_);
    }

    /// @notice Fund the round budget from which payouts are drawn.
    function fund() external payable {
        if (msg.value == 0) revert ZeroAmount();
        emit Funded(msg.sender, msg.value);
    }

    // -------------------------------------------------------------------------
    // Tier 1 — attributable, deterministic, bond-touching
    // -------------------------------------------------------------------------

    /// @notice Slash a client for a Tier-1 fault already recorded on-chain.
    /// @dev Permissionless by design: `CommitC` holds the evidence publicly, so
    ///      no privileged reporter is required. The confiscation is
    ///      `sigma * b`, read from the registry at slash time.
    /// @param round Round the fault belongs to.
    /// @param client The faulting client.
    /// @return confiscated Amount taken from the bond.
    function slashForTier1(uint32 round, address client)
        external
        nonReentrant
        returns (uint256 confiscated)
    {
        ICommitC.Tier1Fault fault = commitC.faultOf(round, client);
        if (fault == ICommitC.Tier1Fault.None) revert NoTier1Fault();
        if (_tier1Slashed[round][client]) revert AlreadySlashedForRound();

        _tier1Slashed[round][client] = true;

        uint256 amount = (registry.bondOf(client) * slashFractionPpm) / PPM;
        confiscated = registry.slash(client, amount, IRegistryC.SlashReason.Tier1Fault);

        emit Tier1Slashed(round, client, confiscated, fault);
    }

    // -------------------------------------------------------------------------
    // Tier 2 — inferred, escrow only, bond untouched
    // -------------------------------------------------------------------------

    /// @notice Credit an unflagged client's payout directly.
    /// @dev No escrow, no encumbrance; the client may withdraw immediately.
    function creditPayout(uint32 round, address client, uint256 amount) external onlySettler {
        if (amount == 0) revert ZeroAmount();
        _requireFunded(amount);

        _pendingWithdrawals[client] += amount;
        pendingTotal += amount;

        emit PayoutCredited(round, client, amount);
    }

    /// @notice Route a flagged client's payout to a time-locked escrow.
    /// @dev **Takes no path to the bond.** There is deliberately no registry
    ///      slash call in this function; a statistical flag cannot reduce a
    ///      bond even by mistake. The client is *encumbered*, which blocks
    ///      deregistration (C10) without touching value.
    function openEscrow(uint32 round, address client, uint256 amount) external onlySettler {
        if (amount == 0) revert ZeroAmount();
        if (amount > type(uint128).max) revert AmountTooLarge();
        if (_escrows[round][client].state != State.None) revert EscrowAlreadyOpen();
        _requireFunded(amount);

        _escrows[round][client] = Escrow({
            amount: uint128(amount), openedRound: round, state: State.Escrowed, disputeOpened: false
        });
        escrowedTotal += amount;
        registry.encumber(client);

        emit EscrowOpened(round, client, amount);
    }

    /// @notice Open a recomputation dispute against one's own escrow.
    /// @dev The challenge bond deters the griefing vector named in
    ///      docs/PLAN.md §11: mass frivolous disputes. It is refunded on a win
    ///      and forfeited to the pool on a loss.
    /// @param round Round of the escrow being disputed.
    /// @param currentRound Round at which the dispute is opened.
    function openDispute(uint32 round, uint32 currentRound) external payable {
        Escrow storage escrow = _escrows[round][msg.sender];
        if (escrow.state == State.None) revert NoEscrow();
        if (escrow.state != State.Escrowed) revert IllegalTransition(escrow.state);
        if (escrow.disputeOpened) revert DisputeAlreadyOpened();
        if (msg.value != challengeBond) {
            revert IncorrectChallengeBond(msg.value, challengeBond);
        }

        uint32 elapsed = currentRound - escrow.openedRound;
        if (elapsed > escrowWindow) revert EscrowWindowExpired(elapsed, escrowWindow);

        escrow.disputeOpened = true;
        escrow.state = State.Disputed;
        _challengeBonds[round][msg.sender] = msg.value;

        emit DisputeOpened(round, msg.sender, msg.value);
    }

    /// @notice Resolve a dispute by comparing a recomputation against `d_i`.
    /// @dev The heart of ADR-002. Anyone may resolve: recomputation is public,
    ///      and the contract only compares one hash. A match releases the
    ///      escrow in full — the honest client loses only the delay. A mismatch
    ///      is *attributable*, and only then may the bond be touched.
    /// @param round Round of the disputed escrow.
    /// @param client The disputing client.
    /// @param checkpointHash Hash of the recomputed checkpoint state.
    /// @param seedHash `H(seed_i)` as disclosed.
    /// @return matched Whether the recomputation reproduced the commitment.
    function resolveDispute(uint32 round, address client, bytes32 checkpointHash, bytes32 seedHash)
        external
        nonReentrant
        returns (bool matched)
    {
        Escrow storage escrow = _escrows[round][client];
        if (escrow.state == State.None) revert NoEscrow();
        if (escrow.state != State.Disputed) revert IllegalTransition(escrow.state);

        bytes32 committed = commitC.commitmentOf(round, client).disputeDigest;
        bytes32 recomputed = commitC.disputeDigestOf(checkpointHash, seedHash, round, client);
        matched = (recomputed == committed);

        uint256 amount = escrow.amount;
        uint256 posted = _challengeBonds[round][client];
        _challengeBonds[round][client] = 0;
        escrow.amount = 0;
        escrowedTotal -= amount;

        if (matched) {
            // Honest: escrow released in full, challenge bond refunded.
            escrow.state = State.Paid;
            _pendingWithdrawals[client] += amount + posted;
            pendingTotal += amount + posted;
        } else {
            // Attributable by recomputation: the only Tier-2-originating path
            // that may reach a bond, and only after proof.
            escrow.state = State.Slashed;
            pool += amount + posted;
            uint256 slashAmount = (registry.bondOf(client) * slashFractionPpm) / PPM;
            registry.slash(client, slashAmount, IRegistryC.SlashReason.LostDispute);
        }

        registry.release(client);
        emit DisputeResolved(round, client, matched);
    }

    /// @notice Forfeit an undisputed escrow once the window has closed.
    /// @dev Forfeits the round's **payout** to the pool. The bond is untouched
    ///      and nothing is burned (docs/PLAN.md §6.3). This is the deliberate
    ///      asymmetry that keeps `L` bounded.
    /// @param round Round of the escrow.
    /// @param client The escrowed client.
    /// @param currentRound Round at which expiry is claimed.
    /// @return forfeited Amount moved to the pool.
    function expireEscrow(uint32 round, address client, uint32 currentRound)
        external
        returns (uint256 forfeited)
    {
        Escrow storage escrow = _escrows[round][client];
        if (escrow.state == State.None) revert NoEscrow();
        if (escrow.state != State.Escrowed) revert IllegalTransition(escrow.state);

        uint32 elapsed = currentRound - escrow.openedRound;
        if (elapsed <= escrowWindow) revert EscrowWindowActive(elapsed, escrowWindow);

        forfeited = escrow.amount;
        escrow.amount = 0;
        escrow.state = State.Forfeited;
        escrowedTotal -= forfeited;
        pool += forfeited;

        registry.release(client);
        emit EscrowForfeited(round, client, forfeited);
    }

    /// @notice Withdraw credited funds. Pull payment, Checks-Effects-Interactions.
    function withdraw() external nonReentrant {
        uint256 amount = _pendingWithdrawals[msg.sender];
        if (amount == 0) revert NothingToWithdraw();

        _pendingWithdrawals[msg.sender] = 0;
        pendingTotal -= amount;
        emit Withdrawn(msg.sender, amount);

        (bool ok,) = msg.sender.call{value: amount}("");
        if (!ok) revert TransferFailed();
    }

    /// @notice Escrow record for a client-round.
    function escrowOf(uint32 round, address client) external view returns (Escrow memory) {
        return _escrows[round][client];
    }

    /// @notice Funds credited to a client and awaiting withdrawal.
    function pendingWithdrawalOf(address client) external view returns (uint256) {
        return _pendingWithdrawals[client];
    }

    /// @notice Whether a Tier-1 slash has already been applied for a client-round.
    function tier1SlashedFor(uint32 round, address client) external view returns (bool) {
        return _tier1Slashed[round][client];
    }

    /// @notice Challenge bond currently posted against a disputed escrow.
    function challengeBondOf(uint32 round, address client) external view returns (uint256) {
        return _challengeBonds[round][client];
    }

    /// @dev Obligations may never exceed the contract's balance. Checked before
    ///      any new obligation is created, so the contract cannot promise value
    ///      it does not hold.
    function _requireFunded(uint256 additional) private view {
        uint256 committed = pendingTotal + escrowedTotal + pool + additional;
        if (committed > address(this).balance) {
            revert InsufficientFunding(address(this).balance, committed);
        }
    }
}
