// SPDX-License-Identifier: MIT
pragma solidity 0.8.26;

import {ReentrancyGuard} from "@openzeppelin/contracts/utils/ReentrancyGuard.sol";

/// @title RegistryC — identity to bond, and the sole owner of bond state
/// @notice Registration is permissioned by a consortium CA (docs/PLAN.md §4).
///         This stops *fake* identities; it does **not** stop a real
///         participant from strategically partitioning itself, and the paper
///         must say so rather than conflate the two.
/// @dev **This contract is the only place bond balances are mutated.** No other
///      contract may write `_bonds`; `SlashC` reduces a bond exclusively via
///      {slash}, which demands a {SlashReason}. There is deliberately no
///      Tier-2 reason, so a statistical verdict has no code path to a bond —
///      the same structural guarantee as `BondLedger` in Phase 3.
///
///      Value is native ETH (decision C3). All economic parameters are
///      constructor-configurable with no defaults (decision C5). There is no
///      upgradeability (decision C12).
contract RegistryC is ReentrancyGuard {
    /// @notice The only two grounds on which a bond may ever be reduced.
    /// @dev docs/PLAN.md §2: Tier 1 is cryptographically attributable, and a
    ///      lost dispute is attributable by recomputation (ADR-002).
    enum SlashReason {
        Tier1Fault,
        LostDispute
    }

    /// @notice Consortium CA permitted to admit identities and set the slasher.
    address public immutable consortium;

    /// @notice Floor bond `bMin`; a registered client may not fall below it.
    uint256 public immutable minBond;

    /// @notice Contract permitted to slash and to encumber bonds (`SlashC`).
    address public slasher;

    /// @notice Total bonds currently held, tracked incrementally.
    uint256 public totalBonds;

    /// @notice Confiscated bond value awaiting disposition.
    /// @dev Held, never burned. Its destination is a settlement concern and is
    ///      deliberately not decided here.
    uint256 public slashedPool;

    mapping(address client => bool isRegistered) private _registered;
    mapping(address client => uint256 amount) private _bonds;
    mapping(address client => uint256 count) private _encumbrances;
    mapping(address client => uint256 amount) private _pendingWithdrawals;

    event Registered(address indexed client);
    event Deregistered(address indexed client, uint256 releasedBond);
    event BondPosted(address indexed client, uint256 amount, uint256 newBalance);
    event BondSlashed(address indexed client, uint256 amount, SlashReason reason);
    event Encumbered(address indexed client, uint256 outstanding);
    event Released(address indexed client, uint256 outstanding);
    event Withdrawn(address indexed client, uint256 amount);
    event SlasherSet(address indexed slasher);

    error NotConsortium();
    error NotSlasher();
    error NotRegistered();
    error AlreadyRegistered();
    error BondBelowFloor(uint256 provided, uint256 required);
    error ZeroAmount();
    error ZeroAddress();
    error SlasherAlreadySet();
    error ClientEncumbered(uint256 outstanding);
    error NothingToWithdraw();
    error TransferFailed();
    error NoEncumbranceToRelease();

    modifier onlyConsortium() {
        if (msg.sender != consortium) revert NotConsortium();
        _;
    }

    modifier onlySlasher() {
        if (msg.sender != slasher) revert NotSlasher();
        _;
    }

    /// @param consortium_ Address permitted to admit identities.
    /// @param minBond_ Floor bond `bMin`.
    constructor(address consortium_, uint256 minBond_) {
        if (consortium_ == address(0)) revert ZeroAddress();
        consortium = consortium_;
        minBond = minBond_;
    }

    /// @notice Authorise the contract permitted to slash and encumber.
    /// @dev Settable once. Without upgradeability (C12) this is the only
    ///      moment the trust relationship is established, so it must not be
    ///      re-assignable afterwards.
    /// @param slasher_ The `SlashC` deployment.
    function setSlasher(address slasher_) external onlyConsortium {
        if (slasher_ == address(0)) revert ZeroAddress();
        if (slasher != address(0)) revert SlasherAlreadySet();
        slasher = slasher_;
        emit SlasherSet(slasher_);
    }

    /// @notice Admit an identity to the consortium.
    /// @param client The client address.
    function register(address client) external onlyConsortium {
        if (client == address(0)) revert ZeroAddress();
        if (_registered[client]) revert AlreadyRegistered();
        _registered[client] = true;
        emit Registered(client);
    }

    /// @notice Post or top up a bond.
    /// @dev The floor is checked against the resulting balance, so a client may
    ///      reach `bMin` across several deposits.
    function postBond() external payable {
        if (!_registered[msg.sender]) revert NotRegistered();
        if (msg.value == 0) revert ZeroAmount();

        uint256 updated = _bonds[msg.sender] + msg.value;
        if (updated < minBond) revert BondBelowFloor(updated, minBond);

        _bonds[msg.sender] = updated;
        totalBonds += msg.value;
        emit BondPosted(msg.sender, msg.value, updated);
    }

    /// @notice Leave the consortium and release the remaining bond for withdrawal.
    /// @dev Blocked while any escrow or dispute is outstanding (decision C10):
    ///      exiting mid-escrow would let a client walk away from a pending
    ///      Tier-1 determination.
    function deregister() external {
        if (!_registered[msg.sender]) revert NotRegistered();
        uint256 outstanding = _encumbrances[msg.sender];
        if (outstanding != 0) revert ClientEncumbered(outstanding);

        uint256 amount = _bonds[msg.sender];
        _registered[msg.sender] = false;
        _bonds[msg.sender] = 0;
        totalBonds -= amount;
        _pendingWithdrawals[msg.sender] += amount;

        emit Deregistered(msg.sender, amount);
    }

    /// @notice Withdraw released funds. Pull payment, Checks-Effects-Interactions.
    function withdraw() external nonReentrant {
        uint256 amount = _pendingWithdrawals[msg.sender];
        if (amount == 0) revert NothingToWithdraw();

        _pendingWithdrawals[msg.sender] = 0;
        emit Withdrawn(msg.sender, amount);

        (bool ok,) = msg.sender.call{value: amount}("");
        if (!ok) revert TransferFailed();
    }

    /// @notice Reduce a bond. **The only function that may do so.**
    /// @dev Requires a {SlashReason}; no Tier-2 reason exists, so a statistical
    ///      flag cannot reach a bond even by mistake.
    /// @param client The client to slash.
    /// @param amount Requested confiscation, capped at the remaining bond.
    /// @param reason Tier-1 fault or lost dispute.
    /// @return confiscated Amount actually taken.
    function slash(address client, uint256 amount, SlashReason reason)
        external
        onlySlasher
        returns (uint256 confiscated)
    {
        uint256 current = _bonds[client];
        confiscated = amount < current ? amount : current;
        if (confiscated == 0) return 0;

        _bonds[client] = current - confiscated;
        totalBonds -= confiscated;
        slashedPool += confiscated;

        emit BondSlashed(client, confiscated, reason);
    }

    /// @notice Mark a client as having an outstanding escrow or dispute.
    /// @dev Rejects an unregistered client. Without this, an invariant run
    ///      reached a state where a client deregistered, withdrew, and was then
    ///      encumbered by a later escrow — encumbered yet outside the
    ///      consortium, with no bond at stake. Found by
    ///      `invariant_EncumberedClientsRemainRegistered`.
    ///
    ///      This closes the *inconsistent state*. It does not close the
    ///      underlying economic gap: a client may still commit, deregister and
    ///      withdraw **before** settlement opens an escrow, escaping Tier-2
    ///      escrow entirely. Fixing that means encumbering at commit time,
    ///      which is a protocol design decision — recorded as O-21.
    /// @param client The client.
    function encumber(address client) external onlySlasher {
        if (!_registered[client]) revert NotRegistered();
        uint256 outstanding = _encumbrances[client] + 1;
        _encumbrances[client] = outstanding;
        emit Encumbered(client, outstanding);
    }

    /// @notice Clear one outstanding encumbrance.
    /// @param client The client.
    function release(address client) external onlySlasher {
        uint256 outstanding = _encumbrances[client];
        if (outstanding == 0) revert NoEncumbranceToRelease();
        unchecked {
            // Non-zero checked immediately above.
            outstanding -= 1;
        }
        _encumbrances[client] = outstanding;
        emit Released(client, outstanding);
    }

    /// @notice Bond held for a client.
    function bondOf(address client) external view returns (uint256) {
        return _bonds[client];
    }

    /// @notice Whether a client is currently registered.
    function isRegistered(address client) external view returns (bool) {
        return _registered[client];
    }

    /// @notice Outstanding escrows or disputes blocking deregistration.
    function encumbrancesOf(address client) external view returns (uint256) {
        return _encumbrances[client];
    }

    /// @notice Funds released to a client and awaiting withdrawal.
    function pendingWithdrawalOf(address client) external view returns (uint256) {
        return _pendingWithdrawals[client];
    }

    /// @notice Whether a client currently meets the bond floor.
    function meetsFloor(address client) external view returns (bool) {
        return _bonds[client] >= minBond;
    }
}
