"""Tests for the recomputation fraud proof (ADR-002).

The decisive test here is
:meth:`TestReplayMatchesTraining.test_full_replay_reproduces_local_train`.
If replay ever diverges from the training it claims to reproduce, an honest
client can lose a dispute, and the IR proposition's assumption A2 fails. No
amount of contract correctness rescues that.
"""

from __future__ import annotations

import pytest
import torch

from backend.fl import seedctl
from backend.fl.models import build_model
from backend.fl.simulator import SimConfig, local_train
from backend.protocol import ProtocolError
from backend.protocol.challenger import (
    RecomputationResult,
    recompute_prefix,
    resolve,
)
from backend.protocol.commitments import hash_tensor

CONFIG = SimConfig(n_clients=4, n_rounds=1, seed=0, batch_size=16, local_epochs=1)


def fixture_data(n: int = 96) -> tuple[torch.Tensor, torch.Tensor]:
    """Small deterministic training data."""
    seedctl.set_global_seed(0)
    return torch.randn(n, 1, 28, 28), torch.randint(0, 10, (n,))


def global_state() -> dict[str, torch.Tensor]:
    """A deterministic starting global model."""
    seedctl.set_global_seed(0)
    return {k: v.detach().clone() for k, v in build_model("lenet5").state_dict().items()}


def flatten(state: dict[str, torch.Tensor]) -> torch.Tensor:
    """Flatten float entries in state-dict order."""
    return torch.cat(
        [v.reshape(-1).to(torch.float32) for v in state.values() if v.is_floating_point()]
    )


class TestReplayMatchesTraining:
    def test_full_replay_reproduces_local_train(self) -> None:
        # Gate 3 line 2, in its strongest form: replay must equal the original
        # training bit-for-bit over the whole local epoch.
        features, labels = fixture_data()
        indices = torch.arange(96)
        start = global_state()

        trained, _ = local_train(
            model=build_model("lenet5"),
            global_state=start,
            features=features,
            labels=labels,
            indices=indices,
            config=CONFIG,
            seed=123,
        )
        replayed = recompute_prefix(
            model=build_model("lenet5"),
            global_state=start,
            features=features,
            labels=labels,
            indices=indices,
            config=CONFIG,
            seed=123,
            n_steps=None,
        )
        assert all(
            torch.equal(trained[k], replayed.state[k]) for k in trained
        )

    def test_full_replay_hash_matches_the_trained_hash(self) -> None:
        features, labels = fixture_data()
        indices = torch.arange(96)
        start = global_state()

        trained, _ = local_train(
            model=build_model("lenet5"),
            global_state=start,
            features=features,
            labels=labels,
            indices=indices,
            config=CONFIG,
            seed=5,
        )
        replayed = recompute_prefix(
            model=build_model("lenet5"),
            global_state=start,
            features=features,
            labels=labels,
            indices=indices,
            config=CONFIG,
            seed=5,
            n_steps=None,
        )
        assert replayed.checkpoint_hash == hash_tensor(flatten(trained))


class TestPrefixReplay:
    def _replay(
        self, seed: int = 1, n_steps: int | None = 1
    ) -> RecomputationResult:
        features, labels = fixture_data()
        return recompute_prefix(
            model=build_model("lenet5"),
            global_state=global_state(),
            features=features,
            labels=labels,
            indices=torch.arange(96),
            config=CONFIG,
            seed=seed,
            n_steps=n_steps,
        )

    def test_one_step_executes_exactly_one_step(self) -> None:
        assert self._replay(n_steps=1).steps_executed == 1

    def test_one_step_consumes_one_batch(self) -> None:
        assert len(self._replay(n_steps=1).sampled_indices) == CONFIG.batch_size

    def test_replay_is_deterministic(self) -> None:
        assert self._replay().checkpoint_hash == self._replay().checkpoint_hash

    def test_sampled_indices_are_deterministic(self) -> None:
        assert self._replay().sampled_indices == self._replay().sampled_indices

    def test_different_seed_gives_a_different_checkpoint(self) -> None:
        assert self._replay(seed=1).checkpoint_hash != self._replay(seed=2).checkpoint_hash

    def test_more_steps_change_the_checkpoint(self) -> None:
        assert self._replay(n_steps=1).checkpoint_hash != self._replay(
            n_steps=3
        ).checkpoint_hash

    def test_step_count_is_capped_by_available_batches(self) -> None:
        # 96 samples at batch 16 with one local epoch is six batches.
        assert self._replay(n_steps=100).steps_executed == 6

    def test_non_positive_steps_rejected(self) -> None:
        with pytest.raises(ProtocolError, match="n_steps must be positive"):
            self._replay(n_steps=0)

    def test_empty_shard_rejected(self) -> None:
        features, labels = fixture_data()
        with pytest.raises(ProtocolError, match="empty shard"):
            recompute_prefix(
                model=build_model("lenet5"),
                global_state=global_state(),
                features=features,
                labels=labels,
                indices=torch.empty(0, dtype=torch.long),
                config=CONFIG,
                seed=1,
            )


class TestResolve:
    def _result(self, seed: int = 1) -> RecomputationResult:
        features, labels = fixture_data()
        return recompute_prefix(
            model=build_model("lenet5"),
            global_state=global_state(),
            features=features,
            labels=labels,
            indices=torch.arange(96),
            config=CONFIG,
            seed=seed,
            n_steps=1,
        )

    def test_honest_client_wins(self) -> None:
        result = self._result()
        outcome = resolve(result, result.checkpoint_hash)
        assert outcome.matches
        assert outcome.recomputed_hash == outcome.committed_hash

    def test_tampered_commitment_loses(self) -> None:
        result = self._result()
        outcome = resolve(result, bytes(32))
        assert not outcome.matches

    def test_commitment_from_a_different_seed_loses(self) -> None:
        # A client that trained with one seed but committed to another is
        # caught: this is the fabrication case the dispute exists to detect.
        outcome = resolve(self._result(seed=1), self._result(seed=2).checkpoint_hash)
        assert not outcome.matches

    def test_outcome_reports_the_step_count(self) -> None:
        assert resolve(self._result(), bytes(32)).steps_executed == 1

    def test_outcome_carries_both_hashes_for_audit(self) -> None:
        # docs/PLAN.md §9.5 V4 renders both side by side in the dispute row.
        outcome = resolve(self._result(), bytes(32))
        assert len(outcome.recomputed_hash) == 32
        assert len(outcome.committed_hash) == 32
