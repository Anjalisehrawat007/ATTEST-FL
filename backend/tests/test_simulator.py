"""Tests for the FedAvg simulation loop."""

from __future__ import annotations

import dataclasses
import re

import pytest
import torch

from backend.fl import seedctl
from backend.fl.models import build_model
from backend.fl.partition import DatasetBundle
from backend.fl.simulator import (
    NO_COMMIT_SENTINEL,
    SimConfig,
    evaluate,
    federated_average,
    git_sha,
    local_train,
    run_simulation,
)


def synthetic_bundle(n_train: int = 240, n_test: int = 80) -> DatasetBundle:
    """Small in-memory dataset so simulator tests need no download."""
    seedctl.set_global_seed(0)
    return DatasetBundle(
        name="synthetic",
        train_x=torch.randn(n_train, 1, 28, 28),
        train_y=torch.randint(0, 10, (n_train,)),
        test_x=torch.randn(n_test, 1, 28, 28),
        test_y=torch.randint(0, 10, (n_test,)),
    )


def constant_state(value: float, keys: tuple[str, ...] = ("w", "b")) -> dict[str, torch.Tensor]:
    """State dict whose every tensor is filled with ``value``."""
    return {key: torch.full((2, 2), value) for key in keys}


class TestSimConfigValidation:
    def test_defaults_are_valid(self) -> None:
        assert SimConfig().n_clients == 10

    @pytest.mark.parametrize("n_clients", [0, -1])
    def test_non_positive_clients_rejected(self, n_clients: int) -> None:
        with pytest.raises(ValueError, match="n_clients must be positive"):
            SimConfig(n_clients=n_clients)

    @pytest.mark.parametrize("n_rounds", [0, -5])
    def test_non_positive_rounds_rejected(self, n_rounds: int) -> None:
        with pytest.raises(ValueError, match="n_rounds must be positive"):
            SimConfig(n_rounds=n_rounds)

    def test_non_positive_alpha_rejected(self) -> None:
        with pytest.raises(ValueError, match="alpha must be positive"):
            SimConfig(alpha=0.0)

    def test_negative_seed_rejected(self) -> None:
        with pytest.raises(ValueError, match="seed must be non-negative"):
            SimConfig(seed=-1)

    def test_non_positive_batch_size_rejected(self) -> None:
        with pytest.raises(ValueError, match="batch_size must be positive"):
            SimConfig(batch_size=0)

    def test_non_positive_local_epochs_rejected(self) -> None:
        with pytest.raises(ValueError, match="local_epochs must be positive"):
            SimConfig(local_epochs=0)

    def test_config_is_frozen(self) -> None:
        with pytest.raises(dataclasses.FrozenInstanceError):
            SimConfig().seed = 5  # type: ignore[misc]


class TestConfigHash:
    def test_is_stable_across_instances(self) -> None:
        assert SimConfig(seed=3).config_hash == SimConfig(seed=3).config_hash

    def test_changes_when_any_field_changes(self) -> None:
        assert SimConfig(seed=3).config_hash != SimConfig(seed=4).config_hash

    def test_changes_with_alpha(self) -> None:
        assert SimConfig(alpha=0.1).config_hash != SimConfig(alpha=0.5).config_hash

    def test_is_a_sha256_hex_digest(self) -> None:
        assert re.fullmatch(r"[0-9a-f]{64}", SimConfig().config_hash)


class TestFederatedAverage:
    def test_weights_by_sample_count_not_uniformly(self) -> None:
        # Hand-computed: (10*0 + 30*1) / 40 = 0.75, not the unweighted 0.5.
        averaged = federated_average(
            [constant_state(0.0), constant_state(1.0)], [10, 30]
        )
        assert torch.allclose(averaged["w"], torch.full((2, 2), 0.75))

    def test_equal_weights_give_the_arithmetic_mean(self) -> None:
        averaged = federated_average(
            [constant_state(0.0), constant_state(1.0)], [5, 5]
        )
        assert torch.allclose(averaged["w"], torch.full((2, 2), 0.5))

    def test_identical_states_average_to_themselves(self) -> None:
        averaged = federated_average(
            [constant_state(2.5), constant_state(2.5), constant_state(2.5)], [1, 7, 3]
        )
        assert torch.allclose(averaged["w"], torch.full((2, 2), 2.5))

    def test_single_client_returns_that_client(self) -> None:
        averaged = federated_average([constant_state(3.25)], [42])
        assert torch.allclose(averaged["w"], torch.full((2, 2), 3.25))

    def test_zero_weight_client_is_ignored(self) -> None:
        averaged = federated_average(
            [constant_state(1.0), constant_state(99.0)], [10, 0]
        )
        assert torch.allclose(averaged["w"], torch.full((2, 2), 1.0))

    def test_preserves_all_keys(self) -> None:
        averaged = federated_average([constant_state(1.0, ("a", "b", "c"))], [1])
        assert set(averaged) == {"a", "b", "c"}

    def test_integer_buffers_are_not_averaged(self) -> None:
        states = [
            {"counter": torch.tensor([4], dtype=torch.int64)},
            {"counter": torch.tensor([8], dtype=torch.int64)},
        ]
        averaged = federated_average(states, [1, 1])
        assert averaged["counter"].dtype == torch.int64
        assert int(averaged["counter"].item()) == 4

    def test_empty_state_list_rejected(self) -> None:
        with pytest.raises(ValueError, match="empty list"):
            federated_average([], [])

    def test_length_mismatch_rejected(self) -> None:
        with pytest.raises(ValueError, match="differ in length"):
            federated_average([constant_state(1.0)], [1, 2])

    def test_zero_total_weight_rejected(self) -> None:
        with pytest.raises(ValueError, match="total sample weight"):
            federated_average([constant_state(1.0), constant_state(2.0)], [0, 0])

    def test_result_is_on_cpu(self) -> None:
        averaged = federated_average([constant_state(1.0)], [1])
        assert averaged["w"].device.type == "cpu"


class TestLocalTrain:
    def test_client_with_no_samples_returns_global_state_unchanged(self) -> None:
        seedctl.set_global_seed(0)
        bundle = synthetic_bundle()
        model = build_model("lenet5")
        global_state = {k: v.detach().clone() for k, v in model.state_dict().items()}

        state, loss = local_train(
            model=model,
            global_state=global_state,
            features=bundle.train_x,
            labels=bundle.train_y,
            indices=torch.empty(0, dtype=torch.long),
            config=SimConfig(n_rounds=1),
            seed=0,
        )
        assert loss == 0.0
        assert all(torch.equal(state[k], global_state[k]) for k in global_state)

    def test_training_changes_the_parameters(self) -> None:
        seedctl.set_global_seed(0)
        bundle = synthetic_bundle()
        model = build_model("lenet5")
        global_state = {k: v.detach().clone() for k, v in model.state_dict().items()}

        state, loss = local_train(
            model=model,
            global_state=global_state,
            features=bundle.train_x,
            labels=bundle.train_y,
            indices=torch.arange(120),
            config=SimConfig(n_rounds=1),
            seed=1,
        )
        assert loss > 0.0
        assert not torch.equal(state["fc3.weight"], global_state["fc3.weight"])

    def test_is_deterministic_for_a_fixed_seed(self) -> None:
        bundle = synthetic_bundle()

        def train_once() -> dict[str, torch.Tensor]:
            seedctl.set_global_seed(0)
            model = build_model("lenet5")
            global_state = {
                k: v.detach().clone() for k, v in model.state_dict().items()
            }
            state, _ = local_train(
                model=model,
                global_state=global_state,
                features=bundle.train_x,
                labels=bundle.train_y,
                indices=torch.arange(120),
                config=SimConfig(n_rounds=1),
                seed=7,
            )
            return state

        first, second = train_once(), train_once()
        assert all(torch.equal(first[k], second[k]) for k in first)

    def test_returned_state_is_detached(self) -> None:
        seedctl.set_global_seed(0)
        bundle = synthetic_bundle()
        model = build_model("lenet5")
        global_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        state, _ = local_train(
            model=model,
            global_state=global_state,
            features=bundle.train_x,
            labels=bundle.train_y,
            indices=torch.arange(64),
            config=SimConfig(n_rounds=1),
            seed=0,
        )
        assert all(not t.requires_grad for t in state.values())


class TestEvaluate:
    def test_accuracy_is_a_probability(self) -> None:
        seedctl.set_global_seed(0)
        bundle = synthetic_bundle()
        loss, accuracy = evaluate(build_model("lenet5"), bundle.test_x, bundle.test_y, 32)
        assert 0.0 <= accuracy <= 1.0
        assert loss > 0.0

    def test_perfect_predictions_give_accuracy_one(self) -> None:
        class AlwaysClassThree(torch.nn.Module):
            def forward(self, x: torch.Tensor) -> torch.Tensor:
                logits = torch.zeros(x.shape[0], 10)
                logits[:, 3] = 100.0
                return logits

        features = torch.zeros(16, 1, 28, 28)
        labels = torch.full((16,), 3, dtype=torch.long)
        _, accuracy = evaluate(AlwaysClassThree(), features, labels, 8)
        assert accuracy == 1.0

    def test_is_deterministic(self) -> None:
        seedctl.set_global_seed(0)
        bundle = synthetic_bundle()
        model = build_model("lenet5")
        assert evaluate(model, bundle.test_x, bundle.test_y, 32) == evaluate(
            model, bundle.test_x, bundle.test_y, 32
        )

    def test_batch_size_does_not_change_accuracy(self) -> None:
        seedctl.set_global_seed(0)
        bundle = synthetic_bundle()
        model = build_model("lenet5")
        _, small = evaluate(model, bundle.test_x, bundle.test_y, 8)
        _, large = evaluate(model, bundle.test_x, bundle.test_y, 80)
        assert small == large


class TestGitSha:
    def test_returns_a_sha_or_the_documented_sentinel(self) -> None:
        value = git_sha()
        assert value == NO_COMMIT_SENTINEL or re.fullmatch(r"[0-9a-f]{40}", value)


class TestRunSimulation:
    def test_produces_one_metric_row_per_round(self) -> None:
        result = run_simulation(
            SimConfig(n_clients=3, n_rounds=2, alpha=0.5, seed=0), synthetic_bundle()
        )
        assert len(result.rounds) == 2
        assert [r.round_idx for r in result.rounds] == [0, 1]

    def test_records_a_loss_per_client_each_round(self) -> None:
        result = run_simulation(
            SimConfig(n_clients=4, n_rounds=1, alpha=0.5, seed=0), synthetic_bundle()
        )
        assert len(result.rounds[0].client_losses) == 4

    def test_client_sample_counts_sum_to_the_training_set(self) -> None:
        bundle = synthetic_bundle()
        result = run_simulation(
            SimConfig(n_clients=5, n_rounds=1, alpha=0.5, seed=0), bundle
        )
        assert sum(result.client_sample_counts) == bundle.n_train

    def test_same_seed_gives_bit_identical_accuracy(self) -> None:
        # This is the Gate 1 reproducibility property, at test scale.
        config = SimConfig(n_clients=3, n_rounds=3, alpha=0.5, seed=123)
        first = run_simulation(config, synthetic_bundle())
        second = run_simulation(config, synthetic_bundle())
        assert [r.test_accuracy for r in first.rounds] == [
            r.test_accuracy for r in second.rounds
        ]
        assert [r.test_loss for r in first.rounds] == [
            r.test_loss for r in second.rounds
        ]

    def test_different_seed_changes_the_trajectory(self) -> None:
        # Compared on loss, not accuracy: the synthetic bundle has random
        # labels, so accuracy sits at chance for every seed and cannot
        # discriminate. Loss still separates the trajectories.
        bundle = synthetic_bundle()
        first = run_simulation(SimConfig(n_clients=3, n_rounds=2, seed=1), bundle)
        second = run_simulation(SimConfig(n_clients=3, n_rounds=2, seed=2), bundle)
        assert first.rounds[-1].test_loss != second.rounds[-1].test_loss

    def test_different_seed_changes_the_partition(self) -> None:
        bundle = synthetic_bundle()
        first = run_simulation(SimConfig(n_clients=3, n_rounds=1, seed=1), bundle)
        second = run_simulation(SimConfig(n_clients=3, n_rounds=1, seed=2), bundle)
        assert first.client_sample_counts != second.client_sample_counts

    def test_single_client_runs(self) -> None:
        result = run_simulation(
            SimConfig(n_clients=1, n_rounds=1, seed=0), synthetic_bundle()
        )
        assert len(result.client_sample_counts) == 1

    def test_survives_a_partition_that_starves_some_clients(self) -> None:
        result = run_simulation(
            SimConfig(n_clients=30, n_rounds=1, alpha=0.02, seed=5), synthetic_bundle()
        )
        assert 0 in result.client_sample_counts
        assert len(result.rounds) == 1

    def test_records_elapsed_time_and_provenance(self) -> None:
        result = run_simulation(
            SimConfig(n_clients=2, n_rounds=1, seed=0), synthetic_bundle()
        )
        assert result.elapsed_seconds > 0.0
        assert result.git_sha
        assert result.config.config_hash

    def test_final_accuracy_is_the_last_round(self) -> None:
        result = run_simulation(
            SimConfig(n_clients=2, n_rounds=3, seed=0), synthetic_bundle()
        )
        assert result.final_accuracy == result.rounds[-1].test_accuracy
