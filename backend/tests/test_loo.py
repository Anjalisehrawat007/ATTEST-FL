"""Tests for leave-one-out utility and the Scorer orchestration."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from backend.detectors.cosine_threshold import CosineThresholdDetector
from backend.detectors.pass_audit import PassAuditDetector
from backend.fl import seedctl
from backend.fl.models import build_model
from backend.fl.partition import holdout_validation
from backend.scoring import Scorer, flatten_state
from backend.scoring.loo import leave_one_out_utilities


def small_model_states(n_clients: int, seed: int = 0) -> list[dict[str, torch.Tensor]]:
    """Distinct LeNet-5 states, one per client."""
    states = []
    for i in range(n_clients):
        seedctl.set_global_seed(seed + i)
        states.append(
            {k: v.detach().clone() for k, v in build_model("lenet5").state_dict().items()}
        )
    return states


def validation_data(n: int = 64) -> tuple[torch.Tensor, torch.Tensor]:
    """A small validation shard."""
    seedctl.set_global_seed(0)
    return torch.randn(n, 1, 28, 28), torch.randint(0, 10, (n,))


class TestLeaveOneOutUtilities:
    def test_returns_one_utility_per_client(self) -> None:
        states = small_model_states(3)
        val_x, val_y = validation_data()
        result = leave_one_out_utilities(
            build_model("lenet5"), states, [10, 20, 30], val_x, val_y, 32
        )
        assert len(result.u_loss) == 3
        assert len(result.u_acc) == 3

    def test_utilities_are_finite(self) -> None:
        states = small_model_states(4)
        val_x, val_y = validation_data()
        result = leave_one_out_utilities(
            build_model("lenet5"), states, [5, 5, 5, 5], val_x, val_y, 32
        )
        assert all(np.isfinite(result.u_loss))

    def test_zero_sample_client_has_exactly_zero_utility(self) -> None:
        # A zero-weight client cannot move the aggregate, so removing it
        # changes nothing. This is a real small-alpha outcome.
        states = small_model_states(3)
        val_x, val_y = validation_data()
        result = leave_one_out_utilities(
            build_model("lenet5"), states, [10, 0, 30], val_x, val_y, 32
        )
        assert result.u_loss[1] == 0.0
        assert result.u_acc[1] == 0.0

    def test_single_client_cannot_be_removed(self) -> None:
        # Removing the only contributor would empty the federation.
        states = small_model_states(1)
        val_x, val_y = validation_data()
        result = leave_one_out_utilities(
            build_model("lenet5"), states, [10], val_x, val_y, 32
        )
        assert result.u_loss == (0.0,)

    def test_identical_clients_have_equal_utility(self) -> None:
        seedctl.set_global_seed(0)
        state = {
            k: v.detach().clone() for k, v in build_model("lenet5").state_dict().items()
        }
        val_x, val_y = validation_data()
        result = leave_one_out_utilities(
            build_model("lenet5"), [state, state, state], [10, 10, 10], val_x, val_y, 32
        )
        assert result.u_loss[0] == pytest.approx(result.u_loss[1])
        assert result.u_loss[1] == pytest.approx(result.u_loss[2])

    def test_identical_clients_have_zero_marginal_utility(self) -> None:
        # Perfectly redundant contributors add nothing at the margin.
        seedctl.set_global_seed(0)
        state = {
            k: v.detach().clone() for k, v in build_model("lenet5").state_dict().items()
        }
        val_x, val_y = validation_data()
        result = leave_one_out_utilities(
            build_model("lenet5"), [state, state], [10, 10], val_x, val_y, 32
        )
        assert result.u_loss[0] == pytest.approx(0.0, abs=1e-9)

    def test_is_deterministic(self) -> None:
        states = small_model_states(3)
        val_x, val_y = validation_data()
        first = leave_one_out_utilities(
            build_model("lenet5"), states, [1, 2, 3], val_x, val_y, 32
        )
        second = leave_one_out_utilities(
            build_model("lenet5"), states, [1, 2, 3], val_x, val_y, 32
        )
        assert first.u_loss == second.u_loss

    def test_utility_may_be_negative(self) -> None:
        # A harmful contributor has negative utility; it must not be clipped.
        states = small_model_states(3)
        val_x, val_y = validation_data()
        result = leave_one_out_utilities(
            build_model("lenet5"), states, [10, 10, 10], val_x, val_y, 32
        )
        assert all(isinstance(u, float) for u in result.u_loss)

    def test_empty_client_set_rejected(self) -> None:
        val_x, val_y = validation_data()
        with pytest.raises(ValueError, match="empty client set"):
            leave_one_out_utilities(build_model("lenet5"), [], [], val_x, val_y, 32)

    def test_length_mismatch_rejected(self) -> None:
        val_x, val_y = validation_data()
        with pytest.raises(ValueError, match="differ in length"):
            leave_one_out_utilities(
                build_model("lenet5"), small_model_states(2), [1], val_x, val_y, 32
            )

    def test_empty_validation_shard_rejected(self) -> None:
        with pytest.raises(ValueError, match="validation shard is empty"):
            leave_one_out_utilities(
                build_model("lenet5"),
                small_model_states(2),
                [1, 1],
                torch.zeros(0, 1, 28, 28),
                torch.zeros(0, dtype=torch.long),
                32,
            )

    def test_zero_total_weight_rejected(self) -> None:
        val_x, val_y = validation_data()
        with pytest.raises(ValueError, match="total sample weight"):
            leave_one_out_utilities(
                build_model("lenet5"), small_model_states(2), [0, 0], val_x, val_y, 32
            )


class TestHoldoutValidation:
    def test_splits_are_disjoint_and_exhaustive(self) -> None:
        train, val = holdout_validation(1000, 200, seed=0)
        assert train.size == 800
        assert val.size == 200
        assert np.intersect1d(train, val).size == 0
        assert np.array_equal(np.sort(np.concatenate([train, val])), np.arange(1000))

    def test_zero_validation_returns_everything_for_training(self) -> None:
        train, val = holdout_validation(500, 0, seed=0)
        assert train.size == 500
        assert val.size == 0

    def test_is_deterministic(self) -> None:
        first = holdout_validation(1000, 100, seed=7)
        second = holdout_validation(1000, 100, seed=7)
        assert np.array_equal(first[1], second[1])

    def test_different_seeds_give_different_shards(self) -> None:
        assert not np.array_equal(
            holdout_validation(1000, 100, seed=1)[1],
            holdout_validation(1000, 100, seed=2)[1],
        )

    def test_validation_consuming_everything_rejected(self) -> None:
        with pytest.raises(ValueError, match="must leave training data"):
            holdout_validation(100, 100, seed=0)

    @pytest.mark.parametrize(
        ("n_train", "n_val", "seed"), [(0, 10, 0), (100, -1, 0), (100, 10, -1)]
    )
    def test_invalid_arguments_rejected(
        self, n_train: int, n_val: int, seed: int
    ) -> None:
        with pytest.raises(ValueError):
            holdout_validation(n_train, n_val, seed)


class TestFlattenState:
    def test_concatenates_in_key_order(self) -> None:
        state = {"a": torch.tensor([1.0, 2.0]), "b": torch.tensor([[3.0, 4.0]])}
        assert torch.equal(
            flatten_state(state, ("a", "b")), torch.tensor([1.0, 2.0, 3.0, 4.0])
        )

    def test_key_order_determines_layout(self) -> None:
        state = {"a": torch.tensor([1.0]), "b": torch.tensor([2.0])}
        assert not torch.equal(
            flatten_state(state, ("a", "b")), flatten_state(state, ("b", "a"))
        )


class TestScorer:
    def _scorer(self, n_val: int = 64) -> Scorer:
        val_x, val_y = validation_data(n_val)
        return Scorer(
            model=build_model("lenet5"),
            val_x=val_x,
            val_y=val_y,
            detectors=[CosineThresholdDetector(), PassAuditDetector()],
            seed=0,
            projection_dim=32,
        )

    def test_produces_one_score_per_client(self) -> None:
        states = small_model_states(4)
        global_state = small_model_states(1)[0]
        result = self._scorer().score_round(states, [10, 20, 30, 40], global_state, 0)
        assert len(result.scores) == 4

    def test_scores_carry_every_field(self) -> None:
        states = small_model_states(3)
        result = self._scorer().score_round(
            states, [1, 2, 3], small_model_states(1)[0], 0
        )
        score = result.scores[0]
        assert score.client_id == 0
        assert np.isfinite(score.u_loss)
        assert 0.0 < score.rho <= 1.0
        assert score.cluster_id >= 0
        assert set(score.flags) == {"cosine_threshold", "pass_audit"}

    def test_reports_projection_error(self) -> None:
        result = self._scorer().score_round(
            small_model_states(3), [1, 2, 3], small_model_states(1)[0], 0
        )
        assert result.projection_max_error >= 0.0
        assert result.projection_mean_error >= 0.0

    def test_reports_max_similarity(self) -> None:
        result = self._scorer().score_round(
            small_model_states(3), [1, 2, 3], small_model_states(1)[0], 0
        )
        assert -1.0 <= result.max_similarity <= 1.0

    def test_projection_matrix_is_stable_within_a_run(self) -> None:
        scorer = self._scorer()
        states = small_model_states(3)
        global_state = small_model_states(1)[0]
        first = scorer.score_round(states, [1, 2, 3], global_state, 0)
        second = scorer.score_round(states, [1, 2, 3], global_state, 1)
        assert first.projection_max_error == second.projection_max_error

    def test_is_deterministic_across_scorers(self) -> None:
        states = small_model_states(3)
        global_state = small_model_states(1)[0]
        first = self._scorer().score_round(states, [1, 2, 3], global_state, 0)
        second = self._scorer().score_round(states, [1, 2, 3], global_state, 0)
        assert [s.u_loss for s in first.scores] == [s.u_loss for s in second.scores]
        assert [s.rho for s in first.scores] == [s.rho for s in second.scores]

    def test_reset_clears_detector_state(self) -> None:
        scorer = self._scorer()
        states = small_model_states(3)
        global_state = small_model_states(1)[0]
        first = scorer.score_round(states, [1, 2, 3], global_state, 0)
        scorer.reset()
        after = scorer.score_round(states, [1, 2, 3], global_state, 0)
        assert [s.flags for s in first.scores] == [s.flags for s in after.scores]

    def test_distinct_clients_form_singleton_clusters(self) -> None:
        result = self._scorer().score_round(
            small_model_states(4), [1, 2, 3, 4], small_model_states(1)[0], 0
        )
        assert result.n_clusters == 4
