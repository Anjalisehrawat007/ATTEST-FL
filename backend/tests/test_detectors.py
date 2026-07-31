"""Tests for the four detector baselines and the shared protocol."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from backend.detectors import Detector, RoundObservation, robust_z_scores
from backend.detectors.cosine_threshold import CosineThresholdDetector
from backend.detectors.foolsgold import FoolsGoldDetector
from backend.detectors.pass_audit import PassAuditDetector
from backend.detectors.wef import WeightEvolvingFrequencyDetector

ALL_DETECTORS = [
    FoolsGoldDetector,
    CosineThresholdDetector,
    WeightEvolvingFrequencyDetector,
    PassAuditDetector,
]


def observation(updates: torch.Tensor, round_idx: int = 0) -> RoundObservation:
    """Wrap an update matrix in a round observation."""
    n = int(updates.shape[0])
    return RoundObservation(
        updates=updates,
        sample_counts=tuple([100] * n),
        round_idx=round_idx,
    )


class TestProtocolConformance:
    @pytest.mark.parametrize("factory", ALL_DETECTORS)
    def test_satisfies_the_detector_protocol(self, factory: type) -> None:
        assert isinstance(factory(), Detector)

    @pytest.mark.parametrize("factory", ALL_DETECTORS)
    def test_has_a_stable_nonempty_name(self, factory: type) -> None:
        detector = factory()
        assert detector.name
        assert detector.name == detector.name

    @pytest.mark.parametrize("factory", ALL_DETECTORS)
    def test_returns_one_flag_per_client(self, factory: type) -> None:
        torch.manual_seed(0)
        flags = factory().detect(observation(torch.randn(6, 32)))
        assert flags.shape == (6,)
        assert flags.dtype == np.bool_

    @pytest.mark.parametrize("factory", ALL_DETECTORS)
    def test_handles_zero_clients(self, factory: type) -> None:
        assert factory().detect(observation(torch.zeros(0, 16))).shape == (0,)

    @pytest.mark.parametrize("factory", ALL_DETECTORS)
    def test_handles_a_single_client(self, factory: type) -> None:
        assert factory().detect(observation(torch.randn(1, 16))).shape == (1,)

    @pytest.mark.parametrize("factory", ALL_DETECTORS)
    def test_handles_all_zero_updates_without_nan(self, factory: type) -> None:
        flags = factory().detect(observation(torch.zeros(5, 16)))
        assert flags.shape == (5,)

    @pytest.mark.parametrize("factory", ALL_DETECTORS)
    def test_handles_identical_updates(self, factory: type) -> None:
        updates = torch.ones(4, 16)
        assert factory().detect(observation(updates)).shape == (4,)

    @pytest.mark.parametrize("factory", ALL_DETECTORS)
    def test_is_deterministic(self, factory: type) -> None:
        torch.manual_seed(0)
        updates = torch.randn(5, 32)
        first = factory().detect(observation(updates))
        second = factory().detect(observation(updates))
        assert np.array_equal(first, second)

    @pytest.mark.parametrize("factory", ALL_DETECTORS)
    def test_reset_restores_initial_behaviour(self, factory: type) -> None:
        torch.manual_seed(0)
        updates = torch.randn(5, 32)
        detector = factory()
        first = detector.detect(observation(updates, round_idx=0))
        detector.detect(observation(torch.randn(5, 32), round_idx=1))
        detector.reset()
        assert np.array_equal(detector.detect(observation(updates, 0)), first)


class TestCosineThresholdDetector:
    def test_flags_the_divergent_client(self) -> None:
        # Three aligned clients and one pointing the other way.
        updates = torch.tensor(
            [[1.0, 0.0], [1.0, 0.1], [1.0, -0.1], [-1.0, 0.0]],
            dtype=torch.float32,
        )
        flags = CosineThresholdDetector(similarity_floor=0.5).detect(
            observation(updates)
        )
        assert flags[3]
        assert not flags[0]

    def test_flags_nobody_when_all_aligned(self) -> None:
        updates = torch.ones(5, 8)
        assert not CosineThresholdDetector().detect(observation(updates)).any()

    def test_zero_mean_update_flags_nobody(self) -> None:
        # Antipodal pairs cancel; there is no aggregate direction to diverge from.
        updates = torch.tensor([[1.0, 0.0], [-1.0, 0.0]], dtype=torch.float32)
        assert not CosineThresholdDetector().detect(observation(updates)).any()

    def test_floor_of_one_flags_everyone_not_perfectly_aligned(self) -> None:
        torch.manual_seed(0)
        flags = CosineThresholdDetector(similarity_floor=1.0).detect(
            observation(torch.randn(5, 16))
        )
        assert flags.all()


class TestFoolsGoldDetector:
    def test_accumulates_history_across_rounds(self) -> None:
        torch.manual_seed(0)
        detector = FoolsGoldDetector()
        detector.detect(observation(torch.randn(4, 16), round_idx=0))
        second = detector.detect(observation(torch.randn(4, 16), round_idx=1))
        assert second.shape == (4,)

    def test_reset_clears_history(self) -> None:
        detector = FoolsGoldDetector()
        detector.detect(observation(torch.ones(3, 8)))
        detector.reset()
        assert detector.detect(observation(torch.ones(3, 8))).shape == (3,)

    def test_single_client_is_never_flagged(self) -> None:
        # There is no peer to resemble.
        assert not FoolsGoldDetector().detect(observation(torch.randn(1, 8))).any()

    def test_produces_flags_for_mutually_similar_clients(self) -> None:
        # Two colluding clients plus two distinct ones.
        updates = torch.tensor(
            [[1.0, 1.0], [1.0, 1.0], [1.0, -1.0], [-1.0, 0.5]],
            dtype=torch.float32,
        )
        flags = FoolsGoldDetector().detect(observation(updates))
        assert flags.shape == (4,)


class TestWefDetector:
    def test_first_round_flags_nobody(self) -> None:
        torch.manual_seed(0)
        flags = WeightEvolvingFrequencyDetector().detect(
            observation(torch.randn(5, 32), round_idx=0)
        )
        assert not flags.any()

    def test_second_round_can_flag(self) -> None:
        detector = WeightEvolvingFrequencyDetector()
        torch.manual_seed(0)
        detector.detect(observation(torch.randn(5, 64), round_idx=0))
        flags = detector.detect(observation(torch.randn(5, 64), round_idx=1))
        assert flags.shape == (5,)

    def test_flags_the_client_with_anomalous_flip_frequency(self) -> None:
        stable = torch.ones(4, 64)
        detector = WeightEvolvingFrequencyDetector(z_threshold=1.5)
        detector.detect(observation(stable, round_idx=0))
        # Three clients keep their signs; one flips every coordinate.
        second = stable.clone()
        second[3] = -1.0
        flags = detector.detect(observation(second, round_idx=1))
        assert flags[3]
        assert not flags[:3].any()

    def test_no_dispersion_flags_nobody(self) -> None:
        updates = torch.ones(4, 32)
        detector = WeightEvolvingFrequencyDetector()
        detector.detect(observation(updates, round_idx=0))
        assert not detector.detect(observation(-updates, round_idx=1)).any()


class TestPassAuditDetector:
    def test_flags_an_outlying_norm(self) -> None:
        updates = torch.ones(6, 32)
        updates[5] *= 100.0
        flags = PassAuditDetector(z_threshold=2.0).detect(observation(updates))
        assert flags[5]

    def test_flags_nobody_when_population_is_homogeneous(self) -> None:
        assert not PassAuditDetector().detect(observation(torch.ones(6, 32))).any()

    def test_two_clients_are_never_outliers(self) -> None:
        updates = torch.tensor([[1.0, 1.0], [100.0, 100.0]], dtype=torch.float32)
        assert not PassAuditDetector().detect(observation(updates)).any()


class TestRobustZScores:
    def test_zero_dispersion_gives_zero_scores(self) -> None:
        assert np.allclose(robust_z_scores(np.ones(5)), 0.0)

    def test_outlier_receives_a_large_score(self) -> None:
        values = np.array([1.0, 1.0, 1.0, 1.0, 50.0])
        assert abs(robust_z_scores(values)[-1]) > 3.0

    def test_empty_input_gives_empty_output(self) -> None:
        assert robust_z_scores(np.empty(0)).size == 0

    def test_scores_are_finite(self) -> None:
        rng = np.random.default_rng(0)
        assert np.isfinite(robust_z_scores(rng.normal(size=20))).all()
