"""Tests for the model architectures."""

from __future__ import annotations

import pytest
import torch

from backend.fl import seedctl
from backend.fl.models import LeNet5, SimpleCNN, build_model, count_parameters

# docs/PLAN.md §7 quotes LeNet-5 at "≈ 61.7 K params". This asserts the exact
# count so that an accidental architecture change is caught rather than
# absorbed.
LENET5_PARAMETER_COUNT = 61_706


class TestLeNet5:
    def test_parameter_count_matches_plan(self) -> None:
        assert count_parameters(LeNet5()) == LENET5_PARAMETER_COUNT

    def test_parameter_count_is_within_the_plans_stated_figure(self) -> None:
        assert 61_000 <= count_parameters(LeNet5()) <= 62_500

    def test_forward_output_shape(self) -> None:
        logits = LeNet5()(torch.zeros(8, 1, 28, 28))
        assert logits.shape == (8, 10)

    def test_forward_with_single_sample(self) -> None:
        assert LeNet5()(torch.zeros(1, 1, 28, 28)).shape == (1, 10)

    def test_respects_num_classes(self) -> None:
        assert LeNet5(num_classes=3)(torch.zeros(2, 1, 28, 28)).shape == (2, 3)

    def test_parameters_are_on_cpu(self) -> None:
        assert all(p.device.type == "cpu" for p in LeNet5().parameters())

    def test_initialisation_is_deterministic_under_a_fixed_seed(self) -> None:
        seedctl.set_global_seed(99)
        first = LeNet5().state_dict()
        seedctl.set_global_seed(99)
        second = LeNet5().state_dict()
        assert all(torch.equal(first[k], second[k]) for k in first)

    def test_initialisation_differs_under_different_seeds(self) -> None:
        seedctl.set_global_seed(1)
        first = LeNet5().state_dict()
        seedctl.set_global_seed(2)
        second = LeNet5().state_dict()
        assert not all(torch.equal(first[k], second[k]) for k in first)


class TestSimpleCNN:
    def test_forward_output_shape(self) -> None:
        assert SimpleCNN()(torch.zeros(4, 1, 28, 28)).shape == (4, 10)

    def test_parameters_are_on_cpu(self) -> None:
        assert all(p.device.type == "cpu" for p in SimpleCNN().parameters())

    def test_has_two_convolutions(self) -> None:
        conv_layers = [m for m in SimpleCNN().modules() if isinstance(m, torch.nn.Conv2d)]
        assert len(conv_layers) == 2

    def test_differs_in_size_from_lenet5(self) -> None:
        assert count_parameters(SimpleCNN()) != count_parameters(LeNet5())


class TestBuildModel:
    @pytest.mark.parametrize(
        ("name", "expected"),
        [("lenet5", LeNet5), ("simplecnn", SimpleCNN)],
    )
    def test_builds_known_architectures(
        self, name: str, expected: type[torch.nn.Module]
    ) -> None:
        assert isinstance(build_model(name), expected)

    def test_is_case_insensitive(self) -> None:
        assert isinstance(build_model("LeNet5"), LeNet5)

    def test_unknown_name_rejected(self) -> None:
        with pytest.raises(ValueError, match="unknown model"):
            build_model("resnet50")

    def test_empty_name_rejected(self) -> None:
        with pytest.raises(ValueError, match="unknown model"):
            build_model("")

    def test_forwards_num_classes(self) -> None:
        model = build_model("lenet5", num_classes=7)
        assert model(torch.zeros(2, 1, 28, 28)).shape == (2, 7)


class TestCountParameters:
    def test_counts_only_trainable_parameters(self) -> None:
        model = LeNet5()
        total = count_parameters(model)
        model.fc3.weight.requires_grad_(False)
        assert count_parameters(model) == total - model.fc3.weight.numel()
