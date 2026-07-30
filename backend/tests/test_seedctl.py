"""Tests for centralized determinism and CPU-only enforcement."""

from __future__ import annotations

import pytest
import torch

from backend.fl import seedctl


class TestDeviceIsAlwaysCpu:
    def test_device_returns_cpu(self) -> None:
        assert seedctl.device().type == "cpu"

    def test_device_is_cpu_even_when_mps_is_available(self) -> None:
        # The whole point: availability must not influence selection.
        # docs/PLAN.md §7 disables MPS deliberately for float determinism.
        _ = torch.backends.mps.is_available()
        assert seedctl.device().type == "cpu"

    def test_assert_cpu_tensor_accepts_cpu_tensor(self) -> None:
        seedctl.assert_cpu_tensor(torch.zeros(3), "zeros")

    def test_module_exposes_no_non_cpu_device(self) -> None:
        assert seedctl.CPU.type == "cpu"


class TestSetGlobalSeed:
    def test_same_seed_gives_identical_draws(self) -> None:
        seedctl.set_global_seed(1234)
        first = torch.rand(64)
        seedctl.set_global_seed(1234)
        second = torch.rand(64)
        assert torch.equal(first, second)

    def test_different_seed_gives_different_draws(self) -> None:
        seedctl.set_global_seed(1)
        first = torch.rand(64)
        seedctl.set_global_seed(2)
        second = torch.rand(64)
        assert not torch.equal(first, second)

    def test_enables_deterministic_algorithms(self) -> None:
        seedctl.set_global_seed(0)
        assert torch.are_deterministic_algorithms_enabled()

    def test_negative_seed_rejected(self) -> None:
        with pytest.raises(ValueError, match="non-negative"):
            seedctl.set_global_seed(-1)

    def test_zero_seed_accepted(self) -> None:
        seedctl.set_global_seed(0)


class TestDeriveSeed:
    def test_is_deterministic(self) -> None:
        assert seedctl.derive_seed(7, 3, 5) == seedctl.derive_seed(7, 3, 5)

    def test_is_order_sensitive(self) -> None:
        assert seedctl.derive_seed(7, 3, 5) != seedctl.derive_seed(7, 5, 3)

    def test_differs_by_base_seed(self) -> None:
        assert seedctl.derive_seed(1, 0, 0) != seedctl.derive_seed(2, 0, 0)

    def test_stays_in_uint32_range(self) -> None:
        for round_idx in range(20):
            for client_id in range(20):
                value = seedctl.derive_seed(999, round_idx, client_id)
                assert 0 <= value < 2**32

    def test_distinct_for_distinct_round_client_pairs(self) -> None:
        seeds = {
            seedctl.derive_seed(42, r, c) for r in range(30) for c in range(10)
        }
        assert len(seeds) == 300

    def test_no_parts_returns_base(self) -> None:
        assert seedctl.derive_seed(11) == 11

    def test_negative_base_rejected(self) -> None:
        with pytest.raises(ValueError, match="base_seed"):
            seedctl.derive_seed(-1, 0)

    def test_negative_part_rejected(self) -> None:
        with pytest.raises(ValueError, match="seed parts"):
            seedctl.derive_seed(1, -2)


class TestMakeGenerator:
    def test_generators_with_same_seed_agree(self) -> None:
        first = torch.randperm(50, generator=seedctl.make_generator(5))
        second = torch.randperm(50, generator=seedctl.make_generator(5))
        assert torch.equal(first, second)

    def test_generators_with_different_seeds_differ(self) -> None:
        first = torch.randperm(50, generator=seedctl.make_generator(5))
        second = torch.randperm(50, generator=seedctl.make_generator(6))
        assert not torch.equal(first, second)

    def test_generator_is_on_cpu(self) -> None:
        assert seedctl.make_generator(0).device.type == "cpu"

    def test_negative_seed_rejected(self) -> None:
        with pytest.raises(ValueError, match="non-negative"):
            seedctl.make_generator(-3)


class TestSeedWorker:
    def test_runs_without_error(self) -> None:
        seedctl.set_global_seed(0)
        seedctl.seed_worker(0)
        seedctl.seed_worker(3)
