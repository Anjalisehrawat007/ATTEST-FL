"""Tests for run persistence."""

from __future__ import annotations

from pathlib import Path

import pytest

from backend.db.repo import RunRepository, create_session_factory, session_scope
from backend.fl.simulator import RoundMetrics, RunResult, SimConfig


def sample_result(seed: int = 7, n_rounds: int = 3, n_clients: int = 4) -> RunResult:
    """A fully populated result object, built without running a simulation."""
    config = SimConfig(n_clients=n_clients, n_rounds=n_rounds, seed=seed, alpha=0.3)
    return RunResult(
        config=config,
        git_sha="a" * 40,
        client_sample_counts=tuple(range(10, 10 + n_clients)),
        rounds=[
            RoundMetrics(
                round_idx=i,
                test_loss=1.0 / (i + 1),
                test_accuracy=0.5 + i / 100,
                client_losses=tuple(0.1 * (c + 1) for c in range(n_clients)),
            )
            for i in range(n_rounds)
        ],
        elapsed_seconds=12.5,
    )


class TestSaveRun:
    def test_persists_the_reproducibility_triple(self) -> None:
        # CLAUDE.md §3: seed, config_hash and git SHA on every result row.
        result = sample_result()
        with session_scope(":memory:") as session:
            run = RunRepository(session).save_run(result)
            assert run.seed == result.config.seed
            assert run.config_hash == result.config.config_hash
            assert run.git_sha == result.git_sha

    def test_persists_configuration_fields(self) -> None:
        result = sample_result()
        with session_scope(":memory:") as session:
            run = RunRepository(session).save_run(result)
            assert run.dataset == result.config.dataset
            assert run.model == result.config.model
            assert run.n_clients == result.config.n_clients
            assert run.alpha == result.config.alpha
            assert run.elapsed_seconds == result.elapsed_seconds

    def test_writes_one_row_per_round(self) -> None:
        result = sample_result(n_rounds=5)
        with session_scope(":memory:") as session:
            repo = RunRepository(session)
            run = repo.save_run(result)
            assert len(repo.rounds_for(run.id)) == 5

    def test_writes_one_row_per_client_per_round(self) -> None:
        result = sample_result(n_rounds=3, n_clients=4)
        with session_scope(":memory:") as session:
            repo = RunRepository(session)
            run = repo.save_run(result)
            assert len(repo.client_rounds_for(run.id)) == 12

    def test_client_rows_carry_shard_sizes(self) -> None:
        result = sample_result(n_clients=4)
        with session_scope(":memory:") as session:
            repo = RunRepository(session)
            run = repo.save_run(result)
            first_round = [
                cr for cr in repo.client_rounds_for(run.id) if cr.round_idx == 0
            ]
            assert [cr.n_samples for cr in first_round] == list(
                result.client_sample_counts
            )

    def test_rounds_are_returned_in_order(self) -> None:
        result = sample_result(n_rounds=4)
        with session_scope(":memory:") as session:
            repo = RunRepository(session)
            run = repo.save_run(result)
            assert [r.round_idx for r in repo.rounds_for(run.id)] == [0, 1, 2, 3]

    def test_metrics_round_trip_exactly(self) -> None:
        result = sample_result(n_rounds=2)
        with session_scope(":memory:") as session:
            repo = RunRepository(session)
            run = repo.save_run(result)
            stored = repo.rounds_for(run.id)
            assert [r.test_accuracy for r in stored] == [
                m.test_accuracy for m in result.rounds
            ]

    def test_run_with_zero_rounds_is_storable(self) -> None:
        result = sample_result(n_rounds=1)
        result.rounds.clear()
        with session_scope(":memory:") as session:
            repo = RunRepository(session)
            run = repo.save_run(result)
            assert repo.rounds_for(run.id) == []


class TestQueries:
    def test_get_run_returns_none_for_a_missing_id(self) -> None:
        with session_scope(":memory:") as session:
            assert RunRepository(session).get_run(4242) is None

    def test_get_run_returns_the_saved_run(self) -> None:
        with session_scope(":memory:") as session:
            repo = RunRepository(session)
            saved = repo.save_run(sample_result())
            assert repo.get_run(saved.id) is not None

    def test_list_runs_is_empty_initially(self) -> None:
        with session_scope(":memory:") as session:
            assert RunRepository(session).list_runs() == []

    def test_list_runs_returns_every_run(self) -> None:
        with session_scope(":memory:") as session:
            repo = RunRepository(session)
            repo.save_run(sample_result(seed=1))
            repo.save_run(sample_result(seed=2))
            assert [r.seed for r in repo.list_runs()] == [1, 2]


class TestPersistenceAcrossSessions:
    def test_rows_survive_reopening_the_database(self, tmp_path: Path) -> None:
        db_path = tmp_path / "runs.db"
        with session_scope(db_path) as session:
            RunRepository(session).save_run(sample_result(seed=99))

        with session_scope(db_path) as session:
            runs = RunRepository(session).list_runs()
            assert len(runs) == 1
            assert runs[0].seed == 99

    def test_rollback_discards_the_write(self, tmp_path: Path) -> None:
        db_path = tmp_path / "runs.db"
        with (
            pytest.raises(RuntimeError, match="deliberate"),
            session_scope(db_path) as session,
        ):
            RunRepository(session).save_run(sample_result())
            raise RuntimeError("deliberate failure inside the transaction")

        with session_scope(db_path) as session:
            assert RunRepository(session).list_runs() == []

    def test_schema_is_created_on_demand(self, tmp_path: Path) -> None:
        factory = create_session_factory(tmp_path / "fresh.db")
        with factory() as session:
            assert RunRepository(session).list_runs() == []
