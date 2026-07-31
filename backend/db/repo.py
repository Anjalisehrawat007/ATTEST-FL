"""Repository layer over the run database.

Sessions are injected rather than constructed inside the repository
(CLAUDE.md §10), so callers control transaction boundaries and tests can run
against an in-memory database.
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import TYPE_CHECKING

from sqlalchemy import create_engine, select
from sqlalchemy.orm import Session, sessionmaker

from backend.db.models import Base, ClientRound, Round, Run

if TYPE_CHECKING:
    from backend.fl.simulator import RunResult

__all__ = ["RunRepository", "create_session_factory", "session_scope"]

_IN_MEMORY = ":memory:"


def create_session_factory(db_path: Path | str) -> sessionmaker[Session]:
    """Create the schema if needed and return a session factory.

    Args:
        db_path: Filesystem path to the SQLite file, or ``":memory:"``.

    Returns:
        A configured session factory bound to the database.
    """
    url = (
        f"sqlite:///{_IN_MEMORY}"
        if str(db_path) == _IN_MEMORY
        else f"sqlite:///{Path(db_path)}"
    )
    engine = create_engine(url, future=True)
    Base.metadata.create_all(engine)
    return sessionmaker(bind=engine, future=True, expire_on_commit=False)


@contextmanager
def session_scope(db_path: Path | str) -> Iterator[Session]:
    """Provide a transactional session scope.

    Commits on clean exit, rolls back on exception, and always closes.

    Args:
        db_path: Filesystem path to the SQLite file, or ``":memory:"``.

    Yields:
        An open session.
    """
    factory = create_session_factory(db_path)
    session = factory()
    try:
        yield session
        session.commit()
    except Exception:
        session.rollback()
        raise
    finally:
        session.close()


class RunRepository:
    """Read and write simulation runs.

    Args:
        session: An open SQLAlchemy session, owned by the caller.
    """

    def __init__(self, session: Session) -> None:
        self._session = session

    def save_run(self, result: RunResult) -> Run:
        """Persist a complete run with all round and per-client rows.

        Args:
            result: The simulation result to store.

        Returns:
            The persisted :class:`Run`.
        """
        config = result.config
        run = Run(
            seed=config.seed,
            config_hash=config.config_hash,
            git_sha=result.git_sha,
            dataset=config.dataset,
            model=config.model,
            n_clients=config.n_clients,
            alpha=config.alpha,
            n_rounds=config.n_rounds,
            elapsed_seconds=result.elapsed_seconds,
        )
        self._session.add(run)
        self._session.flush()  # assign run.id before dependent rows

        for metrics in result.rounds:
            self._session.add(
                Round(
                    run_id=run.id,
                    round_idx=metrics.round_idx,
                    test_loss=metrics.test_loss,
                    test_accuracy=metrics.test_accuracy,
                )
            )
            scores = metrics.scoring.scores if metrics.scoring is not None else ()
            for client_id, local_loss in enumerate(metrics.client_losses):
                score = scores[client_id] if client_id < len(scores) else None
                self._session.add(
                    ClientRound(
                        run_id=run.id,
                        round_idx=metrics.round_idx,
                        client_id=client_id,
                        n_samples=result.client_sample_counts[client_id],
                        local_loss=local_loss,
                        u_loss=score.u_loss if score else None,
                        u_acc=score.u_acc if score else None,
                        rho=score.rho if score else None,
                        cluster_id=score.cluster_id if score else None,
                        flags=(
                            ",".join(
                                sorted(n for n, f in score.flags.items() if f)
                            )
                            if score
                            else None
                        ),
                    )
                )
        self._session.flush()
        return run

    def get_run(self, run_id: int) -> Run | None:
        """Fetch a run by primary key.

        Args:
            run_id: The run's identifier.

        Returns:
            The run, or ``None`` if no such row exists.
        """
        return self._session.get(Run, run_id)

    def list_runs(self) -> list[Run]:
        """List all runs, oldest first.

        Returns:
            Every stored run.
        """
        return list(self._session.scalars(select(Run).order_by(Run.id)))

    def rounds_for(self, run_id: int) -> list[Round]:
        """List a run's rounds in round order.

        Args:
            run_id: The run's identifier.

        Returns:
            The run's round rows.
        """
        statement = (
            select(Round)
            .where(Round.run_id == run_id)
            .order_by(Round.round_idx)
        )
        return list(self._session.scalars(statement))

    def client_rounds_for(self, run_id: int) -> list[ClientRound]:
        """List a run's per-client rows in (round, client) order.

        Args:
            run_id: The run's identifier.

        Returns:
            The run's client-round rows.
        """
        statement = (
            select(ClientRound)
            .where(ClientRound.run_id == run_id)
            .order_by(ClientRound.round_idx, ClientRound.client_id)
        )
        return list(self._session.scalars(statement))
