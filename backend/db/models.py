"""SQLAlchemy models for run logging.

Every :class:`Run` row carries ``seed``, ``config_hash`` and ``git_sha``. That
triple is not decoration: CLAUDE.md §3 makes it the reproducibility contract for
every number this project reports, and docs/PLAN.md §12 Gate 9 checks it.
"""

from __future__ import annotations

from datetime import UTC, datetime

from sqlalchemy import DateTime, Float, ForeignKey, Integer, String, UniqueConstraint
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship

__all__ = ["Base", "ClientRound", "Round", "Run"]


class Base(DeclarativeBase):
    """Declarative base for all ORM models."""


def _utcnow() -> datetime:
    """Return the current UTC time as a timezone-aware datetime."""
    return datetime.now(UTC)


class Run(Base):
    """One complete simulation run.

    Attributes:
        id: Surrogate primary key.
        seed: Base seed for the run.
        config_hash: SHA-256 over the canonical configuration.
        git_sha: Repository SHA at run time, or a sentinel when uncommitted.
        dataset: Dataset key.
        model: Architecture key.
        n_clients: Number of clients.
        alpha: Dirichlet concentration.
        n_rounds: Number of rounds requested.
        elapsed_seconds: Wall-clock duration.
        created_at: Row creation timestamp, UTC.
    """

    __tablename__ = "runs"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    seed: Mapped[int] = mapped_column(Integer, nullable=False)
    config_hash: Mapped[str] = mapped_column(String(64), nullable=False)
    git_sha: Mapped[str] = mapped_column(String(64), nullable=False)
    dataset: Mapped[str] = mapped_column(String(32), nullable=False)
    model: Mapped[str] = mapped_column(String(32), nullable=False)
    n_clients: Mapped[int] = mapped_column(Integer, nullable=False)
    alpha: Mapped[float] = mapped_column(Float, nullable=False)
    n_rounds: Mapped[int] = mapped_column(Integer, nullable=False)
    elapsed_seconds: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=_utcnow
    )

    rounds: Mapped[list[Round]] = relationship(
        back_populates="run", cascade="all, delete-orphan"
    )
    client_rounds: Mapped[list[ClientRound]] = relationship(
        back_populates="run", cascade="all, delete-orphan"
    )


class Round(Base):
    """Global-model metrics for one round of one run.

    Attributes:
        id: Surrogate primary key.
        run_id: Owning run.
        round_idx: Zero-based round index.
        test_loss: Mean cross-entropy on the test split.
        test_accuracy: Top-1 accuracy on the test split.
    """

    __tablename__ = "rounds"
    __table_args__ = (UniqueConstraint("run_id", "round_idx", name="uq_round"),)

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    run_id: Mapped[int] = mapped_column(
        ForeignKey("runs.id", ondelete="CASCADE"), nullable=False, index=True
    )
    round_idx: Mapped[int] = mapped_column(Integer, nullable=False)
    test_loss: Mapped[float] = mapped_column(Float, nullable=False)
    test_accuracy: Mapped[float] = mapped_column(Float, nullable=False)

    run: Mapped[Run] = relationship(back_populates="rounds")


class ClientRound(Base):
    """Per-client observations within one round.

    Phase 1 records only what training produces. Scores, flags and settlement
    state belong to later phases and are deliberately absent.

    Attributes:
        id: Surrogate primary key.
        run_id: Owning run.
        round_idx: Zero-based round index.
        client_id: Zero-based client index.
        n_samples: Size of the client's shard.
        local_loss: Mean local training loss for this round.
        u_loss: Leave-one-out utility on validation loss — the primary utility
            metric (decision A5). ``None`` for unscored (Phase 1) runs.
        u_acc: Leave-one-out utility on validation accuracy; supplementary.
        rho: Redundancy discount in ``(0, 1]``.
        cluster_id: Complete-linkage cluster assignment.
        flags: Comma-separated names of the detectors that flagged this client
            this round; empty string when none did. Every client in Phase 2 is
            honest, so any entry here is a **false** flag.

    Phase 2 columns are nullable so that rows written by Phase 1 remain valid;
    the addition is additive, not a migration.
    """

    __tablename__ = "client_rounds"
    __table_args__ = (
        UniqueConstraint("run_id", "round_idx", "client_id", name="uq_client_round"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    run_id: Mapped[int] = mapped_column(
        ForeignKey("runs.id", ondelete="CASCADE"), nullable=False, index=True
    )
    round_idx: Mapped[int] = mapped_column(Integer, nullable=False)
    client_id: Mapped[int] = mapped_column(Integer, nullable=False)
    n_samples: Mapped[int] = mapped_column(Integer, nullable=False)
    local_loss: Mapped[float] = mapped_column(Float, nullable=False)

    u_loss: Mapped[float | None] = mapped_column(Float, nullable=True)
    u_acc: Mapped[float | None] = mapped_column(Float, nullable=True)
    rho: Mapped[float | None] = mapped_column(Float, nullable=True)
    cluster_id: Mapped[int | None] = mapped_column(Integer, nullable=True)
    flags: Mapped[str | None] = mapped_column(String(256), nullable=True)

    run: Mapped[Run] = relationship(back_populates="client_rounds")
