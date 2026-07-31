"""Phase 2 alpha sweep: the N1 measurement.

Runs the Dirichlet sweep from docs/PLAN.md §2 across five seeds, scoring every
round, and writes committed CSVs to ``results/``.

**Resumable by construction.** Each ``(alpha, seed)`` cell writes its own CSV
under ``results/cells/``. A cell already on disk is skipped, so an interrupted
overnight batch resumes where it stopped rather than restarting — required by
CLAUDE.md §4.

Two subcommands:

``calibrate``
    Report the distribution of inter-client cosine similarity on the honest
    baseline, so the clustering threshold ``tau`` is chosen from observed data
    rather than guessed (decision A7).

``run``
    Execute the sweep.
"""

from __future__ import annotations

import argparse
import csv
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import yaml

from backend.db.repo import RunRepository, session_scope
from backend.detectors import Detector
from backend.detectors.cosine_threshold import CosineThresholdDetector
from backend.detectors.foolsgold import FoolsGoldDetector
from backend.detectors.pass_audit import PassAuditDetector
from backend.detectors.wef import WeightEvolvingFrequencyDetector
from backend.fl.models import build_model
from backend.fl.partition import DatasetBundle, load_dataset
from backend.fl.simulator import RunResult, SimConfig, run_simulation
from backend.scoring import DEFAULT_CLUSTER_TAU, Scorer
from backend.scoring.redundancy import DEFAULT_GAMMA

__all__ = ["GridCell", "build_detectors", "cell_rows", "load_grid", "main"]

CLIENT_SUMMARY_COLUMNS = [
    "alpha",
    "seed",
    "client_id",
    "n_samples",
    "u_loss_mean",
    "u_acc_mean",
    "rho_mean",
    "config_hash",
    "git_sha",
    "n_rounds",
]


@dataclass(frozen=True)
class GridCell:
    """One ``(alpha, seed)`` cell of the sweep."""

    alpha: float
    seed: int
    config: SimConfig


def build_detectors() -> list[Detector]:
    """Instantiate the four detector baselines in a fixed order."""
    return [
        FoolsGoldDetector(),
        CosineThresholdDetector(),
        WeightEvolvingFrequencyDetector(),
        PassAuditDetector(),
    ]


def load_grid(config_dir: Path) -> list[GridCell]:
    """Read every YAML config and expand it into cells.

    Args:
        config_dir: Directory of grid configuration files.

    Returns:
        Cells in a deterministic order (alpha ascending, then seed).

    Raises:
        FileNotFoundError: If the directory contains no YAML files.
    """
    paths = sorted(config_dir.glob("*.yaml"))
    if not paths:
        raise FileNotFoundError(f"no grid configs found in {config_dir}")

    cells: list[GridCell] = []
    for path in paths:
        spec = yaml.safe_load(path.read_text())
        for seed in spec["seeds"]:
            cells.append(
                GridCell(
                    alpha=float(spec["alpha"]),
                    seed=int(seed),
                    config=SimConfig(
                        dataset=spec["dataset"],
                        model=spec["model"],
                        n_clients=int(spec["n_clients"]),
                        alpha=float(spec["alpha"]),
                        n_rounds=int(spec["n_rounds"]),
                        seed=int(seed),
                        learning_rate=float(spec["learning_rate"]),
                        momentum=float(spec["momentum"]),
                        batch_size=int(spec["batch_size"]),
                        local_epochs=int(spec["local_epochs"]),
                        n_val=int(spec["n_val"]),
                        partition=str(spec.get("partition", "dirichlet")),
                    ),
                )
            )
    return sorted(cells, key=lambda c: (c.alpha, c.seed))


def cell_rows(cell: GridCell, result: RunResult) -> list[dict[str, object]]:
    """Reduce a completed run to one summary row per client.

    Args:
        cell: The cell that produced the run.
        result: The completed run result.

    Returns:
        One row per client, carrying seed, config hash and git SHA as
        CLAUDE.md §3 requires.
    """
    scored = [m.scoring for m in result.rounds if m.scoring is not None]
    n_clients = len(result.client_sample_counts)
    rows: list[dict[str, object]] = []
    detector_names: list[str] = sorted(scored[0].scores[0].flags) if scored else []

    for client_id in range(n_clients):
        per_round = [s.scores[client_id] for s in scored]

        row: dict[str, object] = {
            "alpha": cell.alpha,
            "seed": cell.seed,
            "client_id": client_id,
            "n_samples": result.client_sample_counts[client_id],
            "u_loss_mean": (
                float(np.mean([s.u_loss for s in per_round]))
                if per_round
                else float("nan")
            ),
            "u_acc_mean": (
                float(np.mean([s.u_acc for s in per_round]))
                if per_round
                else float("nan")
            ),
            "rho_mean": (
                float(np.mean([s.rho for s in per_round]))
                if per_round
                else float("nan")
            ),
            "config_hash": cell.config.config_hash,
            "git_sha": result.git_sha,
            "n_rounds": len(per_round),
            "partition": cell.config.partition,
        }
        # Every client here is honest, so a flag is by construction a FALSE
        # flag, and this rate is exactly the false-positive rate p_i.
        for name in detector_names:
            flagged = sum(1 for s in per_round if s.flags[name])
            row[f"p_{name}"] = flagged / len(per_round)
        rows.append(row)
    return rows


def _write_rows(path: Path, rows: list[dict[str, object]]) -> None:
    """Write rows to CSV, deriving the header from the first row."""
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = CLIENT_SUMMARY_COLUMNS + [
        k for k in rows[0] if k not in CLIENT_SUMMARY_COLUMNS
    ]
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _make_scorer(
    cell: GridCell, bundle: DatasetBundle, tau: float, gamma: float
) -> Scorer:
    """Construct a scorer for one cell.

    ``val_x``/``val_y`` are placeholders: ``run_simulation`` owns the
    train/validation split and overwrites them, which is what guarantees the
    validation shard never overlaps any client's training data.
    """
    return Scorer(
        model=build_model(cell.config.model, num_classes=bundle.num_classes),
        val_x=bundle.train_x[:1],
        val_y=bundle.train_y[:1],
        detectors=build_detectors(),
        seed=cell.seed,
        gamma=gamma,
        cluster_tau=tau,
    )


def _run_cell(
    cell: GridCell,
    bundle: DatasetBundle,
    out_dir: Path,
    tau: float,
    gamma: float,
    db_path: Path | None,
) -> bool:
    """Execute one cell unless its output already exists.

    Returns:
        ``True`` if the cell was executed, ``False`` if it was skipped.
    """
    cell_path = out_dir / f"alpha{cell.alpha}_seed{cell.seed}.csv"
    if cell_path.exists():
        print(
            f"skip  alpha={cell.alpha:<6} seed={cell.seed}  (already done)",
            flush=True,
        )
        return False

    print(f"run   alpha={cell.alpha:<6} seed={cell.seed}", end="", flush=True)
    scorer = _make_scorer(cell, bundle, tau, gamma)
    result = run_simulation(cell.config, bundle, progress=False, scorer=scorer)
    _write_rows(cell_path, cell_rows(cell, result))

    if db_path is not None:
        with session_scope(db_path) as session:
            RunRepository(session).save_run(result)

    final = result.final_accuracy
    print(f"  -> acc {final:.4f}  {result.elapsed_seconds:.0f}s", flush=True)
    return True


def _calibrate(bundle: DatasetBundle, alphas: list[float], rounds: int) -> None:
    """Report honest-baseline similarity so tau is chosen from data (A7).

    On an all-honest population every client must remain its own cluster.
    Complete-linkage merges a pair when their cosine *distance* falls below
    ``tau``, so preserving singletons requires
    ``tau < 1 - max_offdiagonal_similarity``. A synthetic exact-duplicate pair
    has similarity 1.0, i.e. distance 0, so any positive tau merges it — the
    duplicate check is a lower bound, the honest baseline the upper one.
    """
    print("Honest-baseline inter-client cosine similarity (decision A7).\n")
    print(f"{'alpha':>8} | {'max sim':>9} | {'min distance':>13} | {'tau ceiling':>12}")
    print("-" * 52)

    ceilings: list[float] = []
    for alpha in alphas:
        config = SimConfig(
            n_clients=10, alpha=alpha, n_rounds=rounds, seed=0, n_val=2000
        )
        scorer = Scorer(
            model=build_model(config.model, num_classes=bundle.num_classes),
            val_x=bundle.train_x[:1],
            val_y=bundle.train_y[:1],
            detectors=[],
            seed=0,
        )
        result = run_simulation(config, bundle, progress=False, scorer=scorer)
        peak = max(
            m.scoring.max_similarity for m in result.rounds if m.scoring is not None
        )
        ceiling = 1.0 - peak
        ceilings.append(ceiling)
        print(f"{alpha:>8} | {peak:>9.4f} | {ceiling:>13.4f} | {ceiling:>12.4f}")

    strictest = min(ceilings)
    print(
        f"\nStrictest ceiling across alpha: {strictest:.4f}. "
        f"Any tau below it keeps all-honest clients as singletons."
    )
    print(f"Current default tau = {DEFAULT_CLUSTER_TAU}.")


def main(argv: list[str] | None = None) -> int:
    """Command-line entry point.

    Args:
        argv: Argument vector; defaults to ``sys.argv[1:]``.

    Returns:
        Process exit code.
    """
    parser = argparse.ArgumentParser(prog="python -m experiments.run_grid")
    parser.add_argument("command", choices=["run", "calibrate"])
    parser.add_argument("--configs", type=Path, default=Path("experiments/configs"))
    parser.add_argument("--out", type=Path, default=Path("results/cells"))
    parser.add_argument("--data-root", type=Path, default=Path("data"))
    parser.add_argument("--tau", type=float, default=DEFAULT_CLUSTER_TAU)
    parser.add_argument("--gamma", type=float, default=DEFAULT_GAMMA)
    parser.add_argument("--db", type=Path, default=None)
    parser.add_argument("--calibrate-rounds", type=int, default=3)
    args = parser.parse_args(argv)

    bundle = load_dataset("mnist", args.data_root, download=True)

    if args.command == "calibrate":
        _calibrate(bundle, [0.05, 0.5, 100.0], args.calibrate_rounds)
        return 0

    cells = load_grid(args.configs)
    total = len(cells)
    print(f"{total} cells; tau={args.tau} gamma={args.gamma}", flush=True)

    executed = 0
    for index, cell in enumerate(cells, start=1):
        if _run_cell(cell, bundle, args.out, args.tau, args.gamma, args.db):
            executed += 1
        # Flushed per cell so an interrupted run leaves an accurate record of
        # exactly how far it got.
        print(f"completed {index}/{total}", flush=True)

    print(f"\ndone: {executed} executed, {total - executed} skipped", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
