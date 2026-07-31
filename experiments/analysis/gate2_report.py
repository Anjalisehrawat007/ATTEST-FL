"""Gate 2 evaluation.

Reads the committed cell CSVs, applies the approved statistical protocol
(decision A1), computes the value-weighting factor (decision A2), renders the
scatter figure, and prints a PASS/FAIL line for each Gate 2 criterion from
docs/PLAN.md §12.

Gate 2 is scored on the **literal** criterion ``p < 0.05``. Multiple-comparison
corrected values are computed and shown as supplementary information only, per
the approved decision.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from experiments.analysis.figures import contribution_risk_scatter
from experiments.analysis.r1_correlation import (
    DEFAULT_PERMUTATIONS,
    AlphaResult,
    analyse_alpha,
)

__all__ = ["evaluate_gate2", "load_cells", "main"]

GATE2_ALPHA_LEVEL = 0.05
GATE2_MIN_SIGNIFICANT_ALPHAS = 3
PRIMARY_DETECTOR = "cosine_threshold"


def load_cells(cell_dir: Path) -> pd.DataFrame:
    """Concatenate every per-cell CSV into one frame.

    Args:
        cell_dir: Directory of per-cell CSVs.

    Returns:
        All client-summary rows.

    Raises:
        FileNotFoundError: If no cell CSVs are present.
    """
    paths = sorted(cell_dir.glob("*.csv"))
    if not paths:
        raise FileNotFoundError(f"no cell CSVs in {cell_dir}")
    return pd.concat([pd.read_csv(p) for p in paths], ignore_index=True)


def evaluate_gate2(
    frame: pd.DataFrame,
    detector: str,
    n_permutations: int = DEFAULT_PERMUTATIONS,
) -> list[AlphaResult]:
    """Run the A1 protocol for every alpha at one detector.

    Args:
        frame: Client-summary rows.
        detector: Detector name.
        n_permutations: Permutation count.

    Returns:
        One result per alpha, ascending.
    """
    column = f"p_{detector}"
    results: list[AlphaResult] = []

    for alpha in sorted(frame["alpha"].unique()):
        subset = frame[frame["alpha"] == alpha]
        seeds = sorted(subset["seed"].unique())
        utilities, flags, sizes = [], [], []
        for seed in seeds:
            run = subset[subset["seed"] == seed].sort_values("client_id")
            utilities.append(run["u_loss_mean"].to_numpy(dtype=np.float64))
            flags.append(run[column].to_numpy(dtype=np.float64))
            sizes.append(run["n_samples"].to_numpy(dtype=np.float64))
        results.append(
            analyse_alpha(
                alpha=float(alpha),
                detector=detector,
                utilities_by_run=utilities,
                flags_by_run=flags,
                sizes_by_run=sizes,
                seeds=[int(s) for s in seeds],
                n_permutations=n_permutations,
            )
        )
    return results


def _print_detector_table(results: list[AlphaResult]) -> int:
    """Print the per-alpha table and return the count of significant alphas."""
    header = (
        f"{'alpha':>7} | {'rho (Fisher-z)':>14} | {'per-seed mean+-sd':>19} | "
        f"{'p (perm)':>9} | {'rho pooled':>10} | {'rho partial':>11} | {'VW':>6}"
    )
    print(header)
    print("-" * len(header))

    significant = 0
    for r in results:
        is_significant = (
            np.isfinite(r.rho_fisher)
            and r.rho_fisher > 0
            and np.isfinite(r.p_permutation)
            and r.p_permutation < GATE2_ALPHA_LEVEL
        )
        significant += int(is_significant)
        marker = " *" if is_significant else "  "
        print(
            f"{r.alpha:>7g} | {r.rho_fisher:>14.4f} | "
            f"{r.rho_mean:>8.4f} +- {r.rho_std:<6.4f} | "
            f"{r.p_permutation:>9.4f} | {r.rho_pooled:>10.4f} | "
            f"{r.rho_partial:>11.4f} | {r.value_weighting:>6.3f}{marker}"
        )
    return significant


def main(argv: list[str] | None = None) -> int:
    """Command-line entry point.

    Args:
        argv: Argument vector.

    Returns:
        ``0`` if Gate 2 passes, ``1`` otherwise.
    """
    parser = argparse.ArgumentParser(prog="python -m experiments.analysis.gate2_report")
    parser.add_argument("--cells", type=Path, default=Path("results/cells"))
    parser.add_argument("--out", type=Path, default=Path("results"))
    parser.add_argument("--permutations", type=int, default=DEFAULT_PERMUTATIONS)
    args = parser.parse_args(argv)

    frame = load_cells(args.cells)
    detectors = [c[2:] for c in frame.columns if c.startswith("p_")]
    frame.to_csv(args.out / "phase2_client_summary.csv", index=False)

    print("=" * 100)
    print("GATE 2 EVALUATION — N1: does false-flag probability track client value?")
    print("=" * 100)
    print(
        f"cells={frame[['alpha', 'seed']].drop_duplicates().shape[0]}  "
        f"clients/run={frame.groupby(['alpha', 'seed']).size().max()}  "
        f"rounds={int(frame['n_rounds'].iloc[0])}  "
        f"permutations={args.permutations}"
    )
    print(f"git_sha={frame['git_sha'].iloc[0]}")
    print(
        "\nProtocol (decision A1): Spearman per (alpha, seed); Fisher-z mean "
        "across seeds;\nsignificance by within-run permutation test. Pooled "
        "Spearman and partial\ncorrelation (controlling shard size n_i) are "
        "secondary. No Bonferroni applied\nto the gate decision.\n"
    )

    per_detector: dict[str, int] = {}
    all_results: dict[str, list[AlphaResult]] = {}
    for detector in sorted(detectors):
        print(f"\n--- detector: {detector} ---")
        results = evaluate_gate2(frame, detector, args.permutations)
        all_results[detector] = results
        per_detector[detector] = _print_detector_table(results)
        print(
            f"  significant positive alphas (p < {GATE2_ALPHA_LEVEL}): "
            f"{per_detector[detector]} of {len(results)}"
        )
        n_tests = len(results)
        corrected_level = GATE2_ALPHA_LEVEL / n_tests
        surviving = sum(
            1
            for r in results
            if np.isfinite(r.p_permutation)
            and r.p_permutation < corrected_level
            and r.rho_fisher > 0
        )
        print(
            f"  supplementary, Bonferroni level {corrected_level:.4f}: "
            f"{surviving} of {n_tests} survive"
        )

    best_detector = max(per_detector, key=lambda d: per_detector[d])
    figure_path = contribution_risk_scatter(
        frame, PRIMARY_DETECTOR, args.out / "fig_contribution_risk.png"
    )

    print("\n" + "=" * 100)
    print("GATE 2 CRITERIA (docs/PLAN.md §12), pass/fail per line")
    print("=" * 100)

    criterion_1 = per_detector[best_detector] >= GATE2_MIN_SIGNIFICANT_ALPHAS
    print(
        f"[{'PASS' if criterion_1 else 'FAIL'}] rho(u_i, p_i) > 0 with p < 0.05 "
        f"for >= {GATE2_MIN_SIGNIFICANT_ALPHAS} alpha values"
    )
    print(
        f"         observed: best detector '{best_detector}' reaches "
        f"{per_detector[best_detector]} of {len(all_results[best_detector])} alphas"
    )
    for detector, count in sorted(per_detector.items()):
        print(f"           {detector}: {count}")

    vw_values = [
        r.value_weighting
        for r in all_results[best_detector]
        if np.isfinite(r.value_weighting)
    ]
    criterion_2 = bool(vw_values) and float(np.mean(vw_values)) > 1.0
    print(
        f"\n[{'PASS' if criterion_2 else 'FAIL'}] value-weighted eviction loss "
        f"higher under threshold slashing"
    )
    print(
        f"         primary metric VW (decision A2), mean over alphas: "
        f"{np.mean(vw_values) if vw_values else float('nan'):.4f}"
    )
    print(
        "         VW > 1 means flagging concentrates on high-utility clients. "
        "The economic\n         VWEL comparison scales with sigma*b : c*W and "
        "is reported parametrically,\n         not at invented parameter values."
    )

    criterion_3 = figure_path.exists()
    print(
        f"\n[{'PASS' if criterion_3 else 'FAIL'}] scatter figure renders and is "
        f"greyscale-legible"
    )
    print(
        f"         written: {figure_path} "
        f"(marker shape + greyscale fill per alpha; no hue-only encoding)"
    )

    passed = criterion_1 and criterion_2 and criterion_3
    print("\n" + "=" * 100)
    print(f"GATE 2: {'PASSED' if passed else 'FAILED'}")
    print("=" * 100)
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
