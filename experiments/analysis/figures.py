"""Phase 2 figures.

The scatter of contribution against false-flag risk is the figure Gate 2 names
and the one docs/PLAN.md §9.5 calls "the money chart".

**Greyscale legibility is a gate criterion**, not a preference: IEEE proceedings
print in greyscale. Nothing here encodes information by hue alone. Each alpha
gets a distinct marker shape *and* a distinct greyscale fill, and the regression
line is drawn in black.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # No display on this machine; write files only.

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

__all__ = ["MARKERS", "contribution_risk_scatter"]

# Distinct shape per alpha so the figure survives greyscale conversion.
MARKERS = ["o", "s", "^", "D", "v", "P"]
_GREYS = [0.05, 0.25, 0.42, 0.58, 0.74, 0.88]


def contribution_risk_scatter(
    frame: pd.DataFrame,
    detector: str,
    output_path: Path,
    title: str | None = None,
) -> Path:
    """Plot leave-one-out utility against false-flag rate.

    Args:
        frame: Client-summary rows with ``alpha``, ``u_loss_mean`` and the
            detector's ``p_<detector>`` column.
        detector: Detector name, used to select the false-flag-rate column.
        output_path: Destination file; parent directories are created.
        title: Optional title override.

    Returns:
        The path written.

    Raises:
        KeyError: If the detector's column is absent.
    """
    column = f"p_{detector}"
    if column not in frame.columns:
        raise KeyError(f"no column '{column}' in the client summary")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure, axes = plt.subplots(figsize=(5.0, 3.6), dpi=200)

    alphas = sorted(frame["alpha"].unique())
    for index, alpha in enumerate(alphas):
        subset = frame[frame["alpha"] == alpha]
        axes.scatter(
            subset["u_loss_mean"],
            subset[column],
            marker=MARKERS[index % len(MARKERS)],
            facecolor=str(_GREYS[index % len(_GREYS)]),
            edgecolor="black",
            linewidth=0.5,
            s=34,
            label=f"$\\alpha$ = {alpha:g}",
            zorder=3,
        )

    valid = frame[["u_loss_mean", column]].replace([np.inf, -np.inf], np.nan).dropna()
    if len(valid) >= 2 and valid["u_loss_mean"].nunique() > 1:
        slope, intercept = np.polyfit(valid["u_loss_mean"], valid[column], 1)
        span = np.linspace(valid["u_loss_mean"].min(), valid["u_loss_mean"].max(), 100)
        axes.plot(
            span,
            slope * span + intercept,
            color="black",
            linewidth=1.2,
            linestyle="--",
            zorder=2,
            label="least squares",
        )

    axes.set_xlabel("Leave-one-out utility  $u_i$  (validation loss)")
    axes.set_ylabel(f"False-flag rate  $p_i$  ({detector})")
    axes.set_title(title or "Contribution vs false-flag risk", fontsize=10)
    axes.grid(True, linewidth=0.3, alpha=0.4, zorder=1)
    axes.legend(fontsize=7, frameon=True, framealpha=0.9)
    figure.tight_layout()
    figure.savefig(output_path, bbox_inches="tight")
    plt.close(figure)
    return output_path
