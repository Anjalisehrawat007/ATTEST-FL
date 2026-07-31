"""RQ1 / N1 statistics: does false-flag probability track client value?

Implements the statistical protocol approved on 2026-07-30 (decision A1):

1. Spearman ``rho`` per ``(alpha, seed)`` over the clients of that run.
2. Aggregation across seeds by **Fisher-z averaging**.
3. Significance by a **within-run permutation test**, 10,000 permutations.
4. Pooled ``n = 50`` Spearman reported as a secondary descriptive statistic.
5. Per-seed mean +/- standard deviation reported alongside.

Why a permutation test rather than the Spearman p-value: clients inside one run
are **not independent**. They share a global-model trajectory, one detector
calibration, and their leave-one-out utilities are mutually coupled through the
same aggregate. The analytic p-value assumes independence and would overstate
significance. Permuting the ``p_i`` labels *within* each run destroys the
utility-to-flag association while preserving both marginals and the run
structure, which is the null this claim actually needs.

No Bonferroni correction is applied to the Gate 2 decision (approved): Gate 2
is scored on the literal ``p < 0.05`` from docs/PLAN.md §12. Corrected values
are computed and reported separately as supplementary information.

Also implements decision A2:

* **Value-weighting factor VW** (primary, parameter-free) — the ratio of
  flag-weighted mean utility to unweighted mean utility. ``VW > 1`` means
  detectors disproportionately flag valuable clients.
* **VWEL** as a function of the ``sigma*b : c*W`` ratio, never at invented
  economic parameters.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import numpy.typing as npt
from scipy.stats import spearmanr

__all__ = [
    "DEFAULT_PERMUTATIONS",
    "AlphaResult",
    "RunCorrelation",
    "analyse_alpha",
    "fisher_z_mean",
    "partial_spearman",
    "value_weighting_factor",
    "vwel_ratio_curve",
]

DEFAULT_PERMUTATIONS = 10_000

_FISHER_CLIP = 1.0 - 1e-12


@dataclass(frozen=True)
class RunCorrelation:
    """Spearman correlation for a single ``(alpha, seed)`` run.

    Attributes:
        seed: The run's seed.
        rho: Spearman correlation between utility and false-flag rate.
        p_value: The analytic Spearman p-value, retained for reference only —
            it assumes independence that does not hold within a run.
        n_clients: Number of clients contributing to the correlation.
    """

    seed: int
    rho: float
    p_value: float
    n_clients: int


@dataclass(frozen=True)
class AlphaResult:
    """Aggregated statistics for one Dirichlet concentration.

    Attributes:
        alpha: Dirichlet concentration.
        detector: Detector whose false-flag rates were used.
        per_run: Per-seed correlations.
        rho_fisher: Fisher-z mean of the per-seed correlations — the primary
            point estimate.
        rho_mean: Arithmetic mean of per-seed correlations.
        rho_std: Standard deviation of per-seed correlations.
        p_permutation: One-sided within-run permutation p-value.
        rho_pooled: Pooled Spearman over all client observations (secondary).
        p_pooled: Analytic p-value of the pooled Spearman (secondary).
        rho_partial: Spearman partial correlation controlling for shard size.
        value_weighting: Value-weighting factor VW, pooled across seeds.
        n_observations: Total client observations pooled.
    """

    alpha: float
    detector: str
    per_run: tuple[RunCorrelation, ...]
    rho_fisher: float
    rho_mean: float
    rho_std: float
    p_permutation: float
    rho_pooled: float
    p_pooled: float
    rho_partial: float
    value_weighting: float
    n_observations: int


def fisher_z_mean(correlations: npt.NDArray[np.float64]) -> float:
    """Average correlations on the Fisher-z scale.

    Averaging raw correlations is biased because the sampling distribution of
    ``rho`` is skewed near the bounds; ``arctanh`` is the variance-stabilising
    transform.

    Args:
        correlations: Correlation coefficients, any of which may be NaN.

    Returns:
        The back-transformed mean, or NaN if no finite value is present.
    """
    finite = correlations[np.isfinite(correlations)]
    if finite.size == 0:
        return float("nan")
    clipped = np.clip(finite, -_FISHER_CLIP, _FISHER_CLIP)
    return float(np.tanh(np.arctanh(clipped).mean()))


def _spearman(
    x: npt.NDArray[np.float64], y: npt.NDArray[np.float64]
) -> tuple[float, float]:
    """Spearman correlation that degrades to NaN instead of raising."""
    if x.size < 3 or np.all(x == x[0]) or np.all(y == y[0]):
        # A constant vector has no ranks to correlate. This is a real case:
        # a detector that flags nobody gives every client p_i = 0.
        return float("nan"), float("nan")
    result = spearmanr(x, y)
    return float(result.statistic), float(result.pvalue)


def partial_spearman(
    x: npt.NDArray[np.float64],
    y: npt.NDArray[np.float64],
    control: npt.NDArray[np.float64],
) -> float:
    """Spearman partial correlation of ``x`` and ``y`` controlling for ``control``.

    Robustness analysis for risk R3: both leave-one-out utility and false-flag
    rate may be driven by shard size, in which case the headline correlation
    would reduce to "large clients are valuable and get flagged". Controlling
    for ``n_i`` separates the two readings.

    Args:
        x: First variable.
        y: Second variable.
        control: Variable to partial out.

    Returns:
        The partial correlation, or NaN when it is undefined.
    """
    r_xy, _ = _spearman(x, y)
    r_xz, _ = _spearman(x, control)
    r_yz, _ = _spearman(y, control)
    if not all(np.isfinite([r_xy, r_xz, r_yz])):
        return float("nan")
    denominator = np.sqrt((1.0 - r_xz**2) * (1.0 - r_yz**2))
    if denominator < 1e-12:
        return float("nan")
    return float((r_xy - r_xz * r_yz) / denominator)


def value_weighting_factor(
    utilities: npt.NDArray[np.float64], flag_rates: npt.NDArray[np.float64]
) -> float:
    """Compute the value-weighting factor VW (decision A2, primary metric).

    ``VW = [sum_i p_i u_i / sum_i p_i] / [(1/n) sum_i u_i]``

    ``VW > 1`` means flagging concentrates on high-utility clients — the
    anti-selectivity that N1 asserts. ``VW = 1`` means flagging is value
    neutral. The quantity is scale-free and needs no economic parameters, so it
    is computable in Phase 2 where ``sigma``, ``b``, ``c`` and ``W`` do not yet
    exist.

    Args:
        utilities: Per-client utility ``u_i``.
        flag_rates: Per-client false-flag rate ``p_i``.

    Returns:
        The factor, or NaN when no client was ever flagged or the unweighted
        mean utility is zero.
    """
    total_flag = flag_rates.sum()
    mean_utility = utilities.mean() if utilities.size else float("nan")
    if total_flag <= 0 or not np.isfinite(mean_utility) or abs(mean_utility) < 1e-15:
        return float("nan")
    weighted_mean = float((flag_rates * utilities).sum() / total_flag)
    return weighted_mean / float(mean_utility)


def vwel_ratio_curve(
    utilities: npt.NDArray[np.float64],
    flag_rates: npt.NDArray[np.float64],
    ratios: npt.NDArray[np.float64],
) -> npt.NDArray[np.float64]:
    """Value-weighted eviction loss as a function of ``sigma*b : c*W``.

    ``VWEL(mech) = L_mech * sum_i p_i * u_i``, with ``L_thr = sigma*b`` under
    threshold slashing and ``L_att = c*W`` under ATTEST-FL. The *ratio* of the
    two is therefore ``sigma*b / (c*W)`` — a property of the chosen economic
    parameters, which Phase 2 does not have. Rather than invent them, this
    returns the loss ratio across a supplied range so the region where
    threshold slashing is worse is stated explicitly.

    Args:
        utilities: Per-client utility ``u_i``.
        flag_rates: Per-client false-flag rate ``p_i``.
        ratios: Values of ``sigma*b / (c*W)`` to evaluate.

    Returns:
        ``VWEL_threshold / VWEL_attest`` at each ratio. With a common exposure
        term this equals the ratio itself; the exposure ``sum_i p_i u_i`` is
        returned scaled so the empirical magnitude is visible.
    """
    exposure = float((flag_rates * utilities).sum())
    return ratios * exposure


def _permutation_p_value(
    utilities_by_run: list[npt.NDArray[np.float64]],
    flags_by_run: list[npt.NDArray[np.float64]],
    observed: float,
    n_permutations: int,
    seed: int,
) -> float:
    """One-sided within-run permutation p-value for the Fisher-z mean.

    Args:
        utilities_by_run: Per-run utility vectors.
        flags_by_run: Per-run false-flag-rate vectors, aligned with utilities.
        observed: The observed Fisher-z mean correlation.
        n_permutations: Number of permutations.
        seed: RNG seed for reproducibility.

    Returns:
        ``(1 + #{permuted >= observed}) / (1 + n_permutations)``. The add-one
        correction keeps the p-value strictly positive, which is standard for
        Monte-Carlo permutation tests.
    """
    if not np.isfinite(observed):
        return float("nan")

    rng = np.random.default_rng(seed)
    at_least_as_extreme = 0
    for _ in range(n_permutations):
        permuted = np.empty(len(utilities_by_run), dtype=np.float64)
        for i, (u, p) in enumerate(zip(utilities_by_run, flags_by_run, strict=True)):
            shuffled = rng.permutation(p)
            permuted[i] = _spearman(u, shuffled)[0]
        if fisher_z_mean(permuted) >= observed:
            at_least_as_extreme += 1
    return (1.0 + at_least_as_extreme) / (1.0 + n_permutations)


def analyse_alpha(
    alpha: float,
    detector: str,
    utilities_by_run: list[npt.NDArray[np.float64]],
    flags_by_run: list[npt.NDArray[np.float64]],
    sizes_by_run: list[npt.NDArray[np.float64]],
    seeds: list[int],
    n_permutations: int = DEFAULT_PERMUTATIONS,
    permutation_seed: int = 0,
) -> AlphaResult:
    """Run the full A1 protocol for one alpha and one detector.

    Args:
        alpha: Dirichlet concentration.
        detector: Detector name.
        utilities_by_run: Per-run mean leave-one-out utility per client.
        flags_by_run: Per-run false-flag rate per client.
        sizes_by_run: Per-run shard size per client.
        seeds: Seeds aligned with the per-run lists.
        n_permutations: Permutation count.
        permutation_seed: RNG seed for the permutation null.

    Returns:
        The aggregated result.

    Raises:
        ValueError: If the per-run lists differ in length.
    """
    lengths = {
        len(utilities_by_run),
        len(flags_by_run),
        len(sizes_by_run),
        len(seeds),
    }
    if len(lengths) != 1:
        raise ValueError(f"per-run inputs differ in length: {lengths}")

    per_run: list[RunCorrelation] = []
    for seed, utilities, flags in zip(
        seeds, utilities_by_run, flags_by_run, strict=True
    ):
        rho, p_value = _spearman(utilities, flags)
        per_run.append(
            RunCorrelation(
                seed=seed, rho=rho, p_value=p_value, n_clients=int(utilities.size)
            )
        )

    rho_values = np.array([r.rho for r in per_run], dtype=np.float64)
    finite = rho_values[np.isfinite(rho_values)]
    rho_fisher = fisher_z_mean(rho_values)

    pooled_u = np.concatenate(utilities_by_run) if utilities_by_run else np.empty(0)
    pooled_p = np.concatenate(flags_by_run) if flags_by_run else np.empty(0)
    pooled_n = np.concatenate(sizes_by_run) if sizes_by_run else np.empty(0)
    rho_pooled, p_pooled = _spearman(pooled_u, pooled_p)

    return AlphaResult(
        alpha=alpha,
        detector=detector,
        per_run=tuple(per_run),
        rho_fisher=rho_fisher,
        rho_mean=float(finite.mean()) if finite.size else float("nan"),
        rho_std=float(finite.std(ddof=0)) if finite.size else float("nan"),
        p_permutation=_permutation_p_value(
            utilities_by_run,
            flags_by_run,
            rho_fisher,
            n_permutations,
            permutation_seed,
        ),
        rho_pooled=rho_pooled,
        p_pooled=p_pooled,
        rho_partial=partial_spearman(pooled_u, pooled_p, pooled_n),
        value_weighting=value_weighting_factor(pooled_u, pooled_p),
        n_observations=int(pooled_u.size),
    )
