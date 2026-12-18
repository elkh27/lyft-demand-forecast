"""Analyse the simulated switchback as if the true effect were unknown.

Steps, in the order an analyst would run them:
  1. balance: did the two arms already differ before the experiment?
  2. the effect with and without CUPED, with 95% confidence intervals
  3. randomization inference as a check that does not rely on standard-error formulas
  4. robustness: drop the first hour of each block (carryover) and split by week (novelty)
  5. heterogeneous effects by borough and by demand tier
Only at the end is the estimate compared with the true lift used in the simulation.

    python -m lyft_demand.experiment.analyze
"""

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from lyft_demand.config import FIGURES_DIR
from lyft_demand.experiment.power import EXPERIMENT_FILE, REPORT_DIR
from lyft_demand.experiment.switchback import BLOCK_HOURS, MDE_LIFT, SEED, assign, estimate

N_PERMUTATIONS = 1000
MIN_CLUSTERS = 3  # fewer clusters than this cannot give a clustered standard error


def to_arrays(df: pd.DataFrame, drop_first_hour: bool = False):
    """(cluster, block) arrays: trips per hour, pre-period trips per hour, treatment."""
    df = df.sort_values(["cluster", "hour"])
    if drop_first_hour:
        df = df[df.groupby(["cluster", "block"]).cumcount() > 0]
    agg = df.groupby(["cluster", "block"]).agg(
        y=("n_requests", "mean"), x=("n_requests_pre", "mean"), treated=("treated", "first")
    )
    return (
        agg["y"].unstack().to_numpy(float),
        agg["x"].unstack().to_numpy(float),
        agg["treated"].unstack().to_numpy(bool),
    )


def row(name: str, group: str, r: dict, n_clusters: int) -> dict:
    return {
        "analysis": name,
        "group": group,
        "lift_pct": r["lift"] * 100,
        "ci_low_pct": r["ci_low"] * 100,
        "ci_high_pct": r["ci_high"] * 100,
        "p_value": r["p_value"],
        "n_clusters": n_clusters,
    }


def randomization_p_value(y, x, treated, rng) -> tuple[float, np.ndarray]:
    """Share of re-randomized assignments with an effect at least as large as the observed one."""
    n_clusters, n_blocks = treated.shape
    n_days = n_blocks * BLOCK_HOURS // 24
    observed = estimate(y, treated, x)["effect"]
    null = np.array(
        [
            estimate(y, assign(n_clusters, n_days, BLOCK_HOURS, rng), x)["effect"]
            for _ in range(N_PERMUTATIONS)
        ]
    )
    p = (1 + (np.abs(null) >= abs(observed)).sum()) / (N_PERMUTATIONS + 1)
    return float(p), null


def analyse(df: pd.DataFrame, seed: int = SEED) -> tuple[pd.DataFrame, dict]:
    y, x, treated = to_arrays(df)
    n_clusters, n_blocks = treated.shape
    rows = []

    balance = estimate(x, treated)
    rows.append(row("Balance (pre-period, should be 0)", "all", balance, n_clusters))

    plain = estimate(y, treated)
    cuped = estimate(y, treated, x)
    rows.append(row("Without CUPED", "all", plain, n_clusters))
    rows.append(row("With CUPED (main result)", "all", cuped, n_clusters))

    y2, x2, t2 = to_arrays(df, drop_first_hour=True)
    rows.append(row("Drop first hour of each block", "all", estimate(y2, t2, x2), n_clusters))

    week = np.arange(n_blocks) // (168 // BLOCK_HOURS)
    for w in np.unique(week):
        cols = week == w
        r = estimate(y[:, cols], treated[:, cols], x[:, cols])
        rows.append(row(f"Week {w + 1}", "all", r, n_clusters))

    # Subgroups: clusters never cross a borough, so each cluster has one borough
    borough = df.groupby("cluster")["borough"].first().sort_index().to_numpy()
    tier = pd.qcut(x.mean(axis=1), 3, labels=["low", "middle", "high"]).astype(str)
    for name, labels in [("Borough", borough), ("Demand tier", tier)]:
        for g in pd.unique(labels):
            keep = labels == g
            if keep.sum() >= MIN_CLUSTERS:
                r = estimate(y[keep], treated[keep], x[keep])
                rows.append(row(name, g, r, int(keep.sum())))

    p_ri, null = randomization_p_value(y, x, treated, np.random.default_rng(seed + 2))
    summary = {
        "lift_pct": round(cuped["lift"] * 100, 2),
        "ci_95_pct": [round(cuped["ci_low"] * 100, 2), round(cuped["ci_high"] * 100, 2)],
        "p_value": round(float(cuped["p_value"]), 4),
        "randomization_p_value": round(p_ri, 4),
        "variance_reduction_cuped_pct": round((1 - (cuped["se"] / plain["se"]) ** 2) * 100, 1),
        "ci_width_without_cuped_pct": round((plain["ci_high"] - plain["ci_low"]) * 100, 2),
        "ci_width_with_cuped_pct": round((cuped["ci_high"] - cuped["ci_low"]) * 100, 2),
        "balance_p_value": round(float(balance["p_value"]), 3),
        "decision": decide(cuped),
        "null_effect_sd": float(null.std()),
    }
    return pd.DataFrame(rows).round(4), summary


def decide(r: dict) -> str:
    """Decision rule from docs/design.md (guardrails are not simulated)."""
    if r["ci_low"] > 0 and r["lift"] >= MDE_LIFT:
        return "launch: CI above 0 and lift at least the +2% threshold (guardrails not simulated)"
    if r["ci_low"] > 0:
        return "do not launch yet: positive but below the +2% threshold"
    return "do not launch: no significant lift"


def plot(results: pd.DataFrame, true_lift_pct: float) -> None:
    shown = results[~results["analysis"].str.startswith("Balance")].reset_index(drop=True)
    labels = [
        a if g == "all" else f"{a}: {g}"
        for a, g in zip(shown["analysis"], shown["group"], strict=True)
    ]
    main = shown["analysis"].str.startswith("With CUPED")

    fig, ax = plt.subplots(figsize=(8, 0.42 * len(shown) + 1.2), layout="constrained")
    pos = np.arange(len(shown))
    ax.errorbar(
        shown["lift_pct"],
        pos,
        xerr=[shown["lift_pct"] - shown["ci_low_pct"], shown["ci_high_pct"] - shown["lift_pct"]],
        fmt="none",
        ecolor="#9aa3b2",
        capsize=3,
    )
    ax.scatter(shown["lift_pct"], pos, c=np.where(main, "#2563eb", "#4b5563"), zorder=3, s=28)
    ax.axvline(0, color="#111", linewidth=0.8)
    ax.axvline(
        MDE_LIFT * 100, color="#d97706", linestyle=":", linewidth=1.2, label="+2% success threshold"
    )
    ax.axvline(
        true_lift_pct,
        color="#16a34a",
        linestyle="--",
        linewidth=1.2,
        label=f"true lift (+{true_lift_pct:g}%)",
    )
    ax.set_yticks(pos, labels)
    ax.invert_yaxis()
    ax.set_xlabel("Lift in trips per hour, % (95% CI)")
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2, frameon=False, fontsize=9)
    ax.spines[["top", "right"]].set_visible(False)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURES_DIR / "experiment_results.png", dpi=160)


def main() -> None:
    df = pd.read_parquet(EXPERIMENT_FILE)
    results, summary = analyse(df)

    # Only now look at the truth used in the simulation
    truth = json.loads((REPORT_DIR / "simulation_truth.json").read_text())
    true_pct = truth["true_lift"] * 100
    summary["true_lift_pct"] = true_pct
    summary["ci_contains_truth"] = bool(
        summary["ci_95_pct"][0] <= true_pct <= summary["ci_95_pct"][1]
    )
    summary.pop("null_effect_sd")

    results.to_csv(REPORT_DIR / "results.csv", index=False)
    (REPORT_DIR / "results.json").write_text(json.dumps(summary, indent=2) + "\n")
    plot(results, true_pct)
    print(results.to_string(index=False))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
