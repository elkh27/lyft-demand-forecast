"""Power analysis by simulation on real trips, and the simulated experiment.

For each candidate design the experiment is repeated many times with a new random
assignment. Three questions per design:
  - false positive rate: with no effect, how often is it called significant? (should be ~5%)
  - power: with a true +2% lift, how often is it detected? (target 80%)
  - carryover bias: if 30% of the lift spills into the next hour, how wrong is the estimate?

Then the chosen design is run once with a +3% lift and saved for Thursday's analysis.

    python -m lyft_demand.experiment.power
"""

import argparse
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from lyft_demand.config import DATA_DIR, FIGURES_DIR, PANEL, ROOT, SERVING_DIR
from lyft_demand.experiment.switchback import (
    BLOCK_HOURS,
    CARRYOVER,
    EXPERIMENT_DAYS,
    EXPERIMENT_START,
    MDE_LIFT,
    SEED,
    TRUE_LIFT,
    add_effect,
    assign,
    carryover_hours,
    estimate,
    make_clusters,
    per_block,
    to_hours,
    zone_centroids,
)

REPORT_DIR = ROOT / "reports" / "experiment"
EXPERIMENT_FILE = DATA_DIR / "experiment" / "simulated_experiment.parquet"

# (randomization unit, block length in hours)
DESIGNS = [("cluster", 1), ("cluster", 2), ("cluster", 4), ("zone", 2)]


def load_windows(panel: pd.DataFrame, start: str, days: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Zone x hour trips for the experiment, and for the week before it (covariate)."""
    start = pd.Timestamp(start)
    if start.dayofweek != 0:
        raise ValueError("the experiment must start on a Monday")
    pivot = panel.pivot(index="zone_id", columns="hour", values="n_requests")

    hours = pd.date_range(start, periods=days * 24, freq="h")
    pre_hours = pd.date_range(start - pd.Timedelta(days=7), periods=168, freq="h")
    missing = hours.union(pre_hours).difference(pivot.columns)
    if len(missing):
        raise ValueError(f"{len(missing)} hours missing from the panel, first {missing[0]}")

    # Same hour of the week in the pre-experiment week, repeated for every experiment week
    pre = pivot[pre_hours].to_numpy()
    pre = np.tile(pre, (1, days // 7 + 1))[:, : days * 24]
    return pivot[hours], pd.DataFrame(pre, index=pivot.index, columns=hours)


def run_power(units: dict, n_days: int, n_sims: int, seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    for unit, block_hours in DESIGNS:
        trips, pre = units[unit]
        y0 = per_block(trips, block_hours)
        x = per_block(pre, block_hours)
        for sim in range(n_sims):
            treated = assign(len(trips), n_days, block_hours, rng)
            outcomes = {
                "null": y0,
                "effect": per_block(
                    add_effect(trips, treated, block_hours, MDE_LIFT, rng), block_hours
                ),
                "carryover": per_block(
                    add_effect(trips, treated, block_hours, MDE_LIFT, rng, carryover=CARRYOVER),
                    block_hours,
                ),
            }
            for cuped in (False, True):
                for scenario, y in outcomes.items():
                    r = estimate(y, treated, x if cuped else None)
                    rows.append(
                        {
                            "unit": unit,
                            "block_hours": block_hours,
                            "cuped": cuped,
                            "scenario": scenario,
                            "sim": sim,
                            "lift": r["lift"],
                            "se_lift": r["se"] / r["control_mean"],
                            "significant": r["p_value"] < 0.05,
                        }
                    )
    sims = pd.DataFrame(rows)

    keys = ["unit", "block_hours", "cuped"]
    by = sims.groupby(keys + ["scenario"])
    summary = pd.DataFrame(
        {
            "false_positive_rate": by["significant"].mean().xs("null", level="scenario"),
            "power": by["significant"].mean().xs("effect", level="scenario"),
            # Smallest lift detectable with 80% power: (t_0.975 + t_0.80) x SE, using z values
            "mde_pct": by["se_lift"].median().xs("effect", level="scenario") * (1.96 + 0.84) * 100,
            "carryover_bias_pct_points": (
                by["lift"].mean().xs("carryover", level="scenario") - MDE_LIFT
            )
            * 100,
        }
    ).reset_index()
    summary["n_units"] = summary["unit"].map({u: len(t) for u, (t, _) in units.items()})
    summary["n_blocks"] = summary["block_hours"].map(lambda b: n_days * 24 // b)
    return summary.round(3)


def plot_power(summary: pd.DataFrame) -> None:
    labels = [f"{u}, {b} h blocks" for u, b in DESIGNS]
    fig, ax = plt.subplots(figsize=(8, 3.6), layout="constrained")
    width = 0.38
    for i, (cuped, colour) in enumerate([(False, "#b8bec9"), (True, "#2563eb")]):
        part = summary[summary["cuped"] == cuped].set_index(["unit", "block_hours"])
        values = [part.loc[d, "power"] * 100 for d in DESIGNS]
        bars = ax.barh(
            np.arange(len(DESIGNS)) + (i - 0.5) * width,
            values,
            height=width,
            color=colour,
            label="with CUPED" if cuped else "without CUPED",
        )
        ax.bar_label(bars, fmt="%.0f%%", padding=3, fontsize=9)
    ax.axvline(80, color="#111", linestyle="--", linewidth=1)
    ax.text(81, len(DESIGNS) - 0.45, "80% target", fontsize=9, va="center")
    ax.set_yticks(np.arange(len(DESIGNS)), labels)
    ax.invert_yaxis()
    ax.set_xlim(0, 110)
    ax.set_xlabel(f"Power to detect a +{MDE_LIFT:.0%} lift in trips per hour")
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2, frameon=False, fontsize=9)
    ax.spines[["top", "right"]].set_visible(False)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURES_DIR / "experiment_power.png", dpi=160)


def save_experiment(clusters, trips, pre, n_days: int, seed: int) -> dict:
    """Run the chosen design once with the true lift and save it for the analysis."""
    rng = np.random.default_rng(seed + 1)
    treated = assign(len(trips), n_days, BLOCK_HOURS, rng)
    observed = add_effect(trips.to_numpy(), treated, BLOCK_HOURS, TRUE_LIFT, rng, CARRYOVER)

    hours = trips.columns
    out = pd.DataFrame(
        {
            "cluster": np.repeat(trips.index, len(hours)),
            "hour": np.tile(hours, len(trips)),
            "block": np.tile(np.arange(len(hours)) // BLOCK_HOURS, len(trips)),
            "treated": to_hours(treated, BLOCK_HOURS).ravel(),
            "n_requests": observed.ravel(),
            "n_requests_pre": pre.to_numpy().ravel(),
            "carryover_hour": carryover_hours(treated, BLOCK_HOURS).ravel(),
        }
    )
    borough = clusters.groupby("cluster")["borough"].first()
    out["borough"] = out["cluster"].map(borough)
    EXPERIMENT_FILE.parent.mkdir(parents=True, exist_ok=True)
    out.to_parquet(EXPERIMENT_FILE, index=False)
    return {
        "true_lift": TRUE_LIFT,
        "carryover_share": CARRYOVER,
        "design": f"{len(trips)} clusters x {BLOCK_HOURS} h blocks",
        "rows": len(out),
        "treated_share": round(float(out["treated"].mean()), 3),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--start", default=EXPERIMENT_START, help="first day (a Monday)")
    parser.add_argument("--days", type=int, default=EXPERIMENT_DAYS)
    parser.add_argument("--sims", type=int, default=300, help="repetitions per design")
    parser.add_argument("--panel", default=str(PANEL))
    args = parser.parse_args()

    panel = pd.read_parquet(args.panel, columns=["hour", "zone_id", "n_requests"])
    trips, pre = load_windows(panel, args.start, args.days)

    # Clusters use only pre-experiment demand, so they cannot depend on the outcome
    zones = (
        pd.read_csv(SERVING_DIR / "zones.csv")
        .merge(zone_centroids(), on="zone_id")
        .merge(pre.sum(axis=1).rename("demand"), left_on="zone_id", right_index=True)
    )
    clusters = zones.assign(cluster=zones["zone_id"].map(make_clusters(zones)))
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    clusters[["zone_id", "zone", "borough", "cluster"]].to_csv(
        REPORT_DIR / "clusters.csv", index=False
    )

    by_cluster = clusters.set_index("zone_id")["cluster"]
    cluster_trips = trips.groupby(by_cluster).sum()
    cluster_pre = pre.groupby(by_cluster).sum()
    units = {
        "cluster": (cluster_trips.to_numpy(float), cluster_pre.to_numpy(float)),
        "zone": (trips.to_numpy(float), pre.to_numpy(float)),
    }
    print(
        f"{len(trips)} zones in {len(cluster_trips)} clusters, "
        f"{args.days} days from {args.start}, {args.sims} simulations per design"
    )

    summary = run_power(units, args.days, args.sims, SEED)
    summary.to_csv(REPORT_DIR / "power.csv", index=False)
    plot_power(summary)
    print(summary.drop(columns=["n_blocks"]).to_string(index=False))

    truth = save_experiment(clusters, cluster_trips, cluster_pre, args.days, SEED)
    (REPORT_DIR / "simulation_truth.json").write_text(json.dumps(truth, indent=2) + "\n")
    print(f"\nSimulated experiment -> {EXPERIMENT_FILE}")


if __name__ == "__main__":
    main()
