"""Train the LightGBM demand model, compare with naive baselines, save it.

Train Jan 2024 - Aug 2025, validate Sep 2025 (early stopping only),
test Oct - Dec 2025.

    python -m lyft_demand.modeling.train
"""

import lightgbm as lgb
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from lyft_demand.config import (
    FEATURES,
    FEATURES_FILE,
    FIGURES_DIR,
    MODEL_FILE,
    TARGET,
    TEST_START,
    VALID_START,
)
from lyft_demand.metrics import mae, rmse, wape


def time_split(df: pd.DataFrame):
    train = df[df["ts"] < VALID_START]
    valid = df[(df["ts"] >= VALID_START) & (df["ts"] < TEST_START)]
    test = df[df["ts"] >= TEST_START]
    return train, valid, test


def report(name: str, y, pred) -> None:
    print(
        f"{name:22s} MAE={mae(y, pred):6.2f}  RMSE={rmse(y, pred):7.2f}  WAPE={wape(y, pred):5.1f}%"
    )


def main() -> None:
    df = pd.read_parquet(FEATURES_FILE)
    df = df.dropna(subset=["lag_336", "roll_mean_168"])  # first two weeks have no lag history
    df["zone_id"] = df["zone_id"].astype("category")

    train, valid, test = time_split(df)
    print(f"train={len(train):,}  valid={len(valid):,}  test={len(test):,}")

    y_test = test[TARGET].values
    report("baseline: yesterday", y_test, test["lag_24"].values)
    report("baseline: last week", y_test, test["lag_168"].values)

    model = lgb.LGBMRegressor(
        objective="poisson",
        n_estimators=2000,
        learning_rate=0.05,
        num_leaves=63,
        verbose=-1,
    )
    model.fit(
        train[FEATURES],
        train[TARGET],
        eval_set=[(valid[FEATURES], valid[TARGET])],
        callbacks=[lgb.early_stopping(100), lgb.log_evaluation(100)],
    )

    pred = model.predict(test[FEATURES])
    report("LightGBM", y_test, pred)

    imp = pd.Series(model.booster_.feature_importance("gain"), index=FEATURES)
    print((imp / imp.sum() * 100).sort_values(ascending=False).round(1))

    MODEL_FILE.parent.mkdir(exist_ok=True)
    model.booster_.save_model(str(MODEL_FILE))

    # Error analysis: worst days, and Midtown during Thanksgiving week
    test = test.assign(pred=pred, abs_err=np.abs(test[TARGET] - pred))
    daily = test.groupby(test["ts"].dt.date).agg(err=("abs_err", "sum"), y=(TARGET, "sum"))
    daily["wape"] = daily["err"] / daily["y"] * 100
    print(daily["wape"].sort_values(ascending=False).head(8).round(1))

    zone = test[
        (test["zone_id"] == 161) & (test["ts"] >= "2025-11-23") & (test["ts"] < "2025-11-30")
    ]
    plt.figure(figsize=(12, 4))
    plt.plot(zone["ts"], zone[TARGET], label="actual")
    plt.plot(zone["ts"], zone["pred"], label="predicted")
    plt.legend()
    plt.title("Midtown Center, Thanksgiving week 2025")
    plt.tight_layout()
    FIGURES_DIR.mkdir(exist_ok=True)
    plt.savefig(FIGURES_DIR / "thanksgiving_midtown.png")


if __name__ == "__main__":
    main()
