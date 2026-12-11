"""Export the small files the API serves: Q4 2025 features and the zone list.

Also checks that the saved model reproduces the test WAPE from training.

    python -m lyft_demand.serving_data
"""

import lightgbm as lgb
import pandas as pd

from lyft_demand.config import (
    FEATURES,
    FEATURES_FILE,
    MODEL_FILE,
    SERVING_DIR,
    TARGET,
    TEST_START,
    ZONE_LOOKUP,
)
from lyft_demand.metrics import wape

EXPECTED_WAPE = 18.9


def main() -> None:
    df = pd.read_parquet(FEATURES_FILE, columns=["ts", TARGET] + FEATURES)
    df = df[df["ts"] >= TEST_START].reset_index(drop=True)

    SERVING_DIR.mkdir(exist_ok=True)
    features_out = SERVING_DIR / "features_q4_2025.parquet"
    df.to_parquet(features_out, index=False, compression="zstd")

    zones = pd.read_csv(ZONE_LOOKUP).rename(
        columns={"LocationID": "zone_id", "Borough": "borough", "Zone": "zone"}
    )
    zones = zones[zones["zone_id"].isin(df["zone_id"].unique())][["zone_id", "borough", "zone"]]
    zones.to_csv(SERVING_DIR / "zones.csv", index=False)

    booster = lgb.Booster(model_file=str(MODEL_FILE))
    X = df[FEATURES].copy()
    X["zone_id"] = X["zone_id"].astype("category")
    pred = booster.predict(X)

    print(f"rows={len(df):,}  zones={len(zones)}")
    print(f"file size: {features_out.stat().st_size / 1e6:.1f} MB")
    print(f"WAPE check: {wape(df[TARGET], pred):.1f}%  (expected {EXPECTED_WAPE}%)")


if __name__ == "__main__":
    main()
