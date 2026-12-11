"""Do multi-week lags or weather improve the model? Compared on the validation month."""

import lightgbm as lgb
import pandas as pd

from lyft_demand.config import FEATURES as BASE
from lyft_demand.config import FEATURES_FILE, MULTIWEEK_FEATURES, WEATHER_FEATURES
from lyft_demand.metrics import mae, wape
from lyft_demand.modeling.train import time_split

df = pd.read_parquet(FEATURES_FILE)
df = df.dropna(subset=["lag_672", "roll_mean_168"])
df["zone_id"] = df["zone_id"].astype("category")

MULTIWEEK = MULTIWEEK_FEATURES
WEATHER = WEATHER_FEATURES

experiments = {
    "base": BASE,
    "+multiweek": BASE + MULTIWEEK,
    "+weather": BASE + WEATHER,
    "+both": BASE + MULTIWEEK + WEATHER,
}

train, valid, _ = time_split(df)
y = valid["n_requests"].values
rainy = (valid["precipitation"] > 0.5).values
print(f"rainy hours in validation: {rainy.sum() // 262}")

for name, feats in experiments.items():
    model = lgb.LGBMRegressor(
        objective="poisson", n_estimators=1000, learning_rate=0.1, num_leaves=63, verbose=-1
    )
    model.fit(
        train[feats],
        train["n_requests"],
        eval_set=[(valid[feats], valid["n_requests"])],
        callbacks=[lgb.early_stopping(50, verbose=False)],
    )
    pred = model.predict(valid[feats])
    print(
        f"{name:12s} MAE={mae(y, pred):5.2f}  WAPE={wape(y, pred):5.2f}%  "
        f"WAPE rainy={wape(y[rainy], pred[rainy]):5.2f}%"
    )
