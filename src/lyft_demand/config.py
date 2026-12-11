"""Paths, feature lists and split dates shared by every pipeline step.

All paths are relative to the repository root, so run the pipeline from there
(``make data``, ``python -m lyft_demand.features`` ...).
"""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

DATA_DIR = ROOT / "data"
MONTHLY_COUNTS_DIR = DATA_DIR / "monthly_counts"
ZONE_LOOKUP = DATA_DIR / "taxi_zone_lookup.csv"
PANEL = DATA_DIR / "zone_hour_panel.parquet"
WEATHER = DATA_DIR / "weather.parquet"
FEATURES_FILE = DATA_DIR / "features.parquet"

MODELS_DIR = ROOT / "models"
MODEL_FILE = MODELS_DIR / "lgbm_demand.txt"
SERVING_DIR = ROOT / "serving"
FIGURES_DIR = ROOT / "figures"

TLC_BASE_URL = "https://d37ci6vzurychx.cloudfront.net"
LYFT_LICENSE = "HV0005"

# Panel covers 2024-01-01 .. 2025-12-31, hourly, New York local time
PANEL_START = "2024-01-01"
PANEL_END = "2026-01-01"

# Time-based split: never shuffle, the model must not see the future
VALID_START = "2025-09-01"
TEST_START = "2025-10-01"

TARGET = "n_requests"

# Features of the deployed model. Every lag is at least 24 h old because
# forecasts are made one day ahead.
FEATURES = [
    "zone_id",
    "hour_of_day",
    "dow",
    "hour_of_week",
    "month",
    "is_holiday",
    "is_special",
    "holiday_season",
    "lag_168_offday",
    "lag_24",
    "lag_168",
    "lag_336",
    "roll_mean_168",
]
MULTIWEEK_FEATURES = ["lag_504", "lag_672", "same_hour_mean_4w"]
WEATHER_FEATURES = ["temperature_2m", "precipitation", "snowfall"]


def zone_shapes_path() -> Path:
    """Path of the taxi zone shapefile, wherever the zip was extracted under data/."""
    matches = sorted(DATA_DIR.glob("taxi_zones/**/taxi_zones.shp")) or sorted(
        DATA_DIR.glob("**/taxi_zones.shp")
    )
    if not matches:
        raise FileNotFoundError("taxi_zones.shp not found under data/; run `make data` first")
    return matches[0]
