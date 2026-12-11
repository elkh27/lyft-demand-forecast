"""Download the zone lookup, zone shapes and Q1 2025 trips from NYC TLC.

The Q1 2025 raw trips are kept for the exploratory analysis in analysis/.
All other months are downloaded in ``monthly_counts.py``, which aggregates
each month and deletes the raw file to save disk space.

    python -m lyft_demand.data.download
"""

import urllib.request
import zipfile

from lyft_demand.config import DATA_DIR, TLC_BASE_URL, ZONE_LOOKUP

EXPLORATION_MONTHS = ["2025-01", "2025-02", "2025-03"]


def main() -> None:
    DATA_DIR.mkdir(exist_ok=True)

    for month in EXPLORATION_MONTHS:
        out = DATA_DIR / f"fhvhv_tripdata_{month}.parquet"
        if not out.exists():
            print(f"Downloading trips {month} ...")
            urllib.request.urlretrieve(
                f"{TLC_BASE_URL}/trip-data/fhvhv_tripdata_{month}.parquet", out
            )

    if not ZONE_LOOKUP.exists():
        print("Downloading zone lookup ...")
        urllib.request.urlretrieve(f"{TLC_BASE_URL}/misc/taxi_zone_lookup.csv", ZONE_LOOKUP)

    shapes_zip = DATA_DIR / "taxi_zones.zip"
    if not shapes_zip.exists():
        print("Downloading zone shapes ...")
        urllib.request.urlretrieve(f"{TLC_BASE_URL}/misc/taxi_zones.zip", shapes_zip)

    shapes_dir = DATA_DIR / "taxi_zones"
    if not shapes_dir.exists():
        with zipfile.ZipFile(shapes_zip) as z:
            z.extractall(shapes_dir)

    print("Done")


if __name__ == "__main__":
    main()
