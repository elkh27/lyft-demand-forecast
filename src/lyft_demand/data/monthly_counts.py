"""Download each month of HVFHV trips and aggregate Lyft requests to zone x hour.

The raw month (~500 MB) is deleted after aggregation, so the ~12 GB of raw
data never has to sit on disk at once. Months already aggregated are skipped.

    python -m lyft_demand.data.monthly_counts
"""

import urllib.request

import duckdb

from lyft_demand.config import DATA_DIR, LYFT_LICENSE, MONTHLY_COUNTS_DIR, TLC_BASE_URL

MONTHS = [f"{y}-{m:02d}" for y in (2024, 2025) for m in range(1, 13)]


def main() -> None:
    MONTHLY_COUNTS_DIR.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect()

    for month in MONTHS:
        out = MONTHLY_COUNTS_DIR / f"counts_{month}.parquet"
        if out.exists():
            print(f"{month}: already done")
            continue

        raw = DATA_DIR / f"fhvhv_tripdata_{month}.parquet"
        keep_raw = raw.exists()  # keep files downloaded earlier
        if not raw.exists():
            print(f"{month}: downloading ...")
            urllib.request.urlretrieve(
                f"{TLC_BASE_URL}/trip-data/fhvhv_tripdata_{month}.parquet", raw
            )

        con.sql(f"""
            COPY (
                SELECT date_trunc('hour', request_datetime) AS hour,
                       PULocationID AS zone_id,
                       COUNT(*) AS n_requests
                FROM read_parquet('{raw}')
                WHERE hvfhs_license_num = '{LYFT_LICENSE}'
                GROUP BY ALL
            ) TO '{out}' (FORMAT parquet)
        """)

        if not keep_raw:
            raw.unlink()
        print(f"{month}: done")


if __name__ == "__main__":
    main()
