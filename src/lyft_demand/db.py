"""DuckDB views over the raw Q1 2025 trips, used by the exploratory analysis."""

import duckdb

from lyft_demand.config import DATA_DIR, LYFT_LICENSE, ZONE_LOOKUP


def get_con() -> duckdb.DuckDBPyConnection:
    con = duckdb.connect()
    con.sql(f"""
        CREATE VIEW trips AS
        SELECT * FROM read_parquet('{DATA_DIR}/fhvhv_tripdata_*.parquet')
    """)
    con.sql(f"""
        CREATE VIEW zones AS
        SELECT * FROM read_csv_auto('{ZONE_LOOKUP}')
    """)
    # Lyft only, and only requests inside the three-month window
    con.sql(f"""
        CREATE VIEW lyft AS
        SELECT * FROM trips
        WHERE hvfhs_license_num = '{LYFT_LICENSE}'
          AND request_datetime >= '2025-01-01'
          AND request_datetime <  '2025-04-01'
    """)
    return con
