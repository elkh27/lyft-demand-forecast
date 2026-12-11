"""Build the complete zone x hour panel, with zero-demand hours as explicit rows.

Without the full grid the model would never learn that demand can be zero,
and lag features would point to the wrong hours.

    python -m lyft_demand.data.panel
"""

import duckdb

from lyft_demand.config import MONTHLY_COUNTS_DIR, PANEL, PANEL_END, PANEL_START, ZONE_LOOKUP

# 1 = Newark (EWR), 264/265 = unknown zones
EXCLUDED_ZONES = (1, 264, 265)


def main() -> None:
    con = duckdb.connect()

    # 1. Combine monthly files
    con.sql(f"""
        CREATE TABLE counts AS
        SELECT hour, zone_id, SUM(n_requests) AS n_requests
        FROM read_parquet('{MONTHLY_COUNTS_DIR}/*.parquet')
        WHERE hour >= '{PANEL_START}' AND hour < '{PANEL_END}'
        GROUP BY ALL
    """)

    # 2. Every hour x zone combination
    con.sql(f"""
        CREATE TABLE grid AS
        SELECT h.hour, z.LocationID AS zone_id
        FROM generate_series(
            TIMESTAMP '{PANEL_START}',
            TIMESTAMP '{PANEL_END}' - INTERVAL 1 HOUR,
            INTERVAL 1 HOUR
        ) AS h(hour)
        CROSS JOIN (
            SELECT LocationID
            FROM read_csv_auto('{ZONE_LOOKUP}')
            WHERE LocationID NOT IN {EXCLUDED_ZONES}
        ) AS z
    """)

    # 3. Join counts and fill gaps with zero
    con.sql(f"""
        COPY (
            SELECT g.hour, g.zone_id,
                   COALESCE(c.n_requests, 0) AS n_requests
            FROM grid g
            LEFT JOIN counts c USING (hour, zone_id)
            ORDER BY g.zone_id, g.hour
        ) TO '{PANEL}' (FORMAT parquet)
    """)

    print(f"Saved {PANEL}")


if __name__ == "__main__":
    main()
