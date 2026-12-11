"""Lyft requests by hour of day and by weekday, Q1 2025."""

from lyft_demand.db import get_con

# Views over the Q1 2025 Parquet files; data is not loaded into memory
con = get_con()

# 1. Requests by hour of day
print(
    con.sql("""
    SELECT
        EXTRACT(hour FROM request_datetime) AS hour,
        COUNT(*) AS n_requests
    FROM trips
    WHERE hvfhs_license_num = 'HV0005'
    GROUP BY hour
    ORDER BY hour
""")
    .df()
    .to_string()
)

# 2. Requests by weekday name
print(
    con.sql("""
    SELECT
        dayname(request_datetime) AS day,
        COUNT(*) AS n_requests
    FROM trips
    WHERE hvfhs_license_num = 'HV0005'
    GROUP BY day
    ORDER BY day
""")
    .df()
    .to_string()
)


# 3. Average Lyft requests per weekday
print(
    con.sql("""
    SELECT
        isodow(request_datetime) AS dow,
        dayname(request_datetime) AS day,
        COUNT(*) AS n_requests,
        COUNT(DISTINCT CAST(request_datetime AS DATE)) AS n_days,
        ROUND(COUNT(*) / COUNT(DISTINCT CAST(request_datetime AS DATE))) AS avg_per_day
    FROM trips
    WHERE hvfhs_license_num = 'HV0005'
    GROUP BY dow, day
    ORDER BY dow
""")
    .df()
    .to_string()
)
