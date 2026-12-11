"""Simplify the taxi zone shapes to a small GeoJSON for the dashboard map.

python -m lyft_demand.geo
"""

import geopandas as gpd

from lyft_demand.config import SERVING_DIR, zone_shapes_path


def main() -> None:
    geo = gpd.read_file(zone_shapes_path())
    geo = geo.to_crs(epsg=4326)
    geo["geometry"] = geo.geometry.simplify(0.0002, preserve_topology=True)
    geo = geo[["LocationID", "geometry"]].rename(columns={"LocationID": "zone_id"})

    out = SERVING_DIR / "taxi_zones.geojson"
    geo.to_file(out, driver="GeoJSON")
    print(f"{len(geo)} shapes, {out.stat().st_size / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
