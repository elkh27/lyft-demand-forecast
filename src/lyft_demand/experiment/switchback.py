"""Building blocks of the switchback experiment: zone clusters, random assignment,
the simulated treatment effect and the estimator.

Everything works on arrays shaped (units, hours) so the power analysis can repeat
the whole experiment hundreds of times in seconds.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from lyft_demand.config import SERVING_DIR

# Settings fixed in docs/design.md
EXPERIMENT_START = "2025-09-15"  # Monday
EXPERIMENT_DAYS = 14
N_CLUSTERS = 40
BLOCK_HOURS = 2
TRUE_LIFT = 0.03  # effect injected into the experiment analysed on Thursday
MDE_LIFT = 0.02  # success threshold: the effect the design must detect
CARRYOVER = 0.3  # share of the lift that spills into the hour after a treated block
SEED = 2025

# JFK and LaGuardia get their own clusters (Newark is not in the panel)
AIRPORTS = (132, 138)
# Degrees of longitude are shorter than degrees of latitude at New York's latitude
LON_SCALE = np.cos(np.radians(40.7))


# ---------- Clusters ----------


def _ring_centroid(ring: np.ndarray) -> tuple[float, float, float]:
    """Area and centroid of a polygon ring (shoelace formula)."""
    x, y = ring[:, 0], ring[:, 1]
    cross = x * np.roll(y, -1) - np.roll(x, -1) * y
    area = cross.sum() / 2
    if area == 0:
        return 0.0, float(x.mean()), float(y.mean())
    cx = ((x + np.roll(x, -1)) * cross).sum() / (6 * area)
    cy = ((y + np.roll(y, -1)) * cross).sum() / (6 * area)
    return abs(area), float(cx), float(cy)


def zone_centroids(path: Path = SERVING_DIR / "taxi_zones.geojson") -> pd.DataFrame:
    """Centroid of each zone's largest polygon, so islands do not pull it into the water."""
    rows = []
    for feature in json.loads(Path(path).read_text())["features"]:
        geometry = feature["geometry"]
        parts = geometry["coordinates"]
        if geometry["type"] == "Polygon":
            parts = [parts]
        _, x, y = max(_ring_centroid(np.asarray(part[0])) for part in parts)
        rows.append({"zone_id": feature["properties"]["zone_id"], "lon": x, "lat": y})
    return pd.DataFrame(rows)


def weighted_kmeans(
    points: np.ndarray, weights: np.ndarray, k: int, rng: np.random.Generator, n_iter: int = 100
) -> np.ndarray:
    """K-means where busy zones pull their cluster's centre harder. Returns labels."""
    n = len(points)
    if k >= n:
        return np.arange(n)
    # k-means++ start: spread the first centres out
    centres = [points[rng.choice(n, p=weights / weights.sum())]]
    for _ in range(k - 1):
        d2 = ((points[:, None] - np.array(centres)[None]) ** 2).sum(-1).min(1)
        p = weights * d2
        centres.append(points[rng.choice(n, p=p / p.sum())])
    centres = np.array(centres)

    labels = np.full(n, -1)
    for _ in range(n_iter):
        new = ((points[:, None] - centres[None]) ** 2).sum(-1).argmin(1)
        if (new == labels).all():
            break
        labels = new
        for j in range(k):
            members = labels == j
            if members.any():
                centres[j] = np.average(points[members], axis=0, weights=weights[members])
            else:  # empty cluster: restart it at the point farthest from its centre
                far = ((points - centres[labels]) ** 2).sum(1).argmax()
                centres[j], labels[far] = points[far], j
    return labels


def allocate(shares: pd.Series, total: int, caps: pd.Series) -> pd.Series:
    """Split `total` clusters across boroughs in proportion to demand (at least 1 each)."""
    raw = shares / shares.sum() * total
    k = np.floor(raw).clip(lower=1).clip(upper=caps).astype(int)
    while k.sum() < total:  # give the rest to the boroughs furthest below their share
        room = (raw - k).where(k < caps, -np.inf)
        k[room.idxmax()] += 1
    while k.sum() > total:
        k[(k - raw).where(k > 1, -np.inf).idxmax()] -= 1
    return k


def make_clusters(zones: pd.DataFrame, n_clusters: int = N_CLUSTERS, seed: int = SEED) -> pd.Series:
    """Group adjacent zones of the same borough into clusters.

    `zones` needs zone_id, borough, lon, lat and demand (trips before the experiment).
    Returns the cluster number of each zone, indexed by zone_id.
    """
    rng = np.random.default_rng(seed)
    zones = zones.set_index("zone_id")
    cluster = pd.Series(-1, index=zones.index, name="cluster")

    airports = [z for z in AIRPORTS if z in zones.index]
    for i, zone in enumerate(airports):
        cluster[zone] = i
    rest = zones.drop(index=airports)

    by_borough = rest.groupby("borough")
    k = allocate(by_borough["demand"].sum(), n_clusters - len(airports), by_borough.size())
    next_id = len(airports)
    for borough, group in by_borough:
        points = np.column_stack([group["lon"] * LON_SCALE, group["lat"]])
        weights = group["demand"].to_numpy(float) + 1  # +1 so empty zones still count
        labels = weighted_kmeans(points, weights, int(k[borough]), rng)
        _, labels = np.unique(labels, return_inverse=True)
        cluster[group.index] = labels + next_id
        next_id += labels.max() + 1
    return cluster


# ---------- Assignment and simulated effect ----------


def assign(n_units: int, n_days: int, block_hours: int, rng: np.random.Generator) -> np.ndarray:
    """Treatment of each (unit, block): in every unit and day exactly half the blocks are treated."""
    blocks_per_day = 24 // block_hours
    if 24 % block_hours or blocks_per_day % 2:
        raise ValueError("block length must split a day into an even number of blocks")
    day = np.zeros((n_units, n_days, blocks_per_day), dtype=bool)
    day[..., : blocks_per_day // 2] = True
    return rng.permuted(day, axis=2).reshape(n_units, n_days * blocks_per_day)


def to_hours(treated_blocks: np.ndarray, block_hours: int) -> np.ndarray:
    return np.repeat(treated_blocks, block_hours, axis=1)


def carryover_hours(treated_blocks: np.ndarray, block_hours: int) -> np.ndarray:
    """First hour of a control block that directly follows a treated block."""
    after_treated = np.zeros_like(treated_blocks)
    after_treated[:, 1:] = treated_blocks[:, :-1] & ~treated_blocks[:, 1:]
    hours = np.zeros((treated_blocks.shape[0], treated_blocks.shape[1] * block_hours), dtype=bool)
    hours[:, ::block_hours] = after_treated
    return hours


def add_effect(
    trips: np.ndarray,
    treated_blocks: np.ndarray,
    block_hours: int,
    lift: float,
    rng: np.random.Generator,
    carryover: float = 0.0,
) -> np.ndarray:
    """Add the extra trips the treatment would cause, as Poisson counts on top of real trips."""
    extra = lift * trips * to_hours(treated_blocks, block_hours)
    extra += carryover * lift * trips * carryover_hours(treated_blocks, block_hours)
    return trips + rng.poisson(extra)


def per_block(hourly: np.ndarray, block_hours: int) -> np.ndarray:
    """Trips per hour in each block."""
    units, hours = hourly.shape
    return hourly.reshape(units, hours // block_hours, block_hours).mean(axis=2)


# ---------- Estimator ----------


def _two_way_demean(a: np.ndarray) -> np.ndarray:
    """Remove unit and block fixed effects (exact because the panel is balanced)."""
    return a - a.mean(1, keepdims=True) - a.mean(0, keepdims=True) + a.mean()


def estimate(
    y: np.ndarray, treated: np.ndarray, covariate: np.ndarray | None = None, alpha: float = 0.05
) -> dict:
    """Treatment effect from (unit, block) arrays of trips per hour.

    OLS with unit and block fixed effects; with `covariate` (pre-period trips) this is
    CUPED / regression adjustment. Standard errors are clustered by unit, because the
    blocks of one unit share its ups and downs. The lift is relative to the control mean.
    """
    n_units = y.shape[0]
    columns = [_two_way_demean(treated.astype(float))]
    if covariate is not None:
        columns.append(_two_way_demean(covariate))
    x = np.stack([c.ravel() for c in columns], axis=1)
    yd = _two_way_demean(y).ravel()

    bread = np.linalg.inv(x.T @ x)
    beta = bread @ x.T @ yd
    resid = yd - x @ beta
    scores = (x * resid[:, None]).reshape(n_units, -1, x.shape[1]).sum(1)
    n, k = x.shape
    correction = n_units / (n_units - 1) * (n - 1) / (n - k)  # CR1, as in Stata
    se = np.sqrt((bread @ (scores.T @ scores) @ bread)[0, 0] * correction)

    control_mean = y[~treated].mean()
    crit = stats.t.ppf(1 - alpha / 2, df=n_units - 1)
    effect = beta[0]
    return {
        "effect": effect,
        "se": se,
        "lift": effect / control_mean,
        "ci_low": (effect - crit * se) / control_mean,
        "ci_high": (effect + crit * se) / control_mean,
        "p_value": 2 * stats.t.sf(abs(effect / se), df=n_units - 1),
        "control_mean": control_mean,
    }
