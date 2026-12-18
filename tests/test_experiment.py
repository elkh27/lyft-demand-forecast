import numpy as np
import pandas as pd
import pytest

from lyft_demand.experiment.switchback import (
    AIRPORTS,
    add_effect,
    allocate,
    assign,
    carryover_hours,
    estimate,
    make_clusters,
    per_block,
    zone_centroids,
)


@pytest.fixture(scope="module")
def zones():
    rng = np.random.default_rng(0)
    lookup = pd.read_csv("serving/zones.csv").merge(zone_centroids(), on="zone_id")
    return lookup.assign(demand=rng.gamma(2, 500, len(lookup)))


def fake_trips(n_units=40, days=14, seed=1):
    """Poisson trips with very different unit sizes and a daily cycle, like the real panel."""
    rng = np.random.default_rng(seed)
    size = rng.gamma(2, 50, n_units)[:, None]
    hour = np.arange(days * 24) % 24
    cycle = 1 + 0.6 * np.sin(2 * np.pi * (hour - 10) / 24)
    return rng.poisson(size * cycle).astype(float)


def test_every_zone_gets_one_of_40_clusters(zones):
    clusters = make_clusters(zones, n_clusters=40)
    assert clusters.index.equals(pd.Index(zones["zone_id"]))
    assert clusters.nunique() == 40
    assert (clusters >= 0).all()


def test_clusters_stay_inside_one_borough_and_airports_are_alone(zones):
    clusters = make_clusters(zones, n_clusters=40)
    borough = zones.set_index("zone_id")["borough"]
    assert borough.groupby(clusters).nunique().max() == 1
    for airport in AIRPORTS:
        assert (clusters == clusters[airport]).sum() == 1


def test_clusters_are_reproducible(zones):
    pd.testing.assert_series_equal(make_clusters(zones), make_clusters(zones))


def test_allocate_gives_every_borough_a_cluster_and_keeps_the_total():
    k = allocate(
        pd.Series({"A": 90.0, "B": 9.0, "C": 1.0}), 10, pd.Series({"A": 50, "B": 50, "C": 50})
    )
    assert k.sum() == 10
    assert (k >= 1).all()


def test_assignment_treats_half_of_each_day_in_each_unit():
    treated = assign(n_units=5, n_days=3, block_hours=2, rng=np.random.default_rng(0))
    assert treated.shape == (5, 36)
    assert (treated.reshape(5, 3, 12).sum(axis=2) == 6).all()


def test_block_length_must_split_the_day_evenly():
    with pytest.raises(ValueError):
        assign(5, 3, block_hours=5, rng=np.random.default_rng(0))


def test_carryover_is_the_first_hour_after_a_treated_block():
    treated = np.array([[True, False, False, True]])
    hours = carryover_hours(treated, block_hours=2)
    assert hours.tolist() == [[False, False, True, False, False, False, False, False]]


def test_zero_lift_changes_nothing():
    trips = fake_trips()
    treated = assign(len(trips), 14, 2, np.random.default_rng(0))
    out = add_effect(trips, treated, 2, lift=0.0, rng=np.random.default_rng(0))
    np.testing.assert_array_equal(out, trips)


def test_estimator_recovers_a_known_lift():
    trips = fake_trips()
    treated = assign(len(trips), 14, 2, np.random.default_rng(0))
    observed = trips * (1 + 0.10 * np.repeat(treated, 2, axis=1))  # exactly +10%
    r = estimate(per_block(observed, 2), treated)
    assert r["ci_low"] < 0.10 < r["ci_high"]
    assert r["lift"] == pytest.approx(0.10, abs=0.02)


def test_cuped_narrows_the_interval():
    trips = fake_trips(seed=1)
    pre = fake_trips(seed=1) * 0.97 + fake_trips(seed=2) * 0.03  # pre-period like the outcome
    treated = assign(len(trips), 14, 2, np.random.default_rng(0))
    y, x = per_block(trips, 2), per_block(pre, 2)
    plain, adjusted = estimate(y, treated), estimate(y, treated, x)
    assert adjusted["se"] < plain["se"]


def test_false_positive_rate_is_close_to_five_percent():
    trips = per_block(fake_trips(), 2)
    rng = np.random.default_rng(0)
    p_values = [estimate(trips, assign(40, 14, 2, rng))["p_value"] for _ in range(400)]
    assert 0.02 < np.mean(np.array(p_values) < 0.05) < 0.09
