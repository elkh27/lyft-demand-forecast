import numpy as np
import pandas as pd
import pytest

from app.main import FEATURES as API_FEATURES
from lyft_demand.config import FEATURES, TEST_START, VALID_START
from lyft_demand.features import add_calendar_flags, special_days
from lyft_demand.metrics import mae, wape


def test_api_and_pipeline_use_the_same_features():
    # The API keeps its own copy so its Docker image stays small; they must not drift
    assert API_FEATURES == FEATURES


def test_split_dates_are_in_order():
    assert pd.Timestamp(VALID_START) < pd.Timestamp(TEST_START)


def test_wape_is_total_error_over_total_demand():
    assert wape([10, 0, 30], [12, 1, 27]) == pytest.approx((2 + 1 + 3) / 40 * 100)


def test_wape_handles_zero_hours_unlike_mape():
    assert np.isfinite(wape([0, 0, 5], [1, 0, 5]))


def test_mae():
    assert mae([1, 2, 3], [2, 2, 5]) == pytest.approx(1.0)


def test_special_days_include_black_friday_2025():
    assert pd.Timestamp("2025-11-28") in special_days([2025])


def test_calendar_flags():
    df = pd.DataFrame(
        {
            "ts": pd.to_datetime(
                [
                    "2025-07-04 12:00",  # Independence Day
                    "2025-07-11 12:00",  # a week later: last week's value was a holiday
                    "2025-12-24 18:00",  # Christmas Eve: special day, holiday season
                    "2025-09-10 08:00",  # ordinary Wednesday
                ]
            )
        }
    )
    out = add_calendar_flags(df, [2025])
    assert out["is_holiday"].tolist() == [1, 0, 0, 0]
    assert out["lag_168_offday"].tolist() == [0, 1, 0, 0]
    assert out["is_special"].tolist() == [0, 0, 1, 0]
    assert out["holiday_season"].tolist() == [0, 0, 1, 0]
