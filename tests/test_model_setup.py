"""Fast checks on the model set-up. They need no database."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from model_common import (ALL_FEATURES, CATEGORICAL, FEATURE_GROUPS, LEAKAGE_COLUMNS,  # noqa: E402
                    PRIORITY_CODES, config, split, target)


def test_no_leakage_columns_are_features():
    assert not set(ALL_FEATURES) & set(LEAKAGE_COLUMNS)
    assert not any(c.endswith("_at") for c in ALL_FEATURES)


def test_every_feature_in_exactly_one_group():
    assert len(ALL_FEATURES) == len(set(ALL_FEATURES)) == 33
    assert list(FEATURE_GROUPS) == ["priority", "station", "time and calendar", "live queue",
                                    "fire load", "weather", "trolleys"]
    assert set(CATEGORICAL) <= set(ALL_FEATURES)


def test_split_is_by_year_and_disjoint():
    df = pd.DataFrame({"year": range(2016, 2026)})
    tr, va, te = split(df)
    assert tr["year"].max() < va["year"].min() < te["year"].min()
    assert len(tr) + len(va) + len(te) == len(df)
    assert set(te["year"]) == {config.TEST_YEAR}


def test_target_is_strictly_over_threshold():
    df = pd.DataFrame({"wait_min": [59.9, 60.0, 60.1, 300.0]})
    assert target(df).tolist() == [0, 0, 1, 1]
    assert target(df, 30).tolist() == [1, 1, 1, 1]


def test_priority_codes_cover_published_codes():
    assert set(PRIORITY_CODES) == {"A", "B", "C", "D", "E", "O"}
    assert np.unique(list(PRIORITY_CODES.values())).size == 6
