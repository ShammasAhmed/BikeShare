"""Day specs built from the historical calendar + weather (used by validation and experiments)."""
import numpy as np

from common import load_base
from demand import FEATURE_SETS, features
from sim import DaySpec

_cache = {}


def historical_specs(day_indices=None, fs="full+season"):
    if "F" not in _cache:
        _, _, days = load_base()
        _cache["F"], _cache["days"] = features(days), days
    F, days = _cache["F"], _cache["days"]
    names = FEATURE_SETS[fs]
    idx = range(len(days)) if day_indices is None else day_indices
    return [DaySpec(days.weekend.iat[d], np.stack([F[n][d] for n in names], 1), str(days.date.iat[d].date()))
            for d in idx]


def day_index(date_str):
    historical_specs([0])
    days = _cache["days"]
    return int(np.where(days.date == date_str)[0][0])
