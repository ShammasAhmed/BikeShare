"""Helpers for the censoring (unmet-demand) analysis.

The censoring model itself is the inventory hidden Markov model in inventory_hmm.py. A first attempt
scored each gap between pickups independently ("did this pickup take the last bike?"); it did not
converge - without inventory accounting the "emptied" hypothesis explains any gap that contains a
return at least as well as "not empty", so the estimated stock-out probability rose every EM
iteration (README, "Unmet demand"). What remains here is shared machinery:
  cum_intensity / interp_cum   cumulative arrival intensity from hourly rates
  party_times                  collapse group rides into one arrival
  add_interval_to_hours        spread an interval's weight over hour bins
  dead_intervals               out-of-service periods (no pickups AND no returns, improbably long)
"""
import numpy as np

from demand import ND, NH

def cum_intensity(rate_dh):
    """rate_dh[i, d, h] (events / hour) -> cumulative intensity at each hour boundary, shape (i, ND*NH+1)."""
    r = rate_dh.reshape(rate_dh.shape[0], -1)
    return np.concatenate([np.zeros((r.shape[0], 1)), np.cumsum(r, 1)], 1)


def interp_cum(C_i, t):
    """Cumulative intensity of one station at times t (hours since T0), piecewise linear in hour bins."""
    t = np.clip(t, 0, ND * NH - 1e-9)
    j = t.astype(int)
    return C_i[j] + (C_i[j + 1] - C_i[j]) * (t - j)


def party_times(times, dests, window_h=60 / 3600):
    """Collapse consecutive events at one station that are < window apart AND share the other
    endpoint into one party event (returns the party start times and sizes)."""
    if len(times) == 0:
        return times, np.zeros(0, int)
    link = (np.diff(times) < window_h) & (dests[1:] == dests[:-1])
    pid = np.r_[0, np.cumsum(~link)]
    starts = times[np.r_[True, ~link]]
    return starts, np.bincount(pid)


def add_interval_to_hours(arr_i, start, length, weight):
    """Add weight * overlap(interval, hour bin) to arr_i (flat hourly array of one station)."""
    end = start + length
    h0 = np.floor(start).astype(int)
    span = int(np.ceil(length.max())) + 2 if len(length) else 0
    n = arr_i.shape[0]
    for k in range(span):
        hb = h0 + k
        ov = np.minimum(end, hb + 1) - np.maximum(start, hb)
        ok = (ov > 0) & (hb >= 0) & (hb < n)
        if not ok.any():
            if k > 0 and (hb > np.floor(end)).all():
                break
            continue
        np.add.at(arr_i, hb[ok], weight[ok] * ov[ok])


def dead_intervals(p_times, r_times, C_both_i, thresh=15.0):
    """Gaps with no pickups AND no returns whose expected event count exceeds `thresh`
    (P < 3e-7 under the fitted rates): the station was out of service / not installed."""
    allt = np.sort(np.r_[p_times, r_times])
    if len(allt) < 2:
        return np.zeros(0), np.zeros(0)
    a, b = allt[:-1], allt[1:]
    lam = interp_cum(C_both_i, b) - interp_cum(C_both_i, a)
    k = lam > thresh
    return a[k], (b - a)[k]
