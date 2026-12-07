"""Pickup-demand model: station x day-type x hour base rates times a weather multiplier.

    lambda_i(d,h) = a_i(c(d), h) * exp( x(d,h) . beta_g(i) ) * avail_i(d,h)

  a_i(c,h)   base rate, c = weekday/weekend (closed form given beta)
  x(d,h)     weather / calendar features of that hour (shared by all stations)
  beta_g     weather coefficients for station group g (Poisson regression with offsets)
  avail      fraction of the hour the station was active and NOT censored (empty) -> this is how
             the unmet-demand correction enters (see censoring.py)
Fitted by alternating closed-form a-updates and Newton steps on beta (exact Poisson MLE).
"""
import numpy as np
import pandas as pd

from common import load_base, load_weather, sunset_hour

ND, NH = 92, 24


def count_array(station_idx, times, n_st):
    d = (times // 24).astype(int)
    h = (times % 24).astype(int)
    ok = (d >= 0) & (d < ND) & (station_idx >= 0)
    out = np.zeros((n_st, ND, NH))
    np.add.at(out, (station_idx[ok], d[ok], h[ok]), 1)
    return out


def active_mask(trips, n_st, min_trips=30):
    """Station active on day d if d lies between its first and last trip (either direction).
    Stations with fewer than `min_trips` trips in total (mostly stray Jersey City docks that appear as
    the end of one or two trips) are never active: they are not part of the modelled system."""
    first = np.full(n_st, ND)
    last = np.full(n_st, -1)
    for idx, t in [(trips["s"], trips["ts"]), (trips["e"], trips["te"])]:
        ok = idx >= 0
        d = np.clip((t[ok] // 24).astype(int), 0, ND - 1)
        np.minimum.at(first, idx[ok], d)
        np.maximum.at(last, idx[ok], d)
    dd = np.arange(ND)
    n = np.bincount(trips["s"], minlength=n_st) + np.bincount(trips["e"][trips["e"] >= 0], minlength=n_st)
    return ((dd[None, :] >= first[:, None]) & (dd[None, :] <= last[:, None]) & (n >= min_trips)[:, None]).astype(float)


FEATURE_SETS = {
    "none": [],
    "rain": ["r_now", "r_lag1", "r_lag23"],
    "rain+day": ["r_now", "r_lag1", "r_lag23", "r_day"],
    "rain+day+temp": ["r_now", "r_lag1", "r_lag23", "r_day", "hot", "cold"],
    "full": ["r_now", "r_lag1", "r_lag23", "r_day", "hot", "cold", "wind", "humid",
             "wkend_r_now", "wkend_r_day", "wkend_cold", "dow_mon", "dow_fri", "trend"],
    "full+season": ["r_now", "r_lag1", "r_lag23", "r_day", "hot", "cold", "wind", "humid",
                    "wkend_r_now", "wkend_r_day", "wkend_cold", "dow_mon", "dow_fri", "trend",
                    "dark", "am_trend", "pm_trend"],
}


def features(days):
    """Feature matrix X[d, h, k] for all hours. Rain intensity enters as log1p(precip/0.01in)."""
    w = load_weather()
    p = w.precip.to_numpy()[: ND * NH]
    T = w.temp.to_numpy()[: ND * NH]
    lr = np.log1p(p / 0.01)
    lag1 = np.r_[0, lr[:-1]]
    lag23 = np.log1p(np.r_[0, 0, p[:-2]] / 0.01 + np.r_[0, 0, 0, p[:-3]] / 0.01)
    # daytime (7-21) rain total of the day: a proxy for the forecast riders see when planning
    pday = p.reshape(ND, NH)[:, 7:21].sum(1)
    r_day = np.repeat(np.log1p(pday / 0.05), NH)
    wk = np.repeat(days.weekend.to_numpy(), NH).astype(float)
    dow = np.repeat(days.date.dt.dayofweek.to_numpy(), NH)
    F = {
        "r_now": lr, "r_lag1": lag1, "r_lag23": lag23, "r_day": r_day,
        "hot": np.maximum(0, T - 80) / 10, "cold": np.maximum(0, 65 - T) / 10,
        "wind": w.wind.to_numpy()[: ND * NH] / 10, "humid": (w.humidity.to_numpy()[: ND * NH] - 70) / 30,
        "wkend_r_now": wk * lr, "wkend_r_day": wk * r_day, "wkend_cold": wk * np.maximum(0, 65 - T) / 10,
        "dow_mon": (dow == 0).astype(float), "dow_fri": (dow == 4).astype(float),
        "trend": np.repeat(np.arange(ND) / ND, NH) - 0.5,
    }
    # darkness: fraction of the hour after sunset (or before 6 am), by date
    ss = np.repeat(sunset_hour(days.date), NH)
    hh = np.tile(np.arange(NH), ND)
    wkd = 1 - wk
    F["dark"] = np.clip(hh + 1 - ss, 0, 1) * (hh >= 12)
    F["am_trend"] = wkd * ((hh >= 6) & (hh < 10)) * F["trend"]   # commute recovers after August
    F["pm_trend"] = ((hh >= 16) & (hh < 24)) * F["trend"]
    return {k: v.reshape(ND, NH) for k, v in F.items()}


class DemandModel:
    def __init__(self, feat_names, groups, n_groups):
        self.feat_names = feat_names
        self.groups = groups          # station -> group index
        self.G = n_groups

    def fit(self, N, expo, X, daytype, train_days, iters=30, ridge=1e-3):
        """N[i,d,h] counts, expo[i,d,h] exposure fractions, X[d,h,k], daytype[d] in {0,1}."""
        S = N.shape[0]
        K = X.shape[2]
        self.beta = np.zeros((self.G, K))
        tr = np.zeros(ND, bool)
        tr[train_days] = True
        Nt = N * tr[None, :, None]
        Et = expo * tr[None, :, None]
        # group-level count series (only needs one pass)
        Ng = np.zeros((self.G, ND, NH))
        np.add.at(Ng, self.groups, Nt)
        for it in range(iters):
            M = np.exp(np.einsum("dhk,gk->gdh", X, self.beta))           # group multipliers
            denom = Et * M[self.groups]                                   # i,d,h
            self.a = np.zeros((S, 2, NH))
            for c in (0, 1):
                dm = daytype == c
                num = Nt[:, dm].sum(1)
                den = denom[:, dm].sum(1)
                self.a[:, c] = np.where(den > 0, num / np.maximum(den, 1e-12), 0)
            if K == 0:
                break
            # offsets per group: sum_i a_i(c(d),h) * expo_idh
            off = np.zeros((self.G, ND, NH))
            np.add.at(off, self.groups, self.a[:, daytype, :] * Et)
            delta = 0
            for g in range(self.G):
                mu = off[g] * M[g]
                Xf = X.reshape(-1, K)
                grad = Xf.T @ (Ng[g].ravel() - mu.ravel()) - ridge * self.beta[g]
                H = (Xf * mu.ravel()[:, None]).T @ Xf + ridge * np.eye(K)
                step = np.linalg.solve(H, grad)
                self.beta[g] += step
                delta = max(delta, np.abs(step).max())
            if delta < 1e-6:
                break
        return self

    def mean(self, X, daytype, expo):
        M = np.exp(np.einsum("dhk,gk->gdh", X, self.beta)) if X.shape[2] else np.ones((self.G, ND, NH))
        return self.a[:, daytype, :] * M[self.groups] * expo


def poisson_dev(y, mu):
    mu = np.maximum(mu, 1e-10)
    t = np.where(y > 0, y * np.log(np.maximum(y, 1e-300) / mu), 0) - (y - mu)
    return 2 * t.sum()


def evaluate(N, mu, test_days, label):
    """Test-set scores: station-hour Poisson deviance per obs, daily-total MAPE, hourly system MAPE."""
    y, m = N[:, test_days], mu[:, test_days]
    dev = poisson_dev(y, m) / y.size
    dt_y, dt_m = y.sum((0, 2)), m.sum((0, 2))
    hs_y, hs_m = y.sum(0), m.sum(0)
    mape_day = np.mean(np.abs(dt_m - dt_y) / dt_y)
    ok = hs_y > 200
    mape_hr = np.mean(np.abs(hs_m[ok] - hs_y[ok]) / hs_y[ok])
    return dict(model=label, dev_per_obs=dev, day_total_mape=mape_day, sys_hour_mape=mape_hr,
                total_ratio=m.sum() / y.sum())


def station_groups(trips, S, q=5):
    """Stations binned into q quantile groups of casual-rider share (train days)."""
    trm = ~trips["is_test"]
    cas = np.bincount(trips["s"][trm], weights=~trips["member"][trm], minlength=S) / \
        np.maximum(np.bincount(trips["s"][trm], minlength=S), 1)
    return np.minimum((pd.Series(cas).rank(pct=True).to_numpy() * q).astype(int), q - 1), cas


def design(days, fs="full+season"):
    F = features(days)
    names = FEATURE_SETS[fs]
    return names, np.stack([F[n] for n in names], 2)


def realized_factor(N, mu_expo, groups, G):
    """Observed / predicted counts per station group, day and hour (captures the day's unmodelled
    system-wide shocks; used only when inferring censoring on the observed days)."""
    No = np.zeros((G, ND, NH)); Mo = np.zeros((G, ND, NH))
    np.add.at(No, groups, N); np.add.at(Mo, groups, mu_expo)
    return np.where(Mo > 1, No / np.maximum(Mo, 1e-9), 1.0)
