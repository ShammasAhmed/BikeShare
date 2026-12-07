"""Discrete-event simulation of Citi Bike with pre-generated demand (common random numbers).

Demand for a scenario (a list of days, each with a day type and an hourly weather/feature matrix)
is generated once per seed by `generate_demand`; every policy is then simulated against the SAME
demand stream, so policy differences are not sampling noise.

Demand generation (all estimated on train days, see model_params.py / README):
  lambda_i(h) = a_i(c,h) * exp(x_h . beta_g(i)) * Z_day * Z_i,block
     Z_day       system-wide day shock,  lognormal (sd sigma_day)
     Z_i,block   station x 3-hour shock, gamma(shape k_blk) - reproduces the over-dispersion seen in
                 station-hour counts (data: Var/mean >> 1)
  party arrivals ~ Poisson(lambda / mean party size), party size from the empirical distribution
  destination   ~ P_b(i, .)   (hierarchical gravity + time-of-day model)
  duration      = exp(X beta + arc effect + empirical residual)

Event loop state: bikes at each station. Events: party arrival (pre-sorted array), bike return
(heap), and policy events (trucks) supplied by a policy object.
"""
import heapq
import pickle

import numpy as np

from model_params import BLK_EDGES, TYPE_DBINS, dur_design, dur_group, logit

# default variability parameters (estimated from train residuals, checked in validate.py; see README)
SIGMA_DAY = (0.071, 0.124)   # sd of the log system-wide day shock, weekday / weekend (train residuals)
HOUR_SD, HOUR_PHI = 0.142, 0.56   # system-wide hourly AR(1) shock: stationary sd, lag-1 autocorrelation
K_BLK = 25.0                 # gamma shape of station x 3-hour pickup shocks (method of moments, train)
K_DEST = 12.0                # gamma shape of station x 3-hour destination-attractiveness shocks
N_CAND = 4                   # candidates for sampling-importance-resampling of destinations
DIVERT_SPEED_KMH = 12.0      # riding speed when looking for a free dock
DETOUR = 1.35                # street-network / straight-line distance ratio


def load_params(path="cache/params.pkl"):
    with open(path, "rb") as fh:
        return pickle.load(fh)


class DaySpec:
    """One simulated day: day type (0 weekday / 1 weekend), its 24 x K feature matrix, label."""

    def __init__(self, weekend, X, label=""):
        self.weekend = int(weekend)
        self.X = X
        self.label = label


def day_rates(P, spec):
    """Expected pickup demand per station and hour (S, 24) for a day spec (no random shocks)."""
    M = np.exp(spec.X @ P["demand_beta"].T)            # (24, G)
    return P["demand_a"][:, spec.weekend, :] * M[:, P["groups"]].T


def generate_demand(P, specs, seed, sigma_day=SIGMA_DAY, k_blk=K_BLK, rate_scale=1.0,
                    hour_sd=HOUR_SD, hour_phi=HOUR_PHI, k_dest=K_DEST, n_cand=N_CAND):
    """Returns a dict of party-level arrays sorted by time (hours from start of day 0)."""
    rng = np.random.default_rng(seed)
    S = P["S"]
    nd = len(specs)
    parts = {k: [] for k in ["o", "h", "t", "c"]}
    sig = np.broadcast_to(np.asarray(sigma_day, float), (2,))
    for di, spec in enumerate(specs):
        c = spec.weekend
        lam = day_rates(P, spec) * rate_scale
        sd = sig[c]
        zd = rng.lognormal(-sd ** 2 / 2, sd) if sd > 0 else 1.0
        if hour_sd > 0:      # AR(1) in log, stationary sd hour_sd, mean-one multiplier
            eps = rng.normal(0, hour_sd * np.sqrt(1 - hour_phi ** 2), 24)
            x = np.empty(24)
            x[0] = rng.normal(0, hour_sd)
            for hh in range(1, 24):
                x[hh] = hour_phi * x[hh - 1] + eps[hh]
            lam = lam * np.exp(x - hour_sd ** 2 / 2)[None, :]
        if np.isfinite(k_blk):
            lam = lam * np.repeat(rng.gamma(k_blk, 1 / k_blk, size=(S, 8)), 3, 1)
        prate = lam * zd / P["mean_party"][P["groups"] * 2 + c][:, None]
        n = rng.poisson(prate)
        o, h = np.nonzero(n)
        reps = n[o, h]
        o = np.repeat(o, reps)
        h = np.repeat(h, reps)
        parts["o"].append(o); parts["h"].append(h)
        parts["t"].append(di * 24 + h + rng.random(len(o))); parts["c"].append(np.full(len(o), c))
    zdest = rng.gamma(k_dest, 1 / k_dest, size=(nd, 8, S)) if np.isfinite(k_dest) else None
    o, h, t, c = (np.concatenate(parts[k]) for k in ["o", "h", "t", "c"])
    n = len(o)
    g2 = P["groups"][o] * 2 + c
    cdf = np.cumsum(P["party_dist"][g2], 1)
    size = 1 + (rng.random(n)[:, None] > cdf).sum(1)
    # destination: rows of Cdest are CDFs; adding the row index gives one monotone float64 array
    blk = np.searchsorted(BLK_EDGES, h, side="right") - 1 + 5 * c
    nc = n_cand if zdest is not None else 1
    cand = np.empty((n, nc), np.int64)
    off = np.arange(S, dtype=np.float64)[:, None]
    for b in np.unique(blk):
        m = blk == b
        flat = (P["Cdest"][b].astype(np.float64) + off).ravel()
        oi = o[m]
        for k in range(nc):
            cand[m, k] = np.searchsorted(flat, rng.random(m.sum()) + oi, side="right") - oi * S
    cand = np.clip(cand, 0, S - 1)
    if zdest is not None:
        # sampling-importance-resampling: pick one candidate with probability ~ its destination shock
        day = np.minimum((t // 24).astype(int), nd - 1)
        wgt = zdest[day[:, None], (h // 3)[:, None], cand]
        cw = np.cumsum(wgt, 1)
        pick = (rng.random(n)[:, None] * cw[:, -1:] > cw).sum(1)
        dest = cand[np.arange(n), pick]
    else:
        dest = cand[:, 0]
    # rider attributes and duration (one duration per party: they ride together)
    dist = P["D"][o, dest].astype(float)
    db = np.digitize(dist, TYPE_DBINS)
    expit = lambda x: 1 / (1 + np.exp(-x))
    member = rng.random(n) < expit(logit(P["mem_share"][o, c]) + P["mem_delta"][db])
    ebike = rng.random(n) < expit(logit(P["eb_share"][o, c]) + P["eb_delta"][db])
    rt = (o == dest).astype(float)
    b5 = np.searchsorted([6, 10, 16, 20], h, side="right")
    Xd = dur_design(np.log(np.maximum(dist, 0.05)), ebike.astype(float), member.astype(float),
                    c.astype(float), rt, b5)
    mu = Xd @ P["dur_beta"] + P["arc_eff"][o, dest]
    gk = dur_group(member.astype(int), ebike.astype(int), rt.astype(int), dist)
    resid = np.empty(n)
    for k in np.unique(gk):
        m = gk == k
        pool = P["dur_pools"].get(int(k))
        if pool is None:
            pool = np.concatenate(list(P["dur_pools"].values()))
        resid[m] = pool[rng.integers(0, len(pool), m.sum())]
    dur = np.exp(mu + resid) / 60
    out = dict(t=t, o=o, size=size, dest=dest, dur=dur, u1=rng.random(n), u2=rng.random(n), member=member)
    order = np.argsort(t, kind="stable")
    return {k: v[order] for k, v in out.items()}


class NoPolicy:
    name = "none"

    def setup(self, sim):
        pass

    def on_pickup_choice(self, sim, t, k, i, j, m):
        """Return (origin, destination) the party actually uses, possibly changed by an incentive."""
        return i, j

    def on_event(self, sim, t, payload):
        pass


class Simulation:
    """Event loop. Collects per-station-hour counters for validation and costs."""

    def __init__(self, P, specs, demand, init_bikes, policy=None, capacitated=True, record=True):
        self.P = P
        self.specs = specs
        self.dem = demand
        self.S = P["S"]
        self.cap = P["cap"].astype(int).tolist() if capacitated else [10 ** 9] * self.S
        self.bikes = [int(x) for x in init_bikes]
        self.policy = policy or NoPolicy()
        self.H = 24 * len(specs)
        self.capacitated = capacitated
        self.record = record
        self.heap = []
        self.seq = 0
        S, H = self.S, self.H
        self.served = np.zeros((S, H), np.int32)        # bikes picked up
        self.lost = np.zeros((S, H), np.int32)          # riders who found no bike
        self.returned = np.zeros((S, H), np.int32)      # bikes docked (incl. after diversion)
        self.blocked = np.zeros((S, H), np.int32)       # returns that found the station full
        self.empty_time = np.zeros(S)                   # hours with 0 bikes
        self.full_time = np.zeros(S)
        self.divert_km = 0.0
        self.trips = []                                  # (t_start, o, d, n) of served trips if record
        self.docked = []                                 # (t_start, origin, t_dock, station, n)
        self._last_t = [0.0] * S
        self.counters = dict(blocked_again=0, incent_offers=0, incent_accepts=0, incent_paid=0.0, truck_moved=0,
                             truck_hours=0.0, truck_km=0.0, overnight_moved=0)

    # ---- helpers used by policies ----
    def schedule(self, t, payload):
        self.seq += 1
        heapq.heappush(self.heap, (t, self.seq, 1, payload))

    def _touch(self, i, t):
        """Accumulate empty/full time for station i up to time t (call before changing bikes[i])."""
        dt = t - self._last_t[i]
        if dt > 0:
            b = self.bikes[i]
            if b <= 0:
                self.empty_time[i] += dt
            elif b >= self.cap[i]:
                self.full_time[i] += dt
        self._last_t[i] = t

    def set_bikes(self, i, t, value):
        self._touch(i, t)
        self.bikes[i] = value

    def _dock(self, t, j, n, depth=0, origin=-1, t0=0.0):
        h = min(int(t), self.H - 1)
        self._touch(j, t)
        free = self.cap[j] - self.bikes[j]
        k = min(n, free)
        if k > 0:
            self.bikes[j] += k
            self.returned[j, h] += k
            if self.record:
                self.docked.append((t0, origin, t, j, k))
        rest = n - k
        if rest > 0:
            if depth == 0:
                self.blocked[j, h] += rest          # riders blocked (counted once per rider)
            else:
                self.counters["blocked_again"] += rest   # same riders finding the next station full too
            # ride to the nearest station with a free dock
            target = -1
            for jj in self.P["nbr"][j]:
                if self.cap[jj] - self.bikes[jj] > 0:
                    target = int(jj)
                    break
            if target < 0:   # all 30 nearest stations full: nearest station anywhere with a free dock
                room = np.fromiter((c - b for c, b in zip(self.cap, self.bikes)), float, self.S)
                d = np.where(room > 0, self.P["D"][j], np.inf)
                target = int(np.argmin(d))
            km = float(self.P["D"][j, target]) * DETOUR
            self.divert_km += km * rest
            self.seq += 1
            heapq.heappush(self.heap, (t + km / DIVERT_SPEED_KMH, self.seq, 0, (target, rest, depth + 1, origin, t0)))

    def run(self):
        dem = self.dem
        T, O, SZ, DE, DU, U1 = dem["t"], dem["o"], dem["size"], dem["dest"], dem["dur"], dem["u1"]
        n = len(T)
        self.policy.setup(self)
        heap = self.heap
        k = 0
        bikes, cap = self.bikes, self.cap
        rec = self.record
        while k < n or heap:
            if heap and (k >= n or heap[0][0] <= T[k]):
                t, _, kind, payload = heapq.heappop(heap)
                if t >= self.H:
                    break
                if kind == 0:
                    self._dock(t, *payload)
                else:
                    self.policy.on_event(self, t, payload)
                continue
            t = T[k]
            i, j, m = int(O[k]), int(DE[k]), int(SZ[k])
            i, j = self.policy.on_pickup_choice(self, t, k, i, j, m)
            h = int(t)
            self._touch(i, t)
            got = min(m, bikes[i])
            if got > 0:
                bikes[i] -= got
                self.served[i, h] += got
                if j != int(DE[k]):   # incentive changed the destination: re-scale duration by distance
                    d0 = max(float(self.P["D"][int(O[k]), int(DE[k])]), 0.3)
                    dur = DU[k] * max(float(self.P["D"][i, j]), 0.3) / d0
                else:
                    dur = DU[k]
                self.seq += 1
                heapq.heappush(heap, (t + dur, self.seq, 0, (j, got, 0, i, t)))
                if rec:
                    self.trips.append((t, i, j, got))
            if got < m:
                self.lost[i, h] += m - got
            k += 1
        for i in range(self.S):
            self._touch(i, self.H)
        return self

    def trip_records(self, day_offset_hours=0.0):
        """Served trips in the format of common.load_base() (one row per bike)."""
        a = np.array(self.docked, dtype=float).reshape(-1, 5)
        rep = a[:, 4].astype(int)
        a = np.repeat(a, rep, axis=0)
        o = np.argsort(a[:, 0], kind="stable")
        a = a[o]
        n = len(a)
        return dict(s=a[:, 1].astype(np.int32), e=a[:, 3].astype(np.int32), ts=a[:, 0] + day_offset_hours,
                    te=a[:, 2] + day_offset_hours, ebike=np.zeros(n, bool), member=np.ones(n, bool),
                    dockless=np.zeros(n, bool), is_test=np.zeros(n, bool))

    def summary(self):
        return dict(pickups_wanted=int(self.served.sum() + self.lost.sum()), served=int(self.served.sum()),
                    lost=int(self.lost.sum()), blocked=int(self.blocked.sum()), divert_km=self.divert_km,
                    empty_station_hours=float(self.empty_time.sum()), full_station_hours=float(self.full_time.sum()),
                    **self.counters)


def proportional_init(P, fleet):
    cap = P["cap"].astype(float)
    b = np.floor(cap * fleet / cap.sum()).astype(int)
    short = fleet - b.sum()
    order = np.argsort(-(cap * fleet / cap.sum() - b))
    b[order[:short]] += 1
    return np.minimum(b, P["cap"])
