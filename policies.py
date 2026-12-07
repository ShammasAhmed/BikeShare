"""Rebalancing policies for sim.Simulation.

All three use the same decision tool: a per-station expected-dissatisfaction function
(Raviv & Kolka 2013)
    V_h(i, x) = expected penalty cost from hour h to the end of the planning horizon for station i
                if it holds x bikes at h,
computed by a backward recursion on a birth-death chain with the FORECAST pickup rate lambda_i(t)
and return rate mu_i(t) (the policies never see the realised demand). Its marginal differences say
how valuable one more / one fewer bike is at each station:
    gain_add(i, x, q) = V(i, x) - V(i, x+q)          gain_rem(i, x, q) = V(i, x) - V(i, x-q)

Policies
  StaticOvernight  : every night at 04:00, move bikes from the stations where removing them costs
                     least to the stations where adding them gains most, while the marginal gain
                     exceeds the handling cost per bike, up to `max_moves` bikes (truck capacity of
                     the night shift).
  DynamicTrucks    : `n_trucks` trucks of capacity Q work 06:00-22:00. A free truck picks the
                     (pickup station, drop station, quantity) with the best gain per hour of truck
                     time, including driving at `speed` km/h and handling time; reservations stop
                     two trucks from chasing the same station.
  Incentives       : Bike-Angels-style offers. When a trip starts, if ending at a station within
                     `radius` km of the intended destination is worth more than the reward, the
                     rider is offered `reward` dollars; likewise for starting at a nearby full
                     station instead of a station that is running low. Acceptance probability
                     falls linearly with the extra walk (assumption, varied in the sensitivity).
"""
import heapq

import numpy as np

from sim import DETOUR, NoPolicy, day_rates
from model_params import BLK_EDGES

DT_V = 1 / 120   # hours per backward-recursion step (30 s)


class ValueTables:
    """V[d][h] for each simulated day d and hour boundary h = 0..28 (horizon runs to 04:00 next day)."""

    def __init__(self, P, specs, cost_lost, cost_block, horizon_end=28):
        self.P = P
        self.cost_lost, self.cost_block = cost_lost, cost_block
        S = P["S"]
        cap = P["cap"].astype(int)
        K = cap.max() + 1
        xs = np.arange(K)[None, :]
        self.cap = cap
        self.K = K
        self.V = []
        for spec in specs:
            lam = day_rates(P, spec)                          # (S, 24)
            mu = np.zeros_like(lam)
            for h in range(24):
                b = np.searchsorted(BLK_EDGES, h, side="right") - 1 + 5 * spec.weekend
                Pb = np.diff(np.concatenate([np.zeros((S, 1), np.float32), P["Cdest"][b]], 1), axis=1)
                mu[:, h] = lam[:, h] @ Pb
            V = np.zeros((horizon_end + 1, S, K), np.float32)
            v = np.zeros((S, K))
            C = cap[:, None]
            is0 = xs == 0
            isC = xs == C
            valid = xs <= C
            steps = int(round(1 / DT_V))
            for h in range(horizon_end - 1, -1, -1):
                p = np.minimum(lam[:, h % 24] * DT_V, 0.5)[:, None]
                q = np.minimum(mu[:, h % 24] * DT_V, 0.5)[:, None]
                for _ in range(steps):
                    vm1 = np.concatenate([v[:, :1], v[:, :-1]], 1)
                    vp1 = np.concatenate([v[:, 1:], v[:, -1:]], 1)
                    down = np.where(is0, v + cost_lost, vm1)
                    up = np.where(isC, v + cost_block, vp1)
                    v = p * down + q * up + (1 - p - q) * v
                    v = np.where(valid, v, 0)
                V[h] = v
            self.V.append(V)

    def table(self, t):
        d = min(int(t // 24), len(self.V) - 1)
        h = min(int(np.ceil(t - 24 * d)), self.V[0].shape[0] - 1)
        return self.V[d][h]


def _bikes_array(sim):
    return np.fromiter(sim.bikes, dtype=np.int64, count=sim.S)


class StaticOvernight(NoPolicy):
    name = "static_overnight"

    def __init__(self, vt, max_moves=6000, cost_per_bike=3.0, hour=4.0):
        self.vt = vt
        self.max_moves = max_moves
        self.cost_per_bike = cost_per_bike
        self.hour = hour

    def setup(self, sim):
        for d in range(len(sim.specs)):
            sim.schedule(24 * d + self.hour, ("overnight", d))

    def plan(self, x, V, cap):
        """Greedy marginal allocation. Returns the new inventory vector."""
        S = len(x)
        idx = np.arange(S)
        x = x.copy()
        # marginal gain of adding the next bike / cost of removing one, for up to 40 units each
        U = 40
        add_gain = np.full((S, U), -np.inf)
        rem_cost = np.full((S, U), np.inf)
        for u in range(U):
            a = x + u
            ok = a + 1 <= cap
            add_gain[ok, u] = V[idx[ok], a[ok]] - V[idx[ok], a[ok] + 1]
            r = x - u
            ok = r - 1 >= 0
            rem_cost[ok, u] = V[idx[ok], r[ok] - 1] - V[idx[ok], r[ok]]
        # enforce non-increasing marginal gains per station (concave envelope approximation)
        add_gain = np.minimum.accumulate(add_gain, axis=1)
        rem_cost = np.maximum.accumulate(rem_cost, axis=1)
        ga = np.sort(add_gain.ravel())[::-1]
        gr = np.sort(rem_cost.ravel())
        n = min(self.max_moves, len(ga), len(gr))
        net = ga[:n] - gr[:n] - self.cost_per_bike
        k = int(np.searchsorted(-net, 0))  # first index where net <= 0
        if k == 0:
            return x, 0
        thr_a, thr_r = ga[k - 1], gr[k - 1]
        n_add = (add_gain >= thr_a).sum(1)
        n_rem = (rem_cost <= thr_r).sum(1)
        # trim ties so totals match exactly
        diff = n_add.sum() - n_rem.sum()
        if diff > 0:
            for i in np.argsort(add_gain[idx, np.maximum(n_add - 1, 0)]):
                if diff == 0:
                    break
                if n_add[i] > 0:
                    n_add[i] -= 1; diff -= 1
        elif diff < 0:
            for i in np.argsort(-rem_cost[idx, np.maximum(n_rem - 1, 0)]):
                if diff == 0:
                    break
                if n_rem[i] > 0:
                    n_rem[i] -= 1; diff += 1
        both = np.minimum(n_add, n_rem)   # a station never both gives and receives
        n_add -= both; n_rem -= both
        m = min(n_add.sum(), n_rem.sum())
        return x + n_add - n_rem, int(m)

    def on_event(self, sim, t, payload):
        if payload[0] != "overnight":
            return
        x = _bikes_array(sim)
        V = self.vt.table(t)
        newx, moved = self.plan(x, V, self.vt.cap)
        for i in np.nonzero(newx != x)[0]:
            sim.set_bikes(int(i), t, int(newx[i]))
        sim.counters["overnight_moved"] += moved


class DynamicTrucks(NoPolicy):
    name = "dynamic_trucks"

    def __init__(self, vt, n_trucks=20, Q=30, speed=15.0, stop_min=5.0, per_bike_min=0.25,
                 shift=(6.0, 22.0), n_cand=40, min_gain=5.0):
        self.vt = vt
        self.n_trucks, self.Q, self.speed = n_trucks, Q, speed
        self.stop_h, self.bike_h = stop_min / 60, per_bike_min / 60
        self.shift, self.n_cand, self.min_gain = shift, n_cand, min_gain

    def setup(self, sim):
        P = sim.P
        rng = np.random.default_rng(12345)
        busy = np.argsort(-P["demand_a"][:, 0].sum(1))[:300]
        self.loc = list(rng.choice(busy, self.n_trucks))
        self.load = [0] * self.n_trucks
        self.reserved = {}
        for d in range(len(sim.specs)):
            for k in range(self.n_trucks):
                sim.schedule(24 * d + self.shift[0] + 0.01 * k, ("free", k))

    def _travel(self, a, b):
        return float(self.vt.P["D"][a, b]) * DETOUR / self.speed

    def _decide(self, sim, t, k):
        V = self.vt.table(t)
        x = _bikes_array(sim)
        cap = self.vt.cap
        S = len(x)
        idx = np.arange(S)
        q0 = 10
        ga = np.where(x + q0 <= cap, V[idx, x] - V[idx, np.minimum(x + q0, cap)], -np.inf)
        gr = np.where(x - q0 >= 0, V[idx, x] - V[idx, np.maximum(x - q0, 0)], -np.inf)
        for i in self.reserved:
            ga[i] = gr[i] = -np.inf
        drops = np.argsort(-ga)[: self.n_cand]
        picks = np.argsort(-gr)[: self.n_cand]
        here = self.loc[k]
        best = None
        D = self.vt.P["D"]
        for p in picks:
            if gr[p] <= 0:
                break
            tp = float(D[here, p]) * DETOUR / self.speed
            for dd in drops:
                if ga[dd] <= 0:
                    break
                q = int(min(self.Q, x[p], cap[dd] - x[dd]))
                if q < 3:
                    continue
                gain = (V[p, x[p]] - V[p, x[p] - q]) + (V[dd, x[dd]] - V[dd, x[dd] + q])
                dur = tp + float(D[p, dd]) * DETOUR / self.speed + 2 * self.stop_h + 2 * q * self.bike_h
                score = gain / dur
                if gain > self.min_gain and (best is None or score > best[0]):
                    best = (score, int(p), int(dd), q, tp, dur)
        return best

    def on_event(self, sim, t, payload):
        kind, k = payload[0], payload[1]
        day_t = t % 24
        if kind == "free":
            if day_t >= self.shift[1] or day_t < self.shift[0] - 1e-9:
                return
            best = self._decide(sim, t, k)
            if best is None:
                sim.schedule(t + 0.25, ("free", k))      # nothing worth doing: check again in 15 min
                sim.counters["truck_hours"] += 0.25
                return
            _, p, dd, q, tp, dur = best
            self.reserved[p] = k
            self.reserved[dd] = k
            sim.counters["truck_hours"] += tp + self.stop_h + q * self.bike_h
            sim.counters["truck_km"] += tp * self.speed
            sim.schedule(t + tp + self.stop_h + q * self.bike_h, ("load", k, p, dd, q))
        elif kind == "load":
            _, k, p, dd, q = payload
            got = min(q, sim.bikes[p])
            sim.set_bikes(p, t, sim.bikes[p] - got)
            self.load[k] = got
            self.reserved.pop(p, None)
            tt = self._travel(p, dd)
            sim.counters["truck_hours"] += tt + self.stop_h + got * self.bike_h
            sim.counters["truck_km"] += tt * self.speed
            sim.schedule(t + tt + self.stop_h + got * self.bike_h, ("drop", k, dd))
        elif kind == "drop":
            _, k, dd = payload
            put = min(self.load[k], sim.cap[dd] - sim.bikes[dd])
            sim.set_bikes(dd, t, sim.bikes[dd] + put)
            sim.counters["truck_moved"] += put
            self.load[k] -= put
            self.reserved.pop(dd, None)
            self.loc[k] = dd
            if self.load[k] > 0:   # leftover bikes: drop at the neighbour with the most room
                for j in sim.P["nbr"][dd][:10]:
                    room = sim.cap[j] - sim.bikes[j]
                    if room > 0:
                        put2 = min(room, self.load[k])
                        sim.set_bikes(int(j), t, sim.bikes[j] + put2)
                        sim.counters["truck_moved"] += put2
                        self.load[k] -= put2
                    if self.load[k] == 0:
                        break
                self.load[k] = 0
            sim.schedule(t, ("free", k))


class Incentives(NoPolicy):
    name = "incentives"

    def __init__(self, vt, reward=2.0, radius=0.5, accept_member=0.3, accept_casual=0.15,
                 pickup_side=True):
        self.vt = vt
        self.reward, self.radius = reward, radius
        self.acc = (accept_casual, accept_member)
        self.pickup_side = pickup_side

    def setup(self, sim):
        P = sim.P
        self.pending = np.zeros(P["S"], np.int64)   # bikes promised to arrive (accepted offers en route)
        self.near = []
        for i in range(P["S"]):
            nb = P["nbr"][i]
            d = P["D"][i, nb]
            self.near.append([(int(j), float(dd)) for j, dd in zip(nb, d) if dd <= self.radius])

    def _accept(self, u, member, extra_km):
        p = self.acc[int(member)] * max(0.0, 1 - extra_km / self.radius)
        return u < p

    def on_pickup_choice(self, sim, t, k, i, j, m):
        V = self.vt.table(t)
        dem = sim.dem
        member = dem["member"][k]
        b = sim.bikes
        cap = self.vt.cap
        # pickup side: start from a nearby station that is (close to) full instead
        if self.pickup_side and b[i] > 0:
            here = V[i, b[i]] - V[i, b[i] - 1] if b[i] >= 1 else 0.0          # benefit of taking from i (<0 = harm)
            best = None
            for jj, dd in self.near[i]:
                if b[jj] >= m:
                    take = V[jj, b[jj]] - V[jj, b[jj] - m]       # value of removing m bikes at jj
                    g = take - m * here
                    # only stations that genuinely have too many bikes (Bike-Angels style)
                    if take > 0 and g > self.reward * m and (best is None or g > best[0]):
                        best = (g, jj, dd)
            if best is not None:
                sim.counters["incent_offers"] += 1
                if self._accept(dem["u2"][k], member, best[2]):
                    sim.counters["incent_accepts"] += 1
                    sim.counters["incent_paid"] += self.reward * m
                    i = best[1]
        # return side: end at a nearby station that needs bikes instead of j. Inventories include bikes
        # already promised to each station by accepted offers, so riders are not all sent to one dock.
        pend = self.pending
        xj = min(b[j] + pend[j], cap[j])
        if xj + m <= cap[j]:
            base = V[j, xj] - V[j, xj + m]
        else:   # destination already full: the extra riders would be blocked
            base = (V[j, xj] - V[j, cap[j]]) - self.vt.cost_block * (xj + m - cap[j])
        best = None
        for jj, dd in self.near[j]:
            xjj = b[jj] + pend[jj]
            if xjj + m <= cap[jj]:
                add = V[jj, xjj] - V[jj, xjj + m]               # value of m more bikes at jj
                g = add - base
                # only stations that genuinely need bikes: sending riders to a merely "less full"
                # station fills the last free docks around jammed areas (lengthens later diversions)
                if add > 0 and g > self.reward * m and (best is None or g > best[0]):
                    best = (g, jj, dd)
        if best is not None:
            sim.counters["incent_offers"] += 1
            if self._accept(dem["u1"][k], member, best[2]):
                sim.counters["incent_accepts"] += 1
                sim.counters["incent_paid"] += self.reward * m
                j = best[1]
                pend[j] += m
                # forget the promise after the expected ride (+ slack): ~4 min/km + 10 min
                sim.schedule(t + (4 * float(sim.P["D"][i, j]) + 10) / 60, ("inc_arrive", j, m))
        return i, j

    def on_event(self, sim, t, payload):
        if payload[0] == "inc_arrive":
            self.pending[payload[1]] = max(0, self.pending[payload[1]] - payload[2])


class Combined(NoPolicy):
    """Run several policies together (events dispatched by payload ownership)."""
    name = "combined"

    def __init__(self, *policies):
        self.pols = policies
        self.name = "+".join(p.name for p in policies)

    def setup(self, sim):
        for p in self.pols:
            p.setup(sim)

    def on_pickup_choice(self, sim, t, k, i, j, m):
        for p in self.pols:
            i, j = p.on_pickup_choice(sim, t, k, i, j, m)
        return i, j

    def on_event(self, sim, t, payload):
        for p in self.pols:
            if (payload[0] == "overnight" and isinstance(p, StaticOvernight)) or \
               (payload[0] in ("free", "load", "drop") and isinstance(p, DynamicTrucks)) or \
               (payload[0] == "inc_arrive" and isinstance(p, Incentives)):
                p.on_event(sim, t, payload)


class TypicalValueTables(ValueTables):
    """Value tables from the average weekday / weekend (no weather knowledge); one table per day type,
    mapped onto every simulated day. Cheaper, and a conservative forecast for the operator."""

    def __init__(self, P, specs, cost_lost, cost_block, horizon_end=28):
        from sim import DaySpec
        typ = []
        for w in (0, 1):
            Xs = [s.X for s in specs if s.weekend == w]
            typ.append(DaySpec(w, np.mean(Xs, 0) if Xs else specs[0].X * 0, f"typical{w}"))
        super().__init__(P, typ, cost_lost, cost_block, horizon_end)
        self.Vtyp = self.V
        self.V = [self.Vtyp[s.weekend] for s in specs]
