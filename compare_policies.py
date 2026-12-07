"""Compare rebalancing policies with common random numbers and a monetary penalty for unmet demand.

Replication r simulates a real Monday-Sunday week of Aug-Oct 2026 (its actual weather; week r mod 12)
with demand seed 10000 + r. Every policy sees exactly the same demand stream, so differences between
policies are paired. Fleet and starting inventories come from the inventory HMM (data-based).

Costs (defaults; see README for the derivation and output/policy_sensitivity.csv for the ranges):
  lost pickup       $4.12 average fare revenue (2026 NYC prices, actual rider mix) + $2 goodwill
  blocked return    $1 per event + $5.67 per km diverted (rider's time at $20/h: extra ride at
                    12 km/h plus walking back at 5 km/h)
  overnight moves   $3 per bike ($75/h truck+driver, 30-bike load, ~1.2 h cycle)
  daytime trucks    $75 per truck-hour for the whole 06-22 shift (paid whether busy or idle)
  incentives        the reward paid
"""
import argparse
import os
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

BASE_COSTS = dict(lost=6.12, block_event=1.0, block_km=5.67, overnight_bike=3.0, truck_hour=75.0)
COSTS = dict(BASE_COSTS)
REV_PER_TRIP = 4.12
WEEK_STARTS = ["2026-08-03", "2026-08-10", "2026-08-17", "2026-08-24", "2026-08-31", "2026-09-07",
               "2026-09-14", "2026-09-21", "2026-09-28", "2026-10-05", "2026-10-12", "2026-10-19"]


# The synthetic recovery test (analysis/synthetic_recovery.py) showed the HMM over-states docked bikes
# by 39,468 / 38,000 = 3.9%; the real-data estimate is divided by this factor.
HMM_FLEET_BIAS = 39468 / 38000


def fleet_and_init(P):
    """Docked fleet = HMM posterior sum of E[bikes] at 04:00 (averaged over days, bias-corrected);
    starting inventory = each station's average posterior inventory at 00:00, scaled to that fleet."""
    z = np.load("cache/censor.npz")
    mx = z["meanx"]
    act = np.load("cache/active.npy")
    fleet = int(round(mx[:, :, 4].sum(0).mean() / HMM_FLEET_BIAS))
    m0 = (mx[:, :, 0] * act).sum(1) / np.maximum(act.sum(1), 1)
    init = np.floor(m0 * fleet / m0.sum()).astype(int)
    init = np.minimum(init, P["cap"])
    return fleet, init


def make_policy(name, vt, P, opts):
    from policies import Combined, DynamicTrucks, Incentives, NoPolicy, StaticOvernight
    c = COSTS
    st = lambda: StaticOvernight(vt, max_moves=opts.get("max_moves", 6000), cost_per_bike=c["overnight_bike"])
    dy = lambda: DynamicTrucks(vt, n_trucks=opts.get("n_trucks", 20), Q=opts.get("Q", 30))
    inc = lambda: Incentives(vt, reward=opts.get("reward", 2.0), radius=opts.get("radius", 0.5),
                             accept_member=opts.get("acc_m", 0.3), accept_casual=opts.get("acc_c", 0.15))
    return {"none": NoPolicy, "static": st, "dynamic": dy, "incentives": inc,
            "static+incentives": lambda: Combined(st(), inc()),
            "static+dynamic": lambda: Combined(st(), dy()),
            "dynamic+incentives": lambda: Combined(dy(), inc()),
            "all": lambda: Combined(st(), dy(), inc())}[name]()


def cost_of(sm, opts, n_days):
    c = COSTS
    lost_cost = c["lost"] * sm["lost"]
    block_cost = c["block_event"] * sm["blocked"] + c["block_km"] * sm["divert_km"]
    ops = c["overnight_bike"] * sm["overnight_moved"] + sm["incent_paid"]
    if sm.get("_dynamic"):
        ops += c["truck_hour"] * opts.get("n_trucks", 20) * 16 * n_days
    return dict(cost_lost=lost_cost, cost_blocked=block_cost, cost_ops=ops, cost_total=lost_cost + block_cost + ops)


def run_week(args):
    w, reps, policies, opts, cost_scale = args
    import sim as S_
    from policies import ValueTables
    from scenarios import day_index, historical_specs
    # set from the base values (not in place): a worker process runs several weeks
    COSTS.update({k: BASE_COSTS[k] * cost_scale.get(k, 1.0) for k in BASE_COSTS})
    P = S_.load_params()
    d0 = day_index(WEEK_STARTS[w])
    specs = historical_specs(range(d0, d0 + 7))
    vt = ValueTables(P, specs, cost_lost=COSTS["lost"],
                     cost_block=COSTS["block_event"] + COSTS["block_km"] * 0.45)
    fleet, init = fleet_and_init(P)
    rows = []
    for r in reps:
        dem = S_.generate_demand(P, specs, seed=10000 + r)
        for pname in policies:
            t0 = time.time()
            pol = make_policy(pname, vt, P, opts)
            sim = S_.Simulation(P, specs, dem, init, policy=pol, record=False).run()
            sm = sim.summary()
            sm["_dynamic"] = "dynamic" in pname or pname == "all"
            daily_lost = sim.lost.reshape(P["S"], 7, 24).sum((0, 2))
            row = dict(rep=r, week=WEEK_STARTS[w], policy=pname, fleet=fleet, secs=time.time() - t0, **sm,
                       **cost_of(sm, opts, 7), **{f"lost_day{d}": int(daily_lost[d]) for d in range(7)})
            row["lost_share"] = sm["lost"] / sm["pickups_wanted"]
            row["blocked_share"] = sm["blocked"] / max(sm["served"], 1)
            row["revenue_lost"] = REV_PER_TRIP * sm["lost"]
            rows.append(row)
    return rows


def summarize(df, base="none"):
    """Mean per week and paired difference vs `base` with 95% t-intervals."""
    from scipy import stats
    out = []
    metrics = ["lost", "lost_share", "blocked", "divert_km", "cost_lost", "cost_blocked", "cost_ops", "cost_total",
               "overnight_moved", "truck_moved", "incent_accepts", "incent_paid", "empty_station_hours",
               "full_station_hours"]
    b = df[df.policy == base].set_index("rep")
    for p, g in df.groupby("policy", sort=False):
        g = g.set_index("rep")
        rec = dict(policy=p, n=len(g))
        for m in metrics:
            rec[m] = g[m].mean()
            if p != base and len(b):
                d = (g[m] - b.loc[g.index, m]).to_numpy()
                h = stats.t.ppf(0.975, len(d) - 1) * d.std(ddof=1) / np.sqrt(len(d)) if len(d) > 1 else np.nan
                rec[f"d_{m}"] = d.mean()
                rec[f"d_{m}_ci"] = h
        out.append(rec)
    return pd.DataFrame(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", type=int, default=36)
    ap.add_argument("--policies", default="none,static,dynamic,incentives,static+incentives,static+dynamic,dynamic+incentives,all")
    ap.add_argument("--workers", type=int, default=5)
    ap.add_argument("--tag", default="main")
    ap.add_argument("--opts", default="", help="k=v,... e.g. n_trucks=10,reward=1")
    ap.add_argument("--cost_scale", default="", help="k=v,... multiply default costs, e.g. lost=2")
    a = ap.parse_args()
    parse = lambda s: {k: float(v) for k, v in (x.split("=") for x in s.split(",") if x)}
    opts = parse(a.opts)
    for k in ("n_trucks", "Q", "max_moves"):
        if k in opts:
            opts[k] = int(opts[k])
    cost_scale = parse(a.cost_scale)
    policies = a.policies.split(",")
    by_week = {}
    for r in range(a.reps):
        by_week.setdefault(r % len(WEEK_STARTS), []).append(r)
    tasks = [(w, reps, policies, opts, cost_scale) for w, reps in by_week.items()]
    t0 = time.time()
    rows = []
    with ProcessPoolExecutor(a.workers) as ex:
        for res in ex.map(run_week, tasks):
            rows += res
            print(f"  week done ({len(rows)} runs, {time.time() - t0:.0f}s)", flush=True)
    df = pd.DataFrame(rows)
    os.makedirs("output", exist_ok=True)
    df.to_csv(f"output/policy_runs_{a.tag}.csv", index=False)
    s = summarize(df)
    s.to_csv(f"output/policy_summary_{a.tag}.csv", index=False)
    pd.set_option("display.width", 250)
    cols = ["policy", "n", "lost", "lost_share", "blocked", "cost_lost", "cost_blocked", "cost_ops", "cost_total",
            "d_cost_total", "d_cost_total_ci", "overnight_moved", "truck_moved", "incent_accepts"]
    print(s[[c for c in cols if c in s]].round(3).to_string())


if __name__ == "__main__":
    main()
