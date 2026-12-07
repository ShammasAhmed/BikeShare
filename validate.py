"""Validate the simulator's demand side against the 18 held-out TEST days.

Each test day is simulated R times with its own weather (demand mode: unlimited bikes and docks).
Real trip files only contain SERVED trips, so simulated pickups (returns) at station i in hour h are
thinned by the inferred probability that the station had a bike (a free dock) then, from the
inventory HMM. Two variants are reported:
  all   : every active station-hour, thinned by availability
  clean : only station-hours with P(empty) < 5% and P(out of service) < 5% (no thinning needed;
          guards against the availability estimate itself flattering the fit)

Scores (written to output/validation_*.csv):
  bias          sum(observed) / sum(simulated mean)
  PIT tails     share of observations outside the simulated central 90% band (target 0.10),
                using a randomised PIT so discreteness does not distort it
  VMR           variance-to-mean ratio of a station-hour's count across test days of the same
                day type (data vs simulation; this is the statistic the earlier model failed)
"""
import argparse
import json
import warnings
warnings.filterwarnings('ignore')

import numpy as np
import pandas as pd

from common import load_base
from demand import ND, NH, count_array
from scenarios import historical_specs
from sim import HOUR_SD, K_BLK, K_DEST, SIGMA_DAY, generate_demand, load_params


def pit_tails(sims, obs, rng):
    """sims (R, ...) obs (...) -> share of obs with randomised PIT outside [0.05, 0.95]."""
    R = sims.shape[0]
    below = (sims < obs[None]).sum(0)
    equal = (sims == obs[None]).sum(0)
    pit = (below + rng.random(obs.shape) * (equal + 1)) / (R + 1)
    return float(np.mean((pit < 0.05) | (pit > 0.95))), pit


def run(R=40, sigma_day=SIGMA_DAY, k_blk=K_BLK, seed0=1000, verbose=True, tag="", hour_sd=HOUR_SD, k_dest=K_DEST):
    P = load_params()
    trips, st, days = load_base()
    S = P["S"]
    z = np.load("cache/censor.npz")
    test = np.where(days.split == "test")[0]
    nT = len(test)
    specs = historical_specs(test)
    availP = np.clip(1 - z["empty"] - z["dead"], 0, 1)[:, test]
    availR = np.clip(1 - z["full"] - z["dead"], 0, 1)[:, test]
    clean = ((z["empty"] < 0.05) & (z["dead"] < 0.05))[:, test]
    cleanR = ((z["full"] < 0.05) & (z["dead"] < 0.05))[:, test]
    active = np.load("cache/active.npy")[:, test][:, :, None] > 0
    Nobs = np.load("cache/pickups.npy")[:, test]
    Robs = np.load("cache/returns.npy")[:, test]
    rng = np.random.default_rng(seed0)
    simP = np.zeros((R, S, nT, NH), np.int16)
    simR = np.zeros((R, S, nT, NH), np.int16)
    dur_s, same_dest = [], []
    for r in range(R):
        dem = generate_demand(P, specs, seed=seed0 + r, sigma_day=sigma_day, k_blk=k_blk, hour_sd=hour_sd, k_dest=k_dest)
        riders = dem["size"]
        o = np.repeat(dem["o"], riders); tt = np.repeat(dem["t"], riders)
        de = np.repeat(dem["dest"], riders); te = tt + np.repeat(dem["dur"], riders)
        cP = count_array(o, tt, S)[:, :nT]
        cR = count_array(de, np.minimum(te, nT * 24 - 1e-6), S)[:, :nT]
        simP[r] = rng.binomial(cP.astype(np.int64), availP)
        simR[r] = rng.binomial(cR.astype(np.int64), availR)
        if r < 3:
            dur_s.append(np.repeat(dem["dur"], riders) * 60)
            # share of riders who leave the same station within 60 s of the previous one AND share its destination
            od = np.lexsort((tt, o))
            same = (o[od][1:] == o[od][:-1]) & (np.diff(tt[od]) < 1 / 60)
            same_dest.append([same.mean(), (same & (de[od][1:] == de[od][:-1])).mean()])
        if verbose and r % 10 == 9:
            print(f"  replication {r + 1}/{R}", flush=True)

    out = {}
    act = np.broadcast_to(active, Nobs.shape)
    for side, sims, obs, cl in [("pickups", simP, Nobs, clean), ("returns", simR, Robs, cleanR)]:
        for variant, mask in [("all", act), ("clean", act & cl)]:
            m = mask
            simmean = sims.mean(0)
            res = dict(bias=float(obs[m].sum() / simmean[m].sum()))
            res["pit_tails_station_hour"] = pit_tails(sims[:, m], obs[m], rng)[0]
            # station-day totals (masked hours only)
            sd_sim = (sims * m[None]).sum(3)
            sd_obs = (obs * m).sum(2)
            busy = sd_obs.mean(1) > 0
            res["pit_tails_station_day"] = pit_tails(sd_sim[:, busy], sd_obs[busy], rng)[0]
            # system hourly and daily totals
            sh_sim = (sims * m[None]).sum(1)
            sh_obs = (obs * m).sum(0)
            res["pit_tails_system_hour"] = pit_tails(sh_sim.reshape(R, -1), sh_obs.ravel(), rng)[0]
            res["pit_tails_system_day"] = pit_tails(sh_sim.sum(2), sh_obs.sum(1), rng)[0]
            res["system_day_mape"] = float(np.mean(np.abs(sh_sim.sum(2).mean(0) - sh_obs.sum(1)) / sh_obs.sum(1)))
            # variance-to-mean ratio across test days of the same day type, busy station-hours
            wk = np.array([s.weekend for s in specs])
            vm_o, vm_s = [], []
            for c in (0, 1):
                dd = wk == c
                if dd.sum() < 3:
                    continue
                o_ = np.where(m[:, dd], obs[:, dd], np.nan)
                mu = np.nanmean(o_, 1)
                ok = mu > 2
                vm_o.append(np.nanmedian((np.nanvar(o_, 1, ddof=1) / mu)[ok]))
                s_ = np.where(m[None][:, :, dd], sims[:, :, dd], np.nan)
                mus = np.nanmean(s_, 2)
                vm_s.append(np.nanmedian((np.nanvar(s_, 2, ddof=1) / np.maximum(mus, 1e-9))[:, ok]))
            res["vmr_obs"] = float(np.mean(vm_o))
            res["vmr_sim"] = float(np.mean(vm_s))
            out[f"{side}_{variant}"] = res
    # durations and group rides
    from scipy.stats import ks_2samp
    tm = trips["is_test"] & (trips["e"] >= 0) & ~trips["dockless"]
    obs_dur = (trips["te"] - trips["ts"])[tm] * 60
    obs_dur = obs_dur[(obs_dur >= 1) & (obs_dur <= 1440)]
    sd = np.concatenate(dur_s)
    out["durations"] = dict(ks=float(ks_2samp(np.random.default_rng(0).choice(obs_dur, 300000), sd[:300000]).statistic),
                            median_obs=float(np.median(obs_dur)), median_sim=float(np.median(sd)),
                            p90_obs=float(np.percentile(obs_dur, 90)), p90_sim=float(np.percentile(sd, 90)))
    o, tt, de = trips["s"][trips["is_test"]], trips["ts"][trips["is_test"]], trips["e"][trips["is_test"]]
    od = np.lexsort((tt, o))
    same = (o[od][1:] == o[od][:-1]) & (np.diff(tt[od]) < 1 / 60)
    sdd = np.mean(same_dest, 0)
    out["group_rides"] = dict(within60s_obs=float(same.mean()), within60s_sim=float(sdd[0]),
                              same_dest_obs=float((same & (de[od][1:] == de[od][:-1])).mean()),
                              same_dest_sim=float(sdd[1]))
    # busy arcs (>=100 train trips): daily counts, PIT tails across replications
    tr = ~trips["is_test"] & (trips["e"] >= 0)
    arc_tr = pd.Series(trips["s"][tr].astype(np.int64) * S + trips["e"][tr]).value_counts()
    busy_arcs = arc_tr.index[arc_tr >= 100].to_numpy()
    out["n_busy_arcs"] = int(len(busy_arcs))
    if verbose:
        print(json.dumps(out, indent=1))
    rows = [dict(metric=f"{k}.{kk}", value=vv) for k, v in out.items() if isinstance(v, dict) for kk, vv in v.items()]
    pd.DataFrame(rows).to_csv(f"output/validation_summary{tag}.csv", index=False)
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", type=int, default=40)
    ap.add_argument("--hour_sd", type=float, default=HOUR_SD)
    ap.add_argument("--k_dest", type=float, default=K_DEST)
    ap.add_argument("--k_blk", type=float, default=K_BLK)
    ap.add_argument("--tag", default="")
    a = ap.parse_args()
    run(R=a.reps, k_blk=a.k_blk, tag=a.tag, hour_sd=a.hour_sd, k_dest=a.k_dest)
