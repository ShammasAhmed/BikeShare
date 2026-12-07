"""EM: demand rates jointly with HMM-inferred empty / full periods (unmet demand).

E-step : inventory_hmm.infer -> P(empty), P(full) for every station x 3-min bin, expected jumps
M-step : pickup demand model refit on exposure = active - out_of_service - empty
         return demand model refit on exposure = active - out_of_service - full
         per-station rebalancing jump rate rho_i (shrunk toward the system mean)
Out-of-service periods (no pickups AND no returns for an improbably long time) are found once up
front with censoring.dead_intervals and carry no information about demand.
Writes cache/censor.npz and output/censoring_em_history.csv.
"""
import time

import numpy as np
import pandas as pd

from censoring import add_interval_to_hours, cum_intensity, dead_intervals, party_times
from demand import ND, NH, DemandModel, active_mask, design, load_base, realized_factor, station_groups
from inventory_hmm import infer


def by_station(idx, times, other, S):
    o = np.lexsort((times, idx))
    b = np.searchsorted(idx[o], np.arange(S + 1))
    return times[o], other[o], b


def find_dead(trips, S, ratP, ratR):
    ok = trips["e"] >= 0
    p_t, p_o, pb = by_station(trips["s"], trips["ts"], trips["e"], S)
    r_t, r_o, rb = by_station(trips["e"][ok], trips["te"][ok], trips["s"][ok], S)
    dead = np.zeros((S, ND * NH))
    for i in range(S):
        pt, po = p_t[pb[i]:pb[i + 1]], p_o[pb[i]:pb[i + 1]]
        rt, ro = r_t[rb[i]:rb[i + 1]], r_o[rb[i]:rb[i + 1]]
        ppt, psz = party_times(pt, po)
        rpt, rsz = party_times(rt, ro)
        mp = psz.mean() if len(psz) else 1.0
        mr = rsz.mean() if len(rsz) else 1.0
        C = cum_intensity((ratP[i] / mp + ratR[i] / mr)[None])[0]
        da, dl = dead_intervals(ppt, rpt, C)
        add_interval_to_hours(dead[i], da, dl, np.ones_like(da))
    return np.minimum(dead.reshape(S, ND, NH), 1)


def run(n_iter=8, rho0=0.05, prior_hours=1000.0, rho_max=1.0, verbose=True, trips=None, out="cache/censor.npz",
        hist_path="output/censoring_em_history.csv"):
    """trips=None -> the real data; otherwise a trips dict in load_base() format (synthetic test)."""
    real_trips, st, days = load_base()
    S = len(st)
    cap = st.capacity.to_numpy()
    if trips is None:
        trips = real_trips
        N = np.load("cache/pickups.npy")
        R = np.load("cache/returns.npy")
    else:
        from demand import count_array
        N = count_array(trips["s"], trips["ts"], S)
        R = count_array(trips["e"], trips["te"], S)
    act = np.repeat(active_mask(trips, S)[:, :, None], NH, 2)
    groups, _ = station_groups(real_trips, S)
    names, X = design(days)
    dtype = days.weekend.to_numpy().astype(int)
    train = np.where(days.split == "train")[0]
    ones = np.ones_like(act)

    empty = np.zeros_like(act); full = np.zeros_like(act); dead = np.zeros_like(act)
    rho = np.full(S, rho0)
    hist = []
    best_ll = -np.inf
    for it in range(n_iter + 1):
        t0 = time.time()
        expoP = np.clip(act - dead - empty, 0, 1)
        expoR = np.clip(act - dead - full, 0, 1)
        mP = DemandModel(names, groups, 5).fit(N, expoP, X, dtype, train)
        mR = DemandModel(names, groups, 5).fit(R, expoR, X, dtype, train)
        ratP = mP.mean(X, dtype, ones)
        ratR = mR.mean(X, dtype, ones)
        if it == 0:
            dead = find_dead(trips, S, ratP, ratR) * act
            if verbose:
                print(f"out-of-service share of active station-hours: {dead.sum() / act.sum():.4f}")
            continue
        facP = realized_factor(N, ratP * expoP, groups, 5)[groups]
        facR = realized_factor(R, ratR * expoR, groups, 5)[groups]
        empty, full, jumps, meanx, ll = infer(trips, cap, ratP * facP * act, ratR * facR * act, rho, dead * act)
        empty *= act; full *= act
        # complete log-likelihood: add the Poisson count terms that are common to all states
        with np.errstate(divide="ignore"):
            ll += (N * np.log(np.maximum(ratP * facP, 1e-12) * (3 / 60))).sum() + \
                  (R * np.log(np.maximum(ratR * facR, 1e-12) * (3 / 60))).sum()
        T_i = act.sum((1, 2))
        rbar = jumps.sum() / T_i.sum()
        rho = np.minimum((jumps.sum((1, 2)) + prior_hours * rbar) / (T_i + prior_hours), rho_max)
        lostP = (ratP * facP * empty).sum()
        lostR = (ratR * facR * full).sum()
        rec = dict(iter=it, loglik=ll, rho_mean=rho.mean(), jumps_per_station_day=jumps.sum() / act[:, :, 0].sum(),
                   empty_share=empty.sum() / act.sum(), full_share=full.sum() / act.sum(),
                   dead_share=dead.sum() / act.sum(),
                   lost_pickups_per_day=lostP / ND, lost_pickup_share=lostP / (lostP + N.sum()),
                   blocked_returns_per_day=lostR / ND, blocked_return_share=lostR / (lostR + R.sum()),
                   secs=time.time() - t0)
        hist.append(rec)
        if verbose:
            print({k: (round(float(v), 4)) for k, v in rec.items()}, flush=True)
        # keep the iterate with the highest complete log-likelihood (the E-step is approximate -
        # one-day fixed-lag smoothing - and rho is a capped, shrunk estimate, so the likelihood is
        # not guaranteed to rise every iteration; on the real data it peaks around iteration 3)
        if ll > best_ll:
            best_ll = ll
            rec["kept"] = True
            np.savez_compressed(out, empty=empty, full=full, dead=dead, rho=rho,
                                ratP=ratP, ratR=ratR, jumps=jumps, meanx=meanx, iteration=it)
        pd.DataFrame(hist).to_csv(hist_path, index=False)
    return empty, full, dead


if __name__ == "__main__":
    run()
