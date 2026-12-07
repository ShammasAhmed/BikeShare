"""Inventory hidden Markov model: infer when each station was empty or full from trip data alone.

Hidden state  x_t in {0..C_i}: bikes docked at station i at the start of 3-minute bin t.
Observed      p_t pickups and r_t returns in the bin (exact, from the trip files).
Dynamics      x_{t+1} = x_t - p_t + r_t, then with probability rho_i*dt an UNOBSERVED rebalancing
              jump resets x to a level drawn uniformly from 0..C_i (trucks / valets are not in the data).
Emission      demand arrives at rate lam (pickups) and mu (returns). A pickup is observed only if a
              bike is there, a return only if a dock is free, so for a bin with no events:
                 x = 0      : pickup demand censored  -> likelihood exp(-mu dt)
                 0 < x < C  :                         -> exp(-(lam + mu) dt)
                 x = C      : return demand censored  -> exp(-lam dt)
              Bins whose counts are impossible for a state (x - p + r outside 0..C) get likelihood 0.
Long stretches without pickups that end right after a return are therefore explained as stock-outs,
but only when the cumulative pickups/returns (inventory accounting) make that consistent.

Forward pass is continuous over the 92 days; the backward pass is run within each day (beta = 1 at
the day's end), i.e. fixed-lag smoothing with a one-day window.
Outputs per station-hour: expected fraction of time empty, full, and expected rebalancing jumps.
"""
import numpy as np

from demand import ND, NH

DT_MIN = 3
BPH = 60 // DT_MIN               # bins per hour
DT = DT_MIN / 60                 # hours
NB = ND * NH * BPH
BPD = NH * BPH                   # bins per day
BUCKETS = [19, 27, 39, 59, 200]  # capacity buckets (limits padding of the state dimension)


def bin_counts(idx, times, members, n_bins=NB):
    """Counts per (bin, local station) for the stations in `members` (array of station ids)."""
    loc = np.full(max(idx.max() if len(idx) else 0, members.max()) + 1, -1)
    loc[members] = np.arange(len(members))
    li = loc[idx]
    b = (times / DT).astype(np.int64)
    ok = (li >= 0) & (b >= 0) & (b < n_bins)
    flat = b[ok] * len(members) + li[ok]
    c = np.bincount(flat, minlength=n_bins * len(members))
    return np.minimum(c, 255).astype(np.uint8).reshape(n_bins, len(members))


def run_bucket(P, R, cap, lam_h, mu_h, rho, dead_h):
    """Forward-backward for one capacity bucket.

    P, R    (NB, Sb) uint8 pickup / return counts
    cap     (Sb,) capacities
    lam_h   (ND*NH, Sb) pickup demand rate per hour;  mu_h  same for returns
    rho     (Sb,) rebalancing jump rate per hour
    dead_h  (ND*NH, Sb) bool, station out of service (no information: rates set to 0)
    Returns hourly expected empty / full fractions and expected jumps, each (ND*NH, Sb).
    """
    Sb = len(cap)
    K = int(cap.max()) + 1
    xs = np.arange(K)[None, :]
    C = cap[:, None]
    V = xs <= C
    nvalid = (cap + 1).astype(float)
    u = V / nvalid[:, None]
    lam_h = np.where(dead_h, 0, lam_h) * DT
    mu_h = np.where(dead_h, 0, mu_h) * DT
    pj = 1 - np.exp(-rho * DT)                # jump probability per bin
    alpha = u.copy()
    empty_h = np.zeros((ND * NH, Sb)); full_h = np.zeros((ND * NH, Sb)); jumps_h = np.zeros((ND * NH, Sb))
    meanx_h = np.zeros((ND * NH, Sb))
    loglik = 0.0
    is0 = xs == 0
    isC = xs == C
    A = np.empty((BPD, Sb, K), np.float32)    # forward messages of the current day

    def emission(t):
        h = t // BPH
        p = P[t].astype(np.int64); r = R[t].astype(np.int64)
        a = np.where(is0, np.where(r[:, None] == 0, 0.0, 0.5), 1.0)
        bb = np.where(isC, np.where(p[:, None] == 0, 0.0, 0.5), 1.0)
        e = np.exp(-lam_h[h][:, None] * a - mu_h[h][:, None] * bb) * V
        return e, r - p

    for d in range(ND):
        for k in range(BPD):
            t = d * BPD + k
            A[k] = alpha
            e, net = emission(t)
            pre = alpha * e
            src = xs - net[:, None]
            ok = (src >= 0) & (src <= C) & V
            n = np.where(ok, np.take_along_axis(pre, np.clip(src, 0, K - 1), 1), 0.0)
            s = n.sum(1)
            bad = s <= 0                       # counts impossible for every state: treat as a jump
            if bad.any():
                n[bad] = u[bad]
                s[bad] = 1.0
            new = (1 - pj)[:, None] * n + (pj * s)[:, None] * u
            c = new.sum(1)
            loglik += np.log(c).sum()
            alpha = new / c[:, None]
        # backward within the day
        beta = np.ones((Sb, K))
        for k in range(BPD - 1, -1, -1):
            t = d * BPD + k
            e, net = emission(t)
            a_t = A[k].astype(float)
            pre = a_t * e
            src = xs - net[:, None]
            ok = (src >= 0) & (src <= C) & V
            n = np.where(ok, np.take_along_axis(pre, np.clip(src, 0, K - 1), 1), 0.0)
            s = n.sum(1)
            bad = s <= 0
            if bad.any():
                n[bad] = u[bad]
                s[bad] = 1.0
            ubeta = (u * beta).sum(1)
            mix = (1 - pj)[:, None] * beta + (pj * ubeta)[:, None] * V   # M^T beta
            denom = ((1 - pj)[:, None] * n * beta).sum(1) + pj * s * ubeta
            jumps = pj * s * ubeta / np.maximum(denom, 1e-300)
            dst = xs + net[:, None]
            okb = (dst >= 0) & (dst <= C) & V
            g = np.where(okb, np.take_along_axis(mix, np.clip(dst, 0, K - 1), 1), 0.0)
            beta_t = e * g
            if bad.any():
                beta_t[bad] = V[bad] * ubeta[bad, None]
            gam = a_t * beta_t
            z = gam.sum(1)
            z = np.where(z > 0, z, 1.0)
            h = t // BPH
            empty_h[h] += gam[:, 0] / z / BPH
            full_h[h] += np.take_along_axis(gam, cap[:, None].astype(np.int64), 1)[:, 0] / z / BPH
            jumps_h[h] += jumps
            meanx_h[h] += (gam * xs).sum(1) / z / BPH
            beta = beta_t / np.maximum(beta_t.max(1, keepdims=True), 1e-300)
    return empty_h, full_h, jumps_h, meanx_h, loglik


def infer(trips, cap, lamP, lamR, rho, dead, stations=None, verbose=False):
    """Run the HMM for all stations (or a subset). lamP/lamR/dead: (S, ND, NH). rho: (S,)."""
    S = len(cap)
    stations = np.arange(S) if stations is None else np.asarray(stations)
    empty = np.zeros((S, ND, NH)); full = np.zeros((S, ND, NH)); jumps = np.zeros((S, ND, NH))
    meanx = np.zeros((S, ND, NH))
    ll = 0.0
    okr = trips["e"] >= 0
    lo = -1
    for hi in BUCKETS:
        mem = stations[(cap[stations] > lo) & (cap[stations] <= hi)]
        lo = hi
        if len(mem) == 0:
            continue
        P = bin_counts(trips["s"], trips["ts"], mem)
        R = bin_counts(trips["e"][okr], trips["te"][okr], mem)
        f = lambda a: a[mem].reshape(len(mem), -1).T
        e, fu, j, mx, l = run_bucket(P, R, cap[mem].astype(np.int64), f(lamP), f(lamR), rho[mem], f(dead) > 0.5)
        empty[mem] = e.T.reshape(len(mem), ND, NH)
        full[mem] = fu.T.reshape(len(mem), ND, NH)
        jumps[mem] = j.T.reshape(len(mem), ND, NH)
        meanx[mem] = mx.T.reshape(len(mem), ND, NH)
        ll += l
        if verbose:
            print(f"  bucket cap<={hi}: {len(mem)} stations, empty {e.mean():.4f}, full {fu.mean():.4f}", flush=True)
    return empty, full, jumps, meanx, ll
