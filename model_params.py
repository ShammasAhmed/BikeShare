"""Build every simulator input from TRAIN days (+ the censoring EM output) -> cache/params.pkl.

Choices and the evidence for them are documented in README.md; the analysis scripts that made each
choice live in analysis/.
"""
import pickle

import numpy as np
import pandas as pd

from common import haversine_km, load_base
from demand import ND, NH, DemandModel, active_mask, design, features, station_groups, FEATURE_SETS

BLK_EDGES = np.array([0, 6, 10, 16, 20, 24])          # 5 time blocks x {weekday, weekend}
# first bin [-1, 1e-6) is the origin itself (round trips get their own share)
DECAY_EDGES = np.r_[-1, 1e-6, np.arange(0.2, 3, 0.2), np.arange(3, 8, 0.5), np.arange(8, 16, 1.0), 100]
DUR_DBINS = [0.5, 1, 2, 4]
TYPE_DBINS = np.array([0.001, 0.5, 1, 1.5, 2, 3, 4, 6])   # distance bins for e-bike / member choice


def logit(p):
    p = np.clip(p, 1e-4, 1 - 1e-4)
    return np.log(p / (1 - p))


def distance_offsets(base_p, dist, y):
    """Per-distance-bin logit offsets delta_b so that mean(expit(logit(base_p) + delta_b)) equals
    the observed share of y in each bin (base_p = the trip's origin-station share)."""
    b = np.digitize(dist, TYPE_DBINS)
    lp = logit(base_p)
    delta = np.zeros(len(TYPE_DBINS) + 1)
    for k in range(len(delta)):
        m = b == k
        target = y[m].mean()
        d = 0.0
        for _ in range(30):
            p = 1 / (1 + np.exp(-(lp[m] + d)))
            d -= (p.mean() - target) / max((p * (1 - p)).mean(), 1e-6)
        delta[k] = d
    return delta


def block_of(hour, weekend):
    return np.searchsorted(BLK_EDGES, hour, side="right") - 1 + 5 * weekend


# ----------------------------------------------------------------------------------------------
# destinations
# ----------------------------------------------------------------------------------------------
def destination_matrices(s, e, blk, w, S, D, gamma, alpha, eta, cls=None):
    """P[b, i, j]: hierarchical destination model.
    P_all(i,j) = (n_ij + gamma * G_ij) / (n_i + gamma),  G = gravity with empirical distance decay
    P_b(i,j)  ~ P_all(i,j) * r_jb^eta (destination time-of-day pull), then
    P_b(i,j)  = (n_ijb + alpha * P_b(i,j)) / (n_ib + alpha).
    w are trip weights (inverse probability of the destination being open).
    cls[i] = origin class; the distance-decay curve f is fitted separately per class (low-volume
    outer stations have shorter trips and many more round trips than the citywide curve implies)."""
    A = np.bincount(e, weights=w, minlength=S) + 1
    Dz = D.copy()
    np.fill_diagonal(Dz, -0.5)
    bins = np.digitize(Dz, DECAY_EDGES) - 1
    nb = len(DECAY_EDGES)
    cls = np.zeros(S, int) if cls is None else cls
    nc = cls.max() + 1
    n_i = np.bincount(s, weights=w, minlength=S)
    cb = cls[:, None] * nb + bins                      # class x bin index of every (i, j)
    obs = np.bincount(cb[s, e], weights=w, minlength=nc * nb)
    f = np.ones(nc * nb)
    for _ in range(8):
        G = A[None, :] * f[cb]
        G /= G.sum(1, keepdims=True)
        ex = np.bincount(cb.ravel(), weights=(n_i[:, None] * G).ravel(), minlength=nc * nb)
        f *= np.where(ex > 0, (obs + 1e-3) / np.maximum(ex, 1e-9), 1)
    G = A[None, :] * f[cb]
    G /= G.sum(1, keepdims=True)
    cnt = np.zeros((S, S))
    np.add.at(cnt, (s, e), w)
    P_all = (cnt + gamma * G) / (n_i[:, None] + gamma)
    Ajb = np.zeros((10, S))
    np.add.at(Ajb, (blk, e), w)
    r = ((Ajb + 5) / (Ajb + 5).sum(1, keepdims=True)) / (A / A.sum())[None, :]
    out = np.empty((10, S, S), np.float32)
    for b in range(10):
        Pb = P_all * r[b][None, :] ** eta
        Pb /= Pb.sum(1, keepdims=True)
        nb = np.zeros((S, S))
        m = blk == b
        np.add.at(nb, (s[m], e[m]), w[m])
        out[b] = (nb + alpha * Pb) / (nb.sum(1, keepdims=True) + alpha)
    return out, f


def choose_gamma(s, e, blk, w, S, D, is_fit, is_val, cls=None, grid=(256, 512, 1024, 2048, 4096, 8192)):
    best = None
    for g in grid:
        P, _ = destination_matrices(s[is_fit], e[is_fit], blk[is_fit], w[is_fit], S, D, g, 3000, 1.0, cls)
        ll = np.mean(np.log(np.maximum(P[blk[is_val], s[is_val], e[is_val]], 1e-12)))
        print(f"  destination gamma={g}: validation ll/trip {ll:.4f}")
        if best is None or ll > best[1]:
            best = (g, ll)
    return best[0]


# ----------------------------------------------------------------------------------------------
# durations
# ----------------------------------------------------------------------------------------------
def dur_design(ld, eb, mem, wk, rt, blk5):
    cols = [np.ones_like(ld), ld, ld ** 2, eb, mem, eb * ld, mem * ld, wk, wk * (1 - mem), rt] + \
           [(blk5 == b).astype(float) for b in range(1, 5)]
    return np.column_stack(cols).astype(float)


def dur_group(mem, eb, rt, dist):
    return ((mem * 2 + eb) * 12 + rt * 6 + np.digitize(dist, DUR_DBINS)).astype(int)


def build(censor_path="cache/censor.npz", out_path="cache/params.pkl"):
    trips, st, days = load_base()
    S = len(st)
    cap = st.capacity.to_numpy()
    D = haversine_km(st.lat.values[:, None], st.lon.values[:, None], st.lat.values[None, :], st.lon.values[None, :])
    z = np.load(censor_path)
    empty, full, dead = z["empty"], z["full"], z["dead"]
    act = np.repeat(active_mask(trips, S)[:, :, None], NH, 2)
    groups, cas = station_groups(trips, S)
    names, X = design(days)
    dtype = days.weekend.to_numpy().astype(int)
    train = np.where(days.split == "train")[0]
    N = np.load("cache/pickups.npy")

    # ---- pickup demand (censoring corrected) ---------------------------------------------------
    expoP = np.clip(act - dead - empty, 0, 1)
    mP = DemandModel(names, groups, 5).fit(N, expoP, X, dtype, train)
    # stations that were not active at all on train days get no demand
    print("pickup model fitted; demand / observed on train:",
          round((mP.mean(X, dtype, act)[:, train]).sum() / N[:, train].sum(), 4))

    # ---- trips used for destination / duration / party estimation -------------------------------
    trm = ~trips["is_test"]
    s, e, ts, te = trips["s"], trips["e"], trips["ts"], trips["te"]
    d = np.clip((ts // 24).astype(int), 0, ND - 1)
    h = (ts % 24).astype(int)
    wk = days.weekend.to_numpy()[d].astype(int)
    blk = block_of(h, wk)
    okd = trm & (e >= 0)
    # inverse-probability weight for destinations that were sometimes full
    de = np.clip((te // 24).astype(int), 0, ND - 1)
    he = np.clip((te % 24).astype(int), 0, NH - 1)
    fj = np.where(e >= 0, full[np.maximum(e, 0), de, he], 0)
    w = 1 / np.clip(1 - fj, 0.25, 1)
    rng = np.random.default_rng(1)
    trd = days.d[days.split == "train"].to_numpy()
    val_days = rng.choice(trd, 12, replace=False)
    isval = np.isin(d, val_days)
    n_out = np.bincount(s[okd], minlength=S)
    cls = np.minimum((pd.Series(n_out).rank(pct=True).to_numpy() * 10).astype(int), 9)   # volume deciles
    gamma = choose_gamma(s, e, blk, w, S, D, okd & ~isval, okd & isval, cls)
    Pdest, decay = destination_matrices(s[okd], e[okd], blk[okd], w[okd], S, D, gamma, 3000, 1.0, cls)
    Cdest = np.cumsum(Pdest, axis=2, dtype=np.float64)
    Cdest /= Cdest[:, :, -1:]
    Cdest = Cdest.astype(np.float32)

    # ---- durations: log-regression + shrunk arc effects + empirical residual pools ----------------
    dur = (te - ts) * 60
    okt = okd & ~trips["dockless"] & (dur >= 1) & (dur <= 24 * 60)
    dist = D[s[okt], e[okt]]
    ld = np.log(np.maximum(dist, 0.05))
    eb = trips["ebike"][okt].astype(float)
    mem = trips["member"][okt].astype(float)
    rt = (s[okt] == e[okt]).astype(float)
    b5 = np.searchsorted([6, 10, 16, 20], h[okt], side="right")
    Xd = dur_design(ld, eb, mem, wk[okt], rt, b5)
    y = np.log(dur[okt])
    bdur = np.linalg.lstsq(Xd, y, rcond=None)[0]
    res = y - Xd @ bdur
    arc = s[okt].astype(np.int64) * S + e[okt]
    ar = pd.DataFrame({"a": arc, "r": res}).groupby("a").r.agg(["sum", "count"])
    arc_eff = np.zeros((S, S), np.float32)
    idx = ar.index.to_numpy()
    arc_eff[idx // S, idx % S] = (ar["sum"] / (ar["count"] + 10)).to_numpy()
    res2 = res - arc_eff[s[okt], e[okt]]
    gk = dur_group(mem.astype(int), eb.astype(int), rt.astype(int), dist)
    pools = {int(k): np.sort(res2[gk == k]).astype(np.float32) for k in np.unique(gk)}

    # ---- rider mix per station (member share, e-bike share; by weekday/weekend) ---------------------
    mem_share = np.zeros((S, 2)); eb_share = np.zeros((S, 2))
    for c in (0, 1):
        m = trm & (wk == c)
        n = np.bincount(s[m], minlength=S)
        mem_share[:, c] = (np.bincount(s[m], weights=trips["member"][m], minlength=S) + 8 * 0.8) / (n + 8)
        eb_share[:, c] = (np.bincount(s[m], weights=trips["ebike"][m], minlength=S) + 8 * 0.73) / (n + 8)

    # ---- e-bike and member choice depend on trip distance (e-bike share 48% < 0.5 km -> 86% > 6 km;
    #      members are scarcest on round trips) -> logit offsets by distance bin
    okr = okd.copy()
    dist_all = D[s[okr], e[okr]]
    cc = wk[okr]
    eb_delta = distance_offsets(eb_share[s[okr], cc], dist_all, trips["ebike"][okr].astype(float))
    mem_delta = distance_offsets(mem_share[s[okr], cc], dist_all, trips["member"][okr].astype(float))

    # ---- parties: consecutive pickups < 60 s apart, same destination -----------------------------
    o = np.lexsort((ts, s))
    so, to, eo = s[o], ts[o], e[o]
    link = (so[1:] == so[:-1]) & (np.diff(to) < 60 / 3600) & (eo[1:] == eo[:-1]) & (eo[1:] >= 0)
    pid = np.r_[0, np.cumsum(~link)]
    size = np.bincount(pid)
    p_first = o[np.r_[True, ~link]]
    p_tr = trm[p_first]
    p_grp = groups[s[p_first]] * 2 + wk[p_first]
    party_dist = np.zeros((10, 6))
    for g in range(10):
        m = p_tr & (p_grp == g)
        party_dist[g] = np.bincount(np.minimum(size[m], 6), minlength=7)[1:7]
        party_dist[g] /= party_dist[g].sum()
    mean_party = (party_dist * np.arange(1, 7)).sum(1)

    # ---- neighbours (for diversions and incentives) ---------------------------------------------
    nbr = np.argsort(D, axis=1)[:, 1:31].astype(np.int32)

    params = dict(
        S=S, cap=cap, lat=st.lat.values, lon=st.lon.values, names=st.name.values, D=D.astype(np.float32),
        groups=groups, casual_share=cas, demand_a=mP.a, demand_beta=mP.beta, feat_names=names,
        Cdest=Cdest, dest_gamma=gamma, decay=decay,
        dur_beta=bdur, arc_eff=arc_eff, dur_pools=pools,
        mem_share=mem_share, eb_share=eb_share, eb_delta=eb_delta, mem_delta=mem_delta, party_dist=party_dist, mean_party=mean_party,
        nbr=nbr, rho=z["rho"],
    )
    with open(out_path, "wb") as fh:
        pickle.dump(params, fh, protocol=4)
    print(f"params saved: gamma={gamma}, mean party size by group {np.round(mean_party, 3)}")
    return params


if __name__ == "__main__":
    import sys
    build(*sys.argv[1:3]) if len(sys.argv) > 2 else build()
