"""Do customers who find an empty station walk to a nearby one?

For each station n and train hour (d,h):
   excess_n = observed pickups - predicted pickups (demand x availability x realised group factor)
   X_n      = sum over stations i in a distance ring around n of  lambda_i * P(i empty) / (#ring members of i)
Regress excess on X (through the origin) for a NEAR ring (<= 300 m, walkable) and a FAR placebo ring
(600-900 m). theta_near - theta_far estimates the share of unmet demand that reappears at a neighbour
(the far ring absorbs spatially correlated demand shocks that are not walking).
"""
import sys
sys.path.insert(0, ".")
import numpy as np
from common import haversine_km, load_base
from demand import NH, active_mask, realized_factor, station_groups

trips, st, days = load_base()
S = len(st)
z = np.load(sys.argv[1] if len(sys.argv) > 1 else "cache/censor.npz")
N = np.load("cache/pickups.npy")
act = np.repeat(np.load("cache/active.npy")[:, :, None], NH, 2)
groups, _ = station_groups(trips, S)
avail = np.clip(act - z["dead"] - z["empty"], 0, 1)
lam = z["ratP"]
fac = realized_factor(N, lam * avail, groups, 5)[groups]
pred = lam * fac * avail
train = (days.split == "train").to_numpy()
D = haversine_km(st.lat.values[:, None], st.lon.values[:, None], st.lat.values[None, :], st.lon.values[None, :])
lost = lam * fac * z["empty"]                        # unmet demand rate at i
res = {}
for name, lo, hi in [("near_0_300m", 0.0, 0.3), ("ring_300_600m", 0.3, 0.6), ("far_600_900m", 0.6, 0.9)]:
    W = ((D > lo) & (D <= hi)).astype(float)
    np.fill_diagonal(W, 0)
    W = W / np.maximum(W.sum(1, keepdims=True), 1)   # i's lost demand split over its ring members
    L = lost[:, train]
    X = (W.T @ L.reshape(S, -1)).reshape(L.shape)
    Y = (N - pred)[:, train]
    m = act[:, train] > 0
    theta = (X[m] * Y[m]).sum() / (X[m] ** 2).sum()
    # bootstrap over days for a CI
    rng = np.random.default_rng(0)
    nd = X.shape[1]
    bs = []
    for _ in range(200):
        dd = rng.integers(0, nd, nd)
        xm, ym, mm = X[:, dd], Y[:, dd], m[:, dd]
        bs.append((xm[mm] * ym[mm]).sum() / (xm[mm] ** 2).sum())
    res[name] = (theta, np.percentile(bs, [2.5, 97.5]))
    print(f"{name:16s} theta = {theta:.3f}  95% CI {np.round(res[name][1], 3)}")
d = res["near_0_300m"][0] - res["far_600_900m"][0]
print(f"spill-over share (near - far placebo) = {d:.3f}")
