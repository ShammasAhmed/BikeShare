"""Figures for README.md (written to output/fig_*.png)."""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from common import load_base
from demand import NH

# reference categorical palette (fixed order), text and surface tokens
C = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
INK, INK2, GRID, SURF = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"
plt.rcParams.update({
    "figure.facecolor": SURF, "axes.facecolor": SURF, "savefig.facecolor": SURF,
    "axes.edgecolor": GRID, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.spines.top": False,
    "axes.spines.right": False, "font.size": 10, "axes.titlesize": 11, "axes.titleweight": "bold",
    "axes.titlecolor": INK, "legend.frameon": False, "lines.linewidth": 2,
})
POL_ORDER = ["none", "static", "dynamic", "incentives", "static+dynamic", "static+incentives",
             "dynamic+incentives", "all"]
LINE_POLS = ["none", "static", "dynamic", "incentives", "all"]   # <= 5 series on line charts
POL_LABEL = {"none": "No rebalancing", "static": "Static overnight trucks", "dynamic": "Dynamic daytime trucks",
             "incentives": "Rider incentives", "static+incentives": "Static + incentives",
             "static+dynamic": "Static + dynamic", "dynamic+incentives": "Dynamic + incentives",
             "all": "All three"}


def save(fig, name):
    fig.tight_layout()
    fig.savefig(f"output/{name}", dpi=150)
    plt.close(fig)
    print("wrote", name)


def fig_demand():
    trips, st, days = load_base()
    z = np.load("cache/censor.npz")
    N = np.load("cache/pickups.npy")
    act = np.repeat(np.load("cache/active.npy")[:, :, None], NH, 2)
    avail = np.clip(act - z["dead"] - z["empty"], 0, 1)
    pred = (z["ratP"] * avail).sum((0, 2))
    obs = N.sum((0, 2))
    fig, ax = plt.subplots(figsize=(10, 3.6))
    x = days.date
    ax.plot(x, obs / 1000, color=C[0], label="Observed trips")
    ax.plot(x, pred / 1000, color=C[1], label="Model (weather-driven, served share)")
    te = days.split == "test"
    ax.scatter(x[te], obs[te] / 1000, s=36, color=C[0], edgecolor=SURF, linewidth=1.5, zorder=3,
               label="Held-out test day")
    ax.set_ylabel("Trips per day (thousands)")
    ax.set_title("Daily pickups: observed vs model")
    ax.set_ylim(0, None)
    ax.legend(loc="lower left", ncol=3)
    save(fig, "fig_demand_daily.png")


def fig_unmet():
    trips, st, days = load_base()
    z = np.load("cache/censor.npz")
    wd = ~days.weekend.to_numpy()
    lostP = (z["ratP"] * z["empty"])[:, wd].sum(0).mean(0)
    lostR = (z["ratR"] * z["full"])[:, wd].sum(0).mean(0)
    fig, ax = plt.subplots(figsize=(8, 3.6))
    h = np.arange(24) + 0.5
    ax.plot(h, lostP, color=C[0], label="Pickups lost (station empty)")
    ax.plot(h, lostR, color=C[1], label="Returns blocked (station full)")
    ax.set_xlim(0, 24); ax.set_xticks(range(0, 25, 3))
    ax.set_xlabel("Hour of day (weekdays)"); ax.set_ylabel("Riders per hour, system-wide")
    ax.set_title("Inferred unmet demand, Aug-Oct 2026 (inventory HMM)")
    ax.legend(loc="upper left")
    save(fig, "fig_unmet_by_hour.png")


def fig_synthetic():
    if not os.path.exists("cache/censor_synthetic.npz"):
        return
    zs = np.load("cache/censor_synthetic.npz")
    tr = np.load("cache/synthetic_truth.npz")
    est = (zs["ratP"] * zs["empty"]).sum((1, 2)) / 92
    true = tr["lost"].sum(1) / 92
    fig, ax = plt.subplots(figsize=(4.6, 4.4))
    ax.scatter(true, est, s=10, color=C[0], alpha=0.5, edgecolor="none")
    m = max(true.max(), est.max())
    ax.plot([0, m], [0, m], color=INK2, linewidth=1, linestyle="--")
    ax.set_xlabel("True lost pickups per day (simulated)")
    ax.set_ylabel("Estimated from served trips only")
    r = np.corrcoef(true, est)[0, 1]
    ax.set_title(f"Recovering unmet demand, by station\n(synthetic test, r = {r:.3f})")
    save(fig, "fig_synthetic_recovery.png")


def fig_validation():
    paths = {"First version": "output/validation_summary_v1.csv", "Final model": "output/validation_summary_final.csv"}
    if not all(os.path.exists(p) for p in paths.values()):
        return
    keys = [("pickups_all.pit_tails_station_hour", "Pickups\nstation-hour"),
            ("pickups_all.pit_tails_station_day", "Pickups\nstation-day"),
            ("pickups_all.pit_tails_system_hour", "Pickups\nsystem-hour"),
            ("pickups_all.pit_tails_system_day", "Pickups\nsystem-day"),
            ("returns_all.pit_tails_station_hour", "Returns\nstation-hour"),
            ("returns_all.pit_tails_station_day", "Returns\nstation-day"),
            ("returns_all.pit_tails_system_hour", "Returns\nsystem-hour")]
    fig, ax = plt.subplots(figsize=(10, 3.8))
    w = 0.38
    for k, (lab, p) in enumerate(paths.items()):
        d = pd.read_csv(p).set_index("metric").value
        vals = [d.get(m, np.nan) * 100 for m, _ in keys]
        ax.bar(np.arange(len(keys)) + (k - 0.5) * w, vals, width=w - 0.04, color=C[k], label=lab)
    ax.axhline(10, color=INK2, linewidth=1, linestyle="--")
    ax.text(-0.45, 10.5, "target 10%", color=INK2, ha="left", va="bottom", fontsize=9)
    ax.set_xticks(range(len(keys)), [l for _, l in keys])
    ax.set_ylabel("% of test observations outside\nthe simulated 90% band")
    ax.set_title("Calibration on the 18 held-out test days")
    ax.legend(loc="upper left")
    save(fig, "fig_validation_calibration.png")


def fig_policies(tag="main"):
    p = f"output/policy_summary_{tag}.csv"
    if not os.path.exists(p):
        return
    s = pd.read_csv(p).set_index("policy").reindex(POL_ORDER).dropna(how="all")
    fig, ax = plt.subplots(figsize=(9, 4.2))
    y = np.arange(len(s))[::-1]
    left = np.zeros(len(s))
    for k, (col, lab) in enumerate([("cost_lost", "Lost pickups"), ("cost_blocked", "Blocked returns"),
                                    ("cost_ops", "Operating cost (trucks / rewards)")]):
        v = s[col].to_numpy() / 1e6
        ax.barh(y, v, left=left, color=C[k], height=0.62, label=lab, edgecolor=SURF, linewidth=2)
        left += v
    for yi, tot in zip(y, left):
        ax.text(tot + 0.02, yi, f"${tot:.2f}M", va="center", color=INK, fontsize=9)
    ax.set_yticks(y, [POL_LABEL[i] for i in s.index])
    ax.set_xlabel("Cost per week ($ millions), mean of paired replications")
    ax.set_title("Weekly cost by policy (penalties + operations)")
    ax.legend(loc="lower right")
    ax.grid(axis="y", visible=False)
    save(fig, f"fig_policy_costs_{tag}.png")


def fig_daily_lost(tag="main"):
    p = f"output/policy_runs_{tag}_all.csv"
    if not os.path.exists(p):
        return
    d = pd.read_csv(p)
    cols = [f"lost_day{k}" for k in range(7)]
    g = d.groupby("policy")[cols].mean().reindex(LINE_POLS).dropna()
    fig, ax = plt.subplots(figsize=(8, 3.8))
    for k, pol in enumerate(g.index):
        ax.plot(range(1, 8), g.loc[pol] / 1000, color=C[k], marker="o", markersize=5, label=POL_LABEL[pol])
    ax.set_xticks(range(1, 8), ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"])
    ax.set_ylabel("Lost pickups per day (thousands)")
    ax.set_ylim(0, None)
    ax.set_title("Lost pickups through the simulated week")
    ax.legend(loc="upper left", ncol=2, fontsize=8.5)
    save(fig, f"fig_daily_lost_{tag}.png")


def fig_sensitivity():
    p = "output/policy_sensitivity.csv"
    if not os.path.exists(p):
        return
    d = pd.read_csv(p)
    fig, ax = plt.subplots(figsize=(7.5, 4))
    for k, pol in enumerate([q for q in LINE_POLS if q in d.policy.unique()]):
        g = d[d.policy == pol].sort_values("lost_cost")
        ax.plot(g.lost_cost, g.cost_total / 1e6, color=C[k], marker="o", markersize=5, label=POL_LABEL[pol])
    ax.set_xlabel("Penalty per lost pickup ($)")
    ax.set_ylabel("Cost per week ($ millions)")
    ax.set_title("Sensitivity to the unmet-demand penalty")
    ax.legend(loc="upper left", fontsize=8.5)
    save(fig, "fig_policy_sensitivity.png")


if __name__ == "__main__":
    fig_demand(); fig_unmet(); fig_synthetic(); fig_validation(); fig_policies(); fig_daily_lost(); fig_sensitivity()
