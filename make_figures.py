"""Figures: exploratory ones in output/fig_*.png, report figures in figures/ (PDF + PNG)."""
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


# ---------------------------------------------------------------------------------------------
# Report figures: vector PDFs (and PNG previews) in figures/, drawn in the
# pgfplots look of the project webapp (boxed axes, inward ticks on all sides, no grid, serif
# text; black / red / blue / brown / green series, each with its own marker).
# ---------------------------------------------------------------------------------------------
REPORT_DIR = "figures"
PG = dict(black="#000000", red="#ff0000", blue="#0000ff", brown="#734d26", green="#008000", gray="#7a7a7a")
PG_FILL = dict(blue="#9999ff", red="#ff9999", brown="#dfbf9f", green="#99cc99", gray="#d9d9d9")
RSTYLE = {
    "font.family": "serif", "font.serif": ["CMU Serif", "Computer Modern Roman", "DejaVu Serif"],
    "mathtext.fontset": "cm", "font.size": 9, "axes.titlesize": 9, "axes.labelsize": 9,
    "xtick.labelsize": 8.5, "ytick.labelsize": 8.5, "legend.fontsize": 8.5,
    "figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white",
    "axes.edgecolor": "black", "axes.linewidth": 0.8, "axes.grid": False,
    "axes.spines.top": True, "axes.spines.right": True,
    "xtick.direction": "in", "ytick.direction": "in", "xtick.top": True, "ytick.right": True,
    "xtick.major.size": 4, "ytick.major.size": 4, "xtick.color": "black", "ytick.color": "black",
    "axes.labelcolor": "black", "legend.frameon": True, "legend.edgecolor": "black",
    "legend.fancybox": False, "legend.framealpha": 1.0, "lines.linewidth": 1.3, "pdf.fonttype": 42,
}
# webapp labels; the same entity always gets the same colour and marker
R_LABEL = {"none": "No rebalancing", "static": "Overnight trucks", "dynamic": "Daytime trucks",
           "incentives": "Incentives", "static+dynamic": "Overnight + daytime",
           "static+incentives": "Overnight + incentives", "dynamic+incentives": "Daytime + incentives",
           "all": "All three"}
R_STYLE = {"none": (PG["black"], "o"), "static": (PG["red"], "s"), "dynamic": (PG["blue"], "^"),
           "incentives": (PG["brown"], "D"), "all": (PG["green"], "*")}
# Status quo (Citi Bike's real operations, Aug-Oct 2026) as inferred by the inventory HMM. The
# bias correction uses the synthetic recovery test (README, "Does it work?"): truth / estimate.
SYNTH_LOST_RATIO = 4.65 / 4.12
SYNTH_BLOCK_RATIO = 5.84 / 6.67


def rsave(fig, name):
    os.makedirs(REPORT_DIR, exist_ok=True)
    fig.savefig(f"{REPORT_DIR}/{name}.pdf", bbox_inches="tight")
    fig.savefig(f"{REPORT_DIR}/{name}.png", dpi=200, bbox_inches="tight")   # preview only
    plt.close(fig)
    print("wrote", f"{REPORT_DIR}/{name}.pdf")


def _runs(tag="main"):
    d = pd.read_csv(f"output/policy_runs_{tag}_all.csv")
    d["moved"] = d.overnight_moved + d.truck_moved
    d["cash"] = d.revenue_lost + d.cost_ops   # Citi Bike's own cash: lost fares + operations
    # share of return attempts that hit a full station, repeats included: the HMM's definition
    att = d.blocked + d.blocked_again
    d["block_attempt_share"] = att / (d.served + att)
    return d


def _paired(d, a, b, col="cost_total"):
    """Mean of the paired difference a - b, its 95% t half-width, and the half-widths the same runs
    would give without CRN (independent streams) and with week post-stratification."""
    from scipy import stats
    A = d[d.policy == a].set_index("rep").sort_index()
    B = d[d.policy == b].set_index("rep").sort_index().loc[A.index]
    diff = (A[col] - B[col]).to_numpy()
    n = len(diff)
    h_crn = stats.t.ppf(0.975, n - 1) * diff.std(ddof=1) / np.sqrt(n)
    # CRN leaves each policy's marginal distribution unchanged, so Var(X)+Var(Y) from these runs is
    # the variance of a difference of independent runs
    h_ind = stats.t.ppf(0.975, n - 1) * np.sqrt((A[col].var(ddof=1) + B[col].var(ddof=1)) / n)
    wk = A.week.to_numpy()
    s2 = pd.Series(diff).groupby(wk).var(ddof=1)
    nh = pd.Series(diff).groupby(wk).size()
    H = len(nh)
    var_st = ((s2 / nh) / H ** 2).sum()                  # equal stratum weights 1/H
    h_st = stats.t.ppf(0.975, n - H) * np.sqrt(var_st)
    rho = np.corrcoef(A[col], B[col])[0, 1]
    return dict(mean=diff.mean(), h=h_crn, h_ind=h_ind, h_st=h_st, rho=rho)


# the comparisons discussed in the text: (label, policy a, policy b)
R_MARGINAL = [("Daytime vs overnight trucks", "dynamic", "static"),
              ("Overnight added to daytime", "static+dynamic", "dynamic"),
              ("Incentives added to no trucks", "incentives", "none"),
              ("Incentives added to overnight", "static+incentives", "static"),
              ("Incentives added to daytime", "dynamic+incentives", "dynamic"),
              ("Incentives added to both trucks", "all", "static+dynamic")]


def report_fig_cost(tag="main"):
    """Stacked weekly cost by component (webapp Figure 5): light fills, full-colour borders."""
    s = pd.read_csv(f"output/policy_summary_{tag}.csv").set_index("policy").reindex(POL_ORDER)
    parts = [("cost_lost", "Lost pickups", "blue"), ("cost_blocked", "Blocked riders", "red"),
             ("cost_ops", "Trucks and rewards", "brown")]
    with plt.rc_context(RSTYLE):
        fig, ax = plt.subplots(figsize=(6.3, 3.0))
        y = np.arange(len(s))[::-1]
        left = np.zeros(len(s))
        for col, lab, c in parts:
            v = s[col].to_numpy() / 1e6
            ax.barh(y, v, left=left, height=0.58, color=PG_FILL[c], edgecolor=PG[c], linewidth=0.8, label=lab)
            left += v
        for yi, tot, pol in zip(y, left, s.index):
            ax.text(tot + 0.03, yi, f"\\${tot:.2f}M", va="center", fontsize=8.5,
                    fontweight="bold" if pol == "all" else "normal")
        ax.set_yticks(y, [R_LABEL[p] for p in s.index])
        for t, pol in zip(ax.get_yticklabels(), s.index):
            if pol == "all":
                t.set_fontweight("bold")
        ax.tick_params(axis="y", length=0)
        ax.set_xlim(0, 3.0)
        ax.set_ylim(-0.6, len(s) - 0.4)
        ax.set_xlabel("cost per week (\\$ million), mean of 36 paired weeks")
        ax.legend(loc="lower right")
        rsave(fig, "fig_policy_cost")


def report_fig_forest(tag="main"):
    """Paired differences in weekly cost with 95% t-intervals: (a) against no rebalancing,
    (b) the marginal comparisons."""
    s = pd.read_csv(f"output/policy_summary_{tag}.csv").set_index("policy")
    d = _runs(tag)
    pols = [p for p in POL_ORDER if p != "none"]
    with plt.rc_context(RSTYLE):
        # stacked, not side by side: panel (b)'s long labels would run into panel (a)
        fig, (a1, a2) = plt.subplots(2, 1, figsize=(6.0, 4.6), gridspec_kw=dict(height_ratios=[7, 6], hspace=0.55))
        y = np.arange(len(pols))[::-1]
        m = s.loc[pols, "d_cost_total"].to_numpy() / 1e3
        h = s.loc[pols, "d_cost_total_ci"].to_numpy() / 1e3
        a1.errorbar(m, y, xerr=h, fmt="o", color="black", ms=3.5, capsize=3, elinewidth=1, capthick=1)
        a1.axvline(0, color=PG["gray"], lw=0.8, ls="--")
        a1.set_yticks(y, [R_LABEL[p] for p in pols]); a1.tick_params(axis="y", length=0)
        a1.set_xlim(-1800, 400)
        a1.set_ylim(-0.6, len(pols) - 0.4)
        a1.set_xlabel("$\\Delta$ cost vs no rebalancing (\\$k / week)")
        a1.set_title("(a) against the reference", loc="left")
        r = [_paired(d, a, b) for _, a, b in R_MARGINAL]
        y2 = np.arange(len(r))[::-1]
        a2.errorbar([q["mean"] / 1e3 for q in r], y2, xerr=[q["h"] / 1e3 for q in r], fmt="o", color="black",
                    ms=3.5, capsize=3, elinewidth=1, capthick=1)
        a2.axvline(0, color=PG["gray"], lw=0.8, ls="--")
        a2.set_yticks(y2, [lab for lab, _, _ in R_MARGINAL]); a2.tick_params(axis="y", length=0)
        a2.set_ylim(-0.6, len(r) - 0.4)
        a2.set_xlim(-260, 260)
        a2.set_xlabel("$\\Delta$ cost (\\$k / week)")
        a2.set_title("(b) marginal comparisons", loc="left")
        rsave(fig, "fig_policy_forest")


def report_fig_crn(tag="main"):
    """95% half-widths of paired differences: independent streams vs CRN vs CRN + week strata."""
    d = _runs(tag)
    comps = [("Overnight vs none", "static", "none"), ("Daytime vs none", "dynamic", "none"),
             ("Incentives vs none", "incentives", "none"), ("All three vs none", "all", "none"),
             ("Daytime vs overnight", "dynamic", "static"),
             ("Incentives added to overnight", "static+incentives", "static"),
             ("Incentives added to both trucks", "all", "static+dynamic")]
    r = [_paired(d, a, b) for _, a, b in comps]
    series = [("h_ind", "Independent streams", "gray"), ("h", "CRN (headline intervals)", "blue"),
              ("h_st", "CRN + week strata", "green")]
    with plt.rc_context(RSTYLE):
        fig, ax = plt.subplots(figsize=(6.3, 3.4))
        y = np.arange(len(comps))[::-1].astype(float)
        bh = 0.26
        for k, (key, lab, c) in enumerate(series):
            v = np.array([q[key] for q in r]) / 1e3
            yy = y + (1 - k) * bh
            ax.barh(yy, v, height=bh * 0.86, color=PG_FILL[c], edgecolor=PG[c], linewidth=0.8, label=lab)
            for yi, vi in zip(yy, v):
                ax.text(vi + 1.5, yi, f"{vi:.0f}", va="center", fontsize=7.5)
        ax.set_yticks(y, [c for c, _, _ in comps]); ax.tick_params(axis="y", length=0)
        ax.set_ylim(-0.6, len(comps) - 0.4)
        ax.set_xlim(0, 165)
        ax.set_xlabel("half-width of the 95% interval on $\\Delta$ cost (\\$k / week), $n = 36$")
        ax.legend(loc="lower right")
        rsave(fig, "fig_crn_halfwidths")


def report_fig_daily_lost(tag="main"):
    """Lost pickups per day of the simulated week (webapp Figure 6)."""
    d = _runs(tag)
    g = d.groupby("policy")[[f"lost_day{k}" for k in range(7)]].mean()
    with plt.rc_context(RSTYLE):
        fig, ax = plt.subplots(figsize=(5.2, 2.9))
        for pol in LINE_POLS:
            c, mk = R_STYLE[pol]
            ax.plot(range(7), g.loc[pol] / 1e3, color=c, marker=mk, ms=6 if mk == "*" else 4,
                    lw=1.8 if pol == "all" else 1.3, label=R_LABEL[pol])
        ax.set_xticks(range(7), ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"])
        ax.set_xlim(-0.4, 6.4); ax.set_ylim(0, 27)
        ax.set_ylabel("lost pickups per day (thousand)")
        ax.legend(loc="upper center", ncol=3, fontsize=7.5, bbox_to_anchor=(0.5, 1.22))
        rsave(fig, "fig_daily_lost")


def report_fig_penalty():
    """Weekly cost against the penalty per lost pickup (webapp Figure 7)."""
    d = pd.read_csv("output/policy_sensitivity.csv")
    with plt.rc_context(RSTYLE):
        fig, ax = plt.subplots(figsize=(5.2, 2.9))
        for pol in LINE_POLS:
            g = d[d.policy == pol].sort_values("lost_cost")
            c, mk = R_STYLE[pol]
            ax.plot(g.lost_cost, g.cost_total / 1e6, color=c, marker=mk, ms=6 if mk == "*" else 4,
                    lw=1.8 if pol == "all" else 1.3, label=R_LABEL[pol])
        ax.set_xlim(0, 26); ax.set_ylim(0, 5.5)
        ax.set_xlabel("penalty per lost pickup (\\$)")
        ax.set_ylabel("cost per week (\\$ million)")
        ax.legend(loc="upper left", fontsize=7.5)
        rsave(fig, "fig_penalty_sensitivity")


def report_fig_status_quo(tag="main"):
    """Lost-pickup and blocked-return shares by configuration against the HMM-inferred status quo."""
    d = _runs(tag)
    g = d.groupby("policy")[["lost_share", "block_attempt_share"]].mean().reindex(POL_ORDER) * 100
    em = pd.read_csv("output/censoring_em_history.csv")
    best = em[em.kept == True].sort_values("loglik").iloc[-1]          # the maximum-likelihood iterate
    sq = {"lost_share": (best.lost_pickup_share * 100, best.lost_pickup_share * SYNTH_LOST_RATIO * 100),
          "block_attempt_share": (best.blocked_return_share * SYNTH_BLOCK_RATIO * 100,
                                  best.blocked_return_share * 100)}
    panels = [("lost_share", "(a) pickups lost (%)", "blue", 13),
              ("block_attempt_share", "(b) return attempts blocked (%)", "red", 42)]
    with plt.rc_context(RSTYLE):
        fig, axs = plt.subplots(1, 2, figsize=(6.5, 2.9), sharey=True, gridspec_kw=dict(wspace=0.08))
        y = np.arange(len(g))[::-1]
        for ax, (col, title, c, xmax) in zip(axs, panels):
            lo, hi = sorted(sq[col])
            ax.axvspan(lo, hi, color=PG_FILL["gray"], zorder=0)
            ax.axvline(lo, color="black", lw=0.6, zorder=1); ax.axvline(hi, color="black", lw=0.6, zorder=1)
            ax.barh(y, g[col], height=0.58, color=PG_FILL[c], edgecolor=PG[c], linewidth=0.8, zorder=2)
            for yi, v in zip(y, g[col]):
                ax.text(v + xmax * 0.015, yi, f"{v:.1f}", va="center", fontsize=7.5, zorder=3,
                        bbox=dict(facecolor="white", edgecolor="none", pad=0.4))
            # the two bottom rows end left of the band in both panels, so the label sits there
            ax.text(hi + xmax * 0.02, 0.5, "Citi Bike today\n(HMM estimate)", fontsize=7, va="center")
            ax.set_xlim(0, xmax); ax.set_ylim(-0.6, len(g) - 0.4)
            ax.set_title(title, loc="left")
            ax.tick_params(axis="y", length=0)
        axs[0].set_yticks(y, [R_LABEL[p] for p in g.index])
        rsave(fig, "fig_status_quo")


def report_fig_hmm_example(t0=5, t1=17):
    """One real station-morning: observed trips, the inferred bike count and P(empty) in 3-minute
    steps. Data: output/hmm_example_station_day.json, the inventory HMM's posterior for Franklin St &
    Dupont St on 2026-10-20 (its hourly means equal cache/censor.npz's `empty` and `meanx` for that
    station-day)."""
    p = "output/hmm_example_station_day.json"
    if not os.path.exists(p):
        return
    E = json.load(open(p))
    t = np.array(E["t"]); m = (t >= t0) & (t <= t1)
    pick = [x for x in E["pick"] if t0 <= x <= t1]
    ret = [x for x in E["ret"] if t0 <= x <= t1]
    with plt.rc_context(RSTYLE):
        fig = plt.figure(figsize=(6.5, 2.9))
        gs = fig.add_gridspec(4, 1, height_ratios=[0.13, 1.0, 0.13, 0.5], hspace=0.0)
        a_ret, a1, a_pick, a2 = [fig.add_subplot(gs[k]) for k in range(4)]
        for ax, ev, c in [(a_ret, ret, PG["green"]), (a_pick, pick, "black")]:
            ax.vlines(ev, 0.15, 0.85, color=c, lw=0.8)
            ax.set_xlim(t0, t1); ax.set_ylim(0, 1); ax.axis("off")
        a1.plot(t[m], np.array(E["ex"])[m], color=PG["blue"], lw=1.2, label="bikes in dock (inferred)")
        a1.axhline(E["cap"], color=PG["gray"], lw=0.8, ls="--")
        a1.text(t1 - 0.05, E["cap"] - 0.6, f"{E['cap']} docks", ha="right", va="top", fontsize=7.5)
        a1.set_ylim(0, 30); a1.set_yticks([0, 10, 20, 30]); a1.set_ylabel("bikes")
        a2.fill_between(t[m], np.array(E["pempty"])[m], color=PG_FILL["red"], edgecolor=PG["red"], lw=0.8,
                        label="probability empty")
        a2.set_ylim(0, 1); a2.set_yticks([0, 0.5, 1], ["0", "0.5", "1"]); a2.set_ylabel("P(empty)")
        for ax in (a1, a2):
            ax.set_xlim(t0, t1)
            ax.set_xticks(range(t0, t1 + 1))
        a1.tick_params(labelbottom=False)
        a2.set_xticklabels([f"{h}:00" for h in range(t0, t1 + 1)])
        from matplotlib.lines import Line2D
        from matplotlib.patches import Patch
        handles = [Line2D([], [], color=PG["green"], lw=0, marker="|", ms=8, mew=1.2, label="return"),
                   Line2D([], [], color="black", lw=0, marker="|", ms=8, mew=1.2, label="pickup"),
                   Line2D([], [], color=PG["blue"], lw=1.2, label="bikes in dock (inferred)"),
                   Patch(facecolor=PG_FILL["red"], edgecolor=PG["red"], label="probability empty")]
        fig.legend(handles=handles, loc="lower left", bbox_to_anchor=(0.12, 0.93), ncol=4, fontsize=7.5)
        rsave(fig, "fig_hmm_example")


def report_fig_validation():
    """(a) Daily trips Aug-Oct, observed vs model (demand x P(station had a bike)); test days filled.
    (b) July 2026 out of sample: observed vs the mean and 90% band of 40 simulations per day."""
    import matplotlib.dates as mdates
    trips, st, days = load_base()
    z = np.load("cache/censor.npz")
    N = np.load("cache/pickups.npy")
    act = np.repeat(np.load("cache/active.npy")[:, :, None], NH, 2)
    avail = np.clip(act - z["dead"] - z["empty"], 0, 1)
    pred = (z["ratP"] * avail).sum((0, 2)) / 1e3
    obs = N.sum((0, 2)) / 1e3
    x = pd.to_datetime(days.date)
    te = (days.split == "test").to_numpy()
    J = pd.read_csv("output/holdout_july_daily.csv", parse_dates=["date"])
    with plt.rc_context(RSTYLE):
        fig, (a1, a2) = plt.subplots(2, 1, figsize=(6.5, 4.4), gridspec_kw=dict(hspace=0.45))
        a1.plot(x, pred, color=PG["red"], lw=1.2, label="model")
        a1.plot(x, obs, color=PG["blue"], lw=1.0, label="observed")
        a1.scatter(x[te], obs[te], s=14, color=PG["blue"], zorder=3, label="observed, held-out test day")
        a1.set_ylim(0, 230); a1.set_ylabel("trips per day (thousand)")
        a1.xaxis.set_major_locator(mdates.MonthLocator(bymonthday=[1, 15]))
        a1.xaxis.set_major_formatter(mdates.DateFormatter("%b %-d"))
        a1.set_title("(a) August–October 2026: fitted on train days, scored on test days", loc="left")
        a1.legend(loc="lower left", ncol=3, fontsize=7.5)
        a2.fill_between(J.date, J.sim_p05 / 1e3, J.sim_p95 / 1e3, color=PG_FILL["red"], alpha=0.6, lw=0,
                        label="model 90% band")
        a2.plot(J.date, J.sim_mean / 1e3, color=PG["red"], lw=1.2, label="model mean")
        a2.plot(J.date, J.obs / 1e3, color=PG["blue"], lw=1.0, marker="o", ms=3, label="observed")
        a2.set_ylim(0, 260); a2.set_ylabel("trips per day (thousand)")
        a2.set_xlim(pd.Timestamp("2026-06-30 12:00"), pd.Timestamp("2026-07-31 12:00"))
        a2.xaxis.set_major_locator(mdates.DayLocator(bymonthday=[1, 8, 15, 22, 29]))
        a2.xaxis.set_major_formatter(mdates.DateFormatter("%b %-d"))
        a2.set_title("(b) July 2026: a month the model never saw", loc="left")
        a2.legend(loc="lower left", ncol=3, fontsize=7.5)
        rsave(fig, "fig_validation")


def report_figures():
    report_fig_cost(); report_fig_forest(); report_fig_crn(); report_fig_daily_lost()
    report_fig_penalty(); report_fig_status_quo(); report_fig_hmm_example()


if __name__ == "__main__":
    fig_demand(); fig_unmet(); fig_synthetic(); fig_validation(); fig_policies(); fig_daily_lost(); fig_sensitivity()
    report_figures()
