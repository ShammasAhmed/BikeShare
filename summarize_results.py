"""Collect the experiment outputs into the tables used by README.md.

  output/policy_summary_main.csv      all 8 configurations, 36 paired weeks (main + main_pairs runs)
  output/policy_sensitivity.csv       weekly cost vs the lost-pickup penalty (x0.5, x1, x2, x4)
  output/policy_resource_sweeps.csv   trucks / overnight moves / reward / acceptance sweeps
"""
import os

import pandas as pd

from compare_policies import COSTS, summarize


def main():
    runs = [pd.read_csv("output/policy_runs_main.csv")]
    if os.path.exists("output/policy_runs_main_pairs.csv"):
        runs.append(pd.read_csv("output/policy_runs_main_pairs.csv"))
    df = pd.concat(runs, ignore_index=True).drop_duplicates(["rep", "policy"], keep="last")
    df.to_csv("output/policy_runs_main_all.csv", index=False)
    s = summarize(df)
    s.to_csv("output/policy_summary_main.csv", index=False)

    rows = []
    for scale, tag in [(1.0, "main_all"), (0.5, "pen0.5"), (2.0, "pen2"), (4.0, "pen4")]:
        p = f"output/policy_runs_{tag}.csv"
        if not os.path.exists(p):
            continue
        d = pd.read_csv(p)
        if tag == "main_all":   # same 12 replications as the penalty runs, for a like-for-like curve
            d = d[d.rep < 12]
        ss = summarize(d)
        for _, r in ss.iterrows():
            rows.append(dict(lost_cost=COSTS["lost"] * scale, policy=r.policy, cost_total=r.cost_total,
                             lost_share=r.lost_share, d_cost_total=r.get("d_cost_total"),
                             d_cost_total_ci=r.get("d_cost_total_ci")))
    pd.DataFrame(rows).to_csv("output/policy_sensitivity.csv", index=False)

    rows = []
    for tag, label in [("trucks5", "5 trucks"), ("trucks10", "10 trucks"), ("main_all", "20 trucks (default)"),
                       ("trucks40", "40 trucks"), ("moves2000", "2,000 moves/night"),
                       ("moves4000", "4,000 moves/night"), ("main_all", "6,000 moves/night (default)"),
                       ("moves10000", "10,000 moves/night"), ("reward1", "$1 reward"),
                       ("main_all", "$2 reward (default)"), ("reward4", "$4 reward"),
                       ("acclow", "acceptance x0.5"), ("acchigh", "acceptance x1.67")]:
        p = f"output/policy_runs_{tag}.csv"
        if not os.path.exists(p):
            continue
        d = pd.read_csv(p)
        d = d[d.rep < 12]
        if tag == "main_all":
            keep = {"20 trucks (default)": ["none", "dynamic"], "6,000 moves/night (default)": ["none", "static"],
                    "$2 reward (default)": ["none", "incentives", "static+incentives"]}[label]
            d = d[d.policy.isin(keep)]
        ss = summarize(d)
        for _, r in ss[ss.policy != "none"].iterrows():
            rows.append(dict(setting=label, policy=r.policy, lost_share=r.lost_share, cost_ops=r.cost_ops,
                             cost_total=r.cost_total, d_cost_total=r.d_cost_total, d_cost_total_ci=r.d_cost_total_ci,
                             moved=r.overnight_moved + r.truck_moved, accepts=r.incent_accepts))
    pd.DataFrame(rows).to_csv("output/policy_resource_sweeps.csv", index=False)
    pd.set_option("display.width", 220)
    print(s[["policy", "lost_share", "blocked", "cost_lost", "cost_blocked", "cost_ops", "cost_total", "d_cost_total",
             "d_cost_total_ci"]].round(3).to_string())


if __name__ == "__main__":
    main()
