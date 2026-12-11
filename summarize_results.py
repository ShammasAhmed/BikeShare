"""Collect the experiment outputs into the tables used by README.md.

  output/policy_summary_main.csv      all 8 configurations, 36 paired weeks (main + main_pairs runs)
"""
import os

import pandas as pd

from compare_policies import summarize


def main():
    runs = [pd.read_csv("output/policy_runs_main.csv")]
    if os.path.exists("output/policy_runs_main_pairs.csv"):
        runs.append(pd.read_csv("output/policy_runs_main_pairs.csv"))
    df = pd.concat(runs, ignore_index=True).drop_duplicates(["rep", "policy"], keep="last")
    df.to_csv("output/policy_runs_main_all.csv", index=False)
    s = summarize(df)
    s.to_csv("output/policy_summary_main.csv", index=False)

    pd.set_option("display.width", 220)
    print(s[["policy", "lost_share", "blocked", "cost_lost", "cost_blocked", "cost_ops", "cost_total", "d_cost_total",
             "d_cost_total_ci"]].round(3).to_string())


if __name__ == "__main__":
    main()
