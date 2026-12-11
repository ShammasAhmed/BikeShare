# The Bike Rebalancing Problem

*Vivian Mitchell, Shammas Ahmed. CMOR 451, Fall 2026.*

A discrete event simulation of the whole Citi Bike system (2,415 stations), built from the public
trip data for August–October 2026. We use it to compare three ways of rebalancing bikes: overnight
trucks, daytime trucks and rider incentives. Citi Bike already runs trucks and its Bike Angels
program, so we ask **what it could add** to that. Running all three tools together **roughly halves
the share of customers who find no bike** compared with the current system (2.1% against an
estimated 4.3%).

## Codebase

The model is in five files:

| file | what it does |
|---|---|
| [`sim.py`](sim.py) | **The discrete event simulation.** `generate_demand` draws a week of customers from a seed before the run: group arrivals, destinations, trip durations and rider types. `Simulation` then plays out pickups, returns and rebalancing events, and counts lost pickups, blocked returns and the time each station spends empty or full. |
| [`inventory_hmm.py`](inventory_hmm.py) | **The inventory hidden Markov model.** It infers each station's hidden bike count (0 to capacity) in 3-minute steps from the observed pickups and returns, and treats unseen truck moves as random jumps. It gives the probability that a station was empty or full, which is how we estimate **unmet demand** that the trip data do not record (`infer`). |
| [`demand.py`](demand.py) | **Pickup demand model.** A Poisson rate for each station, hour and day type, multiplied by weather and calendar effects (`DemandModel`). The rate is fitted only on time when the station had bikes. |
| [`policies.py`](policies.py) | **The three rebalancing policies** (`StaticOvernight`, `DynamicTrucks`, `Incentives`, and `Combined` to run several at once). They all plan with the same value function V(i, x): the expected future cost of lost and blocked customers if station i holds x bikes, computed from that day's *forecast* demand (`ValueTables`). |
| [`fit_censoring.py`](fit_censoring.py) | Fits the demand rates and the HMM together with EM, since each needs the other. |

These files run the experiments:

| file | what it does |
|---|---|
| [`model_params.py`](model_params.py) | Builds every simulator input from the training days: destination probabilities, durations, group sizes and rider mix. |
| [`validate.py`](validate.py), [`holdout_july.py`](holdout_july.py) | Validation on the 18 held-out test days, and on July 2026, a month the model never saw. |
| [`compare_policies.py`](compare_policies.py) | Runs the policy comparison: 8 configurations × 36 paired weeks with common random numbers. |
| [`make_figures.py`](make_figures.py) | Draws the figures in `figures/`. |

Supporting code: data preparation (`split_train_test.py`, `prep_data.py`, `fetch_weather.py`,
`common.py`), shared helpers (`censoring.py`, `scenarios.py`), the results table
(`summarize_results.py`), the station-hour count arrays (`analysis/exp_demand_features.py`) and the
HMM's synthetic recovery test (`analysis/synthetic_recovery.py`).
Tables and figures go to `output/` and `figures/`.

## What we did

**Data.** We used 15.3 million Citi Bike trips from August–October 2026. The days were split into 74
training days and 18 test days, stratified by weekday and weekend within each month. July 2026 was
held out as an out-of-sample test.

**Unmet demand.** The trip files only record *served* trips. A customer who finds an empty station
leaves no record. The inventory HMM fills that gap. Under Citi Bike's current operations, it finds
that stations were empty 5.3% of the time and full 10.6% of the time. That means **4.3% of pickup
demand was lost** (about 7,450 customers a day) and **10.1% of returns were blocked**. As a check, we
generated three months of synthetic trips where the lost demand was known. The HMM recovered which
stations lose customers almost exactly (correlation 0.986 across stations).

![HMM example](figures/fig_hmm_example.png)
*Franklin St & Dupont St, Tuesday 20 October 2026. The HMM infers that the station sat empty for
most of the morning rush. The sudden rise at 11:00 is a truck delivery it inferred.*

**Simulation.** Customers arrive as a Poisson process, pick a destination and ride. A customer who
finds an empty station is lost. A rider who finds a full station rides on to the nearest free dock.
On the held-out test days the model matches daily trip totals within 8%. It is well calibrated
down to individual station-hours: 10.4% of observations fall outside its 90% band, against a target
of 10%.

**Policy comparison.** We simulated each of the 12 real Monday–Sunday weeks 3 times (n = 36
replications) under all 2³ = 8 combinations of the three tools. Every configuration faces the same
customers (common random numbers). This cut the variance of the paired differences by a factor of
1.7 to 158. The weekly cost counts $6.12 per lost pickup, $1 + $5.67/km per blocked rider, and the
cost of trucks and rewards.

| configuration | pickups lost | cost / week | vs no rebalancing (95% CI) |
|---|---|---|---|
| no rebalancing | 11.1% | $2.37M | |
| overnight trucks | 7.3% | $1.22M | −$1.15M ± 0.05 |
| daytime trucks | 6.2% | $1.03M | −$1.34M ± 0.06 |
| incentives | 8.5% | $2.56M | +$0.19M ± 0.02 |
| overnight + daytime | 4.3% | $0.83M | −$1.54M ± 0.07 |
| **all three** | **2.1%** | **$0.76M** | **−$1.61M ± 0.08** |

![weekly cost by configuration](figures/fig_policy_cost.png)

- **Daytime trucks beat overnight trucks** by $188k a week, and the two complement each other.
- **Incentives alone raise the cost.** They fill the last free docks in neighbourhoods that are
  already full. On top of trucks, they save $73k–$136k a week.
- **Compared with today's system** (estimated by the HMM), either truck policy alone does worse.
  Both truck policies together roughly match it, and adding incentives improves on it. All three
  together would serve about 28,000–35,000 more customers a week.

![compared with Citi Bike today](figures/fig_status_quo.png)

## Reproducing

```bash
python split_train_test.py && python prep_data.py && python fetch_weather.py && python common.py
python analysis/exp_demand_features.py   # station-hour count arrays
python fit_censoring.py                  # demand rates + inventory HMM (~20 min)
python model_params.py                   # simulator inputs -> cache/params.pkl
python validate.py && python holdout_july.py
python compare_policies.py               # 8 configurations x 36 paired weeks (~25 min, 6 cores)
python summarize_results.py && python make_figures.py
```

This needs Python 3 with numpy, pandas, scipy, pyarrow and matplotlib. The raw trip files (from
[Citi Bike System Data](https://citibikenyc.com/system-data)) go in `data/`, and July's go in
`holdout/202607/`. Neither is in git, and nor is `cache/`.
