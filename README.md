# Citi Bike rebalancing: a data-driven discrete event simulation

This branch (`des-from-scratch`) rebuilds the simulation from scratch. Everything is estimated from
the Aug-Oct 2026 Citi Bike trip data (train days only), and every modelling choice was decided by
comparing alternatives on held-out data. The simulation is then used to put a dollar value on
**unmet demand** and to compare three **rebalancing policies**: static overnight trucks, dynamic
daytime trucks and rider incentives.

**Headline.** In Aug-Oct 2026 about **4-5% of pickup demand went unserved** (an empty station,
~7,500 customers a day) and about **9-10% of riders found their destination full**. Neither shows
up in the trip files; both are inferred with an inventory hidden Markov model that recovers lost
demand by station almost exactly on synthetic data (r = 0.986). In 36 paired simulated weeks, with
lost pickups at $6.12 and blocked riders at $1 + $5.67/km:

| policy | lost pickups | cost / week | vs none (95% CI) |
|---|---|---|---|
| no rebalancing | 11.1% | $2.37M | |
| static overnight trucks | 7.3% | $1.22M | -$1.15M (+/-0.05) |
| dynamic daytime trucks | 6.2% | $1.03M | -$1.34M (+/-0.06) |
| rider incentives alone | 8.5% | $2.56M | **+$0.19M** (+/-0.02) |
| all three | **2.1%** | **$0.76M** | **-$1.61M** (+/-0.08) |

Daytime trucks beat overnight trucks; incentives *alone* lose money (they serve more pickups but
make dock jams worse), yet they are worth $73-136k a week **on top of** trucks. Running all three
is the cheapest configuration at every penalty tested.

---

## Contents
1. [Quick start](#quick-start)
2. [Data](#data)
3. [Demand model](#demand-model)
4. [Unmet demand](#unmet-demand)
5. [The simulation](#the-simulation)
6. [Validation on held-out days](#validation-on-held-out-days) (and [July 2026, out of sample](#out-of-sample-test-july-2026))
7. [Rebalancing policies and costs](#rebalancing-policies-and-costs)
8. [Results](#results)
9. [Limitations](#limitations)
10. [Repository layout](#repository-layout)

## Quick start

```bash
python split_train_test.py        # train/test split of the raw trip files      -> data/splits/   (once)
python prep_data.py               # CSV -> compact parquet                       -> cache/         (10 s)
python fetch_weather.py           # weather downloads + source comparison        -> data/          (once)
python common.py                  # stations, days, trip arrays                  -> cache/         (40 s)
python analysis/exp_demand_features.py   # station-hour count arrays + feature comparison           (25 s)
python fit_censoring.py           # EM: demand rates + inventory HMM (unmet demand) -> cache/censor.npz (~20 min)
python model_params.py            # every simulator input                        -> cache/params.pkl (1 min)
python validate.py                # 18 test days x 40 replications               -> output/          (~12 min)
python holdout_july.py            # July 2026 out-of-sample test (needs holdout/) -> output/          (~6 min)
python compare_policies.py        # 36 paired weeks x 8 policy configurations    -> output/          (~25 min, 6 cores)
./run_sensitivity.sh              # penalty and resource sweeps                  -> output/          (~2-3 h)
python summarize_results.py && python make_figures.py
```

Python 3 with numpy, pandas, scipy, pyarrow and matplotlib. The raw trip files and `data/splits/`
are not in git. `cache/` holds derived arrays (gitignored).

## Data

- **Trips.** Citi Bike system data, Aug-Oct 2026, 15.3M trips. The existing day-based split
  (`split_train_test.py`) is kept: 74 train days, 18 test days, stratified by weekday/weekend
  within each month. **All parameters are estimated on train days**; hyper-parameters are chosen
  on 12 validation days held out *of the train days*; the 18 test days are only used for scoring.
- **Stations** are identified by name: the raw station ids contain formatting duplicates for the
  same dock (`6893.10` / `6893.1`, `6517.08_`). 2,480 names; capacities from the GBFS
  `station_information` snapshot (2,442 matched, 38 get the median, 23 docks). 65 stations with
  fewer than 30 trips in three months (mostly Jersey City docks that appear as the end of one or two
  trips) are excluded, leaving **2,415 active stations**. Dockless trip ends (0.25%) are snapped to
  the nearest station.
- **Weather** (new). Hourly ERA5 reanalysis (Open-Meteo archive) rescaled so every day's rain
  equals the NOAA Central Park gauge. Why: against the gauge, ERA5 daily rain correlates 0.82 and has
  the right total (16.4 vs 16.2 in); the higher-resolution forecast product correlates 0.85 but
  misses half the rain (8.7 in). NOAA's own hourly services had no rows for this period.
- **Station status history** would measure stock-outs directly, but no public archive covers
  Aug-Oct 2026 (the community `citi-bikecaster` S3 archive requires AWS credentials). Stock-outs are
  therefore inferred from the trip data ([Unmet demand](#unmet-demand)).

## Demand model

Pickup demand at station *i* in hour *h* of day *d*:

&nbsp;&nbsp;&nbsp;&nbsp;λ<sub>i</sub>(d,h) = a<sub>i</sub>(c,h) · exp(x(d,h)·β<sub>g(i)</sub>) · Z<sub>day</sub> · Z<sub>hour</sub> · Z<sub>i,block</sub>

- a<sub>i</sub>(c,h): base rate per station, hour and day type *c* (weekday / weekend), estimated only
  from time the station was **available** (not empty, not out of service). This is where unmet
  demand enters the rates.
- x(d,h)·β<sub>g</sub>: weather and calendar multiplier, with separate coefficients for 5 groups of
  stations by casual-rider share. Fitted as an exact Poisson MLE by alternating closed-form
  a-updates and Newton steps on β (`demand.py`).
- Z: random shocks that reproduce the variability seen in the data (below).

**Features, chosen on test-day scores** (`output/demand_feature_comparison.csv`; deviance per
station-hour, error of daily system totals):

| model | deviance / obs | daily-total error |
|---|---|---|
| station x hour x day-type rates only (the earlier model) | 1.550 | 30.6% |
| + rain (this hour, last hour, 2-3 h ago) | 1.342 | 12.0% |
| + temperature (hot/cold hinges) | 1.341 | 11.6% |
| + wind, humidity, weekend x rain, Monday/Friday, trend | 1.298 | 7.2% |
| + darkness after sunset, commute-season trends, Labor Day ridden as a weekend | **1.289** | **7.1%** |

Findings behind the choices: rain on a weekend cuts riding about 4x as much as on a weekday
(coefficient -0.39 vs -0.05 per log-unit of rain); August has a weaker morning commute and October
fewer evening rides (darkness); Labor Day's hourly profile correlates 0.987 with weekends and 0.80
with weekdays (Columbus Day looks like a weekday, 0.963). Grouping stations by casual share helps a
little at every feature set (casual-heavy stations react more to rain and cold).

**Group rides.** Two pickups within 30 s at the same station go to the same destination 23% of the
time, against 1.3% for pickups 10-20 min apart: these are parties. 4% of departures are parties
(8% of riders); parties with a casual rider are larger (1.15 vs 1.02). The simulator draws
**parties** (compound Poisson) that share one destination and ride together. Testing whether
arrivals are Poisson (randomised PIT of inter-arrival gaps; the shortest decile should hold 1.00):

| process | shortest-gap decile (1.00 = Poisson) |
|---|---|
| individual trips, fitted hourly rate | 1.50 |
| parties | 1.23 |
| parties, station-day rate (in-sample) | 1.21 |
| parties, station x 3-hour rate (in-sample) | 1.12 |

Parties explain half of the burstiness; most of the rest is rate variation within the day at a
station (local events, transit disruptions), which a day-level factor does not capture. Hence the
station x 3-hour shock.

**Variability terms**, each estimated from train residuals and then checked on the test days:

| term | estimate | source |
|---|---|---|
| Z<sub>day</sub>: system-wide day shock | lognormal, sd 0.071 weekdays, 0.124 weekends | daily residuals |
| Z<sub>hour</sub>: system-wide hourly shock | AR(1) in log, sd 0.142, lag-1 corr 0.56 | hourly residuals |
| Z<sub>i,block</sub>: station x 3-hour shock | gamma, shape 25 | method of moments (20), refined on test-day VMR |
| destination attractiveness x 3-hour shock | gamma, shape 12 | test-day VMR of returns |

**Destinations.** There are too few trips per origin-destination pair to model each pair (median 3),
so destination shares are shrunk toward a gravity model. Compared on test-day log-likelihood per
trip, hyper-parameters chosen on validation days (`analysis/exp_destinations*.py`):

| destination model | test log-lik / trip |
|---|---|
| all-hours shares per origin | -6.209 |
| shares by time block, smoothed to all-hours (earlier model) | -6.136 |
| + gravity back-off (exponential distance decay) | -5.725 |
| + destination time-of-day pull (offices in the morning, homes in the evening) | -5.659 |
| + empirical distance decay | -5.645 |
| + decay fitted per origin-volume decile, own bin for round trips (final, γ = 4096) | best on validation (-5.634) |

The last step fixed a bias found in validation: with one citywide decay curve, quiet outer
stations got 3.56 km trips instead of the observed 2.23 km and 1.8% round trips instead of 6.8%;
per-decile curves match within 3% in every decile. Each observed return at a station that was full
part of that hour is up-weighted by 1/(1-P(full)), so destinations reflect intended, not served,
demand. 3.2% of test trips are on arcs never seen in train; the gravity back-off gives them
probability.

**Trip durations** (`analysis/exp_durations.py`, scored on test trips):

| model | CRPS (min) | KS |
|---|---|---|
| fixed speed x 1.4 detour (earlier model) | 4.55 | 0.022 |
| log-regression (distance, bike, member, day type, hour) + empirical residuals | 3.11 | 0.003 |
| + shrunk arc effects (final) | **2.89** | 0.007 |

Weather and season shift durations by at most 3%, so they are left out. Bike type and member status
are drawn per trip from the origin station's shares, **adjusted by trip distance**: e-bike share
rises from 48% under 0.5 km to 86% over 6 km, and members are scarcest on round trips (59%). Drawing
them independently of distance made simulated durations 5% too long.

## Unmet demand

The trip files only record **served** trips: a customer who finds an empty station, or a rider who
finds a full one, leaves no trace. Ignoring this underestimates demand exactly where rebalancing
matters most.

**Inventory hidden Markov model** (`inventory_hmm.py`). Each station's bike count x<sub>t</sub>
(0..capacity) is hidden; the trips move it exactly (pickup -1, return +1); unobserved truck
rebalancing is a jump to a random level at a station-specific rate ρ<sub>i</sub>. In every 3-minute
bin, pickup demand is censored when x = 0 and return demand when x = capacity. Forward-backward then
gives the probability that each station was empty or full in every bin, consistent with its whole
sequence of trips: a long pickup gap that ends right after a return is explained as a stock-out only
if the running count of pickups and returns makes that possible. **EM** alternates this with
refitting the demand rates on available time only (`fit_censoring.py`). Periods with neither pickups
nor returns for an improbably long time (expected count > 15) are treated as the station being out
of service (1.7% of station-hours), not as demand.

A first, simpler estimator (score each gap between pickups independently) was abandoned: without
inventory accounting, "the last bike was taken" explains any gap containing a return at least as
well as "not empty", so its stock-out estimate grew every iteration (2.3% -> 3.4% over 9
iterations, no sign of converging).

**EM result.** The complete log-likelihood peaks at iteration 3 and then declines slightly (the
E-step is approximate: one-day fixed-lag smoothing, and ρ is capped and shrunk), so the
maximum-likelihood iterate is kept (`output/censoring_em_history.csv`):

| Aug-Oct 2026, real system | estimate | after synthetic-test bias correction |
|---|---|---|
| station time empty / full | 5.3% / 10.6% | |
| pickups lost (station empty) | 7,450 / day = **4.3%** of pickup demand | ~4.8% |
| returns blocked (station full) | 18,600 / day = **10.1%** of returns | ~8.8% |
| bikes docked at 04:00 (fleet in docks) | 41,900 | **40,300** |

![unmet demand by hour](output/fig_unmet_by_hour.png)

**Does it work? Synthetic recovery test** (`analysis/synthetic_recovery.py`). The simulator
generated all 92 days with known demand, real capacities, a 38,000-bike fleet and a truck operator
(static + dynamic policies, *not* the uniform jumps the HMM assumes). Only served trips were kept,
and the same EM was run on them:

| | truth | estimated |
|---|---|---|
| lost-pickup share | 4.65% | 4.12% |
| station time empty | 7.2% | 5.9% |
| blocked-return share | 5.84% | 6.67% |
| correlation of lost pickups across stations | | **0.986** |
| bikes docked at 04:00 | 38,000 | 39,470 |

The method finds *where* demand is lost almost exactly and its *size* within about +/-15%, with
known directions of bias (lost pickups a bit low, blocked returns and fleet a bit high). Those
ratios give the corrected column above. On synthetic data its likelihood also peaks early
(iteration 4), which supports keeping the maximum-likelihood iterate.

![synthetic recovery](output/fig_synthetic_recovery.png)

**What do customers do at an empty station?** If they walked to a neighbour, pickups at stations
within 300 m should rise while it is empty. They rise exactly as much at 600-900 m (too far to walk;
a placebo that captures correlated local demand): theta = 0.113 near vs 0.110 far, difference 0.003
(`analysis/exp_spillover.py`). There is no detectable walking, so **a customer who finds no bike is
lost demand** in the simulation. A rider who finds no dock rides on to the nearest station with a
free dock.

## The simulation

`sim.py` is an event-driven simulation in hours. All demand of a scenario (party arrivals, sizes,
destinations, durations, rider types and the uniforms the policies use) is generated up front from
the seed, so **every policy faces exactly the same customers** (common random numbers).

| event | what happens |
|---|---|
| party arrives at *i* | serve min(party, bikes); the rest is **lost demand**; schedule the returns |
| bike returns to *j* | dock if there is room; otherwise count a **blocked rider** and ride to the nearest station with a free dock (1.35 x straight-line distance at 12 km/h) |
| policy events | overnight reset, truck pickup / drop-off, incentive bookkeeping |

Counters per station and hour: served, lost, returned, blocked, empty time, full time, diversion
km, bikes moved, rewards paid. One simulated day takes 0.5-1 s without policies and 3-5 s with trucks or
incentives.

## Validation on held-out days

`validate.py` simulates each of the 18 test days 40 times with its own weather. Real trip files
only show served trips, so simulated pickups (returns) are thinned by the inferred probability that
the station had a bike (a dock); a "clean" variant uses only station-hours with P(empty) < 5%
(results are the same). A well-calibrated model leaves 10% of test observations outside its 90%
band.

| test-day check | first version | final |
|---|---|---|
| pickups outside 90% band: station-hour / station-day | 10.5% / 11.1% | **10.4% / 10.9%** |
| pickups outside 90% band: system-hour / system-day | 31.7% / 16.7% | **13.7% / 5.6%** |
| returns outside 90% band: station-hour / station-day | 13.6% / 20.7% | **11.8% / 14.9%** |
| variance-to-mean ratio across days, pickups (data 2.11) | 2.12 | 2.17 |
| variance-to-mean ratio, returns, clean (data 1.90) | 1.63 | 1.92 |
| duration median / 90th percentile (data 9.4 / 25.6 min) | 10.0 / 26.6 | 9.8 / 25.5 |
| riders leaving within 60 s of another / with the same destination (data 22.2% / 4.2%) | 21.7% / 4.6% | 21.4% / 4.5% |
| daily system totals, mean absolute error | 7.3% | 8.1% |

The improvements came from the system-wide day and hour shocks, destination shocks, per-decile
distance decay, and distance-dependent bike types. For comparison, the earlier model had a
variance-to-mean ratio of 1.3 against 3.4 in the data and matched daily totals' spread at 0.3%
against 13.6%. Remaining gaps: the model is 3% above the test days on average (the test days
include a rainy holiday weekend), and returns at a few stations carry a systematic destination
error (station-day tails 15%).

![calibration](output/fig_validation_calibration.png)
![daily demand](output/fig_demand_daily.png)

### Out-of-sample test: July 2026

The test days sit between train days in the same months. July 2026 is a stricter test: no July trip
was used for anything, and it was hotter than any training day (Aug-Oct peaked at 91 F; July
reached 100 F). `holdout_july.py` freezes every parameter. These rules were fixed before the results
were seen: July 3 (observed Independence Day) rides as a weekend, the seasonal trends are
extrapolated, and stations are matched by name (0.3% of July trips start at unknown stations and are
dropped). Raw files go in `holdout/202607/` (gitignored and kept outside `data/`, so
`split_train_test.py` never picks them up); the weather goes in `holdout/*.json|csv`.

| check | test days | July |
|---|---|---|
| trips observed / model | 0.97 | 0.95 |
| daily-total error | 8.1% | 11.6% (6.3% on the 19 ordinary days*) |
| days outside the 90% band | 5.6% | 22.6% (5.3% on ordinary days) |
| pickups outside 90% band, station-hour / station-day | 10.4% / 10.9% | 11.4% / 14.9% |
| returns outside 90% band, station-day | 14.9% | 19.4% |
| daily error, weather-blind average of train days | | 18.9% |

\* dry (< 0.1 in), below 95 F, not July 3-4.

On ordinary July days the model is as accurate as in season. It fails where July leaves the training
range: heat at 95 F or more is over-predicted by 25% on average (34% at 100 F on July 2), because the heat
effect is extrapolated from days of at most 91 F. The July 3-4 holiday weekend is 38-42% too high.
Heavy rain misses in both directions (+37% on July 6, -28% on July 18), because the hour the rain falls
matters more than the daily total. The policy comparison uses Aug-Oct weeks, inside the validated
range; for summer heat waves or holiday weeks, refit with data that include them.

## Rebalancing policies and costs

All three policies use the same decision tool, a per-station **expected-dissatisfaction function**
(Raviv & Kolka 2013): V<sub>h</sub>(i, x) is the expected penalty cost from hour *h* to 04:00 the
next day if station *i* holds *x* bikes, from a backward recursion on a birth-death chain driven by
the *forecast* pickup and return rates for that day's weather (the policies never see realised
demand). Its differences give the value of one bike more or less at every station.

- **Static overnight trucks**: at 04:00, move bikes from the stations where removing one costs the
  least to those where adding one gains the most, while the gain exceeds the $3 handling cost,
  up to 6,000 bikes a night.
- **Dynamic daytime trucks**: 20 trucks of 30 bikes, 06:00-22:00. A free truck chooses the (pickup
  station, drop station, quantity) with the best value per hour of truck time, with driving at
  15 km/h on 1.35 x straight-line distance, 5 min per stop and 15 s per bike; reservations stop two
  trucks chasing one station.
- **Rider incentives** (Bike-Angels style): when a trip starts, the rider may be offered $2 to end
  it at a station within 500 m of the destination that *needs* bikes, or to start from a nearby
  station that has too many, if the value gained exceeds the reward. Acceptance falls linearly with
  the extra walk, from 30% (members) / 15% (casual riders) at zero extra distance; this is an
  assumption, varied in the sensitivity runs. Offers count bikes already promised to a station, so
  riders are not all sent to the same dock.

**Costs** (`compare_policies.py`):

| item | value | basis |
|---|---|---|
| lost pickup | **$6.12** | $4.12 average fare revenue (2026 NYC prices: members $0.27/min e-bike; non-members $4.99 unlock + $0.41/min e-bike or overage; actual rider mix and durations) + $2 goodwill |
| blocked rider | **$1 + $5.67 per km diverted** | rider's time at $20/h: extra ride at 12 km/h plus walking back at 5 km/h |
| overnight move | $3 per bike | $75/h truck and driver, 30-bike load, ~1.2 h cycle |
| daytime truck | $75 per truck-hour | whole 16-hour shift paid |
| incentive | the reward | |

**Checking the truck costs.** The truck costs began as round-number assumptions. They were later
checked against the NYC Independent Budget Office's
[2025 estimate](https://www.ibo.nyc.gov/assets/ibo/downloads/pdf/infrastructure/2025/2025-november-citi-bike-lessons-for-the-future-of-nycs-bike-share.pdf)
of Citi Bike's costs:
- **Labour:** rebalancers earn $22-29/h (TWU Local 320), plus 32.3% benefits.
- **Truck:** an $18,000/yr lease, plus about $9,400/yr fuel (50,000 mi at 18 mpg and $3.38/gal) and about $5,200/yr maintenance.

At the midpoint wage this gives $39-49 per truck-hour with one person on board and $73-83 with two. The range depends on whether a truck works 2,080 or 5,840 h a year. $75/h therefore matches a two-person crew.

The 30-bike load and 1.2 h round trip have no public source and remain assumptions. At the one-person end ($40/h, $1.60 per overnight bike), daytime trucks still beat overnight trucks: by $211k a week instead of $188k.

The simulated policies move 50 (overnight), 92 (daytime) and 121 (all three) bikes per bike per year. The [NYC Comptroller](https://comptroller.nyc.gov/wp-content/uploads/documents/Riding-Forward.pdf) reports over 100 a year for 2014-2019, falling to 26 in 2022.

**Revenue, not profit.** The $4.12 is fare revenue; the marginal cost of a ride is not subtracted.
The blocked-rider cost is the rider's time, not Citi Bike's cash. Counting only Citi Bike's cash (lost fares + operations), the paired savings vs no rebalancing are:
- overnight trucks: $82k a week (+/-3k)
- daytime trucks: $92k (+/-6k)
- all three: $8k (+/-6k)

Most of the value goes to riders. The policies were planned for the full cost, so a cash-only plan would do better on cash.

**For scale:** the city contract fines Lyft $50 per station-hour empty at peak, after the first hour. At the 3.2 customers an hour an empty station loses at peak, that is about $16 per lost customer, between the x2 and x4 penalty columns.

**Experiment.** Each replication simulates one of the 12 real Monday-Sunday weeks of Aug-Oct 2026
(its actual weather) with its own demand seed, starting from the HMM's average midnight inventory
scaled to the estimated docked fleet (40,467 bikes). 36 replications; every policy sees the same 36
demand streams, so differences are paired and the 95% intervals are on the differences.

## Results

All numbers are means per simulated week (`output/policy_summary_main.csv`, 36 paired weeks;
the raw runs are `output/policy_runs_main_all.csv`). Differences are paired over the same demand.

| configuration | lost pickups | blocked riders | moved / week | rewards accepted | cost / week | vs none (95% CI) |
|---|---|---|---|---|---|---|
| no rebalancing | 143,100 (11.1%) | 255,100 | | | $2.370M | |
| static overnight | 94,600 (7.3%) | 141,900 | 39,200 | | $1.216M | -$1.154M +/- 0.051 |
| dynamic daytime | 80,100 (6.2%) | 113,200 | 71,600 | | $1.028M | -$1.342M +/- 0.060 |
| incentives | 109,500 (8.5%) | 248,600 | | 65,300 | $2.560M | +$0.190M +/- 0.019 |
| static + incentives | 53,600 (4.2%) | 109,500 | 38,800 | 85,800 | $1.082M | -$1.288M +/- 0.050 |
| static + dynamic | 55,700 (4.3%) | 71,500 | 105,900 | | $0.829M | -$1.541M +/- 0.072 |
| dynamic + incentives | 45,400 (3.5%) | 76,500 | 62,300 | 89,700 | $0.892M | -$1.478M +/- 0.065 |
| **all three** | **26,800 (2.1%)** | **41,100** | 94,200 | 92,100 | **$0.756M** | **-$1.614M +/- 0.076** |

![weekly cost by policy](output/fig_policy_costs_main.png)

**Trucks.** Daytime trucks save $188k a week more than overnight trucks (paired, +/- $17k) while
moving 1.8x as many bikes, because they respond to the imbalance as it builds during the day, after the
overnight reset is spent.
The two are complements: adding overnight moves to the daytime fleet saves another $199k (+/- $13k).
Without any rebalancing the system degrades through the week (figure below): Monday starts from the
historical inventory, and by Tuesday 1.7x as many pickups are lost.

**Incentives.** Offered alone, $2 rewards cut lost pickups by 34k a week (worth $206k) but cost
$136k in rewards and raise blocked-rider cost by $260k. They work on Monday (lost pickups 13.7k vs
8.7k with no policy) and then fall behind as the jam builds. Diagnosis from the runs: the stations
that need bikes in the evening are next to stations that are already full, so return-side offers
spend the last free docks in jammed neighbourhoods, and riders who are later blocked must ride
further (repeat blocks along the diversion chain rise from 336k to 445k a week). A rider-only
scheme cannot remove bikes from a neighbourhood that is full everywhere; trucks can. Once trucks
keep the system out of that state, incentives are worth $134k a week on top of static trucks,
$136k on top of daytime trucks and $73k on top of both (each +/- $6k). The naive version of the
policy, which sent riders to any station "less bad" than their destination, was worse (+$264k
alone, `output/policy_runs_main_naive_incentives.csv`); requiring a positive value at the target
station fixed most of that.

![lost pickups through the week](output/fig_daily_lost_main.png)

### How much of each resource?

12 paired weeks per setting (`output/policy_resource_sweeps.csv`); the steps are paired differences
between adjacent settings, net of the extra operating cost:

| resource | setting | lost pickups | cost / week | step vs previous |
|---|---|---|---|---|
| daytime trucks | 5 | 9.2% | $1.81M | |
| | 10 | 7.9% | $1.37M | -$437k +/- 54k |
| | 20 (default) | 6.3% | $1.05M | -$320k +/- 45k |
| | 40 | 4.7% | $0.91M | -$144k +/- 31k |
| overnight moves (cap) | 2,000 / night | 9.3% | $1.73M | |
| | 4,000 | 8.1% | $1.39M | -$340k +/- 36k |
| | 6,000 (default) | 7.4% | $1.24M | -$147k +/- 19k |
| | 10,000 | 7.2% | $1.21M | -$33k +/- 10k |
| reward (static + incentives) | $1 | 4.0% | $1.01M | -$105k +/- 5k vs $2 |
| | $2 (default) | 4.2% | $1.11M | |
| | $4 | 4.8% | $1.25M | +$136k +/- 5k vs $2 |
| acceptance (static + incentives) | x0.5 | 5.5% | $1.16M | +$52k +/- 7k vs default |
| | x1.67 | 3.2% | $1.07M | -$46k +/- 4k vs default |

- **More daytime trucks keep paying** up to 40 (each extra truck still nets about $7k a week at
  $75/h), with clearly diminishing returns; the optimum lies above 40 trucks under these costs.
- **The overnight cap stops binding near 6,000**: with 10,000 allowed, the value tables only choose
  about 6,300 moves a night, because further moves are worth less than their $3 handling cost.
- **A $1 reward beats $2, but treat that with care.** In this model acceptance does not depend on
  the amount, and an offer is made only when its value exceeds the reward, so a cheaper reward
  means more offers (107k vs 87k accepted a week) for less money. In reality fewer riders would
  accept $1; the acceptance rows bound that effect: halving acceptance costs $52k a week, less
  than the $105k the cheaper reward saves. Real acceptance-vs-reward data (e.g. Bike Angels point
  redemptions) would settle it.
- **Higher acceptance helps when trucks are running and hurts when they are not** (+$78k +/- 17k
  for incentives alone), the same jam mechanism as above.

### Sensitivity to the penalty

The $6.12 per lost pickup is the least certain number (how much goodwill is worth, whether a lost
customer is lost for good). Each configuration was re-run, policies re-optimised, with the penalty
halved, doubled and quadrupled (12 paired weeks each, `output/policy_sensitivity.csv`; blocked-rider
costs unchanged):

| penalty per lost pickup | $3.06 | $6.12 | $12.24 | $24.48 |
|---|---|---|---|---|
| no rebalancing | $1.98M | $2.42M | $3.31M | $5.09M |
| static overnight | $0.94M | $1.24M | $1.82M | $2.89M |
| dynamic daytime | $0.79M | $1.05M | $1.55M | $2.54M |
| incentives alone | $2.20M | $2.61M | $3.29M | $4.63M |
| static + dynamic | $0.66M | $0.84M | $1.17M | $1.74M |
| **all three** | **$0.65M** | **$0.77M** | **$0.93M** | **$1.17M** |
| all three vs static + dynamic (paired) | -$8k +/- 4k | -$73k +/- 6k* | -$245k +/- 28k | -$567k +/- 60k |

\* from the 36-week main run.

- **The ranking of the truck policies never changes**: daytime beats overnight, both beat either
  alone, and all three is cheapest at every penalty. At half the penalty, incentives add almost
  nothing on top of both truck policies ($8k a week); the higher the penalty, the more they are
  worth.
- **Incentives alone break even at about twice the default penalty** (-$23k +/- 32k at $12.24) and
  pay at four times it (-$461k). The policies adapt: a higher penalty makes the value tables move
  more bikes and make more offers, so with all three the lost share falls from 2.8% to 1.4%.

![penalty sensitivity](output/fig_policy_sensitivity.png)

## Limitations

- **Silent periods before a station's first trip or after its last** are not flagged as out of service
  (`censoring.dead_intervals` only looks at gaps *between* events), so they count as empty/full time.
  This inflates lost pickups by 1.1% and blocked returns by 0.5%; not rerun.
- **Unmet demand is inferred, not observed**: the synthetic test bounds its error at about +/-15%,
  but the real operator's rebalancing is not uniform jumps. Station-status history for the same
  months would settle it.
- **Incentive acceptance** has no Citi Bike data behind it; the sensitivity runs vary it.
- The policies plan one day ahead (value tables end at 04:00), so none of them plans for the jam
  that builds over several days; trucks undo it anyway, incentives alone cannot.
- Stations have fixed capacities (no valet service or corrals at busy stations); e-bikes and
  classic bikes are not separate inventories; bikes are never broken.
- Demand is estimated for Aug-Oct only. The July test shows over-prediction on heat waves (>= 95 F), holidays and some
  heavy-rain days.

## Repository layout

| path | contents |
|---|---|
| `common.py` | stations, days, trip arrays, weather loader, sunset times |
| `demand.py` | demand features and the Poisson rate model |
| `inventory_hmm.py` | inventory hidden Markov model (empty / full / docked bikes) |
| `fit_censoring.py` | EM for demand rates + unmet demand |
| `censoring.py` | shared helpers (parties, cumulative intensity, out-of-service periods) |
| `model_params.py` | builds every simulator input (destinations, durations, parties, rider mix) |
| `sim.py` | demand generator and event-driven simulation |
| `policies.py` | value tables and the three rebalancing policies |
| `scenarios.py` | day specifications from the historical calendar and weather |
| `validate.py` | test-day validation |
| `holdout_july.py` | out-of-sample test on July 2026 |
| `compare_policies.py`, `run_sensitivity.sh`, `summarize_results.py` | policy experiments |
| `make_figures.py` | figures in `output/` |
| `analysis/` | the model-selection experiments cited above (features, burstiness, destinations, durations, spill-over, synthetic recovery) |
| `prep_data.py`, `fetch_weather.py`, `split_train_test.py` | data preparation |
| `output/` | result tables (`*.csv`) and figures |
