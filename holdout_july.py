"""Out-of-sample test on July 2026: a whole month the model never saw.

The 18 test days in validate.py are interleaved with the train days of the same three months, so they
share the season, the station network and the neighbouring days' conditions. July 2026 is outside
all of that: no July trip was used to estimate anything, and July was hotter (mean high 84 F, up to
100 F) than any training week. Every parameter is frozen at its Aug-Oct value.

Decisions fixed before looking at the July results:
  * Holidays are ridden as weekends (the rule found for Labor Day): Fri Jul 3, the observed
    Independence Day, is a weekend day; Sat Jul 4 already is.
  * The seasonal trend terms are extrapolated linearly (what the fitted model says). A variant that
    holds them at their Aug 1 value is reported alongside, from expected values only.
  * Stations are matched by name to the Aug-Oct station table. Trips from stations the model does not
    know (new or renamed docks) are dropped and counted; dockless ends are snapped to the nearest
    station as in common.build_base.
  * As in validate.py, simulated pickups (returns) are thinned by the probability that the station
    had a bike (a dock), from one pass of the inventory HMM over the July trips with the model's
    predicted July rates (no refit of any demand parameter).

Inputs : holdout/202607/*.csv (trip files), holdout/weather_raw_july.json, holdout/noaa_daily_centralpark_july.csv
Outputs: output/holdout_july_summary.csv, output/holdout_july_daily.csv, cache/july_*.npz
"""
import demand

ND_J = 31
demand.ND = ND_J      # must happen before importing modules that copy ND (inventory_hmm, censoring, ...)

import glob  # noqa: E402
import json  # noqa: E402
import time  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

T0J = pd.Timestamp("2026-07-01")
ND_TRAIN = 92                       # Aug 1 = day 0 of the training calendar
HOLIDAYS_AS_WEEKEND = ["2026-07-03"]


def build_trips():
    import pyarrow as pa
    import pyarrow.csv as pv
    cols = ["rideable_type", "started_at", "ended_at", "start_station_name", "end_station_name",
            "end_lat", "end_lng", "member_casual"]
    parts = []
    for f in sorted(glob.glob("holdout/202607/202607-citibike-tripdata_*.csv")):
        t = pv.read_csv(f, convert_options=pv.ConvertOptions(
            include_columns=cols, column_types={"started_at": pa.timestamp("ms"), "ended_at": pa.timestamp("ms"),
                                                "start_station_name": pa.string(), "end_station_name": pa.string()}),
            read_options=pv.ReadOptions(block_size=1 << 26))
        parts.append(t.to_pandas())
    df = pd.concat(parts, ignore_index=True)
    n_raw = len(df)
    st = pd.read_csv("cache/stations.csv")
    idx = pd.Series(np.arange(len(st)), index=st.name)
    sn = df.start_station_name.fillna("")
    en = df.end_station_name.fillna("")
    s = idx.reindex(sn).to_numpy()
    e = idx.reindex(en).to_numpy()
    dockless = (en == "").to_numpy()
    snap = dockless & df.end_lat.notna().to_numpy()
    if snap.any():
        from scipy.spatial import cKDTree
        k = np.cos(np.radians(40.73))
        tree = cKDTree(np.c_[st.lat.to_numpy(), st.lon.to_numpy() * k])
        _, j = tree.query(np.c_[df.end_lat.to_numpy()[snap], df.end_lng.to_numpy()[snap] * k])
        e[snap] = j
    ts = (df.started_at - T0J).dt.total_seconds().to_numpy() / 3600
    te = (df.ended_at - T0J).dt.total_seconds().to_numpy() / 3600
    in_month = (ts >= 0) & (ts < ND_J * 24)
    unknown_start = np.isnan(s) & (sn != "").to_numpy() & in_month
    unknown_end = np.isnan(e) & ~dockless & in_month
    keep = in_month & ~np.isnan(s)
    trips = dict(s=s[keep].astype(np.int32), e=np.nan_to_num(e[keep], nan=-1).astype(np.int32),
                 ts=ts[keep], te=te[keep],
                 ebike=(df.rideable_type == "electric_bike").to_numpy()[keep],
                 member=(df.member_casual == "member").to_numpy()[keep],
                 dockless=dockless[keep], is_test=np.ones(keep.sum(), bool))
    order = np.argsort(trips["ts"], kind="stable")
    trips = {k: v[order] for k, v in trips.items()}
    info = dict(trips_raw=n_raw, trips_in_month=int(in_month.sum()), trips_kept=int(keep.sum()),
                unknown_start_share=float(unknown_start.sum() / in_month.sum()),
                unknown_end_share=float(unknown_end.sum() / in_month.sum()),
                unknown_start_names=int(pd.Series(sn[unknown_start]).nunique()))
    np.savez_compressed("cache/july_base.npz", **trips)
    return trips, info


def load_trips():
    z = np.load("cache/july_base.npz")
    return {k: z[k] for k in z.files}


def load_weather_july():
    """Same construction as common.load_weather: ERA5 hourly timing rescaled to the NOAA gauge's daily rain."""
    w = pd.DataFrame(json.load(open("holdout/weather_raw_july.json"))["hourly"])
    w["time"] = pd.to_datetime(w["time"])
    w["day"] = w.time.dt.normalize()
    noaa = pd.read_csv("holdout/noaa_daily_centralpark_july.csv", parse_dates=["DATE"]).set_index("DATE")
    era_day = w.groupby("day").precipitation.transform("sum")
    gauge = w.day.map(noaa.PRCP)
    scale = np.where(era_day > 0, gauge / era_day.where(era_day > 0, 1), 0.0)
    precip = w.precipitation * scale
    precip = np.where((era_day == 0) & (gauge > 0), gauge / 24, precip)
    out = pd.DataFrame({"hour": ((w.time - T0J).dt.total_seconds() / 3600).round().astype(int),
                        "temp": w.temperature_2m, "precip": precip, "wind": w.wind_speed_10m,
                        "humidity": w.relative_humidity_2m, "day_precip": gauge,
                        "day_tmax": w.day.map(noaa.TMAX)})
    return out.set_index("hour")


def july_days():
    dates = pd.date_range("2026-07-01", "2026-07-31", freq="D")
    days = pd.DataFrame({"date": dates, "d": np.arange(ND_J)})
    days["weekend"] = (dates.dayofweek >= 5) | dates.isin(pd.to_datetime(HOLIDAYS_AS_WEEKEND))
    days["split"] = "holdout"
    return days


def july_specs(days, trend_mode="extrapolate"):
    from sim import DaySpec
    demand.load_weather = load_weather_july
    F = demand.features(days)
    if trend_mode == "extrapolate":     # July day k is day k - 31 of the training calendar
        tr = (np.arange(ND_J) - ND_J) / ND_TRAIN - 0.5
    else:                               # hold at the Aug 1 value
        tr = np.full(ND_J, -0.5)
    hh = np.arange(24)[None, :]
    wkd = (~days.weekend.to_numpy())[:, None].astype(float)
    F["trend"] = np.repeat(tr[:, None], 24, 1)
    F["am_trend"] = wkd * ((hh >= 6) & (hh < 10)) * F["trend"]
    F["pm_trend"] = ((hh >= 16) & (hh < 24)) * F["trend"]
    names = demand.FEATURE_SETS["full+season"]
    return [DaySpec(days.weekend.iat[d], np.stack([F[n][d] for n in names], 1), str(days.date.iat[d].date()))
            for d in range(ND_J)]


def availability(trips, P, specs, ratR):
    """One E-step of the inventory HMM on the July trips with the model's predicted July rates."""
    from fit_censoring import find_dead
    from inventory_hmm import infer
    from sim import day_rates
    S = P["S"]
    ratP = np.stack([day_rates(P, sp) for sp in specs], 1)          # (S, 31, 24)
    act = np.repeat(demand.active_mask(trips, S)[:, :, None], 24, 2)
    N = demand.count_array(trips["s"], trips["ts"], S)
    R = demand.count_array(trips["e"], trips["te"], S)
    G = int(P["groups"].max()) + 1
    facP = demand.realized_factor(N, ratP * act, P["groups"], G)[P["groups"]]
    facR = demand.realized_factor(R, ratR * act, P["groups"], G)[P["groups"]]
    dead = find_dead(trips, S, ratP, ratR) * act
    rho = np.load("cache/censor.npz")["rho"]
    cap = P["cap"].astype(np.int64)
    empty, full, jumps, meanx, ll = infer(trips, cap, ratP * facP * act, ratR * facR * act, rho, dead)
    np.savez_compressed("cache/july_censor.npz", empty=empty * act, full=full * act, dead=dead, act=act,
                        ratP=ratP, ratR=ratR)
    return empty * act, full * act, dead, act, ratP


def main(R=40, seed0=7000):
    from scipy.stats import ks_2samp
    from sim import generate_demand, load_params
    from validate import pit_tails
    t0 = time.time()
    trips, info = build_trips()
    print(info, f"{time.time() - t0:.0f}s", flush=True)
    P = load_params()
    S = P["S"]
    days = july_days()
    specs = july_specs(days)
    rng = np.random.default_rng(seed0)
    cP_all = np.zeros((R, S, ND_J, 24), np.int16)
    cR_all = np.zeros((R, S, ND_J, 24), np.int16)
    dur_s = []
    for r in range(R):
        dem = generate_demand(P, specs, seed=seed0 + r)
        riders = dem["size"]
        o = np.repeat(dem["o"], riders); tt = np.repeat(dem["t"], riders)
        de = np.repeat(dem["dest"], riders); te = tt + np.repeat(dem["dur"], riders)
        cP_all[r] = demand.count_array(o, tt, S)
        cR_all[r] = demand.count_array(de, np.minimum(te, ND_J * 24 - 1e-6), S)
        if r < 3:
            dur_s.append(np.repeat(dem["dur"], riders) * 60)
        if r % 10 == 9:
            print(f"  replication {r + 1}/{R}, {time.time() - t0:.0f}s", flush=True)
    ratR = cR_all.mean(0)
    empty, full, dead, act, ratP = availability(trips, P, specs, ratR)
    print(f"HMM: empty {empty.sum() / act.sum():.4f}, full {full.sum() / act.sum():.4f}, "
          f"out of service {dead.sum() / act.sum():.4f}  ({time.time() - t0:.0f}s)", flush=True)
    availP = np.clip(1 - empty - dead, 0, 1)
    availR = np.clip(1 - full - dead, 0, 1)
    simP = rng.binomial(cP_all.astype(np.int64), availP[None]).astype(np.int16)
    simR = rng.binomial(cR_all.astype(np.int64), availR[None]).astype(np.int16)
    Nobs = demand.count_array(trips["s"], trips["ts"], S)
    Robs = demand.count_array(trips["e"], trips["te"], S)
    modelled = (P["demand_a"].sum((1, 2)) > 0)[:, None, None]
    mask = (act > 0) & modelled
    info["pickup_share_outside_model"] = float(1 - Nobs[mask].sum() / Nobs.sum())
    clean = (empty < 0.05) & (dead < 0.05)
    cleanR = (full < 0.05) & (dead < 0.05)

    out = {}
    wk = days.weekend.to_numpy().astype(int)
    for side, sims, obs, cl in [("pickups", simP, Nobs, clean), ("returns", simR, Robs, cleanR)]:
        for variant, m in [("all", mask), ("clean", mask & cl)]:
            res = dict(bias=float(obs[m].sum() / sims.mean(0)[m].sum()))
            res["pit_tails_station_hour"] = pit_tails(sims[:, m], obs[m], rng)[0]
            sd_sim = (sims * m[None]).sum(3)
            sd_obs = (obs * m).sum(2)
            busy = sd_obs.mean(1) > 0
            res["pit_tails_station_day"] = pit_tails(sd_sim[:, busy], sd_obs[busy], rng)[0]
            sh_sim = (sims * m[None]).sum(1)
            sh_obs = (obs * m).sum(0)
            res["pit_tails_system_hour"] = pit_tails(sh_sim.reshape(R, -1), sh_obs.ravel(), rng)[0]
            res["pit_tails_system_day"] = pit_tails(sh_sim.sum(2), sh_obs.sum(1), rng)[0]
            res["system_day_mape"] = float(np.mean(np.abs(sh_sim.sum(2).mean(0) - sh_obs.sum(1)) / sh_obs.sum(1)))
            vm_o, vm_s = [], []
            for c in (0, 1):
                dd = wk == c
                o_ = np.where(m[:, dd], obs[:, dd], np.nan)
                mu = np.nanmean(o_, 1)
                ok = mu > 2
                vm_o.append(np.nanmedian((np.nanvar(o_, 1, ddof=1) / mu)[ok]))
                s_ = np.where(m[None][:, :, dd], sims[:, :, dd], np.nan)
                vm_s.append(np.nanmedian((np.nanvar(s_, 2, ddof=1) / np.maximum(np.nanmean(s_, 2), 1e-9))[:, ok]))
            res["vmr_obs"] = float(np.mean(vm_o))
            res["vmr_sim"] = float(np.mean(vm_s))
            out[f"{side}_{variant}"] = res
            if side == "pickups" and variant == "all":
                daily = pd.DataFrame({"date": days.date.dt.date.astype(str), "weekend": days.weekend,
                                      "obs": sh_obs.sum(1), "sim_mean": sh_sim.sum(2).mean(0),
                                      "sim_p05": np.percentile(sh_sim.sum(2), 5, 0),
                                      "sim_p95": np.percentile(sh_sim.sum(2), 95, 0)})

    # station-hour deviance of the model's mean against a weather-blind benchmark (train-day average
    # by station x day type x hour), both thinned by the same availability
    from demand import poisson_dev
    tr_days = pd.read_csv("cache/days.csv")
    trn = (tr_days.split == "train").to_numpy()
    Ntr = np.load("cache/pickups.npy")
    wtr = tr_days.weekend.to_numpy().astype(bool)
    base = np.stack([Ntr[:, trn & ~wtr].mean(1), Ntr[:, trn & wtr].mean(1)], 1)   # (S, 2, 24)
    naive = base[:, wk, :] * availP
    model_mean = ratP * availP          # the model's expected value (analytic; shocks have mean one)
    y = np.where(mask, Nobs, 0)
    out["deviance"] = dict(model=float(poisson_dev(y[mask], model_mean[mask]) / mask.sum()),
                           weather_blind=float(poisson_dev(y[mask], naive[mask]) / mask.sum()),
                           model_day_mape=float(np.mean(np.abs((model_mean * mask).sum((0, 2)) - y.sum((0, 2)))
                                                        / y.sum((0, 2)))),
                           weather_blind_day_mape=float(np.mean(np.abs((naive * mask).sum((0, 2)) - y.sum((0, 2)))
                                                                / y.sum((0, 2)))))
    # trend variant (expected values only): seasonal trends held at their Aug 1 value
    from sim import day_rates
    specs_c = july_specs(days, "clamp")
    rc = np.stack([day_rates(P, sp) for sp in specs_c], 1) * availP
    re_ = ratP * availP
    obs_day = (Nobs * mask).sum((0, 2))
    out["trend_variant"] = dict(
        extrapolated_bias=float(obs_day.sum() / (re_ * mask).sum()),
        extrapolated_day_mape=float(np.mean(np.abs((re_ * mask).sum((0, 2)) - obs_day) / obs_day)),
        clamped_bias=float(obs_day.sum() / (rc * mask).sum()),
        clamped_day_mape=float(np.mean(np.abs((rc * mask).sum((0, 2)) - obs_day) / obs_day)))
    tm = (trips["e"] >= 0) & ~trips["dockless"]
    obs_dur = (trips["te"] - trips["ts"])[tm] * 60
    obs_dur = obs_dur[(obs_dur >= 1) & (obs_dur <= 1440)]
    sd = np.concatenate(dur_s)
    out["durations"] = dict(ks=float(ks_2samp(np.random.default_rng(0).choice(obs_dur, 300000), sd[:300000]).statistic),
                            median_obs=float(np.median(obs_dur)), median_sim=float(np.median(sd)),
                            p90_obs=float(np.percentile(obs_dur, 90)), p90_sim=float(np.percentile(sd, 90)))
    out["data"] = info
    out["hmm"] = dict(empty=float(empty.sum() / act.sum()), full=float(full.sum() / act.sum()),
                      dead=float(dead.sum() / act.sum()))
    print(json.dumps(out, indent=1))
    rows = [dict(metric=f"{k}.{kk}", value=vv) for k, v in out.items() for kk, vv in v.items()]
    pd.DataFrame(rows).to_csv("output/holdout_july_summary.csv", index=False)
    daily.to_csv("output/holdout_july_daily.csv", index=False)
    print(f"done in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
