"""Shared data loading for the bike-share DES.

build_base() reads the parquet splits and writes cache/base.npz + cache/stations.csv + cache/days.csv:
  * stations keyed by NAME (station ids in the raw files have formatting duplicates such as
    "6893.10" / "6893.1" / "6517.08_" for the same dock)
  * time is measured in hours since 2026-08-01 00:00 local time (no DST change in Aug-Oct)
  * every trip keeps start/end station index, start/end time, e-bike flag, member flag
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

CACHE = Path("cache")
T0 = pd.Timestamp("2026-08-01")
EARTH_R = 6371.0


def haversine_km(lat1, lon1, lat2, lon2):
    lat1, lon1, lat2, lon2 = map(np.radians, (lat1, lon1, lat2, lon2))
    a = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    return 2 * EARTH_R * np.arcsin(np.sqrt(a))


def build_base():
    cols = ["rideable_type", "started_at", "ended_at", "start_station_name", "end_station_name",
            "start_lat", "start_lng", "end_lat", "end_lng", "member_casual", "start_station_id"]
    parts = []
    for split in ["train", "test"]:
        df = pd.read_parquet(CACHE / f"{split}.parquet", columns=cols)
        df["is_test"] = split == "test"
        parts.append(df)
    df = pd.concat(parts, ignore_index=True)
    for c in ["start_station_name", "end_station_name"]:
        df[c] = df[c].astype(str).replace({"nan": "", "None": ""})

    # ---- station table (name keyed) -------------------------------------------------------
    names = pd.Index(sorted(set(df.start_station_name) | set(df.end_station_name) - {""}))
    names = names[names != ""]
    starts = df.groupby("start_station_name").agg(lat=("start_lat", "median"), lon=("start_lng", "median"),
                                                  sid=("start_station_id", lambda s: s.astype(str).mode().iat[0]))
    st = pd.DataFrame(index=names)
    st = st.join(starts)
    # stations that only ever appear as an end station: use end coordinates
    ends = df[df.end_station_name != ""].groupby("end_station_name").agg(elat=("end_lat", "median"),
                                                                         elon=("end_lng", "median"))
    st = st.join(ends)
    st["lat"] = st.lat.fillna(st.elat)
    st["lon"] = st.lon.fillna(st.elon)
    st = st.drop(columns=["elat", "elon"])

    gb = json.load(open("data/station_information.json"))["data"]["stations"]
    gb = pd.DataFrame(gb)
    by_name = gb.drop_duplicates("name").set_index("name")
    by_sid = gb.drop_duplicates("short_name").set_index("short_name")
    cap = pd.Series(by_name.capacity.reindex(st.index).values, index=st.index)
    sid_clean = st.sid.fillna("").str.rstrip("_")
    cap2 = pd.Series(by_sid.capacity.reindex(sid_clean).values, index=st.index)
    st["cap_source"] = np.where(cap.notna(), "gbfs_name", np.where(cap2.notna(), "gbfs_id", "median"))
    cap = cap.fillna(cap2)
    # use GBFS coordinates when matched by name (they are the dock location, not trip medians)
    glat = by_name.lat.reindex(st.index)
    glon = by_name.lon.reindex(st.index)
    st["lat"] = np.where(glat.notna(), glat, st.lat)
    st["lon"] = np.where(glon.notna(), glon, st.lon)
    med = int(np.nanmedian(cap[cap > 0]))
    st["capacity"] = cap.where(cap > 0, med).fillna(med).astype(int)
    st.loc[(cap.isna()) | (cap <= 0), "cap_source"] = "median"
    st.index.name = "name"
    st = st.reset_index()
    idx = pd.Series(np.arange(len(st)), index=st.name)

    # ---- trips -----------------------------------------------------------------------------
    s = idx.reindex(df.start_station_name).to_numpy()
    e_name = df.end_station_name.to_numpy()
    e = idx.reindex(e_name).to_numpy()
    # dockless ends (no end station): snap to nearest station if end coordinates exist
    miss = np.isnan(e)
    if miss.any():
        from scipy.spatial import cKDTree
        xy = np.c_[st.lat.to_numpy(), st.lon.to_numpy() * np.cos(np.radians(40.73))]
        ok = miss & df.end_lat.notna().to_numpy()
        q = np.c_[df.end_lat.to_numpy()[ok], df.end_lng.to_numpy()[ok] * np.cos(np.radians(40.73))]
        d, j = cKDTree(xy).query(q)
        e[ok] = j
    ts = (df.started_at - T0).dt.total_seconds().to_numpy() / 3600
    te = (df.ended_at - T0).dt.total_seconds().to_numpy() / 3600
    keep = ~np.isnan(s)
    trips = dict(s=s[keep].astype(np.int32), e=np.nan_to_num(e[keep], nan=-1).astype(np.int32),
                 ts=ts[keep], te=te[keep],
                 ebike=(df.rideable_type.astype(str) == "electric_bike").to_numpy()[keep],
                 member=(df.member_casual.astype(str) == "member").to_numpy()[keep],
                 dockless=miss[keep], is_test=df.is_test.to_numpy()[keep])
    order = np.argsort(trips["ts"], kind="stable")
    trips = {k: v[order] for k, v in trips.items()}

    # ---- days ------------------------------------------------------------------------------
    days = pd.read_csv("data/splits/day_assignment.csv", parse_dates=["date"])
    days["d"] = (days.date - T0).dt.days
    # Labor Day (Sep 7) is ridden like a weekend: its hourly profile correlates 0.987 with the
    # weekend profile vs 0.798 with weekdays (Columbus Day, Oct 12, looks like a weekday: 0.963).
    days["weekend"] = (days.date.dt.dayofweek >= 5) | (days.date == "2026-09-07")
    days = days.sort_values("d").reset_index(drop=True)

    CACHE.mkdir(exist_ok=True)
    np.savez_compressed(CACHE / "base.npz", **trips)
    st.to_csv(CACHE / "stations.csv", index=False)
    days.to_csv(CACHE / "days.csv", index=False)
    print(f"{len(st)} stations, {len(trips['s']):,} trips, {trips['dockless'].sum():,} dockless "
          f"({(trips['e'] < 0).sum():,} with no end location)")
    print(st.cap_source.value_counts().to_dict(), "total docks", st.capacity.sum())


def sunset_hour(dates):
    """Local (EDT) sunset hour for NYC, NOAA solar-position approximation (+-2 min)."""
    doy = pd.DatetimeIndex(dates).dayofyear.to_numpy()
    g = 2 * np.pi / 365 * (doy - 1)
    eqt = 229.18 * (0.000075 + 0.001868 * np.cos(g) - 0.032077 * np.sin(g)
                    - 0.014615 * np.cos(2 * g) - 0.040849 * np.sin(2 * g))
    decl = (0.006918 - 0.399912 * np.cos(g) + 0.070257 * np.sin(g) - 0.006758 * np.cos(2 * g)
            + 0.000907 * np.sin(2 * g) - 0.002697 * np.cos(3 * g) + 0.00148 * np.sin(3 * g))
    lat, lon = np.radians(40.75), -73.98
    ha = np.degrees(np.arccos(np.cos(np.radians(90.833)) / (np.cos(lat) * np.cos(decl))
                              - np.tan(lat) * np.tan(decl)))
    return (720 - 4 * (lon - ha) - eqt) / 60 - 4   # UTC -> EDT


def load_base():
    z = np.load(CACHE / "base.npz")
    trips = {k: z[k] for k in z.files}
    st = pd.read_csv(CACHE / "stations.csv")
    days = pd.read_csv(CACHE / "days.csv", parse_dates=["date"])
    return trips, st, days


def load_weather():
    """Hourly weather: ERA5 timing (Open-Meteo archive) rescaled so each day's precipitation equals
    the NOAA Central Park gauge total (ERA5 daily totals correlate 0.82 with the gauge; scaling keeps
    the hourly timing while matching the measured amount). Index = hour since T0."""
    raw = json.load(open("data/weather_raw.json"))["hourly"]
    w = pd.DataFrame(raw)
    w["time"] = pd.to_datetime(w["time"])
    w["day"] = w.time.dt.normalize()
    noaa = pd.read_csv("data/noaa_daily_centralpark.csv", parse_dates=["DATE"]).set_index("DATE")
    era_day = w.groupby("day").precipitation.transform("sum")
    gauge = w.day.map(noaa.PRCP)
    scale = np.where(era_day > 0, gauge / era_day.where(era_day > 0, 1), 0.0)
    precip = w.precipitation * scale
    # gauge-wet days where ERA5 shows no rain: spread the gauge total over the day
    dry_era = (era_day == 0) & (gauge > 0)
    precip = np.where(dry_era, gauge / 24, precip)
    out = pd.DataFrame({"hour": ((w.time - T0).dt.total_seconds() / 3600).round().astype(int),
                        "temp": w.temperature_2m, "precip": precip, "wind": w.wind_speed_10m,
                        "humidity": w.relative_humidity_2m, "day_precip": gauge,
                        "day_tmax": w.day.map(noaa.TMAX)})
    return out.set_index("hour")


if __name__ == "__main__":
    build_base()
