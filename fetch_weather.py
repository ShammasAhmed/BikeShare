"""Download the weather inputs and compare hourly sources against the NOAA Central Park gauge.

  data/weather_raw.json            Open-Meteo archive (ERA5 reanalysis), hourly, NYC
  data/weather_hf_raw.json         Open-Meteo historical-forecast (~3 km models), hourly, midtown
  data/noaa_daily_centralpark.csv  NOAA GHCN-Daily, Central Park (USW00094728): PRCP, TMAX, TMIN, AWND

Result (Aug-Oct 2026): daily precipitation vs the gauge
  ERA5       r = 0.82, total 16.4 in (gauge 16.2 in)
  forecast   r = 0.85, total  8.7 in (misses half the rain)
-> common.load_weather() uses ERA5 hourly timing rescaled so each day's total equals the gauge.
(NOAA's hourly ISD/LCD services returned no rows for this period.)
"""
import json
import subprocess

import pandas as pd

UA = "python-requests/2.31"
Q = ("start_date=2026-08-01&end_date=2026-10-31&timezone=America%2FNew_York&temperature_unit=fahrenheit"
     "&precipitation_unit=inch&wind_speed_unit=mph")
URLS = {
    "data/weather_raw.json": "https://archive-api.open-meteo.com/v1/archive?latitude=40.7812&longitude=-73.9665&"
    "hourly=temperature_2m,apparent_temperature,precipitation,rain,relative_humidity_2m,wind_speed_10m,cloud_cover&" + Q,
    "data/weather_hf_raw.json": "https://historical-forecast-api.open-meteo.com/v1/forecast?latitude=40.75&longitude=-73.98&"
    "hourly=temperature_2m,apparent_temperature,precipitation,relative_humidity_2m,wind_speed_10m,cloud_cover&" + Q,
    "data/noaa_daily_centralpark.csv": "https://www.ncei.noaa.gov/access/services/data/v1?dataset=daily-summaries&"
    "stations=USW00094728&startDate=2026-08-01&endDate=2026-10-31&dataTypes=PRCP,TMAX,TMIN,AWND&units=standard&format=csv",
}


def compare():
    n = pd.read_csv("data/noaa_daily_centralpark.csv", parse_dates=["DATE"]).set_index("DATE")
    for f in ["weather_raw", "weather_hf_raw"]:
        h = pd.DataFrame(json.load(open(f"data/{f}.json"))["hourly"])
        h["time"] = pd.to_datetime(h["time"])
        d = h.set_index("time").resample("D").precipitation.sum()
        j = pd.concat([d, n.PRCP], axis=1).dropna()
        print(f"{f:15s} daily precip corr {j.precipitation.corr(j.PRCP):.3f}  total {j.precipitation.sum():.2f} in"
              f"  (gauge {j.PRCP.sum():.2f} in)")


if __name__ == "__main__":
    import sys
    if "--compare-only" not in sys.argv:
        for path, url in URLS.items():
            subprocess.run(["curl", "-sS", "-A", UA, url, "-o", path], check=True)
    compare()
