import os
import math
from datetime import datetime
from zoneinfo import ZoneInfo
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW_DIR = os.path.join(BASE_DIR, "data", "raw")
MANUAL_PATH = os.path.join(BASE_DIR, "data", "manual", "manual_readings.csv")
PROCESSED_DIR = os.path.join(BASE_DIR, "data", "processed")
os.makedirs(PROCESSED_DIR, exist_ok=True)

SAST = ZoneInfo("Africa/Johannesburg")

# 1. Load Copernicus SST and Hourly Wind
sst = pd.read_csv(os.path.join(RAW_DIR, "copernicus_sst.csv"))
wind = pd.read_csv(os.path.join(RAW_DIR, "wind_hourly.csv"))

wind["dt"] = pd.to_datetime(wind["datetime_local"])
wind = wind.sort_values(["spot", "dt"]).reset_index(drop=True)

# 2. Compute West Coast Upwelling Wind Vector
# Winds blowing FROM ~150 deg (SSE/SE) drive cold upwelling (+ value).
# Winds blowing FROM ~330 deg (NNW/NW) push warm water onshore (- value).
rad = np.deg2rad(wind["wind_dir_deg"])
wind["upwelling_wind_kmh"] = wind["wind_speed_kmh"] * np.cos(rad - np.deg2rad(150.0))

# Rolling 24h and 48h averages per spot
wind["upwelling_24h"] = (
    wind.groupby("spot")["upwelling_wind_kmh"]
    .transform(lambda s: s.rolling(24, min_periods=12).mean())
)
wind["upwelling_48h"] = (
    wind.groupby("spot")["upwelling_wind_kmh"]
    .transform(lambda s: s.rolling(48, min_periods=24).mean())
)
wind["speed_24h"] = (
    wind.groupby("spot")["wind_speed_kmh"]
    .transform(lambda s: s.rolling(24, min_periods=12).mean())
)

# 3. Load Manual Readings (resilient to Excel semicolon delimiters & date formats)
with open(MANUAL_PATH, "r", encoding="utf-8-sig") as f:
    header_line = f.readline()
sep = ";" if ";" in header_line and "," not in header_line else ","

manual = pd.read_csv(MANUAL_PATH, sep=sep)
manual.columns = [c.strip().lower() for c in manual.columns]
manual = manual.dropna(subset=["date", "spot", "actual_temp_c"]).copy()

manual["spot"] = manual["spot"].astype(str).str.strip()
manual["actual_temp_c"] = (
    manual["actual_temp_c"].astype(str).str.replace(",", ".").astype(float)
)
manual["date_str"] = pd.to_datetime(manual["date"]).dt.strftime("%Y-%m-%d")

def parse_hour(val):
    if pd.isna(val) or str(val).strip() == "":
        return 12.0
    parts = str(val).strip().split(":")
    try:
        return float(parts[0]) + (float(parts[1]) / 60.0 if len(parts) > 1 else 0.0)
    except ValueError:
        return 12.0

manual["hour_local"] = manual["time_local"].apply(parse_hour)
manual["match_dt"] = pd.to_datetime(manual["date_str"]) + pd.to_timedelta(
    manual["hour_local"].round().astype(int), unit="h"
)

# Merge manual readings with Copernicus daily temp & exact hourly wind history
cal = pd.merge(
    manual,
    sst,
    left_on=["date_str", "spot"],
    right_on=["date", "spot"],
    how="left",
)
cal = pd.merge(
    cal,
    wind[["spot", "dt", "upwelling_24h", "upwelling_48h", "speed_24h"]],
    left_on=["spot", "match_dt"],
    right_on=["spot", "dt"],
    how="left",
)

cal["offset_c"] = cal["actual_temp_c"] - cal["copernicus_temp_c"]
cal_out = os.path.join(PROCESSED_DIR, "calibrated_history.csv")
cal.to_csv(cal_out, index=False)

# 4. Generate Current "Nowcast" for Both Spots
now_sast = datetime.now(SAST)
today_str = now_sast.strftime("%Y-%m-%d")
current_hour_dt = pd.Timestamp(now_sast.strftime("%Y-%m-%d %H:00:00"))
current_hour_float = now_sast.hour + now_sast.minute / 60.0

print("=" * 68)
print(f"SURF-ZONE WATER TEMP NOWCAST  |  {now_sast.strftime('%Y-%m-%d %H:%M %Z')}")
print("=" * 68)

for spot in ["Yzerfontein", "Elandsbaai", "Melkbosstrand"]:
    spot_sst = sst[(sst["spot"] == spot) & (sst["date"] == today_str)]
    if spot_sst.empty:
        print(f"\n{spot}: No Copernicus SST found for {today_str}.")
        continue
    cop_temp = float(spot_sst["copernicus_temp_c"].iloc[0])

    # Nearest hourly wind row to current time
    spot_wind = wind[wind["spot"] == spot].copy()
    spot_wind["time_diff"] = (spot_wind["dt"] - current_hour_dt).abs()
    latest_w = spot_wind.sort_values("time_diff").iloc[0]

    upw_24 = float(latest_w["upwelling_24h"])
    upw_48 = float(latest_w["upwelling_48h"])
    spd_24 = float(latest_w["speed_24h"])
    cur_spd = float(latest_w["wind_speed_kmh"])
    cur_dir = float(latest_w["wind_dir_deg"])

    spot_cal = cal[(cal["spot"] == spot) & cal["offset_c"].notna()].copy()
    n_obs = len(spot_cal)

    if n_obs == 0:
        # Prior West Coast coastal upwelling offset until first manual reading is logged
        pred_offset = -1.20 - 0.03 * max(upw_24, 0.0)
        method = "Prior baseline (0 local logs yet)"
    elif n_obs < 10:
        # Adjust mean logged offset by difference in upwelling wind & time-of-day warming
        base_offset = spot_cal["offset_c"].mean()
        mean_upw = spot_cal["upwelling_24h"].fillna(upw_24).mean()
        mean_hr = spot_cal["hour_local"].mean()
        wind_adj = -0.035 * (upw_24 - mean_upw)
        diurnal_adj = 0.15 * (min(current_hour_float, 15.0) - min(mean_hr, 15.0))
        pred_offset = base_offset + wind_adj + diurnal_adj
        method = f"Empirical calibration ({n_obs} local logs)"
    else:
        # Ridge regression trained on local observations
        train = spot_cal.dropna(subset=["upwelling_24h", "upwelling_48h"]).copy()
        train["hr_capped"] = train["hour_local"].clip(upper=15.0)
        X = train[["upwelling_24h", "upwelling_48h", "hr_capped"]]
        y = train["offset_c"]
        model = Ridge(alpha=5.0)
        model.fit(X, y)
        X_now = pd.DataFrame([{
            "upwelling_24h": upw_24,
            "upwelling_48h": upw_48,
            "hr_capped": min(current_hour_float, 15.0),
        }])
        pred_offset = float(model.predict(X_now)[0])
        method = f"Ridge ML model ({n_obs} local logs)"

    est_temp = cop_temp + pred_offset
    regime = (
        "Upwelling (SE cooling)" if upw_24 > 5
        else ("Downwelling (NW warming)" if upw_24 < -5 else "Neutral / light winds")
    )

    print(f"\n📍 {spot.upper()}")
    print(f"   Copernicus Offshore Temp : {cop_temp:.2f} °C")
    print(f"   Wind Now / 24h Avg       : {cur_spd:.1f} km/h @ {cur_dir:.0f}°  (24h avg {spd_24:.1f} km/h)")
    print(f"   24h Upwelling Index      : {upw_24:+.1f} km/h  [{regime}]")
    print(f"   Predicted Local Offset   : {pred_offset:+.2f} °C  [{method}]")
    print(f"   👉 ESTIMATED SURF TEMP   : {est_temp:.1f} °C")

print("\n" + "=" * 68)
print(f"Calibration table saved to: {cal_out}")


def apply_decaying_anchor(base_est, last_row, today_date, current_hour, upwell_24h, cop_today, cop_prev=None):
    """
    Blends the most recent manual reading with the Copernicus-calibrated model:
      Day 0 (today):    100% last manual + diurnal nudge
      Day 1 (1 day):     75% last manual (adjusted by Copernicus delta) + 25% base_est
      Day 2 (2 days):    50% last manual + 50% base_est
      Day 3 (3 days):    25% last manual + 75% base_est
      Day 4+:             0% anchor (100% base_est)
    Cuts anchor weight in half on Day 1-3 if strong SE upwelling (> +12 km/h) hits.
    """
    days_ago = (today_date - last_row["date"]).days
    if days_ago < 0 or days_ago > 3:
        return base_est, None

    if days_ago == 0:
        hour_logged = float(last_row.get("hour_local", 12.0))
        diurnal = max(0.0, min(current_hour, 15.0) - hour_logged) * 0.15
        est = float(last_row["actual_temp_c"]) + diurnal
        return est, "Anchored to today's reading"

    weights = {1: 0.75, 2: 0.50, 3: 0.25}
    w = weights[days_ago]
    upwell_note = ""
    if upwell_24h > 12.0:
        w *= 0.5
        upwell_note = " — halved for strong SE upwelling"

    # Carry forward yesterday's actual reading shifted by any Copernicus delta
    delta_cop = (cop_today - cop_prev) if (cop_prev is not None) else 0.0
    anchored_est = float(last_row["actual_temp_c"]) + delta_cop
    blended = w * anchored_est + (1.0 - w) * base_est
    label = f"Decaying anchor ({int(w*100)}% from {days_ago}d ago: {float(last_row['actual_temp_c']):.1f}°C{upwell_note})"
    return blended, label
