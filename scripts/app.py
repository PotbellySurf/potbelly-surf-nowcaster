import os
import sys
import subprocess
from datetime import datetime
from zoneinfo import ZoneInfo
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.linear_model import Ridge

st.set_page_config(page_title="Potbelly Surf Nowcaster", page_icon=os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "assets", "potbelly_icon.svg"), layout="wide")

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW_DIR = os.path.join(BASE_DIR, "data", "raw")
MANUAL_PATH = os.path.join(BASE_DIR, "data", "manual", "manual_readings.csv")
PROCESSED_DIR = os.path.join(BASE_DIR, "data", "processed")
PYTHON_BIN = sys.executable
FETCH_SCRIPT = os.path.join(BASE_DIR, "scripts", "fetch_data.py")
os.makedirs(PROCESSED_DIR, exist_ok=True)

SAST = ZoneInfo("Africa/Johannesburg")

def load_manual():
    if not os.path.exists(MANUAL_PATH):
        return pd.DataFrame(columns=["date", "time_local", "spot", "actual_temp_c", "source", "notes"])
    with open(MANUAL_PATH, "r", encoding="utf-8-sig") as f:
        header_line = f.readline()
    sep = ";" if ";" in header_line and "," not in header_line else ","
    df = pd.read_csv(MANUAL_PATH, sep=sep)
    df.columns = [c.strip().lower() for c in df.columns]
    return df

def parse_hour(val):
    if pd.isna(val) or str(val).strip() == "":
        return 12.0
    parts = str(val).strip().split(":")
    try:
        return float(parts[0]) + (float(parts[1]) / 60.0 if len(parts) > 1 else 0.0)
    except ValueError:
        return 12.0

def compute_nowcast():
    sst = pd.read_csv(os.path.join(RAW_DIR, "copernicus_sst.csv"))
    wind = pd.read_csv(os.path.join(RAW_DIR, "wind_hourly.csv"))

    wind["dt"] = pd.to_datetime(wind["datetime_local"])
    wind = wind.sort_values(["spot", "dt"]).reset_index(drop=True)

    rad = np.deg2rad(wind["wind_dir_deg"])
    wind["upwelling_wind_kmh"] = wind["wind_speed_kmh"] * np.cos(rad - np.deg2rad(150.0))
    wind["upwelling_24h"] = wind.groupby("spot")["upwelling_wind_kmh"].transform(lambda s: s.rolling(24, min_periods=12).mean())
    wind["upwelling_48h"] = wind.groupby("spot")["upwelling_wind_kmh"].transform(lambda s: s.rolling(48, min_periods=24).mean())
    wind["speed_24h"] = wind.groupby("spot")["wind_speed_kmh"].transform(lambda s: s.rolling(24, min_periods=12).mean())

    manual = load_manual().dropna(subset=["date", "spot", "actual_temp_c"]).copy()
    manual["spot"] = manual["spot"].astype(str).str.strip()
    manual["actual_temp_c"] = manual["actual_temp_c"].astype(str).str.replace(",", ".").astype(float)
    manual["date_str"] = pd.to_datetime(manual["date"]).dt.strftime("%Y-%m-%d")
    manual["hour_local"] = manual["time_local"].apply(parse_hour)
    manual["match_dt"] = pd.to_datetime(manual["date_str"]) + pd.to_timedelta(manual["hour_local"].round().astype(int), unit="h")

    cal = pd.merge(manual, sst, left_on=["date_str", "spot"], right_on=["date", "spot"], how="left")
    cal = pd.merge(cal, wind[["spot", "dt", "upwelling_24h", "upwelling_48h", "speed_24h"]], left_on=["spot", "match_dt"], right_on=["spot", "dt"], how="left")
    cal["offset_c"] = cal["actual_temp_c"] - cal["copernicus_temp_c"]
    cal.to_csv(os.path.join(PROCESSED_DIR, "calibrated_history.csv"), index=False)

    now_sast = datetime.now(SAST)
    today_str = now_sast.strftime("%Y-%m-%d")
    current_hour_dt = pd.Timestamp(now_sast.strftime("%Y-%m-%d %H:00:00"))
    current_hour_float = now_sast.hour + now_sast.minute / 60.0

    results = {}
    for spot in ["Yzerfontein", "Elandsbaai", "Melkbosstrand"]:
        spot_sst = sst[(sst["spot"] == spot) & (sst["date"] == today_str)]
        if spot_sst.empty:
            continue
        cop_temp = float(spot_sst["copernicus_temp_c"].iloc[0])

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
            pred_offset = -1.20 - 0.03 * max(upw_24, 0.0)
            method = "Prior baseline (0 logs yet)"
        elif n_obs < 10:
            base_offset = spot_cal["offset_c"].mean()
            mean_upw = spot_cal["upwelling_24h"].fillna(upw_24).mean()
            mean_hr = spot_cal["hour_local"].mean()
            wind_adj = -0.035 * (upw_24 - mean_upw)
            diurnal_adj = 0.15 * (min(current_hour_float, 15.0) - min(mean_hr, 15.0))
            pred_offset = base_offset + wind_adj + diurnal_adj
            method = f"Empirical calibration ({n_obs} logs)"
        else:
            train = spot_cal.dropna(subset=["upwelling_24h", "upwelling_48h"]).copy()
            train["hr_capped"] = train["hour_local"].clip(upper=15.0)
            model = Ridge(alpha=5.0).fit(train[["upwelling_24h", "upwelling_48h", "hr_capped"]], train["offset_c"])
            X_now = pd.DataFrame([{"upwelling_24h": upw_24, "upwelling_48h": upw_48, "hr_capped": min(current_hour_float, 15.0)}])
            pred_offset = float(model.predict(X_now)[0])
            method = f"Ridge ML model ({n_obs} logs)"

        # same_day_anchor: If a manual reading was logged TODAY for this spot, anchor directly to the most recent one
        today_logs = spot_cal[spot_cal["date_str"] == today_str].sort_values("hour_local")
        if not today_logs.empty:
            latest_today = today_logs.iloc[-1]
            anchor_temp = float(latest_today["actual_temp_c"])
            anchor_hr = float(latest_today["hour_local"])
            diurnal_nudge = 0.15 * max(0.0, min(current_hour_float, 15.0) - min(anchor_hr, 15.0))
            est_temp_override = anchor_temp + diurnal_nudge
            pred_offset = est_temp_override - cop_temp
            method = f"Anchored to today's {latest_today['time_local'] or '12:00'} reading ({anchor_temp:.1f} °C)"

        regime = "Upwelling (SE cooling)" if upw_24 > 5 else ("Downwelling (NW warming)" if upw_24 < -5 else "Neutral / light winds")
        results[spot] = {
            "cop_temp": cop_temp,
            "est_temp": cop_temp + pred_offset,
            "offset": pred_offset,
            "cur_spd": cur_spd,
            "cur_dir": cur_dir,
            "spd_24": spd_24,
            "upw_24": upw_24,
            "regime": regime,
            "method": method,
        }
    return results, cal, sst

# --- SIDEBAR: LOG NEW READING & DATA REFRESH ---
with st.sidebar:
    icon_path = os.path.join(BASE_DIR, "assets", "potbelly_icon.svg")
    if os.path.exists(icon_path):
        st.image(icon_path, width=64)
    st.header("📝 Log Beach Reading")
    now_local = datetime.now(SAST)
    with st.form("reading_form", clear_on_submit=True):
        spot_in = st.selectbox("Spot", ["Yzerfontein", "Elandsbaai", "Melkbosstrand"])
        date_in = st.date_input("Date", value=now_local.date())
        include_time = st.checkbox("Include exact time", value=True)
        time_in = st.time_input("Time (SAST)", value=now_local.time().replace(second=0, microsecond=0), disabled=not include_time)
        temp_in = st.number_input("Water Temp (°C)", min_value=6.0, max_value=26.0, value=14.5, step=0.1, format="%.1f")
        source_in = st.selectbox("Source", ["lifeguard", "thermometer", "surf_report"])
        notes_in = st.text_input("Notes (optional)", placeholder="e.g. Incoming tide, clean swell")
        submitted = st.form_submit_button("Save Reading & Recalibrate", use_container_width=True)

        if submitted:
            df_existing = load_manual()
            new_row = pd.DataFrame([{
                "date": date_in.strftime("%Y-%m-%d"),
                "time_local": time_in.strftime("%H:%M") if include_time else "",
                "spot": spot_in,
                "actual_temp_c": round(float(temp_in), 1),
                "source": source_in,
                "notes": notes_in.strip(),
            }])
            df_updated = pd.concat([df_existing, new_row], ignore_index=True)
            df_updated.to_csv(MANUAL_PATH, index=False)
            st.success(f"Saved {temp_in:.1f} °C for {spot_in}!")

    st.divider()
    st.header("🛰️ Satellite & Wind Sync")
    if st.button("Fetch Latest Copernicus & Wind", use_container_width=True):
        with st.spinner("Pulling latest Copernicus SST & Open-Meteo wind (20–40s)..."):
            proc = subprocess.run([PYTHON_BIN, FETCH_SCRIPT], capture_output=True, text=True)
            if proc.returncode == 0:
                st.success("Data synced!")
            else:
                st.error(f"Sync error:\n{proc.stderr}")

# --- MAIN DASHBOARD ---
logo_path = os.path.join(BASE_DIR, "assets", "potbelly_logo.svg")
if os.path.exists(logo_path):
    st.image(logo_path, width=320)
st.title("Potbelly Surf Nowcaster")
st.caption(f"Updated {datetime.now(SAST).strftime('%A, %d %b %Y • %H:%M SAST')}")

try:
    results, cal_df, sst_df = compute_nowcast()
except Exception as e:
    st.error(f"Could not load datasets yet: {e}")
    st.stop()

cols = st.columns(3)
for idx, spot in enumerate(["Yzerfontein", "Elandsbaai", "Melkbosstrand"]):
    with cols[idx]:
        st.subheader(f"📍 {spot}")
        if spot not in results:
            st.warning("No Copernicus data available for today.")
            continue
        r = results[spot]
        m1, m2, m3 = st.columns(3)
        m1.metric("Estimated Surf Temp", f"{r['est_temp']:.1f} °C", f"{r['offset']:+.2f} °C vs sat")
        m2.metric("Copernicus Offshore", f"{r['cop_temp']:.2f} °C")
        m3.metric("24h Upwelling Index", f"{r['upw_24']:+.1f} km/h")
        st.info(
            f"**Wind now:** {r['cur_spd']:.1f} km/h @ {r['cur_dir']:.0f}° (24h avg {r['spd_24']:.1f} km/h)  \n"
            f"**Regime:** {r['regime']}  \n"
            f"**Calibration:** {r['method']}"
        )

st.divider()
st.subheader("📊 Recent Copernicus Offshore Trend (Last 14 Days + Forecast)")
recent_dates = sorted(sst_df["date"].unique())[-22:]
chart_df = sst_df[sst_df["date"].isin(recent_dates)].pivot(index="date", columns="spot", values="copernicus_temp_c")
st.line_chart(chart_df)

st.subheader("📋 Ground-Truth Calibration Log")
if not cal_df.empty:
    display_cols = ["date_str", "time_local", "spot", "actual_temp_c", "copernicus_temp_c", "offset_c", "upwelling_24h", "source", "notes"]
    avail_cols = [c for c in display_cols if c in cal_df.columns]
    st.dataframe(cal_df[avail_cols].sort_values(["date_str", "time_local"], ascending=False), use_container_width=True, hide_index=True)
else:
    st.write("No manual readings logged yet. Use the form on the left to add your first reading.")
