import os
import sys
import subprocess
from datetime import datetime
from zoneinfo import ZoneInfo
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.linear_model import Ridge

st.set_page_config(initial_sidebar_state="collapsed", page_title="Potbelly Surf Nowcaster", page_icon=os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "assets", "potbelly_icon.svg"), layout="wide")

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

        # decaying_anchor: Day 0 = 100% today's reading; Days 1-3 = decaying blend with Copernicus model
        today_logs = spot_cal[spot_cal["date_str"] == today_str].sort_values("hour_local")
        if not today_logs.empty:
            latest_today = today_logs.iloc[-1]
            anchor_temp = float(latest_today["actual_temp_c"])
            anchor_hr = float(latest_today["hour_local"])
            diurnal_nudge = 0.15 * max(0.0, min(current_hour_float, 15.0) - min(anchor_hr, 15.0))
            est_temp_override = anchor_temp + diurnal_nudge
            pred_offset = est_temp_override - cop_temp
            method = f"Anchored to today's {latest_today['time_local'] or '12:00'} reading ({anchor_temp:.1f} °C)"
        elif not spot_cal.empty:
            today_dt = pd.to_datetime(today_str)
            past_logs = spot_cal[spot_cal["date_str"] < today_str].sort_values(["date_str", "hour_local"])
            if not past_logs.empty:
                latest_past = past_logs.iloc[-1]
                days_ago = (today_dt - pd.to_datetime(latest_past["date_str"])).days
                if 1 <= days_ago <= 3:
                    w = {1: 0.75, 2: 0.50, 3: 0.25}[days_ago]
                    upw_note = ""
                    # Check if Copernicus dropped sharply since the anchor reading
                    cop_col = next((c for c in ["copernicus_temp", "cop_temp_c", "cop_temp", "sat_temp"] if c in latest_past.index), None)
                    cop_drop = (float(latest_past[cop_col]) - cop_temp) if (cop_col is not None and pd.notna(latest_past[cop_col])) else 0.0
                    if upw_24 > 12.0 or cop_drop > 1.0:
                        w = min(w * 0.5, 0.25)
                        reasons = []
                        if upw_24 > 12.0:
                            reasons.append("strong SE")
                        if cop_drop > 1.0:
                            reasons.append(f"Copernicus drop -{cop_drop:.1f}°C")
                        upw_note = f" — reduced for {' & '.join(reasons)}"
                    anchor_temp = float(latest_past["actual_temp_c"])
                    base_est = cop_temp + pred_offset
                    blended = w * anchor_temp + (1.0 - w) * base_est
                    pred_offset = blended - cop_temp
                    method = f"Decaying anchor ({int(w*100)}% from {days_ago}d ago: {anchor_temp:.1f} °C{upw_note})"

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


# === SURF CONDITIONS SECTION ===
import json
from datetime import timezone
import sys
if os.path.join(BASE_DIR, "scripts") not in sys.path:
    sys.path.insert(0, os.path.join(BASE_DIR, "scripts"))
from surf_scoring import body_scale_label, next_tide_summary, score_conditions, wetsuit_rec

st.markdown("---")
st.header("🌊 Surf Conditions & 7-Day Forecast")

cfg_path = os.path.join(BASE_DIR, "data", "spots_config.json")
fc_path = os.path.join(BASE_DIR, "data", "raw", "surf_forecast.csv")
tide_path = os.path.join(BASE_DIR, "data", "raw", "tides_extremes.csv")

if os.path.exists(cfg_path) and os.path.exists(fc_path):
    with open(cfg_path, "r") as f:
        spots_cfg = json.load(f)
    fc_df = pd.read_csv(fc_path)
    tides_df = pd.read_csv(tide_path) if os.path.exists(tide_path) else pd.DataFrame()

    selected_spot = st.selectbox("Select Break", list(spots_cfg.keys()), key="surf_spot_select")
    cfg = spots_cfg[selected_spot]
    sdf = fc_df[fc_df["spot"] == selected_spot].copy()

    if not sdf.empty:
        sdf["dt_local"] = pd.to_datetime(sdf["time_local"])
        now_local = pd.Timestamp.now(tz="Africa/Johannesburg").tz_localize(None)
        sdf["diff"] = (sdf["dt_local"] - now_local).abs()
        cur = sdf.sort_values("diff").iloc[0]

        stars, w_type = score_conditions(cur, cfg)
        scale_lbl = body_scale_label(float(cur["wave_height_m"]), float(cur["wave_period_s"]), cfg.get("size_multiplier", 1.0))
        tide_txt = next_tide_summary(tides_df, cfg["tide_zone"], pd.Timestamp.now(tz="UTC"))

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Rating", f"{stars:.1f} / 5.0 ★", f"{w_type}")
        c2.metric("Wave Size", scale_lbl, f"{cur['wave_height_m']:.1f}m @ {cur['wave_period_s']:.0f}s")
        c3.metric("Wind", f"{cur['wind_speed_kmh']:.0f} km/h", f"Gusts {cur['wind_gusts_kmh']:.0f} km/h")
        c4.metric("UV / Air", f"UV {cur['uv_index']:.1f}", f"{cur['air_temp_c']:.1f} °C")

        st.info(f"**Tide ({cfg['tide_zone'].replace('_', ' ').title()}):** {tide_txt}  •  **Power:** {cur['wave_power_kw_m']:.0f} kW/m")

        # 7-day summary (every 3 hours)
        upcoming = sdf[sdf["dt_local"] >= now_local - pd.Timedelta(hours=1)].copy()
        upcoming = upcoming[upcoming["dt_local"].dt.hour.isin([6, 9, 12, 15, 18])].head(28)
        rows = []
        for _, r in upcoming.iterrows():
            st_r, wt = score_conditions(r, cfg)
            rows.append({
                "Time": r["dt_local"].strftime("%a %d %b %H:%M"),
                "Stars": f"{st_r:.1f} ★",
                "Size": body_scale_label(float(r["wave_height_m"]), float(r["wave_period_s"]), cfg.get("size_multiplier", 1.0)),
                "Swell": f"{r['wave_height_m']:.1f}m @ {r['wave_period_s']:.0f}s",
                "Wind": f"{r['wind_speed_kmh']:.0f} km/h ({wt})",
                "UV": f"{r['uv_index']:.1f}",
            })
        if rows:
            st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
    else:
        st.warning(f"No forecast rows found for {selected_spot}.")
else:
    st.info("Surf forecast data not found yet. Run scripts/fetch_surf_conditions.py to populate.")
