import json
import os
import sys
import pandas as pd
import streamlit as st

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if os.path.join(BASE_DIR, "scripts") not in sys.path:
    sys.path.insert(0, os.path.join(BASE_DIR, "scripts"))

from surf_scoring import body_scale_label, next_tide_summary, score_conditions, wetsuit_rec

tab_icon_path = os.path.join(BASE_DIR, "assets", "apple-touch-icon.png")
logo_path = os.path.join(BASE_DIR, "assets", "potbelly_icon.svg")
st.set_page_config(page_title="Potbelly Surf Nowcaster", page_icon=tab_icon_path if os.path.exists(tab_icon_path) else "🌊", layout="wide")

st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Baloo+Tamma+2:wght@400;600;700&display=swap');
    html, body, [class*="css"], .stApp, h1, h2, h3, h4, p, span, div, label {
        font-family: 'Baloo Tamma 2', sans-serif !important;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


full_logo_path = os.path.join(BASE_DIR, "assets", "potbelly_logo.svg")
if os.path.exists(full_logo_path):
    st.image(full_logo_path, width=280)
st.markdown("<h2 style='margin-top: -12px; margin-bottom: 4px;'>Nowcaster</h2>", unsafe_allow_html=True)

cfg_path = os.path.join(BASE_DIR, "data", "spots_config.json")
fc_path = os.path.join(BASE_DIR, "data", "raw", "surf_forecast.csv")
tide_path = os.path.join(BASE_DIR, "data", "raw", "tides_extremes.csv")

# Helper to safely load the latest water temp per spot from existing CSVs if available
def load_latest_water_temps():
    temps = {}
    candidates = [
        os.path.join(BASE_DIR, "data", "processed", "calibrated_history.csv"),
        os.path.join(BASE_DIR, "data", "raw", "copernicus_sst.csv"),
        os.path.join(BASE_DIR, "data", "manual", "manual_readings.csv"),
    ]
    for path in candidates:
        if not os.path.exists(path):
            continue
        try:
            df = pd.read_csv(path)
            if df.empty:
                continue
            cols_low = {c.lower(): c for c in df.columns}
            temp_col = next(
                (cols_low[k] for k in cols_low if any(w in k for w in ["calibrated", "water_temp", "sst", "temp_c", "temp"])),
                None,
            )
            spot_col = next(
                (cols_low[k] for k in cols_low if any(w in k for w in ["spot", "location", "break", "site", "name"])),
                None,
            )
            if temp_col and spot_col:
                for _, r in df.dropna(subset=[temp_col]).iterrows():
                    val = pd.to_numeric(r[temp_col], errors="coerce")
                    if pd.notna(val):
                        key = str(r[spot_col]).strip().lower()
                        if key not in temps:
                            temps[key] = float(val)
            elif temp_col:
                # Single-series CSV fallback
                vals = pd.to_numeric(df[temp_col], errors="coerce").dropna()
                if not vals.empty and "__default__" not in temps:
                    temps["__default__"] = float(vals.iloc[-1])
        except Exception:
            pass
    return temps

def match_water_temp(spot_name, temps_map):
    if not temps_map:
        return None
    s_low = spot_name.lower()
    if s_low in temps_map:
        return temps_map[s_low]
    prefix = s_low.split("-")[0].strip()
    for k, v in temps_map.items():
        if k == "__default__":
            continue
        if k in s_low or prefix in k or s_low in k:
            return v
    return temps_map.get("__default__")

water_temps = load_latest_water_temps()

if not (os.path.exists(cfg_path) and os.path.exists(fc_path)):
    st.info("Surf forecast data not found yet. Run `scripts/fetch_surf_conditions.py` to populate.")
    st.stop()

with open(cfg_path, "r") as f:
    spots_cfg = json.load(f)

fc_df = pd.read_csv(fc_path)
tides_df = pd.read_csv(tide_path) if os.path.exists(tide_path) else pd.DataFrame()

now_local = pd.Timestamp.now(tz="Africa/Johannesburg").tz_localize(None)
st.caption(f"Updated {now_local.strftime('%a %d %b %Y, %H:%M SAST')}")

preferred_order = [
    "Yzerfontein - Reef",
    "Yzerfontein - Schaapies",
    "Yzerfontein - Boneyards",
    "Elandsbaai",
    "Lamberts Bay - Famous",
    "Lamberts Bay - Yo-Yo's",
    "Lamberts Bay - Farmer Burgers",
    "Strand - Pipe",
    "Blouberg - Big Bay",
    "Llandudno",
]
spot_options = [s for s in preferred_order if s in spots_cfg] + [s for s in spots_cfg.keys() if s not in preferred_order]
selected_spot = st.selectbox("Select Break", spot_options, key="surf_spot_select")
cfg = spots_cfg[selected_spot]
sdf = fc_df[fc_df["spot"] == selected_spot].copy()

if sdf.empty:
    st.warning(f"No forecast rows found for {selected_spot}.")
    st.stop()

sdf["dt_local"] = pd.to_datetime(sdf["time_local"])
sdf["diff"] = (sdf["dt_local"] - now_local).abs()
cur = sdf.sort_values("diff").iloc[0]

stars, w_type = score_conditions(cur, cfg)
scale_lbl = body_scale_label(float(cur["wave_height_m"]), float(cur["wave_period_s"]), cfg.get("size_multiplier", 1.0))
tide_txt = next_tide_summary(tides_df, cfg["tide_zone"], pd.Timestamp.now(tz="UTC"))

# Water temp for current spot
spot_wt = cur["water_temp_c"] if "water_temp_c" in cur and pd.notna(cur["water_temp_c"]) else match_water_temp(selected_spot, water_temps)
wt_display = f"{spot_wt:.1f} °C" if spot_wt is not None else "—"
wt_sub = wetsuit_rec(spot_wt) if spot_wt is not None else "Calibrating"

# === 5-ELEMENT NOWCASTER ===
c1, c2, c3, c4, c5 = st.columns(5)
c1.metric("Rating", f"{stars:.1f} / 5.0 ★", f"{w_type}")
c2.metric("Wave size", scale_lbl, f"{cur['wave_height_m']:.1f}m @ {cur['wave_period_s']:.0f}s")
c3.metric("Wind", f"{cur['wind_speed_kmh']:.0f} km/h", f"Gusts {cur['wind_gusts_kmh']:.0f} km/h")
c4.metric("Water temp", wt_display, wt_sub)
c5.metric("Air temp", f"{cur['air_temp_c']:.1f} °C", f"UV {cur['uv_index']:.1f}")

st.info(f"**Tide ({cfg['tide_zone'].replace('_', ' ').title()}):** {tide_txt}  •  **Power:** {cur['wave_power_kw_m']:.0f} kW/m")

# === SIMPLIFIED FORECAST (2 DAYS OUT, AM & PM WINDOWS) ===
st.subheader("Forecast (AM & PM)")

two_days_out = (now_local + pd.Timedelta(days=2)).normalize()
fc_future = sdf[sdf["dt_local"] >= two_days_out].copy()
fc_future["date"] = fc_future["dt_local"].dt.normalize()
fc_future["hour"] = fc_future["dt_local"].dt.hour

def assign_window(h):
    if 6 <= h <= 11:
        return "AM"
    elif 12 <= h <= 18:
        return "PM"
    return None

fc_future["window"] = fc_future["hour"].apply(assign_window)
fc_future = fc_future.dropna(subset=["window"])

rows = []
for (d, win), grp in fc_future.groupby(["date", "window"], sort=True):
    # Pick representative row (peak daylight / middle of window)
    mid_row = grp.iloc[len(grp) // 2].copy()
    # Use window averages for smoother AM/PM summary
    mid_row["wave_height_m"] = grp["wave_height_m"].mean()
    mid_row["wave_period_s"] = grp["wave_period_s"].mean()
    mid_row["wind_speed_kmh"] = grp["wind_speed_kmh"].mean()

    st_r, wt_dir = score_conditions(mid_row, cfg)
    row_wt = grp["water_temp_c"].mean() if "water_temp_c" in grp and grp["water_temp_c"].notna().any() else spot_wt

    rows.append({
        "Time": f"{d.strftime('%a %d %b')} {win}",
        "Stars": f"{st_r:.1f} ★",
        "Size": body_scale_label(float(mid_row["wave_height_m"]), float(mid_row["wave_period_s"]), cfg.get("size_multiplier", 1.0)),
        "Swell": f"{mid_row['wave_height_m']:.1f}m @ {mid_row['wave_period_s']:.0f}s",
        "Wind": f"{mid_row['wind_speed_kmh']:.0f} km/h ({wt_dir})",
        "Water temp": f"{row_wt:.1f} °C" if row_wt is not None else "—",
    })

if rows:
    st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
else:
    st.info("No forecast windows available 2+ days out yet.")
