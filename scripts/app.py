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



# === CONDITIONAL FORMATTING HELPERS ===
DEFAULT_COLOR_SCALE = {
    "stars": {"yellow": 1.0, "amber": 2.0, "light_green": 3.0, "green": 4.0, "neon_green": 4.8},
    "swell_m": {"waist": 0.8, "chest": 1.3, "overhead": 1.8},
    "energy_kj": {"green": 150, "amber": 350, "red": 700},
}

def get_scale(cfg):
    return cfg.get("color_scale", DEFAULT_COLOR_SCALE)

def stars_bg(val, cfg):
    s = get_scale(cfg).get("stars", DEFAULT_COLOR_SCALE["stars"])
    v = float(val) if pd.notna(val) else 0.0
    if v >= s["neon_green"]:
        return "#4ADE80"
    if v >= s["green"]:
        return "#86EFAC"
    if v >= s["light_green"]:
        return "#DCFCE7"
    if v >= s["amber"]:
        return "#FDE68A"
    if v >= s["yellow"]:
        return "#FEF9C3"
    return "#FFFFFF"

def swell_bg(height_m, cfg):
    s = get_scale(cfg).get("swell_m", DEFAULT_COLOR_SCALE["swell_m"])
    v = float(height_m) if pd.notna(height_m) else 0.0
    if v >= s["overhead"]:
        return "#FECACA"
    if v >= s["chest"]:
        return "#DCFCE7"
    if v >= s["waist"]:
        return "#FEF9C3"
    return "#FFFFFF"

def energy_bg(energy_kj, cfg):
    s = get_scale(cfg).get("energy_kj", DEFAULT_COLOR_SCALE["energy_kj"])
    v = float(energy_kj) if pd.notna(energy_kj) else 0.0
    if v >= s["red"]:
        return "#FECACA"
    if v >= s["amber"]:
        return "#FDE68A"
    if v >= s["green"]:
        return "#DCFCE7"
    return "#FFFFFF"

def uv_bg(uv_val):
    try:
        u = float(uv_val)
    except (TypeError, ValueError):
        return "#f8f9fa"
    if u < 3:
        return "#D1FAE5"  # Low (green)
    if u < 6:
        return "#FEF08A"  # Moderate (yellow)
    if u < 8:
        return "#FED7AA"  # High (orange)
    if u < 11:
        return "#FECACA"  # Very High (red)
    return "#E9D5FF"      # Extreme (purple)

def wind_bg(wt):
    low = str(wt).strip().lower()
    if "glass" in low:
        return "#00E676"  # Bright green
    if "cross off" in low or ("cross" in low and "off" in low):
        return "#A7F3D0"  # Light green
    if "off" in low:
        return "#2DA44E"  # Green
    if "cross on" in low or ("cross" in low and "on" in low):
        return "#D0D7DE"  # Light grey
    if "on" in low:
        return "#6E7781"  # Dark grey
    return "#f0f2f6"
def calc_wave_energy_kj(height_m, period_s):
    if pd.isna(height_m) or pd.isna(period_s):
        return 0.0
    return 1.96 * (float(height_m) ** 2) * (float(period_s) ** 2)

def deg_to_compass(deg):
    if pd.isna(deg):
        return "—"
    dirs = ["N", "NNE", "NE", "ENE", "E", "ESE", "SE", "SSE",
            "S", "SSW", "SW", "WSW", "W", "WNW", "NW", "NNW"]
    return dirs[int((float(deg) + 11.25) / 22.5) % 16]

def short_wind_type(wt, speed_kmh=None):
    if speed_kmh is not None and pd.notna(speed_kmh) and float(speed_kmh) < 8:
        return "Glassy"
    if not wt:
        return ""
    s = str(wt).strip()
    low = s.lower()
    if "cross" in low and "off" in low:
        return "Cross Off"
    if "cross" in low and "on" in low:
        return "Cross On"
    if "off" in low:
        return "Off"
    if "on" in low:
        return "On"
    if "cross" in low:
        return "Cross On"
    return s.replace("-shore", "").replace("shore", "").strip()

def wind_badge_svg(speed_kmh, deg):
    spd = f"{float(speed_kmh):.0f}" if pd.notna(speed_kmh) else "—"
    rot = (float(deg) + 180) % 360 if pd.notna(deg) else 0
    return f"""
    <svg width="38" height="38" viewBox="0 0 40 40" style="vertical-align:middle;">
      <g transform="rotate({rot} 20 20)">
        <polygon points="20,4 14,13 26,13" fill="#111111"/>
      </g>
      <circle cx="20" cy="20" r="12" fill="#111111"/>
      <text x="20" y="24" text-anchor="middle" fill="#FFFFFF" font-size="11" font-weight="700" font-family="Baloo Tamma 2, sans-serif">{spd}</text>
    </svg>
    """

st.set_page_config(page_title="Potbelly Surf Nowcaster", page_icon=tab_icon_path if os.path.exists(tab_icon_path) else "🌊", layout="wide")

st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Baloo+Tamma+2:wght@400;600;700&display=swap');
    html, body, [class*="css"], .stApp, h1, h2, h3, h4, p, span, div, label {
        font-family: 'Baloo Tamma 2', sans-serif !important;
    }
    
/* Restore Streamlit Material icons overridden by Baloo Tamma 2 */
[data-testid="stIconMaterial"],
.material-symbols-rounded,
.material-icons,
span[translate="no"] {
    font-family: "Material Symbols Rounded", "Material Icons", sans-serif !important;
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
        os.path.join(BASE_DIR, "data", "manual", "manual_readings.csv"),
        os.path.join(BASE_DIR, "data", "raw", "copernicus_sst.csv"),
        os.path.join(BASE_DIR, "data", "processed", "calibrated_history.csv"),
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

manual_cfg_path = os.path.join(BASE_DIR, "data", "manual", "breaks_matrix.csv")
if os.path.exists(manual_cfg_path):
    _cfg_df = pd.read_csv(manual_cfg_path)
    spots_cfg = {}
    for _, _row in _cfg_df.iterrows():
        _spot = str(_row["spot"])
        _d = {}
        for _k, _v in _row.items():
            if _k == "spot" or pd.isna(_v):
                continue
            if isinstance(_v, str) and (_v.strip().startswith("[") or _v.strip().startswith("{")):
                try:
                    _d[_k] = json.loads(_v)
                    continue
                except Exception:
                    pass
            _d[_k] = _v
        spots_cfg[_spot] = _d
else:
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

DESIRED_BREAKS = ["Elandsbaai", "Yzerfontein - Reef", "Yzerfontein - Boneyards", "Yzerfontein - Schaapies", "Melkbosstrand"]
_avail = list(SPOTS.keys()) if "SPOTS" in globals() else sorted(sdf_all["spot"].unique()) if "sdf_all" in globals() else list(spots_cfg.keys())
dropdown_breaks = [b for b in DESIRED_BREAKS if b in _avail] or DESIRED_BREAKS
selected_spot = st.selectbox("Select Break", dropdown_breaks)
cfg = spots_cfg[selected_spot]
sdf = fc_df[fc_df["spot"] == selected_spot].copy()

if sdf.empty:
    st.warning(f"No forecast rows found for {selected_spot}.")
    st.stop()

sdf["dt_local"] = pd.to_datetime(sdf["time_local"])
sdf["diff"] = (sdf["dt_local"] - now_local).abs()
cur = sdf.sort_values("diff").iloc[0]

stars, w_type = score_conditions(cur, cfg)
w_type = short_wind_type(w_type, cur.get("wind_speed_kmh"))
cur_wind_dir = deg_to_compass(cur.get("wind_direction"))
scale_lbl = body_scale_label(float(cur["wave_height_m"]), float(cur["wave_period_s"]), cfg.get("size_multiplier", 1.0))
tide_txt = next_tide_summary(tides_df, cfg["tide_zone"], pd.Timestamp.now(tz="UTC"))

# Water temp for current spot
spot_wt = cur["water_temp_c"] if "water_temp_c" in cur and pd.notna(cur["water_temp_c"]) else match_water_temp(selected_spot, water_temps)
wt_display = f"{spot_wt:.1f} °C" if spot_wt is not None else "—"
wt_sub = wetsuit_rec(spot_wt) if spot_wt is not None else "Calibrating"

# === 5-ELEMENT NOWCASTER ===
# === NOWCASTER METRIC CARDS (NO ↑ ARROWS + CONDITIONAL COLOUR PILLS) ===
def calc_spot_wave_energy_kj(h, p, swell_deg, best_deg):
    off_e = calc_wave_energy_kj(h, p)
    if swell_deg is None or pd.isna(swell_deg) or best_deg is None:
        return off_e
    import math
    sd = float(swell_deg)
    if isinstance(best_deg, (list, tuple, set)):
        vals = [float(x) for x in best_deg if x is not None and pd.notna(x)]
        if not vals:
            return off_e
        diff = min(abs((sd - b + 180) % 360 - 180) for b in vals)
    else:
        if pd.isna(best_deg):
            return off_e
        diff = abs((sd - float(best_deg) + 180) % 360 - 180)
    factor = max(0.2, math.cos(math.radians(diff)))
    return off_e * factor

cur_e = calc_spot_wave_energy_kj(cur["wave_height_m"], cur["wave_period_s"], cur.get("swell_direction", cur.get("wave_direction")), cfg.get("best_swell_deg"))
cur_size = body_scale_label(float(cur["wave_height_m"]), float(cur["wave_period_s"]), cfg.get("size_multiplier", 1.0))
wt_str = f"{spot_wt:.1f} °C" if spot_wt is not None else "—"
# Show temp logic source + Copernicus baseline instead of kit recommendation
wt_pill_str = "Satellite SST"
_cal_path = os.path.join(BASE_DIR, "data", "processed", "calibrated_history.csv")
_man_path = os.path.join(BASE_DIR, "data", "manual", "manual_readings.csv")
_spot_low = selected_spot.lower()
_prefix = _spot_low.split("-")[0].strip()

def _spot_match(k):
    k = str(k).strip().lower()
    return k == _spot_low or k in _spot_low or _prefix in k

# 1. Start with latest satellite SST
_base_sat = spot_wt
# 2. Apply learned mean offset from calibrated_history.csv
_mean_off = None
_n_logs = 0
if os.path.exists(_cal_path):
    try:
        _cal_df = pd.read_csv(_cal_path)
        _m = _cal_df[_cal_df["spot"].apply(_spot_match)]
        if not _m.empty and "offset_c" in _m.columns:
            _offsets = pd.to_numeric(_m["offset_c"], errors="coerce").dropna()
            if not _offsets.empty:
                _mean_off = float(_offsets.mean())
                _n_logs = len(_offsets)
    except Exception:
        pass

if _base_sat is not None and _mean_off is not None:
    _est_wt = float(_base_sat) + _mean_off
    _log_lbl = "1 log" if _n_logs == 1 else f"{_n_logs} logs"
    wt_pill_str = f"{_mean_off:+.2f}°C vs sat · {_log_lbl}"
else:
    _est_wt = float(_base_sat) if _base_sat is not None else None

# 3. Decaying anchor from latest manual reading + Copernicus delta + SE upwelling halving
#    (reuses the exact logic from scripts/predict_now.py:apply_decaying_anchor)
if os.path.exists(_man_path) and _est_wt is not None:
    try:
        import math
        _man_df = pd.read_csv(_man_path)
        _mm = _man_df[_man_df["spot"].apply(_spot_match)].copy()
        if not _mm.empty:
            _t_col = next((c for c in _mm.columns if "temp" in c.lower()), None)
            _d_col = next((c for c in _mm.columns if "date" in c.lower()), None)
            _tm_col = next((c for c in _mm.columns if "time" in c.lower()), None)
            if _t_col and _d_col:
                _mm["_dt"] = pd.to_datetime(
                    _mm[_d_col].astype(str) + " " + (_mm[_tm_col].astype(str) if _tm_col else "12:00"),
                    errors="coerce"
                )
                _mm["_temp"] = pd.to_numeric(_mm[_t_col], errors="coerce")
                _mm = _mm.dropna(subset=["_dt", "_temp"]).sort_values("_dt")
                if not _mm.empty:
                    _last = _mm.iloc[-1]
                    _today_date = now_local.date()
                    _last_date = _last["_dt"].date()
                    _days_ago = (_today_date - _last_date).days
                    if 0 <= _days_ago <= 3:
                        # Look up cop_today & cop_prev from copernicus_sst.csv
                        _cop_today = float(_base_sat) if _base_sat is not None else None
                        _cop_prev = None
                        _sst_path = os.path.join(BASE_DIR, "data", "raw", "copernicus_sst.csv")
                        if os.path.exists(_sst_path):
                            try:
                                _sdf = pd.read_csv(_sst_path)
                                _sm = _sdf[_sdf["spot"].apply(_spot_match)].copy()
                                if not _sm.empty and "date" in _sm.columns and "copernicus_temp_c" in _sm.columns:
                                    _sm["_d"] = pd.to_datetime(_sm["date"], errors="coerce").dt.date
                                    _sm = _sm.dropna(subset=["_d", "copernicus_temp_c"]).sort_values("_d")
                                    _t_rows = _sm[_sm["_d"] <= _today_date]
                                    if not _t_rows.empty:
                                        _cop_today = float(_t_rows.iloc[-1]["copernicus_temp_c"])
                                    _p_rows = _sm[_sm["_d"] <= _last_date]
                                    if not _p_rows.empty:
                                        _cop_prev = float(_p_rows.iloc[-1]["copernicus_temp_c"])
                            except Exception:
                                pass

                        # Compute 24h SE upwelling index from data/raw/wind_hourly.csv
                        _upwell_24h = 0.0
                        _wind_path = os.path.join(BASE_DIR, "data", "raw", "wind_hourly.csv")
                        if os.path.exists(_wind_path):
                            try:
                                _wdf = pd.read_csv(_wind_path)
                                _wm = _wdf[_wdf["spot"].apply(_spot_match)].copy() if "spot" in _wdf.columns else _wdf.copy()
                                _dt_c = next((c for c in _wm.columns if "time" in c.lower() or "dt" in c.lower() or "date" in c.lower()), None)
                                _spd_c = next((c for c in _wm.columns if "speed" in c.lower()), None)
                                _dir_c = next((c for c in _wm.columns if "dir" in c.lower()), None)
                                if _dt_c and _spd_c and _dir_c:
                                    _wm["_dt"] = pd.to_datetime(_wm[_dt_c], errors="coerce")
                                    _now_naive = now_local.tz_localize(None) if now_local.tzinfo else now_local
                                    _w24 = _wm[(_wm["_dt"] >= _now_naive - pd.Timedelta(hours=24)) & (_wm["_dt"] <= _now_naive)]
                                    if not _w24.empty:
                                        _vals = []
                                        for _, _wr in _w24.iterrows():
                                            _sp = pd.to_numeric(_wr[_spd_c], errors="coerce")
                                            _dr = pd.to_numeric(_wr[_dir_c], errors="coerce")
                                            if pd.notna(_sp) and pd.notna(_dr):
                                                # Projection onto SE (135°) upwelling axis
                                                _vals.append(float(_sp) * math.cos(math.radians(float(_dr) - 160.0)))
                                        if _vals:
                                            _upwell_24h = sum(_vals) / len(_vals)
                            except Exception:
                                pass

                        # Apply decaying anchor logic from predict_now.py
                        if _days_ago == 0:
                            _hr_logged = float(_last["_dt"].hour) + float(_last["_dt"].minute) / 60.0
                            _cur_hr = float(now_local.hour) + float(now_local.minute) / 60.0
                            _diurnal = max(0.0, min(_cur_hr, 15.0) - _hr_logged) * 0.15
                            _est_wt = float(_last["_temp"]) + _diurnal
                            wt_pill_str = "Anchored to today's reading"
                        else:
                            _weights = {1: 0.75, 2: 0.50, 3: 0.25}
                            _w = _weights[_days_ago]
                            _upwell_note = ""
                            _upwell_cool = 0.0
                            if _upwell_24h > 6.0:
                                _upwell_cool = -min(3.0, (_upwell_24h - 6.0) * 0.20)
                            if _upwell_24h > 8.0:
                                _w *= 0.35
                                _upwell_note = f" — reduced for SSE upwelling ({_upwell_cool:.1f}°C)"
                            _hr_logged = min(15.0, max(7.0, float(_last["_dt"].hour) + float(_last["_dt"].minute) / 60.0))
                            _cur_hr = min(15.0, max(7.0, float(now_local.hour) + float(now_local.minute) / 60.0))
                            _diurnal_adj = (_cur_hr - _hr_logged) * 0.15
                            _delta_cop = (_cop_today - _cop_prev) if (_cop_today is not None and _cop_prev is not None) else 0.0
                            _anchored_est = float(_last["_temp"]) + _delta_cop + _diurnal_adj
                            _sat_adj = float(_est_wt) + _upwell_cool
                            _est_wt = _w * _anchored_est + (1.0 - _w) * _sat_adj
                            wt_pill_str = f"Decaying anchor ({int(_w*100)}% from {_days_ago}d ago: {float(_last['_temp']):.1f}°C{_upwell_note})"
    except Exception:
        pass

if _est_wt is not None:
    wt_str = f"{_est_wt:.1f} °C"

def now_card(label, value, pill_text, pill_bg="#f0f2f6"):
    return (
        "<div style='padding:8px 4px;'>"
        f"<div style='font-size:13px; color:#555555; margin-bottom:2px;'>{label}</div>"
        f"<div style='font-size:28px; font-weight:700; line-height:1.15; color:#111111;'>{value}</div>"
        f"<span style='display:inline-block; margin-top:6px; padding:3px 10px; border-radius:999px; "
        f"background:{pill_bg}; border:1px solid #d0d7de; font-size:13px; font-weight:600; color:{'#FFFFFF' if pill_bg in ('#6E7781', '#2DA44E') else '#111111'};'>"
        f"{pill_text}</span>"
        "</div>"
    )

c1, c2, c3, c4, c5 = st.columns(5)
c1.markdown(now_card("Rating", f"{stars:.1f} / 5.0 ★", w_type, wind_bg(w_type)), unsafe_allow_html=True)
cur_s_dir_raw = cur.get("swell_direction", cur.get("wave_direction"))
cur_s_dir = deg_to_compass(cur_s_dir_raw) if pd.notna(cur_s_dir_raw) else ""
cur_wave_pill = f"{cur['wave_height_m']:.1f}m @ {cur['wave_period_s']:.0f}s" + (f" · {cur_s_dir}" if cur_s_dir else "")
c2.markdown(now_card("Wave size", cur_size, cur_wave_pill, swell_bg(cur["wave_height_m"], cfg)), unsafe_allow_html=True)
c3.markdown(now_card("Wind", f"{cur['wind_speed_kmh']:.0f} km/h", cur_wind_dir, wind_bg(w_type)), unsafe_allow_html=True)
c4.markdown(now_card("Water temp", wt_str, wt_pill_str, "#f0f2f6"), unsafe_allow_html=True)
c5.markdown(now_card("Air temp", f"{cur['air_temp_c']:.1f} °C", f"UV {cur['uv_index']:.1f}", uv_bg(cur.get("uv_index"))), unsafe_allow_html=True)

import re as _re
# === TIDE DATUM OFFSET (MSL -> Chart Datum / LAT, positive-only) ===
TIDE_LAT_OFFSETS = {
    "west coast": 0.90,
    "saldanha": 0.90,
    "cape town": 0.85,
    "false bay": 0.85,
}

def tide_lat_offset(tide_zone):
    z = str(tide_zone).strip().lower()
    for key, val in TIDE_LAT_OFFSETS.items():
        if key in z:
            return val
    return 0.85

_lat_off = tide_lat_offset(cfg['tide_zone'])
_tide_txt_lat = _re.sub(r"\((-?\d+(?:\.\d+)?)m\)", lambda m: f"({max(0.0, float(m.group(1)) + _lat_off):.1f}m)", str(tide_txt))
st.info(f"**Tide ({cfg['tide_zone'].replace('_', ' ').title()}):** {_tide_txt_lat}  •  **Wave energy:** {cur_e:.0f} kJ")

# === SIMPLIFIED FORECAST (HORIZONTAL: TIME ACROSS TOP, COLOUR-CODED ROWS) ===
cur_e = calc_spot_wave_energy_kj(cur["wave_height_m"], cur["wave_period_s"], cur.get("swell_direction", cur.get("wave_direction")), cfg.get("best_swell_deg"))
def is_short_swell_push(df, now_ts, jump_hs=0.3, jump_tp=1.5):
    """True if swell spiked sharply over the last ~18h and drops back within ~24h."""
    if df is None or df.empty or "wave_height_m" not in df.columns or "wave_period_s" not in df.columns:
        return False
    time_col = "dt_utc" if "dt_utc" in df.columns else ("time" if "time" in df.columns else None)
    if time_col is None:
        return False
    _d = df.copy()
    _d["_ts"] = pd.to_datetime(_d[time_col], utc=True, errors="coerce")
    _d = _d.dropna(subset=["_ts", "wave_height_m", "wave_period_s"]).sort_values("_ts")
    _now = pd.Timestamp(now_ts)
    if _now.tzinfo is None:
        _now = _now.tz_localize("UTC")
    past = _d[(_d["_ts"] >= _now - pd.Timedelta(hours=18)) & (_d["_ts"] < _now)]
    curr = _d[_d["_ts"] >= _now].head(1)
    future = _d[(_d["_ts"] > _now) & (_d["_ts"] <= _now + pd.Timedelta(hours=24))]
    if past.empty or curr.empty or future.empty:
        return False
    c_hs = float(curr["wave_height_m"].iloc[0])
    c_tp = float(curr["wave_period_s"].iloc[0])
    rose = (c_hs - float(past["wave_height_m"].min()) >= jump_hs) and (c_tp - float(past["wave_period_s"].min()) >= jump_tp)
    drops = (c_hs - float(future["wave_height_m"].min()) >= jump_hs) or (c_tp - float(future["wave_period_s"].min()) >= jump_tp)
    return rose and drops

_marine_src = locals().get("marine_df", locals().get("forecast_df", locals().get("df_m", None)))
_short_push = is_short_swell_push(_marine_src, pd.Timestamp.now(tz="UTC"))
_push_pill = (
    "<span style='background:#FEF3C7; color:#92400E; padding:4px 10px; border-radius:999px; "
    "border:1px solid #F59E0B;'>⚠️ Short-lived swell push</span>"
    if _short_push else ""
)
cur_pills = (
    "<div style='display:flex; flex-wrap:wrap; gap:8px; margin:4px 0 14px 0; font-size:13px; font-weight:600;'>"
    f"<span style='background:{stars_bg(stars, cfg)}; padding:4px 10px; border-radius:999px; border:1px solid #d0d7de;'>Rating: {stars:.1f} ★</span>"
    f"<span style='background:{swell_bg(cur['wave_height_m'], cfg)}; padding:4px 10px; border-radius:999px; border:1px solid #d0d7de;'>Swell: {cur['wave_height_m']:.1f}m @ {cur['wave_period_s']:.0f}s</span>"
    f"<span style='background:{energy_bg(cur_e, cfg)}; padding:4px 10px; border-radius:999px; border:1px solid #d0d7de;'>Wave energy: {cur_e:.0f} kJ</span>"
    f"<span style='background:{wind_bg(w_type)}; padding:4px 10px; border-radius:999px; border:1px solid #d0d7de;'>Wind: {w_type}</span>"
    f"{_push_pill}"
    "</div>"
)
st.markdown(cur_pills, unsafe_allow_html=True)

star_key_html = """
<style>
  .star-key-grid {
    display: grid;
    grid-template-columns: repeat(6, 1fr);
    margin: 10px 0 18px 0;
    border: 1px solid #94A3B8;
    border-radius: 6px;
    overflow: hidden;
  }
  .star-key-item {
    color: #0F172A;
    text-align: center;
    padding: 8px 4px;
    font-size: 13px;
    line-height: 1.35;
    border-right: 1px solid #94A3B8;
    white-space: nowrap;
  }
  .star-key-item:last-child {
    border-right: none;
  }
  @media (max-width: 600px) {
    .star-key-grid {
      grid-template-columns: repeat(3, 1fr);
    }
    .star-key-item {
      font-size: 12px;
      padding: 8px 4px;
      border-bottom: 1px solid #94A3B8;
    }
    .star-key-item:nth-child(3n) {
      border-right: none;
    }
    .star-key-item:nth-child(n+4) {
      border-bottom: none;
    }
  }
</style>
<div class="star-key-grid">
  <div class="star-key-item" style="background:#FFFFFF;"><b>0.0–0.9 ★</b><br><b>Unsurfable</b></div>
  <div class="star-key-item" style="background:#FEF9C3;"><b>1.0–1.9 ★</b><br><b>Not worth it</b></div>
  <div class="star-key-item" style="background:#FDE68A;"><b>2.0–2.9 ★</b><br><b>Not great</b></div>
  <div class="star-key-item" style="background:#DCFCE7;"><b>3.0–3.9 ★</b><br><b>Fun</b></div>
  <div class="star-key-item" style="background:#86EFAC;"><b>4.0–4.7 ★</b><br><b>Cooking</b></div>
  <div class="star-key-item" style="background:#4ADE80;"><b>4.8–5.0 ★</b><br><b>Firing</b></div>
</div>
"""
st.markdown(star_key_html, unsafe_allow_html=True)

st.subheader("Forecast")

two_days_out = (now_local + pd.Timedelta(days=2)).normalize()
fc_items = []


def _forecast_wt_str(target_dt, wind_spd=10.0, wind_dir=270.0):
    """Project water temp for a single forecast column from _est_wt / Copernicus SST / wind."""
    if _est_wt is None:
        return wt_str
    try:
        _t_dt = pd.Timestamp(target_dt)
        _n_dt = pd.Timestamp(now_local)
        if _t_dt.tzinfo is not None and _n_dt.tzinfo is None:
            _n_dt = _n_dt.tz_localize(_t_dt.tzinfo)
        elif _n_dt.tzinfo is not None and _t_dt.tzinfo is None:
            _t_dt = _t_dt.tz_localize(_n_dt.tzinfo)
        _hrs_ahead = max(0.0, (_t_dt - _n_dt).total_seconds() / 3600.0)
        _t_date = _t_dt.date()

        # Look up Copernicus SST for that forecast date
        _sat_t = float(_base_sat) if _base_sat is not None else float(_est_wt)
        _sst_p = os.path.join(BASE_DIR, "data", "raw", "copernicus_sst.csv")
        if os.path.exists(_sst_p):
            try:
                _sdf = pd.read_csv(_sst_p)
                _sm = _sdf[_sdf["spot"].apply(_spot_match)].copy()
                if not _sm.empty and "date" in _sm.columns and "copernicus_temp_c" in _sm.columns:
                    _sm["_d"] = pd.to_datetime(_sm["date"], errors="coerce").dt.date
                    _sm = _sm.dropna(subset=["_d", "copernicus_temp_c"]).sort_values("_d")
                    _mrows = _sm[_sm["_d"] <= _t_date]
                    if not _mrows.empty:
                        _sat_t = float(_mrows.iloc[-1]["copernicus_temp_c"])
            except Exception:
                pass

        # Exponential decay from current _est_wt toward that day's satellite baseline
        _sat_target = _sat_t + (float(_mean_off) if _mean_off is not None else 0.0)
        _decay = 0.5 ** (_hrs_ahead / 48.0)  # halves every 2 days
        _wt = _decay * float(_est_wt) + (1.0 - _decay) * _sat_target

        # Wind adjustment: SE / S upwelling (100°-200°, >12 km/h) cools; light/NW gently warms
        _wd = float(wind_dir if wind_dir is not None and pd.notna(wind_dir) else 270.0) % 360.0
        _ws = float(wind_spd if wind_spd is not None and pd.notna(wind_spd) else 0.0)
        if 100.0 <= _wd <= 200.0 and _ws > 12.0:
            _wt -= min(1.8, (_ws - 10.0) * 0.04 * min(1.0, _hrs_ahead / 24.0))
        elif 270.0 <= _wd <= 360.0 or _wd <= 45.0:
            _wt += min(0.8, 0.01 * _hrs_ahead)

        _wt = max(9.0, min(21.0, _wt))
        return f"{_wt:.1f}°C"
    except Exception:
        return wt_str

# Prepend "Now" as the first column in the Forecast table
_cur_h = float(cur["wave_height_m"])
_cur_p = float(cur["wave_period_s"])
_cur_off_e = calc_wave_energy_kj(_cur_h, _cur_p)
_cur_wave_e = calc_spot_wave_energy_kj(
    _cur_h, _cur_p,
    cur.get("swell_direction", cur.get("wave_direction")),
    cfg.get("best_swell_deg")
)
_cur_wt_short = short_wind_type(w_type, cur.get("wind_speed_kmh"))
_cur_s_dir = cur.get("swell_direction", cur.get("wave_direction"))
fc_items.append({
    "time": "Now<br>" + now_local.strftime("%H:%M"),
    "stars": f"{stars:.1f} ★",
    "stars_bg": stars_bg(stars, cfg),
    "size": cur_size,
    "size_bg": swell_bg(_cur_h, cfg),
    "swell": f"{_cur_h:.1f}m @ {_cur_p:.0f}s",
    "swell_bg": swell_bg(_cur_h, cfg),
    "swell_dir": deg_to_compass(_cur_s_dir) if pd.notna(_cur_s_dir) else "—",
    "offshore_energy": f"{_cur_off_e:.0f} kJ",
    "offshore_energy_bg": energy_bg(_cur_off_e, cfg),
    "wave_energy": f"{_cur_wave_e:.0f} kJ",
    "wave_energy_bg": energy_bg(_cur_wave_e, cfg),
    "water_temp": wt_str,
    "air_temp": f"{float(cur['air_temp_c']):.1f}°C" if pd.notna(cur.get("air_temp_c")) else "—",
    "uv": f"{float(cur['uv_index']):.1f}" if pd.notna(cur.get("uv_index")) else "—",
    "uv_bg": uv_bg(cur.get("uv_index")),
    "wind": f"{wind_badge_svg(cur.get('wind_speed_kmh'), cur.get('wind_direction'))}<div style='font-size:12px; margin-top:2px; color:{'#FFFFFF' if wind_bg(_cur_wt_short) in ('#6E7781', '#2DA44E') else '#111111'};'>{_cur_wt_short}</div>",
    "wind_bg": wind_bg(_cur_wt_short),
})

fc_near = sdf[(sdf["dt_local"] >= now_local - pd.Timedelta(hours=1)) & (sdf["dt_local"] < two_days_out)].copy()
fc_near = fc_near[fc_near["dt_local"].dt.hour.isin([6, 9, 12, 15, 18])]
for _, r in fc_near.iterrows():
    st_r, wt_dir = score_conditions(r, cfg)
    wt_short = short_wind_type(wt_dir, r.get("wind_speed_kmh"))
    h_val = float(r["wave_height_m"])
    p_val = float(r["wave_period_s"])
    off_e_val = calc_wave_energy_kj(h_val, p_val)
    wave_e_val = calc_spot_wave_energy_kj(h_val, p_val, r.get("swell_direction", r.get("wave_direction")), cfg.get("best_swell_deg"))
    fc_items.append({
        "time": r["dt_local"].strftime("%a %d<br>%H:%M"),
        "stars": f"{st_r:.1f} ★",
        "stars_bg": stars_bg(st_r, cfg),
        "size": body_scale_label(h_val, p_val, cfg.get("size_multiplier", 1.0)),
        "size_bg": swell_bg(h_val, cfg),
        "swell": f"{h_val:.1f}m @ {p_val:.0f}s",
        "swell_bg": swell_bg(h_val, cfg),
        "offshore_energy": f"{off_e_val:.0f} kJ",
        "offshore_energy_bg": energy_bg(off_e_val, cfg),
        "wave_energy": f"{wave_e_val:.0f} kJ",
        "wave_energy_bg": energy_bg(wave_e_val, cfg),
        "swell_dir": deg_to_compass(r.get("swell_direction", r.get("wave_direction"))) if pd.notna(r.get("swell_direction", r.get("wave_direction"))) else "—",
        "water_temp": f"{float(r['water_temp_c']):.1f}°C" if "water_temp_c" in r and pd.notna(r["water_temp_c"]) else _forecast_wt_str(r.get("dt_local", now_local), r.get("wind_speed_kmh", 0.0), r.get("wind_direction", 270.0)),
        "air_temp": f"{float(r['air_temp_c']):.1f}°C" if "air_temp_c" in r and pd.notna(r["air_temp_c"]) else "—",
        "uv": f"{float(r['uv_index']):.1f}" if "uv_index" in r and pd.notna(r["uv_index"]) else "—",
        "uv_bg": uv_bg(r.get("uv_index")),
        "wind": f"{wind_badge_svg(r.get('wind_speed_kmh'), r.get('wind_direction'))}<div style='font-size:12px; margin-top:2px; color:{'#FFFFFF' if wind_bg(wt_short) in ('#6E7781', '#2DA44E') else '#111111'};'>{wt_short}</div>",
        "wind_bg": wind_bg(wt_short),
    })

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

for (d, win), grp in fc_future.groupby(["date", "window"], sort=True):
    mid_row = grp.iloc[len(grp) // 2].copy()
    mid_row["wave_height_m"] = grp["wave_height_m"].mean()
    mid_row["wave_period_s"] = grp["wave_period_s"].mean()
    mid_row["wind_speed_kmh"] = grp["wind_speed_kmh"].mean()
    mid_row["wave_power_kw_m"] = grp["wave_power_kw_m"].mean()

    st_r, wt_dir = score_conditions(mid_row, cfg)
    wt_short = short_wind_type(wt_dir, mid_row.get("wind_speed_kmh"))
    h_val = float(mid_row["wave_height_m"])
    p_val = float(mid_row["wave_period_s"])
    off_e_val = calc_wave_energy_kj(h_val, p_val)
    wave_e_val = calc_spot_wave_energy_kj(h_val, p_val, mid_row.get("swell_direction", mid_row.get("wave_direction")), cfg.get("best_swell_deg"))
    fc_items.append({
        "time": f"{d.strftime('%a %d')}<br>{win}",
        "stars": f"{st_r:.1f} ★",
        "stars_bg": stars_bg(st_r, cfg),
        "size": body_scale_label(h_val, p_val, cfg.get("size_multiplier", 1.0)),
        "size_bg": swell_bg(h_val, cfg),
        "swell": f"{h_val:.1f}m @ {p_val:.0f}s",
        "swell_bg": swell_bg(h_val, cfg),
        "offshore_energy": f"{off_e_val:.0f} kJ",
        "offshore_energy_bg": energy_bg(off_e_val, cfg),
        "wave_energy": f"{wave_e_val:.0f} kJ",
        "wave_energy_bg": energy_bg(wave_e_val, cfg),
        "swell_dir": deg_to_compass(mid_row.get("swell_direction", mid_row.get("wave_direction"))) if pd.notna(mid_row.get("swell_direction", mid_row.get("wave_direction"))) else "—",
        "water_temp": f"{float(mid_row['water_temp_c']):.1f}°C" if "water_temp_c" in mid_row and pd.notna(mid_row["water_temp_c"]) else _forecast_wt_str(mid_row.get("dt_local", now_local), mid_row.get("wind_speed_kmh", 0.0), mid_row.get("wind_direction", 270.0)),
        "air_temp": f"{float(mid_row['air_temp_c']):.1f}°C" if "air_temp_c" in mid_row and pd.notna(mid_row["air_temp_c"]) else "—",
        "uv": f"{float(mid_row['uv_index']):.1f}" if "uv_index" in mid_row and pd.notna(mid_row["uv_index"]) else "—",
        "uv_bg": uv_bg(mid_row.get("uv_index")),
        "wind": f"{wind_badge_svg(mid_row.get('wind_speed_kmh'), mid_row.get('wind_direction'))}<div style='font-size:12px; margin-top:2px; color:{'#FFFFFF' if wind_bg(wt_short) in ('#6E7781', '#2DA44E') else '#111111'};'>{wt_short}</div>",
        "wind_bg": wind_bg(wt_short),
    })

if fc_items:
    sticky_th = "position:sticky; left:0; background:#ffffff; z-index:2; text-align:left; padding:8px 10px; border-right:2px solid #e6e9ef; white-space:nowrap;"
    cell_style = "padding:8px 10px; text-align:center; white-space:nowrap; color:#111111;"
    header_cells = "".join(f"<th style='{cell_style} border-bottom:2px solid #111111; background:#ffffff;'>{item['time']}</th>" for item in fc_items)

    def metric_row(label, key, bg_key=None):
        cells = "".join(
            f"<td style='{cell_style} background:{item[bg_key] if bg_key else '#f8f9fa'};'>{item[key]}</td>"
            for item in fc_items
        )
        return f"<tr style='border-bottom:1px solid #e6e9ef;'><th style='{sticky_th}'>{label}</th>{cells}</tr>"

    table_html = (
        "<div style='overflow-x:auto;'>"
        "<table style='border-collapse:collapse; font-size:13px; width:100%;'>"
        f"<thead><tr><th style='{sticky_th} border-bottom:2px solid #111111;'>Time</th>{header_cells}</tr></thead>"
        "<tbody>"
        + metric_row("Stars", "stars", "stars_bg")
        + metric_row("Size", "size", "size_bg")
        + metric_row("Swell", "swell", "swell_bg")
        + metric_row("Swell dir", "swell_dir")
        + metric_row("Offshore energy", "offshore_energy", "offshore_energy_bg")
        + metric_row("Wave energy", "wave_energy", "wave_energy_bg")
        + metric_row("Wind (kph)", "wind", "wind_bg")
        + metric_row("Water temp", "water_temp")
        + metric_row("Air temp", "air_temp")
        + metric_row("UV index", "uv", "uv_bg")
        + "</tbody></table></div>"
    )
    clean_html = "".join(line.strip() for line in table_html.splitlines())
    st.markdown(clean_html, unsafe_allow_html=True)
else:
    st.info("No forecast rows available yet.")

# === 24-HOUR TIDE GRAPH ===

def build_tide_svg(tides_df, tide_zone, now_utc):
    import math
    if tides_df is None or tides_df.empty:
        return None
    df = tides_df.copy()
    # Flexible column matching for tides_extremes.csv
    cols = {c.lower(): c for c in df.columns}
    zone_col = next((cols[k] for k in cols if "zone" in k), None)
    time_col = next((cols[k] for k in cols if "time" in k), None)
    height_col = next((cols[k] for k in cols if "height" in k), None)
    type_col = next((cols[k] for k in cols if "type" in k), None)
    if not (time_col and height_col):
        return None
    if zone_col:
        df = df[df[zone_col].astype(str).str.lower() == str(tide_zone).lower()]
    if df.empty:
        return None

    df["dt_utc"] = pd.to_datetime(df[time_col], utc=True, errors="coerce")
    df["h"] = pd.to_numeric(df[height_col], errors="coerce") + tide_lat_offset(tide_zone)
    df = df.dropna(subset=["dt_utc", "h"]).sort_values("dt_utc")

    # Anchor x-axis to 00:00–24:00 SAST (UTC+2) so the red Now line moves across the day
    _now_sast = pd.Timestamp(now_utc).tz_convert("Africa/Johannesburg") if pd.Timestamp(now_utc).tzinfo is not None else pd.Timestamp(now_utc, tz="UTC").tz_convert("Africa/Johannesburg")
    _day_start_sast = _now_sast.normalize()
    t_start = _day_start_sast.tz_convert("UTC")
    t_end = t_start + pd.Timedelta(hours=24)

    # Keep one extreme before start and one after end for smooth edge curves
    before = df[df["dt_utc"] <= t_start].tail(1)
    during = df[(df["dt_utc"] >= t_start) & (df["dt_utc"] <= t_end)]
    after = df[df["dt_utc"] > t_end].head(1)
    pts_df = pd.concat([before, during, after]).drop_duplicates(subset=["dt_utc"]).sort_values("dt_utc")
    # If tides_extremes.csv starts mid-day, synthesize prior extremes backward (~6h12m half-cycle) so the curve fills from 00:00
    while len(pts_df) >= 2 and pts_df["dt_utc"].min() > t_start:
        _first_t = pts_df["dt_utc"].iloc[0]
        _first_h = float(pts_df["h"].iloc[0])
        _second_h = float(pts_df["h"].iloc[1])
        _prev_row = pd.DataFrame([{"dt_utc": _first_t - pd.Timedelta(minutes=372), "h": _second_h}])
        pts_df = pd.concat([_prev_row, pts_df], ignore_index=True).sort_values("dt_utc")
    if len(pts_df) < 2 or during.empty:
        return None

    # Fixed 24h vertical axis scaling (relative to actual min/max drop/rise)
    h_min = float(pts_df["h"].min())
    h_max = float(pts_df["h"].max())
    if h_max - h_min < 0.2:
        h_min -= 0.2
        h_max += 0.2

    W, H = 760, 336
    pad_l, pad_r, pad_t, pad_b = 82, 34, 92, 60
    plot_w = W - pad_l - pad_r
    plot_h = H - pad_t - pad_b

    def x_of(ts):
        frac = (ts - t_start).total_seconds() / (24 * 3600)
        return pad_l + frac * plot_w

    def y_of(h):
        frac = (h - h_min) / (h_max - h_min)
        return pad_t + plot_h - frac * plot_h

    # Build smooth cosine-interpolated curve clipped to [t_start, t_end]
    samples = []
    rows_list = list(pts_df.itertuples(index=False))
    for i in range(len(rows_list) - 1):
        t0, h0 = rows_list[i].dt_utc, float(rows_list[i].h)
        t1, h1 = rows_list[i + 1].dt_utc, float(rows_list[i + 1].h)
        steps = 28
        for s in range(steps + 1):
            frac = s / steps
            ts = t0 + (t1 - t0) * frac
            if ts < t_start or ts > t_end:
                continue
            # Cosine interpolation matches natural tide sine wave
            mu = (1 - math.cos(frac * math.pi)) / 2
            hv = h0 * (1 - mu) + h1 * mu
            samples.append((x_of(ts), y_of(hv)))

    if len(samples) < 2:
        return None

    line_d = "M " + " L ".join(f"{x:.1f},{y:.1f}" for x, y in samples)
    area_d = f"{line_d} L {samples[-1][0]:.1f},{pad_t + plot_h:.1f} L {samples[0][0]:.1f},{pad_t + plot_h:.1f} Z"

    # Y-axis labels (6 ticks from h_min to h_max)
    y_ticks_svg = []
    for k in range(6):
        hv = h_min + (h_max - h_min) * (k / 5)
        yy = y_of(hv)
        y_ticks_svg.append(
            f'<text x="{pad_l - 10}" y="{yy + 4:.1f}" text-anchor="end" fill="#111111" font-size="19" font-weight="600" font-family="Baloo Tamma 2, sans-serif">{hv:.1f} m</text>'
            f'<line x1="{pad_l - 5}" y1="{yy:.1f}" x2="{pad_l}" y2="{yy:.1f}" stroke="#111111" stroke-width="1"/>'
        )

    # Vertical arrows + time/height labels at each extreme inside next 24h
    markers_svg = []
    for _, r in during.iterrows():
        ts_local = r["dt_utc"].tz_convert("Africa/Johannesburg")
        time_lbl = ts_local.strftime("%-I:%M%p")
        hv = float(r["h"])
        xx = x_of(r["dt_utc"])
        yy = y_of(hv)
        t_type = str(r[type_col]).lower() if type_col and pd.notna(r[type_col]) else ("high" if hv >= (h_min + h_max) / 2 else "low")
        is_high = "high" in t_type
        color = "#4C9ED9" if is_high else "#1B8A8F"
        top_y = pad_t - 6
        bot_y = pad_t + plot_h
        if is_high:
            arrow = f'<line x1="{xx:.1f}" y1="{bot_y:.1f}" x2="{xx:.1f}" y2="{yy + 2:.1f}" stroke="#111111" stroke-width="1.6"/>'                     f'<polygon points="{xx:.1f},{yy - 7:.1f} {xx - 5:.1f},{yy + 3:.1f} {xx + 5:.1f},{yy + 3:.1f}" fill="#111111"/>'
        else:
            arrow = f'<line x1="{xx:.1f}" y1="{top_y:.1f}" x2="{xx:.1f}" y2="{yy - 2:.1f}" stroke="#111111" stroke-width="1.6"/>'                     f'<polygon points="{xx:.1f},{yy + 6:.1f} {xx - 5:.1f},{yy - 4:.1f} {xx + 5:.1f},{yy - 4:.1f}" fill="#111111"/>'
        markers_svg.append(
            f'<text x="{xx:.1f}" y="34" text-anchor="middle" fill="{color}" font-size="22" font-weight="700" font-family="Baloo Tamma 2, sans-serif">{time_lbl}</text>'
            f'<text x="{xx:.1f}" y="62" text-anchor="middle" fill="#111111" font-size="21" font-weight="600" font-family="Baloo Tamma 2, sans-serif">{hv:.1f} m</text>'
            f'{arrow}'
        )

    # === CURRENT TIME RED LINE ===
    now_line_svg = ""
    try:
        from datetime import datetime, timezone
        _now_ts = pd.Timestamp(datetime.now(timezone.utc))
        if _now_ts.tzinfo is None:
            _now_ts = _now_ts.tz_localize("UTC")
        # Use the chart's own time window if available, else fall back to df[time_col]
        _w_start = locals().get("t_start", locals().get("start_utc", locals().get("x_min", None)))
        _w_end = locals().get("t_end", locals().get("end_utc", locals().get("x_max", None)))
        if _w_start is not None and _w_end is not None:
            _ws = pd.Timestamp(_w_start)
            _we = pd.Timestamp(_w_end)
            if _ws.tzinfo is None:
                _ws = _ws.tz_localize("UTC")
            if _we.tzinfo is None:
                _we = _we.tz_localize("UTC")
            if _ws <= _now_ts <= _we:
                _span = (_we - _ws).total_seconds()
                if _span > 0:
                    _nx = pad_l + ((_now_ts - _ws).total_seconds() / _span) * (W - pad_l - pad_r)
                    # Find nearest sampled point on the curve for the current tide height
                    _nearest = min(samples, key=lambda pt: abs(pt[0] - _nx))
                    _ny = _nearest[1]
                    _nh = h_max - ((_ny - pad_t) / plot_h) * (h_max - h_min) if plot_h > 0 else 0.0
                    now_line_svg = (
                        f'<line x1="{_nx:.1f}" y1="{pad_t}" x2="{_nx:.1f}" y2="{pad_t + plot_h}" '
                        f'stroke="#d93025" stroke-width="2.5" stroke-dasharray="6,4"/>'
                        f'<circle cx="{_nx:.1f}" cy="{_ny:.1f}" r="5" fill="#d93025" stroke="#ffffff" stroke-width="1.5"/>'
                        f'<text x="{_nx:.1f}" y="{pad_t - 6}" text-anchor="middle" '
                        f'fill="#d93025" font-size="14" font-weight="700" font-family="Baloo Tamma 2, sans-serif">Now · {_nh:.1f} m</text>'
                    )
    except Exception:
        pass

    svg = (
        f'<div style="width:100%; overflow-x:auto;">'
        f'<svg viewBox="0 0 {W} {H}" style="width:100%; max-width:760px; height:auto; display:block;">'
        f'<defs>'
        f'<linearGradient id="tideGrad" x1="0" y1="0" x2="0" y2="1">'
        f'<stop offset="0%" stop-color="#4C9ED9" stop-opacity="0.82"/>'
        f'<stop offset="100%" stop-color="#4C9ED9" stop-opacity="0.06"/>'
        f'</linearGradient>'
        f'</defs>'
        f'<path d="{area_d}" fill="url(#tideGrad)"/>'
        f'<path d="{line_d}" fill="none" stroke="#2D7FBF" stroke-width="2"/>'
        f'<line x1="{pad_l}" y1="{pad_t + plot_h}" x2="{W - pad_r}" y2="{pad_t + plot_h}" stroke="#d0d7de" stroke-width="1"/>'
        f'{"".join(y_ticks_svg)}'
        f'{"".join(markers_svg)}'
        f'{now_line_svg}'
        f'</svg>'
        f'</div>'
        f'<div style="height: 24px;"></div>'
    )
    return svg

st.subheader("Today’s Tides")
tide_svg = build_tide_svg(tides_df, cfg["tide_zone"], pd.Timestamp.now(tz="UTC"))
if tide_svg:
    st.markdown(tide_svg, unsafe_allow_html=True)
else:
    st.info("Not enough tide data available for today.")
