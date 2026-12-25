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


def calc_wave_energy_kj(height_m, period_s):
    if pd.isna(height_m) or pd.isna(period_s):
        return 0.0
    return 0.78 * (float(height_m) ** 2) * (float(period_s) ** 2)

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
    if "off" in low:
        return "Off"
    if "on" in low:
        return "On"
    if "cross" in low:
        return "Cross"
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
w_type = short_wind_type(w_type, cur.get("wind_speed_kmh"))
cur_wind_dir = deg_to_compass(cur.get("wind_direction"))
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
c3.metric("Wind", f"{cur['wind_speed_kmh']:.0f} km/h", f"{cur_wind_dir}")
c4.metric("Water temp", wt_display, wt_sub)
c5.metric("Air temp", f"{cur['air_temp_c']:.1f} °C", f"UV {cur['uv_index']:.1f}")

st.info(f"**Tide ({cfg['tide_zone'].replace('_', ' ').title()}):** {tide_txt}  •  **Energy:** {calc_wave_energy_kj(cur['wave_height_m'], cur['wave_period_s']):.0f} kJ")

# === SIMPLIFIED FORECAST (NEXT 2 DAYS: 3-HOURLY; DAY 2+: AM & PM WINDOWS) ===
st.subheader("Forecast")

two_days_out = (now_local + pd.Timedelta(days=2)).normalize()
rows_html = []

def build_row_html(time_lbl, st_r, size_lbl, swell_lbl, pwr_lbl, w_spd, w_deg, wt_short):
    badge = wind_badge_svg(w_spd, w_deg)
    return f"""
    <tr style="border-bottom:1px solid #e6e9ef;">
      <td style="padding:8px 6px; white-space:nowrap;">{time_lbl}</td>
      <td style="padding:8px 6px; white-space:nowrap;">{st_r:.1f} ★</td>
      <td style="padding:8px 6px;">{size_lbl}</td>
      <td style="padding:8px 6px; white-space:nowrap;">{swell_lbl}</td>
      <td style="padding:8px 6px; white-space:nowrap;">{pwr_lbl}</td>
      <td style="padding:4px 6px; white-space:nowrap;">{badge}<span style="margin-left:6px; font-size:13px;">{wt_short}</span></td>
    </tr>
    """

# 1. Next 2 days: 06:00, 09:00, 12:00, 15:00, 18:00 slots
fc_near = sdf[(sdf["dt_local"] >= now_local - pd.Timedelta(hours=1)) & (sdf["dt_local"] < two_days_out)].copy()
fc_near = fc_near[fc_near["dt_local"].dt.hour.isin([6, 9, 12, 15, 18])]
for _, r in fc_near.iterrows():
    st_r, wt_dir = score_conditions(r, cfg)
    wt_short = short_wind_type(wt_dir, r.get("wind_speed_kmh"))
    rows_html.append(build_row_html(
        r["dt_local"].strftime("%a %d %b %H:%M"),
        st_r,
        body_scale_label(float(r["wave_height_m"]), float(r["wave_period_s"]), cfg.get("size_multiplier", 1.0)),
        f"{r['wave_height_m']:.1f}m @ {r['wave_period_s']:.0f}s",
        f"{calc_wave_energy_kj(r['wave_height_m'], r['wave_period_s']):.0f} kJ",
        r.get("wind_speed_kmh"),
        r.get("wind_direction"),
        wt_short,
    ))

# 2. Day 2 onwards: AM (06:00-11:00) & PM (12:00-18:00) windows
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
    rows_html.append(build_row_html(
        f"{d.strftime('%a %d %b')} {win}",
        st_r,
        body_scale_label(float(mid_row["wave_height_m"]), float(mid_row["wave_period_s"]), cfg.get("size_multiplier", 1.0)),
        f"{mid_row['wave_height_m']:.1f}m @ {mid_row['wave_period_s']:.0f}s",
        f"{calc_wave_energy_kj(mid_row['wave_height_m'], mid_row['wave_period_s']):.0f} kJ",
        mid_row.get("wind_speed_kmh"),
        mid_row.get("wind_direction"),
        wt_short,
    ))

if rows_html:
    table_html = f"""
    <div style="overflow-x:auto;">
      <table style="width:100%; border-collapse:collapse; font-size:14px;">
        <thead>
          <tr style="border-bottom:2px solid #111111; text-align:left;">
            <th style="padding:8px 6px;">Time</th>
            <th style="padding:8px 6px;">Stars</th>
            <th style="padding:8px 6px;">Size</th>
            <th style="padding:8px 6px;">Swell</th>
            <th style="padding:8px 6px;">Energy</th>
            <th style="padding:8px 6px;">Wind (kph)</th>
          </tr>
        </thead>
        <tbody>
          {''.join(rows_html)}
        </tbody>
      </table>
    </div>
    """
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
    df["h"] = pd.to_numeric(df[height_col], errors="coerce")
    df = df.dropna(subset=["dt_utc", "h"]).sort_values("dt_utc")

    t_start = now_utc
    t_end = now_utc + pd.Timedelta(hours=24)

    # Keep one extreme before start and one after end for smooth edge curves
    before = df[df["dt_utc"] <= t_start].tail(1)
    during = df[(df["dt_utc"] > t_start) & (df["dt_utc"] <= t_end)]
    after = df[df["dt_utc"] > t_end].head(1)
    pts_df = pd.concat([before, during, after]).drop_duplicates(subset=["dt_utc"]).sort_values("dt_utc")
    if len(pts_df) < 2 or during.empty:
        return None

    # Fixed 24h vertical axis scaling (relative to actual min/max drop/rise)
    h_min = float(pts_df["h"].min())
    h_max = float(pts_df["h"].max())
    if h_max - h_min < 0.2:
        h_min -= 0.2
        h_max += 0.2

    W, H = 760, 260
    pad_l, pad_r, pad_t, pad_b = 58, 28, 72, 20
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
            f'<text x="{pad_l - 10}" y="{yy + 4:.1f}" text-anchor="end" fill="#111111" font-size="12" font-family="Baloo Tamma 2, sans-serif">{hv:.1f} m</text>'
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
            f'<text x="{xx:.1f}" y="26" text-anchor="middle" fill="{color}" font-size="14" font-weight="700" font-family="Baloo Tamma 2, sans-serif">{time_lbl}</text>'
            f'<text x="{xx:.1f}" y="46" text-anchor="middle" fill="#111111" font-size="13" font-weight="600" font-family="Baloo Tamma 2, sans-serif">{hv:.1f} m</text>'
            f'{arrow}'
        )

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
        f'</svg>'
        f'</div>'
    )
    return svg

st.subheader("Tide (Next 24 Hours)")
tide_svg = build_tide_svg(tides_df, cfg["tide_zone"], pd.Timestamp.now(tz="UTC"))
if tide_svg:
    st.markdown(tide_svg, unsafe_allow_html=True)
else:
    st.info("Not enough tide data available for the next 24 hours.")
