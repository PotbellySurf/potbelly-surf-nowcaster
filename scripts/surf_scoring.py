import math
import pandas as pd

def angle_diff(a, b):
    """Smallest angular difference between two compass bearings (0-180)."""
    d = abs(a - b) % 360
    return d if d <= 180 else 360 - d

def in_bearing_range(deg, rng):
    """Check if deg is inside [start, end] compass range (handles wrap-around like [330, 60])."""
    if deg is None or pd.isna(deg):
        return False, 90
    start, end = rng[0] % 360, rng[1] % 360
    d = deg % 360
    if start <= end:
        inside = start <= d <= end
    else:
        inside = d >= start or d <= end
    if inside:
        return True, 0
    dist = min(angle_diff(d, start), angle_diff(d, end))
    return False, dist

def body_scale_label(wave_height_m, period_s, size_multiplier=1.0):
    """Convert offshore wave height + period into surf-zone body-scale label."""
    period_boost = 1.0 + max(0.0, (period_s - 10.0) * 0.04)
    face_m = wave_height_m * size_multiplier * period_boost
    if face_m < 0.35:
        return "Flat / Ankle"
    elif face_m < 0.65:
        return "Knee–Shin"
    elif face_m < 1.05:
        return "Waist"
    elif face_m < 1.45:
        return "Chest"
    elif face_m < 1.90:
        return "Head-High"
    elif face_m < 2.50:
        return "Overhead"
    elif face_m < 3.20:
        return "1.5× Overhead"
    else:
        return "Double Overhead+"

def wind_type_label(wind_deg, best_wind_range):
    inside, dist = in_bearing_range(wind_deg, best_wind_range)
    if inside:
        return "Offshore"
    elif dist <= 35:
        return "Cross-offshore"
    elif dist <= 80:
        return "Cross-shore"
    else:
        return "Onshore"

def wetsuit_rec(temp_c):
    if temp_c is None or pd.isna(temp_c):
        return "Check water temp"
    if temp_c < 12.5:
        return "4/3 + boots & hood"
    elif temp_c < 15.5:
        return "4/3 wetsuit"
    elif temp_c < 18.0:
        return "3/2 wetsuit"
    else:
        return "3/2 or springsuit"

def next_tide_summary(tides_df, zone, now_utc):
    """Return string like 'Rising • High in 2h 15m (1.6m)'."""
    if tides_df is None or tides_df.empty:
        return "Tide data pending"
    zt = tides_df[tides_df["tide_zone"] == zone].copy()
    if zt.empty:
        return "Tide data pending"
    zt["time_dt"] = pd.to_datetime(zt["time_utc"], utc=True)
    future = zt[zt["time_dt"] > now_utc].sort_values("time_dt")
    if future.empty:
        return "Tide data pending"
    nxt = future.iloc[0]
    mins = int((nxt["time_dt"] - now_utc).total_seconds() // 60)
    hrs, rem = divmod(mins, 60)
    t_type = nxt["type"].capitalize()
    state = "Rising" if nxt["type"].lower() == "high" else "Dropping"
    return f"{state} • {t_type} in {hrs}h {rem:02d}m ({nxt['height_m']:.1f}m)"

def score_conditions(row, cfg, tide_match=0.7):
    """Compute transparent 0.0–5.0 star rating + reason tag."""
    hs = float(row.get("wave_height_m") or 0.0)
    tp = float(row.get("wave_period_s") or 0.0)
    s_dir = row.get("swell_direction") or row.get("wave_direction")
    w_spd = float(row.get("wind_speed_kmh") or 0.0)
    w_dir = row.get("wind_direction")

    # 1. Swell score (size + angle)
    min_s = cfg["min_surfable_m"]
    ideal_lo, ideal_hi = cfg["ideal_swell_m"]
    if hs < min_s:
        size_score = max(0.0, hs / min_s * 0.4)
    elif ideal_lo <= hs <= ideal_hi:
        size_score = 1.0
    elif hs < ideal_lo:
        size_score = 0.5 + 0.5 * (hs - min_s) / max(0.1, ideal_lo - min_s)
    else:
        size_score = max(0.3, 1.0 - (hs - ideal_hi) * 0.25)

    _, s_dist = in_bearing_range(s_dir, cfg["best_swell_deg"])
    s_ang_score = max(0.2, 1.0 - s_dist / 90.0)
    swell_score = 0.6 * size_score + 0.4 * s_ang_score

    # 2. Wind score
    w_type = wind_type_label(w_dir, cfg["best_wind_deg"])
    if w_spd < 6.0:
        wind_score = 1.0  # Glassy
    elif w_type == "Offshore":
        wind_score = 1.0 if w_spd <= 30 else max(0.4, 1.0 - (w_spd - 30) / 30.0)
    elif w_type == "Cross-offshore":
        wind_score = 0.85 if w_spd <= 20 else max(0.3, 0.85 - (w_spd - 20) / 35.0)
    elif w_type == "Cross-shore":
        wind_score = max(0.2, 0.7 - w_spd / 40.0)
    else:  # Onshore
        wind_score = max(0.05, 0.5 - w_spd / 28.0)

    # 3. Period / Energy score
    min_p = cfg["min_good_period_s"]
    period_score = min(1.0, max(0.2, tp / (min_p + 3.0)))

    # Weighted blend
    total = (0.35 * swell_score) + (0.35 * wind_score) + (0.15 * tide_match) + (0.15 * period_score)
    stars = round(total * 5.0, 1)

    # Compute spot-specific wave energy (kJ) with exposure factor
    off_e = 1.96 * (hs ** 2) * (tp ** 2)
    _, e_dist = in_bearing_range(s_dir, cfg["best_swell_deg"])
    exposure = max(0.2, math.cos(math.radians(e_dist)))
    wave_e = off_e * exposure
    min_e = cfg.get("min_energy_kj", 100.0)

    # Hard floors & caps for un-surfable conditions
    if hs < min_s or wave_e < min_e:
        return 0.0, w_type
    elif w_type == "Onshore" and w_spd > 25:
        stars = min(stars, 1.0)

    return max(0.0, min(5.0, stars)), w_type
