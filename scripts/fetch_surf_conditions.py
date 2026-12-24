import json
import os
import time
from datetime import datetime, timedelta, timezone
import pandas as pd
import requests

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW_DIR = os.path.join(BASE_DIR, "data", "raw")
CONFIG_PATH = os.path.join(BASE_DIR, "data", "spots_config.json")
os.makedirs(RAW_DIR, exist_ok=True)

TIDE_ZONES = {
    "west_coast": {"lat": -33.03, "lon": 17.94},      # Saldanha Bay reference
    "cape_false_bay": {"lat": -33.91, "lon": 18.43},  # Cape Town reference
}

SESSION = requests.Session()
SESSION.headers.update({"User-Agent": "PotbellySurfNowcaster/1.0"})

def get_json_with_retry(url, retries=3, timeout=45):
    for attempt in range(1, retries + 1):
        try:
            r = SESSION.get(url, timeout=timeout)
            r.raise_for_status()
            return r.json()
        except Exception as e:
            print(f"Attempt {attempt}/{retries} failed: {e}")
            if attempt < retries:
                time.sleep(attempt * 4)
    return None

def fetch_stormglass_tides():
    api_key = os.environ.get("STORMGLASS_API_KEY", "").strip()
    if not api_key or api_key == "paste_your_stormglass_key_here":
        print("STORMGLASS_API_KEY not set — skipping tide fetch.")
        return

    now = datetime.now(timezone.utc)
    start = int(now.timestamp())
    end = int((now + timedelta(days=7)).timestamp())
    rows = []

    for zone, coords in TIDE_ZONES.items():
        url = "https://api.stormglass.io/v2/tide/extremes/point"
        params = {"lat": coords["lat"], "lng": coords["lon"], "start": start, "end": end}
        headers = {"Authorization": api_key}
        try:
            r = SESSION.get(url, params=params, headers=headers, timeout=30)
            if r.status_code != 200:
                print(f"Stormglass error for {zone}: {r.status_code} {r.text}")
                continue
            for item in r.json().get("data", []):
                rows.append({
                    "tide_zone": zone,
                    "time_utc": item["time"],
                    "type": item["type"],
                    "height_m": item["height"],
                })
        except Exception as e:
            print(f"Stormglass request failed for {zone}: {e}")

    if rows:
        out = pd.DataFrame(rows)
        out.to_csv(os.path.join(RAW_DIR, "tides_extremes.csv"), index=False)
        print(f"Saved {len(out)} tide extremes to data/raw/tides_extremes.csv")

def fetch_marine_and_weather():
    with open(CONFIG_PATH, "r") as f:
        spots = json.load(f)

    all_rows = []
    for name, cfg in spots.items():
        lat, lon = cfg["lat"], cfg["lon"]
        m_url = (
            f"https://marine-api.open-meteo.com/v1/marine?latitude={lat}&longitude={lon}"
            "&hourly=wave_height,wave_direction,wave_period,"
            "swell_wave_height,swell_wave_direction,swell_wave_period,"
            "wind_wave_height,wind_wave_direction,wind_wave_period"
            "&timezone=Africa%2FJohannesburg&forecast_days=7"
        )
        w_url = (
            f"https://api.open-meteo.com/v1/forecast?latitude={lat}&longitude={lon}"
            "&hourly=wind_speed_10m,wind_direction_10m,wind_gusts_10m,uv_index,temperature_2m"
            "&timezone=Africa%2FJohannesburg&forecast_days=7"
        )

        m_json = get_json_with_retry(m_url)
        w_json = get_json_with_retry(w_url)

        if not m_json or not w_json:
            print(f"Skipping {name} — Open-Meteo timed out.")
            continue

        m_data = m_json.get("hourly", {})
        w_data = w_json.get("hourly", {})
        times = m_data.get("time", [])

        for i, ts in enumerate(times):
            hs = (m_data.get("wave_height") or [None]*len(times))[i] or 0.0
            tp = (m_data.get("wave_period") or [None]*len(times))[i] or 0.0
            energy_kw_m = round(0.49 * (hs ** 2) * tp, 1)
            all_rows.append({
                "spot": name,
                "time_local": ts,
                "wave_height_m": hs,
                "wave_direction": (m_data.get("wave_direction") or [None]*len(times))[i],
                "wave_period_s": tp,
                "swell_height_m": (m_data.get("swell_wave_height") or [None]*len(times))[i],
                "swell_direction": (m_data.get("swell_wave_direction") or [None]*len(times))[i],
                "swell_period_s": (m_data.get("swell_wave_period") or [None]*len(times))[i],
                "wave_power_kw_m": energy_kw_m,
                "wind_speed_kmh": (w_data.get("wind_speed_10m") or [None]*len(times))[i],
                "wind_direction": (w_data.get("wind_direction_10m") or [None]*len(times))[i],
                "wind_gusts_kmh": (w_data.get("wind_gusts_10m") or [None]*len(times))[i],
                "uv_index": (w_data.get("uv_index") or [None]*len(times))[i],
                "air_temp_c": (w_data.get("temperature_2m") or [None]*len(times))[i],
            })
        time.sleep(1.0)

    if all_rows:
        df = pd.DataFrame(all_rows)
        df.to_csv(os.path.join(RAW_DIR, "surf_forecast.csv"), index=False)
        print(f"Saved {len(df)} hourly rows to data/raw/surf_forecast.csv")
    else:
        print("No new surf forecast rows fetched — keeping existing data/raw/surf_forecast.csv")

if __name__ == "__main__":
    fetch_stormglass_tides()
    fetch_marine_and_weather()
