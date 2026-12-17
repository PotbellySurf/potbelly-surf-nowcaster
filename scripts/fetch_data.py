import os
from datetime import datetime, timedelta, timezone
import pandas as pd
import requests
import copernicusmarine

# Project directories
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW_DIR = os.path.join(BASE_DIR, "data", "raw")
os.makedirs(RAW_DIR, exist_ok=True)

# Coordinates just offshore in the active ocean grid cell for each spot
SPOTS = {
    "Yzerfontein": {"lat": -33.34, "lon": 18.15},
    "Elandsbaai": {"lat": -32.31, "lon": 18.32},
    "Melkbosstrand": {"lat": -33.725, "lon": 18.41},
}

START_DATE = "2024-01-01"
today_utc = datetime.now(timezone.utc).date()
end_forecast_date = (today_utc + timedelta(days=9)).strftime("%Y-%m-%d")

print("1/2 Fetching Copernicus sea surface temperatures...")
sst_frames = []

for spot, coords in SPOTS.items():
    print(f"  -> Pulling Copernicus SST for {spot} ({coords['lat']}, {coords['lon']})...")
    df_sst = copernicusmarine.read_dataframe(
        dataset_id="cmems_mod_glo_phy-thetao_anfc_0.083deg_P1D-m",
        variables=["thetao"],
        minimum_longitude=coords["lon"] - 0.05,
        maximum_longitude=coords["lon"] + 0.05,
        minimum_latitude=coords["lat"] - 0.05,
        maximum_latitude=coords["lat"] + 0.05,
        start_datetime=f"{START_DATE}T00:00:00",
        end_datetime=f"{end_forecast_date}T23:59:59",
        minimum_depth=0.0,
        maximum_depth=1.0,
    ).reset_index()

    df_sst["date"] = pd.to_datetime(df_sst["time"]).dt.strftime("%Y-%m-%d")
    # Average across the small bounding box in case 2 adjacent pixels match
    daily_sst = (
        df_sst.groupby("date", as_index=False)["thetao"]
        .mean()
        .rename(columns={"thetao": "copernicus_temp_c"})
    )
    daily_sst["spot"] = spot
    sst_frames.append(daily_sst[["date", "spot", "copernicus_temp_c"]])

all_sst = pd.concat(sst_frames, ignore_index=True)
sst_out = os.path.join(RAW_DIR, "copernicus_sst.csv")
all_sst.to_csv(sst_out, index=False)
print(f"Saved {len(all_sst)} rows to {sst_out}\n")

print("2/2 Fetching Open-Meteo hourly wind history + recent days...")
wind_frames = []
archive_end = (today_utc - timedelta(days=6)).strftime("%Y-%m-%d")

for spot, coords in SPOTS.items():
    print(f"  -> Pulling hourly wind for {spot}...")
    # A. Historical ERA5 archive up to 6 days ago
    arch_url = "https://archive-api.open-meteo.com/v1/archive"
    arch_params = {
        "latitude": coords["lat"],
        "longitude": coords["lon"],
        "start_date": START_DATE,
        "end_date": archive_end,
        "hourly": "wind_speed_10m,wind_direction_10m",
        "timezone": "Africa/Johannesburg",
    }
    r_arch = requests.get(arch_url, params=arch_params, timeout=60)
    r_arch.raise_for_status()
    arch_json = r_arch.json()["hourly"]
    df_arch = pd.DataFrame({
        "datetime_local": arch_json["time"],
        "wind_speed_kmh": arch_json["wind_speed_10m"],
        "wind_dir_deg": arch_json["wind_direction_10m"],
    })

    # B. Recent past 7 days + forecast from standard Forecast API so today is covered
    fc_url = "https://api.open-meteo.com/v1/forecast"
    fc_params = {
        "latitude": coords["lat"],
        "longitude": coords["lon"],
        "past_days": 7,
        "forecast_days": 3,
        "hourly": "wind_speed_10m,wind_direction_10m",
        "timezone": "Africa/Johannesburg",
    }
    r_fc = requests.get(fc_url, params=fc_params, timeout=60)
    r_fc.raise_for_status()
    fc_json = r_fc.json()["hourly"]
    df_fc = pd.DataFrame({
        "datetime_local": fc_json["time"],
        "wind_speed_kmh": fc_json["wind_speed_10m"],
        "wind_dir_deg": fc_json["wind_direction_10m"],
    })

    df_wind = pd.concat([df_arch, df_fc], ignore_index=True)
    df_wind = df_wind.drop_duplicates(subset=["datetime_local"], keep="last")
    df_wind["spot"] = spot
    wind_frames.append(df_wind[["datetime_local", "spot", "wind_speed_kmh", "wind_dir_deg"]])

all_wind = pd.concat(wind_frames, ignore_index=True)
wind_out = os.path.join(RAW_DIR, "wind_hourly.csv")
all_wind.to_csv(wind_out, index=False)
print(f"Saved {len(all_wind)} rows to {wind_out}")
print("\nDone! Step 5 complete.")
