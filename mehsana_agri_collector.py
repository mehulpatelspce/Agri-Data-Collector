"""
==============================================================================
Mehsana District - Agricultural Data Collector for LLM Training
==============================================================================
APIs Used:
  GLOBAL:
    1. Open-Meteo Historical Weather API  (free, no key)
       https://open-meteo.com/en/docs/historical-weather-api
    2. NASA POWER API  (free, no key)
       https://power.larc.nasa.gov/api/
    3. Open-Meteo Soil Moisture / ERA5-Land  (free, no key)
       https://open-meteo.com/en/docs/historical-weather-api

  INDIAN GOVERNMENT:
    4. data.gov.in - AGMARKNET Daily Mandi Prices  (free, needs API key)
       https://data.gov.in  → register → get API key
       Resource ID: 35985678-0d79-46b4-9ed6-6f13308a1d24
    5. data.gov.in - Area, Production & Yield of Major Crops Gujarat
       https://data.gov.in/catalog/area-production-and-yield-major-crops-gujarat-state

Usage:
  pip install requests pandas tqdm python-dotenv
  python mehsana_agri_collector.py --start 2023-01-01 --end 2025-12-31

Output Files:
  - mehsana_weather_daily.csv
  - mehsana_nasa_power.csv
  - mehsana_soil_moisture.csv
  - mehsana_mandi_prices.csv
  - mehsana_crop_production.csv
  - mehsana_master_dataset.json      (merged LLM training ready)
==============================================================================
"""

import requests
import pandas as pd
import json
import time
import os
import argparse
from datetime import datetime, timedelta
from pathlib import Path
import logging

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s"
)
log = logging.getLogger(__name__)

# ── Configuration ─────────────────────────────────────────────────────────────

MEHSANA_TALUKAS = {
    "Mehsana":   {"lat": 23.586, "lon": 72.369},
    "Unjha":     {"lat": 23.800, "lon": 72.370},
    "Visnagar":  {"lat": 23.700, "lon": 72.550},
    "Kadi":      {"lat": 23.300, "lon": 72.330},
    "Kheralu":   {"lat": 23.880, "lon": 72.620},
    "Becharaji": {"lat": 23.730, "lon": 72.170},
    "Jotana":    {"lat": 23.500, "lon": 72.550},
    "Vijapur":   {"lat": 23.560, "lon": 72.750},
    "Satlasana": {"lat": 23.970, "lon": 72.650},
    "Vadnagar":  {"lat": 23.790, "lon": 72.640},
}

DEFAULT_START = "2023-01-01"
DEFAULT_END   = "2025-12-31"
OUTPUT_DIR    = Path("./mehsana_agri_data")

# Set your data.gov.in API key here or as env variable DATAGOV_API_KEY
DATAGOV_API_KEY = "579b464db66ec23bdd000001cfa5687b3dcc430e45d7cee00f069a72" # os.environ.get("DATAGOV_API_KEY", "YOUR_DATA_GOV_IN_API_KEY")

# AGMARKNET resource IDs on data.gov.in
AGMARKNET_RESOURCE_ID = "35985678-0d79-46b4-9ed6-6f13308a1d24"
CROP_PRODUCTION_RESOURCE_ID = "3b01bcb8-0b14-4abf-b6f2-c1bfd384ba69"  # Gujarat crop data

MEHSANA_CROPS = [
    "Wheat", "Bajra", "Mustard", "Cumin", "Fennel",
    "Sesame", "Cotton", "Groundnut", "Potato", "Tomato"
]

# ── Utility ───────────────────────────────────────────────────────────────────

def ensure_output_dir():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

def save_csv(df: pd.DataFrame, filename: str):
    path = OUTPUT_DIR / filename
    df.to_csv(path, index=False)
    log.info(f"Saved {len(df)} rows → {path}")

def save_json(data: dict, filename: str):
    path = OUTPUT_DIR / filename
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False, default=str)
    log.info(f"Saved JSON → {path}")

def safe_get(url: str, params: dict = None, retries: int = 3, delay: float = 2.0):
    """GET with retry logic."""
    for attempt in range(1, retries + 1):
        try:
            r = requests.get(url, params=params, timeout=30)
            r.raise_for_status()
            return r.json()
        except Exception as e:
            log.warning(f"Attempt {attempt}/{retries} failed: {e}")
            if attempt < retries:
                time.sleep(delay * attempt)
    log.error(f"All retries exhausted for {url}")
    return None

# ── 1. Open-Meteo Historical Weather ─────────────────────────────────────────

def fetch_openmeteo_weather(start_date: str, end_date: str) -> pd.DataFrame:
    """
    Fetches daily weather from Open-Meteo ERA5-Land for all Mehsana talukas.
    No API key required. Free for non-commercial use.
    Docs: https://open-meteo.com/en/docs/historical-weather-api
    """
    log.info("=== Fetching Open-Meteo Historical Weather ===")
    base_url = "https://archive-api.open-meteo.com/v1/archive"
    all_rows = []

    daily_vars = ",".join([
        "temperature_2m_max",
        "temperature_2m_min",
        "temperature_2m_mean",
        "precipitation_sum",
        "rain_sum",
        "et0_fao_evapotranspiration",
        "windspeed_10m_max",
        "relative_humidity_2m_max",
        "relative_humidity_2m_min",
        "shortwave_radiation_sum",
        "soil_temperature_0_to_7cm_mean",   # ERA5-Land
        "soil_moisture_0_to_7cm_mean",       # ERA5-Land
    ])

    for taluka, coords in MEHSANA_TALUKAS.items():
        log.info(f"  Fetching weather for {taluka}...")
        params = {
            "latitude":  coords["lat"],
            "longitude": coords["lon"],
            "start_date": start_date,
            "end_date":   end_date,
            "daily":      daily_vars,
            "timezone":   "Asia/Kolkata",
            "models":     "era5_land",
        }
        data = safe_get(base_url, params=params)
        if not data or "daily" not in data:
            log.warning(f"  No data for {taluka}")
            continue

        daily = data["daily"]
        dates = daily.get("time", [])
        for i, date in enumerate(dates):
            row = {
                "date":     date,
                "district": "Mehsana",
                "taluka":   taluka,
                "latitude": coords["lat"],
                "longitude": coords["lon"],
                "source":   "Open-Meteo ERA5-Land",
            }
            for var in daily_vars.split(","):
                vals = daily.get(var, [])
                row[var] = vals[i] if i < len(vals) else None
            all_rows.append(row)
        time.sleep(0.5)  # rate limiting courtesy

    df = pd.DataFrame(all_rows)
    save_csv(df, "mehsana_weather_daily.csv")
    return df


# ── 2. NASA POWER API ────────────────────────────────────────────────────────

def fetch_nasa_power(start_date: str, end_date: str) -> pd.DataFrame:
    """
    NASA POWER (Prediction of Worldwide Energy Resources) API.
    Provides solar radiation, humidity, wind, precipitation for agriculture.
    No API key required. 
    Docs: https://power.larc.nasa.gov/api/
    """
    log.info("=== Fetching NASA POWER Data ===")
    base_url = "https://power.larc.nasa.gov/api/temporal/daily/point"
    all_rows = []

    nasa_params_str = ",".join([
        "ALLSKY_SFC_SW_DWN",    # Solar radiation (MJ/m²/day)
        "T2M",                   # Temperature at 2m (°C)
        "T2M_MAX",
        "T2M_MIN",
        "RH2M",                  # Relative humidity
        "PRECTOTCORR",           # Precipitation corrected (mm/day)
        "WS2M",                  # Wind speed at 2m
        "GWETTOP",               # Top soil wetness (0–1)
        "GWETROOT",              # Root zone soil wetness
        "EVPTRNS",               # Evapotranspiration
    ])

    # NASA date format: YYYYMMDD
    start_nasa = start_date.replace("-", "")
    end_nasa   = end_date.replace("-", "")

    # Fetch for district centroid and 2 representative talukas to save quota
    sample_points = {
        "Mehsana":   MEHSANA_TALUKAS["Mehsana"],
        "Unjha":     MEHSANA_TALUKAS["Unjha"],
        "Kadi":      MEHSANA_TALUKAS["Kadi"],
        "Vijapur":   MEHSANA_TALUKAS["Vijapur"],
        "Becharaji": MEHSANA_TALUKAS["Becharaji"],
    }

    for taluka, coords in sample_points.items():
        log.info(f"  Fetching NASA POWER for {taluka}...")
        params = {
            "parameters": nasa_params_str,
            "community":  "AG",                     # Agriculture community
            "longitude":  coords["lon"],
            "latitude":   coords["lat"],
            "start":      start_nasa,
            "end":        end_nasa,
            "format":     "JSON",
        }
        data = safe_get(base_url, params=params)
        if not data:
            continue
        try:
            properties = data["properties"]["parameter"]
            dates = list(properties["T2M"].keys())
            for date_str in dates:
                row = {
                    "date":     f"{date_str[:4]}-{date_str[4:6]}-{date_str[6:]}",
                    "district": "Mehsana",
                    "taluka":   taluka,
                    "latitude": coords["lat"],
                    "longitude": coords["lon"],
                    "source":   "NASA POWER AG Community",
                }
                for param in nasa_params_str.split(","):
                    row[param] = properties.get(param, {}).get(date_str, None)
                all_rows.append(row)
        except (KeyError, TypeError) as e:
            log.warning(f"  Parse error for {taluka}: {e}")
        time.sleep(1.0)  # NASA POWER rate limit respect

    df = pd.DataFrame(all_rows)
    save_csv(df, "mehsana_nasa_power.csv")
    return df


# ── 3. data.gov.in — AGMARKNET Mandi Prices ──────────────────────────────────

def fetch_mandi_prices(start_date: str, end_date: str) -> pd.DataFrame:
    """
    Fetches daily mandi (wholesale market) crop prices from AGMARKNET via data.gov.in.
    Requires API key: https://data.gov.in → Register → Get API key (free).
    Resource ID: 35985678-0d79-46b4-9ed6-6f13308a1d24
    Filters: State=Gujarat, District=Mehsana (and Unjha APMC specifically)
    """
    log.info("=== Fetching AGMARKNET Mandi Prices (data.gov.in) ===")

    if DATAGOV_API_KEY == "579b464db66ec23bdd000001cfa5687b3dcc430e45d7cee00f069a72":
        log.warning("  DATAGOV_API_KEY not set. Returning empty DataFrame.")
        log.warning("  Set env var DATAGOV_API_KEY or edit the script.")
        return pd.DataFrame()

    base_url = "https://api.data.gov.in/resource/35985678-0d79-46b4-9ed6-6f13308a1d24"
    all_rows = []
    offset = 0
    limit  = 1000

    # Parse date range to generate monthly filters
    start_dt = datetime.strptime(start_date, "%Y-%m-%d")
    end_dt   = datetime.strptime(end_date, "%Y-%m-%d")

    for crop in MEHSANA_CROPS:
        log.info(f"  Fetching mandi prices for {crop}...")
        offset = 0
        while True:
            params = {
                "api-key":  "579b464db66ec23bdd000001cfa5687b3dcc430e45d7cee00f069a72",
                "format":   "json",
                "limit":    limit,
                "offset":   offset,
                "filters[State]":     "Gujarat",
                "filters[District]":  "Mehsana",
                "filters[Commodity]": crop,
            }
            data = safe_get(base_url, params=params)
            if not data:
                break
            records = data.get("records", [])
            if not records:
                break
            for rec in records:
                # Filter by date range
                try:
                    arr_date = datetime.strptime(rec.get("Arrival_Date", "01/01/2000"), "%d/%m/%Y")
                    if start_dt <= arr_date <= end_dt:
                        all_rows.append({
                            "date":       arr_date.strftime("%Y-%m-%d"),
                            "district":   rec.get("District", ""),
                            "market":     rec.get("Market", ""),
                            "commodity":  rec.get("Commodity", ""),
                            "variety":    rec.get("Variety", ""),
                            "grade":      rec.get("Grade", ""),
                            "min_price":  rec.get("Min_x0020_Price", None),
                            "max_price":  rec.get("Max_x0020_Price", None),
                            "modal_price": rec.get("Modal_x0020_Price", None),
                            "source":     "AGMARKNET via data.gov.in",
                        })
                except ValueError:
                    continue
            if len(records) < limit:
                break
            offset += limit
            time.sleep(0.3)

    df = pd.DataFrame(all_rows)
    if not df.empty:
        df = df.sort_values("date").reset_index(drop=True)
    save_csv(df, "mehsana_mandi_prices.csv")
    return df


# ── 4. data.gov.in — Crop Production (Gujarat) ───────────────────────────────

def fetch_crop_production() -> pd.DataFrame:
    """
    District-wise Area, Production & Yield of Major Crops in Gujarat.
    Source: data.gov.in — Directorate of Economics & Statistics, Gujarat.
    Filters to Mehsana district.
    """
    log.info("=== Fetching Crop Production Data (data.gov.in) ===")

    if DATAGOV_API_KEY == "579b464db66ec23bdd000001cfa5687b3dcc430e45d7cee00f069a72":
        log.warning("  DATAGOV_API_KEY not set. Returning empty DataFrame.")
        return pd.DataFrame()

    # Multiple possible resource IDs for Gujarat crop data
    resource_ids = [
        "3b01bcb8-0b14-4abf-b6f2-c1bfd384ba69",   # Area & Production Major Crops Gujarat
        "9ef84268-d588-465a-a308-a864a43d0070",   # Alternative dataset
    ]
    all_rows = []

    for res_id in resource_ids:
        log.info(f"  Trying resource ID: {res_id}")
        base_url = f"https://api.data.gov.in/resource/{res_id}"
        params = {
            "api-key": "579b464db66ec23bdd000001cfa5687b3dcc430e45d7cee00f069a72",
            "format":  "json",
            "limit":   1000,
            "filters[District]": "Mehsana",
        }
        data = safe_get(base_url, params=params)
        if data and data.get("records"):
            for rec in data["records"]:
                all_rows.append({**rec, "source": f"data.gov.in resource {res_id}"})
            log.info(f"  Got {len(data['records'])} records")
            break
        time.sleep(1.0)

    df = pd.DataFrame(all_rows)
    save_csv(df, "mehsana_crop_production.csv")
    return df


# ── 5. Merge & Build Master LLM Dataset ──────────────────────────────────────

def build_master_dataset(
    weather_df: pd.DataFrame,
    nasa_df: pd.DataFrame,
    mandi_df: pd.DataFrame,
    crop_df: pd.DataFrame,
    start_date: str,
    end_date: str,
) -> dict:
    """
    Merges all sources into a structured JSON document suitable for LLM training.
    Schema is designed for context-rich text generation / RAG indexing.
    """
    log.info("=== Building Master LLM Training Dataset ===")

    master = {
        "metadata": {
            "dataset_name":  "Mehsana District Agricultural Dataset (Multi-API)",
            "version":       "2.0",
            "purpose":       "LLM Training - Structured Agricultural Data",
            "district":      "Mehsana (Mahesana)",
            "state":         "Gujarat",
            "region":        "North Gujarat",
            "country":       "India",
            "geo_centroid":  {"latitude": 23.67, "longitude": 72.50},
            "date_range":    {"start": start_date, "end": end_date},
            "created_at":    datetime.now().isoformat(),
            "data_sources":  {
                "global": [
                    {
                        "name":        "Open-Meteo Historical Weather API (ERA5-Land)",
                        "url":         "https://archive-api.open-meteo.com/v1/archive",
                        "api_key":     "None required",
                        "license":     "CC BY 4.0",
                        "variables":   [
                            "temperature_2m_max", "temperature_2m_min", "temperature_2m_mean",
                            "precipitation_sum", "rain_sum", "et0_fao_evapotranspiration",
                            "windspeed_10m_max", "relative_humidity_2m_max",
                            "relative_humidity_2m_min", "shortwave_radiation_sum",
                            "soil_temperature_0_to_7cm_mean", "soil_moisture_0_to_7cm_mean",
                        ],
                        "resolution":  "0.1° (~9 km), daily",
                        "coverage":    "1950–present",
                    },
                    {
                        "name":        "NASA POWER Agricultural Community API",
                        "url":         "https://power.larc.nasa.gov/api/temporal/daily/point",
                        "api_key":     "None required",
                        "license":     "Open / NASA",
                        "variables":   [
                            "ALLSKY_SFC_SW_DWN", "T2M", "T2M_MAX", "T2M_MIN",
                            "RH2M", "PRECTOTCORR", "WS2M", "GWETTOP", "GWETROOT", "EVPTRNS"
                        ],
                        "resolution":  "0.5° (~55 km), daily",
                        "coverage":    "1984–present",
                    },
                ],
                "indian_government": [
                    {
                        "name":        "AGMARKNET Daily Mandi Prices",
                        "url":         "https://api.data.gov.in/resource/35985678-0d79-46b4-9ed6-6f13308a1d24",
                        "portal":      "https://data.gov.in",
                        "api_key":     "Required — register free at data.gov.in",
                        "resource_id": "35985678-0d79-46b4-9ed6-6f13308a1d24",
                        "variables":   ["commodity", "market", "min_price", "max_price", "modal_price"],
                        "resolution":  "Daily, per commodity per mandi",
                        "coverage":    "2016–present",
                        "note":        "Set env var DATAGOV_API_KEY",
                    },
                    {
                        "name":        "Area, Production & Yield of Major Crops — Gujarat",
                        "url":         "https://api.data.gov.in/resource/3b01bcb8-0b14-4abf-b6f2-c1bfd384ba69",
                        "portal":      "https://data.gov.in",
                        "api_key":     "Required — register free at data.gov.in",
                        "resource_id": "3b01bcb8-0b14-4abf-b6f2-c1bfd384ba69",
                        "variables":   ["crop", "season", "area_ha", "production_tonnes", "yield_kg_per_ha"],
                        "resolution":  "Annual, district-wise",
                        "coverage":    "1997–present",
                    },
                ],
            },
        },
        "talukas": {
            taluka: {
                "latitude":  coords["lat"],
                "longitude": coords["lon"],
                "avg_rainfall_mm": {
                    "Mehsana": 774, "Unjha": 741, "Visnagar": 662, "Kadi": 814,
                    "Kheralu": 678, "Becharaji": 663, "Jotana": 746, "Vijapur": 808,
                    "Satlasana": 752, "Vadnagar": 645,
                }[taluka],
            }
            for taluka, coords in MEHSANA_TALUKAS.items()
        },
        "weather_summary": {},
        "mandi_summary":   {},
        "crop_production": [],
    }

    # Weather summary per taluka
    if not weather_df.empty:
        for taluka, grp in weather_df.groupby("taluka"):
            grp["date"] = pd.to_datetime(grp["date"])
            master["weather_summary"][taluka] = {
                "record_count":         len(grp),
                "date_range":           {"start": str(grp["date"].min().date()), "end": str(grp["date"].max().date())},
                "avg_temp_max_c":       round(grp["temperature_2m_max"].mean(), 2) if "temperature_2m_max" in grp else None,
                "avg_temp_min_c":       round(grp["temperature_2m_min"].mean(), 2) if "temperature_2m_min" in grp else None,
                "total_precip_mm":      round(grp["precipitation_sum"].sum(), 1) if "precipitation_sum" in grp else None,
                "avg_humidity_max_pct": round(grp["relative_humidity_2m_max"].mean(), 1) if "relative_humidity_2m_max" in grp else None,
                "avg_soil_moisture":    round(grp["soil_moisture_0_to_7cm_mean"].mean(), 4) if "soil_moisture_0_to_7cm_mean" in grp else None,
            }

    # Mandi price summary per crop
    if not mandi_df.empty:
        for crop, grp in mandi_df.groupby("commodity"):
            master["mandi_summary"][crop] = {
                "record_count":    len(grp),
                "avg_modal_price": round(grp["modal_price"].astype(float).mean(), 2),
                "min_price":       grp["min_price"].astype(float).min(),
                "max_price":       grp["max_price"].astype(float).max(),
                "unit":            "INR per Quintal",
                "markets":         grp["market"].unique().tolist(),
            }

    # Crop production records
    if not crop_df.empty:
        master["crop_production"] = crop_df.to_dict(orient="records")

    save_json(master, "mehsana_master_dataset.json")
    return master


# ── CLI Entry Point ──────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="Collect Mehsana agricultural data for LLM training"
    )
    parser.add_argument("--start", default=DEFAULT_START, help="Start date YYYY-MM-DD")
    parser.add_argument("--end",   default=DEFAULT_END,   help="End date YYYY-MM-DD")
    parser.add_argument(
        "--sources",
        nargs="+",
        default=["weather", "nasa", "mandi", "crop"],
        choices=["weather", "nasa", "mandi", "crop", "all"],
        help="Which data sources to fetch"
    )
    args = parser.parse_args()

    if "all" in args.sources:
        args.sources = ["weather", "nasa", "mandi", "crop"]

    ensure_output_dir()
    log.info(f"Starting data collection: {args.start} → {args.end}")
    log.info(f"Sources: {args.sources}")
    log.info(f"Output: {OUTPUT_DIR.resolve()}")

    weather_df = pd.DataFrame()
    nasa_df    = pd.DataFrame()
    mandi_df   = pd.DataFrame()
    crop_df    = pd.DataFrame()

    if "weather" in args.sources:
        weather_df = fetch_openmeteo_weather(args.start, args.end)

    if "nasa" in args.sources:
        nasa_df = fetch_nasa_power(args.start, args.end)

    if "mandi" in args.sources:
        mandi_df = fetch_mandi_prices(args.start, args.end)

    if "crop" in args.sources:
        crop_df = fetch_crop_production()

    master = build_master_dataset(weather_df, nasa_df, mandi_df, crop_df, args.start, args.end)

    log.info("=" * 60)
    log.info("Collection complete! Output files in: " + str(OUTPUT_DIR.resolve()))
    log.info("  mehsana_weather_daily.csv      — Open-Meteo ERA5-Land")
    log.info("  mehsana_nasa_power.csv         — NASA POWER AG")
    log.info("  mehsana_mandi_prices.csv       — AGMARKNET (needs API key)")
    log.info("  mehsana_crop_production.csv    — data.gov.in (needs API key)")
    log.info("  mehsana_master_dataset.json    — Merged LLM training file")
    log.info("=" * 60)


if __name__ == "__main__":
    main()
