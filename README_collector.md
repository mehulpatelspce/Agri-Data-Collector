# Mehsana District Agricultural Data Collector

Collects 2+ years of agricultural data for **Mehsana District, North Gujarat** 
from Indian Government and Global APIs for LLM training.

## APIs Used

### 🌍 Global APIs (No API Key Required)
| API | Data | Coverage | Free |
|-----|------|----------|------|
| [Open-Meteo ERA5-Land](https://open-meteo.com/en/docs/historical-weather-api) | Weather, Soil temp, Soil moisture | 1950–present | ✅ |
| [NASA POWER AG](https://power.larc.nasa.gov/api/) | Solar radiation, Evapotranspiration, Soil wetness | 1984–present | ✅ |

### 🇮🇳 Indian Government APIs (Free API Key Required)
| API | Data | Portal |
|-----|------|--------|
| [AGMARKNET via data.gov.in](https://data.gov.in/catalog/current-daily-price-various-commodities-various-markets-mandi) | Daily mandi crop prices | [Register here](https://data.gov.in/user/register) |
| [Crop Production Gujarat](https://data.gov.in/catalog/area-production-and-yield-major-crops-gujarat-state) | Area, yield, production per crop | [Register here](https://data.gov.in/user/register) |

## Setup

```bash
pip install -r requirements.txt

# Set your data.gov.in API key
export DATAGOV_API_KEY="your_key_here"
```

## Usage

```bash
# Full collection 2023–2025 (all sources)
python mehsana_agri_collector.py --start 2023-01-01 --end 2025-12-31

# Only free global APIs (no key needed)
python mehsana_agri_collector.py --start 2023-01-01 --end 2025-12-31 --sources weather nasa

# Only weather data
python mehsana_agri_collector.py --sources weather

# Custom date range
python mehsana_agri_collector.py --start 2022-01-01 --end 2025-12-31 --sources all
```

## Output Files

| File | Source | Rows (est. 2yr) |
|------|--------|-----------------|
| `mehsana_weather_daily.csv` | Open-Meteo ERA5-Land | ~7,300 (10 talukas × 730 days) |
| `mehsana_nasa_power.csv` | NASA POWER AG | ~3,650 (5 talukas × 730 days) |
| `mehsana_mandi_prices.csv` | AGMARKNET (needs key) | ~10,000+ |
| `mehsana_crop_production.csv` | data.gov.in (needs key) | ~200+ |
| `mehsana_master_dataset.json` | All sources merged | 1 master file |

## Weather Variables Collected

**Open-Meteo ERA5-Land (per taluka, daily):**
- `temperature_2m_max/min/mean` — Air temperature at 2m (°C)
- `precipitation_sum` — Total daily precipitation (mm)
- `et0_fao_evapotranspiration` — Reference evapotranspiration (mm)
- `windspeed_10m_max` — Max wind speed (km/h)
- `relative_humidity_2m_max/min` — Humidity (%)
- `shortwave_radiation_sum` — Solar radiation (MJ/m²)
- `soil_temperature_0_to_7cm_mean` — Surface soil temp (°C)
- `soil_moisture_0_to_7cm_mean` — Surface soil moisture (m³/m³)

**NASA POWER AG Community (per taluka, daily):**
- `ALLSKY_SFC_SW_DWN` — Surface solar radiation (MJ/m²)
- `T2M / T2M_MAX / T2M_MIN` — Temperature (°C)
- `RH2M` — Relative humidity (%)
- `PRECTOTCORR` — Corrected precipitation (mm/day)
- `WS2M` — Wind speed at 2m (m/s)
- `GWETTOP` — Surface soil wetness (0–1 scale)
- `GWETROOT` — Root zone soil wetness
- `EVPTRNS` — Evapotranspiration (mm/day)

## Talukas Covered (with GPS coordinates)

| Taluka | Latitude | Longitude | Avg Rainfall (mm) |
|--------|----------|-----------|-------------------|
| Mehsana | 23.586 | 72.369 | 774 |
| Unjha | 23.800 | 72.370 | 741 |
| Visnagar | 23.700 | 72.550 | 662 |
| Kadi | 23.300 | 72.330 | 814 |
| Kheralu | 23.880 | 72.620 | 678 |
| Becharaji | 23.730 | 72.170 | 663 |
| Jotana | 23.500 | 72.550 | 746 |
| Vijapur | 23.560 | 72.750 | 808 |
| Satlasana | 23.970 | 72.650 | 752 |
| Vadnagar | 23.790 | 72.640 | 645 |
