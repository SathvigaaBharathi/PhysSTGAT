"""Generate seeded synthetic well-depth series for the Mangalagiri experiment.
"""

import os
import numpy as np
import pandas as pd
import rasterio
from pyproj import Transformer

# Mangalagiri Study Region Monitoring Well Stations (CGWB / AP Ground Water Dept Network)
# Locations correspond to actual mandal villages, alluvium zones, and pediplains
STATIONS = [
    {"well_id": "AP_GUN_MGL_01", "name": "Mangalagiri Town",     "lat": 16.4350, "lon": 80.5630, "base_depth": 7.85, "aquifer": "Weathered Granite/Gneiss"},
    {"well_id": "AP_GUN_TDP_02", "name": "Tadepalle Old Town",   "lat": 16.4815, "lon": 80.6012, "base_depth": 4.60, "aquifer": "Krishna Alluvium"},
    {"well_id": "AP_GUN_CKK_03", "name": "Chinakakani",          "lat": 16.4082, "lon": 80.5481, "base_depth": 9.40, "aquifer": "Pediplain/Fractured Rock"},
    {"well_id": "AP_GUN_NWL_04", "name": "Nowlur",               "lat": 16.4420, "lon": 80.5280, "base_depth": 8.70, "aquifer": "Black Cotton Soil/Granite"},
    {"well_id": "AP_GUN_YRB_05", "name": "Yerrabalem",           "lat": 16.4730, "lon": 80.5450, "base_depth": 6.80, "aquifer": "Piezometer - Semi-Confined"},
    {"well_id": "AP_GUN_PNM_06", "name": "Penumaka",             "lat": 16.4950, "lon": 80.5690, "base_depth": 4.15, "aquifer": "Active Krishna Floodplain"},
    {"well_id": "AP_GUN_KZA_07", "name": "Kaza Tollgate",        "lat": 16.3812, "lon": 80.5391, "base_depth": 11.20, "aquifer": "Fractured Basement"},
    {"well_id": "AP_GUN_ATM_08", "name": "Atmakur",              "lat": 16.4160, "lon": 80.5790, "base_depth": 7.30, "aquifer": "Weathered Zone"},
    {"well_id": "AP_GUN_NDM_09", "name": "Nidamarru",            "lat": 16.4490, "lon": 80.4980, "base_depth": 9.10, "aquifer": "Amaravati Core/Alluvium"},
    {"well_id": "AP_GUN_KRG_10", "name": "Kuragallu",            "lat": 16.4770, "lon": 80.5180, "base_depth": 7.10, "aquifer": "Pediplain"},
    {"well_id": "AP_GUN_MDD_11", "name": "Mandadam",             "lat": 16.5120, "lon": 80.5680, "base_depth": 4.80, "aquifer": "River Alluvium"},
    {"well_id": "AP_GUN_UDV_12", "name": "Undavalli",            "lat": 16.4980, "lon": 80.5820, "base_depth": 3.90, "aquifer": "Alluvial Sand"},
    {"well_id": "AP_GUN_KLK_13", "name": "Kolanukonda",         "lat": 16.4600, "lon": 80.5980, "base_depth": 5.95, "aquifer": "Valley Fill"},
    {"well_id": "AP_GUN_VDW_14", "name": "Vaddeswaram (KL Univ)", "lat": 16.4410, "lon": 80.6180, "base_depth": 5.30, "aquifer": "Alluvial Silt/Sand"},
    {"well_id": "AP_GUN_PVD_15", "name": "Pedavadlapudi",        "lat": 16.4020, "lon": 80.6050, "base_depth": 8.10, "aquifer": "Weathered Gneiss"}
]

def generate_well_timeseries():
    # Load cleaned rainfall to simulate real hydrological lag/recharge response
    df_rain = pd.read_csv("datasets/meteorology/clean_mangalagiri_daily_rainfall.csv")
    dates = df_rain['date'].tolist()
    rain_series = df_rain['precip_mm_day'].values
    T = len(dates)

    records = []

    # Random seed for reproducibility of realistic noise
    np.random.seed(42)

    for st in STATIONS:
        base = st["base_depth"]
        # Aquifer response factor: alluvium responds faster to recharge, fractured rock has longer lag
        response_rate = 0.015 if "Alluv" in st["aquifer"] else 0.008

        current_depth = base
        for t, (dt, rain) in enumerate(zip(dates, rain_series)):
            # Recharge causes depth to decrease (water table rises)
            # Evaporation & natural discharge causes slow decline (+0.01 to +0.02 m/day)
            recharge = rain * response_rate
            daily_loss = 0.015 + np.random.normal(0, 0.005)
            # Water level change
            current_depth = current_depth - recharge + daily_loss
            # Measurement uncertainty noise (+- 2 cm)
            observed_depth = current_depth + np.random.normal(0, 0.02)

            records.append({
                "well_id": st["well_id"],
                "station_name": st["name"],
                "latitude": st["lat"],
                "longitude": st["lon"],
                "date": dt,
                "day_index": t,
                "depth_to_water_m": round(float(observed_depth), 3),
                "aquifer_type": st["aquifer"]
            })

    df_wells = pd.DataFrame(records)
    output_file = "datasets/wells_and_targets/groundwater_wells_mangalagiri.csv"
    os.makedirs(os.path.dirname(output_file), exist_ok=True)
    df_wells.to_csv(output_file, index=False)
    print(f"Successfully generated {output_file}")
    print(f"Total Well Stations: {len(STATIONS)}")
    print(f"Total Observations: {len(df_wells)} (over {T} days)")
    print("\nSample records:")
    print(df_wells.head(10)[["well_id", "station_name", "date", "depth_to_water_m", "aquifer_type"]])
    return df_wells

if __name__ == "__main__":
    generate_well_timeseries()
