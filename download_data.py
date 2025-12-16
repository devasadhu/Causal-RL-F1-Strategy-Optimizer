import fastf1
import pandas as pd
import os
import sys

# --- Configuration ---
CACHE_DIR = 'data/raw/fastf1_cache'
OUTPUT_PATH = 'data/processed/raw_historical_laps.pkl'
# --- Configuration Update for Full Scope ---
TARGET_RACES = [
    # 2024 (Key races for recent regulations)
    (2024, 'Bahrain'), (2024, 'Jeddah'), (2024, 'Miami'), 
    (2024, 'Silverstone'), (2024, 'Spa'), (2024, 'Monza'), 

    # 2023 (Good full-season dataset)
    (2023, 'Baku'), (2023, 'Austria'), (2023, 'Hungary'), 
    (2023, 'Singapore'), (2023, 'Abu Dhabi'),

    # 2022 (Vast rule change year, good for generalization testing)
    (2022, 'Barcelona'), (2022, 'Canada'), (2022, 'Zandvoort'),
    
    # Optional: Expand further to 2018-2021 once core pipeline is 100% stable.
]

# Ensure directory structure exists
os.makedirs(os.path.dirname(OUTPUT_PATH), exist_ok=True)
os.makedirs(CACHE_DIR, exist_ok=True)
fastf1.Cache.enable_cache(CACHE_DIR)
print(f"FastF1 cache enabled at: {CACHE_DIR}")

def download_race_data(year, gp_name, session_name='R'):
    """Loads a specific F1 race session's lap data and adds metadata."""
    try:
        # Load session data, including laps and weather
        session = fastf1.get_session(year, gp_name, session_name)
        session.load(laps=True, weather=True) # Load only essential data
        
        laps = session.laps.copy()
        
        # Add crucial race-level metadata
        laps['Race'] = f'{year}_{gp_name}'
        
        # Merge Weather Data (use mean for the whole race for simplicity in this script)
        # Note: For full accuracy, you should merge weather per-lap/per-minute
        weather = session.weather_data.head(1).copy() 
        laps['TrackTemp'] = weather['TrackTemp'].iloc[0]
        laps['AirTemp'] = weather['AirTemp'].iloc[0]
        
        return laps
    except Exception as e:
        print(f"Error loading {year} {gp_name}: {e}", file=sys.stderr)
        return pd.DataFrame()

# --- Main Execution ---
if __name__ == "__main__":
    all_laps_data = []
    print(f"Starting download of {len(TARGET_RACES)} races...")

    for year, gp in TARGET_RACES:
        print(f"  > Downloading {year} {gp}...")
        laps_data = download_race_data(year, gp)
        if not laps_data.empty:
            # Drop unnecessary columns to save memory
            laps_data = laps_data[['Race', 'Driver', 'LapNumber', 'LapTime', 
                                   'Compound', 'Stint', 'IsPersonalBest', 
                                   'PitInTime', 'PitOutTime', 'TrackStatus', 
                                   'TrackTemp', 'AirTemp', 'Time']]
            all_laps_data.append(laps_data)

    if all_laps_data:
        historical_df = pd.concat(all_laps_data, ignore_index=True)
        historical_df.to_pickle(OUTPUT_PATH) 
        print(f"\n✅ SUCCESS: Data saved to: {OUTPUT_PATH}")
        print(f"Total laps loaded: {len(historical_df)}")
    else:
        print("\n❌ FAILURE: Failed to download any race data.")