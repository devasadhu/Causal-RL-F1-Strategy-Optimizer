# File: src/1_causal_discovery/data_prep.py

import pandas as pd
import numpy as np
from scipy.stats import linregress
from sklearn.feature_selection import mutual_info_regression
from sklearn.preprocessing import LabelEncoder
import os

# --- F1 Domain Constants ---
# Estimated fuel burn for correction (s/lap saved per kg burned)
FUEL_BURN_PER_LAP_KG = 1.7 
FUEL_CORRECTION_FACTOR_S_PER_KG = 0.035 

def calculate_fuel_correction(stint_laps: pd.DataFrame) -> pd.DataFrame:
    """Estimates and removes the performance gain from fuel burn-off within a single stint."""
    
    # Check if 'LapTime' is a timedelta object and convert to seconds
    if pd.api.types.is_timedelta64_dtype(stint_laps['LapTime']):
        stint_laps['LapTime_Seconds'] = stint_laps['LapTime'].dt.total_seconds()
    else:
        # Assume it's already in seconds if not timedelta
        stint_laps['LapTime_Seconds'] = stint_laps['LapTime'] 
        
    stint_laps.sort_values(by='LapNumber', inplace=True)
    
    # Create Stint Lap Number
    stint_laps['StintLapNumber'] = np.arange(1, len(stint_laps) + 1)
    
    # Calculate assumed fuel burned since the start of the stint (a proxy for weight loss)
    # The correction is relative to the start of the stint (Lap 1 of Stint)
    stint_laps['Fuel_Burn_Correction'] = (
        stint_laps['StintLapNumber'] * FUEL_BURN_PER_LAP_KG * FUEL_CORRECTION_FACTOR_S_PER_KG
    )
    
    # Corrected Lap Time: Add back the expected time saved by fuel burn-off.
    # The trend of this corrected time should primarily reflect degradation/traffic.
    # We reference the first lap time of the stint (StintLapNumber=1)
    baseline_lap_time = stint_laps.iloc[0]['LapTime_Seconds']
    
    # Normalize lap times relative to the expected fastest lap (Lap 1 corrected for fuel)
    stint_laps['LapTime_FuelCorrected'] = (
        stint_laps['LapTime_Seconds'] + stint_laps['Fuel_Burn_Correction']
    )
    
    # Create the key target variable: Performance Loss Relative to Ideal
    stint_laps['Performance_Loss'] = stint_laps['LapTime_FuelCorrected'] - stint_laps['LapTime_FuelCorrected'].min()
    
    return stint_laps

def calculate_deg_rate(stint_group: pd.Series) -> float:
    """Calculates the degradation rate (slope) for a single stint."""
    # Require at least 5 laps for a robust linear regression
    if len(stint_group) < 5:
        return np.nan

    # X-axis: Tire Age (Stint Lap Number)
    # Y-axis: Fuel-Corrected Lap Time (Performance Loss)
    X = stint_group['StintLapNumber']
    Y = stint_group['LapTime_FuelCorrected']
    
    # Use linregress to find the slope (seconds/lap degradation rate)
    try:
        slope, intercept, r_value, p_value, std_err = linregress(X, Y)
        return slope
    except ValueError:
        return np.nan # Handle cases with non-finite values

def feature_engineer_data(df: pd.DataFrame) -> pd.DataFrame:
    """Main function to clean and engineer features."""
    
    # --- 1. Filter Unrepresentative Laps ---
    cleaned_df = df.copy()
    cleaned_df['Time'] = cleaned_df['Time'].dt.total_seconds()
    
    # Filter out: In/Out laps, SC/VSC laps (TrackStatus != 1), and missing data
    cleaned_df = cleaned_df[
        (cleaned_df['PitInTime'].isna()) & 
        (cleaned_df['PitOutTime'].isna()) & 
        (cleaned_df['TrackStatus'] == '1') & 
        (cleaned_df['LapTime'].notna()) & 
        (cleaned_df['LapNumber'] > 1) # Exclude race start chaos
    ].copy()
    
    # Create a unique ID for each stint (Driver + Compound + Stint Number)
    cleaned_df['StintID'] = cleaned_df.groupby(['Race', 'Driver', 'Stint']).ngroup()
    
    # --- 2. Calculate Fuel Correction & Performance Loss ---
    cleaned_df = cleaned_df.groupby('StintID', group_keys=False).apply(calculate_fuel_correction)
    
    # --- 3. Calculate Degradation Rate (D_tyre) ---
    deg_rates = cleaned_df.groupby('StintID').apply(
        lambda x: calculate_deg_rate(x)
    ).rename('D_tyre_Rate')

    # Merge the calculated degradation rate back to all laps of the stint
    # Note: Every lap in a stint now shares the same D_tyre_Rate
    cleaned_df = cleaned_df.merge(deg_rates.reset_index(), on='StintID', how='left')
    
    # --- 4. Other Feature Engineering ---
    # Time Delta Ahead (Traffic/Proximity) - Needs a complex join, simplifying here for now:
    # We will use the 'Time' column which is the time elapsed since the start of the race.
    cleaned_df['Delta_Ahead'] = cleaned_df.groupby(['Race', 'LapNumber'])['Time'].diff().shift(-1)
    
    # Encode Categorical Features
    le = LabelEncoder()
    cleaned_df['Compound_Encoded'] = le.fit_transform(cleaned_df['Compound'])
    
    # Drop rows where D_tyre_Rate couldn't be calculated (short stints)
    cleaned_df.dropna(subset=['D_tyre_Rate'], inplace=True)
    
    # Select the features we want to consider as NODES in the Causal Graph
    FEATURES_TO_CONSIDER = [
        'D_tyre_Rate', 'LapTime_FuelCorrected', 'StintLapNumber', 
        'Compound_Encoded', 'AirTemp', 'TrackTemp', 'Delta_Ahead'
    ]
    
    return cleaned_df[FEATURES_TO_CONSIDER].copy().dropna()

# --- 5. Feature Pruning & Selection (Mutual Information) ---
def prune_features_for_causal_discovery(data: pd.DataFrame, target_cols: list) -> list:
    """Reduces the feature space using Mutual Information."""
    
    # All features except the targets are potential predictors
    X = data.drop(columns=target_cols).values
    X_cols = data.drop(columns=target_cols).columns
    
    all_selected_features = set()
    
    for target in target_cols:
        y = data[target].values.ravel()
        
        # Calculate Mutual Information for continuous target (regression)
        mi_scores = mutual_info_regression(X, y, random_state=42)
        mi_series = pd.Series(mi_scores, index=X_cols)
        
        print(f"\nMutual Information Scores for Target '{target}':")
        print(mi_series.sort_values(ascending=False).to_string())

        # Select the top 5 features for each critical target
        top_n_features = mi_series.nlargest(5).index.tolist()
        all_selected_features.update(top_n_features)
        
    # Always include the critical target variables as nodes in the final graph
    final_nodes = list(all_selected_features.union(set(target_cols)))
    
    return final_nodes

if __name__ == "__main__":
    DATA_PATH = 'data/processed/raw_historical_laps.pkl'
    
    if not os.path.exists(DATA_PATH):
        print(f"ERROR: Raw data file not found at {DATA_PATH}. Please run download_data.py first.")
    else:
        raw_df = pd.read_pickle(DATA_PATH)
        print(f"Loaded {len(raw_df)} laps for preprocessing.")
        
        preprocessed_data = feature_engineer_data(raw_df)
        
        CRITICAL_TARGETS = ['D_tyre_Rate', 'LapTime_FuelCorrected'] 
        
        final_nodes = prune_features_for_causal_discovery(preprocessed_data, CRITICAL_TARGETS)
        
        print("\n--- Final Causal Graph Nodes Selected ---")
        print(final_nodes)
        
        # Save the fully featured dataset for the next Causal Discovery step
        save_features_path = 'data/processed/historical_features.csv'
        preprocessed_data.to_csv(save_features_path, index=False)
        print(f"\n✅ Preprocessed features saved to: {save_features_path}")