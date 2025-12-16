# File: src/causal_intervention/strategy_optimizer.py

import pandas as pd
import numpy as np
import os
import joblib

# --- Configuration ---
MODEL_DIR = 'data/models'
PACE_MODEL_PATH = os.path.join(MODEL_DIR, 'LapTime_FuelCorrected_lgbm_model.pkl')
DEGRADATION_MODEL_PATH = os.path.join(MODEL_DIR, 'D_tyre_Rate_lgbm_model.pkl')

RACE_LAPS = 55 # Typical race distance (e.g., Bahrain, Silverstone)
ALPHA_THRESHOLD = 0.05 # For statistical certainty

# The variables used in the structural model
PACE_PREDICTORS = ['D_tyre_Rate', 'StintLapNumber', 'Compound_Encoded', 'AirTemp']

# --- Domain Constants for Intervention ---
# We fix the ambient conditions to a high-end average (e.g., hot summer race)
FIXED_AIR_TEMP = 30.0 # C
FIXED_D_TYRE_RATE = 0.015 # An assumed degradation rate for the Pace prediction model

# Compound mapping from your data_prep (0=Hard, 1=Medium, 2=Soft, based on alphabetical order in LabelEncoder)
COMPOUND_MAP = {
    'Hard': 0,
    'Medium': 1,
    'Soft': 2
}

def load_models():
    """Loads the trained LightGBM models."""
    try:
        pace_model = joblib.load(PACE_MODEL_PATH)
        deg_model = joblib.load(DEGRADATION_MODEL_PATH)
        return pace_model, deg_model
    except FileNotFoundError:
        print("ERROR: Models not found. Ensure structural_modeler.py was run successfully.")
        return None, None

def perform_causal_intervention(pace_model, deg_model, compound_name: str, compound_encoded: int):
    """
    Simulates a race stint for a specific tire compound using the structural models.
    This is the core of the do-calculus intervention: P(Y | do(Compound=x')).
    """
    results = []

    # 1. Predict the Degradation Rate (D_tyre_Rate) for this compound
    # We create a pseudo-lap for prediction by taking typical averages for StintLapNumber (1) and AirTemp.
    deg_input = pd.DataFrame({
        'D_tyre_Rate': [0.0],  # Irrelevant, but needed for input columns
        'StintLapNumber': [1],
        'Compound_Encoded': [compound_encoded],
        'AirTemp': [FIXED_AIR_TEMP]
    })
    
    # We predict D_tyre_Rate based on Causal Structure: D_tyre_Rate = f_D(Compound, AirTemp, StintLapNumber)
    predicted_deg_rate = deg_model.predict(deg_input[PACE_PREDICTORS])[0]
    
    # 2. Predict Lap Time for every lap of the stint (Intervention)
    for lap_number in range(1, RACE_LAPS + 1):
        
        # The true causal structure for Pace (LapTime) requires D_tyre_Rate as an input
        # We must use the PREDICTED D_tyre_Rate in the Pace model for accuracy
        pace_input = pd.DataFrame({
            'D_tyre_Rate': [predicted_deg_rate],  # The result of the first model is an input to the second
            'StintLapNumber': [lap_number],
            'Compound_Encoded': [compound_encoded],
            'AirTemp': [FIXED_AIR_TEMP]
        })
        
        # We predict LapTime_FuelCorrected based on Causal Structure: LapTime = f_P(D_tyre_Rate, StintLapNumber, Compound, AirTemp)
        predicted_lap_time = pace_model.predict(pace_input[PACE_PREDICTORS])[0]
        
        results.append({
            'Compound': compound_name,
            'LapNumber': lap_number,
            'LapTime_Predicted': predicted_lap_time,
            'D_tyre_Rate_Used': predicted_deg_rate
        })
        
    return pd.DataFrame(results), predicted_deg_rate

def main():
    pace_model, deg_model = load_models()
    if not pace_model:
        return

    optimization_results = {}
    
    print("\n--- Phase 3: Causal Intervention (Strategy Optimization) ---")
    print(f"Simulating {RACE_LAPS} laps for all compounds with AirTemp = {FIXED_AIR_TEMP}°C.")
    
    for compound_name, compound_encoded in COMPOUND_MAP.items():
        lap_data, deg_rate = perform_causal_intervention(
            pace_model, deg_model, compound_name, compound_encoded
        )
        
        total_race_time = lap_data['LapTime_Predicted'].sum()
        
        optimization_results[compound_name] = {
            'TotalTime': total_race_time,
            'AverageLapTime': total_race_time / RACE_LAPS,
            'DegradationRate': deg_rate
        }

    # Analyze Results and Determine Optimal Strategy
    results_df = pd.DataFrame.from_dict(optimization_results, orient='index')
    
    # Convert total time to minutes:seconds format
    results_df['TotalTime_MinSec'] = results_df['TotalTime'].apply(
        lambda x: f"{int(x // 60)}:{x % 60:.3f}"
    )
    
    best_compound = results_df['TotalTime'].idxmin()
    best_time = results_df['TotalTime_MinSec'].min()

    print("\n--- Strategy Optimization Results (Simulated Race Time) ---")
    print(results_df.sort_values(by='TotalTime'))
    
    print(f"\n🏆 **Optimal Starting Compound:** {best_compound}")
    print(f"   Predicted Total Race Time: {best_time} (Excluding Pit Stops)")

if __name__ == "__main__":
    main()