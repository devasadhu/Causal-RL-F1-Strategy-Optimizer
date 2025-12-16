# File: src/causal_inference/structural_modeler.py

import pandas as pd
import numpy as np
import os
import joblib
from sklearn.model_selection import train_test_split
from lightgbm import LGBMRegressor
from sklearn.metrics import mean_squared_error, r2_score

# --- Configuration ---
PROCESSED_DATA_PATH = 'data/processed/historical_features.csv'
MODEL_OUTPUT_DIR = 'data/models'

# Features derived from the Causal Graph Adjacency Matrix (Phase 1)
# These are the variables found to have a directed causal effect (X -> Y) on LapTime_FuelCorrected.
PACE_PREDICTORS = [
    'D_tyre_Rate', 
    'StintLapNumber', 
    'Compound_Encoded', 
    'AirTemp'
]
PACE_TARGET = 'LapTime_FuelCorrected'
DEGRADATION_TARGET = 'D_tyre_Rate' # We will use the same predictors for this target initially

def train_and_evaluate_model(X: pd.DataFrame, y: pd.Series, target_name: str):
    """Trains an LGBM model and prints evaluation metrics."""
    print(f"\n--- Training Model for: {target_name} ---")

    # Split data (80% Train, 20% Test)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    
    # Initialize and train the LightGBM Regressor
    model = LGBMRegressor(random_state=42, n_estimators=1000, learning_rate=0.05, n_jobs=-1, verbose=-1)
    model.fit(X_train, y_train)
    
    # Make predictions and evaluate
    y_pred = model.predict(X_test)
    
    # --- FIX START ---
    # Calculate MSE first, then take the square root using numpy to get RMSE.
    mse = mean_squared_error(y_test, y_pred)
    rmse = np.sqrt(mse) 
    # --- FIX END ---
    
    r2 = r2_score(y_test, y_pred)
    
    print(f"  ✅ Model Trained Successfully.")
    print(f"  Metrics on Test Set (N={len(y_test)}):")
    print(f"    RMSE (Root Mean Squared Error): {rmse:.4f}")
    print(f"    R-squared (R²): {r2:.4f}")
    
    # Save the model
    os.makedirs(MODEL_OUTPUT_DIR, exist_ok=True)
    model_path = os.path.join(MODEL_OUTPUT_DIR, f'{target_name}_lgbm_model.pkl')
    joblib.dump(model, model_path)
    print(f"  Model saved to: {model_path}")
    
    return model

def main():
    if not os.path.exists(PROCESSED_DATA_PATH):
        print(f"ERROR: Processed data file not found at {PROCESSED_DATA_PATH}. Run data_prep.py first.")
        return

    df = pd.read_csv(PROCESSED_DATA_PATH)
    print(f"Loaded data with {len(df)} rows and {len(df.columns)} features.")

    # --- 1. PACE Model Training ---
    X_pace = df[PACE_PREDICTORS]
    y_pace = df[PACE_TARGET]
    
    pace_model = train_and_evaluate_model(X_pace, y_pace, PACE_TARGET)
    
    # --- 2. DEGRADATION Model Training ---
    X_deg = df[PACE_PREDICTORS]
    y_deg = df[DEGRADATION_TARGET]
    
    deg_model = train_and_evaluate_model(X_deg, y_deg, DEGRADATION_TARGET)
    
    print("\n--- Phase 2 Complete ---")
    print("Next: Use these models to run Causal Intervention (Do-Calculus) for Strategy Optimization.")

if __name__ == "__main__":
    main()