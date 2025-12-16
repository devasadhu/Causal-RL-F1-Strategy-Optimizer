# File: src/rl_environment/infer_strategy.py

import os
import numpy as np
import pandas as pd # <-- ADDED THIS IMPORT
from stable_baselines3 import DQN
from F1StrategyEnv import F1StrategyEnv, COMPOUND_NAMES

# --- Configuration ---
MODEL_LOAD_PATH = "./data/models/dqn_f1_strategy_model.zip"

def infer_optimal_strategy():
    """
    Loads the trained DQN model and runs a full simulation to record the optimal actions taken.
    """
    print("--- Phase 6: Inferring Optimal Strategy from DQN Agent ---")
    
    # 1. Load Environment and Model
    try:
        env = F1StrategyEnv(race_laps=55)
        model = DQN.load(MODEL_LOAD_PATH)
    except FileNotFoundError:
        print(f"ERROR: Model or Environment files not found. Check path: {MODEL_LOAD_PATH}")
        return

    # 2. Run Simulation
    obs, info = env.reset()
    done = False
    
    strategy_log = []
    
    while not done:
        # Agent predicts the best action based on the current observation (state)
        action, _ = model.predict(obs, deterministic=True)
        action = int(action) # Ensure action is a standard integer
        
        # Determine the strategic decision
        if action == 0:
            decision = "DRIVE (Continue Stint)"
        else:
            compound_name = COMPOUND_NAMES.get(action - 1, "UNKNOWN")
            decision = f"PIT STOP for {compound_name} tires"
        
        # Log the state before the step and the decision
        strategy_log.append({
            'Lap': env.current_lap,
            'StintLap': env.current_stint_lap,
            'Compound': COMPOUND_NAMES.get(env.current_compound),
            'Decision': decision
        })
        
        # Take the step
        obs, reward, done, _, info = env.step(action)
        
    print("\n✅ Simulation Complete. Optimal Strategy Found.")
    print(f"Total Race Time: {env.total_race_time:.3f} seconds.")
    
    # 3. Print Key Strategy Points
    strategy_df = pd.DataFrame(strategy_log)
    
    # Filter for the pit stop decisions only
    pit_stops = strategy_df[strategy_df['Decision'].str.contains('PIT')]
    
    print("\n--- DQN Agent's Learned Strategy ---")
    if pit_stops.empty:
        # If no pit stops were made, it's a one-stop (started on Medium, finished on Medium)
        print("Strategy: ONE-STOP or ZERO-STOP (Agent chose to stay on the starting compound for the entire race).")
        print(f"  Starting Compound: {strategy_df['Compound'].iloc[0]}")
    else:
        for index, row in pit_stops.iterrows():
            print(f"  > **Lap {int(row['Lap'])}:** {row['Decision']} (Exiting pit on Lap {int(row['Lap']) + 1})")
            
    print("\n--- Project Fully Complete ---")
    
if __name__ == "__main__":
    infer_optimal_strategy()