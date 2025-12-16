# File: src/rl_environment/F1StrategyEnv.py

import gymnasium as gym
from gymnasium import spaces
import numpy as np
import pandas as pd
import os
import joblib

# --- Configuration ---
MODEL_DIR = 'data/models'
PACE_MODEL_PATH = os.path.join(MODEL_DIR, 'LapTime_FuelCorrected_lgbm_model.pkl')
DEGRADATION_MODEL_PATH = os.path.join(MODEL_DIR, 'D_tyre_Rate_lgbm_model.pkl')
PIT_STOP_LOSS_S = 24.0 # Estimated time lost in the pit lane

# Compound mapping must match the LabelEncoder used in data_prep.py
COMPOUND_ENCODING = {
    'Hard': 0, 
    'Medium': 1, 
    'Soft': 2
}
COMPOUND_NAMES = {v: k for k, v in COMPOUND_ENCODING.items()}

# Initial conditions for the simulation
AIR_TEMP_C = 30.0
RACE_LAPS = 55

class F1StrategyEnv(gym.Env):
    """
    An OpenAI Gym environment for F1 Race Strategy Optimization.
    The Causal Models predict performance based on the state.
    """
    metadata = {"render_modes": ["human"], "render_fps": 30}

    def __init__(self, race_laps=RACE_LAPS, air_temp=AIR_TEMP_C):
        super(F1StrategyEnv, self).__init__()
        
        # Load the Causal Structural Models (Physics Engine)
        try:
            self.pace_model = joblib.load(PACE_MODEL_PATH)
            self.deg_model = joblib.load(DEGRADATION_MODEL_PATH)
        except FileNotFoundError:
            raise FileNotFoundError("Causal models not found. Run structural_modeler.py first.")

        self.race_laps = race_laps
        self.air_temp = air_temp
        
        # --- Define State Space (Observation) ---
        # State: [Current Lap, Stint Lap Number, Compound_Encoded]
        self.observation_space = spaces.Box(
            low=np.array([1, 1, 0]), 
            high=np.array([race_laps, race_laps, 2]),
            dtype=np.float32
        )
        
        # --- Define Action Space ---
        # Action: 0: Drive, 1: Pit for Hard, 2: Pit for Medium, 3: Pit for Soft
        # Note: Index 0 is Drive, Indices 1, 2, 3 correspond to the compounds (0, 1, 2)
        self.action_space = spaces.Discrete(4) 
        
        # Internal State Variables (set during reset)
        self.current_lap = 0
        self.current_stint_lap = 0
        self.current_compound = COMPOUND_ENCODING['Medium'] # Start on Medium (typical)
        self.current_deg_rate = 0.0
        self.total_race_time = 0.0

    def _get_obs(self):
        """Returns the current state for the Agent."""
        return np.array([self.current_lap, self.current_stint_lap, self.current_compound], dtype=np.float32)

    def _predict_lap_time(self, stint_lap, compound, deg_rate):
        """
        Uses the Causal Structural Model (Pace Model) to predict the next lap time.
        This is P(LapTime | do(Compound, DegRate, StintLapNumber, AirTemp))
        """
        input_data = pd.DataFrame({
            'D_tyre_Rate': [deg_rate],
            'StintLapNumber': [stint_lap],
            'Compound_Encoded': [compound],
            'AirTemp': [self.air_temp]
        })
        
        # Predict Lap Time
        predicted_time = self.pace_model.predict(input_data)[0]
        return predicted_time

    def _predict_deg_rate(self, compound):
        """
        Uses the Causal Structural Model (Degradation Model) to predict the stint's deg rate.
        This rate is assumed to be constant for the stint but depends on the compound choice.
        """
        input_data = pd.DataFrame({
            'D_tyre_Rate': [0.0], # Dummy value
            'StintLapNumber': [1],
            'Compound_Encoded': [compound],
            'AirTemp': [self.air_temp]
        })
        # Predict Deg Rate (using the Pace predictors structure)
        predicted_rate = self.deg_model.predict(input_data)[0]
        return predicted_rate


    def reset(self, seed=None, options=None):
        """Resets the environment to the start of the race."""
        super().reset(seed=seed)
        
        self.current_lap = 1
        self.current_stint_lap = 1
        self.current_compound = COMPOUND_ENCODING['Medium'] # Agent starts on Medium
        self.total_race_time = 0.0
        
        # Calculate the initial degradation rate for the starting stint
        self.current_deg_rate = self._predict_deg_rate(self.current_compound)
        
        observation = self._get_obs()
        info = {}
        return observation, info

    def step(self, action):
        """Advances the environment by one lap based on the agent's action."""
        
        reward = 0.0
        terminated = False
        info = {}
        
        # --- 1. Evaluate Action (Pit Stop or Drive) ---
        if action == 0:
            # Action: DRIVE (Continue Stint)
            
            # Predict the lap time for the *next* lap (which is the current_stint_lap)
            lap_time = self._predict_lap_time(
                self.current_stint_lap, 
                self.current_compound, 
                self.current_deg_rate
            )
            
            # Update metrics
            self.total_race_time += lap_time
            reward = -lap_time # Reward is negative lap time (maximize speed)
            
            self.current_lap += 1
            self.current_stint_lap += 1

        else:
            # Action: PIT STOP (Action 1=Hard, 2=Medium, 3=Soft)
            
            # Map action index (1, 2, 3) to compound encoding (0, 1, 2)
            new_compound_encoded = action - 1 
            
            # Time cost includes the lap time PLUS the pit stop time
            pit_time_cost = self._predict_lap_time(
                self.current_stint_lap, 
                self.current_compound, 
                self.current_deg_rate
            ) + PIT_STOP_LOSS_S 
            
            # Update metrics
            self.total_race_time += pit_time_cost
            reward = -pit_time_cost # Reward is negative cost (penalize pitting)
            
            # Change state variables for the next lap
            self.current_lap += 1
            self.current_stint_lap = 1 # Start of new stint
            self.current_compound = new_compound_encoded
            self.current_deg_rate = self._predict_deg_rate(self.current_compound)

        # --- 2. Check Termination Condition ---
        if self.current_lap > self.race_laps:
            terminated = True
            print(f"\nRace Finished! Total Time: {self.total_race_time:.3f} seconds.")
        
        observation = self._get_obs()
        
        return observation, reward, terminated, False, info # last False is truncated

# --- Main Execution for Sanity Check ---
if __name__ == "__main__":
    try:
        env = F1StrategyEnv(race_laps=5) # Use 5 laps for a quick check
        obs, info = env.reset()
        print(f"Environment Reset. Initial State: {obs}")
        
        # Simulate a simple race: Drive 3 laps, then Pit for Hard, then Drive 1 lap
        actions = [0, 0, 0, 1, 0] # 0=Drive, 1=Pit Hard (Compound 0)
        
        for i, action in enumerate(actions):
            compound_name = COMPOUND_NAMES.get(action - 1) if action > 0 else "DRIVE"
            print(f"\n--- Lap {i+1} ---")
            print(f"Agent Action: {compound_name} (Code: {action})")
            
            obs, reward, terminated, _, info = env.step(action)
            
            print(f"Lap {env.current_lap-1} Time/Cost: {-reward:.3f}s")
            print(f"New State (Lap, StintLap, Compound): {obs}")
            
            if terminated:
                break
                
        env.close()

    except FileNotFoundError as e:
        print(f"FATAL ERROR: {e}")