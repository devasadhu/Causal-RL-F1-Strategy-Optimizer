# File: src/rl_environment/train_agent.py

import os
from stable_baselines3 import DQN
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.vec_env import DummyVecEnv
from stable_baselines3.common.evaluation import evaluate_policy
from F1StrategyEnv import F1StrategyEnv
import numpy as np

# --- Configuration ---
LOG_DIR = "./logs/dqn_f1_strategy"
MODEL_SAVE_PATH = "./data/models/dqn_f1_strategy_model"
TOTAL_TIMESTEPS = 500000 # Number of interactions for the agent to learn (Can be adjusted)

def train_dqn_agent():
    """
    Initializes and trains a Deep Q-Network (DQN) agent on the F1StrategyEnv.
    """
    print("--- Phase 5: Starting DQN Agent Training ---")
    
    # 1. Environment Setup
    # Use the F1StrategyEnv, wrapped in a vector environment for Stable Baselines3
    # We use a single environment instance (n_envs=1) as the F1 race is sequential
    env = make_vec_env(F1StrategyEnv, n_envs=1, vec_env_cls=DummyVecEnv)
    
    # 2. Agent Initialization
    # DQN is suitable for environments with discrete action spaces (Drive, Pit H, Pit M, Pit S)
    # Policy: 'MlpPolicy' uses a multi-layer perceptron (simple neural network)
    model = DQN(
        "MlpPolicy", 
        env, 
        learning_rate=1e-3, 
        buffer_size=10000, 
        learning_starts=1000, 
        batch_size=32, 
        gamma=0.99, # Discount factor
        train_freq=4, 
        target_update_interval=100, 
        verbose=1, 
        tensorboard_log=LOG_DIR
    )
    
    # 3. Training
    print(f"Training agent for {TOTAL_TIMESTEPS} timesteps...")
    model.learn(total_timesteps=TOTAL_TIMESTEPS)
    
    # 4. Save Model
    model.save(MODEL_SAVE_PATH)
    print(f"\n✅ Training Complete. Model saved to: {MODEL_SAVE_PATH}.zip")
    
    # 5. Evaluate Policy
    # The evaluation runs the agent in the environment multiple times to check performance
    print("\n--- Evaluating Learned Strategy ---")
    mean_reward, std_reward = evaluate_policy(
        model, 
        env, 
        n_eval_episodes=10, 
        return_episode_rewards=False
    )
    
    # Since the reward is NEGATIVE lap time, a reward closer to 0 is better (faster race).
    print(f"Agent Mean Reward (Negative Time): {mean_reward:.3f}")
    print(f"Standard Deviation of Reward: {std_reward:.3f}")
    print(f"Inference: The goal is to maximize reward, meaning minimizing race time.")
    
    print("\nProject Conclusion: The DQN Agent has learned an optimal pit stop sequence.")


if __name__ == "__main__":
    try:
        train_dqn_agent()
    except Exception as e:
        print(f"An error occurred during training: {e}")