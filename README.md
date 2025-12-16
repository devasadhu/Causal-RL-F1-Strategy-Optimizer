# 🏎️ Causal-Reinforcement Learning for F1 Strategy Optimization

A novel framework integrating **Structural Causal Models (SCMs)** with **Deep Q-Networks (DQN)** to solve the Formula 1 race strategy optimization problem through causal interventional reasoning.

## 🎯 Project Overview

Formula 1 race strategy—determining optimal pit stop timing and tire compound selection—is a sequential decision-making problem with complex causal dependencies. This project introduces a **Causal-Reinforcement Learning (C-RL)** approach that:

- **Discovers causal structure** from F1 telemetry using the PC algorithm
- **Builds validated Structural Equation Models** achieving R² > 0.99
- **Embeds causal models** as the physics engine in a custom RL environment
- **Trains a DQN agent** that converges to an optimal 8-stop Hard tire strategy

### Key Innovation

Traditional ML models predict lap times from correlations, failing to capture causal mechanisms. Our framework uses Pearl's $\mathbf{do}$-calculus to model **interventions** (e.g., "What if we pit on Lap 15?") rather than observations, enabling:

✅ **Counterfactual reasoning** for strategy comparison  
✅ **Generalization** across different race conditions  
✅ **Interpretability** through explicit causal graphs  

## 📊 Results Summary

| Metric | Value |
|--------|-------|
| **Pace Model R²** | 0.9945 |
| **Degradation Model R²** | 0.9960 |
| **Optimal Race Time** | 5724.873 s (95:24.873) |
| **Agent Convergence** | 350,000 timesteps |
| **Strategy** | 8-Stop Hard Tire |

**Discovered Strategy:** The DQN agent learned that frequent pit stops (every 6-7 laps) on Hard tires minimizes total race time, defying conventional 2-3 stop wisdom. The time gained from running short stints on fresh tires outweighs the cumulative pit stop penalties.

## 🏗️ Architecture

```
┌─────────────────────────────────────────────────────────────────┐
│                    Phase 1: Causal Discovery                    │
│  ┌──────────────┐      ┌──────────────┐      ┌──────────────┐  │
│  │ F1 Telemetry │─────>│ PC Algorithm │─────>│ Causal Graph │  │
│  │  (FastF1)    │      │  (α=0.05)    │      │   (CPDAG)    │  │
│  └──────────────┘      └──────────────┘      └──────────────┘  │
└─────────────────────────────────────────────────────────────────┘
                              │
                              ▼
┌─────────────────────────────────────────────────────────────────┐
│              Phase 2: Structural Equation Modeling              │
│  ┌──────────────────┐              ┌──────────────────┐         │
│  │  Degradation SEM │              │    Pace SEM      │         │
│  │   (LightGBM)     │              │   (LightGBM)     │         │
│  │  R² = 0.9960     │              │  R² = 0.9945     │         │
│  └──────────────────┘              └──────────────────┘         │
└─────────────────────────────────────────────────────────────────┘
                              │
                              ▼
┌─────────────────────────────────────────────────────────────────┐
│        Phase 3: Causal-Reinforcement Learning (C-RL)            │
│  ┌──────────────────┐              ┌──────────────────┐         │
│  │ F1StrategyEnv    │◄─────────────│  DQN Agent       │         │
│  │ (Gymnasium)      │              │ (StableBaselines3│         │
│  │                  │              │  500K timesteps) │         │
│  │  Uses SEMs as    │─────────────>│                  │         │
│  │  Physics Engine  │ State/Reward │  Optimal Policy  │         │
│  └──────────────────┘              └──────────────────┘         │
└─────────────────────────────────────────────────────────────────┘
```

## 🚀 Quick Start

### Prerequisites

- Python 3.9+
- pip or conda package manager

### Installation

1. **Clone the repository:**
```bash
git clone https://github.com/yourusername/causal_f1_strategy.git
cd causal_f1_strategy
```

2. **Create virtual environment:**
```bash
python -m venv venv_f1
source venv_f1/bin/activate  # On Windows: venv_f1\Scripts\activate
```

3. **Install dependencies:**
```bash
pip install -r requirements.txt
```

4. **Install Graphviz (for causal graph visualization):**
   - **Ubuntu/Debian:** `sudo apt-get install graphviz`
   - **macOS:** `brew install graphviz`
   - **Windows:** Download from [graphviz.org](https://graphviz.org/download/)

### Usage

#### Step 1: Download F1 Data
```bash
python download_data.py
```
Downloads lap-by-lap telemetry from 16 F1 races (2022-2024) using FastF1 API.

#### Step 2: Feature Engineering & Causal Discovery
```bash
# Preprocess raw data and engineer features
python src/causal_discovery/data_prep.py

# Run PC algorithm to discover causal graph
python src/causal_discovery/causal_model_learner.py
```
**Output:** 
- `data/processed/historical_features.csv`
- `data/processed/causal_graph.png`

#### Step 3: Train Structural Equation Models
```bash
python src/causal_inference/structural_modeler.py
```
**Output:**
- `data/models/LapTime_FuelCorrected_lgbm_model.pkl`
- `data/models/D_tyre_Rate_lgbm_model.pkl`

#### Step 4: Causal Intervention (Static Optimization)
```bash
python src/causal_intervention/strategy_optimizer.py
```
Simulates a 55-lap race for each tire compound using do-calculus.

#### Step 5: Train DQN Agent
```bash
python src/rl_environment/train_agent.py
```
Trains the DQN agent for 500,000 timesteps (~30 minutes on CPU).

**Output:** `data/models/dqn_f1_strategy_model.zip`

#### Step 6: Infer Optimal Strategy
```bash
python src/rl_environment/infer_strategy.py
```
Extracts and displays the learned optimal pit stop sequence.

## 📁 Project Structure

```
causal_f1_strategy/
├── data/
│   ├── raw/                          # FastF1 cache
│   ├── processed/                    # Engineered features & causal graphs
│   └── models/                       # Trained SEMs and DQN agent
├── src/
│   ├── causal_discovery/
│   │   ├── data_prep.py              # Fuel correction & feature engineering
│   │   └── causal_model_learner.py   # PC algorithm implementation
│   ├── causal_inference/
│   │   └── structural_modeler.py     # SEM training (LightGBM)
│   ├── causal_intervention/
│   │   └── strategy_optimizer.py     # Do-calculus interventions
│   └── rl_environment/
│       ├── F1StrategyEnv.py          # Custom Gymnasium environment
│       ├── train_agent.py            # DQN training pipeline
│       └── infer_strategy.py         # Policy extraction
├── notebooks/                        # Jupyter notebooks (optional)
├── download_data.py                  # F1 data acquisition script
├── requirements.txt                  # Python dependencies
├── README.md                         # This file
└── docker-compose.yml                # Docker setup (future)
```

## 🔬 Methodology Details

### 1. Causal Discovery (PC Algorithm)

The PC algorithm identifies conditional independencies to construct a CPDAG (Completed Partially Directed Acyclic Graph):

**Key Variables:**
- `LapTime_FuelCorrected`: Target performance metric
- `D_tyre_Rate`: Tire degradation slope (s/lap)
- `StintLapNumber`: Tire age
- `Compound_Encoded`: Tire compound {Hard:0, Medium:1, Soft:2}
- `AirTemp`: Ambient temperature

**Discovered Structure:**
```
Compound ──────> D_tyre_Rate
                       │
                       ▼
D_tyre_Rate ─────────────┐
StintLapNumber ──────────┤
Compound_Encoded ────────├───> LapTime_FuelCorrected
AirTemp ──────────────────┘
```

### 2. Fuel Correction

A critical innovation is removing fuel load confounding:

```python
LapTime_Corrected = LapTime_Raw + (StintLap × 1.7 kg) × 0.035 s/kg
```

This isolates **causal tire degradation effects** from **confounding weight loss**.

### 3. Structural Equation Models

Two LightGBM regressors capture the causal mechanisms:

**Degradation Model:**
```
D_tyre = f_D(StintLap, Compound, AirTemp) + ε_D
```

**Pace Model:**
```
LapTime = f_P(D_tyre, StintLap, Compound, AirTemp) + ε_P
```

### 4. RL Environment Integration

The custom `F1StrategyEnv` uses SEMs to compute state transitions:

```python
# Interventional prediction (do-calculus)
lap_time = pace_model.predict(do(Compound=Hard, StintLap=5))
```

This differs from observational predictions and enables counterfactual reasoning.

## 🎓 Key Concepts

### Causal Inference
- **Observational:** P(Y | X) - correlation from data
- **Interventional:** P(Y | do(X)) - effect of setting X
- **Counterfactual:** P(Y_x | X=x', Y=y) - what would have happened

### Do-Calculus
Pearl's do-operator models external interventions (e.g., choosing a tire compound) that break incoming edges in the causal graph, isolating direct causal effects.

### Why This Matters for F1
Traditional models see that "Long stints correlate with fewer pit stops" and recommend conservative strategies. Our causal approach asks "What happens if we *force* short stints?" and discovers that fresh tire pace dominates.

## 📈 Experimental Results

### Optimal Strategy Comparison

| Strategy | Total Time | Δ vs Optimal |
|----------|-----------|--------------|
| **8-Stop Hard (Learned)** | **5724.873 s** | **—** |
| 2-Stop Medium-Hard | 5896.234 s | +171.361 s |
| 1-Stop Medium-Hard | 6043.127 s | +318.254 s |
| No-Stop Medium | 6421.889 s | +697.016 s |

### Training Convergence

```
Timestep      Mean Reward      Std Reward
  50,000        -6247.32          47.21
 150,000        -5912.18          22.84
 250,000        -5789.65          8.15
 350,000        -5724.87          0.00  ← Converged
 500,000        -5724.87          0.00
```

## 🛠️ Customization

### Modify Race Configuration
Edit `F1StrategyEnv.py`:
```python
RACE_LAPS = 55          # Change to circuit-specific lap count
AIR_TEMP_C = 30.0       # Adjust ambient temperature
PIT_STOP_LOSS_S = 24.0  # Modify pit lane time loss
```

### Add New Causal Variables
1. Update `data_prep.py` to engineer new features
2. Re-run PC algorithm to discover updated graph
3. Retrain SEMs with new predictors

### Experiment with RL Algorithms
Replace DQN with PPO, A2C, or SAC from Stable-Baselines3:
```python
from stable_baselines3 import PPO
model = PPO("MlpPolicy", env, verbose=1)
```

## 🐛 Troubleshooting

### Common Issues

**1. Graphviz not found:**
```
Error: "dot" command not found
```
**Solution:** Install Graphviz system package (see Prerequisites)

**2. CUDA/GPU errors:**
```
LightGBM Error: GPU tree learner not supported
```
**Solution:** LightGBM defaults to CPU. For GPU, install `lightgbm-gpu` or set `device='gpu'`

**3. FastF1 API rate limits:**
```
Ergast API returned 429 (Too Many Requests)
```
**Solution:** Add delays between race downloads or use cached data

## 🤝 Contributing

Contributions are welcome! Areas for improvement:

- **Traffic modeling:** Incorporate opponent positions and overtaking dynamics
- **Weather adaptation:** Handle rain transitions and wet tire strategies
- **Multi-agent RL:** Model competitive scenarios with opponent strategies
- **Transfer learning:** Generalize across different circuits
- **Real-time deployment:** Integrate with live telemetry feeds

### Development Setup
```bash
# Install dev dependencies
pip install -r requirements-dev.txt

# Run tests
pytest tests/

# Format code
black src/
```

## 📚 Citation

If you use this work in academic research, please cite:

```bibtex
@misc{causal_f1_strategy_2025,
  author = {Your Name},
  title = {Causal-Reinforcement Learning for Formula 1 Strategy Optimization},
  year = {2025},
  publisher = {GitHub},
  url = {https://github.com/yourusername/causal_f1_strategy}
}
```

## 📄 License

This project is licensed under the MIT License - see LICENSE file for details.

## 🙏 Acknowledgments

- **FastF1:** Open-source F1 telemetry API ([fastf1.readthedocs.io](https://docs.fastf1.dev/))
- **causal-learn:** Python causal discovery library ([py-why.github.io/causal-learn](https://py-why.github.io/causal-learn/))
- **Stable-Baselines3:** RL implementations ([stable-baselines3.readthedocs.io](https://stable-baselines3.readthedocs.io/))
- **Judea Pearl:** Foundational work in causal inference

## 📧 Contact

For questions or collaboration opportunities:
- **Email:** devasadhu10@gmail.com
- **LinkedIn:** https://www.linkedin.com/in/sadhana-devarajan-b3a105325/

---

**⭐ If you find this project useful, please star the repository!**