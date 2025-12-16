# File: src/causal_discovery/causal_model_learner.py

import pandas as pd
import numpy as np
import os
from causallearn.search.ConstraintBased.PC import pc
from causallearn.utils.GraphUtils import GraphUtils
# Requires pydot and Graphviz to be installed for visualization!

print("--- Script Start: Causal Learner Initialized ---") 

def discover_causal_graph(data_path: str, alpha: float = 0.05, viz_path: str = 'data/processed/causal_graph.png'):
    """
    Loads processed feature data and applies the PC algorithm to discover the causal graph (CPDAG).
    """
    if not os.path.exists(data_path):
        print(f"\nERROR: Processed data file not found at {os.path.abspath(data_path)}. Run data_prep.py first.")
        return

    try:
        # Load the features created by data_prep.py
        df = pd.read_csv(data_path)
    except Exception as e:
        print(f"\nERROR: Could not read data file {data_path}. Error: {e}")
        return
        
    # 1. Prepare data for Causal-Learn (Must be a NumPy array)
    labels = df.columns.tolist()
    data_np = df.to_numpy()
    
    print(f"\nRunning PC Algorithm with {data_np.shape[1]} features and {data_np.shape[0]} samples (alpha={alpha})...")
    
    # 2. Run the PC Algorithm
    # stable=True ensures the output is more robust.
    cg = pc(data_np, alpha=alpha, indep_test='fisherz', stable=True, show_progress=True)
    
    print("\n✅ Causal Graph (CPDAG) successfully discovered.")

    # --- KEY ADDITION: Print the Adjacency Matrix ---
    print("\n--- Adjacency Matrix (Causal Structure) ---")
    print("Interpretation: 1=A->B, -1=A-B (undirected), 0=No Edge")
    print(cg.G.graph)
    # -------------------------------------------------
    
    # 3. Visualize and Save the Graph
    try:
        # Create the graph visualization using the node labels
        pyd = GraphUtils.to_pydot(cg.G, labels=labels)
        pyd.write_png(viz_path)
        print(f"✅ Causal Graph visualized and saved to: {viz_path}")
        
        
    except Exception as e:
        # This will be triggered if pydot or Graphviz are not installed correctly
        print(f"\n--- WARNING: Graph Visualization Failed ---")
        print(f"Could not save/visualize graph. Ensure 'pydot' and 'Graphviz' are installed and added to PATH.")
        print(f"Error details: {e}")
        
    return cg, labels

if __name__ == "__main__":
    PROCESSED_DATA_PATH = 'data/processed/historical_features.csv' 
    
    causal_graph, nodes = discover_causal_graph(PROCESSED_DATA_PATH)
    
    if causal_graph:
        print("\n--- Next Step: Interpret the Causal Graph ---")
        print("The resulting graph shows dependencies (edges) and directions (arrows).")
        print("We will now analyze the Adjacency Matrix to define the final structural model.")