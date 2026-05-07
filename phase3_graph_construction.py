import pandas as pd
import numpy as np
import os
from tqdm import tqdm

def run_phase3():
    print("🚀 PHASE 3: SUB-SESSIONING & EXPLICIT GRAPH CONSTRUCTION (170GB RAM)")
    INPUT_FILE = 'master_features_aggregated_scaled.csv'
    OUTPUT_DIR = 'processed_graphs'
    T = 50 # Author's sequence length
    
    if not os.path.exists(OUTPUT_DIR): 
        os.makedirs(OUTPUT_DIR)

    # 1. High-Performance Loading
    print("💾 Loading Aggregated Features...")
    df = pd.read_csv(INPUT_FILE)
    feat_cols = [f'f{i}' for i in range(54)]
    
    # 2. Pre-calculate total windows for a Global Progress Bar
    print("📏 Calculating total sub-sessions...")
    user_counts = df.groupby('user').size()
    total_windows = sum((count // T) for count in user_counts if count >= T)
    
    pbar = tqdm(total=total_windows, desc="Global Graph Progress")
    
    all_x, all_a_seq, all_a_type = [], [], []
    
    # 3. Process Users (Author's Chronological Grouping)
    for user, user_data in df.groupby('user', sort=False):
        # Sort by date to maintain temporal integrity
        user_data = user_data.sort_values('date')
        features = user_data[feat_cols].values
        act_codes = user_data['activity_code'].values
        
        # Sliding Window (Step=T for non-overlapping windows)
        for i in range(0, len(features) - T + 1, T):
            # X: Node Feature Matrix (50, 54)
            X = features[i:i+T].astype(np.float32)
            
            # --- Adjacency 1: Sequential Graph (A_seq) ---
            # Connects node i to i+1 and i-1 (Undirected)
            A_seq = np.zeros((T, T), dtype=np.float32)
            for j in range(T - 1):
                A_seq[j, j+1] = 1.0
                A_seq[j+1, j] = 1.0
            
            # --- Adjacency 2: Type-based Graph (A_type) ---
            # Connects all nodes with the same activity_code in the window
            A_type = np.zeros((T, T), dtype=np.float32)
            window_codes = act_codes[i:i+T]
            for j in range(T):
                # Efficient vectorization for type matching
                matches = np.where(window_codes == window_codes[j])[0]
                A_type[j, matches] = 1.0
            
            all_x.append(X)
            all_a_seq.append(A_seq)
            all_a_type.append(A_type)
            pbar.update(1)

    pbar.close()

    # 4. Save Tensors for Training
    print(f"💾 Saving {len(all_x):,} sessions to .npz format...")
    np.savez_compressed(f'{OUTPUT_DIR}/node_features_X.npz', data=np.array(all_x))
    np.savez_compressed(f'{OUTPUT_DIR}/adj_sequential_A.npz', data=np.array(all_a_seq))
    np.savez_compressed(f'{OUTPUT_DIR}/adj_type_A.npz', data=np.array(all_a_type))
    
    print(f"✅ PHASE 3 COMPLETE. Matrices ready for Implicit Graph Attention in Phase 4.")

if __name__ == "__main__":
    run_phase3()
