import pandas as pd
import numpy as np
import os
from sklearn.preprocessing import MinMaxScaler

def run_phase2_final():
    print("🚀 PHASE 2: FINAL AUTHOR AGGREGATION & MIN-MAX SCALING")
    INPUT_FILE = 'encoded_full_54_features_AUTHOR.csv'
    OUTPUT_FILE = 'master_features_aggregated_scaled.csv'

    # 1. Loading 32GB Matrix (Vectorized for 170GB RAM)
    print("💾 Loading Author-Aligned Features...")
    df = pd.read_csv(INPUT_FILE, dtype={f'f{i}': 'float32' for i in range(54)})
    
    # 2. Author's Log-Transformation (Section IV-B)
    print("📉 Applying Log-Transformation to intensity features...")
    intensity_cols = ['f18'] + [f'f{i}' for i in range(21, 54)]
    df[intensity_cols] = np.log1p(df[intensity_cols].values)

    # 3. Hourly Aggregation
    print("🌪️  Performing Hourly Aggregation (Smoothing)...")
    df['date'] = pd.to_datetime(df['date'])
    df['hour_key'] = df['date'].dt.floor('h')
    
    feat_cols = [f'f{i}' for i in range(54)]
    agg_df = df.groupby(['user', 'hour_key', 'activity_code'], observed=True)[feat_cols].mean().reset_index()
    del df # Free RAM immediately

    # 4. Novelty Alignment: Min-Max Scaling [0, 1]
    print("⚖️  Applying Min-Max Scaling for Implicit Graph Stability...")
    scaler = MinMaxScaler()
    agg_df[feat_cols] = scaler.fit_transform(agg_df[feat_cols].values)
    
    agg_df = agg_df.rename(columns={'hour_key': 'date'})

    # 5. Export
    print(f"💾 Saving Aggregated Matrix (Rows: {len(agg_df):,})...")
    agg_df.to_csv(OUTPUT_FILE, index=False)
    print("✅ PHASE 2 COMPLETE. Data is now Author-Accurate and Novelty-Ready.")

if __name__ == "__main__":
    run_phase2_final()
