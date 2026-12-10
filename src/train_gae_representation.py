import os
import time
import glob
import torch
import numpy as np
import pandas as pd
from torch_geometric.nn import GAE, SAGEConv

class GraphSAGEEncoder(torch.nn.Module):
    """
    Two-layer GraphSAGE Encoder for Inductive Unsupervised Subgraph Representation Learning.
    Maps local node topology and features (dim=6) to a dense latent space (dim=16).
    """
    def __init__(self, in_channels=6, hidden_channels=32, out_channels=16):
        super().__init__()
        self.conv1 = SAGEConv(in_channels, hidden_channels)
        self.act1 = torch.nn.PReLU()
        self.conv2 = SAGEConv(hidden_channels, out_channels)
        self.dropout = torch.nn.Dropout(0.1)

    def forward(self, x, edge_index):
        h = self.conv1(x, edge_index)
        h = self.act1(h)
        h = self.dropout(h)
        z = self.conv2(h, edge_index)
        return z

def run_two_pass_inductive_gae(
    subgraph_dir="data/processed/subgraphs",
    output_features_csv="data/processed/gae_extracted_features.csv",
    tabular_csv="data/processed/ibm_aml_sliced_1m.csv",
    train_ratio=0.70,
    global_epochs=5,
    learning_rate=0.002,
    embedding_dim=16
):
    print("Starting Stage 3: Two-Pass Inductive Graph Autoencoder (GAE) Pipeline")

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    device_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'
    print(f"Compute Device : {device.type.upper()} ({device_name})")

    subgraph_files = sorted(glob.glob(os.path.join(subgraph_dir, "subgraph_win_*.pt")))
    total_windows = len(subgraph_files)
    if total_windows == 0:
        raise FileNotFoundError(f"No subgraph files (.pt) found in: {subgraph_dir}")

    # Strict chronological partition aligned with Stage 5's 70% transaction-row boundary:
    # Pass 1 trains ONLY on windows whose entire interval ends at or before the 70% row timestamp cutoff.
    if os.path.exists(tabular_csv):
        df_ts = pd.read_csv(tabular_csv, sep=';', usecols=['Timestamp'])
        cutoff_idx = int(len(df_ts) * train_ratio)
        train_cutoff_ts = pd.to_datetime(df_ts.iloc[cutoff_idx]['Timestamp'], format='mixed')
        train_files = []
        eval_files = []
        for pt_file in subgraph_files:
            meta_pt = torch.load(pt_file, weights_only=False)
            win_end = pd.to_datetime(meta_pt.end_time, format='mixed')
            if win_end <= train_cutoff_ts:
                train_files.append(pt_file)
            else:
                eval_files.append(pt_file)
        if not train_files:
            train_files = subgraph_files[:1]
            eval_files = subgraph_files[1:]
        print(f"Aligned Train Cutoff Timestamp (70% row boundary): {train_cutoff_ts}")
    else:
        num_train_windows = max(1, int(total_windows * train_ratio))
        train_files = subgraph_files[:num_train_windows]
        eval_files = subgraph_files[num_train_windows:]

    train_file_set = set(train_files)
    num_train_windows = len(train_files)

    print(f"Total Temporal Windows        : {total_windows}")
    print(f"Pass 1 Train Windows (Strict) : {num_train_windows} (Window 001 to {num_train_windows:03d})")
    print(f"Held-out Val/Test Windows     : {len(eval_files)} (Window {num_train_windows+1:03d} to {total_windows:03d})")
    print(f"Global Training Epochs        : {global_epochs}")
    print(f"Learning Rate                 : {learning_rate}")
    print(f"Embedding Latent Dimension    : {embedding_dim}")

    # Initialize GAE with GraphSAGE encoder
    encoder = GraphSAGEEncoder(in_channels=6, hidden_channels=32, out_channels=embedding_dim).to(device)
    model = GAE(encoder).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate, weight_decay=1e-5)

    total_start_time = time.time()

    # --- PASS 1: GLOBAL TRAINING ON TRAIN WINDOWS ONLY (ANTI-LEAKAGE) ---
    print("\n--- Executing Pass 1: Global Multi-Window Training (Train Windows Only) ---")
    model.train()
    for epoch in range(1, global_epochs + 1):
        t_epoch_start = time.time()
        epoch_losses = []

        for pt_file in train_files:
            data = torch.load(pt_file, weights_only=False)
            x = data.x.to(device)
            pos_edge_index = data.edge_index.to(device)

            optimizer.zero_grad()
            z = model.encode(x, pos_edge_index)
            loss = model.recon_loss(z, pos_edge_index)
            loss.backward()
            optimizer.step()

            epoch_losses.append(loss.item())

        avg_loss = np.mean(epoch_losses)
        epoch_duration = time.time() - t_epoch_start
        print(f"Global Epoch {epoch}/{global_epochs} | Mean Reconstruction Loss: {avg_loss:.4f} | Duration: {epoch_duration:.2f}s")

    # --- PASS 2: FROZEN INDUCTIVE INFERENCE FOR ALL WINDOWS (TRAIN, VAL, TEST) ---
    print("\n--- Executing Pass 2: Frozen Inductive Feature Extraction (All Windows) ---")
    print("Freezing GAE parameters. Zero gradient updates. Projecting all windows into aligned latent space...")
    model.eval()

    emb_cols = [f"emb_{i}" for i in range(embedding_dim)]
    extracted_records = []

    with torch.no_grad():
        for idx, pt_file in enumerate(subgraph_files, 1):
            t_win_start = time.time()
            data = torch.load(pt_file, weights_only=False)
            x = data.x.to(device)
            pos_edge_index = data.edge_index.to(device)

            # Inductive encoding with frozen weights
            z = model.encode(x, pos_edge_index)

            src = pos_edge_index[0]
            dst = pos_edge_index[1]
            z_src = z[src]
            z_dst = z[dst]

            # 1. Edge Reconstruction Anomaly Score: 1.0 - sigma(z_u^T * z_v)
            dot_product = torch.sum(z_src * z_dst, dim=-1)
            reconstructed_prob = torch.sigmoid(dot_product)
            anomaly_score = (1.0 - reconstructed_prob).cpu().numpy()

            # 2. Structural Edge Embedding via Hadamard Product: z_u (*) z_v
            edge_embedding = (z_src * z_dst).cpu().numpy()

            win_id = data.window_id
            tx_ids = data.edge_tx_id
            num_edges = len(tx_ids)

            win_df = pd.DataFrame(edge_embedding, columns=emb_cols)
            win_df.insert(0, 'TxID', tx_ids)
            win_df.insert(1, 'window_id', win_id)
            win_df.insert(2, 'anomaly_score', anomaly_score)

            extracted_records.append(win_df)

            if torch.cuda.is_available():
                torch.cuda.empty_cache()

            elapsed = time.time() - t_win_start
            split_tag = "TRAIN" if pt_file in train_file_set else "HELD-OUT"
            if idx <= 5 or idx % 5 == 0 or idx == total_windows:
                mean_anomaly = float(np.mean(anomaly_score))
                print(f"Window {win_id:03d}/{total_windows:03d} [{split_tag:8s}] | "
                      f"Edges: {num_edges:,} | Mean Anomaly: {mean_anomaly:.4f} | "
                      f"Duration: {elapsed:.2f}s")

    print("\nConcatenating extracted features across all temporal windows...")
    df_all_features = pd.concat(extracted_records, ignore_index=True)

    print(f"Saving extracted graph features to: {output_features_csv}...")
    os.makedirs(os.path.dirname(output_features_csv), exist_ok=True)
    df_all_features.to_csv(output_features_csv, sep=';', index=False)

    total_time = time.time() - total_start_time
    file_size_mb = os.path.getsize(output_features_csv) / (1024 * 1024)

    print("\n___STAGE 3 SUMMARY REPORT (TWO-PASS INDUCTIVE GAE)___")
    print(f"Total Extracted Edge Records  : {len(df_all_features):,} rows (including 50% overlap)")
    print(f"Unique Transactions Tracked   : {df_all_features['TxID'].nunique():,} TxIDs")
    print(f"Output Feature File           : {output_features_csv}")
    print(f"Feature Dimensions Generated  : 1 anomaly score + {embedding_dim} latent embeddings (17 graph features)")
    print(f"Mean Graph Anomaly Score      : {df_all_features['anomaly_score'].mean():.4f}")
    print(f"Extracted CSV File Size       : {file_size_mb:.2f} MB")
    print(f"Total Stage 3 Processing Time : {total_time:.2f} seconds")
    print("Stage 3 completed successfully. Latent space coordinates strictly aligned.\n")

if __name__ == "__main__":
    run_two_pass_inductive_gae()
