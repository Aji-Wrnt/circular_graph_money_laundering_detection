import gc
import os
import sys
import json
import time
import shutil
import psutil
import argparse
import subprocess
import torch
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from datetime import timedelta
from torch_geometric.data import Data
from torch_geometric.nn import GAE, SAGEConv

plt.rcParams['font.family'] = 'sans-serif'
plt.rcParams['font.size'] = 10

class GraphSAGEEncoder(torch.nn.Module):
    def __init__(self, in_channels=6, hidden_channels=32, out_channels=16):
        super().__init__()
        self.conv1 = SAGEConv(in_channels, hidden_channels)
        self.act1 = torch.nn.PReLU()
        self.conv2 = SAGEConv(hidden_channels, out_channels)

    def forward(self, x, edge_index):
        h = self.conv1(x, edge_index)
        h = self.act1(h)
        return self.conv2(h, edge_index)

def measure_process_peak_memory():
    process = psutil.Process()
    mem = process.memory_info()
    ram_mb = getattr(mem, "peak_wset", mem.rss) / (1024 * 1024)
    vram_mb = torch.cuda.max_memory_allocated() / (1024 * 1024) if torch.cuda.is_available() else 0.0
    return ram_mb, vram_mb, (ram_mb + vram_mb)

# --- WORKER FUNCTIONS EXECUTED IN SEPARATE ISOLATED SUBPROCESS ---
def worker_measure_static(csv_path, scale):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    df_slice = pd.read_csv(csv_path, sep=';', nrows=scale)
    
    t0 = time.time()
    try:
        nodes = pd.concat([df_slice['From_Node'], df_slice['To_Node']]).unique()
        node2idx = {node: idx for idx, node in enumerate(nodes)}
        num_nodes = len(nodes)

        src = df_slice['From_Node'].map(node2idx).values
        dst = df_slice['To_Node'].map(node2idx).values
        edge_index = torch.tensor(np.vstack([src, dst]), dtype=torch.long)

        in_deg = np.bincount(dst, minlength=num_nodes).astype(np.float32)
        out_deg = np.bincount(src, minlength=num_nodes).astype(np.float32)
        amt = df_slice['Amount Paid'].values.astype(np.float32)
        amt_in = np.bincount(dst, weights=amt, minlength=num_nodes)
        amt_out = np.bincount(src, weights=amt, minlength=num_nodes)
        amt_in_log = np.log1p(amt_in)
        amt_out_log = np.log1p(amt_out)
        net_flow = amt_in_log - amt_out_log
        flow_ratio = amt_in_log / (amt_out_log + 1e-4)
        x_raw = np.column_stack([in_deg, out_deg, amt_in_log, amt_out_log, net_flow, flow_ratio])
        x_tensor = torch.tensor(x_raw, dtype=torch.float32)

        data = Data(x=x_tensor, edge_index=edge_index)

        encoder = GraphSAGEEncoder(in_channels=6, hidden_channels=32, out_channels=16).to(device)
        model = GAE(encoder).to(device)

        x_dev = data.x.to(device)
        edges_dev = data.edge_index.to(device)

        z = model.encode(x_dev, edges_dev)
        loss = model.recon_loss(z, edges_dev)
        
        ram_mb, vram_mb, total_mb = measure_process_peak_memory()
        elapsed = time.time() - t0
        return {"status": f"Success ({elapsed:.2f}s)", "peak_total_mb": total_mb, "ram_mb": ram_mb, "vram_mb": vram_mb}
    except Exception as e:
        return {"status": f"Error: {str(e)}", "peak_total_mb": None, "ram_mb": None, "vram_mb": None}

def _encode_tw_window(sub, model, device):
    nodes = pd.concat([sub['From_Node'], sub['To_Node']]).unique()
    node2idx = {node: idx for idx, node in enumerate(nodes)}
    num_nodes = len(nodes)

    src = sub['From_Node'].map(node2idx).values
    dst = sub['To_Node'].map(node2idx).values
    edge_index = torch.tensor(np.vstack([src, dst]), dtype=torch.long).to(device)

    in_deg = np.bincount(dst, minlength=num_nodes).astype(np.float32)
    out_deg = np.bincount(src, minlength=num_nodes).astype(np.float32)
    amt = sub['Amount Paid'].values.astype(np.float32)
    amt_in = np.bincount(dst, weights=amt, minlength=num_nodes)
    amt_out = np.bincount(src, weights=amt, minlength=num_nodes)
    amt_in_log = np.log1p(amt_in)
    amt_out_log = np.log1p(amt_out)
    net_flow = amt_in_log - amt_out_log
    flow_ratio = amt_in_log / (amt_out_log + 1e-4)
    x_raw = np.column_stack([in_deg, out_deg, amt_in_log, amt_out_log, net_flow, flow_ratio])
    x_dev = torch.tensor(x_raw, dtype=torch.float32).to(device)

    with torch.no_grad():
        z = model.encode(x_dev, edge_index)

    del x_dev, edge_index, z
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

def worker_measure_tw_gae(csv_path, scale):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    w_len = timedelta(minutes=60)
    w_stride = timedelta(minutes=30)

    encoder = GraphSAGEEncoder(in_channels=6, hidden_channels=32, out_channels=16).to(device)
    model = GAE(encoder).to(device)
    model.eval()

    t0 = time.time()
    max_total_mb = 0.0
    waktu_saat_ini = None
    buffer_df = pd.DataFrame()
    max_ts_seen = None

    usecols = ['Timestamp', 'From_Node', 'To_Node', 'Amount Paid']
    chunk_iter = pd.read_csv(csv_path, sep=';', usecols=usecols, nrows=scale, chunksize=25000)

    for chunk in chunk_iter:
        chunk['Timestamp'] = pd.to_datetime(chunk['Timestamp'], format='mixed')
        if waktu_saat_ini is None:
            waktu_saat_ini = chunk['Timestamp'].min()
        buffer_df = chunk if buffer_df.empty else pd.concat([buffer_df, chunk], ignore_index=True)
        max_ts_seen = buffer_df['Timestamp'].max()

        # Process all complete windows whose end boundary has been reached in the stream
        while waktu_saat_ini + w_len <= max_ts_seen:
            batas_akhir = waktu_saat_ini + w_len
            mask = (buffer_df['Timestamp'] >= waktu_saat_ini) & (buffer_df['Timestamp'] < batas_akhir)
            sub = buffer_df[mask]
            if len(sub) >= 3:
                _encode_tw_window(sub, model, device)
                _, _, cur_total_mb = measure_process_peak_memory()
                if cur_total_mb > max_total_mb:
                    max_total_mb = cur_total_mb

            waktu_saat_ini += w_stride
            buffer_df = buffer_df[buffer_df['Timestamp'] >= waktu_saat_ini]
            gc.collect()

    # Flush remaining tail windows
    if max_ts_seen is not None:
        while waktu_saat_ini < max_ts_seen:
            batas_akhir = waktu_saat_ini + w_len
            mask = (buffer_df['Timestamp'] >= waktu_saat_ini) & (buffer_df['Timestamp'] < batas_akhir)
            sub = buffer_df[mask]
            if len(sub) >= 3:
                _encode_tw_window(sub, model, device)
                _, _, cur_total_mb = measure_process_peak_memory()
                if cur_total_mb > max_total_mb:
                    max_total_mb = cur_total_mb

            waktu_saat_ini += w_stride
            buffer_df = buffer_df[buffer_df['Timestamp'] >= waktu_saat_ini]

    ram_mb, vram_mb, total_mb = measure_process_peak_memory()
    elapsed = time.time() - t0
    peak_val = max(max_total_mb, total_mb)
    return {"status": f"Success ({elapsed:.2f}s)", "peak_total_mb": peak_val, "ram_mb": ram_mb, "vram_mb": vram_mb}

# --- MASTER BENCHMARK CONTROLLER (SPAWNS CLEAN SUBPROCESSES) ---
def run_scalability_benchmark(
    dataset_csv="data/processed/ibm_aml_sliced_1m.csv",
    out_figure="reports/figures/fig6_memory_scalability_benchmark.png",
    out_csv="reports/memory_scalability_benchmark.csv"
):
    print("Starting Isolated Subprocess Memory Scalability Benchmark: Static Graph vs Proposed TW-GAE")
    scales = [25000, 50000, 100000, 200000, 350000, 500000, 750000, 1000000]
    
    benchmark_records = []
    py_executable = sys.executable

    print("\nRunning clean isolated subprocess benchmark for each scale...")
    for scale in scales:
        print(f"\n--- Testing Scale: {scale:,} transactions ---")
        
        # 1. Measure Static Graph in separate subprocess
        cmd_static = [py_executable, __file__, "--mode", "static", "--scale", str(scale), "--csv", dataset_csv]
        res_static = subprocess.run(cmd_static, capture_output=True, text=True)
        try:
            out_static = json.loads(res_static.stdout.strip())
            static_mem = out_static["peak_total_mb"]
            static_status = out_static["status"]
        except Exception:
            static_mem = np.nan
            static_status = f"Failed/OOM ({res_static.stderr.strip()[:60]})"

        # 2. Measure TW-GAE in separate subprocess
        cmd_tw = [py_executable, __file__, "--mode", "tw_gae", "--scale", str(scale), "--csv", dataset_csv]
        res_tw = subprocess.run(cmd_tw, capture_output=True, text=True)
        try:
            out_tw = json.loads(res_tw.stdout.strip())
            tw_mem = out_tw["peak_total_mb"]
            tw_status = out_tw["status"]
        except Exception:
            tw_mem = np.nan
            tw_status = f"Failed ({res_tw.stderr.strip()[:60]})"

        print(f"  Static Monolithic: {static_mem:.1f} MB [{static_status}]" if static_mem else f"  Static Monolithic: OOM/Error [{static_status}]")
        print(f"  Proposed TW-GAE  : {tw_mem:.1f} MB [{tw_status}]" if tw_mem else f"  Proposed TW-GAE  : Failed [{tw_status}]")

        benchmark_records.append({
            "Transaction_Volume": scale,
            "Static_Graph_Memory_MB": round(static_mem, 2) if static_mem else np.nan,
            "TW_GAE_Memory_MB": round(tw_mem, 2) if tw_mem else np.nan,
            "Static_Status": static_status,
            "TW_GAE_Status": tw_status
        })

    # Save benchmark CSV
    df_bench = pd.DataFrame(benchmark_records)
    os.makedirs(os.path.dirname(out_csv), exist_ok=True)
    df_bench.to_csv(out_csv, index=False)

    # Plot Dual Scalability Curves
    os.makedirs(os.path.dirname(out_figure), exist_ok=True)
    fig, ax = plt.subplots(figsize=(9, 5.5), dpi=300)

    x_vals = df_bench["Transaction_Volume"]
    static_y = df_bench["Static_Graph_Memory_MB"]
    tw_y = df_bench["TW_GAE_Memory_MB"]

    # Plot TW-GAE (Dynamic bounded O(1) Memory)
    ax.plot(x_vals, tw_y, marker='s', color='#1f77b4', linewidth=2.5, markersize=6,
            label='Proposed TW-GAE (Bounded O(1) Memory)')

    # Plot Static Graph
    ax.plot(x_vals, static_y, marker='o', color='#d62728', linewidth=2.2, markersize=6,
            label='Static Monolithic GAE (Unbounded O(|V|+|E|))')

    # Annotate Memory Gap
    gap_1m = static_y.iloc[-1] - tw_y.iloc[-1]
    pct_reduction = (gap_1m / static_y.iloc[-1]) * 100
    ax.annotate(f'Empirical Memory Reduction: ~{pct_reduction:.1f}%\n({gap_1m:.0f} MB Saved at 1M Scale)',
                xy=(1000000, tw_y.iloc[-1]),
                xytext=(550000, tw_y.iloc[-1] + 350),
                arrowprops=dict(facecolor='#1f77b4', shrink=0.08, width=1.5, headwidth=6),
                fontsize=9, fontweight='bold', color='#1f77b4',
                bbox=dict(boxstyle='round,pad=0.4', facecolor='#e0f2fe', edgecolor='#38bdf8'))

    ax.set_xlabel('Transaction Volume (Continuous Chronological Stream)', fontweight='bold')
    ax.set_ylabel('Peak Total Memory (RAM + VRAM in MB)', fontweight='bold')
    ax.set_title('Figure 6: Memory Scalability Benchmark - Static Monolithic Graph vs Proposed TW-GAE', fontsize=11, fontweight='bold')
    ax.grid(True, linestyle='--', alpha=0.5)
    ax.legend(loc='upper left', frameon=True)
    ax.set_xlim(0, 1050000)
    ax.set_ylim(0, max(static_y.max() * 1.25, 2200))

    ax.set_xticks(scales)
    ax.set_xticklabels([f"{s//1000}k" if s < 1000000 else "1M" for s in scales])

    fig.tight_layout()
    plt.savefig(out_figure, dpi=300)
    plt.close()

    # Mirror copy to presentation_materials
    pres_dir = "presentation_materials"
    if os.path.exists(pres_dir):
        shutil.copy(out_figure, os.path.join(pres_dir, "06_memory_scalability_benchmark.png"))

    print(f"\n___MEMORY SCALABILITY BENCHMARK REPORT___")
    print(df_bench[["Transaction_Volume", "Static_Graph_Memory_MB", "TW_GAE_Memory_MB", "Static_Status"]].to_string(index=False))
    print(f"\nSaved Figure to : {out_figure}")
    print(f"Saved CSV to    : {out_csv}")
    print("Benchmark complete successfully.\n")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", type=str, choices=["master", "static", "tw_gae"], default="master")
    parser.add_argument("--scale", type=int, default=100000)
    parser.add_argument("--csv", type=str, default="data/processed/ibm_aml_sliced_1m.csv")
    args = parser.parse_args()

    if args.mode == "static":
        res = worker_measure_static(args.csv, args.scale)
        print(json.dumps(res))
    elif args.mode == "tw_gae":
        res = worker_measure_tw_gae(args.csv, args.scale)
        print(json.dumps(res))
    else:
        run_scalability_benchmark()
