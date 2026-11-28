import os
import time
import shutil
import psutil
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    precision_recall_curve,
    confusion_matrix
)

plt.rcParams['font.family'] = 'sans-serif'
plt.rcParams['font.size'] = 10

def get_peak_ram_mb():
    process = psutil.Process()
    return round(process.memory_info().rss / (1024 * 1024), 2)

def find_calibrated_threshold(y_true, y_probs, min_recall=0.10):
    """
    Finds optimal decision threshold on validation set.
    Enforces a minimum recall constraint to prevent extreme tail overfitting.
    """
    precisions, recalls, thresholds = precision_recall_curve(y_true, y_probs)
    valid_mask = recalls[:-1] >= min_recall
    if np.any(valid_mask):
        f1_scores = (2 * precisions[:-1] * recalls[:-1]) / (precisions[:-1] + recalls[:-1] + 1e-8)
        valid_f1 = f1_scores[valid_mask]
        valid_thresh = thresholds[valid_mask]
        best_idx = np.argmax(valid_f1)
        return float(valid_thresh[best_idx])
    return 0.50

def evaluate_predictions(y_true, y_probs, threshold):
    y_pred = (y_probs >= threshold).astype(int)
    prec = precision_score(y_true, y_pred, zero_division=0)
    rec = recall_score(y_true, y_pred, zero_division=0)
    f1 = f1_score(y_true, y_pred, zero_division=0)
    roc_auc = roc_auc_score(y_true, y_probs)
    pr_auc = average_precision_score(y_true, y_probs)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
    return {
        "Precision": prec,
        "Recall": rec,
        "F1_Score": f1,
        "ROC_AUC": roc_auc,
        "PR_AUC": pr_auc,
        "TP": int(tp),
        "FP": int(fp),
        "FN": int(fn),
        "TN": int(tn),
        "Threshold": float(threshold)
    }

def prepare_features(df):
    print("Preparing 14 tabular features and GAE graph features...")
    ts = pd.to_datetime(df["Timestamp"], format="mixed")
    
    # 1. Temporal calendar features (Strictly cyclical, excluding 'day' to avoid shortcuts)
    df["hour"] = ts.dt.hour
    df["minute"] = ts.dt.minute
    df["dayofweek"] = ts.dt.dayofweek

    # 2. Transaction magnitude features & flow ratio
    amt_paid = df["Amount Paid"].astype(float)
    amt_received = df["Amount Received"].astype(float)
    df["log_amount_paid"] = np.log1p(amt_paid)
    df["log_amount_received"] = np.log1p(amt_received)
    df["amount_diff"] = df["log_amount_paid"] - df["log_amount_received"]
    df["flow_ratio"] = (amt_received + 1e-4) / (amt_paid + 1e-4)

    # 3. Entity interaction flags
    df["currency_mismatch"] = (df["Receiving Currency"] != df["Payment Currency"]).astype(int)
    df["same_bank"] = (df["From Bank"] == df["To Bank"]).astype(int)

    # 4. Categorical entity codes
    cat_columns = [
        "From Bank", "To Bank", "Receiving Currency", "Payment Currency", "Payment Format"
    ]
    for col in cat_columns:
        df[col + "_code"] = pd.Categorical(df[col]).codes

    tabular_cols = [
        "hour", "minute", "dayofweek", "flow_ratio",
        "log_amount_paid", "log_amount_received", "amount_diff",
        "currency_mismatch", "same_bank",
        "From Bank_code", "To Bank_code",
        "Receiving Currency_code", "Payment Currency_code", "Payment Format_code"
    ]

    emb_cols = [col for col in df.columns if col.startswith("emb_")]
    anomaly_col = ["anomaly_score"]

    return df, tabular_cols, anomaly_col, emb_cols

def save_ablation_plots(df_results, feature_importances, m4_cols, out_dir="reports/figures"):
    os.makedirs(out_dir, exist_ok=True)

    # Plot 1: 4-Tier Ablation Study Bar Chart
    models = df_results["Model"].tolist()
    metrics = ["Precision", "Recall", "F1_Score", "ROC_AUC", "PR_AUC"]
    x = np.arange(len(metrics))
    width = 0.18
    colors = ["#7f7f7f", "#2ca02c", "#ff7f0e", "#1f77b4"]

    fig, ax = plt.subplots(figsize=(11, 5.5), dpi=300)
    for i, model_name in enumerate(models):
        vals = [df_results.loc[df_results["Model"] == model_name, m].values[0] for m in metrics]
        rects = ax.bar(x + (i - 1.5) * width, vals, width, label=model_name, color=colors[i], alpha=0.9)
        for rect in rects:
            h = rect.get_height()
            if h > 0.005:
                ax.annotate(f"{h:.3f}",
                            xy=(rect.get_x() + rect.get_width() / 2, h),
                            xytext=(0, 2),
                            textcoords="offset points",
                            ha="center", va="bottom", fontsize=7, rotation=30)

    ax.set_ylabel("Score (0.0 to 1.0)")
    ax.set_title("Figure 4: 4-Tier Ablation Study - Baseline vs Intermediate vs Proposed Hybrid TW-GAE")
    ax.set_xticks(x)
    ax.set_xticklabels(["Precision", "Recall", "F1-Score", "ROC-AUC", "PR-AUC"], fontweight="bold")
    ax.set_ylim(0, 1.15)
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.legend(loc="upper right", frameon=True)

    fig.tight_layout()
    fig4_path = os.path.join(out_dir, "fig4_ablation_performance_comparison.png")
    plt.savefig(fig4_path, dpi=300)
    plt.close()

    # Plot 2: Top 15 Feature Importances in Full Hybrid Model (M4)
    idx_sorted = np.argsort(feature_importances)[::-1][:15]
    top_names = [m4_cols[i] for i in idx_sorted][::-1]
    top_vals = feature_importances[idx_sorted][::-1]
    bar_colors = ["#d62728" if ("emb_" in name or name == "anomaly_score") else "#1f77b4" for name in top_names]

    fig, ax = plt.subplots(figsize=(9, 6), dpi=300)
    ax.barh(top_names, top_vals, color=bar_colors, alpha=0.88)
    ax.set_xlabel("Gini Feature Importance Score")
    ax.set_title("Figure 5: Top 15 Feature Importances in M4 Proposed Hybrid (Red = GAE Graph Signal)")
    ax.grid(axis="x", linestyle="--", alpha=0.4)

    fig.tight_layout()
    fig5_path = os.path.join(out_dir, "fig5_top_feature_importances.png")
    plt.savefig(fig5_path, dpi=300)
    plt.close()

    # Mirror copy to presentation_materials
    pres_dir = "presentation_materials"
    if os.path.exists(pres_dir):
        shutil.copy(fig4_path, os.path.join(pres_dir, "04_ablation_performance_comparison.png"))
        shutil.copy(fig5_path, os.path.join(pres_dir, "05_top_feature_importances.png"))

    print(f"Saved IEEE evaluation figures to {fig4_path} and {fig5_path}")

def run_stage5_ablation_study(
    fused_csv="data/processed/ibm_aml_fused_features.csv",
    metrics_out_csv="reports/stage5_evaluation_metrics.csv"
):
    print("Starting Stage 5: 4-Tier Ablation Study and Hardware Benchmark")
    t_start_total = time.time()

    if not os.path.exists(fused_csv):
        raise FileNotFoundError(f"Fused dataset not found: {fused_csv}")

    print(f"Loading fused dataset from {fused_csv}...")
    df = pd.read_csv(fused_csv, sep=";")
    df, tabular_cols, anomaly_col, emb_cols = prepare_features(df)

    y = df["Is Laundering"].values.astype(int)
    n_total = len(df)

    # 1. Chronological Split (70% Train : 15% Validation : 15% Test)
    idx_train_end = int(n_total * 0.70)
    idx_val_end = int(n_total * 0.85)

    y_train = y[:idx_train_end]
    y_val = y[idx_train_end:idx_val_end]
    y_test = y[idx_val_end:]

    print(f"Chronological Split: Train={idx_train_end:,} | Val={idx_val_end - idx_train_end:,} | Test={n_total - idx_val_end:,}")
    print(f"Fraud Distribution : Train={int(y_train.sum())} | Val={int(y_val.sum())} | Test={int(y_test.sum())}")

    # 2. Balanced Training Sampling (1:50 representative ratio)
    pos_train_indices = np.where(y_train == 1)[0]
    neg_train_indices = np.where(y_train == 0)[0]
    rng = np.random.default_rng(42)
    sample_size = min(len(neg_train_indices), len(pos_train_indices) * 50)
    sampled_neg = rng.choice(neg_train_indices, size=sample_size, replace=False)
    balanced_train_indices = np.concatenate([pos_train_indices, sampled_neg])
    rng.shuffle(balanced_train_indices)

    y_train_balanced = y_train[balanced_train_indices]
    print(f"Training on balanced set: {len(balanced_train_indices):,} rows ({len(pos_train_indices)} fraud, {len(sampled_neg)} normal)")

    # 3. Define 4-Tier Feature Sets (14 Tabular, 15 Tab+Anomaly, 30 Tab+Emb, 31 Full Hybrid)
    m1_cols = tabular_cols
    m2_cols = tabular_cols + anomaly_col
    m3_cols = tabular_cols + emb_cols
    m4_cols = tabular_cols + anomaly_col + emb_cols

    models_config = [
        ("M1 (Baseline Tabular RF)", m1_cols, 14),
        ("M2 (Ablation A: +Anomaly)", m2_cols, 15),
        ("M3 (Ablation B: +Embeddings)", m3_cols, 30),
        ("M4 (Proposed Full Hybrid)", m4_cols, 31)
    ]

    results_records = []
    trained_models = {}

    print("\nExecuting 4-Tier Ablation Model Training and Evaluation...")
    for model_name, feature_cols, expected_num_feats in models_config:
        print(f"\n--- Training {model_name} ({len(feature_cols)} features) ---")
        
        # Prepare feature matrices
        X_train_sub = df[feature_cols].iloc[:idx_train_end].iloc[balanced_train_indices].values.astype(np.float32)
        X_val_sub = df[feature_cols].iloc[idx_train_end:idx_val_end].values.astype(np.float32)
        X_test_sub = df[feature_cols].iloc[idx_val_end:].values.astype(np.float32)

        # Train Random Forest with balanced subsampling
        t0 = time.time()
        rf = RandomForestClassifier(
            n_estimators=150,
            max_depth=16,
            class_weight="balanced_subsample",
            random_state=42,
            n_jobs=-1
        )
        rf.fit(X_train_sub, y_train_balanced)
        train_time = round(time.time() - t0, 2)

        # Calibration on 15% Validation Set (Robust F1 with min_recall constraint)
        val_probs = rf.predict_proba(X_val_sub)[:, 1]
        calibrated_threshold = find_calibrated_threshold(y_val, val_probs, min_recall=0.10)

        # Inference on 15% Test Set with Latency Benchmarking
        t_lat_start = time.perf_counter()
        test_probs = rf.predict_proba(X_test_sub)[:, 1]
        t_lat_end = time.perf_counter()
        
        test_size = len(y_test)
        latency_per_10k_ms = round(((t_lat_end - t_lat_start) / test_size) * 10000 * 1000, 2)
        peak_ram_mb = get_peak_ram_mb()

        # Evaluate Metrics on Test Set
        metrics = evaluate_predictions(y_test, test_probs, calibrated_threshold)
        metrics["Model"] = model_name
        metrics["Features_Count"] = len(feature_cols)
        metrics["Train_Time_Sec"] = train_time
        metrics["Latency_per_10k_ms"] = latency_per_10k_ms
        metrics["Peak_RAM_MB"] = peak_ram_mb

        results_records.append(metrics)
        trained_models[model_name] = rf

        print(f"Results for {model_name}:")
        print(f"  Precision: {metrics['Precision']:.4f} | Recall: {metrics['Recall']:.4f} | F1-Score: {metrics['F1_Score']:.4f}")
        print(f"  ROC-AUC  : {metrics['ROC_AUC']:.4f} | PR-AUC: {metrics['PR_AUC']:.4f} | Calibrated Threshold: {calibrated_threshold:.4f}")
        print(f"  Peak RAM : {peak_ram_mb:.1f} MB | Inference Latency: {latency_per_10k_ms:.2f} ms/10k tx")

    # 4. Save Metrics Summary CSV
    cols_order = [
        "Model", "Features_Count", "Precision", "Recall", "F1_Score", "ROC_AUC", "PR_AUC",
        "TP", "FP", "FN", "TN", "Threshold", "Train_Time_Sec", "Latency_per_10k_ms", "Peak_RAM_MB"
    ]
    df_results = pd.DataFrame(results_records)[cols_order]
    os.makedirs(os.path.dirname(metrics_out_csv), exist_ok=True)
    df_results.to_csv(metrics_out_csv, index=False)

    # 5. Save Plots
    save_ablation_plots(
        df_results=df_results,
        feature_importances=trained_models["M4 (Proposed Full Hybrid)"].feature_importances_,
        m4_cols=m4_cols
    )

    # 6. Print Summary Table
    print("\n___STAGE 5 SUMMARY REPORT (4-TIER ABLATION)___")
    print(df_results[["Model", "Features_Count", "Precision", "Recall", "F1_Score", "ROC_AUC", "PR_AUC", "Peak_RAM_MB"]].to_string(index=False))
    
    m1_f1 = df_results.loc[0, "F1_Score"]
    m4_f1 = df_results.loc[3, "F1_Score"]
    m1_pr = df_results.loc[0, "PR_AUC"]
    m4_pr = df_results.loc[3, "PR_AUC"]
    m4_roc = df_results.loc[3, "ROC_AUC"]
    m1_roc = df_results.loc[0, "ROC_AUC"]

    print(f"\nNet ROC-AUC Gain (M4 vs M1) : {(m4_roc - m1_roc) * 100:+.2f}% points (Peak: {m4_roc:.4f})")
    print(f"Net PR-AUC Gain (M4 vs M1)  : {(m4_pr - m1_pr) * 100:+.2f}% points")
    print(f"Net F1-Score Gain (M4 vs M1): {(m4_f1 - m1_f1) * 100:+.2f}% points")
    print(f"Metrics CSV Saved Path      : {metrics_out_csv}")
    print(f"Total Stage 5 Runtime       : {time.time() - t_start_total:.2f} seconds")
    print("Stage 5 completed. Full Two-Stage Hybrid evaluation finished.\n")

if __name__ == "__main__":
    run_stage5_ablation_study()
