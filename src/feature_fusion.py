import os
import time
import polars as pl

def run_feature_fusion(
    tabular_csv="data/processed/ibm_aml_sliced_1m.csv",
    gae_features_csv="data/processed/gae_extracted_features.csv",
    output_fused_csv="data/processed/ibm_aml_fused_features.csv",
    pool_mode="max"
):
    print("Starting Stage 4: Feature Fusion and Overlap Aggregation")
    start_time = time.time()

    if not os.path.exists(tabular_csv):
        raise FileNotFoundError(f"Tabular file not found: {tabular_csv}")
    if not os.path.exists(gae_features_csv):
        raise FileNotFoundError(f"GAE features file not found: {gae_features_csv}")

    print(f"Reading GAE extracted features from {gae_features_csv}...")
    df_gae = pl.read_csv(gae_features_csv, separator=';')
    raw_gae_rows = len(df_gae)

    emb_cols = [col for col in df_gae.columns if col.startswith("emb_")]

    print(f"Aggregating overlapping window instances per TxID (pool_mode={pool_mode}, matching Flowchart Max-Pooling)...")
    agg_exprs = [pl.col("anomaly_score").max().alias("anomaly_score")]
    for col in emb_cols:
        if pool_mode == "max":
            agg_exprs.append(pl.col(col).max().alias(col))
        else:
            agg_exprs.append(pl.col(col).mean().alias(col))

    df_gae_unique = df_gae.group_by("TxID").agg(agg_exprs)
    del df_gae

    print(f"Reading original tabular transactions from {tabular_csv}...")
    df_tab = pl.read_csv(tabular_csv, separator=';')

    print("Merging tabular features with aggregated graph features on TxID (preserving chronological order)...")
    df_fused = df_tab.join(df_gae_unique, on="TxID", how="inner", maintain_order="left").sort("TxID")
    del df_tab, df_gae_unique

    os.makedirs(os.path.dirname(output_fused_csv), exist_ok=True)
    print(f"Saving fused dataset to {output_fused_csv}...")
    df_fused.write_csv(output_fused_csv, separator=';')

    elapsed = time.time() - start_time
    file_size_mb = os.path.getsize(output_fused_csv) / (1024 * 1024)
    fraud_count = int(df_fused["Is Laundering"].sum())

    print("\n___STAGE 4 SUMMARY REPORT___")
    print(f"Raw GAE Edge Instances    : {raw_gae_rows:,} rows")
    print(f"Unique Aggregated TxIDs   : {len(df_fused):,} transactions")
    print(f"Confirmed Laundering Cases: {fraud_count:,} transactions")
    print(f"Total Columns in Fused Set: {df_fused.shape[1]} columns")
    print(f"Output File Size          : {file_size_mb:.2f} MB")
    print(f"Computation Time          : {elapsed:.2f} seconds")
    print(f"Saved Path                : {output_fused_csv}")
    print("Stage 4 completed. Ready for Stage 5 (Random Forest Classification).\n")

if __name__ == "__main__":
    run_feature_fusion()
