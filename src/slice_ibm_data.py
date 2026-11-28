import os
import time
import polars as pl

def slice_and_prepare_ibm(
    file_input="data/raw/HI-Small_Trans.csv",
    file_output="data/processed/ibm_aml_sliced_1m.csv",
    n_rows=1000000
):
    print("Starting Stage 1: Global Chronological Slicing (1,000,000 Transactions)")
    t0 = time.time()

    if not os.path.exists(file_input):
        raise FileNotFoundError(f"Raw transaction file not found: {file_input}")

    raw_columns = [
        "Timestamp", "From Bank", "From_Account", "To Bank", "To_Account",
        "Amount Received", "Receiving Currency", "Amount Paid", "Payment Currency",
        "Payment Format", "Is Laundering"
    ]

    print(f"Reading and scanning raw dataset from: {file_input}...")
    df = pl.read_csv(
        file_input,
        has_header=False,
        skip_rows=1,
        new_columns=raw_columns
    )
    total_raw_rows = len(df)
    print(f"Loaded {total_raw_rows:,} raw transactions into memory.")

    print("Parsing timestamps and performing full global chronological sort...")
    ts_cleaned = pl.col("Timestamp").str.strip_chars()
    ts_parsed = pl.coalesce([
        ts_cleaned.str.to_datetime("%Y/%m/%d %H:%M:%S", strict=False),
        ts_cleaned.str.to_datetime("%Y/%m/%d %H:%M", strict=False),
        ts_cleaned.str.to_datetime("%Y-%m-%d %H:%M:%S", strict=False),
        ts_cleaned.str.to_datetime("%Y-%m-%d %H:%M", strict=False),
    ])

    df = df.with_columns(ts_parsed.alias("Timestamp_dt"))
    df = df.sort("Timestamp_dt")

    print(f"Extracting first {n_rows:,} continuous chronological transactions...")
    df_sliced = df.head(n_rows)

    print("Generating Composite Node IDs and unique TxID join keys...")
    df_sliced = df_sliced.with_columns([
        df_sliced["Timestamp_dt"].dt.strftime("%Y-%m-%d %H:%M:%S").alias("Timestamp"),
        (pl.col("From Bank").cast(pl.String) + "_" + pl.col("From_Account").cast(pl.String)).alias("From_Node"),
        (pl.col("To Bank").cast(pl.String) + "_" + pl.col("To_Account").cast(pl.String)).alias("To_Node"),
        pl.concat_str([pl.lit("TX_IBM_"), pl.int_range(0, pl.len()).cast(pl.String).str.zfill(7)]).alias("TxID")
    ])

    final_columns = [
        "Timestamp", "From Bank", "From_Account", "To Bank", "To_Account",
        "Amount Received", "Receiving Currency", "Amount Paid", "Payment Currency",
        "Payment Format", "Is Laundering", "From_Node", "To_Node", "TxID"
    ]
    df_sliced = df_sliced.select(final_columns)

    os.makedirs(os.path.dirname(file_output), exist_ok=True)
    print(f"Writing sliced dataset to {file_output}...")
    df_sliced.write_csv(file_output, separator=';')

    elapsed = time.time() - t0
    min_time = df_sliced["Timestamp"].min()
    max_time = df_sliced["Timestamp"].max()
    num_from = df_sliced["From_Node"].n_unique()
    num_to = df_sliced["To_Node"].n_unique()
    fraud_count = int(df_sliced["Is Laundering"].sum())
    fraud_pct = (fraud_count / len(df_sliced)) * 100

    print("\n___STAGE 1 SUMMARY REPORT (GLOBAL CHRONOLOGICAL SLICE)___")
    print(f"Total Transactions Sliced : {len(df_sliced):,}")
    print(f"Continuous Time Range     : {min_time} to {max_time}")
    print(f"Unique Source Entities    : {num_from:,}")
    print(f"Unique Target Entities    : {num_to:,}")
    print(f"Confirmed Money Laundering: {fraud_count:,} transactions")
    print(f"Minority Class Ratio      : {fraud_pct:.4f}%")
    print(f"Output File Path          : {file_output}")
    print(f"Stage 1 Runtime           : {elapsed:.2f} seconds")
    print("Stage 1 completed successfully.")

if __name__ == "__main__":
    slice_and_prepare_ibm()
