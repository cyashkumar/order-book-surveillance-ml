import time
import polars as pl

t0 = time.perf_counter()
print("Loading 'order_book_data.csv' via Polars...")
df = pl.read_csv("order_book_data.csv")

# Compute Market Microstructure Signals & Advanced Metrics
df_features = df.with_columns([
    # 1. Spread (Ask Price - Bid Price)
    (pl.col("best_ask_price") - pl.col("best_bid_price")).alias("spread"),
    
    # 2. Mid-Price
    ((pl.col("best_ask_price") + pl.col("best_bid_price")) / 2.0).alias("mid_price"),
    
    # 3. Order Book Imbalance (OBI)
    (
        (pl.col("total_bid_vol_10") - pl.col("total_ask_vol_10")) / 
        (pl.col("total_bid_vol_10") + pl.col("total_ask_vol_10") + 1e-5)
    ).alias("order_book_imbalance"),
    
    # 4. Volume Ratio
    (pl.col("total_bid_vol_10") / (pl.col("total_ask_vol_10") + 1e-5)).alias("volume_ratio"),
    
    # 5. Relative Spread (Proportional liquidity cost)
    (
        (pl.col("best_ask_price") - pl.col("best_bid_price")) / 
        ((pl.col("best_ask_price") + pl.col("best_bid_price")) / 2.0 + 1e-5)
    ).alias("relative_spread"),
    
    # 6. Order Flow / Cancellation Proxies (Snapshot volume deltas)
    (pl.col("total_bid_vol_10").diff()).alias("bid_volume_delta"),
    (pl.col("total_ask_vol_10").diff()).alias("ask_volume_delta"),
])

df_features = df_features.fill_null(0)

# 7. Rolling Microstructure Momentum (Smoothing OBI over a 5-tick window)
df_features = df_features.with_columns([
