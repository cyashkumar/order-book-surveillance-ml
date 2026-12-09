import asyncio
import json
import time
import websockets
import pandas as pd
from datetime import datetime

# Binance WebSocket URL for live BTC/USDT top 20 order book levels
URL = "wss://stream.binance.com:9443/ws/btcusdt@depth20@100ms"
TARGET_SNAPSHOTS = 3000  # ~5 minutes at 100ms intervals

raw_snapshots = []

async def stream_order_book():
    print(f"Connecting to live BTC/USDT market stream (target: {TARGET_SNAPSHOTS} snapshots)...")
    start_time = time.perf_counter()
    async with websockets.connect(URL) as ws:
        print("Connected! Streaming L2 order book snapshots...\n")
        
        while len(raw_snapshots) < TARGET_SNAPSHOTS:
            t0 = time.perf_counter()
            msg = await ws.recv()
            data = json.loads(msg)
            
            timestamp = datetime.now().isoformat()
            bids = data['bids']  # [[price, quantity], ...]
            asks = data['asks']  # [[price, quantity], ...]
            
            parse_ms = (time.perf_counter() - t0) * 1000.0
            
            snapshot = {
                "timestamp": timestamp,
                "best_bid_price": float(bids[0][0]),
                "best_bid_qty": float(bids[0][1]),
                "best_ask_price": float(asks[0][0]),
                "best_ask_qty": float(asks[0][1]),
                "total_bid_vol_10": sum(float(b[1]) for b in bids[:10]),
                "total_ask_vol_10": sum(float(a[1]) for a in asks[:10]),
                "parse_latency_ms": round(parse_ms, 4)
            }
            
            raw_snapshots.append(snapshot)
            if len(raw_snapshots) % 250 == 0:
                elapsed = time.perf_counter() - start_time
                rate = len(raw_snapshots) / elapsed
                print(f"Snapshot #{len(raw_snapshots)}/{TARGET_SNAPSHOTS} | Rate: {rate:.1f} ticks/s | Mid: ${(snapshot['best_bid_price']+snapshot['best_ask_price'])/2:,.2f}")

    total_elapsed = time.perf_counter() - start_time
    df = pd.DataFrame(raw_snapshots)
    df.to_csv("order_book_data.csv", index=False)
    print(f"\nSaved {len(raw_snapshots)} snapshots to 'order_book_data.csv' in {total_elapsed:.2f}s ({len(raw_snapshots)/total_elapsed:.1f} ticks/sec)!")
    print(f"Mean JSON parse latency: {df['parse_latency_ms'].mean():.4f} ms | P95: {df['parse_latency_ms'].quantile(0.95):.4f} ms")

if __name__ == "__main__":
    asyncio.run(stream_order_book())
