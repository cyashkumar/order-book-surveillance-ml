import asyncio
import json
import websockets
import pandas as pd
from datetime import datetime

# Binance WebSocket URL for live BTC/USDT top 20 order book levels
URL = "wss://stream.binance.com:9443/ws/btcusdt@depth20@100ms"

raw_snapshots = []

async def stream_order_book():
    print("Connecting to live BTC/USDT market stream...")
    async with websockets.connect(URL) as ws:
        print("Connected! Collecting 100 live snapshots...\n")
        
        while len(raw_snapshots) < 100:
            msg = await ws.recv()
            data = json.loads(msg)
            
            timestamp = datetime.now().isoformat()
            bids = data['bids']  # [[price, quantity], ...]
            asks = data['asks']  # [[price, quantity], ...]
            
            snapshot = {
                "timestamp": timestamp,
                "best_bid_price": float(bids[0][0]),
                "best_bid_qty": float(bids[0][1]),
                "best_ask_price": float(asks[0][0]),
                "best_ask_qty": float(asks[0][1]),
                "total_bid_vol_10": sum(float(b[1]) for b in bids[:10]),
                "total_ask_vol_10": sum(float(a[1]) for a in asks[:10])
            }
            
            raw_snapshots.append(snapshot)
            print(f"Snapshot #{len(raw_snapshots)} | Bid: ${snapshot['best_bid_price']} | Ask: ${snapshot['best_ask_price']}")

asyncio.run(stream_order_book())

# Save to CSV
df = pd.DataFrame(raw_snapshots)
df.to_csv("order_book_data.csv", index=False)
print("\nSaved 100 snapshots to 'order_book_data.csv'!")