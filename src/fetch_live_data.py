import ccxt
import pandas as pd
import mplfinance as mpf
from pathlib import Path

# Configuration
SYMBOL = 'BTC/USDT'
TIMEFRAME = '15m'
LIMIT = 100
OUTPUT_PATH = Path("live_chart.png")

def fetch_and_plot():
    print(f"Fetching {SYMBOL} {TIMEFRAME} data from Gate.io...")
    
    try:
        exchange = ccxt.gateio()
        ohlcv = exchange.fetch_ohlcv(SYMBOL, TIMEFRAME, limit=LIMIT)
        
        # Convert to DataFrame
        df = pd.DataFrame(ohlcv, columns=['timestamp', 'open', 'high', 'low', 'close', 'volume'])
        df['timestamp'] = pd.to_datetime(df['timestamp'], unit='ms')
        df.set_index('timestamp', inplace=True)
        
        print(f"Fetched {len(df)} candles. Last close: {df['close'].iloc[-1]}")

        # Style Configuration to match Abu/Brooks charts
        # White background, black/white candles
        mc = mpf.make_marketcolors(
            up='white', down='black', 
            edge='black', wick='black', 
            volume='gray'
        )
        s = mpf.make_mpf_style(marketcolors=mc, gridstyle=':', rc={'axes.facecolor': 'white'})

        # Plotting
        print(f"Generating chart to {OUTPUT_PATH}...")
        
        # Add a 20-period EMA (Exponential Moving Average) as it's standard in Brooks' method
        ema = df['close'].ewm(span=20).mean()
        
        apds = [
            mpf.make_addplot(ema, color='black', width=1.0)
        ]

        mpf.plot(
            df, 
            type='candle', 
            style=s, 
            addplot=apds,
            volume=False, 
            axisoff=True, # Turn off axes to match the raw PDF image style better
            savefig=dict(fname=str(OUTPUT_PATH), dpi=100, bbox_inches='tight', pad_inches=0)
        )
        
        print("Chart saved successfully.")
        return True

    except Exception as e:
        print(f"Error: {e}")
        return False

if __name__ == "__main__":
    fetch_and_plot()
