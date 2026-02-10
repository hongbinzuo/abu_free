from datetime import datetime

import duckdb
import pandas as pd

from config import DUCKDB_PATH


class DBManager:
    def __init__(self, db_path=DUCKDB_PATH):
        self.db_path = db_path
        self.conn = duckdb.connect(str(self.db_path))
        self._init_db()

    def _init_db(self):
        """Initialize DuckDB tables."""
        self.conn.execute("""
            CREATE TABLE IF NOT EXISTS candles (
                symbol VARCHAR,
                timeframe VARCHAR,
                timestamp TIMESTAMP,
                open DOUBLE,
                high DOUBLE,
                low DOUBLE,
                close DOUBLE,
                volume DOUBLE,
                fetched_at TIMESTAMP,
                PRIMARY KEY (symbol, timeframe, timestamp)
            )
        """)

        self.conn.execute("""
            CREATE TABLE IF NOT EXISTS trading_plans (
                id INTEGER PRIMARY KEY,
                symbol VARCHAR,
                created_at TIMESTAMP,
                pattern VARCHAR,
                direction VARCHAR,
                entry_price VARCHAR,
                stop_loss VARCHAR,
                target_price VARCHAR,
                strategy VARCHAR,
                atr DOUBLE,
                status VARCHAR DEFAULT 'PENDING'
            )
        """)

        self.conn.execute("""
            CREATE TABLE IF NOT EXISTS plan_results (
                plan_id INTEGER,
                evaluated_at TIMESTAMP,
                result VARCHAR,
                pnl_percent DOUBLE,
                duration_hours DOUBLE,
                FOREIGN KEY (plan_id) REFERENCES trading_plans(id)
            )
        """)

        # Drop legacy sequence if it exists
        self.conn.execute("DROP SEQUENCE IF EXISTS plan_id_seq")

    def close(self):
        """Close the persistent connection."""
        if self.conn:
            self.conn.close()
            self.conn = None

    def save_candles(self, symbol, timeframe, df):
        """Save OHLCV data to DuckDB."""
        if "timestamp" not in df.columns and df.index.name == "timestamp":
            df = df.reset_index()

        df["symbol"] = symbol
        df["timeframe"] = timeframe
        df["fetched_at"] = datetime.now()

        self.conn.register("df_view", df)
        self.conn.execute("""
            INSERT OR REPLACE INTO candles
            SELECT symbol, timeframe, timestamp, open, high, low, close, volume, fetched_at
            FROM df_view
        """)

    def get_candles(self, symbol, timeframe, limit=100):
        """Retrieve OHLCV data."""
        query = """
            SELECT timestamp, open, high, low, close, volume
            FROM candles
            WHERE symbol = ? AND timeframe = ?
            ORDER BY timestamp DESC
            LIMIT ?
        """
        df = self.conn.execute(query, [symbol, timeframe, limit]).fetchdf()

        if not df.empty:
            df = df.sort_values("timestamp")
            df.set_index("timestamp", inplace=True)
        return df

    def save_trading_plan(self, plan_data):
        """Save a generated trading plan."""
        next_id = self.conn.execute(
            "SELECT COALESCE(MAX(id), 0) + 1 FROM trading_plans"
        ).fetchone()[0]

        query = """
            INSERT INTO trading_plans (
                id, symbol, created_at, pattern, direction,
                entry_price, stop_loss, target_price, strategy, atr
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """

        self.conn.execute(
            query,
            [
                next_id,
                plan_data["symbol"],
                datetime.now(),
                plan_data["pattern"],
                plan_data["direction"],
                plan_data["entry"],
                plan_data["stop_loss"],
                plan_data["target"],
                plan_data["strategy"],
                float(plan_data["atr"]),
            ],
        )

        return next_id

    def get_recent_plans(self, limit=10):
        df = self.conn.execute(
            "SELECT * FROM trading_plans ORDER BY created_at DESC LIMIT ?", [limit]
        ).fetchdf()
        return df

    def has_recent_plan(self, symbol, hours=24):
        """Check if a plan already exists for this symbol within the last N hours."""
        query = f"""
            SELECT COUNT(*) FROM trading_plans
            WHERE symbol = ? AND created_at > current_timestamp - INTERVAL '{hours}' HOUR
        """
        count = self.conn.execute(query, [symbol]).fetchone()[0]
        return count > 0


if __name__ == "__main__":
    # Test
    db = DBManager()
    print("DuckDB initialized successfully.")
