from datetime import datetime

import duckdb
import pandas as pd

from config import DUCKDB_PATH

TERMINAL_RESULTS = ("STOP_LOSS", "TARGET_1", "TARGET_2", "TIME_STOP", "INVALID")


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

        # Extend trading_plans with new columns (safe migration)
        self._migrate_trading_plans()

        # Clean up any leftover sequences from prior versions
        self.conn.execute("DROP SEQUENCE IF EXISTS plan_id_seq")
        self.conn.execute("DROP SEQUENCE IF EXISTS trading_plans_id_seq")

    def _migrate_trading_plans(self):
        """Add new columns to trading_plans if they don't exist."""
        existing = {
            row[0]
            for row in self.conn.execute(
                "SELECT column_name FROM information_schema.columns "
                "WHERE table_name = 'trading_plans'"
            ).fetchall()
        }
        new_cols = {
            "market_cycle": "VARCHAR",
            "htf_trend": "VARCHAR",
            "cycle_position": "VARCHAR",
            "entry_type": "VARCHAR",
            "target_2": "VARCHAR",
            "risk_reward": "DOUBLE",
            "score": "DOUBLE",
            "probability": "DOUBLE",
            "invalidation_price": "DOUBLE",
            "invalidation_reason": "VARCHAR",
            "time_stop_bars": "INTEGER",
            "position_size_usd": "DOUBLE",
            "max_loss_usd": "DOUBLE",
        }
        for col, dtype in new_cols.items():
            if col not in existing:
                self.conn.execute(f"ALTER TABLE trading_plans ADD COLUMN {col} {dtype}")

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

    def get_candles_since(self, symbol, timeframe, since_dt):
        """Retrieve all candles from since_dt onward."""
        query = """
            SELECT timestamp, open, high, low, close, volume
            FROM candles
            WHERE symbol = ? AND timeframe = ? AND timestamp >= ?
            ORDER BY timestamp ASC
        """
        df = self.conn.execute(query, [symbol, timeframe, since_dt]).fetchdf()
        if not df.empty:
            df.set_index("timestamp", inplace=True)
        return df

    def get_latest_candle_ts(self, symbol, timeframe):
        """Get the latest candle timestamp for a symbol/timeframe pair."""
        row = self.conn.execute(
            "SELECT MAX(timestamp) FROM candles WHERE symbol = ? AND timeframe = ?",
            [symbol, timeframe],
        ).fetchone()
        if row and row[0]:
            return pd.Timestamp(row[0]).to_pydatetime()
        return None

    def get_evaluated_plan_ids(self):
        """Return set of plan_ids that already have a true terminal result."""
        rows = self.conn.execute(
            f"SELECT DISTINCT plan_id FROM plan_results WHERE result IN {TERMINAL_RESULTS}"
        ).fetchall()
        return {r[0] for r in rows}

    def save_trading_plan(self, plan_data):
        """Save a generated trading plan. Accepts dict or TradingPlan.to_dict()."""
        for attempt in range(5):
            next_id = self.conn.execute(
                "SELECT COALESCE(MAX(id), 0) + 1 FROM trading_plans"
            ).fetchone()[0]

            try:
                # Support both old dict format and new TradingPlan format
                if "execution" in plan_data:
                    # New TradingPlan format
                    ex = plan_data["execution"]
                    risk = plan_data["risk"]
                    inv = plan_data["invalidation"]
                    struct = plan_data["structure"]
                    created_at = plan_data.get("timestamp")
                    if created_at is None:
                        created_at = datetime.now()
                    else:
                        created_at = pd.Timestamp(created_at).to_pydatetime()
                        if created_at.tzinfo is not None:
                            created_at = created_at.replace(tzinfo=None)
                    query = """
                        INSERT INTO trading_plans (
                            id, symbol, created_at, pattern, direction,
                            entry_price, stop_loss, target_price, strategy, atr,
                            market_cycle, htf_trend, cycle_position, entry_type,
                            target_2, risk_reward, score, probability,
                            invalidation_price, invalidation_reason, time_stop_bars,
                            position_size_usd, max_loss_usd
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?,
                                  ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """
                    self.conn.execute(
                        query,
                        [
                            next_id,
                            plan_data["symbol"],
                            created_at,
                            plan_data.get("analysis_summary", ""),
                            ex["direction"],
                            str(ex["entry_price"]),
                            str(ex["stop_loss"]),
                            str(ex["target_1"]),
                            ex.get("stop_reason", ""),
                            None,  # ATR is not computed in the structured planner
                            struct["cycle"],
                            struct["htf_trend"],
                            struct["cycle_position"],
                            ex["entry_type"],
                            str(ex["target_2"]),
                            ex["risk_reward_2"],
                            plan_data["score"],
                            plan_data["probability"],
                            inv["price_level"],
                            inv["reason"],
                            inv["time_stop_bars"],
                            risk["position_size_usd"],
                            risk["max_loss_usd"],
                        ],
                    )
                else:
                    # Legacy dict format
                    created_at = plan_data.get("created_at")
                    if created_at is None:
                        created_at = datetime.now()
                    else:
                        created_at = pd.Timestamp(created_at).to_pydatetime()
                        if created_at.tzinfo is not None:
                            created_at = created_at.replace(tzinfo=None)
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
                            created_at,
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
            except duckdb.Error as exc:
                err = str(exc).lower()
                is_id_conflict = (
                    "duplicate key" in err or "unique" in err or "primary key" in err
                )
                if is_id_conflict and attempt < 4:
                    continue
                raise

        raise RuntimeError("Failed to insert trading plan after ID collision retries")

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

    def get_pending_plans(self):
        """Fetch all trading plans with status='PENDING'."""
        query = """
            SELECT id, symbol, created_at, direction, entry_type,
                   entry_price, stop_loss, target_price, target_2,
                   invalidation_price, time_stop_bars, score, probability,
                   risk_reward
            FROM trading_plans
            WHERE status = 'PENDING'
            ORDER BY created_at ASC
        """
        return self.conn.execute(query).fetchdf()

    def save_plan_result(self, plan_id, result, pnl_percent, duration_hours):
        """Insert a row into plan_results."""
        self.conn.execute(
            """
            INSERT INTO plan_results (plan_id, evaluated_at, result, pnl_percent, duration_hours)
            VALUES (?, ?, ?, ?, ?)
            """,
            [plan_id, datetime.now(), result, pnl_percent, duration_hours],
        )

    def update_plan_status(self, plan_id, status):
        """Update the status column of a trading plan."""
        self.conn.execute(
            "UPDATE trading_plans SET status = ? WHERE id = ?",
            [status, plan_id],
        )


if __name__ == "__main__":
    # Test
    db = DBManager()
    print("DuckDB initialized successfully.")
