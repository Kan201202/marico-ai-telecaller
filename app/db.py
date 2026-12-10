"""Data layer: loads the synthetic workbook into SQLite and stores agent outputs.

Source sheets become tables with the same names. Agent outputs go to `orders`,
`order_lines` and `events` (callbacks, escalations, complaints, DNC updates,
market insights, call logs), and orders are also written as JSON files, the
shape a distributor management system (DMS) would ingest.
"""
from __future__ import annotations

import json
import sqlite3
import threading
from datetime import datetime
from pathlib import Path
from typing import Any

import pandas as pd

from app import config

SHEETS = ["Retailer_Master", "Product_Master", "Purchase_History",
          "Distributor_Inventory", "Retailer_Preferences", "Call_Scenarios"]

OUTPUT_SCHEMA = """
CREATE TABLE IF NOT EXISTS orders (
    order_id TEXT PRIMARY KEY, call_id TEXT, created_at TEXT, retailer_id TEXT,
    distributor_id TEXT, order_value_inr REAL, status TEXT, payload TEXT);
CREATE TABLE IF NOT EXISTS order_lines (
    order_id TEXT, sku_id TEXT, qty_units INTEGER, unit_price_inr REAL,
    line_value_inr REAL, source TEXT);
CREATE TABLE IF NOT EXISTS events (
    id INTEGER PRIMARY KEY AUTOINCREMENT, created_at TEXT, call_id TEXT,
    retailer_id TEXT, kind TEXT, payload TEXT);
"""


class Store:
    """Thread-safe wrapper around one SQLite connection.

    `Store(":memory:")` gives an isolated copy for tests and scenario runs, so a
    test that marks a retailer do-not-call never touches the demo database.
    """

    def __init__(self, db_path: str | Path = config.DB_PATH, xlsx: Path = config.DATA_XLSX,
                 rebuild: bool = False):
        self.db_path = str(db_path)
        fresh = self.db_path == ":memory:" or rebuild or not Path(self.db_path).exists()
        self.conn = sqlite3.connect(self.db_path, check_same_thread=False)
        self.conn.row_factory = sqlite3.Row
        self.lock = threading.RLock()
        if fresh:
            self._load_workbook(xlsx)
        self.conn.executescript(OUTPUT_SCHEMA)
        self._cache_static()

    # ------------------------------------------------------------------ loading
    def _load_workbook(self, xlsx: Path) -> None:
        sheets = pd.read_excel(xlsx, sheet_name=None)
        with self.lock:
            for name in SHEETS:
                df = sheets[name]
                for col in df.columns:  # dates -> ISO strings so SQLite stores them cleanly
                    if pd.api.types.is_datetime64_any_dtype(df[col]):
                        df[col] = df[col].dt.strftime("%Y-%m-%d")
                df.to_sql(name, self.conn, if_exists="replace", index=False)
            readme = sheets["README"]
            readme.columns = ["key", "value"]
            readme.to_sql("README", self.conn, if_exists="replace", index=False)
            self.conn.execute("DROP TABLE IF EXISTS orders")
            self.conn.execute("DROP TABLE IF EXISTS order_lines")
            self.conn.execute("DROP TABLE IF EXISTS events")
            self.conn.commit()

    def _cache_static(self) -> None:
        """Products never change during a run; keep them in memory for fast lookups."""
        self.products: dict[str, dict] = {r["SKU_ID"]: r for r in self.rows("SELECT * FROM Product_Master")}

    # ------------------------------------------------------------------ queries
    def rows(self, sql: str, params: tuple = ()) -> list[dict]:
        with self.lock:
            return [dict(r) for r in self.conn.execute(sql, params).fetchall()]

    def one(self, sql: str, params: tuple = ()) -> dict | None:
        r = self.rows(sql, params)
        return r[0] if r else None

    def retailer(self, rid: str) -> dict | None:
        return self.one("""SELECT m.*, p.Preferred_Calling_Window, p.Preferred_Brands,
                                  p.Purchase_Frequency_Days, p.Typical_Order_Value_INR,
                                  p.Cross_Sell_Opportunity, p.Do_Not_Call_Flag
                           FROM Retailer_Master m JOIN Retailer_Preferences p USING (Retailer_ID)
                           WHERE m.Retailer_ID = ?""", (rid,))

    def retailers(self) -> list[dict]:
        return self.rows("""SELECT m.*, p.Preferred_Calling_Window, p.Preferred_Brands,
                                   p.Purchase_Frequency_Days, p.Typical_Order_Value_INR,
                                   p.Cross_Sell_Opportunity, p.Do_Not_Call_Flag
                            FROM Retailer_Master m JOIN Retailer_Preferences p USING (Retailer_ID)
                            ORDER BY m.Retailer_ID""")

    def history(self, rid: str) -> list[dict]:
        return self.rows("SELECT * FROM Purchase_History WHERE Retailer_ID = ? ORDER BY Order_Date DESC", (rid,))

    def stock(self, distributor_id: str, sku_id: str) -> dict:
        r = self.one("SELECT * FROM Distributor_Inventory WHERE Distributor_ID = ? AND SKU_ID = ?",
                     (distributor_id, sku_id))
        return r or {"Distributor_ID": distributor_id, "SKU_ID": sku_id,
                     "Available_Stock_Units": 0, "Stock_Status": "Not listed", "Last_Updated": None}

    def set_stock(self, distributor_id: str, sku_id: str, units: int) -> None:
        """Test/scenario helper, e.g. to force an out-of-stock case."""
        status = "Out of stock" if units == 0 else ("Low stock" if units < 30 else "Available")
        with self.lock:
            self.conn.execute("""UPDATE Distributor_Inventory SET Available_Stock_Units = ?, Stock_Status = ?
                                 WHERE Distributor_ID = ? AND SKU_ID = ?""", (units, status, distributor_id, sku_id))
            self.conn.commit()

    # ------------------------------------------------------------------ outputs
    def add_event(self, call_id: str, rid: str, kind: str, payload: dict[str, Any]) -> dict:
        now = datetime.now().isoformat(timespec="seconds")
        with self.lock:
            self.conn.execute("INSERT INTO events (created_at, call_id, retailer_id, kind, payload) VALUES (?,?,?,?,?)",
                              (now, call_id, rid, kind, json.dumps(payload, ensure_ascii=False)))
            self.conn.commit()
        return {"created_at": now, "call_id": call_id, "retailer_id": rid, "kind": kind, **payload}

    def events(self, call_id: str | None = None, kind: str | None = None) -> list[dict]:
        sql, params = "SELECT * FROM events WHERE 1=1", []
        if call_id:
            sql += " AND call_id = ?"; params.append(call_id)
        if kind:
            sql += " AND kind = ?"; params.append(kind)
        out = []
        for r in self.rows(sql + " ORDER BY id", tuple(params)):
            r["payload"] = json.loads(r["payload"])
            out.append(r)
        return out

    def set_do_not_call(self, rid: str) -> None:
        with self.lock:
            self.conn.execute("UPDATE Retailer_Preferences SET Do_Not_Call_Flag = 'Yes' WHERE Retailer_ID = ?", (rid,))
            self.conn.commit()

    def save_order(self, order: dict, write_file: bool = True) -> None:
        with self.lock:
            self.conn.execute("INSERT INTO orders VALUES (?,?,?,?,?,?,?,?)",
                              (order["order_id"], order["call_id"], order["timestamp"], order["retailer_id"],
                               order["distributor_id"], order["order_value_inr"], order["confirmation_status"],
                               json.dumps(order, ensure_ascii=False)))
            for ln in order["lines"]:
                self.conn.execute("INSERT INTO order_lines VALUES (?,?,?,?,?,?)",
                                  (order["order_id"], ln["sku_id"], ln["qty_units"], ln["unit_price_inr"],
                                   ln["line_value_inr"], ln["source"]))
            self.conn.commit()
        if write_file:
            out = config.OUTPUT_DIR / "orders"
            out.mkdir(parents=True, exist_ok=True)
            (out / f"{order['order_id']}.json").write_text(json.dumps(order, indent=2, ensure_ascii=False), encoding="utf-8")

    def orders(self, call_id: str | None = None) -> list[dict]:
        sql = "SELECT payload FROM orders" + (" WHERE call_id = ?" if call_id else "") + " ORDER BY created_at"
        return [json.loads(r["payload"]) for r in self.rows(sql, (call_id,) if call_id else ())]

    def count_orders_today(self, rid: str) -> int:
        today = datetime.now().strftime("%Y-%m-%d")
        r = self.one("SELECT COUNT(*) AS n FROM orders WHERE retailer_id = ? AND created_at LIKE ?", (rid, today + "%"))
        return r["n"] if r else 0


if __name__ == "__main__":  # python -m app.db  -> rebuild the demo database from the workbook
    Store(rebuild=True)
    print(f"Rebuilt {config.DB_PATH} from {config.DATA_XLSX}")
