import re
import sqlite3
import time
from pathlib import Path

import pandas as pd

_TOKEN_RE = re.compile(r"[a-zA-Z0-9]+")


class LocalProductDB:
    """Local SQLite store with FTS5 keyword/SKU search and query logging."""

    def __init__(self, db_path: str | Path = "data/processed/productmatch.db"):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), timeout=10.0)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_schema(self):
        with self._connect() as conn:
            conn.execute("PRAGMA journal_mode=WAL;")
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS products (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    posting_id TEXT NOT NULL,
                    title TEXT NOT NULL,
                    image TEXT DEFAULT '',
                    label_group TEXT DEFAULT '',
                    source TEXT NOT NULL,
                    UNIQUE(source, posting_id)
                )
                """
            )
            conn.execute(
                """
                CREATE VIRTUAL TABLE IF NOT EXISTS products_fts
                USING fts5(posting_id, title, source, content='products', content_rowid='id')
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS query_logs (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    created_at REAL NOT NULL,
                    title TEXT,
                    has_image INTEGER NOT NULL,
                    has_text INTEGER NOT NULL,
                    tau_used REAL NOT NULL,
                    match_count INTEGER NOT NULL,
                    reject_count INTEGER NOT NULL,
                    latency_ms REAL NOT NULL,
                    top_match_id TEXT
                )
                """
            )

    def sync_gallery(self, gallery_df: pd.DataFrame, extra_parquet: str | Path | None = None) -> int:
        """Populate SQLite + FTS5 from gallery and optional extra dataset (e.g. PriceRunner)."""
        with self._connect() as conn:
            existing = conn.execute("SELECT COUNT(*) FROM products").fetchone()[0]
            if existing > 0:
                return int(existing)

            rows = []
            for r in gallery_df.itertuples(index=False):
                grp = getattr(r, "label_group", "")
                rows.append((
                    str(getattr(r, "posting_id", "")),
                    str(getattr(r, "title", "") or ""),
                    str(getattr(r, "image", "") or ""),
                    "" if pd.isna(grp) else str(grp),
                    "gallery",
                ))

            if extra_parquet and Path(extra_parquet).exists():
                extra = pd.read_parquet(extra_parquet)
                for r in extra.itertuples(index=False):
                    rows.append((
                        str(getattr(r, "posting_id", "")),
                        str(getattr(r, "title", "") or ""),
                        "",
                        str(getattr(r, "label_group", "") or ""),
                        str(getattr(r, "source", "pricerunner") or "pricerunner"),
                    ))

            conn.executemany(
                "INSERT OR IGNORE INTO products (posting_id, title, image, label_group, source) VALUES (?, ?, ?, ?, ?)",
                rows,
            )
            conn.execute("INSERT INTO products_fts(products_fts) VALUES('rebuild')")
            return int(conn.execute("SELECT COUNT(*) FROM products").fetchone()[0])

    def search_fts(self, query: str, limit: int = 8, source: str | None = None) -> list[dict]:
        tokens = [t for t in _TOKEN_RE.findall(str(query or "").lower()) if len(t) >= 2]
        if not tokens:
            return []
        fts_query = " OR ".join(f'"{t}"' for t in tokens[:12])
        sql = """
            SELECT p.posting_id, p.title, p.image, p.label_group, p.source,
                   bm25(products_fts) AS rank
            FROM products_fts
            JOIN products p ON p.id = products_fts.rowid
            WHERE products_fts MATCH ?
        """
        params: list = [fts_query]
        if source:
            sql += " AND p.source = ?"
            params.append(source)
        sql += " ORDER BY rank LIMIT ?"
        params.append(int(max(1, min(limit, 50))))

        with self._connect() as conn:
            rows = conn.execute(sql, params).fetchall()
        return [
            {
                "posting_id": r["posting_id"],
                "title": r["title"],
                "image": r["image"],
                "label_group": r["label_group"] or None,
                "source": r["source"],
                "rank": round(float(r["rank"]), 4),
            }
            for r in rows
        ]

    def log_query(
        self,
        title: str,
        has_image: bool,
        has_text: bool,
        tau_used: float,
        match_count: int,
        reject_count: int,
        latency_ms: float,
        top_match_id: str | None = None,
    ):
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO query_logs
                  (created_at, title, has_image, has_text, tau_used, match_count, reject_count, latency_ms, top_match_id)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    time.time(),
                    (title or "")[:240],
                    int(has_image),
                    int(has_text),
                    float(tau_used),
                    int(match_count),
                    int(reject_count),
                    float(latency_ms),
                    top_match_id,
                ),
            )

    def get_history(self, limit: int = 20) -> list[dict]:
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT id, created_at, title, has_image, has_text, tau_used,
                       match_count, reject_count, latency_ms, top_match_id
                FROM query_logs
                ORDER BY id DESC
                LIMIT ?
                """,
                (int(max(1, min(limit, 100))),),
            ).fetchall()
        return [dict(r) for r in rows]

    def stats(self) -> dict:
        with self._connect() as conn:
            total = conn.execute("SELECT COUNT(*) FROM products").fetchone()[0]
            by_source = {
                r["source"]: r["cnt"]
                for r in conn.execute("SELECT source, COUNT(*) AS cnt FROM products GROUP BY source").fetchall()
            }
            logs = conn.execute("SELECT COUNT(*) FROM query_logs").fetchone()[0]
        return {"total_products": int(total), "by_source": by_source, "total_queries": int(logs)}
