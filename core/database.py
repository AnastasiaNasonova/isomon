"""
core/database.py

Time-series база данных на SQLite.

В промышленных системах используют специализированные TSDB:
  - InfluxDB (open-source, популярен в IoT)
  - TimescaleDB (PostgreSQL extension)
  - OSIsoft PI (SCADA-системы нефтянки)

Для MVP используем SQLite с оптимизацией под time-series:
  - WAL-режим для конкурентной записи/чтения
  - Индекс по (tag, tick) для быстрых запросов
  - Агрегация в отдельной таблице
"""

import sqlite3
import threading
import time
import os
from typing import List, Tuple, Optional


class Database:
    """
    SQLite time-series хранилище данных датчиков.
    Thread-safe через connection-per-thread.
    """

    def __init__(self, db_path: str):
        self._path = db_path
        # Убедиться что директория существует
        os.makedirs(os.path.dirname(db_path) if os.path.dirname(db_path) else ".", exist_ok=True)
        self._local = threading.local()

    def _conn(self) -> sqlite3.Connection:
        """Получить соединение для текущего потока."""
        if not hasattr(self._local, "conn") or self._local.conn is None:
            conn = sqlite3.connect(self._path, timeout=10)
            conn.row_factory = sqlite3.Row
            # WAL-режим: быстрая конкурентная запись
            conn.execute("PRAGMA journal_mode=WAL")
            conn.execute("PRAGMA synchronous=NORMAL")
            conn.execute("PRAGMA cache_size=10000")
            self._local.conn = conn
        return self._local.conn

    # ─── SCHEMA ──────────────────────────────────────────────────

    def init_schema(self):
        """Создать таблицы если не существуют."""
        conn = self._conn()
        conn.executescript("""
            -- Временной ряд показаний датчиков
            CREATE TABLE IF NOT EXISTS sensor_data (
                id          INTEGER PRIMARY KEY AUTOINCREMENT,
                tag         TEXT    NOT NULL,
                value       REAL    NOT NULL,
                status      TEXT    NOT NULL DEFAULT 'ok',
                tick        INTEGER NOT NULL,
                sim_minutes REAL    NOT NULL,
                wall_time   REAL    NOT NULL DEFAULT (unixepoch('now'))
            );

            -- Индекс для быстрой выборки по тегу и времени
            CREATE INDEX IF NOT EXISTS idx_tag_tick
                ON sensor_data(tag, tick);

            CREATE INDEX IF NOT EXISTS idx_tick
                ON sensor_data(tick DESC);

            -- Журнал аварий и предупреждений
            CREATE TABLE IF NOT EXISTS alarms (
                id          INTEGER PRIMARY KEY AUTOINCREMENT,
                tag         TEXT    NOT NULL,
                sensor_name TEXT    NOT NULL DEFAULT '',
                severity    TEXT    NOT NULL,  -- 'warn' | 'alarm'
                value       REAL    NOT NULL,
                lo          REAL,
                hi          REAL,
                tick        INTEGER NOT NULL,
                sim_minutes REAL    NOT NULL,
                wall_time   REAL    NOT NULL DEFAULT (unixepoch('now')),
                acknowledged INTEGER NOT NULL DEFAULT 0
            );

            CREATE INDEX IF NOT EXISTS idx_alarms_tick
                ON alarms(tick DESC);

            -- Агрегированная статистика по тегам
            CREATE TABLE IF NOT EXISTS sensor_stats (
                tag         TEXT PRIMARY KEY,
                min_val     REAL,
                max_val     REAL,
                avg_val     REAL,
                last_val    REAL,
                last_tick   INTEGER,
                count       INTEGER NOT NULL DEFAULT 0,
                first_ts    TEXT,
                last_ts     TEXT
            );
        """)
        conn.commit()
        print(f"[DB] Схема инициализирована: {self._path}")

    # ─── WRITE ───────────────────────────────────────────────────

    def insert_batch(self, rows: List[Tuple]):
        """
        Пакетная вставка показаний.
        rows: [(tag, value, status, tick, sim_minutes), ...]
        """
        conn = self._conn()
        wall = time.time()
        conn.executemany(
            """INSERT INTO sensor_data
               (tag, value, status, tick, sim_minutes, wall_time)
               VALUES (?, ?, ?, ?, ?, ?)""",
            [(r[0], r[1], r[2], r[3], r[4], wall) for r in rows]
        )
        # Обновить агрегированную статистику
        for tag, value, status, tick, sim_t in rows:
            conn.execute("""
                INSERT INTO sensor_stats (tag, min_val, max_val, avg_val, last_val, last_tick, count)
                VALUES (?, ?, ?, ?, ?, ?, 1)
                ON CONFLICT(tag) DO UPDATE SET
                    min_val  = MIN(min_val, excluded.min_val),
                    max_val  = MAX(max_val, excluded.max_val),
                    avg_val  = (avg_val * count + excluded.last_val) / (count + 1),
                    last_val = excluded.last_val,
                    last_tick= excluded.last_tick,
                    count    = count + 1
            """, (tag, value, value, value, value, tick))
        conn.commit()

    def insert_alarm(self, tag: str, name: str, severity: str,
                     value: float, lo, hi, tick: int, sim_t: float):
        """Записать событие аварии/предупреждения."""
        conn = self._conn()
        conn.execute(
            """INSERT INTO alarms
               (tag, sensor_name, severity, value, lo, hi, tick, sim_minutes)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
            (tag, name, severity, value, lo, hi, tick, sim_t)
        )
        conn.commit()

    def acknowledge_alarm(self, alarm_id: int):
        """Квитировать (подтвердить) аварию."""
        conn = self._conn()
        conn.execute(
            "UPDATE alarms SET acknowledged=1 WHERE id=?", (alarm_id,)
        )
        conn.commit()

    # ─── READ ─────────────────────────────────────────────────────

    def get_history(self, tag: str, limit: int = 120) -> List[dict]:
        """Получить историю значений датчика."""
        conn = self._conn()
        rows = conn.execute(
            """SELECT tick, sim_minutes, value, status
               FROM sensor_data WHERE tag=?
               ORDER BY tick DESC LIMIT ?""",
            (tag, limit)
        ).fetchall()
        return [dict(r) for r in reversed(rows)]

    def get_stats(self, tag: str) -> Optional[dict]:
        """Получить агрегированную статистику по тегу."""
        conn = self._conn()
        row = conn.execute(
            "SELECT * FROM sensor_stats WHERE tag=?", (tag,)
        ).fetchone()
        return dict(row) if row else None

    def get_all_stats(self) -> List[dict]:
        """Статистика по всем тегам."""
        conn = self._conn()
        rows = conn.execute("SELECT * FROM sensor_stats ORDER BY tag").fetchall()
        return [dict(r) for r in rows]

    def get_alarms(self, limit: int = 50, unacked_only: bool = False) -> List[dict]:
        """Получить журнал аварий."""
        conn = self._conn()
        where = "WHERE acknowledged=0" if unacked_only else ""
        rows = conn.execute(
            f"""SELECT * FROM alarms {where}
                ORDER BY tick DESC LIMIT ?""",
            (limit,)
        ).fetchall()
        return [dict(r) for r in rows]

    def get_total_readings(self) -> int:
        """Общее количество записей в БД."""
        conn = self._conn()
        row = conn.execute("SELECT COUNT(*) as c FROM sensor_data").fetchone()
        return row["c"] if row else 0

    def get_sensor_count_in_db(self) -> int:
        conn = self._conn()
        row = conn.execute(
            "SELECT COUNT(DISTINCT tag) as c FROM sensor_data"
        ).fetchone()
        return row["c"] if row else 0

    # ─── HISTORICAL DATA (из ETL — широкий формат) ──────────────

    # Типы датчиков → таблицы
    _TYPE_TABLES = {"T": "data_T", "P": "data_P", "F": "data_F", "L": "data_L"}

    def _wide_table_for_tag(self, tag: str):
        """Определить таблицу и колонку для тега. Пример: P7.P -> (data_P, 'P7.P')"""
        conn = self._conn()
        for table in self._TYPE_TABLES.values():
            try:
                cols = {r[1] for r in conn.execute(f"PRAGMA table_info({table})")}
                if tag in cols:
                    return table, tag
            except Exception:
                pass
        return None, None

    def get_historical(self, tag: str, limit: int = 1440,
                       ts_from: str = None, ts_to: str = None) -> list:
        """Получить исторические данные тега из широкой таблицы."""
        table, col = self._wide_table_for_tag(tag)
        if table is None:
            return []
        conn = self._conn()
        where = "WHERE 1=1"
        params = []
        if ts_from:
            where += " AND ts >= ?"; params.append(ts_from)
        if ts_to:
            where += " AND ts <= ?"; params.append(ts_to)
        params.append(limit)
        sql = f'SELECT ts, "{col}" as value FROM {table} {where} ORDER BY ts DESC LIMIT ?'
        rows = conn.execute(sql, params).fetchall()
        return [{"ts": r[0], "value": r[1]} for r in reversed(rows)]

    def get_available_tags(self) -> list:
        """Список всех тегов с историческими данными."""
        conn = self._conn()
        result = []
        for stype, table in self._TYPE_TABLES.items():
            try:
                col_rows = conn.execute(f"PRAGMA table_info({table})").fetchall()
                n_rows = conn.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]
                if n_rows == 0:
                    continue
                first_ts = conn.execute(f"SELECT MIN(ts) FROM {table}").fetchone()[0]
                last_ts  = conn.execute(f"SELECT MAX(ts) FROM {table}").fetchone()[0]
                for col in col_rows:
                    col_name = col[1]
                    if col_name == "ts":
                        continue
                    meta = conn.execute(
                        "SELECT name, unit, lo, hi, limits_text FROM sensor_meta WHERE tag=?",
                        (col_name,)
                    ).fetchone()
                    result.append({
                        "tag":         col_name,
                        "name":        meta[0] if meta else "",
                        "sensor_type": stype,
                        "unit":        meta[1] if meta else "",
                        "lo":          meta[2] if meta else None,
                        "hi":          meta[3] if meta else None,
                        "limits_text": meta[4] if meta else "",
                        "count":       n_rows,
                        "first_ts":    first_ts,
                        "last_ts":     last_ts,
                    })
            except Exception:
                pass
        result.sort(key=lambda x: x["tag"])
        return result

    def get_etl_log(self) -> list:
        conn = self._conn()
        try:
            rows = conn.execute("SELECT * FROM etl_log ORDER BY id DESC").fetchall()
            return [dict(r) for r in rows]
        except Exception:
            return []

    def data_tables_exist(self) -> bool:
        conn = self._conn()
        for table in self._TYPE_TABLES.values():
            row = conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table' AND name=?",
                (table,)
            ).fetchone()
            if row:
                return True
        return False

    def get_history_stats(self) -> dict:
        conn = self._conn()
        total, tags, periods = 0, 0, []
        for stype, table in self._TYPE_TABLES.items():
            try:
                n_rows = conn.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]
                n_cols = len(conn.execute(f"PRAGMA table_info({table})").fetchall()) - 1
                total += n_rows
                tags  += n_cols
                if n_rows > 0:
                    first = conn.execute(f"SELECT MIN(ts) FROM {table}").fetchone()[0]
                    last  = conn.execute(f"SELECT MAX(ts) FROM {table}").fetchone()[0]
                    if first:
                        periods.append(f"{stype}: {first[:10]} → {last[:10]}")
            except Exception:
                pass
        return {"total": total, "tags": tags, "periods": periods}
