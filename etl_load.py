"""
etl_load.py — Загрузка данных датчиков из Excel в SQLite (широкий формат)

Стратегия хранения: ШИРОКИЙ ФОРМАТ (wide)
  Одна строка = одна временная метка
  Каждый тег = отдельный столбец

  Таблицы: data_T, data_P, data_F, data_L
  Пример таблицы data_P:
    ts          | P1.P  | P2.P  | P7.P  | ...
    ------------|-------|-------|-------|----
    2017-01-01  | 0.343 | 0.046 | 44.5  | ...

Это в 50-100x эффективнее "узкого" формата (tag, ts, value).

Запуск:
    python etl_load.py                       # ищет xlsx в текущей папке
    python etl_load.py --dir C:/sensors      # указать папку
    python etl_load.py --dir . --reset       # сначала удалить старые данные
"""

import os
import re
import sys
import json
import time
import sqlite3
import argparse
from pathlib import Path

try:
    import pandas as pd
except ImportError:
    print("Не установлен pandas. Выполни: pip install pandas openpyxl")
    sys.exit(1)

BAD_VALUES = {"No Data", "Bad", "Shutdown", "N/A", "NA", "#N/A",
              "None", "Configure", "Offline", ""}
BATCH_SIZE = 2000


def detect_sensor_type(filename):
    name = Path(filename).stem.upper().strip()
    for t in ["T", "P", "F", "L"]:
        if re.match(rf'^{t}[\s_\-\d]', name) or name == t:
            return t
    for t in ["T", "P", "F", "L"]:
        if re.search(rf'(?<![A-Z]){t}(?![A-Z])', name):
            return t
    return None


def detect_period(filename):
    name = Path(filename).stem
    m = re.search(r'(\d{4})[_\-](\d{1,2})', name)
    if m:
        return f"{m.group(1)}-{int(m.group(2)):02d}"
    m = re.search(r'(\d{4})', name)
    if m:
        return m.group(1)
    return "unknown"


def read_excel(filepath):
    fname = Path(filepath).name
    print(f"    Читаю: {fname} ...", end="", flush=True)
    t0 = time.time()

    try:
        df_raw = pd.read_excel(filepath, header=None, engine="openpyxl")
    except Exception as e:
        print(f" ОШИБКА: {e}")
        return None

    if df_raw.shape[0] < 3:
        print(f" мало строк ({df_raw.shape[0]})")
        return None

    descriptions = df_raw.iloc[0, 1:].tolist()
    tags_row     = df_raw.iloc[1, 1:].tolist()

    valid_cols, tags, names = [], [], []
    for i, tag in enumerate(tags_row):
        if tag and isinstance(tag, str) and "." in tag.strip():
            valid_cols.append(i + 1)
            tags.append(tag.strip())
            names.append(str(descriptions[i]).strip() if descriptions[i] else "")

    if not tags:
        print(" теги не найдены")
        return None

    data_df = df_raw.iloc[2:, [0] + valid_cols].copy()
    data_df.columns = ["ts"] + tags
    data_df["ts"] = pd.to_datetime(data_df["ts"], errors="coerce")
    data_df = data_df.dropna(subset=["ts"])
    data_df["ts"] = data_df["ts"].dt.strftime("%Y-%m-%dT%H:%M:%S")

    for tag in tags:
        mask = data_df[tag].apply(
            lambda v: str(v).strip() in BAD_VALUES if not isinstance(v, float) else False
        )
        data_df.loc[mask, tag] = None
        data_df[tag] = pd.to_numeric(data_df[tag], errors="coerce")

    n_rows  = len(data_df)
    n_bad   = data_df[tags].isna().sum().sum()
    pct_bad = n_bad / (n_rows * len(tags)) * 100 if n_rows else 0
    print(f" OK  {n_rows:,} строк, {len(tags)} тегов, "
          f"{pct_bad:.1f}% плохих  ({time.time()-t0:.1f}с)")
    return {"df": data_df, "tags": tags, "names": names}


def init_db(db_path):
    os.makedirs(os.path.dirname(db_path) if os.path.dirname(db_path) else ".", exist_ok=True)
    conn = sqlite3.connect(db_path, timeout=60)
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA synchronous=NORMAL")
    conn.execute("PRAGMA cache_size=100000")
    conn.execute("PRAGMA temp_store=MEMORY")
    conn.executescript("""
        CREATE TABLE IF NOT EXISTS sensor_meta (
            tag TEXT PRIMARY KEY, name TEXT DEFAULT '',
            sensor_type TEXT DEFAULT '', unit TEXT DEFAULT '',
            lo REAL, hi REAL, limits_text TEXT DEFAULT ''
        );
        CREATE TABLE IF NOT EXISTS etl_log (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            filename TEXT NOT NULL, sensor_type TEXT DEFAULT '',
            period TEXT DEFAULT '', rows_loaded INTEGER DEFAULT 0,
            rows_skipped INTEGER DEFAULT 0, tags_count INTEGER DEFAULT 0,
            loaded_at TEXT DEFAULT ''
        );
    """)
    conn.commit()
    return conn


def ensure_wide_table(conn, sensor_type, tags):
    table = f"data_{sensor_type}"
    conn.execute(f"CREATE TABLE IF NOT EXISTS {table} (ts TEXT PRIMARY KEY)")
    conn.execute(f"CREATE INDEX IF NOT EXISTS idx_{table}_ts ON {table}(ts)")
    existing = {row[1] for row in conn.execute(f"PRAGMA table_info({table})")}
    for tag in tags:
        if tag not in existing:
            conn.execute(f'ALTER TABLE {table} ADD COLUMN "{tag}" REAL')
    conn.commit()


def get_existing_ts(conn, sensor_type):
    table = f"data_{sensor_type}"
    try:
        return {r[0] for r in conn.execute(f"SELECT ts FROM {table}").fetchall()}
    except sqlite3.OperationalError:
        return set()


def insert_wide(conn, sensor_type, df, tags, existing_ts):
    table = f"data_{sensor_type}"
    tag_cols = ", ".join(f'"{t}"' for t in tags)
    placeholders = ", ".join(["?"] * (1 + len(tags)))
    sql = f'INSERT OR REPLACE INTO {table} (ts, {tag_cols}) VALUES ({placeholders})'

    inserted, skipped, batch = 0, 0, []
    for _, row in df.iterrows():
        ts = row["ts"]
        if ts in existing_ts:
            skipped += 1
            continue
        values = [ts] + [
            None if pd.isna(row[tag]) else float(row[tag])
            for tag in tags
        ]
        batch.append(values)
        if len(batch) >= BATCH_SIZE:
            conn.executemany(sql, batch)
            conn.commit()
            inserted += len(batch)
            batch = []
    if batch:
        conn.executemany(sql, batch)
        conn.commit()
        inserted += len(batch)
    return inserted, skipped


def update_meta(conn, tags, names, sensor_type):
    conn.executemany("""
        INSERT INTO sensor_meta (tag, name, sensor_type) VALUES (?, ?, ?)
        ON CONFLICT(tag) DO UPDATE SET
            name=CASE WHEN excluded.name!='' THEN excluded.name ELSE name END,
            sensor_type=excluded.sensor_type
    """, [(tag, names[i] if i < len(names) else "", sensor_type)
          for i, tag in enumerate(tags)])
    conn.commit()


def load_norms(conn, norms_file):
    if not os.path.exists(norms_file):
        return
    with open(norms_file, encoding="utf-8") as f:
        norms = json.load(f)
    conn.executemany("""
        INSERT INTO sensor_meta (tag, name, unit, lo, hi, limits_text)
        VALUES (?, ?, ?, ?, ?, ?)
        ON CONFLICT(tag) DO UPDATE SET
            unit=excluded.unit, lo=excluded.lo,
            hi=excluded.hi, limits_text=excluded.limits_text
    """, [(t, n.get("desc",""), n.get("unit",""),
           n.get("lo"), n.get("hi"), n.get("limits_text",""))
          for t, n in norms.items()])
    conn.commit()
    print(f"    Нормы загружены: {len(norms)} тегов")


def print_db_summary(conn, db_path):
    print("\n  Содержимое базы данных:")
    for t in ["data_T", "data_P", "data_F", "data_L"]:
        try:
            n_rows = conn.execute(f"SELECT COUNT(*) FROM {t}").fetchone()[0]
            n_cols = len(conn.execute(f"PRAGMA table_info({t})").fetchall()) - 1
            print(f"    {t:<10} {n_rows:>10,} строк x {n_cols:>4} тегов")
        except sqlite3.OperationalError:
            print(f"    {t:<10} нет данных")
    if os.path.exists(db_path):
        size_mb = os.path.getsize(db_path) / 1e6
        print(f"\n  Размер файла БД: {size_mb:.0f} МБ")


def find_excel_files(search_dir):
    p = Path(search_dir)
    found = []
    for ext in ("*.xlsx", "*.xls"):
        found.extend(p.glob(ext))
        found.extend(p.rglob(ext))
    found = list(dict.fromkeys(found))
    skip = ["норм", "norms", "~$", "template"]
    return sorted(
        str(f) for f in found
        if not any(s in f.name.lower() for s in skip)
        and not f.name.startswith("~$")
    )


def main():
    parser = argparse.ArgumentParser(description="ETL: Excel -> SQLite (широкий формат)")
    parser.add_argument("--dir",   default=".", help="Папка с Excel-файлами")
    parser.add_argument("--db",    default="data/isomon.db", help="База данных")
    parser.add_argument("--norms", default="data/norms.json", help="Файл нормы")
    parser.add_argument("--type",  choices=["T","P","F","L"], help="Принудительный тип")
    parser.add_argument("--reset", action="store_true", help="Удалить старые data_* таблицы")
    args = parser.parse_args()

    print("=" * 65)
    print("  ETL - Загрузка данных (широкий формат)")
    print("=" * 65)
    print(f"  Папка: {os.path.abspath(args.dir)}")
    print(f"  База:  {os.path.abspath(args.db)}")
    print()

    files = find_excel_files(args.dir)
    if not files:
        print("Excel-файлы не найдены.")
        return

    print(f"  Найдено файлов: {len(files)}")
    for f in files:
        t = args.type or detect_sensor_type(f) or "?"
        print(f"    {Path(f).name:<40} тип={t}  период={detect_period(f)}")
    print()

    conn = init_db(args.db)

    if args.reset:
        print("  --reset: удаляю старые таблицы data_*...")
        for t in ["data_T","data_P","data_F","data_L"]:
            conn.execute(f"DROP TABLE IF EXISTS {t}")
        conn.execute("DELETE FROM etl_log")
        conn.commit()
        print()

    if os.path.exists(args.norms):
        load_norms(conn, args.norms)
        print()

    total_ins, total_skip, total_t0 = 0, 0, time.time()

    for filepath in files:
        fname = Path(filepath).name
        sensor_type = args.type or detect_sensor_type(filepath)
        period = detect_period(filepath)

        if sensor_type is None:
            print(f"  ПРОПУСК {fname}: не определён тип (добавь --type T/P/F/L)")
            continue

        print(f"  [{sensor_type}] {fname}")
        result = read_excel(filepath)
        if result is None:
            continue

        df, tags, names = result["df"], result["tags"], result["names"]
        ensure_wide_table(conn, sensor_type, tags)
        update_meta(conn, tags, names, sensor_type)

        print(f"    Проверяю дубли...", end="", flush=True)
        existing = get_existing_ts(conn, sensor_type)
        print(f" {len(existing):,} меток уже в БД")

        print(f"    Вставляю в БД...", end="", flush=True)
        t0 = time.time()
        ins, skip = insert_wide(conn, sensor_type, df, tags, existing)
        elapsed = time.time() - t0
        rate = ins / elapsed if elapsed > 0 else 0
        print(f" OK  вставлено: {ins:,}  пропущено: {skip:,}  "
              f"({rate:,.0f} стр/с, {elapsed:.1f}с)")

        conn.execute("""
            INSERT INTO etl_log
            (filename, sensor_type, period, rows_loaded, rows_skipped, tags_count, loaded_at)
            VALUES (?, ?, ?, ?, ?, ?, datetime('now'))
        """, (fname, sensor_type, period, ins, skip, len(tags)))
        conn.commit()
        total_ins += ins
        total_skip += skip
        print()

    print_db_summary(conn, args.db)
    print()
    print("=" * 65)
    print(f"  ГОТОВО! Вставлено: {total_ins:,}  Пропущено: {total_skip:,}")
    print(f"  Время: {time.time()-total_t0:.1f}с")
    print("=" * 65)
    print("\n  Теперь запусти: python main.py")
    conn.close()


if __name__ == "__main__":
    main()
