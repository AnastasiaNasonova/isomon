"""
web/server.py

Flask веб-сервер с REST API и SSE (Server-Sent Events).

Endpoints:
  GET /                     — главная страница дашборда
  GET /api/sensors          — текущие значения всех датчиков
  GET /api/sensors/<tag>    — данные конкретного датчика
  GET /api/history/<tag>    — история значений датчика
  GET /api/alarms           — журнал аварий
  GET /api/stats            — системная статистика
  GET /api/db/stats         — статистика базы данных
  POST /api/control         — управление симуляцией
  GET /stream               — SSE поток обновлений в реальном времени
"""

import json
import time
import threading
import queue
from flask import Flask, jsonify, request, Response, render_template_string

from core.database   import Database
from core.mqtt_bus   import MQTTBus
from core.publisher  import SensorPublisher
from core.alarm         import AlarmEngine
from core.ml_classifier import get_classifier


def create_app(db: Database, bus: MQTTBus,
               publisher: SensorPublisher, alarm: AlarmEngine) -> Flask:
    app = Flask(__name__)

    # Импортируем здесь чтобы избежать circular import
    from core.subscriber import DataSubscriber

    # Получаем subscriber через bus — подписываемся на данные для SSE
    # Создаём отдельную очередь для SSE-клиентов
    sse_queues: list[queue.Queue] = []
    sse_lock = threading.Lock()

    def _on_sse_batch(msg):
        """Рассылаем данные всем SSE-клиентам."""
        payload = msg.payload
        tick = payload.get("tick", 0)
        if tick % 1 != 0:   # каждый тик
            return
        data = json.dumps({
            "type":    "batch",
            "tick":    payload.get("tick"),
            "sim_t":   payload.get("sim_t"),
            "sensors": payload.get("sensors"),
        })
        with sse_lock:
            dead = []
            for q in sse_queues:
                try:
                    q.put_nowait(data)
                except queue.Full:
                    dead.append(q)
            for q in dead:
                sse_queues.remove(q)

    bus.subscribe("plant/batch", _on_sse_batch)

    # Также передаём метаданные в AlarmEngine
    def _on_meta_for_alarm(msg):
        meta = msg.payload
        tag = meta.get("tag")
        if tag:
            alarm.set_meta(tag, meta)

    bus.subscribe("plant/meta/#", _on_meta_for_alarm)

    # Получаем subscriber из bus (нужен для cache)
    # Небольшой трюк: subscriber создан до create_app, получаем его через closure
    _subscriber_ref = [None]

    def set_subscriber(sub):
        _subscriber_ref[0] = sub

    def get_subscriber():
        return _subscriber_ref[0]

    # ─── REST API ─────────────────────────────────────────────────

    @app.route("/api/sensors")
    def api_sensors():
        sub = get_subscriber()
        if sub is None:
            return jsonify({"error": "subscriber not ready"}), 503
        return jsonify(sub.cache.get_all_latest())

    @app.route("/api/sensors/<tag>")
    def api_sensor(tag):
        sub = get_subscriber()
        if sub is None:
            return jsonify({}), 503
        data = sub.cache.get_latest(tag)
        meta = sub.cache.get_meta(tag)
        hist = sub.cache.get_history(tag)
        return jsonify({**data, "meta": meta, "history": hist})

    @app.route("/api/history/<tag>")
    def api_history(tag):
        limit = int(request.args.get("limit", 120))
        rows = db.get_history(tag, limit=limit)
        stats = db.get_stats(tag)
        return jsonify({"history": rows, "stats": stats})

    @app.route("/api/alarms")
    def api_alarms():
        limit = int(request.args.get("limit", 50))
        unacked = request.args.get("unacked", "false").lower() == "true"
        from_db = db.get_alarms(limit=limit, unacked_only=unacked)
        active  = alarm.get_active_alarms()
        recent  = alarm.get_recent_events(20)
        return jsonify({
            "from_db": from_db,
            "active":  active,
            "recent":  recent,
        })

    @app.route("/api/alarms/<int:alarm_id>/ack", methods=["POST"])
    def api_ack_alarm(alarm_id):
        db.acknowledge_alarm(alarm_id)
        return jsonify({"ok": True})

    @app.route("/api/stats")
    def api_stats():
        sub = get_subscriber()
        cache_stats = sub.cache.get_stats() if sub else {}
        return jsonify({
            "publisher":  publisher.get_state(),
            "mqtt_bus":   bus.get_stats(),
            "alarm":      alarm.get_stats(),
            "cache":      cache_stats,
            "db_total":   db.get_total_readings(),
            "db_sensors": db.get_sensor_count_in_db(),
        })

    @app.route("/api/db/stats")
    def api_db_stats():
        return jsonify({
            "all_stats": db.get_all_stats(),
            "total_readings": db.get_total_readings(),
        })

    # ─── ИСТОРИЧЕСКИЕ ДАННЫЕ (из ETL) ────────────────────────────

    @app.route("/api/historical/tags")
    def api_historical_tags():
        try:
            tags    = db.get_available_tags()
            stats   = db.get_history_stats()
            etl_log = db.get_etl_log()
            return jsonify({"tags": tags, "stats": stats, "etl_log": etl_log})
        except Exception as e:
            return jsonify({"tags": [], "stats": {"total":0,"tags":0,"periods":[]},
                           "etl_log": [], "error": str(e)})

    @app.route("/api/historical/<tag>")
    def api_historical(tag):
        """История значений тега из ETL-данных."""
        limit   = int(request.args.get("limit", 1440))
        ts_from = request.args.get("from")
        ts_to   = request.args.get("to")
        rows = db.get_historical(tag, limit=limit, ts_from=ts_from, ts_to=ts_to)
        stats = db.get_stats(tag)
        return jsonify({"tag": tag, "data": rows, "stats": stats})

    # ─── ML КЛАССИФИКАТОР ───────────────────────────────────────────

    @app.route("/api/ml/status")
    def api_ml_status():
        """Статус и метрики ML-модели."""
        clf = get_classifier()
        return jsonify({
            "trained": clf.is_trained(),
            "metrics": clf.get_metrics(),
        })

    @app.route("/api/ml/classifications")
    def api_ml_classifications():
        """Последние классификации всех датчиков."""
        clf = get_classifier()
        return jsonify(clf.get_all_last())

    @app.route("/api/ml/classify/<tag>")
    def api_ml_classify(tag):
        """Классификация конкретного датчика."""
        clf = get_classifier()
        result = clf.get_last(tag)
        return jsonify(result or {})

    @app.route("/api/ml/retrain", methods=["POST"])
    def api_ml_retrain():
        """Переобучить модель."""
        clf = get_classifier()
        metrics = clf.train(force=True)
        return jsonify({"ok": True, "metrics": metrics})

    @app.route("/historical")
    def historical_page():
        try:
            tags  = db.get_available_tags()
            stats = db.get_history_stats()
        except Exception:
            tags, stats = [], {"total":0,"tags":0,"periods":[]}
        tags_json    = json.dumps(tags, ensure_ascii=False)
        stats_json   = json.dumps(stats, ensure_ascii=False)
        sensors_json = json.dumps(
            {t["tag"]: t for t in tags} if tags else {},
            ensure_ascii=False
        )
        return render_template_string(
            HISTORICAL_HTML,
            tags_json=tags_json,
            stats_json=stats_json,
            sensors_json=sensors_json
        )

    @app.route("/api/control", methods=["POST"])
    def api_control():
        data = request.get_json() or {}
        action = data.get("action")
        if action == "pause":
            publisher.pause()
            return jsonify({"ok": True, "state": "paused"})
        elif action == "resume":
            publisher.resume()
            return jsonify({"ok": True, "state": "running"})
        elif action == "speed":
            spd = float(data.get("value", 1.0))
            publisher.set_speed(spd)
            return jsonify({"ok": True, "speed": publisher.speed})
        return jsonify({"error": "unknown action"}), 400

    # ─── SSE Stream ───────────────────────────────────────────────

    @app.route("/stream")
    def sse_stream():
        """
        Server-Sent Events — push данных в браузер без polling.
        Браузер подключается один раз, сервер шлёт данные при каждом тике.
        """
        client_q: queue.Queue = queue.Queue(maxsize=30)
        with sse_lock:
            sse_queues.append(client_q)

        def generate():
            yield "data: {\"type\": \"connected\"}\n\n"
            try:
                while True:
                    try:
                        data = client_q.get(timeout=15)
                        yield f"data: {data}\n\n"
                    except queue.Empty:
                        # heartbeat
                        yield ": heartbeat\n\n"
            except GeneratorExit:
                with sse_lock:
                    if client_q in sse_queues:
                        sse_queues.remove(client_q)

        return Response(
            generate(),
            mimetype="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "X-Accel-Buffering": "no",
            }
        )

    # ─── HISTORY API ──────────────────────────────────────────────

    # Подключаем модуль запросов к архиву (если БД существует)
    try:
        from core.history_query import HistoryQuery
        _hq = HistoryQuery(db._path)
    except Exception:
        _hq = None

    @app.route("/api/archive/sensors")
    def api_archive_sensors():
        """Список датчиков в архиве с метаданными."""
        if _hq is None:
            return jsonify([])
        return jsonify(_hq.get_sensor_list())

    @app.route("/api/archive/range")
    def api_archive_range():
        """Доступный диапазон дат в архиве."""
        if _hq is None:
            return jsonify({})
        return jsonify(_hq.get_date_range())

    @app.route("/api/archive/query")
    def api_archive_query():
        """
        Выборка данных из архива.
        Параметры: tag, from, to, agg (none/hour/day), limit
        """
        if _hq is None:
            return jsonify({"error": "archive not loaded"}), 503
        tag      = request.args.get("tag", "")
        ts_from  = request.args.get("from", "2017-01-01 00:00:00")
        ts_to    = request.args.get("to",   "2017-12-31 23:59:59")
        agg      = request.args.get("agg", None)   # hour | day | None
        limit    = int(request.args.get("limit", 5000))
        if not tag:
            return jsonify({"error": "tag required"}), 400
        data  = _hq.query(tag, ts_from, ts_to, aggregate=agg, limit=limit)
        stats = _hq.get_statistics(tag, ts_from, ts_to)
        return jsonify({"data": data, "stats": stats, "tag": tag,
                        "from": ts_from, "to": ts_to, "agg": agg})

    @app.route("/api/archive/violations")
    def api_archive_violations():
        """Найти нарушения норм в архиве."""
        if _hq is None:
            return jsonify([])
        tag     = request.args.get("tag", "")
        ts_from = request.args.get("from", "2017-01-01 00:00:00")
        ts_to   = request.args.get("to",   "2017-12-31 23:59:59")
        lo      = request.args.get("lo", None)
        hi      = request.args.get("hi", None)
        lo = float(lo) if lo else None
        hi = float(hi) if hi else None
        data = _hq.get_violations(tag, lo, hi, ts_from, ts_to)
        return jsonify({"violations": data, "count": len(data)})

    @app.route("/history")
    def history_page():
        """Страница просмотра исторических данных."""
        if _hq is None:
            return "<h2>Архив не загружен. Запусти etl_import.py</h2>"
        date_range = _hq.get_date_range()
        sensors    = _hq.get_sensor_list()
        return render_template_string(
            HISTORY_HTML,
            date_range=json.dumps(date_range, ensure_ascii=False),
            sensors=json.dumps(sensors, ensure_ascii=False),
        )

    # ─── MAIN PAGE ────────────────────────────────────────────────

    @app.route("/")
    def index():
        sub = get_subscriber()
        meta = sub.cache.get_all_meta() if sub else {}
        sensors_json = json.dumps(meta, ensure_ascii=False)
        # Проверить есть ли архив
        has_archive = db.data_tables_exist() or (_hq is not None and
                       db.get_total_readings() > 0)
        return render_template_string(DASHBOARD_HTML,
                                      sensors_meta=sensors_json,
                                      has_archive=has_archive)

    # Регистрируем subscriber reference — вызывается из main.py
    app._set_subscriber = set_subscriber

    return app


# ═══════════════════════════════════════════════════════════════════
# HTML DASHBOARD (встроен в Python-файл для удобства)
# ═══════════════════════════════════════════════════════════════════

DASHBOARD_HTML = r"""<!DOCTYPE html>
<html lang="ru">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Мониторинг изомеризации лёгких нефтей</title>
<link href="https://fonts.googleapis.com/css2?family=Share+Tech+Mono&family=Rajdhani:wght@500;700&family=Exo+2:wght@300;400;600&display=swap" rel="stylesheet">
<script src="https://cdn.jsdelivr.net/npm/chart.js@4.4.0/dist/chart.umd.min.js"></script>
<style>
:root{
  --bg:#f0f2f5;--panel:#ffffff;--panel2:#f7f8fa;--border:#dde2ea;
  --accent:#1a6fe8;--accent2:#0d4fc4;
  --green:#1a9e5c;--yellow:#d4860a;--red:#d63031;--orange:#e17055;
  --text:#1a2332;--dim:#6b7a8d;--dim2:#9aa5b4;
  --shadow:0 1px 4px rgba(0,0,0,0.08),0 2px 12px rgba(0,0,0,0.04);
  --shadow-sm:0 1px 3px rgba(0,0,0,0.06);
}
*{margin:0;padding:0;box-sizing:border-box;}
body{background:var(--bg);color:var(--text);font-family:'Exo 2',sans-serif;height:100vh;display:flex;flex-direction:column;overflow:hidden;}

/* HEADER */
header{background:var(--panel);border-bottom:2px solid var(--border);padding:0 20px;height:56px;display:flex;align-items:center;gap:20px;flex-shrink:0;z-index:10;position:relative;box-shadow:var(--shadow);}
.logo{font-family:'Rajdhani',sans-serif;font-size:16px;font-weight:700;color:var(--text);letter-spacing:.5px;display:flex;align-items:center;gap:8px;}
.logo-badge{background:linear-gradient(135deg,var(--accent2),var(--accent));padding:3px 8px;border-radius:4px;font-size:12px;color:#fff;}
.hdr-sim{background:rgba(212,134,10,.1);border:1px solid rgba(212,134,10,.3);color:var(--yellow);font-size:10px;letter-spacing:1.5px;padding:3px 10px;border-radius:4px;font-family:'Share Tech Mono',monospace;animation:pblink 2s infinite;}
@keyframes pblink{0%,100%{opacity:1}50%{opacity:.5}}
.hdr-clock{font-family:'Share Tech Mono',monospace;font-size:13px;color:var(--accent);font-weight:600;}
.hdr-right{margin-left:auto;display:flex;gap:8px;align-items:center;}
.btn{background:rgba(0,212,255,.08);border:1px solid var(--border);color:var(--text);font-family:'Exo 2',sans-serif;font-size:12px;padding:5px 12px;border-radius:4px;cursor:pointer;transition:all .15s;}
.btn:hover{background:rgba(0,212,255,.15);border-color:var(--accent);color:var(--accent);}
.btn.on{background:rgba(26,158,92,.1);border-color:var(--green);color:var(--green);}
.speed-grp{display:flex;gap:3px;}
.spd{padding:4px 8px;font-size:11px;font-family:'Share Tech Mono',monospace;}
.spd.cur{background:rgba(26,111,232,.12);border-color:var(--accent);color:var(--accent);font-weight:600;}
.sse-dot{width:8px;height:8px;border-radius:50%;background:var(--dim2);transition:background .3s;}
.sse-dot.live{background:var(--green);box-shadow:0 0 5px rgba(26,158,92,.5);}

/* STATS */
.statsbar{display:flex;gap:0;background:var(--border);border-bottom:1px solid var(--border);flex-shrink:0;}
.stat{flex:1;background:var(--panel);padding:8px 16px;display:flex;align-items:center;gap:10px;border-right:1px solid var(--border);}
.stat-lbl{font-size:10px;text-transform:uppercase;letter-spacing:1px;color:var(--dim);}
.stat-val{font-family:'Share Tech Mono',monospace;font-size:18px;font-weight:700;}
.ok{color:var(--green)}.warn{color:var(--yellow)}.alarm{color:var(--red);font-weight:700;}

/* LAYOUT */
.layout{display:grid;grid-template-columns:200px 1fr 240px;flex:1;overflow:hidden;position:relative;}

/* SIDEBAR */
.sidebar{background:var(--panel);border-right:1px solid var(--border);overflow-y:auto;padding:8px 0;box-shadow:2px 0 8px rgba(0,0,0,0.04);}
.sidebar::-webkit-scrollbar{width:3px;}
.sidebar::-webkit-scrollbar-thumb{background:var(--border);}
.sec-hdr{padding:8px 12px 4px;font-size:9px;text-transform:uppercase;letter-spacing:1.5px;color:var(--dim2);display:flex;align-items:center;gap:6px;font-weight:600;}
.sec-hdr::after{content:'';flex:1;height:1px;background:var(--border);}
.si{padding:6px 12px;cursor:pointer;display:flex;align-items:center;gap:6px;border-left:3px solid transparent;transition:all .1s;}
.si:hover{background:rgba(26,111,232,.06);}
.si.sel{background:rgba(26,111,232,.09);border-left-color:var(--accent);}
.sdot{width:5px;height:5px;border-radius:50%;flex-shrink:0;}
.sdot.ok{background:var(--green);}
.sdot.warn{background:var(--yellow);}
.sdot.alarm{background:var(--red);animation:blink .7s infinite;}
@keyframes blink{0%,100%{opacity:1}50%{opacity:.1}}
.si-tag{font-family:'Share Tech Mono',monospace;font-size:10px;color:var(--accent);font-weight:600;}
.si-name{font-size:9px;color:var(--dim);white-space:nowrap;overflow:hidden;text-overflow:ellipsis;max-width:100px;}
.si-val{margin-left:auto;font-family:'Share Tech Mono',monospace;font-size:10px;flex-shrink:0;}

/* CENTER */
.center{overflow-y:auto;padding:14px;display:flex;flex-direction:column;gap:12px;background:var(--bg);}
.center::-webkit-scrollbar{width:3px;}
.center::-webkit-scrollbar-thumb{background:var(--border);}
.card{background:var(--panel);border:1px solid var(--border);border-radius:8px;overflow:hidden;box-shadow:var(--shadow-sm);}
.card-hdr{padding:10px 14px;background:var(--panel2);border-bottom:1px solid var(--border);display:flex;align-items:center;gap:10px;}
.card-tag{font-family:'Share Tech Mono',monospace;font-size:11px;color:var(--accent);font-weight:700;letter-spacing:.5px;}
.card-title{font-size:11px;font-weight:600;color:var(--text);flex:1;}
.card-val{font-family:'Share Tech Mono',monospace;font-size:18px;font-weight:700;}
.badge{padding:2px 7px;border-radius:3px;font-size:9px;font-weight:600;letter-spacing:.5px;border:1px solid;}
.badge.ok{background:rgba(0,255,136,.1);color:var(--green);border-color:rgba(0,255,136,.2);}
.badge.warn{background:rgba(255,204,0,.1);color:var(--yellow);border-color:rgba(255,204,0,.2);}
.badge.alarm{background:rgba(255,51,85,.1);color:var(--red);border-color:rgba(255,51,85,.2);}
.card-body{padding:10px 14px 6px;}
.card-foot{padding:4px 14px 8px;display:flex;gap:14px;}
.fm{font-size:10px;color:var(--dim);}
.fm span{font-family:'Share Tech Mono',monospace;color:var(--text);font-size:11px;}
.flim{margin-left:auto;font-size:9px;color:var(--dim);}

/* FILTERS */
.filters{display:flex;gap:4px;padding:8px 12px 0;}
.fb{padding:2px 8px;font-size:10px;border-radius:3px;cursor:pointer;border:1px solid var(--border);background:var(--panel2);color:var(--dim);font-family:'Share Tech Mono',monospace;transition:all .1s;}

/* RIGHT */
.rpanel{background:var(--panel2);border-left:1px solid var(--border);overflow-y:auto;padding:12px;display:flex;flex-direction:column;gap:12px;}
.rpanel::-webkit-scrollbar{width:3px;}
.rpanel::-webkit-scrollbar-thumb{background:var(--border);}
.rpanel-title{font-size:10px;text-transform:uppercase;letter-spacing:1.5px;color:var(--dim);padding-bottom:6px;border-bottom:2px solid var(--border);font-weight:700;}

/* GAUGES */
.gauge-grid{display:grid;grid-template-columns:1fr 1fr;gap:8px;}
.gc{background:var(--panel);border:1px solid var(--border);border-radius:8px;padding:10px;text-align:center;box-shadow:var(--shadow-sm);}
.gc-tag{font-family:'Share Tech Mono',monospace;font-size:9px;color:var(--accent);margin-bottom:3px;font-weight:700;letter-spacing:.5px;}
.gc-val{font-family:'Share Tech Mono',monospace;font-size:13px;font-weight:700;margin:2px 0;}
.gc-unit{font-size:9px;color:var(--dim);}
.gc-name{font-size:8px;color:var(--dim);line-height:1.2;margin-top:3px;}
.gc-bar-wrap{height:5px;background:var(--border);border-radius:3px;margin:5px 0;overflow:hidden;}
.gc-bar{height:100%;border-radius:3px;transition:width .4s;}

/* ALARMS */
.alarm-list{display:flex;flex-direction:column;gap:5px;}
.ai{background:var(--panel);border:1px solid;border-radius:6px;padding:7px 9px;box-shadow:var(--shadow-sm);}
.ai.alarm{border-color:rgba(214,48,49,.3);background:rgba(214,48,49,.03);}
.ai.warn{border-color:rgba(212,134,10,.3);background:rgba(212,134,10,.03);}
.ai-tag{font-family:'Share Tech Mono',monospace;font-size:10px;color:var(--accent);}
.ai-msg{font-size:9px;color:var(--text);margin:2px 0;line-height:1.3;}
.ai-time{font-size:8px;color:var(--dim);font-family:'Share Tech Mono',monospace;}
.no-alarm{padding:16px;text-align:center;color:var(--green);font-size:11px;background:rgba(26,158,92,.06);border:1px solid rgba(26,158,92,.2);border-radius:6px;}

/* SYSTEM INFO */
.sys-grid{display:grid;grid-template-columns:1fr 1fr;gap:6px;}
.sys-item{background:var(--panel);border:1px solid var(--border);border-radius:6px;padding:8px;box-shadow:var(--shadow-sm);}
.sys-lbl{font-size:9px;color:var(--dim);}
.sys-val{font-family:'Share Tech Mono',monospace;font-size:13px;color:var(--accent);margin-top:2px;font-weight:600;}
</style>
</head>
<body>

<header>
  <div class="logo">Мониторинг изомеризации лёгких нефтей</div>
  <div class="hdr-sim">● СИМУЛЯЦИЯ</div>
  <div class="hdr-clock" id="clock">00:00 / тик 0</div>
  <a href="/historical" style="color:var(--dim);font-size:11px;text-decoration:none;padding:4px 10px;border:1px solid var(--border);border-radius:4px;" onmouseover="this.style.color='var(--accent)';this.style.borderColor='var(--accent)'" onmouseout="this.style.color='var(--dim)';this.style.borderColor='var(--border)'">📊 История</a>
  <div style="display:flex;gap:6px;align-items:center;">
    <span style="font-size:10px;color:var(--dim)">Скорость:</span>
    <div class="speed-grp">
      <button class="btn spd cur" onclick="setSpeed(1,this)">×1</button>
      <button class="btn spd" onclick="setSpeed(5,this)">×5</button>
      <button class="btn spd" onclick="setSpeed(10,this)">×10</button>
      <button class="btn spd" onclick="setSpeed(30,this)">×30</button>
    </div>
  </div>
  <div class="hdr-right">
    {% if has_archive %}
    <span style="font-size:10px;padding:4px 10px;background:rgba(0,255,136,0.08);border:1px solid rgba(0,255,136,0.2);border-radius:4px;color:var(--green)">💾 Архив загружен</span>
    {% else %}
    <span style="font-size:10px;padding:4px 10px;background:rgba(255,204,0,0.08);border:1px solid rgba(255,204,0,0.2);border-radius:4px;color:var(--yellow)" title="Запусти etl_load.py для загрузки архива">💾 Архив не загружен</span>
    {% endif %}
    <div class="sse-dot" id="sseDot" title="SSE поток"></div>
    <button class="btn on" id="playBtn" onclick="togglePause()">⏸ Пауза</button>
  </div>
</header>

<div class="statsbar">
  <div class="stat"><span style="font-size:18px">📡</span><div><div class="stat-lbl">Датчиков онлайн</div><div class="stat-val ok" id="sTotal">—</div></div></div>
  <div class="stat"><span style="font-size:18px">✅</span><div><div class="stat-lbl">В норме</div><div class="stat-val ok" id="sOk">—</div></div></div>
  <div class="stat"><span style="font-size:18px">⚠️</span><div><div class="stat-lbl">Предупреждений</div><div class="stat-val warn" id="sWarn">—</div></div></div>
  <div class="stat"><span style="font-size:18px">🔴</span><div><div class="stat-lbl">Аварий</div><div class="stat-val alarm" id="sAlarm">—</div></div></div>
  <div class="stat"><span style="font-size:18px">💾</span><div><div class="stat-lbl">Записей в БД</div><div class="stat-val ok" id="sDb">—</div></div></div>
</div>

<div class="layout">

  <!-- SIDEBAR -->
  <div class="sidebar">
    <div class="filters" id="filters">
      <button class="fb" style="color:#ff6432;border-color:#ff6432" data-t="T" onclick="toggleFilter('T',this)">T</button>
      <button class="fb" style="color:#0088ff;border-color:#0088ff" data-t="P" onclick="toggleFilter('P',this)">P</button>
      <button class="fb" style="color:#00ff88;border-color:#00ff88" data-t="F" onclick="toggleFilter('F',this)">F</button>
      <button class="fb" style="color:#ffaa00;border-color:#ffaa00" data-t="L" onclick="toggleFilter('L',this)">L</button>
    </div>
    <div id="sensorList" style="margin-top:6px;"></div>
  </div>

  <!-- CENTER -->
  <div class="center" id="center"></div>

  <!-- RIGHT -->
  <div class="rpanel">
    <div class="rpanel-title">Аналоговые индикаторы</div>
    <div class="gauge-grid" id="gaugeGrid"></div>
    <div class="rpanel-title">Журнал нарушений</div>
    <div class="alarm-list" id="alarmList"></div>
    <div class="rpanel-title">ML-классификация</div>
    <div id="mlPanel"><div style="padding:12px;text-align:center;font-size:11px;color:var(--dim)">Ожидание отклонений...</div></div>
    <div class="rpanel-title">Состояние системы</div>
    <div class="sys-grid" id="sysGrid"></div>
  </div>

</div>

<script>
const SENSORS_META = {{ sensors_meta | safe }};
const TYPE_COLORS = {T:'#ff6432',P:'#0088ff',F:'#00ff88',L:'#ffaa00'};
const TYPE_NAMES  = {T:'Температура',P:'Давление',F:'Расход',L:'Уровень'};

// State
let liveData = {};       // tag -> {value, status}
let history  = {};       // tag -> [values]
let alarmLog = [];
let tick = 0, simT = 0;
let paused = false;
let activeFilters = new Set(['T','P','F','L']);
let selectedTag = null;
let charts = {};

const HIST_MAX = 80;
const GAUGE_TAGS = ['T19.T','T81.T','P71.P','P131.P','F8.F','F51.F','L44.L','L29.L'];
const CHART_SHOW = 8;   // сколько графиков показывать

// Init history buffers
Object.keys(SENSORS_META).forEach(tag => {
  history[tag] = [];
  liveData[tag] = {value: 0, status:'ok'};
});

// ─── SSE ─────────────────────────────────────────────────────
const es = new EventSource('/stream');
es.onopen = () => { document.getElementById('sseDot').className = 'sse-dot live'; };
es.onerror = () => { document.getElementById('sseDot').className = 'sse-dot'; };
es.onmessage = (e) => {
  const msg = JSON.parse(e.data);
  if (msg.type === 'batch') onBatch(msg);
};

function onBatch(msg) {
  tick = msg.tick;
  simT = msg.sim_t;
  const sensors = msg.sensors || {};
  Object.entries(sensors).forEach(([tag, d]) => {
    const prev = liveData[tag] ? liveData[tag].status : 'ok';
    liveData[tag] = d;
    if (!history[tag]) history[tag] = [];
    history[tag].push(d.value);
    if (history[tag].length > HIST_MAX) history[tag].shift();
    // Alarm detection
    if (prev === 'ok' && d.status !== 'ok') {
      addAlarmEvent(tag, d.value, d.status);
    }
  });
  renderAll();
}

function addAlarmEvent(tag, value, status) {
  const m = SENSORS_META[tag] || {};
  const hm = `${String(Math.floor(simT/60)).padStart(2,'0')}:${String(Math.floor(simT%60)).padStart(2,'0')}`;
  const mlResult = mlData[tag] || {};
  alarmLog.unshift({
    tag, value, status,
    name: m.name||tag, unit: m.unit||'', lo: m.lo, hi: m.hi, hm,
    ml_class: mlResult.class_name||null,
    ml_color: mlResult.color||null,
    ml_confidence: mlResult.confidence||null,
  });
  if (alarmLog.length > 30) alarmLog.pop();
}

// ─── RENDER ──────────────────────────────────────────────────
function renderAll() {
  renderClock();
  renderStats();
  renderSidebar();
  renderCharts();
  renderGauges();
  renderAlarms();
  fetchSysStats();
  fetchMLClassifications();
}

function renderClock() {
  const h = String(Math.floor(simT/60)).padStart(2,'0');
  const m = String(Math.floor(simT%60)).padStart(2,'0');
  document.getElementById('clock').textContent = `01.01.2017 ${h}:${m} / тик ${tick}`;
}

function renderStats() {
  let ok=0, warn=0, alarm=0;
  Object.values(liveData).forEach(d => {
    if(d.status==='ok') ok++;
    else if(d.status==='warn') warn++;
    else alarm++;
  });
  document.getElementById('sTotal').textContent = Object.keys(liveData).length;
  document.getElementById('sOk').textContent = ok;
  document.getElementById('sWarn').textContent = warn;
  document.getElementById('sAlarm').textContent = alarm;
}

let dbFetchTimer = 0;
function fetchSysStats() {
  if (tick - dbFetchTimer < 5) return;
  dbFetchTimer = tick;
  fetch('/api/stats').then(r=>r.json()).then(d => {
    document.getElementById('sDb').textContent =
      (d.db_total||0).toLocaleString('ru');
    renderSysGrid(d);
  }).catch(()=>{});
}

// ─── ML CLASSIFICATION ─────────────────────────────────────────────
let mlFetchTimer = 0;
let mlData = {};  // tag -> classification result

function fetchMLClassifications() {
  if (tick - mlFetchTimer < 3) return;
  mlFetchTimer = tick;
  fetch('/api/ml/classifications').then(r=>r.json()).then(data => {
    mlData = data;
    renderMLPanel();
    updateMLBadgesOnCharts();
  }).catch(()=>{});
}

function renderMLPanel() {
  const panel = document.getElementById('mlPanel');
  if (!panel) return;
  const entries = Object.entries(mlData).filter(([_, d]) => d && d.class_name);
  if (!entries.length) {
    panel.innerHTML = '<div style="padding:12px;text-align:center;font-size:11px;color:var(--dim)">Ожидание отклонений...</div>';
    return;
  }
  // Sort by confidence desc
  entries.sort((a,b) => (b[1].confidence||0) - (a[1].confidence||0));
  panel.innerHTML = entries.slice(0,6).map(([tag, d]) => `
    <div class="ml-panel">
      <div style="display:flex;align-items:center;gap:8px;margin-bottom:6px">
        <span style="font-family:'Share Tech Mono',monospace;font-size:10px;color:var(--accent);font-weight:700">${tag}</span>
        <span class="ml-badge" style="color:${d.color};border-color:${d.color};background:${d.color}18">
          🤖 ${d.class_name}
        </span>
        <span style="margin-left:auto;font-size:9px;font-family:'Share Tech Mono',monospace;color:var(--dim)">${Math.round((d.confidence||0)*100)}%</span>
      </div>
      <div class="ml-desc">${d.description||''}</div>
      ${d.probabilities ? renderProbaBar(d.probabilities, d.color) : ''}
    </div>`).join('');
}

function renderProbaBar(proba, mainColor) {
  return '<div style="margin-top:6px">' +
    Object.entries(proba).map(([name, p]) =>
      `<div class="ml-proba-row">
        <div class="ml-proba-label">${name}</div>
        <div class="ml-proba-bar">
          <div class="ml-proba-fill" style="width:${Math.round(p*100)}%;background:${p>0.3?mainColor:'var(--dim2)'}"></div>
        </div>
        <div class="ml-proba-pct">${Math.round(p*100)}%</div>
      </div>`
    ).join('') + '</div>';
}

function updateMLBadgesOnCharts() {
  Object.entries(mlData).forEach(([tag, d]) => {
    const el = document.getElementById('ml-badge-' + tag);
    if (!el || !d || !d.class_name) return;
    el.innerHTML = `<span class="ml-badge" style="color:${d.color};border-color:${d.color};background:${d.color}18">🤖 ${d.class_name}</span>`;
  });
}

function renderSysGrid(d) {
  const pub = d.publisher || {};
  const mqtt = d.mqtt_bus || {};
  const al = d.alarm || {};
  document.getElementById('sysGrid').innerHTML = [
    ['Датчиков', pub.sensor_count||'—'],
    ['Скорость', `×${pub.speed||1}`],
    ['MQTT pub', (mqtt.published||0).toLocaleString()],
    ['MQTT del', (mqtt.delivered||0).toLocaleString()],
    ['Аварий всего', al.total_alarms||0],
    ['Предупр.', al.total_warns||0],
  ].map(([l,v])=>`<div class="sys-item"><div class="sys-lbl">${l}</div><div class="sys-val">${v}</div></div>`).join('');
}

function renderSidebar() {
  let html = '';
  ['T','P','F','L'].forEach(type => {
    if (!activeFilters.has(type)) return;
    const tags = Object.keys(SENSORS_META).filter(t => SENSORS_META[t].type===type);
    html += `<div class="sec-hdr" style="color:${TYPE_COLORS[type]}">${TYPE_NAMES[type]}</div>`;
    tags.forEach(tag => {
      const d = liveData[tag] || {};
      const m = SENSORS_META[tag] || {};
      const sel = tag===selectedTag;
      const v = d.value !== undefined ? d.value.toFixed(2) : '—';
      html += `<div class="si${sel?' sel':''}" onclick="selectTag('${tag}')">
        <div class="sdot ${d.status||'ok'}"></div>
        <div style="flex:1;min-width:0">
          <div class="si-tag">${tag}</div>
          <div class="si-name">${m.name||''}</div>
        </div>
        <div class="si-val">${v}</div>
      </div>`;
    });
  });
  document.getElementById('sensorList').innerHTML = html;
}

function selectTag(tag) {
  selectedTag = tag;
  renderCharts();
  renderSidebar();
}

// ─── CHARTS ──────────────────────────────────────────────────
let chartTags = [];

function getChartTags() {
  let list = [];
  if (selectedTag) list.push(selectedTag);
  ['T','P','F','L'].forEach(type => {
    if (!activeFilters.has(type)) return;
    const tags = Object.keys(SENSORS_META)
      .filter(t => SENSORS_META[t].type===type && t !== selectedTag);
    list.push(...tags.slice(0,2));
  });
  return [...new Set(list)].slice(0, CHART_SHOW);
}

function renderCharts() {
  const newTags = getChartTags();
  const center = document.getElementById('center');

  // Full re-render if tags changed
  const same = newTags.length===chartTags.length && newTags.every((t,i)=>t===chartTags[i]);
  if (!same) {
    Object.values(charts).forEach(c => c.destroy && c.destroy());
    charts = {};
    chartTags = newTags;
    center.innerHTML = '';
    newTags.forEach(tag => {
      const card = buildCard(tag);
      center.appendChild(card);
      drawChart(tag);
    });
  } else {
    // Just update existing charts
    newTags.forEach(tag => updateChart(tag));
  }
}

function buildCard(tag) {
  const m = SENSORS_META[tag] || {};
  const d = liveData[tag] || {};
  const color = TYPE_COLORS[m.type||'T'];
  const div = document.createElement('div');
  div.className = 'card';
  div.id = `card-${tag}`;
  div.innerHTML = `
    <div class="card-hdr">
      <div class="card-tag">${tag}</div>
      <div class="card-title">${(m.name||'').substring(0,50)}</div>
      <div class="card-val" id="cv-${tag}" style="color:${color}">—</div>
      <span style="font-size:10px;color:var(--dim);margin:0 4px">${m.unit||''}</span>
      <div class="badge ok" id="badge-${tag}">НОРМА</div>
          <div id="ml-badge-${tag}"></div>
    </div>
    <div class="card-body"><canvas id="ch-${tag}" height="72"></canvas></div>
    <div class="card-foot">
      <div class="fm">Мин: <span id="mn-${tag}">—</span></div>
      <div class="fm">Макс: <span id="mx-${tag}">—</span></div>
      <div class="fm">Ср.: <span id="av-${tag}">—</span></div>
      <div class="flim">Норма: ${m.limits_text||'—'}</div>
    </div>`;
  return div;
}

function drawChart(tag) {
  const ctx = document.getElementById(`ch-${tag}`);
  if (!ctx) return;
  const m = SENSORS_META[tag] || {};
  const color = TYPE_COLORS[m.type||'T'];
  const hist = history[tag] || [];
  const labels = hist.map((_,i) => i - hist.length + 1);

  const datasets = [{
    label: tag, data: [...hist],
    borderColor: color, backgroundColor: color+'15',
    borderWidth: 1.5, fill: true, tension: 0.3,
    pointRadius: 0, pointHoverRadius: 3
  }];
  if (m.hi != null) datasets.push({label:'hi',data:new Array(hist.length).fill(m.hi),borderColor:'rgba(255,51,85,.5)',borderWidth:1,borderDash:[3,3],pointRadius:0,fill:false});
  if (m.lo != null) datasets.push({label:'lo',data:new Array(hist.length).fill(m.lo),borderColor:'rgba(255,204,0,.5)',borderWidth:1,borderDash:[3,3],pointRadius:0,fill:false});

  charts[tag] = new Chart(ctx.getContext('2d'), {
    type:'line', data:{labels,datasets},
    options:{
      responsive:true, animation:{duration:0},
      plugins:{legend:{display:false}},
      scales:{
        x:{ticks:{color:'#5a7a9a',font:{size:8},maxTicksLimit:6},grid:{color:'rgba(26,58,92,.4)'}},
        y:{ticks:{color:'#5a7a9a',font:{size:8},maxTicksLimit:4},grid:{color:'rgba(26,58,92,.4)'}}
      }
    }
  });
  updateChartFooter(tag);
}

function updateChart(tag) {
  const c = charts[tag];
  if (!c) return;
  const m = SENSORS_META[tag] || {};
  const hist = history[tag] || [];
  const labels = hist.map((_,i) => i - hist.length + 1);
  c.data.labels = labels;
  c.data.datasets[0].data = [...hist];
  const hiDs = c.data.datasets.find(d=>d.label==='hi');
  const loDs = c.data.datasets.find(d=>d.label==='lo');
  if (hiDs) hiDs.data = new Array(hist.length).fill(m.hi);
  if (loDs) loDs.data = new Array(hist.length).fill(m.lo);
  c.update('none');

  const d = liveData[tag] || {};
  const cv = document.getElementById(`cv-${tag}`);
  if (cv) cv.textContent = d.value !== undefined ? d.value.toFixed(3) : '—';
  const badge = document.getElementById(`badge-${tag}`);
  if (badge) {
    badge.className = `badge ${d.status||'ok'}`;
    badge.textContent = d.status==='alarm'?'АВАРИЯ':d.status==='warn'?'ПРЕДУПР.':'НОРМА';
  }
  updateChartFooter(tag);
}

function updateChartFooter(tag) {
  const h = history[tag] || [];
  if (!h.length) return;
  const mn = Math.min(...h).toFixed(3), mx = Math.max(...h).toFixed(3);
  const av = (h.reduce((a,b)=>a+b,0)/h.length).toFixed(3);
  const e = id => document.getElementById(id);
  if(e(`mn-${tag}`)) e(`mn-${tag}`).textContent = mn;
  if(e(`mx-${tag}`)) e(`mx-${tag}`).textContent = mx;
  if(e(`av-${tag}`)) e(`av-${tag}`).textContent = av;
}

// ─── GAUGES ──────────────────────────────────────────────────
function renderGauges() {
  const grid = document.getElementById('gaugeGrid');
  const existingTags = [...grid.querySelectorAll('[data-gauge]')].map(el=>el.dataset.gauge);
  const needsBuild = existingTags.length === 0;

  if (needsBuild) {
    grid.innerHTML = GAUGE_TAGS.filter(t=>SENSORS_META[t]).map(tag => {
      const m = SENSORS_META[tag]||{};
      return `<div class="gc" data-gauge="${tag}">
        <div class="gc-tag">${tag}</div>
        <div class="gc-val ${(liveData[tag]||{}).status||'ok'}" id="gv-${tag}">—</div>
        <div class="gc-bar-wrap"><div class="gc-bar" id="gb-${tag}" style="width:50%;background:${TYPE_COLORS[m.type||'T']}"></div></div>
        <div class="gc-unit">${m.unit||''}</div>
        <div class="gc-name">${(m.name||'').substring(0,28)}</div>
      </div>`;
    }).join('');
  }

  GAUGE_TAGS.filter(t=>SENSORS_META[t]).forEach(tag => {
    const d = liveData[tag] || {};
    const m = SENSORS_META[tag] || {};
    const val = d.value;
    const gv = document.getElementById(`gv-${tag}`);
    if (gv) {
      gv.textContent = val !== undefined ? val.toFixed(2) : '—';
      gv.className = `gc-val ${d.status||'ok'}`;
    }
    const gb = document.getElementById(`gb-${tag}`);
    if (gb && val !== undefined) {
      let pct = 50;
      if (m.hi != null && m.lo != null) {
        pct = Math.max(0,Math.min(100, (val-m.lo)/(m.hi-m.lo)*100));
      } else if (m.hi != null) {
        pct = Math.max(0,Math.min(100, val/m.hi*100));
      }
      gb.style.width = pct + '%';
      gb.style.background = d.status==='alarm'?'#ff3355':d.status==='warn'?'#ffcc00':TYPE_COLORS[m.type||'T'];
    }
  });
}

// ─── ALARMS ──────────────────────────────────────────────────
function renderAlarms() {
  const el = document.getElementById('alarmList');
  if (!alarmLog.length) {
    el.innerHTML = '<div class="no-alarm">✅ Нарушений не обнаружено</div>';
    return;
  }
  el.innerHTML = alarmLog.slice(0,12).map(a => {
    const lim = a.hi!=null ? `> ${a.hi}` : a.lo!=null ? `< ${a.lo}` : '';
    return `<div class="ai ${a.status}">
      <div class="ai-tag">${a.status==='alarm'?'🔴':'⚠️'} ${a.tag}</div>
      <div class="ai-msg">${(a.name||'').substring(0,38)} — ${a.value.toFixed(3)} ${a.unit} ${lim}</div>
      <div class="ai-time">01.01.2017 ${a.hm}</div>
    </div>`;
  }).join('');
}

// ─── CONTROLS ────────────────────────────────────────────────
function togglePause() {
  paused = !paused;
  fetch('/api/control', {method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({action:paused?'pause':'resume'})});
  const btn = document.getElementById('playBtn');
  btn.textContent = paused ? '▶ Старт' : '⏸ Пауза';
  btn.className = paused ? 'btn' : 'btn on';
}

function setSpeed(spd, btn) {
  document.querySelectorAll('.spd').forEach(b => b.classList.remove('cur'));
  btn.classList.add('cur');
  fetch('/api/control', {method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({action:'speed',value:spd})});
}

function toggleFilter(type, btn) {
  if (activeFilters.has(type)) {
    if (activeFilters.size > 1) { activeFilters.delete(type); btn.style.opacity='0.4'; }
  } else {
    activeFilters.add(type);
    btn.style.opacity='1';
  }
  chartTags = [];
  renderSidebar();
  renderCharts();
}

// ─── INIT ─────────────────────────────────────────────────────
// Загрузить начальные данные
fetch('/api/sensors').then(r=>r.json()).then(data => {
  Object.entries(data).forEach(([tag,d]) => {
    liveData[tag] = d;
  });
  renderAll();
}).catch(()=>{});
</script>
</body>
</html>"""


# ═══════════════════════════════════════════════════════════════════
# HISTORY PAGE — просмотр архивных данных
# ═══════════════════════════════════════════════════════════════════

HISTORY_HTML = r"""<!DOCTYPE html>
<html lang="ru">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Архив данных — Мониторинг изомеризации</title>
<link href="https://fonts.googleapis.com/css2?family=Share+Tech+Mono&family=Rajdhani:wght@500;700&family=Exo+2:wght@300;400;600&display=swap" rel="stylesheet">
<script src="https://cdn.jsdelivr.net/npm/chart.js@4.4.0/dist/chart.umd.min.js"></script>
<style>
:root{--bg:#060c14;--panel:#0b1522;--panel2:#0e1c2e;--border:#1a3a5c;--accent:#00d4ff;--green:#00ff88;--yellow:#ffcc00;--red:#ff3355;--text:#c8ddf0;--dim:#5a7a9a;}
*{margin:0;padding:0;box-sizing:border-box;}
body{background:var(--bg);color:var(--text);font-family:'Exo 2',sans-serif;min-height:100vh;}
body::before{content:'';position:fixed;inset:0;background-image:linear-gradient(rgba(0,100,180,.04)1px,transparent 1px),linear-gradient(90deg,rgba(0,100,180,.04)1px,transparent 1px);background-size:40px 40px;pointer-events:none;}
header{background:linear-gradient(180deg,#0b1e35,#070f1c);border-bottom:1px solid var(--border);padding:0 20px;height:54px;display:flex;align-items:center;gap:16px;position:sticky;top:0;z-index:10;}
.logo{font-family:'Rajdhani',sans-serif;font-size:16px;font-weight:700;color:#fff;display:flex;align-items:center;gap:8px;}
.logo-badge{background:linear-gradient(135deg,var(--accent2),var(--accent));padding:3px 8px;border-radius:4px;font-size:12px;color:#fff;}
.btn{background:rgba(0,212,255,.08);border:1px solid var(--border);color:var(--text);font-family:'Exo 2',sans-serif;font-size:12px;padding:5px 12px;border-radius:4px;cursor:pointer;transition:all .15s;text-decoration:none;display:inline-block;}
.btn:hover,.btn:focus{background:rgba(0,212,255,.15);border-color:var(--accent);color:var(--accent);}
.btn.primary{background:rgba(0,212,255,.15);border-color:var(--accent);color:var(--accent);}

.page{max-width:1300px;margin:0 auto;padding:20px;position:relative;z-index:1;}
h2{font-family:'Rajdhani',sans-serif;font-size:20px;font-weight:700;color:#fff;margin-bottom:16px;}

.controls{background:var(--panel);border:1px solid var(--border);border-radius:6px;padding:16px;display:flex;flex-wrap:wrap;gap:14px;align-items:flex-end;margin-bottom:16px;}
.ctrl-group{display:flex;flex-direction:column;gap:5px;}
.ctrl-group label{font-size:10px;text-transform:uppercase;letter-spacing:1px;color:var(--dim);}
select,input[type=datetime-local],input[type=text]{
  background:var(--panel2);border:1px solid var(--border);color:var(--text);
  font-family:'Exo 2',sans-serif;font-size:12px;padding:6px 10px;border-radius:4px;
  min-width:180px;
}
select:focus,input:focus{outline:none;border-color:var(--accent);}
.ctrl-group select{min-width:220px;}

.stats-row{display:flex;gap:10px;flex-wrap:wrap;margin-bottom:16px;}
.stat-box{background:var(--panel);border:1px solid var(--border);border-radius:5px;padding:10px 16px;flex:1;min-width:120px;}
.stat-box .lbl{font-size:10px;text-transform:uppercase;letter-spacing:1px;color:var(--dim);}
.stat-box .val{font-family:'Share Tech Mono',monospace;font-size:18px;font-weight:700;color:var(--accent);margin-top:2px;}

.chart-card{background:var(--panel);border:1px solid var(--border);border-radius:6px;overflow:hidden;margin-bottom:16px;}
.chart-hdr{padding:10px 16px;background:var(--panel2);border-bottom:1px solid var(--border);display:flex;align-items:center;justify-content:space-between;gap:10px;}
.chart-hdr-title{font-size:12px;font-weight:600;color:#fff;}
.chart-body{padding:12px 16px;}

.viol-section{background:var(--panel);border:1px solid var(--border);border-radius:6px;padding:14px;}
.viol-section h3{font-size:12px;text-transform:uppercase;letter-spacing:1.5px;color:var(--dim);margin-bottom:10px;}
.viol-table{width:100%;border-collapse:collapse;font-size:11px;}
.viol-table th{padding:6px 10px;text-align:left;font-size:9px;text-transform:uppercase;letter-spacing:1px;color:var(--dim);border-bottom:1px solid var(--border);}
.viol-table td{padding:5px 10px;border-bottom:1px solid rgba(26,58,92,.5);}
.viol-table tr:hover td{background:rgba(0,212,255,.04);}
td.hi{color:var(--red);}td.lo{color:var(--yellow);}

.loading{text-align:center;padding:40px;color:var(--dim);font-size:13px;}
.empty{text-align:center;padding:30px;color:var(--dim);font-size:12px;background:rgba(0,0,0,.2);border-radius:4px;}
.tag-type{display:inline-block;padding:1px 5px;border-radius:2px;font-family:'Share Tech Mono',monospace;font-size:9px;margin-right:4px;}
.tag-type.T{background:rgba(255,100,50,.15);color:#ff6432;}
.tag-type.P{background:rgba(0,136,255,.15);color:#0088ff;}
.tag-type.F{background:rgba(0,255,136,.15);color:#00ff88;}
.tag-type.L{background:rgba(255,170,0,.15);color:#ffaa00;}
</style>
</head>
<body>
<header>
  <div class="logo">Архив данных</div>
  <a href="/" class="btn">← На мониторинг</a>
  <span style="font-size:11px;color:var(--dim)" id="archiveRange">Загрузка...</span>
</header>

<div class="page">
  <h2>Просмотр исторических данных</h2>

  <!-- Controls -->
  <div class="controls">
    <div class="ctrl-group">
      <label>Тип датчика</label>
      <select id="filterType" onchange="filterSensors()">
        <option value="">Все типы</option>
        <option value="T">T — Температура</option>
        <option value="P">P — Давление</option>
        <option value="F">F — Расход</option>
        <option value="L">L — Уровень</option>
      </select>
    </div>
    <div class="ctrl-group">
      <label>Датчик</label>
      <select id="sensorSelect">
        <option value="">— выберите датчик —</option>
      </select>
    </div>
    <div class="ctrl-group">
      <label>С</label>
      <input type="datetime-local" id="dateFrom" value="2017-01-01T00:00">
    </div>
    <div class="ctrl-group">
      <label>По</label>
      <input type="datetime-local" id="dateTo" value="2017-01-31T23:59">
    </div>
    <div class="ctrl-group">
      <label>Агрегация</label>
      <select id="aggSelect">
        <option value="">Все точки (поминутно)</option>
        <option value="hour">По часам (среднее)</option>
        <option value="day">По дням (среднее)</option>
      </select>
    </div>
    <button class="btn primary" onclick="loadData()">▶ Загрузить</button>
    <button class="btn" onclick="checkViolations()">⚠ Нарушения норм</button>
  </div>

  <!-- Stats -->
  <div class="stats-row">
    <div class="stat-box"><div class="lbl">Точек загружено</div><div class="val" id="stCount">—</div></div>
    <div class="stat-box"><div class="lbl">Среднее</div><div class="val" id="stAvg">—</div></div>
    <div class="stat-box"><div class="lbl">Минимум</div><div class="val" id="stMin">—</div></div>
    <div class="stat-box"><div class="lbl">Максимум</div><div class="val" id="stMax">—</div></div>
    <div class="stat-box"><div class="lbl">Плохих данных</div><div class="val" id="stBad">—</div></div>
  </div>

  <!-- Chart -->
  <div class="chart-card" id="chartCard" style="display:none">
    <div class="chart-hdr">
      <div class="chart-hdr-title" id="chartTitle">—</div>
      <div style="display:flex;gap:8px">
        <div id="loLine" style="font-size:10px;color:var(--yellow);display:none">— мин. норма: <span id="loVal"></span></div>
        <div id="hiLine" style="font-size:10px;color:var(--red);display:none">— макс. норма: <span id="hiVal"></span></div>
      </div>
    </div>
    <div class="chart-body"><canvas id="histChart" height="120"></canvas></div>
  </div>

  <!-- Violations -->
  <div class="viol-section" id="violSection" style="display:none">
    <h3>Нарушения нормы — <span id="violTag"></span></h3>
    <div id="violContent"><div class="loading">Загрузка...</div></div>
  </div>
</div>

<script>
const ALL_SENSORS = {{ sensors | safe }};
const DATE_RANGE  = {{ date_range | safe }};

let chart = null;
let currentMeta = null;

// Init
window.onload = () => {
  // Show archive range
  if (DATE_RANGE.min && DATE_RANGE.max) {
    document.getElementById('archiveRange').textContent =
      `Архив: ${DATE_RANGE.min.substring(0,10)} — ${DATE_RANGE.max.substring(0,10)}`;
    document.getElementById('dateFrom').value =
      DATE_RANGE.min ? DATE_RANGE.min.substring(0,16) : '2017-01-01T00:00';
    const toDate = new Date(DATE_RANGE.min);
    toDate.setDate(toDate.getDate() + 30);
    document.getElementById('dateTo').value =
      toDate.toISOString().substring(0,16);
  }
  fillSensorList('');
};

function fillSensorList(typeFilter) {
  const sel = document.getElementById('sensorSelect');
  sel.innerHTML = '<option value="">— выберите датчик —</option>';
  ALL_SENSORS
    .filter(s => !typeFilter || s.sensor_type === typeFilter)
    .forEach(s => {
      const opt = document.createElement('option');
      opt.value = s.tag;
      opt.textContent = `${s.tag}  —  ${(s.description||'').substring(0,50)}`;
      opt.dataset.type = s.sensor_type;
      opt.dataset.lo   = s.lo || '';
      opt.dataset.hi   = s.hi || '';
      sel.appendChild(opt);
    });
}

function filterSensors() {
  fillSensorList(document.getElementById('filterType').value);
}

async function loadData() {
  const tag   = document.getElementById('sensorSelect').value;
  const from  = document.getElementById('dateFrom').value.replace('T',' ') + ':00';
  const to    = document.getElementById('dateTo').value.replace('T',' ') + ':59';
  const agg   = document.getElementById('aggSelect').value;

  if (!tag) { alert('Выберите датчик'); return; }

  document.getElementById('chartCard').style.display = 'none';
  document.getElementById('stCount').textContent = '⏳';

  const params = new URLSearchParams({tag, from, to, ...(agg && {agg}), limit: 10000});
  const resp = await fetch(`/api/archive/query?${params}`);
  const json = await resp.json();

  const data  = json.data  || [];
  const stats = json.stats || {};

  // Stats
  document.getElementById('stCount').textContent = (stats.count||0).toLocaleString('ru');
  document.getElementById('stAvg').textContent = stats.avg != null ? (+stats.avg).toFixed(3) : '—';
  document.getElementById('stMin').textContent = stats.min != null ? (+stats.min).toFixed(3) : '—';
  document.getElementById('stMax').textContent = stats.max != null ? (+stats.max).toFixed(3) : '—';
  document.getElementById('stBad').textContent = stats.bad_count || 0;

  if (!data.length) {
    document.getElementById('stCount').textContent = '0 — нет данных';
    return;
  }

  // Find sensor meta for limits
  const meta = ALL_SENSORS.find(s => s.tag === tag) || {};
  currentMeta = meta;

  drawChart(tag, data, meta, agg);
}

function drawChart(tag, data, meta, agg) {
  const labels = data.map(d => {
    const s = d.ts || '';
    return agg === 'day' ? s.substring(0,10) :
           agg === 'hour' ? s.substring(5,16) :
           s.substring(5,16);
  });
  const values = data.map(d => d.value);

  const card = document.getElementById('chartCard');
  card.style.display = 'block';

  const color = {T:'#ff6432',P:'#0088ff',F:'#00ff88',L:'#ffaa00'}[meta.sensor_type||'T'] || '#00d4ff';
  document.getElementById('chartTitle').textContent =
    `${tag} — ${meta.description||''} [${meta.sensor_type||'?'}]`;

  // Limit lines
  const lo = meta.lo != null ? parseFloat(meta.lo) : null;
  const hi = meta.hi != null ? parseFloat(meta.hi) : null;
  if (hi != null) {
    document.getElementById('hiLine').style.display = 'block';
    document.getElementById('hiVal').textContent = hi;
  } else {
    document.getElementById('hiLine').style.display = 'none';
  }
  if (lo != null) {
    document.getElementById('loLine').style.display = 'block';
    document.getElementById('loVal').textContent = lo;
  } else {
    document.getElementById('loLine').style.display = 'none';
  }

  if (chart) chart.destroy();

  const datasets = [{
    label: tag, data: values,
    borderColor: color, backgroundColor: color + '15',
    borderWidth: 1.2, fill: true, tension: 0.2, pointRadius: 0,
  }];
  if (hi != null) datasets.push({label:'Верхняя норма',data:new Array(values.length).fill(hi),borderColor:'rgba(255,51,85,.6)',borderWidth:1.5,borderDash:[5,5],pointRadius:0,fill:false});
  if (lo != null) datasets.push({label:'Нижняя норма',data:new Array(values.length).fill(lo),borderColor:'rgba(255,204,0,.6)',borderWidth:1.5,borderDash:[5,5],pointRadius:0,fill:false});

  // Show min/max band if aggregated
  if (agg && data[0] && data[0].min_val !== undefined) {
    datasets.push({
      label:'Мин-Макс',
      data: data.map(d=>d.max_val),
      borderColor:'transparent',
      backgroundColor: color + '20',
      fill: '+1', pointRadius: 0,
    });
    datasets.push({
      label:'_',
      data: data.map(d=>d.min_val),
      borderColor:'transparent',
      backgroundColor: color + '20',
      fill: false, pointRadius: 0,
    });
  }

  const ctx = document.getElementById('histChart').getContext('2d');
  // Downsampling for performance
  const maxPts = 2000;
  let lbls = labels, vals_ds = values;
  if (labels.length > maxPts) {
    const step = Math.ceil(labels.length / maxPts);
    lbls = labels.filter((_,i) => i % step === 0);
    datasets[0].data = values.filter((_,i) => i % step === 0);
  }

  chart = new Chart(ctx, {
    type: 'line',
    data: { labels: lbls, datasets },
    options: {
      responsive: true,
      animation: { duration: 300 },
      plugins: {
        legend: { display: false },
        tooltip: {
          mode: 'index', intersect: false,
          callbacks: {
            label: ctx => `${ctx.dataset.label}: ${ctx.parsed.y?.toFixed(3)}`
          }
        }
      },
      scales: {
        x: { ticks: { color: '#5a7a9a', font: { size: 9 }, maxTicksLimit: 12 }, grid: { color: 'rgba(26,58,92,.4)' } },
        y: { ticks: { color: '#5a7a9a', font: { size: 9 } }, grid: { color: 'rgba(26,58,92,.4)' } }
      }
    }
  });
}

async function checkViolations() {
  const tag  = document.getElementById('sensorSelect').value;
  const from = document.getElementById('dateFrom').value.replace('T',' ') + ':00';
  const to   = document.getElementById('dateTo').value.replace('T',' ') + ':59';
  if (!tag) { alert('Выберите датчик'); return; }

  const meta = ALL_SENSORS.find(s => s.tag === tag) || {};
  const lo = meta.lo, hi = meta.hi;

  if (lo == null && hi == null) {
    alert('Для этого датчика нет норм в регламенте');
    return;
  }

  const sec = document.getElementById('violSection');
  sec.style.display = 'block';
  document.getElementById('violTag').textContent = tag;
  document.getElementById('violContent').innerHTML = '<div class="loading">⏳ Ищу нарушения...</div>';

  const params = new URLSearchParams({tag, from, to,
    ...(lo != null && {lo}), ...(hi != null && {hi})});
  const resp = await fetch(`/api/archive/violations?${params}`);
  const json = await resp.json();
  const viols = json.violations || [];

  if (!viols.length) {
    document.getElementById('violContent').innerHTML =
      '<div class="empty">✅ Нарушений нормы не обнаружено за выбранный период</div>';
    return;
  }

  let html = `<p style="font-size:11px;color:var(--dim);margin-bottom:8px">
    Найдено нарушений: <b style="color:var(--red)">${viols.length.toLocaleString('ru')}</b>
    ${hi != null ? ` (верхняя норма: ${hi})` : ''}${lo != null ? ` (нижняя норма: ${lo})` : ''}
  </p>
  <table class="viol-table">
    <thead><tr><th>Дата/время</th><th>Значение</th><th>Отклонение</th></tr></thead><tbody>`;

  viols.slice(0, 200).forEach(v => {
    let cls = '', dev = '';
    if (hi != null && v.value > hi) {
      cls = 'hi'; dev = `+${(v.value - hi).toFixed(3)} (↑${((v.value/hi-1)*100).toFixed(1)}%)`;
    } else if (lo != null && v.value < lo) {
      cls = 'lo'; dev = `${(v.value - lo).toFixed(3)} (↓${((1-v.value/lo)*100).toFixed(1)}%)`;
    }
    html += `<tr><td>${v.ts}</td><td class="${cls}">${v.value}</td><td class="${cls}">${dev}</td></tr>`;
  });
  if (viols.length > 200) {
    html += `<tr><td colspan="3" style="color:var(--dim);text-align:center">... ещё ${(viols.length-200).toLocaleString('ru')} записей</td></tr>`;
  }
  html += '</tbody></table>';
  document.getElementById('violContent').innerHTML = html;
}
</script>
</body>
</html>"""


HISTORICAL_HTML = r"""<!DOCTYPE html>
<html lang="ru">
<head>
<meta charset="UTF-8">
<title>Исторические данные — Мониторинг изомеризации</title>
<link href="https://fonts.googleapis.com/css2?family=Share+Tech+Mono&family=Exo+2:wght@300;400;600&display=swap" rel="stylesheet">
<script src="https://cdn.jsdelivr.net/npm/chart.js@4.4.0/dist/chart.umd.min.js"></script>
<style>
:root{
  --bg:#f0f2f5;--panel:#ffffff;--panel2:#f7f8fa;--border:#dde2ea;
  --accent:#1a6fe8;--accent2:#0d4fc4;
  --green:#1a9e5c;--yellow:#d4860a;--red:#d63031;
  --text:#1a2332;--dim:#6b7a8d;--dim2:#9aa5b4;
  --shadow:0 1px 4px rgba(0,0,0,0.08),0 2px 12px rgba(0,0,0,0.04);
  --shadow-sm:0 1px 3px rgba(0,0,0,0.06);
}
*{margin:0;padding:0;box-sizing:border-box;}
body{background:var(--bg);color:var(--text);font-family:'Exo 2',sans-serif;min-height:100vh;}
header{background:var(--panel);border-bottom:2px solid var(--border);padding:0 24px;height:56px;display:flex;align-items:center;gap:16px;box-shadow:var(--shadow);}
.logo{font-family:'Exo 2',sans-serif;font-size:15px;font-weight:600;color:var(--text);}
.nav-link{color:var(--dim);font-size:12px;text-decoration:none;padding:4px 10px;border:1px solid var(--border);border-radius:4px;background:var(--panel);}
.nav-link:hover{color:var(--accent);border-color:var(--accent);background:#eef3fd;}
.content{max-width:1400px;margin:0 auto;padding:20px;}
.top-grid{display:grid;grid-template-columns:1fr 1fr 1fr;gap:12px;margin-bottom:20px;}
.info-card{background:var(--panel);border:1px solid var(--border);border-radius:8px;padding:14px 18px;box-shadow:var(--shadow-sm);}
.info-title{font-size:10px;text-transform:uppercase;letter-spacing:2px;color:var(--dim);margin-bottom:8px;}
.info-val{font-family:'Share Tech Mono',monospace;font-size:22px;font-weight:700;color:var(--accent);}
.info-sub{font-size:11px;color:var(--dim);margin-top:4px;}
.two-col{display:grid;grid-template-columns:280px 1fr;gap:16px;align-items:start;}
.tag-list-wrap{background:var(--panel);border:1px solid var(--border);border-radius:8px;overflow:hidden;box-shadow:var(--shadow);}
.tag-search{width:100%;background:var(--panel2);border:none;border-bottom:1px solid var(--border);color:var(--text);font-family:'Exo 2',sans-serif;font-size:12px;padding:10px 14px;outline:none;}
.tag-search::placeholder{color:var(--dim);}
.tag-filter{display:flex;gap:2px;padding:8px;border-bottom:1px solid var(--border);}
.tf{padding:3px 8px;font-size:10px;border-radius:3px;cursor:pointer;border:1px solid var(--border);background:var(--panel2);color:var(--dim);font-family:'Share Tech Mono',monospace;}
.tf.on-T{background:rgba(255,100,50,.12);border-color:#ff6432;color:#ff6432;}
.tf.on-P{background:rgba(0,136,255,.12);border-color:#0088ff;color:#0088ff;}
.tf.on-F{background:rgba(0,255,136,.12);border-color:#00ff88;color:#00ff88;}
.tf.on-L{background:rgba(255,170,0,.12);border-color:#ffaa00;color:#ffaa00;}
.tag-list{max-height:calc(100vh - 280px);overflow-y:auto;}
.tag-list::-webkit-scrollbar{width:3px;}
.tag-list::-webkit-scrollbar-thumb{background:var(--border);}
.ti{padding:8px 14px;cursor:pointer;border-left:3px solid transparent;transition:all .1s;display:flex;justify-content:space-between;align-items:center;}
.ti:hover{background:rgba(26,111,232,.06);}
.ti.sel{background:rgba(26,111,232,.09);border-left-color:var(--accent);}
.ti-tag{font-family:'Share Tech Mono',monospace;font-size:10px;color:var(--accent);}
.ti-name{font-size:9px;color:var(--dim);margin-top:1px;max-width:160px;white-space:nowrap;overflow:hidden;text-overflow:ellipsis;}
.ti-count{font-size:9px;color:var(--dim);font-family:'Share Tech Mono',monospace;}
.chart-panel{background:var(--panel);border:1px solid var(--border);border-radius:8px;overflow:hidden;box-shadow:var(--shadow);}
.chart-hdr{background:var(--panel2);border-bottom:1px solid var(--border);padding:12px 18px;display:flex;align-items:center;gap:12px;flex-wrap:wrap;}
.chart-tag{font-family:'Share Tech Mono',monospace;font-size:13px;color:var(--accent);}
.chart-name{font-size:12px;color:#fff;flex:1;}
.ctrl-row{display:flex;gap:8px;align-items:center;}
.sel{background:var(--panel);border:1px solid var(--border);color:var(--text);font-family:'Exo 2',sans-serif;font-size:11px;padding:5px 8px;border-radius:4px;cursor:pointer;}
.btn{background:var(--panel);border:1px solid var(--border);color:var(--dim);font-size:11px;padding:5px 12px;border-radius:4px;cursor:pointer;box-shadow:var(--shadow-sm);}
.btn:hover{border-color:var(--accent);color:var(--accent);background:#eef3fd;}
.chart-body{padding:16px;}
.stats-row{display:flex;gap:20px;padding:10px 18px;border-top:1px solid var(--border);}
.sm{font-size:11px;color:var(--dim);}
.sm span{font-family:'Share Tech Mono',monospace;color:var(--text);}
.empty-state{padding:60px;text-align:center;color:var(--dim);font-size:14px;}
.etl-table{width:100%;border-collapse:collapse;font-size:11px;margin-top:12px;}
.etl-table th{padding:6px 12px;text-align:left;color:var(--dim);font-size:10px;text-transform:uppercase;letter-spacing:1px;border-bottom:1px solid var(--border);}
.etl-table td{padding:6px 12px;border-bottom:1px solid rgba(26,58,92,.4);font-family:'Share Tech Mono',monospace;}
.loading{padding:40px;text-align:center;color:var(--dim);}
.ml-badge{display:inline-flex;align-items:center;gap:5px;padding:2px 8px;border-radius:3px;font-size:9px;font-weight:700;letter-spacing:.5px;border:1px solid;white-space:nowrap;}
.ml-conf{font-size:9px;color:var(--dim);margin-top:2px;}
.ml-desc{font-size:9px;color:var(--dim);line-height:1.3;margin-top:3px;font-style:italic;}
.ml-panel{background:var(--panel2);border:1px solid var(--border);border-radius:6px;padding:10px;margin-top:6px;}
.ml-title{font-size:10px;text-transform:uppercase;letter-spacing:1.5px;color:var(--dim);font-weight:700;margin-bottom:8px;}
.ml-proba-row{display:flex;align-items:center;gap:6px;margin-bottom:4px;}
.ml-proba-label{font-size:9px;color:var(--dim);width:160px;flex-shrink:0;}
.ml-proba-bar{flex:1;height:6px;background:var(--border);border-radius:3px;overflow:hidden;}
.ml-proba-fill{height:100%;border-radius:3px;transition:width .5s;}
.ml-proba-pct{font-size:9px;font-family:'Share Tech Mono',monospace;color:var(--text);width:36px;text-align:right;}
</style>
</head>
<body>
<header>
  <div class="logo">📊 Исторические данные</div>
  <a href="/" class="nav-link">← Онлайн мониторинг</a>
  <div style="margin-left:auto;font-size:11px;color:var(--dim)" id="hdrStats"></div>
</header>

<div class="content">
  <!-- TOP STATS -->
  <div class="top-grid" id="topGrid">
    <div class="info-card">
      <div class="info-title">Записей в базе</div>
      <div class="info-val" id="totalRecs">—</div>
      <div class="info-sub">поминутные показания</div>
    </div>
    <div class="info-card">
      <div class="info-title">Тегов (датчиков)</div>
      <div class="info-val" id="totalTags">—</div>
      <div class="info-sub" id="periodsInfo">—</div>
    </div>
    <div class="info-card">
      <div class="info-title">Последняя загрузка</div>
      <div class="info-val" id="lastLoad">—</div>
      <div class="info-sub" id="lastLoadFile">—</div>
    </div>
  </div>

  <!-- MAIN -->
  <div class="two-col">
    <!-- TAG LIST -->
    <div class="tag-list-wrap">
      <input class="tag-search" placeholder="Поиск тега..." oninput="filterTags(this.value)">
      <div class="tag-filter">
        <button class="tf on-T" data-t="T" onclick="toggleTypeFilter('T',this)">T</button>
        <button class="tf on-P" data-t="P" onclick="toggleTypeFilter('P',this)">P</button>
        <button class="tf on-F" data-t="F" onclick="toggleTypeFilter('F',this)">F</button>
        <button class="tf on-L" data-t="L" onclick="toggleTypeFilter('L',this)">L</button>
        <span style="margin-left:auto;font-size:9px;color:var(--dim)" id="tagCountLbl"></span>
      </div>
      <div class="tag-list" id="tagList"><div class="loading">Загрузка...</div></div>
    </div>

    <!-- CHART PANEL -->
    <div>
      <div class="chart-panel">
        <div class="chart-hdr">
          <div>
            <div class="chart-tag" id="selTag">Выберите датчик</div>
            <div class="chart-name" id="selName">←</div>
          </div>
          <div class="ctrl-row" style="margin-left:auto">
            <select class="sel" id="limitSel" onchange="loadChart()">
              <option value="60">1 час</option>
              <option value="360">6 часов</option>
              <option value="1440" selected>1 сутки</option>
              <option value="4320">3 суток</option>
              <option value="10080">7 суток</option>
              <option value="43200">30 суток</option>
            </select>
            <input type="date" class="sel" id="dateFrom" onchange="loadChart()">
            <button class="btn" onclick="loadChart()">🔄 Обновить</button>
          </div>
        </div>
        <div class="chart-body">
          <div id="chartWrap" style="min-height:280px">
            <div class="empty-state">Выберите датчик из списка слева</div>
          </div>
        </div>
        <div class="stats-row" id="statsRow" style="display:none">
          <div class="sm">Мин: <span id="statMin">—</span></div>
          <div class="sm">Макс: <span id="statMax">—</span></div>
          <div class="sm">Среднее: <span id="statAvg">—</span></div>
          <div class="sm">Записей: <span id="statCount">—</span></div>
          <div class="sm">Единицы: <span id="statUnit">—</span></div>
          <div class="sm">Норма: <span id="statLim">—</span></div>
        </div>
      </div>

      <!-- ETL LOG -->
      <div class="info-card" style="margin-top:14px">
        <div class="info-title">Журнал загрузок (ETL)</div>
        <div id="etlLog"><div class="loading">—</div></div>
      </div>
    </div>
  </div>
</div>

<script>
const ALL_TAGS  = {{ tags_json | safe }};
const DB_STATS  = {{ stats_json | safe }};
const META      = {{ sensors_json | safe }};
const TCOLORS   = {T:'#ff6432',P:'#0088ff',F:'#00ff88',L:'#ffaa00'};

let selectedTag = null;
let activeTypeFilters = new Set(['T','P','F','L']);
let searchQuery = '';
let chart = null;

// ─── INIT ─────────────────────────────────────────────────────
function init() {
  // Stats
  document.getElementById('totalRecs').textContent =
    (DB_STATS.total||0).toLocaleString('ru');
  document.getElementById('totalTags').textContent = DB_STATS.tags||0;
  document.getElementById('periodsInfo').textContent =
    'Периоды: ' + (DB_STATS.periods||[]).join(', ') || '—';

  // Header
  document.getElementById('hdrStats').textContent =
    `${(DB_STATS.total||0).toLocaleString('ru')} записей · ${DB_STATS.tags||0} тегов`;

  renderTagList();
  loadEtlLog();
}

// ─── TAG LIST ──────────────────────────────────────────────────
function getFilteredTags() {
  return ALL_TAGS.filter(t => {
    const typeOk = !t.sensor_type || activeTypeFilters.has(t.sensor_type);
    const searchOk = !searchQuery ||
      t.tag.toLowerCase().includes(searchQuery) ||
      (t.name||'').toLowerCase().includes(searchQuery);
    return typeOk && searchOk;
  });
}

function renderTagList() {
  const tags = getFilteredTags();
  document.getElementById('tagCountLbl').textContent = `${tags.length} тегов`;
  if (!tags.length) {
    document.getElementById('tagList').innerHTML =
      '<div style="padding:20px;text-align:center;color:var(--dim);font-size:11px">Нет данных</div>';
    return;
  }
  document.getElementById('tagList').innerHTML = tags.map(t => `
    <div class="ti${t.tag===selectedTag?' sel':''}" onclick="selectTag('${t.tag}')">
      <div>
        <div class="ti-tag">${t.tag}</div>
        <div class="ti-name">${t.name||'—'}</div>
      </div>
      <div class="ti-count">${((t.count||0)/1000).toFixed(0)}k</div>
    </div>`).join('');
}

function filterTags(q) {
  searchQuery = q.toLowerCase();
  renderTagList();
}

function toggleTypeFilter(type, btn) {
  if (activeTypeFilters.has(type)) {
    if (activeTypeFilters.size > 1) {
      activeTypeFilters.delete(type);
      btn.className = 'tf';
    }
  } else {
    activeTypeFilters.add(type);
    btn.className = `tf on-${type}`;
  }
  renderTagList();
}

// ─── CHART ────────────────────────────────────────────────────
function selectTag(tag) {
  selectedTag = tag;
  renderTagList();
  const m = META[tag] || ALL_TAGS.find(t=>t.tag===tag) || {};
  document.getElementById('selTag').textContent = tag;
  document.getElementById('selName').textContent = m.name || '—';
  loadChart();
}

function loadChart() {
  if (!selectedTag) return;
  const limit = document.getElementById('limitSel').value;
  const dateFrom = document.getElementById('dateFrom').value;

  document.getElementById('chartWrap').innerHTML =
    '<div class="loading">Загрузка данных...</div>';

  let url = `/api/historical/${selectedTag}?limit=${limit}`;
  if (dateFrom) url += `&from=${dateFrom}T00:00:00&to=${dateFrom}T23:59:59`;

  fetch(url).then(r=>r.json()).then(d => {
    drawChart(selectedTag, d.data || [], d.stats || {});
  }).catch(e => {
    document.getElementById('chartWrap').innerHTML =
      `<div class="empty-state">Ошибка загрузки: ${e}</div>`;
  });
}

function drawChart(tag, data, stats) {
  const wrap = document.getElementById('chartWrap');

  if (!data.length) {
    wrap.innerHTML = '<div class="empty-state">Нет данных для этого тега</div>';
    return;
  }

  wrap.innerHTML = '<canvas id="mainChart" height="220"></canvas>';
  if (chart) { chart.destroy(); chart = null; }

  const m = META[tag] || ALL_TAGS.find(t=>t.tag===tag) || {};
  const color = TCOLORS[m.sensor_type || 'T'];
  const labels = data.map(r => r.ts ? r.ts.substring(5,16).replace('T',' ') : '');
  const values = data.map(r => r.value);

  const datasets = [{
    label: tag, data: values,
    borderColor: color, backgroundColor: color+'12',
    borderWidth: 1.2, fill: true, tension: 0.2,
    pointRadius: data.length > 500 ? 0 : 2,
    pointHoverRadius: 4,
    spanGaps: true,
  }];
  if (m.hi != null) datasets.push({
    label:'Макс. норма', data: new Array(values.length).fill(m.hi),
    borderColor:'rgba(255,51,85,.5)', borderWidth:1, borderDash:[4,4],
    pointRadius:0, fill:false
  });
  if (m.lo != null) datasets.push({
    label:'Мин. норма', data: new Array(values.length).fill(m.lo),
    borderColor:'rgba(255,204,0,.5)', borderWidth:1, borderDash:[4,4],
    pointRadius:0, fill:false
  });

  chart = new Chart(
    document.getElementById('mainChart').getContext('2d'), {
    type:'line', data:{labels, datasets},
    options:{
      responsive:true, animation:{duration:300},
      plugins:{
        legend:{display:true, labels:{color:'#5a7a9a',font:{size:10}}},
        tooltip:{mode:'index',intersect:false}
      },
      scales:{
        x:{ticks:{color:'#5a7a9a',font:{size:9},maxTicksLimit:12,maxRotation:0},
           grid:{color:'rgba(26,58,92,.4)'}},
        y:{ticks:{color:'#5a7a9a',font:{size:9},maxTicksLimit:6},
           grid:{color:'rgba(26,58,92,.4)'}}
      }
    }
  });

  // Stats row
  document.getElementById('statsRow').style.display = 'flex';
  document.getElementById('statMin').textContent = stats.min_val != null ? stats.min_val.toFixed(3) : '—';
  document.getElementById('statMax').textContent = stats.max_val != null ? stats.max_val.toFixed(3) : '—';
  document.getElementById('statAvg').textContent = stats.avg_val != null ? stats.avg_val.toFixed(3) : '—';
  document.getElementById('statCount').textContent = (stats.count||0).toLocaleString('ru');
  document.getElementById('statUnit').textContent = m.unit || '—';
  document.getElementById('statLim').textContent = m.limits_text || '—';
}

// ─── ETL LOG ──────────────────────────────────────────────────
function loadEtlLog() {
  fetch('/api/historical/tags').then(r=>r.json()).then(d => {
    const log = d.etl_log || [];
    const last = log[0];
    if (last) {
      document.getElementById('lastLoad').textContent =
        last.loaded_at ? last.loaded_at.substring(0,16) : '—';
      document.getElementById('lastLoadFile').textContent =
        `${last.filename} (${last.rows_loaded.toLocaleString('ru')} записей)`;
    }
    if (!log.length) {
      document.getElementById('etlLog').innerHTML =
        '<div style="padding:16px;font-size:11px;color:var(--dim)">Данные ещё не загружены. Запусти <code style="color:var(--accent)">python etl_load.py</code></div>';
      return;
    }
    document.getElementById('etlLog').innerHTML = `
      <table class="etl-table">
        <thead><tr>
          <th>Файл</th><th>Тип</th><th>Период</th>
          <th>Вставлено</th><th>Дублей</th><th>Тегов</th><th>Дата</th>
        </tr></thead>
        <tbody>
          ${log.map(r=>`<tr>
            <td>${r.filename}</td>
            <td style="color:${TCOLORS[r.sensor_type]||'var(--dim)'}">${r.sensor_type}</td>
            <td>${r.period}</td>
            <td style="color:var(--green)">${r.rows_loaded.toLocaleString('ru')}</td>
            <td style="color:var(--dim)">${r.rows_skipped.toLocaleString('ru')}</td>
            <td>${r.tags_count}</td>
            <td style="color:var(--dim)">${(r.loaded_at||'').substring(0,16)}</td>
          </tr>`).join('')}
        </tbody>
      </table>`;
  }).catch(()=>{});
}

init();
</script>
</body>
</html>"""
