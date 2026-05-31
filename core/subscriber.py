"""
core/subscriber.py

Подписчик данных (IoT Data Subscriber).

Получает сообщения из MQTT-шины и:
  1. Записывает в базу данных (time-series)
  2. Передаёт в движок аварийной сигнализации
  3. Ведёт in-memory кэш последних значений (для быстрого API)

В реальной системе это был бы отдельный сервис
(MQTT → InfluxDB bridge или Node-RED flow).
"""

import threading
from collections import deque, defaultdict
from core.mqtt_bus import MQTTBus, MQTTMessage
from core.database import Database


class SensorCache:
    """
    Быстрый in-memory кэш последних значений датчиков.
    Thread-safe. Хранит историю последних N значений.
    """

    def __init__(self, history_size: int = 120):
        self._data: dict = {}          # tag -> последнее значение
        self._history: dict = defaultdict(lambda: deque(maxlen=history_size))
        self._meta: dict = {}          # tag -> метаданные
        self._lock = threading.RLock()
        self._history_size = history_size

    def update(self, tag: str, value: float, status: str,
               tick: int, sim_t: float, unit: str = ""):
        with self._lock:
            self._data[tag] = {
                "value":  value,
                "status": status,
                "tick":   tick,
                "sim_t":  sim_t,
                "unit":   unit,
            }
            self._history[tag].append(value)

    def set_meta(self, tag: str, meta: dict):
        with self._lock:
            self._meta[tag] = meta

    def get_latest(self, tag: str) -> dict | None:
        with self._lock:
            return dict(self._data.get(tag, {}))

    def get_history(self, tag: str) -> list:
        with self._lock:
            return list(self._history.get(tag, []))

    def get_all_latest(self) -> dict:
        with self._lock:
            return {tag: dict(v) for tag, v in self._data.items()}

    def get_meta(self, tag: str) -> dict:
        with self._lock:
            return dict(self._meta.get(tag, {}))

    def get_all_meta(self) -> dict:
        with self._lock:
            return {tag: dict(m) for tag, m in self._meta.items()}

    def get_stats(self) -> dict:
        with self._lock:
            statuses = [v["status"] for v in self._data.values()]
            return {
                "total":  len(self._data),
                "ok":     statuses.count("ok"),
                "warn":   statuses.count("warn"),
                "alarm":  statuses.count("alarm"),
            }


class DataSubscriber:
    """
    MQTT-подписчик: получает данные с датчиков и сохраняет их.

    Подписывается на топики:
        plant/sensors/#   — все данные датчиков
        plant/meta/#      — метаданные датчиков
        plant/batch       — пакетные обновления (для производительности)
    """

    def __init__(self, bus: MQTTBus, db: Database, alarm_engine):
        self._bus = bus
        self._db  = db
        self._alarm = alarm_engine
        self.cache = SensorCache(history_size=120)

        # Счётчики
        self._msg_count = 0
        self._db_writes = 0

        # Писать в БД не каждый тик (чтобы не перегружать)
        self._db_every_n = 5   # записывать каждые N тиков

    def subscribe_all(self):
        """Зарегистрировать все подписки."""
        # Пакетные обновления — главный поток данных
        self._bus.subscribe("plant/batch", self._on_batch)
        # Метаданные датчиков
        self._bus.subscribe("plant/meta/#", self._on_meta)
        print("[Subscriber] Подписки зарегистрированы: plant/batch, plant/meta/#")

    # ─── CALLBACKS ───────────────────────────────────────────────

    def _on_batch(self, msg: MQTTMessage):
        """
        Обработка пакетного сообщения (все датчики за один тик).
        Вызывается из потока диспетчера MQTT.
        """
        self._msg_count += 1
        payload = msg.payload
        tick   = payload.get("tick", 0)
        sim_t  = payload.get("sim_t", 0.0)
        sensors = payload.get("sensors", {})

        # Обновить кэш
        for tag, data in sensors.items():
            value  = data["value"]
            status = data["status"]
            meta   = self.cache.get_meta(tag)
            unit   = meta.get("unit", "")
            self.cache.update(tag, value, status, tick, sim_t, unit)

        # Проверить аварии
        self._alarm.check_batch(sensors, tick, sim_t)

        # Запись в БД — не каждый тик
        if tick % self._db_every_n == 0:
            rows = [
                (tag, data["value"], data["status"], tick, sim_t)
                for tag, data in sensors.items()
            ]
            self._db.insert_batch(rows)
            self._db_writes += len(rows)

    def _on_meta(self, msg: MQTTMessage):
        """Обработка метаданных датчика."""
        meta = msg.payload
        tag  = meta.get("tag")
        if tag:
            self.cache.set_meta(tag, meta)

    def get_stats(self) -> dict:
        return {
            "messages_received": self._msg_count,
            "db_writes": self._db_writes,
            "cache": self.cache.get_stats(),
        }
