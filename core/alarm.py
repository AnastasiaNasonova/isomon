"""
core/alarm.py

Движок аварийной сигнализации.

Отвечает за:
  - Обнаружение выходов за пределы норм
  - Логику подавления дребезга (debounce)
  - Запись событий в базу данных
  - Хранение активных аварий в памяти
"""

import time
import threading
from collections import deque
from core.database import Database
from core.ml_classifier import get_classifier


class AlarmEngine:
    """
    Движок аварийной сигнализации.

    Алгоритм:
      1. При каждом тике получает батч значений всех датчиков
      2. Сравнивает с нормами (берёт из кэша метаданных)
      3. Если нарушение — проверяет debounce (N тиков подряд)
      4. Фиксирует событие в БД и в памяти

    Debounce предотвращает ложные срабатывания от шумных датчиков.
    """

    DEBOUNCE_TICKS = 3   # Нарушение должно держаться N тиков

    def __init__(self, db: Database):
        self._db   = db
        self._lock = threading.RLock()

        # tag -> метаданные (lo, hi, name)
        self._meta: dict = {}

        # tag -> deque из последних статусов (для debounce)
        self._status_history: dict = {}

        # tag -> текущий активный статус ('ok'/'warn'/'alarm')
        self._active_status: dict = {}

        # Активные аварии (не квитированные)
        self._active_alarms: dict = {}   # tag -> alarm_dict

        # Последние события (для отображения)
        self._recent_events: deque = deque(maxlen=100)

        # Статистика
        self._total_alarms = 0
        self._total_warns  = 0

    def set_meta(self, tag: str, meta: dict):
        """Установить метаданные датчика (нормы)."""
        with self._lock:
            self._meta[tag] = meta
        # Передать нормы в ML-классификатор
        try:
            get_classifier().set_norm(tag, meta.get("lo"), meta.get("hi"))
        except Exception:
            pass

    def check_batch(self, sensors: dict, tick: int, sim_t: float):
        """
        Проверить батч значений датчиков.
        sensors: {tag: {value, status}}
        """
        clf = get_classifier()
        with self._lock:
            for tag, data in sensors.items():
                value = data["value"]
                # Обновить историю в классификаторе
                clf.push_value(tag, value)
                self._check_sensor(tag, value, data["status"], tick, sim_t)

    def _check_sensor(self, tag: str, value: float,
                      status: str, tick: int, sim_t: float):
        """Проверка одного датчика с debounce-логикой."""
        # Инициализация истории
        if tag not in self._status_history:
            self._status_history[tag] = deque(maxlen=self.DEBOUNCE_TICKS)
            self._active_status[tag] = "ok"

        hist = self._status_history[tag]
        hist.append(status)

        prev_active = self._active_status[tag]

        # Debounce: срабатывает только если N тиков подряд одинаковый статус
        if len(hist) == self.DEBOUNCE_TICKS:
            confirmed = hist[0]
            if all(s == confirmed for s in hist):
                new_active = confirmed
            else:
                new_active = prev_active
        else:
            new_active = status

        # Переход в новый статус
        if new_active != prev_active:
            self._active_status[tag] = new_active
            self._handle_transition(tag, value, prev_active, new_active, tick, sim_t)

    def _handle_transition(self, tag, value, old_status, new_status,
                           tick, sim_t):
        """Обработка перехода статуса."""
        meta = self._meta.get(tag, {})
        name = meta.get("name", tag)
        lo   = meta.get("lo")
        hi   = meta.get("hi")

        sim_hm = f"{int(sim_t//60):02d}:{int(sim_t%60):02d}"

        # Классификация типа отклонения с помощью ML
        ml_result = None
        if new_status in ("warn", "alarm"):
            try:
                clf = get_classifier()
                ml_result = clf.classify(tag)
            except Exception:
                pass

        event = {
            "tag":          tag,
            "name":         name,
            "value":        value,
            "old":          old_status,
            "new":          new_status,
            "tick":         tick,
            "sim_t":        sim_t,
            "sim_hm":       sim_hm,
            "lo":           lo,
            "hi":           hi,
            "ts":           time.time(),
            "ml_class":     ml_result.get("class_name")    if ml_result else None,
            "ml_color":     ml_result.get("color")         if ml_result else None,
            "ml_desc":      ml_result.get("description")   if ml_result else None,
            "ml_confidence":ml_result.get("confidence")    if ml_result else None,
            "ml_proba":     ml_result.get("probabilities") if ml_result else None,
        }
        self._recent_events.appendleft(event)

        if new_status in ("warn", "alarm"):
            self._active_alarms[tag] = event
            self._db.insert_alarm(
                tag=tag, name=name, severity=new_status,
                value=value, lo=lo, hi=hi,
                tick=tick, sim_t=sim_t
            )
            if new_status == "alarm":
                self._total_alarms += 1
            else:
                self._total_warns += 1
        elif new_status == "ok":
            # Снятие аварии
            self._active_alarms.pop(tag, None)

    def get_active_alarms(self) -> list:
        with self._lock:
            return list(self._active_alarms.values())

    def get_recent_events(self, n: int = 30) -> list:
        with self._lock:
            return list(self._recent_events)[:n]

    def get_stats(self) -> dict:
        with self._lock:
            return {
                "total_alarms": self._total_alarms,
                "total_warns":  self._total_warns,
                "active_alarms": len([
                    a for a in self._active_alarms.values()
                    if a["new"] == "alarm"
                ]),
                "active_warns": len([
                    a for a in self._active_alarms.values()
                    if a["new"] == "warn"
                ]),
            }
