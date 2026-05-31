"""
core/publisher.py

Имитатор датчиков (IoT Device Simulator).

В реальной системе каждый датчик — это физическое устройство
с MQTT-клиентом, которое периодически публикует своё значение.
Здесь мы имитируем сотни датчиков в одном процессе.

Топики публикации:
    plant/sensors/{TAG}          — текущее значение
    plant/sensors/{TAG}/status   — статус (ok/warn/alarm)
    plant/meta/{TAG}             — метаданные датчика (разово при старте)
"""

import json
import time
import math
import random
import threading
from typing import Dict, Optional
from core.mqtt_bus import MQTTBus


class SensorSimulator:
    """
    Имитирует один физический датчик.

    Генерирует реалистичные показания на основе:
      - Реальных исторических данных (значения из Excel)
      - Авторегрессионной модели AR(1) для плавного шума
      - Синусоидальных дрейфов (имитация суточных изменений)
    """

    def __init__(self, tag: str, config: dict):
        self.tag = tag
        self.name = config["name"]
        self.sensor_type = config["type"]
        self.unit = config["unit"]
        self.lo = config.get("lo")
        self.hi = config.get("hi")
        self.limits_text = config.get("limits_text", "")

        # Исторические значения как база
        self._base_values = config.get("values", [0.0])
        self._base_idx = 0

        # Текущее значение (AR-модель)
        self._current = self._base_values[0] if self._base_values else 0.0

        # Параметры шума (реалистичные для каждого типа датчика)
        noise_map = {"T": 0.08, "P": 0.03, "F": 0.5, "L": 0.1}
        self._noise_sigma = noise_map.get(self.sensor_type, 0.05)

        # AR(1) коэффициент — инерция датчика
        self._ar_coeff = 0.92

        # Случайная фаза для синусоидального дрейфа
        self._phase = random.uniform(0, 2 * math.pi)

        # Счётчик тиков
        self._tick = 0

    def read(self) -> float:
        """
        Снять показание датчика.
        Возвращает новое значение с учётом шума и дрейфа.
        """
        self._tick += 1

        # Базовое значение из исторических данных (цикличный буфер)
        base = self._base_values[self._base_idx % len(self._base_values)]
        self._base_idx += 1

        # Синусоидальный дрейф ±0.5% от базы
        drift = base * 0.005 * math.sin(self._tick * 0.1 + self._phase)

        # Гауссовский шум
        noise = random.gauss(0, self._noise_sigma)

        # AR(1): текущее = α * предыдущее + (1-α) * цель
        target = base + drift + noise
        self._current = self._ar_coeff * self._current + (1 - self._ar_coeff) * target

        return round(self._current, 4)

    def get_status(self, value: float) -> str:
        """Определить статус значения по нормам."""
        if self.hi is not None and value > self.hi * 1.05:
            return "alarm"
        if self.lo is not None and value < self.lo * 0.95:
            return "alarm"
        if self.hi is not None and value > self.hi:
            return "warn"
        if self.lo is not None and value < self.lo:
            return "warn"
        return "ok"

    def to_meta(self) -> dict:
        """Метаданные датчика для публикации."""
        return {
            "tag": self.tag,
            "name": self.name,
            "type": self.sensor_type,
            "unit": self.unit,
            "lo": self.lo,
            "hi": self.hi,
            "limits_text": self.limits_text,
        }


class SensorPublisher:
    """
    Издатель данных датчиков.

    Имитирует IoT-шлюз (gateway), который:
      1. Опрашивает все датчики с заданным периодом
      2. Публикует данные в MQTT-топики
      3. Ведёт статистику публикаций

    В реальной системе роль этого класса выполняет
    промышленный контроллер (PLC/DCS) или IoT-шлюз
    с MQTT-клиентом paho-mqtt.
    """

    TOPIC_DATA   = "plant/sensors/{tag}"
    TOPIC_STATUS = "plant/sensors/{tag}/status"
    TOPIC_META   = "plant/meta/{tag}"
    TOPIC_BATCH  = "plant/batch"   # пакетная публикация всех датчиков

    def __init__(self, bus: MQTTBus, sensors_file: str,
                 interval: float = 1.0, speed: float = 1.0):
        self._bus = bus
        self._interval = interval   # секунды между опросами
        self._speed = speed         # ускорение симуляции

        # Загрузить конфигурацию датчиков
        with open(sensors_file, encoding="utf-8") as f:
            raw = json.load(f)

        self.sensors: Dict[str, SensorSimulator] = {
            tag: SensorSimulator(tag, cfg)
            for tag, cfg in raw.items()
        }

        # Состояние
        self._running = False
        self._paused  = False
        self._tick    = 0
        self._sim_time = 0.0   # симулируемое время в минутах от старта

        # Настройки (можно менять через API)
        self.speed = speed     # 1=реальное время, 10=в 10 раз быстрее
        self._lock = threading.Lock()

        # Публикуем метаданные всех датчиков при старте
        self._publish_all_meta()

    # ─── CONTROL ─────────────────────────────────────────────────

    def run(self):
        """Основной цикл — вызывается в отдельном потоке."""
        self._running = True
        print(f"[Publisher] Старт. Датчиков: {len(self.sensors)}, "
              f"интервал: {self._interval}с, скорость: ×{self.speed}")
        while self._running:
            if not self._paused:
                self._tick_once()
            sleep_time = self._interval / max(self.speed, 0.1)
            time.sleep(sleep_time)

    def pause(self):
        self._paused = True

    def resume(self):
        self._paused = False

    def stop(self):
        self._running = False

    def set_speed(self, speed: float):
        """Изменить скорость симуляции."""
        with self._lock:
            self.speed = max(0.1, min(speed, 100.0))
            print(f"[Publisher] Скорость изменена: ×{self.speed}")

    def get_state(self) -> dict:
        """Текущее состояние издателя для API."""
        return {
            "running": self._running,
            "paused":  self._paused,
            "tick":    self._tick,
            "speed":   self.speed,
            "sim_minutes": self._sim_time,
            "sensor_count": len(self.sensors),
        }

    # ─── INTERNAL ────────────────────────────────────────────────

    def _tick_once(self):
        """Один цикл опроса датчиков."""
        self._tick += 1
        self._sim_time += self._interval * self.speed / 60.0

        batch = {}
        for tag, sensor in self.sensors.items():
            value = sensor.read()
            status = sensor.get_status(value)

            # Публикация в индивидуальный топик
            self._bus.publish(
                topic=self.TOPIC_DATA.format(tag=tag),
                payload={
                    "tag":    tag,
                    "value":  value,
                    "unit":   sensor.unit,
                    "status": status,
                    "tick":   self._tick,
                    "sim_t":  self._sim_time,
                }
            )
            batch[tag] = {"value": value, "status": status}

        # Пакетная публикация всех датчиков за один тик
        self._bus.publish(
            topic=self.TOPIC_BATCH,
            payload={
                "tick":    self._tick,
                "sim_t":   self._sim_time,
                "sensors": batch,
            }
        )

    def _publish_all_meta(self):
        """Публикация метаданных всех датчиков."""
        for tag, sensor in self.sensors.items():
            self._bus.publish(
                topic=self.TOPIC_META.format(tag=tag),
                payload=sensor.to_meta()
            )
