"""
core/mqtt_bus.py

Внутренний MQTT-подобный брокер сообщений (in-process).
Имитирует работу настоящего MQTT-брокера (например, Mosquitto).

Концепция MQTT:
  - Датчики (Publishers) публикуют сообщения в топики:
      plant/sensors/T19.T
      plant/sensors/P71.P
      ...
  - Подписчики (Subscribers) получают эти сообщения по маске топика.
  - Брокер маршрутизирует сообщения между ними.

В реальной системе здесь был бы paho-mqtt клиент,
подключённый к серверу Mosquitto по TCP.
"""

import threading
import queue
import fnmatch
import time
from dataclasses import dataclass
from typing import Callable, Dict, List, Any


@dataclass
class MQTTMessage:
    """Сообщение в топик — аналог MQTT payload."""
    topic: str
    payload: dict          # JSON-подобные данные
    timestamp: float       # unix timestamp
    qos: int = 0           # Quality of Service (0,1,2) — как в MQTT


class MQTTBus:
    """
    In-process MQTT брокер.

    Поддерживает:
      - Публикацию сообщений: publish(topic, payload)
      - Подписку по маске:   subscribe(topic_pattern, callback)
      - Wildcard-топики:     plant/sensors/# или plant/+/T*.T
      - Очередь сообщений с неблокирующей доставкой
      - Статистику сообщений
    """

    def __init__(self, max_queue: int = 10_000):
        self._subscribers: List[tuple] = []   # [(pattern, callback), ...]
        self._lock = threading.RLock()
        self._queue: queue.Queue = queue.Queue(maxsize=max_queue)
        self._stats = {
            "published": 0,
            "delivered": 0,
            "dropped":   0,
        }
        self._running = True

        # Диспетчер работает в отдельном потоке
        self._dispatcher = threading.Thread(
            target=self._dispatch_loop,
            name="MQTT-Dispatcher",
            daemon=True
        )
        self._dispatcher.start()

    # ─── PUBLIC API ──────────────────────────────────────────────

    def publish(self, topic: str, payload: dict, qos: int = 0) -> bool:
        """
        Опубликовать сообщение в топик.
        Аналог:  client.publish(topic, json.dumps(payload))  в paho-mqtt
        """
        msg = MQTTMessage(
            topic=topic,
            payload=payload,
            timestamp=time.time(),
            qos=qos,
        )
        try:
            self._queue.put_nowait(msg)
            self._stats["published"] += 1
            return True
        except queue.Full:
            self._stats["dropped"] += 1
            return False

    def subscribe(self, topic_pattern: str, callback: Callable[[MQTTMessage], None]):
        """
        Подписаться на топик по шаблону.
        Поддерживает MQTT wildcards:
          '#' — любое дерево топиков  (plant/#)
          '+' — один уровень          (plant/+/temperature)
          '*' — glob-маска            (plant/sensors/T*)
        Аналог:  client.subscribe(topic)  +  on_message callback  в paho-mqtt
        """
        with self._lock:
            self._subscribers.append((topic_pattern, callback))

    def unsubscribe(self, topic_pattern: str):
        with self._lock:
            self._subscribers = [
                (p, cb) for p, cb in self._subscribers
                if p != topic_pattern
            ]

    def get_stats(self) -> dict:
        return dict(self._stats)

    def stop(self):
        self._running = False

    # ─── PRIVATE ─────────────────────────────────────────────────

    def _dispatch_loop(self):
        """Цикл диспетчера — читает очередь и рассылает подписчикам."""
        while self._running:
            try:
                msg: MQTTMessage = self._queue.get(timeout=0.1)
                self._route(msg)
            except queue.Empty:
                continue
            except Exception as e:
                print(f"[MQTT] Dispatcher error: {e}")

    def _route(self, msg: MQTTMessage):
        """Маршрутизация сообщения подписчикам по совпадению топика."""
        with self._lock:
            subscribers = list(self._subscribers)

        for pattern, callback in subscribers:
            if self._match(msg.topic, pattern):
                try:
                    callback(msg)
                    self._stats["delivered"] += 1
                except Exception as e:
                    print(f"[MQTT] Callback error for {pattern}: {e}")

    @staticmethod
    def _match(topic: str, pattern: str) -> bool:
        """
        Сопоставление MQTT-топика с шаблоном.
        MQTT wildcards: '#' и '+', плюс glob '*'.
        """
        # MQTT-стиль: plant/# → plant/**
        if pattern.endswith("/#"):
            base = pattern[:-2]
            if topic == base or topic.startswith(base + "/"):
                return True
        # MQTT '+' → одиночный уровень
        if "+" in pattern:
            mqtt_pat = pattern.replace("+", "[^/]+")
            import re
            return bool(re.fullmatch(mqtt_pat, topic))
        # Glob
        return fnmatch.fnmatch(topic, pattern)
