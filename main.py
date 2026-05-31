"""
СУУТП — Система мониторинга изомеризации лёгких нафт
MVP — Магистерская работа

Запуск:  python main.py
Затем откройте браузер: http://localhost:5000
"""

import threading
import time
import sys
import os

sys.path.insert(0, os.path.dirname(__file__))

from core.database      import Database
from core.mqtt_bus      import MQTTBus
from core.publisher     import SensorPublisher
from core.subscriber    import DataSubscriber
from core.alarm         import AlarmEngine
from core.ml_classifier import get_classifier
from web.server         import create_app

BANNER = """
╔══════════════════════════════════════════════════════════════╗
║   СУУТП — Мониторинг изомеризации лёгких нафт  [MVP v1.0]  ║
║   Дипломная работа по разработке ИС технологического        ║
║   процесса изомеризации                                      ║
╠══════════════════════════════════════════════════════════════╣
║  Архитектура:                                                ║
║    SensorPublisher  →  MQTT Bus  →  DataSubscriber          ║
║                                  ↓                           ║
║                             AlarmEngine                      ║
║                                  ↓                           ║
║                           SQLite (TimeSeries DB)             ║
║                                  ↓                           ║
║                         Flask Web Dashboard                  ║
╚══════════════════════════════════════════════════════════════╝
"""

def main():
    print(BANNER)

    # 1. База данных (SQLite как time-series хранилище)
    print("[INIT] Инициализация базы данных SQLite...")
    db = Database("data/isomon.db")
    db.init_schema()

    # 2. MQTT-шина (in-process pub/sub, имитирует MQTT-брокер)
    print("[INIT] Запуск внутреннего MQTT-брокера...")
    bus = MQTTBus()

    # 3. Движок аварийной сигнализации
    print("[INIT] Инициализация движка аварийной сигнализации...")
    alarm_engine = AlarmEngine(db)

    # 3.5 Обучение ML-классификатора (K-Means + Random Forest)
    print("[INIT] Обучение ML-классификатора...")
    clf = get_classifier()
    clf.train()   # загружает из файла если уже обучена

    # 4. Подписчик — принимает данные с шины, пишет в БД
    print("[INIT] Запуск подписчика данных...")
    subscriber = DataSubscriber(bus, db, alarm_engine)
    subscriber.subscribe_all()

    # 5. Издатель — имитирует датчики, публикует в шину
    print("[INIT] Запуск имитатора датчиков (Publisher)...")
    publisher = SensorPublisher(bus, "data/sensors.json")

    # 6. Запуск имитации в отдельном потоке
    pub_thread = threading.Thread(
        target=publisher.run,
        name="SensorPublisher",
        daemon=True
    )
    pub_thread.start()
    print(f"[OK]   Имитатор запущен: {len(publisher.sensors)} датчиков")

    # 7. Веб-сервер Flask
    print("[INIT] Запуск веб-сервера Flask...")
    app = create_app(db, bus, publisher, alarm_engine)
    # Передать ссылку на subscriber во Flask (для cache)
    app._set_subscriber(subscriber)

    print("\n" + "─"*60)
    print("  ✅ Система запущена!")
    print("  🌐 Откройте браузер: http://localhost:5000")
    print("  ⏹  Остановка: Ctrl+C")
    print("─"*60 + "\n")

    app.run(host="0.0.0.0", port=5000, debug=False, use_reloader=False)


if __name__ == "__main__":
    main()
