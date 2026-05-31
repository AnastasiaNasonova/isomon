# СУУТП — Информационная система мониторинга изомеризации лёгких нафт

**Дипломный проект | Магистратура | MVP v1.0**

---

## Архитектура системы

```
┌─────────────────────────────────────────────────────────────────┐
│                  УРОВЕНЬ ДАТЧИКОВ (имитация IoT)                │
│                                                                  │
│  SensorSimulator(T19.T) ──┐                                     │
│  SensorSimulator(P71.P) ──┤                                     │
│  SensorSimulator(F8.F)  ──┼──► SensorPublisher (IoT Gateway)   │
│  SensorSimulator(L44.L) ──┤         │ publish()                 │
│  ... (32 датчика)         ┘         │ MQTT topics:              │
│                                     │  plant/sensors/{tag}      │
│                                     │  plant/batch              │
│                                     │  plant/meta/{tag}         │
└─────────────────────────────────────┼───────────────────────────┘
                                      ▼
┌─────────────────────────────────────────────────────────────────┐
│                    MQTT BUS (брокер сообщений)                  │
│              (in-process, аналог Mosquitto/RabbitMQ)            │
│          subscribe/publish, wildcards, dispatch loop             │
└──────────┬───────────────────────────────────────┬──────────────┘
           │                                       │
           ▼                                       ▼
┌──────────────────────┐               ┌───────────────────────┐
│   DataSubscriber     │               │    AlarmEngine        │
│   (обработка данных) │               │ (аварийная сигнализ.) │
│                      │               │                       │
│  - SensorCache       │               │ - debounce N тиков    │
│    (in-memory)       │               │ - переходы статусов   │
│  - Запись в БД       │               │ - журнал событий      │
└──────────┬───────────┘               └──────────┬────────────┘
           │                                      │
           ▼                                      │
┌──────────────────────────────────────────────────────────────┐
│              SQLite Time-Series Database                      │
│                                                              │
│  sensor_data  — временной ряд показаний (tag, value, tick)  │
│  alarms       — журнал аварий и предупреждений               │
│  sensor_stats — агрегированная статистика (min/max/avg)      │
└──────────────────────────────────────┬───────────────────────┘
                                       │
                                       ▼
┌──────────────────────────────────────────────────────────────┐
│              Flask Web Server + REST API + SSE               │
│                                                              │
│  GET  /                    — дашборд (HTML/JS)               │
│  GET  /api/sensors         — текущие значения всех датчиков  │
│  GET  /api/sensors/<tag>   — данные конкретного датчика       │
│  GET  /api/history/<tag>   — история из БД                   │
│  GET  /api/alarms          — журнал аварий                   │
│  GET  /api/stats           — системная статистика            │
│  POST /api/control         — управление симуляцией           │
│  GET  /stream              — SSE поток (реальное время)      │
└──────────────────────────────────────────────────────────────┘
```

## Технологии

| Компонент | Технология | Аналог в реальной системе |
|-----------|-----------|--------------------------|
| IoT Gateway | `SensorPublisher` (Python) | Yokogawa CENTUM, Honeywell DCS |
| Message Bus | `MQTTBus` (in-process) | Mosquitto, HiveMQ, RabbitMQ |
| Time-Series DB | SQLite WAL | InfluxDB, OSIsoft PI, TimescaleDB |
| Web API | Flask REST | FastAPI, Node.js |
| Push-уведомления | SSE (Server-Sent Events) | WebSocket, SignalR |
| Frontend | Vanilla JS + Chart.js | React + Grafana |

## Данные

- 32 датчика из реальных данных установки изомеризации (январь 2017)
- Типы: T (температура), P (давление), F (расход), L (уровень)
- Нормы технологического режима из регламента
- Модель шума: AR(1) + гауссовский шум + синусоидальный дрейф

## Запуск

```bash
# Требования: Python 3.10+, Flask (pip install flask)
python main.py

# Открыть в браузере:
http://localhost:5000
```

## Структура проекта

```
isomon/
├── main.py              # Точка входа, инициализация всех компонентов
├── requirements.txt     # Зависимости
├── core/
│   ├── mqtt_bus.py      # MQTT-брокер (pub/sub шина сообщений)
│   ├── publisher.py     # Имитатор датчиков (IoT device simulator)
│   ├── subscriber.py    # Подписчик + in-memory кэш
│   ├── database.py      # SQLite time-series хранилище
│   └── alarm.py         # Движок аварийной сигнализации
├── web/
│   └── server.py        # Flask сервер + REST API + SSE + HTML дашборд
└── data/
    ├── sensors.json     # Конфигурация и исторические данные датчиков
    └── norms.json       # Нормы технологического режима
```

## REST API — примеры

```bash
# Текущие значения всех датчиков
curl http://localhost:5000/api/sensors

# История датчика T19.T (последние 60 точек)
curl http://localhost:5000/api/history/T19.T?limit=60

# Журнал аварий
curl http://localhost:5000/api/alarms

# Системная статистика
curl http://localhost:5000/api/stats

# Управление симуляцией
curl -X POST http://localhost:5000/api/control \
     -H "Content-Type: application/json" \
     -d '{"action": "speed", "value": 10}'
```
