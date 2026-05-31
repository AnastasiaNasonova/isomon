"""
core/ml_classifier.py

Двухэтапная классификация типов отклонений датчиков.

Этап 1 — Обучение без учителя (K-Means):
  Генерируем синтетические примеры пяти типов отклонений,
  извлекаем признаки и обучаем K-Means для автоматической кластеризации.
  Кластеры сопоставляются с классами по характерным признакам.

Этап 2 — Обучение с учителем (Random Forest):
  На размеченных данных (синтетика + кластеры K-Means) обучаем
  Random Forest Classifier. Он быстро работает в реальном времени
  и объясняет важность каждого признака.

Почему Random Forest:
  - Устойчив к выбросам и не требует нормализации данных
  - Даёт оценку уверенности предсказания (predict_proba)
  - Показывает важность признаков (feature_importances_)
  - Работает быстро (~1 мс на предсказание)
  - Легко интерпретируется для диплома
"""

import os
import json
import pickle
import threading
import numpy as np
from collections import deque
from typing import Optional

from core.ml_features import (
    extract_features, CLASS_NAMES, CLASS_COLORS,
    CLASS_DESCRIPTIONS, WINDOW_SIZE, FEATURE_NAMES
)

# Путь для сохранения обученной модели
MODEL_PATH = "data/ml_model.pkl"
METRICS_PATH = "data/ml_metrics.json"

N_CLASSES = 5   # количество классов отклонений


def _generate_synthetic_data() -> tuple[np.ndarray, np.ndarray]:
    """
    Генерация синтетических обучающих данных для каждого класса отклонений.

    Вместо реальной разметки создаём примеры с заданными характеристиками.
    Это стандартная практика когда размеченных данных нет (weak supervision).

    Каждый пример — окно из WINDOW_SIZE значений с наложенным типом отклонения.
    """
    rng = np.random.RandomState(42)
    X_list, y_list = [], []

    lo, hi = 0.0, 100.0  # нормированные границы нормы
    samples_per_class = 400

    for _ in range(samples_per_class):

        # ── Класс 0: Кратковременный выброс (spike) ──────────────────
        # Большинство значений в норме, 1–3 значения сильно вне нормы
        w = rng.uniform(lo + 5, hi - 5, WINDOW_SIZE)
        spike_len = rng.randint(1, 4)
        spike_pos = rng.randint(WINDOW_SIZE - spike_len, WINDOW_SIZE)
        for i in range(spike_pos, min(spike_pos + spike_len, WINDOW_SIZE)):
            w[i] = hi + rng.uniform(5, 30)
        w += rng.normal(0, 1, WINDOW_SIZE)
        feat = extract_features(list(w), lo, hi)
        X_list.append(feat); y_list.append(0)

        # ── Класс 1: Медленный дрейф (drift) ─────────────────────────
        # Значения постепенно уходят за норму
        start = rng.uniform(lo + 10, hi - 10)
        drift_rate = rng.uniform(0.5, 3.0)
        direction = rng.choice([-1, 1])
        w = np.array([start + direction * drift_rate * i
                      for i in range(WINDOW_SIZE)])
        w += rng.normal(0, 1, WINDOW_SIZE)
        feat = extract_features(list(w), lo, hi)
        X_list.append(feat); y_list.append(1)

        # ── Класс 2: Резкий скачок (step) ────────────────────────────
        # Первая половина в норме, вторая — резко на другом уровне
        split = rng.randint(WINDOW_SIZE // 3, 2 * WINDOW_SIZE // 3)
        level1 = rng.uniform(lo + 5, hi - 15)
        jump = rng.choice([-1, 1]) * rng.uniform(15, 50)
        level2 = level1 + jump
        w = np.concatenate([
            rng.normal(level1, 1, split),
            rng.normal(level2, 1, WINDOW_SIZE - split)
        ])
        feat = extract_features(list(w), lo, hi)
        X_list.append(feat); y_list.append(2)

        # ── Класс 3: Устойчивое отклонение (sustained) ───────────────
        # Всё окно находится вне нормы на постоянном уровне
        level = rng.choice([
            rng.uniform(hi + 5, hi + 30),
            rng.uniform(lo - 30, lo - 5)
        ])
        w = rng.normal(level, 2, WINDOW_SIZE)
        feat = extract_features(list(w), lo, hi)
        X_list.append(feat); y_list.append(3)

        # ── Класс 4: Осцилляция (oscillation) ────────────────────────
        # Значения колеблются около границы нормы с регулярной периодичностью
        period = rng.uniform(3, 8)
        amplitude = rng.uniform(8, 25)
        center = rng.choice([hi, lo])
        w = np.array([
            center + amplitude * np.sin(2 * np.pi * i / period) + rng.normal(0, 1)
            for i in range(WINDOW_SIZE)
        ])
        feat = extract_features(list(w), lo, hi)
        X_list.append(feat); y_list.append(4)

    return np.array(X_list), np.array(y_list)


def _kmeans_refine_labels(X: np.ndarray, y: np.ndarray) -> np.ndarray:
    """
    K-Means кластеризация для уточнения меток.

    Запускаем K-Means с N_CLASSES кластерами на синтетических данных.
    Каждому кластеру присваиваем метку по большинству голосов
    (mode of initial labels). Это имитирует реальный workflow:
    кластеризация → эксперт смотрит → ставит метку кластеру.
    """
    from sklearn.cluster import KMeans
    from sklearn.preprocessing import StandardScaler

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    km = KMeans(n_clusters=N_CLASSES, random_state=42, n_init=20, max_iter=500)
    cluster_labels = km.fit_predict(X_scaled)

    # Сопоставить кластеры с исходными классами по большинству
    refined = np.copy(y)
    for c in range(N_CLASSES):
        mask = cluster_labels == c
        if mask.sum() == 0:
            continue
        # Класс, который чаще всего встречается в этом кластере
        true_labels = y[mask]
        majority = int(np.bincount(true_labels).argmax())
        refined[mask] = majority

    return refined, scaler, km


class AnomalyClassifier:
    """
    Классификатор типов отклонений.

    Использует Random Forest, обученный на синтетических данных,
    размеченных с помощью K-Means.

    Потокобезопасен: все предсказания защищены блокировкой.
    """

    def __init__(self):
        self._model = None       # RandomForestClassifier
        self._scaler = None      # StandardScaler (для нормализации признаков)
        self._kmeans = None      # KMeans (сохраняем для отчёта)
        self._lock = threading.Lock()
        self._metrics = {}
        self._trained = False

        # Кольцевые буферы истории для каждого тега
        self._histories: dict[str, deque] = {}
        self._norms: dict[str, tuple] = {}    # tag -> (lo, hi)

        # Кэш последних классификаций
        self._last_classification: dict[str, dict] = {}

    # ─── ОБУЧЕНИЕ ────────────────────────────────────────────────────

    def train(self, force: bool = False) -> dict:
        """
        Обучить модель. Если модель уже сохранена — загрузить из файла.
        force=True — переобучить даже если файл существует.
        """
        if not force and os.path.exists(MODEL_PATH):
            return self._load_model()

        print("[ML] Генерирую обучающие данные...", flush=True)
        X_raw, y_raw = _generate_synthetic_data()
        print(f"[ML] Сгенерировано {len(X_raw)} примеров", flush=True)

        # K-Means уточнение меток
        print("[ML] K-Means кластеризация для уточнения разметки...", flush=True)
        y_refined, scaler, kmeans = _kmeans_refine_labels(X_raw, y_raw)

        # Random Forest
        print("[ML] Обучение Random Forest...", flush=True)
        from sklearn.ensemble import RandomForestClassifier
        from sklearn.model_selection import cross_val_score
        from sklearn.preprocessing import StandardScaler

        X_scaled = scaler.transform(X_raw)

        rf = RandomForestClassifier(
            n_estimators=200,
            max_depth=12,
            min_samples_split=5,
            min_samples_leaf=2,
            class_weight="balanced",
            random_state=42,
            n_jobs=-1,
        )
        rf.fit(X_scaled, y_refined)

        # Кросс-валидация (5-fold) для оценки качества
        cv_scores = cross_val_score(rf, X_scaled, y_refined, cv=5, scoring="accuracy")

        self._model  = rf
        self._scaler = scaler
        self._kmeans = kmeans
        self._trained = True

        # Важность признаков
        importances = {
            FEATURE_NAMES[i]: round(float(rf.feature_importances_[i]), 4)
            for i in range(len(FEATURE_NAMES))
        }
        importances_sorted = dict(
            sorted(importances.items(), key=lambda x: x[1], reverse=True)
        )

        self._metrics = {
            "cv_accuracy_mean": round(float(cv_scores.mean()), 4),
            "cv_accuracy_std":  round(float(cv_scores.std()), 4),
            "cv_scores":        [round(float(s), 4) for s in cv_scores],
            "n_estimators":     rf.n_estimators,
            "n_features":       rf.n_features_in_,
            "n_classes":        N_CLASSES,
            "class_names":      CLASS_NAMES,
            "feature_importances": importances_sorted,
            "training_samples": len(X_raw),
        }

        self._save_model()
        print(f"[ML] Модель обучена. Точность (CV): "
              f"{cv_scores.mean():.1%} ± {cv_scores.std():.1%}", flush=True)
        return self._metrics

    def _save_model(self):
        os.makedirs(os.path.dirname(MODEL_PATH), exist_ok=True)
        with open(MODEL_PATH, "wb") as f:
            pickle.dump({
                "model":   self._model,
                "scaler":  self._scaler,
                "kmeans":  self._kmeans,
                "metrics": self._metrics,
            }, f)
        with open(METRICS_PATH, "w", encoding="utf-8") as f:
            json.dump(self._metrics, f, ensure_ascii=False, indent=2,
                      default=str)
        print(f"[ML] Модель сохранена: {MODEL_PATH}", flush=True)

    def _load_model(self) -> dict:
        with open(MODEL_PATH, "rb") as f:
            data = pickle.load(f)
        self._model   = data["model"]
        self._scaler  = data["scaler"]
        self._kmeans  = data.get("kmeans")
        self._metrics = data.get("metrics", {})
        self._trained = True
        print(f"[ML] Модель загружена из {MODEL_PATH}", flush=True)
        return self._metrics

    # ─── ПРЕДСКАЗАНИЕ ────────────────────────────────────────────────

    def set_norm(self, tag: str, lo: Optional[float], hi: Optional[float]):
        """Задать нормы для датчика."""
        self._norms[tag] = (lo, hi)
        if tag not in self._histories:
            self._histories[tag] = deque(maxlen=WINDOW_SIZE * 3)

    def push_value(self, tag: str, value: float):
        """Добавить новое значение в историю датчика."""
        if tag not in self._histories:
            self._histories[tag] = deque(maxlen=WINDOW_SIZE * 3)
        self._histories[tag].append(value)

    def classify(self, tag: str) -> Optional[dict]:
        """
        Классифицировать текущее отклонение датчика.
        Возвращает словарь с результатом или None если модель не обучена.
        """
        if not self._trained or self._model is None:
            return None
        if tag not in self._histories or len(self._histories[tag]) < 5:
            return None

        lo, hi = self._norms.get(tag, (None, None))
        history = list(self._histories[tag])

        with self._lock:
            features = extract_features(history, lo, hi)
            X = self._scaler.transform(features.reshape(1, -1))
            pred_class = int(self._model.predict(X)[0])
            proba = self._model.predict_proba(X)[0]
            confidence = float(proba[pred_class])

        result = {
            "tag":         tag,
            "class_id":    pred_class,
            "class_name":  CLASS_NAMES[pred_class],
            "color":       CLASS_COLORS[pred_class],
            "description": CLASS_DESCRIPTIONS[pred_class],
            "confidence":  round(confidence, 3),
            "probabilities": {
                CLASS_NAMES[i]: round(float(p), 3)
                for i, p in enumerate(proba)
            },
        }
        self._last_classification[tag] = result
        return result

    def get_last(self, tag: str) -> Optional[dict]:
        return self._last_classification.get(tag)

    def get_all_last(self) -> dict:
        return dict(self._last_classification)

    def get_metrics(self) -> dict:
        return dict(self._metrics)

    def is_trained(self) -> bool:
        return self._trained


# Глобальный синглтон классификатора
_classifier_instance: Optional[AnomalyClassifier] = None


def get_classifier() -> AnomalyClassifier:
    global _classifier_instance
    if _classifier_instance is None:
        _classifier_instance = AnomalyClassifier()
    return _classifier_instance
