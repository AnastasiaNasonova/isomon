"""
core/ml_features.py

Извлечение признаков (feature engineering) из временного ряда датчика
для классификации типа отклонения.

Признаки вычисляются по скользящему окну значений вокруг момента отклонения.
Именно эти числа «видит» модель Random Forest — не сырые значения датчика,
а описание формы и динамики отклонения.

Классы отклонений:
  0 — Кратковременный выброс   (spike)      : 1–3 тика, потом норма
  1 — Медленный дрейф          (drift)      : постепенный уход за границу
  2 — Резкий скачок            (step)       : мгновенный прыжок значения
  3 — Устойчивое отклонение    (sustained)  : долго держится вне нормы
  4 — Осцилляция               (oscillation): колебания около границы нормы
"""

import math
import numpy as np
from typing import Optional


# Названия классов (для отображения в интерфейсе)
CLASS_NAMES = {
    0: "Кратковременный выброс",
    1: "Медленный дрейф",
    2: "Резкий скачок",
    3: "Устойчивое отклонение",
    4: "Осцилляция",
}

CLASS_COLORS = {
    0: "#f39c12",   # оранжевый  — выброс
    1: "#e74c3c",   # красный    — дрейф
    2: "#9b59b6",   # фиолетовый — скачок
    3: "#c0392b",   # тёмно-красный — устойчивое
    4: "#2980b9",   # синий      — осцилляция
}

CLASS_DESCRIPTIONS = {
    0: "Кратковременное превышение нормы (1–3 измерения). Вероятно: шум датчика или единичное возмущение. Вмешательство не требуется.",
    1: "Постепенный уход параметра за границу нормы. Вероятно: засорение, износ катализатора, изменение состава сырья. Требует наблюдения.",
    2: "Резкое изменение значения за 1–2 измерения. Вероятно: переключение потока, срабатывание клапана, изменение нагрузки. Требует проверки.",
    3: "Параметр устойчиво находится вне нормы на протяжении длительного времени. Требует немедленного вмешательства оператора.",
    4: "Значение колеблется около границы нормы с регулярной периодичностью. Вероятно: нестабильность регулятора. Требует настройки.",
}

# Размер окна (в тиках) для вычисления признаков
WINDOW_SIZE = 20


def extract_features(history: list, lo: Optional[float], hi: Optional[float]) -> np.ndarray:
    """
    Вычислить вектор признаков по окну значений датчика.

    Параметры:
        history : последние WINDOW_SIZE значений датчика (список float)
        lo      : нижняя граница нормы (или None)
        hi      : верхняя граница нормы (или None)

    Возвращает:
        np.ndarray из 12 признаков
    """
    if len(history) < 2:
        return np.zeros(12)

    # Берём последние WINDOW_SIZE значений
    w = list(history[-WINDOW_SIZE:]) if len(history) >= WINDOW_SIZE else list(history)
    n = len(w)
    arr = np.array(w, dtype=float)

    # ── ПРИЗНАК 1: средняя глубина отклонения (нормализованная) ──────
    # Насколько далеко значения уходят за границу нормы
    depth = 0.0
    if hi is not None and lo is not None:
        norm_range = hi - lo if hi != lo else 1.0
        deviations = []
        for v in w:
            if v > hi:
                deviations.append((v - hi) / norm_range)
            elif v < lo:
                deviations.append((lo - v) / norm_range)
            else:
                deviations.append(0.0)
        depth = float(np.mean(deviations))
    elif hi is not None:
        deviations = [max(0.0, v - hi) / hi for v in w if hi != 0]
        depth = float(np.mean(deviations)) if deviations else 0.0
    elif lo is not None and lo != 0:
        deviations = [max(0.0, lo - v) / lo for v in w]
        depth = float(np.mean(deviations)) if deviations else 0.0

    # ── ПРИЗНАК 2: максимальная глубина отклонения ────────────────────
    max_depth = 0.0
    if hi is not None and lo is not None and hi != lo:
        norm_range = hi - lo
        hi_devs = [(v - hi) / norm_range for v in w if v > hi]
        lo_devs = [(lo - v) / norm_range for v in w if v < lo]
        max_depth = max(max(hi_devs, default=0.0), max(lo_devs, default=0.0))

    # ── ПРИЗНАК 3: доля тиков вне нормы ──────────────────────────────
    out_of_norm_count = 0
    for v in w:
        if hi is not None and v > hi:
            out_of_norm_count += 1
        elif lo is not None and v < lo:
            out_of_norm_count += 1
    fraction_out = out_of_norm_count / n

    # ── ПРИЗНАК 4: длительность текущего непрерывного отклонения ──────
    # Считаем с конца — сколько тиков подряд вне нормы
    streak = 0
    for v in reversed(w):
        out = (hi is not None and v > hi) or (lo is not None and v < lo)
        if out:
            streak += 1
        else:
            break
    streak_norm = streak / WINDOW_SIZE  # нормализуем

    # ── ПРИЗНАК 5: скорость изменения (производная) ───────────────────
    # Средняя скорость изменения значения между соседними тиками
    diffs = np.diff(arr)
    mean_rate = float(np.mean(np.abs(diffs)))

    # Нормализуем на диапазон нормы
    if hi is not None and lo is not None and hi != lo:
        mean_rate = mean_rate / (hi - lo)

    # ── ПРИЗНАК 6: максимальная скорость изменения ────────────────────
    max_rate = float(np.max(np.abs(diffs))) if len(diffs) > 0 else 0.0
    if hi is not None and lo is not None and hi != lo:
        max_rate = max_rate / (hi - lo)

    # ── ПРИЗНАК 7: дисперсия (мера колебаний) ─────────────────────────
    variance = float(np.var(arr))
    # Нормализуем
    if hi is not None and lo is not None and hi != lo:
        variance = variance / ((hi - lo) ** 2)

    # ── ПРИЗНАК 8: число пересечений границы нормы ────────────────────
    # Высокое число пересечений → осцилляция
    crossings = 0
    for i in range(1, n):
        prev_out = (hi is not None and w[i-1] > hi) or (lo is not None and w[i-1] < lo)
        curr_out = (hi is not None and w[i] > hi) or (lo is not None and w[i] < lo)
        if prev_out != curr_out:
            crossings += 1
    crossings_norm = crossings / max(n - 1, 1)

    # ── ПРИЗНАК 9: тренд (линейная регрессия) ─────────────────────────
    # Положительный тренд → дрейф вверх, отрицательный → дрейф вниз
    x = np.arange(n)
    if n > 1:
        slope = float(np.polyfit(x, arr, 1)[0])
    else:
        slope = 0.0
    if hi is not None and lo is not None and hi != lo:
        slope = slope / (hi - lo) * WINDOW_SIZE
    slope_abs = abs(slope)

    # ── ПРИЗНАК 10: монотонность ──────────────────────────────────────
    # Доля последовательных пар с одним направлением изменения
    monotone = 0
    if len(diffs) > 0:
        signs = np.sign(diffs)
        for i in range(1, len(signs)):
            if signs[i] == signs[i-1] and signs[i] != 0:
                monotone += 1
        monotone = monotone / max(len(diffs) - 1, 1)

    # ── ПРИЗНАК 11: автокорреляция при лаге 1 ────────────────────────
    # Высокая автокорреляция → сигнал инерционный (дрейф)
    # Низкая → хаотичный (выброс)
    if n > 2:
        autocorr = float(np.corrcoef(arr[:-1], arr[1:])[0, 1])
        if math.isnan(autocorr):
            autocorr = 0.0
    else:
        autocorr = 0.0

    # ── ПРИЗНАК 12: относительная позиция среднего ────────────────────
    # Где среднее значение относительно нормы: -1 (сильно ниже) ... +1 (сильно выше)
    mean_val = float(np.mean(arr))
    position = 0.0
    if hi is not None and lo is not None and hi != lo:
        position = (mean_val - (hi + lo) / 2) / ((hi - lo) / 2)
        position = max(-3.0, min(3.0, position))  # clamp

    features = np.array([
        depth,           # 0: средняя глубина отклонения
        max_depth,       # 1: макс. глубина
        fraction_out,    # 2: доля тиков вне нормы
        streak_norm,     # 3: длительность непрерывного отклонения
        mean_rate,       # 4: средняя скорость изменения
        max_rate,        # 5: максимальная скорость
        variance,        # 6: дисперсия
        crossings_norm,  # 7: число пересечений нормы
        slope_abs,       # 8: крутизна тренда
        monotone,        # 9: монотонность
        autocorr,        # 10: автокорреляция
        position,        # 11: позиция относительно центра нормы
    ], dtype=float)

    # Заменить NaN/Inf на 0
    features = np.nan_to_num(features, nan=0.0, posinf=1.0, neginf=-1.0)
    return features


FEATURE_NAMES = [
    "Средняя глубина отклонения",
    "Максимальная глубина",
    "Доля тиков вне нормы",
    "Длительность отклонения",
    "Средняя скорость изменения",
    "Максимальная скорость",
    "Дисперсия значений",
    "Пересечения границы нормы",
    "Крутизна тренда",
    "Монотонность",
    "Автокорреляция",
    "Позиция относительно нормы",
]
