import numpy as np
from analysis.common.pairs.pairs_logic import find_pairs

# --- 1. Делаем "придуманные" данные ---
print("Генерируем фейковые данные...")
# ЭКГ: 50 ударов, каждую секунду (1000 мс)
ecg_peaks = np.arange(0, 50000, 1000)

# ФПГ: сдвиг на 250 мс + немного шума (дрожание 5 мс)
ppg_peaks = ecg_peaks + 250 + np.random.normal(0, 5, size=len(ecg_peaks))

# Ломаем ФПГ: выкидываем 5 ударов (пропуски) и добавляем 3 лишних
ppg_peaks = np.delete(ppg_peaks, [10, 20, 30, 40, 45])
ppg_peaks = np.sort(np.concatenate([ppg_peaks, [15000, 25000, 35000]]))

# --- 2. Ищем пары! ---
print("Ищем пары...")
pairs_df = find_pairs(ecg_peaks, ppg_peaks)

# --- 3. Считаем метрики (F1, Точность, Полнота) ---
tp = len(pairs_df[pairs_df['status'] == 'pair'])
fn = len(pairs_df[pairs_df['status'] == 'miss'])
fp = len(pairs_df[pairs_df['status'] == 'extra'])

precision = tp / (tp + fp) if (tp + fp) > 0 else 0
recall = tp / (tp + fn) if (tp + fn) > 0 else 0
f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0

print("\n--- РЕЗУЛЬТАТЫ ---")
print(f"Всего ударов ЭКГ: {len(ecg_peaks)}")
print(f"Нашли пар: {tp}")
print(f"Пропусков: {fn}")
print(f"Лишних ударов: {fp}")
print(f"F1-мера: {f1:.2%}")
# =====================================================================
# ТЕСТ «ЭКГ против ЭКГ»
# =====================================================================
print("\n--- ТЕСТ 'ЭКГ против ЭКГ' ---")

# 1. Первый детектор (эталон)
ecg_det1 = np.arange(0, 50000, 1000)

# 2. Второй детектор (те же удары, но с шумом ±20 мс)
np.random.seed(123)
ecg_det2 = ecg_det1 + np.random.uniform(-20, 20, size=len(ecg_det1))

# 3. Ищем пары (expected_pat=0, так как это не ФПГ, а второй детектор ЭКГ)
print("Поиск пар...")
pairs_test = find_pairs(
    ecg_peaks=ecg_det1,
    ppg_peaks=ecg_det2,
    expected_pat=0, 
    window=50
)

# 4. Считаем метрики
tp_t = len(pairs_test[pairs_test['status'] == 'pair'])
fn_t = len(pairs_test[pairs_test['status'] == 'miss'])
fp_t = len(pairs_test[pairs_test['status'] == 'extra'])

# 5. Считаем среднюю задержку (она должна быть около 0)
pairs_only_t = pairs_test[pairs_test['status'] == 'pair'].copy()
pairs_only_t['delay'] = pairs_only_t['ppg_peak'] - pairs_only_t['r_peak']
mean_delay = pairs_only_t['delay'].mean()

# 6. Выводим результат
print(f"Найдено пар: {tp_t} из {len(ecg_det1)}")
print(f"Пропусков: {fn_t}")
print(f"Лишних: {fp_t}")
print(f"Средняя задержка: {mean_delay:.2f} мс")

if tp_t == len(ecg_det1) and abs(mean_delay) < 5:
    print("Результат: ТЕСТ ПРОЙДЕН. Алгоритм не ошибается.")
else:
    print("Результат: ТЕСТ НЕ ПРОЙДЕН. Есть ошибки в алгоритме.")