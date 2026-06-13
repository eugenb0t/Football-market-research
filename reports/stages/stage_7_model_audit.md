# Этап 7: полный аудит модельного пайплайна

**Дата завершения:** 2026-06-09 21:50
**Решение:** STOP.
**Final holdout 2022/23–2023/24:** не открывался.
**Внешняя репликация 2024/25:** не запускалась, потому что ни один финалист
не выполнил validation gate.

## Итог

Stage 7 впервые добавил полные event-потоки Wyscout и StatsBomb, построил
point-in-time event features и систематически проверил logistic regression,
GBM, random forest, extra trees, MLP и market-offset модели. Поиск содержал
1008 calibration/blend вариантов, но validation увидела только пять
заранее замороженных финалистов.

Ни один финалист не выполнил обязательный порог improvement > 0.002,
P > 90% с BH-коррекцией в зоне E8. Следовательно, найденная на Stage 6
предсказуемость величины ошибки рынка снова не превратилась в направленный
edge. Бесплатная event-ветка не может получить строгую validation:
StatsBomb overlap 2021/22 равен только 26, ниже минимума 150.

## Event-данные

| Набор признаков | Лучшая модель | Вес модели | OOF N | Train-CV improvement |
|---|---|---:|---:|---:|
| aggregate_plus_events | random_forest | 0.10 | 1318 | -0.00049 |
| aggregate_process | random_forest | 0.10 | 1318 | -0.00055 |

Event comparison является train-only диагностикой. Даже положительный
внутренний результат не считается discovery без независимого event overlap.

## Model zoo и coordinate search

Лучшие уникальные пары feature set × model по expanding train-CV:

| Feature set | Model | Вес | Temperature | Improvement |
|---|---|---:|---:|---:|
| full_context | market_offset | 0.35 | 0.85 | +0.00024 |
| process_10 | market_offset | 0.20 | 0.85 | +0.00019 |
| goals_5 | market_offset | 0.35 | 0.85 | +0.00018 |
| goals_10 | market_offset | 0.35 | 0.85 | +0.00014 |
| full_context | hist_gbm | 0.05 | 0.85 | -0.00000 |
| full_context | logistic | 0.05 | 0.85 | -0.00001 |
| full_context | extra_trees | 0.05 | 0.85 | -0.00003 |
| full_context | random_forest | 0.05 | 0.85 | -0.00004 |
| full_context | gradient_boosting | 0.05 | 0.85 | -0.00006 |
| process_10 | hist_gbm | 0.05 | 0.85 | -0.00009 |
| process_10 | logistic | 0.05 | 0.85 | -0.00012 |
| process_10 | extra_trees | 0.05 | 0.85 | -0.00015 |

## Замороженные финалисты и единственный validation pass

| ID | Features | Model | Вес | Train-CV | Full val | P full | E8 N | E8 imp | P E8 | BH q |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| S7F1 | full_context | market_offset | 0.35 | +0.00024 | +0.00021 | 70.3% | 418 | +0.00160 | 98.7% | 0.052 |
| S7F2 | process_10 | market_offset | 0.20 | +0.00019 | +0.00026 | 85.8% | 418 | +0.00087 | 97.2% | 0.052 |
| S7F3 | goals_5 | market_offset | 0.35 | +0.00018 | +0.00002 | 52.0% | 418 | +0.00092 | 92.9% | 0.089 |
| S7F4 | goals_10 | market_offset | 0.35 | +0.00014 | -0.00010 | 39.0% | 418 | +0.00111 | 96.9% | 0.052 |
| S7F5 | full_context | hist_gbm | 0.05 | -0.00000 | -0.00006 | 27.5% | 418 | +0.00001 | 51.9% | 0.481 |

E8 воспроизведён независимо: fit=15887,
selector=3972, complete validation
1820, high-error zone
418. Stage 6 Dixon-Coles benchmark
в этой зоне был -0.03140 Brier improvement; Stage 7 сравнивает с ним более
богатые модели, но обязательный gate не пройден.

## Методологический вывод

1. Event-данные действительно расширяют описание игры, но бесплатные
   источники не дают достаточного независимого overlap для строгой проверки.
2. На полном Football-Data coverage более гибкие модели и market-offset
   corrections не дают practically и statistically устойчивого улучшения
   Bet365.
3. E8 остаётся диагностикой сложности матча, а не betting strategy.
4. Следующий обоснованный шаг требует event + timestamped odds одного периода
   с независимой репликацией минимум на 150 матчах. Новый mining тех же
   snapshots не оправдан.

## Навигация

- [[STAGE_7_DATA_AUDIT|Аудит данных Stage 7]]
- Manifest: `data/features/stage7/finalists_manifest.json`
- Validation: `data/features/stage7/validation_results.json`
- Event search: `data/features/stage7/event_search_results.json`
- Инструкция: `CODEX_STAGE_7_FULL_PIPELINE.md`
