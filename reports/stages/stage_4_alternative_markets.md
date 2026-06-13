# Этап 4: ортогональная информация и менее эффективные рынки

**Дата завершения:** 2026-06-09 00:33
**Final holdout 2022/23–2023/24:** не оценивался и не использовался для отбора.
**Заранее заданный practical threshold:** Brier improvement ≥ +0.002.

## Итог

Практический edge на полностью бесплатных данных **не подтвержден**. Ни один
валидный тест не преодолел +0.002. Поэтому внешняя репликация 2024/25 и
однократная проверка final holdout не запускались.

Самый сильный lead — proxy поздних травм: +0.00183, P(pos)=99.2%, 95% CI
[+0.00036, +0.00323]. Он остается отрицательным по preregistered threshold и
не проходит point-in-time gate: бесплатный архив содержит `from_date`, но не
timestamp публикации новости.

## Все эксперименты

| Направление | Гипотеза | Рынок/цель | Val improvement | P(pos) | BH q | Класс |
|---|---|---|---:|---:|---:|---|
| A | setpiece_corners_95 | corners > 9.5 | -0.00025 | 37.5% | 0.729 | отклонено |
| A | setpiece_corners_105 | corners > 10.5 | -0.00026 | 34.4% | 0.729 | отклонено |
| A | cards_referee_35 | cards > 3.5 | -0.00082 | 37.1% | 0.729 | отклонено |
| A | cards_referee_45 | cards > 4.5 | +0.00010 | 49.1% | 0.729 | отклонено |
| A | halftime_totals_05 | HT goals > 0.5 | +0.00064 | 93.0% | 0.287 | слабый lead |
| A | halftime_totals_15 | HT goals > 1.5 | +0.00077 | 91.4% | 0.287 | слабый lead |
| C | goal_timing_microstructure | second-half-heavy | +0.00021 | 80.5% | 0.487 | слабый lead |
| C | xg_variance_totals | O/U 2.5 | -0.00021 | 20.0% | 0.800 | отклонено |
| D | corners_pressure_composite | corners > 9.5 | -0.00013 | 44.0% | 0.729 | отклонено |
| B | injury_timing_signal | opening→closing 1X2 | +0.00183 | 99.2% | 0.080 | слабый lead |
| B | wikipedia_attention | 1X2 residual | — | — | — | недостаточно данных |

Benjamini–Hochberg применен ко всем 10 тестам с численной метрикой. Использован
односторонний bootstrap tail `1 - P(pos)`. После коррекции ни один тест не
совмещает статистическую значимость, practical threshold и чистый
point-in-time audit.

## Что прошло порог

Ничего.

## Слабые leads

- **Injury timing proxy:** +0.00183. Стабильный знак по всем пяти лигам, но
  порог не пройден и publication timestamp отсутствует. Это единственное
  направление, оправдывающее покупку небольшого timestamped news/injury feed.
- **HT over 1.5:** +0.00077, P(pos)=91.4%. Эффект мал и неоднороден по лигам.
- **HT over 0.5:** +0.00064, P(pos)=93.0%. Эффект мал, CI включает ноль.
- **Shot timing:** +0.00021, P(pos)=80.0%. Практически незначимо.

## Отвергнуто

Pressure-фичи не улучшили corners targets; referee/foul признаки не дали
устойчивого улучшения cards targets; train-only corners composite был
отрицательным. Shot-level xG variance ухудшила модель относительно mean/volume
baseline на -0.00021, а против реального Bet365 O/U baseline отстала на
-0.00575 Brier.

## Недостаточно данных

Wikipedia revision PoC остановлен после HTTP 429 согласно протоколу. Получены
только Arsenal и Aston Villa: 16 train и 2 validation очных матча. Ошибочный
run `exp_0057` аннулирован; канонический результат — `exp_0059`.

## Методологические ограничения

- Для corners, cards и HT исторических odds не было: результаты сравнивают
  расширенную модель с train-only статистическим baseline, а не с букмекером.
- Для O/U 2.5 использован реальный de-vigged Bet365 baseline.
- Injury test прогнозирует opening→closing движение линии, но `from_date`
  является proxy времени публикации.
- Understat shot cache физически обрезан 2022-07-01; final holdout в нем
  отсутствует.

## Решение

Бесплатные публичные данные не дали подтвержденного practical edge. Следующая
рациональная инвестиция — только небольшой point-in-time injury/news feed с
publication timestamps и opening snapshots. Покупка широкого набора
статических football features выводами Stage 4 не оправдана.

## Навигация

- [[STAGE_4_DATA_AUDIT|Аудит данных Stage 4]]
- Машиночитаемые результаты: `export/stage_4_work/stage_4_results.json`
- Инструкция: `CODEX_STAGE_4_RESEARCH.md`
