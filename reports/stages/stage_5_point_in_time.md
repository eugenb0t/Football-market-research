# Этап 5: point-in-time валидация injury timing

**Дата завершения:** 2026-06-09 11:51
**Решение:** STOP.
**Final holdout 2022/23–2023/24:** не открывался и не оценивался.

## Итог

Сигнал Stage 4 не воспроизведён в clean point-in-time постановке. E2 дал
лишь +0.00035 Brier при P(pos)=66.5%, ниже заранее заданных +0.0015 и 90%.
Независимый E4 на Wikipedia pageviews имеет противоположный знак:
-0.00079, P(pos)=1.9%. Условия для однократного обращения к holdout не
выполнены.

Этот результат закрывает направление как подтверждённый бесплатный edge,
но не доказывает буквальную утечку. E3 показывает, что clean компонент не
хуже suspicious: +0.00249, P(clean better)=93.8%. Более осторожная
интерпретация: Stage 4 lead неустойчив к честной датировке, а ограниченное
coverage не позволяет однозначно отделить selection bias от ложного сигнала.

## Coverage и selection bias

- Фиксированная выборка E1: 1 200 injury events.
- Wikipedia mapping: 95.0%; publication proxy: 16.6%.
- Validation coverage: 18.8%; preregistered gate: `limited`.
- Importance covered/uncovered: 0.714/0.717, KS p=0.677.
- Абсолютное движение линии: 0.02286/0.02463, KS p=0.939.
- Сильного общего selection bias не найдено, но coverage неоднородно по
  лигам: 11.2–36.4%.
- 41 из 199 найденных timestamps оказались после kickoff и были исключены.

## Эксперименты

| Тест | Гипотеза | Improvement | P | BH q | Вывод |
|---|---|---:|---:|---:|---|
| E2 | injury_timing_pit_clean | +0.00035 | 66.5% | 0.502 | опровергнуто по preregistered threshold |
| E3 | injury_timestamp_leak_decomposition | +0.00249 | 93.8% | 0.186 | clean не слабее suspicious |
| E4 | player_pageview_attention | -0.00079 | 1.9% | 0.981 | отклонено |

BH применён к трём численным тестам Stage 5 по одностороннему bootstrap tail.
Ни один результат не значим при FDR 5%. Для E3 положительное направление
означает преимущество clean над suspicious, а не predictive edge.

## Сравнение Stage 4 и Stage 5

| Постановка | Timestamp | Improvement | P(pos) | Статус |
|---|---|---:|---:|---|
| Stage 4 | `from_date` proxy | +0.00183 | 99.2% | lead без PIT gate |
| Stage 5 E2 | publication proxy, post-kickoff удалён | +0.00035 | 66.5% | не подтверждено |
| Stage 5 E4 | previous-day pageview attention | -0.00079 | 1.9% | противоположный знак |

## Ограничения

- Publication proxy найден только для 16.6% фиксированной injury-выборки.
- Pageview spike не идентифицирует содержание новости и может отражать
  трансфер, скандал или спортивный результат.
- Совпадение pageview и revision методов доступно только для четырёх событий;
  agreement 25%, поэтому timestamp measurement error остаётся существенным.
- Clean E2 имеет 131 validation match и ограниченную мощность.

## Решение

Не обращаться к final holdout и не продолжать feature mining вокруг
`from_date`. Следующий содержательно отличный тест возможен только с внешним
архивом injury/news, где есть исходный publication timestamp и opening odds
snapshot. До появления такого источника направление считается закрытым.

## Навигация

- [[STAGE_5_DATA_AUDIT|Аудит данных Stage 5]]
- [[experiments/exp_0061_injury_timestamp_coverage|E1]]
- [[experiments/exp_0062_injury_timing_pit_clean|E2]]
- [[experiments/exp_0064_injury_timestamp_leak_decomposition|E3]]
- [[experiments/exp_0065_player_pageview_attention|E4]]
- Машиночитаемые результаты: `export/stage_5_work/stage_5_results.json`
