# Данные и воспроизводимость

## Использованные источники

| Источник | Роль в исследовании |
|---|---|
| Football-Data.co.uk | Результаты, 1X2, O/U, Asian Handicap, несколько букмекеров |
| Transfermarkt | Составы, роли игроков, трансферы и кадровые события |
| Understat | xG и shot-level характеристики |
| Wyscout | Открытые event-потоки матчей |
| StatsBomb Open Data | Независимые event-признаки |
| FiveThirtyEight SPI | Внешний вероятностный benchmark |
| Wikimedia | Revisions и pageviews как proxy публичного внимания |
| Wikidata | География клубов и стадионов |

## Почему сырые файлы не лежат в Git

Полный рабочий набор занимал несколько гигабайт. Часть источников имеет
собственные условия распространения, а промежуточные parquet-кэши не нужны
для знакомства с архитектурой проекта. Поэтому репозиторий содержит:

- код обработки и моделирования;
- synthetic demo;
- агрегированный реестр экспериментов;
- итоговые отчеты и метрики.

## Минимальная схема матча

```text
match_id
date
league
home_team
away_team
result
home_odds
draw_odds
away_odds
```

После нормализации добавляются:

```text
implied_home
implied_draw
implied_away
overround
rolling_*          # только прошлые матчи
published_at       # время доступности внешнего события
kickoff_at
```

## Point-in-time правило

Любой признак разрешен только при выполнении:

```text
feature_timestamp < kickoff_timestamp
```

Для rolling-признаков дополнительно действует барьер строгой предыдущей даты:
матчи одного календарного дня не могут использовать результаты друг друга.

## Периоды

Основной протокол:

- train: история до 1 июля 2021 года;
- validation: сезон 2021/22;
- final holdout: 2022/23–2023/24, закрытый для выбора гипотез;
- external replication: сезон 2024/25 для прошедших validation-кандидатов.

Точные границы отдельных направлений зафиксированы в stage-отчетах.

## Публичное воспроизведение

```bash
pip install -e ".[dev]"
football-market-demo
```

Synthetic demo повторяет ключевые свойства пайплайна без исходных футбольных
файлов: хронологию, bookmaker baseline, market-offset модель, point-in-time
аудит и block bootstrap.

