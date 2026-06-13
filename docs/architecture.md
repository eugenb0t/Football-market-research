# Архитектура проекта

## Цель

Система предназначена для последовательной проверки гипотез о неэффективности
футбольного рынка. Главный архитектурный принцип: результат эксперимента не
должен зависеть от информации, которая стала известна после момента прогноза.

## Поток данных

```mermaid
flowchart TD
    A[Raw match and odds data] --> B[Canonical match mapping]
    B --> C[Separate de-vig by market]
    C --> D[Point-in-time feature builders]
    D --> E[Feature cache with audit metadata]
    E --> F[Expanding train CV]
    F --> G[Frozen candidate manifest]
    G --> H[Single validation pass]
    H --> I[Bootstrap and BH]
    I --> J[External replication]
    J --> K[Practical ROI gate]
    K --> L[Experiment registry and reports]
```

## Слои

### 1. Нормализация рынка

`odds.py` переводит decimal odds в de-vigged probabilities. Каждый рынок
очищается от маржи отдельно: нельзя смешивать overround 1X2 и O/U.

### 2. Point-in-time features

`point_in_time.py` проверяет временную доступность события и удаляет строки,
опубликованные после kickoff. Rolling-признаки строятся только из матчей на
строго более ранних датах.

### 3. Модели

`residual_model.py` реализует market-offset подход:

```text
adjusted_logits = log(market_probabilities) + X @ beta
```

Это консервативная постановка. Модель не пытается заменить сильный bookmaker
baseline, а учит небольшую регуляризованную поправку.

`modeling.py` добавляет:

- model zoo;
- temperature scaling;
- blending с рынком;
- expanding-window CV;
- единый scoring API.

### 4. Scoreline layer

`scoreline.py` строит Dixon–Coles distribution и проекции:

- 1X2;
- O/U;
- Asian Handicap.

`cross_market.py` выполняет joint-fit нескольких рынков на детерминированной
сетке параметров. Четвертные AH-линии рассчитываются как равные ставки на
соседние полулинии.

### 5. Validation layer

`metrics.py`, `selective.py` и `validation.py` отвечают за:

- Brier/RPS;
- weekly block bootstrap;
- train-only selection;
- Benjamini–Hochberg;
- practical threshold.

### 6. Research registry

Каждый запуск имеет:

- идентификатор гипотезы;
- статус;
- validation improvement;
- краткий вывод;
- связь с этапом.

Публичная версия: `artifacts/experiment_registry.csv`.

## Защита от leakage

В тестах зафиксированы ключевые инварианты:

1. post-kickoff события удаляются;
2. изменение validation target не меняет predictions;
3. вероятности после calibration/blending суммируются в единицу;
4. bootstrap воспроизводим при фиксированном seed;
5. scoreline-проекции восстанавливаются на синтетике;
6. четвертные Asian Handicap линии рассчитываются корректно.

## Почему выбран Python package

Формат `src/` отделяет импортируемый код от скриптов и предотвращает случайные
импорты из текущей директории. `pyproject.toml` задает зависимости, CLI,
pytest и ruff. GitHub Actions повторяет локальную проверку на каждом push.

