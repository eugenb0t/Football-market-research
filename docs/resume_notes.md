# Как представить проект в резюме

## Название

**Football Market Research — ML-система для проверки эффективности рынка**

## Краткое описание

Разработал end-to-end исследовательский пайплайн для вероятностного прогноза
футбольных матчей и проверки рыночных гипотез. Провел 187 экспериментов на
исторических данных, реализовал point-in-time feature engineering,
expanding-window validation, bootstrap, multiple-testing correction,
scoreline-модели и внешнюю репликацию.

## Вариант для блока «Проекты»

- Разработал Python-пайплайн исследования футбольного рынка: de-vigging
  коэффициентов, point-in-time признаки, market-offset модели и
  Dixon–Coles scoreline layer.
- Провел **187 экспериментов** по 10 направлениям, включая xG, составы,
  межбукмекерские цены, lower leagues и cross-market modeling.
- Реализовал expanding-window CV, weekly block bootstrap,
  Benjamini–Hochberg correction и проверку ROI по фактическим коэффициентам.
- Построил model zoo из Logistic Regression, GBM, Random Forest,
  Extra Trees, MLP и регуляризованных market-offset моделей.
- Выявил предсказуемость величины ошибки рынка (`BH q=0.006`), но доказал,
  что она не дает направленного edge; внешний сезон также опроверг
  единственный значимый lower-league кандидат.
- Упаковал проект как Python package с CLI, 13 unit-тестами, Ruff и GitHub
  Actions.

## Стек

`Python`, `pandas`, `NumPy`, `SciPy`, `scikit-learn`, `pytest`,
`GitHub Actions`, `time-series validation`, `probabilistic modeling`.

## Рассказ на собеседовании

### Проблема

Нужно было понять, можно ли систематически улучшить сильный рыночный baseline
с помощью публичных данных.

### Мое решение

Я построил протокол, в котором каждая гипотеза проходит:

1. point-in-time подготовку;
2. train-only настройку;
3. single-pass validation;
4. bootstrap и multiple-testing correction;
5. внешний сезон;
6. ROI gate.

### Самая сложная часть

Не обучение отдельной модели, а защита исследования от leakage и
cherry-picking. Например, injury-сигнал `+0.00183` почти достиг practical
threshold, но после восстановления реального времени публикации снизился до
`+0.00035`.

### Что получилось

Исполнимый edge не найден. Зато удалось доказать несколько структурных фактов:
сложность матча предсказуема, O/U содержит информацию сверх 1X2, а lower
leagues не являются автоматически менее эффективными.

### Почему это хороший результат

Проект показывает, что я умею:

- строить корректный эксперимент;
- признавать отрицательный результат;
- отлавливать ложные сигналы;
- работать с временными данными;
- объяснять бизнес-смысл вероятностных метрик;
- превращать исследовательский код в поддерживаемый репозиторий.

## Что открыть рекрутеру

1. [`README.md`](../README.md)
2. [`reports/full_research_report.pdf`](../reports/full_research_report.pdf)
3. [`src/football_market_research/`](../src/football_market_research/)
4. [`tests/`](../tests/)
5. [`artifacts/experiment_registry.csv`](../artifacts/experiment_registry.csv)

