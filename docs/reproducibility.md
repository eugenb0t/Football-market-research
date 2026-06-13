# Чек-лист воспроизводимости

## Что воспроизводится без исходных данных

- установка Python package;
- de-vigging коэффициентов;
- вероятностные метрики;
- point-in-time аудит;
- market-offset обучение;
- weekly block bootstrap;
- scoreline recovery;
- joint-market projection;
- multiple-testing correction;
- synthetic end-to-end demo.

## Команды

```bash
python -m venv .venv
pip install -e ".[dev]"
pytest --cov=football_market_research
ruff check src tests examples
football-market-demo
```

## Ожидаемый результат

- 13 тестов проходят;
- Ruff не находит нарушений;
- demo создает `artifacts/demo_result.json`;
- `scoreline_sanity_passed` равно `true`;
- point-in-time audit не содержит leaked rows.

## Что требует исходных источников

- повторное построение реестра реальных матчей;
- rolling xG, lineup и event-признаки;
- полный поиск 187 гипотез;
- внешняя репликация на сезоне 2024/25.

Итоги этих запусков сохранены в `reports/` и `artifacts/`.

## Контроль публикации

В публичный Git не включаются:

- токены и `.env`;
- runtime chat IDs;
- сырые и промежуточные данные;
- логи автономного цикла;
- локальные виртуальные окружения;
- модели и кэши, которые можно пересобрать.

