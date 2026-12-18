# Fall-Semester SGD/SGLD Empirical Research

Проект исследует, как стохастический шум и его геометрия влияют на выход из saddle-like областей и итоговое качество оптимизации. Сравниваются **SGD**, **SGLD** и контрольные варианты изотропного и анизотропного шума на синтетических задачах.

Эксперименты охватывают гладкую и негладкую 2D-задачи, robust phase retrieval и небольшую ReLU-регрессию. Benchmark-данные синтетические и генерируются в коде по seed. Измеряются train/validation/test loss, recovery error, productive exit, кривизна траекторий и стоимость в component evaluations.

**Краткий вывод:** на изученных задачах универсального преимущества SGLD не обнаружено; эффект зависит от benchmark и настройки шума. Эти результаты относятся к небольшим синтетическим задачам и не доказывают, что те же эффекты сохранятся на больших или реальных моделях.

Подробные методы, результаты, таблицы и ограничения собраны в [итоговом отчёте](results/final_report/comprehensive_research_report.md). Основные источники точных сравнений: [focused H1–H5 report](results/focused_followup/focused_hypothesis_report.md) и [main selected-test comparisons](results/seed_expansion/main_primary_selected_test_comparison.json).

## Результаты в двух словах

- **Focused H1–H5:** 864 конфигурации; H1/H3/H5 используют 18 парных seed, H2/H4 — 12 новых seed. После Holm-коррекции шесть из 35 H1-сравнений test loss показали более высокий loss у SGLD, а ни одно сравнение вероятности productive exit против SGD не было значимым.
- **Расписание температуры:** equal-energy schedule показал меньший test loss в трёх из пяти benchmark families; для двух негладких 2D-задач значимого эффекта не обнаружено.
- **Перенос `rho`:** ни один H5-контраст не был значим после Holm-коррекции. Это не является доказательством эквивалентности.
- **Основная сетка:** в 90 выбранных парных сравнениях 95% интервалы исключали ноль в 29 случаях для test loss и 34 случаях для recovery error. Эти сравнения не имеют единой глобальной поправки на множественные проверки и трактуются описательно.
- **Кривизна:** отрицательная оценка наблюдалась во всех измеренных ReLU-срезах, но это диагностический результат, не сертификат saddle. Для phase retrieval оценки чувствительны к train-подвыборке и шагу конечной разности.

Полные данные, статистические интервалы и оговорки приведены в [итоговом отчёте](results/final_report/comprehensive_research_report.md); восемь графиков основной визуализации перечислены в [manifest](results/figures/full_series/visualization_manifest.json).

## Структура проекта

```
├── src/                    # Оптимизаторы, benchmark'и, runner и анализ
├── configs/                # YAML-конфигурации экспериментов
├── data/                   # Данные и производные артефакты, если нужны
├── results/
│   ├── final_report/       # Итоговый сводный отчёт
│   ├── focused_followup/   # Парные сравнения H1–H5
│   ├── seed_expansion/     # Основные сравнения и аудит
│   ├── final_series_runs/  # Запуски основной визуализации
│   └── figures/            # Графики
├── docs/                   # Протоколы, ограничения и диагностика
├── tests/                  # Автоматические тесты (pytest)
├── requirements.txt        # Зафиксированные Python-зависимости
└── .python-version         # Версия Python проекта
```

## Требования

- **Python 3.11.9** (версия зафиксирована в `.python-version`, поддерживается `pyenv`)
- Менеджер пакетов: `pip` (или `venv`/`uv` — на выбор)

## Установка

1. Клонировать репозиторий:

   ```bash
   git clone <url-репозитория>
   cd Fall-Semester-SGD-SGLD-empirical-research
   ```

2. (Опционально) Установить нужную версию Python через pyenv:

   ```bash
   pyenv install 3.11.9
   pyenv local 3.11.9
   ```

3. Создать и активировать виртуальное окружение:

   ```bash
   # Linux / macOS
   python -m venv .venv
   source .venv/bin/activate

   # Windows (PowerShell)
   python -m venv .venv
   .venv\Scripts\Activate.ps1
   ```

4. Установить зависимости:

   ```bash
   pip install --upgrade pip
   pip install -r requirements.txt
   ```

## Быстрый старт и тесты

После установки зависимостей можно проверить конфигурацию пилота без запуска
эксперимента, выполнить тесты или открыть ноутбуки:

```bash
# Проверить план пилотной 2D-серии; --plan не запускает обучение
python -m src.train --config configs/saddle_pilot.yaml --plan

# Запустить тесты
python -m pytest tests

# Открыть Jupyter
jupyter lab
```

Пилот нужен для проверки инфраструктуры и не заменяет основные серии или
focused-тесты H1–H5. Для определений метрик и экспериментальных решений см.
[протокол сравнения](docs/comparison_protocol_draft.md) и
[отчёт об ограничениях и переносимости](docs/limitations_and_transfer.md).

## Логирование экспериментов

Модуль `src/experiment_logging.py` сохраняет конфигурацию и метрики итераций
в JSON/JSONL в `results/runs/<UUID>/`. Загрузчик объединяет запуски в pandas:

```bash
python -m src.logging_example  # синтетический пример, не результаты исследования
python -m src.results results/runs --output results/aggregated.csv
```

API, схема полей и правила измерений описаны в [docs/experiment_logging.md](docs/experiment_logging.md).
Сохранённый синтетический пример: [docs/examples/logging/](docs/examples/logging/).

## Диагностика шума градиента

Оценка covariance мини-батчевых градиентов, effective rank, сохранение
выбранных измерений и пример графика спектра описаны в
[отчёте о структуре шума](docs/noise_diagnostics_report.md).

## Пилотная серия и сопоставление ковариаций

Запустить фиксированную 2D-пилотную серию:

```bash
python -m src.train --config configs/saddle_pilot_series.yaml --plan
python -m src.pilot_series --config configs/saddle_pilot_series.yaml --output results/runs
```

Серия записывает первые события `geo`, `tan` и `good` в JSONL и сводку в
`results/runs/pilot_series_summary.json`. Это отдельный небольшой pilot, а не
основной статистический анализ.

Для SGLD можно задать температуру, сопоставленную по следу ковариации update:

```yaml
- method: SGLD
  covariance_match: update_trace
```

При этом след ковариации изотропного SGLD update
`2 * learning_rate * temperature * I` сопоставляется с
`learning_rate^2 * trace(C)`, где `C` — ковариация среднего batch-градиента.
Сопоставление по следу не означает совпадения полных ковариационных матриц.

## Robust phase retrieval

`src/phase_retrieval.py` реализует синтетическую вещественную phase retrieval
задачу с Huber loss и Laplace outliers. Она считает train/validation/test loss,
generalization gap и recovery error, инвариантный к знаку сигнала, и реализует
интерфейс `GradientOracle`.

## ReLU benchmark и статистический отчёт

`src/relu_benchmark.py` реализует небольшую NumPy ReLU-регрессию с настраиваемой
глубиной и разбиением на train/validation/test. `src/benchmark_series.py`
запускает повторы с фиксированными seed и сохраняет метрики на заданных шагах:

```bash
python -m src.benchmark_series run --config configs/benchmark_series.yaml --output results/runs
python -m src.benchmark_series report results/runs --output results/reports
```

Отчёт содержит средние значения и 95% доверительные интервалы для train,
validation и test loss, recovery error и generalization gap. Метод расчёта
интервала зависит от размера выборки; детали приведены в отчёте и реализации.

## Paired differences and checkpoints

Benchmark runs save a `termination.json`, fixed-iteration `checkpoints/*.npz`
and provenance fields for git commit, platform and Python version.

Посчитать парные bootstrap-разности `right - left` по seed:

```bash
python -m src.benchmark_series paired results/runs --output results/reports --metric test_loss --left SGD --right SGLD --iteration 200
```

## Final grid

Generate the frozen plan and cardinality summary without executing runs:

```bash
python -m src.final_grid configs/final_experiment_grid.yaml --output results/final_grid
```

Сетка задаёт paired seeds, три learning rate, batch sizes для каждого benchmark,
три фиксированные температуры SGLD, четыре значения относительной
интенсивности шума `rho`, SGD и trace-matched full-batch controls для гладкой и
негладкой 2D-задач, robust phase retrieval и небольшой ReLU-сети.

В сетке также есть equal-energy расписания температуры для H3, trace-matched
анизотропные controls для H2/H4 и варианты `rho` для H5. Для 2D используются
batch sizes `[1, 2]`, для phase retrieval и ReLU — `[4, 16]`. Гиперпараметры
выбираются по validation; независимый test используется как итоговая метрика.

## Productive exit, цензурирование и возобновление

В YAML можно задать критерий `productive_exit` и `component_budget`:

```yaml
productive_exit:
  delta: 0.02
  post_escape_windows: [25, 100]
component_budget:
  train: 3200
  calibration: 0
  diagnostics: 0
  total: 3200
```

Runner записывает `termination.json`, checkpoints и состояние RNG. Продолжить
run детерминированно с последнего checkpoint можно командой:

```bash
python -m src.benchmark_series resume results/runs/<run-id> --additional-steps 100
```

Сформировать censor-aware сводку productive exits и причин завершения:

```bash
python -m src.benchmark_series escape-summary results/runs --output results/reports
```

## Визуализация 2D-траекторий

```bash
python -m src.trajectory_visualization results/runs/<run-id> --output results/figures/trajectory.png
```

График показывает 2D-траекторию, заданное активное многообразие, историю
objective и первые зарегистрированные события `geo`, `tan` и `good`.

Построить коллекцию траекторий разных методов:

```bash
python -m src.trajectory_visualization results/runs --output results/figures/trajectory_collection.png --collection --limit 20
```

## Основная paired-серия и анализ цензурирования

Сформировать paired-seed manifest для основной серии:

```bash
python -m src.paired_main_series configs/final_experiment_grid.yaml --output results/main_paired_series
```

Собрать сведения о завершении по лимиту шагов или component budget:

```bash
python -m src.benchmark_series censor-summary results/runs --output results/reports
```

## Ablations, повторяемость и итоговый отчёт

Сформировать ablation и key-repeat manifests:

```bash
python -m src.finalization ablations --output results/ablations
python -m src.finalization reproducibility --output results/reproducibility
```

Проверить согласованность component cost и отсутствие выбора по test:

```bash
python -m src.finalization audit results/runs --output results/audit
```

Единый benchmark runner записывает SHA-256 `config_hash`, git SHA, сведения о
версии Python, платформе и пакетах в `config.json`. Полный повтор уже
завершённой конфигурации отклоняется; незавершённый run без
`termination.json` нужно возобновить или отдельно архивировать. В отчёте
замороженного rerun указана среда Python 3.12.3; репозиторий фиксирует Python
3.11.9 как версию для установки и новых запусков.

Сформировать итоговые таблицы и график:

```bash
python -m src.finalization report results/runs --output results/final_report
python -m src.finalization figure results/runs --output results/figures/final_test_loss.png
```

Запустить небольшие ablation-подмножества:

```bash
python -m src.ablation_runner relu_depth --values 1 2 --seeds 11 23 --output results/ablations/runs
python -m src.ablation_runner phase_retrieval_dimension --values 8 16 --seeds 11 23 --output results/ablations/runs
```

Сформировать парные сравнения H3/H4/H5 по запускам:

```bash
python -m src.hypothesis_pairs results/runs --output results/hypothesis_pairs --benchmark robust_phase_retrieval --iteration 200
```

Важно: стоимость в этих экспериментах считается в component evaluations, а
не в wall-clock времени или FLOPs. Если run завершился по `component_budget`
раньше `step_limit`, результат является цензурированным на фактически
достигнутом шаге. Подробные границы интерпретации описаны в
[limitations_and_transfer.md](docs/limitations_and_transfer.md).

## Зависимости

Точные версии зафиксированы в [`requirements.txt`](requirements.txt). Основные
benchmark'и и оптимизаторы реализованы на NumPy; pandas используется для таблиц,
Matplotlib — для графиков, PyYAML — для YAML-конфигураций, pytest — для тестов.

## Соглашения

- Конфигурации экспериментов хранятся в `configs/` в формате YAML.
- Для воспроизведения сохраняйте конфигурацию, seed, версию кода и зависимости;
  benchmark runner записывает provenance в `config.json`.
- Игнорирование данных и артефактов задаётся в `.gitignore`: крупные run-файлы
  и checkpoints не следует добавлять в Git без необходимости. Отчёты и
  манифесты результатов могут храниться в `results/`.
