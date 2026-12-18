# Итоговый отчёт: расширение seeds, повторяемость и кривизна

## Краткий итог

Проведено расширение основных серий до 12 seeds, запущены 200 key-repeat проверок, обновлены парные H1–H5 и ablation-анализы, пересозданы восемь фигур на 12 seeds и выполнена train-only диагностика кривизны на сохранённых траекториях ReLU и robust phase retrieval.

Главное наблюдение по кривизне: у ReLU-модели отрицательная кривизна присутствовала во всех проверенных срезах траектории; для phase retrieval оценки в основном были положительными, но встретилась одна крупная отрицательная оценка на негладком участке. Сравнение anisotropic и isotropic trace-matched controls не выявило статистически значимых различий после Holm correction. Это ограничивает выводы о преимуществе направленного шума.

## Объём выполненного

| Серия | Завершено | Seeds / повторы | Результат аудита |
|---|---:|---:|---|
| Основная сетка | 4 860 конфигураций | 12 seeds | Манифест совпал, неполных запусков и нарушений бюджета/test policy нет |
| Family-specific сетка | 4 680 конфигураций | 12 seeds | Манифест совпал, неполных запусков и нарушений бюджета/test policy нет |
| Focused H1–H5 | 864 конфигурации | 18 пар для H1/H3/H5; 12 новых пар для H2/H4 | 864/864 завершены; test-selection нарушений нет |
| Ablations | 240 уникальных запусков | 8 seeds на условие | 304 manifest labels сведены к завершённым конфигурациям; 0 cost/test-policy ошибок |
| Key-repeat | 200 запусков | 100 условий × 2 повтора | 0 расхождений метрик и checkpoint-ов |
| Curvature | 288 запусков, 1 728 checkpoint-наблюдений | 12 seeds | Hessian-анализ только по train-компонентам |

Seed expansion для основных сеток: `191, 193, 197, 199, 211, 223`. Для focused H1/H3/H5 добавлены `157, 163, 167, 173, 179, 181`; для ablations — `59, 67, 73, 79`.

## Основные аудиты и вычислительная стоимость

| Набор | Train evaluations | Diagnostics | Calibration | Учтённый total |
|---|---:|---:|---:|---:|
| Основная сетка, 4 860 запусков | 13 458 708 | 172 260 | 0 | 13 630 968 |
| Family-specific, 4 680 запусков | 12 164 472 | 137 808 | 0 | 12 302 280 |
| Focused H1–H5 | 2 106 000 | 506 580 | 0 | 2 612 580 |
| Ablations | 85 200 | 0 | 0 | 85 200 |
| Key-repeat | 351 608 | 5 104 | 0 | 356 712 |
| Hessian diagnostics | — | 3 027 456 component-gradient evaluations | — | 3 027 456 |
| Hessian sensitivity (outlier check) | — | 58 752 component-gradient evaluations | — | 58 752 |
| **Сумма учтённых компонентов** |  |  |  | **32 073 948** |

Аудит суммирует train, calibration и diagnostics из run ledgers; на расширенных сериях проверены budget limits, арифметика cost, полнота termination records, hash-соответствие манифестам и отсутствие test-selection leakage. Старые pilot runs из `results/runs` в эту сумму не включены.

Cost discrepancy проверен: 90 primary-calibration записей содержат 315 candidate groups; их validation means точно реконструируются из 1 890 run configurations уже включённых в исходный main manifest. Ещё 30 transfer-selection записей совпадают с primary validation selections. Это повторное использование validation-метрик завершённых main-series runs, а не отдельные evaluation jobs; дополнительный calibration cost равен нулю и не должен прибавляться повторно. См. [calibration accounting audit](./calibration_accounting_audit.json). Hessian-диагностика посчитана отдельно по числу компонентных градиентов.

Полный машинно-читаемый аудит расширенных сеток: [expanded_series_audit.json](./expanded_series_audit.json).

По запросу выполнен дополнительный frozen-source rerun тех же **10 404** main, family-specific и focused конфигураций в отдельном каталоге. Он потребовал ещё **28 545 828** evaluations; это повторная проверка, а не дополнительная независимая статистическая выборка. С учётом этого повторного вычисления фактически записанный суммарный расход составляет **60 619 776** evaluations.

## Статистические результаты H1–H5

Все сравнения ниже используют сохранённые validation-only настройки; test используется только как итоговая метрика. CI и p-values берутся из парных отчётов с предусмотренными поправками на множественные сравнения.

- **H1 — интенсивность шума.** На 18 парных seeds ни одно сравнение вероятности productive exit против SGD не прошло Holm correction. Для test loss значимы 6 из 35 сравнений: SGLD показал более высокий loss, чем SGD, на гладкой 2D-задаче (`intensity=0.001` и `0.01`), nonsmooth `c=0` (`0.01`) и phase retrieval (`0.0001`, `0.001`, `0.01`). Связь между escape и итоговым качеством незначима после Holm correction; причинную интерпретацию делать нельзя.
- **H2/H4 — anisotropic controls.** На ReLU проверены 12 новых seeds, три hidden widths (4/8/16), batch sizes 4/16 и одномерное unstable subspace. Ни одно из 36 парных сравнений незначимо после коррекции; обе H2 covariance-fraction association также незначимы. H4 наклон по размерности: средняя парная разница `0.0026`, 95% CI `[-0.0173, 0.0215]`, `p=0.81`. Для phase retrieval отдельное H2/H4 утверждение не сделано: в 18 train-only проверках начальная отрицательная кривизна не обнаружена.
- **H3 — температурный schedule.** На 18 парных seeds early-high/late-low schedule снизил test loss после Holm correction на smooth 2D (`Δ=-2.28e-5`, CI `[-3.66e-5, -1.27e-5]`), phase retrieval (`Δ=-5.79e-5`, CI `[-8.77e-5, -2.93e-5]`) и ReLU (`Δ=-0.00303`, CI `[-0.00462, -0.00151]`). На обеих nonsmooth 2D-задачах значимого эффекта нет. Различий productive-exit probability по пяти benchmark families не обнаружено.
- **H5 — transfer rho между batch sizes.** Для пяти benchmark families по 18 пар на контраст; ни один transfer contrast не значим после Holm correction. Оценки пока совместимы и с небольшим преимуществом transfer, и с отсутствием эффекта.

Подробные paired outcomes и selection provenance: [focused_hypothesis_report.json](../focused_followup/focused_hypothesis_report.json).

## Кривизна вдоль траектории

Оценивался симметризованный finite-difference Hessian train-loss на фиксированных 32 train-компонентах на шагах `0, 25, 50, 100, 200, 500`. Test split не использовался. Всего вычислено 3 027 456 component-gradient evaluations.

| Benchmark | Проверенные наблюдения | Наблюдения с отрицательной кривизной | Средний alignment с начальным направлением, шаги 0 → 500 |
|---|---:|---:|---:|
| ReLU | 1 296 | 1 296 (100%) | 1.00 → 0.43 |
| Robust phase retrieval | 432 | 1 (0.23%) | 1.00 → 0.93 |

В baseline phase-retrieval оценках единственная отрицательная запись — `-102.62` для `SGD_RELATIVE_ISOTROPIC`, seed 107, batch 16, шаг 25; остальные 431 baseline observations не имели отрицательных eigenvalues. Проверка устойчивости этого наблюдения выявила выраженную зависимость от train-подвыборки и epsilon:

- Повторно оценены 108 Hessians: те же шесть checkpoints, три фиксированные train-подвыборки по 32 компонента и шесть epsilon от `1e-3` до `1e-5`; test не использовался.
- На шаге 25 исходная подвыборка оставалась отрицательной при всех epsilon, причём минимум менялся примерно от `-9.81` (`1e-3`) до `-1033.61` (`1e-5`). Другая подвыборка давала положительную кривизну при всех epsilon; третья была отрицательной только при `1e-3`, но положительной при меньших epsilon.
- При этом в других checkpoints также встречались отрицательные оценки только на части подвыборок (шаг 0: 3/18, шаг 50: 4/18, шаг 100: 1/18; шаги 200 и 500: 0/18).

Следовательно, исходная phase-retrieval оценка **не является устойчивым доказательством saddle-геометрии**: она чувствительна к train sample и масштабу конечной разности, что ожидаемо около негладких переходов. Для ReLU отрицательная кривизна наблюдалась на каждом измеренном checkpoint; среднее абсолютное alignment с исходным направлением к шагу 500 снижалось, что согласуется с вращением локального наиболее отрицательного направления.

Для ReLU выполнено 72 парных anisotropic-vs-isotropic сравнений по checkpoint-ам и исходам; **0 значимы после Holm correction**. Поэтому текущая серия не даёт статистического подтверждения, что направленный noise control меняет измеренную кривизну сильнее trace-matched isotropic control.

Подробные сводки, исходные observations и robustness check: [trajectory_curvature_report.json](../trajectory_curvature/trajectory_curvature_report.json), [trajectory_curvature_observations.json](../trajectory_curvature/trajectory_curvature_observations.json) и [phase_retrieval_outlier_sensitivity.json](../trajectory_curvature/phase_retrieval_outlier_sensitivity.json).

## Повторяемость и визуализации

- Все **200/200** key-repeat запусков завершены: 100 выбранных условий запущены дважды с одинаковыми optimizer/data seeds. Получено 0 различий в метриках и 0 различий в checkpoint-ах; также 0 расхождений при сравнении с соответствующими family-grid runs. Это проверка детерминизма, не 200 независимых статистических реплик.
- Перегенерированы **8 фигур** на 12 seeds: пять metric-trajectory figures (smooth/nonsmooth 2D, phase retrieval, ReLU) и три 2D parameter-trajectory figures.
- Для каждого из пяти benchmark families в manifest включены шесть методов по 12 выбранных seeds; настройки выбраны по validation.

Артефакты: [key_repeat_report.json](../reproducibility/key_repeat_report.json), [visualization_manifest.json](../figures/full_series/visualization_manifest.json), [figures](../figures/full_series).

## Provenance и ограничения

- Frozen-source rerun завершил **10 404/10 404** конфигурации с одним source fingerprint `d4c659548c750eef653eaa3a19c25106e816127ca8c588ff54b1f91d375ebff8`, одним file-hash manifest и тем же Git SHA `bcf6d816d9169f516d82c45195efac2a93eb6c89`.
- Повторные metrics и termination records совпали со старыми по всем 10 404 конфигурациям; **61 164 checkpoint-файла** сравнивались по каждому массиву, расхождений нет. Тем самым неоднородность прежних source fingerprints проверена на уровне результатов и не изменила метрики, остановки или сохранённые траектории.
- Исторические file-by-file snapshots всё ещё нельзя восстановить задним числом, но теперь runner записывает SHA-256 каждого source/config файла в новые records. Полный cohort/provenance/equivalence audit: [source_cohort_audit.json](./source_cohort_audit.json), [rerun_completion_audit.json](../frozen_rerun/rerun_completion_audit.json), [source snapshot](../frozen_rerun/source_snapshot.json) и [rerun status](../frozen_rerun/rerun_status.json).
- Ранее выполненная key-repeat серия также дала 0 mismatches; frozen rerun теперь подтверждает идентичность всех основных и focused конфигураций, а не только её подвыборки.
- Hessian finite differences на ReLU/robust objectives — локальная численная аппроксимация, чувствительная к nonsmooth переходам; phase-retrieval sensitivity check это подтвердил.
- Не значимый результат не доказывает отсутствия эффекта: focused H2/H4 использует 12 новых seeds, ablations — 8 seeds на условие, а H5 CI остаются широкими.
- Графики показывают validation-selected настройки и описывают наблюдаемые trajectories; они не заменяют independent-seed replication для окончательных научных выводов.

## Проверки кода

После исправления объединения ReLU study labels по hidden width и добавления per-file provenance:

- целевые тесты: **26 passed**;
- Pylance не сообщил проблем в изменённых строках; в `benchmark_series.py` остались два предупреждения о неиспользуемых импортах на незатронутых строках;
- Python syntax check: ошибок нет;
- полный expanded-series audit: `audit_passed=true` для обеих сеток.
- frozen-source audit: 10 404/10 404 runs, 0 output mismatches, 61 164 checkpoint comparisons без расхождений.

Связанные исходники: [trajectory_curvature_analysis.py](../../src/trajectory_curvature_analysis.py), [full_series_visualization.py](../../src/full_series_visualization.py).
