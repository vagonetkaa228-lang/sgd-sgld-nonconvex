# Итоговый отчёт по исследованию SGD и SGLD

## Резюме

В проекте реализован и проверен единый экспериментальный конвейер для сравнения SGD, SGLD и контрольных вариантов шума на гладкой и негладкой двумерной задаче, robust phase retrieval и небольшой ReLU-сети. Проведены основные и family-specific сетки, focused-анализы H1–H5, ablations, key-repeat проверки, анализ кривизны вдоль траекторий и отдельные проверки устойчивости Hessian-оценок.

Ключевой итог не в том, что один метод универсально лучше другого. В focused-серии некоторые настройки SGLD имели более высокий test loss, а equal-energy temperature schedule снижал test loss в трёх из пяти benchmark families. Однако эффекты зависят от задачи и настройки; многие сравнения статистически неубедительны. Пилот показывает, что достаточно сильный SGLD-шум может сопровождаться ранним выходом по заданным геометрическим критериям, но это не доказывает, что такой выход приводит к лучшему решению. Кривизна вдоль ReLU-траекторий была отрицательной во всех измеренных срезах; результат для phase retrieval оказался чувствителен к train-подвыборке и масштабу конечной разности.

**Все запланированные конфигурации текущих основных манифестов завершены и прошли run-level audits.** Это не означает, что ограничения доказательной силы исчезли: ablations имеют восемь seeds на условие, H2/H4 ограничен одним ReLU benchmark и rank-1 подпространством, а широкие сравнения основной сетки не имеют единой глобальной поправки на множественные проверки.

## 1. Цель и вопросы исследования

Проект проверяет, как естественный шум случайных мини-батчей SGD и дополнительный гауссовский шум SGLD влияют на:

1. время и способ выхода из saddle-like области;
2. ковариационную структуру шума, в том числе его trace и направление;
3. итоговые train/validation/test loss, recovery error и generalization gap;
4. связь между наблюдаемым выходом из области и качеством итогового решения;
5. переносимость выводов между размерами batch и семействами задач.

H1–H5 — это заранее сформулированные направления сравнений, а не утверждения, которые результаты обязаны подтвердить:

| Гипотеза | Проверяемый вопрос |
|---|---|
| H1 | Связана ли интенсивность шума с escape/productive-exit и итоговым качеством? |
| H2 | Отличается ли шум, направленный по нестабильному подпространству, от isotropic control при сопоставимой энергии? |
| H3 | Меняет ли equal-energy schedule (больше шума в начале, меньше позже) выход и качество по сравнению с фиксированной температурой? |
| H4 | Меняется ли эффект анизотропного шума с размерностью параметров? |
| H5 | Можно ли переносить validation-selected относительную интенсивность шума `rho` между batch sizes? |

## 2. Что реализовано в коде

| Область | Реализация |
|---|---|
| Оптимизаторы и шум | SGD, SGLD с отдельным RNG для гауссовского шума, isotropic relative-noise вариант, isotropic trace-matched control, full-batch trace-matched control и piecewise temperature schedule. Основные реализации находятся в [`optimizers.py`](../../src/optimizers.py). |
| Единый runner | [`benchmark_series.py`](../../src/benchmark_series.py) формирует и проверяет конфигурации, запускает методы, сохраняет checkpoints и termination records, считает train/calibration/diagnostic cost, применяет held-out policy, resume и provenance. |
| 2D saddle задачи | [`saddle_benchmark.py`](../../src/saddle_benchmark.py), [`saddle_oracle.py`](../../src/saddle_oracle.py), [`escape.py`](../../src/escape.py) и [`experiment_protocol.py`](../../src/experiment_protocol.py): objective/oracle, регионы выхода, независимые endpoint detections, censoring и budgets. |
| Robust phase retrieval | [`phase_retrieval.py`](../../src/phase_retrieval.py): реальная синтетическая задача восстановления сигнала по `|Ax|`, Huber loss, Gaussian measurement noise и Laplace outliers; recovery error инвариантен к знаку сигнала. |
| ReLU benchmark | [`relu_benchmark.py`](../../src/relu_benchmark.py): NumPy ReLU-regression с конфигурируемой глубиной, synthetic data, шумом/выбросами и train/validation/test split. Глубина 2 действительно поддерживается; исходная основная конфигурация использует глубину 1. |
| Калибровка и статистика | [`calibration.py`](../../src/calibration.py), [`focused_hypothesis_analysis.py`](../../src/focused_hypothesis_analysis.py), [`statistical_inference.py`](../../src/statistical_inference.py): selection только по validation, paired intervals/tests, bootstrap и поправка Holm для заранее заданных comparison families. |
| Ablations | [`ablation_runner.py`](../../src/ablation_runner.py) и [`ablation_analysis.py`](../../src/ablation_analysis.py): executable grid по глубине/ширине ReLU, noise, outlier fraction, phase-retrieval dimension и batch size. |
| Кривизна и графики | [`trajectory_curvature_analysis.py`](../../src/trajectory_curvature_analysis.py), [`full_series_visualization.py`](../../src/full_series_visualization.py), [`trajectory_visualization.py`](../../src/trajectory_visualization.py). |

### Ковариационное сопоставление

Если ковариация среднего batch-gradient равна `C_B`, то ковариация SGD update равна `eta^2 C_B`. Для SGLD isotropic Gaussian update covariance равна `2 eta T I`. Trace matching выбирает температуру

`T = eta * trace(C_B) / (2 d)`,

где `d` — число параметров. Это сопоставляет **суммарную энергию/trace**, а не всю матрицу covariance и не её отрицательные направления. В focused H2/H4 дополнительно реализован rank-1 anisotropic control вдоль train-only оценённого минимального собственного направления Hessian. Стоимость этих diagnostics включена в component cost.

Equal-energy schedule использует повышенную температуру на ранней части горизонта и сниженную на поздней, сохраняя среднюю температуру/энергию относительно fixed-temperature comparator.

## 3. Benchmark задачи и протокол

### Двумерные задачи

Гладкая задача:

`F(u,v) = u^2/2 - v^2/2 + 0.01 * (u^4 + v^4)`.

Она имеет saddle вблизи начала координат и стабилизирующие quartic-члены вдали от него.

Негладкие active-manifold профили:

`F_c(u,v) = u^4/4 - u^2/2 + v^2/2 + |v - c u^2|`,

для `c = 0` и `c = 0.25`. Термин с модулем задаёт kink/негладкую геометрию; при `c=0.25` активное множество искривлено.

Для этих задач отдельно фиксируются первые `geo`, `tan` и `good` detections. `geo` означает выход из формально заданной области, `tan` — пересечение тангенциальной границы, `good` — пересечение тангенциальной границы с заданным снижением objective. Эти endpoints не взаимозаменяемы.

В полной серии также используется `productive_exit`: loss-qualified прогресс после выхода, проверяемый в заранее заданных окнах 25 и 100 шагов при `delta=0.02`. Это отдельный endpoint, не синоним пилотного `good`.

### Robust phase retrieval

Benchmark генерирует unit-norm истинный сигнал `x*`, Gaussian sensing matrix `A` и измерения с целевым видом `y = |Ax*| + noise + outliers`. Gaussian noise scale — `0.02`, доля outliers — `0.10`, scale Laplace outliers — `0.5`; используется Huber loss с `delta=0.10`. В основной сетке указаны dimension 16, 256 train-pool samples и 128 независимых test samples. Из train pool 20% отводится validation; оставшаяся часть используется для обучения/calibration. Recovery error берёт минимум расстояния до `x*` и `-x*`, поскольку phase retrieval не различает знак.

### Небольшая ReLU-сеть

Основная конфигурация использует input dimension 5, hidden width 8, depth 1, 128 train-pool examples и 64 независимых test examples; 20% train pool отделяется под validation. В генерации включены noise scale `0.05`, outlier fraction `0.05`, outlier scale `0.5`, Huber `delta=0.10`. Depth ablation сравнивает один и два hidden layers; ширина меняется отдельно.

### Главные метрики и censoring

- Train, validation и independent test loss.
- Recovery error для PR и generalization gap.
- `geo`, `tan`, `good` и productive-exit event times / event rates.
- Noise covariance trace, covariance fractions/alignment и стоимость их оценки.
- Hessian minimum eigenvalue и направление соответствующего вектора на checkpoints.
- Step-limit, component-budget, nonfinite/divergence и technical-failure причины остановки.

Если run остановлен по step limit или component budget до события, наблюдение трактуется как censored, а не как доказанный «никогда не вышел».

## 4. Экспериментальные серии

| Серия | Выполнено | Seeds / design | Назначение |
|---|---:|---|---|
| Основная сетка | **4 860** конфигураций | 12 seeds | Широкое сравнение настроек/методов и validation-only calibration на пяти benchmark families. |
| Family-specific grid | **4 680** конфигураций | 12 seeds | Отдельная сетка с batch sizes, выбранными для каждого family. В ней используется isotropic trace-matched control; сама по себе она не проверяет выводы об анизотропии. |
| Focused H1–H5 | **864** конфигурации | H1/H3/H5: 18 paired seeds; H2/H4: 12 новых seeds | Заранее сформированные paired-тесты и hypothesis-specific сравнения. |
| Ablations | **240** завершённых конфигураций | 8 seeds на условие, шаги до 25 | Глубина/ширина ReLU, шум, outliers, PR dimension и batch size. |
| Key-repeat | **200** runs | 100 условий × 2 идентичных повтора | Проверка детерминированности и совпадения с family-grid результатами; не независимые статистические реплики. |
| Curvature trajectories | **288** runs, **1 728** checkpoints | ReLU и phase retrieval; 32 train components для Hessian estimates | Train-only оценка локальной кривизны вдоль траекторий. |
| Phase-retrieval sensitivity | **108** Hessian estimates | 3 train subsamples × 6 epsilon × checkpoints | Проверка чувствительности отрицательной curvature оценки к подвыборке и finite-difference scale. |

Манифест основной сетки задаёт learning rates `[0.001, 0.01, 0.03]`, SGLD temperatures `[0.0001, 0.001, 0.01]`, relative `rho` `[0.25, 0.5, 1, 2]`, измерения на шагах `[0, 25, 50, 100, 200, 500]` и предел до 500 шагов. Для 2D задач family-specific batches — 1/2, для PR и ReLU — 4/16; отдельные main-series batch-size comparisons включают 1/2/4 или 4/8/16. Полная спецификация: [`final_experiment_grid.yaml`](../../configs/final_experiment_grid.yaml).

В focused H1/H3/H5 использованы исходные шесть seeds и двенадцать новых (`101, 107, 113, 127, 131, 149, 157, 163, 167, 173, 179, 181`), итого 18 paired seeds. В H2/H4 использованы двенадцать новых seeds. Ablations используют seeds `11, 23, 37, 53, 59, 67, 73, 79`.

### Validation-only выбор настроек

В focused selection выбраны следующие параметры:

| Семейство | Learning rate | SGLD temperature | Source batch | Validation-selected relative `rho` |
|---|---:|---:|---:|---:|
| Smooth 2D | 0.03 | 0.0001 | 1 | 0.25 |
| Nonsmooth 2D, `c=0` | 0.01 | 0.0001 | 1 | 0.25 |
| Nonsmooth 2D, `c=0.25` | 0.01 | 0.0001 | 1 | 1.00 |
| Robust phase retrieval | 0.001 | 0.0001 | 4 | 0.25 |
| Small ReLU | 0.03 | 0.001 | 4 | 0.25 |

Эти значения получены из validation outcomes; test metrics не участвовали в калибровке или выборе. Primary calibration accounting показывает, что 315 candidate groups реконструируются из validation metrics 1 890 уже учтённых main-series конфигураций; расхождений нет. Поэтому отдельную стоимость calibration нельзя прибавлять второй раз. См. [`calibration_accounting_audit.json`](../seed_expansion/calibration_accounting_audit.json).

## 5. Результаты

### 5.1 Пилотные 2D endpoints

В исходном fixed-seed pilot выполнено 12 коротких runs:

- SGD: 4/4 не пересекли `geo`, `tan` или `good` до окончания пилота.
- SGLD с temperature `0.02`: `geo` и `tan` пересечены во всех 4 runs (на шагах 70, 43, 19, 45); `good` — в 3/4.
- Trace-matched SGLD с temperature около `7.04e-6`: ни один из четырёх runs не пересёк эти endpoints.

Это полезный sanity check, что шумовая интенсивность связана с наблюдаемым выходом в этом конкретном пилоте, и что endpoints сохраняются раздельно. Но это 4 seeds на условие, одна начальная конфигурация и сильно отличающиеся noise levels; из результата нельзя вывести универсальное преимущество SGLD или заключить, что быстрый выход улучшает итоговое качество. Полные записи: [`pilot_series_summary.json`](../runs/pilot_series_summary.json).

### 5.2 Main grid

В 90 выбранных paired comparisons основной сетки (12 paired seeds) 95% интервалы для test-loss разности исключали ноль в 29 случаях; для recovery error — в 34; для generalization gap — в 0. Это **не глобально скорректированный** набор из 90 сравнений: его следует использовать как описательный обзор/источник гипотез, а не как 29 или 34 независимо подтверждённых эффектов. Выбранные параметры были validation-only; test использовался как outcome. Детали: [`main_primary_selected_test_comparison.json`](../seed_expansion/main_primary_selected_test_comparison.json).

### 5.3 Focused H1–H5

Это основной источник для hypothesis-specific выводов: paired comparisons используют указанные ниже seeds и корректировку Holm в заранее заданных comparison families.

**H1 — интенсивность шума, escape и качество**

- Ни одно сравнение productive-exit probability с SGD не было значимым после Holm correction.
- 6 из 35 test-loss contrasts оказались значимыми после correction; все шесть означали более высокий test loss у SGLD: smooth 2D при температурах `0.001` и `0.01`; nonsmooth `c=0` при `0.01`; robust phase retrieval при `0.0001`, `0.001`, `0.01`.
- Пример: phase retrieval при temperature `0.001` дал paired difference `+0.00417`, 95% CI `[+0.00351, +0.00489]`, Holm `p=0.00099` (положительная разность означает худший test loss у SGLD).
- Связь между escape rate и конечным test loss не была значимой после correction. Это не доказывает отсутствия связи и не устанавливает причинность.

**H2/H4 — anisotropic control и размерность**

- На ReLU сравнивались SGD, isotropic trace-matched noise и rank-1 anisotropic noise для widths 4/8/16 (parameter dimensions 29/57/113), batches 4/16 и 12 новых seeds.
- Ни одно из 36 парных method comparisons и ни одна из двух заранее заданных covariance-fraction associations не прошло Holm correction.
- H4 slope displacement по log parameter dimension: `0.00255`, 95% CI `[-0.01731, +0.02154]`, exact sign-flip `p=0.810`.
- Для phase retrieval H2/H4 заключение не формулируется: в 18 train-only Hessian checks на инициализации отрицательная eigenvalue не обнаружена. Это не исключает отрицательную кривизну на поздних шагах.

**H3 — equal-energy temperature schedule**

Schedule сравнивался с fixed-temperature SGLD на 18 paired seeds:

| Benchmark | Paired test-loss difference (schedule − fixed) | 95% CI | Holm `p` | Вывод |
|---|---:|---:|---:|---|
| Smooth 2D | `-2.28e-5` | `[-3.66e-5, -1.27e-5]` | 0.00085 | Ниже test loss после correction |
| Robust phase retrieval | `-5.79e-5` | `[-8.77e-5, -2.93e-5]` | 0.00464 | Ниже test loss после correction |
| Small ReLU | `-0.00303` | `[-0.00462, -0.00151]` | 0.00464 | Ниже test loss после correction |
| Nonsmooth 2D, `c=0` | — | — | — | Значимого эффекта нет |
| Nonsmooth 2D, `c=0.25` | — | — | — | Значимого эффекта нет |

Productive-exit probability differences были нулевыми во всех пяти families. Это указывает на задачно-зависимый результат: в этих сравнениях schedule менял качество на конечной точке, но не долю productive exits.

**H5 — перенос `rho` между batch sizes**

Пять transfer contrasts по benchmark families, каждый на 18 paired seeds, не дали значимых различий после Holm correction. Данные не доказывают эквивалентность; интервалы совместимы с отсутствием эффекта и с умеренными эффектами. Для подробностей и точных paired records см. [`focused_hypothesis_report.md`](../focused_followup/focused_hypothesis_report.md) и [`focused_hypothesis_report.json`](../focused_followup/focused_hypothesis_report.json).

### 5.4 Ablations

В manifest было 304 labels, соответствующих 240 завершённым конфигурациям (232 новые и 8 переиспользованных результатов), 8 seeds на условие и 25-step endpoint. Все 240 runs закончились по step limit; cost audit errors и held-out-policy violations — 0. Сравнения exploratory, интервалы Student-t при `n=8`, поправка на множественные comparisons не применялась.

Ниже — test loss для paired SGD/SGLD. `delta` — средняя парная разность `SGLD − SGD`, CI — 95% Student-t interval; для всех строк `n=8`.

| Ablation | Значение | SGD mean | SGLD mean | delta [95% CI] |
|---|---:|---:|---:|---:|
| Batch size | 1 | 0.152842 | 0.152994 | +0.000152 [-0.001753, +0.002056] |
| Batch size | 4 | 0.152826 | 0.152985 | +0.000158 [-0.001744, +0.002060] |
| Batch size | 16 | 0.152800 | 0.152958 | +0.000158 [-0.001753, +0.002069] |
| Noise scale | 0 | 0.152798 | 0.152949 | +0.000151 [-0.001763, +0.002065] |
| Noise scale | 0.02 | 0.152783 | 0.152937 | +0.000154 [-0.001764, +0.002072] |
| Noise scale | 0.05 | 0.152800 | 0.152958 | +0.000158 [-0.001753, +0.002069] |
| Noise scale | 0.10 | 0.152953 | 0.153123 | +0.000170 [-0.001707, +0.002046] |
| Outlier fraction | 0 | 0.152508 | 0.152672 | +0.000164 [-0.001723, +0.002050] |
| Outlier fraction | 0.05 | 0.152800 | 0.152958 | +0.000158 [-0.001753, +0.002069] |
| Outlier fraction | 0.10 | 0.153482 | 0.153618 | +0.000136 [-0.001776, +0.002049] |
| Outlier fraction | 0.20 | 0.153127 | 0.153302 | +0.000174 [-0.001677, +0.002026] |
| PR dimension | 8 | 0.004323 | 0.005312 | +0.000989 [+0.000512, +0.001466] |
| PR dimension | 16 | 0.003605 | 0.006800 | +0.003195 [+0.002311, +0.004079] |
| PR dimension | 32 | 0.003965 | 0.008651 | +0.004686 [+0.003910, +0.005463] |
| ReLU depth | 1 | 0.152800 | 0.152958 | +0.000158 [-0.001753, +0.002069] |
| ReLU depth | 2 | 0.287748 | 0.288072 | +0.000323 [-0.000757, +0.001403] |
| ReLU width | 4 | 0.081499 | 0.081858 | +0.000359 [-0.000641, +0.001358] |
| ReLU width | 8 | 0.152800 | 0.152958 | +0.000158 [-0.001753, +0.002069] |
| ReLU width | 16 | 0.183237 | 0.183905 | +0.000667 [-0.000211, +0.001546] |

В этой короткой ablation-сетке все три PR dimension contrasts показывают больший test loss у SGLD, причём интервалы без multiplicity correction не включают ноль. Для остальных приведённых SGD/SGLD comparisons интервалы включают ноль. По ReLU mean test loss ниже для width 4, чем для width 8/16; depth 2 имеет более высокий mean loss, чем depth 1. Это результаты именно 25-step протокола и конкретных manifest settings, не общий рейтинг методов или доказательство эффекта архитектуры. Подробный JSON: [`ablation_report.json`](../ablations/ablation_report.json).

### 5.5 Кривизна вдоль траекторий

Symmetrized finite-difference Hessian оценивался на train loss, на фиксированных 32 train components, в шагах `0, 25, 50, 100, 200, 500`. Всего: 1 728 checkpoints и 3 027 456 component-gradient evaluations. Test split не использовался для выбора точки или построения Hessian.

| Benchmark | Наблюдений | Отрицательная минимальная eigenvalue | Направление: mean alignment на старте → финале |
|---|---:|---:|---:|
| ReLU | 1 296 | 1 296 (100%) | 1.00 → 0.43 |
| Robust phase retrieval | 432 | 1 (0.23%) в исходном baseline наборе | 1.00 → 0.93 |

Для ReLU отрицательная curvature зафиксирована во всех измеренных observations; уменьшение alignment согласуется с поворотом локального минимального направления по траектории. Для PR единственная большая baseline оценка была `-102.62` (SGD relative-isotropic, seed 107, batch 16, шаг 25), поэтому проведена отдельная sensitivity проверка.

В sensitivity-наборе исходная train-подвыборка оставалась отрицательной при всех epsilon, но минимум менялся приблизительно от `-9.81` при `1e-3` до `-1033.61` при `1e-5`. Другая train-подвыборка давала положительную curvature при всех проверенных epsilon; третья была отрицательной лишь при самом большом epsilon. Отрицательные оценки также возникали на отдельных checkpoints только у некоторых подвыборок. Вывод: эта PR curvature оценка **не является устойчивым доказательством saddle geometry** и чувствительна к выборке и конечной разности, что ожидаемо около негладких переходов.

В 72 anisotropic-vs-isotropic curvature contrasts на ReLU ни одно сравнение не осталось значимым после Holm correction. Следовательно, этот эксперимент не показал устойчивого преимущества направленного noise control в измеренном Hessian outcome. См. [`trajectory_curvature_report.json`](../trajectory_curvature/trajectory_curvature_report.json) и [`phase_retrieval_outlier_sensitivity.json`](../trajectory_curvature/phase_retrieval_outlier_sensitivity.json).

## 6. Стоимость, аудит и воспроизводимость

### Учтённая вычислительная стоимость

Стоимость — это component-oracle/gradient evaluations, а не wall-clock время или FLOPs.

| Набор | Train | Diagnostics | Calibration отдельно | Итого |
|---|---:|---:|---:|---:|
| Main, 4 860 конфигураций | 13 458 708 | 172 260 | 0 | 13 630 968 |
| Family-specific, 4 680 конфигураций | 12 164 472 | 137 808 | 0 | 12 302 280 |
| Focused H1–H5, 864 конфигурации | 2 106 000 | 506 580 | 0 | 2 612 580 |
| Ablations, 240 конфигураций | 85 200 | 0 | 0 | 85 200 |
| Key-repeat, 200 runs | 351 608 | 5 104 | 0 | 356 712 |
| Curvature | — | 3 027 456 | — | 3 027 456 |
| PR sensitivity | — | 58 752 | — | 58 752 |
| **Итого исходные серии** |  |  |  | **32 073 948** |

Primary calibration не прибавляется второй раз: validation candidate outcomes повторно агрегируются из main run outputs. Старые pilot runs из `results/runs` не включены в final cost/test audit.

Для exact frozen-source rerun повторены те же 10 404 main, family-specific и focused конфигурации: дополнительные **28 545 828** evaluations. Все расходы вместе — **60 619 776**. Эти reruns — проверка реализации/источника, а не новая независимая статистическая выборка.

### Проверки целостности и повторы

- Повторяемость: 200/200 key-repeat runs завершились; 100/100 повторных пар совпали по metrics и checkpoints. С соответствующими family-grid runs также 0 metric/checkpoint mismatches.
- Frozen-source rerun: 10 404/10 404 конфигурации; ноль mismatch по metric и termination records. Сравнены 61 164 checkpoint-файла, ноль несовпадений массивов.
- Уникальность hashes и совпадение с manifests подтверждены; неполных records, дублирующих config hashes, cost arithmetic errors, budget violations и test-selection violations в соответствующих аудитах не найдено.
- Для main и family grid `component_budget` остановки корректно записаны как termination, а не теряются; cost учитывает train и diagnostics. Calibration данные учтены ровно один раз.
- Run records сохраняют Git SHA, source fingerprint, per-file SHA-256 по source/config, environment, seed, конфигурацию, cost и termination. Старые snapshots не имели полной per-file provenance, но exact rerun совпал по выходам.

Frozen snapshot: Git SHA `bcf6d816d9169f516d82c45195efac2a93eb6c89`, aggregate source fingerprint `d4c659548c750eef653eaa3a19c25106e816127ca8c588ff54b1f91d375ebff8`, worktree отмечен dirty. Записанная среда: Windows 11, Python 3.12.3, NumPy 1.26.4, pandas 2.2.2, pytest 8.2.0, PyYAML 6.0.1. Main-series metadata указывает matplotlib 3.8.4; frozen snapshot оставляет версию matplotlib пустой, поэтому этот конкретный environment field неполон. Подробности: [`source_snapshot.json`](../frozen_rerun/source_snapshot.json), [`rerun_completion_audit.json`](../frozen_rerun/rerun_completion_audit.json), [`key_repeat_report.json`](../reproducibility/key_repeat_report.json).

Полный тестовый набор: **156 passed, 1 skipped**.

## 7. Графики

Да, основной графический набор уже построен: **8 итоговых PNG** на validation-selected settings и 12 seeds. Пять графиков показывают mean metric trajectories с 95% bootstrap CI для шести методов; три показывают parameter trajectories в двумерных задачах. Manifest: [`visualization_manifest.json`](../figures/full_series/visualization_manifest.json).

### Metric trajectories

![Smooth 2D: trajectories по пяти метрикам](../figures/full_series/metrics_smooth_2d_saddle.png)

[Открыть metrics_smooth_2d_saddle.png](../figures/full_series/metrics_smooth_2d_saddle.png)

![Nonsmooth 2D, c=0: trajectories по пяти метрикам](../figures/full_series/metrics_nonsmooth_2d_saddle_c0.png)

[Открыть metrics_nonsmooth_2d_saddle_c0.png](../figures/full_series/metrics_nonsmooth_2d_saddle_c0.png)

![Nonsmooth 2D, c=0.25: trajectories по пяти метрикам](../figures/full_series/metrics_nonsmooth_2d_saddle_c25.png)

[Открыть metrics_nonsmooth_2d_saddle_c25.png](../figures/full_series/metrics_nonsmooth_2d_saddle_c25.png)

![Robust phase retrieval: trajectories по пяти метрикам](../figures/full_series/metrics_robust_phase_retrieval.png)

[Открыть metrics_robust_phase_retrieval.png](../figures/full_series/metrics_robust_phase_retrieval.png)

![Small ReLU: trajectories по пяти метрикам](../figures/full_series/metrics_small_relu.png)

[Открыть metrics_small_relu.png](../figures/full_series/metrics_small_relu.png)

### 2D parameter trajectories

![Smooth 2D: parameter trajectories](../figures/full_series/parameters_smooth_2d_saddle.png)

[Открыть parameters_smooth_2d_saddle.png](../figures/full_series/parameters_smooth_2d_saddle.png)

![Nonsmooth 2D, c=0: parameter trajectories](../figures/full_series/parameters_nonsmooth_2d_saddle_c0.png)

[Открыть parameters_nonsmooth_2d_saddle_c0.png](../figures/full_series/parameters_nonsmooth_2d_saddle_c0.png)

![Nonsmooth 2D, c=0.25: parameter trajectories](../figures/full_series/parameters_nonsmooth_2d_saddle_c25.png)

[Открыть parameters_nonsmooth_2d_saddle_c25.png](../figures/full_series/parameters_nonsmooth_2d_saddle_c25.png)

Есть также отдельный старый [`final_test_loss.png`](../figures/final_test_loss.png). Это не замена финальным trajectory plots и не главный рисунок для статьи. В текущем наборе из восьми фигур **нет отдельной итоговой covariance-spectrum/noise-eigenvalue панели**; в проекте есть noise diagnostics и документация к ним, но их не следует путать с восемью финальными trajectory figures.

## 8. Ограничения и границы переносимости

1. **Только синтетические и небольшие задачи.** PR и ReLU контролируемые benchmarks, а не доказательство поведения на больших реальных моделях или production datasets.
2. **Конечное число seeds и мощность.** Основные/family-specific серии имеют 12 seeds; focused H1/H3/H5 — 18; H2/H4 — 12 новых; ablations — 8. Отсутствие значимости означает неопределённость, а не эквивалентность.
3. **Множественные сравнения.** Holm correction применена в prespecified focused families. Основные 90 paired comparisons и ablation contrasts не следует описывать как globally corrected family of tests.
4. **Выход из saddle ≠ хорошее решение.** Pilot endpoints различают geometry, tangent exit и objective-qualified `good`; productive exit — отдельное, loss-qualified событие. Ни один endpoint автоматически не гарантирует лучшую обобщающую способность.
5. **Trace matching не совпадает с полной covariance matching.** Одинаковый trace не означает одинаковые собственные направления. Основная family-specific сетка isotropic; прямой anisotropic test ограничен одним ReLU benchmark, rank-1 направлением и оценкой при инициализации.
6. **Curvature на негладких задачах численно чувствительна.** PR sensitivity показывает зависимость от train subsample и finite-difference epsilon; локальная отрицательная eigenvalue не должна трактоваться как глобальное или устойчивое доказательство saddle structure.
7. **Калибровка и метрики зависят от конкретного протокола.** Выбранные temperature/rho, шаги и batch sizes применимы к этому benchmark design; перенос на другой масштаб требует новой validation-only калибровки.
8. **Cost — не runtime.** Component evaluations обеспечивают сравнимый accounting, но не заменяют измерение реального времени, памяти или аппаратной загрузки.
9. **Provenance.** Для frozen rerun есть per-file hashes и точная проверка outputs; historical runs до этого имели грязный worktree/неполные per-file snapshots. Frozen rerun подтверждает эквивалентность записанных результатов, но не восстанавливает задним числом отсутствовавшие файлы.

## 9. Допустимые выводы для статьи

Формулировки, соответствующие текущим данным:

- «На проверенных синтетических задачах эффект SGLD зависел от benchmark и noise setting; универсального преимущества по итоговому test loss не обнаружено».
- «В focused сравнениях equal-energy schedule был связан с меньшим test loss на smooth 2D, robust phase retrieval и ReLU после Holm correction, но не на двух nonsmooth 2D профилях».
- «В выбранном 2D pilot сильный SGLD noise дал ранние geometric/tangent exits, тогда как trace-matched слабый шум и SGD в большинстве/всех соответствующих коротких runs не пересекали эти критерии; это пилотное, не обобщаемое доказательство».
- «На измеренных ReLU checkpoints наблюдалась отрицательная train-loss curvature; phase-retrieval curvature result был чувствителен к подвыборке и finite-difference step».
- «В одном rank-1 ReLU anisotropic-control study не обнаружено скорректированного статистического подтверждения отличия от isotropic trace-matched control».

Не следует утверждать, что SGLD всегда быстрее выходит из saddles, что anisotropic noise доказанно лучше/хуже, что отсутствие значимости доказывает равенство методов, или что synthetic results уже переносятся на большие нейросети.

## 10. Источники и вспомогательные отчёты

- [Focused H1–H5 report](../focused_followup/focused_hypothesis_report.md)
- [Seed expansion and curvature report](../seed_expansion/final_seed_expansion_curvature_report.md)
- [Main series summary](../main_series_runs/main_series_summary.json)
- [Family-specific grid summary](../final_series_runs/family_grid_summary.json)
- [Ablation report](../ablations/ablation_report.json)
- [Key-repeat report](../reproducibility/key_repeat_report.json)
- [Calibration accounting audit](../seed_expansion/calibration_accounting_audit.json)
- [Frozen rerun completion audit](../frozen_rerun/rerun_completion_audit.json)
- [Trajectory curvature report](../trajectory_curvature/trajectory_curvature_report.json)
- [Figure manifest](../figures/full_series/visualization_manifest.json)

