# RL-интеграция и эксперимент с CUDA-ядром

## Что было реализовано

CUDA-ядро и классы памяти подключены к gradient-free RL-агенту для
`CartPole-v1`. Один и тот же код агента работает с четырьмя backend-вариантами:
`MemoryFP32`, `MemoryFP16`, `MemoryINT8` и `MemoryINT8CUDA`.

Состояние CartPole преобразуется в 128-мерный embedding фиксированным random
Fourier encoder. Для каждого действия используется отдельная episodic memory,
которая хранит embedding состояния и Monte Carlo return. Значение действия —
взвешенное среднее return у `k=10` ближайших соседей. После каждого эпизода
память пересобирается из накопленного буфера, потому что общий метод `add()`
заменяет содержимое памяти, а не дописывает его.

Основные файлы:

- `rl/agent.py` — encoder и episodic RL-агент;
- `bench/run_agent.py` — обучение, evaluation, измерения и CSV;
- `bench/plot_agent.py` — итоговые таблицы и графики;
- `notebooks/rl_cuda_colab.ipynb` — строгий Colab-runner с проверкой CUDA;
- `tests/test_agent.py` — тесты RL-семантики и интеграции памяти.

## Протокол

Основной запуск — контролируемый режим `shared`:

- среда: `CartPole-v1`;
- устройство: Tesla T4, CUDA 13.0, PyTorch 2.14.1+cu130;
- seed: 0, 1 и 2;
- обучение: 500 эпизодов FP32-агента на seed;
- evaluation: 100 новых greedy-эпизодов для каждого backend и seed;
- размер embedding: 128;
- `k=10`, `gamma=0.99`, temperature 0.02;
- максимум 10 000 записей на действие;
- одинаковые замороженные observations и returns передаются всем backend.

Такой режим изолирует влияние формата хранения и поиска: FP32, FP16, INT8 и
INT8 CUDA получают одну и ту же память. Различия не смешиваются с разными
траекториями обучения. Evaluation seeds совпадают между backend, но не
пересекаются с training seeds.

Строгий режим `--strict-cuda` использовался и в smoke-run, и в основном
эксперименте. Все строки `int8_cuda` содержат:

- `actual_variant = int8_cuda`;
- `implementation = MemoryINT8CUDA`;
- `fallback = False`.

Перед экспериментом прошли CUDA-, fused-merge- и RL-тесты. В результатах
сохранены 12 итоговых строк, 1500 обучающих и 1200 оценочных эпизодов.

## Результаты

Награда и throughput ниже — среднее ± стандартное отклонение между тремя
seed-level результатами. Query time — медиана CUDA-event измерений одного
решения агента, то есть последовательных запросов к памяти каждого действия.

| Backend | Средняя награда | Query, мс | Шагов/с | Память, MiB |
|---|---:|---:|---:|---:|
| FP32 | 320.25 ± 51.59 | 0.217 | 1486 ± 41 | 9.842 |
| FP16 | 315.13 ± 45.76 | 0.379 | 1298 ± 17 | 4.959 |
| INT8 PyTorch | 322.95 ± 56.27 | 0.418 | 1320 ± 20 | 2.594 |
| INT8 CUDA | 321.71 ± 55.34 | 0.233 | 1459 ± 30 | 2.594 |

Результаты по seed:

| Seed | FP32 | FP16 | INT8 | INT8 CUDA |
|---:|---:|---:|---:|---:|
| 0 | 367.11 | 355.98 | 379.70 | 376.92 |
| 1 | 264.96 | 265.68 | 267.17 | 266.24 |
| 2 | 328.67 | 323.74 | 321.98 | 321.98 |

## Выводы

1. **Поведение агента сохранилось.** Средняя награда INT8 CUDA равна 321.71
   против 320.25 у FP32: разница +0.46%. Разброс между seed значительно больше
   этой разницы, поэтому результат показывает отсутствие заметной деградации,
   но три seed недостаточны для строгого доказательства статистической
   эквивалентности.

2. **CUDA-ядро ускорило INT8-поиск.** Query time уменьшился с 0.418 мс у
   PyTorch INT8 до 0.233 мс у INT8 CUDA — ускорение **1.79×**. Полный throughput
   вырос с 1320 до 1459 шагов/с, примерно на 10.5%.

3. **INT8 сильно уменьшил память.** INT8 CUDA занимает 2.594 MiB против
   9.842 MiB у FP32: в **3.79× меньше**, или на 73.6%. Идеальное уменьшение
   ключей равно 4×, а общий коэффициент немного ниже из-за scales и FP32 return.

4. **На маленькой RL-памяти FP32 всё ещё немного быстрее.** INT8 CUDA query
   занимает на 7.1% больше времени, чем FP32, а throughput ниже примерно на
   1.8%. Это согласуется с исходной гипотезой проекта: выигрыш CUDA заметнее на
   больших memory, тогда как в CartPole overhead запуска ядра и `torch.topk`
   остаётся существенным.

5. **Fused top-k v2 в этом RL-run не используется.** Агент запрашивает одно
   состояние за раз (`Q=1`), поэтому выполняется v1 CUDA score kernel и
   `torch.topk`. Fused v2 требует batch не меньше восьми и исследуется в
   отдельном retrieval benchmark.

## Что входит в результаты

Папка `results/gpu_shared/` содержит:

- `rl_metrics.csv` — итоговые метрики по backend и seed;
- `rl_rewards.csv` — reward каждого training/evaluation эпизода;
- `rl_config.json` — параметры, версии пакетов и fingerprint исходников;
- `gpu_environment.txt` — полный GPU/CUDA fingerprint;
- `rl_snapshot_fp32_seed*.npz` — замороженная память каждого seed;
- `rl_figures/rl_summary.csv` — агрегированная таблица;
- `rl_figures/*.png` — графики награды, throughput и памяти.

![Кривые награды](../results/gpu_shared/rl_figures/rl_reward_curves.png)

![Награда, throughput и память](../results/gpu_shared/rl_figures/rl_comparison.png)

## Ограничения

- Три seed дают достаточный демонстрационный эксперимент, но не узкий
  доверительный интервал.
- Shared-протокол проверяет влияние backend на замороженной памяти, а не влияние
  квантования на весь процесс обучения. Для второго вопроса runner поддерживает
  `--training-mode independent`.
- `steps_per_s` включает среду, Python, encoder, policy и retrieval; `query_ms`
  измеряет только поиск по памяти для одного решения.
- Этот эксперимент подтверждает RL-интеграцию v1-пути. Производительность
  fused v2 следует оценивать по retrieval benchmark с batched queries.

## Воспроизведение

```bash
export QEM_KERNEL_READY=1
export TORCH_EXTENSIONS_DIR="$PWD/.torch_extensions"
python -m pytest tests/test_cuda.py tests/test_fused_merge.py tests/test_agent.py -q -rs
python bench/run_agent.py --device cuda --strict-cuda --seeds 0 1 2 \
  --memory fp32 fp16 int8 int8_cuda --out-dir results/new_gpu_shared
python bench/plot_agent.py --input-dir results/new_gpu_shared
```

Готовый Colab-сценарий находится в `notebooks/rl_cuda_colab.ipynb`.
