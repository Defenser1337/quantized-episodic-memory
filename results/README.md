# Results

Benchmark outputs live here.

- `retrieval.csv` — appended by `bench/run_retrieval.py`, one row per
  `(variant, N, D, batch)` combination.
- Plots (`*.png`) are generated locally and are git-ignored; regenerate them
  from the CSV.
- `gpu_shared/` — основной RL-эксперимент на Tesla T4: настоящий
  `MemoryINT8CUDA`, 3 seed, CSV, графики, snapshots, конфигурация и описание
  GPU-окружения. Fallback отсутствует.
- `cpu_reference/` — локальный референсный запуск; запрос `int8_cuda` там явно
  записан как fallback на PyTorch INT8 и не является измерением CUDA-ядра.
- В каждой папке `rl_metrics.csv` содержит итоговые метрики,
  `rl_rewards.csv` — значения по эпизодам, `rl_config.json` — конфигурацию и
  fingerprint исходников, `rl_snapshot_*.npz` — замороженную память агента,
  `rl_figures/` — таблицу и графики.
- Графики можно пересобрать командой
  `python bench/plot_agent.py --input-dir results/gpu_shared`.
- Русский отчёт: `../report/rl_gpu_report_ru.md`.
- `../docs/RL_EXPERIMENTS.md` — method, timing boundaries and GPU commands.
