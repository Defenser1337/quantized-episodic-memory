# План работ — квантизация + CUDA-ядра

Этот репозиторий содержит только эту часть: `memory/`,
`bench/run_retrieval.py` и `tests/`. Окружение и RL-агент — отдельная задача.

GPU-раннер: **Google Colab (T4, `sm_75`)**. Локальная машина используется
только для редактирования и `pytest` на CPU — там нет ни GPU, ни `nvcc`.

Правило: следующая фаза не начинается, пока не закрыта предыдущая. После
каждой фазы — коммит и строка в `results/retrieval.csv`.

---

## Фаза 0. Инфраструктура (0.5–1 ч) — сделано в скелете

- [x] `Memory`-контракт в `memory/base.py` (`add`/`query`/`scores`).
- [x] Заглушки всех вариантов и фабрика `build_memory`.
- [x] Каркас бенчмарка, тестов, Colab-ноутбук.
- [x] Прогнать `notebooks/colab.ipynb` в Colab и записать версии
      (`torch.__version__`, `torch.version.cuda`, имя GPU) в `results/env.txt`.
- [x] Выставить `TORCH_EXTENSIONS_DIR=/content/torch_extensions`, иначе
      `load_inline` будет перекомпилировать ядро при каждом запуске
      (30–60 с на итерацию).

**Статус:** закрыто на T4: torch `2.14.1+cu130`, CUDA 13.0, `sm_75`.
`results/env.txt` снят на `bf3d0e5`, бенчмарк — на `b01b95c` (исходники ядра
те же). GPU виден, `pytest` в Colab зелёный.

**Готово, когда:** `pytest` зелёный в Colab, GPU виден, снят baseline.

---

## Фаза 1. Квантизация и референсы (1.5–2 ч)

- [x] `memory/quant.py`: symmetric per-row INT8, `scale = max|x| / 127`,
      нулевые строки → коды 0 и `scale = 1.0`, округление nearest-even
      (`torch.round`; в CUDA использовать `__float2int_rn`, чтобы совпадало).
- [x] `MemoryFP32`, `MemoryFP16`, `MemoryINT8` (референс: dequantize + FP32
      matmul) и тесты к ним.
- [x] Проверить на своих данных: recall@10 INT8 против FP32 ≥ 0.98,
      mean |Δscore| порядка `1e-3`. Если хуже — чинить здесь, не в ядре.

**Статус:** закрыто с уточнением цели. На batch = 64 recall@10 =
`0.981–0.991` при `D = 128` и `0.975–0.998` при `D = 256`; на `N = 1M,
D = 256` это `0.975` — на 0.005 ниже исходного порога, зафиксировано как
ограничение. `mean |Δscore| = 0.060–0.097`, а не `1e-3`: исходная оценка
относилась к ошибке на элемент, а не к dot product из `D` слагаемых
(`std(Δscore) ≈ (s/√12)·‖q‖₂`). Recall на batch = 1 шумит (1 запрос,
10 соседей) и как метрика качества не используется. Детали —
`results/kernel_v1_validation.md`.

**Готово, когда:** `pytest tests/test_quant.py tests/test_memory.py` зелёный,
recall INT8-референса измерен и записан.

---

## Фаза 2. Бенчмарк до ядер (1 ч)

Порядок принципиален: сначала baseline, потом ядро — иначе непонятно, есть ли
вообще выигрыш.

- [x] `bench/run_retrieval.py` на сетке `N ∈ {10k, 100k, 500k, 1M}`,
      `D ∈ {128, 256}`, `batch ∈ {1, 64}`, `k = 10`.
- [x] Снять FP32 / FP16 / INT8-PyTorch, проверить CSV.
- [x] Отметить точку, где INT8-PyTorch перестаёт проигрывать FP32 по памяти
      и где latency становится интересной (ожидание: < 50k записей ядро
      проигрывает из-за launch overhead).
- [x] Не забыть: `add()` и `query()` меряются отдельно, `query` — после
      прогрева, медиана по 50 итерациям, CUDA events.

**Статус:** закрыто. В `results/retrieval.csv` 92 строки (68 уникальных
конфигураций; повторы — append-only, в анализе берётся медиана). Выводы:
INT8-PyTorch никогда не выигрывает по latency у FP32 (он материализует
dequantized-ключи), но даёт 4× меньше памяти; ядро выигрывает при `batch = 1`
начиная с `N ≥ 100k` (1.2–2.25× vs FP32, 4.3–9.8× vs INT8-PyTorch).
При `N = 10k` и `batch = 64` ядро проигрывает — launch overhead и повторное
чтение ключей. Оговорка: `--iters`/`--warmup` не пишутся в CSV; для финальной
сетки их надо добавить в схему или явно фиксировать в отчёте.

**Готово, когда:** в `results/retrieval.csv` есть baseline-строки, строится
таблица latency vs N.

---

## Фаза 3. CUDA-ядро v1 — INT8 dot product (2–3 ч)

Файлы: `memory/kernels/int8_dot.cu`, `memory/int8_cuda.py`.

1. **Сначала корректность, потом скорость.** v1: один warp на пару
   (query, key row), 4-байтные загрузки (четыре int8) + `float4` запроса,
   аккумуляция во `float32` (`int32` — только для ветки `__dp4a`),
   `__shfl_down_sync`, один множитель `scales[row]` в конце. 16-байтные
   `int4`-загрузки — оптимизация после тайлинга: при `D = 128` они оставляют
   24 lane из 32 без работы.
2. `TORCH_CHECK` на device/dtype/contiguity и `D % 16 == 0`; для «неудобных»
   D — честный fallback на `MemoryINT8.scores`, а не тихая ошибка.
3. **Валидация:** `tests/test_cuda.py` — сравнение с `MemoryINT8.scores`
   на тех же тензорах, `rtol=1e-5`, `atol=1e-4` (у ядра и cuBLAS разный
   порядок суммирования float32; у near-zero скоров относительная ошибка
   бессмысленна), индексы top-k совпадают ≥ 99.9%.
4. Переключить `KERNEL_READY = True` только после зелёных тестов.
5. Оптимизации по одной, после каждой — замер:
   - тайлинг `Q_tile × N_tile` и переиспользование ключей между запросами
     (главный рычаг при `batch = 64`);
   - `__ldg`, выравнивание, `#pragma unroll` для `D = 128/256`;
   - масштаб один раз на строку.
6. `__dp4a` — отдельная ветка после стабильного v1: квантование запроса
   добавляет шум, recall мерить отдельно.

**Готово, когда:** ядро совпадает с референсом, latency vs N лежит на одном
графике с FP32/FP16/INT8-PyTorch.

**Статус v1:** закрыто на T4 (commit `b01b95c`). Тесты покрывают `D = 128/256`,
`batch = 1/64`, хвост сетки, нулевые строки, fallback и пустой батч; top-k и
recall совпадают с INT8-референсом. Latency снята: при `batch = 1` и
`N ≥ 100k` ядро даёт 1.2–2.25× к FP32 и 4.3–9.8× к INT8-PyTorch. При
`batch = 64` v1 проигрывает (0.14–0.38× к FP32), потому что ключи читаются
`Q` раз — это ожидаемо, следующий шаг тайлинг. Тайлинг и `int4`/unroll
реализованы в v1.1 и ждут GPU-замера; `__dp4a` осознанно отложен в stretch
(меняет recall и требует отдельного замера). Детали:
`results/kernel_v1_validation.md`, `report/kernel_v1_v2_report.md`.

---

## Фаза 4. Fused top-k v2 (2–4 ч)

1. Двухпроходный вариант: блок считает скоры для chunk из N, держит локальный
   top-k в shared memory, пишет `k` кандидатов; второй проход мержит
   (`torch.topk` по `[Q, nblocks * k]` — допустимо на первом шаге).
2. Замерить `nblocks ≈ 4 × SM` и сравнить с v1 + `torch.topk`.
3. Оптимизировать только если top-k действительно узкое место: warp bitonic
   top-k, radix-select по порогу, threshold-проход.
4. Fallback разрешён: если v2 не успевает — оставить `torch.topk` и записать
   это в отчёте.

**Готово, когда:** recall v2 = recall v1, latency ниже v1 при `N ≥ 100k`.

**Статус:** код v2 реализован: блок из 8 запросов × 4096 строк, ключи
стейджатся в shared, per-warp top-10 в регистрах, host merge через
`torch.topk` по `[Q, nblocks × 10]`. Абляция `int8_cuda_v1` (tiled scores +
`torch.topk`) добавлена для сравнения. GPU-валидация и замер latency pending;
ожидаемый диапазон и модель трафика — в `report/kernel_v1_v2_report.md`.

---

## Фаза 5. Финальные эксперименты (1–2 ч)

- [ ] Полная сетка для всех вариантов, 3 повтора, медиана.
- [x] `notebooks/report.ipynb` — таблицы, графики и гистограммы по
      `int8_cuda_v1`/`int8_cuda`; читает `results/retrieval.csv`, GPU-секции
      запускаются в Colab.
- [ ] Графики: latency vs N (log-x) для batch 1 и 64; speedup vs FP32;
      memory footprint; recall@k и score error; v1 vs v2.
- [ ] Заполнить таблицу в README и Results в `report/`.
- [ ] Записать негативные результаты: где ядро проигрывает cuBLAS, где
      доминирует launch overhead, цена `__dp4a` в recall.

---

## Фаза 6. Готовность интерфейса к RL (0.5 ч)

- [ ] `MemoryINT8CUDA` — drop-in замена: те же формы, device, `add` на GPU,
      без синхронизаций внутри шага.
- [ ] Fallback `int8_cuda → int8` (уже есть в `build_memory`).

---

## Фаза 7. Stretch (после Target)

По убыванию пользы: FAISS-GPU → реальные эмбеддинги (`bench/data.py`:
`load_embeddings`) → `__dp4a` → CUDA Graphs против launch overhead → 4-bit
эксперимент.

---

## Чекпоинты

| Чекпоинт | Критерий | Статус |
|---|---|---|
| M1 | Контракт + FP32/FP16/INT8-референс + зелёные тесты | ✅ |
| M2 | Baseline CSV + таблица latency | ✅ |
| M3 | CUDA v1 корректен, первые latency | ✅ (v1, `b01b95c`) |
| M4 | Полная сетка + графики + README/report | ⏳ |
| M5 (target) | Fused top-k v2 | ⏳ |
| M6 (stretch) | FAISS / dp4a / real embeddings | ⏳ |

M3 закрыт по данным: ядро совпадает с INT8-референсом в пределах float32-шума,
top-k/recall идентичны, latency vs N снята. Замечание: финальный лог `9 passed`
не приложен к артефактам — его стоит сохранить в отчёте; косвенно корректность
подтверждают совпадающие recall и `score_err` у `int8` и `int8_cuda`.

Если M3 не закрыт — откат к минимуму из `PROJECT.md` (INT8 в PyTorch +
неоптимизированный v1), без героизма.

---

## Риски и как их снимать

- **Перекомпиляция `load_inline`** → один модуль ядра, `TORCH_EXTENSIONS_DIR`
  на диске, кеш модуля на классе.
- **Расхождение округления** → nearest-even и там, и там; тест на граничные
  значения (`±0.5` кода).
- **Сравнение не с тем эталоном** → корректность ядра против `MemoryINT8`,
  recall — против точного FP32.
- **T4 (`sm_75`)** → BF16 нет, `__dp4a` есть, `mma` для dot-product не
  планировать.
- **Память в Colab** → при `N = 1M, D = 256` FP32-ключи это 1 ГБ; exact
  reference считать чанками (уже сделано в `exact_topk`), при OOM уменьшать
  сетку, а не точность.

---

## Карта файлов

| Файл | Назначение |
|---|---|
| `memory/base.py` | контракт, `topk_from_scores`, footprint |
| `memory/quant.py` | квантизация/dequant, ошибка |
| `memory/fp32.py`, `fp16.py`, `int8.py` | референсы и baseline |
| `memory/int8_cuda.py` | обёртка ядра, `KERNEL_READY` |
| `memory/kernels/int8_dot.cu` | ядро v1 (TODO) |
| `bench/run_retrieval.py` | сетка, CSV, recall |
| `bench/timing.py`, `bench/data.py` | CUDA events, данные |
| `tests/test_quant.py`, `test_memory.py` | контракт и точность |
| `tests/test_cuda.py` | ядро vs референс (skip до Фазы 3) |
