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
- [ ] Прогнать `notebooks/colab.ipynb` в Colab и записать версии
      (`torch.__version__`, `torch.version.cuda`, имя GPU) в `results/env.txt`.
- [ ] Выставить `TORCH_EXTENSIONS_DIR=/content/torch_extensions`, иначе
      `load_inline` будет перекомпилировать ядро при каждом запуске
      (30–60 с на итерацию).

**Готово, когда:** `pytest` зелёный в Colab, GPU виден, снят baseline.

---

## Фаза 1. Квантизация и референсы (1.5–2 ч)

- [x] `memory/quant.py`: symmetric per-row INT8, `scale = max|x| / 127`,
      нулевые строки → коды 0 и `scale = 1.0`, округление nearest-even
      (`torch.round`; в CUDA использовать `__float2int_rn`, чтобы совпадало).
- [x] `MemoryFP32`, `MemoryFP16`, `MemoryINT8` (референс: dequantize + FP32
      matmul) и тесты к ним.
- [ ] Проверить на своих данных: recall@10 INT8 против FP32 ≥ 0.98,
      mean |Δscore| порядка `1e-3`. Если хуже — чинить здесь, не в ядре.

**Готово, когда:** `pytest tests/test_quant.py tests/test_memory.py` зелёный,
recall INT8-референса измерен и записан.

---

## Фаза 2. Бенчмарк до ядер (1 ч)

Порядок принципиален: сначала baseline, потом ядро — иначе непонятно, есть ли
вообще выигрыш.

- [ ] `bench/run_retrieval.py` на сетке `N ∈ {10k, 100k, 500k, 1M}`,
      `D ∈ {128, 256}`, `batch ∈ {1, 64}`, `k = 10`.
- [ ] Снять FP32 / FP16 / INT8-PyTorch, проверить CSV.
- [ ] Отметить точку, где INT8-PyTorch перестаёт проигрывать FP32 по памяти
      и где latency становится интересной (ожидание: < 50k записей ядро
      проигрывает из-за launch overhead).
- [ ] Не забыть: `add()` и `query()` меряются отдельно, `query` — после
      прогрева, медиана по 50 итерациям, CUDA events.

**Готово, когда:** в `results/retrieval.csv` есть baseline-строки, строится
таблица latency vs N.

---

## Фаза 3. CUDA-ядро v1 — INT8 dot product (2–3 ч)

Файлы: `memory/kernels/int8_dot.cu`, `memory/int8_cuda.py`.

1. **Сначала корректность, потом скорость.** Простейший вариант: один warp на
   пару (query, key row), 16-байтные загрузки `int4`, аккумуляция в `int32`,
   `__shfl_down_sync`, один множитель `scales[row]` в конце.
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

---

## Фаза 5. Финальные эксперименты (1–2 ч)

- [ ] Полная сетка для всех вариантов, 3 повтора, медиана.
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

| Чекпоинт | Критерий |
|---|---|
| M1 | Контракт + FP32/FP16/INT8-референс + зелёные тесты |
| M2 | Baseline CSV + таблица latency |
| M3 | CUDA v1 корректен, первые latency |
| M4 | Полная сетка + графики + README/report |
| M5 (target) | Fused top-k v2 |
| M6 (stretch) | FAISS / dp4a / real embeddings |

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
