# HW7 · Бенчмарк GGUF на vLLM

Бенчмарк измеряет задержки, пропускную способность и RSS при изменении длины входа, длины ответа и числа одновременных запросов. Инференс идёт на GPU Apple через vLLM Metal и MLX. Для запуска нужны Apple Silicon, macOS 15+ и `uv`. [Поддержка GGUF](https://docs.vllm.ai/projects/vllm-metal/en/stable/gguf/)

## Готовые результаты

В [my-results-4b/](my-results-4b) лежит прогон Qwen3-4B на Apple M4 Pro с пятью повторами на точку, включая бонусный квант Q4_K_M. CSV и метаданные хранятся в Git LFS. Для загрузки файлов после клонирования выполни `git lfs pull`. [Сводка](my-results-4b/summary.csv) · [Условия запуска](my-results-4b/metadata.json)

[Ноутбук](visualize_results.ipynb) по умолчанию открывает этот прогон. Выполни все ячейки, чтобы увидеть таблицы, графики и примеры генерации. Для своего прогона поменяй `RESULTS_DIR` в первой ячейке с кодом.

```bash
uv sync --locked
uv run --locked jupyter lab visualize_results.ipynb
```

## Новый прогон

```bash
uv run --locked hw7 --out results
```

По умолчанию запускается Qwen3-0.6B с тремя повторами на точку. Thinking отключён, температура равна 0. Для каждого запуска укажи новый каталог `--out`. Чтобы повторить конфигурацию готового прогона, используй:

```bash
uv run --locked hw7 --model Qwen/Qwen3-4B --repeats 5 --bonus --out results-4b
```

`--model` принимает имя Qwen3 или ID модели на Hugging Face. Скрипт загружает токенизатор из репозитория модели, а GGUF — из соответствующего репозитория Bartowski.

| Конфигурация | Веса GGUF | KV-кеш |
| --- | --- | --- |
| `weights_q8_0__kv_fp16` | Q8_0 | FP16 |
| `weights_q8_0__kv_q8_0` | Q8_0 | TurboQuant Q8_0 для K и V |
| `weights_q4_k_m__kv_fp16` | Q4_K_M | FP16 · `--bonus` |

| Файл в `--out` | Содержимое |
| --- | --- |
| `summary.csv` | Средние и медианы, p50/p95 задержки при конкурентности, throughput и RSS |
| `prefix_cache.csv` | Холодный и прогретые повторы длинного входа |
| `requests.csv`, `batches.csv` | Замеры отдельных запросов и групп |
| `generations.csv` | Промпт и ответ первого запроса каждой точки в первом повторе |
| `metadata.json` | Модель, веса, версии, железо и параметры запуска |
