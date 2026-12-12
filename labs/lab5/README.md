# Лабораторная работа 5: дообучение диалоговой модели через LoRA

Цель: научить одну decoder-only LLM отвечать в диалогах. Используй LoRA или QLoRA. Сравни новую модель с исходной.

## Задание

1. Выбери модель на Hugging Face. Предел — 8B параметров. Выбери датасет с парами «история диалога — следующая реплика». Кратко обоснуй оба выбора.
2. Подготовь train, validation и test. Используй chat template. Считай loss только по токенам ответа ассистента.
3. Проверь исходную модель в zero-shot на 3-5 запросах, близких к датасету.
4. Посчитай BLEU-4 и METEOR на 100 и более тестовых примерах. Генерация детерминированная. Prediction и reference — только ответ ассистента.
5. Дообучи модель через LoRA или QLoRA. Укажи гиперпараметры, число обучаемых параметров, время обучения и пиковый VRAM.
6. Проверь новую модель на тех же 3-5 запросах. Сравни ответы с zero-shot.
7. Пересчитай метрики по тому же протоколу, на тех же примерах и с теми же параметрами генерации.
8. Сравни метрики и примеры до и после. Сделай выводы. Назови ограничения BLEU и METEOR для этой задачи.

## Ориентиры по ресурсам

| Ресурс или параметр | Рекомендуемый режим |
| --- | --- |
| Colab T4, около 16 ГБ | 0.5-1.5B с LoRA в FP16 либо 3-7B с QLoRA |
| GPU 24 ГБ | до 3B с LoRA либо 7-8B с QLoRA |
| Длина последовательности | начать с 512-1024 токенов |
| Micro-batch | 1-2 |
| Effective batch | ориентир 8-16 |
| LoRA rank | начать с 8 или 16 |
| Обучение | обычно хватает 100-300 шагов оптимизатора или одной небольшой эпохи |
| Экономия памяти | 4-bit base, gradient checkpointing, 8-bit optimizer |

## Решение

Условия эксперимента:
- датасет: `HuggingFaceH4/ultrachat_200k` (MIT), 207.9k диалогов в `train_sft` и 23.1k в `test_sft`. Пара — история диалога и последняя реплика ассистента.
- модель: `Qwen/Qwen2.5-1.5B-Instruct` (Apache-2.0). 1.54B параметров, готовый chat template, fp32 LoRA укладывается в 11 ГБ.
- метод: LoRA, r=16, alpha=32, все linear-слои, 350 шагов, эффективный батч 8, seq до 768. Loss только по токенам ответа.
- железо: GTX 1080 Ti, 11 ГБ, `torch 2.5.1+cu121`, Python 3.11.

Почему так:
- датасет даёт готовые сплиты и многоходовые диалоги, ответы не нужно собирать вручную.
- 1.5B — верхняя граница для 11 ГБ без 4-bit. QLoRA на Pascal требует старой сборки `bitsandbytes`, поэтому взят fp32 LoRA.
- greedy-декодирование и один лимит `max_new_tokens=200` дают одинаковый протокол для обеих моделей.

Итог на 200 примерах из `test_sft`:

| модель | BLEU-4 | METEOR |
|---|---|---|
| zero-shot | 10.229 | 0.2468 |
| LoRA | 13.191 | 0.2810 |
| разница | +2.961 [1.929, 3.986] | +0.0342 [0.020, 0.051] |

обучение: 18 464 768 обучаемых параметров (1.18%), 44.2 мин, пик VRAM 6.60 GiB allocated и 8.75 GiB reserved.

### Запуск

```bash
cd labs/lab5
uv sync --system-certs
uv run python -m src.data
uv run python -m src.train --steps 350
uv run python -m src.generate --split eval --out results/preds_base.jsonl
uv run python -m src.generate --split eval --adapter artifacts/lora --out results/preds_tuned.jsonl
uv run python -m src.generate --split demo --out results/demo_base.jsonl
uv run python -m src.generate --split demo --adapter artifacts/lora --out results/demo_tuned.jsonl
uv run python -m src.metrics
uv run jupyter nbconvert --to notebook --execute --inplace lab5.ipynb
```

Файлы:
- `src/data.py` — пары «история → ответ», сплиты, `data/meta.json`.
- `src/train.py` — обучение LoRA, лог шагов, время и VRAM.
- `src/generate.py` — greedy-генерация для base и adapter.
- `src/metrics.py` — BLEU-4, METEOR, bootstrap-интервалы.
- `lab5.ipynb` — расчёты и графики, `report.md` — отчёт с выводами.
- `results/` — предсказания, метрики и графики.

