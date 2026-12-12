# Лабораторная работа 4: гибридный поиск в векторной базе

Цель: собрать гибридный поиск на векторной базе и замерить его качество.

## Задание

1. Разверни векторную базу. Пример — Qdrant (https://qdrant.tech/). Подойдёт локальная установка или Docker.
2. Выбери датасет и создай коллекцию. Пример — FiQA (https://huggingface.co/datasets/mteb/fiqa).
3. Векторизуй документы двумя моделями:
   - семантической, например своей обученной моделью из лабораторной 3;
   - лексической, например BM25 (https://qdrant.tech/documentation/edge/edge-bm25/).
4. Загрузи оба набора векторов в коллекцию.
5. Настрой скорость и качество поиска под свою машину. Сначала возьми параметры по умолчанию.
6. Замерь качество гибридного поиска при альфе от 0 до 1 с шагом 0.1.

Покажи качество в таблице или на графике по альфе. Много запросов на каждую альфу не нужно. Фьюжн можно посчитать вручную, вне базы.

## Что сдать

- схему коллекции и параметры векторов;
- модели векторизации;
- таблицу или график качества по альфе;
- выбранную альфу и причину выбора.

## Решение

Условия эксперимента:
- датасет: `mteb/fiqa`, 57 638 документов, сплиты dev и test, бинарные qrels BEIR.
- семантическая модель: `intfloat/e5-small-v2`, 384 размерности, mean pooling, нормализованные векторы, префиксы `passage: ` и `query: `.
- лексическая модель: BM25 через `fastembed` (`Qdrant/bm25`), IDF считает Qdrant.
- база: Qdrant 1.20.3 в Docker, named vectors `dense` и `sparse`.
- протокол: alpha выбираем на dev, итог считаем на test.

### Схема коллекции

| параметр | значение |
|---|---|
| коллекция | `fiqa_hybrid` |
| `dense` | 384, `Cosine`, HNSW `m=16`, `ef_construct=100` |
| `sparse` | BM25, `modifier=IDF` |
| payload | `doc_id`, на диске |
| точек | 57 638 |

### Векторизация на stud

Корпус и запросы векторизованы на машине stud: GTX 1080 Ti, `torch 2.5.1+cu121`, Python 3.11.

```bash
scp pyproject.toml embed.py stud:~/lab4/
ssh stud "cd ~/lab4 && uv sync --system-certs && .venv/bin/python embed.py"
scp stud:~/lab4/out/\* data/
```

`embed.py` лежит в `src/embed.py`, параметры запуска — в `data/meta.json`.

### Результаты

Подробности в `report.md`. Итог на test:

| вариант | nDCG@10 | MRR@10 | Recall@10 |
|---|---|---|---|
| dense-only, точный поиск | 0.3747 | 0.4426 | 0.4508 |
| BM25-only | 0.2530 | 0.3155 | 0.3082 |
| hybrid, alpha=0.8 | 0.4050 | 0.4805 | 0.4784 |

выбран alpha = 0.8: максимум nDCG@10 на dev и на test.

### Запуск

```bash
cd labs/lab4
uv sync
docker run -d --name lab4-qdrant -p 6333:6333 \
  -v "$PWD/data/qdrant_storage:/qdrant/storage" qdrant/qdrant:v1.20.3
uv run jupyter nbconvert --to notebook --execute --inplace lab4.ipynb
```

Результаты: `report.md`, таблицы в `results/summary.json`, график в `results/alpha_ndcg.png`.
