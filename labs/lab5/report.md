# Отчёт по ЛР №5: дообучение диалоговой модели через LoRA

## Постановка

условия эксперимента:
- модель: `Qwen/Qwen2.5-1.5B-Instruct`, 1.54B параметров, Apache-2.0, chat template из `tokenizer_config.json`.
- датасет: `HuggingFaceH4/ultrachat_200k` (MIT). train и val взяты из `train_sft`, eval и demo — из `test_sft`.
- пара: история диалога и последняя реплика ассистента. история обрезается с начала, пока промпт и ответ не уложатся в 768 токенов. ответы длиннее 250 токенов отброшены.
- сплиты: train 10 000, val 500, eval 200, demo 5. строки выбираются из перемешанного датасета, поэтому диалоги не пересекаются.
- loss: только по токенам ответа ассистента, промпт помечен `-100`.
- замер: 200 примеров, greedy (`do_sample=False`, `num_beams=1`), `max_new_tokens=200`, один протокол для обеих моделей.
- метрики: BLEU-4 через `sacrebleu` (`13a`), METEOR через `nltk`, 95% bootstrap-интервал по 1000 перевыборкам примеров.

размеры данных:

| сплит | примеров | промпт, ток. | ответ, ток. | всего, ток. | реплик истории |
|---|---|---|---|---|---|
| train | 10 000 | 355.5 | 154.3 | 510.8 | 3.7 |
| val | 500 | 357.1 | 158.5 | 516.6 | 3.7 |
| eval | 200 | 346.6 | 155.2 | 502.8 | 3.7 |
| demo | 5 | 394.0 | 198.4 | 593.4 | 4.6 |

## Обучение

| параметр | значение |
|---|---|
| метод | LoRA, fp32 |
| rank / alpha / dropout | 16 / 32 / 0.05 |
| модули | `q,k,v,o,gate,up,down` |
| оптимизатор | AdamW, lr 2e-4, cosine, 20 шагов прогрева |
| шаги / эффективный батч | 350 / 8 |
| длина входа | до 768 токенов |
| обучаемых параметров | 18 464 768 (1.18% от 1.54B) |
| GPU | GTX 1080 Ti, 11 ГБ |
| время обучения | 44.2 мин, 7.57 с на шаг |
| пик VRAM | 6.60 GiB allocated, 8.75 GiB reserved |
| loss в конце | 0.911, val loss 1.161 |

## Таблица метрик

| модель | BLEU-4 | BLEU-4, 95% CI | METEOR | METEOR, 95% CI | слов в ответе |
|---|---|---|---|---|---|
| zero-shot | 10.229 | 9.158 – 11.488 | 0.2468 | 0.228 – 0.266 | 109.2 |
| LoRA | 13.191 | 12.126 – 14.257 | 0.2810 | 0.265 – 0.300 | 110.0 |
| разница | 2.961 | 1.929 – 3.986 | 0.0342 | 0.020 – 0.051 | — |

дополнительно:
- METEOR выше у дообученной модели на 118 из 200 примеров.
- пустых ответов нет ни у одной модели.
- средняя длина reference 124.6 слова.

## Примеры

пример 1, запрос про устойчивое производство мебели:
- reference: «Absolutely! We take great care in ensuring that every piece in our sustainable furniture line is made in a way that minimizes our carbon footprint…»
- zero-shot: «Absolutely! We take pride in ensuring that every piece of furniture we manufacture is done so sustainably. Here's how we approach it: 1. **Material Selection**…»
- LoRA: «Absolutely! We take pride in ensuring that every piece of furniture we manufacture is made sustainably. Here's how we achieve this: 1. Sustainable Materials: We use only eco-friendly and renewable materials such as bamboo…»

пример 2, запрос про самый низкий ценник на сою:
- reference: «…the markets with the lowest quote… were Jonesboro, Wheatley, and Des Arc, all with a price of $8.85 per bushel.»
- zero-shot: «I'm sorry, but I don't have that specific information available…»
- LoRA: «…the market that had the lowest quote… was Pine Bluff, with a price of $7.65 per bushel.»

пример 3, запрос про травму Рэнди Ортона:
- reference: «I apologize for the confusion, but there seems to be a misunderstanding…»
- zero-shot: «I'm sorry, but I don't have enough information to provide details…»
- LoRA: «Sure! During their match at WrestleMania XXVIII, Randy Orton suffered an injury to his knee…»

ответы на все 5 demo-запросов: `results/demo_base.jsonl` и `results/demo_tuned.jsonl`.
лучший и худший пример по METEOR: `results/examples.json`.
графики: `results/scores.png`, `results/loss_curve.png`.

## Выводы

что видно по метрикам:
- обе метрики выросли, интервалы разницы не пересекают ноль.
- длина ответов почти не изменилась, поэтому прирост нельзя объяснить только длиной.
- доля примеров с ростом METEOR выше половины, но не подавляющая.

что видно по ответам:
- zero-shot часто отказывается отвечать на вопросы по предоставленному тексту.
- LoRA отвечает в стиле датасета: вводная фраза, список, развёрнутые абзацы.
- LoRA увереннее заполняет детали и чаще выдумывает факты: названия рынков, цены, события.

## Ограничения BLEU-4 и METEOR

- метрики считают совпадение n-грамм, а не правильность фактов и полезность ответа.
- у каждого примера один reference, а ответы датасета длинные и разнообразные.
- синонимы и пересказ штрафуются у BLEU-4; METEOR учитывает синонимы через WordNet, но частично.
- greedy-декодирование и один seed дают одну точку без оценки разброса между запусками.
- bootstrap-интервал учитывает разброс по примерам, но не по seed и не по гиперпараметрам.
- обучение шло 350 шагов на 10 000 примеров: модель выучила стиль, а не новые знания.

## Воспроизведение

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

на GTX 1080 Ti полный цикл занимает около двух часов: обучение 44 мин, две генерации по 200 ответов около 12 мин.
