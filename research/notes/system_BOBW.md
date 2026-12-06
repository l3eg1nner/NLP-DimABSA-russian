# BOBW (Best Of Both Worlds, ITU Copenhagen)
- Файл: research/papers/system_BOBW.pdf (SemEval-2026, стр. 1385–1390). Ссылка на код: не указана. Track A, только ST3 (DimASQP), только eng (restaurant, laptop). Статья соответствует ожидаемой.

## TL;DR
- Пайплайн из небольших BERT-энкодеров (по одному на подзадачу), связанных cross-attention слоями; сравнение с self-attention-аналогом.
- Cross-attention даёт лишь маргинальный выигрыш; ошибки каскадно накапливаются; размер модели почти не влияет на итоговый cF1.

## Результаты
- Тест (ST3, cF1): restaurant 0.53 (BERT-Medium-CA, это же официальная посылка), laptop 0.26 (BERT-Large-cased).
- Restaurant: Medium-CA 0.53 (P 0.62 / R 0.46); Medium-SA 0.51; Large-cased 0.52; бейзлайны Kimi K2 0.37, Qwen-3 14B 0.28.
- Laptop: Medium-CA 0.23; Medium-SA 0.25; Snowflake Arctic 0.15; Large-cased 0.26; Kimi K2 0.28; Qwen-3 14B 0.15.
- rus/ukr/tat/zho/jpn: не указано. Оценка на официальном dev как «тесте» (train делился 0.75/0.25).

## Метод
- 4 стадии: (1) aspect и opinion — BIO-теггинг + CRF, два энкодера с cross-attention; (2) бинарная валидация пар aspect-opinion (один энкодер, вход: предложение [SEP] aspect [SEP] opinion; обучался 1 эпоху); (3) категория — два энкодера с cross-attention; (4) VA-регрессия — два энкодера с cross-attention, вход: предложение + aspect + opinion + предсказанная категория.
- Энкодеры: BERT-medium (prajjwal1), BERT-large-cased, Snowflake Arctic Embed (только laptop).
- Cross-attention: энкодер B использует скрытые состояния A как K/V, свои как Q; слои после 3 и 7 (medium/arctic), после 8, 14, 23 (large). Для SA-бейзлайна добавлены self-attention слои для равного числа параметров. Loss = сумма лоссов двух моделей.
- LR 5e-5 (medium), 1e-5 (large); 3 эпохи на пару. Без дополнительного претрейна.

## Абляции: что помогло / не помогло
- Cross-attention vs self-attention: restaurant 0.53 vs 0.51 (плюс), laptop 0.23 vs 0.25 (минус); различия маргинальны. На время обучения не влияет.
- Размер: DeBERTa-v3 Large вместо BERT-tiny для aspect/opinion поднял precision 0.65 -> 0.84, но на итоговый cF1 пайплайна практически не повлиял (error propagation).
- Бинарная валидация пар — главное бутылочное горлышко; смена модели, гиперпараметров и соотношения neg/pos не снижала FP/FN.
- Категория: первая часть ~0.80 accuracy, вторая (laptop) падает до 0.50; веса классов/лосса не помогли.
- Snowflake Arctic (retrieval-энкодер) заметно хуже BERT на laptop (0.15).
- VA-регрессия «простая»: качественно хорошо, даже при сарказме; численный MSE/RMSE для VA не приведён.

## Идеи для нас
- Негативный результат: чисто пайплайновая схема с BERT даёт слабый cF1 (laptop 0.26) — для ST3 лучше совместная генерация/joint-модель, а не каскад (авторы сами предлагают joint-предсказание; интерпретация: подтверждает выбор seq2seq/LLM).
- Основная потеря — извлечение пар и категорий, а не VA; VA можно считать «лёгкой» частью (интерпретация).
- Cross-attention между энкодерами пробовать не стоит: выигрыш в пределах шума.
