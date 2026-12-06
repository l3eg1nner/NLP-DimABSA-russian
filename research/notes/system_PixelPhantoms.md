# Pixel Phantoms (SSN College / Loyola-ICAM, India)
- Файл: research/papers/system_PixelPhantoms.pdf (SemEval-2026 Task 3, стр. 803–810) / код: не указан в тексте / Track A и B, только ST1 (VA-регрессия); 7 языков, 15 комбинаций язык-домен (в т.ч. swa/deu/pcm в Track B)

## TL;DR
- Для каждого языка свой энкодер (rubert-base-cased для rus, bert-base-japanese-v3, bert-base-chinese, deberta-v3-base для eng; xlm-roberta-base для tat/ukr), общая голова: CLS+mean pooling, аспект-промпт, лосс 0.7 MSE + 0.3 MAE.
- Результаты средние (ранги 12–24 в Track A); контролируемых абляций нет — только описание 4 версий модели. Модели базового размера, обучались в Colab.

## Результаты (RMSE, test; Track A)
- rus-rest: 1.7686 (ранг 19/23), бейзлайн Kimi-K2 1.7768.
- tat-rest: 2.0729 (14/21) — хуже бейзлайна Kimi-K2 1.9380 (единственный проигрыш LLM-бейзлайну в Track A).
- ukr-rest: 1.5937 (12/20), Kimi-K2 1.7805.
- eng-lap 1.4190 (19/33), eng-rest 1.3656 (24/37); jpn-fin 1.0242, jpn-hotel 0.7297 (13/21); zho-fin 0.7259, zho-lap 0.7438, zho-rest 0.9823.
- Track B: deu-politics 1.5509 (8/12), eng-env 2.0893 (хуже Mistral-3 14B 1.6430), pcm 1.7878, swa 2.2700, zho-env 0.7364. Все 15 сабмитов лучше mBERT-бейзлайна.

## Метод
- Вход: `Aspect: {aspect} [SEP] {text}` (для jpn: `{аспект на японском} [SEP] {text}`); V1 использовал пару tokenizer(text, aspect) — «менее эффективно» (цифр нет).
- Голова: concat[CLS, mean-pool] -> Dropout 0.2 -> Linear(2H->512)+GELU -> Linear(512->2) -> sigmoid * scale + shift; scale/shift обучаемые, init 8.0 и 1.0.
- Лосс: 0.7 MSE + 0.3 MAE (дало «более стабильное обучение», цифр нет); в V3 пробовали Huber(delta=1).
- V4 (финал): AdamW, wd 0.01, FP16, clip 1.0, early stopping patience 3, batch 4 (jpn/rus/zho/tat/ukr — batch 8, lr 2e-5, 10 эпох; eng/deu — lr 1e-5, 12 эпох), max len 256. Без градиентной аккумуляции.
- Данные: отброшены записи с Aspect == "NULL"; проверка формата VA (0–9) для tat и pcm (встречались несоответствия формата).
- Выбор чекпоинта и early stopping — по train RMSE, без валидационной выборки (авторы признают это слабым местом).

## Абляции: что помогло / не помогло
- Строгих абляций нет. V1 (deberta-v3-small, CLS, MSE, без dropout) -> V4 меняет сразу много факторов; числовых сравнений версий не приведено.
- Утверждение: языковые энкодеры лучше общего мультиязычного, но прямого сравнения на одном языке с xlm-r нет, для tat/ukr использован только xlm-r. Для rus rubert выигрыш у Kimi-бейзлайна ничтожен (1.7686 vs 1.7768).
- V2: patience=1 «возможно привёл к недообучению» (без цифр).
- Негатив: xlm-roberta-base провалился на tat (2.0729 > 1.9380 у zero-shot LLM); не пробовали перенос с турецкого/русского из-за нехватки времени.

## Идеи для нас
- Наблюдение (факт): fine-tuned base-энкодеры (rubert/xlm-r) на rus/tat около уровня zero-shot Kimi-K2; результат слабый, как референс для «что не делать» — отбор по train RMSE и отсутствие валидации.
- Интерпретация: для tat нужен другой подход (LLM/LoRA, перенос с tur/rus/ukr, большая модель), xlm-r base недостаточно.
- Мелочи, которые можно взять: обучаемые scale/shift на выходе сигмоиды, CLS+mean pooling; проверка формата VA в tat-данных.
