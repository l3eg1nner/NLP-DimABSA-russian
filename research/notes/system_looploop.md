# looploop (Yunnan University)

- **Файл:** papers/system_looploop.pdf (SemEval-2026, стр. 1511–1517)
- **Код:** https://github.com/kiss-the-rain/DimABSA2026
- **Track / подзадачи:** Track A, ST1 + ST2 + ST3, только английский (laptop, restaurant)

## TL;DR
Развязка: ST1 решается DeBERTa-v3-large-регрессором (mean pooling, Huber loss, freeze-unfreeze), ST2/ST3 решаются Qwen3-4B-Instruct с QLoRA как генерация. Ключевой «негромкий» приём: span recovery (возврат сгенерированных спанов к точной поверхностной форме в исходном тексте) даёт около +0.10 cF1 на ST2.

## Результаты (test, eng; ранги по лидерборду английского трека на момент сабмита)
| Задача | Laptop | Restaurant | Среднее | Ранг (lap/res) |
|---|---|---|---|---|
| ST1 RMSE | 1.3021 | 1.2048 | 1.2534 | 6 / 5 |
| ST2 cF1 | 0.4799 | 0.5799 | 0.5299 | 16 / 14 |
| ST3 cF1 | 0.2781 | 0.5562 | 0.4171 | 11 / 10 |
Бейзлайны Kimi-K2/Qwen-3 14B: ST1 2.1893/2.1461 и 2.8089/2.6427; ST2 0.4424/0.4920 и 0.3827/0.4483; ST3 0.2795/0.3746 и 0.1529/0.2673. На ST3 laptop 0.2781 чуть ниже Kimi-K2 (0.2795). rus/ukr/tat не использовались.

## Метод
- ST1: DeBERTa-v3-large. Вход `[CLS] Sentence [SEP] Aspect: {aspect} [SEP]`; mean pooling по attention-маске; голова: Dropout 0.2 -> Linear(d -> d/2) -> GELU -> Dropout -> Linear(2); sigmoid и масштаб y = 1 + 8x. Loss: Huber. 20 эпох, batch 16, AdamW (weight decay 0.5), AMP, grad clip 1.0, early stopping patience 3. Freeze-unfreeze: первую эпоху энкодер заморожен (LR головы 1e-4), затем разморожен с LR энкодера 4.5e-6.
- ST2/ST3: Qwen3-4B-Instruct, QLoRA (NF4, double quant), LoRA на q,k,v,o,gate,up,down; r=16, alpha=32, dropout 0.05. ST2: 3 эпохи, batch 2 x accum 4, LR 8e-5; ST3: batch 4, LR 6e-5; warmup 0.03-0.06; greedy decoding. Выход: текстовый формат `[Quadruplet] (Aspect, CATEGORY#ATTRIBUTE, Opinion, VA)`.
- Из SFT выкидываются предложения без валидных кортежей (чтобы модель не училась выдавать пустые множества).
- Валидация: 10% train, GroupShuffleSplit по ID предложений (нет утечки).
- Post-processing: regex-парсинг, span recovery (поиск lowercased сгенерированного спана в lowercased оригинале и подстановка точной формы), clip VA в [1,9], два знака.
- Только официальные данные.

## Абляции (Table 2, «validation set»)
- ST1: полная 1.2534; без MeanPooling ([CLS]) 1.2725 (+0.019); без Huber (MSE) 1.2679 (+0.0145). Приросты малые, один запуск.
- ST2: без span recovery 0.5299 -> 0.4305 (-0.099). ST3: 0.4171 -> 0.3682 (-0.049).
- Замечание (моя оценка): «Full system» в Table 2 совпадает с усреднёнными тест-значениями Table 1 (1.2534, 0.5299, 0.4171), хотя подпись говорит про validation, так что либо ablation на тесте, либо перепутаны подписи.
- Ошибки: ST1 недопредсказывает экстремумы (gold 9.00 -> около 8.50), mean-reversion; ST2/ST3: формат генерации и несовпадение спанов при нескольких похожих кандидатах; ST3: путаница смежных категорий (FOOD#QUALITY vs RESTAURANT#GENERAL), неявные аспекты порождают «правдоподобные, но отсутствующие в тексте» термы.

## Идеи для нас
1. Span recovery (подгонка сгенерированных спанов к исходному тексту) дёшево даёт до +0.1 cF1 в ST2 при строгом exact-match; для русского нужна нормализация морфологии/регистра (интерпретация).
2. Фильтрация предложений без кортежей в SFT и GroupShuffleSplit по ID предложения (чистый dev).
3. Для ST1 их результат (1.25 на eng) лучше YangS (1.28/1.35) и kirito (1.40/1.50); DeBERTa-large + mean pooling + Huber + freeze-unfreeze стоит рассматривать как рецепт ST1-бейзлайна (интерпретация: на русском нужен мультиязычный энкодер, например XLM-R/mDeBERTa).
4. Малая Qwen3-4B + QLoRA даёт конкурентные ST2/ST3 (ранги 10-16 на eng): ориентир по размеру модели для воспроизводимости на одной A100.
