# YNU-ABSA (Yunnan University)
- Файл: papers/system_YNU-ABSA.pdf (стр. 1100-1105) / код: не указан / Track A, все ST1-3 (ST2/ST3 только английский)
## TL;DR
- ST1: энкодер (xlm-roberta-base / языковые BERT) + aspect-conditioned cross-attention + attention pooling, Huber + PCC + rank-loss, сигмоид-масштаб 1+8*sigma(z), 3 seed ансамбль.
- ST2/ST3: Qwen2.5-3B-Instruct + LoRA, генерация JSON-триплетов/квадруплетов, parsing-repair и VA-калибровка по "прототипу" opinion-термина.
## Результаты
- ST1: RMSE приведён только для двух конфигураций (см. абляции): jpn-hotel 0.7554 (лучший у них), eng-laptop 1.4198 (xlm-r base). Остальные значения только на графике (Figure 2), в тексте нет. rus/ukr/tat: цифры не указаны; авторы отмечают, что в low-resource языках ошибка остаётся высокой. Ранги не указаны.
- ST2 eng (test): laptop cF1 0.4952 (cP 0.5372, cR 0.4594), restaurant cF1 0.5240 (cP 0.5531, cR 0.4978), среднее 0.5096.
- ST3 eng restaurant: cF1 0.5183 (cP 0.5489, cR 0.4909).
- Dev ST2 eng-rest: extractive baseline cF1 0.5877 -> generative+LoRA 0.7253 (cP 0.5621->0.7235, cR 0.6158->0.7271; FP 160->87). Замечание: dev-выборка маленькая (около 400 gold), цифры dev сильно выше test (0.52): вероятно, разные наборы/утечка не исключена (интерпретация).
## Метод
- ST1: отдельная модель на каждую пару язык-домен; split 90/10; lr 3e-5, batch 32, max len 512, эпохи зависят от домена (значения не указаны), 3 seed (42/43/44) усредняются.
- Препроцессинг ST1: поиск первого вхождения аспекта, индикация "нет выравнивания"; лёгкая аугментация очень коротких предложений (добавление совместимых контекстных шаблонов, сохраняющих полярность; конкретные шаблоны не приведены).
- Архитектура: маски аспекта и предложения; masked mean по токенам аспекта = query для multi-head cross-attention над токенами предложения; learnable attention pooling; concat -> MLP -> logits; y = 1 + 8*sigma(z).
- Loss ST1: L = Huber - lambda*PCC(v,a) + mu*L_rank(arousal); значения lambda, mu не указаны.
- ST2/3: Qwen2.5-3B-Instruct, LoRA, lr 1e-4, 1.5 эпохи, grad accum 4, cosine, FP16; loss только по токенам ответа; строгий JSON-парсинг + tolerant fallback; недостающие поля = NULL; текстовые поля должны быть точной подстрокой источника иначе NULL; dedup.
- Калибровка VA: для opinion o прототип = медиана VA из train; VA' = g(VA, Proto(o), x) с учётом отрицаний и degree adverbs (точная формула g не приведена; прирост абляцией не измерен).
## Абляции
- ST1 (jpn-hotel): Mean Pooling 0.8054 -> Attention Pooling 0.7748 -> + Cross-Attn 0.7554 RMSE (PCC_V 0.8564 -> 0.8710 -> 0.9010; PCC_A 0.6033 -> 0.6599 -> 0.6807). Монотонный рост.
- Бэкбон: eng-laptop xlm-r-base 1.4198 vs mBERT 1.4603; jpn-hotel bert-base-japanese-wwm 0.7554 vs xlm-r-base 1.0064 (языковая модель намного лучше мультиязычной, -0.25).
- ST2: generative+LoRA сильно лучше extractive baseline (dev, см. выше). Абляции калибровки/repair отдельно нет.
- Ошибки: PCC_A ниже PCC_V везде; в ST2/3 ошибки неверного спаривания aspect-opinion.
## Идеи для нас
- Для rus использовать языковой/сильный бэкбон (в статье на jpn выигрыш языковой модели над xlm-r-base 0.25 RMSE; для русского аналог - ruRoBERTa/ruBERT, интерпретация).
- Aspect-conditioned cross-attention + attention pooling поверх энкодера дёшев: -0.05 RMSE против mean pooling в их абляции.
- Для ST2/ST3: LoRA-генерация малой LLM (3B) + JSON-repair + требование "подстрока исходного текста" - практичный рецепт; калибровка VA по медиане opinion-прототипа из train (интерпретация: стоит проверить на dev).
