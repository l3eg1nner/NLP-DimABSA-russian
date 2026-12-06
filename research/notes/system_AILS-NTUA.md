# AILS-NTUA (NTUA, Греция) — SemEval-2026 Task 3, Track A (все 3 подзадачи)

- **Файл:** papers/system_AILS-NTUA.pdf
- **Тип:** system
- **Ссылка / код:** "AILS-NTUA at SemEval-2026 Task 3: Efficient Dimensional Aspect-Based Sentiment Analysis" (Gazetas, Filandrianos, Lymperaiou, Tzouveli, Voulodimos, Stamou), Proc. SemEval-2026, pp. 1212–1227. Код: `stavgaz/Semeval2026-Efficient-DimABSA` (в статье дан только такой идентификатор, полный URL не указан; предположительно GitHub — моя интерпретация). Официальный репозиторий задачи: DimABSA/DimABSA2026. Обзорная статья датасета: arXiv:2601.23022.

## TL;DR
- ST1 (DimASR): per-language/per-domain энкодеры (DeBERTa/RoBERTa/RuBERT/XLM-R base) + attention pooling + 2 линейные головы, лосс = MSE + CCC + VA-guided triplet loss.
- ST2/ST3: LoRA instruction-tuning Llama 3.1 8B (eng), Qwen 2.5 7B (zho), Qwen 2.5 14B (jpn/rus/ukr/tat); вывод — JSON со списком структур, Valence/Arousal отдельными числовыми ключами (генерация чисел текстом).
- Акцент статьи на эффективности (<=14B, одна A100, 4-bit + LoRA), сравнение идёт с baseline-ами и с таблицей из dataset-paper; места в лидерборде в статье НЕ указаны.
- По их утверждению, на ASTE/ASQP <=14B модели сопоставимы или лучше крупных SFT-LLM из dataset-paper (кроме tat-rest и jpn-hotel), на ASR энкодеры бьют baseline-ы почти везде.
- Перевод на английский (translate+train) ухудшил качество; fine-tuning 32B/72B не дал стабильного выигрыша над 14B.

## Результаты в соревновании
Места/ранги в статье не приведены ("не указано"). Ниже официальные test-результаты авторов (Таблицы 2–4). ASR: RMSE_VA (меньше лучше), ASTE/ASQP: cF1 (больше лучше).

| Подзадача | Язык/домен | Dev | Test |
|---|---|---|---|
| ASR | eng-laptop | 1.0166 | 1.4401 |
| ASR | eng-rest | 0.9208 | 1.3933 |
| ASR | zho-finance | 0.5438 | 0.5425 |
| ASR | zho-laptop | 0.7443 | 0.7457 |
| ASR | zho-rest | 0.8007 | 1.0023 |
| ASR | **rus-rest** | 1.3808 | **1.7236** |
| ASR | **tat-rest** | 1.9234 | **2.1144** |
| ASR | **ukr-rest** | 1.3692 | **1.6724** |
| ASR | jpn-finance | 0.9881 | 0.9635 |
| ASR | jpn-hotel | 0.9844 | 0.7484 |
| ASTE | eng-laptop / eng-rest | 0.5962 / 0.7668 | 0.5311 / 0.6518 |
| ASTE | zho-laptop / zho-rest | 0.4193 / 0.5916 | 0.4646 / 0.5042 |
| ASTE | jpn-hotel | 0.4879 | 0.5021 |
| ASTE | **rus-rest** | 0.4766 | **0.4988** |
| ASTE | **ukr-rest** | 0.4958 | **0.4725** |
| ASTE | **tat-rest** | 0.4272 | **0.3874** |
| ASQP | eng-laptop / eng-rest | 0.3556 / 0.7560 | 0.2694 / 0.5988 |
| ASQP | zho-laptop / zho-rest | 0.3662 / 0.5665 | 0.3703 / 0.4544 |
| ASQP | jpn-hotel | 0.4218 | 0.3747 |
| ASQP | **rus-rest** | 0.4774 | **0.4369** |
| ASQP | **ukr-rest** | 0.4941 | **0.4154** |
| ASQP | **tat-rest** | 0.4033 | **0.3306** |

PCC (ASR test, rus-rest): PCC_V 0.7865, PCC_A 0.5075; ukr-rest 0.8189 / 0.5358; tat-rest 0.5831 / 0.3104. Валентность стабильно предсказывается лучше арousal (PCC_V > PCC_A везде).

### Сравнение на rus/ukr/tat с таблицей dataset-paper (Table 7 статьи; test, колонки: GPT-5 mini 0/1-shot, Kimi K2 Thinking 0/1-shot, SFT: Qwen3 14B, Mistral 3 14B, Llama 3.3 70B, GPT-OSS 120B)
- **rus-rest ASR (RMSE):** AILS 1.7236; Kimi 1-shot 1.7768, Kimi 0-shot 2.0630, Qwen3-14B SFT 2.1528, Llama-70B 2.5089, **GPT-OSS 120B 1.4775** (лучше AILS).
- **rus-rest ASTE:** AILS 0.4988; Llama 3.3 70B 0.4590, GPT-OSS 0.4262, Qwen3-14B 0.3341, Kimi 1-shot 0.4242. **ASQP:** AILS 0.4369; Llama 70B 0.4118, GPT-OSS 0.3683, Kimi 1-shot 0.2963, Qwen3-14B 0.1682.
- **ukr-rest ASR:** AILS 1.6724; Kimi 1-shot 1.7805, GPT-OSS 1.5166 (лучше). ASTE 0.4725 vs Llama-70B 0.4517; ASQP 0.4154 vs Llama-70B 0.4070.
- **tat-rest ASR:** AILS 2.1144; Kimi 1-shot 1.9380 и GPT-OSS 1.7153 лучше; Qwen3-14B SFT 2.6367. ASTE 0.3874 < Llama-70B 0.4101; ASQP 0.3306 < Llama-70B 0.3702.
- Baseline Qwen3 14B SFT (официальный baseline): rus ASTE 0.3341, ASQP 0.1682 — AILS ощутимо выше.
- Важно: Table 7 в статье — это результаты dataset-paper (Lee et al., 2026), а не других участников; сравнения с другими командами в статье нет.

## Метод
**ST1 DimASR (регрессия):**
- Вход: `Aspect: a. Sentence: x.` одной последовательностью; датасет «разворачивается» в пары Review/Aspect, на инференсе предсказания группируются обратно по отзыву. Max seq len 128.
- Энкодеры (по одному на язык, отдельная модель на каждый домен): eng — `yangheng/deberta-v3-base-absa-v1.1`; jpn — `ku-nlp/deberta-v3-base-japanese`; zho — `hfl/chinese-roberta-wwm-ext`; **rus — `DeepPavlov/rubert-base-cased`**; ukr и tat — `FacebookAI/xlm-roberta-base`. Все base-размера.
- Голова: attention pooling по токенам (s_t = w^T h_t, softmax с маской паддинга, z = sum alpha_t h_t) и две линейные головы для V и A (т.е. настоящая регрессия, не генерация).
- Лосс: L = (1−β)·L_base + β·L_tri; L_base = γ·MSE + (1−γ)(1−CCC); CCC = λv·CCC_v + λa·CCC_a (по минибатчу); L_tri — hinge triplet loss (margin m) по pooled-представлениям z, триплеты (anchor, positive, negative) выбираются по расстоянию в gold VA (позитивы близки по VA, негативы далеки). Идея: представления аспектов с близкими VA должны быть ближе.
- Метки нормируются в [0,1] на обучении, на инференсе масштабируются обратно и клипуются.
- Гиперпараметры: γ=0.3, λv=0.3, λa=0.7, β=0.05 (0.95/0.05), AdamW, lr 2e-5, batch 16, dropout 0.3, warmup 10% (пошаговый линейный) + ReduceLROnPlateau по RMSE_VA на валидации (factor 0.5, patience 2), до 30 эпох, early stopping patience 5. Значение margin m и параметры сэмплинга триплетов — не указано.

**ST2/ST3 (ASTE/ASQP) — структурированная генерация:**
- Единый пайплайн: LLM генерирует JSON-список структур за один проход. ASQP: промпт содержит список допустимых категорий домена; ASTE: без категорий.
- VA в JSON разделены на ключи `Valence`, `Arousal` (float, 2 знака); gold "V#A" конвертируется в floats. На инференсе JSON парсится, VA клипуется в [1.00, 9.00] и конвертируется обратно в формат V#A. Greedy decoding.
- Промпты на языке данных (eng/zho/jpn/rus/ukr/tat), через нативный chat template модели; правила: Aspect и Opinion — точные подстроки текста (без нормализации), Opinion полный с отрицаниями/модификаторами, Category только из списка, VA в 1.00–9.00; для партиций с NULL (eng-rest/laptop, zho-rest, jpn-hotel) — отдельные инструкции, отговаривающие модель выдавать NULL как лёгкий выход (использовать NULL только если span реально отсутствует). Для eng-laptop дополнительно "Aspect MUST include descriptive adjectives". Полные тексты промптов — в Table 14 приложения F (есть русский и татарский).
- Модели (Instruct): Llama 3.1 8B (eng), Qwen 2.5 7B (zho), Qwen 2.5 14B (jpn, rus, ukr, tat). 14B выбран для низкоресурсных языков, чтобы компенсировать слабую мультиязычность.
- LoRA: r=16, alpha=32, dropout 0.2, target — q,k,v,o,gate,up,down proj; база в 4-bit (QLoRA-стиль), bf16, 1 эпоха, per-device batch 2 x grad accum 4 = 8, lr 2e-4, weight decay 1e-4, warmup 0.03, linear scheduler, paged_adamw_32bit, max seq len 2048, max grad norm 0.3. Отдельный адаптер на каждую пару язык/домен.
- Данные: только официальные train-сплиты (внешние данные/синтетика не упоминаются). Ансамблей, self-consistency, retrieval — нет. Перевод — только как эксперимент (см. ниже).

## Абляции и что дало прирост
Строгих абляций компонентов ASR-модели (MSE/CCC/triplet, выбор бэкбона) в статье НЕТ — вклад triplet loss, CCC, attention pooling числами не измерен ("не указано"). Имеющиеся эксперименты:

1. **Zero-/few-shot vs fine-tuning (Qwen 2.5 14B Instruct, Dev, cF1; few-shot = 3 случайных демо из train, greedy):**
   - ASTE: rus 0.33 -> 0.37 (FT dev 0.4766); ukr 0.33 -> 0.35 (FT 0.4958); tat 0.15 -> 0.16 (FT 0.4272); jpn 0.17 -> 0.19; eng-rest 0.53 -> 0.59 (FT 0.7668); eng-laptop 0.48 -> 0.59 (FT 0.5962, почти догоняет); zho-rest 0.37 -> 0.43; zho-laptop 0.23 -> 0.27.
   - ASQP: rus 0.25 -> 0.30 (FT 0.4774); ukr 0.24 -> 0.25 (FT 0.4941); tat 0.07 -> 0.15 (FT 0.4033); jpn 0.06 -> 0.11; eng-rest 0.42 -> 0.51; eng-laptop 0.22 -> 0.32; zho-rest 0.23 -> 0.31; zho-laptop 0.14 -> 0.18.
   - Вывод авторов: few-shot > zero-shot везде, но существенно хуже fine-tuning; лучше работает для высокоресурсных языков.
2. **Масштабирование LLM (ASQP, Dev cF1, тот же рецепт LoRA, один прогон, без тюнинга гиперпараметров):** Llama 3.1 70B eng-laptop 0.3373 / eng-rest 0.7441 (vs 8B: 0.3556 / 0.7560); Qwen 2.5 32B / 72B: zho-laptop 0.3119 / 0.3675, zho-rest 0.5220 / 0.5508 (vs 7B: 0.3662 / 0.5665); jpn-hotel 0.3044 / 0.3414 (vs 14B 0.4218); **rus-rest 0.3714 / 0.4332 (vs 14B 0.4774)**; ukr 0.3610 / 0.4328 (vs 0.4941); tat 0.2812 / 0.3467 (vs 0.4033). Большие модели НЕ дали стабильного улучшения, на низкоресурсных хуже.
3. **Перевод (ASQP, Dev cF1, Llama 3.1 8B, Table 5):** train+dev переводились на английский Qwen 2.5 14B, Llama 3.1 8B дообучалась на переведённом train, предсказания переводились обратно Qwen 2.5 14B. Translate+Train vs ENG-модель (обученная на eng-rest, применённая к переведённым dev): zho 0.36 vs 0.26; **rus 0.31 vs 0.31**; ukr 0.24 vs 0.25; tat 0.20 vs 0.22. Обе схемы хуже обучения на оригинальном языке (rus FT на оригинале dev 0.4774 с Qwen 14B). Причины по авторам: шум перевода (idiom shift, span drift, перефразирование при обратном маппинге ломает exact-match).
4. **Категории в промпте:** для zho-laptop модель без упоминания категорий в промпте работала лучше (числа не приведены).
5. **Проблема NULL:** eng-laptop train почти наполовину NULL-аннотации; авторы считают, что это смещает модель к NULL и объясняет большой разрыв eng-rest (ASTE test 0.6518) vs eng-laptop (0.5311). Спец. инструкции против NULL введены для борьбы с этим (эффект отдельно не измерен).

## Вычислительная стоимость
- Одна NVIDIA A100 (объём памяти не указан). Время обучения/инференса не указано.
- ASR: base-энкодеры (~110–280M параметров, моя оценка), 30 эпох с early stopping — легко воспроизводится за часы.
- ASTE/ASQP: 4-bit QLoRA, 1 эпоха на каждый (язык, домен); 7–14B воспроизводимо на 1xA100 (по заявлению авторов, главный акцент — "reduced training and inference requirements"). 32B/72B тоже пробовали на этом же железе.
- Много чекпоинтов: отдельная модель на каждую пару язык/домен (авторы указывают как ограничение).

## Слабые места / ограничения / анализ ошибок
- Авторы: отдельные модели на каждый язык/домен — нет кросс-доменного/кросс-языкового переноса; exact-match в cF1 жёстко штрафует перефразированные spans и форматные ошибки генерации; нестабильность в низкоресурсных условиях (малые dev-сплиты, сдвиги распределения); один GPU, нет широких sweep-ов и экспериментов с большими бэкбонами; большие модели запускались по одному разу.
- Arousal хуже предсказывается, чем valence (PCC_A 0.31–0.71 vs PCC_V 0.52–0.94). Tat — самый слабый (RMSE 2.11, PCC_V 0.58): мало данных и слабое предобучение XLM-R base.
- Разрывы dev-test объяснены PSI-анализом (длина отзыва, число кортежей на отзыв, распределение категорий); размеры dev и test сильно различаются. eng-laptop: сдвиг категорий train->dev/test.
- Падение с ASTE на ASQP объяснено добавлением категорий.
- Мои наблюдения (интерпретация): на ASR для rus/ukr/tat они проигрывают GPT-OSS 120B SFT из dataset-paper (rus 1.7236 vs 1.4775), т.е. рецепт base-энкодер слабее крупного LLM именно на этих языках; rubert-base-cased и xlm-roberta-base — довольно слабые бэкбоны, нет ансамблей и нет мультитаска.

## Идеи для нас
(Интерпретации, не утверждения авторов.)
- **Базовая линия для rus-rest, которую надо побить:** test ASR RMSE 1.7236, ASTE cF1 0.4988, ASQP cF1 0.4369 (Qwen 2.5 14B + LoRA). Для сравнения, в dataset-paper GPT-OSS 120B SFT даёт ASR 1.4775, Llama-70B ASQP 0.4118 — т.е. цель по ASR заметно ниже их 1.72.
- ASR: заменить rubert-base-cased / xlm-roberta-base на более сильный энкодер (xlm-roberta-large, mdeberta-v3, ruRoBERTa-large / ruBERT-large) или на LoRA-регрессию поверх 7–14B LLM (регрессионная голова на decoder); добавить мультиязычное/мультидоменное совместное обучение (rus+ukr+eng, в т.ч. данные тат. через XLM-R); ансамбль нескольких seed/бэкбонов; их рецепт слабо проабсорбирован абляциями, поэтому стоит самим измерить вклад CCC (особенно λa=0.7 для arousal) и triplet loss (β=0.05).
- Позаимствовать: лосс MSE+CCC с повышенным весом на arousal (CCC λa=0.7), clip в [1,9], нормировку в [0,1], attention pooling, формат "Aspect: a. Sentence: x.".
- ASTE/ASQP: рецепт QLoRA на Qwen 2.5 14B + JSON с раздельными Valence/Arousal дёшев и уже даёт сильные числа; возможные улучшения: 1 эпоха — мало, попробовать 2–3 эпохи; использовать VA-регрессор из ST1 (энкодер) для перекалибровки VA, сгенерированных LLM; constrained decoding / JSON-grammar; ансамбль/majority-vote по нескольким сэмплам; Qwen3-14B/Qwen3-8B и другие более новые модели (в статье Qwen3-14B — только baseline из dataset-paper, SFT-результат у них слабый, но, вероятно, из-за другого рецепта).
- Не тратить время на: перевод на английский (ухудшает), модели 32B/72B с тем же рецептом (не лучше 14B, а на rus/ukr/tat хуже), few-shot без дообучения.
- Единый мультиязычный адаптер вместо отдельного на домен/язык (авторы сами указывают отсутствие переноса как ограничение) — возможность выиграть на малых tat/ukr.
- Анализ разрыва ukr/rus/tat: dev результаты заметно выше test (rus ASQP 0.4774 -> 0.4369), на локальной валидации стоит учитывать сдвиг распределения (PSI).
