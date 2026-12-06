# HUS@NLP-VNU — Dual-Stream Syntax-Aware GCN (ST1) + DPO (ST2/ST3)

- **Файл:** papers/system_HUS-NLP-VNU.pdf (11 страниц, включая приложения; содержимое соответствует ожидаемой статье)
- **Тип:** system
- **Ссылка / код:** статья: "HUS@NLP-VNU at SemEval-2026 Task 3: Dual-Stream Syntax-Aware Modeling and Direct Preference Optimization for Dimensional ABSA" (An Cao-Hai, Lam Hoang-Thiet, Toan Le-Ngoc, Linh Ha-My; VNU University of Science, Hanoi). Код: https://github.com/hiimhoanglam/HUS-NLP-VNU-at-SemEval-2026-Task-3-DSSA-GCN-and-DPO (URL взят из гиперссылки PDF; в тексте статьи только "GitHub repository").

## TL;DR
- ST1 (DimASR, и Track B DimStance): XLM-RoBERTa-large (shared backbone), два входа (контекст+аспект и отдельно аспект), residual bilinear attention ("Context-Aware Anchor"), 1–4-слойный GCN по spaCy-дереву зависимостей, две линейные головы (V и A) — обычная регрессия. 1-е место zho-fin (0.484), top-5 в 9 доменах.
- rus-rest: RMSE 1.308 (3-е место), ukr-rest 1.354 (3-е), tat-rest 1.82 (6-е).
- ST2/ST3: Llama 3.1 8B Instruct + LoRA, SFT затем DPO на искусственных negative-парах (эвристические пертурбации gold-данных). Только English Laptop/Restaurant; прирост DPO над SFT маргинальный (авторы называют это "negative finding"), основной вклад даёт фильтрация NULL-таргетов.
- Главный вывод авторов: явный синтаксис (GCN) даёт небольшой, но стабильный выигрыш для регрессии; сильнее всего на zho, на русском эффект нестабилен (лучше всего 1-слойный GCN).

## Результаты в соревновании
Subtask 1, Track A (RMSE, меньше лучше; Table 1):

| Язык-домен | RMSE | Место |
|---|---|---|
| eng-lap | 1.411 | 16 |
| eng-rest | 1.275 | 12 |
| jpn-fin | 0.830 | 5 |
| jpn-hot | 0.639 | 5 |
| **rus-rest** | **1.308** | **3** |
| **tat-rest** | **1.82** | **6** |
| **ukr-rest** | **1.354** | **3** |
| zho-fin | 0.484 | 1 |
| zho-lap | 0.666 | 3 |
| zho-rest | 0.960 | 5 |

(Разметка колонок jpn-fin/jpn-hot — моя расшифровка по порядку заголовка таблицы, в извлечённом тексте колонки читаются неоднозначно.)

Subtask 1, Track B (DimStance, RMSE): deu-pol 1.4108 (3), eng-env 1.6899 (9), pcm-pol 1.4269 (7), swa-pol 1.8713 (2), zho-env 0.5826 (3).

Subtask 2 (DimASTE, cF1, English): Laptop 0.5304 (ранг 11), Restaurant 0.6391 (ранг 7).
Subtask 3 (DimASQP, cF1, English): Laptop 0.2587 (ранг 12), Restaurant 0.5871 (ранг 7).
Постконкурсные результаты (zho, Table 9; "гипотетические" ранги): DimASTE zho-res 0.5116 (9/17), zho-lap 0.4685 (10/17); DimASQP zho-res 0.4494 (11/15), zho-lap 0.3910 (7/15).
rus/ukr/tat для ST2/ST3 не участвовали (только eng-lap/rest, постфактум zho).

## Метод
**ST1 (DimASR / DimStance):**
- Backbone: FacebookAI/xlm-roberta-large (encoder, ~560M — размер в статье не указан), shared для обоих потоков. Полное дообучение (full FT), не LoRA.
- Формулировка: регрессия. Два входа: Context Stream = `{w_i} [SEP] {a_j}` и изолированный Aspect Stream = `{a_j}`; получаем H_ctx и H_asp.
- Context-Aware Anchor: якорь a = Mean(H_asp) + γ·Mean(H_ctx); вес токена e_i = h_i^T W_bi a, α = Softmax(e); H~_ctx = H_ctx + Dropout(H_ctx ⊙ α) (residual bilinear attention).
- Deep Syntax-Guided GCN: spaCy-парсинг, взвешенная матрица смежности A_ij = w_type · exp(−λ·dist(i,j)) (тип зависимости + расстояние по кратчайшему пути). N-слойный GCN (Kipf & Welling), post-norm residual: H^(l) = LayerNorm(H^(l−1) + β^(l)·G^(l)), β — обучаемый масштаб слоя (против oversmoothing).
- Fusion: конкатенация семантических и графовых представлений, aspect-weighted pooling (переиспользуются α из семантической фильтрации), две отдельные линейные головы для Valence и Arousal.
- Парсеры (Table 6): spaCy en_core_web_sm (eng, pcm), zh_core_web_sm, ja_core_news_sm, **ru_core_news_sm**, **uk_core_news_sm**, de_core_news_sm; для низкоресурсных (swa, **tat**) — xx_sent_ud_sm (универсальный, без полноценного синтаксиса). Веса рёбер: negation = 2.0; adjectival/clausal complements = 1.6; остальные = 1.0.
- Гиперпараметры Track A: AdamW, max length 128, dropout 0.2, weight decay 0.05, 15 эпох, batch 25, LR backbone 1e-5, LR головы 5e-4 (decoupled LR), initialization scale 0.5. Глубина GCN в Table 6 напечатана как "14 layers" (артефакт извлечения текста, скорее всего диапазон 1–4; в ablation — 1–4 слоя; по тексту "двухслойный GCN" для итоговой системы Track A). Обучение отдельно на каждый датасет (по подписи Table 2 бейзлайны "trained independently on each dataset"; для собственной модели явно не сказано).
- Track B: pretrain-from-scratch (только Track B данные) и finetune из лучшей Track A модели (5 эпох, batch 20, LR backbone 5e-6, head 1e-4, init scale 0.1) — transfer из Track A лучше.
- Внешние данные/перевод/ансамбли/аугментации для ST1: не указаны. Пост-обработка/калибровка: не указана.

**ST2/ST3 (DimASTE, DimASQP):**
- Llama 3.1 8B Instruct (decoder LLM), LoRA на всех линейных слоях, r=64, α=64. Структурированная генерация кортежей текстом (формат с VA вида "3.75#6.25").
- Пайплайн: SFT (2 эпохи, batch 8, LR 2e-4) → DPO (1 эпоха, batch 8, β=0.1), SFT-модель — reference. Инференс: temperature 0.1, max length 600.
- Preference-пары: chosen = gold, rejected = пертурбированный gold (1:1, seed 36): (1) span boundary — 50% укоротить/удлинить aspect/opinion; (2) VA — инверсия (±4.0, напр. 2.0#7.0 → 7.0#2.0) либо шум в [−1.5, 1.5]; (3) категория (только ASQP) — 50% замена ENTITY/ATTRIBUTE. Без LLM-генерации негативов.
- Для официальной оценки использовали 5 rejected на 1 chosen — это ухудшило результат против 1:1 (авторская гипотеза: переобучение/запоминание chosen).
- Препроцессинг: восстановили регистр (обучающий набор был lower-cased, тест — нет); удалили сэмплы с NULL-таргетами. Статистика (Table 7): Laptop 4,076 → 2,284 сэмплов (labels 5,773 → 3,277); Restaurant 2,284 → 1,448 (labels 3,659 → 2,430).
- Для zho постфактум: пертурбации на уровне символов вместо слов.

## Абляции и что дало прирост
**ST1 — Table 2 (RMSE; AVG по 10 доменам; в скобках rus-rest / ukr-rest / tat-rest):**
- Baselines: Qwen3-14B (QLoRA, из таск-пейпера) AVG 2.19 (rus 2.15 / tat 2.64 / ukr 2.21); Kimi K2 one-shot AVG 1.87 (rus 1.78 / tat 1.94 / ukr 1.78). Т.е. энкодер XLM-R-large с GCN сильно лучше LLM-бейзлайнов (1.08 vs 1.87).
- Semantic stream: Ctx Only AVG 1.14 (rus 1.44 / tat 1.95 / ukr 1.46); Asp Only AVG 1.10 (rus 1.38 / tat 1.83 / ukr 1.40).
- Semantic Only (dual-input без GCN): AVG 1.17 (rus 1.55 / tat 2.03 / ukr 1.57) — наивное объединение контекста и аспекта хуже, чем Asp Only (шум).
- Тип рёбер графа (3-слойный GCN): GCN+Dep+Dist 1.13 (rus 1.45); GCN+Dep 1.13 (rus 1.44); GCN+Dist 1.13 (rus 1.44) — различия пренебрежимо малы.
- Глубина GCN (AVG / rus / tat / ukr): 1 слой 1.11 / 1.31 / 1.88 / 1.33; **2 слоя 1.08** / 1.35 / 1.79 / 1.36; 3 слоя 1.12 / 1.47 / 1.94 / 1.50; 4 слоя 1.15 / 1.54 / 2.04 / 1.56. Лучший средний — 2 слоя; Δ(Semantic Only → 2-layer GCN) = 1.17 → 1.08 (−0.09 AVG). Для rus/ukr лучше всего 1 слой (rus 1.31, ukr 1.33), глубже — монотонно хуже (oversmoothing/шум парсера). Официальный rus-rest 1.308 ≈ результату 1-слойной конфигурации (моё наблюдение, в статье не сказано).
- Синтаксис помогает неравномерно: на zho-fin Semantic Only 0.52 → 0.48 (3-layer), на eng-lap/rest выигрыш мал или отрицателен в 2-layer (1.38/1.34 vs Asp Only 1.35/1.28).
- Track B (Table 3): mBERT AVG 1.641; Mistral-3 14B (QLoRA) 1.602; pretrain GCN 1.43–1.48; finetune из Track A: 2 слоя 1.413 (лучшее AVG). Перенос из Track A дал Δ ≈ −0.02 (1.432 → 1.413 для 2 слоёв) по AVG; на eng-env Mistral 1.643 лучше GCN (1.69–1.77).

**ST2/ST3 — Table 4 (cF1, среднее по 5 seed, std < 0.015):**
- Baselines: Qwen3-14B ASQP lap/res 0.153/0.267, ASTE 0.383/0.448; Kimi-K2 Thinking ASQP 0.280/0.375, ASTE 0.442/0.492; BERT S2S ASQP 0.223/0.413, ASTE 0.412/0.528.
- SFT only: ASQP 0.296/0.590, ASTE 0.492/0.643. SFT+DPO: ASQP 0.302/0.594, ASTE 0.521/0.650. Δ(DPO) = +0.006/+0.004 (ASQP), +0.029/+0.007 (ASTE) — маргинально.
- Фильтрация NULL: без неё ASQP 0.229/0.553 (Δ −0.073/−0.041 к полной системе), ASTE 0.4914/0.6209 — самый важный компонент.
- Пертурбации по полям (ASQP lap/res): w/o Aspect 0.306/0.601; w/o Opinion 0.293/0.567; w/o Category 0.301/0.604; w/o VA 0.258/0.5485 (ASQP-Res −0.045; ASTE-Res 0.6477). Т.е. VA-пертурбация нужна, остальные дают лишь колебания (даже слегка выше полной системы на некоторых колонках — статья говорит о "minor fluctuations").
- Количество rejected: 5 на 1 chosen хуже, чем 1:1 (числа не приведены; видно из разницы Table 4 и Table 5: ASQP-Lap 0.302 → 0.2587 официально).
- Error analysis (Fig. 5/6): DPO слегка снижает галлюцинации и ошибки границ против SFT, но "modest margin". Без NULL-фильтра много галлюцинаций aspect/opinion и неверных категорий.

**Что не сработало / не дало заметного:** DPO против SFT (маргинально); пертурбации aspect/opinion/category; 5 негативов на пример; глубокий GCN (3–4 слоя) на rus/ukr/tat; transfer-подход на английском стансе; дополнительные типы рёбер (dep vs dist).

## Вычислительная стоимость
- Железо и время обучения/инференса: не указаны (в благодарностях — только "training resources" университета).
- Оценка (моя интерпретация): XLM-R-large + маленький GCN, max len 128, 15 эпох, batch 25 — это часы или меньше на одной A100; per-dataset обучение, легко воспроизводится. Llama 3.1 8B + LoRA (SFT 2 эпохи + DPO 1 эпоха) также реалистичен на 1×A100.

## Слабые места / ограничения / анализ ошибок
- Зависимость от внешних dependency-парсеров: ошибки парсера, плохо работает для низкоресурсных языков (для tat/swa — универсальная xx_sent_ud_sm модель; tat-rest 1.82, 6-е место, худший среди rus/ukr/tat).
- Error analysis по длине предложения (MSD): на английском для предложений >25 токенов систематический bias — Valence завышается (до +0.327), Arousal занижается (до −0.511); на китайском MSD в пределах ±0.08. Вывод авторов: эффективность GCN зависит от грамматики языка и качества парсера на длинных предложениях.
- На английском (eng-lap 16-е, eng-rest 12-е) результаты слабые — GCN не помогает.
- Track B: на eng-env уступает Mistral-3 14B (нужны знания о мире).
- DPO: rule-based пертурбации не покрывают естественную вариативность; прирост малый; ST2/ST3 только англ. (и zho постфактум), на офиц. лидерборде ранги 7–12.
- Рейтинг/размеры лидеров не приведены.

## Идеи для нас
(Всё ниже — моя интерпретация, не утверждения авторов.)
- ST1 rus-rest: уже XLM-R-large + регрессия даёт RMSE 1.308 (3-е место), что близко к лидерам; LLM-бейзлайны (Qwen3-14B 2.15, Kimi K2 1.78 на rus) далеко хуже. Значит, энкодерная регрессионная голова на large-модели — сильная и дешёвая база; для "меньшей модели с метрикой лидеров" стоит протестировать и меньшие энкодеры (XLM-R-base, mdeberta, rubert) с тем же рецептом.
- Дешёвый рецепт для воспроизведения: decoupled LR (backbone 1e-5, head 5e-4), две головы V/A, aspect-only поток + context-пара, residual attention. Абляции показывают, что Asp Only (1.38 на rus) уже лучше Ctx Only (1.44) и Semantic Only (1.55) — наивная склейка контекста вредит; стоит проверить, нужен ли вообще GCN на русском (выигрыш GCN на rus: 1.55 → 1.31 при 1 слое, но Asp Only 1.38 уже близко).
- Для русского использовать мелкий GCN (1 слой), ru_core_news_sm заменить на более сильный парсер (например ru_core_news_lg/ trf или Stanza/UDPipe) — потенциальный выигрыш за счёт качества разбора (гипотеза).
- Комбинировать с идеями других команд: ансамбль нескольких seed + разные backbone, ensembling GCN-регрессора с LLM-признаками; шум между запусками на одном датасете сопоставим с разницей конфигураций (разница 1-/2-/3-layer на rus 0.04–0.16), поэтому нужен multi-seed.
- Для ST2/ST3: главный практичный урок — чистка данных (удаление NULL-таргетов, восстановление регистра) даёт больше, чем DPO (+0.04…0.07 против +0.004…0.03). Проверить, как NULL-цели устроены в русских/украинских/татарских данных. DPO с эвристическими негативами — дёшево, но малоэффективно; VA-пертурбации стоит оставить, если делать preference-тюнинг.
- Для tat: универсальный парсер почти не помогает (tat-rest 1.82); для tat лучше попробовать transfer с rus/ukr/другого тюркского или чисто семантическую модель без GCN (Semantic Only на tat 2.03, Asp Only 1.83 — всё же GCN 2-layer 1.79 лучше).
