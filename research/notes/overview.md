# SemEval-2026 Task 3: DimABSA — обзор соревнования (task overview)

- **Файл:** papers/task_overview.pdf (arXiv:2604.07066v1, 8 Apr 2026; 25 стр. вместе с приложениями A–F)
- **Тип:** overview
- **Авторы:** Liang-Chih Yu, Jonas Becker, Lung-Hao Lee (equal contribution), …, Natalia Loukachevitch, Alexander Panchenko, Ilseyar Alimova, …, Saif M. Mohammad
- **Ссылка / код:** https://github.com/DimABSA/DimABSA2026 (данные, стартер-кит, официальный скрипт оценки). Датасет-статьи: DimABSA — Lee et al. 2026b (arXiv:2601.23022), DimStance — Becker et al. 2026 (arXiv:2601.21483). Детали реализации бейзлайнов — в датасет-статьях, не в обзоре.

> Как читался текст: pdftotext в системе нет, текст извлечён через PyMuPDF; колонки таблиц лидербордов (Tables 9–11) восстановлены по x-координатам слов, поэтому привязка «число → датасет» надёжная. Цифры для рисунков 3–8 взяты из подписей столбцов.

## TL;DR

- DimABSA заменяет категориальную полярность в ABSA на непрерывные **valence/arousal (VA) от 1 до 9**. Track A (DimABSA): 3 подзадачи — ST1 регрессия VA по заданным аспектам (RMSE), ST2 триплеты (A, O, VA), ST3 квадруплеты (A, C, O, VA). Для ST2–3 используется новая метрика **cF1**. Track B (DimStance): только ST1 на стансах.
- 6 языков в Track A: eng, jpn, rus, tat, ukr, zho. **tat и ukr — машинный перевод rus (Yandex Translate) с ручной правкой**, поэтому размеры сплитов у rus/tat/ukr совпадают.
- Больше 400 участников, 112 финальных сабмитов, 42 system papers (Track A: 39 команд, 84 сабмита).
- На **rus-rest и ukr-rest во всех трёх подзадачах, а также на tat-rest ST1 первое место у PAI**: Qwen3-32B + LoRA и калибровка распределения VA через Sinkhorn. На tat-rest ST2 первый nchellwig (self-consistency), на ST3 — Takoyaki (Gemini 3.0 Pro + retrieval-ICL + ансамбль).
- Доминируют трансформеры (91% систем Track A) и LLM (44%; из них Qwen у 62%). Самый частый способ дообучения — full FT, затем PEFT. Самый трудный язык — tat (максимальный RMSE, минимальный cF1).

## 1. Постановка задачи (Track A)

### Элементы
- **Aspect Term (A):** слово или фраза, обозначающие цель мнения (service, screen, profit).
- **Aspect Category (C):** заранее заданная метка Entity#Attribute (FOOD#QUALITY, SERVICE#GENERAL). Полный список — в Appendix A (ниже).
- **Opinion Term (O):** слово или фраза с сентиментом, связанные с конкретным аспектом. **Модификаторы входят в opinion term** (very good, extremely bad, a little slow).
- **VA:** пара вещественных чисел, каждое в диапазоне [1, 9]. 1 — крайне негативная валентность или низкое возбуждение, 9 — крайне позитивная валентность или высокое возбуждение, 5 — нейтральная валентность или среднее возбуждение. Итоговая метка — среднее оценок 5 аннотаторов.

### Подзадачи и форматы (Appendix B)
| Подзадача | Вход | Выход | Тип предсказания | Метрика | Пример |
|---|---|---|---|---|---|
| ST1 DimASR | текст + аспект(ы) | `V#A` для каждого аспекта | регрессия | RMSE | "The food was excellent" → `8.00#8.12` |
| ST2 DimASTE | текст | множество `(A, O, V#A)` | экстракция + регрессия | cF1 | "Service at the bar was a little slow" → `(Service, a little slow, 4.10#4.30)` |
| ST3 DimASQP | текст | множество `(A, C, O, V#A)` | экстракция + классификация + регрессия | cF1 | "Their sodas are usually expired and flat" → `(sodas, DRINKS#QUALITY, usually expired, 1.90#7.20)`, `(sodas, DRINKS#QUALITY, flat, 2.40#6.80)` |

- В примерах VA записывается с двумя знаками после запятой через `#`.
- ST1 обобщает ASC до регрессии VA, ST2 — ASTE (Peng et al. 2020), ST3 — ASQP (Cai et al. 2021; Zhang et al. 2021).
- Finance-датасеты (jpn-fin, zho-fin) есть только в ST1. Домены rest, lap и hot участвуют во всех трёх подзадачах.
- **Train общий для всех подзадач** (аннотированы полные квадруплеты). **Dev/test раздельные:** отдельный набор для ST1, где аспекты даются на входе, и общий набор для ST2 и ST3.
- **Неявные (NULL) аспекты и мнения:** в обзоре не описаны. Как они кодируются и как матчатся — **не указано** (нужно смотреть датасет-статью и скрипт оценки на GitHub).

### Категории аспектов (Appendix A)
- **Restaurant** (rus/tat/ukr/eng/zho-rest). Entity: RESTAURANT, FOOD, DRINKS, AMBIENCE, SERVICE, LOCATION. Attribute: GENERAL, PRICES, QUALITY, STYLE_OPTIONS, MISCELLANEOUS.
- **Laptop.** Entity: LAPTOP, DISPLAY, KEYBOARD, MOUSE, MOTHERBOARD, CPU, FANS_COOLING, PORTS, MEMORY, POWER_SUPPLY, OPTICAL_DRIVES, BATTERY, GRAPHICS, HARD_DISK, MULTIMEDIA_DEVICES, HARDWARE, SOFTWARE, OS, WARRANTY, SHIPPING, SUPPORT, COMPANY (22). Attribute: GENERAL, PRICE, QUALITY, DESIGN_FEATURES, OPERATION_PERFORMANCE, USABILITY, PORTABILITY, CONNECTIVITY, MISCELLANEOUS (9).
- **Hotel.** Entity: HOTEL, ROOMS, FACILITIES, ROOM_AMENITIES, SERVICE, LOCATION, FOOD_DRINKS. Attribute: GENERAL, PRICE, COMFORT, CLEANLINESS, QUALITY, DESIGN_FEATURES, STYLE_OPTIONS, MISCELLANEOUS.

### Track B (кратко)
По тексту и цели (target) нужно предсказать VA, формулировка как в ST1. Языки и домены: eng-env, deu-pol, zho-env, pcm-pol, swa-pol.

## 2. Метрики (точные определения)

### ST1: RMSE (формула 1)

$$\mathrm{RMSE}_{VA}=\sqrt{\frac{1}{N}\sum_{i=1}^{N}\Big[(V_p^{(i)}-V_g^{(i)})^2+(A_p^{(i)}-A_g^{(i)})^2\Big]}$$

- N — число инстансов (пар аспект–текст). V_p, A_p — предсказания, V_g, A_g — gold.
- **Нормализации нет.** Значение в единицах шкалы 1–9. V и A **не усредняются, а суммируются** под корнем, и метрика **одна совместная** (отдельные RMSE_V и RMSE_A в официальной метрике не считаются).
- *Моя интерпретация:* RMSE_VA = sqrt(RMSE_V² + RMSE_A²). Это равно √2 · RMSE по всем 2N числам. Ошибка в V и ошибка в A весят одинаково. Если arousal предсказывается хуже, он вносит больший вклад.

### ST2/ST3: continuous F1 (cF1) (формулы 2–3)
1. Предсказанный кортеж t ∈ P считается категориальным TP (t ∈ P_cat), если **все категориальные элементы совпадают с gold того же предложения в точности (exact match)**: (A, O) для триплета, (A, C, O) для квадруплета.
2. Continuous TP:

$$\mathrm{cTP}(t)=\begin{cases}1-\mathrm{dist}(VA_p^{(t)},VA_g^{(t)}), & t\in P_{cat}\\ 0, & \text{иначе}\end{cases}$$

$$\mathrm{dist}(VA_p,VA_g)=\frac{\sqrt{(V_p-V_g)^2+(A_p-A_g)^2}}{D_{max}},\qquad D_{max}=\sqrt{8^2+8^2}=\sqrt{128}\approx 11.31$$

   dist ∈ [0, 1], это нормированное евклидово расстояние в VA-пространстве.
3. **cPrecision = ΣcTP / |P|** (число предсказанных кортежей), **cRecall = ΣcTP / |G|** (число gold-кортежей), **cF1 = 2·cP·cR / (cP + cR)**.
4. Если dist = 0, cP и cR совпадают с обычными precision и recall.

**Пример из Appendix C** (3 gold, 4 предсказания):
| Pred / Gold | TP_cat | dist raw | dist norm | cTP |
|---|---|---|---|---|
| P (food, good, 8.00#8.00) / G (food, good, 7.00#7.00) | 1 | √2 | 0.125 | 0.875 |
| P (soup, spicy, 7.50#7.50) / G (soup, spicy, 3.50#3.50) | 1 | √32 | 0.5 | 0.5 |
| P (staff, friendly, 7.00#7.00) / G (staff, **always** friendly, 7.50#7.50) | 0 | – | – | 0 |
| P (staff, good, 7.00#7.00) / G N/A | 0 | – | – | 0 |

Total cTP = 1.375; cRecall = 1.375/3 = 0.458; cPrecision = 1.375/4 = 0.344; **cF1 = 0.393**.

**Что в обзоре не указано:** как матчатся дубликаты (одно gold-соответствие или несколько), есть ли нормализация регистра и пробелов, как обрабатываются NULL-аспекты и неявные мнения. Это нужно проверить в официальном скрипте на GitHub.

*Мои выводы о метрике:*
- Штраф за VA мягкий. Ошибка по 1 баллу и на V, и на A даёт cTP 0.875. Ошибка в 0.5 по каждой оси — около 0.94. **Главное в cF1 — точная экстракция (A, O, C).** Граница opinion span должна совпадать вплоть до модификаторов: «friendly» против «always friendly» даёт 0.
- Каждый FP увеличивает знаменатель precision. Лишние кортежи вредят, поэтому важна фильтрация по уверенности и консенсусу (так и сделали nchellwig и Takoyaki).
- cF1 ≤ обычного категориального F1. Разрыв между ними показывает, сколько теряется на VA.

### Согласие аннотаторов
Кортежи сравниваются по F1 между двумя аннотаторами. VA оценивается через RMSE каждого аннотатора относительно среднего пяти, отдельно для V и для A, затем усредняется по аннотаторам. **Конкретных чисел согласия в обзоре нет** (они в датасет-статье).

## 3. Данные

### Источники (Track A)
- **rus-rest:** ресторанный датасет SemEval-2016 Task 5. Его размеченная часть (аспекты, категории, полярность) дополнена opinion terms и VA и идёт в train. **Dev и test взяты из неразмеченной части отзывов** SemEval-2016.
- **tat-rest:** перевод русского датасета через Yandex Translate, проверен носителем, **вручную исправлено 45.5% инстансов**.
- **ukr-rest:** перевод русского датасета, **вручную исправлено 35.6% инстансов** носителями.
- Переаннотировали ли VA для tat и ukr отдельно — прямо не сказано. В Limitations: «five native-speaker annotators per language and sample». В Acknowledgments есть благодарность за «Tatar data annotation».
- eng: train — ACOS (rest и lap), VA доразмечены вручную. Dev и test — Yelp Open Dataset (rest) и Amazon Reviews 2023 (lap).
- jpn: hot — Rakuten Travel. fin — train из chABSA, dev и test из EDINET (компании из train исключены).
- zho: rest — train SIGHAN-2024, dev и test из Google Reviews и PTT. lap — Mobile01. fin — MOPS.
- Аннотация Track A: кортежи извлекают 2 аннотатора независимо, расхождения разрешает третий. VA ставят 5 аннотаторов, берётся среднее.
- Всего в Track A 76,958 инстансов в 42,590 предложениях. В Track B 11,746 targets в 7,365 текстах.

### Table 1 — статистика (#texts / #instances)
| Dataset | Subtask | Train | Dev | Test | Total |
|---|---|---|---|---|---|
| eng-rest | ST1 | 2284 / 3659 | 200 / 340 | 1000 / 1504 | 3484 / 5503 |
| | ST2–3 | (общий train) | 200 / 408 | 1000 / 2129 | 3484 / 6196 |
| eng-lap | ST1 | 4076 / 5773 | 200 / 275 | 1000 / 1421 | 5276 / 7469 |
| | ST2–3 | (общий) | 200 / 317 | 1000 / 1975 | 5279 / 8065 |
| jpn-hot | ST1 | 1600 / 2846 | 200 / 284 | 800 / 1092 | 2600 / 4222 |
| | ST2–3 | (общий) | 200 / 364 | 800 / 1443 | 2600 / 4653 |
| jpn-fin | ST1 | 1024 / 1672 | 200 / 319 | 800 / 1302 | 2024 / 3293 |
| **rus-rest** | ST1 | **1240 / 2487** | **56 / 81** | **1072 / 1637** | 2368 / 4205 |
| | ST2–3 | (общий) | **48 / 102** | **630 / 1310** | 678 / 3899 (*) |
| **tat-rest** | ST1 | 1240 / 2487 | 56 / 81 | 1072 / 1637 | 2368 / 4205 |
| | ST2–3 | (общий) | 48 / 102 | 630 / 1310 | 678 / 3899 (*) |
| **ukr-rest** | ST1 | 1240 / 2487 | 56 / 81 | 1072 / 1637 | 2368 / 4205 |
| | ST2–3 | (общий) | 48 / 102 | 630 / 1310 | 678 / 3899 (*) |
| zho-rest | ST1 | 6050 / 8523 | 225 / 416 | 1000 / 1929 | 7275 / 10868 |
| | ST2–3 | (общий) | 300 / 761 | 1000 / 2861 | 7350 / 12145 |
| zho-lap | ST1 | 3490 / 6502 | 261 / 431 | 1000 / 2662 | 4751 / 9595 |
| | ST2–3 | (общий) | 300 / 551 | 1000 / 2798 | 4790 / 9851 |
| zho-fin | ST1 | 1000 / 2633 | 200 / 563 | 842 / 2354 | 2042 / 5550 |

(*) Так напечатано в статье. Total по инстансам сходится с train: 2487 + 102 + 1310 = 3899. Total по текстам должен быть 1240 + 48 + 630 = 1918, а «678» — это только 48 + 630. *Скорее всего, опечатка (моя интерпретация).*

Track B (train / dev / test): eng-env 922/2059, 200/339, 1020/1813; deu-pol 683/1335, 34/75, 263/438; zho-env 683/1091, 34/49, 263/898; pcm-pol 1049/1118, 119/122, 331/343; swa-pol 1375/1622, 123/145, 266/299.

*Наблюдения (мои):*
- У rus/tat/ukr **маленький train (1240 текстов / 2487 инстансов)** и **очень маленький dev** (81 инстанс для ST1, 102 для ST2–3). На dev надёжно выбирать модели нельзя, нужен CV на train.
- Test для ST1 (1637 инстансов) почти в 20 раз больше dev.
- rus, tat и ukr — **параллельные корпуса** одних и тех же отзывов (по числам и по описанию «translate the Russian dataset»).

## 4. Организация
- Платформа Codabench. Перед соревнованием выпущены pilot data, есть starter kit на GitHub, Q&A-сессия и writing tutorial.
- Фаза разработки: лидерборд открыт, до 999 сабмитов. Фаза оценки: лидерборд закрыт, **до 4 ранов, в официальный зачёт идёт последний**.
- Track A: больше 300 участников, 2664 сабмита на dev-фазе и 177 на eval-фазе. В итоговых таблицах только команды с system paper: 39 команд и 84 сабмита в Track A. ST1 — 36 команд, ST2 — 22, ST3 — 20.
- В среднем команда покрывала около 4.5 языка и около 3.4 домена.

## 5. Бейзлайны организаторов
- **Track A:** (1) **Kimi K2 Thinking** (закрытая LLM), one-shot prompting. (2) **Qwen3-14B с QLoRA**, отдельно на каждом датасете, на официальном train. Используются для всех подзадач.
- **Track B:** mBERT (full FT) и Mistral-3-14B (QLoRA), отдельно на каждом датасете.
- Гиперпараметры и промпты в обзоре не приведены (ссылка на датасет-статьи).

Результаты бейзлайнов Track A:
| Dataset | ST1 Kimi | ST1 Qwen3-14B | ST2 Kimi | ST2 Qwen | ST3 Kimi | ST3 Qwen |
|---|---|---|---|---|---|---|
| eng-rest | 2.1461 | 2.6427 | 0.4920 | 0.4483 | 0.3746 | 0.2673 |
| eng-lap | 2.1893 | 2.8089 | 0.4424 | 0.3827 | 0.2795 | 0.1529 |
| jpn-hot | 1.7553 | 2.2906 | 0.3464 | 0.1622 | 0.1943 | 0.0400 |
| jpn-fin | 1.6396 | 1.8964 | – | – | – | – |
| **rus-rest** | **1.7768** | **2.1528** | **0.4242** | **0.3341** | **0.2963** | **0.1682** |
| **tat-rest** | 1.9380 | 2.6367 | 0.3577 | 0.2020 | 0.2380 | 0.0954 |
| **ukr-rest** | 1.7805 | 2.2121 | 0.4220 | 0.3099 | 0.2971 | 0.1641 |
| zho-rest | 1.8959 | 2.0073 | 0.3529 | 0.2509 | 0.2859 | 0.1605 |
| zho-lap | 1.6440 | 1.7706 | 0.2494 | 0.2099 | 0.1900 | 0.1124 |
| zho-fin | 1.9652 | 1.4707 | – | – | – | – |

*Мой вывод:* бейзлайн Qwen3-14B + QLoRA очень слабый: RMSE 2.15 на rus против 1.22 у PAI с Qwen3-32B + LoRA. Значит, решает рецепт обучения, а не только размер модели. На tat-rest ST1 бейзлайн Kimi (1.9380) **лучше 11 из 17 команд**.

## 6. Результаты (Tables 2, 9, 10, 11)

### 6.1 rus-rest / ukr-rest / tat-rest — топ-5 (составлено из полных лидербордов, Tables 9–11)

**ST1 (RMSE, меньше — лучше)**
| # | rus-rest | ukr-rest | tat-rest |
|---|---|---|---|
| 1 | PAI 1.2190 | PAI 1.1888 | PAI 1.5294 |
| 2 | TeleAI 1.2456 | TeleAI 1.3234 | Habib university 1.6041 |
| 3 | HUS@NLP-VNU 1.3075 | HUS@NLP-VNU 1.3538 | PALI 1.7121 |
| 4 | PALI 1.3642 | PALI 1.4030 | TeleAI 1.7662 |
| 5 | Habib university 1.4344 | NTNU-SMIL 1.4655 | RPI Team 1.7837 |
| 6–7 | NTNU-SMIL 1.4430; Scmhl5 1.4609 | Habib 1.4661; Scmhl5 1.4732 | HUS@NLP-VNU 1.8220; ssurface3 1.9471 |
| Average участников | 1.5471 | 1.5467 | 1.9482 |
| Kimi K2 / Qwen3-14B | 1.7768 / 2.1528 | 1.7805 / 2.2121 | 1.9380 / 2.6367 |
| Число команд | 18 | 15 | 17 |

Прочие на rus-rest ST1: RPI 1.4849, SCUZANE 1.5572, Bert Kittens 1.5828, YNU-ABSA 1.5967, TeamLasse 1.5991, The Classics 1.6390, hdharpure 1.6515, AILS-NTUA 1.7236, ssurface3 1.7572, Pixel Phantoms 1.7686, PUEB-DimASR 2.2749.

**ST2 (cF1, больше — лучше)**
| # | rus-rest | ukr-rest | tat-rest |
|---|---|---|---|
| 1 | PAI 0.5793 | PAI 0.5787 | nchellwig 0.5119 |
| 2 | TeleAI 0.5736 | TeleAI 0.5712 | Takoyaki 0.5092 |
| 3 | PALI 0.5724 | PALI 0.5671 | PAI 0.4908 |
| 4 | nchellwig 0.5640 | ALPS-Lab 0.5613 | TeleAI 0.4863 |
| 5 | Takoyaki 0.5564 | Takoyaki 0.5438 | Habib university 0.4839 |
| Average | 0.5106 | 0.5183 | 0.4223 |
| Kimi / Qwen | 0.4242 / 0.3341 | 0.4220 / 0.3099 | 0.3577 / 0.2020 |
| Число команд | 13 | 12 | 13 |

Прочие на rus-rest ST2: Habib 0.5492, ALPS-Lab 0.5414, TeamLasse 0.5253, kevinyu66 0.5117, AILS-NTUA 0.4988, ICT-NLP 0.4622, Scmhl5 0.3960, Bert Kittens 0.3137.

**ST3 (cF1)**
| # | rus-rest | ukr-rest | tat-rest |
|---|---|---|---|
| 1 | PAI 0.5599 | PAI 0.5437 | Takoyaki 0.4736 |
| 2 | PALI 0.5496 | PALI 0.5307 | nchellwig 0.4557 |
| 3 | Takoyaki 0.5130 | ALPS-Lab 0.5163 | PAI 0.4523 |
| 4 | nchellwig 0.5083 | Takoyaki 0.5019 | PALI 0.4443 |
| 5 | ALPS-Lab 0.5042 | TeamLasse 0.4879 | ALPS-Lab 0.4404 |
| Average | 0.4526 | 0.4446 | 0.3581 |
| Kimi / Qwen | 0.2963 / 0.1682 | 0.2971 / 0.1641 | 0.2380 / 0.0954 |
| Число команд | 10 | 10 | 11 |

Прочие на rus-rest ST3: TeamLasse 0.4991, AILS-NTUA 0.4369, TeleAI 0.3357, Scmhl5 0.3138, Habib 0.3029.

*Наблюдения (мои):*
- На rus-rest **отрыв лидера маленький**: ST1 PAI опережает TeleAI на 0.027 RMSE, ST2 — на 0.0057 cF1, ST3 PAI опережает PALI на 0.0103 cF1.
- **TeleAI (Qwen2.5-7B)** второй на rus ST1 и ST2, то есть модель в 7B почти держит уровень 32B.
- TeleAI резко проседает на ST3: rus ST2 0.5736, ST3 0.3357. Вероятно, слаба классификация категорий; в обзоре причина не объяснена.
- ukr ST1 у PAI (1.1888) даже лучше rus (1.2190), хотя ukr — переведённый корпус.

### 6.2 Остальные языки — топ-1 (и топ-2 из Table 2)
| Subtask | Dataset | 1-е место | 2-е место |
|---|---|---|---|
| ST1 | eng-rest | LogSigma 1.1035 | Bert Kittens 1.1812 |
| ST1 | eng-lap | LogSigma 1.2408 | TeleAI 1.2425 |
| ST1 | jpn-hot | TeleAI 0.5561 | PALI 0.6237 |
| ST1 | jpn-fin | TeleAI 0.6581 | PALI 0.7532 |
| ST1 | zho-rest | ICT-NLP 0.9256 (**) | TeleAI 0.9265 |
| ST1 | zho-lap | TeleAI 0.6103 | ICT-NLP 0.6553 (**) |
| ST1 | zho-fin | HUS@NLP-VNU 0.4841 | YangS_team 0.4864 |
| ST2 | eng-rest | Takoyaki 0.7021 | nchellwig 0.6985 |
| ST2 | eng-lap | Takoyaki 0.6366 | PALI 0.6242 |
| ST2 | jpn-hot | TeleAI 0.5837 | TeamLasse 0.5694 |
| ST2 | zho-rest | PAI 0.5638 | PALI 0.5634 |
| ST2 | zho-lap | PALI 0.5308 | PAI 0.5306 |
| ST3 | eng-rest | Takoyaki 0.6514 | nchellwig 0.6403 |
| ST3 | eng-lap | Takoyaki 0.4227 | nchellwig 0.4006 |
| ST3 | jpn-hot | PALI 0.4252 | Takoyaki 0.4086 |
| ST3 | zho-rest | NYCU Speech Lab 0.5521 | PAI 0.5360 |
| ST3 | zho-lap | NYCU Speech Lab 0.4824 | PALI 0.4319 |

(**) ICT-NLP есть в Table 2, но **строки ICT-NLP нет в полном лидерборде ST1 (Table 9)**. Это несоответствие внутри статьи.

Средние участников (Average) по ST1: eng-rest 1.3508, eng-lap 1.4110, jpn-hot 0.7408, jpn-fin 0.9531, rus 1.5471, tat 1.9482, ukr 1.5467, zho-rest 1.0008, zho-lap 0.7628, zho-fin 0.5805. ST2: eng-rest 0.5686, eng-lap 0.5123, jpn-hot 0.4570, rus 0.5106, tat 0.4223, ukr 0.5183, zho-rest 0.4973, zho-lap 0.4606. ST3: 0.5398, 0.2908, 0.3259, 0.4526, 0.3581, 0.4446, 0.4728, 0.3602.

*Замечание (моё):* RMSE на разных языках напрямую не сравним. На zho и jpn он сильно ниже (около 0.5–1.0), чем на rus, eng и tat (1.1–2.0). Вероятно, разброс gold VA зависит от датасета; в обзоре об этом нет.

### 6.3 Track B (кратко, Table 3 / 12)
Топ-1: eng-env LogSigma 1.4734; deu-pol LogSigma 1.3417; zho-env YangS_team 0.5468; pcm-pol CYUT 1.1024; swa-pol LogSigma 1.7959. Самый лёгкий язык — zho, самый трудный — swa.

## 7. Методы лидеров (как описано в обзоре)

- **PAI** — 1-е место на rus-rest ST1–3, tat-rest ST1, ukr-rest ST1–3, zho-rest ST2. Начальные предсказания даёт **Qwen3-32B, дообученный с LoRA**. Затем **distributional adaptation**: предсказанные VA выравниваются под распределение train **с сохранением корреляции между V и A** через **алгоритм Sinkhorn** (калибровка).
- **TeleAI** — 1-е место на jpn-hot ST1–2, jpn-fin ST1, zho-lap ST1. **Qwen2.5-7B + LoRA**, **одна мультиязычная мультидоменная модель на всех train-наборах**. Robust training: **Smooth L1 loss + R-Drop**, **embedding-level PGD adversarial training**, **post-hoc linear calibration**.
- **Takoyaki** — 1-е место на eng-rest ST2–3, eng-lap ST2–3, tat-rest ST3. **Retrieval-based ICL**: несколько вариантов BM25 подбирают похожие train-примеры для **Gemini 3.0 Pro**. Затем **agreement-based ensemble** (остаются квадруплеты с высоким согласием между вариантами) и **LLM-mined correction rules** для ошибок экстракции и категорий. VA у дублирующихся квадруплетов усредняются.
- **LogSigma** — 1-е место на eng-rest ST1, eng-lap ST1 и в Track B. V и A — две регрессии, лосс взвешивается **обучаемыми log-variance (uncertainty weighting)**, шумная цель получает меньший вес. **Language-specific encoder** с общей репрезентацией и раздельными головами. **Multi-seed ensemble**.
- **YangS_team** — 1-е место на zho-env (Track B). **mDeBERTa-v3-base** с aspect-aware marker encoding: пулинг маркера аспекта, две регрессионные головы, **5-fold ensemble**.
- **CYUT** — 1-е место на pcm-pol (Track B). **Qwen2-7B + LoRA**, multi-task с вспомогательными геометрическими сигналами из VA: polarity, intensity, quadrant, directional prototypes.
- **ICT-NLP** — 1-е место на zho-rest ST1. Ансамбль моделей с разными гиперпараметрами.
- **NYCU Speech Lab** — 1-е место на zho-rest ST3 и zho-lap ST3. Ансамбль гетерогенных архитектур (по названию статьи — adaptive weighted voting).
- **HUS@NLP-VNU** — 1-е место на zho-fin ST1. Syntax-aware GCN (по названию — dual-stream syntax-aware + DPO).
- **PALI** — 1-е место на zho-lap ST2. **Per-language adapters**, чтобы учесть язык-специфичные распределения VA при меньшем числе моделей (по названию — LoRA fine-tuning with validation).
- **nchellwig** — 1-е место на tat-rest ST2. **Self-consistency**: несколько прогонов со стохастическим декодированием, majority voting, **остаются только кортежи с консенсусом** (по названию — Self-Consistent Structured Generation, SCSG).

## 8. Тенденции и анализ организаторов

- **Архитектуры (Fig. 3, Track A, n ≈ 54 ответа):** Transformer-based 49 (91%), LLMs 24 (44%), ансамбли 14 (26%), Other 4 (7%), graph-based 3 (6%), SVM 3 (6%), rule-based/statistical 2 (4%), RNN/LSTM 1 (2%). Track B: Transformer 14 (74%), ансамбли 7 (37%), LLM 5 (26%).
- **Какие LLM (Fig. 4, Track A, n ≈ 29):** **Qwen 18 (62%)**, Llama 6 (21%), GPT 6 (21%), Gemini 4 (14%), Gemma 3 (10%), RoBERTa 2 (7%), BERT 2 (7%). Track B: Qwen 6 (67%).
- **Техники обучения (Fig. 5, Track A):** fine-tuning pretrained 36 (67%), transfer learning 29 (54%), continual pre-training 11 (20%), data augmentation 7 (13%), Other 5 (9%), training from scratch 5 (9%), adversarial 2 (4%).
- **Стратегия дообучения (Fig. 6, Track A):** **full FT 35 (65%)**, **PEFT 23 (43%)**, task-adaptive 6 (11%), no fine-tuning 6 (11%), partial 3 (6%), language-adaptive 2 (4%), Other 1 (2%).
- **Промптинг (Fig. 7, Track A, n ≈ 29):** instruction prompting 17 (59%), few-shot 16 (55%), fine-tuning prompts 3 (10%), zero-shot 3 (10%), Other 2 (7%), CoT 2 (7%), no prompting 1 (3%), debate-style 1 (3%).
- **Внешние данные (Fig. 8):** Track A — да у 6 (11%), нет у 48 (89%). Track B — да 1, нет 18.
- **Что помогало (по словам организаторов):**
  - ансамбли по сидам (LogSigma), фолдам (YangS), гиперпараметрам (ICT-NLP) и гетерогенным архитектурам (NYCU);
  - стабилизация обучения: Smooth L1 (TeleAI), log-variance weighting (LogSigma);
  - вспомогательные сигналы (CYUT);
  - **коррекция распределения предсказаний (PAI)**;
  - per-language adapters (PALI);
  - in-context retrieval похожих примеров вместо случайных демонстраций (Takoyaki);
  - self-consistency с фильтрацией по консенсусу (nchellwig).
- **Сложности:**
  - ST1: ниже всего RMSE на zho и jpn, **выше всего на tat** (low-resource).
  - ST2: выше всего cF1 на eng, **ниже всего на tat**.
  - ST3 сложнее ST2 из-за доменных категорий. **lap и hot заметно проседают**, вероятно, из-за большого числа категорий и long-tail распределения.
  - Вывод организаторов: dimensional ABSA остаётся сложной задачей, «especially for low-resource languages».
- **V против A (arousal сложнее?):** раздельных RMSE по V и A для систем **в обзоре нет**, вопрос не разобран — **не указано**. Косвенно: LogSigma мотивирует свой метод разной сложностью и шумностью целей V и A.
- **Что не работало:** явного анализа неудачных подходов **нет**. *Из таблиц (моя интерпретация):* бейзлайн «Qwen3-14B + QLoRA на одном датасете» хуже one-shot Kimi K2; несколько команд получили cF1 0.0000 на отдельных датасетах (ALPS-Lab ST2 eng и jpn, Habib ST3 eng). Похоже на сбой формата, а не модели.
- **Анализ ошибок:** детального error analysis в обзоре **нет**.
- **Limitations:**
  - восприятие V и A зависит от культуры, сравнение между языками условно;
  - в некоторых датасетах (например, pcm) перекос в сторону позитивной или негативной валентности, что может завышать качество в «плотных» областях VA. Организаторы советуют reweighting или stratified sampling.
- Коммерческое использование данных запрещено.

## 9. Список команд (Table 8 + названия статей из библиографии)
Трек участия указан в скобках. Описания взяты из названий статей, если в тексте обзора больше ничего нет.
- **AILS-NTUA** (A) — «Efficient Dimensional ABSA».
- **ALPS-Lab** (A) — multilingual generative LLM approach.
- **Bert Kittens** (A) — ансамбли BERT/DeBERTa для регрессии VA и триплетов.
- **CLRG** (B) — resource-adaptive framework for dimensional sentiment regression.
- **CYUT** (B) — multi-task регрессия в VA-пространстве с семью directional emotion prototypes (Qwen2-7B + LoRA).
- **DUTH** (A, B) — multilingual transformer models.
- **HUS@NLP-VNU** (A, B) — dual-stream syntax-aware modeling (GCN) + DPO.
- **Habib university** (A) — pipeline approach.
- **ICT-NLP** (A) — ансамбль по гиперпараметрам (1-е место на zho-rest ST1).
- **LogSigma** (A, B) — uncertainty-weighted multitask learning (log-variance), multi-seed ensemble.
- **NCL-BU** (A) — fine-tuning XLM-RoBERTa для мультиязычной регрессии.
- **NTNU-SMIL** (A, B) — logistic-loss regression + same-language transfer.
- **NYCU Speech Lab** (A) — heterogeneous model ensemble with adaptive weighted voting (ST3).
- **PAI** (A, B) — Qwen3-32B LoRA + redistribution adaptation (Sinkhorn).
- **PALI** (A, B) — LoRA fine-tuning with validation, per-language adapters.
- **PICT** (A) — transformer regression with weighted layer pooling.
- **PUEB-DimASR** (A) — graph-enhanced transformers против «mean regression trap».
- **Pixel Phantoms** (A, B) — language-specific transformer regression.
- **QuadAI** (A) — ансамбль hybrid RoBERTa + LLMs.
- **RPI Team** (A) — LLM-encoder ensemble, coarse-to-fine VA prediction.
- **SCUZANE** (A) — supervised contrastive regression + R-Drop.
- **SCU_Mesclab** (A, B) — adaptive dual-track framework.
- **SRCB** (A) — contrastive LLM-based data augmentation для DimASR.
- **Scmhl5** (A, B) — uncertainty-aware adversarial learning для эмбеддингов.
- **SokraTUM** (A) — гибридный каскад: label distribution learning, RAG-генеративная экстракция, contrastive metric learning.
- **Takoyaki** (A) — Gemini 3.0 Pro + BM25 demonstration retrieval + ансамбль + правила коррекции.
- **Team BOBW** (A) — modular cross-attention encoders.
- **Team HausaNLP** (A) — статья «Team faisalm3at…: From Standard Regression to Distributional Alignment».
- **Team VYN** (A) — «Dimensional ABSA», без деталей.
- **TeamLasse** (A) — hybrid generative-discriminative framework.
- **TeleAI** (A) — Qwen2.5-7B LoRA, единая мультиязычная модель, Smooth L1 + R-Drop + PGD + линейная калибровка.
- **The Classics** (A, HSE, Россия) — transformer models + LLM-generated annotations.
- **UNF-BMI** (A) — LLM, направляемые Research Domain Criteria (RDoC).
- **YNU-ABSA** (A) — unified framework for continuous and structured DimABSA.
- **YangS_team** (A, B) — mDeBERTa-v3-base, aspect-aware markers, dual heads, 5-fold ensemble.
- **hdharpure** (A) — BERT-based modeling + анализ поведения предсказаний.
- **hllwan** (B) — LLM feature fusion + test-time adaptation.
- **kevinyu66** (A) — retrieval-augmented LLM для триплетов.
- **kirito** (A) — sentence structure parsing preprocessing + prompt-enhanced instruction tuning.
- **looploop** (A) — DeBERTa regression + Qwen3 instruction FT.
- **nchellwig** (A) — Self-Consistent Structured Generation (SCSG) с LLM.
- **ssurface3** (A, Skoltech) — efficient methods for multilingual DimABSA.

## 10. Вычислительная стоимость
В обзоре **не указано** (ни GPU, ни время). Известны только размеры моделей: лидер на rus — Qwen3-32B + LoRA; TeleAI — Qwen2.5-7B + LoRA; YangS — mDeBERTa-v3-base (около 280M, *моя оценка, в статье нет*); Takoyaki — закрытый API (Gemini 3.0 Pro).
*Моя оценка:* Qwen3-32B + LoRA (лучше QLoRA) и 7B + LoRA реально обучить на одном A100 80GB. На A100 40GB для 32B понадобится QLoRA.

## 11. Слабые места / ограничения обзора
- Нет разбора ошибок, нет раздельной статистики по V и A, нет абляций (их нужно искать в system papers).
- Внутренние несоответствия: ICT-NLP есть в Table 2, но отсутствует в Table 9; Total по текстам для rus/tat/ukr ST2–3 (678).
- Dev для rus/tat/ukr крошечный (81 и 102 инстанса), а это влияет на выбор моделей участниками.
- Не описаны правила матчинга NULL и неявных элементов и дубликатов в cF1 — смотреть скрипт.

## Идеи для нас (всё ниже — моя интерпретация, не утверждения авторов)

1. **Цель — rus-rest. Нужно побить:** ST1 RMSE **< 1.2190**, ST2 cF1 **> 0.5793**, ST3 cF1 **> 0.5599** (все три — PAI). Отрыв от вторых мест маленький, так что прирост 0.01–0.03 уже меняет лидера. Для «меньшей модели»: TeleAI на 7B даёт 1.2456 и 0.5736 на rus. Хорошая цель — **уровень PAI на модели 7–8B** (Qwen2.5-7B, Qwen3-8B).
2. **Калибровка распределения (PAI) + линейная калибровка (TeleAI)** — дешёвый post-hoc поверх любой модели. Sinkhorn или OT-выравнивание предсказанных VA под распределение train с сохранением V–A корреляции. Проверить на OOF-предсказаниях кросс-валидации, потому что dev всего 81 инстанс.
3. **Объединить всё обучение:** единая мультиязычная модель на всех train-наборах (TeleAI) и/или **совместное обучение на rus + ukr + tat**, ведь это параллельные корпуса тех же отзывов, то есть фактически ×3 данных той же разметки. Можно добавить per-language adapters (PALI).
4. **Регрессионная голова на LLM** вместо генерации чисел, с лоссами Smooth L1, R-Drop, uncertainty weighting V/A (LogSigma) и ансамблем по сидам и фолдам. Всё это дёшево на A100.
5. **ST2/ST3: главное — точная экстракция spans** (cF1 мягко штрафует VA и жёстко — неточную границу opinion). Идеи: self-consistency с консенсусом (nchellwig), агрегирование нескольких промптов или моделей с порогом согласия (Takoyaki), retrieval похожих train-примеров (BM25 или эмбеддинги) в промпт. Отдельно — постобработка границ спанов (модификаторы вроде «очень», «немного» входят в opinion term).
6. **Пайплайн «экстракция → отдельный сильный VA-регрессор (ST1-модель)»** для ST2/ST3. Это развязывает две части метрики; в обзоре такая связка не описана как лидерская, это наша гипотеза.
7. **Test-time ансамбль по параллельным переводам** (rus ↔ ukr ↔ tat): если test действительно параллелен, можно усреднять VA по трём версиям текста. Сначала проверить, что тексты совпадают по id, и что это допустимо правилами.
8. Ориентиры для оценки: в официальном скрипте RMSE = sqrt(mean(dV² + dA²)), он не нормирован и не усреднён по осям. Наш внутренний eval должен считать именно так. Логировать RMSE_V и RMSE_A отдельно, чтобы понять, что тянет ошибку.
9. Следующий шаг ресерча: прочитать system papers PAI, TeleAI, PALI, nchellwig, Takoyaki (абляции, гиперпараметры, вклад калибровки) и The Classics и ssurface3 (русскоязычные команды).
