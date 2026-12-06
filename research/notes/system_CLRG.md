# CLRG (BRAC University / BUET) — AdaptStance
- Файл: research/papers/system_CLRG.pdf (стр. 3225–3231). Код: https://github.com/pineconedad/AdaptStance. Track B (DimStance), Subtask 1 (VA-регрессия). Языки: ENG, DEU, PCM, SWA, ZHO (rus/ukr/tat нет). Это Track B, не ABSA-корпуса; статья соответствует Task 3, но про стэнс.

## TL;DR
- Два пайплайна на языково-специфичных BERT-энкодерах: прямая регрессия с гибридным лоссом (ENG, DEU) и multi-task с вспомогательными классификационными головами (PCM, SWA, ZHO). Пайплайн выбирался по валидации для каждого языка.
- Valence — главный bottleneck (RMSE_V > RMSE_A почти везде); сильная регрессия к среднему.

## Результаты
- Официальный RMSE_VA (test), наша / Mistral-314B / mBERT: ZHO 0.617 (rank 5) / 0.740 / 1.275; SWA 2.132 (rank 7) / 2.299 / 2.783; PCM 1.911 (rank 10) / 1.739 / 3.215; DEU 2.092 (rank 10) / 1.591 / 2.329; ENG 2.065 (rank 11) / 1.643 / 2.698.
- После оценки (decoupled heads): DEU 1.780, PCM 1.680 (лучше Mistral 1.739).
- Разложение (финальная система): ZHO V 0.47 / A 0.40; PCM V 1.45 / A 0.85; ENG V 1.79 / A 1.04; DEU V 1.42 / A 1.08; SWA V 2.03 / A 0.67.
- Метрика: RMSE_VA = sqrt(mean[(dv)^2 + (da)^2]) (без усреднения по осям).

## Метод
- Энкодеры: bert-large-uncased (ENG), bert-base-german-cased (DEU), Davlan naija-BERT (PCM), Davlan swahili-BERT (SWA), bert-base-chinese (ZHO). Обучение на одной P100.
- Attention pooling (обучаемый вектор весов по токенам) вместо [CLS].
- Pipeline A: вход "[CLS] Aspect Text [SEP]" (конкатенация без разделителя); MLP-голова; лосс = (1-λ)LogCosh + λ(1-CCC) + γ·штраф за выход из диапазона.
- Pipeline B: вход "[CLS] Text [SEP] Aspect [SEP]"; две отдельные ветки V и A, каждая с регрессией + вспомогательной 3-классовой классификацией (Low/Neutral/High; Against/Neutral/Favor), CE. Лосс: 0.3·CE + 0.7·MSE, вес V 2.0 / A 1.0.
- AdamW, lr 3e-5, wd 0.01, до 25 эпох, ранняя остановка по RMSE_VA, max len 128, batch 32 (A) / 64 (B), dropout 0.3/0.2, clip 1.0.

## Абляции: что помогло / не помогло
- Выбор пайплайна (dev RMSE_VA, A vs B): ENG 2.065/2.114; DEU 2.092/2.730; PCM 2.066/1.911; SWA 2.400/2.132; ZHO 0.774/0.617. На SWA в Pipeline A корреляция arousal ~0 (-0.047): вспомогательные классы стабилизируют.
- Decoupled vs joint heads (Pipeline B): DEU +0.312, PCM +0.231 (улучшение); SWA -0.008, ZHO -0.003 (ухудшение); ENG — слегка хуже.
- Совместная голова V+A давала negative transfer на arousal (в ранних экспериментах).
- Изолированных абляций лосса (LogCosh/CCC/Range), attention pooling и aux-голов нет (авторы признают); один прогон, без seed-variance.
- Анализ ошибок: наклон OLS pred-vs-gold << 1 (SWA arousal ~ -0.02); для PCM/SWA MAE на высоком valence ~в 2 раза выше, чем на низком.

## Идеи для нас
- Если рассматриваем encoder-регрессию: attention pooling + вспомогательные грубые классы (3 бина) + вес на valence — дешёвые приёмы против схлопывания к среднему (интерпретация).
- Валидационный выбор конфигурации по языкам; для каждого языка проверять разные входные форматы (aspect-first vs pair).
- Лосс с CCC/LogCosh против регрессии к среднему — но без абляции, эффект не доказан.
- Важное: слабые BERT-модели проигрывают Mistral на ENG/DEU на 0.4–0.5 RMSE; значит ориентироваться на сильные LLM-базы (интерпретация).
