# NCL-BU (Newcastle / Bournemouth University)
- Файл: research/papers/system_NCL-BU.pdf (стр. 1911–1918). Код: https://github.com/tongwu17/SemEval-2026-Task3-Track-A. Track A, только ST1 (DimASR). Языки/домены: eng (restaurant, laptop), zho (restaurant, laptop, finance). rus/ukr/tat нет. Статья соответствует Task 3.

## TL;DR
- XLM-RoBERTa-base с двумя независимыми сигмоидными регрессионными головами (V и A) на [CLS]; по модели на пару язык-домен; на финальный тест — train+dev.
- Дообучение сильно обходит few-shot LLM (GPT-5.2, LLaMA-3-70B, LLaMA-4-Maverick) и оба организаторских бейзлайна (Kimi-K2 Thinking, Qwen-3 14B QLoRA) на всех 5 датасетах.

## Результаты
- Test RMSE_VA (XLM-R / Kimi-K2 Thinking / Qwen-3 14B QLoRA): eng_lap 1.4562 / 2.1893 / 2.8089; eng_res 1.4861 / 2.1461 / 2.6427; zho_lap 0.7510 / 1.6440 / 1.7706; zho_res 0.9553 / 1.8959 / 2.0073; zho_fin 0.5391 / 1.9652 / 1.4707. Относительный выигрыш 31–34% (eng), 50–63% (zho). Места в лидерборде не указаны.
- Test RMSE_V / RMSE_A: eng_lap 1.25/0.75; eng_res 1.11/0.98; zho_lap 0.57/0.48; zho_res 0.61/0.74; zho_fin 0.44/0.31.
- Dev (обучение только на train): 1.1045 (eng_lap), 1.0630 (eng_res), 0.7207, 0.7983, 0.5389 (zho_lap, zho_res, zho_fin).
- Метрика RMSE_VA = sqrt(mean[(dv)^2+(da)^2]).

## Метод
- Вход: "[CLS] T [SEP] aspect [SEP]"; [CLS] -> dropout -> две MLP-головы (d -> d/2 -> 1, tanh, dropout), выход sigma(.)*8+1 (ограничение [1,9]).
- Лосс: MSE(V) + MSE(A). По одному примеру на (text, aspect); шаффл на уровне экземпляров, чтобы аспекты одного предложения реже попадали в один батч.
- AdamW, lr 2e-5, batch 16, max len 256, warmup 10%, linear decay, dropout 0.1, до 10 эпох, early stopping patience 3 по RMSE_VA на 10% валидации; seed 42, один прогон.
- Финал: train+dev объединены (внутренний 10% val для остановки).

## Абляции: что помогло / не помогло
- Формальных абляций нет (авторы признают: не сравнивали 2D-голову vs две скалярные, [CLS] vs aspect-aware pooling).
- Fine-tune vs few-shot LLM (80/20 split трейна, 6 примеров в промпте, T=0.1; RMSE_VA на eng_lap / eng_res / zho_lap / zho_res / zho_fin): XLM-R 1.1084 / 1.3402 / 0.8034 / 0.6727 / 0.5118; GPT-5.2 1.9663 / 1.9203 / 1.5825 / 1.7279 / 1.7311; LLaMA-3-70B 1.6243 / 1.6748 / 1.9249 / 1.9589 / 2.2312; LLaMA-4-Maverick 1.6987 / 1.7955 / 1.6480 / 1.7718 / 1.7858. Средний выигрыш 0.78 RMSE (~46%).
- Ошибки: [CLS]-over-smoothing — для "...skipping this place... Fido – insanely good coffee" предсказаны V 7.38/7.43/7.71 при gold 2.88/8.38/7.88 (глобальный тон предложения доминирует над аспектом).
- Смещение к положительному среднему: eng train mean V~6.1, A~6.8; у zho центрированнее (V~5.7, A~5.5). RMSE_VA в области V<3: 2.43 (rest) / 2.20 (laptop) против 1.09 / 1.08 при V in [7,9].
- Valence сложнее arousal в 4 из 5 датасетов (исключение zho_res).
- Размер train коррелирует с качеством (zho_res 6050 предл. и т.д.), но влияние качества аннотаций не проверялось.

## Идеи для нас
- Фиксируем обоснованный базис для ST1: даже XLM-R-base с sigmoid-масштабом [1,9] побеждает few-shot LLM и 14B QLoRA-бейзлайн; значит few-shot LLM как основной метод для регрессии не стоит (интерпретация).
- Воспроизводимое улучшение, которое авторы сами не сделали: aspect-span pooling / маркеры аспекта вместо [CLS] (проблема over-smoothing при нескольких аспектах).
- Обучать финальную модель на train+dev — дешёвый прирост данных (эффект не измерен авторами).
- Данные с дефицитом в области низкого valence — кандидат на аугментацию/взвешивание.
