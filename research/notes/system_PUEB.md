# PUEB-DimASR (Poznan University of Economics and Business)
- Файл: research/papers/system_PUEB.pdf (SemEval-2026 Task 3, стр. 361–366) / код: https://github.com/OskarRiewe/SemEval2026_PUEB_DimASR / Track A, только ST1 DimASR, все 6 языков (отдельная модель на язык)

## TL;DR
- mdeberta-v3-base + 2 слоя GCN по dependency-дереву spaCy; исследуют «mean-regression trap» (MSE схлопывает дисперсию предсказаний) и предлагают hybrid-лосс MSE + (1 - CCC).
- GCN стабильно лучше базовой deBERTa на всех языках; Hybrid-лосс даёт лучший RMSE для rus/tat/ukr и заметно лучше разнообразие (Div) предсказаний.

## Результаты (5-fold CV, официальный train; финальные числа отличаются от сабмита)
- Таблица 5, лучший RMSE (GCN-deBERTa): ENG 0.876 (MSE), ZHO 0.546 (MSE), JPN 0.673 (MSE), RUS 1.136 (Hybrid), TAT 1.207 (Hybrid), UKR 1.178 (Hybrid).
- RUS GCN Hybrid: V-RMSE 1.280, A-RMSE 0.970, V-Div 85.9%, A-Div 64.1%. Для сравнения RUS deBERTa MSE: 1.173; GCN MSE: 1.166.
- Div arousal при MSE: 41.6% (TAT, baseline), 43.6% (RUS, baseline) -> сильный коллапс.
- Официальный лидерборд (сабмит прежней версии, Таблица 4): RUS rest 2.2749, TAT 2.3347, UKR 2.2589, ENG lap 1.7587 / rest 1.7011, JPN fin 1.4505 / hotel 1.2827, ZHO fin 0.8179 / lap 1.1343 / rest 1.2405. Эти числа сильно хуже таблицы 5, причина (шкала/CV vs test/смена гиперпараметров) в статье не объяснена; в таблице 5 не указано, что это CV, а не test, напрямую сравнивать с лидербордом нельзя.

## Метод
- Backbone: mdeberta-v3-base; [CLS] -> LayerNorm -> Linear -> sigmoid, масштаб на [1,9] (2 выхода V,A).
- Вход: текст + аспект (формат пары не уточнён).
- GCN: граф из dependency-дерева spaCy (ru_core_news_sm, uk_core_news_sm, для tat только xx_ent_wiki_sm — мультиязычная, без реального парсера), метки связей отброшены, только бинарные рёбра, двунаправленные; все сабворды головы связаны со всеми сабвордами зависимого; [CLS] связан со всеми не-pad токенами (глобальный агрегатор). 2 GCN-слоя, затем пулинг по [CLS].
- Гиперпараметры: AdamW, 5 эпох, batch 64, lr 1e-5 (backbone), 2e-5 (GCN/голова), warmup 0.1, seed 42; 5-fold CV; 2xRTX A4500 + RTX 2000 Ada.
- Лосс: MSE, CCC (1 - CCC) или Hybrid = MSE + (1 - CCC).

## Абляции (RMSE, rus/tat/ukr; baseline = deBERTa без GCN)
- RUS: baseline MSE 1.173 / CCC 1.354 / Hybrid 1.189; GCN MSE 1.166 / CCC 1.267 / Hybrid 1.136.
- TAT: baseline MSE 1.227 / CCC 1.387 / Hybrid 1.248; GCN MSE 1.220 / CCC 1.319 / Hybrid 1.207.
- UKR: baseline MSE 1.210 / CCC 1.362 / Hybrid 1.203; GCN MSE 1.197 / CCC 1.242 / Hybrid 1.178.
- ENG: baseline MSE 0.900; GCN MSE 0.876 (Hybrid 0.897). ZHO: 0.555 -> 0.546 (MSE). JPN: 0.681 -> 0.673.
- Чистый CCC всегда хуже по RMSE (на ~0.08–0.19), но даёт Div ~100%; Hybrid — компромисс.
- Выигрыш GCN небольшой (порядка 0.007–0.03 RMSE), мульти-сидов/значимости нет.

## Идеи для нас
- Hybrid MSE + (1 - CCC) как дешёвое добавление к лоссу: на rus/tat/ukr даёт ~0.03 RMSE и лучше раскрывает диапазон arousal (интерпретация: может помочь и с PCC-A).
- Диагностировать Div (std предсказаний / std золота) для arousal; для небольших корпусов (1240 предложений на rus/tat/ukr) схлопывание сильное.
- GCN по spaCy даёт малый прирост и требует парсера; для tat парсера нет — приоритет низкий (интерпретация).
- Осторожность: расхождение цифр с лидербордом (2.27 vs 1.17 для rus) — не использовать как ориентир метрики.
