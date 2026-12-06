# RPI (Rensselaer Polytechnic Institute)
- Файл: research/papers/system_RPI.pdf (SemEval-2026 Task 3, стр. 3218–3224) / код/веса: https://github.com/modim2rpi/dimabsa_rpi / Track A, только ST1 DimASR, все 6 языков, 10 пар язык-домен

## TL;DR
- Two-stage coarse-to-fine: два LoRA-Qwen3-8B (отдельно valence и arousal) предсказывают грубые дискретные бины 1–8 (V) и 3–8 (A) + вероятностные признаки; затем multilingual-e5-large-instruct (joint VA регрессор) получает эти признаки текстом в промпте и выдаёт непрерывные VA.
- Ключевой факт: Joint-модель с распределительными признаками LLM даёт +35% PCC-A против раздельных V/A моделей, но на rus/ukr/tat раздельные модели оказались лучше по RMSE.

## Результаты (test, RMSE_VA)
- Macro avg по 10 парам: 1.097 (посчитано авторами); по codabench: 1.20.
- RUS-rest: 1.485 (PCC-V 0.905, PCC-A 0.622); бейзлайны Kimi-K2 1.777, Qwen3-14B 2.153.
- UKR-rest: 1.549 (PCC-V 0.891, PCC-A 0.595); Kimi 1.781. TAT-rest: 1.780 (codabench; свои расчёты 1.784), PCC-V 0.784, PCC-A 0.522; Kimi 1.938, Qwen 2.637.
- ENG lap 1.283, rest 1.201; JPN fin 0.825, hotel 0.641; ZHO fin 0.540, lap 0.701, rest 0.960.

## Метод
- LLM-стадия: Qwen3-8B + LoRA (r=16, alpha=32, dropout 0.05, на q,k,v,o,gate,up,down), промпт с языком, доменом, текстом, аспектом, токен <ANS> и логиты только по цифрам; 3 эпохи, lr 3e-5, batch 48, max len 384, weighted sampler по языку и бинам.
- Valence loss: CE (жёсткий цель = round(v) в 1..8) + 0.25·MSE(E[d], v). Arousal loss: soft CE с гауссовым сглаживанием таргета (sigma 0.8, бины 3..8) + 0.4·MSE(E[d], a). Бин A/B/C: <3 / 3..<6 / >=6.
- Признаки из LLM: цифра, ожидание E[d], вероятности бинов pA,pB,pC (для A — pLow), confidence, margin, энтропия; непрерывные признаки дискретизируются в бакеты (чтобы энкодер не переобучался на точные значения LLM).
- Энкодер: multilingual-e5-large-instruct (1024d), вход в instruction-стиле (Lang, Domain, признаки, Aspect, Text), mean-pooling -> Linear-GELU-Dropout 0.1 -> две головы V и A, y = 1 + 8·sigmoid(z) + вспомогательные 3-классовые bin-головы.
- Loss энкодера: SmoothL1 (beta 0.5) для V и A + 0.15·CE по бинам; AdamW lr 2e-5, wd 0.01, warmup 6%, batch 64, language-balanced sampling.
- Финал: энкодер обучен на train+dev (90/10 внутренняя валидация); null-аспекты заменены на "general sentiment". Размер всего пайплайна: 2×8B + 560M.

## Абляции (test; E5-VA joint vs Separate V+A)
- Separate V+A: два E5, обучены на огрублённой GT-разметке, на тесте получают LLM-бины.
- Macro: RMSE 1.097 vs 1.134; PCC-A 0.619 vs 0.459; PCC-V 0.877 vs 0.871. Joint лучше на 7 из 10 пар.
- Раздельные лучше на: RUS 1.370 vs 1.485; UKR 1.391 vs 1.549; TAT 1.741 vs 1.780 (т.е. joint хуже на всех трёх целевых языках). Авторы связывают это с переобучением joint на богатые ресурсами языки; предлагают комбинировать подходы.
- Другие абляции (разные LLM, лоссы, отказ от LLM-признаков) не проводились (признано в Limitations); вклад самих LLM-признаков отдельно от joint-обучения не изолирован.

## Идеи для нас
- Для rus/ukr/tat (по ablation) выигрывала схема раздельных V и A энкодеров — стоит проверить на rus-rest (интерпретация).
- LLM как soft prior: вероятностный вывод по цифрам + E[d] + энтропия как признаки; soft CE с гауссовым сглаживанием для arousal — готовый рецепт (A доходит минимум до 3).
- Факт про данные: arousal в train не опускается ниже 3 — можно ограничить выход/классы (интерпретация: и в нашей голове).
- Результат на rus (1.485) не рекорд; компромисс размер/качество — 2×8B на инференсе тяжелее простого энкодера.
