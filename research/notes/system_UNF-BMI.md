# UNF-BMI (University of North Florida)
- Файл: papers/system_UNF-BMI.pdf (стр. 2540-2547) / код: не указан / Track A, только ST1 (DimASR), только английский (laptop, restaurant)
## TL;DR
- Два пути: ICL на Mistral-7B-Instruct с retrieval few-shot + "RDoC"-подсказки (счётчики полярных слов из крошечного лексикона) и fine-tune RoBERTa-base (125M) с multi-task (VA + вспомогательное предсказание RDoC-признаков).
- Fine-tune сильно лучше ICL (RMSE ~1.4 против 1.9-2.7); "RDoC" по сути маленькие лексиконные фичи, прирост от них в fine-tune не доказан (единый ST-вариант чуть лучше MT).
## Результаты
- Неофициальные тест-RMSE (среднее +- std по 3 запускам), laptop / restaurant: Baseline 1 (Kimi K2 Thinking, one-shot) 2.19 / 2.15; Baseline 2 (Qwen3-14B QLoRA) 2.81 / 2.64; ICL-FS 2.20+-0.042 / 2.37+-0.035; ICL-FS-CoT 2.62+-0.065 / 2.68+-0.015; ICL-FS-RDoC 1.93+-0.047 / 2.01+-0.015; FT-ST-RDoC 1.43+-0.011 / 1.37+-0.013; FT-MT-RDoC 1.44+-0.042 / 1.39+-0.034; ICL-FT-Ensemble 1.42+-0.040 / 1.37+-0.033.
- Лидерборд: FT-MT-RDoC 1.43 (laptop) / 1.39 (restaurant); ICL-FS-CoT 2.76 / 2.74. Ранг не указан. rus/ukr/tat: не участвовали.
## Метод
- Данные: laptop 4076 train / 200 val / 1000 test; restaurant 2284 / 200 / 1000; внешних данных нет; train делили 80/20 внутри.
- "RDoC"-сигналы: счётчик 9 позитивных (love, excellent, ..., perfect) и 8 негативных (terrible, ..., disgusting) слов; арousal-слова (high: excited, thrilled, energetic, amazed, surprised; low: bored, calm, tired, relaxed, sleepy); считаются из текста, не обучаются.
- ICL-FS-RDoC: k похожих примеров по cosine эмбеддингов, сходство взвешивается по совпадению RDoC-признаков; в примере: текст+аспект, сигналы, краткое reasoning, gold VA; temperature 0.1; ансамбль из 3 промптов (на лидерборде ансамбль не применён).
- FT-MT-RDoC: RoBERTa-base, max len 128, две 2-слойные FFN-головы (VA + auxiliary RDoC; ReLU, dropout 0.1); L = L_VA + 0.3*L_aux (MSE оба), вес 0.3 выбран без grid search.
- FT-ST-RDoC: счётчики дописаны в текст ("RDoC: pos=1 neg=0"), одна VA-голова 768->256->2, max len 150.
- Ансамбль ICL+FT: скалярный вес по val RMSE; оптимизатор уводил вес ICL к ~8-13%.
- Гиперпараметры fine-tune (lr, epochs): в извлечённом тексте не найдены / не указано.
## Абляции
- Помогло: RDoC-подсказки в ICL: 2.20 -> 1.93 (laptop), 2.37 -> 2.01 (restaurant); CoT без RDoC ухудшает (2.62/2.68).
- FT: RDoC как вход (ST) 1.43/1.37 против MT 1.44/1.39: разницы в пределах шума; сравнения без RDoC (plain RoBERTa) нет, поэтому вклад RDoC в FT не изолирован.
- Ансамбль ICL+FT: почти без выигрыша (1.42/1.37), модели ошибаются схоже.
- Анализ по силе сигнала: ICL-RDoC выигрыш больше при отсутствии ключевых слов (restaurant 1.95 -> 1.68, -0.27; при наличии -0.07; laptop -0.13). FT-MT: RMSE 0.64 (нет сигнала) -> 0.48 (2 слова); отрицательные слова убирают bias по valence (+0.20 -> +0.00), но RMSE arousal в этих случаях 1.17.
## Идеи для нас
- Ценность ограничена: RoBERTa-base ~1.4 на eng уступает сильным системам; ICL на 7B слабый (1.9-2.7), от LLM-ICL для VA-регрессии на малой модели ожидать нечего (интерпретация).
- Дешёвая идея: лексиконные счётчики как доп. признаки/auxiliary-цель; для rus потребуется русский лексикон (интерпретация, эффект не доказан).
- Подтверждает: Qwen3-14B QLoRA baseline организаторов (2.64 на eng-rest) слабый, fine-tune энкодера его бьёт.
