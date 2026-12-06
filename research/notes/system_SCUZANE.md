# SCUZANE (Sichuan University)
- Файл: papers/system_SCUZANE.pdf (SemEval-2026 Task 3, стр. 1992-1996) / код: не указан / Track A, только ST1 (DimASR), все 6 языков и все домены
## TL;DR
- Энкодер DeBERTa-v3-large (одна модель на все языки, как заявлено в таблице) + prompt "Aspect: X. Intensity of valence and arousal: text", fusion CLS из последних 4 слоёв, multi-sample dropout, R-Drop и регрессионный supervised contrastive loss.
- Лосс = 0.3 MSE + 0.7 CCC. Результаты середняк (rank 7-22 из 20-40); абляций НЕТ.
## Результаты (RMSE test, rank)
- eng-laptop 1.4242 (21/36); eng-rest 1.3483 (22/40)
- jpn-finance 0.9580 (12/23); jpn-hotel 0.7129 (11/22)
- **rus-rest 1.5572 (11/24)**, PCC-V 0.8969, PCC-A 0.6073
- **ukr-rest 1.5730 (11/20)**, PCC-V 0.8891, PCC-A 0.5930
- **tat-rest 2.3199 (19/22)**, PCC-V 0.5707, PCC-A 0.2698 (очень плохо)
- zho-finance 0.5117 (7/21); zho-laptop 0.6981 (9/24); zho-rest 0.9636 (9/25)
- Сравнение с LLM-базлайнами (zero-shot, судя по всему): Kimi-K2 Thinking / Qwen-3 14B: rus 1.7768 / 2.1528; ukr 1.7805 / 2.2121; tat 1.938 / 2.6367 (на tat Kimi-K2 ЛУЧШЕ их модели, 1.938 < 2.3199); eng-rest 2.1461 / 2.6427.
## Метод
- Вход: prompt-пара (аспект + текст), max len 128; выход [V, A] линейным регрессором без явного сигмоида/масштаба (не указано).
- h_fused = 1/4 * sum CLS из слоёв 21-24 (в тексте "weighted pooling", формула с равными весами 1/4).
- Multi-sample dropout: 5 масок p=0.2 + общий линейный регрессор.
- R-Drop: два прохода, MSE между двумя предсказаниями, вес 1.0.
- Контрастный loss: вес пары w_ij = exp(-||y_i - y_j||_2) в VA-пространстве, косинусная схожесть, температура tau (значение не указано), вес 0.2.
- L_total = L_reg + 1.0*L_rdrop + 0.2*L_contrast; L_reg = 0.3 MSE + 0.7 CCC.
- Обучение: AdamW, wd 0.01, batch 32, 15 эпох, warmup 0.1, linear schedule; LR backbone 1e-5, head 5e-5; early stopping patience 15 по avg PCC на валидации.
- Мультиязычность: как обучали на rus/ukr/tat (одна мультиязычная модель или отдельные) не указано; DeBERTa-v3-large англоязычная, что, вероятно, объясняет слабый tat (интерпретация).
## Абляции
- Не проводились: отдельных абляций вклада R-Drop/контраста/CCC нет, только заявление в тексте. Сравнение только с LLM-базлайнами.
## Идеи для нас
- Лосс 0.3 MSE + 0.7 CCC и R-Drop дёшевы, можно попробовать как добавку к нашей регрессии (интерпретация: эффект неизвестен, абляций нет).
- Не копировать целиком: результат rus/ukr посредственный (11 место), tat почти провал; англ. DeBERTa не подходит для tat/rus.
- Zero-shot Kimi-K2 на tat (1.938) сильнее, чем fine-tuned DeBERTa: показывает, что для tat нужна мультиязычная/LLM-основа.
