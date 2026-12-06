# Scmhl5 (Shenzhen University)
- Файл: papers/system_Scmhl5.pdf (стр. 1748-1754) / код: https://github.com/haohuanchen/UUA / Track A (ST1 регрессия; ST2/ST3 через GPT-4.1 пайплайн) + Track B (DimStance; основной полигон разработки)
## TL;DR
- Гетерогенный MoE (HMoE): DeBERTa-v3-large + Afro-XLMR-large с gated-fusion по [CLS], головы N(mu, sigma^2) с Gaussian NLL (uncertainty, "U") и FGM-adversarial на эмбеддингах ("A"). Отдельная модель на каждый язык/датасет.
- HMoE_UA лучший на rus/tat (по Track A) и на ряде языков Track B; ST2/ST3 слабые (GPT-4.1 extraction как bottleneck).
## Результаты
- Track A ST1, RMSE (финал после чистки кода): HMoE_UA: rus-rest 1.4172, tat-rest 2.0043, ukr-rest 1.5196, eng-rest 1.2941. Одиночные: DeB_UA rus 1.4609 / tat 2.3184 / ukr 1.5928; Afro_UA rus 1.5170 / tat 2.0689 / ukr 1.5815.
- Лидерборд ST1 (rank): rus-rest 1.4609 (9-е; финальный пересчёт 1.4172), tat-rest 2.0142 (12-е), ukr-rest 1.4732 (8-е), eng-rest 1.3168 (20-е), jpn-n 0.9292 (10-е), jpn-hot 0.6811 (10-е), zho-lap 0.7165 (11-е), zho-res 0.9838 (14-е). Для eng-lap и zho-n сабмиты не записались.
- ST2 (cF1, лидерборд, rank): rus-rest 0.3960 (15-е), tat-rest 0.3649 (12-е), ukr-rest 0.4267 (13-е), eng-rest 0.6127 (13-е).
- ST3 (cF1, rank): rus-rest 0.3138 (10-е), tat-rest 0.2629 (9-е), ukr-rest 0.3384 (9-е), eng-rest 0.5119 (16-е).
- Track B (DimStance), RMSE: HMoE_UA deu 1.4375 (4-е), eng 1.6612 (8-е), pcm 1.3697 (5-е; лидерборд 1.4072), swa 1.9391 (3-е), zho 0.6079 (лидерборд 0.6765, 8-е). Русского/украинского/татарского в Track B нет.
## Метод
- Формулировка VA: вход "[BOS] text [SEP] aspect [EOS]", VA нормируются в [-1, 1] (линейно), mu через Tanh, sigma через Softplus (двухголовый MLP), на выходе обратное масштабирование в [1, 9]; для инференса берётся fused mu.
- Gating: concat [CLS] обоих энкодеров -> MLP -> softmax (w1, w2); mu = w1*mu1 + w2*mu2, sigma аналогично.
- Loss: Gaussian NLL; FGM по word_embeddings обоих энкодеров, eps=1.0, обучение на clean + adversarial.
- Обучение: AdamW, константный LR 5e-6, batch 16 (8 для HMoE/HMoE_U, 4 для HMoE_A/HMoE_UA; RTX 4090 24GB), dropout 0.2, early stopping patience 5 по val RMSE, seed 42. Отдельная модель на язык.
- ST2/ST3: GPT-4.1 few-shot извлекает aspect/opinion/category (prompt в Appendix B), затем VA предсказывает модель ST1. Разброс между моделями ничтожный.
## Абляции (Track B RMSE; DeB / HMoE)
- HMoE vs одиночный: HMoE_UA лучший на deu 1.4375, eng 1.6612, pcm 1.3697; на swa лучше Afro_UA (1.9391 против 1.9426 у HMoE_UA); на zho лучший HMoE_A 0.6079.
- U (uncertainty) неоднозначен: на zho вредит (HMoE_A 0.6079 -> HMoE_UA 0.6737), DeB 0.6873 -> DeB_U 0.6765 помогает чуть; на pcm эффект виден только в комбинации UA (HMoE 1.5083 -> UA 1.3697).
- A (FGM) стабильно помогает: HMoE deu 1.5566 -> HMoE_A 1.4688, eng 1.7877 -> 1.6872.
- ST2/ST3: с gold-экстракцией cF1 ~0.85-0.95 vs 0.27-0.61 с GPT-4.1: bottleneck - извлечение, не VA-регрессия.
## Идеи для нас
- FGM на эмбеддингах дёшев и стабилен (+ ~0.1 RMSE на deu/eng в Track B); можно добавить к нашей модели (интерпретация).
- Gaussian NLL помогает не везде; проверять на валидации по языку.
- Для tat Afro-XLMR (2.0689) заметно лучше DeB (2.3184), для rus/ukr разница мала: мультиязычный энкодер вместо английского DeBERTa; ансамбль/гейтинг даёт ещё немного.
- Для ST2/ST3 главный рычаг - качество extraction, а не VA-регрессия.
