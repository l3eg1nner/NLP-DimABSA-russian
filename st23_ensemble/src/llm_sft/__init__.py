"""Дообучение LLM с LoRA и генерация ответов для DimABSA ST2 и ST3 (рецепт nchellwig).

Обучение и генерация запускаются отдельными процессами: python -m llm_sft.train CONFIG.json и
python -m llm_sft.generate CONFIG.json, итог считает python -m llm_sft.finalize CONFIG.json.
"""
