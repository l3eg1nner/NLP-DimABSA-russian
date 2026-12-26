"""LoRA fine-tuning of LLMs and answer generation for DimABSA ST2 and ST3 (recipe of nchellwig).

Training and generation run as separate processes: python -m llm_sft.train CONFIG.json and
python -m llm_sft.generate CONFIG.json, the result is computed by python -m llm_sft.finalize CONFIG.json.
"""
