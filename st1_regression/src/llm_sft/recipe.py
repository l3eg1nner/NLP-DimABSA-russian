"""Fixed training recipe shared by all trained models."""


def training_recipe():
    return {"lora_rank": 16, "lora_alpha": 32, "lora_dropout": .05,
            "lora_lr": 1e-4, "head_lr": 1e-3, "head_dropout": .1,
            "weight_decay": .01, "warmup_fraction": .1, "max_gradient_norm": 1.0,
            "huber_beta": .5}
