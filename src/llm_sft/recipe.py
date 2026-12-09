"""Fixed training recipe from the direction 01 plan."""


def training_recipe(method):
    rank = 8 if method == "generation" else 16
    return {"lora_rank": rank, "lora_alpha": 2 * rank, "lora_dropout": .05,
            "lora_lr": 1e-4, "head_lr": 1e-3, "head_dropout": .1,
            "weight_decay": .01, "warmup_fraction": .1, "max_gradient_norm": 1.0,
            "huber_beta": .5}
