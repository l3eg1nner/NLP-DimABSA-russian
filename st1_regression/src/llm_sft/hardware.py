"""Resolve a Colab hardware profile before beginning an experiment."""
from pathlib import Path
import shutil

from .config import CPU_STAGES

GIB = 1024 ** 3
PROFILES = {
    "a100": (36, (8, 0), "BF16 LoRA"),
    "l4": (20, (8, 0), "NF4 QLoRA + BF16"),
    "t4": (14, (7, 5), "NF4 QLoRA + FP16 with loss scaling"),
}


def resolve_profile(requested, stage):
    if stage in CPU_STAGES:
        if requested not in {"auto", "cpu"}:
            raise ValueError(f"Этап {stage:02d} обрабатывает сохранённые предсказания на CPU.")
        return "cpu"
    if requested in PROFILES or requested == "cpu":
        return requested
    if requested != "auto":
        raise ValueError(f"Неизвестный GPU_PROFILE: {requested}")
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU не обнаружен. Выберите A100, L4 или T4 в Colab.")
    name = torch.cuda.get_device_name(0).upper()
    for profile in PROFILES:
        if profile.upper() in name:
            return profile
    raise RuntimeError(f"GPU {name} не распознан. Укажите совместимый GPU_PROFILE в первой ячейке.")


def gpu_status(profile, stage):
    import torch

    if not torch.version.cuda or not torch.cuda.is_available():
        raise RuntimeError("PyTorch не видит CUDA GPU. Выберите A100, L4 или T4 в Colab.")
    device = torch.cuda.get_device_properties(0)
    vram, architecture, precision = PROFILES[profile]
    if ((device.major, device.minor) < architecture or
            (profile != "t4" and not torch.cuda.is_bf16_supported())):
        raise RuntimeError(f"{device.name} несовместим с профилем {profile} ({precision}). "
                           "Выберите auto или совместимый GPU. Параметры обучения не были изменены.")
    free, _ = torch.cuda.mem_get_info(0)
    if min(device.total_memory, free) < vram * GIB:
        raise RuntimeError(f"{profile}: требуется {vram} GiB свободной VRAM, "
                           f"на {device.name} доступно {free / GIB:.1f} GiB. "
                           "Перезапустите Colab или выберите GPU с большей памятью.")
    disk = shutil.disk_usage(Path.cwd()).free
    min_disk = 40 if stage == 3 else 24
    if disk < min_disk * GIB:
        raise RuntimeError(f"Нужно {min_disk} GiB свободного локального диска для весов и артефактов. "
                           f"Доступно {disk / GIB:.1f} GiB.")
    # Exercise CUDA and, for NF4, the installed bitsandbytes kernel before a model download.
    dtype = torch.float16 if profile == "t4" else torch.bfloat16
    try:
        sample = torch.ones((1, 64), device="cuda", dtype=dtype)
        if profile != "a100":
            from bitsandbytes.nn import Linear4bit

            layer = Linear4bit(64, 64, compute_dtype=dtype, quant_type="nf4").to("cuda")
            layer(sample)
        else:
            sample @ sample.T
        torch.cuda.synchronize()
    except (RuntimeError, ImportError, OSError) as exc:
        raise RuntimeError(f"Пробная операция CUDA для {profile} завершилась ошибкой: {exc}") from exc
    return {"gpu": device.name, "vram_bytes": device.total_memory, "vram_free_bytes": free,
            "cuda": torch.version.cuda, "compute_capability": [device.major, device.minor],
            "precision": precision}
