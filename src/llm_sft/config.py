"""Параметры запуска и профили видеокарт. Только стандартная библиотека: модуль нужен и ядру Colab."""
from __future__ import annotations

import dataclasses
import hashlib
import json
import subprocess
from dataclasses import dataclass, field
from pathlib import Path

NCHELLWIG_COMMIT = "069f626bcff409f58dde23fd252237aa9cf27255"
HELPER_SHA256 = "50c21b589c649e566e46786f6bd364fc4d6d1e70a2e45425e349922c28ee22ef"
DIMABSA_COMMIT = "bdc93be1224106ae7d3eb95739c02a76ed4ae8a1"

# Ключ модели -> репозиторий HF, коммит, семейство шаблона чата.
# lora_params — число параметров LoRA при r=64 (расчёт по config.json), нужно для оценки места на Диске.
# own_loss — потери считаем сами по скрытым состояниям: forward Gemma3 в transformers не учитывает num_items_in_batch.
MODELS = {
    "mistral-small-3.2-24b": {
        "repo": "unsloth/Mistral-Small-3.2-24B-Instruct-2506-bnb-4bit",
        "revision": "07735581e6480b532be5e8433813df15108cb66a", "family": "mistral",
        "lora_params": 369_623_040, "own_loss": False},
    "gemma-3-27b": {
        "repo": "unsloth/gemma-3-27b-it-bnb-4bit",
        "revision": "c08b2ba63738aa8cfc60f06741d6356ef4e60b3f", "family": "gemma",
        "lora_params": 454_066_176, "own_loss": True},
}

# Опубликованный cF1 на test: 15 ответов, среднее по 5 сидам инференса одной модели (таблица 7 статьи).
PUBLISHED_CF1 = {
    ("mistral-small-3.2-24b", "rus", "restaurant", 2): 0.5745,
    ("mistral-small-3.2-24b", "rus", "restaurant", 3): 0.5287,
    ("gemma-3-27b", "rus", "restaurant", 2): 0.5640,
    ("gemma-3-27b", "rus", "restaurant", 3): 0.5096,
}

ADAPTER_CHECK = "adapter_check.json"  # лежит в папке ответов: действует ли адаптер в vLLM
CODE_VERSION = "code_version.json"  # лежит рядом с src/: хэш и коммит, см. runner.code_version

DATA_MODES = {"train_dev": ("train", "dev"), "train_only": ("train",)}
BASE_VOTES = 15  # столько ответов у авторов и в эксперименте 02; метрику при этом числе считаем всегда


@dataclass
class RunConfig:
    experiment: str = "02_reproduce_mistral_st2"
    smoke_test: bool = False
    # Модель и данные
    model_key: str = "mistral-small-3.2-24b"
    subtask: int = 2
    lang: str = "rus"
    domain: str = "restaurant"
    data_mode: str = "train_dev"
    eval_splits: list = field(default_factory=lambda: ["test"])
    # Обучение (значения из train_llm.py и llm.py авторов)
    seed: int = 0
    epochs: int = 5
    effective_batch: int = 16
    learning_rate: float = 2e-4
    weight_decay: float = 0.001
    warmup_steps: int = 5
    max_grad_norm: float = 1.0
    max_seq_length: int = 1024
    lora_r: int = 64
    lora_alpha: int = 16
    optim: str = "adamw_8bit"
    backend: str = "unsloth"
    # Генерация
    gen_seed: int = 0
    n_samples: int = 15
    temperature: float = 0.8
    max_new_tokens: int = 512
    max_model_len: int = 1024
    gen_chunk_examples: int = 128
    require_adapter_effect: bool = True  # False — только предупредить, если vLLM отвечает как базовая модель
    # Чекпойнты
    checkpoint_minutes: float = 30.0
    checkpoint_every_steps: int = 0  # 0 — только по времени
    keep_last_checkpoint: bool = False  # после проверенной загрузки адаптера состояние оптимизатора не нужно
    use_yadisk: bool = True
    yadisk_dir: str = "nlp-project-DimABSA"  # папка на Яндекс Диске от корня; не меняйте после начала запуска
    train_without_upload: bool = False  # True — обучать, даже если Диск не принимает файлы: обрыв сеанса сотрёт обучение
    # Быстрый режим
    smoke_train_examples: int = 48
    smoke_epochs: int = 2
    smoke_eval_examples: int = 8
    smoke_samples: int = 3
    smoke_longest: bool = False  # быстрая проверка на самых длинных примерах train: так проверяется пик видеопамяти
    # Пути
    work_dir: str = "/content/dimabsa_runs"
    models_dir: str = "/content/models"
    external_dir: str = "/content/external"

    def __post_init__(self):
        if self.model_key not in MODELS:
            raise ValueError(f"model_key: {self.model_key!r}, есть {sorted(MODELS)}")
        if self.data_mode not in DATA_MODES:
            raise ValueError(f"data_mode: {self.data_mode!r}, есть {sorted(DATA_MODES)}")
        if self.subtask not in (2, 3):
            raise ValueError("subtask: 2 или 3")
        bad = set(self.eval_splits) - {"dev", "test"}
        if bad or not self.eval_splits:
            raise ValueError(f"eval_splits: допустимы dev и test, получено {self.eval_splits}")
        if set(self.eval_splits) & set(DATA_MODES[self.data_mode]):
            raise ValueError(f"В режиме {self.data_mode} модель обучается на dev, оценивать на нём нельзя")
        if self.backend not in ("unsloth", "hf"):
            raise ValueError("backend: unsloth или hf")
        self.yadisk_dir = self._normalize_yadisk_dir(self.yadisk_dir)
        if self.smoke_test:
            self.epochs = min(self.epochs, self.smoke_epochs)
            self.n_samples = min(self.n_samples, self.smoke_samples)
            self.checkpoint_every_steps = 2
            self.gen_chunk_examples = min(self.gen_chunk_examples, 4)

    @staticmethod
    def _normalize_yadisk_dir(value: str) -> str:
        raw = value
        if "\\" in raw:
            raise ValueError(f"yadisk_dir: обратный слэш не допускается, используйте /: {raw!r}")
        value = raw.strip()
        if value.startswith("disk:/"):
            value = value[len("disk:/"):]
        value = value.strip().strip("/").strip()
        if not value:
            raise ValueError(f"yadisk_dir: пустое значение {raw!r}, укажите папку, например nlp-project-DimABSA")
        if ".." in value.split("/"):
            raise ValueError(f"yadisk_dir: «..» в пути не допускается: {raw!r}")
        return value

    # ---------- Имена и пути ----------
    @property
    def model(self) -> dict:
        return MODELS[self.model_key]

    @property
    def run_name(self) -> str:
        name = f"{self.model_key}_{self.lang}-{self.domain}_st{self.subtask}_{self.data_mode}_seed{self.seed}"
        return name + ("_smoke" if self.smoke_test else "")

    @property
    def remote_root(self) -> str:
        return f"{self.yadisk_dir}/{self.experiment}/{self.run_name}"

    @property
    def run_dir(self) -> Path:
        return Path(self.work_dir) / self.experiment / self.run_name

    @property
    def answers_name(self) -> str:
        return f"answers_genseed{self.gen_seed}"

    @property
    def vote_sizes(self) -> list[int]:
        """По скольким первым ответам голосовать: 15 и, если ответов больше, все."""
        return sorted({min(BASE_VOTES, self.n_samples), self.n_samples})

    @property
    def base_model_dir(self) -> Path:
        return Path(self.models_dir) / self.model["repo"].split("/")[-1]

    @property
    def helper_path(self) -> Path:
        return Path(self.external_dir) / "nchellwig-dimabsa" / "helper.py"

    @property
    def track_a_dir(self) -> Path:
        return Path(self.external_dir) / "DimABSA2026" / "task-dataset" / "track_a"

    @property
    def eval_script(self) -> Path:
        return Path(self.external_dir) / "DimABSA2026" / "evaluation_script" / "metrics_subtask_1_2_3.py"

    def disk_need_bytes(self, has_checkpoint: bool = False, has_adapter: bool = False) -> int:
        """Сколько свободного места нужно на Диске (расчёт).

        Чекпойнт: веса float32 (4 байта на параметр) и два 8-битных момента AdamW (2 байта). Старый удаляется
        после проверки нового, поэтому одновременно лежат два. Итоговый адаптер bf16: 2 байта на параметр.
        """
        has_adapter = has_adapter and not self.smoke_test  # быстрая проверка удалит его и обучит заново
        n = self.model["lora_params"] * self.lora_r / 64
        new_checkpoints = 0 if has_adapter else (1 if has_checkpoint else 2)
        adapter = 0 if has_adapter or new_checkpoints == 2 else 2 * n  # при двух чекпойнтах пик даёт не адаптер
        return int(new_checkpoints * 6 * n + adapter + 0.2e9)

    # ---------- Что нельзя менять при продолжении ----------
    def train_identity(self) -> dict:
        """Физического батча и карты здесь нет: они могут меняться между запусками."""
        keys = ("smoke_test", "model_key", "subtask", "lang", "domain", "data_mode", "seed", "epochs",
                "effective_batch", "learning_rate", "weight_decay", "warmup_steps", "max_grad_norm",
                "max_seq_length", "lora_r", "lora_alpha", "optim", "backend")
        identity = {**{k: getattr(self, k) for k in keys}, "revision": self.model["revision"],
                    "helper_sha256": HELPER_SHA256, "data_commit": DIMABSA_COMMIT}
        if self.smoke_test and self.smoke_longest:  # только здесь: у основных запусков сведения те же, что раньше
            identity["smoke_longest"] = True
        return identity

    def gen_identity(self, adapter_sha256: str) -> dict:
        """n_samples здесь нет: к 15 ответам можно добавить новые, не пересчитывая старые."""
        keys = ("smoke_test", "model_key", "subtask", "lang", "domain", "gen_seed", "temperature",
                "max_new_tokens", "max_model_len")
        return {**{k: getattr(self, k) for k in keys}, "revision": self.model["revision"],
                "adapter_sha256": adapter_sha256, "helper_sha256": HELPER_SHA256}

    def to_dict(self) -> dict:
        return dataclasses.asdict(self)

    def save(self, path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_text(json.dumps(self.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path) -> "RunConfig":
        return cls(**json.loads(Path(path).read_text(encoding="utf-8")))


def digest(obj) -> str:
    return hashlib.sha256(json.dumps(obj, ensure_ascii=False, sort_keys=True).encode()).hexdigest()


def check_identity(saved: dict, current: dict, what: str) -> None:
    diff = {k: (saved.get(k), current.get(k)) for k in saved.keys() | current.keys()
            if saved.get(k) != current.get(k)}
    if diff:
        raise RuntimeError(f"{what} получен с другими параметрами, продолжать нельзя (было, стало): {diff}")


# ---------- Видеокарты ----------
@dataclass(frozen=True)
class GpuProfile:
    name: str
    min_gib: float
    physical_batch: int
    vllm_memory_utilization: float
    vllm_max_num_seqs: int
    vllm_enforce_eager: bool
    vllm_max_num_batched_tokens: int | None = None


# Порядок важен: берётся первый профиль, которому хватает памяти карты. На 40 ГБ и больше Mistral и Gemma
# работают с одинаковыми настройками.
PROFILES = (
    GpuProfile("96gb", 90, 8, 0.90, 512, False),   # G4, RTX PRO 6000
    GpuProfile("80gb", 75, 8, 0.90, 512, False),   # A100 80 ГБ
    GpuProfile("40gb", 38, 4, 0.90, 256, False),   # A100 40 ГБ
    GpuProfile("24gb", 21.5, 2, 0.90, 96, True),   # L4; при нехватке памяти батч сам уменьшится до 1
)
# Gemma на L4 проверена в эксперименте 03: пик обучения 20.6 ГиБ из 22, 41 с на шаг, обучение около 4.5 ч;
# генерация с этими настройками vLLM около 1.1 ответа/с, с прежними (0.95, 4 ответа) было около 0.13.
GEMMA_24GB = GpuProfile("24gb-gemma", 21.5, 1, 0.98, 32, True, vllm_max_num_batched_tokens=8192)
GEMMA_24GB_NOTE = (
    "Gemma-3-27B на L4 помещается, но долго: батч 1, 41 с на шаг, обучение около 4.5 ч, весь запуск около 7.5 ч "
    "(Mistral около 5.3 ч). Два запуска могут не уложиться в один 12-часовой сеанс; на G4 или A100 быстрее.")
# ST3 (эксперимент 05): примеры длиннее в 1.24 раза, самый длинный 803 токена против 677. Цифры — оценка по замерам ST2.
GEMMA_24GB_NOTE_ST3 = (
    "Gemma-3-27B на L4 помещается в ST2, но долго; для ST3 память не проверена (самый длинный пример 803 токена против 677). "
    "Оценка для ST3: батч 1, обучение около 5.5 ч, весь запуск около 9–9.5 ч (Mistral около 6 ч). "
    "На G4 или A100 быстрее.")


def gemma_24gb_note(subtask: int) -> str:
    return GEMMA_24GB_NOTE_ST3 if subtask == 3 else GEMMA_24GB_NOTE
NO_BF16 = ("T4", "P100", "V100", "P4", "K80")


def select_profile(gpu_name: str, total_gib: float, cfg: RunConfig | None = None) -> GpuProfile:
    """Без cfg — профиль для Mistral."""
    if any(x in gpu_name.replace("-", " ").split() for x in NO_BF16):
        raise RuntimeError(
            f"{gpu_name} не поддерживается: нет аппаратного bf16, а 4-битной модели на 24–27B параметров не "
            "хватит памяти. Выберите в Colab G4, A100 или L4 (Среда выполнения → Сменить среду выполнения).")
    profile = next((p for p in PROFILES if total_gib >= p.min_gib), None)
    if profile is None:
        raise RuntimeError(f"{gpu_name}: {total_gib:.1f} ГиБ мало, нужно не меньше 21.5 ГиБ (L4, A100 или G4)")
    if profile.name == "24gb" and cfg is not None and cfg.model["family"] == "gemma":
        return GEMMA_24GB
    return profile


def detect_gpu() -> tuple[str, float]:
    """Имя и память карты через nvidia-smi, чтобы не занимать видеопамять ядром ноутбука."""
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, check=True).stdout.strip().splitlines()[0]
    except (OSError, subprocess.CalledProcessError, IndexError):
        raise RuntimeError("Видеокарта не найдена: выберите среду выполнения с GPU (G4, A100 или L4)") from None
    name, mib = out.rsplit(",", 1)
    return name.strip(), float(mib) / 1024


def current_profile(cfg: RunConfig) -> GpuProfile:
    return select_profile(*detect_gpu(), cfg)
