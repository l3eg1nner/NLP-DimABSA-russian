"""Run parameters and GPU profiles. Standard library only: the module is also used by the kernel of Colab."""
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

# Model key -> HF repository, commit, chat template family.
# lora_params — number of LoRA parameters at r=64 (computed from config.json), needed to estimate disk space.
# own_loss — the loss is computed here from hidden states: the Gemma3 forward in transformers ignores num_items_in_batch.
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

# Published cF1 on test: 15 answers, mean over 5 inference seeds of one model (Table 7 of the paper).
PUBLISHED_CF1 = {
    ("mistral-small-3.2-24b", "rus", "restaurant", 2): 0.5745,
    ("mistral-small-3.2-24b", "rus", "restaurant", 3): 0.5287,
    ("gemma-3-27b", "rus", "restaurant", 2): 0.5640,
    ("gemma-3-27b", "rus", "restaurant", 3): 0.5096,
}

ADAPTER_CHECK = "adapter_check.json"  # stored in the answers folder: whether the adapter is active in vLLM
CODE_VERSION = "code_version.json"  # stored next to src/: hash and commit, see. runner.code_version

DATA_MODES = {"train_dev": ("train", "dev"), "train_only": ("train",)}
BASE_VOTES = 15  # number of answers used by the authors and in experiment 02; the metric is always computed for it


@dataclass
class RunConfig:
    experiment: str = "02_reproduce_mistral_st2"
    smoke_test: bool = False
    # Model and data
    model_key: str = "mistral-small-3.2-24b"
    subtask: int = 2
    lang: str = "rus"
    domain: str = "restaurant"
    data_mode: str = "train_dev"
    eval_splits: list = field(default_factory=lambda: ["test"])
    # Training (values from train_llm.py and llm.py of the authors)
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
    # Generation
    gen_seed: int = 0
    n_samples: int = 15
    temperature: float = 0.8
    max_new_tokens: int = 512
    max_model_len: int = 1024
    gen_chunk_examples: int = 128
    require_adapter_effect: bool = True  # False — only warn if vLLM answers as the base model
    # Checkpoints
    checkpoint_minutes: float = 30.0
    checkpoint_every_steps: int = 0  # 0 — by time only
    keep_last_checkpoint: bool = False  # the optimizer state is not needed after a verified upload of the adapter
    use_yadisk: bool = True
    yadisk_dir: str = "nlp-project-DimABSA"  # folder on Yandex Disk from its root; do not change after a run has started
    train_without_upload: bool = False  # True — train even if Yandex Disk rejects files: a session break then loses the training
    # Smoke test
    smoke_train_examples: int = 48
    smoke_epochs: int = 2
    smoke_eval_examples: int = 8
    smoke_samples: int = 3
    smoke_longest: bool = False  # smoke test on the longest train examples: checks the peak GPU memory
    # Paths
    work_dir: str = "/content/dimabsa_runs"
    models_dir: str = "/content/models"
    external_dir: str = "/content/external"

    def __post_init__(self):
        if self.model_key not in MODELS:
            raise ValueError(f"model_key: {self.model_key!r}, available {sorted(MODELS)}")
        if self.data_mode not in DATA_MODES:
            raise ValueError(f"data_mode: {self.data_mode!r}, available {sorted(DATA_MODES)}")
        if self.subtask not in (2, 3):
            raise ValueError("subtask: 2 or 3")
        bad = set(self.eval_splits) - {"dev", "test"}
        if bad or not self.eval_splits:
            raise ValueError(f"eval_splits: dev and test are allowed, got {self.eval_splits}")
        if set(self.eval_splits) & set(DATA_MODES[self.data_mode]):
            raise ValueError(f"In mode {self.data_mode} the model is trained on dev and cannot be evaluated on it")
        if self.backend not in ("unsloth", "hf"):
            raise ValueError("backend: unsloth or hf")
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
            raise ValueError(f"yadisk_dir: backslashes are not allowed, use /: {raw!r}")
        value = raw.strip()
        if value.startswith("disk:/"):
            value = value[len("disk:/"):]
        value = value.strip().strip("/").strip()
        if not value:
            raise ValueError(f"yadisk_dir: empty value {raw!r}, give a folder, for example nlp-project-DimABSA")
        if ".." in value.split("/"):
            raise ValueError(f"yadisk_dir: '..' is not allowed in the path: {raw!r}")
        return value

    # ---------- Names and paths ----------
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
        """Numbers of first answers to vote with: 15 and, if there are more answers, all of them."""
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
        """Free space needed on Yandex Disk (estimate).

        Checkpoint: float32 weights (4 bytes per parameter) and two 8-bit AdamW moments (2 bytes). The old one is deleted
        after the new one is verified, so two exist at the same time. The final adapter is bf16: 2 bytes per parameter.
        """
        has_adapter = has_adapter and not self.smoke_test  # the smoke test deletes it and trains again
        n = self.model["lora_params"] * self.lora_r / 64
        new_checkpoints = 0 if has_adapter else (1 if has_checkpoint else 2)
        adapter = 0 if has_adapter or new_checkpoints == 2 else 2 * n  # with two checkpoints the peak is not set by the adapter
        return int(new_checkpoints * 6 * n + adapter + 0.2e9)

    # ---------- What must not change on resume ----------
    def train_identity(self) -> dict:
        """The physical batch and the GPU are not included: they may differ between sessions."""
        keys = ("smoke_test", "model_key", "subtask", "lang", "domain", "data_mode", "seed", "epochs",
                "effective_batch", "learning_rate", "weight_decay", "warmup_steps", "max_grad_norm",
                "max_seq_length", "lora_r", "lora_alpha", "optim", "backend")
        identity = {**{k: getattr(self, k) for k in keys}, "revision": self.model["revision"],
                    "helper_sha256": HELPER_SHA256, "data_commit": DIMABSA_COMMIT}
        if self.smoke_test and self.smoke_longest:  # only here: the identity of the main runs stays unchanged
            identity["smoke_longest"] = True
        return identity

    def gen_identity(self, adapter_sha256: str) -> dict:
        """n_samples is not included: new answers can be added to the 15 existing ones without regenerating them."""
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
        raise RuntimeError(f"{what} was produced with other parameters, cannot continue (old, new): {diff}")


# ---------- GPUs ----------
@dataclass(frozen=True)
class GpuProfile:
    name: str
    min_gib: float
    physical_batch: int
    vllm_memory_utilization: float
    vllm_max_num_seqs: int
    vllm_enforce_eager: bool
    vllm_max_num_batched_tokens: int | None = None


# The order matters: the first profile that fits the GPU memory is used. With 40 GB and more Mistral and Gemma
# use the same settings.
PROFILES = (
    GpuProfile("96gb", 90, 8, 0.90, 512, False),   # G4, RTX PRO 6000
    GpuProfile("80gb", 75, 8, 0.90, 512, False),   # A100 80 GB
    GpuProfile("40gb", 38, 4, 0.90, 64, False),   # A100 40 GB
    GpuProfile("24gb", 21.5, 2, 0.90, 96, True),   # L4; on out-of-memory the batch is reduced to 1
)
# Gemma on L4 was verified in experiment 03: training peak 20.6 of 22 GiB, 41 s per step, about 4.5 h of training;
# generation with these vLLM settings gives about 1.1 answers/s, the previous ones (0.95, 4 sequences) gave about 0.13.
GEMMA_24GB = GpuProfile("24gb-gemma", 21.5, 1, 0.98, 32, True, vllm_max_num_batched_tokens=8192)
GEMMA_24GB_NOTE = (
    "Gemma-3-27B fits L4 but is slow: batch 1, 41 s per step, about 4.5 h of training, about 7.5 h for the whole run "
    "(Mistral about 5.3 h). Two runs may exceed one 12-hour session; G4 or A100 are faster.")
# ST3 (experiment 05): examples are 1.24 times longer, the longest has 803 tokens against 677. The numbers are extrapolated from ST2.
GEMMA_24GB_NOTE_ST3 = (
    "Gemma-3-27B fits L4 for ST2 but is slow; memory for ST3 is not verified (the longest example has 803 tokens against 677). "
    "Estimate for ST3: batch 1, about 5.5 h of training, 9-9.5 h for the whole run (Mistral about 6 h). "
    "G4 or A100 are faster.")


def gemma_24gb_note(subtask: int) -> str:
    return GEMMA_24GB_NOTE_ST3 if subtask == 3 else GEMMA_24GB_NOTE
NO_BF16 = ("T4", "P100", "V100", "P4", "K80")


def select_profile(gpu_name: str, total_gib: float, cfg: RunConfig | None = None) -> GpuProfile:
    """Without cfg, the profile for Mistral."""
    if any(x in gpu_name.replace("-", " ").split() for x in NO_BF16):
        raise RuntimeError(
            f"{gpu_name} is not supported: no hardware bf16, and a 4-bit model with 24-27B parameters does not "
            "fit its memory. Choose G4, A100 or L4 in Colab (Runtime → Change runtime type).")
    profile = next((p for p in PROFILES if total_gib >= p.min_gib), None)
    if profile is None:
        raise RuntimeError(f"{gpu_name}: {total_gib:.1f} GiB is not enough, at least 21.5 GiB is required (L4, A100 or G4)")
    if profile.name == "24gb" and cfg is not None and cfg.model["family"] == "gemma":
        return GEMMA_24GB
    return profile


def detect_gpu() -> tuple[str, float]:
    """GPU name and memory via nvidia-smi, so that the notebook kernel does not occupy GPU memory."""
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, check=True).stdout.strip().splitlines()[0]
    except (OSError, subprocess.CalledProcessError, IndexError):
        raise RuntimeError("No GPU found: choose a runtime with a GPU (G4, A100 or L4)") from None
    name, mib = out.rsplit(",", 1)
    return name.strip(), float(mib) / 1024


def current_profile(cfg: RunConfig) -> GpuProfile:
    return select_profile(*detect_gpu(), cfg)
