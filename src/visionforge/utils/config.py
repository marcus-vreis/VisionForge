from pathlib import Path
from typing import Annotated, Any, Literal

import yaml
from loguru import logger
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from visionforge.utils.messages import tr
from visionforge.utils.paths import RunName

CONFIG_PATH_MISSING_KEY = "config.path_missing"
CONFIG_NOT_A_FILE_KEY = "config.not_a_file"

# Bumped whenever a change to the config schema would make an older build misread
# a config, including a new field it would silently ignore (ADR-158). A
# config carries the version it was written with so old YAML/run.json files can
# be migrated forward (see ``migrate_config_dict``) without losing traceability —
# the reproducibility guarantee depends on this (ADR-039).
CURRENT_SCHEMA_VERSION = 3


# Shared by every task's data config, so each schema describes the field alike.
PinMemory = Annotated[
    bool,
    Field(
        description=(
            "Fixa a memória dos lotes para acelerar a cópia à GPU. "
            "**Só vale em CUDA:** em CPU ou MPS é ignorado, sem aviso."
        )
    ),
]


class GridSearchConfig(BaseModel):
    """Search space for exhaustive hyperparameter grid search."""

    hyperparameters: dict[str, list[Any]] = Field(default_factory=dict)
    # How the training.learning_rate axis is read (ADR-158): as the rates
    # themselves, or as factors of each model's suggested rate.
    lr_mode: Literal["absolute", "suggested_multiplier"] = "absolute"


class RandomSearchConfig(BaseModel):
    """Search space and budget for random hyperparameter search."""

    n_trials: int = Field(ge=1)
    seed: int = Field(default=42, ge=0)
    # Each value is a raw param dict: {type: uniform|log_uniform|choice, ...}
    search_space: dict[str, Any] = Field(default_factory=dict)


class CrossValidationConfig(BaseModel):
    """Settings for K-Fold and Stratified K-Fold cross-validation."""

    n_folds: int = Field(default=5, ge=2)
    stratified: bool = True
    shuffle: bool = True
    fold_seed: int = 42
    group_manifest: Path | None = Field(
        default=None,
        description=(
            "Optional path,group CSV; image paths are relative to data.base_dir. "
            "Relative manifest paths are also resolved against data.base_dir. "
            "All training images require a group; folds keep groups disjoint."
        ),
    )
    # Which epoch scores each fold (ADR-242). A field an older build would
    # ignore, so it bumped the schema to v3 (the ADR-158 rule).
    select_on: Literal["best", "last"] = Field(
        default="best",
        description=(
            "Época que pontua cada fold. 'best' (padrão) fica com a de menor "
            "val_loss no próprio fold de validação, que também a avalia: "
            "estimativa otimista. 'last' avalia a última época treinada, sem "
            "escolher a época na validação do fold."
        ),
    )


class ModelConfig(BaseModel):
    """CNN architecture and output layer settings."""

    name: Literal[
        "resnet18",
        "resnet34",
        "resnet50",
        "resnet101",
        "efficientnet_b1",
        "efficientnet_b7",
        "vgg16",
        "vgg19",
        "alexnet",
        "vit_b_16",
        "swin_t",
        "convnext_tiny",
        "vit_b_16",
        "swin_t",
        "convnext_tiny",
    ] = "resnet18"  # a first run should be quick; resnet50 is one click away
    num_classes: int = Field(default=2, ge=1)
    pretrained: bool = True
    weights_path: Path | None = None
    custom_model: str | None = Field(
        default=None,
        description=(
            "Name of a user-registered custom model (drop-in user_models/, ADR-048). "
            "When set, the builtin `name`/`pretrained` are ignored and the model is "
            "built from the registry; `weights_path` still loads a local checkpoint."
        ),
    )
    timm_model: str | None = Field(
        default=None,
        description=(
            "Name of a timm architecture (e.g. 'convnext_tiny'; needs the `timm` "
            "extra, ADR-051). When set, the builtin `name` is ignored and the model "
            "is built via timm with `pretrained` honoured. Mutually exclusive with "
            "custom_model; `weights_path` still loads a local checkpoint."
        ),
    )

    @field_validator("weights_path")
    @classmethod
    def weights_path_must_be_file(cls, v: Path | None) -> Path | None:
        if v is None:
            return v
        if not v.exists():
            raise ValueError(tr(CONFIG_PATH_MISSING_KEY, field="weights_path", path=v))
        if not v.is_file():
            raise ValueError(tr(CONFIG_NOT_A_FILE_KEY, field="weights_path", path=v))
        return v

    @field_validator("custom_model", "timm_model")
    @classmethod
    def blank_model_source_is_none(cls, v: str | None) -> str | None:
        # An empty string (e.g. an untouched GUI text field) means "not set" —
        # coerce to None so the builtin backbone path runs.
        if v is not None and not v.strip():
            return None
        return v

    @model_validator(mode="after")
    def one_alternate_model_source(self) -> "ModelConfig":
        if self.custom_model is not None and self.timm_model is not None:
            raise ValueError(tr("config.custom_or_timm"))
        return self


class SchedulerConfig(BaseModel):
    """Learning rate scheduler choice and its parameters.

    ``kind="none"`` disables scheduling (fixed LR). The other choices map
    directly to ``torch.optim.lr_scheduler``:

    - ``cosine``: ``CosineAnnealingLR(T_max=epochs)`` — smooth decay from
      ``learning_rate`` to ~0 over the full training horizon.
    - ``step``: ``StepLR(step_size, gamma)`` — multiplicative drops at
      fixed epoch intervals.
    - ``plateau``: ``ReduceLROnPlateau(patience, factor)`` — reactive
      decay based on validation loss; stepped after the eval epoch.
    """

    kind: Literal["none", "cosine", "step", "plateau"] = "none"
    step_size: int = Field(default=10, ge=1)
    gamma: float = Field(default=0.1, gt=0.0, le=1.0)
    patience: int = Field(default=5, ge=1)
    factor: float = Field(default=0.5, gt=0.0, lt=1.0)
    min_lr: float = Field(default=1e-6, ge=0.0)


# Shared by every task's training config (ADR-062): the knob means the same
# thing everywhere, so it is described once instead of drifting five times.
DETERMINISTIC_DESCRIPTION = (
    "When True (default), forces cuDNN deterministic algorithms and disables "
    "auto-tuning, so the same config and seed reproduce the same numbers. "
    "Set False to let cuDNN auto-tune, which can pay off over many epochs but "
    "makes a run impossible to reproduce exactly."
)


class TrainingConfig(BaseModel):
    """Hyperparameters and training loop settings."""

    learning_rate: float = Field(default=0.001, gt=0.0)
    # Ten rarely reaches convergence on a real dataset — the curves in the
    # audit were still climbing when they ran out (ADR-100).
    epochs: int = Field(default=20, ge=1)
    batch_size: int = Field(default=32, ge=1)
    # Zero by default because the previous default never fired: with
    # `epochs=10` it took ten consecutive epochs without improvement inside
    # ten epochs. It read as a protection that was not there.
    early_stopping_patience: int = Field(
        default=0,
        ge=0,
        description="Épocas seguidas sem melhora antes de encerrar o treino. 0 (padrão) desliga: roda todas as épocas configuradas.",
    )
    optimizer: Literal["adam", "sgd", "adamw"] = "adam"
    weight_decay: float = Field(default=0.0, ge=0.0)
    seed: int = Field(default=42, ge=0)
    deterministic: bool = Field(default=True, description=DETERMINISTIC_DESCRIPTION)
    mixed_precision: bool = Field(
        default=False,
        description=(
            "Enable torch.amp autocast + GradScaler. 2-3x speedup on "
            "Ampere+ GPUs at minor accuracy cost. Ignored on CPU."
        ),
    )
    scheduler: SchedulerConfig = Field(default_factory=lambda: SchedulerConfig())
    # Off by default: it writes images every N epochs and costs a little time,
    # and a default run should not change (ADR-162).
    live_gradcam_every: int = Field(
        default=0,
        ge=0,
        description=(
            "A cada quantas épocas gerar o Grad-CAM de algumas imagens fixas da "
            "validação, para a aba Resultados do treino. Também gera na última "
            "época e em cada nova melhor. 0 (padrão) desliga."
        ),
    )
    live_gradcam_per_class: int = Field(
        default=0,
        ge=0,
        le=16,
        description=(
            "Quantas imagens de cada classe entram no Grad-CAM ao vivo, até 48 no "
            "total. 0 (padrão) mostra 6 imagens, revezando as classes."
        ),
    )

    @field_validator("batch_size")
    @classmethod
    def batch_size_must_be_power_of_two(cls, v: int) -> int:
        if (v & (v - 1)) != 0:
            raise ValueError(tr("config.batch_power_of_two", value=v))
        return v


class PreprocessingStep(BaseModel):
    """One step in the preprocessing pipeline applied before augmentation."""

    # populate_by_name lets configs use {"kind": "gaussian_blur", "radius": 1.5}
    # — extra params are accepted because each filter consumes a different set
    # (median needs size, wavelet needs band, etc.). They're forwarded as a dict
    # to ``visionforge.core.preprocessing.apply_step``.
    model_config = ConfigDict(extra="allow")

    kind: Literal[
        "gaussian_blur",
        "median_blur",
        "unsharp",
        "edges",
        "emboss",
        "grayscale",
        "equalize",
        "autocontrast",
        "wavelet",
    ]


class PreprocessingConfig(BaseModel):
    """Ordered list of preprocessing steps applied to every loaded image.

    Pipeline runs before the standard augmentation/normalize transforms in
    ``DataModule``. Empty list = identity (no preprocessing).
    """

    steps: list[PreprocessingStep] = Field(default_factory=list)


class TransformConfig(BaseModel):
    """Image transform and augmentation settings."""

    image_size: int = Field(default=224, ge=32)
    # Off skips the augmenting steps below without discarding their values, so a
    # baseline run and the tuned run differ by one field in the run.json — and
    # turning it back on restores the tuning instead of losing it.
    augment: bool = True
    horizontal_flip: bool = True
    rotation_degrees: int = Field(default=10, ge=0)
    color_jitter: bool = False
    normalize_mean: list[float] = [0.485, 0.456, 0.406]
    normalize_std: list[float] = [0.229, 0.224, 0.225]


class DataConfig(BaseModel):
    """Dataset paths and DataLoader settings."""

    base_dir: Path
    train_dir: str = "train"
    val_dir: str = "val"
    test_dir: str = "test"
    # -1 is the automatic budget (ADR-103). Scaling with the model or
    # the GPU would measure the wrong thing: a worker never holds the
    # model, it loads images while the model sits on the GPU.
    num_workers: int = Field(
        default=-1,
        ge=-1,
        description="Processos paralelos que carregam as imagens. **-1 (padrão) decide sozinho** pela memória livre da máquina: cada worker é um processo que recarrega o torch e custa cerca de 1 GB, e pedir mais do que cabe faz o treino morrer antes da primeira época. 0 carrega no processo principal.",
    )
    pin_memory: PinMemory = True
    transforms: TransformConfig = TransformConfig()
    preprocessing: PreprocessingConfig = Field(default_factory=PreprocessingConfig)

    @field_validator("base_dir")
    @classmethod
    def base_dir_must_exist(cls, v: Path) -> Path:
        if not v.exists():
            raise ValueError(tr(CONFIG_PATH_MISSING_KEY, field="base_dir", path=v))
        if not v.is_dir():
            raise ValueError(tr("config.not_a_dir", field="base_dir", path=v))
        return v


FigureFormat = Literal["png", "pdf", "svg"]


def _default_figure_formats() -> list[FigureFormat]:
    return ["png"]


class OutputConfig(BaseModel):
    """Output directory paths for models, logs, graphics, and reports."""

    # A factory, not default=Path(...): pydantic cannot JSON-encode a WindowsPath
    # default and warns on every schema build; json_schema_extra publishes it.
    models_dir: Path = Field(
        default_factory=lambda: Path("outputs/models"),
        json_schema_extra={"default": "outputs/models"},
    )
    graphics_dir: Path = Field(
        default_factory=lambda: Path("outputs/graphics"),
        json_schema_extra={"default": "outputs/graphics"},
    )
    logs_dir: Path = Field(
        default_factory=lambda: Path("outputs/logs"),
        json_schema_extra={"default": "outputs/logs"},
    )
    reports_dir: Path = Field(
        default_factory=lambda: Path("outputs/reports"),
        json_schema_extra={"default": "outputs/reports"},
    )
    figure_formats: list[FigureFormat] = Field(
        default_factory=_default_figure_formats,
        description="Formatos em que cada figura é gravada. PDF e SVG são vetoriais, para artigo.",
        json_schema_extra={"default": ["png"]},
    )
    figure_dpi: int = Field(
        default=300,
        ge=72,
        le=1200,
        description="Resolução dos PNG. PDF e SVG são vetoriais e ignoram.",
    )

    @field_validator("figure_formats")
    @classmethod
    def figure_formats_not_empty(cls, v: list[str]) -> list[str]:
        if not v:
            raise ValueError(tr("config.figure_formats_empty"))
        return list(dict.fromkeys(v))


class ClassificationConfig(BaseModel):
    """Classification block operating mode and optional checkpoint."""

    mode: Literal["train", "evaluate", "infer"] = "train"
    checkpoint_path: Path | None = None

    @field_validator("mode")
    @classmethod
    def infer_mode_not_supported(cls, v: str) -> str:
        if v == "infer":
            raise ValueError(tr("config.classification_infer_unsupported"))
        return v


class DeviceConfig(BaseModel):
    """Compute device selection for training and evaluation.

    ``kind`` chooses the broad category:
    - ``cpu``: force CPU even when an accelerator is available
    - ``cuda``: single GPU (``gpu_ids[0]`` if given, otherwise GPU 0); on a
      machine without CUDA this falls back to MPS, then CPU
    - ``multi_cuda``: DataParallel across ``gpu_ids`` (or all visible GPUs)
    - ``mps``: Apple's Metal GPU, experimental (ADR-192); ``gpu_ids`` is ignored
    """

    kind: Literal["cpu", "cuda", "multi_cuda", "mps"] = "cuda"
    gpu_ids: list[int] | None = None

    @field_validator("gpu_ids")
    @classmethod
    def gpu_ids_must_be_non_negative(cls, v: list[int] | None) -> list[int] | None:
        if v is None:
            return v
        if any(i < 0 for i in v):
            raise ValueError(tr("config.gpu_ids_negative", ids=v))
        if len(v) != len(set(v)):
            raise ValueError(tr("config.gpu_ids_unique", ids=v))
        return v

    @model_validator(mode="after")
    def validate_kind_and_ids(self) -> "DeviceConfig":
        if (
            self.kind == "multi_cuda"
            and self.gpu_ids is not None
            and len(self.gpu_ids) < 2
        ):
            raise ValueError(tr("config.multi_cuda_gpus", ids=self.gpu_ids))
        return self


class TransferLearningConfig(BaseModel):
    """Settings for feature extraction and fine-tuning transfer learning.

    Note on `feature_extraction`: the backbone's *weights* do not move, but its
    BatchNorm statistics do — they are buffers updated in the forward pass, not
    parameters the optimizer touches. Report it as "frozen weights, recalibrated
    normalization" rather than "the backbone is unchanged" (ADR-105).
    """

    mode: Literal["feature_extraction", "fine_tuning"] = Field(
        default="feature_extraction",
        description=(
            "feature_extraction trains only the head, leaving the backbone "
            "weights fixed (its BatchNorm statistics still recalibrate). "
            "fine_tuning also trains the backbone, at a reduced learning rate."
        ),
    )
    unfreeze_from_layer: str | None = None
    backbone_lr_multiplier: float = Field(default=0.1, gt=0.0, le=1.0)


# Architectures mirrored from ModelConfig.name — kept in sync manually.
_ArchitectureLiteral = Literal[
    "resnet18",
    "resnet34",
    "resnet50",
    "resnet101",
    "efficientnet_b1",
    "efficientnet_b7",
    "vgg16",
    "vgg19",
    "alexnet",
    "vit_b_16",
    "swin_t",
    "convnext_tiny",
]


class ModelComparisonConfig(BaseModel):
    """Settings for ranking N architectures on the same dataset."""

    model_names: list[_ArchitectureLiteral] = Field(min_length=2)  # type: ignore[valid-type]
    metric: Literal["accuracy", "f1", "auc_roc"] = "f1"
    # Whether every architecture trains at training.learning_rate or at its own
    # suggested rate (ADR-158). Fixed by default: older configs must not change.
    lr_policy: Literal["fixed", "suggested"] = "fixed"


class BatchPredictionConfig(BaseModel):
    """Settings for batch inference over a folder of images."""

    checkpoint_path: Path
    input_dir: Path
    output_csv: Path
    recursive: bool = True
    image_extensions: list[str] = Field(
        default=[".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"]
    )
    class_names: list[str] | None = None

    @field_validator("checkpoint_path")
    @classmethod
    def checkpoint_must_be_file(cls, v: Path) -> Path:
        if not v.exists():
            raise ValueError(
                tr(CONFIG_PATH_MISSING_KEY, field="checkpoint_path", path=v)
            )
        if not v.is_file():
            raise ValueError(tr(CONFIG_NOT_A_FILE_KEY, field="checkpoint_path", path=v))
        return v

    @field_validator("input_dir")
    @classmethod
    def input_dir_must_be_directory(cls, v: Path) -> Path:
        if not v.exists():
            raise ValueError(tr(CONFIG_PATH_MISSING_KEY, field="input_dir", path=v))
        if not v.is_dir():
            raise ValueError(tr("config.not_a_dir", field="input_dir", path=v))
        return v


class ExportONNXConfig(BaseModel):
    """Settings for ONNX export, validation, and latency benchmarking."""

    # populate_by_name lets callers use either the alias ("validate") or the
    # field name ("run_validate") when constructing via dict/YAML.  The alias
    # is necessary because "validate" shadows a deprecated Pydantic BaseModel
    # classmethod and triggers a UserWarning at class-definition time.
    model_config = ConfigDict(populate_by_name=True)

    checkpoint_path: Path
    output_onnx: Path
    opset_version: int = Field(default=17, ge=11, le=20)
    dynamic_axes: bool = True
    run_validate: bool = Field(default=True, alias="validate")
    validation_tolerance: float = Field(default=1e-4, gt=0.0)
    benchmark: bool = True
    benchmark_runs: int = Field(default=50, ge=5)
    benchmark_provider: str = "CPUExecutionProvider"

    @field_validator("checkpoint_path")
    @classmethod
    def checkpoint_path_must_be_file(cls, v: Path) -> Path:
        if not v.exists():
            raise ValueError(
                tr(CONFIG_PATH_MISSING_KEY, field="checkpoint_path", path=v)
            )
        if not v.is_file():
            raise ValueError(tr(CONFIG_NOT_A_FILE_KEY, field="checkpoint_path", path=v))
        return v


class ExperimentConfig(BaseModel):
    """Top-level experiment configuration."""

    name: RunName = Field(default="experiment_001", min_length=1)
    schema_version: int = Field(default=CURRENT_SCHEMA_VERSION, ge=1)
    task: Literal["binary", "multiclass"] = "multiclass"
    block: Literal[
        "classification",
        "grid_search",
        "random_search",
        "cross_validation",
        "transfer_learning",
        "model_comparison",
        "batch_prediction",
        "export_onnx",
    ] = "classification"
    model: ModelConfig = Field(default_factory=ModelConfig)
    training: TrainingConfig = Field(default_factory=TrainingConfig)
    data: DataConfig
    output: OutputConfig = OutputConfig()
    device: DeviceConfig = Field(default_factory=DeviceConfig)
    classification: ClassificationConfig = ClassificationConfig()
    grid_search: GridSearchConfig | None = None
    random_search: RandomSearchConfig | None = None
    cross_validation: CrossValidationConfig | None = None
    transfer_learning: TransferLearningConfig | None = None
    model_comparison: ModelComparisonConfig | None = None
    batch_prediction: BatchPredictionConfig | None = None
    export_onnx: ExportONNXConfig | None = None

    @model_validator(mode="after")
    def validate_task_and_num_classes(self) -> "ExperimentConfig":
        if self.schema_version > CURRENT_SCHEMA_VERSION:
            raise ValueError(
                tr(
                    "config.schema_newer",
                    version=self.schema_version,
                    supported=CURRENT_SCHEMA_VERSION,
                )
            )
        if self.task == "binary" and self.model.num_classes != 1:
            raise ValueError(tr("config.binary_num_classes", n=self.model.num_classes))
        if self.task == "multiclass" and self.model.num_classes < 2:
            raise ValueError(
                tr("config.multiclass_num_classes", n=self.model.num_classes)
            )
        if (
            self.model_comparison is not None
            and self.model_comparison.metric == "auc_roc"
            and self.task == "multiclass"
        ):
            raise ValueError(tr("config.auc_multiclass"))
        if self.block == "model_comparison":
            _check_comparison_builds_each_model(self)
        if self.grid_search is not None:
            _check_grid_lr_mode(self.grid_search)
        if self.cross_validation is not None:
            check_select_on_last(
                self.cross_validation.select_on,
                patience=self.training.early_stopping_patience,
                scheduler_kind=self.training.scheduler.kind,
            )
        return self


def check_select_on_last(select_on: str, *, patience: int, scheduler_kind: str) -> None:
    """Refuse ``select_on: last`` when the fold's validation shapes the run.

    ADR-242 addenda: early stopping decides the final epoch and the plateau
    scheduler lowers the learning rate from the fold's own validation split,
    so "the last epoch" would still depend on that split.
    """
    if select_on != "last":
        return
    if patience > 0:
        raise ValueError(tr("config.select_on_last_early_stopping", patience=patience))
    if scheduler_kind == "plateau":
        raise ValueError(tr("config.select_on_last_plateau"))


def _check_comparison_builds_each_model(config: "ExperimentConfig") -> None:
    """Refuse the fields that would make every comparison trial one model.

    A trial swaps only ``model.name`` (ADR-044 addendum): ``timm_model`` and
    ``custom_model`` win over it in ``ModelFactory``, ``weights_path`` loads one
    checkpoint into each architecture, and a non-``train`` mode trains nothing.
    Refused rather than cleared, so the config never runs other than as written.
    """
    model = config.model
    for name, value in (
        ("model.timm_model", model.timm_model),
        ("model.custom_model", model.custom_model),
        ("model.weights_path", model.weights_path),
    ):
        if value is not None:
            raise ValueError(tr("config.model_comparison_fixed_model", field=name))
    if config.classification.mode != "train":
        field = f"classification.mode='{config.classification.mode}'"
        raise ValueError(tr("config.model_comparison_fixed_model", field=field))


def _check_grid_lr_mode(grid: GridSearchConfig) -> None:
    """A multiplier needs both axes: the models it scales and the factors."""
    if grid.lr_mode != "suggested_multiplier":
        return
    axes = grid.hyperparameters
    factors = axes.get("training.learning_rate")
    if not axes.get("model.name") or not factors:
        raise ValueError(tr("config.lr_multiplier_axes"))
    for factor in factors:
        if (
            isinstance(factor, bool)
            or not isinstance(factor, int | float)
            or factor <= 0
        ):
            raise ValueError(tr("config.lr_multiplier_value", value=factor))


def check_schema_version(version: int) -> None:
    """Reject a config whose ``schema_version`` is newer than this build supports.

    Shared by every task config so a config from a future VisionForge release
    fails loudly instead of being silently mis-parsed.
    """
    if version > CURRENT_SCHEMA_VERSION:
        raise ValueError(
            tr("config.schema_newer", version=version, supported=CURRENT_SCHEMA_VERSION)
        )


def migrate_config_dict(raw: dict[str, Any]) -> dict[str, Any]:
    """Upgrade a raw config mapping to the current schema version.

    Returns a new dict (the input is not mutated). A config without an explicit
    ``schema_version`` is treated as the initial schema (v1) — every legacy YAML
    and run.json predates the field. Each schema change adds a step here that
    rewrites older shapes forward before validation.
    """
    if not isinstance(raw, dict):
        return raw
    out = dict(raw)
    version = out.get("schema_version", 1)
    # v1 -> v2 (ADR-158): grid_search.lr_mode and model_comparison.lr_policy.
    # Their defaults keep a v1 config training as written, so no shape changes.
    if version < 2:
        version = 2
    # v2 -> v3 (ADR-242): cross_validation.select_on. Its default "best" keeps
    # a v2 K-fold scoring each fold on its best epoch, as before.
    if version < 3:
        version = 3
    out["schema_version"] = version
    return out


def warn_unknown_keys(config: BaseModel, raw: dict[str, Any]) -> None:
    """Log the keys of ``raw`` that the schema of ``config`` does not have.

    Validation drops them, so a misspelled field would train with its default. A
    warning rather than an error: a file with a leftover key still loads.
    """
    for key in _unknown_keys(config, raw):
        logger.warning(
            "The config key '{}' is unknown and was ignored: check its spelling "
            "and its section.",
            key,
        )


def _unknown_keys(
    config: BaseModel, raw: dict[str, Any], prefix: str = ""
) -> list[str]:
    if config.model_config.get("extra") == "allow":
        return []
    fields = type(config).model_fields
    names = {field.alias or name: name for name, field in fields.items()}
    if config.model_config.get("populate_by_name"):
        names.update({name: name for name in fields})
    unknown: list[str] = []
    for key, value in raw.items():
        if key not in names:
            unknown.append(f"{prefix}{key}")
            continue
        section = getattr(config, names[key])
        if isinstance(section, BaseModel) and isinstance(value, dict):
            unknown += _unknown_keys(section, value, f"{prefix}{key}.")
    return unknown


def load_config(path: Path | str) -> ExperimentConfig:
    """Load, migrate, and validate an experiment config from a YAML file.

    Args:
        path: path to the .yaml config file.

    Returns:
        A fully validated ExperimentConfig instance.

    Raises:
        FileNotFoundError: if the config file does not exist.
        ValueError: if the path is not a file, or the YAML content is not a mapping.
        ValidationError: if any field fails Pydantic validation.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(tr("config.file_not_found", path=path))
    if not path.is_file():
        raise ValueError(tr("config.path_not_file", path=path))

    with path.open(encoding="utf-8") as f:
        raw: Any = yaml.safe_load(f)

    if raw is None:
        raw = {}

    if not isinstance(raw, dict):
        raise ValueError(tr("config.yaml_not_mapping", kind=type(raw).__name__))

    config = ExperimentConfig.model_validate(migrate_config_dict(raw))
    warn_unknown_keys(config, raw)
    return config


__all__ = [
    "ExperimentConfig",
    "ModelConfig",
    "TrainingConfig",
    "DataConfig",
    "TransformConfig",
    "OutputConfig",
    "ClassificationConfig",
    "DeviceConfig",
    "SchedulerConfig",
    "PreprocessingConfig",
    "PreprocessingStep",
    "GridSearchConfig",
    "RandomSearchConfig",
    "CrossValidationConfig",
    "TransferLearningConfig",
    "ModelComparisonConfig",
    "BatchPredictionConfig",
    "ExportONNXConfig",
    "load_config",
    "migrate_config_dict",
    "warn_unknown_keys",
    "check_schema_version",
    "CURRENT_SCHEMA_VERSION",
]
