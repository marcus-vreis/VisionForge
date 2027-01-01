"""Texts the server writes for people, in the language the page asked for (ADR-116).

The interface is bilingual (ADR-110), but a message the server composes itself
used to arrive in whichever language its author was thinking in. This module is
the one place those messages live: ``key -> {pt, en}``, each a ``str.format``
template, no gettext.

The language of a request is a ``ContextVar``. The GUI binds it from the
``X-VF-Lang`` header on every API call, and a queued job re-binds the language it
was submitted under, so a message written deep inside a training thread (a health
warning, the paging-file hint) is worded for the person who started the run. Code
that never ran under a request (the command line, a script) gets Portuguese,
which is what it always printed, unless ``VISIONFORGE_LANG`` says otherwise.

The text written into the figures a run saves is the one exception: a figure is
a publication artifact and used to be English, so ``tr_artifact`` words it in
English when no language is bound at all (a script, the command line) and in the
bound language otherwise. The command line can bind one with ``VISIONFORGE_LANG``.

It lives in ``utils`` rather than in ``gui`` because ``core`` writes some of these
messages and must not import the web layer.
"""

from __future__ import annotations

from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Literal

Lang = Literal["pt", "en"]

DEFAULT_LANG: Lang = "pt"
# What an artifact is worded in when nobody chose (see ``tr_artifact``).
ARTIFACT_DEFAULT_LANG: Lang = "en"
LANG_HEADER = "X-VF-Lang"
LANG_ENV = "VISIONFORGE_LANG"

_SUPPORTED: tuple[Lang, ...] = ("pt", "en")

# ``None`` is "nobody chose", which is not the same as choosing Portuguese: the
# figures of an unbound run are English, those of a Portuguese page are not.
_LANG: ContextVar[Lang | None] = ContextVar("visionforge_lang", default=None)


def parse_lang(value: str | None) -> Lang | None:
    """The language a header or environment value names, or ``None`` if it names none.

    Only the primary subtag counts, so ``en-US`` and ``EN`` are English.
    """
    if value:
        primary = value.strip().lower().replace("_", "-").split("-", 1)[0]
        for lang in _SUPPORTED:
            if primary == lang:
                return lang
    return None


def resolve_lang(value: str | None) -> Lang:
    """The language an ``X-VF-Lang`` value asks for; absent or unknown is Portuguese."""
    return parse_lang(value) or DEFAULT_LANG


def lang_from_env(environ: Mapping[str, str]) -> Lang | None:
    """The language ``VISIONFORGE_LANG`` selects; unset, empty or unknown selects none."""
    return parse_lang(environ.get(LANG_ENV))


def current_lang() -> Lang:
    """The language messages are written in right now."""
    return _LANG.get() or DEFAULT_LANG


def bound_lang() -> Lang | None:
    """The language somebody bound, or ``None`` when nobody did."""
    return _LANG.get()


def set_lang(lang: Lang) -> None:
    """Bind the language for the rest of this task and the threads it starts."""
    _LANG.set(lang)


@contextmanager
def using_lang(lang: Lang) -> Iterator[None]:
    """Write messages in ``lang`` inside the ``with`` block."""
    token = _LANG.set(lang)
    try:
        yield
    finally:
        _LANG.reset(token)


# Templates are written once per language, never assembled from fragments: the
# other language wants the parts in another order. Braces that are meant
# literally are doubled.
# Texts the Hub, Zenodo and GitHub exporters repeat (ADR-171, ADR-174, ADR-175).
_TOKEN_INVALID_PT = "Token inválido: cole o token inteiro, sem espaços."
_TOKEN_INVALID_EN = "Invalid token: paste the whole token, without spaces."
_RUN_NOT_FOUND_PT = "Execução não encontrada."
_RUN_NOT_FOUND_EN = "Run not found."
_PREVIEW_CHANGED_PT = (
    "Os arquivos mudaram depois da prévia. Abra a prévia de novo e confira."
)
_PREVIEW_CHANGED_EN = (
    "The files changed after the preview. Open the preview again and review it."
)
_RECORD_MISSING_PT = "O registro desta execução não foi encontrado."
_RECORD_MISSING_EN = "The record of this run was not found."
_UPLOAD_REFUSED_PT = "Esta execução não pode ser enviada: {reason}"
_UPLOAD_REFUSED_EN = "This run cannot be uploaded: {reason}"
# Texts the derived-dataset tools (incorporate, merge, re-split, COCO) repeat.
_PREVIEW_NOT_READY_PT = "A prévia ainda não terminou ou não deu certo."
_PREVIEW_NOT_READY_EN = "The preview has not finished or did not succeed."
_BAD_DEST_NAME_PT = "Nome de pasta inválido para o dataset novo."
_BAD_DEST_NAME_EN = "Invalid folder name for the new dataset."
_BASE_MISSING_PT = "A pasta do dataset não existe: {path}"
_BASE_MISSING_EN = "The dataset folder does not exist: {path}"
_DEST_EXISTS_PT = (
    "Já existe uma pasta chamada '{name}' ao lado do dataset. Escolha outro nome."
)
_DEST_EXISTS_EN = (
    "A folder named '{name}' already exists next to the dataset. Pick another name."
)

CATALOG: dict[str, dict[Lang, str]] = {
    # ── doctor (utils/doctor.py) ────────────────────────────────────────────
    "doctor.gpu_hidden": {
        "pt": (
            "A variável CUDA_VISIBLE_DEVICES está definida como '{value}' e "
            "esconde a GPU do torch. Remova-a para usar a placa."
        ),
        "en": (
            "CUDA_VISIBLE_DEVICES is set to '{value}' and hides the GPU from "
            "torch. Unset it to use the card."
        ),
    },
    "doctor.hidden_torch_reason": {
        "pt": "o torch {version} serve para este driver; só não vê a GPU",
        "en": "torch {version} suits this driver; it just cannot see the GPU",
    },
    "doctor.hidden_torch_fail": {
        "pt": (
            "O treino rodaria na CPU: a variável CUDA_VISIBLE_DEVICES esconde a "
            "GPU. O torch instalado está certo, não há nada a reinstalar."
        ),
        "en": (
            "Training would run on the CPU: CUDA_VISIBLE_DEVICES hides the GPU. "
            "The installed torch is right, there is nothing to reinstall."
        ),
    },
    "doctor.hidden_torch_no_fix": {
        "pt": (
            "Nada a instalar: o torch está certo. Remova a variável "
            "CUDA_VISIBLE_DEVICES e rode o doctor de novo."
        ),
        "en": (
            "Nothing to install: torch is right. Unset CUDA_VISIBLE_DEVICES and "
            "run the doctor again."
        ),
    },
    "doctor.fix_failed": {
        "pt": (
            "A instalação do torch falhou, e o anterior pode já ter sido "
            "removido. Veja o erro acima e rode os comandos de instalação de novo."
        ),
        "en": (
            "Installing torch failed, and the previous one may already be gone. "
            "See the error above and run the install commands again."
        ),
    },
    # ── class vocabulary (core/data.py) ─────────────────────────────────────
    "data.empty_split": {
        "pt": "O split {split} ({root}) não tem imagens em nenhuma pasta de classe.",
        "en": "The {split} split ({root}) has no images in any class folder.",
    },
    "data.unknown_classes": {
        "pt": (
            "O split {split} tem pasta(s) de classe {unknown} ausentes no split "
            "de treino (classes de treino: {classes}). Mova ou renomeie essas pastas."
        ),
        "en": (
            "The {split} split has class folder(s) {unknown} that the "
            "training split does not have (training classes: "
            "{classes}). Move or rename them."
        ),
    },
    "data.class_count_mismatch": {
        "pt": (
            "O split de treino tem {found} pasta(s) de classe {classes}, mas "
            "a tarefa '{task}' com model.num_classes={num_classes} "
            "exigem {expected}."
        ),
        "en": (
            "Training split has {found} class folder(s) {classes}, but "
            "task '{task}' with model.num_classes={num_classes} "
            "require {expected}."
        ),
    },
    # ── validation selection (core/sweep.py, task runners) ──────────────────
    "sweep.grid_needs_list": {
        "pt": "O eixo '{path}' do grid precisa de uma lista de valores, não de {value!r}.",
        "en": "The grid axis '{path}' needs a list of values, not {value!r}.",
    },
    "sweep.param_needs_type": {
        "pt": (
            "O parâmetro '{path}' do espaço de busca precisa de um mapa com "
            "'type' (uniform, log_uniform ou choice), não de {value!r}."
        ),
        "en": (
            "The search-space parameter '{path}' needs a mapping with 'type' "
            "(uniform, log_uniform or choice), not {value!r}."
        ),
    },
    "sweep.param_bound": {
        "pt": (
            "O limite '{bound}' de '{path}' no espaço de busca precisa ser um "
            "número finito, maior que zero em log_uniform; veio {value!r}."
        ),
        "en": (
            "The '{bound}' bound of '{path}' in the search space must be a finite "
            "number, above zero for log_uniform; got {value!r}."
        ),
    },
    "sweep.model_source_fixed": {
        "pt": (
            "O espaço de busca varia model.name, mas {field} está preenchido e vale "
            "no lugar dele: as tentativas treinariam o mesmo modelo sob nomes de "
            "arquiteturas diferentes. Nada foi treinado. Deixe {field} vazio, ou "
            "varie {field} em vez de model.name."
        ),
        "en": (
            "The search space varies model.name, but {field} is set and replaces "
            "it: the trials would train the same model under the names of "
            "different architectures. Nothing was trained. Leave {field} empty, or "
            "vary {field} instead of model.name."
        ),
    },
    "sweep.no_metrics": {"pt": "nenhuma", "en": "none"},
    "sweep.missing_validation_value": {
        "pt": (
            "Nenhum valor de {split} para '{metric}' "
            "(métricas de validação: {metrics}); um sweep nunca "
            "classifica tentativas por métricas de teste."
        ),
        "en": (
            "No {split} value for '{metric}' "
            "(validation metrics: {metrics}); a sweep never "
            "ranks trials on test metrics."
        ),
    },
    "sweep.nonfinite_validation_value": {
        "pt": (
            "O valor de {split} '{metric}' não é finito ({value}); "
            "tentativa fora do ranking."
        ),
        "en": "The {split} '{metric}' is not finite ({value}); not ranked.",
    },
    "sweep.anomaly_selection_unavailable": {
        "pt": (
            "A detecção de anomalias não tem split de validação rotulado para "
            "selecionar hiperparâmetros; AUROC/F1 vêm do split de teste, por isso "
            "um sweep é recusado. Compare configurações em execuções separadas "
            "ou réplicas."
        ),
        "en": (
            "Anomaly detection has no labelled validation split to select "
            "hyperparameters on; its AUROC/F1 come from the test split, so a sweep "
            "is refused. Compare settings with separate runs or replicates instead."
        ),
    },
    "sweep.level2_selection_unavailable": {
        "pt": (
            "A tarefa '{task}' executa seu próprio loop (Level 2), então o "
            "VisionForge não consegue identificar quais métricas vêm de um "
            "split de validação; um sweep exige métricas de validação por época "
            "(hooks Level 1)."
        ),
        "en": (
            "Task '{task}' runs its own loop (Level 2), so VisionForge "
            "cannot tell which metrics come from a validation split; a sweep "
            "needs per-epoch validation metrics (Level 1 hooks)."
        ),
    },
    # ── training health (core/training_health.py) ────────────────────────────
    "health.value_label": {"pt": "valor", "en": "value"},
    "health.collapsed_predictions": {
        "pt": (
            "O modelo previu a mesma classe ({cls}) para todas as {n} imagens de "
            "validação — ele não aprendeu a distinguir as classes. A acurácia "
            "mostrada é apenas a proporção dessa classe. Causa mais comum: "
            "learning rate alto demais para esta arquitetura (VGG e AlexNet com "
            "Adam costumam precisar de 1e-4, não 1e-3). Tente reduzir o learning "
            "rate ou trocar o otimizador para SGD."
        ),
        "en": (
            "The model predicted the same class ({cls}) for all {n} validation "
            "images — it did not learn to tell the classes apart. The accuracy "
            "shown is only the share of that class. Most common cause: a learning "
            "rate too high for this architecture (VGG and AlexNet with Adam "
            "usually need 1e-4, not 1e-3). Try lowering the learning rate or "
            "switching the optimizer to SGD."
        ),
    },
    "health.mps_not_deterministic": {
        "pt": (
            "Esta execução rodou na GPU da Apple (MPS), suporte experimental. "
            "'deterministic' só vale para o cuDNN: no MPS a mesma config e a "
            "mesma seed podem não reproduzir os mesmos números."
        ),
        "en": (
            "This run used Apple's GPU (MPS), which is experimental. "
            "'deterministic' only applies to cuDNN: on MPS the same config and "
            "seed may not reproduce the same numbers."
        ),
    },
    "health.stagnant_loss": {
        "pt": (
            "A loss de treino praticamente não caiu ({first:.4f} → {last:.4f} em "
            "{n} épocas). O modelo não está aprendendo: revise o learning rate "
            "(alto demais diverge, baixo demais não sai do lugar) e confira se os "
            "rótulos do dataset estão corretos."
        ),
        "en": (
            "The training loss barely moved ({first:.4f} → {last:.4f} over {n} "
            "epochs). The model is not learning: review the learning rate (too "
            "high diverges, too low goes nowhere) and check that the dataset "
            "labels are correct."
        ),
    },
    "health.constant_predictions": {
        "pt": (
            "O modelo previu praticamente o mesmo {label} ({mean:.4f}) para todas "
            "as entradas — ele está chutando a média em vez de usar a imagem. "
            "Revise o learning rate e a normalização dos alvos."
        ),
        "en": (
            "The model predicted practically the same {label} ({mean:.4f}) for "
            "every input — it is guessing the mean instead of using the image. "
            "Review the learning rate and the target normalisation."
        ),
    },
    "health.frozen_random_backbone": {
        "pt": (
            "Feature extraction congelou {frozen} pesos que nunca foram treinados "
            "(o modelo está sem pesos pré-treinados). Congelar faz sentido quando "
            "os pesos já aprenderam algo; aqui eles são aleatórios. Ative os "
            "pesos pré-treinados, ou use fine-tuning para treinar a rede inteira."
        ),
        "en": (
            "Feature extraction froze {frozen} weights that were never trained "
            "(the model has no pretrained weights). Freezing makes sense when the "
            "weights already learned something; here they are random. Turn on the "
            "pretrained weights, or use fine-tuning to train the whole network."
        ),
    },
    "health.collapsed_segmentation": {
        "pt": (
            "A segmentação previu uma única classe em todos os pixels — as outras "
            "ficaram com IoU zero. O mIoU mostrado é o dessa classe dividido pelo "
            "número de classes, não uma medida de qualidade. Revise o learning "
            "rate e verifique se as máscaras têm os índices de classe esperados."
        ),
        "en": (
            "The segmentation predicted a single class on every pixel — the others "
            "got an IoU of zero. The mIoU shown is that class divided by the "
            "number of classes, not a measure of quality. Review the learning rate "
            "and check that the masks have the expected class indices."
        ),
    },
    "health.no_detections": {
        "pt": (
            "O modelo terminou {epochs} época(s) com mAP@50 igual a zero: ele não "
            "acertou nenhuma caixa. Confira se os rótulos estão no formato YOLO "
            "esperado e se o número de classes bate com o data.yaml; depois "
            "disso, o learning rate."
        ),
        "en": (
            "The model finished {epochs} epoch(s) with mAP@50 equal to zero: it "
            "did not hit a single box. Check that the labels are in the expected "
            "YOLO format and that the number of classes matches data.yaml; after "
            "that, the learning rate."
        ),
    },
    "health.single_class_test_split": {
        "pt": (
            "As {n} imagens de teste são todas {kind}: a AUROC precisa das duas "
            "classes para ordenar e fica indefinida (null), não 0,5. Coloque "
            "imagens normais e anômalas em test/ para medir o detector."
        ),
        "en": (
            "All {n} test images are {kind}: AUROC needs both classes to rank "
            "and is undefined (null), not 0.5. Put normal and anomalous images "
            "in test/ to measure the detector."
        ),
    },
    "health.lone_batch_dropped": {
        "pt": (
            "O treino tem {n} imagens e lote {batch_size}: sobra um lote de uma "
            "imagem só, e este modelo não treina com uma imagem por lote "
            "(BatchNorm). Esse lote foi descartado: em cada época, uma imagem "
            "sorteada ficou de fora. Para usar todas, treine com lote "
            "{suggested}."
        ),
        "en": (
            "The training set has {n} images and the batch size is {batch_size}: "
            "the last batch has a single image, and this model does not train on "
            "one image per batch (BatchNorm). That batch was dropped: in each "
            "epoch one image, drawn at random, was left out. To use them all, "
            "train with a batch size of {suggested}."
        ),
    },
    "lone_batch.one_image": {
        "pt": (
            "Este modelo não treina com uma imagem por lote (BatchNorm), e o "
            "treino tem uma só. Coloque pelo menos 2 imagens de treino, ou "
            "escolha outro modelo."
        ),
        "en": (
            "This model does not train on one image per batch (BatchNorm), and "
            "the training set has only one. Use at least 2 training images, or "
            "another model."
        ),
    },
    "lone_batch.batch_size_one": {
        "pt": (
            "Este modelo não treina com uma imagem por lote (BatchNorm). Use "
            "batch_size de 2 ou mais, ou escolha outro modelo."
        ),
        "en": (
            "This model does not train on one image per batch (BatchNorm). Use a "
            "batch_size of 2 or more, or another model."
        ),
    },
    "health.single_class_normal": {"pt": "normais", "en": "normal"},
    "health.single_class_anomalous": {"pt": "anômalas", "en": "anomalous"},
    "health.non_finite_metric": {
        "pt": (
            "A métrica {metric} ficou não finita ({value}) na época {epoch}, e o "
            "treino parou ali sem salvar checkpoint: com NaN nenhum modelo "
            "melhora o anterior. Causa mais comum: learning rate alto demais, "
            "que faz a loss divergir. Reduza o learning rate ou confira se os "
            "dados têm NaN."
        ),
        "en": (
            "The metric {metric} became non-finite ({value}) at epoch {epoch}, "
            "and training stopped there without saving a checkpoint: with NaN no "
            "model beats the previous one. Most common cause: a learning rate "
            "too high, which makes the loss diverge. Lower the learning rate or check the "
            "data for NaN."
        ),
    },
    "health.non_finite_metric_kept": {
        "pt": (
            "A métrica {metric} ficou não finita ({value}) na época {epoch}, e o "
            "treino parou ali. O checkpoint da época {best_epoch} foi mantido, "
            "mas as épocas seguintes divergiram. Causa mais comum: learning "
            "rate alto demais. Reduza o learning rate ou confira se os dados "
            "têm NaN."
        ),
        "en": (
            "The metric {metric} became non-finite ({value}) at epoch {epoch}, "
            "and training stopped there. The checkpoint from epoch {best_epoch} "
            "was kept, but the later epochs diverged. Most common cause: a "
            "learning rate too high. Lower the learning rate or check the data "
            "for NaN."
        ),
    },
    # ── Windows paging file (WinError 1455) ──────────────────────────────────
    "winerror.paging_file": {
        "pt": (
            "Windows ficou sem espaço de paginação ao criar os processos de "
            "leitura de dados (WinError 1455). Cada worker é um processo novo que "
            "recarrega o torch e as DLLs da CUDA, ~1 GB cada.\n"
            "  - Reduza data.num_workers (2, ou 0 para desligar).\n"
            "  - Feche runs anteriores que tenham ficado presos e o que estiver "
            "ocupando memória.\n"
            "  - Ou aumente o arquivo de paginação do Windows "
            "(Sistema → Configurações avançadas → Desempenho → Memória virtual)."
        ),
        "en": (
            "Windows ran out of paging file space while starting the data-loading "
            "processes (WinError 1455). Each worker is a new process that reloads "
            "torch and the CUDA DLLs, ~1 GB each.\n"
            "  - Lower data.num_workers (2, or 0 to turn it off).\n"
            "  - Close earlier runs that got stuck and whatever is using memory.\n"
            "  - Or increase the Windows paging file "
            "(System → Advanced settings → Performance → Virtual memory)."
        ),
    },
    "winerror.workers_died": {
        "pt": (
            "Os workers do DataLoader morreram ao iniciar — no Windows isso quase "
            "sempre é o arquivo de paginação pequeno demais para {workers} "
            "workers recarregarem as DLLs CUDA do torch (WinError 1455). Reduza "
            "training.workers para 0–2, ou aumente a memória virtual do Windows "
            "(Sistema → Configurações avançadas → Desempenho → Memória virtual)."
        ),
        "en": (
            "The DataLoader workers died on startup — on Windows this is almost "
            "always a paging file too small for {workers} workers to reload "
            "torch's CUDA DLLs (WinError 1455). Lower training.workers to 0–2, or "
            "increase the Windows virtual memory (System → Advanced settings → "
            "Performance → Virtual memory)."
        ),
    },
    # ── native file and folder dialogs ───────────────────────────────────────
    "pick.title_checkpoint": {
        "pt": "Selecione um checkpoint (.pth ou .pt)",
        "en": "Select a checkpoint (.pth or .pt)",
    },
    "pick.title_yaml": {
        "pt": "Selecione o data.yaml do dataset",
        "en": "Select the dataset's data.yaml",
    },
    "pick.title_folder": {
        "pt": "Selecione o diretório base do dataset",
        "en": "Select the dataset's base directory",
    },
    "pick.failed": {
        "pt": "Falha ao abrir o seletor: {error}",
        "en": "Could not open the picker: {error}",
    },
    "pick.no_tkinter": {
        "pt": "O tkinter não está disponível nesta instalação do Python.",
        "en": "tkinter is not available on this Python installation.",
    },
    "pick.container": {
        "pt": (
            "O seletor nativo não abre dentro do container (sem display). "
            "Digite o caminho montado, por exemplo /work/datasets/meu-dataset."
        ),
        "en": (
            "The native picker does not open inside the container (no display). "
            "Type the mounted path, for example /work/datasets/my-dataset."
        ),
    },
    # ── dataset scans: split detection ───────────────────────────────────────
    "detect.path_empty": {
        "pt": "Informe o caminho do diretório base do dataset.",
        "en": "Enter the path of the dataset's base directory.",
    },
    "detect.not_found": {
        "pt": "O diretório '{path}' não foi encontrado no disco.",
        "en": "The directory '{path}' was not found on disk.",
    },
    "detect.not_a_folder": {
        "pt": "O caminho '{path}' existe mas não é uma pasta.",
        "en": "The path '{path}' exists but is not a folder.",
    },
    "detect.no_permission": {
        "pt": "Sem permissão de leitura em '{path}'.",
        "en": "No read permission on '{path}'.",
    },
    "detect.no_subfolders": {
        "pt": (
            "Nenhuma subpasta encontrada em '{path}'. Esperado pastas separando "
            "treino, validação e teste."
        ),
        "en": (
            "No subfolders found in '{path}'. Expected folders separating "
            "training, validation and test."
        ),
    },
    "detect.role_train": {"pt": "treino", "en": "training"},
    "detect.role_val": {"pt": "validação", "en": "validation"},
    "detect.role_test": {"pt": "teste", "en": "test"},
    "detect.partial": {
        "pt": (
            "Detectado parcialmente. Faltando: {missing}. Selecione manualmente "
            "as pastas restantes."
        ),
        "en": (
            "Partially detected. Missing: {missing}. Select the remaining folders "
            "by hand."
        ),
    },
    "detect.found": {
        "pt": (
            "Splits detectados: treino='{train}', validação='{val}', teste='{test}'."
        ),
        "en": (
            "Splits detected: training='{train}', validation='{val}', test='{test}'."
        ),
    },
    "detect.unrecognized": {
        "pt": (
            "Não foi possível identificar automaticamente os splits. Subpastas "
            "encontradas: {found}. Selecione manualmente qual é treino / "
            "validação / teste."
        ),
        "en": (
            "The splits could not be identified automatically. Subfolders found: "
            "{found}. Select by hand which one is training / validation / test."
        ),
    },
    # ── dataset scans: stats, samples, previews ──────────────────────────────
    "scan.base_missing": {
        "pt": "Diretório base não encontrado: {path}",
        "en": "Base directory not found: {path}",
    },
    "scan.dir_missing": {
        "pt": "Diretório não encontrado: {path}",
        "en": "Directory not found: {path}",
    },
    "scan.split_missing": {
        "pt": "Split '{split}' não encontrado.",
        "en": "Split '{split}' not found.",
    },
    "scan.split_missing_in": {
        "pt": "Split '{split}' não encontrado em {path}.",
        "en": "Split '{split}' not found in {path}.",
    },
    "scan.split_missing_dataset": {
        "pt": "Split '{split}' não encontrado neste dataset.",
        "en": "Split '{split}' not found in this dataset.",
    },
    "scan.split_no_classes": {
        "pt": "Nenhuma classe encontrada no split.",
        "en": "No class found in the split.",
    },
    "scan.class_no_images": {
        "pt": "Sem imagens no diretório {path}.",
        "en": "No images in the directory {path}.",
    },
    "scan.split_no_images": {
        "pt": "Sem imagens no split '{split}'.",
        "en": "No images in split '{split}'.",
    },
    "scan.no_boxes": {
        "pt": "Nenhuma caixa anotada encontrada neste split.",
        "en": "No annotated box found in this split.",
    },
    "scan.no_yolo_split": {
        "pt": (
            "Nenhum split YOLO encontrado (esperado 'images/<split>' "
            "ou '<split>/images')."
        ),
        "en": ("No YOLO split found (expected 'images/<split>' or '<split>/images')."),
    },
    "gpu.context_broken": {
        "pt": (
            "A GPU deste servidor parou de aceitar trabalho depois de um erro de CUDA "
            "num treino anterior (veja o erro dele no histórico). Feche e abra o "
            "VisionForge de novo para continuar treinando."
        ),
        "en": (
            "This server's GPU stopped accepting work after a CUDA error in an "
            "earlier run (see its error in the history). Close and reopen "
            "VisionForge to keep training."
        ),
    },
    "segmentation.mask_id_out_of_range": {
        "pt": (
            "Há máscaras com o id de classe {found}, mas o modelo tem num_classes = "
            "{num_classes} (ids de 0 a {last}). Aumente num_classes para pelo menos "
            "{needed} ou marque esses pixels com o ignore_index ({ignore})."
        ),
        "en": (
            "Some masks contain class id {found}, but the model has num_classes = "
            "{num_classes} (ids 0 to {last}). Raise num_classes to at least "
            "{needed}, or mark those pixels with the ignore_index ({ignore})."
        ),
    },
    "scan.no_seg_split": {
        "pt": "Nenhum split encontrado (esperado <split>/{{imagens,máscaras}}).",
        "en": "No split found (expected <split>/{{images,masks}}).",
    },
    # ── dataset checks at submit time (the run is refused before it is queued) ──
    "submit.detection_empty_train": {
        "pt": "O split de treino do dataset de detecção não existe ou não tem nenhuma imagem.",
        "en": "The detection dataset's train split does not exist or has no images.",
    },
    "submit.segmentation_no_train_dir": {
        "pt": "Pasta de treino da segmentação não encontrada: {path}",
        "en": "Segmentation train folder not found: {path}",
    },
    "submit.segmentation_no_pairs": {
        "pt": (
            "O split de treino não tem nenhum par imagem↔máscara (imagens: {images}, "
            "máscaras: {masks}); os nomes dos arquivos, sem a extensão, precisam coincidir."
        ),
        "en": (
            "The train split has no image-mask pair (images: {images}, masks: {masks}); "
            "file names, without the extension, must match."
        ),
    },
    "submit.regression_no_train_csv": {
        "pt": "CSV de treino da regressão não encontrado: {path}",
        "en": "Regression train CSV not found: {path}",
    },
    "submit.regression_missing_columns": {
        "pt": "Colunas ausentes em {csv}: {missing}. Colunas encontradas: {found}.",
        "en": "Columns missing from {csv}: {missing}. Columns found: {found}.",
    },
    "submit.regression_empty_manifest": {
        "pt": "O CSV de treino {csv} está sem linhas de dados.",
        "en": "The train CSV {csv} has no data rows.",
    },
    "submit.num_classes_mismatch": {
        "pt": (
            "num_classes={num_classes}, mas a pasta de treino tem {found} pastas de "
            "classe ({names}). Ajuste num_classes para {found} ou corrija as pastas."
        ),
        "en": (
            "num_classes={num_classes}, but the train folder has {found} class folders "
            "({names}). Set num_classes to {found} or fix the folders."
        ),
    },
    "submit.binary_folders": {
        "pt": (
            "A tarefa binária precisa de exatamente 2 pastas de classe no treino "
            "(1 saída para 2 pastas), mas há {found}: {names}."
        ),
        "en": (
            "A binary task needs exactly 2 class folders in train (1 output for 2 "
            "folders), but there are {found}: {names}."
        ),
    },
    # ── regression manifest rows (raised while the dataset loads) ──
    "regdata.manifest_not_found": {
        "pt": "Manifest de regressão não encontrado: {path}",
        "en": "Regression manifest not found: {path}",
    },
    "regdata.missing_columns": {
        "pt": "O manifest '{path}' não tem a(s) coluna(s): {missing}. Colunas encontradas: {found}.",
        "en": "Manifest '{path}' is missing column(s): {missing}. Found: {found}.",
    },
    "regdata.empty_image": {
        "pt": "Manifest '{path}', linha {line}: valor vazio em '{column}'.",
        "en": "Manifest '{path}' row {line}: empty '{column}' value.",
    },
    "regdata.non_numeric_target": {
        "pt": "Manifest '{path}', linha {line}: alvo não numérico ({error}).",
        "en": "Manifest '{path}' row {line}: non-numeric target ({error}).",
    },
    "regdata.non_finite_target": {
        "pt": (
            "Manifest '{path}', linha {line}: alvo '{column}' não finito "
            "('{value}'). Corrija ou remova a linha."
        ),
        "en": (
            "Manifest '{path}' row {line}: non-finite '{column}' target "
            "('{value}'). Fix or remove the row."
        ),
    },
    "scan.anomaly_train_missing": {
        "pt": "Pasta de treino normal não encontrada: {train_dir}/{normal_dir}",
        "en": "Normal training folder not found: {train_dir}/{normal_dir}",
    },
    "scan.anomaly_train_empty": {
        "pt": "Nenhuma imagem normal no treino — o treino falharia.",
        "en": "No normal image in training — the training would fail.",
    },
    "scan.no_manifest": {
        "pt": "Nenhum CSV de manifest encontrado na pasta base.",
        "en": "No manifest CSV found in the base folder.",
    },
    "scan.manifest_unreadable": {
        "pt": "O manifest '{name}' não é um CSV em texto UTF-8.",
        "en": "The manifest '{name}' is not a UTF-8 text CSV.",
    },
    "scan.class_names_not_utf8": {
        "pt": "O arquivo '{name}' não está em UTF-8. Salve-o de novo com a codificação UTF-8.",
        "en": "The file '{name}' is not UTF-8. Save it again with UTF-8 encoding.",
    },
    "preview.unreadable_image": {
        "pt": "Não foi possível abrir a imagem '{name}' para a prévia.",
        "en": "Could not open the image '{name}' for the preview.",
    },
    "preview.bad_transforms": {
        "pt": "Ajuste de aumento de dados inválido: {fields}.",
        "en": "Invalid augmentation setting: {fields}.",
    },
    # ── testing a finished run on another folder ─────────────────────────────
    "testrun.manifest_image_outside": {
        "pt": (
            "A linha {line} do manifest aponta para uma imagem fora das pastas "
            "de datasets deste servidor."
        ),
        "en": (
            "Line {line} of the manifest points at an image outside this "
            "server's dataset folders."
        ),
    },
    "testrun.path_not_found": {
        "pt": "Caminho não encontrado: {path}",
        "en": "Path not found: {path}",
    },
    "testrun.not_class_root": {
        "pt": (
            "{path} não tem subpastas: parece a pasta de uma classe só. Escolha "
            "a pasta que contém uma subpasta por classe (ex.: a pasta test/)."
        ),
        "en": (
            "{path} has no sub-folders: it looks like a single class folder. "
            "Choose the folder that contains one sub-folder per class (e.g. test/)."
        ),
    },
    "testrun.regression_needs_csv": {
        "pt": (
            "Regressão avalia um manifesto: escolha o arquivo .csv com a coluna "
            "de imagem e a(s) coluna(s) alvo, não uma pasta."
        ),
        "en": (
            "Regression is scored on a manifest: choose the .csv file with the "
            "image column and the target column(s), not a folder."
        ),
    },
    "testrun.no_checkpoint": {
        "pt": "Run '{run}' não tem um checkpoint utilizável (artifacts.model: {model}).",
        "en": "Run '{run}' has no usable checkpoint (artifacts.model: {model}).",
    },
    "testrun.no_rows": {
        "pt": "Nenhuma linha utilizável em {path}.",
        "en": "No usable row in {path}.",
    },
    "testrun.no_pairs": {
        "pt": "Nenhum par imagem/máscara encontrado em {path}.",
        "en": "No image/mask pair found in {path}.",
    },
    "testrun.masks_missing": {
        "pt": (
            "A pasta {split} tem '{images}', mas não tem a pasta de máscaras "
            "'{masks}' ({masks_path}). Segmentação pareia cada imagem com a "
            "máscara de mesmo nome."
        ),
        "en": (
            "The folder {split} has '{images}' but not the masks folder "
            "'{masks}' ({masks_path}). Segmentation pairs each image with the "
            "mask of the same name."
        ),
    },
    "testrun.anomaly_train_missing": {
        "pt": (
            "A detecção de anomalias calibra o limiar com as imagens normais de "
            "treino, e elas não existem em {path}. Escolha uma pasta de teste que "
            "esteja ao lado da pasta '{train_dir}' (layout MVTec: "
            "{train_dir}/{normal_dir}/ e a pasta de teste na mesma pasta pai)."
        ),
        "en": (
            "Anomaly detection calibrates its threshold on the normal training "
            "images, and they do not exist in {path}. Choose a test folder that "
            "sits next to the '{train_dir}' folder (MVTec layout: "
            "{train_dir}/{normal_dir}/ and the test folder under the same parent)."
        ),
    },
    "testrun.anomaly_train_outside": {
        "pt": (
            "A detecção de anomalias calibra o limiar com as imagens normais de "
            "treino, que ficam ao lado da pasta de teste escolhida, e neste "
            "servidor essa pasta de treino está fora das suas pastas de datasets. "
            "Escolha a pasta de teste dentro de um dataset que tenha a pasta de "
            "treino junto."
        ),
        "en": (
            "Anomaly detection calibrates its threshold on the normal training "
            "images, found next to the chosen test folder, and on this server "
            "that training folder is outside your dataset folders. Choose the "
            "test folder inside a dataset that holds its training folder too."
        ),
    },
    "detection.ultralytics_missing": {
        "pt": (
            "O backend Ultralytics (YOLO / RT-DETR) vem com o VisionForge e não "
            "foi encontrado: a instalação parece danificada. Reinstale com "
            "{command} e reinicie o VisionForge, ou escolha o backend torchvision."
        ),
        "en": (
            "The Ultralytics backend (YOLO / RT-DETR) ships with VisionForge and "
            "is missing: the install looks damaged. Reinstall with {command} and "
            "restart VisionForge, or pick the torchvision backend."
        ),
    },
    "export.torchvision_detection": {
        "pt": (
            "Export ONNX para detectores torchvision ainda não é suportado; "
            "use o backend Ultralytics."
        ),
        "en": (
            "ONNX export for torchvision detectors is not supported yet; use the "
            "Ultralytics backend."
        ),
    },
    "export.no_checkpoint": {
        "pt": "Run '{run}' não tem checkpoint registrado em artifacts.model.",
        "en": "Run '{run}' has no checkpoint recorded in artifacts.model.",
    },
    "export.provider_unavailable": {
        "pt": (
            "O provider '{provider}' não está disponível nesta máquina "
            "(disponíveis: {available})."
        ),
        "en": (
            "Provider '{provider}' is not available on this machine "
            "(available: {available})."
        ),
    },
    "export.anomaly_unfitted": {
        "pt": (
            "O checkpoint PatchCore da run '{run}' tem o banco de memória vazio: "
            "sem ele não há escore para exportar. Treine a run de novo."
        ),
        "en": (
            "Run '{run}' has a PatchCore checkpoint with an empty memory bank: "
            "without it there is no score to export. Train the run again."
        ),
    },
    # ── Grad-CAM (gui/api/torch_gradcam.py, core/gradcam.py) ─────────────────
    "gradcam.unsupported_task": {
        "pt": (
            "Grad-CAM não está disponível para a tarefa '{task}' (suportadas: "
            "classification, regression, segmentation)."
        ),
        "en": (
            "Grad-CAM is not available for task '{task}' (supported: "
            "classification, regression, segmentation)."
        ),
    },
    "gradcam.target_out_of_range": {
        "pt": "O modelo não tem a saída {target} para o Grad-CAM: use de 0 a {last}.",
        "en": "The model has no output {target} for Grad-CAM: use 0 to {last}.",
    },
    "gradcam.no_conv_layer": {
        "pt": "O modelo não tem uma camada nn.Conv2d para o Grad-CAM usar.",
        "en": "Model has no nn.Conv2d layer to target for Grad-CAM.",
    },
    "testrun.batch_unsupported": {
        "pt": "Inferência em lote não é suportada para runs de '{task}' ainda.",
        "en": "Batch inference is not supported for '{task}' runs yet.",
    },
    "testrun.batch_mask_clash": {
        "pt": (
            "As imagens '{first}' e '{second}' gravariam a mesma máscara "
            "'{mask}': a máscara leva o nome da imagem sem a extensão. "
            "Renomeie uma delas."
        ),
        "en": (
            "Images '{first}' and '{second}' would write the same mask "
            "'{mask}': a mask takes its image's name without the extension. "
            "Rename one of them."
        ),
    },
    # ── third-party exporters (ADR-244) ──────────────────────────────────────
    "exporters.load_failed": {
        "pt": "Exportador '{entry}' ignorado: falha ao carregar ({error}).",
        "en": "Exporter '{entry}' skipped: it failed to load ({error}).",
    },
    "exporters.bad_protocol": {
        "pt": "Exportador '{entry}' ignorado: precisa de name, description e export().",
        "en": "Exporter '{entry}' skipped: it needs name, description and export().",
    },
    "exporters.duplicate": {
        "pt": "Exportador '{entry}' ignorado: o nome '{name}' já está em uso.",
        "en": "Exporter '{entry}' skipped: the name '{name}' is already taken.",
    },
    "exporters.no_run_json": {
        "pt": "'{run_dir}' não é um run: falta o run.json.",
        "en": "'{run_dir}' is not a run: run.json is missing.",
    },
    "exporters.bad_option": {
        "pt": "Opção inválida '{option}': use chave=valor.",
        "en": "Invalid option '{option}': use key=value.",
    },
    "exporters.usage": {
        "pt": "informe run_dir e --to NOME (ou use --list).",
        "en": "give run_dir and --to NAME (or use --list).",
    },
    "exporters.unknown": {
        "pt": "Exportador '{name}' desconhecido. Disponíveis: {available}.",
        "en": "Unknown exporter '{name}'. Available: {available}.",
    },
    "exporters.none_installed": {
        "pt": "Nenhum exportador de terceiros instalado.",
        "en": "No third-party exporter installed.",
    },
    "exporters.none_available": {
        "pt": "nenhum",
        "en": "none",
    },
    # ── operator commands for a server (ADR-257) ─────────────────────────────
    "server_admin.col_person": {"pt": "PESSOA", "en": "PERSON"},
    "server_admin.col_slug": {"pt": "PASTA", "en": "SLUG"},
    "server_admin.col_disk": {"pt": "DISCO", "en": "DISK"},
    "server_admin.col_runs": {"pt": "Nº RUNS", "en": "RUNS"},
    "server_admin.col_datasets": {"pt": "Nº DATASETS", "en": "DATASETS"},
    "server_admin.col_last": {"pt": "ÚLTIMA ATIVIDADE", "en": "LAST ACTIVITY"},
    "server_admin.no_people": {
        "pt": "Nenhuma pessoa neste servidor (pasta {folder}).",
        "en": "No person on this server (folder {folder}).",
    },
    "server_admin.default_refused": {
        "pt": "O perfil padrão é o da instalação local, não de uma pessoa do "
        "servidor: não é exportado nem removido por este comando.",
        "en": "The default profile belongs to the local install, not to a person "
        "of the server: this command neither exports nor removes it.",
    },
    "server_admin.unknown": {
        "pt": "Nenhuma pessoa '{person}' em {folder}. Use a pasta ou o login que "
        "'visionforge server people' mostra, na pasta em que o servidor roda.",
        "en": "No person '{person}' in {folder}. Use the slug or the login "
        "'visionforge server people' shows, in the folder the server runs in.",
    },
    "server_admin.linked": {
        "pt": "{path} é um link, não uma pasta de perfil: nada foi feito.",
        "en": "{path} is a link, not a profile folder: nothing was done.",
    },
    "server_admin.export_exists": {
        "pt": "{path} já existe; escolha outro nome (nada foi sobrescrito).",
        "en": "{path} already exists; choose another name (nothing was overwritten).",
    },
    "server_admin.export_inside": {
        "pt": "O .zip não pode ficar dentro da pasta da própria pessoa ({folder}).",
        "en": "The .zip cannot be inside the person's own folder ({folder}).",
    },
    "server_admin.export_failed": {
        "pt": "Não foi possível gravar {path}: {reason}",
        "en": "Could not write {path}: {reason}",
    },
    "server_admin.exported": {
        "pt": "{path}: {files} arquivos, {size}. Tokens salvos ficaram de fora: "
        "{tokens}.",
        "en": "{path}: {files} files, {size}. Saved tokens were left out: {tokens}.",
    },
    "server_admin.none": {"pt": "nenhum", "en": "none"},
    "server_admin.kind_profile": {"pt": "pasta do perfil", "en": "profile folder"},
    "server_admin.kind_wandb": {
        "pt": "pasta local do W&B",
        "en": "W&B local folder",
    },
    "server_admin.kind_colab": {"pt": "login do Colab", "en": "Colab login"},
    "server_admin.kind_token": {"pt": "token {service}", "en": "{service} token"},
    "server_admin.would_remove": {
        "pt": "Seria removido de '{slug}' ({name}):",
        "en": "Would remove of '{slug}' ({name}):",
    },
    "server_admin.holding": {
        "pt": "  {what}: {path} ({files} arquivos, {size})",
        "en": "  {what}: {path} ({files} files, {size})",
    },
    "server_admin.dry_run": {
        "pt": "Nada foi apagado. Pare o servidor e repita com --yes --server-stopped.",
        "en": "Nothing was deleted. Stop the server and repeat with --yes "
        "--server-stopped.",
    },
    "server_admin.need_stopped": {
        "pt": "--yes apaga sem volta, e a fila do servidor fica só na memória "
        "dele: pare o servidor e passe também --server-stopped.",
        "en": "--yes deletes for good, and the server keeps its queue only in "
        "memory: stop the server and also pass --server-stopped.",
    },
    "server_admin.removed": {
        "pt": "Removido: {what} ({path})",
        "en": "Removed: {what} ({path})",
    },
    "server_admin.remove_failed": {
        "pt": "Não foi possível apagar {path}: {reason}",
        "en": "Could not delete {path}: {reason}",
    },
    # ── runs and the queue ───────────────────────────────────────────────────
    "evidence.audit_failed": {
        "pt": "Não foi possível auditar as imagens: {error}",
        "en": "Could not audit images: {error}",
    },
    "evidence.bundle_failed": {
        "pt": "Não foi possível exportar o experimento: {error}",
        "en": "Could not export the experiment: {error}",
    },
    "evidence.run_busy": {
        "pt": "Este run está em execução ou aguarda retomada. Exporte após o término.",
        "en": "This run is active or queued for continuation. Export after it finishes.",
    },
    "evidence.export_busy": {
        "pt": "O experimento está sendo exportado. Aguarde o término antes de continuar.",
        "en": "The experiment is being exported. Wait for it to finish before continuing.",
    },
    "run.not_found": {
        "pt": "Run '{run_id}' não encontrado.",
        "en": "Run '{run_id}' not found.",
    },
    "run.still_running": {
        "pt": "O experimento ainda está em execução.",
        "en": "Experiment is still running.",
    },
    "run.failed": {
        "pt": "O experimento falhou: {error}",
        "en": "Experiment failed: {error}",
    },
    "run.no_message": {"pt": "(sem mensagem)", "en": "(no message)"},
    # A server job's child process (ADR-248).
    "job.child_start": {
        "pt": "Não foi possível iniciar o processo do treino: {error}",
        "en": "Could not start the training's process: {error}",
    },
    "job.child_killed": {
        "pt": (
            "O treino não parou em {seconds} s depois do pedido e o processo "
            "dele foi encerrado; o que já estava salvo na pasta do run ficou."
        ),
        "en": (
            "The training did not stop within {seconds} s of the request and "
            "its process was ended; what was already saved in the run folder stays."
        ),
    },
    "job.child_too_much": {
        "pt": (
            "O processo do treino escreveu uma linha de mais de {limit} MiB e "
            "foi encerrado."
        ),
        "en": (
            "The training's process wrote a line of more than {limit} MiB and "
            "was ended."
        ),
    },
    "job.child_died": {
        "pt": (
            "O processo do treino terminou (código {code}) sem dizer como o run "
            "acabou; o log do servidor tem a saída dele."
        ),
        "en": (
            "The training's process ended (code {code}) without saying how the "
            "run ended; the server's log has its output."
        ),
    },
    "run.resuming_label": {
        "pt": "{name} (retomando)",
        "en": "{name} (resuming)",
    },
    "run.nothing_to_continue": {
        "pt": "O run '{run_id}' não tem mais nada a continuar.",
        "en": "Run '{run_id}' has nothing left to continue.",
    },
    "hub.request_invalid": {
        "pt": "Pedido inválido para o Hugging Face Hub.",
        "en": "Invalid Hugging Face Hub request.",
    },
    "hub.token_invalid": {
        "pt": _TOKEN_INVALID_PT,
        "en": _TOKEN_INVALID_EN,
    },
    "hub.token_missing": {
        "pt": "Salve um token do Hugging Face neste perfil antes de enviar.",
        "en": "Save a Hugging Face token in this profile before uploading.",
    },
    "hub.run_not_found": {
        "pt": _RUN_NOT_FOUND_PT,
        "en": _RUN_NOT_FOUND_EN,
    },
    "hub.artifact_missing": {
        "pt": "O checkpoint ou o registro desta execução não foi encontrado.",
        "en": "The checkpoint or the record of this run was not found.",
    },
    "hub.repo_invalid": {
        "pt": "Informe o destino no formato usuário/modelo.",
        "en": "Enter the destination as user/model.",
    },
    "hub.preview_changed": {
        "pt": _PREVIEW_CHANGED_PT,
        "en": _PREVIEW_CHANGED_EN,
    },
    "hub.private_required": {
        "pt": "O repositório precisa ser privado. Use um destino novo ou torne-o privado no Hub.",
        "en": "The repository must be private. Use a new destination or make it private on the Hub.",
    },
    "hub.package_invalid": {
        "pt": "Esta execução não pode ser exportada: {reason}",
        "en": "This run cannot be exported: {reason}",
    },
    "hub.export_failed": {
        "pt": "O envio ao Hugging Face Hub falhou. Confira o token, a conexão e o nome do repositório.",
        "en": "The Hugging Face Hub upload failed. Check the token, the connection and the repository name.",
    },
    "github.request_invalid": {
        "pt": "Pedido inválido para o GitHub.",
        "en": "Invalid GitHub request.",
    },
    "github.token_invalid": {
        "pt": _TOKEN_INVALID_PT,
        "en": _TOKEN_INVALID_EN,
    },
    "github.token_missing": {
        "pt": "Salve um token do GitHub neste perfil antes de enviar.",
        "en": "Save a GitHub token in this profile before uploading.",
    },
    "github.token_rejected": {
        "pt": "O GitHub recusou o token. Confira se ele foi copiado inteiro e se não expirou.",
        "en": "GitHub refused the token. Check that it was copied whole and has not expired.",
    },
    "github.token_forbidden": {
        "pt": "O token não pode escrever neste repositório. Dê a ele a permissão Contents: leitura e escrita para este repositório.",
        "en": "The token cannot write to this repository. Give it the Contents: read and write permission for this repository.",
    },
    "github.repo_not_found": {
        "pt": "Repositório não encontrado, ou o token não tem acesso a ele. Crie o repositório privado no GitHub antes.",
        "en": "Repository not found, or the token has no access to it. Create the private repository on GitHub first.",
    },
    "github.repo_invalid": {
        "pt": "Informe o repositório no formato usuário/repositório.",
        "en": "Enter the repository as user/repository.",
    },
    "github.private_required": {
        "pt": "O repositório precisa ser privado. Torne-o privado no GitHub ou use outro.",
        "en": "The repository must be private. Make it private on GitHub or use another one.",
    },
    "github.run_not_found": {
        "pt": _RUN_NOT_FOUND_PT,
        "en": _RUN_NOT_FOUND_EN,
    },
    "github.artifact_missing": {
        "pt": _RECORD_MISSING_PT,
        "en": _RECORD_MISSING_EN,
    },
    "github.package_invalid": {
        "pt": _UPLOAD_REFUSED_PT,
        "en": _UPLOAD_REFUSED_EN,
    },
    "github.preview_changed": {
        "pt": _PREVIEW_CHANGED_PT,
        "en": _PREVIEW_CHANGED_EN,
    },
    "github.export_failed": {
        "pt": "O envio ao GitHub falhou. Confira a conexão e tente de novo.",
        "en": "The GitHub upload failed. Check the connection and try again.",
    },
    "github.oauth_off": {
        "pt": "A conexão com o GitHub não está configurada neste servidor. Cole um token do GitHub.",
        "en": "Connecting with GitHub is not set up on this server. Paste a GitHub token instead.",
    },
    "github.oauth_state_invalid": {
        "pt": "Este pedido de conexão com o GitHub não vale mais: expirou, já foi usado ou é de outra conta. Comece de novo pelo botão Conectar com GitHub.",
        "en": "This GitHub connection request is no longer valid: it expired, was already used or belongs to another account. Start again from the Connect with GitHub button.",
    },
    "dvc.request_invalid": {
        "pt": "Pedido inválido para o DVC.",
        "en": "Invalid DVC request.",
    },
    "dvc.remote_client": {
        "pt": "O DVC só funciona no computador onde o VisionForge roda: ele grava numa pasta e roda git e DVC nesta máquina.",
        "en": "DVC only works on the computer running VisionForge: it writes to a folder and runs git and DVC on this machine.",
    },
    "dvc.foreign_origin": {
        "pt": "Pedido recusado: ele veio de outra página.",
        "en": "Request refused: it came from another page.",
    },
    "dvc.repo_invalid": {
        "pt": "Informe o caminho completo da pasta do repositório.",
        "en": "Enter the full path of the repository folder.",
    },
    "dvc.repo_not_ready": {
        "pt": "A pasta não é um repositório git com DVC. Use Preparar pasta antes.",
        "en": "The folder is not a git repository with DVC. Use Prepare folder first.",
    },
    "dvc.prepare_refused": {
        "pt": "Não dá para preparar este caminho: ele é um arquivo, ou a pasta de cima não existe.",
        "en": "This path cannot be prepared: it is a file, or its parent folder does not exist.",
    },
    "dvc.git_missing": {
        "pt": "O git não foi encontrado neste computador. Instale o Git e reabra o VisionForge.",
        "en": "git was not found on this computer. Install Git and reopen VisionForge.",
    },
    "dvc.dvc_missing": {
        "pt": "O DVC não foi encontrado. Instale o extra visionforge-studio[dvc], ou o DVC no PATH, e reabra o VisionForge.",
        "en": "DVC was not found. Install the visionforge-studio[dvc] extra, or DVC on the PATH, and reopen VisionForge.",
    },
    "dvc.git_failed": {
        "pt": "O git falhou em {step}. Confira se o git tem nome e e-mail configurados e se um hook do repositório não bloqueou o commit. O log do servidor tem a saída.",
        "en": "git failed at {step}. Check that git has a name and e-mail configured and that no repository hook blocked the commit. The server log has the output.",
    },
    "dvc.dvc_failed": {
        "pt": "O DVC falhou em {step}. O log do servidor tem a saída.",
        "en": "DVC failed at {step}. The server log has the output.",
    },
    "dvc.disk_failed": {
        "pt": "Não foi possível ler a execução ou gravar no repositório: {reason}. O log do servidor tem o caminho.",
        "en": "Could not read the run or write to the repository: {reason}. The server log has the path.",
    },
    "dvc.run_not_found": {
        "pt": _RUN_NOT_FOUND_PT,
        "en": _RUN_NOT_FOUND_EN,
    },
    "dvc.artifact_missing": {
        "pt": _RECORD_MISSING_PT,
        "en": _RECORD_MISSING_EN,
    },
    "dvc.package_invalid": {
        "pt": _UPLOAD_REFUSED_PT,
        "en": _UPLOAD_REFUSED_EN,
    },
    "dvc.preview_changed": {
        "pt": _PREVIEW_CHANGED_PT,
        "en": _PREVIEW_CHANGED_EN,
    },
    "zenodo.request_invalid": {
        "pt": "Pedido inválido para o Zenodo.",
        "en": "Invalid Zenodo request.",
    },
    "zenodo.token_invalid": {
        "pt": _TOKEN_INVALID_PT,
        "en": _TOKEN_INVALID_EN,
    },
    "zenodo.token_missing": {
        "pt": "Salve um token do Zenodo neste perfil antes de enviar.",
        "en": "Save a Zenodo token in this profile before uploading.",
    },
    "zenodo.token_rejected": {
        "pt": "O Zenodo recusou o token. Confira se ele é deste site (Zenodo ou Sandbox) e se tem o escopo deposit:write.",
        "en": "Zenodo refused the token. Check that it belongs to this site (Zenodo or Sandbox) and has the deposit:write scope.",
    },
    "zenodo.run_not_found": {
        "pt": _RUN_NOT_FOUND_PT,
        "en": _RUN_NOT_FOUND_EN,
    },
    "zenodo.artifact_missing": {
        "pt": _RECORD_MISSING_PT,
        "en": _RECORD_MISSING_EN,
    },
    "zenodo.package_invalid": {
        "pt": _UPLOAD_REFUSED_PT,
        "en": _UPLOAD_REFUSED_EN,
    },
    "zenodo.preview_changed": {
        "pt": _PREVIEW_CHANGED_PT,
        "en": _PREVIEW_CHANGED_EN,
    },
    "zenodo.export_failed": {
        "pt": "O envio ao Zenodo falhou. Confira a conexão e tente de novo.",
        "en": "The Zenodo upload failed. Check the connection and try again.",
    },
    "wandb.request_invalid": {
        "pt": "Pedido inválido para o Weights & Biases.",
        "en": "Invalid Weights & Biases request.",
    },
    "wandb.token_invalid": {
        "pt": "Chave inválida: cole a chave de API inteira, sem espaços.",
        "en": "Invalid key: paste the whole API key, without spaces.",
    },
    "wandb.token_missing": {
        "pt": "Salve uma chave de API do W&B neste perfil antes de enviar.",
        "en": "Save a W&B API key in this profile before uploading.",
    },
    "wandb.name_invalid": {
        "pt": "Use só letras, números, ponto, hífen e sublinhado (até 128).",
        "en": "Use only letters, digits, dot, hyphen and underscore (up to 128).",
    },
    "wandb.retry_unavailable": {
        "pt": "O envio ao W&B está indisponível para esta execução ou perfil.",
        "en": "W&B export is unavailable for this run or profile.",
    },
    "comet.request_invalid": {
        "pt": "Pedido inválido para o Comet.",
        "en": "Invalid Comet request.",
    },
    "comet.token_invalid": {
        "pt": "Chave inválida: cole a chave de API inteira, sem espaços.",
        "en": "Invalid key: paste the whole API key, without spaces.",
    },
    "comet.token_missing": {
        "pt": "Salve uma chave de API do Comet neste perfil antes de enviar.",
        "en": "Save a Comet API key in this profile before uploading.",
    },
    "comet.name_invalid": {
        "pt": "Use só minúsculas, números, ponto, hífen e sublinhado (até 100).",
        "en": "Use only lower-case letters, digits, dot, hyphen and underscore (up to 100).",
    },
    "comet.retry_unavailable": {
        "pt": "O envio ao Comet está indisponível para esta execução ou perfil.",
        "en": "Comet export is unavailable for this run or profile.",
    },
    "code.tour_missing": {
        "pt": "Ainda não há código comentado para esta tarefa.",
        "en": "There is no annotated code for this task yet.",
    },
    "code.custom.summary.data": {
        "pt": "Monta os carregadores de treino, validação e teste da sua tarefa.",
        "en": "Builds your task's training, validation and test loaders.",
    },
    "code.custom.summary.model": {
        "pt": "Cria a rede da sua tarefa, nova a cada treino.",
        "en": "Creates your task's network, fresh for every training.",
    },
    "code.custom.summary.loss": {
        "pt": "Calcula a perda de um lote, que o treino minimiza.",
        "en": "Computes the loss of one batch, which the training minimizes.",
    },
    "code.custom.summary.validate": {
        "pt": "Mede o modelo num conjunto e devolve as métricas da sua tarefa.",
        "en": "Measures the model on a set and returns your task's metrics.",
    },
    "code.custom.summary.train": {
        "pt": "O laço de treino inteiro é seu: o VisionForge só chama esta função.",
        "en": "The whole training loop is yours: VisionForge only calls this function.",
    },
    "code.custom.note.data": {
        "pt": "O motor chama esta função uma vez, no início do treino. Devolve (treino, validação, teste ou None).",
        "en": "The engine calls this function once, at the start of the training. It returns (train, validation, test or None).",
    },
    "code.custom.note.model": {
        "pt": "O motor chama esta função uma vez por treino e move a rede para o dispositivo escolhido.",
        "en": "The engine calls this function once per training and moves the network to the chosen device.",
    },
    "code.custom.note.loss": {
        "pt": "O motor chama esta função a cada lote de treino. O valor que ela devolve é retropropagado e o otimizador atualiza os pesos.",
        "en": "The engine calls this function on every training batch. The value it returns is back-propagated and used by the optimizer.",
    },
    "code.custom.note.validate": {
        "pt": "O motor chama esta função ao fim de cada época. As chaves devolvidas devem ser as métricas declaradas em @register_task.",
        "en": "The engine calls this function at the end of every epoch. The keys it returns must be the metrics declared in @register_task.",
    },
    "code.custom.note.train": {
        "pt": "Esta função substitui o laço do motor (Nível 2): épocas, checkpoints e eventos ficam por sua conta.",
        "en": "This function replaces the engine's loop (Level 2): epochs, checkpoints and events are up to you.",
    },
    "code.custom.no_source": {
        "pt": "Não foi possível ler o código de {name}: o Python não tem o texto-fonte dele (função embutida, extensão em C ou arquivo que mudou depois da importação).",
        "en": "Could not read the code of {name}: Python has no source text for it (a builtin, a C extension, or a file that changed after the import).",
    },
    "code.data.resize": {
        "pt": "Toda imagem fica do mesmo tamanho (image_size × image_size): a rede recebe um tensor de forma fixa. O Resize ajusta o lado menor e o CenterCrop corta o centro.",
        "en": "Every image gets the same size (image_size × image_size): the network takes a tensor of fixed shape. Resize scales the shorter side and CenterCrop cuts the centre.",
    },
    "code.data.augment": {
        "pt": "Aumento de dados, só no treino: a cada época a mesma foto chega um pouco diferente (espelhada, girada, com outra cor). O modelo aprende a forma, não a foto exata.",
        "en": "Data augmentation, training only: each epoch the same photo arrives slightly different (flipped, rotated, recoloured). The model learns the shape, not the exact photo.",
    },
    "code.data.tensor": {
        "pt": "ToTensor transforma a imagem em números de 0 a 1, no formato [canais, altura, largura]. Normalize centraliza cada canal com a média e o desvio que a rede viu no pré-treino.",
        "en": "ToTensor turns the image into numbers from 0 to 1, shaped [channels, height, width]. Normalize centres each channel with the mean and deviation the network saw in pre-training.",
    },
    "code.model.family": {
        "pt": "Ramo da família {family}: a arquitetura termina numa camada linear com uma saída por classe do ImageNet (1000). Ela é trocada por uma nova, com uma saída por classe do seu dataset (uma só no binário). O resto da rede continua igual; com pesos pré-treinados, ele já sabe ver bordas e texturas.",
        "en": "The {family} family branch: the architecture ends in a linear layer with one output per ImageNet class (1000). It is replaced by a new one with one output per class of your dataset (a single one for binary). The rest of the network stays the same; with pre-trained weights it already sees edges and textures.",
    },
    "code.loss.binary": {
        "pt": "Binário: uma saída só e a BCEWithLogitsLoss, que aplica a sigmoide e mede o erro contra o rótulo 0 ou 1.",
        "en": "Binary: a single output and BCEWithLogitsLoss, which applies the sigmoid and measures the error against the 0 or 1 label.",
    },
    "code.loss.multiclass": {
        "pt": "Multiclasse: uma saída por classe e a CrossEntropyLoss, que aplica o softmax e pune pouca probabilidade na classe certa.",
        "en": "Multiclass: one output per class and CrossEntropyLoss, which applies the softmax and penalises low probability on the right class.",
    },
    "code.train.mode": {
        "pt": "Modo de treino: liga o dropout e faz o BatchNorm atualizar suas médias com cada lote.",
        "en": "Training mode: turns dropout on and lets BatchNorm update its running averages with each batch.",
    },
    "code.train.batch": {
        "pt": "Um lote por vez: as imagens e os rótulos vão para o dispositivo (GPU ou CPU). Uma época é uma volta por todos os lotes do treino.",
        "en": "One batch at a time: the images and labels move to the device (GPU or CPU). An epoch is one pass over every training batch.",
    },
    "code.train.binary_target": {
        "pt": "No binário, a loss quer o rótulo como número real e com a mesma forma da saída, [lote, 1].",
        "en": "For binary, the loss wants the label as a real number with the output's shape, [batch, 1].",
    },
    "code.train.zero_grad": {
        "pt": "Zera os gradientes do lote anterior. Sem isso, eles se somariam de um lote para o outro.",
        "en": "Clears the previous batch's gradients. Without it they would add up from one batch to the next.",
    },
    "code.train.amp": {
        "pt": "Precisão mista: as contas rodam em float16 onde é seguro, o que é mais rápido na GPU. O GradScaler aumenta a loss antes do backward para gradientes pequenos não virarem zero.",
        "en": "Mixed precision: the maths runs in float16 where it is safe, which is faster on a GPU. GradScaler scales the loss up before backward so small gradients do not round to zero.",
    },
    "code.train.step": {
        "pt": "O passo de aprendizado: forward (a rede prevê), loss (o erro em relação ao rótulo), backward (o gradiente de cada peso) e step (o otimizador mexe nos pesos na direção que diminui o erro).",
        "en": "The learning step: forward (the network predicts), loss (the error against the label), backward (each weight's gradient) and step (the optimiser moves the weights in the direction that lowers the error).",
    },
    "code.train.count": {
        "pt": "Conta acertos sem guardar gradientes: serve só para mostrar a acurácia de treino, não muda os pesos.",
        "en": "Counts hits without keeping gradients: it only shows the training accuracy and does not change the weights.",
    },
    "code.predict.binary": {
        "pt": "Binário: a sigmoide transforma a saída em probabilidade da classe positiva; acima de 0,5 a previsão é positiva.",
        "en": "Binary: the sigmoid turns the output into the positive class probability; above 0.5 the prediction is positive.",
    },
    "code.predict.multiclass": {
        "pt": "Multiclasse: a classe prevista é a de maior saída (argmax).",
        "en": "Multiclass: the predicted class is the one with the largest output (argmax).",
    },
    "code.validate.mode": {
        "pt": "Modo de avaliação: desliga o dropout, e o BatchNorm usa as médias aprendidas. Nada nesta função mexe nos pesos.",
        "en": "Evaluation mode: dropout is off and BatchNorm uses the averages it learned. Nothing in this function changes the weights.",
    },
    "code.validate.no_grad": {
        "pt": "Sem gradientes: a validação só mede. Gasta menos memória e roda mais rápido.",
        "en": "No gradients: validation only measures. It uses less memory and runs faster.",
    },
    "code.validate.loss": {
        "pt": "Esta é a val_loss. A época com a menor val_loss é a que fica salva em best_model.pth.",
        "en": "This is the val_loss. The epoch with the lowest val_loss is the one saved in best_model.pth.",
    },
    "code.test.once": {
        "pt": "O teste roda uma vez, no fim, com os pesos do best_model.pth. São imagens que não influenciaram nenhuma escolha do treino.",
        "en": "The test runs once, at the end, with the weights of best_model.pth. These images influenced no choice made during training.",
    },
    "code.test.metrics": {
        "pt": "As métricas comparam o previsto com o verdadeiro. Na multiclasse a média é macro: cada classe pesa igual, mesmo as que têm poucas imagens.",
        "en": "The metrics compare predicted and true labels. For multiclass the average is macro: every class weighs the same, even those with few images.",
    },
    "code.regression.data.image": {
        "pt": "Abre a imagem da linha do CSV e aplica as mesmas transformações da classificação (_build_transforms): mesmo tamanho, aumento de dados só no treino, ToTensor e Normalize.",
        "en": "Opens the image of the CSV row and applies the same transforms as classification (_build_transforms): same size, augmentation in training only, ToTensor and Normalize.",
    },
    "code.regression.data.target": {
        "pt": "O alvo não é uma classe: é o número (ou os números) das colunas de alvo do CSV, como float32. É o valor que a rede deve aprender a prever.",
        "en": "The target is not a class: it is the number (or numbers) in the CSV's target columns, as float32. It is the value the network must learn to predict.",
    },
    "code.regression.model.custom": {
        "pt": "Um modelo próprio registrado ou um modelo do timm, quando escolhidos, entram por estes ramos já com uma saída por alvo.",
        "en": "A registered custom model or a timm model, when chosen, comes in through these branches already with one output per target.",
    },
    "code.regression.model.backbone": {
        "pt": "A mesma rede da classificação (torchvision), com pesos do ImageNet se pré-treinada.",
        "en": "The same network as in classification (torchvision), with ImageNet weights when pre-trained.",
    },
    "code.regression.model.head": {
        "pt": "A última camada vira uma linear com uma saída por coluna de alvo, sem ativação: o número que sai é a previsão.",
        "en": "The last layer becomes a linear one with one output per target column, without activation: the number that comes out is the prediction.",
    },
    "code.regression.loss.mae": {
        "pt": "MAE (L1Loss): a média do erro absoluto. Todo erro pesa na proporção do seu tamanho, e valores fora da curva puxam menos.",
        "en": "MAE (L1Loss): the mean absolute error. Every error weighs in proportion to its size, and outliers pull less.",
    },
    "code.regression.loss.huber": {
        "pt": "Huber: quadrática para erros menores que delta e linear acima dele. Fica entre o MSE e o MAE.",
        "en": "Huber: quadratic for errors below delta and linear above it. It sits between MSE and MAE.",
    },
    "code.regression.loss.mse": {
        "pt": "MSE (MSELoss), o padrão: a média do erro ao quadrado. Erros grandes pesam muito mais que os pequenos.",
        "en": "MSE (MSELoss), the default: the mean squared error. Large errors weigh much more than small ones.",
    },
    "code.regression.train.hooks": {
        "pt": "Este laço é compartilhado com outras tarefas. A regressão não passa validate_targets: esta checagem é pulada.",
        "en": "This loop is shared with other tasks. Regression passes no validate_targets: this check is skipped.",
    },
    "code.regression.train.batch": {
        "pt": "Um lote por vez: as imagens e os alvos vão para o dispositivo (GPU ou CPU). Uma época é uma volta por todos os lotes do treino.",
        "en": "One batch at a time: the images and targets move to the device (GPU or CPU). An epoch is one pass over every training batch.",
    },
    "code.regression.train.step": {
        "pt": "O passo de aprendizado: forward (a rede prevê os números), loss (o erro em relação ao alvo), backward (o gradiente de cada peso) e step (o otimizador mexe nos pesos). Na regressão não há outputs_transform: a saída já é a previsão.",
        "en": "The learning step: forward (the network predicts the numbers), loss (the error against the target), backward (each weight's gradient) and step (the optimiser moves the weights). Regression has no outputs_transform: the output already is the prediction.",
    },
    "code.regression.train.mean": {
        "pt": "A train_loss da época é a média da loss dos lotes.",
        "en": "The epoch's train_loss is the mean loss over the batches.",
    },
    "code.regression.validate.metrics": {
        "pt": "Acumula o erro de cada amostra para calcular MSE, RMSE, MAE e R² da validação no fim da época.",
        "en": "Accumulates each sample's error to compute the validation MSE, RMSE, MAE and R² at the end of the epoch.",
    },
    "code.regression.test.collect": {
        "pt": "Guarda cada alvo e cada previsão do teste: deles saem as métricas, o gráfico de previsto contra real e os intervalos de confiança.",
        "en": "Keeps every test target and prediction: the metrics, the predicted-versus-true plot and the confidence intervals come from them.",
    },
    "code.regression.test.metrics": {
        "pt": "MSE, RMSE, MAE e R² do teste. Um R² perto de 1 explica quase toda a variação do alvo; abaixo de 0, o modelo erra mais do que prever a média.",
        "en": "Test MSE, RMSE, MAE and R². An R² near 1 explains almost all of the target's variation; below 0, the model does worse than predicting the mean.",
    },
    "code.segmentation.data.image": {
        "pt": "Abre a imagem e roda o pipeline de filtros de pré-processamento, só nela: a máscara não passa por filtros.",
        "en": "Opens the image and runs the preprocessing filter pipeline on it alone: the mask goes through no filter.",
    },
    "code.segmentation.data.mask": {
        "pt": "A máscara é uma imagem de um canal em que o valor de cada pixel é o id da classe. Uma máscara colorida (RGB) é recusada: não há mapa de cor para id.",
        "en": "The mask is a single-channel image where each pixel's value is its class id. A colour (RGB) mask is refused: there is no colour-to-id map.",
    },
    "code.segmentation.data.resize": {
        "pt": "Imagem e máscara vão para o mesmo tamanho. A imagem usa interpolação bilinear; a máscara usa o vizinho mais próximo, para nenhum pixel virar a média de dois ids, que seria uma classe que não existe.",
        "en": "Image and mask go to the same size. The image uses bilinear interpolation; the mask uses nearest neighbour, so no pixel becomes the mean of two ids, which would be a class that does not exist.",
    },
    "code.segmentation.data.joint": {
        "pt": "Aumento de dados geométrico, só no treino e com augment ligado: o mesmo sorteio espelha ou gira a imagem e a máscara juntas, para cada pixel continuar com o seu rótulo. A borda criada pela rotação recebe ignore_index e fica fora da loss.",
        "en": "Geometric augmentation, in training only and with augment on: the same draw flips or rotates image and mask together, so every pixel keeps its label. The border the rotation creates gets ignore_index and stays out of the loss.",
    },
    "code.segmentation.data.jitter": {
        "pt": "Variação de cor (brilho, contraste, saturação) só na imagem: a cor não muda a classe de um pixel.",
        "en": "Colour jitter (brightness, contrast, saturation) on the image only: colour does not change a pixel's class.",
    },
    "code.segmentation.data.tensor": {
        "pt": "A imagem vira tensor normalizado [3, H, W]. A máscara vira um tensor de inteiros (long) [H, W] com um id de classe por pixel: é o rótulo de cada pixel.",
        "en": "The image becomes a normalised [3, H, W] tensor. The mask becomes an integer (long) [H, W] tensor with one class id per pixel: it is every pixel's label.",
    },
    "code.segmentation.model.unet": {
        "pt": "U-Net: a rede escrita neste projeto (a aba U-Net mostra o forward dela), com uma saída por classe em cada pixel.",
        "en": "U-Net: the network written in this project (the U-Net tab shows its forward), with one output per class at every pixel.",
    },
    "code.segmentation.model.torchvision": {
        "pt": "DeepLabV3, FCN ou LR-ASPP do torchvision: a cabeça é criada com num_classes saídas e só o backbone recebe pesos do ImageNet, se pré-treinado. Elas devolvem um dicionário; segmentation_logits tira dele o tensor da chave out.",
        "en": "torchvision's DeepLabV3, FCN or LR-ASPP: the head is built with num_classes outputs and only the backbone gets ImageNet weights, when pre-trained. They return a dictionary; segmentation_logits takes the tensor under the out key.",
    },
    "code.segmentation.unet.encoder": {
        "pt": "Codificador: cada nível dobra os canais e o pooling corta a resolução pela metade. A rede vê regiões cada vez maiores da imagem.",
        "en": "Encoder: each level doubles the channels and pooling halves the resolution. The network sees ever larger regions of the image.",
    },
    "code.segmentation.unet.bottleneck": {
        "pt": "O gargalo: a menor resolução e o maior número de canais, onde a rede resume o que há na imagem.",
        "en": "The bottleneck: the lowest resolution and the most channels, where the network sums up what is in the image.",
    },
    "code.segmentation.unet.decoder": {
        "pt": "Decodificador: cada passo volta ao tamanho do nível de cima e concatena o mapa guardado no codificador (a conexão de atalho). É isso que devolve as bordas finas que o pooling apagou.",
        "en": "Decoder: each step goes back up to the size of the level above and concatenates the map kept by the encoder (the skip connection). That is what restores the fine edges pooling erased.",
    },
    "code.segmentation.unet.head": {
        "pt": "Uma convolução 1×1 dá num_classes valores por pixel: os logits [lote, classes, H, W].",
        "en": "A 1×1 convolution gives num_classes values per pixel: the logits [batch, classes, H, W].",
    },
    "code.segmentation.loss.dice": {
        "pt": "Dice: mede a sobreposição entre a máscara prevista (probabilidades) e a verdadeira, por classe. Não depende de quantos pixels cada classe tem, o que ajuda quando o fundo domina a imagem.",
        "en": "Dice: measures the overlap between the predicted (probabilities) and the true mask, per class. It does not depend on how many pixels each class has, which helps when the background fills most of the image.",
    },
    "code.segmentation.loss.combined": {
        "pt": "Combinada: cross-entropy mais Dice. A cross-entropy dá gradiente estável pixel a pixel; o Dice puxa a sobreposição das regiões.",
        "en": "Combined: cross-entropy plus Dice. Cross-entropy gives a steady per-pixel gradient; Dice pulls on region overlap.",
    },
    "code.segmentation.loss.cross_entropy": {
        "pt": "Cross-entropy, o padrão: a classificação de cada pixel, como na classificação multiclasse. Pixels com ignore_index ficam fora.",
        "en": "Cross-entropy, the default: each pixel is classified, as in multiclass classification. Pixels with ignore_index are left out.",
    },
    "code.segmentation.train.check_ids": {
        "pt": "A segmentação passa check_mask_ids aqui: um id de máscara fora de [0, num_classes) é recusado na CPU com uma mensagem clara, antes de virar um erro obscuro na GPU.",
        "en": "Segmentation passes check_mask_ids here: a mask id outside [0, num_classes) is refused on the CPU with a clear message, before it turns into an obscure GPU error.",
    },
    "code.segmentation.train.batch": {
        "pt": "Um lote por vez: as imagens e as máscaras vão para o dispositivo (GPU ou CPU).",
        "en": "One batch at a time: the images and masks move to the device (GPU or CPU).",
    },
    "code.segmentation.train.logits": {
        "pt": "Forward. A segmentação passa segmentation_logits como outputs_transform: o mesmo tensor [lote, classes, H, W] sai da U-Net e dos modelos do torchvision.",
        "en": "Forward. Segmentation passes segmentation_logits as outputs_transform: the same [batch, classes, H, W] tensor comes out of the U-Net and of the torchvision models.",
    },
    "code.segmentation.train.step": {
        "pt": "A loss compara os logits com a máscara pixel a pixel; backward calcula o gradiente de cada peso e step mexe nos pesos.",
        "en": "The loss compares the logits with the mask pixel by pixel; backward computes each weight's gradient and step moves the weights.",
    },
    "code.segmentation.validate.check_ids": {
        "pt": "A mesma checagem de ids da máscara do treino, na validação.",
        "en": "The same mask-id check as in training, for validation.",
    },
    "code.segmentation.validate.logits": {
        "pt": "Os logits de cada pixel; a classe prevista é a de maior valor (argmax), calculada no acumulador de métricas.",
        "en": "The logits of every pixel; the predicted class is the largest one (argmax), taken in the metric accumulator.",
    },
    "code.segmentation.validate.loss": {
        "pt": "A val_loss usa o mesmo critério do treino.",
        "en": "val_loss uses the same criterion as training.",
    },
    "code.segmentation.validate.best": {
        "pt": "mIoU, Dice e acurácia de pixel da validação. A época com o maior mIoU de validação é a que fica salva em best_model.pth, não a de menor val_loss.",
        "en": "Validation mIoU, Dice and pixel accuracy. The epoch with the highest validation mIoU is the one saved in best_model.pth, not the one with the lowest val_loss.",
    },
    "code.segmentation.test.once": {
        "pt": "O teste roda uma vez, no fim, com os pesos do best_model.pth (o de maior mIoU de validação). São imagens que não influenciaram nenhuma escolha do treino.",
        "en": "The test runs once, at the end, with the weights of best_model.pth (the highest validation mIoU). These images influenced no choice made during training.",
    },
    "code.segmentation.test.per_image": {
        "pt": "Guarda uma matriz de confusão por imagem: delas saem os intervalos de confiança por bootstrap das métricas do teste.",
        "en": "Keeps one confusion matrix per image: the bootstrap confidence intervals of the test metrics come from them.",
    },
    "code.segmentation.test.metrics": {
        "pt": "mIoU, Dice e acurácia de pixel do teste, sobre todos os pixels das imagens de teste.",
        "en": "Test mIoU, Dice and pixel accuracy, over every pixel of the test images.",
    },
    "code.segmentation.metrics.confusion": {
        "pt": "A matriz de confusão conta pixels: linha é a classe verdadeira, coluna a prevista. A diagonal são os acertos; somando linha e coluna e tirando a diagonal sai a união de cada classe.",
        "en": "The confusion matrix counts pixels: the row is the true class, the column the predicted one. The diagonal holds the hits; adding row and column and removing the diagonal gives each class's union.",
    },
    "code.segmentation.metrics.present": {
        "pt": "Só entram na média as classes que aparecem na verdade ou na previsão: uma classe ausente não puxa a média para zero.",
        "en": "Only classes that appear in the truth or in the prediction enter the mean: an absent class does not drag the mean to zero.",
    },
    "code.segmentation.metrics.iou": {
        "pt": "IoU de cada classe: acertos divididos pela união (o que era a classe ou foi previsto como ela). O mIoU é a média entre as classes.",
        "en": "Each class's IoU: hits divided by the union (what was the class or was predicted as it). mIoU is the mean over the classes.",
    },
    "code.segmentation.metrics.dice": {
        "pt": "Dice de cada classe: o dobro dos acertos dividido pela soma dos pixels verdadeiros e previstos. Sobe junto com o IoU, mas pune menos os erros.",
        "en": "Each class's Dice: twice the hits divided by the sum of true and predicted pixels. It rises with IoU but penalises errors less.",
    },
    "code.segmentation.metrics.pixel_acc": {
        "pt": "Acurácia de pixel: a fração de pixels certos. Engana quando o fundo domina; por isso o mIoU é a métrica principal.",
        "en": "Pixel accuracy: the fraction of correct pixels. It misleads when the background dominates; that is why mIoU is the main metric.",
    },
    "code.anomaly.data.normal_only": {
        "pt": "O treino só tem imagens normais (rótulo 0). O modelo aprende como é o normal; não vê nenhum defeito antes do teste.",
        "en": "Training holds normal images only (label 0). The model learns what normal looks like; it sees no defect before the test.",
    },
    "code.anomaly.data.test_labels": {
        "pt": "No teste, a pasta das normais tem rótulo 0 e qualquer outra pasta (cada tipo de defeito) tem rótulo 1.",
        "en": "In the test, the normal folder gets label 0 and every other folder (each kind of defect) gets label 1.",
    },
    "code.anomaly.data.train": {
        "pt": "As imagens de treino passam pelas mesmas transformações da classificação (_build_transforms), com aumento de dados se ligado.",
        "en": "Training images go through the same transforms as classification (_build_transforms), with augmentation when it is on.",
    },
    "code.anomaly.data.calibration": {
        "pt": "As mesmas normais do treino, sem aumento de dados: é sobre elas que o limiar é calibrado, porque o modelo nunca é aplicado a cópias espelhadas ou giradas.",
        "en": "The same normals as training, without augmentation: the threshold is calibrated on them, because the model is never applied to flipped or rotated copies.",
    },
    "code.anomaly.model.autoencoder": {
        "pt": "Autoencoder convolucional: comprime a imagem num código pequeno (latent_dim) e tenta reconstruí-la. Treinado só com normais, ele reconstrói mal o que nunca viu.",
        "en": "Convolutional autoencoder: it squeezes the image into a small code (latent_dim) and tries to rebuild it. Trained on normals only, it rebuilds poorly what it never saw.",
    },
    "code.anomaly.model.patchcore": {
        "pt": "PatchCore: um backbone (com pesos do ImageNet, se pretrained) que não é treinado aqui, mais um banco de memória de pedaços (patches) das imagens normais. coreset_ratio diz quanto do banco fica guardado.",
        "en": "PatchCore: a backbone (with ImageNet weights, when pretrained) that is not trained here, plus a memory bank of patches from the normal images. coreset_ratio says how much of the bank is kept.",
    },
    "code.anomaly.train.batch": {
        "pt": "Um lote de normais por vez. O rótulo é descartado (o _): todas são normais e o alvo é a própria imagem.",
        "en": "One batch of normals at a time. The label is dropped (the _): they are all normal and the target is the image itself.",
    },
    "code.anomaly.train.reconstruct": {
        "pt": "A rede reconstrói a imagem e a loss (MSE) compara a reconstrução com a entrada, pixel a pixel. Não há rótulo: a imagem é o seu próprio alvo.",
        "en": "The network rebuilds the image and the loss (MSE) compares the rebuild with the input, pixel by pixel. There is no label: the image is its own target.",
    },
    "code.anomaly.train.step": {
        "pt": "backward calcula o gradiente de cada peso e step mexe nos pesos para reconstruir melhor.",
        "en": "backward computes each weight's gradient and step moves the weights to rebuild better.",
    },
    "code.anomaly.train.best": {
        "pt": "A loss média da época. O checkpoint salvo é o da época com a menor loss de reconstrução no treino; a AUROC de teste mostrada a cada época é só acompanhamento e não escolhe o checkpoint.",
        "en": "The epoch's mean loss. The checkpoint kept is the epoch with the lowest training reconstruction loss; the test AUROC shown each epoch is monitoring only and does not pick the checkpoint.",
    },
    "code.anomaly.coreset.small": {
        "pt": "O PatchCore não tem épocas nem gradiente: o seu treino é uma passada pelas normais extraindo patches das camadas 2 e 3 do backbone. Se o banco pedido couber inteiro, todos os patches ficam.",
        "en": "PatchCore has no epochs and no gradient: its training is one pass over the normals, extracting patches from layers 2 and 3 of the backbone. When the requested bank holds them all, every patch is kept.",
    },
    "code.anomaly.coreset.start": {
        "pt": "Coreset guloso (k-center): começa pelo primeiro patch e guarda, para cada patch, a distância até o mais próximo já escolhido.",
        "en": "Greedy coreset (k-center): it starts with the first patch and keeps, for every patch, the distance to the nearest one already picked.",
    },
    "code.anomaly.coreset.farthest": {
        "pt": "A cada passo escolhe o patch mais distante de tudo o que já foi escolhido e atualiza as distâncias. Assim o banco cobre a variedade das normais com uma fração dos patches.",
        "en": "Each step picks the patch farthest from everything already picked and updates the distances. That way the bank covers the variety of the normals with a fraction of the patches.",
    },
    "code.anomaly.coreset.bank": {
        "pt": "Os patches escolhidos são o banco de memória: é ele que o checkpoint guarda.",
        "en": "The picked patches are the memory bank: it is what the checkpoint stores.",
    },
    "code.anomaly.score.autoencoder": {
        "pt": "Autoencoder: a nota de anomalia de cada imagem é o erro médio de reconstrução. Quanto pior a reconstrução, mais anômala a imagem.",
        "en": "Autoencoder: each image's anomaly score is its mean reconstruction error. The worse the rebuild, the more anomalous the image.",
    },
    "code.anomaly.score.patchcore": {
        "pt": "PatchCore: a nota vem de PatchCore.score (aba seguinte), a distância dos patches da imagem até o banco de normais.",
        "en": "PatchCore: the score comes from PatchCore.score (next tab), the distance from the image's patches to the bank of normals.",
    },
    "code.anomaly.patch_score.features": {
        "pt": "Extrai os patches da imagem com o mesmo backbone usado para montar o banco.",
        "en": "Extracts the image's patches with the same backbone used to build the bank.",
    },
    "code.anomaly.patch_score.nearest": {
        "pt": "Para cada patch, a distância até o vizinho mais próximo no banco de normais. Um patch parecido com algum normal fica perto; um defeito fica longe de todos.",
        "en": "For every patch, the distance to its nearest neighbour in the bank of normals. A patch like some normal one sits close; a defect sits far from all of them.",
    },
    "code.anomaly.patch_score.image": {
        "pt": "A nota da imagem é a do seu patch mais estranho (o máximo): basta um pedaço defeituoso para a imagem ser suspeita.",
        "en": "The image's score is that of its strangest patch (the maximum): one defective piece is enough to make the image suspect.",
    },
    "code.anomaly.threshold.percentile": {
        "pt": "O limiar de decisão é um percentil (threshold_percentile, 95 por padrão) das notas das imagens normais: acima dele, a imagem é anômala. Com 95, cerca de 5% das normais de calibração ficariam acima do limiar.",
        "en": "The decision threshold is a percentile (threshold_percentile, 95 by default) of the normal images' scores: above it, the image is anomalous. With 95, about 5% of the calibration normals would sit above the threshold.",
    },
    "code.anomaly.test.once": {
        "pt": "O teste final roda uma vez, no fim, com o checkpoint salvo (o banco do PatchCore ou o autoencoder de menor loss de treino).",
        "en": "The final test runs once, at the end, with the saved checkpoint (the PatchCore bank or the autoencoder with the lowest training loss).",
    },
    "code.anomaly.test.calibration": {
        "pt": "As notas das normais de treino, sem aumento de dados: delas sai o limiar.",
        "en": "The scores of the training normals, without augmentation: the threshold comes from them.",
    },
    "code.anomaly.test.scores": {
        "pt": "As notas e os rótulos das imagens de teste, normais e com defeito.",
        "en": "The scores and labels of the test images, normal and defective.",
    },
    "code.anomaly.metrics.auroc": {
        "pt": "AUROC: a chance de uma imagem com defeito ter nota maior que uma normal. Não depende do limiar; 0,5 é sorteio e 1 separa tudo.",
        "en": "AUROC: the chance that a defective image scores higher than a normal one. It does not depend on the threshold; 0.5 is a coin flip and 1 separates everything.",
    },
    "code.anomaly.metrics.threshold": {
        "pt": "O limiar calibrado nas normais de treino, sem olhar nenhuma imagem de teste.",
        "en": "The threshold calibrated on the training normals, without looking at any test image.",
    },
    "code.anomaly.metrics.f1": {
        "pt": "Com o limiar, cada imagem de teste vira normal ou anômala, e o F1 mede esse acerto na classe anômala. Ao contrário da AUROC, ele depende do limiar escolhido.",
        "en": "With the threshold, every test image becomes normal or anomalous, and F1 measures that call on the anomalous class. Unlike AUROC, it depends on the chosen threshold.",
    },
    "code.detection.data.tensor": {
        "pt": "A imagem vira tensor no tamanho original, sem redimensionar aqui: os detectores do torchvision redimensionam e normalizam por dentro.",
        "en": "The image becomes a tensor at its original size, without resizing here: torchvision detectors resize and normalise internally.",
    },
    "code.detection.data.target": {
        "pt": "O alvo de cada imagem é um dicionário: as caixas (boxes) em pixels no formato x1, y1, x2, y2 e o rótulo de cada caixa. Uma imagem pode ter qualquer número de caixas, inclusive nenhuma.",
        "en": "Each image's target is a dictionary: the boxes in pixels as x1, y1, x2, y2 and each box's label. An image may hold any number of boxes, none included.",
    },
    "code.detection.labels.yolo": {
        "pt": "O rótulo YOLO guarda classe, centro (cx, cy) e tamanho (w, h) relativos à imagem, de 0 a 1. Aqui viram os cantos da caixa em pixels.",
        "en": "The YOLO label holds class, centre (cx, cy) and size (w, h) relative to the image, from 0 to 1. Here they become the box corners in pixels.",
    },
    "code.detection.labels.clamp": {
        "pt": "A caixa é cortada nos limites da imagem, e uma caixa sem área é descartada.",
        "en": "The box is clipped to the image bounds, and a box with no area is dropped.",
    },
    "code.detection.labels.background": {
        "pt": "Os detectores do torchvision reservam o rótulo 0 para o fundo, então a classe YOLO c vira c + 1.",
        "en": "torchvision detectors reserve label 0 for the background, so YOLO class c becomes c + 1.",
    },
    "code.detection.collate.tuples": {
        "pt": "As imagens têm tamanhos diferentes e cada uma tem seu número de caixas, então o lote não vira um tensor só: são tuplas de imagens e de alvos, como os detectores do torchvision recebem.",
        "en": "Images differ in size and each has its own number of boxes, so the batch is not stacked into one tensor: it is tuples of images and targets, as torchvision detectors take them.",
    },
    "code.detection.model.faster_rcnn": {
        "pt": "Faster R-CNN: detector em dois estágios. Uma rede propõe regiões e uma cabeça classifica cada uma e ajusta a caixa.",
        "en": "Faster R-CNN: a two-stage detector. A network proposes regions and a head classifies each one and refines its box.",
    },
    "code.detection.model.ssd": {
        "pt": "SSD: detector de um estágio. Prevê classe e caixa direto sobre âncoras em vários mapas de features.",
        "en": "SSD: a single-stage detector. It predicts class and box straight from anchors over several feature maps.",
    },
    "code.detection.model.retinanet": {
        "pt": "RetinaNet: detector de um estágio com focal loss, que dá menos peso às âncoras fáceis de fundo.",
        "en": "RetinaNet: a single-stage detector with focal loss, which gives less weight to easy background anchors.",
    },
    "code.yolo.args.core": {
        "pt": "O formulário vira parâmetros do YOLO.train: épocas, lote, taxa de aprendizado, paciência, seed e workers vão com os nomes que o Ultralytics espera.",
        "en": "The form becomes YOLO.train arguments: epochs, batch, learning rate, patience, seed and workers go under the names Ultralytics expects.",
    },
    "code.yolo.args.gains": {
        "pt": "Os pesos de cada parte da loss do YOLO: caixa (box), classe (cls) e distribuição das bordas (dfl).",
        "en": "The weight of each part of the YOLO loss: box, class (cls) and the distribution of the box edges (dfl).",
    },
    "code.yolo.args.augmentation": {
        "pt": "A augmentation entra por último, já com a chave liga/desliga aplicada.",
        "en": "Augmentation goes in last, with the on/off switch already applied.",
    },
    "code.yolo.augment.neutral": {
        "pt": "Desligada, a augmentation manda valores neutros em vez de omitir as chaves: uma chave omitida o Ultralytics preenche com o próprio padrão, que aumenta os dados.",
        "en": "Switched off, augmentation sends neutral values instead of leaving the keys out: Ultralytics fills an omitted key with its own default, which augments.",
    },
    "code.yolo.augment.config": {
        "pt": "Ligada, vão os valores do seu config, sem mudar nada.",
        "en": "Switched on, the values of your config go as they are.",
    },
    "code.yolo.fit.missing": {
        "pt": "Se o Ultralytics faltar (instalação danificada), o treino para aqui, com a linha que o reinstala.",
        "en": "If Ultralytics is missing (a damaged install), training stops here, with the line that reinstalls it.",
    },
    "code.yolo.fit.weights": {
        "pt": "O modelo nasce dos pesos escolhidos: pré-treinados no COCO ou só a arquitetura.",
        "en": "The model starts from the chosen weights: pretrained on COCO, or the architecture alone.",
    },
    "code.yolo.fit.callback": {
        "pt": "O Ultralytics é dono do laço de treino; o VisionForge só é chamado no fim de cada época, para gravar as métricas e checar o botão de parar.",
        "en": "Ultralytics owns the training loop; VisionForge is only called at the end of each epoch, to record the metrics and check the stop button.",
    },
    "code.yolo.fit.stop": {
        "pt": "Parar pede ao Ultralytics que saia ao fim da época, pela mesma bandeira que a parada antecipada dele usa.",
        "en": "Stopping asks Ultralytics to leave at the end of the epoch, through the same flag its own early stopping uses.",
    },
    "code.yolo.fit.train": {
        "pt": "Aqui o treino passa para a biblioteca: a pasta do run é absoluta, para o Ultralytics não gravar em outro lugar.",
        "en": "Here training hands over to the library: the run folder is absolute, so Ultralytics does not write somewhere else.",
    },
    "code.yolo.epoch.metrics": {
        "pt": "As métricas da época saem de trainer.metrics, que a validação do Ultralytics preenche: mAP@50, mAP@50-95 e as losses de validação.",
        "en": "The epoch's metrics come from trainer.metrics, which the Ultralytics validator fills: mAP@50, mAP@50-95 and the validation losses.",
    },
    "code.yolo.epoch.train_loss": {
        "pt": "As losses de treino não estão ali: vêm da média que o Ultralytics guarda em trainer.tloss.",
        "en": "The training losses are not there: they come from the running mean Ultralytics keeps in trainer.tloss.",
    },
    "code.yolo.epoch.resume": {
        "pt": "Num treino retomado, a época substitui o registro dela em vez de aparecer duas vezes.",
        "en": "In a resumed run, the epoch replaces its own record instead of appearing twice.",
    },
    "code.yolo.loop.setup": {
        "pt": "Prepara dataloaders, otimizador, scheduler e EMA a partir dos parâmetros que o VisionForge passou.",
        "en": "Builds the dataloaders, optimizer, scheduler and EMA from the arguments VisionForge passed.",
    },
    "code.yolo.loop.epochs": {
        "pt": "O laço das épocas: roda até a última época, a parada antecipada ou o botão de parar.",
        "en": "The epoch loop: it runs until the last epoch, early stopping or the stop button.",
    },
    "code.yolo.loop.scheduler": {
        "pt": "A taxa de aprendizado da época, pelo scheduler (linear ou cosseno, lrf).",
        "en": "The epoch's learning rate, from the scheduler (linear or cosine, lrf).",
    },
    "code.yolo.loop.warmup": {
        "pt": "Nas primeiras iterações a taxa de aprendizado e o momentum sobem aos poucos (warmup).",
        "en": "In the first iterations the learning rate and momentum ramp up (warmup).",
    },
    "code.yolo.loop.forward": {
        "pt": "Forward e loss do lote, em precisão mista quando amp está ligado.",
        "en": "The batch's forward pass and loss, in mixed precision when amp is on.",
    },
    "code.yolo.loop.backward": {
        "pt": "Backward: os gradientes da loss.",
        "en": "Backward: the gradients of the loss.",
    },
    "code.yolo.loop.step": {
        "pt": "O otimizador atualiza os pesos depois de acumular gradientes até o lote nominal (nbs).",
        "en": "The optimizer updates the weights once gradients have accumulated up to the nominal batch (nbs).",
    },
    "code.yolo.loop.validate": {
        "pt": "Validação ao fim da época: mAP e losses no split de validação.",
        "en": "Validation at the end of the epoch: mAP and losses on the validation split.",
    },
    "code.yolo.loop.callback": {
        "pt": "Aqui roda o callback do VisionForge que grava a época.",
        "en": "Here VisionForge's callback runs and records the epoch.",
    },
    "code.yolo.loop.final_eval": {
        "pt": "Depois do laço, o Ultralytics mede o best.pt de novo; o VisionForge não conta essa passada como época.",
        "en": "After the loop, Ultralytics measures best.pt again; VisionForge does not count that pass as an epoch.",
    },
    "code.detection.weights": {
        "pt": "Com pretrained, o detector começa dos pesos treinados no COCO; sem ele, começa do zero, sem baixar nada.",
        "en": "With pretrained, the detector starts from weights trained on COCO; without it, it starts from scratch and downloads nothing.",
    },
    "code.detection.faster_rcnn.head": {
        "pt": "A cabeça de classificação do COCO é trocada por uma nova com uma saída por classe do seu dataset mais o fundo (num_classes + 1).",
        "en": "The COCO classification head is replaced by a new one with one output per class of your dataset plus the background (num_classes + 1).",
    },
    "code.detection.ssd.head": {
        "pt": "A cabeça de classificação do SSD é trocada por uma nova, com num_classes + 1 saídas por âncora (o + 1 é o fundo). A cabeça das caixas continua a do COCO.",
        "en": "SSD's classification head is replaced by a new one with num_classes + 1 outputs per anchor (the + 1 is the background). The box head stays COCO's.",
    },
    "code.detection.retinanet.head": {
        "pt": "A cabeça de classificação da RetinaNet é trocada por uma nova, com num_classes + 1 saídas por âncora e GroupNorm. A cabeça das caixas continua a do COCO.",
        "en": "RetinaNet's classification head is replaced by a new one with num_classes + 1 outputs per anchor and GroupNorm. The box head stays COCO's.",
    },
    "code.detection.train.batch": {
        "pt": "As imagens e os alvos do lote vão para o dispositivo (GPU ou CPU), um a um, porque cada imagem tem seu tamanho.",
        "en": "The batch's images and targets move to the device (GPU or CPU) one by one, since each image has its own size.",
    },
    "code.detection.train.losses": {
        "pt": "Em modo de treino, o detector recebe imagens e alvos e devolve um dicionário de losses (classificação, caixa e, no Faster R-CNN, as da rede de propostas). A loss do lote é a soma delas.",
        "en": "In training mode the detector takes images and targets and returns a dictionary of losses (classification, box and, in Faster R-CNN, those of the proposal network). The batch loss is their sum.",
    },
    "code.detection.train.step": {
        "pt": "Zera os gradientes, backward calcula o gradiente de cada peso e step mexe nos pesos.",
        "en": "Clears the gradients, backward computes each weight's gradient and step moves the weights.",
    },
    "code.detection.validate.train_mode": {
        "pt": "Os detectores do torchvision só devolvem losses em modo de treino. A val_loss usa esse modo dentro de no_grad e sem passo do otimizador, mas com as camadas de BatchNorm em eval: assim os pesos e as estatísticas de média e variância não mudam.",
        "en": "torchvision detectors only return losses in training mode. val_loss uses that mode inside no_grad and with no optimiser step, but with the BatchNorm layers in eval: so the weights and the running mean and variance do not change.",
    },
    "code.detection.validate.loss": {
        "pt": "A val_loss é a soma das losses do detector, na média dos lotes. Ela é mostrada, mas não escolhe o checkpoint: quem escolhe é o mAP@0.5 (aba mAP).",
        "en": "val_loss is the sum of the detector's losses, averaged over batches. It is shown, but it does not pick the checkpoint: mAP@0.5 does (mAP tab).",
    },
    "code.detection.map.eval": {
        "pt": "Em modo de avaliação o detector devolve previsões: caixas, rótulos e confiança de cada detecção.",
        "en": "In evaluation mode the detector returns predictions: boxes, labels and the confidence of each detection.",
    },
    "code.detection.map.predict": {
        "pt": "Guarda as previsões e as caixas verdadeiras de cada imagem de validação para comparar no fim.",
        "en": "Keeps the predictions and the true boxes of every validation image to compare at the end.",
    },
    "code.detection.map.best": {
        "pt": "O mAP@0.5 da validação. A época com o maior mAP@0.5 é a que fica salva em weights/best.pt.",
        "en": "The validation mAP@0.5. The epoch with the highest mAP@0.5 is the one saved in weights/best.pt.",
    },
    "code.detection.metric.sort": {
        "pt": "AP de uma classe: as detecções dela são ordenadas da mais confiante para a menos confiante.",
        "en": "AP of one class: its detections are sorted from most to least confident.",
    },
    "code.detection.metric.match": {
        "pt": "Cada detecção procura a caixa verdadeira de maior IoU (sobreposição) na sua imagem. Com IoU de pelo menos 0,5 e caixa ainda livre, é um acerto (TP); senão, um falso positivo (FP). Uma caixa verdadeira só vale para uma detecção.",
        "en": "Each detection looks for the true box with the highest IoU (overlap) in its image. With IoU of at least 0.5 and the box still free, it is a hit (TP); otherwise a false positive (FP). A true box counts for one detection only.",
    },
    "code.detection.metric.curve": {
        "pt": "Descendo a lista, a revocação (quantas caixas verdadeiras já foram achadas) e a precisão (quantas detecções estavam certas) formam a curva precisão-revocação.",
        "en": "Going down the list, recall (how many true boxes were found so far) and precision (how many detections were right) form the precision-recall curve.",
    },
    "code.detection.metric.ap": {
        "pt": "O AP é a área sob essa curva (todos os pontos, como no VOC). O mAP@0.5 é a média do AP entre as classes que têm caixas verdadeiras.",
        "en": "AP is the area under that curve (all points, as in VOC). mAP@0.5 is the mean AP over the classes that have true boxes.",
    },
    # One plain sentence per function of a tour, for a newcomer (code_tour.Section.summary).
    "code.summary.train_epoch": {
        "pt": "Uma época: para cada lote, o modelo prevê, mede o erro e ajusta os pesos.",
        "en": "One epoch: for each batch, the model predicts, measures its error and adjusts the weights.",
    },
    "code.summary.classification.data": {
        "pt": "Prepara cada imagem: tamanho fixo, aumento de dados no treino e números que a rede entende.",
        "en": "Prepares each image: a fixed size, augmentation in training, and numbers the network understands.",
    },
    "code.summary.classification.model": {
        "pt": "Troca a última camada da rede pronta por uma com uma saída por classe do seu dataset.",
        "en": "Swaps the last layer of the ready-made network for one with an output per class of your dataset.",
    },
    "code.summary.classification.loss": {
        "pt": "Escolhe a função que mede o erro de cada previsão.",
        "en": "Picks the function that measures the error of each prediction.",
    },
    "code.summary.classification.train": {
        "pt": "Uma época: para cada lote, o modelo prevê, mede o erro e ajusta os pesos.",
        "en": "One epoch: for each batch, the model predicts, measures its error and adjusts the weights.",
    },
    "code.summary.classification.validate": {
        "pt": "Mede o modelo nas imagens de validação, sem mexer nos pesos.",
        "en": "Measures the model on the validation images, without touching the weights.",
    },
    "code.summary.classification.test": {
        "pt": "Mede o melhor modelo no conjunto de teste, que ele nunca viu.",
        "en": "Measures the best model on the test set, which it never saw.",
    },
    "code.summary.regression.data": {
        "pt": "Lê uma imagem e os valores-alvo dela na planilha.",
        "en": "Reads one image and its target values from the spreadsheet.",
    },
    "code.summary.regression.model": {
        "pt": "Monta a rede e troca a última camada por uma saída por alvo.",
        "en": "Builds the network and swaps its last layer for one output per target.",
    },
    "code.summary.regression.loss": {
        "pt": "Escolhe como medir a distância entre o valor previsto e o real.",
        "en": "Picks how to measure the distance between the predicted and the true value.",
    },
    "code.summary.regression.validate": {
        "pt": "Mede o erro nas imagens de validação, sem mexer nos pesos.",
        "en": "Measures the error on the validation images, without touching the weights.",
    },
    "code.summary.regression.test": {
        "pt": "Mede o melhor modelo no teste e guarda cada previsão.",
        "en": "Measures the best model on the test set and keeps each prediction.",
    },
    "code.summary.segmentation.data": {
        "pt": "Lê a imagem e a máscara, e aplica as mesmas mudanças às duas.",
        "en": "Reads the image and its mask, and applies the same changes to both.",
    },
    "code.summary.segmentation.model": {
        "pt": "Escolhe a arquitetura: a U-Net do VisionForge ou uma do torchvision.",
        "en": "Picks the architecture: VisionForge's U-Net or a torchvision one.",
    },
    "code.summary.segmentation.unet": {
        "pt": "O caminho de uma imagem pela U-Net: encolhe, passa pelo gargalo e cresce de volta.",
        "en": "An image's path through the U-Net: it shrinks, crosses the bottleneck and grows back.",
    },
    "code.summary.segmentation.loss": {
        "pt": "Escolhe como medir o erro de cada pixel.",
        "en": "Picks how to measure the error of each pixel.",
    },
    "code.summary.segmentation.validate": {
        "pt": "Mede loss e mIoU na validação; o melhor mIoU escolhe o modelo salvo.",
        "en": "Measures loss and mIoU on validation; the best mIoU picks the saved model.",
    },
    "code.summary.segmentation.test": {
        "pt": "Mede o melhor modelo no teste, imagem por imagem.",
        "en": "Measures the best model on the test set, image by image.",
    },
    "code.summary.segmentation.metrics": {
        "pt": "Calcula mIoU, Dice e acurácia por pixel a partir da matriz de confusão.",
        "en": "Computes mIoU, Dice and pixel accuracy from the confusion matrix.",
    },
    "code.summary.anomaly.data": {
        "pt": "Separa as imagens: o treino só tem normais; o teste tem normais e com defeito.",
        "en": "Splits the images: training has only normal ones; test has normal and defective ones.",
    },
    "code.summary.anomaly.model": {
        "pt": "Monta o método escolhido: autoencoder ou PatchCore.",
        "en": "Builds the chosen method: autoencoder or PatchCore.",
    },
    "code.summary.anomaly.train": {
        "pt": "Uma época do autoencoder: ele aprende a reconstruir imagens normais.",
        "en": "One autoencoder epoch: it learns to rebuild normal images.",
    },
    "code.summary.anomaly.coreset": {
        "pt": "PatchCore: escolhe as características mais representativas para o banco de memória.",
        "en": "PatchCore: picks the most representative features for the memory bank.",
    },
    "code.summary.anomaly.score": {
        "pt": "Dá a cada imagem uma nota de anomalia: quanto maior, mais longe do normal.",
        "en": "Gives each image an anomaly score: the higher, the further from normal.",
    },
    "code.summary.anomaly.patch_score": {
        "pt": "PatchCore: a nota é a distância ao vizinho mais próximo no banco.",
        "en": "PatchCore: the score is the distance to the nearest neighbour in the bank.",
    },
    "code.summary.anomaly.threshold": {
        "pt": "Define a partir de que nota uma imagem é chamada de defeituosa.",
        "en": "Sets the score from which an image is called defective.",
    },
    "code.summary.anomaly.test": {
        "pt": "Pontua as imagens de calibração e de teste com o modelo final.",
        "en": "Scores the calibration and test images with the final model.",
    },
    "code.summary.anomaly.metrics": {
        "pt": "Calcula AUROC, limiar e F1 a partir das notas.",
        "en": "Computes AUROC, threshold and F1 from the scores.",
    },
    "code.summary.detection.data": {
        "pt": "Lê uma imagem e as caixas dela.",
        "en": "Reads an image and its boxes.",
    },
    "code.summary.detection.labels": {
        "pt": "Converte as caixas do formato YOLO para pixels.",
        "en": "Converts the boxes from YOLO format to pixels.",
    },
    "code.summary.detection.collate": {
        "pt": "Junta imagens de tamanhos diferentes num lote.",
        "en": "Puts images of different sizes into one batch.",
    },
    "code.summary.detection.model": {
        "pt": "Escolhe o construtor do detector pelo nome do modelo.",
        "en": "Picks the detector's builder by the model's name.",
    },
    "code.summary.detection.faster_rcnn": {
        "pt": "Monta o Faster R-CNN com uma cabeça para as suas classes.",
        "en": "Builds Faster R-CNN with a head for your classes.",
    },
    "code.summary.detection.ssd": {
        "pt": "Monta o SSD com uma cabeça para as suas classes.",
        "en": "Builds SSD with a head for your classes.",
    },
    "code.summary.detection.retinanet": {
        "pt": "Monta o RetinaNet com uma cabeça para as suas classes.",
        "en": "Builds RetinaNet with a head for your classes.",
    },
    "code.summary.detection.train": {
        "pt": "Uma época: o modelo devolve as losses de cada lote, e o otimizador ajusta os pesos.",
        "en": "One epoch: the model returns each batch's losses, and the optimiser adjusts the weights.",
    },
    "code.summary.detection.validate": {
        "pt": "Mede a loss na validação, sem mexer nos pesos.",
        "en": "Measures the loss on validation, without touching the weights.",
    },
    "code.summary.detection.map": {
        "pt": "Mede o mAP@0.5 na validação; o melhor escolhe o modelo salvo.",
        "en": "Measures mAP@0.5 on validation; the best one picks the saved model.",
    },
    "code.summary.detection.metric": {
        "pt": "Calcula a precisão média (AP) de uma classe.",
        "en": "Computes the average precision (AP) of one class.",
    },
    "code.summary.yolo.yolo_args": {
        "pt": "Traduz o formulário para os parâmetros de treino do Ultralytics.",
        "en": "Turns the form into Ultralytics' training arguments.",
    },
    "code.summary.yolo.yolo_augment": {
        "pt": "Liga ou desliga o aumento de dados com os valores da sua configuração.",
        "en": "Turns augmentation on or off with your config's values.",
    },
    "code.summary.yolo.yolo_fit": {
        "pt": "Carrega o YOLO com os pesos escolhidos e entrega o treino à biblioteca.",
        "en": "Loads YOLO with the chosen weights and hands training to the library.",
    },
    "code.summary.yolo.yolo_epoch": {
        "pt": "Ao fim de cada época, registra o que a validação do Ultralytics mediu.",
        "en": "At the end of each epoch, records what Ultralytics' validation measured.",
    },
    "code.summary.yolo.yolo_loop": {
        "pt": "O laço de treino do próprio Ultralytics: épocas, lotes e validação.",
        "en": "Ultralytics' own training loop: epochs, batches and validation.",
    },
    "mlflow.retry_unavailable": {
        "pt": "A exportação para MLflow está indisponível para esta execução ou perfil.",
        "en": "MLflow export is unavailable for this run or profile.",
    },
    "run.cannot_delete_active": {
        "pt": "Não é possível excluir um run que está em execução.",
        "en": "Cannot delete a run that is currently executing.",
    },
    "run.resume_busy": {
        "pt": "Este run já está em execução ou na fila para continuar.",
        "en": "This run is already executing or queued for continuation.",
    },
    "run.delete_busy": {
        "pt": "Este run está em execução, na fila para retomar ou sendo exportado. Exclua após o término.",
        "en": "This run is executing, queued for continuation or being exported. Delete it after it finishes.",
    },
    "run.delete_failed": {
        "pt": "Não foi possível excluir a pasta do run: {error}. Feche o que estiver usando os arquivos e tente de novo.",
        "en": "Could not delete the run folder: {error}. Close whatever is using its files and try again.",
    },
    "run.group_action": {
        "pt": (
            "Esta execução é um conjunto de réplicas: abra uma das seeds para "
            "continuar, testar, prever em lote, exportar ou gerar Grad-CAM."
        ),
        "en": (
            "This run is a set of replicates: open one of the seeds to continue, "
            "test, predict in batch, export or generate Grad-CAM."
        ),
    },
    "queue.not_stoppable": {
        "pt": (
            "Esta execução não verifica pedidos de parada (uma tarefa própria que "
            "controla o próprio laço de treino, por exemplo) e vai rodar até o "
            "fim. Nada foi interrompido."
        ),
        "en": (
            "This run does not check for stop requests (a custom task that owns "
            "its own training loop, for example) and will run to the end. Nothing "
            "was interrupted."
        ),
    },
    "queue.unknown_id": {
        "pt": "Nenhum run na fila com esse id — talvez ele já tenha começado.",
        "en": "No queued run with that id — it may have already started.",
    },
    # ── Host and Origin guard (gui/security.py) ──────────────────────────────
    "guard.foreign_host": {
        "pt": (
            "Pedido recusado: o endereço usado não é um dos nomes deste servidor. "
            "Abra o VisionForge por localhost ou, num servidor de laboratório, "
            "inicie-o com --allowed-host <nome>."
        ),
        "en": (
            "Request refused: the address used is not one of this server's names. "
            "Open VisionForge through localhost or, on a lab server, start it "
            "with --allowed-host <name>."
        ),
    },
    "guard.foreign_origin": {
        "pt": "Pedido recusado: ele veio de uma página que não é do VisionForge.",
        "en": "Request refused: it came from a page that is not VisionForge's.",
    },
    # ── Server mode (gui/server_mode.py) ─────────────────────────────────────
    "server.untrusted_client": {
        "pt": (
            "Pedido recusado: em modo servidor o VisionForge só responde ao proxy "
            "que faz o login. Abra o endereço do proxy, não o desta porta."
        ),
        "en": (
            "Request refused: in server mode VisionForge only answers the proxy "
            "that signs people in. Open the proxy's address, not this port's."
        ),
    },
    "server.no_user": {
        "pt": (
            "Pedido recusado: o proxy não disse quem é você (cabeçalho {header} "
            "ausente ou inválido). Entre de novo ou avise quem cuida do servidor."
        ),
        "en": (
            "Request refused: the proxy did not say who you are (header {header} "
            "missing or invalid). Sign in again or tell whoever runs the server."
        ),
    },
    "server.dataset_outside": {
        "pt": (
            "Neste servidor o dataset precisa estar na sua pasta de datasets ou "
            "numa pasta compartilhada, com o caminho completo."
        ),
        "en": (
            "On this server the dataset must be in your dataset folder or in a "
            "shared one, given by its full path."
        ),
    },
    "server.dataset_part": {
        "pt": (
            "Neste servidor um nome de subpasta ou de arquivo do dataset não pode "
            "sair da pasta do dataset: {value}"
        ),
        "en": (
            "On this server a sub-folder or file name of the dataset cannot leave "
            "the dataset folder: {value}"
        ),
    },
    "server.config_path": {
        "pt": (
            "Neste servidor o campo {field} precisa apontar para a sua pasta ou, "
            "se for só leitura, para uma pasta compartilhada."
        ),
        "en": (
            "On this server the field {field} must point into your folder or, "
            "when it is only read, into a shared one."
        ),
    },
    "server.config_name": {
        "pt": (
            "Neste servidor o campo {field} precisa ser o nome de um modelo, não "
            "um caminho nem um endereço: {value}"
        ),
        "en": (
            "On this server the field {field} must be the name of a model, not a "
            "path or an address: {value}"
        ),
    },
    "server.detection_weights": {
        "pt": (
            "Neste servidor um checkpoint de detecção (model.weights_path) precisa "
            "ser de um treino seu feito aqui ou estar numa pasta compartilhada: "
            "o Ultralytics executa o que esse arquivo contém."
        ),
        "en": (
            "On this server a detection checkpoint (model.weights_path) must come "
            "from a training of yours done here or sit in a shared folder: "
            "Ultralytics executes what that file holds."
        ),
    },
    "server.detection_yaml": {
        "pt": (
            "Neste servidor um data.yaml seu não é aceito (data.data_yaml): o "
            "Ultralytics executa o que ele manda baixar. Aponte a pasta do "
            "dataset (data.base_dir) no lugar."
        ),
        "en": (
            "On this server a data.yaml of yours is not taken (data.data_yaml): "
            "Ultralytics executes what it says to download. Point at the dataset "
            "folder (data.base_dir) instead."
        ),
    },
    "server.config_forbidden": {
        "pt": "O campo {field} não pode ser usado quando o VisionForge roda como servidor.",
        "en": "The field {field} cannot be used when VisionForge runs as a server.",
    },
    "server.dataset_write_outside": {
        "pt": (
            "Neste servidor um dataset só pode ser gravado numa subpasta da sua "
            "pasta de datasets, com o caminho completo."
        ),
        "en": (
            "On this server a dataset can only be written into a sub-folder of "
            "your dataset folder, given by its full path."
        ),
    },
    "server.kaggle_closed": {
        "pt": (
            "O download do Kaggle não está disponível neste servidor: o cliente do "
            "Kaggle lê a chave de uma variável do processo, que seria de todos. "
            "Baixe no seu computador e peça ao operador para compartilhar a pasta."
        ),
        "en": (
            "Kaggle downloads are not available on this server: the Kaggle client "
            "reads its key from a variable of the process, which would be "
            "everyone's. Download on your computer and ask the operator to share "
            "the folder."
        ),
    },
    "server.mlflow_closed": {
        "pt": (
            "O MLflow local não está disponível neste servidor: ele grava num "
            "arquivo do disco do servidor, que você não teria como abrir. Use "
            "o Weights & Biases ou o Comet, com o seu token."
        ),
        "en": (
            "Local MLflow is not available on this server: it writes to a file "
            "on the server's disk, which you could not open. Use Weights & "
            "Biases or Comet, with your own token."
        ),
    },
    "server.output_fixed": {
        "pt": (
            "Neste servidor o arquivo é gravado na pasta do próprio run; deixe o "
            "caminho de saída vazio."
        ),
        "en": (
            "On this server the file is written into the run's own folder; leave "
            "the output path empty."
        ),
    },
    "server.checkpoint_outside": {
        "pt": (
            "O checkpoint registrado no run {run} está fora da sua pasta e não "
            "pode ser usado neste servidor."
        ),
        "en": (
            "The checkpoint recorded in run {run} is outside your folder and "
            "cannot be used on this server."
        ),
    },
    "server.config_axis": {
        "pt": (
            "Neste servidor uma busca, comparação ou variante não pode alterar o "
            "campo {field}: só campos de número, de escolha e o nome do modelo."
        ),
        "en": (
            "On this server a search, a comparison or a variant cannot change the "
            "field {field}: only number and choice fields, and the model name."
        ),
    },
    "server.config_block": {
        "pt": (
            "O bloco {block} ainda não está disponível quando o VisionForge "
            "roda como servidor."
        ),
        "en": (
            "The {block} block is not available yet when VisionForge runs as a server."
        ),
    },
    "own_dataset.not_found": {
        "pt": "Não há um dataset chamado '{name}' na sua pasta.",
        "en": "There is no dataset named '{name}' in your folder.",
    },
    "own_dataset.jobs_running": {
        "pt": (
            "Você tem um treino rodando ou na fila, e ele pode estar lendo este "
            "dataset. Espere terminar (ou cancele na fila) e apague depois."
        ),
        "en": (
            "You have a training running or waiting, and it may be reading this "
            "dataset. Wait for it to end (or cancel it in the queue) and delete "
            "afterwards."
        ),
    },
    "own_dataset.delete_failed": {
        "pt": "Não foi possível apagar o dataset '{name}': {reason}.",
        "en": "The dataset '{name}' could not be deleted: {reason}.",
    },
    # ── A person's own task files on a server (ADR-255) ──────────────────────
    "user_task.off": {
        "pt": "Este servidor não aceita tarefas próprias.",
        "en": "This server does not take tasks of your own.",
    },
    "user_task.bad_name": {
        "pt": (
            "O nome '{name}' não serve: use letras minúsculas, números e _, "
            "começando por letra, com até 40 caracteres."
        ),
        "en": (
            "The name '{name}' cannot be used: lowercase letters, digits and _, "
            "starting with a letter, up to 40 characters."
        ),
    },
    "user_task.too_large": {
        "pt": "O arquivo passa de {limit} KiB.",
        "en": "The file is larger than {limit} KiB.",
    },
    "user_task.too_many": {
        "pt": "Você já tem {limit} arquivos de tarefa. Apague um antes.",
        "en": "You already keep {limit} task files. Delete one first.",
    },
    "user_task.index_too_large": {
        "pt": "Os formulários das suas tarefas são grandes demais para guardar.",
        "en": "The forms of your tasks are too large to keep.",
    },
    "user_task.not_found": {
        "pt": "Você não tem um arquivo de tarefa chamado '{name}'.",
        "en": "You keep no task file named '{name}'.",
    },
    "user_task.unknown": {
        "pt": "Você não tem uma tarefa '{key}'.",
        "en": "You have no task '{key}'.",
    },
    "user_task.hidden": {
        "pt": "Aba ocultada. O arquivo continua em Minhas tarefas.",
        "en": "Tab hidden. The file is still in My tasks.",
    },
    "user_task.no_tour": {
        "pt": "O código desta tarefa ainda não foi lido. Envie o arquivo de novo.",
        "en": "This task's code has not been read yet. Send its file again.",
    },
    "user_task.import_failed": {
        "pt": "{file} não pôde ser importado: {error}",
        "en": "{file} could not be imported: {error}",
    },
    "user_task.no_task": {
        "pt": "{file} não registra nenhuma tarefa (falta o @register_task).",
        "en": "{file} registers no task (the @register_task is missing).",
    },
    "user_task.bad_answer": {
        "pt": "A inspeção devolveu uma tarefa inválida ({detail}).",
        "en": "The inspection returned an invalid task ({detail}).",
    },
    "user_task.no_run_action": {
        "pt": (
            "Este run é de uma tarefa própria: continuar, testar, Grad-CAM, "
            "predição em lote, exportar ONNX e rótulos suspeitos não valem "
            "para ele."
        ),
        "en": (
            "This run is of a task of your own: continue, test, Grad-CAM, "
            "batch prediction, ONNX export and label suspects do not apply "
            "to it."
        ),
    },
    "user_task.too_many_units": {
        "pt": (
            "Este job treinaria {units} vezes; uma tarefa própria treina no "
            "máximo {limit} por job."
        ),
        "en": (
            "This job would train {units} times; a task of your own trains at "
            "most {limit} per job."
        ),
    },
    "user_task.too_many_axes": {
        "pt": (
            "A busca varia {axes} campos; uma tarefa própria aceita no máximo "
            "{limit} por busca."
        ),
        "en": (
            "The search varies {axes} fields; a task of your own accepts at "
            "most {limit} per search."
        ),
    },
    "user_task.too_many_overrides": {
        "pt": (
            "A variante '{variant}' muda {overrides} campos; uma tarefa própria "
            "aceita no máximo {limit} por variante."
        ),
        "en": (
            "The variant '{variant}' changes {overrides} fields; a task of your "
            "own accepts at most {limit} per variant."
        ),
    },
    "user_task.relative_base_dir": {
        "pt": (
            "data.base_dir de uma tarefa própria precisa ser um caminho "
            "absoluto: o job não roda na pasta do seu projeto."
        ),
        "en": (
            "data.base_dir of a task of your own must be an absolute path: "
            "the job does not run in your project folder."
        ),
    },
    "user_task.grid_not_lists": {
        "pt": "Cada eixo da grade precisa de uma lista de valores, não vazia.",
        "en": "Every axis of the grid needs a non-empty list of values.",
    },
    "user_task.inspect_failed": {
        "pt": "O arquivo não pôde ser inspecionado: {error}",
        "en": "The file could not be inspected: {error}",
    },
    "user_task.inspect_timeout": {
        "pt": "A inspeção do arquivo não terminou em {seconds} s.",
        "en": "Inspecting the file did not end in {seconds} s.",
    },
    # ── A dataset sent as a .zip, in parts (ADR-246) ─────────────────────────
    "upload.not_found": {
        "pt": (
            "Este envio não existe mais: terminou, foi cancelado ou ficou 24 h "
            "parado. Comece de novo."
        ),
        "en": (
            "This upload no longer exists: it finished, was cancelled or sat "
            "idle for 24 h. Start again."
        ),
    },
    "upload.bad_name": {
        "pt": (
            "O nome da pasta precisa ser um nome só: sem barras, dois-pontos ou "
            '* ? " < > |, sem ponto no começo ou no fim.'
        ),
        "en": (
            "The folder name must be a single name: no slashes, colons or "
            '* ? " < > |, and no dot at the start or the end.'
        ),
    },
    "upload.not_zip_name": {
        "pt": "Envie um arquivo .zip.",
        "en": "Send a .zip file.",
    },
    "upload.too_big": {
        "pt": "O arquivo tem {size}; neste servidor cada envio vai até {limit}.",
        "en": "The file is {size}; on this server each upload is at most {limit}.",
    },
    "upload.exists": {
        "pt": (
            "Já existe uma pasta '{name}' nos seus datasets. Escolha outro nome "
            "ou apague a que existe."
        ),
        "en": (
            "A folder '{name}' already exists among your datasets. Choose "
            "another name or delete the existing one."
        ),
    },
    "upload.name_busy": {
        "pt": "Outro arquivo já está sendo enviado para a pasta '{name}'.",
        "en": "Another file is already being uploaded to the folder '{name}'.",
    },
    "upload.too_many_open": {
        "pt": (
            "Você já tem {count} envios em andamento. Conclua ou cancele um "
            "antes de começar outro."
        ),
        "en": (
            "You already have {count} uploads in progress. Finish or cancel one "
            "before starting another."
        ),
    },
    "upload.quota": {
        "pt": (
            "Não cabe na sua pasta: ela tem {used} de {limit} e o dataset "
            "precisa de {size}. Apague runs ou datasets e tente de novo."
        ),
        "en": (
            "It does not fit in your folder: it holds {used} of {limit} and the "
            "dataset needs {size}. Delete runs or datasets and try again."
        ),
    },
    "upload.no_part": {
        "pt": "Este envio tem as partes 0 a {last}; a parte {part} não existe.",
        "en": "This upload has parts 0 to {last}; there is no part {part}.",
    },
    "upload.bad_part": {
        "pt": "A parte {part} precisa ter {expected} bytes e chegou com {received}.",
        "en": "Part {part} must be {expected} bytes and {received} arrived.",
    },
    "upload.busy": {
        "pt": "Este envio está sendo extraído agora. Espere terminar.",
        "en": "This upload is being unpacked right now. Wait for it to end.",
    },
    "upload.missing_parts": {
        "pt": "Ainda faltam partes deste envio ({count}). Envie-as e conclua de novo.",
        "en": "Parts of this upload are still missing ({count}). Send them and finish again.",
    },
    "upload.not_zip": {
        "pt": "O arquivo não é um .zip que o VisionForge consiga ler. Nada foi extraído.",
        "en": "The file is not a .zip VisionForge can read. Nothing was unpacked.",
    },
    "upload.unsafe_path": {
        "pt": (
            "O .zip tem um caminho que sairia da pasta do dataset: '{name}'. "
            "Nada foi extraído."
        ),
        "en": (
            "The .zip holds a path that would leave the dataset folder: "
            "'{name}'. Nothing was unpacked."
        ),
    },
    "upload.symlink": {
        "pt": "O .zip tem um link simbólico ('{name}'), que não é aceito. Nada foi extraído.",
        "en": "The .zip holds a symbolic link ('{name}'), which is refused. Nothing was unpacked.",
    },
    "upload.special_file": {
        "pt": "O .zip tem um arquivo especial ('{name}'), que não é aceito. Nada foi extraído.",
        "en": "The .zip holds a special file ('{name}'), which is refused. Nothing was unpacked.",
    },
    "upload.encrypted": {
        "pt": "O .zip tem um arquivo com senha ('{name}'). Envie um .zip sem senha.",
        "en": "The .zip holds a password-protected file ('{name}'). Send one without a password.",
    },
    "upload.too_many_entries": {
        "pt": "O .zip tem arquivos demais: o limite é {limit}. Nada foi extraído.",
        "en": "The .zip holds too many files: the limit is {limit}. Nothing was unpacked.",
    },
    "upload.ratio": {
        "pt": (
            "O arquivo '{name}' do .zip cresce mais de {ratio} vezes ao ser "
            "extraído, como numa bomba de compressão. Nada foi extraído."
        ),
        "en": (
            "The file '{name}' in the .zip grows more than {ratio} times when "
            "unpacked, like a compression bomb. Nothing was unpacked."
        ),
    },
    "upload.too_big_unpacked": {
        "pt": "Extraído, o .zip passaria de {limit}. Nada foi extraído.",
        "en": "Unpacked, the .zip would exceed {limit}. Nothing was unpacked.",
    },
    "upload.empty": {
        "pt": "O .zip não tem nenhum arquivo.",
        "en": "The .zip holds no file.",
    },
    "upload.duplicate": {
        "pt": "O .zip tem duas entradas para '{name}'. Nada foi extraído.",
        "en": "The .zip holds two entries for '{name}'. Nothing was unpacked.",
    },
    "upload.corrupt": {
        "pt": "O .zip está corrompido ou usa uma compressão que não é lida aqui: {reason}.",
        "en": "The .zip is damaged or uses a compression not read here: {reason}.",
    },
    "upload.failed": {
        "pt": "Não foi possível extrair o dataset: {reason}.",
        "en": "The dataset could not be unpacked: {reason}.",
    },
    "server.busy": {
        "pt": (
            "O servidor está ocupado com ações de outras pessoas. Espere um "
            "pouco e tente de novo; nada foi perdido."
        ),
        "en": (
            "The server is busy with other people's actions. Wait a moment and "
            "try again; nothing was lost."
        ),
    },
    "server.queue_full": {
        "pt": (
            "Você já tem {limit} treino(s) na fila ou rodando, o máximo de cada "
            "pessoa neste servidor. Espere um terminar (ou cancele um na fila) "
            "e envie de novo; nada foi enfileirado."
        ),
        "en": (
            "You already have {limit} training job(s) waiting or running, the "
            "most each person may have on this server. Wait for one to end (or "
            "cancel one in the queue) and submit again; nothing was queued."
        ),
    },
    "server.quota_full": {
        "pt": (
            "Sua pasta neste servidor está cheia: {used} de {limit}. Apague "
            "treinos no Histórico para liberar espaço e tente de novo. Os "
            "datasets da sua pasta também contam; quem os apaga é quem opera "
            "o servidor."
        ),
        "en": (
            "Your folder on this server is full: {used} of {limit}. Delete runs "
            "in the History to free space and try again. The datasets in your "
            "folder count too; the server's operator is who deletes them."
        ),
    },
    "server.route_off": {
        "pt": "Esta função não está disponível quando o VisionForge roda como servidor.",
        "en": "This feature is not available when VisionForge runs as a server.",
    },
    # ── "Open folder" ────────────────────────────────────────────────────────
    "reveal.foreign_origin": {
        "pt": "A pasta só pode ser aberta pela página do próprio VisionForge.",
        "en": "The folder can only be opened from VisionForge's own page.",
    },
    "reveal.remote_client": {
        "pt": "A pasta só pode ser aberta a partir da máquina que executa o servidor.",
        "en": "The folder can only be opened from the machine running the server.",
    },
    "reveal.failed": {
        "pt": "Não foi possível abrir a pasta: {error}",
        "en": "Failed to open the folder: {error}",
    },
    # ── profiles (ADR-114) ───────────────────────────────────────────────────
    "profile.invalid": {
        "pt": (
            "'{slug}' não é um nome de perfil válido: use de 1 a {max_len} letras "
            "ascii minúsculas, dígitos, '-' ou '_'."
        ),
        "en": (
            "'{slug}' is not a valid profile name: use 1-{max_len} lowercase "
            "ascii letters, digits, '-' or '_'."
        ),
    },
    "profile.unknown": {
        "pt": "O perfil '{slug}' não existe.",
        "en": "Profile '{slug}' does not exist.",
    },
    "profile.unresolvable": {
        "pt": "Não foi possível resolver o perfil '{slug}'.",
        "en": "Profile '{slug}' cannot be resolved.",
    },
    "profile.outside_root": {
        "pt": "O perfil '{slug}' está fora da pasta de perfis.",
        "en": "Profile '{slug}' is outside the profiles folder.",
    },
    "profile.linked_subfolder": {
        "pt": "O perfil '{slug}' guarda {sub} fora de si.",
        "en": "Profile '{slug}' keeps its {sub} outside itself.",
    },
    "profile.name_empty": {
        "pt": "O nome precisa ter ao menos uma letra (a-z) ou um número.",
        "en": "The name needs at least one letter (a-z) or digit.",
    },
    "profile.name_reserved": {
        "pt": "'{slug}' é um nome reservado. Escolha outro.",
        "en": "'{slug}' is a reserved name. Choose another.",
    },
    "profile.exists": {
        "pt": "Já existe um perfil '{name}' (pasta '{slug}').",
        "en": "A profile '{name}' already exists (folder '{slug}').",
    },
    "profile.create_failed": {
        "pt": "Não foi possível criar a pasta do perfil '{slug}': {reason}.",
        "en": "Could not create the folder of profile '{slug}': {reason}.",
    },
    "profile.save_failed": {
        "pt": "Não foi possível salvar o perfil '{slug}': {reason}.",
        "en": "Could not save profile '{slug}': {reason}.",
    },
    "profile.output_locked": {
        "pt": (
            "A pasta de saída é definida pelo perfil e não pode ser alterada "
            "{where}: remova '{path}'."
        ),
        "en": (
            "The output folder is set by the profile and cannot be changed "
            "{where}: remove '{path}'."
        ),
    },
    "profile.where_comparison": {"pt": "numa comparação", "en": "in a comparison"},
    "profile.where_sweep": {"pt": "numa varredura", "en": "in a sweep"},
    # ── sample dataset of the guides (ADR-115, ADR-117) ──────────────────────
    "sample.unknown_task": {
        "pt": "Tarefa desconhecida '{task}'.",
        "en": "Unknown task '{task}'.",
    },
    "sample.exists": {
        "pt": (
            "{path} já existe e não está vazia: use-a como dataset ou remova-a "
            "para gerar um novo."
        ),
        "en": (
            "{path} already exists and is not empty; use it as the dataset or "
            "remove it to generate a new one."
        ),
    },
    "sample.write_failed": {
        "pt": "Não foi possível gravar o dataset de exemplo: {error}",
        "en": "Could not write the sample dataset: {error}",
    },
    # ── the rest of the run routes' own refusals ─────────────────────────────
    "run.bad_json": {
        "pt": "Não foi possível ler o run.json: {error}",
        "en": "Failed to parse run.json: {error}",
    },
    # ADR-275: the version of the run.json contract a record follows.
    "run.record_newer": {
        "pt": (
            "O run.json tem record_version {version}, gravado por uma versão mais "
            "nova do VisionForge (esta lê até {supported}). Atualize o VisionForge "
            "para lê-lo."
        ),
        "en": (
            "run.json record_version {version} was written by a newer version of "
            "VisionForge (this build reads up to {supported}). Upgrade VisionForge "
            "to read it."
        ),
    },
    "run.record_version_invalid": {
        "pt": "O run.json tem record_version {version}, que não é um inteiro positivo.",
        "en": "run.json record_version {version} is not a positive integer.",
    },
    "run.record_not_object": {
        "pt": "O run.json não contém um objeto JSON.",
        "en": "run.json does not hold a JSON object.",
    },
    "run.cannot_resume_task": {
        "pt": "A tarefa '{task}' não pode ser retomada.",
        "en": "Task '{task}' cannot be resumed.",
    },
    "run.stored_config_invalid": {
        "pt": "A configuração guardada de '{run_id}' não é mais válida: {error}",
        "en": "The stored config of '{run_id}' is no longer valid: {error}",
    },
    "run.delete_outside": {
        "pt": "Exclusão recusada: o caminho está fora de {models_dir}: {path}",
        "en": "Refused to delete path outside {models_dir}: {path}",
    },
    "run.dir_missing": {
        "pt": "A pasta do run '{path}' não existe.",
        "en": "Run directory '{path}' does not exist.",
    },
    "run.custom_action": {
        "pt": (
            "'{action}' não está disponível para a tarefa própria '{task}': esta "
            "ação reconstrói uma arquitetura pronta a partir da config do run, e "
            "uma tarefa própria define o próprio modelo. Avalie-a executando a "
            "tarefa de novo sobre outro split."
        ),
        "en": (
            "'{action}' is not available for the researcher-defined task "
            "'{task}': this action rebuilds a built-in architecture from the "
            "run's config, and a custom task owns its own model. Evaluate it by "
            "re-running the task against another split."
        ),
    },
    "significance.alpha_range": {
        "pt": "O nível alpha deve estar entre 0 e 1 (exclusive), recebi {alpha}.",
        "en": "The significance level alpha must be between 0 and 1 (exclusive), got {alpha}.",
    },
    # ── What each seed of a classification job trains (core/run_groups.py) ───
    "strategy.block_not_run": {
        "pt": (
            "Réplicas e comparação replicada treinam uma vez por seed, e '{block}' "
            "não é um bloco de um treino só: cada seed treinaria o bloco "
            "classification. Nada foi treinado. Use block: classification ou "
            "transfer_learning, ou rode '{block}' numa config sem 'strategy'."
        ),
        "en": (
            "Replicates and a replicated comparison train once per seed, and "
            "'{block}' is not a block of one training: each seed would train the "
            "classification block. Nothing was trained. Use block: classification "
            "or transfer_learning, or run '{block}' in a config without 'strategy'."
        ),
    },
    "strategy.section_not_read": {
        "pt": (
            "A variante '{label}' muda {path}, que o bloco '{block}' não lê: ela "
            "treinaria o mesmo que a config base. Nada foi treinado. Tire {path} "
            "da variante, ou dê a ela o bloco que o lê (block)."
        ),
        "en": (
            "The variant '{label}' changes {path}, which the '{block}' block does "
            "not read: it would train the same as the base config. Nothing was "
            "trained. Remove {path} from the variant, or give it the block that "
            "reads it (block)."
        ),
    },
    "compare.seeds_unique": {
        "pt": "As seeds da comparação precisam ser distintas.",
        "en": "Comparison seeds must be unique.",
    },
    "compare.model_source_fixed": {
        "pt": (
            "A config base fixa {field}, que vale no lugar de model.name: cada "
            "arquitetura de model_names treinaria o mesmo modelo e o relatório "
            "pareceria comparar modelos diferentes. Nada foi treinado. Remova "
            "{field} da config base, ou compare com uma comparação replicada (uma "
            "variante por modelo) ou um sweep que varie {field}."
        ),
        "en": (
            "The base config sets {field}, which replaces model.name: every "
            "architecture in model_names would train the same model and the "
            "report would look like a comparison of different models. Nothing was "
            "trained. Remove {field} from the base config, or compare with a "
            "replicated comparison (one variant per model) or a sweep that varies "
            "{field}."
        ),
    },
    "compare.variant_source_fixed": {
        "pt": (
            "A variante '{label}' troca model.name, mas {field} está preenchido e "
            "vale no lugar dele: ela treinaria outro modelo com esse nome. Nada foi "
            "treinado. Deixe {field} vazio na variante ou na config base, ou troque "
            "{field} em vez de model.name."
        ),
        "en": (
            "The variant '{label}' changes model.name, but {field} is set and "
            "replaces it: it would train another model under that name. Nothing was "
            "trained. Leave {field} empty in the variant or in the base config, or "
            "change {field} instead of model.name."
        ),
    },
    "compare.model_names_invalid": {
        "pt": (
            "A tarefa não aceita estas arquiteturas de model_names: {names}. "
            "Nada foi treinado. {first}: {reason}"
        ),
        "en": (
            "The task does not accept these model_names architectures: {names}. "
            "Nothing was trained. {first}: {reason}"
        ),
    },
    "replicates.seeds_unique": {
        "pt": "As seeds das réplicas precisam ser distintas.",
        "en": "Replicate seeds must be unique.",
    },
    # ── Power note of a replicated comparison (core/replicated_comparison.py) ─
    "replicated.power_note": {
        "pt": (
            "O teste de postos usou {tested} das {n_pairs} seeds pareadas "
            "({ties} empataram e foram descartadas), então não consegue retornar "
            "um p-valor abaixo de {floor:.4f}, que está acima de alpha={alpha}: "
            "nenhuma diferença, por maior e mais consistente que seja, pode ser "
            "marcada como significativa. Com alpha={alpha} são necessárias ao "
            "menos {needed} seeds pareadas que difiram; adicione seeds antes de "
            "concluir algo de um resultado não significativo."
        ),
        "en": (
            "The rank test used {tested} of the {n_pairs} paired seeds "
            "({ties} tied and were dropped), so it cannot return a p-value below "
            "{floor:.4f}, which is above alpha={alpha}: no difference, however "
            "large and consistent, can be flagged significant. At alpha={alpha} "
            "it needs at least {needed} paired seeds that differ; add seeds "
            "before concluding anything from a non-significant result."
        ),
    },
    # ── visionforge run with a strategy envelope (ADR-184) ───────────────────
    "cli.strategy_shape": {
        "pt": (
            "Um YAML com 'strategy' tem só duas chaves no topo: 'strategy' "
            "(um mapa com 'kind' e as opções) e 'config' (a config da tarefa)."
        ),
        "en": (
            "A YAML with 'strategy' has exactly two top-level keys: 'strategy' "
            "(a mapping with 'kind' and its options) and 'config' (the task config)."
        ),
    },
    "cli.strategy_kind": {
        "pt": "Estratégia '{kind}' desconhecida. Use uma de: {kinds}.",
        "en": "Unknown strategy '{kind}'. Use one of: {kinds}.",
    },
    "cli.strategy_task": {
        "pt": (
            "A tarefa '{task}' não tem estratégias na linha de comando. "
            "Tarefas aceitas: {tasks}."
        ),
        "en": (
            "Task '{task}' has no strategies on the command line. "
            "Supported tasks: {tasks}."
        ),
    },
    "cli.sweep_classification": {
        "pt": (
            "Na classificação, a busca de hiperparâmetros é um bloco: use "
            "'block: grid_search' ou 'block: random_search' numa config comum, "
            "sem 'strategy'."
        ),
        "en": (
            "Classification sweeps are blocks: use 'block: grid_search' or "
            "'block: random_search' in a plain config, without 'strategy'."
        ),
    },
    "cli.cv_unavailable": {
        "pt": (
            "Validação cruzada K-fold não existe para a tarefa '{task}'. Ela "
            "existe para: {tasks}; na classificação, use 'block: "
            "cross_validation' numa config comum, sem 'strategy'."
        ),
        "en": (
            "K-fold cross-validation is not available for task '{task}'. It "
            "is available for: {tasks}; for classification, use 'block: "
            "cross_validation' in a plain config, without 'strategy'."
        ),
    },
    "cv.detection_needs_base_dir": {
        "pt": (
            "O K-fold de detecção divide as imagens do split de treino de "
            "'data.base_dir' (layout YOLO). Tire 'data.data_yaml' da config e "
            "aponte 'data.base_dir' para a pasta do dataset."
        ),
        "en": (
            "Detection K-fold divides the images of the train split of "
            "'data.base_dir' (YOLO layout). Remove 'data.data_yaml' from the "
            "config and point 'data.base_dir' at the dataset folder."
        ),
    },
    "cv.detection_last_patience": {
        "pt": (
            "select_on: 'last' não combina com training.patience={patience}: a "
            "parada antecipada do Ultralytics lê a validação do próprio fold, "
            "então a última época ainda seria escolhida por ela. Use "
            "training.patience: 0 ou select_on: 'best'."
        ),
        "en": (
            "select_on: 'last' cannot be combined with "
            "training.patience={patience}: Ultralytics' early stopping reads the "
            "fold's own validation split, so the last epoch would still be "
            "chosen by it. Use training.patience: 0 or select_on: 'best'."
        ),
    },
    "cli.cv_anomaly": {
        "pt": (
            "Validação cruzada K-fold não se aplica à detecção de anomalia "
            "(ADR-269): o treino vê só imagens normais e só o teste tem "
            "anomalias rotuladas, então um fold do treino não tem como medir "
            "AUROC nem F1. Para a variação entre treinos, use 'kind: "
            "replicates'."
        ),
        "en": (
            "K-fold cross-validation does not apply to anomaly detection "
            "(ADR-269): training sees normal images only and only the test "
            "split has labelled anomalies, so a fold of the training images "
            "cannot measure AUROC or F1. For the spread between trainings, use "
            "'kind: replicates'."
        ),
    },
    "cli.model_comparison_classification": {
        "pt": (
            "Na classificação, a comparação de modelos é um bloco: use "
            "'block: model_comparison' com 'model_comparison.model_names' numa "
            "config comum, sem 'strategy'."
        ),
        "en": (
            "Classification model comparisons are a block: use 'block: "
            "model_comparison' with 'model_comparison.model_names' in a plain "
            "config, without 'strategy'."
        ),
    },
    # ── files served to the page (image preview, artifacts) ──────────────────
    "file.traversal": {
        "pt": "O caminho contém segmentos de navegação ('..').",
        "en": "Path contains traversal segments.",
    },
    "file.not_absolute": {
        "pt": "O caminho precisa ser absoluto.",
        "en": "Path must be absolute.",
    },
    "file.not_found": {"pt": "Arquivo não encontrado.", "en": "File not found."},
    "file.not_image": {
        "pt": "Só é possível pré-visualizar arquivos de imagem.",
        "en": "Only image files are previewable.",
    },
    "file.not_in_dataset": {
        "pt": (
            "O caminho não está em nenhuma pasta de dataset consultada nesta sessão."
        ),
        "en": "Path is not inside any dataset directory probed this session.",
    },
    "file.access_denied": {"pt": "Acesso negado.", "en": "Access denied."},
    # ── dataset explorer (gui/api/explorer_routes.py, ADR-165) ───────────────
    "explorer.scan_busy": {
        "pt": "Já existe uma varredura em andamento. Espere ou interrompa a atual.",
        "en": "A scan is already running. Wait for it or cancel it.",
    },
    "explorer.scan_missing": {
        "pt": "Varredura não encontrada.",
        "en": "Scan not found.",
    },
    # ── suspicious labels of a run (gui/api/label_suspects_run.py, ADR-237) ──
    "suspects.classification_only": {
        "pt": "Rótulos suspeitos só existem para runs de classificação.",
        "en": "Suspicious labels exist for classification runs only.",
    },
    "suspects.unknown_split": {
        "pt": "Divisão desconhecida: {splits}. Use train, val ou test.",
        "en": "Unknown split: {splits}. Use train, val or test.",
    },
    "suspects.no_classes": {
        "pt": "Este run não guardou os nomes das classes ou o checkpoint; treine de novo para usar os rótulos suspeitos.",
        "en": "This run did not keep its class names or checkpoint; train again to use suspicious labels.",
    },
    "suspects.no_base_dir": {
        "pt": "Este run não guardou a pasta do dataset (data.base_dir); não há o que prever.",
        "en": "This run did not keep its dataset folder (data.base_dir); there is nothing to predict.",
    },
    "suspects.report_unreadable": {
        "pt": "O relatório de rótulos suspeitos de '{run_id}' está danificado; calcule de novo.",
        "en": "The suspicious-label report of '{run_id}' is damaged; compute it again.",
    },
    # ── robustness suite of a run (gui/api/robustness_run.py, ADR-286) ──
    "robustness.classification_only": {
        "pt": "A suíte de robustez só existe para runs de classificação.",
        "en": "The robustness suite exists for classification runs only.",
    },
    "explorer.classes_classification_only": {
        "pt": "A comparação de classes é só para datasets de classificação.",
        "en": "Comparing classes is for classification datasets only.",
    },
    "explorer.outside_dataset": {
        "pt": "{path} fica fora da pasta do dataset.",
        "en": "{path} is outside the dataset folder.",
    },
    "explorer.images_in_subfolders": {
        "pt": (
            "O treino com Ultralytics lerá {n} imagem(ns) a mais do que as contadas "
            "aqui: elas estão em subpastas de images/<divisão>, que o explorador, "
            "a união e a exportação COCO não leem. Para que entrem, mova-as, com "
            "os rótulos, para a pasta da divisão."
        ),
        "en": (
            "Training with Ultralytics will read {n} more image(s) than the ones "
            "counted here: they are in subfolders of images/<split>, which the "
            "explorer, the merge and the COCO export do not read. To include them, "
            "move them, with their labels, to the folder of the split."
        ),
    },
    "explorer.unreadable_image": {
        "pt": "Não foi possível abrir esta imagem.",
        "en": "This image could not be opened.",
    },
    # ── incorporating images (gui/api/incorporate_*.py, ADR-166) ─────────────
    "incorporate.busy": {
        "pt": "Já existe uma incorporação em andamento. Espere ou interrompa a atual.",
        "en": "An incorporation is already running. Wait for it or cancel it.",
    },
    "incorporate.job_missing": {
        "pt": "Incorporação não encontrada. Refaça a prévia.",
        "en": "Incorporation not found. Run the preview again.",
    },
    "incorporate.preview_not_ready": {
        "pt": _PREVIEW_NOT_READY_PT,
        "en": _PREVIEW_NOT_READY_EN,
    },
    "incorporate.base_not_opened": {
        "pt": "Abra o dataset no explorador antes de incorporar imagens a ele.",
        "en": "Open the dataset in the explorer before adding images to it.",
    },
    "incorporate.base_missing": {
        "pt": _BASE_MISSING_PT,
        "en": _BASE_MISSING_EN,
    },
    "incorporate.source_missing": {
        "pt": "A pasta das imagens novas não existe: {path}",
        "en": "The folder of new images does not exist: {path}",
    },
    "incorporate.source_overlaps_base": {
        "pt": "A pasta das imagens novas não pode ficar dentro do dataset nem conter o dataset.",
        "en": "The folder of new images cannot be inside the dataset or contain it.",
    },
    "incorporate.base_empty": {
        "pt": "O dataset não tem imagens, então não há proporção a seguir.",
        "en": "The dataset has no images, so there is no proportion to follow.",
    },
    "incorporate.bad_ratios": {
        "pt": "Proporção inválida: use números não negativos com soma maior que zero.",
        "en": "Invalid ratios: use non-negative numbers that sum to more than zero.",
    },
    "incorporate.ratio_split_absent": {
        "pt": "O dataset não tem a divisão '{split}'; ela não será criada.",
        "en": "The dataset has no '{split}' split; it will not be created.",
    },
    "incorporate.not_a_new_class": {
        "pt": "'{name}' não é uma classe nova desta prévia.",
        "en": "'{name}' is not a new class of this preview.",
    },
    "incorporate.bad_dest_name": {
        "pt": _BAD_DEST_NAME_PT,
        "en": _BAD_DEST_NAME_EN,
    },
    "incorporate.dest_exists": {
        "pt": _DEST_EXISTS_PT,
        "en": _DEST_EXISTS_EN,
    },
    "incorporate.base_changed": {
        "pt": "O dataset mudou desde a prévia. Refaça a prévia.",
        "en": "The dataset changed since the preview. Run the preview again.",
    },
    "incorporate.source_changed": {
        "pt": "A imagem '{path}' mudou desde a prévia. Refaça a prévia.",
        "en": "The image '{path}' changed since the preview. Run the preview again.",
    },
    # ── merging two datasets (gui/api/merge_*.py, ADR-167) ─────────────────
    "merge.busy": {
        "pt": "Já existe uma junção em andamento. Espere ou interrompa a atual.",
        "en": "A merge is already running. Wait for it or cancel it.",
    },
    "merge.job_missing": {
        "pt": "Junção não encontrada. Refaça a prévia.",
        "en": "Merge not found. Run the preview again.",
    },
    "merge.preview_not_ready": {
        "pt": _PREVIEW_NOT_READY_PT,
        "en": _PREVIEW_NOT_READY_EN,
    },
    "merge.base_not_opened": {
        "pt": "Abra o dataset no explorador antes de juntá-lo a outro.",
        "en": "Open the dataset in the explorer before merging it with another.",
    },
    "merge.a_missing": {
        "pt": "A pasta do dataset aberto não existe: {path}",
        "en": "The folder of the opened dataset does not exist: {path}",
    },
    "merge.b_missing": {
        "pt": "A pasta do outro dataset não existe: {path}",
        "en": "The folder of the other dataset does not exist: {path}",
    },
    "merge.datasets_overlap": {
        "pt": "Os dois datasets precisam ser pastas diferentes, e um não pode ficar dentro do outro.",
        "en": "The two datasets must be different folders, and neither can be inside the other.",
    },
    "merge.empty": {
        "pt": "O dataset {side} não tem imagens.",
        "en": "Dataset {side} has no images.",
    },
    "merge.only_subfolders": {
        "pt": (
            "O dataset {side} só tem imagens em subpastas da divisão, que a união "
            "não lê. Mova-as, com os rótulos, para a pasta da divisão."
        ),
        "en": (
            "Dataset {side} only has images in subfolders of the split, which the "
            "merge does not read. Move them, with their labels, to the folder of "
            "the split."
        ),
    },
    "merge.unreadable": {
        "pt": "Não foi possível ler a imagem '{path}'.",
        "en": "The image '{path}' could not be read.",
    },
    "merge.bad_mapping": {
        "pt": "Mapeamento inválido: '{name}' não é um dos dois datasets.",
        "en": "Invalid mapping: '{name}' is not one of the two datasets.",
    },
    "merge.unknown_class": {
        "pt": "A classe '{name}' não existe no dataset {side}.",
        "en": "The class '{name}' does not exist in dataset {side}.",
    },
    "merge.empty_target": {
        "pt": "A classe '{name}' precisa de um nome de destino, ou ser descartada.",
        "en": "The class '{name}' needs a target name, or to be discarded.",
    },
    "merge.bad_target": {
        "pt": "'{name}' não serve como nome de classe (pasta inválida).",
        "en": "'{name}' is not usable as a class name (invalid folder).",
    },
    "merge.targets_differ_by_case": {
        "pt": "'{first}' e '{second}' só diferem por maiúsculas e minúsculas; no Windows seriam a mesma pasta. Use o mesmo nome nas duas classes para juntá-las.",
        "en": "'{first}' and '{second}' differ only by letter case; on Windows they would be the same folder. Give both classes the same name to merge them.",
    },
    "merge.nothing_left": {
        "pt": "Com este mapeamento não sobra nenhuma imagem.",
        "en": "With this mapping no image is left.",
    },
    "merge.bad_dest_name": {
        "pt": _BAD_DEST_NAME_PT,
        "en": _BAD_DEST_NAME_EN,
    },
    "merge.dest_exists": {
        "pt": _DEST_EXISTS_PT,
        "en": _DEST_EXISTS_EN,
    },
    "merge.a_changed": {
        "pt": "O dataset aberto mudou desde a prévia. Refaça a prévia.",
        "en": "The opened dataset changed since the preview. Run the preview again.",
    },
    "merge.b_changed": {
        "pt": "O outro dataset mudou desde a prévia. Refaça a prévia.",
        "en": "The other dataset changed since the preview. Run the preview again.",
    },
    "merge.image_changed": {
        "pt": "A imagem '{path}' mudou desde a prévia. Refaça a prévia.",
        "en": "The image '{path}' changed since the preview. Run the preview again.",
    },
    # ── re-splitting a dataset (gui/api/resplit_*.py, ADR-168) ───────────────
    "resplit.busy": {
        "pt": "Já existe uma nova divisão em andamento. Espere ou interrompa a atual.",
        "en": "A re-split is already running. Wait for it or cancel it.",
    },
    "resplit.job_missing": {
        "pt": "Divisão não encontrada. Refaça a prévia.",
        "en": "Re-split not found. Run the preview again.",
    },
    "resplit.preview_not_ready": {
        "pt": _PREVIEW_NOT_READY_PT,
        "en": _PREVIEW_NOT_READY_EN,
    },
    "resplit.base_not_opened": {
        "pt": "Abra o dataset no explorador antes de refazer a divisão dele.",
        "en": "Open the dataset in the explorer before re-splitting it.",
    },
    "resplit.base_missing": {
        "pt": _BASE_MISSING_PT,
        "en": _BASE_MISSING_EN,
    },
    "resplit.base_empty": {
        "pt": "O dataset não tem imagens para dividir.",
        "en": "The dataset has no images to split.",
    },
    "resplit.unreadable": {
        "pt": "Não foi possível ler a imagem '{path}'.",
        "en": "The image '{path}' could not be read.",
    },
    "resplit.group_csv_missing": {
        "pt": "Não foi possível ler o arquivo de grupos: {path}",
        "en": "The group file could not be read: {path}",
    },
    "resplit.bad_group_csv": {
        "pt": "Arquivo de grupos inválido ({detail}). Use um CSV UTF-8 com as colunas path,group.",
        "en": "Invalid group file ({detail}). Use a UTF-8 CSV with the columns path,group.",
    },
    "resplit.no_group_csv": {
        "pt": "Para dividir por grupo, escolha um arquivo de grupos na prévia.",
        "en": "To split by group, pick a group file in the preview.",
    },
    "resplit.bad_ratios": {
        "pt": "Proporção inválida: use números não negativos com soma maior que zero.",
        "en": "Invalid ratios: use non-negative numbers that sum to more than zero.",
    },
    "resplit.ratio_test_locked": {
        "pt": "O teste está mantido como está; desmarque a opção para dar uma proporção a ele.",
        "en": "The test split is kept as it is; untick the option to give it a ratio.",
    },
    "resplit.nothing_to_split": {
        "pt": "Não há imagens para redistribuir com estas opções.",
        "en": "There are no images to redistribute with these options.",
    },
    "resplit.bad_dest_name": {
        "pt": _BAD_DEST_NAME_PT,
        "en": _BAD_DEST_NAME_EN,
    },
    "resplit.dest_exists": {
        "pt": _DEST_EXISTS_PT,
        "en": _DEST_EXISTS_EN,
    },
    "resplit.base_changed": {
        "pt": "O dataset mudou desde a prévia. Refaça a prévia.",
        "en": "The dataset changed since the preview. Run the preview again.",
    },
    "resplit.group_csv_changed": {
        "pt": "O arquivo de grupos mudou desde a prévia. Refaça a prévia.",
        "en": "The group file changed since the preview. Run the preview again.",
    },
    # ── converting between YOLO and COCO (gui/api/coco_*.py, ADR-169) ────────
    "coco.busy": {
        "pt": "Já existe uma conversão em andamento. Espere ou interrompa a atual.",
        "en": "A conversion is already running. Wait for it or cancel it.",
    },
    "coco.job_missing": {
        "pt": "Conversão não encontrada. Refaça a prévia.",
        "en": "Conversion not found. Run the preview again.",
    },
    "coco.preview_not_ready": {
        "pt": _PREVIEW_NOT_READY_PT,
        "en": _PREVIEW_NOT_READY_EN,
    },
    "coco.base_not_opened": {
        "pt": "Abra o dataset no explorador antes de exportá-lo para COCO.",
        "en": "Open the dataset in the explorer before exporting it to COCO.",
    },
    "coco.base_missing": {
        "pt": _BASE_MISSING_PT,
        "en": _BASE_MISSING_EN,
    },
    "coco.source_missing": {
        "pt": "A pasta do COCO não existe: {path}",
        "en": "The COCO folder does not exist: {path}",
    },
    "coco.base_empty": {
        "pt": "O dataset não tem imagens para exportar.",
        "en": "The dataset has no images to export.",
    },
    "coco.only_subfolders": {
        "pt": (
            "O dataset só tem imagens em subpastas da divisão, que a exportação "
            "não lê. Mova-as, com os rótulos, para a pasta da divisão."
        ),
        "en": (
            "The dataset only has images in subfolders of the split, which the "
            "export does not read. Move them, with their labels, to the folder of "
            "the split."
        ),
    },
    "coco.nothing_to_export": {
        "pt": "Nenhuma imagem pode ser exportada: todas falharam ao abrir ou têm rótulo malformado.",
        "en": "No image can be exported: all of them failed to open or have a malformed label.",
    },
    "coco.no_annotations": {
        "pt": "Não achei nenhum arquivo de anotações COCO (.json com images, annotations e categories) na pasta nem em annotations/.",
        "en": "No COCO annotation file (a .json with images, annotations and categories) was found in the folder or in annotations/.",
    },
    "coco.bad_dest_name": {
        "pt": _BAD_DEST_NAME_PT,
        "en": _BAD_DEST_NAME_EN,
    },
    "coco.dest_exists": {
        "pt": _DEST_EXISTS_PT,
        "en": _DEST_EXISTS_EN,
    },
    "coco.base_changed": {
        "pt": "A pasta mudou desde a prévia. Refaça a prévia.",
        "en": "The folder changed since the preview. Run the preview again.",
    },
    "coco.unassigned_split": {
        "pt": "O arquivo '{name}' ainda não tem divisão. Escolha train, val ou test, ou ignore o arquivo.",
        "en": "The file '{name}' has no split yet. Pick train, val or test, or skip the file.",
    },
    "coco.nothing_selected": {
        "pt": "Todos os arquivos foram ignorados: não há nada para importar.",
        "en": "Every file was skipped: there is nothing to import.",
    },
    "coco.unknown_json": {
        "pt": "O arquivo '{name}' não está nesta prévia.",
        "en": "The file '{name}' is not part of this preview.",
    },
    "coco.bad_split": {
        "pt": "Divisão inválida: '{split}'. Use train, val, test ou skip.",
        "en": "Invalid split: '{split}'. Use train, val, test or skip.",
    },
    "coco.split_taken": {
        "pt": "Os arquivos '{first}' e '{second}' foram atribuídos à mesma divisão ({split}). Mude um deles ou ignore-o.",
        "en": "The files '{first}' and '{second}' are assigned to the same split ({split}). Change one or skip it.",
    },
    "coco.category_conflict": {
        "pt": "A categoria {id} se chama '{first}' em um arquivo e '{second}' em outro. Ignore um dos arquivos.",
        "en": "Category {id} is called '{first}' in one file and '{second}' in another. Skip one of the files.",
    },
    # ── COCO polygons as segmentation masks (core/dataset_coco_masks.py, ADR-285) ──
    "coco.no_polygons": {
        "pt": "Nenhuma imagem dos arquivos escolhidos tem polígono para desenhar. Imagens com anotação em RLE, sem polígono ou com polígono malformado ficam de fora (veja os motivos na prévia).",
        "en": "No image of the chosen files has a polygon to draw. Images with an annotation in RLE, without a polygon or with a malformed one are left out (see the reasons in the preview).",
    },
    "coco.bad_ignore_index": {
        "pt": "O ignore_index {ignore} não serve: as máscaras usam os ids de 0 a {last} ({num_classes} classes, com o fundo) e são de 8 bits. Escolha um valor entre {num_classes} e 255.",
        "en": "The ignore_index {ignore} does not fit: the masks use ids 0 to {last} ({num_classes} classes, background included) and are 8-bit. Pick a value from {num_classes} to 255.",
    },
    # ── color (RGB) masks as id masks (core/dataset_rgb_masks.py, ADR-285) ────
    "rgbmask.source_missing": {
        "pt": _BASE_MISSING_PT,
        "en": _BASE_MISSING_EN,
    },
    "rgbmask.no_pairs": {
        "pt": "Nenhum par imagem↔máscara em {path} (esperado <divisão>/images e <divisão>/masks, com os nomes dos arquivos iguais sem a extensão).",
        "en": "No image-mask pair in {path} (expected <split>/images and <split>/masks, with file names that match without the extension).",
    },
    "rgbmask.nothing_to_convert": {
        "pt": "Nenhuma máscara é colorida (RGB): as máscaras já são de ids e o treino as lê como estão.",
        "en": "No mask is in color (RGB): the masks already hold ids and training reads them as they are.",
    },
    "rgbmask.no_color_map": {
        "pt": "As máscaras são coloridas (RGB) e falta o mapa cor→id; nenhuma cor é adivinhada. Cores encontradas ({count}): {colors}. Informe o id de cada uma.",
        "en": "The masks are in color (RGB) and the color→id map is missing; no color is guessed. Colors found ({count}): {colors}. Give the id of each one.",
    },
    "rgbmask.unmapped_colors": {
        "pt": "O mapa cor→id não tem {count} cor(es) que as máscaras usam: {colors}. Acrescente-as ao mapa; nenhuma cor é trocada pela mais próxima.",
        "en": "The color→id map lacks {count} color(s) the masks use: {colors}. Add them to the map; no color is replaced by the nearest one.",
    },
    "rgbmask.bad_color": {
        "pt": "Cor inválida no mapa: '{color}'. Use #rrggbb ou r,g,b (de 0 a 255).",
        "en": "Invalid color in the map: '{color}'. Use #rrggbb or r,g,b (0 to 255).",
    },
    "rgbmask.bad_id": {
        "pt": "O id da cor '{color}' é '{id}': precisa ser um inteiro de 0 a 255, porque as máscaras gravadas são de 8 bits.",
        "en": "The id of color '{color}' is '{id}': it must be an integer from 0 to 255, since the masks written are 8-bit.",
    },
    "rgbmask.duplicate_color": {
        "pt": "A cor {color} aparece duas vezes no mapa.",
        "en": "The color {color} appears twice in the map.",
    },
    "rgbmask.color_map_unreadable": {
        "pt": 'Não consegui ler o mapa de cores {path}: ele precisa ser um JSON com um objeto {{"#rrggbb": id}}.',
        "en": 'Could not read the color map {path}: it must be a JSON file with one object {{"#rrggbb": id}}.',
    },
    "rgbmask.bad_dest_name": {
        "pt": _BAD_DEST_NAME_PT,
        "en": _BAD_DEST_NAME_EN,
    },
    "rgbmask.dest_exists": {
        "pt": _DEST_EXISTS_PT,
        "en": _DEST_EXISTS_EN,
    },
    "rgbmask.base_changed": {
        "pt": "O dataset mudou desde a análise das máscaras. Refaça a análise.",
        "en": "The dataset changed since the masks were analyzed. Analyze again.",
    },
    # ── updating the install from the page (gui/api/routes.py, ADR-120) ──────
    "update.foreign_origin": {
        "pt": "Atualização recusada: o pedido veio de uma página de outro site.",
        "en": "Update refused: the request came from a page of another site.",
    },
    "update.none": {
        "pt": "Não há atualização disponível.",
        "en": "No update is available.",
    },
    "update.blocked_source": {
        "pt": "Esta instalação roda do código-fonte; atualize com git pull.",
        "en": "This install runs from a source checkout; update it with git pull.",
    },
    "update.blocked_no_installer": {
        "pt": "Este ambiente não tem pip nem uv para instalar a atualização.",
        "en": "This environment has neither pip nor uv to install the update.",
    },
    "update.blocked_remote": {
        "pt": "Só quem está na máquina do servidor pode atualizá-lo.",
        "en": "Only someone at the server's own machine can update it.",
    },
    "update.blocked_busy": {
        "pt": "Há um treino rodando ou na fila; atualize quando a fila esvaziar.",
        "en": "A training is running or queued; update once the queue is empty.",
    },
    "update.spawn_failed": {
        "pt": "Não foi possível iniciar a atualização: {error}",
        "en": "Could not start the update: {error}",
    },
    # ── researcher-defined tasks: hide, restore, delete ──────────────────────
    "custom.hidden": {
        "pt": "Aba ocultada. O arquivo continua em user_tasks/.",
        "en": "Tab hidden. The file is still in user_tasks/.",
    },
    "custom.already_hidden": {
        "pt": "Já estava oculta.",
        "en": "It was already hidden.",
    },
    "custom.unhidden": {"pt": "Aba restaurada.", "en": "Tab restored."},
    "custom.deleted": {
        "pt": "Removido do disco: {removed}",
        "en": "Removed from disk: {removed}",
    },
    "custom.confirm_mismatch": {
        "pt": (
            "A confirmação precisa repetir exatamente a chave da tarefa: "
            "esperado '{key}'."
        ),
        "en": "Confirmation must repeat the task key exactly: expected '{key}'.",
    },
    "custom.no_file": {
        "pt": "Nenhum arquivo de tarefa encontrado para '{key}'.",
        "en": "No task file found for '{key}'.",
    },
    "custom.not_registered": {
        "pt": (
            "A tarefa customizada '{key}' não está registrada (disponíveis: "
            "{available}). Defina-a com @register_task num arquivo .py em {where}/."
        ),
        "en": (
            "Custom task '{key}' is not registered (available: {available}). "
            "Define it with @register_task in a .py file under {where}/."
        ),
    },
    "custom.none_available": {"pt": "nenhuma", "en": "none"},
    # ── dataset download (gui/api/dataset_download.py) ───────────────────────
    "download.unknown_torchvision": {
        "pt": "Dataset do torchvision desconhecido: '{name}'. Disponíveis: {available}.",
        "en": "Unknown torchvision dataset '{name}'. Available: {available}.",
    },
    "download.no_images": {
        "pt": (
            "{provider} terminou, mas nenhuma imagem chegou em '{root}'. A "
            "exportação em si deu certo, então a causa mais comum é uma versão "
            "vazia ou sem anotações de '{dataset}' — abra-a no provedor e confira "
            "se a versão pedida tem imagens."
        ),
        "en": (
            "{provider} finished but no images landed in '{root}'. The export "
            "itself succeeded, so the usual cause is an empty or unannotated "
            "version of '{dataset}' — open it in the provider and check that the "
            "version you asked for has images."
        ),
    },
    "download.stray_extensions": {
        "pt": "Arquivos encontrados com estas extensões: {extensions}.",
        "en": "Found files with these extensions: {extensions}.",
    },
    "download.roboflow_format": {
        "pt": (
            "O dataset do Roboflow precisa ser 'workspace/project' — cole a URL "
            "do projeto ou o par workspace/project."
        ),
        "en": (
            "Roboflow dataset must be 'workspace/project' — paste the project "
            "URL or the workspace/project pair."
        ),
    },
    "download.roboflow_api_key": {
        "pt": "O Roboflow precisa de uma api_key.",
        "en": "Roboflow requires an api_key.",
    },
    "download.roboflow_version": {
        "pt": "O Roboflow precisa de um número de versão.",
        "en": "Roboflow requires a version number.",
    },
    "download.kaggle_format": {
        "pt": "O dataset do Kaggle precisa ser 'owner/dataset-slug'.",
        "en": "Kaggle dataset must be 'owner/dataset-slug'.",
    },
    "download.kaggle_old_pair": {
        "pt": (
            "Isto parece o antigo par 'username:key' do Kaggle, que o cliente "
            "atual ignora. Gere um token de API em kaggle.com/settings/api "
            "('Create New Token') e salve esse valor — ele começa com 'KGAT_'."
        ),
        "en": (
            "This looks like the old Kaggle 'username:key' pair, which the "
            "current client ignores. Generate an API token at "
            "kaggle.com/settings/api ('Create New Token') and save that value "
            "instead — it starts with 'KGAT_'."
        ),
    },
    "download.kaggle_no_credentials": {
        "pt": (
            "Credenciais do Kaggle não encontradas. Crie um token de API em "
            "kaggle.com/settings/api e salve-o no campo de credencial, ou "
            "grave-o em ~/.kaggle/access_token: {error}"
        ),
        "en": (
            "Kaggle credentials not found. Create an API token at "
            "kaggle.com/settings/api and save it in the credential field, or "
            "write it to ~/.kaggle/access_token: {error}"
        ),
    },
    "download.hf_no_image_label": {
        "pt": (
            "O dataset '{dataset}' do Hugging Face não tem colunas de imagem e "
            "rótulo para materializar como ImageFolder."
        ),
        "en": (
            "Hugging Face dataset '{dataset}' has no image+label features to "
            "materialize into an ImageFolder."
        ),
    },
    "download.name_outside": {
        "pt": (
            "O nome de split ou de classe '{name}' sairia da pasta de destino. "
            "O download parou."
        ),
        "en": (
            "The split or class name '{name}' would leave the target folder. "
            "The download stopped."
        ),
    },
    "download.hf_revision_failed": {
        "pt": (
            "Não foi possível fixar a revisão do dataset '{dataset}' no Hugging "
            "Face. Confira o nome, o token e a conexão. Nada foi baixado."
        ),
        "en": (
            "Could not pin the revision of Hugging Face dataset '{dataset}'. "
            "Check the name, the token and the connection. Nothing was downloaded."
        ),
    },
    "download.request_invalid": {
        "pt": "Pedido de download de dataset inválido.",
        "en": "Invalid dataset download request.",
    },
    # ── stored provider keys (utils/credentials.py) ──────────────────────────
    "credentials.invalid": {
        "pt": "Pedido de credencial inválido.",
        "en": "Invalid credential request.",
    },
    "credentials.empty": {
        "pt": "O valor da credencial não pode ficar vazio.",
        "en": "Credential value cannot be empty.",
    },
    # ── the Colab connection (gui/api/colab_connection.py, ADR-163) ──────────
    "colab.install_missing": {
        "pt": "A instalação terminou, mas a google-colab-cli {version} não foi encontrada.",
        "en": "The install finished, but google-colab-cli {version} was not found.",
    },
    "colab.install_failed": {
        "pt": "Não foi possível instalar a google-colab-cli: {detail}",
        "en": "Failed to install google-colab-cli: {detail}",
    },
    "colab.not_installed": {
        "pt": "A google-colab-cli ainda não está instalada.",
        "en": "google-colab-cli is not installed yet.",
    },
    "colab.not_logged_in": {
        "pt": "Este perfil ainda não entrou numa conta Google.",
        "en": "This profile has not signed in to a Google account yet.",
    },
    "colab.cli_failed": {
        "pt": "O comando colab {command} falhou: {detail}",
        "en": "colab {command} failed: {detail}",
    },
    "colab.cli_timeout": {
        "pt": "O comando colab {command} não respondeu a tempo.",
        "en": "colab {command} did not answer in time.",
    },
    "colab.login_no_url": {
        "pt": "A CLI do Colab não mostrou o endereço de autorização.",
        "en": "The Colab CLI did not print the authorization URL.",
    },
    "colab.login_bad_code": {
        "pt": "O código de autorização está vazio, tem espaços ou é longo demais.",
        "en": "The authorization code is empty, has spaces or is too long.",
    },
    "colab.login_not_started": {
        "pt": "Nenhum login está esperando um código. Comece o login de novo.",
        "en": "No login is waiting for a code. Start the login again.",
    },
    "colab.login_stuck": {
        "pt": "A CLI do Colab não terminou o login.",
        "en": "The Colab CLI did not finish the login.",
    },
    "colab.no_accelerator": {
        "pt": "O Colab não concedeu uma {accelerator} para esta conta: {detail}",
        "en": "Colab did not grant a {accelerator} to this account: {detail}",
    },
    "colab.run_stopped": {
        "pt": "Treino parado: a VM do Colab foi liberada e a época em andamento se perdeu.",
        "en": "Training stopped: the Colab VM was released and the epoch in progress was lost.",
    },
    "colab.kernel_not_ready": {
        "pt": "O kernel do Colab não respondeu depois de {attempts} tentativas; a VM foi liberada.",
        "en": "The Colab kernel did not answer after {attempts} attempts; the VM was released.",
    },
    "colab.run_no_start": {
        "pt": "O treino não começou na VM: nenhum evento em {seconds} s, em {attempts} tentativas. A VM foi liberada.",
        "en": "The training never started on the VM: no event in {seconds} s, over {attempts} attempts. The VM was released.",
    },
    "colab.drive_consent_failed": {
        "pt": "O acesso ao Google Drive não foi permitido em {attempts} tentativas; a VM foi liberada.",
        "en": "Access to Google Drive was not allowed in {attempts} attempts; the VM was released.",
    },
    "colab.drive_mount_failed": {
        "pt": "O Google Drive não montou na VM: {detail}. A VM foi liberada.",
        "en": "Google Drive did not mount on the VM: {detail}. The VM was released.",
    },
    "colab.local_weights_path": {
        "pt": "O checkpoint {value} está neste computador e não vai para a VM do Colab. Deixe weights_path vazio ou treine neste computador.",
        "en": "The checkpoint {value} is on this computer and is not sent to the Colab VM. Leave weights_path empty or train on this computer.",
    },
    "colab.local_custom_model": {
        "pt": "O modelo {value} vem de user_models/ neste computador, e esse código não vai para a VM do Colab. Escolha outro modelo ou treine neste computador.",
        "en": "The model {value} comes from user_models/ on this computer, and that code is not sent to the Colab VM. Choose another model or train on this computer.",
    },
    "colab.local_checkpoint_path": {
        "pt": "O checkpoint {value} está neste computador e não vai para a VM do Colab. Avalie neste computador.",
        "en": "The checkpoint {value} is on this computer and is not sent to the Colab VM. Evaluate it on this computer.",
    },
    "colab.local_group_manifest": {
        "pt": "O arquivo de grupos {value} está fora da pasta do dataset e não vai para a VM do Colab. Coloque-o dentro da pasta do dataset.",
        "en": "The groups file {value} is outside the dataset folder and is not sent to the Colab VM. Put it inside the dataset folder.",
    },
    "colab.drive_not_in_drive": {
        "pt": 'A pasta do dataset ({path}) não está dentro do Google Drive para desktop. Informe a pasta "Meu Drive" deste computador ou escolha outra origem.',
        "en": 'The dataset folder ({path}) is not inside Google Drive for desktop. Give this computer\'s "My Drive" folder or choose another source.',
    },
    "colab.drive_empty": {
        "pt": "A pasta do dataset ({path}) não tem arquivos neste computador.",
        "en": "The dataset folder ({path}) has no files on this computer.",
    },
    "colab.drive_folder_outside": {
        "pt": 'Essa pasta fica fora do "Meu Drive" deste computador.',
        "en": 'That folder is outside this computer\'s "My Drive".',
    },
    "colab.drive_folder_missing": {
        "pt": 'A pasta "{rel}" não existe mais no "Meu Drive".',
        "en": 'The folder "{rel}" is no longer in "My Drive".',
    },
    "colab.drive_folder_unreadable": {
        "pt": 'Não foi possível ler a pasta "{rel}" do "Meu Drive".',
        "en": 'Could not read the folder "{rel}" in "My Drive".',
    },
    "colab.drive_no_root": {
        "pt": 'Nenhuma pasta "Meu Drive" do Google Drive para desktop foi achada neste computador.',
        "en": 'No "My Drive" folder of Google Drive for desktop was found on this computer.',
    },
    "colab.drive_foreign_origin": {
        "pt": "As pastas do Drive só podem ser vistas pela página do próprio VisionForge.",
        "en": "Drive folders can only be browsed from VisionForge's own page.",
    },
    "colab.drive_remote_client": {
        "pt": "As pastas do Drive só podem ser vistas na máquina que executa o servidor.",
        "en": "Drive folders can only be browsed on the machine running the server.",
    },
    "colab.drive_open_failed": {
        "pt": "Não foi possível abrir a pasta: {error}",
        "en": "Could not open the folder: {error}",
    },
    "colab.drive_not_waiting": {
        "pt": "Esse job não está esperando a permissão do Google Drive.",
        "en": "That job is not waiting for the Google Drive permission.",
    },
    "colab.download_failed": {
        "pt": "O treino terminou, mas o run não veio da VM: {detail}. A VM foi liberada e nada foi gravado nos runs.",
        "en": "The training finished, but the run did not come back from the VM: {detail}. The VM was released and nothing was written to the runs.",
    },
    "colab.bundle_too_large": {
        "pt": "O run na VM tem {size_mb} MB, acima do limite de {limit_mb} MB para importar. A VM foi liberada.",
        "en": "The run on the VM is {size_mb} MB, over the {limit_mb} MB import limit. The VM was released.",
    },
    "colab.import_failed": {
        "pt": "O run veio da VM, mas não pôde ser importado: {detail}. Nada foi gravado nos runs.",
        "en": "The run came back from the VM but could not be imported: {detail}. Nothing was written to the runs.",
    },
    "colab.run_no_end": {
        "pt": "O treino no Colab terminou sem o evento final. Última saída: {detail}",
        "en": "The Colab training ended without its final event. Last output: {detail}",
    },
    "colab.login_rejected": {
        "pt": "O Google não aceitou o código. Comece o login de novo e cole o código novo.",
        "en": "Google did not accept the code. Start the login again and paste the new code.",
    },
    # ── the note of /api/model/defaults (model_notes.py, routes.py) ──────────
    "model.collapse_unmeasured": {
        "pt": (
            "{architecture}: Adam a 1e-3 não foi medido para esta família; "
            "sugerimos {optimizer} a {rate:g}, o mesmo das famílias de atenção "
            "medidas."
        ),
        "en": (
            "{architecture}: Adam at 1e-3 was not measured for this family; we "
            "suggest {optimizer} at {rate:g}, the same as the attention families "
            "that were measured."
        ),
    },
    "model.accuracy_on_classes": {
        "pt": "acurácia {accuracy:.2f} em {classes} classes",
        "en": "accuracy {accuracy:.2f} on {classes} classes",
    },
    "model.failure_collapse": {
        "pt": "previu uma classe só",
        "en": "predicted a single class",
    },
    "model.failure_learned_little": {"pt": "aprendeu pouco", "en": "learned little"},
    "model.measured_itself": {
        "pt": "{architecture} {failure} com Adam a 1e-3 ({accuracy}).",
        "en": "{architecture} {failure} with Adam at 1e-3 ({accuracy}).",
    },
    "model.measured_sibling": {
        "pt": (
            "{architecture}: o {measured_on}, da mesma família, {failure} com "
            "Adam a 1e-3 ({accuracy}); este modelo não foi medido."
        ),
        "en": (
            "{architecture}: {measured_on}, from the same family, {failure} with "
            "Adam at 1e-3 ({accuracy}); this model was not measured."
        ),
    },
    "model.remedy_measured": {
        "pt": (
            "Com {optimizer} a {rate:g}, a acurácia foi {recovered:.2f} nas "
            "mesmas condições."
        ),
        "en": (
            "With {optimizer} at {rate:g}, the accuracy was {recovered:.2f} under "
            "the same conditions."
        ),
    },
    "model.remedy_suggested": {
        "pt": "Sugerimos {optimizer} a {rate:g}.",
        "en": "We suggest {optimizer} at {rate:g}.",
    },
    "model.small_images": {
        "pt": (
            "As imagens têm cerca de {median}px de lado; treinar acima disso "
            "amplia a imagem sem acrescentar detalhe."
        ),
        "en": (
            "The images are about {median}px on a side; training above that "
            "enlarges the image without adding detail."
        ),
    },
    "model.checkpoint_unreadable": {
        "pt": (
            "O checkpoint {path} não pôde ser lido: o arquivo está danificado ou "
            "guarda o modelo inteiro, e não só os pesos. Escolha um arquivo gravado "
            "com torch.save(model.state_dict(), ...)."
        ),
        "en": (
            "The checkpoint {path} could not be read: the file is damaged or holds "
            "the whole model instead of its weights only. Choose a file saved with "
            "torch.save(model.state_dict(), ...)."
        ),
    },
    "model.checkpoint_loads_nothing": {
        "pt": (
            "O arquivo {path} não tem nenhum peso desta arquitetura, e o treino "
            "partiria de uma rede aleatória. Escolha um checkpoint da mesma "
            "arquitetura; numa execução do VisionForge é o {run_checkpoint}, não o "
            "resume.pt."
        ),
        "en": (
            "The file {path} has no weight of this architecture, and the training "
            "would start from a random network. Choose a checkpoint of the same "
            "architecture; in a VisionForge run it is {run_checkpoint}, not "
            "resume.pt."
        ),
    },
    "model.checkpoint_other_shapes": {
        "pt": (
            "O checkpoint {path} não serve para esta arquitetura: {n} tensor(es) "
            "dentro da rede têm outra forma ({names}). Só a camada de saída pode "
            "mudar de tamanho. Escolha um checkpoint da mesma arquitetura."
        ),
        "en": (
            "The checkpoint {path} does not fit this architecture: {n} tensor(s) "
            "inside the network have another shape ({names}). Only the output "
            "layer may change size. Choose a checkpoint of the same architecture."
        ),
    },
    # ── config validation and loading (utils/*config.py) ─────────────────────
    # A field name is an identifier and stays as written in both languages.
    "config.path_missing": {
        "pt": "{field} não existe: {path}",
        "en": "{field} does not exist: {path}",
    },
    "config.not_a_file": {
        "pt": "{field} precisa ser um arquivo, recebido: {path}",
        "en": "{field} must be a file, got: {path}",
    },
    "config.not_a_dir": {
        "pt": "{field} precisa ser uma pasta, recebido: {path}",
        "en": "{field} must be a directory, got: {path}",
    },
    "config.custom_or_timm": {
        "pt": "Defina só um entre custom_model e timm_model, não os dois.",
        "en": "Set only one of custom_model or timm_model, not both.",
    },
    "config.batch_power_of_two": {
        "pt": "batch_size precisa ser uma potência de 2, recebido {value}.",
        "en": "batch_size must be a power of 2, got {value}.",
    },
    "config.gpu_ids_negative": {
        "pt": "gpu_ids precisam ser todos >= 0, recebido {ids}",
        "en": "gpu_ids must all be >= 0, got {ids}",
    },
    "config.gpu_ids_unique": {
        "pt": "gpu_ids não podem se repetir, recebido {ids}",
        "en": "gpu_ids must be unique, got {ids}",
    },
    "config.classification_infer_unsupported": {
        "pt": (
            "classification.mode='infer' não é suportado. Para inferência em "
            "imagens novas, use o bloco batch_prediction com um checkpoint."
        ),
        "en": (
            "classification.mode='infer' is not supported. To run inference on "
            "new images, use the batch_prediction block with a checkpoint."
        ),
    },
    "config.figure_formats_empty": {
        "pt": "figure_formats precisa de pelo menos um formato (png, pdf ou svg)",
        "en": "figure_formats needs at least one format (png, pdf or svg)",
    },
    "config.multi_cuda_gpus": {
        "pt": "multi_cuda precisa de pelo menos 2 gpu_ids, recebido {ids}",
        "en": "multi_cuda requires at least 2 gpu_ids, got {ids}",
    },
    "config.schema_newer": {
        "pt": (
            "A config tem schema_version {version}, escrita por uma versão mais "
            "nova do VisionForge (esta suporta até {supported}). Atualize o "
            "VisionForge."
        ),
        "en": (
            "Config schema_version {version} was written by a newer version of "
            "VisionForge (this build supports up to {supported}). Please upgrade "
            "VisionForge."
        ),
    },
    "config.lr_multiplier_axes": {
        "pt": (
            "grid_search.lr_mode=suggested_multiplier exige os eixos model.name "
            "e training.learning_rate no grid."
        ),
        "en": (
            "grid_search.lr_mode=suggested_multiplier requires both the model.name "
            "and the training.learning_rate axes."
        ),
    },
    "config.lr_multiplier_value": {
        "pt": (
            "Com lr_mode=suggested_multiplier, os valores de training.learning_rate "
            "são multiplicadores e precisam ser números positivos; recebido {value}."
        ),
        "en": (
            "With lr_mode=suggested_multiplier, training.learning_rate values are "
            "multipliers and must be positive numbers; got {value}."
        ),
    },
    "config.binary_num_classes": {
        "pt": "A tarefa binária exige num_classes=1, recebido {n}.",
        "en": "Binary task requires num_classes=1, got {n}.",
    },
    "config.multiclass_num_classes": {
        "pt": "A tarefa multiclasse exige num_classes>=2, recebido {n}.",
        "en": "Multiclass task requires num_classes>=2, got {n}.",
    },
    "config.auc_multiclass": {
        "pt": (
            "A métrica auc_roc não é definida para tarefas multiclasse. Use "
            "'accuracy' ou 'f1'."
        ),
        "en": (
            "auc_roc metric is not defined for multiclass tasks. Use 'accuracy' "
            "or 'f1' instead."
        ),
    },
    "config.model_comparison_fixed_model": {
        "pt": (
            "model_comparison constrói cada arquitetura de model_comparison.model_names"
            "; {field} faria todas as tentativas usarem o mesmo modelo sob "
            "nomes diferentes. Remova {field} ou rode um bloco classification."
        ),
        "en": (
            "model_comparison builds each architecture in "
            "model_comparison.model_names; {field} would make every "
            "trial use the same model under different names. Remove {field} or "
            "run a classification block."
        ),
    },
    "config.select_on_last_early_stopping": {
        "pt": (
            "select_on: 'last' não combina com early_stopping_patience={patience}: "
            "a parada antecipada lê a validação do próprio fold, então a última "
            "época ainda seria escolhida por ela. Use early_stopping_patience: 0 "
            "ou select_on: 'best'."
        ),
        "en": (
            "select_on: 'last' cannot be combined with "
            "early_stopping_patience={patience}: early stopping reads the fold's "
            "own validation split, so the last epoch would still be chosen by it. "
            "Use early_stopping_patience: 0 or select_on: 'best'."
        ),
    },
    "config.select_on_last_plateau": {
        "pt": (
            "select_on: 'last' não combina com scheduler.kind: 'plateau': o "
            "ReduceLROnPlateau reduz a taxa de aprendizado lendo a validação do "
            "próprio fold, então os pesos da última época ainda dependeriam dela. "
            "Use outro scheduler (none, cosine, step) ou select_on: 'best'."
        ),
        "en": (
            "select_on: 'last' cannot be combined with scheduler.kind: 'plateau': "
            "ReduceLROnPlateau lowers the learning rate from the fold's own "
            "validation split, so the last epoch's weights would still depend on "
            "it. Use another scheduler (none, cosine, step) or select_on: 'best'."
        ),
    },
    "config.unsafe_path_component": {
        "pt": "'{value}' não é um nome de pasta válido: use um único componente, sem separadores ou caracteres reservados.",
        "en": "'{value}' is not a valid directory name: use a single component without separators or reserved characters.",
    },
    "group.path_outside_root": {
        "pt": "O caminho '{path}' não pertence à raiz de modelos autorizada '{root}'.",
        "en": "Path '{path}' is outside the authorized model root '{root}'.",
    },
    "audit.manifest_outside_root": {
        "pt": "O manifesto de grupos '{path}' está fora da raiz do dataset '{root}'.",
        "en": "Group manifest '{path}' is outside the dataset root '{root}'.",
    },
    "group.linked_metadata": {
        "pt": "O arquivo de metadados '{path}' tem múltiplos hard links e não pode ser alterado como parte de um grupo.",
        "en": "Metadata file '{path}' has multiple hard links and cannot be changed as part of a group.",
    },
    # A K-fold none of whose folds finished: the first fold's exception, as
    # "<type>: <message>" (run_groups.finish_kfold).
    "group.all_folds_failed": {
        "pt": "Todos os folds falharam — sem agregado. O primeiro, o fold {fold}, falhou com {cause}",
        "en": "All folds failed — no aggregate available. The first, fold {fold}, failed with {cause}",
    },
    "group.all_folds_failed_no_cause": {
        "pt": "Todos os folds falharam — sem agregado.",
        "en": "All folds failed — no aggregate available.",
    },
    "config.file_not_found": {
        "pt": "Arquivo de config não encontrado: {path}",
        "en": "Config file not found: {path}",
    },
    "config.path_not_file": {
        "pt": "O caminho da config não é um arquivo: {path}",
        "en": "Config path is not a file: {path}",
    },
    "config.yaml_not_mapping": {
        "pt": "O arquivo de config precisa conter um mapeamento YAML, recebido: {kind}",
        "en": "Config file must contain a YAML mapping, got: {kind}",
    },
    "config.detector_invalid": {
        "pt": (
            "O modelo '{name}' não é um detector {backend} válido. Escolha um "
            "destes: {allowed}."
        ),
        "en": (
            "Model '{name}' is not a valid {backend} detector. Choose one of: "
            "{allowed}."
        ),
    },
    "config.detection_needs_data": {
        "pt": "DetectionDataConfig precisa de data_yaml ou de base_dir.",
        "en": "DetectionDataConfig requires either data_yaml or base_dir.",
    },
    "config.detection_filters_need_base_dir": {
        "pt": (
            "Na detecção, os filtros de pré-processamento (data.preprocessing) são "
            "aplicados a uma cópia da pasta do dataset (data.base_dir, layout YOLO) "
            "e não alcançam as imagens de um data.yaml. Tire 'data.data_yaml' da "
            "config e aponte 'data.base_dir' para a pasta do dataset, ou remova os "
            "filtros."
        ),
        "en": (
            "In detection, the preprocessing filters (data.preprocessing) are "
            "applied to a copy of the dataset folder (data.base_dir, YOLO layout) "
            "and do not reach the images of a data.yaml. Remove 'data.data_yaml' "
            "from the config and point 'data.base_dir' at the dataset folder, or "
            "remove the filters."
        ),
    },
    "config.target_columns_empty": {
        "pt": "target_columns precisa listar pelo menos uma coluna.",
        "en": "target_columns must list at least one column.",
    },
    "config.target_columns_unique": {
        "pt": "target_columns não podem se repetir, recebido {columns}",
        "en": "target_columns must be unique, got {columns}",
    },
    "config.num_targets_mismatch": {
        "pt": (
            "model.num_targets ({targets}) precisa ser igual ao número de "
            "data.target_columns ({columns})."
        ),
        "en": (
            "model.num_targets ({targets}) must equal the number of "
            "data.target_columns ({columns})."
        ),
    },
    "config.ignore_index_collides": {
        "pt": (
            "data.ignore_index ({index}) coincide com o id de uma classe real "
            "(0..{last}); use um valor fora desse intervalo (por exemplo, 255 "
            "ou -1)."
        ),
        "en": (
            "data.ignore_index ({index}) collides with a real class id "
            "(0..{last}); use a value outside that range (e.g. 255 or -1)."
        ),
    },
    "config.unknown_preprocessing": {
        "pt": "Etapa de pré-processamento desconhecida: {kind}. Disponíveis: {available}.",
        "en": "Unknown preprocessing step: {kind}. Available: {available}.",
    },
    # ── hints of the researcher-task form (GET /api/custom/{key}/schema) ─────
    "schema.early_stopping_patience": {
        "pt": (
            "Épocas seguidas sem melhora antes de encerrar o treino. 0 (padrão) "
            "desliga: roda todas as épocas configuradas."
        ),
        "en": (
            "Consecutive epochs without improvement before training stops. 0 "
            "(default) turns it off: every configured epoch runs."
        ),
    },
    "schema.deterministic": {
        "pt": (
            "Quando True (padrão), força os algoritmos determinísticos do cuDNN e "
            "desliga o auto-tuning, para que a mesma config e a mesma seed "
            "reproduzam os mesmos números. Use False para deixar o cuDNN se "
            "ajustar sozinho, o que pode compensar em muitas épocas, mas torna "
            "impossível reproduzir um run exatamente."
        ),
        "en": (
            "When True (default), forces cuDNN deterministic algorithms and "
            "disables auto-tuning, so the same config and seed reproduce the same "
            "numbers. Set False to let cuDNN auto-tune, which can pay off over "
            "many epochs but makes a run impossible to reproduce exactly."
        ),
    },
    # ── titles, axes and legends of the saved figures (core/plotter.py) ──────
    # Figures are artifacts: they are worded for whoever started the run, and a
    # run with no language bound (the command line, a script) gets English, which
    # is what they always said there. Read through ``tr_artifact``.
    "plot.epoch": {"pt": "Época", "en": "Epoch"},
    "plot.loss": {"pt": "Perda", "en": "Loss"},
    "plot.accuracy": {"pt": "Acurácia", "en": "Accuracy"},
    "plot.train": {"pt": "treino", "en": "train"},
    "plot.val": {"pt": "validação", "en": "val"},
    "plot.title_loss": {
        "pt": "Perda de treino e de validação",
        "en": "Training & Validation Loss",
    },
    "plot.title_accuracy": {
        "pt": "Acurácia de treino e de validação",
        "en": "Training & Validation Accuracy",
    },
    "plot.title_val_map50": {"pt": "mAP@50 de validação", "en": "Validation mAP@50"},
    "plot.title_over_epochs": {"pt": "{label} por época", "en": "{label} over epochs"},
    "plot.perfect": {"pt": "perfeito (y = ŷ)", "en": "perfect (y = ŷ)"},
    "plot.axis_actual": {"pt": "real ({target})", "en": "actual ({target})"},
    "plot.axis_predicted": {"pt": "predito ({target})", "en": "predicted ({target})"},
    "plot.title_predicted_vs_actual": {
        "pt": "Predito vs real",
        "en": "Predicted vs actual",
    },
    "plot.no_error": {"pt": "sem erro", "en": "no error"},
    "plot.mean_bias": {
        "pt": "viés médio = {bias:+.4f}",
        "en": "mean bias = {bias:+.4f}",
    },
    "plot.axis_residual": {
        "pt": "resíduo (predito − real)",
        "en": "residual (predicted − actual)",
    },
    "plot.samples": {"pt": "amostras", "en": "samples"},
    "plot.title_residuals": {
        "pt": "Distribuição dos resíduos",
        "en": "Residual distribution",
    },
    "plot.mean": {"pt": "média = {mean:.4f}", "en": "mean = {mean:.4f}"},
    "plot.title_per_class": {"pt": "{metric} por classe", "en": "{metric} per class"},
    "plot.defect": {"pt": "defeito", "en": "defect"},
    "plot.threshold": {
        "pt": "limiar = {threshold:.4f}",
        "en": "threshold = {threshold:.4f}",
    },
    "plot.axis_anomaly_score": {"pt": "escore de anomalia", "en": "anomaly score"},
    "plot.images": {"pt": "imagens", "en": "images"},
    "plot.title_scores": {
        "pt": "Distribuição dos escores",
        "en": "Score distribution",
    },
    "plot.axis_predicted_class": {"pt": "Predito", "en": "Predicted"},
    "plot.axis_true_class": {"pt": "Real", "en": "True"},
    "plot.title_confusion": {"pt": "Matriz de confusão", "en": "Confusion Matrix"},
    "plot.title_confusion_normalized": {
        "pt": "Matriz de confusão (normalizada pela classe real)",
        "en": "Confusion Matrix (normalized by true class)",
    },
    "plot.class_n": {"pt": "classe {index}", "en": "class {index}"},
    "plot.chance": {"pt": "acaso", "en": "chance"},
    "plot.axis_fpr": {
        "pt": "Taxa de falsos positivos",
        "en": "False Positive Rate",
    },
    "plot.axis_tpr": {
        "pt": "Taxa de verdadeiros positivos",
        "en": "True Positive Rate",
    },
    "plot.title_replicates": {
        "pt": "Réplicas por semente: {metric}",
        "en": "Replicates by seed: {metric}",
    },
    "plot.axis_seed": {"pt": "Semente", "en": "Seed"},
    "plot.replicates_mean": {"pt": "média", "en": "mean"},
    "plot.title_roc": {"pt": "Curva ROC", "en": "ROC Curve"},
    "plot.axis_recall": {"pt": "Revocação", "en": "Recall"},
    "plot.axis_precision": {"pt": "Precisão", "en": "Precision"},
    "plot.title_precision_recall": {
        "pt": "Curva de precisão e revocação",
        "en": "Precision-Recall Curve",
    },
    # ── LaTeX tables (core/latex_export.py) ──────────────────────────────────
    # Artifacts too, so read through ``tr_artifact``. LaTeX markup that is not
    # language (``\textbf``, ``$n<5$``, ``\%``) stays in the template and its
    # literal braces are doubled, because the template goes through ``format``.
    "latex.experiment": {"pt": "Experimento", "en": "Experiment"},
    "latex.metric": {"pt": "Métrica", "en": "Metric"},
    "latex.mean": {"pt": "Média", "en": "Mean"},
    "latex.sd": {"pt": r"DP ($n-1$)", "en": r"SD ($n-1$)"},
    "latex.ci_t": {"pt": r"IC 95\% (t)", "en": r"95\% CI (t)"},
    "latex.ci_bootstrap": {"pt": r"IC 95\% (bootstrap)", "en": r"95\% CI (bootstrap)"},
    "latex.ci": {"pt": r"IC 95\%", "en": r"95\% CI"},
    "latex.time_s": {"pt": "Tempo (s)", "en": "Time (s)"},
    "latex.comparison": {"pt": "Comparação", "en": "Comparison"},
    "latex.difference": {"pt": "Diferença", "en": "Difference"},
    "latex.test": {"pt": "Teste", "en": "Test"},
    "latex.versus": {"pt": "{a} vs. {b}", "en": "{a} vs {b}"},
    "latex.count_stopped": {"pt": "{n} interrompida(s)", "en": "{n} stopped"},
    "latex.count_failed": {"pt": "{n} com falha", "en": "{n} failed"},
    "latex.count_not_run": {"pt": "{n} não executada(s)", "en": "{n} not run"},
    "latex.replicates_caption": {
        "pt": "{experiment}: réplicas com várias seeds ($n={n}$ seeds).",
        "en": "{experiment}: multi-seed replicates ($n={n}$ seeds).",
    },
    "latex.seeds_requested": {
        "pt": "({finished} de {planned} solicitadas; {detail})",
        "en": "({finished} of {planned} requested; {detail})",
    },
    "latex.replicates_note": {
        "pt": (
            r"$\star$ métrica principal. Seeds: {seeds}. Os intervalos são sobre "
            "a variação entre seeds de uma configuração fixa, não sobre a "
            "distribuição dos dados.{caveat}"
        ),
        "en": (
            r"$\star$ headline metric. Seeds: {seeds}. Intervals are over "
            "seed-to-seed variation of a fixed configuration, not over the data "
            "distribution.{caveat}"
        ),
    },
    "latex.replicates_caution": {
        "pt": (
            r"\textbf{{Atenção:}} com $n<5$ seeds o intervalo $t$ é muito largo e "
            "o bootstrap percentílico, estreito demais; trate ambos como "
            "indicativos e aumente o número de seeds antes de reportar."
        ),
        "en": (
            r"\textbf{{Caution:}} with $n<5$ seeds the $t$ interval is very wide and "
            "the percentile bootstrap too narrow; treat both as indicative and "
            "increase the number of seeds before reporting."
        ),
    },
    "latex.sweep_caption": {
        "pt": (
            "{experiment}: varredura de hiperparâmetros ({mode}), ordenada por "
            "{metric}."
        ),
        "en": "{experiment}: {mode} hyperparameter sweep, ranked by {metric}.",
    },
    "latex.sweep_note": {
        "pt": (
            "{succeeded} de {total} tentativas concluídas com sucesso.{stop_note} "
            "A ordenação com uma única execução por configuração reflete o ruído "
            "de seed e também o hiperparâmetro; confirme a vencedora com réplicas."
        ),
        "en": (
            "{succeeded} of {total} trials succeeded.{stop_note} Ranking over a "
            "single run per configuration reflects seed noise as well as the "
            "hyperparameter; confirm the winner with replicates."
        ),
    },
    "latex.sweep_stopped": {
        "pt": (
            "A varredura foi interrompida após {ran} de {planned} tentativas "
            "planejadas."
        ),
        "en": "The sweep was stopped after {ran} of {planned} planned trials.",
    },
    "latex.sweep_stopped_cut": {
        "pt": (
            "A varredura foi interrompida após {ran} de {planned} tentativas "
            "planejadas ({cut} interrompida(s) antes de terminar)."
        ),
        "en": (
            "The sweep was stopped after {ran} of {planned} planned trials "
            "({cut} stopped before finishing)."
        ),
    },
    "latex.architecture": {"pt": "Arquitetura", "en": "Architecture"},
    "latex.model_comparison_caption": {
        "pt": (
            "{experiment}: comparação de modelos em uma única seed, ordenada por "
            "{metric}."
        ),
        "en": "{experiment}: model comparison on a single seed, ranked by {metric}.",
    },
    "latex.model_comparison_note": {
        "pt": (
            "{succeeded} de {total} arquiteturas concluídas com sucesso."
            "{stop_note} Cada arquitetura treinou uma vez, na mesma seed: a "
            "ordenação reflete o ruído dessa seed e também a arquitetura, e uma "
            "seed não dá intervalo nem teste. Confirme a ordem com uma comparação "
            "replicada."
        ),
        "en": (
            "{succeeded} of {total} architectures succeeded.{stop_note} Each "
            "architecture trained once, on the same seed: the ranking reflects "
            "that seed's noise as well as the architecture, and one seed gives no "
            "interval or test. Confirm the order with a replicated comparison."
        ),
    },
    "latex.model_comparison_stopped": {
        "pt": (
            "A comparação foi interrompida após {ran} de {planned} arquiteturas "
            "planejadas."
        ),
        "en": (
            "The comparison was stopped after {ran} of {planned} planned architectures."
        ),
    },
    "latex.model_comparison_stopped_cut": {
        "pt": (
            "A comparação foi interrompida após {ran} de {planned} arquiteturas "
            "planejadas ({cut} interrompida(s) antes de terminar)."
        ),
        "en": (
            "The comparison was stopped after {ran} of {planned} planned "
            "architectures ({cut} stopped before finishing)."
        ),
    },
    # The caption ends with the sentence of the rule that picked each fold's
    # epoch (cross_validation.select_on, ADR-242).
    "latex.cv_caption": {
        "pt": "{experiment}: validação cruzada com {n_folds} folds.",
        "en": "{experiment}: {n_folds}-fold cross-validation.",
    },
    "latex.cv_caption_partial": {
        "pt": (
            "{experiment}: validação cruzada com {n_folds} folds, {finished} de "
            "{n_folds} folds concluídos ({detail})."
        ),
        "en": (
            "{experiment}: {n_folds}-fold cross-validation, {finished} of "
            "{n_folds} folds finished ({detail})."
        ),
    },
    "latex.cv_selection_best": {
        "pt": (
            "A época de cada fold é escolhida no próprio fold de validação, que "
            "também a avalia: estimativa otimista, sem divisão aninhada."
        ),
        "en": (
            "Each fold's epoch is selected on its own fold's validation split, "
            "which also scores it: an optimistic estimate, with no nested split."
        ),
    },
    "latex.cv_selection_last": {
        "pt": (
            "Cada fold é avaliado na última época treinada, sem escolher a época "
            "no próprio fold de validação."
        ),
        "en": (
            "Each fold is scored at its last trained epoch, with no epoch "
            "selected on its own fold's validation split."
        ),
    },
    "latex.cv_mean_sd": {
        "pt": r"\textbf{{Média $\pm$ DP ($n-1$)}}",
        "en": r"\textbf{{Mean $\pm$ SD ($n-1$)}}",
    },
    "latex.comparison_caption": {
        "pt": "{experiment}: comparação pareada nas seeds compartilhadas.",
        "en": "{experiment}: paired comparison over shared seeds.",
    },
    "latex.comparison_ci": {
        "pt": r"IC 95\% da diferença: {methods}.",
        "en": r"95\% CI of the difference: {methods}.",
    },
    "latex.ci_method_t": {
        "pt": r"$t$ de Student da média (dual do teste $t$ pareado)",
        "en": r"Student $t$ of the mean (dual of the paired $t$ test)",
    },
    "latex.ci_method_hodges_lehmann": {
        "pt": (
            "Hodges-Lehmann sobre as médias de Walsh com valor crítico exato "
            "(dual do teste de Wilcoxon, cobre a pseudomediana e não a média, "
            "--- com menos de 6 pares)"
        ),
        "en": (
            "Hodges-Lehmann over the Walsh averages with the exact critical "
            "value (dual of the Wilcoxon test, brackets the pseudo-median rather "
            "than the mean, --- below 6 pairs)"
        ),
    },
    "latex.ci_method_bootstrap": {
        "pt": (
            "bootstrap percentil (relatório anterior à ADR-187, subcobre com "
            "poucas seeds)"
        ),
        "en": (
            "percentile bootstrap (report predating ADR-187, under-covers with "
            "few seeds)"
        ),
    },
    "latex.comparison_note": {
        "pt": (
            r"$^{{*}}$ significativo a $\alpha={alpha}$ após a correção de "
            "Holm-Bonferroni na família de comparações. As diferenças são A menos "
            "B nas seeds em que as duas configurações foram executadas.{power_note}"
        ),
        "en": (
            r"$^{{*}}$ significant at $\alpha={alpha}$ after Holm-Bonferroni "
            "correction across the family. Differences are A minus B on the "
            "seeds both configurations ran.{power_note}"
        ),
    },
    "latex.comparison_non_finite": {
        "pt": (
            r"\textbf{{Seeds excluídas:}} uma métrica não finita (NaN ou "
            "infinito) tirou estas seeds dos testes e do ranking da variante "
            "({excluded})."
        ),
        "en": (
            r"\textbf{{Seeds excluded:}} a non-finite metric (NaN or "
            "infinity) left these seeds out of the variant's tests and "
            "ranking ({excluded})."
        ),
    },
    "latex.comparison_underpowered": {
        "pt": (
            r"\textbf{{Poder insuficiente:}} com tão poucas seeds o teste de "
            r"postos não consegue retornar $p<{floor:.4f}$, então nenhuma "
            r"diferença poderia atingir $\alpha={alpha}$, qualquer que fosse o "
            "seu tamanho. Adicione seeds antes de interpretar um resultado não "
            "significativo."
        ),
        "en": (
            r"\textbf{{Underpowered:}} with this many seeds the rank test cannot "
            r"return $p<{floor:.4f}$, so no difference could reach "
            r"$\alpha={alpha}$ regardless of its size. Add seeds before "
            "interpreting a non-significant result."
        ),
    },
    # ── Markdown model card (gui/api/routes.py) ──────────────────────────────
    # The card is an artifact, but the route that serves it always runs under
    # the page language, so a Portuguese page gets a Portuguese card.
    "card.run_id": {"pt": "ID da execução", "en": "Run ID"},
    "card.timestamp": {"pt": "Data e hora", "en": "Timestamp"},
    "card.status": {"pt": "Situação", "en": "Status"},
    "card.status_completed": {"pt": "concluída", "en": "completed"},
    "card.status_failed": {"pt": "falhou", "en": "failed"},
    "card.status_running": {"pt": "em andamento", "en": "running"},
    "card.status_stopped": {"pt": "interrompida", "en": "stopped"},
    "card.stopped": {"pt": "Interrompida", "en": "Stopped"},
    "card.yes": {"pt": "sim", "en": "yes"},
    "card.device_used": {"pt": "Dispositivo usado", "en": "Device used"},
    "card.run_dir": {"pt": "Diretório da execução", "en": "Run directory"},
    "card.checkpoint": {"pt": "Arquivo do checkpoint", "en": "Checkpoint"},
    "card.configuration": {"pt": "Configuração", "en": "Configuration"},
    "card.architecture": {"pt": "Arquitetura", "en": "Architecture"},
    "card.pretrained": {"pt": "Pré-treinado", "en": "Pretrained"},
    "card.task": {"pt": "Tarefa", "en": "Task"},
    "card.optimizer": {"pt": "Otimizador", "en": "Optimizer"},
    "card.learning_rate": {"pt": "Taxa de aprendizado", "en": "Learning rate"},
    "card.batch_size": {"pt": "Tamanho do batch", "en": "Batch size"},
    "card.epochs_max": {"pt": "Épocas (máx.)", "en": "Epochs (max)"},
    "card.mixed_precision": {"pt": "Precisão mista", "en": "Mixed precision"},
    "card.enabled": {"pt": "ativada", "en": "enabled"},
    "card.preprocessing": {
        "pt": "Pipeline de pré-processamento",
        "en": "Preprocessing pipeline",
    },
    "card.preprocessing_intro": {
        "pt": (
            "Aplicadas a cada imagem carregada, antes do data augmentation, nesta "
            "ordem:"
        ),
        "en": "Applied to every loaded image before augmentation, in this order:",
    },
    "card.augmentation": {
        "pt": "Data augmentation / Normalização",
        "en": "Augmentation / Normalization",
    },
    "card.field": {"pt": "Campo", "en": "Field"},
    "card.value": {"pt": "Valor", "en": "Value"},
    "card.final_metrics": {"pt": "Métricas finais", "en": "Final metrics"},
    "card.metric": {"pt": "Métrica", "en": "Metric"},
    "card.ci_bootstrap": {"pt": "IC 95% (bootstrap)", "en": "95% CI (bootstrap)"},
    "card.bootstrap_note": {
        "pt": (
            "Os intervalos são bootstrap percentílico sobre as {n_samples} imagens "
            "de teste ({n_resamples} reamostragens): quantificam o ruído amostral "
            "do conjunto de teste para este modelo fixo, não a variância entre "
            "execuções. Para esta última, treine réplicas com várias seeds."
        ),
        "en": (
            "Intervals are percentile bootstrap over the {n_samples} test images "
            "({n_resamples} resamples): they quantify test-split sampling noise "
            "for this fixed model, not run-to-run variance. For the latter, train "
            "replicates under several seeds."
        ),
    },
    "card.none_recorded": {"pt": "_(nenhuma registrada)_", "en": "_(none recorded)_"},
    "card.history": {
        "pt": "Histórico de treino ({n} época(s))",
        "en": "Training history ({n} epoch(s))",
    },
    "card.epoch": {"pt": "Época", "en": "Epoch"},
    "card.plots": {"pt": "Gráficos", "en": "Plots"},
    "card.tests": {
        "pt": "Testes em conjuntos de dados adicionais ({n})",
        "en": "Test runs on additional datasets ({n})",
    },
    "card.test_base_dir": {"pt": "diretório-base", "en": "base_dir"},
    "card.test_timestamp": {"pt": "data e hora", "en": "timestamp"},
    "card.test_before_resume": {
        "pt": (
            "Teste anterior à retomada do treino: o checkpoint pode ter mudado depois."
        ),
        "en": (
            "Test recorded before the training was continued: the checkpoint may "
            "have changed since."
        ),
    },
    "card.stopped_folds": {
        "pt": "{ok} de {n} folds concluídos",
        "en": "{ok} of {n} folds finished",
    },
    "card.stopped_bank_built": {
        "pt": "banco de memória construído, pontuação não realizada",
        "en": "memory bank built, scoring skipped",
    },
    "card.stopped_before_bank": {
        "pt": "antes de o banco de memória ser construído",
        "en": "before the memory bank was built",
    },
    "card.stopped_epochs": {
        "pt": "{done} de {planned} épocas",
        "en": "{done} of {planned} epochs",
    },
    # ── Evidence report of a replicate group (gui/api/group_evidence.py) ─────
    # An artifact like the card, served under the page language.
    "evidence.title": {
        "pt": "{name}: relatório de evidência",
        "en": "{name}: evidence report",
    },
    "evidence.intro": {
        "pt": (
            "Réplicas da mesma configuração treinadas com seeds diferentes. As "
            "estatísticas são as que o grupo registrou no run.json; este "
            "relatório não as recalcula."
        ),
        "en": (
            "Replicates of one configuration trained under different seeds. The "
            "statistics are the ones the group recorded in its run.json; this "
            "report does not recompute them."
        ),
    },
    "evidence.not_replicates": {
        "pt": (
            "A execução '{run_id}' não é um grupo de réplicas: o relatório de "
            "evidência só existe para réplicas de seeds."
        ),
        "en": (
            "Run '{run_id}' is not a replicate group: the evidence report exists "
            "only for seed replicates."
        ),
    },
    "evidence.group_id": {"pt": "ID do grupo", "en": "Group ID"},
    "evidence.headline": {"pt": "Métrica principal", "en": "Headline metric"},
    "evidence.source": {"pt": "Relatório de origem", "en": "Source report"},
    "evidence.seeds": {"pt": "Seeds e réplicas", "en": "Seeds and replicates"},
    "evidence.seeds_requested": {
        "pt": "Seeds pedidas ({n})",
        "en": "Seeds requested ({n})",
    },
    "evidence.seeds_used": {
        "pt": "Seeds usadas nas estatísticas ({n})",
        "en": "Seeds used in the statistics ({n})",
    },
    "evidence.seed_not_finished": {
        "pt": "Seed {seed}: {status}, fora das estatísticas.",
        "en": "Seed {seed}: {status}, outside the statistics.",
    },
    "evidence.metrics": {"pt": "Métricas entre seeds", "en": "Metrics across seeds"},
    "evidence.col_mean_ci": {"pt": "Média ± IC 95% (t)", "en": "Mean ± 95% CI (t)"},
    "evidence.col_ci_t": {"pt": "IC 95% (t)", "en": "95% CI (t)"},
    "evidence.col_std": {"pt": "Desvio padrão (n−1)", "en": "Std (n−1)"},
    "evidence.clipped_note": {
        "pt": (
            "† Intervalo t cortado ao domínio da métrica; como ficou assimétrico, "
            "a média aparece sem ±."
        ),
        "en": (
            "† t interval cut to the metric's domain; it is asymmetric, so the "
            "mean is shown without ±."
        ),
    },
    "evidence.single_seed_note": {
        "pt": "Com uma seed só não há dispersão nem intervalo.",
        "en": "A single seed has no spread and no interval.",
    },
    "evidence.non_finite_note": {
        "pt": "{metric}: {n} seed(s) relataram NaN ou infinito e ficaram fora.",
        "en": "{metric}: {n} seed(s) reported NaN or infinity and were left out.",
    },
    "evidence.power": {"pt": "Poder estatístico", "en": "Statistical power"},
    "evidence.power_floor": {
        "pt": (
            "Com {n} seed(s), uma comparação pareada com outra configuração nas "
            "mesmas seeds, pelo teste de postos de Wilcoxon, não retorna p menor "
            "que {floor:.4f}. O teste t pareado não tem esse piso, mas só é "
            "escolhido com pares suficientes cujas diferenças passam no "
            "Shapiro-Wilk."
        ),
        "en": (
            "With {n} seed(s), a paired comparison against another configuration "
            "over the same seeds, by the Wilcoxon signed-rank test, cannot return "
            "p below {floor:.4f}. The paired t test has no such floor, but it is "
            "chosen only with enough pairs whose differences pass Shapiro-Wilk."
        ),
    },
    "evidence.power_blocked": {
        "pt": (
            "O piso {floor:.4f} fica acima de 0,05: com estas seeds nenhuma "
            "diferença chega a 5% pelo teste de postos, qualquer que seja o "
            "tamanho dela. Adicione seeds antes de comparar."
        ),
        "en": (
            "The floor {floor:.4f} is above 0.05: with these seeds no difference "
            "can reach 5% by the rank test, whatever its size. Add seeds before "
            "comparing."
        ),
    },
    "evidence.dataset": {"pt": "Conjunto de dados", "en": "Dataset"},
    "evidence.col_fingerprint": {"pt": "Impressão digital", "en": "Fingerprint"},
    "evidence.col_method": {"pt": "Método", "en": "Method"},
    "evidence.col_files": {"pt": "Arquivos", "en": "Files"},
    "evidence.not_read": {"pt": "run.json não lido", "en": "run.json not read"},
    "evidence.no_fingerprint": {"pt": "não registrada", "en": "not recorded"},
    "evidence.dataset_none": {
        "pt": "Nenhuma seed terminou: não há dataset a comparar.",
        "en": "No seed finished: there is no dataset to compare.",
    },
    "evidence.dataset_same": {
        "pt": (
            "**Mesmo dataset nas {n} réplicas:** mesmo método e mesma impressão "
            "digital."
        ),
        "en": "**Same dataset in all {n} replicates:** same method and fingerprint.",
    },
    "evidence.dataset_differs": {
        "pt": (
            "**O dataset difere entre réplicas:** a impressão digital das seeds "
            "{seeds} não bate com a da seed {first}."
        ),
        "en": (
            "**The dataset differs between replicates:** the fingerprint of seeds "
            "{seeds} does not match seed {first}'s."
        ),
    },
    "evidence.dataset_unverifiable": {
        "pt": "**Não dá para afirmar que o dataset é o mesmo:** {reason}.",
        "en": "**Whether the dataset is the same cannot be checked:** {reason}.",
    },
    "evidence.reason_unread": {
        "pt": "run.json ilegível nas seeds {seeds}",
        "en": "run.json unreadable for seeds {seeds}",
    },
    "evidence.reason_missing": {
        "pt": "sem impressão digital nas seeds {seeds}",
        "en": "no fingerprint for seeds {seeds}",
    },
    "evidence.reason_method": {
        "pt": "método ou versão de codificação diferente nas seeds {seeds}",
        "en": "a different method or encoding version for seeds {seeds}",
    },
    "evidence.environment": {"pt": "Ambiente", "en": "Environment"},
    "evidence.env_same": {
        "pt": "Idêntico nas {n} réplicas.",
        "en": "Identical across the {n} replicates.",
    },
    "evidence.env_differs": {
        "pt": "Difere entre réplicas em: {keys}.",
        "en": "Differs between replicates in: {keys}.",
    },
    "evidence.env_missing": {
        "pt": "Sem ambiente registrado nas seeds {seeds}.",
        "en": "No environment recorded for seeds {seeds}.",
    },
    "evidence.env_from_group": {
        "pt": (
            "Nenhum run.json de réplica pôde ser lido; o ambiente abaixo é o que "
            "o grupo copiou de uma delas."
        ),
        "en": (
            "No replicate's run.json could be read; the environment below is the "
            "one the group copied from one of them."
        ),
    },
    "evidence.limits": {
        "pt": "Limites: o que não foi medido",
        "en": "Limits: what was not measured",
    },
    "evidence.limit_scope": {
        "pt": (
            "A variação é entre seeds de uma configuração num dataset. Outra "
            "amostra dos dados, outra divisão ou outros hiperparâmetros não "
            "entram nela."
        ),
        "en": (
            "The variation is between seeds of one configuration on one dataset. "
            "Another sample of the data, another split or other hyperparameters "
            "are not part of it."
        ),
    },
    "evidence.limit_no_comparison": {
        "pt": (
            "Nada foi comparado: o intervalo descreve só esta configuração. Dizer "
            "que ela supera outra exige uma comparação pareada nas mesmas seeds "
            "(comparação replicada)."
        ),
        "en": (
            "Nothing was compared: the interval describes this configuration "
            "alone. Saying it beats another takes a paired comparison over the "
            "same seeds (replicated comparison)."
        ),
    },
    "evidence.limit_t_assumption": {
        "pt": (
            "O intervalo t supõe que a média das seeds tem distribuição normal, o "
            "que poucas seeds não mostram; onde ele e o bootstrap divergem, essa "
            "divergência é o achado."
        ),
        "en": (
            "The t interval assumes the mean over seeds is normally distributed, "
            "which a few seeds cannot show; where it and the bootstrap disagree, "
            "that disagreement is the finding."
        ),
    },
    "evidence.limit_test_noise": {
        "pt": (
            "O ruído amostral do conjunto de teste de cada modelo não está nestes "
            "intervalos; o cartão de cada execução o mostra quando foi registrado."
        ),
        "en": (
            "Each model's test-split sampling noise is not in these intervals; "
            "each run's card shows it when it was recorded."
        ),
    },
    "evidence.limit_no_interval": {
        "pt": "Com menos de duas seeds concluídas não há intervalo algum.",
        "en": "With fewer than two finished seeds there is no interval at all.",
    },
    "evidence.limit_unfinished": {
        "pt": "{k} de {n} seeds pedidas não terminaram e estão fora das estatísticas.",
        "en": "{k} of {n} requested seeds did not finish and are outside the statistics.",
    },
    "evidence.limit_stopped": {
        "pt": "O grupo foi interrompido antes de treinar todas as seeds.",
        "en": "The group was stopped before every seed trained.",
    },
    "evidence.limit_manifest": {
        "pt": (
            "A impressão digital do dataset (método manifest) cobre caminhos e "
            "tamanhos: uma edição que mantém o tamanho do arquivo não é detectada."
        ),
        "en": (
            "The dataset fingerprint (manifest method) covers paths and sizes: an "
            "edit that keeps a file's size is not detected."
        ),
    },
    # ── unexpected failures and request validation (gui/api/error_messages.py,
    # ADR-191). The English of ``validation.*`` mirrors Pydantic's own text,
    # which an English page keeps; the placeholders are the names of its ctx.
    "errors.unexpected": {
        "pt": "Algo deu errado no servidor. Detalhe técnico: {error}",
        "en": "Something went wrong on the server. Technical detail: {error}",
    },
    "validation.missing": {
        "pt": "Campo obrigatório",
        "en": "Field required",
    },
    "validation.extra_forbidden": {
        "pt": "Campo não permitido",
        "en": "Extra inputs are not permitted",
    },
    "validation.greater_than": {
        "pt": "Deve ser maior que {gt}",
        "en": "Input should be greater than {gt}",
    },
    "validation.greater_than_equal": {
        "pt": "Deve ser maior ou igual a {ge}",
        "en": "Input should be greater than or equal to {ge}",
    },
    "validation.less_than": {
        "pt": "Deve ser menor que {lt}",
        "en": "Input should be less than {lt}",
    },
    "validation.less_than_equal": {
        "pt": "Deve ser menor ou igual a {le}",
        "en": "Input should be less than or equal to {le}",
    },
    "validation.string_too_short": {
        "pt": "Deve ter pelo menos {min_length} caractere(s)",
        "en": "String should have at least {min_length} character(s)",
    },
    "validation.string_too_long": {
        "pt": "Deve ter no máximo {max_length} caractere(s)",
        "en": "String should have at most {max_length} character(s)",
    },
    "validation.too_short": {
        "pt": "Deve ter pelo menos {min_length} item(ns)",
        "en": "Value should have at least {min_length} item(s)",
    },
    "validation.too_long": {
        "pt": "Deve ter no máximo {max_length} item(ns)",
        "en": "Value should have at most {max_length} item(s)",
    },
    "validation.int_parsing": {
        "pt": "Deve ser um número inteiro",
        "en": "Input should be a valid integer",
    },
    "validation.float_parsing": {
        "pt": "Deve ser um número",
        "en": "Input should be a valid number",
    },
    "validation.bool_parsing": {
        "pt": "Deve ser verdadeiro ou falso",
        "en": "Input should be a valid boolean",
    },
    "validation.literal_error": {
        "pt": "Deve ser um destes valores: {expected}",
        "en": "Input should be {expected}",
    },
}


def message(lang: Lang, key: str, /, **params: object) -> str:
    """The catalog text ``key`` in ``lang`` with ``params`` filled in."""
    return CATALOG[key][lang].format(**params)


def tr(key: str, /, **params: object) -> str:
    """The catalog text ``key`` in the language of the current request."""
    return message(current_lang(), key, **params)


def tr_artifact(key: str, /, **params: object) -> str:
    """The catalog text ``key`` for a file a run saves: English unless a language is bound."""
    return message(bound_lang() or ARTIFACT_DEFAULT_LANG, key, **params)


__all__ = [
    "ARTIFACT_DEFAULT_LANG",
    "CATALOG",
    "DEFAULT_LANG",
    "LANG_ENV",
    "LANG_HEADER",
    "Lang",
    "bound_lang",
    "current_lang",
    "lang_from_env",
    "message",
    "parse_lang",
    "resolve_lang",
    "set_lang",
    "tr",
    "tr_artifact",
    "using_lang",
]
