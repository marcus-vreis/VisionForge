from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
from loguru import logger

from visionforge.blocks.base import ExperimentBlock
from visionforge.core.data import DataModule
from visionforge.core.evaluator import EvalResult, Evaluator, bootstrap_eval_cis
from visionforge.core.metric_ci import MetricCI
from visionforge.core.run_record_file import write_run_record
from visionforge.core.trainer import Trainer, TrainResult, seed_before_building
from visionforge.models.factory import ModelFactory, final_linear
from visionforge.utils.config import ExperimentConfig


class TransferLearningBlock(ExperimentBlock):
    """Feature extraction and fine-tuning experiment block.

    Supports two modes via config.transfer_learning.mode:
    - "feature_extraction": freeze all backbone layers, train only the head.
    - "fine_tuning": optionally freeze layers before unfreeze_from_layer, then
      use a lower LR for backbone params and full LR for the head.
    """

    def setup(self, config: ExperimentConfig) -> None:
        """Validate config and initialise internal state.

        Raises:
            ValueError: if transfer_learning config is absent.
        """
        if config.transfer_learning is None:
            raise ValueError(
                "TransferLearningBlock requires transfer_learning to be set in ExperimentConfig."
            )
        self._config = config
        self._train_result: TrainResult | None = None
        self._eval_result: EvalResult | None = None
        self._metric_cis: dict[str, MetricCI] = {}
        self._frozen_layers: list[str] = []
        self._optimizer: torch.optim.Optimizer | None = None
        # Injected by the GUI layer to stream live epoch progress via SSE.
        self._progress_callback: Callable[[dict[str, Any]], None] | None = None

    def run(self) -> None:
        """Build model, freeze/unfreeze layers, train, and evaluate."""
        seed_before_building(self._config.training)
        model = ModelFactory.create(self._config.model)
        self._apply_freeze(model)
        self._optimizer = self._build_transfer_optimizer(model)

        data = DataModule(self._config)

        # The worker pools have to be stopped even when the run raises: inside
        # `visionforge gui` the traceback keeps `data` alive, so without this the
        # processes outlive the run and each retry stacks more of them.
        try:
            self._train_result = Trainer(self._config).fit(
                model,
                data,
                self._optimizer,
                progress_callback=self._progress_callback,
                cancel_token=self._cancel_token,
                resume_dir=self._resume_dir,
            )

            # Stopped before its first epoch (ADR-111): no checkpoint exists,
            # and the run.json the trainer wrote already says 0 epochs.
            if self._train_result.total_epochs == 0:
                return

            state_dict = torch.load(
                str(self._train_result.model_path),
                map_location="cpu",
                weights_only=True,
            )
            model.load_state_dict(state_dict)  # type: ignore[arg-type]

            self._eval_result = Evaluator(self._config).evaluate(
                model, data.test_loader()
            )
            self._metric_cis = bootstrap_eval_cis(self._eval_result, self._config)

            run_dir = self._train_result.model_path.parent
            self._update_run_json(run_dir)
        finally:
            data.close()

    def report(self) -> dict[str, Any]:
        """Return a summary of the run including transfer-learning metadata."""
        if self._train_result is None and self._eval_result is None:
            return {}

        tl = self._config.transfer_learning
        assert tl is not None

        lr_groups: list[dict[str, Any]] = []
        if self._optimizer is not None:
            for g in self._optimizer.param_groups:
                lr_groups.append({"lr": g["lr"], "n_params": len(g["params"])})

        result: dict[str, Any] = {
            "mode": tl.mode,
            "frozen_layers": self._frozen_layers,
            "lr_groups": lr_groups,
        }

        if self._train_result is not None:
            result["train"] = {
                "best_epoch": self._train_result.best_epoch,
                # inf until an epoch runs, and inf is not JSON (ADR-111).
                "best_val_loss": (
                    self._train_result.best_val_loss
                    if self._train_result.total_epochs
                    else None
                ),
                "total_epochs": self._train_result.total_epochs,
                # True only when the stop cut the training (ADR-111).
                "stopped": self._train_result.stopped,
                "device_used": self._train_result.device_used,
                "run_dir": str(self._train_result.model_path.parent),
            }

        if self._eval_result is not None:
            result["eval"] = {
                "accuracy": self._eval_result.accuracy,
                "f1": self._eval_result.f1,
                "precision": self._eval_result.precision,
                "recall": self._eval_result.recall,
                "auc_roc": self._eval_result.auc_roc,
            }
            if self._metric_cis:
                result["eval"]["confidence_intervals"] = {
                    name: ci.to_dict() for name, ci in self._metric_cis.items()
                }

        return result

    # ── freeze / unfreeze ─────────────────────────────────────────────────────

    def _apply_freeze(self, model: nn.Module) -> None:
        """Freeze backbone parameters according to the configured mode.

        For feature_extraction: freeze everything except the final linear layer
        — the one `replace_final_layer` created for this task's outputs.

        Not "the last named child": on VGG and AlexNet that child is a
        `classifier` block holding *three* Linear layers, so freezing around it
        left 119M and 54M parameters trainable — 89% and 96% of the network,
        under a mode whose whole promise is that the backbone does not move
        (ADR-101). Every architecture here ends in exactly one head Linear, and
        that is the thing to thaw.

        For fine_tuning: if unfreeze_from_layer is set, freeze every layer
        that appears before it in named_children(); everything from that layer
        onward is left trainable. If unfreeze_from_layer is None, all layers
        remain trainable.

        **What "frozen" does not cover: BatchNorm statistics.** `requires_grad`
        stops the optimizer from moving a *parameter*; `running_mean` and
        `running_var` are buffers, updated inside the forward pass, and a frozen
        module in `train()` mode still updates them. Measured on a frozen
        ResNet-18 over five batches: 2 parameters moved (the head's weight and
        bias, as intended) and 60 buffers moved — 20 BatchNorm modules times
        mean, variance and the batch counter. The same model in `eval()` moves
        none of them.

        So the backbone is frozen, not identical: its weights are the pretrained
        ones, and its normalization is recalibrated to this dataset. That is the
        common behaviour and it is usually what you want — the features stay
        put while the statistics stop being ImageNet's. It is documented rather
        than changed because switching frozen modules to `eval()` would silently
        move every result recorded before the change (ADR-105).

        Raises:
            ValueError: if unfreeze_from_layer names a layer that does not exist.
        """
        tl = self._config.transfer_learning
        assert tl is not None

        children = list(model.named_children())

        if tl.mode == "feature_extraction":
            self._freeze_backbone(model, children)
            return
        if tl.mode == "fine_tuning":
            self._freeze_before_layer(model, children, tl.unfreeze_from_layer)

    def _freeze_backbone(
        self, model: nn.Module, children: list[tuple[str, nn.Module]]
    ) -> None:
        """Freeze all parameters except the final linear head."""
        head = final_linear(model)
        if head is None:
            raise ValueError(
                "feature_extraction needs a final Linear layer to train, "
                f"and {type(model).__name__} has none."
            )
        for param in model.parameters():
            param.requires_grad = False
        for param in head.parameters():
            param.requires_grad = True
        for name, _child in children:
            self._frozen_layers.append(name)
        logger.debug(
            "Feature extraction: {} trainable parameters in the head.",
            sum(p.numel() for p in head.parameters()),
        )

    def _freeze_before_layer(
        self,
        model: nn.Module,
        children: list[tuple[str, nn.Module]],
        unfreeze_from_layer: str | None,
    ) -> None:
        """Freeze children before the configured fine-tuning boundary."""
        if unfreeze_from_layer is None:
            # All layers trainable — nothing to freeze.
            for param in model.parameters():
                param.requires_grad = True
            return

        layer_names = [name for name, _ in children]
        if unfreeze_from_layer not in layer_names:
            raise ValueError(
                f"unfreeze_from_layer='{unfreeze_from_layer}' not found in model. "
                f"Available layers: {layer_names}"
            )

        # Freeze layers before unfreeze_from_layer, thaw the rest.
        freeze = True
        for name, child in children:
            if name == unfreeze_from_layer:
                freeze = False
            for param in child.parameters():
                param.requires_grad = not freeze
            if freeze:
                self._frozen_layers.append(name)
                logger.debug("Froze layer: {}", name)

    # ── optimizer construction ────────────────────────────────────────────────

    def _build_transfer_optimizer(self, model: nn.Module) -> torch.optim.Optimizer:
        """Build an optimizer with param groups suited to the transfer mode.

        For feature_extraction: single group containing only trainable (head) params.

        For fine_tuning: two groups — unfrozen backbone params at reduced LR,
        head params at the full learning_rate.

        Returns:
            Configured optimizer instance.
        """
        tl = self._config.transfer_learning
        assert tl is not None

        cfg = self._config.training
        builder: Callable[..., torch.optim.Optimizer] = {
            "adam": torch.optim.Adam,
            "sgd": torch.optim.SGD,
            "adamw": torch.optim.AdamW,
        }[cfg.optimizer]

        if tl.mode == "feature_extraction":
            trainable = [p for p in model.parameters() if p.requires_grad]
            return builder(
                trainable,
                lr=cfg.learning_rate,
                weight_decay=cfg.weight_decay,
            )

        # fine_tuning: the head is the final Linear that replace_final_layer
        # made (ADR-101), not the last named child: on VGG and AlexNet that child
        # is a three-Linear classifier of 119M and 54M parameters. Everything
        # else is backbone, including parameters held directly by the model
        # (ViT's class token belongs to no child).
        head = final_linear(model)
        head_ids = {id(p) for p in head.parameters()} if head is not None else set()
        trainable = [p for p in model.parameters() if p.requires_grad]
        head_params = [p for p in trainable if id(p) in head_ids]
        backbone_params = [p for p in trainable if id(p) not in head_ids]

        backbone_lr = cfg.learning_rate * tl.backbone_lr_multiplier

        param_groups: list[dict[str, Any]] = [
            {
                "params": backbone_params,
                "lr": backbone_lr,
                "weight_decay": cfg.weight_decay,
            },
            {
                "params": head_params,
                "lr": cfg.learning_rate,
                "weight_decay": cfg.weight_decay,
            },
        ]
        return builder(param_groups)

    # ── run.json ──────────────────────────────────────────────────────────────

    def _update_run_json(self, run_dir: Path) -> None:
        """Rewrite run.json to include transfer-learning metadata and eval metrics."""
        run_json_path = run_dir / "run.json"
        if not run_json_path.exists():
            return

        tl = self._config.transfer_learning
        assert tl is not None

        data: dict[str, Any] = json.loads(run_json_path.read_text(encoding="utf-8"))

        data["transfer_learning"] = {
            "mode": tl.mode,
            "frozen_layers": self._frozen_layers,
            "unfreeze_from_layer": tl.unfreeze_from_layer,
            "backbone_lr_multiplier": tl.backbone_lr_multiplier,
        }

        if self._eval_result is not None:
            data["metrics"].update(
                {
                    "test_accuracy": self._eval_result.accuracy,
                    "test_f1": self._eval_result.f1,
                    "test_precision": self._eval_result.precision,
                    "test_recall": self._eval_result.recall,
                    "test_auc_roc": self._eval_result.auc_roc,
                }
            )
        if self._metric_cis:
            data["metric_cis"] = {
                name: ci.to_dict() for name, ci in self._metric_cis.items()
            }

        write_run_record(run_json_path, data)


__all__ = ["TransferLearningBlock"]
