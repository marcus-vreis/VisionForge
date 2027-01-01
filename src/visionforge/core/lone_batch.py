"""The last training batch of a single image, for models that cannot train on it.

BatchNorm needs more than one value per channel in train mode. After a global
pooling (the ASPP of DeepLabV3, the last stage of a ResNet on a 32 px image) a
batch of one image has exactly one, so a training set with one image over its
batches failed in the first epoch. Most models take a batch of one, and dropping
it for them would change the numbers of runs that are right today: the model is
asked, and only one that refuses loses that batch (ADR-050).
"""

from __future__ import annotations

import copy
from itertools import chain
from typing import Any

import torch
import torch.nn as nn
from torch.utils.data import BatchSampler

from visionforge.core.resume import capture_rng_state, restore_rng_state
from visionforge.core.training_health import HealthWarning
from visionforge.utils.messages import tr


def _trains_on(probe: nn.Module, loader: Any, sample: Any, size: int) -> bool:
    """Whether ``probe`` takes a batch of ``size`` copies of ``sample`` in train mode."""
    inputs = loader.collate_fn([sample] * size)[0]
    try:
        with torch.no_grad():
            probe(inputs)
    except Exception:
        return False
    return True


def _refuses_one_image(model: nn.Module, loader: Any) -> bool:
    """Whether ``model`` fails on one image and not on two.

    Asked of a copy on the CPU, with the random state put back: the weights, the
    BatchNorm statistics and the shuffle of the training that follows are the
    ones it would have had. A model that cannot be copied, or that fails on two
    images as well, gets no answer here and trains, or fails, as before.
    """
    state = capture_rng_state()
    try:
        core = model.module if isinstance(model, nn.DataParallel) else model
        probe = copy.deepcopy(core).cpu().train()
        sample = loader.dataset[0]
        return not _trains_on(probe, loader, sample, 1) and _trains_on(
            probe, loader, sample, 2
        )
    except Exception:
        return False
    finally:
        restore_rng_state(state)


def _batch_size_without_a_lone_image(n_images: int, batch_size: int) -> int:
    """The nearest batch size, smaller first, that leaves no batch of one image."""
    nearest = chain(range(batch_size - 1, 1, -1), range(batch_size + 1, n_images + 1))
    return next(size for size in nearest if n_images % size != 1)


def settle_lone_batch(model: nn.Module, loader: Any) -> HealthWarning | None:
    """Drop the one-image batch of ``loader`` if ``model`` cannot train on it.

    Returns the warning for ``run.json`` when it was dropped, None when the
    training keeps every batch. Raises ``ValueError`` when nothing would be left:
    a batch size of one, or a single training image.
    """
    sampler: Any = getattr(loader, "batch_sampler", None)
    known = type(sampler) is BatchSampler  # a subclass may not read drop_last
    if not known or sampler.drop_last:
        return None
    n_images, batch_size = len(sampler.sampler), int(sampler.batch_size)
    if n_images == 0 or (batch_size > 1 and n_images % batch_size != 1):
        return None
    if not _refuses_one_image(model, loader):
        return None
    if n_images == 1:
        raise ValueError(tr("lone_batch.one_image"))
    if batch_size == 1:
        raise ValueError(tr("lone_batch.batch_size_one"))
    # Read by the sampler each epoch: same order, same other batches.
    sampler.drop_last = True
    return HealthWarning(
        code="lone_batch_dropped",
        message=tr(
            "health.lone_batch_dropped",
            n=n_images,
            batch_size=batch_size,
            suggested=_batch_size_without_a_lone_image(n_images, batch_size),
        ),
    )


__all__ = ["settle_lone_batch"]
