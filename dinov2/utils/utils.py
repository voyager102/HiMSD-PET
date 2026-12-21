__credits__ = (
    "This file was modified for HiMSD-PET. "
    "DINOv2 portions: Copyright (c) Meta Platforms, Inc. and affiliates. "
    "Apache License, Version 2.0. See THIRD_PARTY_NOTICES.txt."
)

import random

import numpy as np
import torch
from torch import nn


def fix_random_seeds(seed=31):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)


class CosineScheduler:
    def __init__(
        self,
        base_value,
        final_value,
        total_iters,
        warmup_iters=0,
        start_warmup_value=0,
        freeze_iters=0,
    ):
        self.final_value = float(final_value)
        self.total_iters = int(total_iters)
        warmup_iters = int(warmup_iters)
        freeze_iters = int(freeze_iters)
        if self.total_iters <= 0:
            raise ValueError("A scheduler requires at least one iteration.")
        if warmup_iters < 0 or freeze_iters < 0:
            raise ValueError("Scheduler warmup and freeze lengths cannot be negative.")
        if warmup_iters + freeze_iters > self.total_iters:
            raise ValueError("Scheduler warmup and freeze lengths exceed total_iters.")

        freeze_schedule = np.zeros(freeze_iters)
        warmup_schedule = np.linspace(
            start_warmup_value, base_value, warmup_iters, endpoint=False
        )
        cosine_iterations = self.total_iters - warmup_iters - freeze_iters
        if cosine_iterations > 0:
            iteration = np.arange(cosine_iterations)
            denominator = max(cosine_iterations - 1, 1)
            cosine_schedule = final_value + 0.5 * (base_value - final_value) * (
                1 + np.cos(np.pi * iteration / denominator)
            )
        else:
            cosine_schedule = np.empty(0)
        self.schedule = np.concatenate(
            (freeze_schedule, warmup_schedule, cosine_schedule)
        )

    def __getitem__(self, iteration):
        if iteration >= self.total_iters:
            return self.final_value
        return self.schedule[iteration]


def has_batchnorms(model):
    batch_norm_types = (
        nn.BatchNorm1d,
        nn.BatchNorm2d,
        nn.BatchNorm3d,
        nn.SyncBatchNorm,
    )
    return any(isinstance(module, batch_norm_types) for module in model.modules())
