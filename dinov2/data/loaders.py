__credits__ = (
    "This file was modified for HiMSD-PET. "
    "DINOv2 portions: Copyright (c) Meta Platforms, Inc. and affiliates. "
    "Apache License, Version 2.0. See THIRD_PARTY_NOTICES.txt."
)

import json
from enum import Enum
from typing import Any, Callable, List, Optional, TypeVar

import torch
from monai.data import CacheNTransDataset
from torch.utils.data import Sampler

from .samplers import ShardedInfiniteSampler


class SamplerType(Enum):
    SHARDED_INFINITE = 0


def make_dataset_3d(
    *,
    dataset_path: str,
    cache_path: str,
    data_min_axis_size: int,
    transform: Optional[Callable] = None,
    cache_n_trans: int = 5,
):
    with open(dataset_path, "r", encoding="utf-8") as stream:
        datalist = json.load(stream)
    if not isinstance(datalist, list):
        raise ValueError("The pretraining datalist must be a JSON list.")

    required_fields = {"image", "atlas", "shape", "spacing"}
    for index, sample in enumerate(datalist):
        missing = required_fields.difference(sample)
        if missing:
            raise ValueError(f"Pretraining sample {index} is missing fields: {sorted(missing)}")
        if len(sample["shape"]) < 3:
            raise ValueError(f"Pretraining sample {index} has an invalid shape field.")

    datalist = [
        sample for sample in datalist if min(sample["shape"][:3]) > int(data_min_axis_size)
    ]
    if not datalist:
        raise ValueError("No pretraining samples remain after the minimum-axis-size filter.")

    return CacheNTransDataset(
        datalist,
        transform=transform,
        cache_n_trans=cache_n_trans,
        cache_dir=cache_path,
    )


def _make_sampler(dataset, sampler_type, shuffle, seed, advance) -> Sampler:
    if sampler_type is not SamplerType.SHARDED_INFINITE:
        raise ValueError("Only the sharded infinite pretraining sampler is supported.")
    return ShardedInfiniteSampler(
        sample_count=len(dataset),
        shuffle=shuffle,
        seed=seed,
        advance=advance,
    )


T = TypeVar("T")


def make_data_loader(
    *,
    dataset,
    batch_size: int,
    num_workers: int,
    shuffle: bool = True,
    seed: int = 0,
    sampler_type: SamplerType = SamplerType.SHARDED_INFINITE,
    sampler_advance: int = 0,
    drop_last: bool = True,
    persistent_workers: bool = False,
    collate_fn: Optional[Callable[[List[T]], Any]] = None,
):
    sampler = _make_sampler(dataset, sampler_type, shuffle, seed, sampler_advance)
    return torch.utils.data.DataLoader(
        dataset,
        sampler=sampler,
        batch_size=batch_size,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=drop_last,
        persistent_workers=bool(persistent_workers and num_workers > 0),
        collate_fn=collate_fn,
    )
