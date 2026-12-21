__credits__ = (
    "This file was modified for HiMSD-PET. "
    "DINOv2 portions: Copyright (c) Meta Platforms, Inc. and affiliates. "
    "Apache License, Version 2.0. See THIRD_PARTY_NOTICES.txt."
)

from functools import partial

import torch
from torch.distributed.fsdp import (
    FullyShardedDataParallel as FSDP,
    MixedPrecision,
    ShardingStrategy,
)
from torch.distributed.fsdp._runtime_utils import _reshard
from torch.distributed.fsdp.sharded_grad_scaler import ShardedGradScaler
from torch.distributed.fsdp.wrap import ModuleWrapPolicy

import dinov2.distributed as distributed


def get_fsdp_wrapper(model_cfg, modules_to_wrap=None):
    sharding_strategies = {
        "NO_SHARD": ShardingStrategy.NO_SHARD,
        "SHARD_GRAD_OP": ShardingStrategy.SHARD_GRAD_OP,
        "FULL_SHARD": ShardingStrategy.FULL_SHARD,
    }
    dtypes = {
        "fp32": torch.float32,
        "fp16": torch.float16,
        "bf16": torch.bfloat16,
    }
    precision = MixedPrecision(
        param_dtype=dtypes[model_cfg.mixed_precision.param_dtype],
        reduce_dtype=dtypes[model_cfg.mixed_precision.reduce_dtype],
        buffer_dtype=dtypes[model_cfg.mixed_precision.buffer_dtype],
    )
    return partial(
        FSDP,
        sharding_strategy=sharding_strategies[model_cfg.sharding_strategy],
        mixed_precision=precision,
        device_id=distributed.get_local_rank(),
        sync_module_states=True,
        use_orig_params=True,
        auto_wrap_policy=ModuleWrapPolicy(modules_to_wrap or set()),
    )


def is_fsdp(module):
    return isinstance(module, FSDP)


def is_sharded_fsdp(module):
    return is_fsdp(module) and module.sharding_strategy is not ShardingStrategy.NO_SHARD


def free_if_fsdp(module):
    if is_sharded_fsdp(module):
        handles = module._handles
        _reshard(module, handles, [True for _ in handles])


def get_fsdp_modules(module):
    return FSDP.fsdp_modules(module)


def reshard_fsdp_model(module):
    for fsdp_module in get_fsdp_modules(module):
        free_if_fsdp(fsdp_module)
