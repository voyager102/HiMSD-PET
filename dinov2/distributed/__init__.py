__credits__ = (
    "This file was modified for HiMSD-PET. "
    "DINOv2 portions: Copyright (c) Meta Platforms, Inc. and affiliates. "
    "Apache License, Version 2.0. See THIRD_PARTY_NOTICES.txt."
)

import os
import socket
from datetime import timedelta

import torch
import torch.distributed as dist


_LOCAL_RANK = -1
_LOCAL_WORLD_SIZE = -1


def is_enabled():
    return dist.is_available() and dist.is_initialized()


def get_global_size():
    return dist.get_world_size() if is_enabled() else 1


def get_global_rank():
    return dist.get_rank() if is_enabled() else 0


def get_local_rank():
    if not is_enabled():
        return 0
    if _LOCAL_RANK >= 0:
        return _LOCAL_RANK
    return int(os.environ.get("LOCAL_RANK", 0))


def get_local_size():
    if not is_enabled():
        return 1
    if _LOCAL_WORLD_SIZE >= 0:
        return _LOCAL_WORLD_SIZE
    return int(os.environ.get("LOCAL_WORLD_SIZE", get_global_size()))


def is_main_process():
    return get_global_rank() == 0


def _available_port():
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as server:
        server.bind(("", 0))
        return server.getsockname()[1]


def _environment():
    required = ("MASTER_ADDR", "MASTER_PORT", "RANK", "WORLD_SIZE")
    present = [key for key in required if key in os.environ]
    if present and len(present) != len(required):
        raise RuntimeError(f"Partially configured distributed environment: {present}")

    if not present:
        if torch.cuda.device_count() == 0:
            raise RuntimeError("HiMSD-PET pretraining requires at least one CUDA device.")
        return {
            "MASTER_ADDR": "127.0.0.1",
            "MASTER_PORT": str(_available_port()),
            "RANK": "0",
            "WORLD_SIZE": "1",
            "LOCAL_RANK": "0",
            "LOCAL_WORLD_SIZE": "1",
        }

    world_size = int(os.environ["WORLD_SIZE"])
    rank = int(os.environ["RANK"])
    device_count = torch.cuda.device_count()
    local_rank = int(os.environ.get("LOCAL_RANK", rank % max(device_count, 1)))
    local_world_size = int(
        os.environ.get("LOCAL_WORLD_SIZE", min(world_size, max(device_count, 1)))
    )
    return {
        "MASTER_ADDR": os.environ["MASTER_ADDR"],
        "MASTER_PORT": os.environ["MASTER_PORT"],
        "RANK": str(rank),
        "WORLD_SIZE": str(world_size),
        "LOCAL_RANK": str(local_rank),
        "LOCAL_WORLD_SIZE": str(local_world_size),
    }


def enable(*, overwrite=False):
    global _LOCAL_RANK, _LOCAL_WORLD_SIZE
    if is_enabled():
        return
    environment = _environment()
    if not overwrite:
        for key, value in environment.items():
            if key in os.environ and os.environ[key] != value:
                raise RuntimeError(f"Distributed environment mismatch for {key}.")
    os.environ.update(environment)
    _LOCAL_RANK = int(environment["LOCAL_RANK"])
    _LOCAL_WORLD_SIZE = int(environment["LOCAL_WORLD_SIZE"])
    torch.cuda.set_device(_LOCAL_RANK)
    dist.init_process_group(backend="nccl", timeout=timedelta(seconds=5400))
    dist.barrier()
