import itertools

import torch
from torch.utils.data import Sampler

import dinov2.distributed as distributed


class ShardedInfiniteSampler(Sampler):
    def __init__(self, *, sample_count, shuffle=False, seed=0, advance=0):
        self.sample_count = int(sample_count)
        self.shuffle = bool(shuffle)
        self.seed = int(seed)
        self.advance = int(advance)
        self.rank = distributed.get_global_rank()
        self.world_size = distributed.get_global_size()
        if self.sample_count < self.world_size:
            raise ValueError("The dataset must contain at least one sample per distributed rank.")

    def _iterator(self):
        generator = torch.Generator().manual_seed(self.seed)
        while True:
            if self.shuffle:
                indices = torch.randperm(self.sample_count, generator=generator).tolist()
            else:
                indices = range(self.sample_count)
            yield from indices[self.rank :: self.world_size]

    def __iter__(self):
        yield from itertools.islice(self._iterator(), self.advance, None)
