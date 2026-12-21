from __future__ import annotations

import torch.nn.functional as F
from torch import nn


class EdgeProjectionHead(nn.Module):

    def __init__(
        self,
        in_dim: int,
        hidden_dim: int = 1024,
        out_dim: int = 256,
        nlayers: int = 2,
        eps: float = 1e-6,
    ):
        super().__init__()
        in_dim = int(in_dim)
        hidden_dim = int(hidden_dim)
        out_dim = int(out_dim)
        nlayers = int(nlayers)

        if in_dim <= 0 or hidden_dim <= 0:
            raise ValueError("Edge-head dimensions must be positive.")
        if out_dim < 2:
            raise ValueError("edge head out_dim must be at least 2 for a non-degenerate metric space.")
        if nlayers < 1:
            raise ValueError("edge head nlayers must be at least 1.")

        layers = []
        if nlayers == 1:
            layers.append(nn.Linear(in_dim, out_dim))
        else:
            layers.extend([nn.Linear(in_dim, hidden_dim), nn.GELU()])
            for _ in range(nlayers - 2):
                layers.extend([nn.Linear(hidden_dim, hidden_dim), nn.GELU()])
            layers.append(nn.Linear(hidden_dim, out_dim))

        self.mlp = nn.Sequential(*layers)
        self.norm = nn.LayerNorm(out_dim)
        self.eps = float(eps)

    def forward(self, region_tokens):
        relation_embeddings = self.norm(self.mlp(region_tokens))
        return F.normalize(relation_embeddings, dim=-1, eps=self.eps)
