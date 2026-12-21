from __future__ import annotations

from pathlib import Path
from typing import List, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F
from torch import nn


def _resolve_repo_path(path_like: Optional[str]) -> Optional[Path]:
    if path_like is None:
        return None
    path_like = str(path_like).strip()
    if not path_like:
        return None
    path = Path(path_like)
    if path.is_absolute():
        return path
    repo_root = Path(__file__).resolve().parents[2]
    candidate = repo_root / path
    if candidate.exists():
        return candidate
    return path.resolve()


def _load_label_ids(label_map_path: Optional[str]) -> List[int]:
    path = _resolve_repo_path(label_map_path)
    if path is None:
        return []
    if not path.is_file():
        raise FileNotFoundError(f"Atlas label map not found: {path}")
    label_ids: List[int] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            parts = line.strip().split()
            if not parts:
                continue
            try:
                label_ids.append(int(parts[0]))
            except ValueError:
                continue
    return sorted(dict.fromkeys(label_ids))


def _infer_cubic_grid(n_tokens: int) -> Tuple[int, int, int]:
    grid = round(float(n_tokens) ** (1.0 / 3.0))
    if grid ** 3 != int(n_tokens):
        raise ValueError(
            f"Region relation loss expects a cubic 3D patch grid, got n_tokens={n_tokens}. "
            "Set an explicit cubic input size / patch size or extend the loss with a grid_shape."
        )
    return grid, grid, grid


class AtlasGuidedEdgeDistillationLoss(nn.Module):

    def __init__(
        self,
        *,
        num_regions: int,
        region_mass_threshold: float,
        patch_mask_min_fraction: float,
        mask_ratio_min_max: Sequence[float],
        min_valid_regions: int,
        min_visible_regions: int,
        min_masked_regions: int,
        max_masked_regions: int,
        label_map_path: Optional[str] = None,
        label_ids: Optional[Sequence[int]] = None,
        teacher_temp: float = 0.07,
        student_temp: float = 0.1,
        histogram_chunk_size: int = 4,
        eps: float = 1e-6,
    ):
        super().__init__()
        if label_ids is None:
            label_ids = _load_label_ids(label_map_path)
        label_ids = [int(v) for v in (label_ids or []) if int(v) > 0]

        if int(num_regions) <= 0:
            raise ValueError("num_regions must be positive.")
        self.num_regions = int(num_regions)

        if not label_ids:
            label_ids = list(range(1, self.num_regions + 1))
        if len(label_ids) < self.num_regions:
            seen = set(label_ids)
            label_ids = list(label_ids) + [v for v in range(1, self.num_regions + 1) if v not in seen]
            label_ids = label_ids[: self.num_regions]
        elif len(label_ids) > self.num_regions:
            label_ids = label_ids[: self.num_regions]

        max_label = max(label_ids) if label_ids else self.num_regions
        lut = torch.full((max_label + 1,), fill_value=-1, dtype=torch.long)
        for region_index, atlas_label_id in enumerate(label_ids):
            if 0 <= atlas_label_id < lut.numel():
                lut[atlas_label_id] = int(region_index)
        self.register_buffer("label_to_region", lut, persistent=False)
        self.register_buffer("label_ids", torch.as_tensor(label_ids, dtype=torch.long), persistent=False)

        self.teacher_temp = float(teacher_temp)
        self.student_temp = float(student_temp)
        if self.teacher_temp <= 0 or self.student_temp <= 0:
            raise ValueError("teacher_temp and student_temp must be positive.")

        self.region_mass_threshold = float(region_mass_threshold)
        if self.region_mass_threshold <= 0:
            raise ValueError("region_mass_threshold must be positive.")
        self.patch_mask_min_fraction = float(patch_mask_min_fraction)
        if not 0 <= self.patch_mask_min_fraction <= 1:
            raise ValueError("patch_mask_min_fraction must be between 0 and 1.")
        self.min_valid_regions = int(min_valid_regions)
        self.min_visible_regions = int(min_visible_regions)
        self.min_masked_regions = int(min_masked_regions)
        self.max_masked_regions = int(max_masked_regions)
        if not 1 <= self.min_valid_regions <= self.num_regions:
            raise ValueError("min_valid_regions must be between 1 and num_regions.")
        if not 0 <= self.min_visible_regions < self.num_regions:
            raise ValueError("min_visible_regions must be between 0 and num_regions - 1.")
        if not 1 <= self.min_masked_regions <= self.num_regions:
            raise ValueError("min_masked_regions must be between 1 and num_regions.")
        if self.min_visible_regions + self.min_masked_regions > self.num_regions:
            raise ValueError("min_visible_regions and min_masked_regions exceed num_regions.")
        if self.max_masked_regions < 0:
            raise ValueError("max_masked_regions must be non-negative.")
        if self.max_masked_regions > self.num_regions:
            raise ValueError("max_masked_regions cannot exceed num_regions.")
        if 0 < self.max_masked_regions < self.min_masked_regions:
            raise ValueError("max_masked_regions must be zero or at least min_masked_regions.")
        if len(mask_ratio_min_max) != 2:
            raise ValueError("mask_ratio_min_max must contain exactly two values.")
        mask_min, mask_max = float(mask_ratio_min_max[0]), float(mask_ratio_min_max[1])
        if mask_min < 0 or mask_max <= 0 or mask_max < mask_min or mask_max > 1:
            raise ValueError("mask_ratio_min_max must satisfy 0 <= min <= max <= 1 and max > 0.")
        self.mask_ratio_min = mask_min
        self.mask_ratio_max = mask_max
        self.histogram_chunk_size = max(int(histogram_chunk_size), 1)
        self.eps = float(eps)

    def _patchify_labels(self, atlas_chunk: torch.Tensor, grid_shape: Tuple[int, int, int]) -> torch.Tensor:
        if atlas_chunk.ndim == 5:
            atlas_chunk = atlas_chunk[:, 0]
        elif atlas_chunk.ndim != 4:
            raise ValueError(
                "Expected atlas crops with shape [B, 1, H, W, D] or [B, H, W, D], "
                f"got {tuple(atlas_chunk.shape)}"
            )

        atlas_chunk = atlas_chunk.round().long()
        bsz, height, width, depth = atlas_chunk.shape
        gh, gw, gd = grid_shape
        target_shape = (gh * (height // gh), gw * (width // gw), gd * (depth // gd))
        if min(target_shape) <= 0:
            raise ValueError(f"Invalid atlas crop shape {tuple(atlas_chunk.shape)} for grid_shape={grid_shape}")
        if (height, width, depth) != target_shape:
            atlas_chunk = F.interpolate(
                atlas_chunk.float().unsqueeze(1), size=target_shape, mode="nearest"
            ).squeeze(1).round().long()
            height, width, depth = target_shape

        ph, pw, pd = height // gh, width // gw, depth // gd
        labels = atlas_chunk.view(bsz, gh, ph, gw, pw, gd, pd)
        labels = labels.permute(0, 1, 3, 5, 2, 4, 6).contiguous()
        return labels.view(bsz, gh * gw * gd, ph * pw * pd)

    def atlas_to_patch_region_weights(self, atlas_crops: torch.Tensor, n_tokens: int) -> torch.Tensor:
        if atlas_crops is None or atlas_crops.shape[0] == 0:
            raise ValueError("atlas_crops must contain at least one crop.")
        grid_shape = _infer_cubic_grid(int(n_tokens))
        all_weights: List[torch.Tensor] = []
        lut = self.label_to_region.to(device=atlas_crops.device)

        for start in range(0, atlas_crops.shape[0], self.histogram_chunk_size):
            labels = self._patchify_labels(
                atlas_crops[start : start + self.histogram_chunk_size], grid_shape=grid_shape
            )
            valid_label = (labels > 0) & (labels < lut.numel())
            safe_labels = labels.clamp(min=0, max=lut.numel() - 1)
            region_index = lut[safe_labels]
            valid_region = valid_label & (region_index >= 0) & (region_index < self.num_regions)
            region_index = region_index.clamp(min=0, max=self.num_regions - 1)

            counts = labels.new_zeros(
                (labels.shape[0], labels.shape[1], self.num_regions), dtype=torch.float32
            )
            counts.scatter_add_(dim=2, index=region_index, src=valid_region.to(torch.float32))
            weights = counts / max(int(labels.shape[-1]), 1)
            all_weights.append(weights.permute(0, 2, 1).contiguous())

        return torch.cat(all_weights, dim=0)

    def sample_region_masks(
        self,
        atlas_crops: torch.Tensor,
        *,
        n_tokens: int,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        weights = self.atlas_to_patch_region_weights(atlas_crops, n_tokens=n_tokens)
        region_mass = weights.sum(dim=-1)
        valid_regions = region_mass >= self.region_mass_threshold
        valid_count = valid_regions.sum(dim=-1)
        required_valid = max(
            self.min_valid_regions,
            self.min_visible_regions + self.min_masked_regions,
        )
        enough_regions = valid_count >= required_valid

        bsz, num_regions, _ = weights.shape
        masked_regions = torch.zeros((bsz, num_regions), dtype=torch.bool, device=weights.device)
        for b in range(bsz):
            if not bool(enough_regions[b]):
                continue
            valid_indices = torch.nonzero(valid_regions[b], as_tuple=False).flatten()
            n_valid = int(valid_indices.numel())
            max_maskable = n_valid - self.min_visible_regions
            if max_maskable < self.min_masked_regions:
                continue
            ratio = torch.empty((), device=weights.device).uniform_(self.mask_ratio_min, self.mask_ratio_max)
            n_mask = max(self.min_masked_regions, int(torch.round(ratio * n_valid).item()))
            if self.max_masked_regions > 0:
                n_mask = min(n_mask, self.max_masked_regions)
            n_mask = min(n_mask, max_maskable)
            perm = torch.randperm(n_valid, device=weights.device)[:n_mask]
            masked_regions[b, valid_indices[perm]] = True

        masked_patch_mass = torch.einsum("br,brn->bn", masked_regions.float(), weights)
        if self.patch_mask_min_fraction == 0:
            patch_mask = masked_patch_mass > 0
        else:
            patch_mask = masked_patch_mass >= self.patch_mask_min_fraction
        patch_mask = patch_mask & enough_regions[:, None]

        return patch_mask, masked_regions, valid_regions, weights

    def pool_region_tokens(
        self, patch_tokens: torch.Tensor, weights: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        patch_tokens = patch_tokens.float()
        weights = weights.float()
        region_mass = weights.sum(dim=-1)
        region_tokens = torch.einsum("brn,bnd->brd", weights, patch_tokens)
        region_tokens = region_tokens / (region_mass.unsqueeze(-1) + self.eps)
        return region_tokens, region_mass

    def compute_region_tokens(
        self,
        student_patch_tokens: torch.Tensor,
        teacher_patch_tokens: torch.Tensor,
        *,
        weights: torch.Tensor,
        valid_regions: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if student_patch_tokens.shape[:2] != teacher_patch_tokens.shape[:2]:
            raise ValueError(
                "Student and teacher patch tokens must have matching [B, N] dimensions, "
                f"got {tuple(student_patch_tokens.shape)} and {tuple(teacher_patch_tokens.shape)}."
            )
        if weights.shape[:2] != valid_regions.shape or weights.shape[0] != student_patch_tokens.shape[0]:
            raise ValueError(
                "weights/valid_regions must align with patch tokens, got "
                f"weights={tuple(weights.shape)}, valid={tuple(valid_regions.shape)}, "
                f"tokens={tuple(student_patch_tokens.shape)}."
            )
        if weights.shape[-1] != student_patch_tokens.shape[1]:
            raise ValueError("The patch dimension of weights must match patch tokens.")

        z_s, mass_s = self.pool_region_tokens(student_patch_tokens, weights)
        z_t, mass_t = self.pool_region_tokens(teacher_patch_tokens, weights)
        valid = (
            valid_regions.bool()
            & (mass_s >= self.region_mass_threshold)
            & (mass_t >= self.region_mass_threshold)
        )
        return z_s, z_t, valid

    def _validate_region_inputs(
        self,
        z_s: torch.Tensor,
        z_t: torch.Tensor,
        valid: torch.Tensor,
        masked: Optional[torch.Tensor],
    ) -> None:
        if z_s.ndim != 3 or z_t.ndim != 3 or z_s.shape != z_t.shape:
            raise ValueError(
                "Student and teacher relation embeddings must have identical [B, R, D] shapes, "
                f"got {tuple(z_s.shape)} and {tuple(z_t.shape)}."
            )
        if z_s.shape[1] != self.num_regions:
            raise ValueError(
                f"Relation embeddings contain R={z_s.shape[1]} regions, expected {self.num_regions}."
            )
        if valid.shape != z_s.shape[:2]:
            raise ValueError(f"valid_regions must have shape {tuple(z_s.shape[:2])}, got {tuple(valid.shape)}.")
        if masked is not None and masked.shape != valid.shape:
            raise ValueError(f"masked_regions must have shape {tuple(valid.shape)}, got {tuple(masked.shape)}.")
        if masked is None:
            raise ValueError("masked_regions is required for edge-level distillation.")

    def _build_pair_mask(
        self, valid: torch.Tensor, masked: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        valid = valid.bool()
        masked_valid = masked.bool() & valid
        visible = valid & ~masked.bool()
        eligible = (visible.sum(dim=-1) > 0) & (masked_valid.sum(dim=-1) > 0)
        pair_mask = masked_valid[:, :, None] & visible[:, None, :]

        offdiag = ~torch.eye(self.num_regions, dtype=torch.bool, device=valid.device)
        pair_mask = pair_mask & offdiag[None, :, :] & eligible[:, None, None]
        row_valid = pair_mask.any(dim=-1)
        return pair_mask, row_valid

    def _distribution_loss(
        self,
        z_s: torch.Tensor,
        z_t: torch.Tensor,
        pair_mask: torch.Tensor,
        row_valid: torch.Tensor,
    ) -> torch.Tensor:
        z_s = F.normalize(z_s.float(), dim=-1)
        z_t = F.normalize(z_t.float(), dim=-1)
        if not bool(row_valid.any()):
            return z_s.sum() * 0.0

        student_logits = torch.matmul(z_s, z_s.transpose(1, 2))[row_valid] / self.student_temp
        teacher_logits = torch.matmul(z_t, z_t.transpose(1, 2)).detach()[row_valid] / self.teacher_temp
        candidate_mask = pair_mask[row_valid]
        neg_large = torch.finfo(student_logits.dtype).min
        student_logits = student_logits.masked_fill(~candidate_mask, neg_large)
        teacher_logits = teacher_logits.masked_fill(~candidate_mask, neg_large)

        teacher_prob = F.softmax(teacher_logits, dim=-1).detach()
        student_log_prob = F.log_softmax(student_logits, dim=-1)
        row_loss = -(teacher_prob * student_log_prob).sum(dim=-1)
        sample_indices = torch.nonzero(row_valid, as_tuple=False)[:, 0]
        sample_losses = row_loss.new_zeros(row_valid.shape[0])
        sample_counts = row_loss.new_zeros(row_valid.shape[0])
        sample_losses.scatter_add_(0, sample_indices, row_loss)
        sample_counts.scatter_add_(0, sample_indices, torch.ones_like(row_loss))
        valid_samples = sample_counts > 0
        return (sample_losses[valid_samples] / sample_counts[valid_samples]).mean()

    def forward_region_tokens(
        self,
        student_region_tokens: torch.Tensor,
        teacher_region_tokens: torch.Tensor,
        valid_regions: torch.Tensor,
        masked_regions: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        self._validate_region_inputs(student_region_tokens, teacher_region_tokens, valid_regions, masked_regions)
        valid = valid_regions.bool()
        masked = masked_regions.bool() if masked_regions is not None else None
        pair_mask, row_valid = self._build_pair_mask(valid, masked)

        return self._distribution_loss(
            student_region_tokens, teacher_region_tokens, pair_mask, row_valid
        )
