__credits__ = (
    "This file was modified for HiMSD-PET. "
    "DINOv2 portions: Copyright (c) Meta Platforms, Inc. and affiliates. "
    "Apache License, Version 2.0. See THIRD_PARTY_NOTICES.txt."
)

import math
from functools import partial

import torch
from torch import nn

from dinov2.fsdp import (
    ShardedGradScaler,
    get_fsdp_modules,
    get_fsdp_wrapper,
    reshard_fsdp_model,
)
from dinov2.layers import DINOHead, EdgeProjectionHead
from dinov2.loss import (
    AtlasGuidedEdgeDistillationLoss,
    AtlasGuidedNodeDistillationLoss,
    iBOTPatchLoss,
)
from dinov2.models import build_model_from_cfg
from dinov2.models.vision_transformer import BlockChunk
from dinov2.utils.param_groups import fuse_params_groups, get_params_groups_with_decay
from dinov2.utils.utils import has_batchnorms


def _section(cfg, name):
    value = cfg.train.get(name, {})
    return value if value is not None else {}


def _loss_weight(section, name, default):
    if hasattr(section, "get"):
        value = section.get("loss_weight", default)
    else:
        value = getattr(section, "loss_weight", default)
    try:
        weight = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{name}.loss_weight must be a finite non-negative number.") from exc
    if not math.isfinite(weight) or weight < 0:
        raise ValueError(f"{name}.loss_weight must be a finite non-negative number.")
    return weight


def resolve_loss_weights(cfg):
    node = _section(cfg, "node_distillation")
    edge = _section(cfg, "edge_distillation")
    return (
        _loss_weight(cfg.ibot, "ibot", 0.5),
        _loss_weight(node, "train.node_distillation", 1.0) if node.get("enabled", False) else 0.0,
        _loss_weight(edge, "train.edge_distillation", 0.5) if edge.get("enabled", False) else 0.0,
    )


_REGION_MASK_KEYS = (
    "num_regions",
    "region_mass_threshold",
    "patch_mask_min_fraction",
    "mask_ratio_min_max",
    "min_valid_regions",
    "min_visible_regions",
    "min_masked_regions",
    "max_masked_regions",
)


def _required_region_mask_config(section, section_name):
    missing = [key for key in _REGION_MASK_KEYS if section.get(key) is None]
    if missing:
        raise KeyError(
            f"Missing required {section_name} config values: {', '.join(missing)}"
        )
    return {key: section[key] for key in _REGION_MASK_KEYS}


class SSLMetaArch(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        self.ibot_loss_weight, self.node_loss_weight, self.edge_loss_weight = resolve_loss_weights(cfg)
        self.do_ibot = self.ibot_loss_weight > 0
        self.do_node = self.node_loss_weight > 0
        self.do_edge = self.edge_loss_weight > 0
        if not any((self.do_ibot, self.do_edge, self.do_node)):
            raise ValueError("At least one HiMSD-PET pretraining objective must be enabled.")

        self.fp16_scaler = ShardedGradScaler() if cfg.compute_precision.grad_scaler else None

        architecture = str(cfg.student.arch).removesuffix("_memeff")
        if architecture != "vit_base_3d":
            raise ValueError("HiMSD-PET pretraining uses a 3D ViT-B/16 backbone.")
        student_backbone, teacher_backbone, embed_dim = build_model_from_cfg(cfg)
        student_modules = {"backbone": student_backbone}
        teacher_modules = {"backbone": teacher_backbone}
        self.embed_dim = embed_dim

        edge_cfg = _section(cfg, "edge_distillation")
        node_cfg = _section(cfg, "node_distillation")

        if self.do_ibot:
            self.ibot_patch_loss = iBOTPatchLoss(student_temp=0.1)
            ibot_head = partial(
                DINOHead,
                in_dim=embed_dim,
                out_dim=int(cfg.ibot.head_n_prototypes),
                hidden_dim=int(cfg.ibot.head_hidden_dim),
                bottleneck_dim=int(cfg.ibot.head_bottleneck_dim),
                nlayers=int(cfg.ibot.head_nlayers),
            )
            student_modules["ibot_head"] = ibot_head()
            teacher_modules["ibot_head"] = ibot_head()

        self.node_loss = None
        if self.do_node:
            node_mask_cfg = _required_region_mask_config(node_cfg, "node_distillation")
            node_out_dim = int(
                node_cfg.get(
                    "head_n_prototypes",
                    node_cfg.get("out_dim", cfg.ibot.head_n_prototypes),
                )
            )
            node_head = partial(
                DINOHead,
                in_dim=embed_dim,
                out_dim=node_out_dim,
                hidden_dim=int(node_cfg.get("head_hidden_dim", cfg.ibot.head_hidden_dim)),
                bottleneck_dim=int(
                    node_cfg.get("head_bottleneck_dim", cfg.ibot.head_bottleneck_dim)
                ),
                nlayers=int(node_cfg.get("head_nlayers", cfg.ibot.head_nlayers)),
            )
            student_modules["node_head"] = node_head()
            teacher_modules["node_head"] = node_head()
            self.node_teacher_temp = 0.07
            self.node_loss = AtlasGuidedNodeDistillationLoss(
                num_regions=int(node_mask_cfg["num_regions"]),
                region_mass_threshold=float(node_mask_cfg["region_mass_threshold"]),
                patch_mask_min_fraction=float(node_mask_cfg["patch_mask_min_fraction"]),
                mask_ratio_min_max=node_mask_cfg["mask_ratio_min_max"],
                min_valid_regions=int(node_mask_cfg["min_valid_regions"]),
                min_visible_regions=int(node_mask_cfg["min_visible_regions"]),
                min_masked_regions=int(node_mask_cfg["min_masked_regions"]),
                max_masked_regions=int(node_mask_cfg["max_masked_regions"]),
                label_map_path=node_cfg.get("label_map_path"),
                histogram_chunk_size=int(node_cfg.get("histogram_chunk_size", 4)),
                ce_out_dim=node_out_dim,
                student_temp=0.1,
                center_momentum=float(node_cfg.get("center_momentum", 0.9)),
            )

        self.edge_loss = None
        if self.do_edge:
            edge_mask_cfg = _required_region_mask_config(edge_cfg, "edge_distillation")
            edge_head = partial(
                EdgeProjectionHead,
                in_dim=embed_dim,
                hidden_dim=int(edge_cfg.get("head_hidden_dim", 1024)),
                out_dim=int(edge_cfg.get("head_out_dim", 256)),
                nlayers=int(edge_cfg.get("head_nlayers", 2)),
            )
            student_modules["edge_head"] = edge_head()
            teacher_modules["edge_head"] = edge_head()
            self.edge_loss = AtlasGuidedEdgeDistillationLoss(
                num_regions=int(edge_mask_cfg["num_regions"]),
                region_mass_threshold=float(edge_mask_cfg["region_mass_threshold"]),
                patch_mask_min_fraction=float(edge_mask_cfg["patch_mask_min_fraction"]),
                mask_ratio_min_max=edge_mask_cfg["mask_ratio_min_max"],
                min_valid_regions=int(edge_mask_cfg["min_valid_regions"]),
                min_visible_regions=int(edge_mask_cfg["min_visible_regions"]),
                min_masked_regions=int(edge_mask_cfg["min_masked_regions"]),
                max_masked_regions=int(edge_mask_cfg["max_masked_regions"]),
                label_map_path=edge_cfg.get("label_map_path"),
                teacher_temp=0.07,
                student_temp=0.1,
                histogram_chunk_size=int(edge_cfg.get("histogram_chunk_size", 4)),
            )

        self.share_region_tokens = self.do_node and self.do_edge
        if self.share_region_tokens:
            self._validate_shared_region_settings(node_cfg, edge_cfg)

        self.student = nn.ModuleDict(student_modules)
        self.teacher = nn.ModuleDict(teacher_modules)
        self.need_to_synchronize_fsdp_streams = True

        for parameter in self.teacher.parameters():
            parameter.requires_grad = False

    @staticmethod
    def _validate_shared_region_settings(node_cfg, edge_cfg):
        for key in _REGION_MASK_KEYS:
            node_value = node_cfg[key]
            edge_value = edge_cfg[key]
            if key == "mask_ratio_min_max":
                node_value = tuple(node_value)
                edge_value = tuple(edge_value)
            if node_value != edge_value:
                raise ValueError(f"Node and edge objectives must share the same '{key}' value.")
        for key in ("label_map_path",):
            node_value = node_cfg.get(key)
            edge_value = edge_cfg.get(key)
            if node_value is None or edge_value is None:
                continue
            if node_value != edge_value:
                raise ValueError(f"Node and edge objectives must share the same '{key}' value.")

    def forward(self, inputs):
        raise NotImplementedError

    def backprop_loss(self, loss):
        if self.fp16_scaler is not None:
            self.fp16_scaler.scale(loss).backward()
        else:
            loss.backward()

    def _teacher_patch_targets(
        self,
        teacher_patch_tokens,
        mask_indices,
        n_masked_patches_tensor,
        teacher_temp,
    ):
        masked_patch_tokens = torch.index_select(
            teacher_patch_tokens.flatten(0, 1), dim=0, index=mask_indices
        )
        masked_logits = self.teacher.ibot_head(masked_patch_tokens)
        return self.ibot_patch_loss.sinkhorn_knopp_teacher(
            masked_logits,
            teacher_temp=teacher_temp,
            n_masked_patches_tensor=n_masked_patches_tensor,
        )

    def _compute_node_loss(self, global_crops, teacher_patch_tokens, atlas_crops):
        (
            patch_mask,
            masked_regions,
            valid_regions,
            weights,
        ) = self.node_loss.sample_region_masks(
            atlas_crops, n_tokens=teacher_patch_tokens.shape[1]
        )
        student_output = self.student.backbone(
            global_crops, masks=patch_mask, is_training=True
        )
        student_region_tokens, teacher_region_tokens, target_mask = (
            self.node_loss.compute_region_tokens_and_mask(
                student_output["x_norm_patchtokens"],
                teacher_patch_tokens,
                weights=weights,
                masked_regions=masked_regions,
                valid_regions=valid_regions,
            )
        )

        flat_target_mask = target_mask.reshape(-1)
        flat_student = student_region_tokens.reshape(-1, student_region_tokens.shape[-1])
        flat_teacher = teacher_region_tokens.reshape(-1, teacher_region_tokens.shape[-1])
        selected_student = flat_student[flat_target_mask]
        selected_teacher = flat_teacher[flat_target_mask]
        no_target = selected_student.shape[0] == 0
        student_head_input = flat_student[:1] if no_target else selected_student
        teacher_head_input = flat_teacher[:1] if no_target else selected_teacher
        student_logits = self.student.node_head(student_head_input)
        with torch.no_grad():
            teacher_logits = self.teacher.node_head(teacher_head_input)
            if no_target:
                teacher_logits = teacher_logits[:0]
            teacher_probabilities = self.node_loss.softmax_center_teacher(
                teacher_logits, teacher_temp=self.node_teacher_temp
            )
            self.node_loss.update_center(teacher_logits)
        if no_target:
            student_logits = student_logits[:0]
        loss = self.node_loss.forward_ce(
            student_logits,
            teacher_probabilities,
            target_counts=target_mask.sum(dim=-1),
        )
        shared = {
            "student": student_region_tokens,
            "teacher": teacher_region_tokens,
            "valid": valid_regions,
            "masked": masked_regions,
        }
        return loss, shared

    def _compute_edge_loss(
        self,
        global_crops,
        teacher_patch_tokens,
        atlas_crops,
        shared_region_tokens,
    ):
        if shared_region_tokens is None:
            patch_mask, masked_regions, valid_regions, weights = (
                self.edge_loss.sample_region_masks(
                    atlas_crops, n_tokens=teacher_patch_tokens.shape[1]
                )
            )
            student_output = self.student.backbone(
                global_crops, masks=patch_mask, is_training=True
            )
            student_region_tokens, teacher_region_tokens, valid_regions = (
                self.edge_loss.compute_region_tokens(
                    student_output["x_norm_patchtokens"],
                    teacher_patch_tokens,
                    weights=weights,
                    valid_regions=valid_regions,
                )
            )
        else:
            student_region_tokens = shared_region_tokens["student"]
            teacher_region_tokens = shared_region_tokens["teacher"]
            valid_regions = shared_region_tokens["valid"]
            masked_regions = shared_region_tokens["masked"]

        student_embeddings = self.student.edge_head(student_region_tokens)
        with torch.no_grad():
            teacher_embeddings = self.teacher.edge_head(teacher_region_tokens)
        loss = self.edge_loss.forward_region_tokens(
            student_region_tokens=student_embeddings,
            teacher_region_tokens=teacher_embeddings,
            valid_regions=valid_regions,
            masked_regions=masked_regions,
        )
        return loss

    def forward_backward(self, images, teacher_temp):
        n_global_crops = int(images["n_global_crops"])
        if n_global_crops != 1:
            raise ValueError("HiMSD-PET requires one shared augmented view per sample.")
        global_crops = images["collated_global_crops"].cuda(non_blocking=True)
        atlas_crops = images["collated_global_atlas_crops"]
        if self.do_node or self.do_edge:
            if atlas_crops is None:
                raise ValueError("Atlas crops are required for node and edge objectives.")
            atlas_crops = atlas_crops.cuda(non_blocking=True)
        masks = images["collated_masks"].cuda(non_blocking=True)
        mask_indices = images["mask_indices_list"].cuda(non_blocking=True)
        masks_weight = images["masks_weight"].cuda(non_blocking=True)
        n_masked_patches_tensor = images["n_masked_patches"].cuda(non_blocking=True)

        with torch.no_grad():
            teacher_output = self.teacher.backbone(
                global_crops, masks=None, is_training=True
            )
            teacher_patch_tokens = teacher_output["x_norm_patchtokens"]
            ibot_targets = None
            if self.do_ibot:
                ibot_targets = self._teacher_patch_targets(
                    teacher_patch_tokens,
                    mask_indices,
                    n_masked_patches_tensor,
                    teacher_temp,
                )
        reshard_fsdp_model(self.teacher)

        student_output = self.student.backbone(
            global_crops,
            masks=masks if self.do_ibot else None,
            is_training=True,
        )
        total_loss = global_crops.new_zeros(())
        losses = {}

        if self.do_ibot:
            student_masked_tokens = torch.index_select(
                student_output["x_norm_patchtokens"].flatten(0, 1),
                dim=0,
                index=mask_indices,
            )
            student_masked_logits = self.student.ibot_head(student_masked_tokens)
            ibot_loss = self.ibot_patch_loss.forward_masked(
                student_masked_logits,
                ibot_targets,
                student_masks_flat=masks,
                n_masked_patches=mask_indices.shape[0],
                masks_weight=masks_weight,
            )
            losses["ibot_loss"] = ibot_loss.detach()
            total_loss = total_loss + self.ibot_loss_weight * ibot_loss

        shared_region_tokens = None
        if self.do_node:
            node_loss, shared_region_tokens = self._compute_node_loss(
                global_crops, teacher_patch_tokens, atlas_crops
            )
            losses["node_loss"] = node_loss.detach()
            total_loss = total_loss + self.node_loss_weight * node_loss

        if self.do_edge:
            edge_loss = self._compute_edge_loss(
                global_crops,
                teacher_patch_tokens,
                atlas_crops,
                shared_region_tokens if self.share_region_tokens else None,
            )
            losses["edge_loss"] = edge_loss.detach()
            total_loss = total_loss + self.edge_loss_weight * edge_loss

        losses["total_loss"] = total_loss.detach()
        self.backprop_loss(total_loss)
        self.fsdp_synchronize_streams()
        return losses

    def fsdp_synchronize_streams(self):
        if not self.need_to_synchronize_fsdp_streams:
            return
        torch.cuda.synchronize()
        streams = self.student.backbone._streams
        self.student.backbone._streams = streams
        self.teacher.backbone._streams = streams
        for name in ("ibot_head", "node_head", "edge_head"):
            if name in self.student:
                self.student[name]._streams = streams
                self.teacher[name]._streams = streams
        self.need_to_synchronize_fsdp_streams = False

    def update_teacher(self, momentum):
        student_parameters = []
        teacher_parameters = []
        with torch.no_grad():
            for key in self.student.keys():
                for student_module, teacher_module in zip(
                    get_fsdp_modules(self.student[key]), get_fsdp_modules(self.teacher[key])
                ):
                    student_parameters.extend(student_module.params)
                    teacher_parameters.extend(teacher_module.params)
            torch._foreach_mul_(teacher_parameters, momentum)
            torch._foreach_add_(
                teacher_parameters, student_parameters, alpha=1 - momentum
            )

    def train(self, mode=True):
        super().train(mode)
        self.teacher.eval()
        return self

    def get_maybe_fused_params_for_submodel(self, model):
        groups = get_params_groups_with_decay(
            model=model,
            lr_decay_rate=self.cfg.optim.layerwise_decay,
            patch_embed_lr_mult=self.cfg.optim.patch_embed_lr_mult,
        )
        fused_groups = fuse_params_groups(groups)
        for group in fused_groups:
            group["foreach"] = True
        return fused_groups

    def get_params_groups(self):
        groups = []
        for module in self.student.values():
            groups.extend(self.get_maybe_fused_params_for_submodel(module))
        return groups

    def prepare_for_distributed_training(self):
        if has_batchnorms(self.student):
            raise NotImplementedError("Batch normalization is not supported with this FSDP setup.")
        for key in self.student.keys():
            self.teacher[key].load_state_dict(self.student[key].state_dict())
            student_precision = self.cfg.compute_precision.student.get(
                key, self.cfg.compute_precision.student.backbone
            )
            teacher_precision = self.cfg.compute_precision.teacher.get(
                key, self.cfg.compute_precision.teacher.backbone
            )
            self.student[key] = get_fsdp_wrapper(
                student_precision, modules_to_wrap={BlockChunk}
            )(self.student[key])
            self.teacher[key] = get_fsdp_wrapper(
                teacher_precision, modules_to_wrap={BlockChunk}
            )(self.teacher[key])
