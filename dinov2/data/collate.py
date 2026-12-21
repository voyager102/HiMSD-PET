__credits__ = (
    "This file was modified for HiMSD-PET. "
    "DINOv2 portions: Copyright (c) Meta Platforms, Inc. and affiliates. "
    "Apache License, Version 2.0. See THIRD_PARTY_NOTICES.txt."
)

import random

import torch


def _stack_crops(samples, key, crop_count):
    if crop_count == 0:
        return None
    return torch.stack(
        [sample[0][key][crop_index] for crop_index in range(crop_count) for sample in samples]
    )


def collate_data_and_cast(
    samples_list,
    mask_ratio_tuple,
    mask_probability,
    dtype,
    n_tokens,
    mask_generator,
):
    if not samples_list:
        raise ValueError("Cannot collate an empty pretraining batch.")
    if not 0 <= float(mask_probability) <= 1:
        raise ValueError("mask_probability must be between zero and one.")
    if len(mask_ratio_tuple) != 2:
        raise ValueError("mask_ratio_tuple must contain two values.")
    if not 0 <= float(mask_ratio_tuple[0]) <= float(mask_ratio_tuple[1]) <= 1:
        raise ValueError("mask_ratio_tuple must satisfy 0 <= min <= max <= 1.")

    first = samples_list[0][0]
    n_global_crops = len(first["global_crops"])
    global_crops = _stack_crops(samples_list, "global_crops", n_global_crops)
    global_atlas_crops = (
        _stack_crops(samples_list, "global_atlas_crops", n_global_crops)
        if "global_atlas_crops" in first
        else None
    )

    global_crop_count = len(global_crops)
    n_samples_masked = int(global_crop_count * float(mask_probability))
    if float(mask_probability) > 0 and global_crop_count > 0:
        n_samples_masked = max(n_samples_masked, 1)
    masks = []
    for _ in range(n_samples_masked):
        probability = random.uniform(
            float(mask_ratio_tuple[0]), float(mask_ratio_tuple[1])
        )
        masks.append(torch.as_tensor(mask_generator(int(n_tokens * probability)), dtype=torch.bool))
    masks.extend(
        torch.as_tensor(mask_generator(0), dtype=torch.bool)
        for _ in range(n_samples_masked, global_crop_count)
    )
    random.shuffle(masks)

    collated_masks = torch.stack(masks).flatten(1)
    mask_indices_list = collated_masks.flatten().nonzero().flatten()
    masks_weight = (
        (1 / collated_masks.sum(-1).clamp(min=1.0))
        .unsqueeze(-1)
        .expand_as(collated_masks)[collated_masks]
    )

    return {
        "collated_global_crops": global_crops.to(dtype),
        "collated_global_atlas_crops": (
            global_atlas_crops.to(torch.float32) if global_atlas_crops is not None else None
        ),
        "collated_masks": collated_masks,
        "mask_indices_list": mask_indices_list,
        "masks_weight": masks_weight,
        "n_masked_patches": torch.full(
            (1,), fill_value=mask_indices_list.shape[0], dtype=torch.long
        ),
        "n_global_crops": n_global_crops,
    }
