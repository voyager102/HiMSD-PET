__credits__ = (
    "This file was modified for HiMSD-PET. "
    "DINOv2 portions: Copyright (c) Meta Platforms, Inc. and affiliates. "
    "Apache License, Version 2.0. See THIRD_PARTY_NOTICES.txt."
)

import os
import random
from functools import partial

import numpy as np
import torch
from monai.transforms import (
    Compose,
    Lambdad,
    LoadImaged,
    MapTransform,
    ScaleIntensityRangePercentilesd,
)
from torch.distributed.fsdp import (
    FullyShardedDataParallel as FSDP,
    FullStateDictConfig,
    StateDictType,
)

import dinov2.distributed as distributed
from dinov2.data import (
    AtlasCropGenerator,
    DataAugmentationHiMSDPET,
    MaskingGenerator3d,
    SamplerType,
    collate_data_and_cast,
    make_data_loader,
    make_dataset_3d,
)
from dinov2.fsdp import is_sharded_fsdp
from dinov2.train.ssl_meta_arch import SSLMetaArch, resolve_loss_weights
from dinov2.utils.utils import CosineScheduler, fix_random_seeds


torch.backends.cuda.matmul.allow_tf32 = True


class CropForegroundSwapSliceDimsd(MapTransform):
    def __init__(self, select_fn):
        super().__init__(keys=["image"])
        self.select_fn = select_fn

    @staticmethod
    def _permutation(spacing):
        if abs(spacing[0] - spacing[1]) < 1e-2:
            return 0, 1, 2, 3
        if abs(spacing[0] - spacing[2]) < 1e-2:
            return 0, 1, 3, 2
        if abs(spacing[1] - spacing[2]) < 1e-2:
            return 0, 2, 3, 1
        return None

    def __call__(self, data):
        output = dict(data)
        image = output["image"]
        original_spatial_shape = list(image.shape[1:])
        spacing = output.get("spacing", image.shape[1:])
        permutation = self._permutation(spacing)
        if permutation is None:
            raise RuntimeError("Could not determine the slice-dimension permutation.")

        image = image.permute(*permutation)
        mask = self.select_fn(image)
        if mask.ndim == 4:
            mask = torch.any(mask, dim=0)
        nonzero = torch.nonzero(mask, as_tuple=False)
        bbox = None
        if nonzero.numel() > 0:
            lower = nonzero.min(dim=0).values.tolist()
            upper = (nonzero.max(dim=0).values + 1).tolist()
            bbox = lower, upper
            slices = (slice(None),) + tuple(
                slice(int(start), int(stop)) for start, stop in zip(lower, upper)
            )
            image = image[slices]

        output["image"] = image
        output["_anchor_crop_metadata"] = {
            "perm": list(permutation),
            "bbox": bbox,
            "pre_crop_shape": original_spatial_shape,
        }
        return output


class PretrainingViewTransform:
    def __init__(self, augmenter, atlas_generator=None):
        self.augmenter = augmenter
        self.atlas_generator = atlas_generator

    def __call__(self, sample):
        output, metadata = self.augmenter(
            sample["image"], return_global_view_specs=self.atlas_generator is not None
        )
        if self.atlas_generator is not None:
            output["global_atlas_crops"] = self.atlas_generator.generate(
                sample,
                self.augmenter,
                metadata["global_view_specs"],
            )
        return output, None


def build_optimizer(cfg, parameter_groups):
    return torch.optim.AdamW(
        parameter_groups,
        betas=(float(cfg.optim.adamw_beta1), float(cfg.optim.adamw_beta2)),
    )


def build_schedulers(cfg):
    epoch_length = 1250
    total_iterations = 100 * epoch_length
    learning_rate = {
        "base_value": 2e-3,
        "final_value": float(cfg.optim.min_lr),
        "total_iters": total_iterations,
        "warmup_iters": 10 * epoch_length,
        "start_warmup_value": 0,
    }
    weight_decay = {
        "base_value": 0.04,
        "final_value": 0.4,
        "total_iters": total_iterations,
    }
    momentum = {
        "base_value": 0.992,
        "final_value": 1.0,
        "total_iters": total_iterations,
    }
    teacher_warmup_iterations = 30 * epoch_length
    teacher_temperature = {
        "base_value": 0.07,
        "final_value": 0.07,
        "total_iters": max(teacher_warmup_iterations, 1),
        "warmup_iters": teacher_warmup_iterations,
        "start_warmup_value": 0.04,
    }

    lr_schedule = CosineScheduler(**learning_rate)
    wd_schedule = CosineScheduler(**weight_decay)
    momentum_schedule = CosineScheduler(**momentum)
    teacher_temp_schedule = CosineScheduler(**teacher_temperature)
    last_layer_lr_schedule = CosineScheduler(**learning_rate)
    return (
        lr_schedule,
        wd_schedule,
        momentum_schedule,
        teacher_temp_schedule,
        last_layer_lr_schedule,
    )


def apply_optim_scheduler(optimizer, learning_rate, weight_decay, last_layer_lr):
    for group in optimizer.param_groups:
        group["weight_decay"] = weight_decay * group["wd_multiplier"]
        base_lr = last_layer_lr if group["is_last_layer"] else learning_rate
        group["lr"] = base_lr * group["lr_multiplier"]


def _checkpoint_path(output_dir):
    return os.path.join(
        output_dir, f"checkpoint.rank_{distributed.get_global_rank()}.pth"
    )


def _flush_teacher_centers(model):
    if model.node_loss is not None:
        model.node_loss.apply_center_update()


def _checkpoint_type(module):
    if is_sharded_fsdp(module):
        return StateDictType.LOCAL_STATE_DICT
    return StateDictType.FULL_STATE_DICT


def _load_checkpoint_module(module, state):
    state_type = _checkpoint_type(module)
    with FSDP.state_dict_type(module, state_type):
        if state_type == StateDictType.FULL_STATE_DICT:
            module.load_state_dict(state)
            return
        redundant_keys = {
            f"{name + '.' if name else ''}_fsdp_wrapped_module._flat_param"
            for name, child in module.named_modules()
            if is_sharded_fsdp(child) and child._use_orig_params
        }
        missing, unexpected = module.load_state_dict(state, strict=False)
        unexpected = sorted(set(unexpected) - redundant_keys)
        if missing or unexpected:
            raise RuntimeError(f"Invalid checkpoint: missing={missing}, unexpected={unexpected}")


def _save_local_checkpoint(model, optimizer, output_dir, iteration):
    optimizer.zero_grad(set_to_none=True)
    _flush_teacher_centers(model)
    model_state = {"student": {}, "teacher": {}, "auxiliary": {}}
    for role in ("student", "teacher"):
        for module_name, module in getattr(model, role).items():
            with FSDP.state_dict_type(module, _checkpoint_type(module)):
                model_state[role][module_name] = module.state_dict()
    for loss_name in (
        "ibot_patch_loss",
        "node_loss",
        "edge_loss",
    ):
        loss_module = getattr(model, loss_name, None)
        if loss_module is not None:
            model_state["auxiliary"][loss_name] = loss_module.state_dict()
    state = {
        "model": model_state,
        "optimizer": optimizer.state_dict(),
        "iteration": int(iteration),
        "rng_state": {
            "python": random.getstate(),
            "numpy": np.random.get_state(),
            "torch": torch.get_rng_state(),
            "cuda": torch.cuda.get_rng_state_all(),
        },
    }
    if model.fp16_scaler is not None:
        state["fp16_scaler"] = model.fp16_scaler.state_dict()
    torch.save(state, _checkpoint_path(output_dir))


def _resume_local_checkpoint(model, optimizer, output_dir, resume, explicit_path):
    if not resume:
        return 0
    path = str(explicit_path or _checkpoint_path(output_dir))
    if not os.path.isfile(path):
        return 0
    state = torch.load(path, map_location="cpu")
    model_state = state["model"]
    for role in ("student", "teacher"):
        for module_name, module in getattr(model, role).items():
            _load_checkpoint_module(module, model_state[role][module_name])
    for loss_name, loss_state in model_state.get("auxiliary", {}).items():
        getattr(model, loss_name).load_state_dict(loss_state)
    optimizer.load_state_dict(state["optimizer"])
    if model.fp16_scaler is not None and "fp16_scaler" in state:
        model.fp16_scaler.load_state_dict(state["fp16_scaler"])
    rng_state = state.get("rng_state")
    if rng_state is not None:
        random.setstate(rng_state["python"])
        np.random.set_state(rng_state["numpy"])
        torch.set_rng_state(rng_state["torch"])
        torch.cuda.set_rng_state_all(rng_state["cuda"])
    return int(state.get("iteration", -1)) + 1


def _save_student_checkpoint(model, output_dir):
    backbone = model.student["backbone"]
    full_state_config = FullStateDictConfig(
        offload_to_cpu=is_sharded_fsdp(backbone), rank0_only=True
    )
    with FSDP.state_dict_type(
        backbone, StateDictType.FULL_STATE_DICT, full_state_config
    ):
        state = backbone.state_dict()
    if distributed.is_main_process():
        if not is_sharded_fsdp(backbone):
            state = {key: value.cpu() for key, value in state.items()}
        torch.save({"student": state}, os.path.join(output_dir, "student_checkpoint.pth"))
    if distributed.is_enabled():
        torch.distributed.barrier()


def _replace_non_finite(image):
    finite = torch.isfinite(image)
    replacement = image[finite].mean() if torch.any(finite) else image.new_zeros(())
    return torch.where(finite, image, replacement)


def _select_time_frame(image):
    if image.shape[0] <= 1:
        return image
    index = random.randrange(image.shape[0])
    return image[index : index + 1]


def _foreground_selector(cfg):
    foreground_cfg = cfg.train.get("foreground_crop", {})
    if not bool(foreground_cfg.get("enabled", True)):
        return None, "no_crop"
    mode = str(foreground_cfg.get("mode", "scaled_above_minus_one")).strip().lower()
    threshold = float(foreground_cfg.get("threshold", -1.0))
    if mode == "scaled_above_minus_one":
        threshold = -1.0
    elif mode == "nonzero":
        return partial(torch.ne, other=0), "nonzero"
    elif mode != "scaled_above_threshold":
        raise ValueError("Unsupported foreground-crop mode.")
    return partial(torch.gt, other=threshold), f"above_{threshold}"


def _input_dtype(cfg):
    name = str(
        cfg.compute_precision.student.backbone.mixed_precision.param_dtype
    ).lower()
    mapping = {"fp16": torch.float16, "bf16": torch.bfloat16, "fp32": torch.float32}
    if name not in mapping:
        raise ValueError(f"Unsupported input precision: {name}")
    return mapping[name]


def _make_data_loader(cfg, start_iteration):
    image_size = int(cfg.crops.global_crops_size)
    patch_size = int(cfg.student.patch_size)
    if image_size != 96 or patch_size != 16:
        raise ValueError("HiMSD-PET pretraining uses a 96^3 input and a 16^3 patch size.")
    global_batch_size = int(cfg.train.batch_size_per_gpu) * distributed.get_global_size()
    if global_batch_size != 32:
        raise ValueError("HiMSD-PET pretraining uses a global batch size of 32.")
    if image_size % patch_size != 0:
        raise ValueError("global_crops_size must be divisible by patch_size.")
    grid_size = image_size // patch_size
    token_count = grid_size**3
    mask_generator = MaskingGenerator3d((grid_size, grid_size, grid_size))

    augmenter = DataAugmentationHiMSDPET(
        cfg.crops.global_crops_in_slice_scale,
        cfg.crops.global_crops_cross_slice_scale,
        global_crops_size=image_size,
    )

    lower, upper = 1.0, 99.0
    transforms = [
        LoadImaged(keys=["image"], ensure_channel_first=True),
        Lambdad(keys=["image"], func=_select_time_frame),
        Lambdad(keys=["image"], func=_replace_non_finite),
        ScaleIntensityRangePercentilesd(
            keys=["image"],
            lower=lower,
            upper=upper,
            b_min=-1,
            b_max=1,
            clip=True,
        ),
    ]
    foreground_selector, crop_key = _foreground_selector(cfg)
    if foreground_selector is not None:
        transforms.append(CropForegroundSwapSliceDimsd(foreground_selector))
    cache_n_trans = len(transforms)
    ibot_weight, node_weight, edge_weight = resolve_loss_weights(cfg)
    atlas_generator = None
    if node_weight > 0 or edge_weight > 0:
        atlas_cfg = cfg.train.get("atlas", {})
        atlas_generator = AtlasCropGenerator(atlas_key=str(atlas_cfg.get("atlas_key", "atlas")))
    transforms.append(PretrainingViewTransform(augmenter, atlas_generator))

    collate_fn = partial(
        collate_data_and_cast,
        mask_ratio_tuple=(0.20, 0.75),
        mask_probability=1.0 if ibot_weight > 0 else 0.0,
        n_tokens=token_count,
        mask_generator=mask_generator,
        dtype=_input_dtype(cfg),
    )
    dataset = make_dataset_3d(
        dataset_path=str(cfg.train.dataset_path),
        cache_path=os.path.join(str(cfg.train.cache_dir), f"p{lower:g}_p{upper:g}", crop_key),
        cache_n_trans=cache_n_trans,
        data_min_axis_size=int(cfg.train.data_min_axis_size),
        transform=Compose(transforms),
    )
    return make_data_loader(
        dataset=dataset,
        batch_size=int(cfg.train.batch_size_per_gpu),
        num_workers=int(cfg.train.num_workers),
        shuffle=True,
        seed=int(cfg.train.seed),
        sampler_type=SamplerType.SHARDED_INFINITE,
        sampler_advance=start_iteration * int(cfg.train.batch_size_per_gpu),
        drop_last=True,
        persistent_workers=int(cfg.train.num_workers) > 0,
        collate_fn=collate_fn,
    )


def do_train(cfg, model, resume=True):
    model.train()
    optimizer = build_optimizer(cfg, model.get_params_groups())
    schedules = build_schedulers(cfg)
    model_section = getattr(cfg, "MODEL", None)
    explicit_checkpoint = getattr(model_section, "WEIGHTS", "") if model_section else ""
    start_iteration = _resume_local_checkpoint(
        model,
        optimizer,
        str(cfg.train.output_dir),
        resume,
        explicit_checkpoint,
    )
    data_loader = _make_data_loader(cfg, start_iteration)
    max_iterations = 100 * 1250
    checkpoint_period = int(
        cfg.train.get("checkpoint_period", 1250)
    )

    for iteration, data in enumerate(data_loader, start=start_iteration):
        if iteration >= max_iterations:
            break
        learning_rate = schedules[0][iteration]
        weight_decay = schedules[1][iteration]
        momentum = schedules[2][iteration]
        teacher_temperature = schedules[3][iteration]
        last_layer_lr = schedules[4][iteration]
        apply_optim_scheduler(
            optimizer, learning_rate, weight_decay, last_layer_lr
        )

        optimizer.zero_grad(set_to_none=True)
        losses = model.forward_backward(data, teacher_temp=teacher_temperature)
        if not bool(torch.isfinite(losses["total_loss"]).item()):
            raise FloatingPointError("The pretraining loss became non-finite.")

        if model.fp16_scaler is not None:
            if float(cfg.optim.clip_grad) > 0:
                model.fp16_scaler.unscale_(optimizer)
                for module in model.student.values():
                    module.clip_grad_norm_(float(cfg.optim.clip_grad))
            model.fp16_scaler.step(optimizer)
            model.fp16_scaler.update()
        else:
            if float(cfg.optim.clip_grad) > 0:
                for module in model.student.values():
                    module.clip_grad_norm_(float(cfg.optim.clip_grad))
            optimizer.step()

        model.update_teacher(momentum)
        completed_iteration = iteration + 1
        if checkpoint_period > 0 and completed_iteration % checkpoint_period == 0:
            _save_local_checkpoint(
                model, optimizer, str(cfg.train.output_dir), completed_iteration - 1
            )

    _save_local_checkpoint(model, optimizer, str(cfg.train.output_dir), max_iterations - 1)
    _save_student_checkpoint(model, str(cfg.train.output_dir))


def run_pretraining(cfg, resume=True):
    os.makedirs(str(cfg.train.output_dir), exist_ok=True)
    if not distributed.is_enabled():
        distributed.enable(overwrite=True)
    fix_random_seeds(int(cfg.train.seed) + distributed.get_global_rank())
    model = SSLMetaArch(cfg).to(torch.device("cuda"))
    model.prepare_for_distributed_training()
    do_train(cfg, model, resume=resume)
    if distributed.is_main_process():
        print("Pretraining completed.")
