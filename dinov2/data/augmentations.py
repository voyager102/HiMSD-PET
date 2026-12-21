import math

import torch
from monai.data.utils import get_random_patch, get_valid_patch_size
from monai.transforms import (
    Compose,
    Crop,
    OneOf,
    RandAdjustContrast,
    RandFlip,
    RandGaussianNoise,
    RandGaussianSharpen,
    RandGaussianSmooth,
    RandHistogramShift,
    RandRotate90,
    Randomizable,
    ToTensor,
)
from torch.nn.functional import interpolate


class RandomResizedCrop3d(Crop, Randomizable):
    def __init__(
        self,
        size,
        in_slice_scale,
        cross_slice_scale,
        interpolation="trilinear",
        aspect_ratio=(0.9, 1 / 0.9),
    ):
        super().__init__()
        self.size = size
        self.in_slice_scale = in_slice_scale
        self.cross_slice_scale = cross_slice_scale
        self.interpolation = interpolation
        self.aspect_ratio = aspect_ratio
        self._slices = ()

    def get_in_slice_crop(self, height, width):
        area = height * width
        log_ratio = math.log(self.aspect_ratio[0]), math.log(self.aspect_ratio[1])
        for _ in range(10):
            target_area = area * self.R.uniform(*self.in_slice_scale)
            aspect_ratio = math.exp(self.R.uniform(*log_ratio))
            crop_w = int(round(math.sqrt(target_area * aspect_ratio)))
            crop_h = int(round(math.sqrt(target_area / aspect_ratio)))
            if 0 < crop_w <= width and 0 < crop_h <= height:
                return crop_h, crop_w

        input_ratio = float(width) / float(height)
        if input_ratio < min(self.aspect_ratio):
            crop_w = width
            crop_h = int(round(crop_w / min(self.aspect_ratio)))
        elif input_ratio > max(self.aspect_ratio):
            crop_h = height
            crop_w = int(round(crop_h * max(self.aspect_ratio)))
        else:
            crop_h, crop_w = height, width
        return crop_h, crop_w

    def randomize(self, img_size):
        height, width, depth = img_size
        crop_h, crop_w = self.get_in_slice_crop(height, width)
        crop_d = int(round(depth * self.R.uniform(*self.cross_slice_scale)))
        valid_size = get_valid_patch_size(img_size, (crop_h, crop_w, crop_d))
        self._slices = get_random_patch(img_size, valid_size, self.R)

    def __call__(self, img, lazy=False):
        self.randomize(img.shape[1:])
        cropped = super().__call__(img=img, slices=self._slices)
        return interpolate(cropped.unsqueeze(0), size=self.size, mode=self.interpolation).squeeze(0)


def _geometric_transform(size, in_slice_scale, cross_slice_scale, interpolation):
    return Compose(
        [
            RandomResizedCrop3d(
                size,
                in_slice_scale=in_slice_scale,
                cross_slice_scale=cross_slice_scale,
                interpolation=interpolation,
            ),
            RandFlip(prob=0.3, spatial_axis=[0]),
            RandFlip(prob=0.3, spatial_axis=[1]),
            RandFlip(prob=0.3, spatial_axis=[2]),
            RandRotate90(prob=0.3, spatial_axes=(0, 1)),
            RandRotate90(prob=0.3, spatial_axes=(1, 2)),
            RandRotate90(prob=0.3, spatial_axes=(0, 2)),
        ]
    )


class DataAugmentationHiMSDPET:
    def __init__(
        self,
        global_crops_in_slice_scale,
        global_crops_cross_slice_scale,
        global_crops_size=96,
    ):
        self.geometric_augmentation_global = _geometric_transform(
            global_crops_size,
            global_crops_in_slice_scale,
            global_crops_cross_slice_scale,
            "trilinear",
        )
        self.label_geometric_augmentation_global = _geometric_transform(
            global_crops_size,
            global_crops_in_slice_scale,
            global_crops_cross_slice_scale,
            "nearest",
        )

        intensity_transform = OneOf(
            [
                RandAdjustContrast(prob=0.8, gamma=(0.5, 2)),
                RandGaussianNoise(prob=0.8, std=0.002),
                RandHistogramShift(num_control_points=10, prob=0.8),
            ]
        )
        self.global_transform = Compose(
            [
                intensity_transform,
                OneOf([RandGaussianSmooth(prob=1.0), RandGaussianSharpen(prob=1.0)]),
                ToTensor(),
            ]
        )
        self.label_to_tensor = ToTensor()

    @staticmethod
    def _sample_seed():
        return int(torch.randint(0, 2**31 - 1, (1,)).item())

    @staticmethod
    def _apply_with_seed(transform, image, seed):
        if hasattr(transform, "set_random_state"):
            transform.set_random_state(seed=seed)
        return transform(image)

    def _make_global_crop(self, image, geometric_seed, appearance_seed):
        crop = self._apply_with_seed(self.geometric_augmentation_global, image, geometric_seed)
        return self._apply_with_seed(self.global_transform, crop, appearance_seed)

    def make_synchronized_label_crops(self, atlas, view_specs):
        crops = []
        for spec in view_specs:
            crop = self._apply_with_seed(
                self.label_geometric_augmentation_global,
                atlas,
                spec["geometric_seed"],
            )
            crops.append(self.label_to_tensor(crop))
        return crops

    def __call__(self, image, return_global_view_specs=False):
        geometric_seed = self._sample_seed()
        appearance_seed = self._sample_seed()
        global_crops = [self._make_global_crop(image, geometric_seed, appearance_seed)]
        global_view_specs = [
            {
                "geometric_seed": geometric_seed,
                "appearance_seed": appearance_seed,
            }
        ]
        output = {"global_crops": global_crops}
        if return_global_view_specs:
            return output, {"global_view_specs": global_view_specs}
        return output, None
