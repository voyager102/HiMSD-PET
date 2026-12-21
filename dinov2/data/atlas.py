from pathlib import Path

import torch
from torch.nn.functional import interpolate


class AtlasCropGenerator:
    def __init__(self, atlas_key="atlas"):
        self.atlas_key = str(atlas_key)

    @staticmethod
    def _resolve_path(path_like):
        if path_like is None or not str(path_like).strip():
            return None
        return Path(path_like).expanduser().resolve()

    @staticmethod
    def _load_nifti(path):
        import nibabel as nib

        path = Path(path)
        if not path.is_file():
            raise FileNotFoundError(f"Atlas file not found: {path}")
        array = nib.load(str(path)).get_fdata(dtype="float32")
        return AtlasCropGenerator._to_channel_first(array)

    @staticmethod
    def _to_channel_first(value):
        if isinstance(value, torch.Tensor):
            tensor = value.detach().cpu().to(torch.float32)
        else:
            tensor = torch.as_tensor(value, dtype=torch.float32)
        if tensor.ndim == 3:
            tensor = tensor.unsqueeze(0)
        elif tensor.ndim == 4 and tensor.shape[0] == 1:
            pass
        elif tensor.ndim == 4 and tensor.shape[-1] == 1:
            tensor = tensor.permute(3, 0, 1, 2)
        else:
            raise ValueError(f"Expected a single-channel 3D atlas, got shape {tuple(tensor.shape)}.")
        return tensor.contiguous()

    @staticmethod
    def _resize(atlas, spatial_shape):
        if tuple(atlas.shape[1:]) == tuple(spatial_shape):
            return atlas
        return interpolate(
            atlas.unsqueeze(0),
            size=tuple(int(value) for value in spatial_shape),
            mode="nearest",
        ).squeeze(0)

    def _resolve_atlas(self, sample):
        if self.atlas_key not in sample or sample[self.atlas_key] is None:
            raise KeyError(f"Missing atlas field '{self.atlas_key}' in the pretraining sample.")
        value = sample[self.atlas_key]
        if isinstance(value, (str, Path)):
            return self._load_nifti(self._resolve_path(value))
        return self._to_channel_first(value)

    def _align_with_image_preprocessing(self, atlas, sample):
        image = self._to_channel_first(sample["image"])
        metadata = sample.get("_anchor_crop_metadata") or {}
        pre_crop_shape = metadata.get("pre_crop_shape")
        target_shape = pre_crop_shape if pre_crop_shape is not None else image.shape[1:]
        atlas = self._resize(atlas, target_shape)

        permutation = tuple(metadata.get("perm", (0, 1, 2, 3)))
        atlas = atlas.permute(*permutation)
        bbox = metadata.get("bbox")
        if bbox is not None:
            mins, maxs = bbox
            slices = (slice(None),) + tuple(
                slice(int(lower), int(upper)) for lower, upper in zip(mins, maxs)
            )
            atlas = atlas[slices]
        return self._resize(atlas, image.shape[1:])

    def generate(self, sample, augmenter, global_view_specs):
        atlas = self._align_with_image_preprocessing(self._resolve_atlas(sample), sample)
        crops = augmenter.make_synchronized_label_crops(atlas, global_view_specs)
        return [crop.to(torch.float32) for crop in crops]
