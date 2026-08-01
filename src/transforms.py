"""
Robust-augmentation and query-corruption transforms for Part D, per
tech_spec.md sections 13/14 and design_spec.md section 7.1/7.2.

Operates on the (1,28,28) [0,1]-range tensors already produced by data.py's
ToTensor() — applied as a post-hoc transform wrapping batches/images, not by
editing src/data.py. get_corruption_transform only ever returns a transform;
callers are responsible for applying it to query images only, never to the
gallery.
"""

from typing import Callable

import torch
from torchvision import transforms

CORRUPTION_TYPES = ("gaussian_noise", "blur", "erasing", "rotation", "brightness")


class AddGaussianNoise:
    """
    __init__(mean: float = 0.0, std: float = 0.1)
    __call__(tensor: torch.Tensor) -> torch.Tensor
        Adds N(mean, std^2) noise elementwise, then clamps to [0, 1].
    """

    def __init__(self, mean: float = 0.0, std: float = 0.1) -> None:
        self.mean = mean
        self.std = std

    def __call__(self, tensor: torch.Tensor) -> torch.Tensor:
        noisy = tensor + torch.randn_like(tensor) * self.std + self.mean
        return torch.clamp(noisy, 0.0, 1.0)


def get_corruption_transform(corruption_type: str, severity: int = 1) -> Callable[[torch.Tensor], torch.Tensor]:
    """
    Returns a transform applied to a single (1,28,28) [0,1] tensor, for
    corrupting query images only — gallery images are always left clean.

    corruption_type options:
      "gaussian_noise"  — AddGaussianNoise(std=0.1 * severity)
      "blur"            — transforms.GaussianBlur(kernel_size=2*severity+1, sigma=(0.1, 1.0*severity))
      "erasing"         — transforms.RandomErasing(p=1.0, scale=(0.05*severity, 0.1*severity))
      "rotation"        — transforms.RandomRotation(degrees=15*severity)
      "brightness"      — transforms.ColorJitter(brightness=0.3*severity)

    severity: 1 (mild) .. 3 (strong), scaling each transform's intensity.
    """
    if corruption_type == "gaussian_noise":
        return AddGaussianNoise(std=0.1 * severity)
    if corruption_type == "blur":
        return transforms.GaussianBlur(kernel_size=2 * severity + 1, sigma=(0.1, 1.0 * severity))
    if corruption_type == "erasing":
        return transforms.RandomErasing(p=1.0, scale=(0.05 * severity, 0.1 * severity))
    if corruption_type == "rotation":
        return transforms.RandomRotation(degrees=15 * severity)
    if corruption_type == "brightness":
        return transforms.ColorJitter(brightness=0.3 * severity)
    raise ValueError(f"Unknown corruption type: {corruption_type}. Expected one of {CORRUPTION_TYPES}.")


if __name__ == "__main__":
    sample = torch.rand(1, 28, 28)
    for corruption_type in CORRUPTION_TYPES:
        transform = get_corruption_transform(corruption_type, severity=2)
        output = transform(sample)
        print(f"{corruption_type}: input shape={tuple(sample.shape)} -> output shape={tuple(output.shape)}")
