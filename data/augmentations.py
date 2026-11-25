"""Image geometry and the ReMoT training perturbations."""

import random

import torch
from torch import nn
from torch.nn.functional import interpolate
from torchvision import transforms as T
from torchvision.transforms import InterpolationMode


def build_pil_transform(resolution, is_train):
    if is_train:
        return T.Compose([
            T.RandomResizedCrop(resolution, scale=(0.8, 1.0), interpolation=InterpolationMode.BICUBIC),
            T.RandomHorizontalFlip(p=0.5),
        ])
    return T.Compose([
        T.Resize(resolution, interpolation=InterpolationMode.BICUBIC),
        T.CenterCrop(resolution),
    ])


def build_rgb_normalize():
    return T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])


class TensorPerturbations(nn.Module):
    """Apply resizing, then shuffle blur, JPEG and noise on the [0, 1] tensor."""

    def __init__(self):
        super().__init__()
        from kornia.augmentation import RandomGaussianBlur, RandomGaussianNoise, RandomJPEG

        self.blur = RandomGaussianBlur(kernel_size=(5, 5), sigma=(0.0, 3.0), p=1.0)
        self.jpeg = RandomJPEG(jpeg_quality=(70.0, 100.0), p=0.15)
        self.noise = RandomGaussianNoise(mean=0.0, std=0.01, p=0.1)

    def forward(self, image):
        x = image.unsqueeze(0)
        if torch.rand((), device=x.device).item() < 0.5:
            scale = float(torch.empty(1).uniform_(0.2, 3.5).item())
            mode = random.choice(['nearest', 'bilinear', 'bicubic'])
            kwargs = {} if mode == 'nearest' else {'align_corners': False}
            x = interpolate(interpolate(x, scale_factor=scale, mode=mode, **kwargs),
                            size=image.shape[-2:], mode=mode, **kwargs)

        operations = [self.blur, self.jpeg, self.noise]
        random.shuffle(operations)
        for operation in operations:
            x = operation(x)
        return x.clamp(0.0, 1.0).squeeze(0)
