"""Read RGB images from class folders and prepare aligned RGB and DWT views."""

import os
from pathlib import Path

import torch
from PIL import Image, ImageFile
from torch.utils.data import Dataset, Subset
from torchvision.transforms import ToTensor

from data.augmentations import TensorPerturbations, build_pil_transform, build_rgb_normalize

ImageFile.LOAD_TRUNCATED_IMAGES = True
IMAGE_EXTENSIONS = ('.png', '.jpg', '.jpeg', '.webp')


def _raise_scan_error(error):
    raise error


class GenerativeImageDataset(Dataset):
    """Scan each class folder recursively. The real and fake labels are 0 and 1."""

    def __init__(self, root, is_train, resolution=336, real_folder_name='0_real',
                 fake_folder_name='1_fake', modalities=('rgb', 'dwt')):
        self.root = Path(root)
        self.modalities = modalities
        self.transform = build_pil_transform(resolution, is_train)
        self.perturb = TensorPerturbations() if is_train else None
        self.to_tensor = ToTensor()
        self.normalize = build_rgb_normalize()
        self.samples = []
        if not self.root.is_dir():
            raise FileNotFoundError(f'Dataset directory does not exist: {self.root}')
        if real_folder_name == fake_folder_name:
            raise ValueError('Use distinct real and fake folder names.')
        ancestors = {os.fspath(self.root): frozenset()}
        for directory, subfolders, filenames in os.walk(self.root, followlinks=True, onerror=_raise_scan_error):
            parents = ancestors.pop(directory)
            identity = os.path.normcase(os.path.realpath(directory))
            if identity in parents:
                raise ValueError(f'Directory link cycle in dataset: {directory}')
            lineage = parents | {identity}
            for child in subfolders:
                ancestors[os.path.join(directory, child)] = lineage
            subfolders.sort()
            parts = Path(directory).relative_to(self.root).parts
            if real_folder_name in parts and fake_folder_name in parts:
                raise ValueError(f'Ambiguous real/fake label in {directory}')
            label = 0 if real_folder_name in parts else 1 if fake_folder_name in parts else None
            if label is not None:
                self.samples.extend((Path(directory) / name, label) for name in sorted(filenames)
                                    if name.lower().endswith(IMAGE_EXTENSIONS))
        if not self.samples:
            raise ValueError(f'No labeled images under {self.root}')
        real_count = sum(label == 0 for _, label in self.samples)
        print(f'{self.root}: {real_count} real, {len(self.samples) - real_count} fake')

    def __len__(self):
        return len(self.samples)

    def evaluation_groups(self, class_folders):
        """Group a benchmark by its first directory level unless it starts with class folders."""
        if any(child.name in class_folders and child.is_dir() for child in self.root.iterdir()):
            yield self.root.name, self
            return

        groups = {}
        for index, (path, _) in enumerate(self.samples):
            name = path.relative_to(self.root).parts[0]
            groups.setdefault(name, []).append(index)
        for name in sorted(groups):
            yield name, Subset(self, groups[name])

    def __getitem__(self, index):
        path, label = self.samples[index]
        with Image.open(path) as image:
            rgb = self.to_tensor(self.transform(image.convert('RGB')))
        if self.perturb is not None:
            rgb = self.perturb(rgb)
        sample = {'target': torch.tensor(label, dtype=torch.long), 'path': str(path)}
        if any(name != 'dwt' for name in self.modalities):
            sample['rgb'] = self.normalize(rgb)
        if 'dwt' in self.modalities:
            sample['dwt'] = extract_dwt(rgb.unsqueeze(0)).squeeze(0)
        return sample


def extract_dwt(rgb: torch.Tensor) -> torch.Tensor:
    'Compute the four one-level DWT subbands before normalization and crop them to half resolution.'
    from pytorch_wavelets import DWTForward

    H, W = rgb.shape[-2:]
    dwt = DWTForward(J=1, wave='db2', mode='zero')
    dwt = dwt.to(rgb.device)

    LL, yh = dwt(rgb)
    high_bands = yh[0]                        # (B, 3, 3, H/2, W/2)
    LH = high_bands[:, :, 0, :, :]            # (B, 3, H/2, W/2)
    HL = high_bands[:, :, 1, :, :]
    HH = high_bands[:, :, 2, :, :]


    LL = LL[:, :, :H // 2, :W // 2]
    LH = LH[:, :, :H // 2, :W // 2]
    HL = HL[:, :, :H // 2, :W // 2]
    HH = HH[:, :, :H // 2, :W // 2]

    return torch.cat([LL, LH, HL, HH], dim=1)  # (B, 12, H/2, W/2)
