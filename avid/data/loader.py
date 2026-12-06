"""Dataset and DataLoader utilities for AViD."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image
from torch.utils.data import DataLoader, Dataset, Subset
from torchvision import transforms


def _read_image(path: str | Path) -> Image.Image:
    with open(path, "rb") as handle:
        with Image.open(handle) as image:
            return image.convert("RGB")


def _parse_list(
    lines: list[str],
    image_root: str | Path | None = None,
) -> list[tuple[Path, int]]:
    records = []
    root = Path(image_root) if image_root is not None else None
    for raw in lines:
        fields = raw.strip().split()
        if not fields:
            continue
        if len(fields) < 2:
            raise ValueError(f"Expected image path and label: {raw!r}")
        path = Path(fields[0])
        if root is not None and not path.is_absolute():
            path = root / path
        records.append((path, int(fields[1])))
    return records


class ImageListWithIndex(Dataset):
    """Return ``((train_image, deterministic_image), label, index)``."""

    def __init__(self, lines: list[str], transform=None, crop_size: int = 224,
                 image_root: str | Path | None = None):
        self.records = _parse_list(lines, image_root)
        self.transform = transform
        self.deterministic = transforms.Compose([
            transforms.Resize((256, 256), interpolation=Image.BICUBIC),
            transforms.CenterCrop(crop_size),
            transforms.ToTensor(),
            transforms.Normalize((0.485, 0.456, 0.406),
                                 (0.229, 0.224, 0.225)),
        ])

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int):
        path, label = self.records[index]
        image = _read_image(path)
        train_image = self.transform(image) if self.transform is not None else self.deterministic(image)
        return (train_image, self.deterministic(image)), label, index


def image_train(resize_size: int = 256, crop_size: int = 224):
    return transforms.Compose([
        transforms.Resize((resize_size, resize_size)),
        transforms.RandomCrop(crop_size),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize((0.485, 0.456, 0.406),
                             (0.229, 0.224, 0.225)),
    ])


def image_test(resize_size: int = 256, crop_size: int = 224):
    return transforms.Compose([
        transforms.Resize((resize_size, resize_size)),
        transforms.CenterCrop(crop_size),
        transforms.ToTensor(),
        transforms.Normalize((0.485, 0.456, 0.406),
                             (0.229, 0.224, 0.225)),
    ])


def _list_path(cfg, data_root: Path, domain: str) -> Path:
    explicit = cfg.get("target_list")
    if explicit:
        return Path(explicit)
    return data_root / cfg.dset_name / f"{domain}_list.txt"


def build_loaders(cfg, data_root: str | Path, source_index: int = 0,
                  target_index: int = 1,
                  dataset_root: str | Path | None = None):
    data_root = Path(data_root)
    domains = list(cfg.dset_domains)
    if not (0 <= source_index < len(domains)):
        raise IndexError(f"Source domain index out of range: {source_index}")
    if not (0 <= target_index < len(domains)):
        raise IndexError(f"Target domain index out of range: {target_index}")
    if source_index == target_index:
        raise ValueError("Source and target domains must differ")
    target_domain = domains[target_index]
    list_path = _list_path(cfg, data_root, target_domain)
    if not list_path.exists():
        raise FileNotFoundError(f"Target list not found: {list_path}")
    lines = list_path.read_text(encoding="utf-8").splitlines()
    image_root = Path(dataset_root) if dataset_root is not None else data_root
    dataset = ImageListWithIndex(
        lines,
        transform=image_train(),
        image_root=image_root,
    )
    test_dataset = ImageListWithIndex(
        lines,
        transform=image_test(),
        image_root=image_root,
    )
    loader_kwargs = {
        "batch_size": int(cfg.batch_size),
        "shuffle": True,
        "num_workers": int(cfg.get("num_workers", 0)),
        "drop_last": True,
        "pin_memory": bool(cfg.get("pin_memory", False)),
    }
    test_kwargs = dict(loader_kwargs)
    test_kwargs.update({
        "batch_size": int(cfg.batch_size) * 3,
        "shuffle": False,
        "drop_last": False,
    })
    return {
        "target": DataLoader(dataset, **loader_kwargs),
        "test": DataLoader(test_dataset, **test_kwargs),
    }


def limit_loaders(loaders: dict[str, DataLoader], max_samples: int) -> dict[str, DataLoader]:
    """Return bounded loaders for smoke tests without changing full runs."""
    max_samples = int(max_samples)
    if max_samples < 1:
        return loaders
    limited = {}
    for name, loader in loaders.items():
        count = min(max_samples, len(loader.dataset))
        dataset = Subset(loader.dataset, range(count))
        limited[name] = DataLoader(
            dataset,
            batch_size=loader.batch_size,
            shuffle=name == "target",
            num_workers=0,
            drop_last=loader.drop_last,
            pin_memory=loader.pin_memory,
        )
    return limited
