"""CIFAR-10 train, validation, and test loaders with raw [0, 1] pixels."""

from dataclasses import dataclass
from pathlib import Path

import torch
from torch import Tensor
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms


@dataclass(frozen=True)
class CIFAR10Loaders:
    """Disjoint seeded train/val partitions and the independent official test split."""

    train: DataLoader
    val: DataLoader
    test: DataLoader


def split_train_val_indices(
    size: int, val_size: int = 5_000, seed: int = 42
) -> tuple[list[int], list[int]]:
    """Partition [0, size) with a local RNG and return (train_indices, val_indices)."""
    if not 0 < val_size < size:
        raise ValueError("val_size must be positive and smaller than the training set")
    indices = torch.randperm(size, generator=torch.Generator().manual_seed(seed)).tolist()
    return indices[val_size:], indices[:val_size]


def build_cifar10_loaders(
    data_dir: str | Path,
    *,
    batch_size: int = 128,
    num_workers: int = 0,
    val_size: int = 5_000,
    seed: int = 42,
    augment: bool = True,
    download: bool = False,
) -> CIFAR10Loaders:
    """Yield RGB float32 [B, 3, 32, 32] pixels and int64 [B] class labels."""
    raw = transforms.ToTensor()
    train_transform = raw
    if augment:
        train_transform = transforms.Compose(
            [transforms.RandomCrop(32, padding=4), transforms.RandomHorizontalFlip(), raw]
        )

    root = str(data_dir)
    train = datasets.CIFAR10(root, train=True, transform=train_transform, download=download)
    val = datasets.CIFAR10(root, train=True, transform=raw)
    test = datasets.CIFAR10(root, train=False, transform=raw, download=download)
    train_indices, val_indices = split_train_val_indices(len(train), val_size, seed)
    return CIFAR10Loaders(
        train=DataLoader(
            Subset[tuple[Tensor, int]](train, train_indices),
            batch_size=batch_size,
            num_workers=num_workers,
            shuffle=True,
            generator=torch.Generator().manual_seed(seed),
        ),
        val=DataLoader(
            Subset[tuple[Tensor, int]](val, val_indices),
            batch_size=batch_size,
            num_workers=num_workers,
            generator=torch.Generator().manual_seed(seed + 1),
        ),
        test=DataLoader(
            test,
            batch_size=batch_size,
            num_workers=num_workers,
            generator=torch.Generator().manual_seed(seed + 2),
        ),
    )
