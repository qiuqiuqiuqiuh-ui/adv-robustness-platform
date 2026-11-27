import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

from adv_platform.data import cifar10


class MockCIFAR10(Dataset):
    def __init__(self, root: str, train: bool, transform, download: bool = False) -> None:
        self.train = train
        self.transform = transform
        self.image = Image.fromarray(np.full((32, 32, 3), 128, dtype=np.uint8))

    def __len__(self) -> int:
        return 20 if self.train else 6

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int]:
        return self.transform(self.image), index % 10


def test_cifar_split_is_disjoint_and_deterministic() -> None:
    train, val = cifar10.split_train_val_indices(50_000)
    assert len(train) == 45_000 and len(val) == 5_000
    assert set(train).isdisjoint(val)
    assert set(train) | set(val) == set(range(50_000))
    assert cifar10.split_train_val_indices(50_000) == (train, val)


def test_loaders_keep_raw_pixels_and_distinct_test_split(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(cifar10.datasets, "CIFAR10", MockCIFAR10)
    loaders = cifar10.build_cifar10_loaders(tmp_path, val_size=5, batch_size=2)
    assert set(loaders.train.dataset.indices).isdisjoint(loaders.val.dataset.indices)
    assert loaders.train.dataset.dataset.train and loaders.val.dataset.dataset.train
    assert not loaders.test.dataset.train
    for loader in (loaders.train, loaders.val, loaders.test):
        images, labels = next(iter(loader))
        assert images.shape == (2, 3, 32, 32) and images.dtype == torch.float32
        assert labels.shape == (2,) and labels.dtype == torch.int64
        assert images.min() >= 0 and images.max() <= 1
    for loader in (loaders.val, loaders.test):
        pixels, _ = next(iter(loader))
        torch.testing.assert_close(pixels, torch.full_like(pixels, 128 / 255))
