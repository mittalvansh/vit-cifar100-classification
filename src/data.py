from pathlib import Path

import numpy as np
from sklearn.model_selection import train_test_split
from torch.utils.data import Subset
from transformers import BaseImageProcessor

from src.constants import VAL_RATIO
from src.dataset import CIFAR100Dataset
from src.transforms import get_transforms


def get_dataset(
    root: str | Path,
    processor: BaseImageProcessor,
    train: bool,
    augment: bool,
) -> CIFAR100Dataset:
    transform = get_transforms(
        processor=processor,
        training=augment,
    )

    return CIFAR100Dataset(
        root=str(root),
        train=train,
        download=True,
        transform=transform,
    )


def build_train_val_datasets(
    root: str | Path,
    processor: BaseImageProcessor,
    seed: int,
) -> tuple[Subset, Subset, list[str]]:
    train_dataset = get_dataset(
        root=root,
        processor=processor,
        train=True,
        augment=True,
    )

    val_dataset = get_dataset(
        root=root,
        processor=processor,
        train=True,
        augment=False,
    )

    class_names = train_dataset.classes

    train_indices, val_indices = train_test_split(
        np.arange(len(train_dataset)),
        test_size=VAL_RATIO,
        stratify=train_dataset.targets,
        random_state=seed,
    )

    train_dataset = Subset(train_dataset, train_indices)
    val_dataset = Subset(val_dataset, val_indices)

    return train_dataset, val_dataset, class_names


def build_test_dataset(
    root: str | Path,
    processor: BaseImageProcessor,
) -> CIFAR100Dataset:
    return get_dataset(
        root=root,
        processor=processor,
        train=False,
        augment=False,
    )