from torchvision import transforms
from transformers import BaseImageProcessor

from src.constants import CROP_SCALE


def get_image_size(processor: BaseImageProcessor) -> tuple[int, int]:
    size = processor.size

    if "height" in size:
        return size["height"], size["width"]

    return size["shortest_edge"], size["shortest_edge"]


def get_transforms(
    processor: BaseImageProcessor,
    training: bool = False,
) -> transforms.Compose:
    size = get_image_size(processor)

    if training:
        preprocessing = [
            transforms.RandomResizedCrop(
                size,
                scale=CROP_SCALE,
            ),
            transforms.RandomHorizontalFlip(p=0.5),
        ]
    else:
        preprocessing = [
            transforms.Resize(size),
        ]

    return transforms.Compose([
        *preprocessing,
        transforms.ToTensor(),
        transforms.Normalize(
            mean=processor.image_mean,
            std=processor.image_std,
        ),
    ])