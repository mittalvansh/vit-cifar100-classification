from torchvision.datasets import CIFAR100


class CIFAR100Dataset(CIFAR100):
    def __getitem__(self, index: int) -> dict:
        image, label = super().__getitem__(index)

        return {
            "pixel_values": image,
            "labels": label,
        }