from dataclasses import dataclass
from pathlib import Path

import torch
from PIL import Image
from transformers import AutoImageProcessor, AutoModelForImageClassification

from src.transforms import get_transforms


@dataclass(frozen=True)
class Prediction:
    class_id: int
    class_name: str
    confidence: float


class ViTPredictor:
    def __init__(
        self,
        model_path: str | Path,
        device: str | torch.device | None = None,
    ) -> None:
        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"

        self.device = torch.device(device)
        self.model = (
            AutoModelForImageClassification.from_pretrained(model_path)
            .to(self.device)
            .eval()
        )
        self.transform = get_transforms(
            processor=AutoImageProcessor.from_pretrained(model_path),
            training=False,
        )

    @torch.inference_mode()
    def predict(
        self,
        images: Image.Image | list[Image.Image],
        top_k: int = 1,
        batch_size: int = 32,
    ) -> list[list[Prediction]]:
        if not 1 <= top_k <= self.model.config.num_labels:
            raise ValueError("Invalid top_k value.")

        if batch_size < 1:
            raise ValueError("Batch size must be positive.")

        if isinstance(images, Image.Image):
            images = [images]

        predictions = []

        for start in range(0, len(images), batch_size):
            predictions.extend(
                self._predict_batch(images[start:start + batch_size], top_k)
            )

        return predictions

    def _predict_batch(
        self,
        images: list[Image.Image],
        top_k: int,
    ) -> list[list[Prediction]]:
        pixel_values = torch.stack(
            [self.transform(image.convert("RGB")) for image in images]
        ).to(self.device)

        probabilities = self.model(pixel_values=pixel_values).logits.softmax(-1)
        scores, class_ids = probabilities.topk(top_k, dim=-1)

        id2label = self.model.config.id2label

        return [
            [
                Prediction(class_id, id2label[class_id], score)
                for class_id, score in zip(ids, image_scores)
            ]
            for ids, image_scores in zip(
                class_ids.tolist(),
                scores.tolist(),
            )
        ]