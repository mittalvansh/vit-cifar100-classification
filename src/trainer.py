from pathlib import Path
from typing import Self

import torch
from transformers import (
    AutoImageProcessor,
    EarlyStoppingCallback,
    Trainer,
    TrainingArguments,
    set_seed,
)

from src.constants import MOMENTUM
from src.data import build_train_val_datasets
from src.metrics import compute_metrics
from src.models import get_model


class ViTTrainer(Trainer):
    @classmethod
    def from_config(
        cls,
        model_name: str,
        data_path: str | Path,
        args: TrainingArguments,
        early_stopping_patience: int = 5,
    ) -> Self:
        set_seed(args.seed)

        processor = AutoImageProcessor.from_pretrained(model_name)

        train_dataset, val_dataset, class_names = build_train_val_datasets(
            root=data_path,
            processor=processor,
            seed=args.seed,
        )

        model = get_model(
            model_name=model_name,
            class_names=class_names,
        )

        return cls(
            model=model,
            args=args,
            train_dataset=train_dataset,
            eval_dataset=val_dataset,
            processing_class=processor,
            compute_metrics=compute_metrics,
            optimizer_cls_and_kwargs=(
                torch.optim.SGD,
                {
                    "lr": args.learning_rate,
                    "momentum": MOMENTUM,
                    "weight_decay": args.weight_decay,
                },
            ),
            callbacks=[
                EarlyStoppingCallback(
                    early_stopping_patience=early_stopping_patience,
                ),
            ],
        )

    def _save(
        self,
        output_dir: str | None = None,
        state_dict: dict | None = None,
    ) -> None:
        if not self.args.should_save:
            return

        save_dir = Path(
            output_dir if output_dir is not None
            else self.args.output_dir
        )

        save_dir.mkdir(parents=True, exist_ok=True)

        # Preserve parameter names for correct checkpoint restoration.
        self.model.save_pretrained(
            save_dir,
            state_dict=state_dict,
            save_original_format=False,
        )

        if self.processing_class is not None:
            self.processing_class.save_pretrained(save_dir)

        torch.save(
            self.args,
            save_dir / "training_args.bin",
        )