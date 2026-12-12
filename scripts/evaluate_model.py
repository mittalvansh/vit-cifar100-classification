import argparse
import json
from pathlib import Path

import torch
from transformers import (
    AutoImageProcessor,
    AutoModelForImageClassification,
    EvalPrediction,
    Trainer,
    TrainingArguments,
)

from src.config import get_precision_flags
from src.data import build_test_dataset
from src.metrics import compute_detailed_metrics, compute_metrics


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()

    parser.add_argument("--experiment-dir", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--num-workers", type=int, default=4)

    return parser.parse_args()


def main() -> None:
    args = parse_args()
    model_path = args.experiment_dir / "best_model"

    if not model_path.is_dir():
        raise ValueError(f"Best model not found: {model_path}")

    with (args.experiment_dir / "experiment_config.json").open() as file:
        config = json.load(file)

    processor = AutoImageProcessor.from_pretrained(model_path)

    test_dataset = build_test_dataset(
        root=config["data_path"],
        processor=processor,
    )

    model = AutoModelForImageClassification.from_pretrained(model_path)

    use_cuda = torch.cuda.is_available()

    evaluation_args = TrainingArguments(
        output_dir=str(args.experiment_dir),
        per_device_eval_batch_size=args.batch_size,
        dataloader_num_workers=args.num_workers,
        dataloader_pin_memory=use_cuda,
        dataloader_drop_last=False,
        fp16_full_eval=False,
        report_to="none",
        **get_precision_flags(),
    )

    trainer = Trainer(
        model=model,
        args=evaluation_args,
        processing_class=processor,
        compute_metrics=compute_metrics,
    )

    result = trainer.predict(
        test_dataset,
        metric_key_prefix="test",
    )

    eval_pred = EvalPrediction(
        predictions=result.predictions,
        label_ids=result.label_ids,
    )

    detailed_metrics = compute_detailed_metrics(
        eval_pred=eval_pred,
        class_names=test_dataset.classes,
    )

    evaluation = {
        "split": "test",
        "num_samples": len(test_dataset),
        "metrics": result.metrics,
        **detailed_metrics,
    }

    with (args.experiment_dir / "test_evaluation.json").open("w") as file:
        json.dump(evaluation, file, indent=4)

    trainer.log_metrics("test", result.metrics)


if __name__ == "__main__":
    main()