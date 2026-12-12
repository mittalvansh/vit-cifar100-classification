import argparse
import json
from pathlib import Path

import torch
from transformers import Trainer
from transformers.trainer_utils import get_last_checkpoint

from src.constants import CROP_SCALE, MOMENTUM, VAL_RATIO


def get_run_args(args: argparse.Namespace) -> dict:
    return {
        key: str(value) if isinstance(value, Path) else value
        for key, value in vars(args).items()
        if key not in {"output_dir", "resume"}
    }


def resolve_checkpoint(args: argparse.Namespace) -> str | None:
    output_dir = args.output_dir

    if not args.resume:
        if output_dir.exists() and any(output_dir.iterdir()):
            raise ValueError(f"Output directory is not empty: {output_dir}")

        return None

    if not output_dir.is_dir():
        raise ValueError(f"Output directory does not exist: {output_dir}")

    if (output_dir / "best_model").exists():
        raise ValueError("Training has already been completed.")

    checkpoint = get_last_checkpoint(str(output_dir))

    if checkpoint is None:
        raise ValueError("No checkpoint found to resume training.")

    with (output_dir / "run_args.json").open() as file:
        saved_args = json.load(file)

    if saved_args != get_run_args(args):
        raise ValueError("Current arguments differ from the original run.")

    return checkpoint


def save_experiment(
    trainer: Trainer,
    args: argparse.Namespace,
) -> None:
    output_dir = Path(trainer.args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    config = {
        "model_name": args.model_name,
        "data_path": str(args.data_path.resolve()),
        "validation_ratio": VAL_RATIO,
        "momentum": MOMENTUM,
        "crop_scale": CROP_SCALE,
        "early_stopping_patience": args.early_stopping_patience,
        "total_params": sum(
            p.numel() for p in trainer.model.parameters()
        ),
        "trainable_params": sum(
            p.numel() for p in trainer.model.parameters()
            if p.requires_grad
        ),
        "device": str(trainer.args.device),
        "device_name": (
            torch.cuda.get_device_name(trainer.args.device)
            if trainer.args.device.type == "cuda"
            else "CPU"
        ),
    }

    with (output_dir / "experiment_config.json").open("w") as file:
        json.dump(config, file, indent=4)

    with (output_dir / "training_args.json").open("w") as file:
        file.write(trainer.args.to_json_string())

    with (output_dir / "run_args.json").open("w") as file:
        json.dump(get_run_args(args), file, indent=4)