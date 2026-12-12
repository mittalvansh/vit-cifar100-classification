import argparse
from pathlib import Path

import torch

from src.config import get_training_args
from src.experiment import resolve_checkpoint, save_experiment
from src.trainer import ViTTrainer


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--model-name",
        default="google/vit-base-patch16-224-in21k",
    )
    parser.add_argument("--data-path", type=Path, default=Path("data"))
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--learning-rate", type=float, default=0.01)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--eval-batch-size", type=int, default=128)
    parser.add_argument("--num-epochs", type=int, default=30)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--early-stopping-patience", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--resume", action="store_true")

    return parser.parse_args()


def main() -> None:
    args = parse_args()
    checkpoint = resolve_checkpoint(args)

    training_args = get_training_args(
        output_dir=args.output_dir,
        learning_rate=args.learning_rate,
        batch_size=args.batch_size,
        eval_batch_size=args.eval_batch_size,
        num_epochs=args.num_epochs,
        num_workers=args.num_workers,
        seed=args.seed,
    )

    trainer = ViTTrainer.from_config(
        model_name=args.model_name,
        data_path=args.data_path,
        args=training_args,
        early_stopping_patience=args.early_stopping_patience,
    )

    if checkpoint is None:
        save_experiment(
            trainer=trainer,
            args=args,
        )

    use_cuda = trainer.args.device.type == "cuda"

    if use_cuda:
        torch.cuda.reset_peak_memory_stats(trainer.args.device)

    train_result = trainer.train(
        resume_from_checkpoint=checkpoint,
    )

    train_metrics = train_result.metrics

    if use_cuda:
        torch.cuda.synchronize(trainer.args.device)

        train_metrics["peak_memory_allocated_mib"] = (
            torch.cuda.max_memory_allocated(trainer.args.device) / 1024**2
        )
        train_metrics["peak_memory_reserved_mib"] = (
            torch.cuda.max_memory_reserved(trainer.args.device) / 1024**2
        )

    trainer.log_metrics("train", train_metrics)
    trainer.save_metrics("train", train_metrics, combined=False)

    eval_metrics = trainer.evaluate()

    trainer.log_metrics("eval", eval_metrics)
    trainer.save_metrics("eval", eval_metrics, combined=False)

    trainer.save_state()
    trainer.save_model(str(args.output_dir / "best_model"))


if __name__ == "__main__":
    main()