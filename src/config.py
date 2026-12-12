from pathlib import Path

import torch
from transformers import TrainingArguments


def get_precision_flags() -> dict[str, bool]:
    use_cuda = torch.cuda.is_available()
    ampere = use_cuda and torch.cuda.get_device_capability()[0] >= 8

    return {
        "fp16": use_cuda,
        "tf32": ampere,
    }


def get_training_args(
    output_dir: str | Path,
    learning_rate: float = 0.01,
    batch_size: int = 128,
    eval_batch_size: int = 128,
    num_epochs: int = 30,
    num_workers: int = 4,
    seed: int = 42,
) -> TrainingArguments:
    use_cuda = torch.cuda.is_available()

    return TrainingArguments(
        output_dir=str(output_dir),
        learning_rate=learning_rate,
        per_device_train_batch_size=batch_size,
        per_device_eval_batch_size=eval_batch_size,
        num_train_epochs=num_epochs,
        optim="sgd",
        weight_decay=0.0,
        max_grad_norm=1.0,
        lr_scheduler_type="cosine",
        warmup_steps=0.1,
        eval_strategy="epoch",
        save_strategy="epoch",
        logging_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="accuracy",
        greater_is_better=True,
        save_total_limit=2,
        restore_callback_states_from_checkpoint=True,
        seed=seed,
        data_seed=seed,
        dataloader_num_workers=num_workers,
        dataloader_persistent_workers=num_workers > 0,
        dataloader_pin_memory=use_cuda,
        dataloader_drop_last=False,
        report_to="none",
        **get_precision_flags(),
    )