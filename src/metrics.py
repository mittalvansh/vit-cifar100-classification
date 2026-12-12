import numpy as np
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from transformers import EvalPrediction


def compute_metrics(eval_pred: EvalPrediction) -> dict[str, float]:
    labels = eval_pred.label_ids
    logits = eval_pred.predictions
    predictions = np.argmax(logits, axis=1)
    top5_predictions = np.argsort(logits, axis=1)[:, -5:]

    return {
        "accuracy": accuracy_score(labels, predictions),
        "top5_accuracy": float(
            np.any(top5_predictions == labels[:, None], axis=1).mean()
        ),
        "f1_macro": f1_score(
            labels,
            predictions,
            average="macro",
            zero_division=0,
        ),
    }


def compute_detailed_metrics(
    eval_pred: EvalPrediction,
    class_names: list[str],
) -> dict:
    labels = eval_pred.label_ids
    predictions = np.argmax(eval_pred.predictions, axis=1)
    class_ids = list(range(len(class_names)))

    return {
        "classification_report": classification_report(
            labels,
            predictions,
            labels=class_ids,
            target_names=class_names,
            output_dict=True,
            zero_division=0,
        ),
        "confusion_matrix": confusion_matrix(
            labels,
            predictions,
            labels=class_ids,
        ).tolist(),
    }