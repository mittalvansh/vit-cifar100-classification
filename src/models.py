from transformers import AutoModelForImageClassification, PreTrainedModel


def get_model(
    model_name: str,
    class_names: list[str],
) -> PreTrainedModel:
    return AutoModelForImageClassification.from_pretrained(
        model_name,
        num_labels=len(class_names),
        id2label=dict(enumerate(class_names)),
        label2id={name: idx for idx, name in enumerate(class_names)},
        ignore_mismatched_sizes=True,
    )