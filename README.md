# Image Classification Using Vision Transformers

This project implements an image classification pipeline using a pretrained Vision Transformer (ViT-B/16) with full fine-tuning on CIFAR-100. It includes data preprocessing, training, checkpoint management, independent test evaluation, reusable inference, and performance analysis.

## Results

<table>
<tr><th>Metric</th><th>Validation</th><th>Test</th></tr>
<tr><td>Accuracy</td><td>92.60%</td><td>92.60%</td></tr>
<tr><td>Top-5 Accuracy</td><td>99.16%</td><td>99.14%</td></tr>
<tr><td>Macro F1 Score</td><td>0.9260</td><td>0.9262</td></tr>
</table>

Early stopping terminated training after 20 epochs. The best model was selected at epoch 15 based on validation accuracy.

## Methodology

### Dataset

CIFAR-100 contains 60,000 RGB images of size 32 × 32 across 100 balanced classes. The original training set is divided into training and validation subsets using stratified sampling with a 90:10 ratio.

<table>
<tr><th>Split</th><th>Images</th><th>Images per Class</th></tr>
<tr><td>Training</td><td>45,000</td><td>450</td></tr>
<tr><td>Validation</td><td>5,000</td><td>50</td></tr>
<tr><td>Test</td><td>10,000</td><td>100</td></tr>
</table>

The official test set is excluded from training and model selection.

### Model and Preprocessing

All parameters of the ViT-B/16 model pretrained on ImageNet-21k are fine-tuned with a classification head for 100 classes, resulting in approximately 85.88 million trainable parameters.

Training images undergo random resized cropping to 224 × 224 and random horizontal flipping. Validation and test images are resized directly to 224 × 224. All images are converted to tensors and normalized using the pretrained model's normalization statistics.

### Training Configuration

<table>
<tr><th>Parameter</th><th>Value</th></tr>
<tr><td>Optimizer</td><td>SGD</td></tr>
<tr><td>Learning Rate</td><td>0.01</td></tr>
<tr><td>Momentum</td><td>0.9</td></tr>
<tr><td>Weight Decay</td><td>0</td></tr>
<tr><td>Batch Size</td><td>128</td></tr>
<tr><td>Maximum Epochs</td><td>30</td></tr>
<tr><td>Learning Rate Scheduler</td><td>Cosine Decay</td></tr>
<tr><td>Warmup Ratio</td><td>0.1</td></tr>
<tr><td>Maximum Gradient Norm</td><td>1.0</td></tr>
<tr><td>Random Crop Scale</td><td>(0.5, 1.0)</td></tr>
<tr><td>Early Stopping Patience</td><td>5</td></tr>
<tr><td>Model Selection Metric</td><td>Validation Accuracy</td></tr>
<tr><td>Random Seed</td><td>42</td></tr>
</table>

The training pipeline uses Hugging Face Trainer with mixed precision on CUDA, gradient clipping, checkpoint management, early stopping, and automatic restoration of the best model.

## Installation

Python 3.12 is recommended. Create a virtual environment:

```bash
python -m venv .venv
```

Activate the environment on Linux or macOS:

```bash
source .venv/bin/activate
```

On Windows using Command Prompt:

```cmd
.venv\Scripts\activate
```

For GPU training, first install compatible CUDA builds of PyTorch and torchvision using the versions specified in `requirements.txt`. Refer to the [PyTorch installation guide](https://pytorch.org/get-started/locally/).

Install the dependencies:

```bash
pip install -r requirements.txt
```

## Usage

Run the following commands from the project root.

### Training

```bash
python -m scripts.train --output-dir outputs/vit_base
```

The dataset is downloaded automatically if it is not available locally. Model weights, checkpoints, training history, and experiment configuration are saved in the specified output directory.

### Resume Training

```bash
python -m scripts.train --output-dir outputs/vit_base --resume
```

A new run requires an empty or nonexistent output directory. Resuming an interrupted run requires an existing checkpoint and the same training arguments as the original run.

### Evaluation

```bash
python -m scripts.evaluate_model --experiment-dir outputs/vit_base
```

The best model is evaluated on the official test set. Evaluation metrics, the classification report, and the confusion matrix are saved in `test_evaluation.json`.

### Inference

```python
from PIL import Image

from src.inference import ViTPredictor

predictor = ViTPredictor("outputs/vit_base/best_model")

with Image.open("image.jpg") as image:
    predictions = predictor.predict(image, top_k=5)

for prediction in predictions[0]:
    print(prediction.class_name, prediction.confidence)
```

The inference module supports single and multiple images, batched prediction, a configurable number of top predictions, and automatic CPU or GPU selection.

Datasets and generated experiment artifacts are excluded from version control. To execute the results notebook, first generate or obtain the corresponding experiment artifacts and ensure the dataset is available locally. Install `ipykernel` separately if a notebook kernel is required.

## Notebooks

* [Data Exploration](notebooks/01_data_exploration.ipynb): Dataset structure, class distribution, representative images, and pixel statistics.
* [Results Analysis](notebooks/02_results_analysis.ipynb): Training dynamics, model performance, classwise performance, classification errors, and misclassified image examples.

## References

* [An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale](https://arxiv.org/abs/2010.11929)
* [CIFAR-100 Dataset](https://www.cs.toronto.edu/~kriz/cifar.html)
* [Pretrained Vision Transformer](https://huggingface.co/google/vit-base-patch16-224-in21k)
