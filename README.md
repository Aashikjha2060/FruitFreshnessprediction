# Fruits Freshness Detection

An applied computer-vision system that identifies selected fruits and vegetables and predicts whether the item appears **Fresh** or **Rotten** from an uploaded image.

The project combines two trained TensorFlow/Keras classifiers with a reusable prediction pipeline. It provides a Gradio web interface for interactive image prediction and a FastAPI endpoint for programmatic integration.

## Table of Contents

- [Project Overview](#project-overview)
- [Problem Statement](#problem-statement)
- [Aim and Objectives](#aim-and-objectives)
- [Research Questions](#research-questions)
- [Scope](#scope)
- [Supported Classes](#supported-classes)
- [System Architecture](#system-architecture)
- [Methodology](#methodology)
- [Repository Structure](#repository-structure)
- [Technology Stack](#technology-stack)
- [Model Artifacts](#model-artifacts)
- [Installation](#installation)
- [Running the Application](#running-the-application)
- [Using the Gradio Interface](#using-the-gradio-interface)
- [Using the FastAPI Service](#using-the-fastapi-service)
- [Response Format](#response-format)
- [Training and Evaluation Workflow](#training-and-evaluation-workflow)
- [Results](#results)
- [Limitations](#limitations)
- [Expected Contribution](#expected-contribution)
- [Future Work](#future-work)
- [Reproducibility Notes](#reproducibility-notes)
- [Dataset and References](#dataset-and-references)
- [Contributing](#contributing)
- [License](#license)

## Project Overview

Food spoilage is often identified through manual inspection. This process can be slow, subjective, and difficult to scale across homes, retail environments, warehouses, and distribution centers. The proposed system uses image classification to provide a fast, consistent first assessment of visible produce condition.

For each input image, the system performs two predictions:

1. **Category prediction:** identifies the fruit or vegetable class.
2. **Freshness prediction:** classifies the visible condition as `Fresh` or `Rotten`.

The system also creates an annotated version of the input image containing both predicted labels and confidence scores.

> This system is a visual screening tool. It does not replace food-safety testing, expert inspection, or laboratory analysis.

## Problem Statement

Fruits and vegetables can deteriorate during storage, handling, and transport. Delayed or inconsistent identification of spoilage contributes to food waste, financial loss, and avoidable distribution problems. A lightweight image-based tool could support early screening by turning a produce photograph into an immediate, repeatable prediction.

The central problem addressed by this project is:

> How can a computer-vision system classify selected fruits and vegetables and estimate their visible freshness condition from images using deep learning?

## Aim and Objectives

### Aim

To design and implement an image-based deep-learning system for classifying selected fruits and vegetables and predicting their visible freshness condition.

### Objectives

- Prepare and inspect an image dataset containing fruit and vegetable classes.
- Train a category classifier for the supported produce types.
- Train a binary freshness classifier for `Fresh` and `Rotten` conditions.
- Build a shared preprocessing and inference pipeline.
- Expose predictions through a Gradio user interface.
- Expose predictions through a FastAPI endpoint for integration.
- Return confidence scores and an annotated result image.
- Evaluate the models using accuracy, loss, confusion matrices, ROC curves, and error analysis.
- Document limitations and identify improvements needed for real-world deployment.

## Research Questions

- How accurately can transfer-learning models distinguish the supported produce categories?
- How accurately can visible freshness be separated into `Fresh` and `Rotten` classes?
- Which image conditions contribute most to incorrect predictions?
- How suitable is the resulting pipeline for interactive and API-based use?
- What additional data and validation are required before operational deployment?

## Scope

### Included

- Image-based classification of the supported produce classes.
- Binary freshness classification.
- Image upload through the Gradio interface.
- REST prediction through FastAPI.
- Annotated image output with predicted labels and confidence scores.
- Notebook-based exploration, training, and evaluation.

### Excluded

- Laboratory measurement of chemical or microbiological spoilage.
- Guaranteed food-safety decisions.
- Continuous video monitoring.
- Mobile or edge-device deployment.
- Automatic inventory, warehouse, or IoT integration.
- Freshness grading beyond the two current labels.

## Supported Classes

### Fruits

- Apple
- Banana
- Mango
- Orange
- Strawberry

### Vegetables

- Bellpepper
- Carrot
- Cucumber
- Potato
- Tomato

### Freshness Labels

- `Fresh`
- `Rotten`

## System Architecture

```mermaid
flowchart LR
    A[Input image] --> B[Image preprocessing]
    B --> C[Category model]
    B --> D[Freshness model]
    C --> E[Category label and confidence]
    D --> F[Freshness label and confidence]
    E --> G[Prediction result]
    F --> G
    G --> H[Annotated image]
    G --> I[Gradio interface]
    G --> J[FastAPI response]
```

### Inference Flow

1. Receive an image from the Gradio upload component or FastAPI file endpoint.
2. Convert the input to an RGB image representation.
3. Resize the image to `224 x 224` pixels.
4. Normalize pixel values to the range `0.0` to `1.0`.
5. Run the category classifier.
6. Run the freshness classifier.
7. Select the highest-scoring class from each model.
8. Draw both labels and confidence scores on the image.
9. Return the structured prediction and annotated image.

## Methodology

### Data Preparation

The project is designed around a labelled fruit and vegetable image dataset. The dataset is organized by class and condition, allowing the notebooks to support exploration, training, and evaluation workflows.

The preparation process includes:

- Inspecting image counts and class distribution.
- Reviewing image dimensions and quality.
- Separating training, validation, and test data.
- Resizing images to the model input dimensions.
- Normalizing image pixel values.
- Checking class balance and potential data-quality issues.

### Model Design

The repository contains two Keras model artifacts:

- `category_classifier.keras`: predicts the produce category.
- `mobilenetv2_baseline.keras`: predicts freshness.

The category model uses labels loaded from `category_labels.json`. The freshness pipeline currently maps the output index to the labels `Fresh` and `Rotten`.

The project uses transfer learning with MobileNetV2-style image classification models. Transfer learning reduces training cost by reusing visual features learned from a large image corpus and adapting them to the produce classification task.

### Output Construction

Each prediction contains a category object, a freshness object, and the processed PIL image used for annotation:

```json
{
  "category": {
    "label": "Apple",
    "idx": 0,
    "score": 0.99
  },
  "freshness": {
    "label": "Fresh",
    "idx": 0,
    "score": 0.98
  }
}
```

## Repository Structure

```text
.
├── artifacts/
│   └── models/
│       ├── category_classifier.keras
│       ├── category_labels.json
│       └── mobilenetv2_baseline.keras
├── assets/
├── notebooks/
│   ├── 01_data_exploration.ipynb
│   ├── 02_train_classifier.ipynb
│   └── 03_model_evaluation.ipynb
├── src/
│   ├── api/
│   │   └── main.py
│   ├── app/
│   │   └── app.py
│   ├── components/
│   │   ├── category_model_evaluation.py
│   │   ├── category_trainer.py
│   │   ├── data_ingestion.py
│   │   ├── data_transformation.py
│   │   ├── model_evaluation.py
│   │   └── model_trainer.py
│   ├── pipeline/
│   │   ├── prediction_pipeline.py
│   │   └── training_pipeline.py
│   ├── config.py
│   └── utils.py
├── Dockerfile
├── requirements.txt
└── README.md
```

## Technology Stack

- **Language:** Python 3.11 recommended
- **Deep learning:** TensorFlow and Keras
- **Computer vision:** OpenCV and Pillow
- **Web interface:** Gradio
- **API:** FastAPI and Uvicorn
- **Data processing:** NumPy and pandas
- **Evaluation and visualization:** scikit-learn, Matplotlib, and Seaborn
- **Configuration:** python-dotenv
- **Containerization:** Dockerfile included in the repository

## Model Artifacts

The inference pipeline expects the following files in `artifacts/models/`:

| File | Purpose |
| --- | --- |
| `category_classifier.keras` | Produce category classifier |
| `category_labels.json` | Index-to-label mapping for the category model |
| `mobilenetv2_baseline.keras` | Freshness classifier |

The models are loaded when `PredictionPipeline` is initialized. The application therefore requires the model artifacts to be present before the Gradio or FastAPI service starts.

## Installation

### Prerequisites

- Python 3.11 recommended
- Git
- Sufficient disk space for TensorFlow and model artifacts
- A CPU or compatible GPU environment supported by the installed TensorFlow version

### Setup

From the repository root:

```bash
python -m venv .venv
```

Activate the environment on Windows:

```powershell
.\.venv\Scripts\Activate.ps1
```

Activate the environment on macOS or Linux:

```bash
source .venv/bin/activate
```

Install dependencies:

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## Running the Application

### Gradio Web Interface

Run from the repository root:

```bash
python -m src.app.app
```

The interface is served at:

```text
http://127.0.0.1:7860
```

The current interface supports image upload and prediction. Select an image, click **Predict on Image**, and review the annotated image, category, and freshness outputs.

### FastAPI Service

Start the API with:

```bash
python -m uvicorn src.api.main:app --reload --host 0.0.0.0 --port 8000
```

The API is available at:

```text
http://127.0.0.1:8000
```

Interactive API documentation is available at:

```text
http://127.0.0.1:8000/docs
```

## Using the FastAPI Service

The prediction endpoint accepts a multipart image upload:

```http
POST /predict/image
Content-Type: multipart/form-data
```

Example using `curl`:

```bash
curl -X POST "http://127.0.0.1:8000/predict/image" \
  -H "accept: application/json" \
  -F "image=@path/to/produce.jpg"
```

The endpoint runs both models, saves the annotated result as `annotated_result.jpg`, and returns the predicted category, freshness label, and output path.

## Response Format

Example API response:

```json
{
  "category": {
    "label": "Tomato",
    "idx": 8,
    "score": 0.97
  },
  "freshness": {
    "label": "Fresh",
    "idx": 0,
    "score": 0.96
  },
  "annotated_filepath": "annotated_result.jpg"
}
```

The score is the maximum predicted class probability returned by the corresponding model. It should be interpreted as model confidence, not as a calibrated probability of food safety.

## Training and Evaluation Workflow

The notebooks provide the primary workflow for experimentation:

1. `01_data_exploration.ipynb` investigates the dataset, class distributions, and image characteristics.
2. `02_train_classifier.ipynb` supports classifier training using transfer learning.
3. `03_model_evaluation.ipynb` evaluates trained models and produces diagnostic visualizations.

The evaluation workflow should include:

- Training and validation loss curves.
- Training and validation accuracy curves.
- Test accuracy and test loss.
- Confusion matrices.
- Per-class precision, recall, and F1-score.
- ROC curves and area-under-curve analysis where applicable.
- Error analysis using incorrectly classified images.

## Results

The previously recorded baseline results are included below as project reference values. They should be regenerated when the dataset, preprocessing, model weights, or training configuration changes.

### Freshness Model

| Metric | Value |
| --- | ---: |
| Training accuracy | 98.62% |
| Validation accuracy | 98.10% |
| Test accuracy | 98.31% |
| Test loss | 0.0645 |

### Category Model

| Metric | Value |
| --- | ---: |
| Training accuracy | 99.86% |
| Validation accuracy | 99.94% |
| Test accuracy | 99.91% |
| Test loss | 0.0024 |

Visual evaluation assets may be stored under `assets/`, including confusion matrices, ROC curves, and error-analysis outputs.

## Limitations

- The system only recognizes the ten configured produce categories.
- The freshness output is binary and does not represent gradual freshness stages.
- Predictions depend on lighting, focus, image angle, background, occlusion, and image quality.
- Visual appearance alone cannot detect all forms of contamination or internal spoilage.
- Dataset coverage may not represent real-world farms, stores, packaging, cultures, or environmental conditions.
- Confidence scores are not currently calibrated for operational risk decisions.
- The current API writes the annotated result to a local file path and does not provide a managed media-storage workflow.
- The system has not been validated as a food-safety or regulatory instrument.
- The current repository does not include a complete automated training pipeline; notebook workflows remain important for experimentation and model updates.

## Expected Contribution

This project contributes a reproducible prototype that connects computer-vision model development with accessible inference interfaces. Its main practical contributions are:

- A dual-task produce classification workflow.
- A shared preprocessing and prediction abstraction.
- Interactive image-based inference through Gradio.
- A REST interface for application integration.
- Annotated outputs that make predictions easier to inspect.
- An evaluation structure that supports further research and improvement.

## Future Work

### Dataset and Model Improvements

- Expand the dataset with more produce varieties and real-world images.
- Add images from different lighting, backgrounds, cameras, packaging, and storage conditions.
- Investigate class balancing and controlled augmentation.
- Calibrate confidence scores and report uncertainty.
- Evaluate precision, recall, F1-score, and per-class performance in addition to accuracy.

### Freshness and Explainability

- Replace binary freshness with multiple freshness stages.
- Detect visible defects such as mold, bruising, discoloration, and dehydration.
- Add Grad-CAM or saliency visualizations to explain model attention.
- Add a human-review path for low-confidence predictions.

### Deployment and Integration

- Add automated tests for preprocessing, inference, and API responses.
- Improve API file handling and output storage.
- Add authentication, request validation, and structured logging before public deployment.
- Optimize models for mobile, edge, or embedded devices.
- Integrate inventory and storage monitoring systems where appropriate.

## Reproducibility Notes

For reproducible experiments, record:

- Dataset version and source location.
- Training, validation, and test split rules.
- Python and TensorFlow versions.
- Model architecture and pretrained weights.
- Image size and normalization method.
- Training epochs, batch size, optimizer, and learning-rate schedule.
- Random seeds.
- Evaluation metrics and generated plots.
- Model artifact filenames and checksums.

The current inference implementation resizes both model inputs to `224 x 224` and normalizes pixel values by dividing by `255.0`.

## Dataset and References

- Dataset source: [Fruits and Vegetables Dataset](https://www.kaggle.com/datasets/muhriddinmuxiddinov/fruits-and-vegetables-dataset)
- Transfer learning reference: [MobileNetV2 documentation](https://www.tensorflow.org/api_docs/python/tf/keras/applications/MobileNetV2)
- API framework: [FastAPI documentation](https://fastapi.tiangolo.com/)
- Interface framework: [Gradio documentation](https://www.gradio.app/docs)

## Contributing

Contributions are welcome. Before opening a pull request:

1. Describe the problem and proposed change.
2. Keep changes focused and update the documentation when behavior changes.
3. Add or update tests where practical.
4. Verify the Gradio and FastAPI entry points when changing inference behavior.
5. Include relevant evaluation results for model or data changes.

## License

This project is distributed under the MIT License. See [LICENSE](LICENSE) for the complete license text.
