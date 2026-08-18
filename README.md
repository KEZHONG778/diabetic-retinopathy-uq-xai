# Uncertainty Quantification and Explainable AI for Diabetic Retinopathy Classification

## Project Overview

This repository contains the code and selected experimental outputs for an MSc dissertation project investigating uncertainty quantification (UQ) and explainable artificial intelligence (XAI) in diabetic retinopathy classification.

The project uses the **APTOS 2019 Blindness Detection** retinal fundus image dataset. The original five diabetic retinopathy grades are converted into a binary classification problem:

* **Class 0 — No DR:** original diagnosis grade 0
* **Class 1 — Any DR:** original diagnosis grades 1, 2, 3 or 4

A DenseNet-121 model pretrained on ImageNet is first evaluated as a frozen transfer-learning baseline and is then partially fine-tuned for retinal image classification.

The subsequent analysis evaluates:

* probability calibration using temperature scaling;
* prediction-level uncertainty using MC Dropout;
* explanation focus using Grad-CAM;
* explanation fidelity using Score-CAM;
* relationships between uncertainty and explanation characteristics;
* whether XAI features provide incremental predictive information beyond uncertainty alone.

This repository is intended to support the reproducibility of the dissertation experiments and results.

---

## Research Questions

The project addresses three main research questions:

1. **Can MC Dropout uncertainty measurements distinguish unreliable predictions, including incorrect and false-negative predictions?**

2. **How are predictive uncertainty measurements associated with explanation characteristics derived from Grad-CAM and Score-CAM?**

3. **Do explanation-derived features provide additional predictive information beyond uncertainty measurements when identifying unreliable predictions?**

---

## Dataset

The project uses the **APTOS 2019 Blindness Detection** dataset.

The included `train.csv` file contains:

* `id_code`: the image identifier;
* `diagnosis`: the original diabetic retinopathy grade from 0 to 4.

The binary target is generated using:

```python
binary_label = 0 if diagnosis == 0 else 1
```

The dataset contains **3,662 labelled retinal images** and is divided into:

| Subset     | Number of images |
| ---------- | ---------------: |
| Training   |            2,562 |
| Validation |              367 |
| Test       |              733 |
| Total      |            3,662 |

The validation set is used for model selection, early stopping and temperature estimation. The test set is not used for training or model selection.

The complete retinal image dataset is not included in this repository because of its size. It should be downloaded separately from the APTOS 2019 Blindness Detection dataset page on Kaggle.

After downloading the images, place them in a folder named:

```text
train_images/
```

The expected starting structure is:

```text
project_directory/
├── train.csv
├── train_images/
│   ├── 000c1434d8d7.png
│   ├── 001639a390f0.png
│   └── ...
├── EDA.ipynb
├── DR-split_data.ipynb
├── 01_preprocessing.ipynb
└── ...
```

The image filename must correspond to the `id_code` value in `train.csv`.

---

## Analysis Pipeline

The complete analysis follows this sequence:

```text
APTOS labels and retinal images
            ↓
Exploratory data analysis
            ↓
Binary label conversion
            ↓
Train / validation / test split
            ↓
Black-border removal
            ↓
Illumination normalisation
            ↓
CLAHE contrast enhancement
            ↓
Resize to 224 × 224 pixels
            ↓
Frozen DenseNet-121 baseline
            ↓
Partial fine-tuning
            ↓
Temperature-scaling evaluation
            ↓
MC Dropout stochastic inference
            ↓
Grad-CAM explanation-focus analysis
            ↓
Score-CAM explanation-fidelity analysis
            ↓
Joint UQ–XAI risk analysis
            ↓
Incremental-value analysis
```

---

## Image Preprocessing

The preprocessing pipeline is implemented in `01_preprocessing.ipynb`.

The main preprocessing stages are:

1. removal of uninformative black borders;
2. retinal field-of-view normalisation;
3. Ben Graham-style illumination normalisation;
4. application of a circular retinal mask;
5. CLAHE local contrast enhancement;
6. resizing to `224 × 224` pixels.

The Ben Graham-style transformation includes:

```text
4 × original image − 4 × Gaussian-blurred image + 128
```

The retinal radius is normalised to approximately 300 pixels before final resizing.

CLAHE is applied using:

```text
Clip limit: 2.0
Tile grid size: 8 × 8
```

Training-time data augmentation includes image flipping, rotation and zoom. Augmentation is applied only to the training data.

---

## Classification Model

The classifier is based on **DenseNet-121 pretrained on ImageNet**.

### Frozen baseline

The frozen baseline is implemented in:

```text
02_baseline.ipynb
```

The DenseNet-121 feature-extraction backbone is frozen and only the classification head is trained.

The main configuration includes:

```text
Optimizer: Adam
Learning rate: 1 × 10⁻⁴
Maximum epochs: 20
Output: one binary logit
```

### Partial fine-tuning

Partial fine-tuning is implemented in:

```text
03_finetune.ipynb
```

The later DenseNet-121 layers are unfrozen from `conv4_block1`, while earlier layers remain frozen.

The main configuration includes:

```text
Optimizer: Adam
Learning rate: 1 × 10⁻⁵
Maximum epochs: 10
Early-stopping patience: 3
```

The fine-tuned model is evaluated using:

* accuracy;
* sensitivity;
* specificity;
* precision;
* F1 score;
* ROC-AUC;
* confusion matrix.

A probability threshold of `0.5` is used for binary classification.

---

## Temperature Scaling

Temperature scaling is implemented in:

```text
04_temperature_scaling.ipynb
```

A single positive temperature parameter is estimated using the validation-set logits by minimising validation negative log-likelihood.

Temperature scaling modifies the probability calibration of the deterministic classifier but does not retrain the DenseNet-121 model or change the ranking of predictions.

The estimated temperature is saved in:

```text
temperature.npy
```

Calibration is evaluated using:

* Expected Calibration Error;
* negative log-likelihood;
* Brier score;
* reliability diagrams.

Temperature scaling is evaluated as a separate calibration analysis. The saved stochastic MC Dropout probabilities are generated from the raw model outputs rather than temperature-scaled stochastic logits.

---

## MC Dropout Uncertainty Estimation

MC Dropout is implemented in:

```text
05_MC_Dropout.ipynb
```

During stochastic inference, the DenseNet-121 feature extractor remains deterministic while dropout in the classification head is activated.

The main MC Dropout configuration is:

```text
Dropout rate: 0.2
Stochastic forward passes per image: 100
Test images: 733
```

The stochastic outputs are summarised using:

* hard vote;
* soft mean probability;
* soft median probability;
* predictive entropy;
* probability variance;
* mutual information.

The primary predicted label used in the UQ–XAI analysis is based on:

```text
soft median probability ≥ 0.5
```

The saved MC Dropout files are:

```text
mc_dropout_results.npz
mc_dropout_samples.npz
```

---

## Explainable AI Analysis

### Grad-CAM

Grad-CAM analysis is implemented in:

```text
06_gradcam.ipynb
```

Grad-CAM heatmaps are generated for individual test images and converted into image-level quantitative features describing explanation focus.

The analysis includes measurements such as:

* salient-area proportion;
* heatmap entropy;
* centre-of-mass displacement;
* spatial concentration;
* quadrant assignment based on uncertainty and saliency focus.

The combined test-level Grad-CAM and uncertainty results are saved in:

```text
uq_xai_gradcam_results.csv
```

### Score-CAM

Score-CAM analysis is implemented in:

```text
07_scorecam_fidelity_uq_xai_analysis.ipynb
```

Score-CAM is used to calculate perturbation-based explanation-fidelity measurements.

The analysis includes:

* deletion-based fidelity;
* insertion-based fidelity;
* top-ranked salient-region perturbation;
* correlation between uncertainty and fidelity;
* UQ–XAI risk-group analysis.

Grad-CAM and Score-CAM serve different purposes:

* Grad-CAM is used to measure **where and how strongly the model focuses**.
* Score-CAM is used to measure **whether the highlighted regions faithfully affect the model prediction**.

---

## Incremental-Value Analysis

The final analysis is implemented in:

```text
08_incremental_value_analysis.ipynb
```

Three logistic regression models are compared:

1. **UQ-only model**
   Uses uncertainty measurements as predictors.

2. **XAI-only model**
   Uses explanation-derived measurements as predictors.

3. **Joint UQ–XAI model**
   Combines uncertainty and explanation features.

The models are evaluated for two outcomes:

* overall incorrect predictions;
* false-negative predictions.

Performance is assessed using:

* ROC-AUC;
* PR-AUC;
* repeated stratified cross-validation;
* out-of-fold predictions;
* paired bootstrap confidence intervals.

The objective is not to train another diabetic retinopathy classifier. Instead, the analysis tests whether XAI measurements provide incremental predictive information beyond UQ measurements.

---

## Repository Structure

```text
.
├── README.md
├── requirements.txt
│
├── EDA.ipynb
├── DR-split_data.ipynb
├── 01_preprocessing.ipynb
├── 02_baseline.ipynb
├── 03_finetune.ipynb
├── 04_temperature_scaling.ipynb
├── 05_MC_Dropout.ipynb
├── 06_gradcam.ipynb
├── 07_scorecam_fidelity_uq_xai_analysis.ipynb
├── 08_incremental_value_analysis.ipynb
│
├── train.csv
├── finetuned_test_outputs.npz
├── temperature.npy
├── mc_dropout_results.npz
├── mc_dropout_samples.npz
├── uq_xai_gradcam_results.csv
│
└── figures/
    ├── fig1_class_distribution_5class.png
    ├── fig2_class_distribution_binary.png
    ├── fig3_sample_images_per_grade.png
    └── additional dissertation figures
```

Large folders containing raw images, processed images and intermediate heatmaps are not included in the repository.

They are created locally when the relevant notebooks are executed.

---

## Notebook Descriptions

| File                                         | Purpose                                                                                            |
| -------------------------------------------- | -------------------------------------------------------------------------------------------------- |
| `EDA.ipynb`                                  | Examines the five-class distribution, creates the binary target and generates exploratory figures. |
| `DR-split_data.ipynb`                        | Creates the training, validation and test subsets.                                                 |
| `01_preprocessing.ipynb`                     | Applies black-border removal, illumination normalisation, CLAHE and resizing.                      |
| `02_baseline.ipynb`                          | Trains and evaluates the frozen DenseNet-121 baseline.                                             |
| `03_finetune.ipynb`                          | Partially fine-tunes DenseNet-121 and saves test predictions.                                      |
| `04_temperature_scaling.ipynb`               | Estimates the validation-based temperature and evaluates calibration.                              |
| `05_MC_Dropout.ipynb`                        | Performs 100 stochastic forward passes and calculates uncertainty measurements.                    |
| `06_gradcam.ipynb`                           | Generates Grad-CAM heatmaps and quantitative focus measurements.                                   |
| `07_scorecam_fidelity_uq_xai_analysis.ipynb` | Calculates Score-CAM fidelity and performs joint UQ–XAI analyses.                                  |
| `08_incremental_value_analysis.ipynb`        | Compares UQ-only, XAI-only and joint reliability models.                                           |
| `train.csv`                                  | Contains the original APTOS image identifiers and diagnosis labels.                                |
| `finetuned_test_outputs.npz`                 | Contains saved test outputs from the fine-tuned classifier.                                        |
| `temperature.npy`                            | Contains the fitted temperature-scaling parameter.                                                 |
| `mc_dropout_results.npz`                     | Contains aggregated MC Dropout results.                                                            |
| `mc_dropout_samples.npz`                     | Contains stochastic prediction samples from MC Dropout inference.                                  |
| `uq_xai_gradcam_results.csv`                 | Contains test-level prediction, uncertainty and Grad-CAM measurements.                             |
| `figures/`                                   | Contains selected figures used in the dissertation.                                                |

---

## Software Environment

The project was developed using Python 3.10.

The exact project environment is recorded in:

```text
requirements.txt
```

The main packages include:

```text
tensorflow==2.13.0
keras==2.13.1
numpy==1.24.3
pandas==2.3.3
matplotlib==3.10.8
opencv-python==4.8.1.78
scikit-learn==1.7.2
scipy==1.15.3
pillow==12.1.1
h5py==3.16.0
```

The full dependency list, including supporting packages, is contained in `requirements.txt`.

---

## Installation

A new Conda environment can be created using:

```bash
conda create -n dr_uq_xai python=3.10
conda activate dr_uq_xai
```

Install the recorded dependencies from the repository root:

```bash
python -m pip install -r requirements.txt
```

Open the `.ipynb` files using a Jupyter-compatible interface, such as:

* Jupyter Notebook;
* JupyterLab;
* Visual Studio Code with the Jupyter extension.

Select the Python environment in which `requirements.txt` was installed.

The supplied `requirements.txt` records the full environment used for the project rather than only a minimal dependency list.

---

## Data Preparation

After downloading the APTOS images, the initial directory should contain:

```text
project_directory/
├── train.csv
├── train_images/
└── project notebooks
```

Run the notebooks from the repository root directory.

Some notebooks contain path variables near the beginning of the notebook. Before running the code, check and update variables such as:

```python
DATA_DIR
TRAIN_DIR
VALIDATION_DIR
TEST_DIR
PROCESSED_DIR
MODEL_PATH
OUTPUT_DIR
```

Local absolute paths from another computer will need to be replaced with paths that match the current environment.

The data-processing notebooks may create folders such as:

```text
split_data/
processed_data/
gradcam_outputs/
scorecam_fidelity_outputs/
incremental_value_outputs/
```

---

## Recommended Running Order

For a complete reproduction, run the notebooks in the following order:

```text
1. EDA.ipynb
2. DR-split_data.ipynb
3. 01_preprocessing.ipynb
4. 02_baseline.ipynb
5. 03_finetune.ipynb
6. 04_temperature_scaling.ipynb
7. 05_MC_Dropout.ipynb
8. 06_gradcam.ipynb
9. 07_scorecam_fidelity_uq_xai_analysis.ipynb
10. 08_incremental_value_analysis.ipynb
```

The notebooks are sequentially dependent.

For example:

* `03_finetune.ipynb` requires the baseline model generated by `02_baseline.ipynb`;
* `04_temperature_scaling.ipynb` requires the trained fine-tuned model;
* `05_MC_Dropout.ipynb` requires the fine-tuned model and test data;
* `06_gradcam.ipynb` requires the model and MC Dropout outputs;
* `07_scorecam_fidelity_uq_xai_analysis.ipynb` requires the model, test data and uncertainty outputs;
* `08_incremental_value_analysis.ipynb` requires the image-level UQ and XAI result files.

---

## Generated Model Files

The following model files are generated locally:

```text
densenet121_binary.keras
densenet121_finetuned.keras
```

These model files are not currently included in the repository.

To generate them:

```text
Run 02_baseline.ipynb
Run 03_finetune.ipynb
```

The later calibration, uncertainty and explanation notebooks require the fine-tuned model.

Because model training is computationally expensive, a GPU is recommended. CPU execution is possible but will take considerably longer.

---

## Quick Reproducibility Check

The included files allow several outputs to be checked without retraining DenseNet-121.

Run the following code from the repository root:

```python
import numpy as np
import pandas as pd

# Check the label file
labels = pd.read_csv("train.csv")
labels["binary_label"] = (labels["diagnosis"] > 0).astype(int)

print("Total number of labelled images:")
print(len(labels))

print("\nOriginal five-class distribution:")
print(labels["diagnosis"].value_counts().sort_index())

print("\nBinary distribution:")
print(labels["binary_label"].value_counts().sort_index())

# Check the saved fine-tuned outputs
fine_tuned_outputs = np.load(
    "finetuned_test_outputs.npz",
    allow_pickle=True
)

print("\nfinetuned_test_outputs.npz:")
for name in fine_tuned_outputs.files:
    print(name, fine_tuned_outputs[name].shape)

# Check the MC Dropout outputs
mc_results = np.load(
    "mc_dropout_results.npz",
    allow_pickle=True
)

print("\nmc_dropout_results.npz:")
for name in mc_results.files:
    print(name, mc_results[name].shape)

mc_samples = np.load(
    "mc_dropout_samples.npz",
    allow_pickle=True
)

print("\nmc_dropout_samples.npz:")
for name in mc_samples.files:
    print(name, mc_samples[name].shape)

# Check the fitted temperature
temperature = np.load(
    "temperature.npy",
    allow_pickle=True
)

print("\nSaved temperature:")
print(temperature)

# Check the combined UQ–Grad-CAM table
uq_xai_results = pd.read_csv(
    "uq_xai_gradcam_results.csv"
)

print("\nUQ–Grad-CAM table shape:")
print(uq_xai_results.shape)

print("\nUQ–Grad-CAM columns:")
print(uq_xai_results.columns.tolist())
```

Expected checks include:

```text
Total label records: 3,662
Test-level records: 733
MC Dropout passes per test image: 100
```

At least one array in `mc_dropout_samples.npz` should therefore have dimensions corresponding to:

```text
733 test images × 100 stochastic predictions
```

The exact array names are displayed by the checking code.

---

## Reproducing Selected Figures

The figures included in the `figures/` directory provide selected visual outputs from the dissertation.

For example:

```text
fig1_class_distribution_5class.png
fig2_class_distribution_binary.png
fig3_sample_images_per_grade.png
```

The class-distribution figures can be reproduced using:

```text
EDA.ipynb
```

The sample retinal image figure additionally requires the original images in:

```text
train_images/
```

Other calibration, uncertainty, Grad-CAM and Score-CAM figures can be regenerated by running the relevant analysis notebook.

---

## Reproducibility Notes

Training, augmentation and MC Dropout contain stochastic components.

Small numerical differences may occur because of differences in:

* random seeds;
* operating systems;
* CPU and GPU hardware;
* TensorFlow execution;
* CUDA and cuDNN versions;
* package versions.

For the closest reproduction:

1. use Python 3.10;
2. install the versions in `requirements.txt`;
3. retain the dataset split generated by `DR-split_data.ipynb`;
4. use the random seeds specified in the notebooks;
5. run the notebooks in the stated order;
6. do not use the test set for training, early stopping or temperature estimation;
7. keep output filenames unchanged unless all dependent paths are updated.

---

## Important Limitations

The complete raw image dataset is not included because of its size.

The trained `.keras` model files are also not included and must be generated by running the model-training notebooks.

MC Dropout is activated in the classification head rather than throughout the full DenseNet-121 backbone. The resulting uncertainty measurements should therefore be interpreted as stochastic prediction-level uncertainty proxies rather than a complete Bayesian estimate of all model-parameter uncertainty.

The UQ–XAI and incremental-value analyses are intended to study statistical associations and predictive information. They do not demonstrate that uncertainty or explanation characteristics cause classification errors.

This repository is intended for academic research and educational use. The model has not been validated for clinical deployment and must not be used as a medical diagnostic system.

---

## Author

**Ke Zhong**

MSc Data Science and Intensive Computing
University College London
