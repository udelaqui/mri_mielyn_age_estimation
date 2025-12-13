# Diagnosis-Aware Myelin Age Estimation from Infant Brain MRI

This repository contains the code and a minimal runnable demo for a project on **automated estimation of myelin development stage from infant brain MRI** using deep learning.

The project reproduces and extends the 2D CNN branch of the *MyelinAge* framework (Akinci D’Antonoli et al., 2023) and investigates whether incorporating **diagnostic information**—either indirectly through sampling or directly through model conditioning—can improve performance across heterogeneous clinical populations.

---

## Project Overview

**Task**  
Given paired T1- and T2-weighted brain MRI scans of infants, the model predicts one of **five discrete myelin development stages** defined by expert radiologists.

**Model**
- 2D EfficientNet-B0 backbone  
- Cross-entropy loss  
- Pretrained ImageNet weights loaded locally via the `timm` library  
- Five-fold cross-validation in the full experiments  

**Diagnosis-aware extensions**
1. **Diagnosis-aware sampling**: balances training batches across diagnosis groups.
2. **Diagnosis-conditioned prediction**: introduces diagnosis-specific logit offsets via learnable embeddings.

---

## Repository Structure

```

.
├── demo.py                     # End-to-end demo script (train + eval)
├── demo_dataset/               # Minimal dataset for reproducibility
│   ├── subjects/               # 18 example subjects (T1/T2 MRI)
│   └── meta_training.csv       # Metadata for demo subjects
├── MyelinAge/                  # Core codebase (adapted from original repo)
│   ├── classifier/
│   ├── libs/
│   ├── weights/                # Local EfficientNet-B0 pretrained weights
│   └── ...
├── requirements.txt
└── README.md

````

The demo dataset is intentionally small to ensure the code runs end-to-end on CPU in a few minutes.  
Results from the demo are **not intended to be statistically meaningful**, only illustrative.

---

## Installation

It is recommended to use a fresh Conda environment.

```bash
conda create -n myelinage python=3.9
conda activate myelinage
pip install -r requirements.txt
````

The demo runs on **CPU by default** for maximum reproducibility.
No external downloads are required: pretrained EfficientNet weights are loaded locally from `MyelinAge/weights/`.

---

## Running the Demo

The demo script trains and evaluates the model using **cross-validation on the reduced dataset**.

### Basic usage

```bash
python demo.py --mode baseline
```

### Available modes

| Mode           | Description                               |
| -------------- | ----------------------------------------- |
| `baseline`     | Standard 2D CNN, no diagnosis information |
| `sampling`     | Diagnosis-aware sampling only             |
| `conditioning` | Diagnosis-conditioned prediction only     |
| `both`         | Sampling + conditioning combined          |

Example:

```bash
python demo.py --mode both
```

---

## Notes on Results

* The demo dataset contains only **18 subjects**.
* As a result, accuracy and macro-F1 scores may be **0.0 or very low in individual folds**.
* This behavior is expected and does **not** indicate a bug.

Full experiments in the project report were run on the complete dataset using 5-fold cross-validation.

---

## Relation to the Original MyelinAge Paper

* This project reproduces **only the 2D CNN branch** of the original MyelinAge framework.
* The original paper uses an ensemble of 2D and 3D models; therefore, results here are **not directly comparable** to reported state-of-the-art numbers.
* The focus of this work is on **diagnostic heterogeneity and robustness**, rather than absolute performance.

---

## Acknowledgments

This work builds on the publicly released code and dataset from:

> Akinci D’Antonoli et al.,
> *Development and Evaluation of Deep Learning Models for Automated Estimation of Myelin Age*, 2023.

---

## Full-Dataset Training (SLURM / GPUs)

The demo is designed for CPU reproducibility, but the repository also contains SLURM scripts to reproduce the full-dataset 5-fold cross-validation experiments reported in the write-up by following these steps: 

(1) Download and place the full dataset
Download the publicly available dataset from Zenodo: https://zenodo.org/record/8055666

Organize the extracted data so it is available under: MyelinAge/data_prepared/brainage/data/

(2) Run training via SLURM (GPU cluster)

Baseline (no diagnosis awareness): use MyelinAge/trainCV.slurm

Diagnosis-aware models (sampling / conditioning / both): use MyelinAge/trainDIAG.slurm

(3) Outputs (checkpoints + logs)

All checkpoints and Lightning logs for the 5-fold CV runs are saved under: MyelinAge/lightning_results/brainage/classify_5_groups/

(4) Evaluation scripts (to reproduce report tables)

Baseline evaluation: MyelinAge/diagnosis_cv_eval.py

Diagnosis-aware evaluation (sampling / conditioning / both): MyelinAge/diagnosis_cv_eval_diag.py

Running the above training + evaluation pipeline on the full dataset produces the metrics and tables reported in the project report.

```