# ATFPGT-multi: Multi-task Aquatic Toxicity Prediction

This is a PyTorch implementation of the paper "Multi-task aquatic toxicity prediction model based on multi-level features fusion."

ATFPGT-multi is a multi-task learning model designed for predicting aquatic toxicity across multiple datasets. The model combines molecular graph representations with molecular fingerprints to make accurate toxicity predictions for different species.

## Table of Contents

- [Features](#features)
- [Dependencies](#dependencies)
- [Installation](#installation)
- [Dataset Preparation](#dataset-preparation)
- [Training](#training)
- [Evaluation](#evaluation)
- [Model Architecture](#model-architecture)
- [Results](#results)

## Features

- Multi-task learning framework for aquatic toxicity prediction
- Graph neural network with attention mechanisms
- Integration of molecular fingerprints (Morgan, MACCS, RDKit)
- Cross-validation support
- Extensible architecture for adding new tasks

## Dependencies

All dependencies are listed in [requirements.txt](requirements.txt):

- Python 3.8+
- PyTorch 1.12+
- PyTorch Geometric 2.3+
- RDKit 2023.9+
- Scikit-learn 1.3+
- NumPy, Pandas, NetworkX

## Installation

1. Clone the repository:
   ```bash
   git clone <repository-url>
   cd ATFPGT-multi
   ```

2. Install the required dependencies:
   ```bash
   pip install -r requirements.txt
   ```

## Dataset Preparation

The model expects toxicity datasets in CSV format with SMILES representations and corresponding toxicity labels. The following datasets are supported:

- BS (Baseline Toxicity)
- RT (Ready Biodegradability)
- FHM (Fathead Minnow Toxicity)
- SHM (Sheepshead Minnow Toxicity)

Place your datasets in the `dataset/raw/` directory with appropriate names.

To process the datasets, run:
```bash
python molnetdata.py --moldata <dataset_name> --task clas
```

## Training

To train the model from scratch with default parameters:

```bash
python mtl_main.py --num_folds 5 --device cuda:0 --epoch 50
```

### Training Options

- `--num_folds`: Number of cross-validation folds (default: 5)
- `--device`: Computing device (default: cuda:0)
- `--epoch`: Number of training epochs (default: 50)
- `--batch_size`: Batch size for training (default: [87, 120, 90, 33])
- `--lr`: Learning rate (default: 0.0005)
- `--dropout`: Dropout ratio (default: 0.2)

## Evaluation

The model automatically evaluates performance during training. Final results are saved in the `log/` directory.

To visualize training progress, use:
```bash
python visualize_training.py
```

## Model Architecture

The ATFPGT-multi model consists of:

1. **Graph Neural Network (GNN) Encoder**: Processes molecular graph structures using GraphConv layers
2. **Attention Mechanism**: Applies multi-head attention to capture long-range dependencies
3. **Fingerprint Encoder**: Processes molecular fingerprints (Morgan, MACCS, RDKit)
4. **Task-specific Layers**: Separate output layers for each toxicity prediction task
5. **Feature Fusion**: Combines GNN and fingerprint representations

## Results

The model outputs performance metrics for each task including:
- Accuracy
- Precision
- Recall
- AUC (Area Under ROC Curve)

Cross-validation results are averaged across folds and saved in log files.


