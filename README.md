# Real Estate Price Prediction using Artificial Neural Networks

An ANN regression model that predicts real estate prices from a real-world Portuguese property listings dataset, with a full diagnostic pipeline covering preprocessing, architecture debugging, and optimizer comparison.

## Overview

This project builds and refines a feedforward Artificial Neural Network to predict property prices. It documents a full model-development cycle: an initial architecture that failed with exploding gradients, the fixes that stabilized it, and a final optimizer comparison (Adam vs RMSprop vs SGD).

## Dataset

Portugal real estate listings dataset, with mixed numeric and categorical features:
- **Numeric:** Parking, TotalArea, LivingArea, TotalRooms, NumberOfBathrooms
- **Categorical:** District, City, Type, EnergyCertificate, Elevator, Floor, ConstructionYear
- **Target:** Price (log-transformed due to heavy skewness)
- Split: 70% train / 20% validation / 10% test, stratified by price bins

## Preprocessing

- Missing values: median imputation (numeric), most-frequent imputation (categorical)
- Outlier handling: IQR-based capping on numeric features; log-transform on the target instead of removing outliers, to preserve high-price samples
- Feature scaling: StandardScaler on numeric features
- One-hot encoding for categorical features

## Model Development

| Stage | Architecture | Result |
|---|---|---|
| Initial | 3 Dense layers (128-64-32), ReLU, no regularization | Training failed — NaN loss from epoch 1 (exploding gradients) |
| Revised | Same depth + BatchNorm + Dropout + log-transformed target | Stable training, R² ≈ 0.71 on validation/test |
| Optimized | Leaky ReLU + L2 regularization + gradient clipping | Fixed dead neurons; training R² improved from -0.140 to +0.157 |

## Key Findings

- The initial ReLU-based network diverged due to unbounded activations combined with large, skewed target values — a concrete example of how architecturally "correct" networks can still fail without considering data scale.
- Log-transforming the target and adding Batch Normalization + Dropout resolved the instability.
- Leaky ReLU, L2 regularization, and gradient clipping together fixed a secondary issue: dead neurons and unstable optimization.
- **Adam** outperformed RMSprop and SGD, achieving the lowest test RMSE (0.672) and best R² (0.709).

## Final Results (Test Set)

| Metric | Value |
|---|---|
| RMSE | 0.676 |
| MAE | 0.440 |
| R² | 0.705 |

## Tech Stack

- TensorFlow / Keras
- scikit-learn (preprocessing pipelines, evaluation metrics)
- Pandas / NumPy
- Matplotlib


## Author

Khush Bakht Anwar

Department of Software Engineering, Fatima Jinnah Women University, Rawalpindi, Pakistan

Email: khushbakhtanwar052@gmail.com
