# Project Design Document

## Fine-Tuning ResNet50 for Custom Image Classification

---

## 1. System Overview

This project implements transfer learning using a pre-trained Convolutional Neural Network (ResNet50) to perform multi-class image classification on a custom dataset.

The system follows a **two-phase training strategy**:

1. Feature Extraction (Frozen Base)
2. Fine-Tuning (Partial Unfreezing)

---

## 2. Architecture

### 2.1 Base Model

* Model: ResNet50 (pre-trained on ImageNet)
* Top Layer: Removed (`include_top=False`)
* Input Shape: (224, 224, 3)

---

### 2.2 Custom Head

The following layers are added on top of ResNet50:

* GlobalAveragePooling2D
* Dense (256 units, ReLU)
* Dropout (0.5)
* Dense (Number of classes, Softmax)

---

## 3. Workflow

### Step 1: Dataset Preparation

* Load dataset from directory
* Resize images → (224x224)
* Normalize (ResNet50 preprocessing)
* One-hot encode labels
* Split dataset:

  * Train: 70%
  * Validation: 15%
  * Test: 15%

---

### Step 2: Phase 1 – Feature Extraction

* Freeze all ResNet50 layers
* Train only custom head
* Optimizer: Adam
* Loss: Categorical Crossentropy

---

### Step 3: Phase 2 – Fine-Tuning

* Unfreeze last N layers (e.g., last 30 layers)
* Reduce learning rate
* Train entire model

---

## 4. Training Strategy

| Phase   | Trainable Layers   | Learning Rate |
| ------- | ------------------ | ------------- |
| Phase 1 | Top layers only    | 0.001         |
| Phase 2 | Partial base + top | 0.0001        |

---

## 5. Evaluation Metrics

* Accuracy
* Precision
* Recall
* F1-score
* Confusion Matrix

---

## 6. Visualization

* Training vs Validation Accuracy
* Training vs Validation Loss

---

## 7. Output

* Trained model (.h5 or .keras)
* Plots (PNG)
* Metrics report

---

## 8. Key Considerations

* Avoid overfitting (use dropout)
* Use early stopping
* Data augmentation recommended

---

## 9. Future Improvements

* Try EfficientNet / MobileNet
* Hyperparameter tuning
* Larger dataset

---
