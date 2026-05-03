# Project Size & Resource Planning

---

## 1. Dataset Size

### Recommended Minimum:

* Classes: 3–5
* Images per class: 200–500
* Total images: 1000–3000

### Ideal Dataset:

* Classes: 5–10
* Images per class: 500+
* Total: 5000–10000 images

---

## 2. Image Specifications

* Resolution: 224x224
* Format: JPG / PNG
* Channels: RGB

---

## 3. Compute Requirements

### Minimum (CPU)

* RAM: 8 GB
* Training Time: Very slow

### Recommended (GPU)

* GPU: 4GB+ VRAM
* RAM: 16 GB
* Training Time: Fast

---

## 4. Training Time Estimate

| Phase   | CPU       | GPU       |
| ------- | --------- | --------- |
| Phase 1 | 1–3 hours | 10–30 min |
| Phase 2 | 2–5 hours | 20–60 min |

---

## 5. Storage Requirements

* Dataset: 200MB – 2GB
* Model: ~100MB
* Outputs: ~50MB

---

## 6. Codebase Size

* Python Script: 300–600 lines
* Notebook: 20–40 cells

---

## 7. Dependencies

* TensorFlow / Keras
* NumPy
* Matplotlib
* scikit-learn

---

## 8. Complexity Level

* Difficulty: Intermediate → Advanced
* Concepts:

  * CNN
  * Transfer Learning
  * Fine-Tuning
  * Model Evaluation

---

## 9. Risk Factors

* Overfitting (small dataset)
* Wrong layer unfreezing
* Learning rate instability
* Poor dataset quality

---

## 10. Success Benchmark

* Accuracy > 80% (depends on dataset)
* Clear improvement after fine-tuning

---

