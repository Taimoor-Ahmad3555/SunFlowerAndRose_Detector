"""
diagnose.py
===========
Run this once to verify label ordering, model output shape, and dataset balance.
Usage:  python diagnose.py
"""
import os
import json

PROJECT = os.path.dirname(os.path.abspath(__file__))

print("=" * 60)
print("  DIAGNOSTIC REPORT")
print("=" * 60)

# ── 1. class_indices.json ──────────────────────────────────────
ci_path = os.path.join(PROJECT, "class_indices.json")
if os.path.exists(ci_path):
    with open(ci_path) as f:
        ci = json.load(f)
    print("\n[OK] class_indices.json FOUND:", ci)
    inv = {v: k for k, v in ci.items()}
    print("     Inverse mapping (index -> label):", inv)
else:
    print("\n[WARN] class_indices.json NOT FOUND")
    print("       This is the ROOT CAUSE of wrong predictions!")
    print("       Retrain with the updated main.py to create it.\n")

# ── 2. Model output shape ──────────────────────────────────────
model_path = os.path.join(PROJECT, "final_resnet50_model.keras")
if os.path.exists(model_path):
    from tensorflow.keras.models import load_model
    m = load_model(model_path)
    out = m.output_shape
    print(f"\n[INFO] Model output shape : {out}")
    print(f"[INFO] Model num_classes  : {out[-1]}")
    if out[-1] != 3:
        print("[WARN] Model was trained with", out[-1], "classes, but 3 are expected!")
        print("       Delete the old .keras files and RETRAIN.")
    else:
        print("[OK] Model has correct 3-class output layer.")
else:
    print("\n[WARN] final_resnet50_model.keras not found. Run main.py to train.")

# ── 3. Alphabetical folder order = Keras class indices ─────────
print("\n[INFO] Expected class_indices (alphabetical folder sort):")
for split in ["train", "val", "test"]:
    split_dir = os.path.join(PROJECT, "dataset", split)
    if not os.path.isdir(split_dir):
        print(f"  [MISSING] dataset/{split}/ directory not found!")
        continue
    folders = sorted([d for d in os.listdir(split_dir)
                      if os.path.isdir(os.path.join(split_dir, d))])
    print(f"\n  dataset/{split}/")
    for idx, folder in enumerate(folders):
        cls_path = os.path.join(split_dir, folder)
        imgs = [f for f in os.listdir(cls_path)
                if f.lower().endswith((".jpg", ".jpeg", ".png", ".bmp", ".webp"))]
        status = "[OK]" if len(imgs) > 0 else "[EMPTY!]"
        print(f"    index {idx} => \"{folder}\" => {len(imgs)} images {status}")

# ── 4. Hardcoded labels check in app.py ───────────────────────
print("\n[INFO] Checking app.py for hardcoded CLASS_LABELS...")
app_path = os.path.join(PROJECT, "app.py")
with open(app_path) as f:
    for i, line in enumerate(f, 1):
        if "CLASS_LABELS" in line and "=" in line and "[" in line:
            print(f"  Line {i}: {line.rstrip()}")
            print("  [WARN] This is hardcoded! Must be loaded from class_indices.json after retraining.")

print("\n" + "=" * 60)
print("  END OF REPORT")
print("=" * 60)
