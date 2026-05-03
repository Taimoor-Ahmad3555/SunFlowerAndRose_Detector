import os

dataset_path = "dataset"
splits = ["train", "val", "test"]
classes = ["sunflower", "rose", "garbage"]

print("=== DATASET BALANCE ===")
for split in splits:
    split_dir = os.path.join(dataset_path, split)
    print(f"\n{split.upper()}:")
    for cls in classes:
        cls_dir = os.path.join(split_dir, cls)
        if os.path.exists(cls_dir):
            count = len(os.listdir(cls_dir))
            print(f"  {cls}: {count} images")
        else:
            print(f"  {cls}: directory not found!")
