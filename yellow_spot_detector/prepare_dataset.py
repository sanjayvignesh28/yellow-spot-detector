import os
import shutil
import random

BASE = r"raw_data\New Plant Diseases Dataset(Augmented)\New Plant Diseases Dataset(Augmented)\train"
DEST = "dataset"

SEVERITY_MAP = {
    "healthy": ["Apple___healthy","Corn_(maize)___healthy","Tomato___healthy","Potato___healthy"],
    "mild": ["Tomato___Septoria_leaf_spot","Pepper,_bell___Bacterial_spot","Peach___Bacterial_spot"],
    "moderate": ["Tomato___Early_blight","Potato___Early_blight","Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot"],
    "severe": ["Tomato___Tomato_Yellow_Leaf_Curl_Virus","Tomato___Late_blight","Potato___Late_blight"],
}

TRAIN_RATIO = 0.70
VAL_RATIO   = 0.20
MAX_PER_CLASS = 600
random.seed(42)

def collect_images(folder_names):
    images = []
    for folder in folder_names:
        folder_path = os.path.join(BASE, folder)
        if not os.path.exists(folder_path):
            print(f"  [WARN] Folder not found: {folder}")
            continue
        for fname in os.listdir(folder_path):
            if fname.lower().endswith((".jpg", ".jpeg", ".png")):
                images.append(os.path.join(folder_path, fname))
    print(f"  Collected {len(images)} images")
    return images

def copy_images(images, split, severity):
    dest_folder = os.path.join(DEST, split, severity)
    os.makedirs(dest_folder, exist_ok=True)
    for i, src in enumerate(images):
        ext = os.path.splitext(src)[1]
        dest = os.path.join(dest_folder, f"{severity}_{split}_{i:04d}{ext}")
        shutil.copy2(src, dest)
    print(f"  Copied {len(images)} images to {split}/{severity}")

print("=" * 55)
print("  Yellow Spot Dataset Preparation")
print("=" * 55)

total_copied = 0
for severity, folders in SEVERITY_MAP.items():
    print(f"\n[{severity.upper()}]")
    all_images = collect_images(folders)
    if not all_images:
        print(f"  No images found — skipping.")
        continue
    random.shuffle(all_images)
    all_images = all_images[:MAX_PER_CLASS]
    n       = len(all_images)
    n_train = int(n * TRAIN_RATIO)
    n_val   = int(n * VAL_RATIO)
    train_imgs = all_images[:n_train]
    val_imgs   = all_images[n_train:n_train + n_val]
    test_imgs  = all_images[n_train + n_val:]
    print(f"  Split → Train: {len(train_imgs)}  Val: {len(val_imgs)}  Test: {len(test_imgs)}")
    copy_images(train_imgs, "train", severity)
    copy_images(val_imgs,   "val",   severity)
    copy_images(test_imgs,  "test",  severity)
    total_copied += n

print("\n" + "=" * 55)
print(f"  Done! Total images: {total_copied}")
print("  Dataset is ready in the 'dataset' folder.")
print("=" * 55)