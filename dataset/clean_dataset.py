"""
B2U AI 1.0 — Dataset Cleaning Pipeline
- Removes duplicate images using perceptual hashing (pHash)
- Removes images that are corrupted, too small, or wrong format
Run: python dataset/clean_dataset.py
Install: pip install imagehash
"""

import os
from PIL import Image
import imagehash

RAW_DIR   = "dataset/raw"
CLEAN_DIR = "dataset/clean"
MIN_SIZE  = (80, 80)
HASH_THRESHOLD = 8  # images with pHash distance <= this are duplicates

def clean_category(category):
    raw_cat   = os.path.join(RAW_DIR, category)
    clean_cat = os.path.join(CLEAN_DIR, category)
    os.makedirs(clean_cat, exist_ok=True)

    if not os.path.isdir(raw_cat):
        return 0, 0

    files = [f for f in os.listdir(raw_cat) if f.lower().endswith((".jpg", ".jpeg", ".png"))]
    seen_hashes = []
    kept = 0
    removed = 0

    for filename in files:
        src = os.path.join(raw_cat, filename)
        dst = os.path.join(clean_cat, filename)
        try:
            img = Image.open(src).convert("RGB")
            # Size check
            if img.size[0] < MIN_SIZE[0] or img.size[1] < MIN_SIZE[1]:
                removed += 1
                continue
            # Duplicate check via perceptual hash
            phash = imagehash.phash(img)
            is_dup = any(abs(phash - seen) <= HASH_THRESHOLD for seen in seen_hashes)
            if is_dup:
                removed += 1
                continue
            seen_hashes.append(phash)
            # Save to clean dir resized to 224x224 (standard for CNNs)
            img_resized = img.resize((224, 224), Image.LANCZOS)
            img_resized.save(dst, "JPEG", quality=95)
            kept += 1
        except Exception:
            removed += 1
            continue

    return kept, removed

def main():
    categories = sorted(os.listdir(RAW_DIR)) if os.path.isdir(RAW_DIR) else []
    print("=" * 50)
    print("B2U AI 1.0 — Dataset Cleaning Pipeline")
    print("=" * 50)
    total_kept = total_removed = 0
    for cat in categories:
        kept, removed = clean_category(cat)
        total_kept    += kept
        total_removed += removed
        print(f"  {cat:20s}  kept={kept:4d}  removed={removed:4d}")
    print(f"\n✅ Clean dataset ready: {total_kept} images, {total_removed} removed")
    print(f"📂 Saved to: {os.path.abspath(CLEAN_DIR)}")

if __name__ == "__main__":
    main()