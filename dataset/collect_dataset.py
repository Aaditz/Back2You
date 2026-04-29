"""
B2U AI 1.0 — Dataset Collection Pipeline (Bulletproof Version)
Downloads images safely with retry + rate-limit handling.
Run: python dataset/collect_dataset.py
"""

import os
import uuid
import time
import random
import requests
from PIL import Image
from io import BytesIO
from ddgs import DDGS   # ✅ updated library

# ── CONFIG ──────────────────────────────────────────────
IMAGES_PER_QUERY = 30
TARGET_PER_CATEGORY = 300
OUTPUT_DIR = "dataset/raw"
MIN_SIZE = (80, 80)
MAX_RETRIES = 3

# ── 10 Categories (UNCHANGED, YOUR VERSION) ─────────────
CATEGORIES = {

    "wallet": [
        "wallet", "leather wallet", "bifold wallet", "mens wallet",
        "brown wallet", "black wallet", "wallet on table", "lost wallet",
        "wallet on floor india"
    ],

    "phone": [
        "smartphone", "mobile phone", "iphone", "android phone",
        "samsung phone", "oneplus phone", "realme phone", "redmi phone",
        "phone on desk", "phone on floor", "lost phone india"
    ],

    "keys": [
        "key ring", "house keys", "car keys", "bike keys india",
        "royal enfield key", "scooter keys", "keychain", "bunch of keys",
        "keys on table", "lost keys india"
    ],

    "bag": [
        "backpack", "laptop backpack", "college backpack india",
        "school bag india", "asus tuf backpack", "wildcraft backpack",
        "skybags backpack", "american tourister backpack",
        "bag on chair", "lost backpack"
    ],

    "laptop": [
        "laptop computer", "macbook", "dell laptop", "hp laptop",
        "hp victus laptop", "asus tuf laptop", "lenovo laptop",
        "gaming laptop", "laptop on desk", "lost laptop"
    ],

    "earphones": [
        "earphones", "apple airpods", "realme earbuds", "noise earbuds",
        "boat earbuds", "boat earphones india", "bluetooth earbuds",
        "wireless earphones", "earbuds on table", "lost earbuds"
    ],

    "watch": [
        "wristwatch", "apple watch", "smartwatch", "noise smartwatch",
        "boat smartwatch", "fastrack watch", "digital watch",
        "analog watch", "watch on table", "lost watch"
    ],

    "id_card": [
        "student id card india", "college id card", "office id badge",
        "identity card", "university id card", "company id card",
        "lanyard id card", "id card on desk", "lost id card"
    ],

    "glasses": [
        "eyeglasses", "spectacles", "sunglasses", "reading glasses",
        "lenskart glasses", "frame glasses", "glasses on table",
        "lost glasses india"
    ],

    "water_bottle": [
        "water bottle", "milton bottle", "steel water bottle",
        "cello water bottle", "tupperware bottle india",
        "sipper bottle", "flask bottle", "water bottle on desk",
        "lost bottle"
    ],
}

# ── DOWNLOAD IMAGE ──────────────────────────────────────
def download_image(url, save_path):
    try:
        resp = requests.get(url, timeout=8, headers={"User-Agent": "Mozilla/5.0"})
        if resp.status_code != 200:
            return False

        img = Image.open(BytesIO(resp.content)).convert("RGB")

        if img.size[0] < MIN_SIZE[0] or img.size[1] < MIN_SIZE[1]:
            return False

        img.save(save_path, "JPEG", quality=90)
        return True

    except Exception:
        return False


# ── SAFE IMAGE SEARCH WITH RETRY ────────────────────────
def safe_search(ddgs, query):
    for attempt in range(MAX_RETRIES):
        try:
            results = list(ddgs.images(query, max_results=IMAGES_PER_QUERY))
            time.sleep(random.uniform(1.5, 3.0))  # 🔥 anti-rate-limit
            return results
        except Exception as e:
            print(f"  ⚠️ Error: {e} (retry {attempt+1})")
            time.sleep(5)  # wait longer before retry

    return []


# ── MAIN COLLECTION ─────────────────────────────────────
def collect_category(category, queries):
    cat_dir = os.path.join(OUTPUT_DIR, category)
    os.makedirs(cat_dir, exist_ok=True)

    existing = len(os.listdir(cat_dir))
    downloaded = 0

    print(f"  Existing images: {existing}")

    if existing >= TARGET_PER_CATEGORY:
        print(f"  ✅ Already enough images, skipping.")
        return 0

    with DDGS() as ddgs:
        while existing + downloaded < TARGET_PER_CATEGORY:

            for query in queries:
                if existing + downloaded >= TARGET_PER_CATEGORY:
                    break

                print(f"  🔍 Searching: '{query}'...")

                results = safe_search(ddgs, query)

                if not results:
                    continue

                for r in results:
                    if existing + downloaded >= TARGET_PER_CATEGORY:
                        break

                    url = r.get("image", "")
                    if not url:
                        continue

                    filename = f"{uuid.uuid4().hex}.jpg"
                    save_path = os.path.join(cat_dir, filename)

                    if download_image(url, save_path):
                        downloaded += 1

                    time.sleep(random.uniform(0.05, 0.15))  # 🔥 human-like delay

            # 🛑 Safety break
            if downloaded == 0:
                print("  ⚠️ No new images found, stopping to avoid infinite loop.")
                break

    print(f"  ✅ {category}: {downloaded} new images ({existing + downloaded} total)")
    return downloaded


# ── RUNNER ─────────────────────────────────────────────
def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    print("=" * 50)
    print("B2U AI 1.0 — Dataset Collection Pipeline (Bulletproof)")
    print("=" * 50)

    total = 0

    for category, queries in CATEGORIES.items():
        print(f"\n📁 Category: {category}")
        total += collect_category(category, queries)

    print(f"\n🎉 Done! Total images downloaded: {total}")
    print(f"📂 Saved to: {os.path.abspath(OUTPUT_DIR)}")


if __name__ == "__main__":
    main()