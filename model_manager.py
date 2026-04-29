"""
model_manager.py — Model Abstraction Layer for Back2You
Provides a unified interface regardless of which AI model is active.
Supports: 'clip' (OpenAI CLIP) and 'b2u' (B2U AI 1.0)
Admin can switch models at runtime via the admin dashboard.
Models are loaded lazily and cached — never reloaded on repeated calls.
"""

import numpy as np
from db import get_db_connection

# ── Active model cache ───────────────────────────────────────────────────────
# These are module-level singletons. Once loaded, they stay in memory.
_clip_loaded = False
_b2u_loaded  = False


def get_active_model_name():
    """Read the currently selected model from the database."""
    try:
        conn = get_db_connection()
        row = conn.execute(
            "SELECT value FROM app_settings WHERE key='active_model'"
        ).fetchone()
        conn.close()
        return row["value"] if row else "clip"
    except Exception:
        return "clip"   # safe default


def set_active_model(model_name):
    """Persist the model choice to the database."""
    if model_name not in ("clip", "b2u"):
        raise ValueError(f"Unknown model: {model_name}")
    conn = get_db_connection()
    conn.execute(
        "INSERT OR REPLACE INTO app_settings (key, value) VALUES ('active_model', ?)",
        (model_name,)
    )
    conn.commit()
    conn.close()
    print(f"[ModelManager] Active model set to: {model_name}")


def _get_clip():
    """Lazily import and return clip_model module."""
    global _clip_loaded
    import clip_model
    if not _clip_loaded:
        print("[ModelManager] CLIP model ready.")
        _clip_loaded = True
    return clip_model


def _get_b2u():
    """Lazily import and return custom_model module."""
    global _b2u_loaded
    import custom_model
    if not _b2u_loaded:
        print("[ModelManager] B2U AI 1.0 ready.")
        _b2u_loaded = True
    return custom_model


def get_image_embedding(path):
    """
    Get image embedding using the currently active model.
    Returns a numpy array.
    """
    model_name = get_active_model_name()
    if model_name == "b2u":
        return _get_b2u().get_image_embedding(path)
    else:
        return _get_clip().get_image_embedding(path)


def get_text_embedding(text):
    """
    Get text embedding using the currently active model.
    Returns a numpy array.
    """
    model_name = get_active_model_name()
    if model_name == "b2u":
        return _get_b2u().get_text_embedding(text)
    else:
        return _get_clip().get_text_embedding(text)


def cosine_similarity(a, b):
    """Compute cosine similarity between two flat numpy vectors."""
    a = a.flatten().astype(np.float32)
    b = b.flatten().astype(np.float32)
    denom = np.linalg.norm(a) * np.linalg.norm(b)
    if denom == 0:
        return 0.0
    return float(np.dot(a, b) / denom)


def compute_match_score(title1, desc1, img_path1, title2, desc2, img_path2):
    """
    Compute a match score (0.0 – 1.0) between two items.
    Combines text similarity (40%) and image similarity (60%).
    Falls back to text-only if images are missing.
    Uses whichever model is currently active in the database.
    """
    model_name = get_active_model_name()
    print(f"[ModelManager] Scoring with model: {model_name}")

    # Text similarity
    try:
        t1 = get_text_embedding(f"{title1} {desc1}")
        t2 = get_text_embedding(f"{title2} {desc2}")
        text_score = cosine_similarity(t1, t2)
    except Exception as e:
        print(f"[ModelManager] Text embedding error: {e}")
        text_score = 0.0

    # Image similarity
    img_score = None
    if img_path1 and img_path2:
        import os
        full1 = os.path.join("static", img_path1)
        full2 = os.path.join("static", img_path2)
        try:
            i1 = get_image_embedding(full1)
            i2 = get_image_embedding(full2)
            img_score = cosine_similarity(i1, i2)
        except Exception as e:
            print(f"[ModelManager] Image embedding error: {e}")

    if img_score is not None:
        score = 0.4 * text_score + 0.6 * img_score
    else:
        score = text_score

    return round(score, 4)