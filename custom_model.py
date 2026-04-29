"""
custom_model.py — B2U AI 1.0 Loader and Inference
Loads the trained TensorFlow/Keras model and provides:
  - get_image_embedding(path): returns 128-dim numpy array
  - get_text_embedding(text): returns 512-dim numpy array via sentence-transformers
  - predict_category(path): returns predicted category string
"""

import os
import numpy as np
from PIL import Image

# ── Lazy imports so app doesn't crash if TF not installed ────────────────────
_tf = None
_text_model = None
_image_model = None
_class_names = None

B2U_MODEL_PATH   = "b2u_ai_1_0.h5"
B2U_EMBED_PATH   = "b2u_embedding_model.h5"
B2U_CLASSES_PATH = "b2u_class_names.json"
IMG_SIZE = (224, 224)


def _load_tf():
    global _tf
    if _tf is None:
        import tensorflow as tf
        _tf = tf
    return _tf


def _load_image_model():
    """Load the embedding extractor model. Called once, cached."""
    global _image_model
    if _image_model is None:
        tf = _load_tf()
        if not os.path.exists(B2U_EMBED_PATH):
            raise FileNotFoundError(
                f"B2U AI model not found at '{B2U_EMBED_PATH}'. "
                "Run: python dataset/train_model.py"
            )
        _image_model = tf.keras.models.load_model(B2U_EMBED_PATH)
        print("[B2U AI] Embedding model loaded.")
    return _image_model


def _load_text_model():
    """Load sentence-transformers for text embedding. Called once, cached."""
    global _text_model
    if _text_model is None:
        from sentence_transformers import SentenceTransformer
        _text_model = SentenceTransformer("all-MiniLM-L6-v2")  # fast, 384-dim
        print("[B2U AI] Text model loaded.")
    return _text_model


def _load_class_names():
    global _class_names
    if _class_names is None:
        import json
        if os.path.exists(B2U_CLASSES_PATH):
            with open(B2U_CLASSES_PATH) as f:
                _class_names = json.load(f)
        else:
            _class_names = []
    return _class_names


def preprocess_image(path):
    """Load and preprocess an image for the B2U model."""
    img = Image.open(path).convert("RGB").resize(IMG_SIZE, Image.LANCZOS)
    arr = np.array(img, dtype=np.float32) / 255.0
    return np.expand_dims(arr, axis=0)  # shape (1, 224, 224, 3)


def get_image_embedding(path):
    """
    Returns a 128-dim numpy array representing the image.
    This is the B2U AI 1.0 embedding (from the dense layer before the classifier).
    """
    model = _load_image_model()
    tensor = preprocess_image(path)
    embedding = model.predict(tensor, verbose=0)  # shape (1, 128)
    return embedding


def get_text_embedding(text):
    """
    Returns a 384-dim numpy array representing the text.
    Uses sentence-transformers 'all-MiniLM-L6-v2'.
    """
    model = _load_text_model()
    embedding = model.encode([text])  # shape (1, 384)
    return embedding


def predict_category(path):
    """
    Returns the predicted category string for an image.
    Uses the full classifier model (b2u_ai_1_0.h5).
    """
    tf = _load_tf()
    class_names = _load_class_names()
    if not class_names:
        return "unknown"

    if not hasattr(predict_category, "_full_model"):
        predict_category._full_model = tf.keras.models.load_model(B2U_MODEL_PATH)

    tensor = preprocess_image(path)
    probs = predict_category._full_model.predict(tensor, verbose=0)[0]
    idx = int(np.argmax(probs))
    confidence = float(probs[idx])
    category = class_names[idx] if idx < len(class_names) else "unknown"
    return category, confidence