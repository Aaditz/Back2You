"""
B2U AI 1.0 — Model Training Script
Architecture: MobileNetV2 (pretrained ImageNet) + custom classification head
Output:
  - b2u_ai_1_0.h5          : Full classifier (for category prediction)
  - b2u_embedding_model.h5  : Embedding extractor (for matching, 128-dim output)

Run: python dataset/train_model.py
Install: pip install tensorflow
"""

import os
import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, Model
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.callbacks import ModelCheckpoint, EarlyStopping, ReduceLROnPlateau

CLEAN_DIR    = "dataset/clean"
MODEL_OUT    = "b2u_ai_1_0.h5"
EMBED_OUT    = "b2u_embedding_model.h5"
IMG_SIZE     = (224, 224)
BATCH_SIZE   = 64
EPOCHS       = 20
EMBED_DIM    = 128
SEED         = 42

def build_model(num_classes, embed_dim=128):
    """
    Build a transfer-learning model:
    MobileNetV2 base (frozen initially) → GlobalAveragePooling →
    Dense(256, relu) → BatchNorm → Dropout → Dense(embed_dim, relu) [EMBEDDING LAYER]
    → Dense(num_classes, softmax) [CLASSIFICATION HEAD]
    """
    base = MobileNetV2(weights="imagenet", include_top=False, input_shape=(*IMG_SIZE, 3))
    base.trainable = False  # freeze base initially

    inputs = tf.keras.Input(shape=(*IMG_SIZE, 3))
    x = base(inputs, training=False)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dense(256, activation="relu")(x)
    x = layers.BatchNormalization()(x)
    x = layers.Dropout(0.4)(x)
    embeddings = layers.Dense(embed_dim, activation="relu", name="embeddings")(x)
    outputs = layers.Dense(num_classes, activation="softmax", name="classifier")(embeddings)

    model = Model(inputs, outputs, name="B2U_AI_1_0")
    return model

def build_embedding_extractor(full_model):
    """Extract the sub-model that outputs embeddings (stops before classifier head)."""
    return Model(
        inputs=full_model.input,
        outputs=full_model.get_layer("embeddings").output,
        name="B2U_Embedding_Extractor"
    )

def main():
    print("=" * 50)
    print("B2U AI 1.0 — Training Pipeline")
    print("=" * 50)

    if not os.path.isdir(CLEAN_DIR):
        print(f"❌ Clean dataset not found at '{CLEAN_DIR}'.")
        print("   Run: python dataset/clean_dataset.py first")
        return

    # ── Data Augmentation ────────────────────────────────────────────────────
    # Augmentation prevents overfitting by artificially expanding the dataset
    train_datagen = ImageDataGenerator(
        rescale=1.0/255,
        rotation_range=20,
        width_shift_range=0.15,
        height_shift_range=0.15,
        zoom_range=0.15,
        horizontal_flip=True,
        brightness_range=[0.8, 1.2],
        validation_split=0.2,        # 80% train, 20% validation
    )

    train_gen = train_datagen.flow_from_directory(
        CLEAN_DIR,
        target_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        class_mode="categorical",
        subset="training",
        seed=SEED,
        shuffle=True,
    )

    val_gen = train_datagen.flow_from_directory(
        CLEAN_DIR,
        target_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        class_mode="categorical",
        subset="validation",
        seed=SEED,
        shuffle=False,
    )

    num_classes = len(train_gen.class_indices)
    class_names = list(train_gen.class_indices.keys())
    print(f"\n✅ Classes ({num_classes}): {class_names}")
    print(f"   Training samples:   {train_gen.samples}")
    print(f"   Validation samples: {val_gen.samples}\n")

    # ── Build Model ──────────────────────────────────────────────────────────
    model = build_model(num_classes, EMBED_DIM)
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=5e-4),
        loss="categorical_crossentropy",
        metrics=["accuracy"]
    )
    model.summary()

    # ── Callbacks ────────────────────────────────────────────────────────────
    callbacks = [
        ModelCheckpoint(MODEL_OUT, save_best_only=True, monitor="val_accuracy", verbose=1),
        EarlyStopping(monitor="val_accuracy", patience=6, restore_best_weights=True, verbose=1),
        ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=3, min_lr=1e-6, verbose=1),
    ]

    # ── Phase 1: Train with frozen base ──────────────────────────────────────
    print("\n── Phase 1: Training classification head (base frozen) ──")
    model.fit(
        train_gen,
        validation_data=val_gen,
        epochs=EPOCHS,
        callbacks=callbacks,
    )

    # ── Phase 2: Fine-tune top layers of MobileNetV2 ─────────────────────────
    print("\n── Phase 2: Fine-tuning (unfreezing top 30 layers) ──")
    base_model = model.layers[1]   # MobileNetV2 is layer index 1
    base_model.trainable = True
    # Unfreeze last 50 layers (better learning)
    for layer in base_model.layers[:-50]:
        layer.trainable = False

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-5),  # much lower LR for fine-tuning
        loss="categorical_crossentropy",
        metrics=["accuracy"]
    )

    model.fit(
        train_gen,
        validation_data=val_gen,
        epochs=10,
        callbacks=callbacks,
    )

    # ── Save Embedding Model ─────────────────────────────────────────────────
    print(f"\n✅ Full classifier saved: {MODEL_OUT}")
    embed_model = build_embedding_extractor(model)
    embed_model.save(EMBED_OUT)
    print(f"✅ Embedding extractor saved: {EMBED_OUT}")

    # ── Save class names mapping ─────────────────────────────────────────────
    import json
    with open("b2u_class_names.json", "w") as f:
        json.dump(class_names, f)
    print(f"✅ Class names saved: b2u_class_names.json")

    # ── Final Evaluation ─────────────────────────────────────────────────────
    loss, acc = model.evaluate(val_gen, verbose=0)
    print(f"\n📊 Final Validation Accuracy: {acc*100:.1f}%")
    print(f"📊 Final Validation Loss:     {loss:.4f}")

if __name__ == "__main__":
    main()