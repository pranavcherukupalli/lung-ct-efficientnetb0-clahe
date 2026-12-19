import tensorflow as tf

# ==============================
# PHASE 8 — FINE-TUNING
# ==============================

IMAGE_SIZE = (224, 224)
BATCH_SIZE = 32
SEED = 42

# ------------------------------
# 1. Load the trained model
# ------------------------------

model = tf.keras.models.load_model("lung_cancer_classifier.keras")

print("=" * 40)
print("Trained model loaded successfully")
print("Model:", model.name)
print("=" * 40)

# ------------------------------
# 2. Load the same dataset
# ------------------------------

train_dataset = tf.keras.utils.image_dataset_from_directory(
    "Resized CLAHE Images",
    validation_split=0.2,
    subset="training",
    seed=SEED,
    image_size=IMAGE_SIZE,
    batch_size=BATCH_SIZE
)

val_dataset = tf.keras.utils.image_dataset_from_directory(
    "Resized CLAHE Images",
    validation_split=0.2,
    subset="validation",
    seed=SEED,
    image_size=IMAGE_SIZE,
    batch_size=BATCH_SIZE
)

# ------------------------------
# 3. Find EfficientNetB0
# ------------------------------

base_model = None

for layer in model.layers:
    if isinstance(layer, tf.keras.Model):
        base_model = layer
        break

if base_model is None:
    raise ValueError("Could not find the EfficientNet base model.")

print("Base model found:", base_model.name)

# ------------------------------
# 4. Unfreeze only the last 20 layers
# ------------------------------

base_model.trainable = True

for layer in base_model.layers[:-20]:
    layer.trainable = False

# Keep BatchNormalization layers frozen
for layer in base_model.layers[-20:]:
    if isinstance(layer, tf.keras.layers.BatchNormalization):
        layer.trainable = False

print("Last 20 layers prepared for fine-tuning.")

# ------------------------------
# 5. Recompile with LOW learning rate
# ------------------------------

model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=1e-5),
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

# ------------------------------
# 6. Fine-tune
# ------------------------------

history = model.fit(
    train_dataset,
    validation_data=val_dataset,
    epochs=5
)

# ------------------------------
# 7. Save fine-tuned model
# ------------------------------

model.save("lung_cancer_classifier_finetuned.keras")

print("=" * 40)
print("Fine-tuning complete!")
print("Saved as: lung_cancer_classifier_finetuned.keras")
print("=" * 40)