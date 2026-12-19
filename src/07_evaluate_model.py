import tensorflow as tf

# Load the saved model
model = tf.keras.models.load_model("lung_cancer_classifier.keras")

# Dataset settings
IMAGE_SIZE = (224, 224)
BATCH_SIZE = 32
SEED = 42

# Load ONLY the validation dataset
val_dataset = tf.keras.utils.image_dataset_from_directory(
    "Resized CLAHE Images",
    validation_split=0.2,
    subset="validation",
    seed=SEED,
    image_size=IMAGE_SIZE,
    batch_size=BATCH_SIZE
)

# Improve performance
AUTOTUNE = tf.data.AUTOTUNE
val_dataset = val_dataset.prefetch(AUTOTUNE)

# Evaluate
loss, accuracy = model.evaluate(val_dataset)

print("=" * 40)
print(f"Validation Accuracy: {accuracy*100:.2f}%")
print(f"Validation Loss: {loss:.4f}")
print("=" * 40)