import tensorflow as tf

# Image settings
IMAGE_SIZE = (512, 512)
BATCH_SIZE = 32

# Load dataset
dataset = tf.keras.utils.image_dataset_from_directory(
    "Resized CLAHE Images",   # <-- Parent folder containing the 3 class folders
    labels="inferred",
    label_mode="int",
    image_size=IMAGE_SIZE,
    batch_size=BATCH_SIZE,
    shuffle=True,
    seed=42
)

print("=" * 50)
print("Dataset Loaded Successfully!")
print("Class Names:", dataset.class_names)
print("=" * 50)