import tensorflow as tf

IMAGE_SIZE = (512, 512)
BATCH_SIZE = 32
SEED = 42

# Load dataset
dataset = tf.keras.utils.image_dataset_from_directory(
    "Resized CLAHE Images",
    labels="inferred",
    label_mode="int",
    image_size=IMAGE_SIZE,
    batch_size=BATCH_SIZE,
    validation_split=0.2,
    subset="both",
    seed=SEED
)

train_dataset, val_dataset = dataset

print("=" * 50)
print("Training batches:", len(train_dataset))
print("Validation batches:", len(val_dataset))
print("=" * 50)

print("Classes:", train_dataset.class_names)