import os
import cv2

# Input folders
input_folders = [
    "Normal cases_CLAHE",
    "Benign cases_CLAHE",
    "Malignant cases_CLAHE"
]

# Resize every image
for folder in input_folders:

    # Create output folder
    output_folder = folder + "_224"
    os.makedirs(output_folder, exist_ok=True)

    print(f"\nProcessing {folder}...")

    for image in os.listdir(folder):

        input_path = os.path.join(folder, image)

        img = cv2.imread(input_path)

        if img is None:
            print(f"Couldn't read {image}")
            continue

        # Resize image
        resized = cv2.resize(img, (224, 224))

        output_path = os.path.join(output_folder, image)

        cv2.imwrite(output_path, resized)

    print(f"Finished {folder}")

print("\nAll images resized successfully!")