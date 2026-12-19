import cv2
import os

# Current project folder
base_path = os.path.dirname(os.path.abspath(__file__))

folders = ["Bengin cases", "Malignant cases", "Normal cases"]

clahe = cv2.createCLAHE(
    clipLimit=2.0,
    tileGridSize=(8, 8)
)

for folder in folders:
    input_folder = os.path.join(base_path, folder)

    hist_output = os.path.join(base_path, folder + "_HistEQ")
    clahe_output = os.path.join(base_path, folder + "_CLAHE")

    os.makedirs(hist_output, exist_ok=True)
    os.makedirs(clahe_output, exist_ok=True)

    for filename in os.listdir(input_folder):
        if filename.endswith(('.png', '.jpg', '.jpeg', '.tif')):

            path = os.path.join(input_folder, filename)
            img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)

            if img is None:
                print(f"Skipped {filename}")
                continue

            hist_eq = cv2.equalizeHist(img)
            clahe_img = clahe.apply(img)

            cv2.imwrite(os.path.join(hist_output, filename), hist_eq)
            cv2.imwrite(os.path.join(clahe_output, filename), clahe_img)

    print(f"Done with {folder}")

print("All folders processed successfully.")
