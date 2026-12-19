import cv2
import os
import matplotlib.pyplot as plt

# Project folder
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
    graph_output = os.path.join(base_path, folder + "_Graphs")

    os.makedirs(hist_output, exist_ok=True)
    os.makedirs(clahe_output, exist_ok=True)
    os.makedirs(graph_output, exist_ok=True)

    for filename in os.listdir(input_folder):
        if filename.endswith(('.png', '.jpg', '.jpeg', '.tif')):

            path = os.path.join(input_folder, filename)
            img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)

            if img is None:
                continue

            # Process images
            hist_eq = cv2.equalizeHist(img)
            clahe_img = clahe.apply(img)

            # Save processed images
            cv2.imwrite(os.path.join(hist_output, filename), hist_eq)
            cv2.imwrite(os.path.join(clahe_output, filename), clahe_img)

            # Plot histograms
            plt.figure(figsize=(12, 6))

            plt.subplot(1, 3, 1)
            plt.hist(img.ravel(), bins=256)
            plt.title("Original")

            plt.subplot(1, 3, 2)
            plt.hist(hist_eq.ravel(), bins=256)
            plt.title("Histogram Equalized")

            plt.subplot(1, 3, 3)
            plt.hist(clahe_img.ravel(), bins=256)
            plt.title("CLAHE")

            plt.tight_layout()

            graph_name = filename.split('.')[0] + "_histogram.png"
            plt.savefig(os.path.join(graph_output, graph_name))
            plt.close()

    print(f"Done with {folder}")

print("All done.")