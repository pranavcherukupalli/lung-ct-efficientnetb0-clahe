import cv2
import os
import matplotlib.pyplot as plt

base_path = os.path.dirname(os.path.abspath(__file__))

folders = ["Bengin cases", "Malignant cases", "Normal cases"]

clahe = cv2.createCLAHE(
    clipLimit=2.0,
    tileGridSize=(8, 8)
)

for folder in folders:

    input_folder = os.path.join(base_path, folder)
    output_folder = os.path.join(base_path, folder + "_Combined")

    os.makedirs(output_folder, exist_ok=True)

    for filename in os.listdir(input_folder):

        if filename.endswith(('.png', '.jpg', '.jpeg', '.tif')):

            path = os.path.join(input_folder, filename)
            img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)

            if img is None:
                continue

            # Process
            hist_eq = cv2.equalizeHist(img)
            clahe_img = clahe.apply(img)

            # Create figure
            fig = plt.figure(figsize=(16, 10))

            # Images
            plt.subplot(2, 3, 1)
            plt.imshow(img, cmap='gray')
            plt.title("Original")
            plt.axis('off')

            plt.subplot(2, 3, 2)
            plt.imshow(hist_eq, cmap='gray')
            plt.title("Histogram Equalized")
            plt.axis('off')

            plt.subplot(2, 3, 3)
            plt.imshow(clahe_img, cmap='gray')
            plt.title("CLAHE")
            plt.axis('off')

            # Histograms
            plt.subplot(2, 3, 4)
            plt.hist(img.ravel(), bins=256)
            plt.title("Original Histogram")

            plt.subplot(2, 3, 5)
            plt.hist(hist_eq.ravel(), bins=256)
            plt.title("HistEq Histogram")

            plt.subplot(2, 3, 6)
            plt.hist(clahe_img.ravel(), bins=256)
            plt.title("CLAHE Histogram")

            plt.tight_layout()

            output_name = filename.split('.')[0] + "_combined.png"
            plt.savefig(os.path.join(output_folder, output_name))
            plt.close()

    print(f"Done with {folder}")

print("All combined reports generated.")