<p align="center"> <img src="figures/ct_scan_examples.png" alt="Representative lung CT images from the IQ-OTH/NCCD dataset across the Normal, Benign, and Malignant categories" width="760"> </p>

# Lung Cancer Classification from Computed Tomography Images Using CLAHE-Based Image Enhancement and EfficientNetB0 Transfer Learning

Pranav Cherukupalli · July 2026\
Research in Artificial Intelligence and Medical Imaging (conducted under faculty guidance)

This repository documents an end-to-end deep learning pipeline for classifying lung computed tomography (CT) images into three categories: Normal, Benign, and Malignant. The project investigates the combination of Contrast Limited Adaptive Histogram Equalization (CLAHE) for localized image contrast enhancement and transfer learning using an ImageNet-pretrained EfficientNetB0 architecture on the IQ-OTH/NCCD dataset. The primary objective is to implement, evaluate, and document a reproducible baseline workflow covering dataset inspection, image preprocessing, model training, and performance analysis using Python, TensorFlow, Keras, OpenCV, NumPy, Matplotlib, Pandas, and Scikit-learn.

## Research Overview

Lung cancer remains a leading cause of cancer-related mortality worldwide, and computed tomography (CT) is widely used to evaluate pulmonary abnormalities due to its cross-sectional structural detail. Analyzing large volumes of CT slices motivates computer-assisted image classification methods capable of learning hierarchical visual features directly from imaging data.

This study examines whether a standardized preprocessing and transfer-learning pipeline—specifically CLAHE-based contrast enhancement paired with a frozen EfficientNetB0 feature extractor—can establish a functional three-class classification baseline on a relatively small, imbalanced lung CT dataset. Histogram Equalization (HE) was studied theoretically for comparison of global versus localized contrast redistribution, but only CLAHE was implemented in the training pipeline.

The intended contribution of this work is a transparent, reproducible experimental workflow and critical baseline evaluation rather than a clinically deployable tool. This project is an experimental research prototype and is not a clinically validated diagnostic system.

## Dataset

This study uses the IQ-OTH/NCCD lung cancer dataset (Alyasriy & Al-Huseiny, 2023), originally collected at the Iraq-Oncology Teaching Hospital and the National Center for Cancer Diseases over a three-month period in fall 2019. The original dataset consists of 1,190 de-identified CT slices representing 110 cases (55 normal, 15 benign, and 40 malignant), acquired in DICOM format using a Siemens SOMATOM CT scanner (120 kV tube voltage, 1 mm slice thickness, window widths of 350–1200 HU, and window centers of 50–600 HU).

For the implemented pipeline, 1,082 processed images were organized into three class-specific directories:

| Class | Number of Images | Proportion |
| :--- | :---: | :---: |
| Normal | 409 | 37.8% |
| Benign | 119 | 11.0% |
| Malignant | 554 | 51.2% |
| Total | 1,082 | 100.0% |

The processed dataset exhibits substantial class imbalance, with the Benign category accounting for only 11.0% of the images compared with 37.8% for Normal and 51.2% for Malignant. Prior to resizing, inspection of the source images showed mixed resolutions (predominantly 512 × 512 pixels, with a small number of 506 × 331, 623 × 512, 801 × 512, and 511 × 404 pixel slices). All processed images were standardized to 224 × 224 pixels before model input.

The raw dataset is not redistributed in this repository; please obtain it directly from the original Mendeley Data source and adhere to its licensing and attribution terms: [IQ-OTH/NCCD Lung Cancer Dataset](https://doi.org/10.17632/bhmdr45bh2.4).

## Methodology

The implemented workflow follows ten sequential stages:

 1. **Dataset inspection:** Class folders were programmatically checked to verify file counts, formats, channel configurations, and image dimensions (`01_dataset_check.py` is referenced in the research paper appendix but is not currently present in `src/`).
 2. **Image preprocessing:** Source CT images were read programmatically via OpenCV and prepared separately from the original files to preserve source integrity.
 3. **Grayscale conversion:** Images were converted to single-channel grayscale representations prior to contrast enhancement.
 4. **CLAHE enhancement:** Contrast Limited Adaptive Histogram Equalization was applied using OpenCV to perform localized contrast enhancement across image tiles while limiting excessive histogram peak amplification.
 5. **Image resizing (224 × 224):** Enhanced images were resized to 224 × 224 pixels to match the input spatial dimensions required by EfficientNetB0.
 6. **Dataset loading:** Resized class directories were loaded using TensorFlow's `image_dataset_from_directory()` utility, automatically inferring integer labels from folder names with batching and shuffling enabled, and supplied as three-channel inputs (`224 × 224 × 3`) to match EfficientNetB0's expected input tensor shape.
 7. **Training and validation splitting:** The loaded dataset was partitioned into an 80% training subset and a 20% validation subset.
 8. **EfficientNetB0 transfer learning:** The pretrained EfficientNetB0 convolutional backbone was instantiated as a frozen feature extractor, paired with a three-class classification head.
 9. **Model training:** The compiled network was trained for 10 epochs with a batch size of 32 on the training subset while monitoring validation performance.
10. **Evaluation:** Baseline performance was evaluated on the held-out validation subset using accuracy and loss, and the trained model was saved locally in Keras format as `lung_cancer_classifier.keras`.

## Model Architecture

The classifier uses transfer learning based on EfficientNetB0 pretrained on ImageNet (Deng et al., 2009; Tan & Le, 2019). During the baseline experiment, the convolutional feature-extraction layers were kept frozen so that only the newly added classification head was updated during training.

| Stage | Layer / Operation |
| :--- | :--- |
| 1 | Input image (224 × 224 × 3) |
| 2 | Rescaling layer (pixel normalization) |
| 3 | EfficientNetB0 convolutional feature extractor (ImageNet-pretrained; frozen) |
| 4 | Global Average Pooling layer |
| 5 | Dense (fully connected) layer |
| 6 | Dropout layer (regularization) |
| 7 | Output Dense layer (3 units) |
| 8 | Softmax activation (Normal / Benign / Malignant probabilities) |

**Training Configuration:**

* **Optimizer:** Adam (Kingma & Ba, 2015)
* **Loss Function:** Sparse Categorical Cross-Entropy
* **Batch Size:** 32
* **Epochs:** 10
* **Train / Validation Split:** 80% / 20%
* **Environment:** Python 3.12 (`.venv` on macOS, managed via Homebrew) with TensorFlow, Keras, OpenCV, NumPy, Matplotlib, Pandas, and Scikit-learn

## Research Visualizations

### Image Enhancement Illustrations

<p align="center"> <img src="figures/clahe_comparison.png" alt="Example of CLAHE preprocessing applied to representative lung CT images" width="760"> </p>

*Figure 1. Representative CT images after CLAHE preprocessing as implemented in the classification pipeline.*

### Training Performance

<p align="center"> <img src="figures/training_validation_accuracy.png" alt="Training versus validation accuracy across 10 epochs" width="760"> </p>

*Figure 2. Training and validation accuracy across 10 epochs for the baseline EfficientNetB0 transfer-learning model.*

## Baseline Results

After 10 training epochs, the baseline model recorded the following metrics:

| Metric | Value |
| :--- | :---: |
| Training Accuracy (final epoch) | 51.85% |
| Validation Accuracy | 48.15% |
| Training Loss (final epoch) | 0.9637 |
| Validation Loss | 0.9419 / 0.9445\* |

*Note: The original manuscript reports two slightly different validation-loss values (`0.9419` and `0.9445`). Neither value has been silently selected; this metric remains flagged for verification against the original TensorFlow training logs.*

The observed validation accuracy of 48.15% should be interpreted cautiously. Given the class imbalance in the processed dataset, overall accuracy alone does not establish whether the model can reliably distinguish between all three categories. A majority-class baseline calculated using the actual validation subset would provide a more informative reference for comparison. Further evaluation using per-class precision, recall, F1-score, and a confusion matrix is necessary to assess classification performance more comprehensively.

### Limitations

* **Class imbalance:** Only 119 Benign images (11.0%) were present in the processed dataset, and no class weighting, oversampling, or undersampling was applied.
* **Dataset size and provenance:** The 1,082 slices originate from 110 cases collected at a single geographic cohort using Siemens SOMATOM scanners, limiting external generalizability.
* **Potential patient-level split overlap:** The dataset comprises individual CT slices derived from 110 cases. The 80/20 split performed on the loaded image dataset is not verified as an independent patient-level split; unless patient identities were explicitly grouped during splitting, slices from the same case could potentially appear in both training and validation subsets. Patient-level separation should be verified and enforced in future experiments.
* **Frozen feature extractor:** Keeping the ImageNet-pretrained EfficientNetB0 base frozen prevented domain-specific adaptation to thoracic CT imagery.
* **Absence of data augmentation:** No geometric or intensity augmentations were applied during training.
* **No controlled preprocessing comparison:** Because unenhanced and HE-enhanced images were not evaluated under identical conditions, this study cannot empirically confirm whether CLAHE improved accuracy.
* **Evaluation metrics:** Confusion matrices and per-class precision, recall, and F1-scores were not computed in the baseline experiment.

## Installation and Usage

Clone the repository and set up a Python 3.12 virtual environment:

```bash
git clone https://github.com/<your-username>/lung-cancer-classification.git
cd lung-cancer-classification

python3.12 -m venv .venv
source .venv/bin/activate

pip install -r requirements.txt
```

Obtain the IQ-OTH/NCCD dataset from Mendeley Data and organize the class directories locally. Ensure input/output directory paths inside each script match your local environment before executing the baseline pipeline scripts currently present in `src/`:

* `src/02_resize_images.py` — apply preprocessing and resize images to 224 × 224
* `src/03_load_dataset.py` — load resized class directories via TensorFlow
* `src/04_split_dataset.py` — partition dataset into 80/20 training and validation subsets
* `src/05_build_cnn.py` — construct the frozen EfficientNetB0 transfer-learning model
* `src/06_train_model.py` — train the model for 10 epochs (batch size 32) and save weights
* `src/07_evaluate_model.py` — evaluate validation accuracy and loss

*Note:* `01_dataset_check.py` is not currently present in `src/`. Additional scripts in `src/` (`08_fine_tune_model.py`, `file.py`, `new.py`, `plt.py`) are not part of the reported 48.15% baseline run.

## Repository Structure

```text
lung-cancer-classification/
├── README.md
├── docs/
│   ├── PROJECT_OVERVIEW.pdf
│   └── FULL_RESEARCH_PAPER.pdf
├── src/
│   ├── 02_resize_images.py
│   ├── 03_load_dataset.py
│   ├── 04_split_dataset.py
│   ├── 05_build_cnn.py
│   ├── 06_train_model.py
│   ├── 07_evaluate_model.py
│   ├── 08_fine_tune_model.py
│   ├── file.py
│   ├── new.py
│   └── plt.py
├── figures/
│   ├── ct_scan_examples.png
│   ├── clahe_comparison.png
│   └── training_validation_accuracy.png
├── results/
├── requirements.txt
└── .gitignore
```

## Links and Resources

* Project overview PDF: [docs/PROJECT_OVERVIEW.pdf](docs/PROJECT_OVERVIEW.pdf)
* Full research paper PDF: [docs/FULL_RESEARCH_PAPER.pdf](docs/FULL_RESEARCH_PAPER.pdf)
* Dataset source: [IQ-OTH/NCCD Lung Cancer Dataset (Mendeley Data)](https://doi.org/10.17632/bhmdr45bh2.4)
* Saved model: `lung_cancer_classifier.keras` (stored locally unless uploaded)

## References

1. Al-Yasriy, H. F., Al-Husieny, M. S., Mohsen, F. Y., Khalil, E. A., & Hassan, Z. S. (2020). Diagnosis of lung cancer based on CT scans using CNN. *IOP Conference Series: Materials Science and Engineering*, 928.
2. Alyasriy, H., & Al-Huseiny, M. (2023). The IQ-OTH/NCCD lung cancer dataset (Version 4). *Mendeley Data*. https://doi.org/10.17632/bhmdr45bh2.4
3. Deng, J., Dong, W., Socher, R., Li, L.-J., Li, K., & Fei-Fei, L. (2009). ImageNet: A large-scale hierarchical image database. *Proceedings of the IEEE Conference on Computer Vision and Pattern Recognition (CVPR)*.
4. Kingma, D. P., & Ba, J. (2015). Adam: A method for stochastic optimization. *Proceedings of the International Conference on Learning Representations (ICLR)*.
5. Pizer, S. M., et al. (1987). Adaptive histogram equalization and its variations. *Computer Vision, Graphics, and Image Processing*, 39(3), 355–368.
6. Sung, H., et al. (2021). Global cancer statistics 2020: GLOBOCAN estimates of incidence and mortality worldwide for 36 cancers in 185 countries. *CA: A Cancer Journal for Clinicians*, 71(3), 209–249.
7. Tan, M., & Le, Q. V. (2019). EfficientNet: Rethinking model scaling for convolutional neural networks. *Proceedings of the 36th International Conference on Machine Learning (ICML)*.
8. Zuiderveld, K. (1994). Contrast limited adaptive histogram equalization. In P. S. Heckbert (Ed.), *Graphics Gems IV* (pp. 474–485). Academic Press.