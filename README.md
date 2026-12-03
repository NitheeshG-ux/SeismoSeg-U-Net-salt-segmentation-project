# SeismoSeg: A U-Net Based Deep Learning Framework for Precise Salt Deposit Detection in Seismic Imagery

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-ee4c2c.svg)](https://pytorch.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.100+-009688.svg)](https://fastapi.tiangolo.com/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

> **Final Year Project**  
> **Department of Computer Science & Engineering**  
> **Team Members:**  
> - **Nitheesh G** [1AR23CS066]  
> - **Prajwal Hiremath** [1AR23CS075]  
> - **Sohan JM** [1AR23CS100]  
> - **Vijay Kumar** [1AR23CS119]  

---

## 1. Executive Summary & Problem Statement

Seismic reflection imaging is an indispensable geophysical exploration technique used in the petroleum and geothermal industries to map subsurface geological strata. A critical challenge in seismic interpretation is the **accurate identification and delineation of massive subterranean salt deposits (salt domes, diapirs, and flanks)**. 

Because rock salt has a much lower density and acoustic velocity profile compared to surrounding sedimentary rocks, it acts as an impermeable geological seal that traps hydrocarbons. However:
1. **Complex Topologies & Chaotic Facies:** Salt bodies exhibit complex boundary geometries, steep flanks, high boundary amplitude contrasts, and washed-out, chaotic internal acoustic reflections.
2. **High Acquisition Noise:** Seismic data is corrupted by random noise, coherent migration multiples, and diffraction artifacts.
3. **Manual Interpretation Bottleneck:** Traditional manual seismic interpretation by geophysicists is subjective, labor-intensive, time-consuming, and prone to human error.

**SeismoSeg** delivers an automated, end-to-end deep learning framework based on a customized **U-Net architecture with skip connections**, trained with a hybrid **Binary Cross-Entropy and Soft Dice loss function** ($\text{BCE} + \text{Dice}$) to generate pixel-level semantic segmentation masks of subsurface salt deposits.

---

## 2. Hypotheses Formulation

- **Null Hypothesis ($H_0$):** The proposed SeismoSeg framework using the U-Net architecture does not improve the accuracy and consistency of salt deposit detection and segmentation in seismic images compared with traditional manual baseline interpretation.
- **Alternative Hypothesis ($H_1$):** The proposed SeismoSeg framework using the U-Net architecture significantly improves the accuracy, boundary delineation, and consistency of salt deposit detection in seismic imagery.

*Experimental results on the unseen test dataset definitively reject $H_0$ in favor of $H_1$, achieving **94.17% mean IoU, 95.53% Dice coefficient, 97.19% pixel accuracy, and 0.9964 ROC-AUC**.*

---

## 3. System Architecture & Methodology

```
                   SEISMOSEG ARCHITECTURE WORKFLOW
 ┌─────────────────────────┐
 │ Seismic Reflection Data │ (Raw Grayscale PNGs, 101x101)
 └────────────┬────────────┘
              │
              ▼
 ┌─────────────────────────┐
 │ Preprocessing Pipeline  │ (Resizing to 64x64/128x128, Normalization [0,1],
 └────────────┬────────────┘  Stratified Train/Val/Test Splitting)
              │
              ▼
 ┌─────────────────────────┐
 │ Dynamic Augmentation    │ (Random Horizontal/Vertical Flips,
 └────────────┬────────────┘  Acoustic Contrast & Brightness Jitter)
              │
              ▼
 ┌─────────────────────────┐
 │   U-Net Segmentation    │ Encoder: 4 Downsampling Levels (Conv2D + BN + ReLU)
 │         Network         │ Bottleneck: High-level Feature Extraction
 └────────────┬────────────┘ Decoder: 4 Upsampling Levels + Skip Connections
              │
              ▼
 ┌─────────────────────────┐
 │ Hybrid Objective Loss   │ L_total = 0.5 * L_BCE + 0.5 * L_Dice
 └────────────┬────────────┘
              │
              ▼
 ┌─────────────────────────┐
 │   Evaluation & Output   │ Binary Masks, Continuous Heatmaps,
 └─────────────────────────┘ Overlays & Interactive FastAPI Web Dashboard
```

### 3.1 U-Net Network Specifications
- **Input Channels:** 1 (Grayscale seismic amplitude)
- **Output Channels:** 1 (Sigmoid probability of salt presence per pixel)
- **Encoder:** 4 consecutive double-convolution blocks with $3\times3$ kernel, stride 1, padding 1, batch normalization, and ReLU activations, followed by $2\times2$ Max Pooling. Channels scale: $1 \to 16 \to 32 \to 64 \to 128$.
- **Bottleneck:** Deep latent representation with 256 feature channels and spatial dropout ($p=0.3$).
- **Decoder:** 4 upsampling stages using transposed convolutions ($2\times2$, stride 2) concatenated with the corresponding high-resolution encoder features via **skip connections** to preserve high-frequency geological boundaries.
- **Total Parameters:** $1,942,289$ (100% trainable).

### 3.2 Loss Function Formulation
To address foreground-background class imbalance where salt only covers small localized regions:
$$\mathcal{L}_{\text{Dice}} = 1 - \frac{2 \sum (p \cdot y) + \epsilon}{\sum p + \sum y + \epsilon}$$
$$\mathcal{L}_{\text{BCE}} = -\frac{1}{N} \sum \left[ y \log(p) + (1 - y) \log(1 - p) \right]$$
$$\mathcal{L}_{\text{Combined}} = 0.5 \cdot \mathcal{L}_{\text{BCE}} + 0.5 \cdot \mathcal{L}_{\text{Dice}}$$

---

## 4. Experimental Results on Test Split

The model was rigorously evaluated on **90 unseen test seismic sections** using both standard computer vision metrics and the official Kaggle TGS competition multi-threshold benchmark:

| Metric | Score | Description |
|---|---|---|
| **Intersection over Union (IoU / Jaccard)** | **94.17%** | Spatial overlap between predicted salt and ground truth |
| **Dice Coefficient (F1-Score)** | **95.53%** | Harmonic mean of precision and recall |
| **Pixel Accuracy** | **97.19%** | Total percentage of correct pixel classifications |
| **Precision** | **95.75%** | True positive salt pixels / All predicted salt pixels |
| **Recall (Sensitivity)** | **97.14%** | True positive salt pixels / Actual ground truth salt pixels |
| **Specificity** | **96.73%** | True negative sediment pixels / Actual sediment pixels |
| **Kaggle TGS Multi-Threshold IoU** | **90.27%** | Mean IoU across thresholds $[0.50, 0.55, \dots, 0.95]$ |
| **ROC-AUC Score** | **0.9964** | Area under the Receiver Operating Characteristic curve |

### 4.1 Pixel Confusion Matrix (Held-out Test Dataset)
$$\text{Total Evaluated Pixels} = 368,640$$
- **True Positives (TP):** $112,626$ px ($30.55\%$)
- **True Negatives (TN):** $245,654$ px ($66.64\%$)
- **False Positives (FP):** $8,702$ px ($2.36\%$)
- **False Negatives (FN):** $1,658$ px ($0.45\%$)

All evaluation figures are generated and saved in `reports/`:
- `reports/loss_accuracy_curves.png`: Training vs Validation loss and metric curves.
- `reports/confusion_matrix.png`: Normalized confusion matrix heatmap.
- `reports/roc_curve.png`: ROC Curve showing 0.9964 AUC.
- `reports/sample_predictions.png`: Side-by-side qualitative visual grid.

---

## 5. Project Directory Structure

```
seismoseg/
├── data/
│   ├── raw/
│   │   ├── images/               # Grayscale seismic sections (.png)
│   │   ├── masks/                # Ground truth binary salt masks (.png)
│   │   └── metadata.csv          # Sample IDs, salt coverage %, depths
│   ├── processed/
│   │   └── splits.json           # Stratified train/val/test split indices
│   └── dataset_info.json         # Dataset dimensions, classes, statistics
├── src/
│   ├── __init__.py
│   ├── download_kaggle.py        # Kaggle TGS dataset automated fetcher
│   ├── generator.py              # Geophysical synthetic seismic generator
│   ├── dataset.py                # Preprocessing, caching, PyTorch DataLoaders
│   ├── model.py                  # SeismoSeg U-Net architecture
│   ├── losses.py                 # BCE-Dice hybrid loss function
│   ├── metrics.py                # IoU, Dice, Pixel Acc, TGS Metric, ROC-AUC
│   ├── train.py                  # Training pipeline with checkpointing
│   ├── evaluate.py               # Test evaluation and plot generation
│   └── predict.py                # Production inference engine
├── app/
│   ├── backend/
│   │   └── main.py               # FastAPI RESTful API server
│   └── frontend/
│       ├── index.html            # Geophysical dark-themed dashboard
│       ├── style.css             # Glassmorphic UI styling
│       └── app.js                # Dynamic sliders, dropzone, API client
├── saved_models/
│   ├── best_seismoseg_unet.pth   # Best model checkpoint weights
│   └── model_config.json         # Architecture & training hyperparameters
├── reports/
│   ├── evaluation_metrics.json   # Full numeric evaluation benchmark
│   ├── training_history.json     # Epoch-by-epoch loss & metric records
│   ├── loss_accuracy_curves.png  # Loss & IoU progression plot
│   ├── confusion_matrix.png      # Confusion matrix figure
│   ├── roc_curve.png             # ROC curve plot
│   └── sample_predictions.png    # Qualitative prediction grid
├── tests/
│   └── test_all.py               # Complete automated unit & integration suite
├── requirements.txt              # Production dependency specifications
├── run_app.py                    # One-command web application launcher
├── run_all.py                    # Master orchestrator script
└── README.md                     # Comprehensive project documentation
```

---

## 6. Installation & Execution Guide

### 6.1 Prerequisites & Installation
Ensure Python 3.10 or higher is installed. Clone the repository and install required packages:
```bash
cd seismoseg
pip install -r requirements.txt
```

### 6.2 Dataset Preparation
To fetch the official Kaggle TGS Salt dataset or generate the benchmark dataset:
```bash
python src/generator.py
```
*(If you have the Kaggle CLI configured, you can run `python src/download_kaggle.py` to extract `train.zip` directly).*

To build the stratified train/validation/test splits:
```bash
python src/dataset.py
```

### 6.3 Model Training
To train the U-Net architecture from scratch:
```bash
python src/train.py
```
The script will cache the dataset in memory, run the training epochs, and automatically save the best checkpoint to `saved_models/best_seismoseg_unet.pth`.

### 6.4 Model Evaluation & Visualizations
To evaluate on the held-out test split and render all publication plots:
```bash
python src/evaluate.py
```

### 6.5 Running Automated Tests
Run the comprehensive 7-part unit and integration test suite:
```bash
python tests/test_all.py
```

### 6.6 Launching the Web Application
Start the FastAPI server and interactive web dashboard:
```bash
python run_app.py
```
Open your browser and navigate to:
- **Interactive UI Dashboard:** `http://127.0.0.1:8000`
- **Interactive API Documentation (Swagger UI):** `http://127.0.0.1:8000/docs`

---

## 7. Interactive Web Application Features

1. **KPI Metric Banner:** Displays real-time model benchmark scores (IoU, Dice, Accuracy, ROC-AUC).
2. **Interactive Input Section:**
   - Drag-and-drop or file upload for custom seismic images.
   - Quick-Select Sample Gallery: Instantly test with preset geological cases (*Sedimentary Strata*, *Diapir Flank*, *Salt Dome Peak*, *Massive Salt Body*).
3. **Dynamic Controls:**
   - **Threshold Slider (0.10 to 0.90):** Adjusts segmentation decision boundary in real-time.
   - **Opacity Slider (0% to 100%):** Controls visual blending between the raw seismic profile and the predicted salt mask.
4. **4-Quadrant Visual Inspection Screen:**
   - Panel 1: Raw Seismic Reflection Profile
   - Panel 2: Deep Learning Predicted Binary Mask
   - Panel 3: Continuous Probability Heatmap (Jet colormap)
   - Panel 4: Composite Geological Overlay (with cyan boundary contours)
5. **Real-Time Diagnostics Card:** Delivers salt coverage area (%), mean model confidence, pixel volume, and automated geological verdict.
6. **Research Reports Tab:** In-app browser for inspecting training curves, confusion matrix, ROC curves, and test grids.

---

## 8. Limitations & Future Scope

1. **2D to 3D Seismic Volumes:** The current implementation processes 2D seismic profile sections. Future work can extend the architecture to **3D U-Net (Volumetric Convolutions)** to exploit spatial continuity across crossline and inline survey cubes.
2. **Attention & Residual Mechanisms:** Integrating Attention Gates (Attention U-Net) or Residual Connections (ResUNet) can further improve boundary delineation on subtle, low-contrast salt flanks.
3. **Multi-Task Learning:** Incorporating seismic depth estimation or facies classification alongside segmentation as auxiliary multi-task heads.
4. **Active Learning in Interpretation:** Allowing seismic interpreters to correct predictions in real-time with human-in-the-loop few-shot fine-tuning.
