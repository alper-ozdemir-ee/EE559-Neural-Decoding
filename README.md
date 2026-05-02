# Temporal Neural Decoding of Motor Cortex Signals

This repository contains the implementation of two deep learning architectures—a **Residual Multi-Layer Perceptron (Res-MLP)** and a **1-Dimensional Convolutional Neural Network (1D-CNN)**—designed to decode motor intent from multichannel neural spike trains. This project was developed for EE559 at the University of Southern California.

---

## 1. Project Overview

The objective is to map high-dimensional neural activity (96 channels of motor cortex electrophysiology) recorded from a non-human primate (NHP) to continuous 2D cursor velocities.

The models utilize a **200 ms history window** (10 bins of 20 ms each) to capture the temporal dynamics of movement.

---

## 2. Project Structure

```
├── data_processing.py   # Data extraction, preprocessing, and feature engineering
├── mlp.py               # Residual MLP model definition, training, evaluation
├── cnn.py               # 1D-CNN model definition, training, evaluation
├── Data/                # Raw MATLAB files (must be created manually)
└── processed_data/      # Generated .npy datasets after preprocessing
```

---

## 3. Installation & Dependencies

This project requires **Python 3.8+**.

Install dependencies with:

```bash
pip install torch numpy scipy scikit-learn matplotlib seaborn tqdm h5py
```

### Libraries Used

* **Deep Learning:** `torch`, `torch.nn`, `torch.optim`
* **Data Handling:** `numpy`, `scipy`, `h5py`, `scikit-learn`
* **Visualization:** `matplotlib`, `seaborn`
* **Utilities:** `tqdm`, `multiprocessing`

---

## 4. Execution Pipeline

### Step 1: Download the Dataset

1. Create a folder named `Data` in the root directory:

   ```bash
   mkdir Data
   ```

2. Download the **NHP Reaching Dataset** from Zenodo (Sabes et al., 2017).

3. Place all `.mat` files inside the `Data/` folder.

---

### Step 2: Run Data Preprocessing

Generate the processed dataset:

```bash
python data_processing.py
```

This script:

* Converts spike trains into firing rate representations
* Applies temporal binning (20 ms)
* Applies causal half-Gaussian smoothing
* Saves processed arrays into `processed_data/`

---

### Step 3: Train and Evaluate Models

#### Run the Residual MLP:

```bash
python mlp.py
```

#### Run the 1D-CNN:

```bash
python cnn.py
```

Both scripts will:

* Train the models
* Evaluate performance
* Generate metrics and plots

---

## 5. Evaluation Metrics

Models are evaluated using:

* **R² (Coefficient of Determination)**
* **PCC (Pearson Correlation Coefficient)**
* **RMSE (Root Mean Square Error)**
* **Inference Plots**

---

## 6. Summary of Results

The **1D-CNN outperformed the Res-MLP**, demonstrating superior ability to capture temporal dependencies in neural spike history. It achieved:

* Higher **R² scores**
* Better **directional tracking**
* More stable predictions over time

---

## 7. Author

**Alper Ozdemir**
University of Southern California
📧 [alperozd@usc.edu](mailto:alperozd@usc.edu)

---

## 8. License and Attribution

* **Dataset:**
  Sabes, P. N., et al. (2017).
  *Nonhuman Primate Reaching with Multichannel Sensorimotor Cortex Electrophysiology.*

* **Code:**
  Original implementation for EE559.
