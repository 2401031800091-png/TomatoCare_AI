# TomatoCare AI 🌿

**TomatoCare AI** is a modern, mobile-responsive web application built with **Streamlit** and **TensorFlow/Keras** that detects tomato leaf diseases using deep learning (**DenseNet121** transfer learning).

This project is designed around the existing notebook `tomato-leaf-disease-94-accuracy.ipynb` and is structured cleanly for a college AI project demo on both Windows laptops and Android smartphones.

---

## 📁 Project Structure

```text
TomatoCare_AI/
├── app.py                                 # Main Streamlit web application
├── train.py                               # Complete DenseNet121 training pipeline
├── disease_info.py                        # Agricultural info for all 10 supported classes
├── requirements.txt                       # Required Python packages
├── README.md                              # Setup, training, run & mobile guide
├── tomato-leaf-disease-94-accuracy.ipynb  # Original reference notebook (untouched)
├── model/                                 # Place trained tomato_model.keras / .h5 & class_names.json here
├── data/                                  # Place dataset train/ and val/ folders here
├── assets/
│   ├── logo.svg                           # TomatoCare AI vector logo
│   └── style.css                          # Responsive green-and-white theme stylesheet
├── utils/
│   ├── __init__.py
│   ├── image_utils.py                     # Validation, EXIF fix, OpenCV quality checks & preprocessing
│   ├── model_utils.py                     # Cached model loader & real inference engine
│   └── history_utils.py                   # Local CSV prediction history storage & stats
└── history/                               # Stores predictions.csv created at runtime
```

---

## 🔍 What Was Found in the Original Notebook

Inspecting `tomato-leaf-disease-94-accuracy.ipynb` revealed:

- **No saved model file** (`.h5` / `.keras`) and **no dataset** were included in the folder yet.
- **Architecture:** `DenseNet121(weights='imagenet', include_top=False, input_shape=(256, 256, 3), pooling='avg')` (frozen base) → `BatchNormalization` → `Dense(256, relu)` → `Dropout(0.35)` → `BatchNormalization` → `Dense(120, relu)` → `Dense(10, softmax)`
- **Image Size:** `256 × 256 × 3` (RGB)
- **Preprocessing:** Pixel normalization (`image / 255.0` → `[0, 1]`)
- **Optimizer & Loss:** `Adam(learning_rate=0.0001)` and `categorical_crossentropy`
- **Dataset:** 10,000 training images / 1,000 validation images across 10 classes (Kaggle `kaustubhb999/tomatoleaf` format)
- **Recorded Notebook Result:** Validation accuracy reached `94.40%` at Epoch 4 (`val_loss: 0.1587`) and evaluated at **`94.00%`** at Epoch 5 (`val_loss: 0.1775`).

> **Important Honesty Note:** TomatoCare AI **never** generates fake or random predictions. Until a real trained model is placed inside `model/`, the **Disease Detection** page validates and previews uploaded images and runs OpenCV photo quality checks, while clearly disabling disease prediction.

---

## ✅ Supported Classes (Exact Alphabetical Order)

`tf.keras.utils.image_dataset_from_directory(..., labels='inferred')` sorts folder names in **case-sensitive ASCII alphabetical order** (uppercase `T` before lowercase `h`):

| Index | Class Folder / Model Label | Display Name |
| :---: | :--- | :--- |
| 0 | `Tomato___Bacterial_spot` | Bacterial Spot |
| 1 | `Tomato___Early_blight` | Early Blight |
| 2 | `Tomato___Late_blight` | Late Blight |
| 3 | `Tomato___Leaf_Mold` | Leaf Mold |
| 4 | `Tomato___Septoria_leaf_spot` | Septoria Leaf Spot |
| 5 | `Tomato___Spider_mites Two-spotted_spider_mite` | Two-Spotted Spider Mite |
| 6 | `Tomato___Target_Spot` | Target Spot |
| 7 | `Tomato___Tomato_Yellow_Leaf_Curl_Virus` | Tomato Yellow Leaf Curl Virus (TYLCV) |
| 8 | `Tomato___Tomato_mosaic_virus` | Tomato Mosaic Virus (ToMV) |
| 9 | `Tomato___healthy` | Healthy Leaf |

When you train with `train.py`, the exact folder order is automatically saved to `model/class_names.json` so inference always matches training.

---

## 💻 Windows Installation Instructions

### Important Python Version Note
TensorFlow officially supports **Python 3.10 – 3.12** on Windows. If you only have Python 3.15 installed, TensorFlow cannot be installed inside Python 3.15.

Install **Python 3.11** (recommended) alongside your existing Python using `winget` in PowerShell:

```powershell
winget install -e --id Python.Python.3.11
```

Then create a virtual environment inside `TomatoCare_AI`:

```powershell
cd "C:\Users\DELL LATITUDE 5501\Desktop\TomatoCare_AI"
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

*(If PowerShell blocks `Activate.ps1`, run `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` once and retry.)*

---

## 📦 Dataset Requirements

Download the **Tomato Leaf Disease Dataset** (same dataset structure referenced in the notebook):

- Kaggle: `kaustubhb999/tomatoleaf` (10 classes, ~10,000 train + ~1,000 val images)

Extract it into the `data/` folder so the structure looks like this:

```text
TomatoCare_AI/
└── data/
    ├── train/
    │   ├── Tomato___Bacterial_spot/
    │   ├── Tomato___Early_blight/
    │   ├── Tomato___Late_blight/
    │   ├── Tomato___Leaf_Mold/
    │   ├── Tomato___Septoria_leaf_spot/
    │   ├── Tomato___Spider_mites Two-spotted_spider_mite/
    │   ├── Tomato___Target_Spot/
    │   ├── Tomato___Tomato_Yellow_Leaf_Curl_Virus/
    │   ├── Tomato___Tomato_mosaic_virus/
    │   └── Tomato___healthy/
    └── val/
        ├── Tomato___Bacterial_spot/
        └── ... (same 10 class folders)
```

---

## 🧠 Model Training Instructions

### Option A: Train Locally Using `train.py`
With your virtual environment activated and dataset placed in `data/`:

```powershell
python train.py --data_dir data --epochs 15 --batch_size 32
```

This script automatically saves:
- `model/tomato_model.keras` — Best model checkpoint (lowest `val_loss`)
- `model/class_names.json` — Exact class index order used during training
- `model/training_metrics.json` — Actual training and validation metrics
- `model/training_curves.png` — Accuracy and loss plot displayed on the **About** page

### Option B: Train on Kaggle (Free GPU) & Export
If your laptop does not have a dedicated GPU, run `tomato-leaf-disease-94-accuracy.ipynb` on Kaggle with GPU enabled, then add this cell at the end:

```python
import json

# Save trained model
model.save("tomato_model.keras")

# Save exact class names (run BEFORE mapping train_data with lambda)
# raw_train = tf.keras.utils.image_dataset_from_directory(...)
# with open("class_names.json", "w") as f:
#     json.dump(raw_train.class_names, f, indent=2)
```

Download `tomato_model.keras` (and `class_names.json`) from Kaggle Output and place them inside:

```text
TomatoCare_AI/model/
```

Refresh the Streamlit web app — the header badge will automatically switch to **Model Ready**.

---

## 🚀 Running the Streamlit Website

Activate your virtual environment and run:

```powershell
.\.venv\Scripts\Activate.ps1
streamlit run app.py
```

Open your browser at:
- `http://localhost:8501`

---

## 📱 Opening TomatoCare AI on an Android Mobile (Same Wi-Fi)

1. Connect your **Windows laptop** and **Android phone** to the **same Wi-Fi network** (or your phone's hotspot).
2. Find your laptop's local IPv4 address in PowerShell:
   ```powershell
   ipconfig
   ```
   Look for **IPv4 Address** under *Wireless LAN adapter Wi-Fi*, for example: `192.168.1.15`.
3. Start Streamlit so it listens on your local network:
   ```powershell
   streamlit run app.py --server.address 0.0.0.0 --server.port 8501
   ```
4. If Windows Defender Firewall asks for permission, allow **Python / Streamlit** on **Private networks**.
5. On your Android phone, open Chrome and visit:
   ```text
   http://192.168.1.15:8501
   ```
   *(Replace `192.168.1.15` with your actual IPv4 address.)*
6. You can now capture and upload tomato leaf photos directly from your phone camera!

---

## 🌐 Website Features

- **Home Page:** Branded header, live model status pill, hero banner, **Start Disease Detection** button, 4-step workflow, and feature highlights.
- **AI Disease Detection:** Upload JPG/JPEG/PNG images, EXIF auto-rotation for phone photos, 256×256 preprocessed preview, OpenCV photo quality checks, real cached model inference, confidence bar, top-3 predictions, full probability chart, and matched care guidance.
- **Disease Information:** Searchable, filterable encyclopedia covering symptoms, causes, prevention, and general care for all supported classes.
- **Prediction History:** Local CSV storage (`history/predictions.csv`), KPI summary cards, distribution chart, search filter, CSV export, and confirmed Clear History button.
- **About Page:** Model reference details, live system diagnostics, local training curves (when available), tech stack table, exact class index order, and limitations disclaimer.

---

## ⚠️ Limitations

- Trained models perform best on sharp, well-lit close-ups of a single tomato leaf.
- Accuracy can drop on cluttered field backgrounds, extreme shadows, or leaves showing multiple simultaneous conditions.
- Softmax models always pick one of their trained classes — uploading non-tomato leaves or unrelated objects will produce misleading outputs.
- Always confirm serious diagnoses (e.g., Late Blight, TYLCV, ToMV) with an agricultural extension specialist before chemical treatment.
