# 🫁 Chest X-Ray Pneumonia Detection using Vision Transformer (ViT)

![Python](https://img.shields.io/badge/Python-3.9%2B-blue?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.x-EE4C2C?logo=pytorch&logoColor=white)
![Transformers](https://img.shields.io/badge/HuggingFace-Transformers-yellow?logo=huggingface&logoColor=white)
![License](https://img.shields.io/badge/License-MIT-green)
![Dataset](https://img.shields.io/badge/Dataset-Kaggle-20BEFF?logo=kaggle&logoColor=white)

> A deep learning pipeline that detects **pneumonia** from chest X-ray images using a fine-tuned **Vision Transformer (ViT)** model. Built by the **DS Tigers** team as part of a deep learning course project.

---

## 📋 Table of Contents

- [About](#about)
- [Dataset](#dataset)
- [Model Architecture](#model-architecture)
- [Project Structure](#project-structure)
- [Setup & Installation](#setup--installation)
- [How to Run](#how-to-run)
- [Results](#results)
- [Team](#team)
- [License](#license)

---

## 📖 About

Pneumonia is a life-threatening lung infection that affects millions of people worldwide. Early and accurate detection from chest X-rays is critical for timely treatment. This project applies a **Vision Transformer (ViT)** — a state-of-the-art image classification architecture — to the binary classification problem of distinguishing **NORMAL** vs **PNEUMONIA** chest X-rays.

Key highlights:
- Fine-tuned `vit_tiny_patch16_224` from the [timm](https://github.com/huggingface/pytorch-image-models) library.
- Trained with mixed-precision (AMP) for efficiency.
- Includes data augmentation (random flips, rotations).
- Visualizes training loss and validation accuracy curves.
- Evaluation with confusion matrix and classification report.

---

## 🗂️ Dataset

We use the [Chest X-Ray Images (Pneumonia)](https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia) dataset from Kaggle.

| Split       | NORMAL | PNEUMONIA |
|-------------|--------|-----------|
| Train       | 1,341  | 3,875     |
| Validation  | 8      | 8         |
| Test        | 234    | 390       |

> ⚠️ The dataset is **not included** in this repository due to its large size. Download it via the Kaggle CLI (see [Setup](#setup--installation)).

---

## 🧠 Model Architecture

```
Input Image (224×224 RGB)
        ↓
  Patch Embedding (16×16 patches)
        ↓
  Transformer Encoder (ViT-Tiny)
        ↓
  Classification Head
        ↓
  Output: NORMAL | PNEUMONIA
```

- **Base Model**: `vit_tiny_patch16_224` (pretrained on ImageNet)
- **Framework**: PyTorch + timm + HuggingFace Transformers
- **Optimizer**: Adam (lr = 1e-4)
- **Loss**: CrossEntropyLoss
- **Training**: 10 epochs with mixed-precision (AMP)

---

## 📁 Project Structure

```
chest-xray-pneumonia-detection-vit/
│
├── chest_xray_pneumonia_vit.ipynb   # Main training & evaluation notebook
├── requirements.txt                  # Python dependencies
├── .gitignore                        # Files excluded from git
└── README.md                         # Project documentation
```

---

## ⚙️ Setup & Installation

### 1. Clone the Repository

```bash
git clone https://github.com/karthikeya0221/chest-xray-pneumonia-detection-vit.git
cd chest-xray-pneumonia-detection-vit
```

### 2. Create a Virtual Environment

```bash
python3 -m venv venv
source venv/bin/activate   # On Windows: venv\Scripts\activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Download the Dataset

Set up your Kaggle API credentials ([instructions](https://www.kaggle.com/docs/api)):

```bash
mkdir -p ~/.kaggle
cp kaggle.json ~/.kaggle/
chmod 600 ~/.kaggle/kaggle.json

# Download & extract the dataset
kaggle datasets download -d paultimothymooney/chest-xray-pneumonia
unzip chest-xray-pneumonia.zip
```

---

## 🚀 How to Run

Open the notebook in **Jupyter** or **Google Colab**:

```bash
jupyter notebook chest_xray_pneumonia_vit.ipynb
```

Or upload to [Google Colab](https://colab.research.google.com/) for free GPU access.

Run all cells in order:
1. Install dependencies
2. Download & prepare dataset
3. Load & fine-tune the ViT model
4. Evaluate and visualize results

---

## 📊 Results

| Metric          | Score     |
|-----------------|-----------|
| Test Accuracy   | TBD       |
| Precision       | TBD       |
| Recall          | TBD       |
| F1-Score        | TBD       |

> Results will be updated after full training run. Training loss and validation accuracy curves are generated inside the notebook.

---

## 👥 Team

**DS Tigers** — Deep Learning Course Project

---

## 📄 License

This project is licensed under the [MIT License](LICENSE).

---

<p align="center">
  Made with ❤️ by DS Tigers | Deep Learning Course Project
</p>
