# 🧠 Image Compression Using Convolutional Autoencoders

![Python](https://img.shields.io/badge/Python-3-3776AB?logo=python&logoColor=white)
![TensorFlow](https://img.shields.io/badge/TensorFlow-Keras-FF6F00?logo=tensorflow&logoColor=white)
![Colab](https://img.shields.io/badge/Google%20Colab-T4%20GPU-F9AB00?logo=googlecolab&logoColor=white)
![Dataset](https://img.shields.io/badge/Dataset-LFW%20Faces-8A2BE2)
![Compression](https://img.shields.io/badge/Compression-245.76%C3%97-2EA44F)
![Latent](https://img.shields.io/badge/Latent%20code-200--d-E34C26)

> **Learned lossy compression of 128 × 128 RGB face images into a 200-dimensional latent code, using a deep convolutional autoencoder.**

---

## 📄 Abstract

This project studies **learned image compression** using an autoencoder neural network.
A convolutional **encoder** maps a 128 × 128 × 3 face image (49,152 values) to a 200-dimensional latent vector.
A transposed-convolutional **decoder** then reconstructs the image from that vector.
The two networks are trained end to end on the *Labeled Faces in the Wild* (LFW) dataset to minimise pixel-wise binary cross-entropy.

### Compression ratio

| Measure | Input image | Latent code | Ratio |
|:--|--:|--:|--:|
| 🔢 Dimensions | 128 × 128 × 3 = **49,152** | **200** | **245.76×** (0.41 %) |
| 💾 Bytes | 49,152 B (`uint8`) | 800 B (`float32`) | **61.4×** |

---

## 🗂️ Dataset and Preprocessing

| Step | Detail |
|:--|:--|
| 📦 Source | [LFW deep-funneled](http://vis-www.cs.umass.edu/lfw/) images and `lfw_attributes.txt` |
| ✂️ Crop | 80 px removed from each border to keep the face region |
| 📐 Resize | 128 × 128 × 3 (RGB) |
| ⚖️ Normalise | Pixel values scaled to 0–1 (`/ 255`) |
| 🎲 Split | 20 % set aside; the remaining 80 % split 90 / 10 into train / validation (`random_state=42`) |

---

## 🏗️ Architecture

```mermaid
flowchart LR
    X["🖼️ Image<br/>128×128×3"]:::io --> E["🔵 Encoder<br/>6 × Conv2D"]:::enc
    E --> Z(["🧬 Latent<br/>200-d"]):::latent
    Z --> D["🟢 Decoder<br/>6 × Conv2DTranspose"]:::dec
    D --> Y["🖼️ Reconstruction<br/>128×128×3"]:::io

    classDef io fill:#FFD43B,stroke:#B8860B,color:#000
    classDef enc fill:#4FC3F7,stroke:#0277BD,color:#000
    classDef latent fill:#E040FB,stroke:#6A1B9A,color:#fff
    classDef dec fill:#81C784,stroke:#2E7D32,color:#000
```

- 🔵 **Encoder** (380,192 params): six stride-2 convolutions (8 → 256 filters) shrink the image to 2 × 2 × 256, then a Dense layer outputs the 200-d code.
- 🟢 **Decoder** (600,499 params): a Dense layer reshapes the code to 2 × 2 × 256, then six stride-2 transposed convolutions rebuild the 128 × 128 × 3 image.

---

## ⚙️ Training Configuration

| Hyperparameter | Value |
|:--|:--|
| 🎯 Loss | Binary cross-entropy |
| 🚀 Optimiser | Adam, learning rate 0.0005 |
| 🔁 Epochs | 1000 |
| 📦 Batch size | 256 |
| 🖥️ Hardware | Google Colab, NVIDIA T4 GPU |

---

## 📊 Results

The last notebook cell compares **10 validation images** (top row) with their **reconstructions** (bottom row).

> [!NOTE]
> The saved notebook does not include a trained reconstruction figure. Run the notebook to produce it.

---

## ▶️ How to Reproduce

1. Open `image_compression_3_0.ipynb` in [Google Colab](https://colab.research.google.com/) and select a GPU runtime.
2. Put `faces.zip` (LFW deep-funneled images plus `lfw_attributes.txt`) in the root of your Google Drive.
3. Run **all cells in order** (*Runtime → Run all*).

> [!IMPORTANT]
> If the runtime restarts, re-run the data-loading cell (`data, _ = fetch_dataset()`) before the training cells.
> Otherwise you get `NameError: name 'data' is not defined`.

---

## 🌍 Applications

Learned compression helps where **bandwidth is scarce**: the sender keeps the encoder, the receiver keeps the decoder, and only the 200-value latent code crosses the network instead of the full 49,152-value image.
