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
The two networks are trained end to end on the *Labeled Faces in the Wild* (LFW) dataset to minimise pixel-wise reconstruction error.
The latent code is **245.76× smaller** than the input in dimensions (0.41 % of the original), and **61.4× smaller** in bytes.

---

## 🔬 Method

### Problem formulation

Let $x \in [0,1]^{128 \times 128 \times 3}$ be a normalised input image.
The autoencoder has two parameterised maps:

$$
f_\theta : \mathbb{R}^{128 \times 128 \times 3} \rightarrow \mathbb{R}^{200}, \qquad
g_\phi : \mathbb{R}^{200} \rightarrow \mathbb{R}^{128 \times 128 \times 3}
$$

The latent code is $z = f_\theta(x)$ and the reconstruction is $\hat{x} = g_\phi(z)$.
The parameters are learned by minimising the mean pixel-wise **binary cross-entropy** over $N = 49{,}152$ pixel values:

$$
\mathcal{L}(\theta, \phi) = -\frac{1}{N} \sum_{i=1}^{N} \Big[ x_i \log \hat{x}_i + (1 - x_i) \log (1 - \hat{x}_i) \Big]
$$

### Compression ratio

| Measure | Input image | Latent code | Ratio |
|:--|--:|--:|--:|
| 🔢 Dimensions | 128 × 128 × 3 = **49,152** | **200** | **245.76×** (0.41 %) |
| 💾 Bytes | 49,152 B (`uint8`) | 800 B (`float32`) | **61.4×** |

> [!NOTE]
> The byte figure assumes the latent vector is stored as raw `float32`.
> Quantising or entropy-coding the latent code would raise the ratio further. This notebook does neither.

---

## 🗂️ Dataset and Preprocessing

| Step | Detail |
|:--|:--|
| 📦 Source | [LFW deep-funneled](http://vis-www.cs.umass.edu/lfw/) images and `lfw_attributes.txt`, merged on person and image number |
| ✂️ Crop | 80 px removed from each border to keep the face region |
| 📐 Resize | 128 × 128 × 3 (RGB) |
| ⚖️ Normalise | Pixel values scaled to $[0, 1]$ (`/ 255`) |
| 🎲 Split | 20 % of the images are set aside and not used. The remaining 80 % are split 90 / 10 into train / validation (`random_state=42`) |

---

## 🏗️ Architecture

```mermaid
flowchart LR
    X["🖼️ Input<br/>128×128×3"]:::io --> E1["Conv 8<br/>64×64"]:::enc
    E1 --> E2["Conv 16<br/>32×32"]:::enc
    E2 --> E3["Conv 32<br/>16×16"]:::enc
    E3 --> E4["Conv 64<br/>8×8"]:::enc
    E4 --> E5["Conv 128<br/>4×4"]:::enc
    E5 --> E6["Conv 256<br/>2×2"]:::enc
    E6 --> Z(["🧬 Latent z<br/>200-d"]):::latent
    Z --> D0["Dense + Reshape<br/>2×2×256"]:::dec
    D0 --> D1["ConvT 128<br/>4×4"]:::dec
    D1 --> D2["ConvT 64<br/>8×8"]:::dec
    D2 --> D3["ConvT 32<br/>16×16"]:::dec
    D3 --> D4["ConvT 16<br/>32×32"]:::dec
    D4 --> D5["ConvT 16<br/>64×64"]:::dec
    D5 --> Y["🖼️ Output<br/>128×128×3"]:::io

    classDef io fill:#FFD43B,stroke:#B8860B,color:#000
    classDef enc fill:#4FC3F7,stroke:#0277BD,color:#000
    classDef latent fill:#E040FB,stroke:#6A1B9A,color:#fff
    classDef dec fill:#81C784,stroke:#2E7D32,color:#000
```

### 🔵 Encoder ($f_\theta$): 380,192 parameters

Each convolution uses a 2 × 2 kernel, stride 2, `same` padding and ELU activation, so every layer halves the spatial resolution.

| Layer | Output shape | Parameters |
|:--|:--|--:|
| Input | 128 × 128 × 3 | 0 |
| Conv2D (8) | 64 × 64 × 8 | 104 |
| Conv2D (16) | 32 × 32 × 16 | 528 |
| Conv2D (32) | 16 × 16 × 32 | 2,080 |
| Conv2D (64) | 8 × 8 × 64 | 8,256 |
| Conv2D (128) | 4 × 4 × 128 | 32,896 |
| Conv2D (256) | 2 × 2 × 256 | 131,328 |
| Flatten | 1,024 | 0 |
| **Dense (latent)** | **200** | 205,000 |

### 🟢 Decoder ($g_\phi$): 600,499 parameters

Each transposed convolution uses a 3 × 3 kernel, stride 2, `same` padding and ELU activation, so every layer doubles the spatial resolution.

| Layer | Output shape | Parameters |
|:--|:--|--:|
| Input (latent) | 200 | 0 |
| Dense | 1,024 | 205,824 |
| Reshape | 2 × 2 × 256 | 0 |
| Conv2DTranspose (128) | 4 × 4 × 128 | 295,040 |
| Conv2DTranspose (64) | 8 × 8 × 64 | 73,792 |
| Conv2DTranspose (32) | 16 × 16 × 32 | 18,464 |
| Conv2DTranspose (16) | 32 × 32 × 16 | 4,624 |
| Conv2DTranspose (16) | 64 × 64 × 16 | 2,320 |
| **Conv2DTranspose (3)** | **128 × 128 × 3** | 435 |

**Total trainable parameters: 980,691.**

---

## ⚙️ Training Configuration

| Hyperparameter | Value |
|:--|:--|
| 🎯 Loss | Binary cross-entropy |
| 🚀 Optimiser | Adam, learning rate $5 \times 10^{-4}$ |
| 🔁 Epochs | 1000 |
| 📦 Batch size | 256 |
| 🔀 Shuffle | Yes |
| 🖥️ Hardware | Google Colab, NVIDIA T4 GPU |

---

## 📊 Results

The last notebook cell compares **10 validation images** (top row) with their **reconstructions** (bottom row).
This lets you judge reconstruction quality by eye after training.

> [!NOTE]
> The saved notebook does not include a trained reconstruction figure or numeric metrics.
> Run the notebook to produce them.

---

## ▶️ How to Reproduce

1. Open `image_compression_3_0.ipynb` in [Google Colab](https://colab.research.google.com/) and select a GPU runtime.
2. Put `faces.zip` (LFW deep-funneled images plus `lfw_attributes.txt`) in the root of your Google Drive.
3. Run **all cells in order** (*Runtime → Run all*). The notebook mounts Drive, unzips the data, builds the models and trains.

> [!IMPORTANT]
> Run the cells top to bottom in one session.
> If the runtime restarts, re-run the data-loading cell (`data, _ = fetch_dataset()`) before the training cells.
> Otherwise you get `NameError: name 'data' is not defined`.

---

## ⚠️ Limitations and Future Work

> [!WARNING]
> - **Output activation:** the final decoder layer uses ELU, which can output values outside $[0, 1]$. A `sigmoid` output would suit the binary cross-entropy loss better.
> - **Layer naming:** the decoder's Dense layer has the same name as the encoder's (`encoder_dense_1`).
> - **No entropy coding:** the latent vector is not quantised or entropy-coded, so this is not yet a complete codec.
> - **No quantitative metrics:** PSNR, SSIM and bits-per-pixel are not reported. They are needed to compare against JPEG and other baselines.

---

## 🌍 Applications

Learned compression helps where **bandwidth is scarce**:

```mermaid
flowchart LR
    A["📷 Sender<br/>image"]:::io --> B["🔵 Encoder"]:::enc
    B -- "📡 200 numbers" --> C["🟢 Decoder"]:::dec
    C --> D["🖥️ Receiver<br/>reconstruction"]:::io

    classDef io fill:#FFD43B,stroke:#B8860B,color:#000
    classDef enc fill:#4FC3F7,stroke:#0277BD,color:#000
    classDef dec fill:#81C784,stroke:#2E7D32,color:#000
```

The sender keeps the encoder and the receiver keeps the decoder.
Only the 200-value latent code crosses the network, instead of the full 49,152-value image.

---

## 📚 References

1. G. E. Hinton and R. R. Salakhutdinov, "Reducing the Dimensionality of Data with Neural Networks," *Science*, 313(5786), 504–507, 2006.
2. G. B. Huang, M. Ramesh, T. Berg and E. Learned-Miller, "Labeled Faces in the Wild: A Database for Studying Face Recognition in Unconstrained Environments," University of Massachusetts, Amherst, Technical Report 07-49, 2007.
3. D. P. Kingma and J. Ba, "Adam: A Method for Stochastic Optimization," *ICLR*, 2015.
