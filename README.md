# CNN Image Classifier for CIFAR-10

A deep learning project that implements a **3-layer Convolutional Neural Network (CNN)** using **PyTorch** for multi-class image classification on the **CIFAR-10** dataset. The model learns hierarchical image features through convolution, ReLU activation, max-pooling, and fully connected layers, achieving approximately **74.7% test accuracy**.

---

## Project Overview

This project demonstrates the complete deep learning workflow for image classification:

- Image preprocessing and normalization
- Building a custom CNN architecture
- Model training using mini-batch gradient descent
- Performance evaluation on unseen test data
- Multi-class classification across 10 object categories

The implementation is built from scratch using PyTorch without relying on pretrained models.

---

## Features

- Custom 3-layer CNN architecture
- Image normalization using torchvision transforms
- ReLU activation after every convolution layer
- Max-Pooling for spatial downsampling
- Fully connected classifier
- Cross-Entropy Loss for multi-class classification
- Adam optimizer for efficient training
- Test accuracy evaluation

---

## Dataset

**CIFAR-10**

The dataset contains **60,000 color images** of size **32 × 32 pixels**, divided into **10 classes**:

- Airplane
- Automobile
- Bird
- Cat
- Deer
- Dog
- Frog
- Horse
- Ship
- Truck

Dataset Split:

- Training Images: 50,000
- Test Images: 10,000

---

## Image Preprocessing

The following preprocessing steps were applied:

- Convert images to tensors
- Normalize pixel values from **[0,1]** to **[-1,1]**

```python
transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.5,0.5,0.5),
                         (0.5,0.5,0.5))
])
```

---

## CNN Architecture

### Convolutional Feature Extractor

| Layer | Output Channels | Operation |
|--------|-----------------|-----------|
| Conv2D | 32 | Kernel 3×3 + Padding |
| ReLU | - | Activation |
| MaxPool | - | 2×2 |
| Conv2D | 64 | Kernel 3×3 + Padding |
| ReLU | - | Activation |
| MaxPool | - | 2×2 |
| Conv2D | 128 | Kernel 3×3 + Padding |
| ReLU | - | Activation |
| MaxPool | - | 2×2 |

### Classifier

- Flatten
- Fully Connected (2048 → 256)
- ReLU
- Fully Connected (256 → 10)

---

## Training Configuration

| Parameter | Value |
|-----------|-------|
| Framework | PyTorch |
| Optimizer | Adam |
| Loss Function | CrossEntropyLoss |
| Epochs | 10 |
| Batch Size | 64 |

---

## Results

Training loss decreased consistently throughout training.

| Epoch | Training Loss |
|--------|---------------|
| 1 | 1.3702 |
| 2 | 0.9353 |
| 3 | 0.7564 |
| 4 | 0.6222 |
| 5 | 0.5107 |
| 6 | 0.4150 |
| 7 | 0.3307 |
| 8 | 0.2556 |
| 9 | 0.2006 |
| 10 | 0.1523 |

### Final Performance

- **Test Accuracy:** **74.7%**

---

## Project Structure

```
CNN-CIFAR10/
│
├── data/
├── CNN_for_CIFAR10.ipynb
├── README.md
```

---

## Technologies Used

- Python
- PyTorch
- Torchvision
- NumPy
- Jupyter Notebook

---

## Author

**Trisakha Sahoo**
