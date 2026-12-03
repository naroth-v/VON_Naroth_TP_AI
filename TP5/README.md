# TP5: CNNs and Inductive Bias (CIFAR-10)

**Course:** Artificial Intelligence (I4-AMS) — Week 5 Practical Work (ITC)

This project investigates **model architecture and inductive bias** in deep learning by comparing Multilayer Perceptrons (**MLPs**) against a **LeNet-5 Convolutional Neural Network** on the **CIFAR-10** image classification dataset using PyTorch.

---

## 📋 Overview & Experiments

1. **LeNet-5 Architecture (`make_cnn`):** Implemented LeNet-5 for 32 × 32 × 3 RGB images without padding (`62,006` trainable parameters).
2. **Training & Evaluation Pipeline:** Built modular PyTorch training (`train_one_epoch`) and evaluation (`evaluate`) loops using Cross-Entropy loss and SGD with momentum (`lr=0.01`, `momentum=0.9`, `weight_decay=5e-4`).
3. **Architecture Comparison (20 Epochs):** Compared validation accuracy across three architectures:
   - `MLP (w=128, d=3)` — `427,658` parameters
   - `MLP (w=128, d=7)` — `493,706` parameters
   - `LeNet-5` — `62,006` parameters
4. **Translation / Shift Robustness:** Evaluated the trained `MLP (128, 3)` and `LeNet-5` on validation images shifted horizontally by `k = 0, 1, ..., 8` pixels to the right with zero-padding.
5. **Random Pixel Permutation (10 Epochs):** Applied a fixed spatial permutation across all 32 × 32 pixel coordinates (preserving RGB channels) and retrained both `MLP (128, 3)` and `LeNet-5` to test spatial inductive bias.

---

## 📊 Key Results

### 1. Architecture Comparison (20 Epochs)

| Architecture | Parameters | Final Validation Accuracy |
| :--- | :---: | :---: |
| **MLP (`w=128, d=3`)** | 427,658 | 49.76% |
| **MLP (`w=128, d=7`)** | 493,706 | 45.70% |
| **LeNet-5 (CNN)** | **62,006** | **56.74%** |

* **Takeaway:** LeNet-5 outperforms both MLPs while using **~7× fewer parameters** because convolutional filters exploit 2D spatial locality and weight sharing. Increasing MLP depth (`d=3` → `d=7`) degrades performance due to harder optimization and overfitting without spatial inductive bias.

### 2. Horizontal Shift Sensitivity (`k = 0 ... 8` pixels)

| Shift (k) | 0 px | 1 px | 2 px | 3 px | 4 px | 5 px | 6 px | 7 px | 8 px |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **MLP (`128, 3`)** | 49.76% | 47.36% | 42.34% | 36.10% | 30.74% | 26.20% | 22.88% | 20.64% | 19.22% |
| **LeNet-5** | **56.74%** | **55.36%** | **53.06%** | **48.16%** | **42.86%** | **36.84%** | **28.94%** | **23.74%** | **20.70%** |

* **Takeaway:** LeNet-5 degrades more gracefully under small shifts due to shared convolutional kernels and pooling. However, it is not strictly shift-invariant because of stride-2 max-pooling aliasing, zero-padded boundary artifacts, and fixed spatial coordinates in the final fully connected layers.

### 3. Random Pixel Permutation (10 Epochs)

* **MLP (`128, 3`):** Retains nearly identical performance on permuted images because fully connected layers treat all input coordinates symmetrically without assuming spatial adjacency.
* **LeNet-5:** Suffers a sharp drop in accuracy because random pixel permutation destroys local 2D neighborhoods, violating the CNN's inductive bias of **spatial locality** and **translation equivariance**.

---

## 🛠️ Setup & Usage

### Requirements
* Python 3.8+
* `torch`, `torchvision`
* `numpy`, `pandas`, `matplotlib`, `tqdm`

### Running the Notebook
1. Clone this repository:
   ```bash
   git clone https://github.com<your-username>/<your-repo-name>.git
   cd <your-repo-name>
   ```
2. Install dependencies:
   ```bash
   pip install torch torchvision numpy pandas matplotlib tqdm
   ```
3. Open `TP5_CNN_LeNet_final_submission.ipynb` in Jupyter Notebook, VS Code, or Google Colab and run all cells.

---

## 📁 Repository Structure

```text
├── TP5_CNN_LeNet_final_submission.ipynb   # Main completed notebook with code, plots & analysis
└── README.md                              # Project documentation
```
