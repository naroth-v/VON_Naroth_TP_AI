# TP5: CNNs and Inductive Bias (CIFAR-10)

**Course:** Artificial Intelligence (I4-AMS) — Week 5 (ITC)

Comparison of Multilayer Perceptrons (**MLPs**) and **LeNet-5 (CNN)** on the **CIFAR-10** dataset using PyTorch.

## Tasks Completed

1. **LeNet-5 Model (`make_cnn`):** Built LeNet-5 for 32 × 32 × 3 RGB images (`62,006` parameters).
2. **Training & Evaluation:** Implemented `train_one_epoch` and `evaluate` using Cross-Entropy loss and SGD.
3. **Architecture Comparison:** Trained `MLP (128, 3)`, `MLP (128, 7)`, and `LeNet-5` for 20 epochs.
4. **Shift Test:** Tested `MLP (128, 3)` and `LeNet-5` on validation images shifted 0 to 8 pixels to the right.
5. **Permutation Test:** Shuffled pixel positions with a fixed random permutation and retrained both models for 10 epochs.

## Key Takeaways

* **Best Model:** **LeNet-5** outperforms both MLPs with ~7× fewer parameters by capturing local 2D spatial patterns.
* **Image Shifts:** **LeNet-5** handles small shifts better due to shared filters and pooling, though zero-padding and pooling stride prevent perfect shift invariance.
* **Pixel Permutation:** **MLP** accuracy stays nearly unchanged, while **LeNet-5** drops sharply because shuffling pixels destroys spatial locality.

## How to Run

1. Install dependencies:
   ```bash
   pip install torch torchvision numpy pandas matplotlib tqdm
   ```
2. Open `TP5_CNN_LeNet_Homework.ipynb` in Jupyter or Google Colab and run all cells.
