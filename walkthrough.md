# Walkthrough: Building a Custom CNN from Scratch

We built a complete binary image classification pipeline from scratch using PyTorch to identify AI-generated art vs. real/human-made art.

## Changes Made

We created four modular, documented files in the workspace:

1. **[dataset.py](file:///c:/Users/dheer/Documents/TU%20Darmstadt/Practicals/AIvsReal/dataset.py)**:
   - Scans the art folders, splits the dataset into **Train (80%)**, **Validation (10%)**, and **Test (10%)** sets.
   - **RAM caching optimization:** Since training on CPU can be bottlenecked by disk reads (decoding and resizing JPEGs from disk in every epoch), the dataset preloads and pre-resizes all images to $128 \times 128$ into RAM during initialization. This reduces epoch runtimes from ~2 minutes down to **less than 1 second**!

2. **[model.py](file:///c:/Users/dheer/Documents/TU%20Darmstadt/Practicals/AIvsReal/model.py)**:
   - Implements a custom Convolutional Neural Network (`CustomCNN`) with 4 convolutional blocks:
     $$\text{Conv2D} \rightarrow \text{BatchNorm} \rightarrow \text{ReLU} \rightarrow \text{MaxPool2D}$$
   - Flattens the final feature maps ($128 \times 8 \times 8 = 8192$ features) and passes them to a classification head:
     $$\text{Linear (8192 to 128)} \rightarrow \text{ReLU} \rightarrow \text{Dropout (0.5)} \rightarrow \text{Linear (128 to 1)} \rightarrow \text{Sigmoid}$$
   - Includes a standalone execution mode that prints layer-by-layer tensor dimensions to help you learn how shapes transform through Conv and Pool layers.

3. **[train.py](file:///c:/Users/dheer/Documents/TU%20Darmstadt/Practicals/AIvsReal/train.py)**:
   - Implements manual training and validation loops with step-by-step educational logging.
   - Uses Binary Cross Entropy (`nn.BCELoss`) and `Adam` optimizer (learning rate $0.0003$).
   - Saves model weights to `custom_model.pth` and exports training performance curves.
   - *Fix:* Replaced `.squeeze()` with `.view(-1)` on logits to prevent size mismatch failures when the final batch has only 1 image.

4. **[predict.py](file:///c:/Users/dheer/Documents/TU%20Darmstadt/Practicals/AIvsReal/predict.py)**:
   - Preprocesses individual images and uses the model to predict the class along with a confidence percentage.

---

## Validation & Results

### 1. Training Curves
The loss decreases steadily, and training accuracy reaches **84.06%**, indicating that the network successfully learns patterns to separate the two image types.

![Training Loss and Accuracy Curves](C:\Users\dheer\.gemini\antigravity-ide\brain\7f3bafd8-c701-4b3e-91c0-9e52f2bf68a8\training_curves.png)

### 2. Unseen Test Set Metrics
We evaluated the model on a separate test set of 98 images that the model never saw during training.

- **Accuracy**: **70.41%**
- **Precision**: **72.22%** (Of all images predicted as AI, 72.22% were actually AI)
- **Recall**: **73.58%** (Of all actual AI images in the test set, 73.58% were detected)
- **F1-Score**: **72.90%** (Harmonic mean of precision and recall)

**Confusion Matrix**:
```text
                   Actual RealArt   Actual AiArt
Predicted RealArt:      30             14          
Predicted AiArt:        15             39          
```

---

## How to Run & Explore

### 1. Visualize Layer Shapes
Run the model script directly to print how a mock batch of shape `[4, 3, 128, 128]` transforms:
```powershell
conda run -n learn python model.py
```

### 2. Train the Network
To train the network again (or customize epochs and learning rates):
```powershell
conda run -n learn python train.py --epochs 15 --batch_size 32 --lr 0.0003
```

### 3. Classify a Single Image
Run predictions on any image using the trained model:
```powershell
conda run -n learn python predict.py --image AiArtData/06as5rHi0sgG4W2Tq.png
```
```powershell
conda run -n learn python predict.py --image RealArt/0182.png
```
