# Walkthrough 2: Model Optimization & 4-Way Comparison

In this experiment, we performed a 4-way comparison of our CNN classification pipeline using a learning rate exponential decay factor ($\gamma$) of **0.97**.

We trained and compared the following four configurations over 12 epochs each:
1. **Baseline**: Sigmoid + Constant Learning Rate ($0.0003$)
2. **Softmax Only**: Softmax + Constant Learning Rate ($0.0003$)
3. **Decaying LR Only**: Sigmoid + Decaying Learning Rate (starting at $0.0003$, decaying by 3% each epoch)
4. **Both**: Softmax + Decaying Learning Rate

---

## Experimental Results

The models were evaluated on the unseen test set of 98 images. The performance metrics are summarized below:

| Metric | Baseline (Sigmoid/Const) | Softmax Only | Decaying LR Only | Both (Softmax/Decay) |
|---|---|---|---|---|
| **Accuracy** | **75.51%** | 65.31% | 67.35% | 64.29% |
| **Precision** | **77.36%** | 67.92% | **77.36%** | 71.43% |
| **Recall** | **77.36%** | 67.92% | 67.21% | 50.00% |
| **F1-Score** | **77.36%** | 67.92% | 71.93% | 58.82% |

### Key Observations:
- **Baseline performance is strong**: The **Baseline (Sigmoid, Const LR)** model achieved the highest test accuracy (**75.51%**) and F1-score (**77.36%**).
- **Effect of Decaying Learning Rate**: Adding learning rate decay restricts learning instability in the final epochs. Looking at the curves, models trained with a decaying learning rate show flatter, more stable validation loss curves toward the end of training. On the test set, **Decaying LR Only** achieved an accuracy of **67.35%** with a precision of **77.36%**, demonstrating that decay helps maintain a low rate of false positives (only 12 false positives, matching the baseline). 
- **Effect of Softmax vs. Sigmoid**: Moving to a 2-class Softmax structure with Cross-Entropy Loss (Softmax Only) yielded **65.31% accuracy**. When combined with learning rate decay, it resulted in **64.29% accuracy**.

---

## Validation Performance Curves

The validation loss and validation accuracy curves for all four configurations are plotted side-by-side below:

![Model Comparison Curves](C:\Users\dheer\.gemini\antigravity-ide\brain\07582872-485a-47d2-9c56-30e8072721f8\model_comparison.png)

---

## Confusion Matrices

### 1. Baseline (Sigmoid/Const)
```text
                   Actual RealArt   Actual AiArt
Predicted RealArt:      33             12          
Predicted AiArt:        12             41          
```

### 2. Softmax Only (Softmax/Const)
```text
                   Actual RealArt   Actual AiArt
Predicted RealArt:      28             17          
Predicted AiArt:        17             36          
```

### 3. Decaying LR Only (Sigmoid/Decay)
```text
                   Actual RealArt   Actual AiArt
Predicted RealArt:      25             20          
Predicted AiArt:        12             41          
```

### 4. Both (Softmax + Decay)
```text
                   Actual RealArt   Actual AiArt
Predicted RealArt:      38             25          
Predicted AiArt:        10             25          
```

---

## Modified Code Files

1. **[model.py](file:///c:/Users/dheer/Documents/TU%20Darmstadt/Practicals/AIvsReal/model.py)**: Added support for `use_softmax` in constructor and forward pass.
2. **[train.py](file:///c:/Users/dheer/Documents/TU%20Darmstadt/Practicals/AIvsReal/train.py)**: Integrated Cross-Entropy Loss, Exponential LR decay ($\gamma = 0.97$), and unique save paths.
3. **[predict.py](file:///c:/Users/dheer/Documents/TU%20Darmstadt/Practicals/AIvsReal/predict.py)**: Implemented inference for both Sigmoid and Softmax models.
4. **[compare_models.py](file:///c:/Users/dheer/Documents/TU%20Darmstadt/Practicals/AIvsReal/compare_models.py)**: Handles execution of the 4-way sequential benchmark.

---

## How to Run Inference

### Run inference using the Softmax model:
```powershell
conda run -n learn python predict.py --use-softmax --image AiArtData/06as5rHi0sgG4W2Tq.png
```
