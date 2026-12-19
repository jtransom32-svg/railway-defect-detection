# Railway Track Defect Detection: Classical Computer Vision vs. Transfer Learning

A small computer-vision project that classifies railway-track photos as **defective** or **non-defective**. It compares a classical OpenCV pipeline and an edge-density baseline with a fine-tuned **ResNet-18** in PyTorch, then audits *why* the model makes its decisions using Grad-CAM and an embedding-similarity check for data leakage.

> **Headline result:** ResNet-18 reached **81.8% test accuracy (18/22)** and caught **10 of 11** defective test images, compared with **68.2%** and **7 of 11** for the edge-density baseline.
>
> **Important caveat:** a near-duplicate check found that several test images are re-shots of scenes that also appear in the training set. These numbers therefore likely **overstate** performance on truly unseen track. See [Limitations](#limitations).

## Motivation

Automated rail inspection systems use cameras to flag possible defects for human review. This project explores the basic building blocks of such a system on a small public dataset: classical image processing, a simple rule-based baseline, transfer learning, and checks on whether the model is right for the right reasons.

## Dataset

[Railway Track Fault Detection](https://www.kaggle.com/salmaneunus/railway-track-fault-detection) (Kaggle), downloaded with `kagglehub`. The dataset is **not** included in this repository.

| Split      | Defective | Non defective | Total |
|------------|----------:|--------------:|------:|
| Train      | 149       | 150           | 299   |
| Validation | 31        | 31            | 62    |
| Test       | 11        | 11            | 22    |

- The classes are balanced, so chance accuracy is about 50%.
- Most images are handheld phone photos (4000×3000, in both orientations), across 36 distinct image sizes and many camera angles. At least one is a watermarked stock photo.
- Defective images cover several different defect types (missing bolts, joint gaps, displaced plates, misaligned rail). Non-defective images look like a more consistent photo session, and many show the same blue elastic rail clip.

The dataset's official Train/Validation/Test split was used throughout, so both models are scored on the same 22 test images.

## Method

### 1. Classical image processing (OpenCV)

Each image goes through the following steps:

1. **Resize** so the longest side is 800 px (`INTER_AREA`). This keeps filter sizes consistent across image sizes and avoids aliasing.
2. **Grayscale.** Edge detection relies on brightness changes, not color.
3. **CLAHE** (contrast-limited adaptive histogram equalization), which evens out harsh outdoor lighting tile by tile.
4. **Gaussian blur**, which suppresses gravel texture and noise before taking gradients.
5. **Canny edge detection**: Sobel gradients $G = \sqrt{G_x^2 + G_y^2}$, then non-maximum suppression, then hysteresis thresholding.

Four variants were compared on random training images:

| Variant | Preprocessing | Canny thresholds | Result |
|---|---|---|---|
| A | CLAHE + Gaussian 5×5 | fixed 50/150 | Dominated by ballast texture |
| B | CLAHE + Gaussian 5×5 | auto (median-based) | Less clutter, still noisy |
| **C** | **CLAHE + Gaussian 9×9** | **auto** | **Keeps rail, bolts and plates; suppresses most gravel** |
| D | Bilateral filter, no CLAHE | auto | Cleanest, but sometimes erased the defect itself |

Auto-Canny thresholds are set from each image's median brightness $m$: $\text{low} = (1-\sigma)m$ and $\text{high} = (1+\sigma)m$, with $\sigma = 0.33$. **Variant C** was selected.

![Canny variants](figures/canny_variants_seed2.png)

### 2. Non-ML baseline: edge density

The baseline computes each image's edge density, the fraction of pixels marked as edges by variant C, and fits a single threshold on the **training set only** (a decision stump). The learned rule is: *predict defective if edge density > 5.69%*.

![Edge density histogram](figures/edge_density_hist.png)

**Finding:** non-defective images cluster tightly at 2–7% edge density. Defective images split into an overlapping group and a high-density tail (8–16%). That tail mostly comes from wide shots of large defects, which include more ballast, ties and grass. The baseline therefore beats chance largely by detecting **how the photo was framed**, not the defect itself. This signal would disappear with a fixed inspection camera.

### 3. ResNet-18 transfer learning (PyTorch)

- An ImageNet-pretrained ResNet-18, with the final fully connected layer replaced by a 2-class output.
- **Augmentation (training only):** random resized crop (70–100% of the image area), horizontal flip, and color jitter.
- Inputs resized to 224×224 and normalized with ImageNet statistics. EXIF orientation is corrected when loading.
- Cross-entropy loss, AdamW (learning rate $10^{-4}$, weight decay $10^{-4}$), batch size 32, 15 epochs, trained on an RTX 5070 Laptop GPU.
- The best epoch was selected by **validation accuracy** (epoch 9). The test set was used once, for final scoring only.

![Training curves](figures/training_curves.png)

**Overfitting:** training accuracy reached 100% by epoch 8. Validation loss bottomed out at epoch 5 and then rose, even though validation accuracy stayed roughly flat. The rise means the model grew increasingly confident, including on the validation images it got wrong.

### 4. Auditing the model

- **Grad-CAM** on ResNet-18's final convolutional block (`layer4`) shows which image regions drove each prediction.
- **Embedding similarity:** cosine similarity between 512-dimensional ResNet features was used to find, for each test image, the most similar training image.

## Results

| Metric | Edge-density baseline | ResNet-18 |
|---|---:|---:|
| Validation accuracy ($n=62$) | 72.6% | 91.9%\* |
| **Test accuracy ($n=22$)** | **68.2%** (15/22) | **81.8%** (18/22) |
| Defect recall, test | 63.6% (7/11) | 90.9% (10/11) |
| Defect precision, test | 70.0% (7/10) | 76.9% (10/13) |
| False alarms on normal track, test | 3/11 | 3/11 |

\*The best of 15 epochs, chosen on this same validation set, so this figure is optimistic.

Test confusion matrices (rows = true class, columns = predicted class; order: normal, defective):

```
Baseline        ResNet-18
[[8 3]          [[ 8  3]
 [4 7]]          [ 1 10]]
```

**The main gain is in recall:** the CNN missed 1 defect where the baseline missed 4, with the same number of false alarms. For safety inspection, a missed defect is the costly error.

**Statistical caution:** with $n = 22$, the 95% confidence interval on 81.8% is roughly $\pm 16$ percentage points. In a paired comparison on the test set, the CNN was right where the baseline was wrong on 5 images, and the reverse on 2. McNemar's exact test gives $p \approx 0.45$, so the test set alone cannot establish the size of the gap. The CNN outperformed the baseline on both validation and test data, which supports the direction of the result.

![Test predictions](figures/test_predictions.png)

## What the analysis showed

- **Correct defect calls look right for the right reasons.** Grad-CAM highlights empty bolt holes, displaced plates and joint gaps.
- **For normal images, the model focuses on the rail clip.** That is plausible evidence, since a properly seated clip means the fastening is intact. A rusty, non-blue clip was still classified correctly but with lower confidence ($P(\text{def}) = 0.23$ vs. $\approx 0.00$), which suggests clip color contributes to the decision.
- **The three false alarms are side views of bolted rail joints.** Grad-CAM puts the evidence on the rail surface rather than on a specific defect, so the cause is inconclusive.
- **A spurious cue:** in one scene, Grad-CAM also highlights a piece of litter as evidence for "defective."
- **Data leakage:** the most similar training image for many test images is the *same physical object photographed again from a slightly different angle* (cosine similarity 0.91–0.98). Three test images are near-copies of each other, so the test set effectively contains about 20 distinct scenes.

![Grad-CAM](figures/gradcam_test.png)
![Nearest training neighbors](figures/nearest_train_neighbors.png)

## Limitations

- **Train/test leakage.** Near-duplicate scenes appear across the dataset's official splits. The reported CNN test accuracy is therefore likely optimistic for unseen track. The leakage favors the CNN, which can memorize scenes, over the single-threshold baseline, which cannot.
- **Small test set** (22 images, about 20 distinct scenes), so the confidence intervals are wide.
- **Non-representative images.** These are handheld photos with varied angles, framing and lighting, plus some stock photos. A real inspection system uses fixed cameras and controlled lighting.
- **Dataset confounds.** The classes differ in framing and in which components appear, and both the baseline and the CNN can exploit these differences.
- **Some labels are ambiguous.** Several "non-defective" rail joints closely resemble "defective" joint photos.

## Possible improvements

- **Group-aware splitting:** cluster near-duplicate images (for example, by embedding similarity) and keep each cluster in a single split, then retrain and re-evaluate.
- **Early stopping on validation loss**, and fewer epochs.
- **k-fold cross-validation** to get more reliable estimates from a small dataset.
- **Threshold tuning** to favor defect recall, at the cost of more false alarms.
- **Object detection or segmentation** (for example, a YOLO-style detector) to localize defects rather than only classify whole images.
- **More consistent data**, ideally from fixed-camera inspection imagery.

## Running it

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate    |    macOS/Linux: source .venv/bin/activate

# 1. Install PyTorch + torchvision with the CUDA build that matches your driver,
#    using the command from https://pytorch.org/get-started/locally/
# 2. Install the remaining packages
pip install -r requirements.txt
```

Then open `railway_defects.ipynb` (in Jupyter or VS Code) and run all cells. The dataset downloads automatically through `kagglehub`.

## Repository structure

```
railway_defects.ipynb   # full pipeline: data exploration, OpenCV, baseline, ResNet-18, analysis
figures/                # all figures referenced in this README
requirements.txt
```

## Tools

Python · NumPy · OpenCV · PyTorch / torchvision · scikit-learn · Matplotlib · Jupyter
