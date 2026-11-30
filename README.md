# Martian Crater Detection and Segmentation

I built this project with João Leitão for Machine Learning at Instituto Superior Técnico. Our goal was to detect impact craters in 48 × 48 terrain patches and segment their extent. My revised runs reached **0.836 validation macro-F1** for the CNN and **0.805 validation balanced accuracy** for the U-Net.

## Project

We compared traditional classifiers and a CNN on 48 × 48 image patches, then evaluated pixel-level segmentation with U-Net. We used augmentation and class weighting to address imbalanced labels. We reported in the coursework 0.829 macro-F1 for CNN classification, and the group report records approximately 0.789 balanced accuracy on the segmentation validation set.

## Reproduce

Run a standalone demonstration with generated crater-like images:

```sh
python -m pip install -r requirements.txt
python demo_data.py
python classify.py --data data/demo --epochs 1
python segment.py --data data/demo --epochs 1 --width 16
```

For the original course data, provide `Xtrain1.npy`, `Ytrain1.npy`, `Xtest1.npy` for classification and `Xtrain2_b.npy`, `Ytrain2_b.npy`, `Xtest2_b.npy` for segmentation. Pass the directory using `--data`. The course arrays are distributed separately.

## Portfolio revision

I use a stratified split for classification and synchronized image/mask flips for segmentation. I select classifier weights by validation macro-F1. For the earlier U-Net baseline, I selected weights by mean pixel IoU. With a 20-epoch budget for classification and a 35-epoch budget at width 16 for the earlier segmentation run, the validation metrics improved from **0.788 to 0.836** and **0.778 to 0.780**, respectively. The coursework figures below describe the original reported configurations.

```sh
python classify.py --data path/to/course-arrays --epochs 20 --batch-size 32
python segment.py --data path/to/course-arrays --epochs 60 --batch-size 16 --width 16 --compare-flips --calibrate-threshold --adaptive-training
```

I also compared plain inference with averaging the predictions for the original image and its horizontal and vertical flips. At width 16, averaging improved validation balanced accuracy from **0.7798 to 0.7858**. Width 24 gave **0.7858** after rounding, so I retained the smaller model in the reproduction command. In a subsequent training run, I tested seven thresholds. For the same checkpoint with flip averaging, choosing 0.35 instead of 0.50 raised validation balanced accuracy from **0.7892 to 0.7959**. I then searched the validation ROC curve for the threshold that maximized balanced accuracy. A threshold of **0.3092** with the same reflection average reached **0.7964**. Averaging eight square symmetries, including quarter-turn rotations, reached 0.7950 in a comparison run. The test masks are unlabeled. These scores describe performance on the validation split used for selection.

## Training comparison

I compared the previous U-Net with a training schedule that lowers the learning rate when validation crater-pixel IoU plateaus and restores the checkpoint with the best crater-pixel IoU. I tried widths 16 and 24 and tested brightness and contrast augmentation at width 16. I calibrated the prediction threshold by balanced accuracy and measured crater-pixel IoU at that same operating point.

The previous reference scored **79.64%** balanced accuracy and **55.43%** crater-pixel IoU. The best adaptive run by balanced accuracy scored **80.48%** and **56.64%**, respectively. I selected this run by validation balanced accuracy. I used the same validation images for calibration and comparison.

## Reported results

![Coursework metrics](figures/course-results.png)

The figure summarizes the original reported scores.

![Verified validation metrics](figures/verification.svg)

[Vector figure](figures/verification.pdf) · [Measurements](figures/verification.json)

## Example and metrics

![Visual example and verification metrics](figures/example-and-metrics.svg)

Panel A uses a generated sample and its ground-truth outline. Panel B compares the previous reference with the highest-balanced-accuracy adaptive training run on the same course validation split. [Vector PDF](figures/example-and-metrics.pdf). Figures follow [figures4papers](https://github.com/ChenLiu-1996/figures4papers) conventions.

[Generated demo arrays](figures/synthetic-example.npz) contain the inputs and masks used by the standalone demo.
