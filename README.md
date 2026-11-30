# Martian Crater Detection and Segmentation

I built this project with João Leitão for Machine Learning at Instituto Superior Técnico. Our goal was to detect impact craters in 48 × 48 terrain patches and segment their extent. In my verification runs on the recovered course data, the CNN reached **0.788 validation macro-F1** and the U-Net reached **0.778 validation balanced accuracy**.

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

The classifier uses a reproducible stratified split and float32 inputs. The segmenter uses synchronized image/mask flips, weighted sampling across all examples, and a binary cross-entropy plus Dice objective. The base width is configurable. A 16-channel base uses one quarter of the original channel width. Verification on the recovered course arrays gave **0.788 validation macro-F1** in a three-epoch classifier run and **0.778 validation balanced accuracy** in a 20-epoch U-Net run at width 16. The coursework figures below describe the original reported configurations.

## Reported results

![Coursework metrics](figures/course-results.png)

The figure summarizes the original reported scores.

![Verified validation metrics](figures/verification.svg)

[Vector figure](figures/verification.pdf) · [Measurements](figures/verification.json)

## Example and metrics

![Visual example and verification metrics](figures/example-and-metrics.svg)

Panel A uses a generated sample and its ground-truth outline. Panel B uses the recovered coursework data. [Vector PDF](figures/example-and-metrics.pdf). Figures follow [figures4papers](https://github.com/ChenLiu-1996/figures4papers) conventions.

[Generated demo arrays](figures/synthetic-example.npz) contain the inputs and masks used by the standalone demo.
