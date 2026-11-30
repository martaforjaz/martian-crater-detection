# Martian Crater Detection and Segmentation

Manual crater counts are slow and can vary by observer. Classification prioritizes image patches for review, while segmentation estimates where each crater lies.

## Project

Compared traditional classifiers and a CNN on 48 × 48 image patches, then evaluated pixel-level segmentation with U-Net. Used augmentation and class weighting to address imbalanced labels. The course CV reports 0.829 macro-F1 for CNN classification, and the group report records approximately 0.789 balanced accuracy on the segmentation validation set. Coursework at Instituto Superior Técnico, completed with João Leitão.

## Reproduce

Install the Python dependencies with `python -m pip install -r requirements.txt`. The scripts preserve the submitted training approaches. They require the original course-provided image arrays. See the data-loading calls in each script for filenames and the expected working directory. The original evaluation has not been rerun.

## Reported results

![Coursework metrics](figures/course-results.png)

The figure summarizes the original reported scores.
