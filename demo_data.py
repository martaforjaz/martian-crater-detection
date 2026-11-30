"""Generate labeled synthetic impact-like features for a local smoke test."""

import argparse
from pathlib import Path

import numpy as np


def examples(count, rng):
    yy, xx = np.indices((48, 48))
    images = []
    masks = []
    labels = np.arange(count) % 2
    rng.shuffle(labels)
    for label in labels:
        image = rng.normal(115, 11, (48, 48)) + 0.3 * (xx - yy)
        center = rng.uniform(16, 32, size=2)
        distance = np.hypot(xx - center[0], yy - center[1])
        radius = rng.uniform(7, 14)
        mask = (distance <= radius) & bool(label)
        if label:
            image -= 30 * mask
            image += 55 * np.exp(-0.5 * ((distance - radius) / 1.6) ** 2)
        images.append(np.clip(image, 0, 255).astype(np.uint8))
        masks.append(mask.astype(np.uint8))
    return np.asarray(images).reshape(count, -1), np.asarray(masks).reshape(count, -1), labels


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("data/demo"))
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(42)
    train, masks, labels = examples(192, rng)
    test, _, _ = examples(32, rng)
    for name, data in {
        "Xtrain1": train, "Ytrain1": labels, "Xtest1": test,
        "Xtrain2_b": train, "Ytrain2_b": masks, "Xtest2_b": test,
    }.items():
        np.save(args.output / f"{name}.npy", data)


if __name__ == "__main__":
    main()
