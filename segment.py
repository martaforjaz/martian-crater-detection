import argparse
from pathlib import Path

from tensorflow.keras.utils import set_random_seed
from tensorflow.keras import ops
import numpy as np
from tensorflow.keras.layers import Input, Conv2D, MaxPooling2D, Conv2DTranspose, Concatenate, Dropout, BatchNormalization
from tensorflow.keras.models import Model
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
from tensorflow.keras.metrics import BinaryIoU
from sklearn.metrics import balanced_accuracy_score, confusion_matrix, roc_curve
from sklearn.model_selection import train_test_split


def predict_scores(model, images, use_flips=False):
    scores = model.predict(images, verbose=0)
    if use_flips:
        for axes in ((1,), (2,), (1, 2)):
            flipped = np.flip(images, axis=axes).copy()
            scores += np.flip(model.predict(flipped, verbose=0), axis=axes)
        scores /= 4
    return scores

def paired_batches(images, masks, batch_size, seed, photometric=False):
    rng = np.random.default_rng(seed)
    positive = (masks > 0).mean(axis=(1, 2, 3)) >= 0.05
    weights = np.where(positive, 2.0, 1.0)
    weights /= weights.sum()
    while True:
        indices = rng.choice(len(images), size=batch_size, p=weights)
        x, y = images[indices], masks[indices]
        horizontal = rng.random(batch_size) < 0.5
        vertical = rng.random(batch_size) < 0.5
        x[horizontal] = x[horizontal, :, ::-1, :]
        y[horizontal] = y[horizontal, :, ::-1, :]
        x[vertical] = x[vertical, ::-1, :, :]
        y[vertical] = y[vertical, ::-1, :, :]
        if photometric:
            shape = (batch_size, 1, 1, 1)
            contrast = rng.uniform(0.85, 1.15, size=shape).astype(x.dtype)
            brightness = rng.uniform(-0.06, 0.06, size=shape).astype(x.dtype)
            x = np.clip((x - 0.5) * contrast + 0.5 + brightness, 0, 1)
        yield x, y


def binary_crossentropy_dice(y_true, y_pred):
    intersection = ops.sum(y_true * y_pred, axis=(1, 2, 3))
    magnitude = ops.sum(y_true + y_pred, axis=(1, 2, 3))
    dice_loss = 1 - (2 * intersection + 1) / (magnitude + 1)
    binary_loss = ops.mean(ops.binary_crossentropy(y_true, y_pred), axis=(1, 2, 3))
    return binary_loss + dice_loss


def unet_model(input_size=(48, 48, 1), width=32):
    inputs = Input(input_size)
    
    # Encoder
    conv1 = Conv2D(width, (3, 3), activation='relu', padding='same')(inputs)
    conv1 = BatchNormalization(momentum=0.9)(conv1)
    conv1 = Dropout(0.2)(conv1)
    conv1 = Conv2D(width, (3, 3), activation='relu', padding='same')(conv1)
    pool1 = MaxPooling2D((2, 2))(conv1)
    
    conv2 = Conv2D(2 * width, (3, 3), activation='relu', padding='same')(pool1)
    conv2 = BatchNormalization(momentum=0.9)(conv2)
    conv2 = Dropout(0.2)(conv2)
    conv2 = Conv2D(2 * width, (3, 3), activation='relu', padding='same')(conv2)
    pool2 = MaxPooling2D((2, 2))(conv2)
    
    # Bottleneck
    conv3 = Conv2D(4 * width, (3, 3), activation='relu', padding='same')(pool2)
    conv3 = BatchNormalization(momentum=0.9)(conv3)
    conv3 = Dropout(0.3)(conv3)
    conv3 = Conv2D(4 * width, (3, 3), activation='relu', padding='same')(conv3)
    
    # Decoder
    up4 = Conv2DTranspose(2 * width, (2, 2), strides=(2, 2), padding='same')(conv3)
    up4 = Concatenate()([up4, conv2])
    conv4 = Conv2D(2 * width, (3, 3), activation='relu', padding='same')(up4)
    conv4 = BatchNormalization(momentum=0.9)(conv4)
    conv4 = Dropout(0.2)(conv4)
    conv4 = Conv2D(2 * width, (3, 3), activation='relu', padding='same')(conv4)
    
    up5 = Conv2DTranspose(width, (2, 2), strides=(2, 2), padding='same')(conv4)
    up5 = Concatenate()([up5, conv1])
    conv5 = Conv2D(width, (3, 3), activation='relu', padding='same')(up5)
    conv5 = BatchNormalization(momentum=0.9)(conv5)
    conv5 = Dropout(0.2)(conv5)
    conv5 = Conv2D(width, (3, 3), activation='relu', padding='same')(conv5)
    
    outputs = Conv2D(1, (1, 1), activation='sigmoid')(conv5)
    
    return Model(inputs=[inputs], outputs=[outputs])

def main():
    parser = argparse.ArgumentParser(description="Train and evaluate the crater segment model.")
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("results"))
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--width", type=int, default=32)
    parser.add_argument("--compare-flips", action="store_true",
                        help="Select plain or flip-averaged inference by validation balanced accuracy.")
    parser.add_argument("--calibrate-threshold", action="store_true",
                        help="Select the mask threshold by validation balanced accuracy.")
    parser.add_argument("--adaptive-training", action="store_true",
                        help="Reduce the learning rate and select weights using crater-pixel IoU.")
    parser.add_argument("--photometric-augmentation", action="store_true",
                        help="Vary patch contrast and brightness during training only.")
    args = parser.parse_args()
    if min(args.epochs, args.batch_size, args.width) < 1:
        parser.error("epochs, batch size and width must be positive")
    set_random_seed(args.seed)
    args.output.mkdir(parents=True, exist_ok=True)
    # Carregar os dados
    X_train = np.load(args.data / 'Xtrain2_b.npy', allow_pickle=False)
    Y_train = np.load(args.data / 'Ytrain2_b.npy', allow_pickle=False)
    X_test = np.load(args.data / 'Xtest2_b.npy', allow_pickle=False)

    # Verificar e redimensionar os dados
    X_train = X_train.reshape((-1, 48, 48, 1)).astype(np.float32) / 255.0  # Supondo que são imagens de 48x48 em escala de cinza
    Y_train = Y_train.reshape((-1, 48, 48, 1)).astype(np.float32)
    X_test = X_test.reshape((-1, 48, 48, 1)).astype(np.float32) / 255.0

    # Dividir dados em treinamento e validação
    X_train, X_val, Y_train, Y_val = train_test_split(X_train, Y_train, test_size=0.2, random_state=42)

    # Compilar o modelo
    model = unet_model(width=args.width)
    classes = [1] if args.adaptive_training else [0, 1]
    model.compile(optimizer='adam', loss=binary_crossentropy_dice,
                  metrics=[BinaryIoU(target_class_ids=classes, threshold=0.5, name='pixel_iou')])
    callbacks = [
        EarlyStopping(monitor='val_pixel_iou', mode='max',
                      patience=14 if args.adaptive_training else 8,
                      restore_best_weights=True, start_from_epoch=5)
    ]
    if args.adaptive_training:
        callbacks.append(ReduceLROnPlateau(monitor='val_pixel_iou', mode='max',
                                          factor=0.5, patience=4, min_lr=1e-5))

    # Ajustar o modelo com augmentação favorecendo a classe minoritária
    train_gen = paired_batches(X_train, Y_train, batch_size=args.batch_size, seed=args.seed,
                               photometric=args.photometric_augmentation)
    model.fit(train_gen,
                        validation_data=(X_val, Y_val),
                        steps_per_epoch=max(1, (len(X_train) + args.batch_size - 1) // args.batch_size),
                        epochs=args.epochs,
                        callbacks=callbacks, shuffle=False, verbose=2)

    # Avaliação e cálculo da Balanced Accuracy e Confusion Matrix
    best_score = -1.0
    for flips in range(1 + args.compare_flips):
        scores = predict_scores(model, X_val, use_flips=bool(flips))
        candidates = [0.5]
        if args.calibrate_threshold and np.unique(Y_val).size == 2:
            fpr, tpr, thresholds = roc_curve(Y_val.ravel(), scores.ravel())
            candidates.append(float(thresholds[np.argmax(tpr - fpr)]))
        for candidate in candidates:
            masks = scores >= candidate
            score = balanced_accuracy_score(Y_val.ravel(), masks.ravel())
            print(f"Validation: flips={bool(flips)}, threshold={candidate:.6f}, balanced accuracy={score:.6f}")
            if score > best_score:
                best_score, threshold, use_flips, Y_val_pred = score, candidate, bool(flips), masks
    print(f"Selected inference: flips={use_flips}, threshold={threshold:.6f}")

    # Balanced Accuracy
    balanced_acc_val = balanced_accuracy_score(Y_val.flatten(), Y_val_pred.flatten())
    print("Balanced Accuracy on validation set:", balanced_acc_val)

    # Matriz de Confusão
    conf_matrix = confusion_matrix(Y_val.ravel(), Y_val_pred.ravel(), labels=[0, 1])
    print("Confusion Matrix on validation set:")
    print(conf_matrix)
    _, false_positive, false_negative, true_positive = conf_matrix.ravel()
    union = true_positive + false_positive + false_negative
    if union:
        print("Crater-pixel IoU on validation set:", true_positive / union)

    # Previsão no conjunto de teste
    Y_test_pred = (predict_scores(model, X_test, use_flips=use_flips) >= threshold).astype(int)

    # Salvar o vetor de previsões em um arquivo .npy
    np.save(args.output / "segmentation_predictions.npy", Y_test_pred)


if __name__ == "__main__":
    main()
