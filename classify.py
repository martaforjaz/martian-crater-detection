import argparse
from pathlib import Path

from tensorflow.keras.utils import set_random_seed
import numpy as np
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.callbacks import EarlyStopping
from tensorflow.keras.metrics import F1Score
from sklearn.model_selection import train_test_split
from sklearn.metrics import f1_score
from sklearn.utils.class_weight import compute_class_weight

def main():
    parser = argparse.ArgumentParser(description="Train and evaluate the crater classify model.")
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("results"))
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.epochs < 1 or args.batch_size < 1:
        parser.error("epochs and batch size must be positive")
    set_random_seed(args.seed)
    args.output.mkdir(parents=True, exist_ok=True)
    # Load the data
    X_train = np.load(args.data / 'Xtrain1.npy', allow_pickle=False)
    X_test = np.load(args.data / 'Xtest1.npy', allow_pickle=False)
    y_train = np.load(args.data / 'Ytrain1.npy', allow_pickle=False)

    # Reshape the data for CNN (assuming grayscale images, 48x48 pixels)
    X_train = X_train.reshape(-1, 48, 48, 1)
    X_test = X_test.reshape(-1, 48, 48, 1)

    # Normalize the pixel values (0 to 255 scaled to 0 to 1)
    X_train = X_train.astype(np.float32) / 255.0
    X_test = X_test.astype(np.float32) / 255.0

    # Split the training data into train and validation sets
    X_train_res, X_val, y_train_res, y_val = train_test_split(X_train, y_train, test_size=0.25, random_state=args.seed, stratify=y_train)

    # Convert labels to categorical for CNN
    y_train_res_cat = to_categorical(y_train_res, 2)
    y_val_cat = to_categorical(y_val, 2)

    # Compute class weights to handle imbalance
    class_weights = compute_class_weight('balanced', classes=np.unique(y_train_res), y=y_train_res)
    class_weights_dict = dict(enumerate(class_weights))

    # Build the CNN model with Dropout
    model = Sequential()

    # First convolutional layer with MaxPooling and Dropout
    model.add(Conv2D(32, kernel_size=(3, 3), activation='relu', input_shape=(48, 48, 1)))
    model.add(MaxPooling2D(pool_size=(2, 2)))
    model.add(Dropout(0.25))  # Dropout to prevent overfitting

    # Second convolutional layer with MaxPooling and Dropout
    model.add(Conv2D(64, kernel_size=(3, 3), activation='relu'))
    model.add(MaxPooling2D(pool_size=(2, 2)))
    model.add(Dropout(0.25))  # Dropout to prevent overfitting

    # Fully connected layers with Dropout
    model.add(Flatten())
    model.add(Dense(128, activation='relu'))
    model.add(Dropout(0.5))  # Dropout before the final layer

    # Output layer
    model.add(Dense(2, activation='softmax'))  # Binary classification output

    # Compile the model
    model.compile(optimizer='adam', loss='categorical_crossentropy',
                  metrics=['accuracy', F1Score(average='macro', name='macro_f1')])

    # Early Stopping callback (stop if no improvement in validation loss for 3 consecutive epochs)
    early_stopping = EarlyStopping(monitor='val_macro_f1', mode='max', patience=5, restore_best_weights=True)

    # Train the CNN model without using data augmentation
    model.fit(X_train_res, y_train_res_cat, validation_data=(X_val, y_val_cat),
              epochs=args.epochs, batch_size=args.batch_size, callbacks=[early_stopping],
              class_weight=class_weights_dict, verbose=2)

    # Make predictions on the validation set
    y_pred_cnn = model.predict(X_val)
    y_pred_cnn = np.argmax(y_pred_cnn, axis=1)

    # Evaluate using Macro Average F1 score for the two classes
    f1_cnn = f1_score(y_val, y_pred_cnn, average='macro')
    print(f"Macro F1 Score (CNN): {f1_cnn}")

    # Predict on the test data with CNN
    y_test_pred_cnn = model.predict(X_test)
    y_test_pred_cnn = np.argmax(y_test_pred_cnn, axis=1)
    np.save(args.output / 'classification_predictions.npy', y_test_pred_cnn)


if __name__ == "__main__":
    main()
