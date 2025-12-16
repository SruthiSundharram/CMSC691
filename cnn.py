import numpy as np
from sklearn.model_selection import train_test_split
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Dense, Flatten
from tensorflow.keras.utils import to_categorical

def prepare_data(epochs):
    X = epochs.get_data()
    y = epochs.events[:, -1]
    y = (y == 2).astype(int)

    X = X[..., np.newaxis]
    y = to_categorical(y)

    return train_test_split(X, y, test_size=0.2, random_state=42)


def build_cnn(input_shape):
    model = Sequential([
        Conv2D(8, (1, 10), activation='relu', input_shape=input_shape),
        MaxPooling2D((1, 2)),
        Conv2D(16, (1, 5), activation='relu'),
        MaxPooling2D((1, 2)),
        Flatten(),
        Dense(16, activation='relu'),
        Dense(2, activation='softmax')
    ])
    return model


def train_model(X_train, X_test, y_train, y_test, epochs=8):
    model = build_cnn(X_train.shape[1:])
    model.compile(
        optimizer='adam',
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )

    model.fit(
        X_train,
        y_train,
        epochs=epochs,
        batch_size=16,
        validation_split=0.2
    )

    loss, acc = model.evaluate(X_test, y_test)
    return model, acc
