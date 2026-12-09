import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, models

# 1. Daten laden und vorbereiten
(x_train, y_train), (x_test, y_test) = tf.keras.datasets.cifar10.load_data()
x_train, x_test = x_train / 255.0, x_test / 255.0 # Normalisierung auf [0, 1]

# 2. Modellarchitektur
model = models.Sequential([
    # Convolution-Blöcke: Merkmale extrahieren
    layers.Conv2D(32, (3, 3), activation='relu', padding='same', input_shape=(32, 32, 3)),
    layers.BatchNormalization(),
    layers.Conv2D(32, (3, 3), activation='relu', padding='same'),
    layers.MaxPooling2D((2, 2)),
    layers.Dropout(0.25),

    layers.Conv2D(64, (3, 3), activation='relu', padding='same'),
    layers.BatchNormalization(),
    layers.Conv2D(64, (3, 3), activation='relu', padding='same'),
    layers.MaxPooling2D((2, 2)),
    layers.Dropout(0.25),

    # Klassifikationskopf
    layers.Flatten(),
    layers.Dense(512, activation='relu'),
    layers.Dropout(0.5),
    layers.Dense(10, activation='softmax'),
])

# 3. Kompilieren
# model.compile(optimizer='adam', loss='sparse_categorical_crossentropy', metrics=['accuracy'])

model.summary()

# 4. Training
# history = model.fit(x_train, y_train, epochs=20, batch_size=64, validation_split=0.1)
model = tf.keras.models.load_model('CNN01.cifar10.keras')

# 5. Evaluierung
test_loss, test_acc = model.evaluate(x_test, y_test)
print(f'Test accuracy:, {test_acc:.2%}')

# 6. Speichern
# model.save('CNN01.cifar10.keras')

# 7. Anzeigen
for i in range(10):
    plt.imshow(x_test[i])
    plt.show()
    prediction = model.predict(x_test[i])