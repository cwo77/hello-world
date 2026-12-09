import tensorflow as tf
import matplotlib.pyplot as plt
import numpy as np

mnist = tf.keras.datasets.mnist # 28x28 images of hand-written digits 0-9
tf.__version__

(x_train, y_train), (x_test, y_test) = mnist.load_data()

x_train = tf.keras.utils.normalize(x_train, axis=1)
x_train = tf.keras.utils.normalize(x_train, axis=1)

model = tf.keras.models.Sequential()
model.add(tf.keras.layers.Flatten())
model.add(tf.keras.layers.Dense(128, activation='relu'))
model.add(tf.keras.layers.Dense(128, activation='relu'))
model.add(tf.keras.layers.Dense(10, activation='softmax'))

model.compile(
    optimizer='adam',
    loss='sparse_categorical_crossentropy',
    metrics=['accuracy']
)

model.fit(x_train, y_train, epochs=3)
print(model.evaluate(x_test, y_test))
model.save('CNN02.mnist.keras')

new_model = tf.keras.models.load_model('CNN02.mnist.keras')
prediction = new_model.predict(x_test)
print(prediction)
print(np.argmax(prediction[1]))

plt.imshow(x_test[1], cmap = plt.cm.binary)
plt.show()
# print(x_train[1])
