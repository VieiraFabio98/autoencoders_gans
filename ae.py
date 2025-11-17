import tensorflow as tf
from tensorflow.keras import layers, models
import matplotlib.pyplot as plt

(x_train, _), (x_test, _) = tf.keras.datasets.mnist.load_data()
x_train = x_train.astype("float32") / 255.
x_test = x_test.astype("float32") / 255.

x_train = x_train.reshape((len(x_train), 784))
x_test = x_test.reshape((len(x_test), 784))

latent_dim = 32

input_img = layers.Input(shape=(784,))
encoded = layers.Dense(128, activation="relu")(input_img)
encoded = layers.Dense(latent_dim, activation="relu")(encoded)
encoder = models.Model(input_img, encoded)

latent_input = layers.Input(shape=(latent_dim,))
decoded = layers.Dense(128, activation="relu")(latent_input)
decoded = layers.Dense(784, activation="sigmoid")(decoded)
decoder = models.Model(latent_input, decoded)

autoencoder_input = layers.Input(shape=(784,))
encoded_img = encoder(autoencoder_input)
decoded_img = decoder(encoded_img)
autoencoder = models.Model(autoencoder_input, decoded_img)

autoencoder.compile(optimizer="adam", loss="binary_crossentropy")

autoencoder.fit(x_train, x_train, epochs=5, batch_size=256)

encoded = encoder.predict(x_test[:10])
decoded = decoder.predict(encoded)

plt.figure(figsize=(20, 4))
for i in range(10):
    ax = plt.subplot(2, 10, i + 1)
    plt.imshow(x_test[i].reshape(28, 28), cmap="gray")
    plt.axis("off")

    ax = plt.subplot(2, 10, i + 11)
    plt.imshow(decoded[i].reshape(28, 28), cmap="gray")
    plt.axis("off")

plt.show()
