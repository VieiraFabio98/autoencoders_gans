import tensorflow as tf
from tensorflow.keras import layers
import numpy as np
import matplotlib.pyplot as plt

(x_train, _), _ = tf.keras.datasets.mnist.load_data()
x_train = (x_train.astype("float32") - 127.5) / 127.5  # [-1, 1]
x_train = x_train.reshape((-1, 784))
dataset = tf.data.Dataset.from_tensor_slices(x_train).shuffle(60000).batch(64)

latent_dim = 100

generator = tf.keras.Sequential([
    layers.Input(shape=(latent_dim,)),
    layers.Dense(256),
    layers.LeakyReLU(0.2),
    layers.Dense(512),
    layers.LeakyReLU(0.2),
    layers.Dense(1024),
    layers.LeakyReLU(0.2),
    layers.Dense(784, activation="tanh")
])

discriminator = tf.keras.Sequential([
    layers.Input(shape=(784,)),
    layers.Dense(512),
    layers.LeakyReLU(0.2),
    layers.Dense(256),
    layers.LeakyReLU(0.2),
    layers.Dense(1, activation="sigmoid")
])

discriminator.compile(
    optimizer=tf.keras.optimizers.Adam(0.0002, 0.5),
    loss="binary_crossentropy",
    metrics=["accuracy"]
)

discriminator.trainable = False  
gan_input = layers.Input(shape=(latent_dim,))
fake_img = generator(gan_input)
gan_output = discriminator(fake_img)
gan = tf.keras.Model(gan_input, gan_output)
gan.compile(optimizer=tf.keras.optimizers.Adam(0.0002, 0.5),
            loss="binary_crossentropy")

epochs = 50

for epoch in range(epochs):
    for real_imgs in dataset:

        bs = real_imgs.shape[0]

        discriminator.trainable = True

        noise = tf.random.normal((bs, latent_dim))
        fake_imgs = generator(noise, training=False) 

        real_labels = tf.ones((bs, 1)) * 0.9 
        fake_labels = tf.zeros((bs, 1))

        d_loss_real = discriminator.train_on_batch(real_imgs, real_labels)
        d_loss_fake = discriminator.train_on_batch(fake_imgs, fake_labels)
        d_loss = 0.5 * (d_loss_real[0] + d_loss_fake[0])  # média das losses

        discriminator.trainable = False
        noise = tf.random.normal((bs, latent_dim))
        g_loss = gan.train_on_batch(noise, tf.ones((bs, 1)))

    print(f"Epoch {epoch+1}/{epochs} | D loss: {d_loss:.4f} | G loss: {g_loss:.4f}")

noise = tf.random.normal((10, latent_dim))
generated = generator.predict(noise)

plt.figure(figsize=(20, 4))
for i in range(10):
    plt.subplot(1, 10, i + 1)
    plt.imshow((generated[i].reshape(28, 28) + 1) / 2, cmap="gray")  
    plt.axis("off")
plt.show()