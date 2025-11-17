# README

## 📌 Visão Geral

Este repositório contém dois modelos diferentes desenvolvidos com TensorFlow/Keras aplicados ao dataset **MNIST**:

1. **Autoencoder** – modelo capaz de comprimir imagens de dígitos manuscritos em um espaço latente e depois reconstruí-las.
2. **GAN (Generative Adversarial Network)** – rede gerativa capaz de produzir novas imagens de dígitos manuscritos.

Ambos utilizam como entrada imagens 28x28 do MNIST, mas têm propósitos e arquiteturas diferentes. Abaixo, explicamos cada código detalhadamente.

---

# 🧩 Autoencoder — Explicação Completa

## 🔍 O que é um Autoencoder?

Um **autoencoder** é uma rede neural treinada para **reconstruir sua própria entrada**, aprendendo uma representação comprimida (embedding). Ele é composto por duas partes:

* **Encoder** – reduz a dimensionalidade da imagem (compressão)
* **Decoder** – reconstrói a imagem original a partir do embedding

## 📁 Preparação dos Dados

```python
(x_train, _), (x_test, _) = tf.keras.datasets.mnist.load_data()
x_train = x_train.astype("float32") / 255.
x_test = x_test.astype("float32") / 255.

x_train = x_train.reshape((len(x_train), 784))
x_test = x_test.reshape((len(x_test), 784))
```

As imagens são normalizadas para `[0, 1]` e achatadas de `28x28` para `784` pixels em um vetor.

## 🏗️ Arquitetura

### **Encoder**

```python
encoded = layers.Dense(128, activation="relu")(input_img)
encoded = layers.Dense(latent_dim, activation="relu")(encoded)
```

Reduz 784 → 128 → 32 dimensões.

### **Decoder**

```python
decoded = layers.Dense(128, activation="relu")(latent_input)
decoded = layers.Dense(784, activation="sigmoid")(decoded)
```

Reconstrói 32 → 128 → 784 pixels.

### **Modelo Completo (Autoencoder)**

```python
autoencoder = models.Model(autoencoder_input, decoded_img)
autoencoder.compile(optimizer="adam", loss="binary_crossentropy")
```

O modelo é treinado para tentar reproduzir sua própria entrada.

## 🏋️ Treinamento

```python
autoencoder.fit(x_train, x_train, epochs=5, batch_size=256)
```

A entrada e a saída são as mesmas!

## 🔎 Visualização dos Resultados

O código plota as imagens originais e as reconstruídas lado a lado.

---

# ⚡ GAN — Explicação Completa

## 🔍 O que é uma GAN?

Uma **GAN (Generative Adversarial Network)** é composta por dois modelos que aprendem competindo:

### **Generator (Gerador)**

Cria imagens falsas a partir de ruído aleatório.

### **Discriminator (Discriminador)**

Tenta identificar imagens reais das geradas.

O objetivo: o gerador tenta enganar o discriminador.

---

## 📁 Preparação do Dataset

```python
x_train = (x_train.astype("float32") - 127.5) / 127.5  # Normaliza para [-1, 1]
x_train = x_train.reshape((-1, 784))
dataset = tf.data.Dataset.from_tensor_slices(x_train).shuffle(60000).batch(64)
```

A normalização para `[-1, 1]` combina com a saída `tanh` usada no gerador.

---

# 🏗️ Arquiteturas

## 🎨 Generator

```python
generator = tf.keras.Sequential([
    layers.Input(shape=(latent_dim,)),
    layers.Dense(256), layers.LeakyReLU(0.2),
    layers.Dense(512), layers.LeakyReLU(0.2),
    layers.Dense(1024), layers.LeakyReLU(0.2),
    layers.Dense(784, activation="tanh")
])
```

Transforma ruído aleatório (100 dimensões) em uma imagem 784-normalizada.

## 🛡️ Discriminator

```python
discriminator = tf.keras.Sequential([
    layers.Input(shape=(784,)),
    layers.Dense(512), layers.LeakyReLU(0.2),
    layers.Dense(256), layers.LeakyReLU(0.2),
    layers.Dense(1, activation="sigmoid")
])
```

Classifica imagens entre **reais** (1) e **falsas** (0).

O discriminador é compilado separadamente:

```python
discriminator.compile(optimizer=Adam(0.0002, 0.5), loss="binary_crossentropy", metrics=["accuracy"])
```

---

# 🔄 Treinamento da GAN

Cada epoch faz:

1. **Treinar o discriminador**

   * com imagens reais (rótulo 0.9 → *label smoothing*)
   * com imagens falsas geradas
2. **Treinar o gerador** via `gan = generator + discriminator`

   * o discriminador fica congelado.

```python
g_loss = gan.train_on_batch(noise, tf.ones((bs, 1)))
```

O gerador tenta produzir imagens que o discriminador classificará como reais.

---

# 🖼️ Gerando Imagens Finais

```python
noise = tf.random.normal((10, latent_dim))
generated = generator.predict(noise)
```

As imagens são escaladas de volta para `[0,1]` e exibidas.

---

# 📘 Conclusão

Este repositório demonstra dois conceitos fundamentais:

* **Autoencoders** → compressão e reconstrução de imagens.
* **GANs** → geração de novos exemplos realistas.

Ambos usam MNIST, mas cada um mostra um paradigma muito diferente do aprendizado profundo: reconstrução vs. criação.

---
