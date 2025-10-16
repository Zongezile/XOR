import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt

rows = 10000
cols = 2

xor_inputs = np.random.randint(2, size=(rows, cols))
xor_outputs = np.logical_xor(xor_inputs[:, 0], xor_inputs[:, 1])

# Definiowanie modelu
model = tf.keras.Sequential([
    tf.keras.layers.Dense(2, activation='sigmoid'),
    tf.keras.layers.Dense(1, activation='sigmoid')
])

# Kompilacja modelu
model.compile(optimizer='adam',
              loss='binary_crossentropy',
              metrics=['accuracy'])

# Trenowanie modelu
history = model.fit(xor_inputs, xor_outputs, epochs=50, verbose=0)

# Funkcja straty
plt.plot(history.history['loss'], label='Funkcja Straty')
# Skuteczność
plt.plot(history.history['accuracy'], label='Skuteczność')

plt.title('Funkcja Straty i Skuteczność')
plt.xlabel('Epoka')
plt.legend()
plt.show()

print("Wagi neuronów:")
for layer in model.layers:
    weights, biases = layer.get_weights()
    print("Wagi:", weights)
    print("Bias:", biases)