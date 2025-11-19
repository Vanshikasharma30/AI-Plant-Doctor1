import tensorflow as tf
from tensorflow import keras
from keras import layers
import numpy as np
import os

# -----------------------------
# SETTINGS
# -----------------------------
IMAGE_SIZE = (128, 128)
BATCH_SIZE = 16
EPOCHS = 5
DATASET_PATH = "model/PlantVillage"   # <-- Correct path for your project

# -----------------------------
# LOAD DATASET
# -----------------------------
train_ds = keras.preprocessing.image_dataset_from_directory(
    DATASET_PATH,
    image_size=IMAGE_SIZE,
    batch_size=BATCH_SIZE,
    validation_split=0.2,
    subset="training",
    seed=42
)

val_ds = keras.preprocessing.image_dataset_from_directory(
    DATASET_PATH,
    image_size=IMAGE_SIZE,
    batch_size=BATCH_SIZE,
    validation_split=0.2,
    subset="validation",
    seed=42
)

class_names = train_ds.class_names
print("Classes:", class_names)

# Faster performance
train_ds = train_ds.prefetch(tf.data.AUTOTUNE)
val_ds = val_ds.prefetch(tf.data.AUTOTUNE)

# -----------------------------
# MODEL ARCHITECTURE
# -----------------------------
model = keras.Sequential([
    layers.Rescaling(1./255, input_shape=(128, 128, 3)),

    layers.Conv2D(32, 3, activation='relu'),
    layers.MaxPooling2D(),

    layers.Conv2D(64, 3, activation='relu'),
    layers.MaxPooling2D(),

    layers.Conv2D(128, 3, activation='relu'),
    layers.MaxPooling2D(),

    layers.Flatten(),
    layers.Dense(128, activation='relu'),
    layers.Dense(len(class_names), activation='softmax')
])

model.compile(
    optimizer='adam',
    loss='sparse_categorical_crossentropy',
    metrics=['accuracy']
)

model.summary()

# -----------------------------
# TRAIN MODEL
# -----------------------------
history = model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=EPOCHS
)

# -----------------------------
# SAVE KERAS MODEL
# -----------------------------
keras_model_path = "model/PlantVillage/model.h5"
model.save(keras_model_path)
print("Saved:", keras_model_path)

# -----------------------------
# CONVERT TO TFLITE
# -----------------------------
converter = tf.lite.TFLiteConverter.from_keras_model(model)
tflite_model = converter.convert()

tflite_model_path = "model/PlantVillage/model.tflite"
with open(tflite_model_path, "wb") as f:
    f.write(tflite_model)

print("Saved:", tflite_model_path)

