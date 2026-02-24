import os
import numpy as np
import pandas as pd
import cv2
import tensorflow as tf
from sklearn.model_selection import train_test_split
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.layers import Dense, GlobalAveragePooling2D, Dropout
from tensorflow.keras.models import Model
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from sklearn.metrics import classification_report

# Load metadata
df = pd.read_csv("dataset/metadata.csv")

selected_classes = ['nv', 'mel', 'bcc', 'akiec', 'bkl']
df = df[df['dx'].isin(selected_classes)]

images = []
labels = []

print("Loading images...")

for index, row in df.iterrows():
    img_path = f"dataset/images/{row['image_id']}.jpg"
    img = cv2.imread(img_path)
    
    if img is not None:
        img = cv2.resize(img, (224, 224))
        images.append(img)
        labels.append(row['dx'])

images = np.array(images) / 255.0

label_map = {label: idx for idx, label in enumerate(selected_classes)}
labels_encoded = np.array([label_map[label] for label in labels])
labels_categorical = to_categorical(labels_encoded)

from sklearn.utils.class_weight import compute_class_weight

# Compute class weights
class_weights = compute_class_weight(
    class_weight='balanced',
    classes=np.unique(labels_encoded),
    y=labels_encoded
)

class_weights = dict(enumerate(class_weights))

print("Class Weights:", class_weights)

X_train, X_test, y_train, y_test = train_test_split(
    images, labels_categorical, test_size=0.2, random_state=42
)

# Data Augmentation
datagen = ImageDataGenerator(
    rotation_range=20,
    zoom_range=0.2,
    horizontal_flip=True
)

# Load MobileNetV2
base_model = MobileNetV2(
    weights='imagenet',
    include_top=False,
    input_shape=(224, 224, 3)
)

base_model.trainable = False  # freeze base layers

# Add custom layers
x = base_model.output
x = GlobalAveragePooling2D()(x)
x = Dense(128, activation='relu')(x)
x = Dropout(0.5)(x)
predictions = Dense(len(selected_classes), activation='softmax')(x)

model = Model(inputs=base_model.input, outputs=predictions)

model.compile(
    optimizer='adam',
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

print("Training started...")

model.fit(
    datagen.flow(X_train, y_train, batch_size=32),
    epochs=20,
    validation_data=(X_test, y_test),
    class_weight=class_weights
)


model.save("skin_model.h5")

print("Improved model trained and saved!")

y_pred = model.predict(X_test)
y_pred_classes = np.argmax(y_pred, axis=1)
y_true = np.argmax(y_test, axis=1)

print(classification_report(y_true, y_pred_classes))