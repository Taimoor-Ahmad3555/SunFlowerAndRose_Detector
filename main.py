import os
import glob
import json
import numpy as np
import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.layers import GlobalAveragePooling2D, Dense
from tensorflow.keras.models import Model
from tensorflow.keras.optimizers import Adam

def remove_old_models():
    print("Removing old model files...")
    for ext in ['*.h5', '*.keras']:
        for file in glob.glob(ext):
            try:
                os.remove(file)
                print(f"Deleted {file}")
            except Exception as e:
                print(f"Failed to delete {file}: {e}")

def main():
    remove_old_models()

    train_dir = os.path.join('dataset', 'train')
    val_dir = os.path.join('dataset', 'val')

    train_datagen = ImageDataGenerator(
        rescale=1./255,
        rotation_range=20,
        zoom_range=0.2,
        horizontal_flip=True
    )

    val_datagen = ImageDataGenerator(rescale=1./255)

    print("\nLoading Training Data...")
    train_generator = train_datagen.flow_from_directory(
        train_dir,
        target_size=(224, 224),
        batch_size=32,
        class_mode='categorical'
    )

    print("Loading Validation Data...")
    val_generator = val_datagen.flow_from_directory(
        val_dir,
        target_size=(224, 224),
        batch_size=32,
        class_mode='categorical'
    )

    print("\n--- Class Mapping ---")
    print(train_generator.class_indices)
    
    labels = {v: k for k, v in train_generator.class_indices.items()}
    print(f"Dynamic labels: {labels}")

    # Save to class_indices.json for app.py
    with open('class_indices.json', 'w') as f:
        json.dump(train_generator.class_indices, f)
    
    # Model Architecture (MobileNetV2)
    print("\n--- Building MobileNetV2 Model ---")
    base_model = MobileNetV2(weights='imagenet', include_top=False, input_shape=(224, 224, 3))
    base_model.trainable = False  # Freeze base layers

    x = base_model.output
    x = GlobalAveragePooling2D()(x)
    x = Dense(128, activation='relu')(x)
    predictions = Dense(3, activation='softmax')(x)

    model = Model(inputs=base_model.input, outputs=predictions)

    model.compile(
        optimizer=Adam(),
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )

    print("\n--- Training Model ---")
    model.fit(
        train_generator,
        epochs=25,
        validation_data=val_generator
    )

    model.save('model_clean.keras')
    print("\nModel saved as 'model_clean.keras'")

if __name__ == '__main__':
    main()
