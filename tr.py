import os
import numpy as np
import matplotlib.pyplot as plt
from tensorflow.keras.models import load_model, Model
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.layers import Dense, GlobalAveragePooling2D, Dropout
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint
from tensorflow.keras.applications.efficientnet import EfficientNetB0, preprocess_input

# ===============================================
# 1️⃣  Paths
# ===============================================
DATASET_DIR = "dataset"          # folder with real/ and fake/
BASE_MODEL_PATH = "deepfake_detector.h5"
SAVE_PATH = "deepfake_detector_finetuned.h5"

# ===============================================
# 2️⃣  Parameters
# ===============================================
IMG_SIZE = (224, 224)
BATCH_SIZE = 16
EPOCHS = 5
LR = 1e-5   # small learning rate for fine-tuning

# ===============================================
# 3️⃣  Data generator
# ===============================================
datagen_train = ImageDataGenerator(
    preprocessing_function=preprocess_input,
    rotation_range=10,
    width_shift_range=0.1,
    height_shift_range=0.1,
    shear_range=0.1,
    zoom_range=0.1,
    horizontal_flip=True,
    validation_split=0.2
)

train_gen = datagen_train.flow_from_directory(
    DATASET_DIR,
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_mode='binary',
    subset='training'
)

val_gen = datagen_train.flow_from_directory(
    DATASET_DIR,
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_mode='binary',
    subset='validation'
)

# ===============================================
# 4️⃣  Load or create base model
# ===============================================
if os.path.exists(BASE_MODEL_PATH):
    print("✅ Loading existing model:", BASE_MODEL_PATH)
    base_model = load_model(BASE_MODEL_PATH)
    # remove last layer and add new one for fine-tuning
    x = base_model.layers[-2].output if len(base_model.layers) > 1 else base_model.output
    output = Dense(1, activation='sigmoid')(x)
    model = Model(inputs=base_model.input, outputs=output)
else:
    print("⚠️ Base model not found — creating new EfficientNetB0 backbone.")
    base_cnn = EfficientNetB0(weights='imagenet', include_top=False, input_shape=(224, 224, 3))
    x = GlobalAveragePooling2D()(base_cnn.output)
    x = Dropout(0.3)(x)
    output = Dense(1, activation='sigmoid')(x)
    model = Model(inputs=base_cnn.input, outputs=output)

# Freeze most layers, fine-tune top few
for layer in model.layers[:-20]:
    layer.trainable = False
for layer in model.layers[-20:]:
    layer.trainable = True

# ===============================================
# 5️⃣  Compile
# ===============================================
model.compile(optimizer=Adam(LR), loss='binary_crossentropy', metrics=['accuracy'])

# ===============================================
# 6️⃣  Callbacks
# ===============================================
callbacks = [
    EarlyStopping(patience=3, restore_best_weights=True, monitor='val_accuracy'),
    ModelCheckpoint(SAVE_PATH, save_best_only=True, monitor='val_accuracy', mode='max')
]

# ===============================================
# 7️⃣  Train
# ===============================================
history = model.fit(
    train_gen,
    validation_data=val_gen,
    epochs=EPOCHS,
    callbacks=callbacks
)

# ===============================================
# 8️⃣  Save fine-tuned model
# ===============================================
model.save(SAVE_PATH)
print(f"✅ Fine-tuned model saved as: {SAVE_PATH}")

# ===============================================
# 9️⃣  Plot results
# ===============================================
plt.figure(figsize=(6, 4))
plt.plot(history.history['accuracy'], label='Train Acc')
plt.plot(history.history['val_accuracy'], label='Val Acc')
plt.title("Fine-tuning Accuracy")
plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.legend()
plt.show()

def save_training_graph(train_acc, val_acc, train_loss, val_loss):
    plt.figure(figsize=(10,5))

    # Accuracy plot
    plt.subplot(1,2,1)
    plt.plot(train_acc, label="Train Accuracy")
    plt.plot(val_acc, label="Validation Accuracy")
    plt.title("Accuracy Curve")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.legend()

    # Loss plot
    plt.subplot(1,2,2)
    plt.plot(train_loss, label="Train Loss")
    plt.plot(val_loss, label="Validation Loss")
    plt.title("Loss Curve")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.legend()

    plt.tight_layout()

    # Save inside static folder
    plt.savefig("static/training_graph.png")
    plt.close()
save_training_graph(history.history['accuracy'], history.history['val_accuracy'], history.history['loss'], history.history['val_loss'])