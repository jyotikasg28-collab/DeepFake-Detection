import os
import datetime
import tensorflow as tf
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.layers import Dense, GlobalAveragePooling2D, Dropout
from tensorflow.keras.models import Model
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.callbacks import ModelCheckpoint, EarlyStopping, ReduceLROnPlateau

# -----------------------------
# CONFIG
# -----------------------------
DATASET_DIR = "data"      # folder with /real and /fake
IMG_SIZE = 224
BATCH_SIZE = 16
EPOCHS = 30
MODEL_OUT = "body_deepfake_model.h5"

# -----------------------------
# GPU CONFIG (optional)
# -----------------------------
gpus = tf.config.list_physical_devices('GPU')
if gpus:
    try:
        for gpu in gpus:
            tf.config.experimental.set_memory_growth(gpu, True)
        print(f"[INFO] Using GPU: {gpus}")
    except RuntimeError as e:
        print(e)
else:
    print("[INFO] No GPU found, training on CPU.")

# -----------------------------
# DATA GENERATORS
# -----------------------------
train_datagen = ImageDataGenerator(
    rescale=1.0 / 255.0,
    rotation_range=15,
    width_shift_range=0.1,
    height_shift_range=0.1,
    zoom_range=0.1,
    horizontal_flip=True,
    validation_split=0.2,  # 20% for validation
)

val_datagen = ImageDataGenerator(
    rescale=1.0 / 255.0,
    validation_split=0.2,
)

train_gen = train_datagen.flow_from_directory(
    DATASET_DIR,
    target_size=(IMG_SIZE, IMG_SIZE),
    batch_size=BATCH_SIZE,
    class_mode="binary",
    subset="training",
    shuffle=True,
)

val_gen = val_datagen.flow_from_directory(
    DATASET_DIR,
    target_size=(IMG_SIZE, IMG_SIZE),
    batch_size=BATCH_SIZE,
    class_mode="binary",
    subset="validation",
    shuffle=False,
)

print("[INFO] Class indices:", train_gen.class_indices)
# Example: {'fake': 0, 'real': 1}

# -----------------------------
# BUILD MODEL (MobileNetV2)
# -----------------------------
def build_body_model(img_size=IMG_SIZE):
    base = MobileNetV2(
        weights="imagenet",
        include_top=False,
        input_shape=(img_size, img_size, 3),
    )

    # freeze some layers for transfer learning
    for layer in base.layers[:-20]:
        layer.trainable = False

    x = base.output
    x = GlobalAveragePooling2D()(x)
    x = Dropout(0.3)(x)
    x = Dense(128, activation="relu")(x)
    x = Dropout(0.3)(x)
    out = Dense(1, activation="sigmoid")(x)  # 0 = fake, 1 = real

    model = Model(inputs=base.input, outputs=out)

    model.compile(
        optimizer=tf.keras.optimizers.Adam(1e-4),
        loss="binary_crossentropy",
        metrics=["accuracy"],
    )

    return model


model = build_body_model()
model.summary()

# -----------------------------
# CALLBACKS
# -----------------------------
timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
checkpoint_path = f"checkpoints/body_deepfake_{timestamp}.h5"
os.makedirs("checkpoints", exist_ok=True)

checkpoint_cb = ModelCheckpoint(
    checkpoint_path,
    monitor="val_accuracy",
    save_best_only=True,
    mode="max",
    verbose=1,
)

earlystop_cb = EarlyStopping(
    monitor="val_loss",
    patience=5,
    restore_best_weights=True,
    verbose=1,
)

reduce_lr_cb = ReduceLROnPlateau(
    monitor="val_loss",
    factor=0.5,
    patience=3,
    min_lr=1e-6,
    verbose=1,
)

# -----------------------------
# TRAIN
# -----------------------------
steps_per_epoch = train_gen.samples // BATCH_SIZE
val_steps = val_gen.samples // BATCH_SIZE

history = model.fit(
    train_gen,
    steps_per_epoch=steps_per_epoch,
    validation_data=val_gen,
    validation_steps=val_steps,
    epochs=EPOCHS,
    callbacks=[checkpoint_cb, earlystop_cb, reduce_lr_cb],
)

# -----------------------------
# SAVE FINAL MODEL
# -----------------------------
model.save(MODEL_OUT)
print(f"[INFO] Saved trained model as: {MODEL_OUT}")

# -----------------------------
# OPTIONAL: EVALUATE
# -----------------------------
val_loss, val_acc = model.evaluate(val_gen, steps=val_steps)
print(f"[INFO] Validation loss: {val_loss:.4f}, accuracy: {val_acc:.4f}")
