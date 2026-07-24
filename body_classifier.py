# body_classifier.py
import cv2
import numpy as np
import mediapipe as mp
from tensorflow.keras.models import load_model

IMG_SIZE = 224

mp_pose = mp.solutions.pose
pose = mp_pose.Pose(static_image_mode=True)

# Load trained deepfake-body model
body_model = load_model("body_deepfake_model.h5")

def extract_person(img):
    """Detect the person using pose and crop them"""
    results = pose.process(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))

    if not results.pose_landmarks:
        return None

    h, w, _ = img.shape

    xs, ys = [], []
    for lm in results.pose_landmarks.landmark:
        xs.append(int(lm.x * w))
        ys.append(int(lm.y * h))

    x1, x2 = max(0, min(xs)), min(w, max(xs))
    y1, y2 = max(0, min(ys)), min(h, max(ys))

    # Padding
    pad = 20
    x1, y1 = max(0, x1 - pad), max(0, y1 - pad)
    x2, y2 = min(w, x2 + pad), min(h, y2 + pad)

    return img[y1:y2, x1:x2]


def predict_body_fake(img):
    """Returns fake probability of the body using CNN"""
    person = extract_person(img)

    if person is None:
        return None, "No body detected"

    person = cv2.resize(person, (IMG_SIZE, IMG_SIZE))
    person = person.astype("float32") / 255.0
    person = np.expand_dims(person, axis=0)

    prob = body_model.predict(person)[0][0]
    label = "Fake" if prob <= .2 else "Real"

    return prob, label
