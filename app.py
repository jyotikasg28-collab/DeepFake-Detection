import os
import io
import numpy as np
import cv2
import torch
from PIL import Image
from flask import Flask, render_template, request, redirect, url_for, flash, Response
from torchvision import transforms
from model import load_model, predict_face
from transformers import AutoTokenizer, AutoModelForSequenceClassification
import torch.nn.functional as F
import base64
import librosa
from datetime import datetime
from body_classifier import predict_body_fake

# -----------------------------
# FULL BODY CHECK (MediaPipe Pose)
# -----------------------------
import mediapipe as mp

mp_pose = mp.solutions.pose
pose = mp_pose.Pose(static_image_mode=True)
from flask import send_from_directory



def full_body_score(img_bgr):
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    result = pose.process(img_rgb)

    # No pose detected
    if not result.pose_landmarks:
        return 0.10

    landmarks = result.pose_landmarks.landmark
    h, w, _ = img_bgr.shape

    # FULL body needs crucial lower body points
    lower_body_ids = [23, 24, 25, 26, 27, 28]  # hips, knees, ankles

    visible = 0
    for idx in lower_body_ids:
        lm = landmarks[idx]
        if lm.visibility > 0.50 and 0 < lm.x < 1 and 0 < lm.y < 1:
            visible += 1

    # If less than 4/6 lower-body points → partial body → NOT full body
    if visible <= 3:
        return 0.10  # VERY LOW score → body NOT fully visible

    # Full-body detected → scale score by number of visible keypoints
    score = visible / 6.0  # gives 0.66 – 1.0
    return round(score, 3)


def get_full_body_box(img_bgr):
    """Returns bounding box for full body using pose landmarks."""
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    result = pose.process(img_rgb)

    if not result.pose_landmarks:
        return None

    h, w, _ = img_bgr.shape
    xs, ys = [], []

    for lm in result.pose_landmarks.landmark:
        xs.append(int(lm.x * w))
        ys.append(int(lm.y * h))

    return min(xs), min(ys), max(xs), max(ys)


# -----------------------------
# INITIAL SETUP
# -----------------------------
app = Flask(__name__)
app.secret_key = "replace-with-a-secure-random-key"
UPLOAD_FOLDER = "uploads"
PROCESSED_FOLDER = "static/processed"
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(PROCESSED_FOLDER, exist_ok=True)

ALLOWED_IMAGE_EXT = {"png", "jpg", "jpeg"}
ALLOWED_VIDEO_EXT = {"mp4", "avi", "mov", "mkv"}
ALLOWED_AUDIO_EXT = {"wav", "mp3", "m4a", "ogg"}


# -----------------------------
# LOAD MODELS
# -----------------------------
MODEL_PATH = "model.pth"
model = load_model(MODEL_PATH)
IMG_SIZE = 224

TEXT_MODEL_NAME = "roberta-base-openai-detector"
try:
    tokenizer = AutoTokenizer.from_pretrained(TEXT_MODEL_NAME)
    text_model = AutoModelForSequenceClassification.from_pretrained(TEXT_MODEL_NAME)
    TEXT_MODEL_AVAILABLE = True
except:
    TEXT_MODEL_AVAILABLE = False


# -----------------------------
# PREPROCESSING
# -----------------------------
preprocess = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225])
])


# -----------------------------
# UTILITY FUNCTIONS
# -----------------------------
def allowed_file(filename, exts):
    return '.' in filename and filename.rsplit('.', 1)[-1].lower() in exts


def heuristic_fake_score(face_bgr):
    gray = cv2.cvtColor(face_bgr, cv2.COLOR_BGR2GRAY)
    var_lap = cv2.Laplacian(gray, cv2.CV_64F).var()
    blur_score = max(0.0, min(1.0, (50 - var_lap) / 50))

    std = float(np.std(face_bgr) / 128.0)
    color_score = max(0.0, min(1.0, 1 - std))

    edges = cv2.Canny(gray, 100, 200)
    edge_density = edges.mean()
    edge_score = max(0.0, min(1.0, (50 - edge_density) / 50))

    return float(0.5 * blur_score + 0.3 * color_score + 0.2 * edge_score)


def pil_to_base64(img_pil):
    buff = io.BytesIO()
    img_pil.save(buff, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buff.getvalue()).decode("utf-8")


# -----------------------------
# IMAGE DETECTION
# -----------------------------
def process_image(path):
    from cv2 import CascadeClassifier, data

    pil = Image.open(path).convert("RGB")
    img_rgb = np.array(pil)
    img_bgr = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR)

    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    cascade = CascadeClassifier(data.haarcascades + "haarcascade_frontalface_default.xml")
    faces = cascade.detectMultiScale(gray, 1.1, 4)

    if len(faces) == 0:
        flash("No faces detected.")
        return redirect(url_for("index"))

    results = []
    for (x, y, w, h) in faces:
        x2, y2 = x + w, y + h
        face_crop = img_bgr[y:y2, x:x2]

        face_pil = Image.fromarray(cv2.cvtColor(face_crop, cv2.COLOR_BGR2RGB))
        face_b64 = pil_to_base64(face_pil)

        if model:
            tensor = preprocess(face_pil)
            try:
                fake_prob = predict_face(model, tensor)
            except:
                fake_prob = heuristic_fake_score(face_crop)
        else:
            fake_prob = heuristic_fake_score(face_crop)
        print(fake_prob)
        label = "Fake" if fake_prob <= 0.25 else "Real"
        print(label)
        results.append({
            "face_id": len(results) + 1,
            "face_img": face_b64,
            "prob_fake": round(float(fake_prob), 3),
            "label": label,
            "method": "Hybrid CNN + Heuristic"
        })

    annotated = img_bgr.copy()

    # Draw face boxes
    for (x, y, w, h), r in zip(faces, results):
        color = (0, 0, 255) if r["label"] == "Fake" else (0, 255, 0)
        cv2.rectangle(annotated, (x, y), (x + w, y + h), color, 2)
        cv2.putText(annotated, f"{r['label']} {r['prob_fake']}", (x, y - 5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

    # -----------------------------
    # FULL BODY CHECK
    # -----------------------------
    body_box = get_full_body_box(img_bgr)
    if body_box:
        bx1, by1, bx2, by2 = body_box
        cv2.rectangle(annotated, (bx1, by1), (bx2, by2), (255, 255, 0), 3)
        cv2.putText(annotated, "FULL BODY", (bx1, by1 - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 0), 2)

    body_score = full_body_score(img_bgr)
    print(body_score)
    # Convert to base64
    annotated_rgb = cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB)
    annotated_b64 = pil_to_base64(Image.fromarray(annotated_rgb))

    return render_template("result.html",
                           results=results,
                           annotated_image=annotated_b64,
                           body_score=round(body_score, 3))


# -----------------------------
# CAPTURE IMAGE
# -----------------------------
@app.route("/capture", methods=["POST"])
def capture():
    try:
        data = request.json["image"]
        header, encoded = data.split(",", 1)
        img_bytes = base64.b64decode(encoded)

        filename = f"capture_{datetime.now().strftime('%Y%m%d%H%M%S')}.png"
        save_path = os.path.join(UPLOAD_FOLDER, filename)

        with open(save_path, "wb") as f:
            f.write(img_bytes)

        return process_image(save_path)

    except Exception as e:
        print("Capture error:", e)
        return {"error": str(e)}, 500


# -----------------------------
# VIDEO DETECTION
# -----------------------------
def process_video(video_path, filename):
    cap = cv2.VideoCapture(video_path)

    if not cap.isOpened():
        flash("Could not open video.")
        return redirect(url_for("index"))

    fps = int(cap.get(cv2.CAP_PROP_FPS))
    width, height = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    out_path = os.path.join(PROCESSED_FOLDER, "processed_" + filename)
    out = cv2.VideoWriter(out_path, cv2.VideoWriter_fourcc(*'mp4v'), fps, (width, height))

    fake_scores = []
    frame_count = 0
    detected = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame_count += 1
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
        faces = cascade.detectMultiScale(gray, 1.1, 4)

        # Filter faces to only upper-body region
        y_limit = get_face_area_limit(frame)
        filtered_faces = []

        for (x, y, w, h) in faces:
            if y_limit is None or y < y_limit:  # accept faces ABOVE shoulders
                filtered_faces.append((x, y, w, h))

        faces = filtered_faces

        for (x, y, w, h) in faces:
            x2, y2 = x + w, y + h
            face_crop = frame[y:y2, x:x2]

            face_pil = Image.fromarray(cv2.cvtColor(face_crop, cv2.COLOR_BGR2RGB))

            if model:
                try:
                    fake_prob = predict_face(model, preprocess(face_pil))
                except:
                    fake_prob = heuristic_fake_score(face_crop)
            else:
                fake_prob = heuristic_fake_score(face_crop)

            label = "Fake" if fake_prob <= 0.3 else "Real"
            color = (0, 0, 255) if label == "Fake" else (0, 255, 0)

            fake_scores.append(fake_prob)
            detected += 1

            cv2.rectangle(frame, (x, y), (x2, y2), color, 2)
            cv2.putText(frame, f"{label} {fake_prob:.2f}", (x, y - 5),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

        out.write(frame)

    cap.release()
    out.release()

    avg_fake = np.mean(fake_scores) if fake_scores else 0.5
    verdict = "Fake" if avg_fake <= 0.3 else "Real"

    msg = f"Processed {frame_count} frames, detected {detected} faces. Avg Fake Score: {avg_fake:.2f}"

    return render_template("video_result.html",
                           video_file=out_path.replace("static/", ""),
                           message=msg,
                           verdict=verdict)


# -----------------------------
# VOICE DETECTION
# -----------------------------
def heuristic_voice_fake_score(audio_path):
    try:
        y, sr = librosa.load(audio_path, sr=None)
        zcr = np.mean(librosa.feature.zero_crossing_rate(y))
        sc = np.mean(librosa.feature.spectral_centroid(y=y, sr=sr))
        energy = np.mean(y ** 2)
        score = (0.4 * zcr + 0.4 * (sc / 5000) + 0.2 * (energy * 10))
        return max(0, min(1, score))
    except:
        return 0.5


def process_voice(audio_path, filename):
    fake_prob = heuristic_voice_fake_score(audio_path)
    label = "Fake" if fake_prob <= 0.3 else "Real"
    return render_template("voice_result.html",
                           label=label,
                           fake_prob=round(fake_prob, 3),
                           filename=filename)


@app.route("/upload_voice", methods=["POST"])
def upload_voice():
    try:
        audio_b64 = request.form["recorded_audio"]
        header, encoded = audio_b64.split(",", 1)
        audio_bytes = base64.b64decode(encoded)

        filename = "recorded_voice.wav"
        save_path = os.path.join(UPLOAD_FOLDER, filename)

        with open(save_path, "wb") as f:
            f.write(audio_bytes)

        return process_voice(save_path, filename)
    except Exception as e:
        print("Voice upload error:", e)
        return {"error": str(e)}, 500


# -----------------------------
# TEXT DETECTION
# -----------------------------
def process_text(text):
    if not text.strip():
        flash("Enter some text")
        return redirect(url_for("index"))

    if TEXT_MODEL_AVAILABLE:
        inputs = tokenizer(text, return_tensors="pt", truncation=True, max_length=512)
        with torch.no_grad():
            outputs = text_model(**inputs)
            probs = F.softmax(outputs.logits, dim=-1)
            fake_score = float(probs[0][1])
    else:
        fake_score = 0.5

    label = "Fake (AI Generated)" if fake_score > 0.5 else "Real (Human Written)"

    return render_template("text_result.html",
                           text=text,
                           score=round(fake_score, 3),
                           label=label)


# -----------------------------
# MAIN ROUTE
# -----------------------------
@app.route("/", methods=["GET", "POST"])
def index():
    if request.method == "POST":

        if 'text_input' in request.form and request.form['text_input'].strip():
            return process_text(request.form['text_input'])

        if 'file' in request.files:
            file = request.files['file']
            if file.filename == "":
                flash("No file selected")
                return redirect(request.url)

            filename = file.filename
            ext = filename.rsplit(".", 1)[-1].lower()
            save_path = os.path.join(UPLOAD_FOLDER, filename)
            file.save(save_path)

            if allowed_file(filename, ALLOWED_IMAGE_EXT):
                return process_image(save_path)
            elif allowed_file(filename, ALLOWED_VIDEO_EXT):
                return process_video(save_path, filename)
            elif allowed_file(filename, ALLOWED_AUDIO_EXT):
                return process_voice(save_path, filename)
            else:
                flash("Unsupported file")
                return redirect(request.url)

    return render_template("index.html")


# -----------------------------
# LIVE VIDEO STREAM
# -----------------------------
camera = cv2.VideoCapture(0)


def generate_frames():
    while True:
        success, frame = camera.read()
        if not success:
            break

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
        faces = cascade.detectMultiScale(gray, 1.1, 4)

        for (x, y, w, h) in faces:
            x2, y2 = x + w, y + h
            face_crop = frame[y:y2, x:x2]

            face_pil = Image.fromarray(cv2.cvtColor(face_crop, cv2.COLOR_BGR2RGB))

            if model:
                try:
                    fake_prob = predict_face(model, preprocess(face_pil))
                except:
                    fake_prob = heuristic_fake_score(face_crop)
            else:
                fake_prob = heuristic_fake_score(face_crop)

            label = "Fake" if fake_prob <= 0.4 else "Real"
            color = (0, 0, 255) if label == "Fake" else (0, 255, 0)

            cv2.rectangle(frame, (x, y), (x2, y2), color, 2)
            cv2.putText(frame, f"{label} {fake_prob:.2f}", (x, y - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)

        ret, buffer = cv2.imencode(".jpg", frame)
        frame = buffer.tobytes()

        yield (
            b"--frame\r\n"
            b"Content-Type: image/jpeg\r\n\r\n" + frame + b"\r\n"
        )


@app.route("/video_feed")
def video_feed():
    return Response(generate_frames(), mimetype="multipart/x-mixed-replace; boundary=frame")


@app.route("/live")
def live():
    return render_template("live.html")


# -----------------------------
# TRAINING GRAPH
# -----------------------------
@app.route("/training-graph")
def training_graph():
    return render_template("training_graph.html")

@app.route("/predict", methods=["POST"])
def predict():
    file = request.files["file"]

    path = os.path.join(UPLOAD_FOLDER, file.filename)
    file.save(path)

    img = cv2.imread(path)

    # ------------------------
    # FACE DEEPFAKE PREDICTION
    # ------------------------
    face_fake_prob = predict_face(img)  # your existing function
    face_label = "Fake" if face_fake_prob > 0.8 else "Real"

    # ------------------------
    # BODY DEEPFAKE PREDICTION
    # ------------------------
    body_prob, body_label = predict_body_fake(img)
    if body_prob is None:
        body_prob = 0
        body_label = "No body detected"

    # ------------------------
    # Render results
    # ------------------------
    return render_template(
        "results.html",
        face_prob=round(float(face_fake_prob), 3),
        face_label=face_label,

        body_prob=round(float(body_prob), 3),
        body_label=body_label,

        method="MobileNetV2 Body Deepfake Classifier",
        image_path=path
    )


def get_face_area_limit(img_bgr):
    """Return Y-limit above which faces can be accepted."""
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    result = pose.process(img_rgb)

    if not result.pose_landmarks:
        return None  # do not restrict

    h, w, _ = img_bgr.shape

    # Shoulder landmarks
    left_shoulder = result.pose_landmarks.landmark[11]
    right_shoulder = result.pose_landmarks.landmark[12]

    shoulder_y = int(((left_shoulder.y + right_shoulder.y) / 2) * h)

    return shoulder_y
@app.route("/detect_face", methods=["POST"])
def detect_face():
    file = request.files["file"]
    path = os.path.join(UPLOAD_FOLDER, file.filename)
    file.save(path)

    return process_image(path)   # already working


@app.route("/detect_body", methods=["POST"])
def detect_body():
    file = request.files["file"]
    filename = file.filename
    path = os.path.join(UPLOAD_FOLDER, filename)
    file.save(path)

    img = cv2.imread(path)

    body_prob, body_label = predict_body_fake(img)
    if body_prob is None:
        body_prob = 0
        body_label = "No full body detected"

    return render_template(
        "body_result.html",
        body_prob=round(float(body_prob), 3),
        body_label=body_label,
        method="MobileNetV2 Body Deepfake Classifier",
        image_path=filename         # <--- IMPORTANT!
    )
@app.route('/uploads/<path:filename>')
def uploaded_file(filename):
    return send_from_directory('uploads', filename)
# -------------------------------------------------------------
# AI GENERATED IMAGE DETECTION  (Noise Patterns + Texture)
# -------------------------------------------------------------
def ai_generated_score(img_bgr):
    """
    Improved AI-generated image detection using
    - Frequency domain anomalies
    - GAN noise signatures
    - Local binary patterns
    """

    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    gray = cv2.resize(gray, (256, 256))

    # ============================
    # 1. FFT (AI images have unusual mid-frequency peaks)
    # ============================
    f = np.fft.fft2(gray)
    fshift = np.fft.fftshift(f)
    magnitude_spectrum = 20 * np.log(np.abs(fshift) + 1)

    mid_freq_energy = np.mean(magnitude_spectrum[80:180, 80:180])
    fft_score = max(0, min(1, (mid_freq_energy - 120) / 80))

    # ============================
    # 2. Local Binary Pattern (LBP) texture variation
    # ============================
    lbp = cv2.Laplacian(gray, cv2.CV_64F)
    lbp_std = np.std(lbp)
    lbp_score = max(0, min(1, (40 - lbp_std) / 40))

    # ============================
    # 3. GAN noise inconsistency
    # ============================
    noise = gray.astype(float) - cv2.GaussianBlur(gray, (3,3), 0)
    noise_std = np.std(noise)
    noise_score = max(0, min(1, (noise_std - 8) / 12))

    # ============================
    # FINAL SCORE
    # ============================
    final = 0.4 * fft_score + 0.3 * lbp_score + 0.3 * noise_score

    return round(final, 3)

@app.route("/detect_ai_image", methods=["POST"])
def detect_ai_image():
    file = request.files["file"]
    filename = file.filename
    path = os.path.join(UPLOAD_FOLDER, filename)
    file.save(path)

    img = cv2.imread(path)

    # AI OR ORIGINAL SCORE
    ai_score = ai_generated_score(img)
    label = "AI Generated" if ai_score < 0.39\
        else "Original Image"

    return render_template(
        "ai_result.html",
        score=ai_score,
        label=label,
        image_path=filename
    )

# -----------------------------
# RUN SERVER
# -----------------------------
if __name__ == "__main__":
    app.run(debug=True)
