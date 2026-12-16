from pathlib import Path
import cv2
import gdown
import numpy as np
import streamlit as st
from PIL import Image
from tensorflow.keras.models import load_model

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "model.h5"
GDRIVE_FILE_ID = "1xY3bFG9KVvEfeqnlo45e8nnYcBWwCYLk"

INPUT_CHANNELS = 3
NORMALIZE = True
UNCERTAIN_THRESHOLD = 0.45

st.set_page_config(page_title="Facial Expression & Emoji Detector", page_icon="😄")
st.title("😄 Facial Expression & Emoji Detector")
st.write("Upload an image or capture from camera to detect facial expressions and map them to emojis.")

EMOTIONS = [
    ("Angry", "😡"),
    ("Disgust", "🤢"),
    ("Fear", "😨"),
    ("Happy", "😄"),
    ("Sad", "😢"),
    ("Surprise", "😲"),
    ("Neutral", "😐"),
]


def ensure_model_file():
    if MODEL_PATH.exists() and MODEL_PATH.is_file():
        return MODEL_PATH

    if GDRIVE_FILE_ID:
        with st.spinner("Downloading model weights from Google Drive..."):
            url = f"https://drive.google.com/uc?id={GDRIVE_FILE_ID}"
            gdown.download(url, str(MODEL_PATH), quiet=False)

    return MODEL_PATH


@st.cache_resource
def get_model():
    resolved_model = ensure_model_file()
    candidates = [
        resolved_model,
        BASE_DIR / "model.h5",
        BASE_DIR / "model (1).h5",
        *BASE_DIR.glob("*.h5"),
    ]
    for path in candidates:
        if path.exists() and path.is_file():
            return load_model(str(path), compile=False)
    raise FileNotFoundError(f"Could not find .h5 model file in {BASE_DIR}.")


@st.cache_resource
def get_face_cascade():
    try:
        haarcascades_dir = getattr(getattr(cv2, "data", None), "haarcascades", "")
        cascade_path = str(Path(haarcascades_dir) / "haarcascade_frontalface_default.xml")
        cascade = cv2.CascadeClassifier(cascade_path)
        if cascade is not None and not cascade.empty():
            return cascade
    except Exception:
        pass
    return None


def get_center_crop(rgb_img, ratio=0.65):
    h, w, _ = rgb_img.shape
    crop_w = max(24, int(w * ratio))
    crop_h = max(24, int(h * ratio))
    x1 = max(0, (w - crop_w) // 2)
    y1 = max(0, (h - crop_h) // 2)
    x2 = min(w, x1 + crop_w)
    y2 = min(h, y1 + crop_h)
    return rgb_img[y1:y2, x1:x2]


def prepare_input(face_rgb):
    pil_gray = Image.fromarray(face_rgb).convert("L").resize((48, 48), Image.Resampling.BILINEAR)
    if INPUT_CHANNELS == 1:
        arr = np.array(pil_gray, dtype="float32")[..., np.newaxis]
    else:
        arr = np.array(pil_gray.convert("RGB"), dtype="float32")

    if NORMALIZE:
        arr = arr / 255.0

    return np.expand_dims(arr, axis=0)


def predict_face(face_rgb):
    arr = prepare_input(face_rgb)
    preds = model.predict(arr, verbose=0)[0]

    top2_idx = np.argsort(preds)[::-1][:2]
    top2 = [(EMOTIONS[i][0], EMOTIONS[i][1], float(preds[i])) for i in top2_idx]
    label, emoji, conf = top2[0]
    uncertain = conf < UNCERTAIN_THRESHOLD
    return label, emoji, conf, uncertain, top2, preds


def show_probabilities(preds):
    st.caption("Class Probabilities:")
    chart_data = {name: float(prob) for (name, _), prob in zip(EMOTIONS, preds)}
    st.bar_chart(chart_data)
    st.write({name: round(float(prob) * 100, 1) for (name, _), prob in zip(EMOTIONS, preds)})


def render_prediction(title_prefix, label, emoji, conf, uncertain, top2, preds):
    status = " (Uncertain)" if uncertain else ""
    st.subheader(f"{title_prefix}: {emoji} {label} — {conf*100:.1f}%{status}")
    st.caption(
        f"Top 2: {top2[0][0]} ({top2[0][2]*100:.1f}%) | {top2[1][0]} ({top2[1][2]*100:.1f}%)"
    )
    show_probabilities(preds)


model = get_model()
face_cascade = get_face_cascade()
if face_cascade is None:
    st.error(f"Face detector failed to load (OpenCV {cv2.__version__}). Install OpenCV 4.x.")
    st.stop()

source = st.radio("Select image source:", ["Upload Image", "Camera"], horizontal=True)

img_file = (
    st.file_uploader("Upload an image", type=["jpg", "jpeg", "png"])
    if source == "Upload Image"
    else st.camera_input("Take a photo")
)

if img_file is not None:
    pil_img = Image.open(img_file).convert("RGB")
    rgb_img = np.array(pil_img)
    faces = []

    if face_cascade is not None:
        try:
            gray_full = cv2.cvtColor(rgb_img, cv2.COLOR_RGB2GRAY)
            faces = face_cascade.detectMultiScale(
                gray_full, scaleFactor=1.1, minNeighbors=5, minSize=(60, 60)
            )
        except Exception:
            faces = []

    if len(faces) == 0:
        st.warning("No faces detected. Using center crop for prediction.")
        center_face = get_center_crop(rgb_img, ratio=0.65)
        label, emoji, conf, uncertain, top2, preds = predict_face(center_face)
        status = " (Uncertain)" if uncertain else ""
        st.image(
            center_face,
            caption=f"{emoji} {label} ({conf*100:.1f}%){status}",
            use_container_width=True,
        )
        render_prediction("Prediction", label, emoji, conf, uncertain, top2, preds)
    else:
        drawn_img = rgb_img.copy()
        results = []

        for (x, y, w, h) in faces:
            pad_x, pad_y = int(w * 0.05), int(h * 0.05)
            x1, y1 = max(0, x - pad_x), max(0, y - pad_y)
            x2, y2 = min(rgb_img.shape[1], x + w + pad_x), min(
                rgb_img.shape[0], y + h + pad_y
            )
            face_crop = rgb_img[y1:y2, x1:x2]

            label, emoji, conf, uncertain, top2, preds = predict_face(face_crop)
            results.append((label, emoji, conf, uncertain, top2, preds))

            try:
                cv2.rectangle(drawn_img, (x1, y1), (x2, y2), (0, 200, 0), 2)
                cv2.putText(
                    drawn_img,
                    f"{label} {conf*100:.0f}%",
                    (x1, max(y1 - 10, 20)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (0, 200, 0),
                    2,
                )
            except Exception:
                pass

        st.image(drawn_img, caption="Detected Faces", use_container_width=True)
        for idx, (label, emoji, conf, uncertain, top2, preds) in enumerate(results, start=1):
            prefix = f"Detected Face #{idx}" if len(results) > 1 else "Detected Face"
            render_prediction(prefix, label, emoji, conf, uncertain, top2, preds)
