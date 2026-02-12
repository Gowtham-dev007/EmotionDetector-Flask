import os

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"

from flask import Flask, render_template, request, url_for
import cv2
import numpy as np
from tensorflow.keras.models import load_model

app = Flask(__name__)

# Upload folder setup
app.config["UPLOAD_FOLDER"] = "static/uploads"
os.makedirs(app.config["UPLOAD_FOLDER"], exist_ok=True)

# Load model
model = load_model("emotion_detection_model.h5")

# ✅ FIX: Labels MUST match model output neurons
# Common FER2013 model = 7 classes
emotion_labels = ["Angry", "Disgust", "Fear", "Happy", "Sad", "Surprise", "Neutral"]

# Face detector
face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)


@app.route("/")
def login():
    return render_template("login.html")


@app.route("/dashboard")
def dashboard():
    return render_template("dashboard.html")


@app.route("/detect", methods=["POST"])
def detect():
    if "image" not in request.files:
        return "No image uploaded"

    file = request.files["image"]
    if file == "":
        return "No selected file"

    path = os.path.join(app.config["UPLOAD_FOLDER"], file.filename)
    file.save(path)

    # Read image safely
    img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        return "Invalid image file"

    faces = face_cascade.detectMultiScale(img, scaleFactor=1.3, minNeighbors=5)

    emotion = "No Face Detected"

    for x, y, w, h in faces:
        face = img[y : y + h, x : x + w]
        face = cv2.resize(face, (48, 48))
        face = face.astype("float32") / 255.0
        face = np.reshape(face, (1, 48, 48, 1))

        prediction = model.predict(face, verbose=0)

        index = np.argmax(prediction)

        # ✅ Absolute safety check
        if index < len(emotion_labels):
            emotion = emotion_labels[index]
        else:
            emotion = "Unknown Emotion"

        break  # only first detected face

    recommendation = {
        "Happy": (
            "You are in a positive and energetic mindset. "
            "Utilize this momentum by solving challenging problems, "
            "attempting mock tests, or learning a new concept. "
            "This is a great time for productive learning."
        ),
        "Neutral": (
            "You are calm and balanced. "
            "Follow your regular study plan, revise key concepts, "
            "and maintain consistency to strengthen your understanding."
        ),
        "Sad": (
            "It’s okay to feel low sometimes. "
            "Start with simple and familiar topics, "
            "set small achievable goals, and reward yourself after completion. "
            "Progress will gradually lift your mood."
        ),
        "Angry": (
            "Strong emotions can affect focus. "
            "Take a short break, practice deep breathing, or do light physical activity. "
            "Return to study once you feel calmer and more focused."
        ),
        "Stressed": (
            "Stress can reduce learning efficiency. "
            "Try light revision, listen to calming music, or organize your notes. "
            "Focus on understanding rather than memorizing."
        ),
        "Fear": (
            "Fear often comes from uncertainty. "
            "Break topics into small steps, practice slowly, "
            "and build confidence through repetition and gradual improvement."
        ),
        "Disgust": (
            "A negative environment can affect motivation. "
            "Change your study location, refresh your surroundings, "
            "and switch to an interesting topic to regain focus."
        ),
        "Surprise": (
            "You are mentally alert and engaged. "
            "Use this moment to explore creative learning methods, "
            "such as videos, practical examples, or interactive exercises."
        ),
    }.get(emotion, "Upload a clear face image.")
    print('Emotion Detected:', path)
    imgUrl = url_for("static", filename="uploads/" + file.filename)
    return render_template(
        "result.html", emotion=emotion, recommendation=recommendation, image=imgUrl
    )


if __name__ == "__main__":
    app.run(debug=True)
