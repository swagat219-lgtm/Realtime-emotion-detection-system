import cv2
import numpy as np
import tensorflow as tf
from flask import Flask, render_template, Response, request, redirect, url_for, session
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.image import img_to_array

app = Flask(__name__)
app.secret_key = "your_secret_key"

# User credentials
users = {
    "Swagat Ranjan Sahoo": "swag123",
    "Akash Patnaik": "akash123",
    "Amit Kumar Nayak": "Amit123"
}

# Load trained emotion model
model = load_model("emotiondetector.h5")

# Define class labels for emotions
emotion_labels = ['Angry', 'Disgust', 'Fear', 'Happy', 'Neutral', 'Sad', 'Surprise']

# OpenCV face detector
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")

# Initialize webcam
camera = cv2.VideoCapture(0)
camera.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)  # Set width
camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)  # Set height

def detect_emotion():
    while True:
        success, frame = camera.read()
        if not success:
            break

        # Convert frame to grayscale for face detection
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = face_cascade.detectMultiScale(gray, scaleFactor=1.2, minNeighbors=6, minSize=(60, 60))

        # Define positions for displaying output at the bottom
        frame_height = frame.shape[0]
        output_text_y = frame_height - 20  # Position for output text
        
        emotion_accuracies = []

        for (x, y, w, h) in faces:
            # Extract face region
            roi_gray = gray[y:y+h, x:x+w]
            roi_gray = cv2.resize(roi_gray, (48, 48))
            roi_gray = roi_gray.astype("float") / 255.0
            roi_gray = img_to_array(roi_gray)
            roi_gray = np.expand_dims(roi_gray, axis=0)

            # Predict emotion
            predictions = model.predict(roi_gray)[0]
            emotion_accuracies = [(emotion_labels[i], predictions[i] * 100) for i in range(len(predictions))]
            emotion_accuracies.sort(key=lambda x: x[1], reverse=True)

            top_emotion = emotion_accuracies[0]
            emotion = top_emotion[0]
            accuracy = top_emotion[1]

            # Draw face bounding box
            cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)

            # Display detected emotion near face
            text = f"{emotion} ({accuracy:.2f}%)"
            cv2.putText(frame, text, (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

            # Show the OUTPUT at the BOTTOM in RED
            output_text = f"OUTPUT: {emotion} ({accuracy:.2f}%)"
            cv2.putText(frame, output_text, (50, output_text_y), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 3)
        
        # Draw accuracy breakdown
        overlay = frame.copy()
        cv2.rectangle(overlay, (10, 50), (250, 250), (0, 0, 0), -1)
        alpha = 0.6
        frame = cv2.addWeighted(overlay, alpha, frame, 1 - alpha, 0)
        
        y_offset = 70
        for emotion, acc in emotion_accuracies:
            cv2.putText(frame, f"{emotion}: {acc:.2f}%", (20, y_offset), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
            y_offset += 25

        # Encode frame as JPEG
        _, buffer = cv2.imencode(".jpg", frame)
        frame_bytes = buffer.tobytes()

        yield (b"--frame\r\n"
               b"Content-Type: image/jpeg\r\n\r\n" + frame_bytes + b"\r\n")

@app.route("/", methods=["GET", "POST"])
def login():
    if request.method == "POST":
        username = request.form["username"]
        password = request.form["password"]

        if username in users and users[username] == password:
            session["user"] = username
            return redirect(url_for("index"))
        else:
            return render_template("login.html", error="Invalid username or password")

    return render_template("login.html")

@app.route("/index")
def index():
    if "user" not in session:
        return redirect(url_for("login"))
    return render_template("index.html", username=session["user"])

@app.route("/video_feed")
def video_feed():
    if "user" not in session:
        return redirect(url_for("login"))
    return Response(detect_emotion(), mimetype="multipart/x-mixed-replace; boundary=frame")

@app.route("/logout")
def logout():
    session.pop("user", None)
    return redirect(url_for("login"))

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True)
