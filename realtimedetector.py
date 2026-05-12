import cv2
import numpy as np
from keras.models import model_from_json
import threading

# Load the trained emotion detection model
with open("emotiondetector.json", "r") as json_file:
    model = model_from_json(json_file.read())

model.load_weights("emotiondetector.h5")

# Load Haarcascade for face detection
haar_file = cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
face_cascade = cv2.CascadeClassifier(haar_file)

# Emotion labels (Removing 'Fear')
labels = {0: 'Angry', 1: 'Disgust', 3: 'Happy', 4: 'Neutral', 5: 'Sad', 6: 'Surprise'}

# Function to preprocess image for model
def extract_features(image):
    feature = np.array(image, dtype="float32").reshape(1, 48, 48, 1)
    return feature / 255.0  # Normalize

# Initialize webcam with DirectShow for smooth Windows performance
webcam = cv2.VideoCapture(0, cv2.CAP_DSHOW)
webcam.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
webcam.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

def detect_emotion():
    screen_width = 1280
    screen_height = 720
    table_width = int(screen_width * 0.3)
    video_width = int(screen_width * 0.7)
    
    while True:
        ret, frame = webcam.read()
        if not ret:
            print("❌ Error: Cannot capture image")
            break

        frame = cv2.resize(frame, (video_width, screen_height))
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        
        # Create black background for emotion table on the left side
        emotion_table = np.zeros((screen_height, table_width, 3), dtype=np.uint8)
        cv2.putText(emotion_table, "Emotion", (50, 50), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (255, 255, 255), 2)
        cv2.putText(emotion_table, "Accuracy", (table_width // 2 + 50, 50), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (255, 255, 255), 2)
        
        # Improve face detection by tweaking parameters
        faces = face_cascade.detectMultiScale(
            gray, scaleFactor=1.1, minNeighbors=6, minSize=(60, 60)
        )

        emotion_texts = []
        percentages = {}
        
        for (x, y, w, h) in faces:
            try:
                face_img = gray[y:y+h, x:x+w]
                face_img = cv2.resize(face_img, (48, 48))

                img = extract_features(face_img)
                pred = model.predict(img, verbose=0)
                
                # Get prediction label and confidence score
                prediction_index = np.argmax(pred)

                # Skip 'Fear' emotion
                if prediction_index == 2:
                    continue

                prediction_label = labels.get(prediction_index, "Unknown")
                confidence = pred[0][prediction_index] * 100
                
                # Get percentages of all emotions (excluding 'Fear')
                percentages = {labels[i]: pred[0][i] * 100 for i in labels}
                
                emotion_texts.append((prediction_label, confidence))
                
                # Adjust face bounding box to be centered
                face_center_x = x + w // 2
                face_center_y = y + h // 2
                box_x = face_center_x - w // 2
                box_y = face_center_y - h // 2
                
                cv2.rectangle(frame, (box_x, box_y), (box_x + w, box_y + h), (0, 255, 0), 2)
                
                # Display prediction label on frame
                text = f"{prediction_label} ({confidence:.2f}%)"
                cv2.putText(frame, text, (box_x, box_y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
            except Exception as e:
                print(f"⚠ Error processing face: {e}")
        
        # Add all emotion percentages to the table
        start_y = 100
        for i, (emotion, percentage) in enumerate(percentages.items()):
            cv2.putText(emotion_table, f"{emotion}", (50, start_y + i * 40), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 255), 2)
            cv2.putText(emotion_table, f"{percentage:.2f}%", (table_width // 2  + 50, start_y + i * 40), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 255), 2)
        
        # Display the highest detected emotion at the bottom of the table
        if emotion_texts:
            highest_emotion, highest_confidence = max(emotion_texts, key=lambda x: x[1])
            cv2.putText(emotion_table, "OUTPUT:", (50, screen_height - 80), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (255, 255, 255), 2)
            cv2.putText(emotion_table, f"{highest_emotion} ({highest_confidence:.2f}%)", (50, screen_height - 40), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 255, 255), 2)
        
        # Combine emotion table and frame
        combined_frame = np.hstack((emotion_table, frame))

        cv2.imshow("Real-Time Emotion Detection", combined_frame)

        # Press 'q' to exit
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
    
    webcam.release()
    cv2.destroyAllWindows()

# Run detection in a separate thread to ensure smooth UI
thread = threading.Thread(target=detect_emotion, daemon=True)
thread.start()
thread.join()
