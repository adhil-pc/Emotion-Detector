
import cv2
import numpy as np
from pathlib import Path
from tensorflow.keras.models import load_model

print("Starting Emotion Detection...")


# 1. LOAD TRAINED MODEL

model_path = Path(__file__).parent / "second_model.keras"

if not model_path.exists():
    raise FileNotFoundError("second_model.keras not found!")

model = load_model(model_path)

print("Model loaded successfully!")


# 2. EMOTION CLASSES

classes = [
    "angry",
    "disgust",
    "fear",
    "happy",
    "neutral",
    "sad",
    "surprise"
]


# 3. LOAD HAAR CASCADE

face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades +
    "haarcascade_frontalface_default.xml"
)

if face_cascade.empty():
    raise RuntimeError("Failed to load Haar Cascade!")

print("Face detector loaded successfully!")


# 4. PREPROCESSING FUNCTION

def preprocess_face(face_img):

    face = cv2.resize(face_img, (48, 48))

    face = face.astype("float32")

    face = np.expand_dims(face, axis=-1)

    face = np.expand_dims(face, axis=0)

    return face


# 5. EMOTION PREDICTION

def predict_emotion(face_img):

    processed = preprocess_face(face_img)

    prediction = model.predict(processed, verbose=0)

    class_idx = np.argmax(prediction[0])

    confidence = prediction[0][class_idx]

    return classes[class_idx], confidence


# 6. START WEBCAM

cap = cv2.VideoCapture(1, cv2.CAP_DSHOW)

if not cap.isOpened():
    raise RuntimeError("Could not access webcam!")

cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

print("Webcam connected successfully!")
print("Press Q to exit.")


# 7. REAL-TIME EMOTION DETECTION

try:

    while True:

        ret, frame = cap.read()

        if not ret:
            print("Failed to capture frame!")
            break

        gray = cv2.cvtColor(
            frame,
            cv2.COLOR_BGR2GRAY
        )

        faces = face_cascade.detectMultiScale(
            gray,
            scaleFactor=1.1,
            minNeighbors=5,
            minSize=(30, 30)
        )

        for (x, y, w, h) in faces:

            face_gray = gray[y:y+h, x:x+w]

            label, confidence = predict_emotion(face_gray)

            display_text = (
                f"{label}: {confidence * 100:.1f}%"
            )

            cv2.rectangle(
                frame,
                (x, y),
                (x+w, y+h),
                (0, 255, 0),
                2
            )

            cv2.putText(
                frame,
                display_text,
                (x, max(y-10, 25)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 255, 0),
                2
            )

        cv2.imshow("FER2013 Emotion Recognition", frame)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

finally:

    cap.release()
    cv2.destroyAllWindows()

    print("Webcam released successfully!")
