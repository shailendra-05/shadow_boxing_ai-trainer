import streamlit as st
import cv2
import mediapipe as mp
import numpy as np
import torch
from torch import nn

#Streamlit ui
st.set_page_config(
    page_title="AI Shadow Boxing Trainer",
    page_icon="🥊",
    layout="centered"
)

#title
st.title("🥊 AI Shadow Boxing Trainer")
st.write("Real-Time Punch Detection using MediaPipe + PyTorch")

st.success("Model Accuracy: 63%")

st.markdown("""
### Tech Stack
- Python
- OpenCV
- MediaPipe
- PyTorch
- Streamlit
""")

# Sidebar
st.sidebar.title("📌 Project Info")

st.sidebar.write("""
### Features
- Real-time punch detection
- MediaPipe pose tracking
- PyTorch neural network
- Streamlit interface

### Punch Classes
- Jab
- Cross
- Left Hook
- Right Hook
- Left Uppercut
- Right Uppercut
""")

# Device
device = "cuda" if torch.cuda.is_available() else "cpu"

# Model
class PunchModel(nn.Module):
    def __init__(self):
        super().__init__()

        self.shared = nn.Sequential(
            nn.Linear(12, 64),
            nn.ReLU(),
            nn.Linear(64, 32),
            nn.ReLU()
        )

        self.classifier = nn.Linear(32, 6)
        self.regressor = nn.Linear(32, 12)

    def forward(self, x):
        x = self.shared(x)

        punch = self.classifier(x)
        correction = self.regressor(x)

        return punch, correction


# Load state dict
model = PunchModel().to(device)

model.load_state_dict(
    torch.load("shadow_model.pth", map_location=device)
)

model.eval()

# load labels
labels = np.load("labels.npy", allow_pickle=True)

# mediapipe
mp_pose = mp.solutions.pose
mp_drawing = mp.solutions.drawing_utils

pose = mp_pose.Pose(
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)

# ANgle calculation
def calculate_angle(a, b, c):

    a = np.array(a)
    b = np.array(b)
    c = np.array(c)

    radians = (
        np.arctan2(c[1] - b[1], c[0] - b[0]) -
        np.arctan2(a[1] - b[1], a[0] - b[0])
    )

    angle = np.abs(radians * 180.0 / np.pi)

    if angle > 180:
        angle = 360 - angle

    return angle


# Camera
run = st.checkbox("✅ Start Camera")

FRAME_WINDOW = st.image([])

cap = cv2.VideoCapture(0)

while run:

    ret, frame = cap.read()

    if not ret:
        st.error("Camera not working")
        break

    # BGR -> RGB
    image = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    # PROCESS
    results = pose.process(image)

    # RGB -> BGR
    image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)

    try:

        landmarks = results.pose_landmarks.landmark

        # Body Points Retriveral
        points = {
            "LEFT_SHOULDER": landmarks[mp_pose.PoseLandmark.LEFT_SHOULDER.value],
            "RIGHT_SHOULDER": landmarks[mp_pose.PoseLandmark.RIGHT_SHOULDER.value],

            "LEFT_ELBOW": landmarks[mp_pose.PoseLandmark.LEFT_ELBOW.value],
            "RIGHT_ELBOW": landmarks[mp_pose.PoseLandmark.RIGHT_ELBOW.value],

            "LEFT_WRIST": landmarks[mp_pose.PoseLandmark.LEFT_WRIST.value],
            "RIGHT_WRIST": landmarks[mp_pose.PoseLandmark.RIGHT_WRIST.value],

            "LEFT_HIP": landmarks[mp_pose.PoseLandmark.LEFT_HIP.value],
            "RIGHT_HIP": landmarks[mp_pose.PoseLandmark.RIGHT_HIP.value],

            "LEFT_KNEE": landmarks[mp_pose.PoseLandmark.LEFT_KNEE.value],
            "RIGHT_KNEE": landmarks[mp_pose.PoseLandmark.RIGHT_KNEE.value],

            "LEFT_ANKLE": landmarks[mp_pose.PoseLandmark.LEFT_ANKLE.value],
            "RIGHT_ANKLE": landmarks[mp_pose.PoseLandmark.RIGHT_ANKLE.value],

            "LEFT_INDEX": landmarks[mp_pose.PoseLandmark.LEFT_INDEX.value],
            "RIGHT_INDEX": landmarks[mp_pose.PoseLandmark.RIGHT_INDEX.value],

            "LEFT_HEEL": landmarks[mp_pose.PoseLandmark.LEFT_HEEL.value],
            "RIGHT_HEEL": landmarks[mp_pose.PoseLandmark.RIGHT_HEEL.value]
        }

        # Angles retirval
        left_elbow = calculate_angle(
            [points["LEFT_SHOULDER"].x, points["LEFT_SHOULDER"].y],
            [points["LEFT_ELBOW"].x, points["LEFT_ELBOW"].y],
            [points["LEFT_WRIST"].x, points["LEFT_WRIST"].y]
        )

        right_elbow = calculate_angle(
            [points["RIGHT_SHOULDER"].x, points["RIGHT_SHOULDER"].y],
            [points["RIGHT_ELBOW"].x, points["RIGHT_ELBOW"].y],
            [points["RIGHT_WRIST"].x, points["RIGHT_WRIST"].y]
        )

        left_shoulder = calculate_angle(
            [points["LEFT_ELBOW"].x, points["LEFT_ELBOW"].y],
            [points["LEFT_SHOULDER"].x, points["LEFT_SHOULDER"].y],
            [points["LEFT_HIP"].x, points["LEFT_HIP"].y]
        )

        right_shoulder = calculate_angle(
            [points["RIGHT_ELBOW"].x, points["RIGHT_ELBOW"].y],
            [points["RIGHT_SHOULDER"].x, points["RIGHT_SHOULDER"].y],
            [points["RIGHT_HIP"].x, points["RIGHT_HIP"].y]
        )

        left_knee = calculate_angle(
            [points["LEFT_HIP"].x, points["LEFT_HIP"].y],
            [points["LEFT_KNEE"].x, points["LEFT_KNEE"].y],
            [points["LEFT_ANKLE"].x, points["LEFT_ANKLE"].y]
        )

        right_knee = calculate_angle(
            [points["RIGHT_HIP"].x, points["RIGHT_HIP"].y],
            [points["RIGHT_KNEE"].x, points["RIGHT_KNEE"].y],
            [points["RIGHT_ANKLE"].x, points["RIGHT_ANKLE"].y]
        )

        left_wrist = calculate_angle(
            [points["LEFT_ELBOW"].x, points["LEFT_ELBOW"].y],
            [points["LEFT_WRIST"].x, points["LEFT_WRIST"].y],
            [points["LEFT_INDEX"].x, points["LEFT_INDEX"].y]
        )

        right_wrist = calculate_angle(
            [points["RIGHT_ELBOW"].x, points["RIGHT_ELBOW"].y],
            [points["RIGHT_WRIST"].x, points["RIGHT_WRIST"].y],
            [points["RIGHT_INDEX"].x, points["RIGHT_INDEX"].y]
        )

        left_ankle = calculate_angle(
            [points["LEFT_KNEE"].x, points["LEFT_KNEE"].y],
            [points["LEFT_ANKLE"].x, points["LEFT_ANKLE"].y],
            [points["LEFT_HEEL"].x, points["LEFT_HEEL"].y]
        )

        right_ankle = calculate_angle(
            [points["RIGHT_KNEE"].x, points["RIGHT_KNEE"].y],
            [points["RIGHT_ANKLE"].x, points["RIGHT_ANKLE"].y],
            [points["RIGHT_HEEL"].x, points["RIGHT_HEEL"].y]
        )

        left_hip = calculate_angle(
            [points["LEFT_SHOULDER"].x, points["LEFT_SHOULDER"].y],
            [points["LEFT_HIP"].x, points["LEFT_HIP"].y],
            [points["LEFT_KNEE"].x, points["LEFT_KNEE"].y]
        )

        right_hip = calculate_angle(
            [points["RIGHT_SHOULDER"].x, points["RIGHT_SHOULDER"].y],
            [points["RIGHT_HIP"].x, points["RIGHT_HIP"].y],
            [points["RIGHT_KNEE"].x, points["RIGHT_KNEE"].y]
        )

        # Features i.e Labels
        features = np.array([
            left_elbow,
            right_elbow,
            left_shoulder,
            right_shoulder,
            left_knee,
            right_knee,
            left_wrist,
            right_wrist,
            left_ankle,
            right_ankle,
            left_hip,
            right_hip
        ]) / 180.0

        features_tensor = torch.tensor(
            features,
            dtype=torch.float32
        ).unsqueeze(0).to(device)

        # Predictons
        with torch.no_grad():

            output, _ = model(features_tensor)

            probabilities = torch.softmax(output, dim=1)

            confidence, predicted = torch.max(probabilities, 1)

            if confidence.item() < 0.75:
                punch = "No Punch Detected"
            else:
                punch = labels[predicted.item()]

        
        cv2.rectangle(image, (10, 10), (430, 120), (0, 0, 0), -1)

        cv2.putText(
            image,
            f"Punch: {punch}",
            (20, 50),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (0, 255, 0),
            2
        )

        cv2.putText(
            image,
            f"Confidence: {confidence.item():.2f}",
            (20, 90),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (255, 255, 0),
            2
        )

        # drawing landmarks
        mp_drawing.draw_landmarks(
            image,
            results.pose_landmarks,
            mp_pose.POSE_CONNECTIONS
        )

    except:
        pass

    # Frame
    FRAME_WINDOW.image(image, channels="BGR")


cap.release()
cv2.destroyAllWindows()

# Footer
st.markdown("---")
st.caption("AI Shadow Boxing Trainer | Final Year Project")
# streamlit run app.py