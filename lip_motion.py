import cv2
import mediapipe as mp
import numpy as np

# Initialize Mediapipe FaceMesh
mp_face_mesh = mp.solutions.face_mesh
face_mesh = mp_face_mesh.FaceMesh(refine_landmarks=True)

# Mouth landmark indices (from Mediapipe FaceMesh)
UPPER_LIP = [13, 14]   # Approx upper middle lip
LOWER_LIP = [17, 18]   # Approx lower middle lip

# Function to calculate lip distance (movement measure)
def lip_distance(landmarks, image_shape):
    h, w, _ = image_shape
    upper = np.mean([(landmarks[i].x * w, landmarks[i].y * h) for i in UPPER_LIP], axis=0)
    lower = np.mean([(landmarks[i].x * w, landmarks[i].y * h) for i in LOWER_LIP], axis=0)
    return np.linalg.norm(upper - lower)

# Start webcam
cap = cv2.VideoCapture(0)

baseline_dist = None
threshold = 2.0  # Adjust sensitivity (higher = less sensitive)

while True:
    ret, frame = cap.read()
    if not ret:
        break
    
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = face_mesh.process(rgb_frame)

    if results.multi_face_landmarks:
        for face_landmarks in results.multi_face_landmarks:
            dist = lip_distance(face_landmarks.landmark, frame.shape)

            if baseline_dist is None:
                baseline_dist = dist  # Initialize baseline when mouth is closed

            if abs(dist - baseline_dist) > threshold:
                text = "Mouth Moving"
                color = (0, 255, 0)
            else:
                text = "Mouth Still"
                color = (0, 0, 255)

            cv2.putText(frame, text, (30, 50), cv2.FONT_HERSHEY_SIMPLEX, 
                        1, color, 2, cv2.LINE_AA)

    cv2.imshow("Lip Motion Detection", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
