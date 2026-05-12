import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python.vision import FaceLandmarker, FaceLandmarkerOptions
from mediapipe.tasks.python.vision import RunningMode
from scipy.spatial import distance
import numpy as np

LEFT_EYE  = [362, 385, 387, 263, 373, 380]
RIGHT_EYE = [33,  160, 158, 133, 153, 144]

def calcul_ear(landmarks, indices, w, h):
    pts = [(landmarks[i].x * w, landmarks[i].y * h) for i in indices]
    A = distance.euclidean(pts[1], pts[5])
    B = distance.euclidean(pts[2], pts[4])
    C = distance.euclidean(pts[0], pts[3])
    return (A + B) / (2.0 * C)

# Nouveau chemin vers le modèle téléchargé
MODEL_PATH = "face_landmarker.task"

options = FaceLandmarkerOptions(
    base_options=python.BaseOptions(model_asset_path=MODEL_PATH),
    running_mode=RunningMode.IMAGE,
    num_faces=1,
    min_face_detection_confidence=0.5,
    min_tracking_confidence=0.5
)

cap = cv2.VideoCapture(1)  # DroidCam apparaît souvent en index 1
compteur = 0
SEUIL = 0.25

print("Démarrage... appuie sur Q pour quitter")

with FaceLandmarker.create_from_options(options) as detector:
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            print("Webcam non trouvée !")
            break

        h, w = frame.shape[:2]
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        # Convertir pour la nouvelle API
        mp_image = mp.Image(
            image_format=mp.ImageFormat.SRGB,
            data=rgb
        )
        results = detector.detect(mp_image)

        if results.face_landmarks:
            lms = results.face_landmarks[0]

            ear_g   = calcul_ear(lms, LEFT_EYE,  w, h)
            ear_d   = calcul_ear(lms, RIGHT_EYE, w, h)
            ear_moy = (ear_g + ear_d) / 2.0

            if ear_moy < SEUIL:
                compteur += 1
                couleur = (0, 0, 255)
                if compteur >= 20:
                    cv2.putText(frame, "SOMNOLENCE DETECTEE !",
                               (20, 70),
                               cv2.FONT_HERSHEY_SIMPLEX,
                               0.9, (0, 0, 255), 2)
            else:
                compteur = 0
                couleur  = (0, 255, 0)

            cv2.putText(frame, f"EAR: {ear_moy:.3f}",
                       (20, 30),
                       cv2.FONT_HERSHEY_SIMPLEX,
                       0.8, couleur, 2)

            cv2.putText(frame, f"Frames fermees: {compteur}",
                       (20, 55),
                       cv2.FONT_HERSHEY_SIMPLEX,
                       0.6, couleur, 1)
        else:
            cv2.putText(frame, "Visage non detecte",
                       (20, 30),
                       cv2.FONT_HERSHEY_SIMPLEX,
                       0.8, (0, 165, 255), 2)

        cv2.imshow("Detection Somnolence - Kawtar", frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

cap.release()
cv2.destroyAllWindows()
print("Programme terminé.")