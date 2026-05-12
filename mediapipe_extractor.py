"""
mediapipe_extractor.py  (compatible MediaPipe >= 0.10)
"""

import cv2
import numpy as np
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision as mp_vision
from mediapipe.tasks.python.vision import FaceLandmarker, FaceLandmarkerOptions, RunningMode
from dataclasses import dataclass
from typing import Optional
import urllib.request
import os

LEFT_EYE      = [362, 385, 387, 263, 373, 380]
RIGHT_EYE     = [33,  160, 158, 133, 153, 144]
MOUTH         = [61,  291, 39,  181, 0,   17,  269, 405]
LEFT_EYE_BOX  = [362, 263, 386, 374]
RIGHT_EYE_BOX = [33,  133, 159, 145]
MOUTH_BOX     = [61,  291, 0,   17]
EAR_THRESHOLD = 0.25
MAR_THRESHOLD = 0.60

MODEL_URL  = "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task"
MODEL_PATH = "face_landmarker.task"


def _download_model():
    if not os.path.exists(MODEL_PATH):
        print("[INFO] Téléchargement du modèle MediaPipe Face Landmarker...")
        urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)
        print("[OK] Modèle téléchargé.")


@dataclass
class FaceData:
    landmarks_detected: bool
    ear_left:       float = 0.0
    ear_right:      float = 0.0
    mar:            float = 0.0
    eye_closed:     bool  = False
    mouth_open:     bool  = False
    left_eye_crop:  Optional[np.ndarray] = None
    right_eye_crop: Optional[np.ndarray] = None
    mouth_crop:     Optional[np.ndarray] = None
    annotated_image: Optional[np.ndarray] = None


def _euclidean(p1, p2) -> float:
    return np.linalg.norm(np.array(p1) - np.array(p2))

def _pts(landmarks, indices, w, h):
    return [(int(landmarks[i].x * w), int(landmarks[i].y * h)) for i in indices]

def compute_ear(landmarks, eye_indices, w, h) -> float:
    pts = _pts(landmarks, eye_indices, w, h)
    A = _euclidean(pts[1], pts[5])
    B = _euclidean(pts[2], pts[4])
    C = _euclidean(pts[0], pts[3])
    return (A + B) / (2.0 * C + 1e-6)

def compute_mar(landmarks, mouth_indices, w, h) -> float:
    pts = _pts(landmarks, mouth_indices, w, h)
    A = _euclidean(pts[2], pts[6])
    B = _euclidean(pts[3], pts[7])
    C = _euclidean(pts[0], pts[1])
    return (A + B) / (2.0 * C + 1e-6)

def _crop_region(image, landmarks, idx_list, w, h, padding=10) -> Optional[np.ndarray]:
    xs = [int(landmarks[i].x * w) for i in idx_list]
    ys = [int(landmarks[i].y * h) for i in idx_list]
    x1 = max(0, min(xs) - padding)
    x2 = min(w, max(xs) + padding)
    y1 = max(0, min(ys) - padding)
    y2 = min(h, max(ys) + padding)
    if x2 <= x1 or y2 <= y1:
        return None
    return image[y1:y2, x1:x2]


class MediaPipeExtractor:
    def __init__(self, static_image_mode: bool = True, confidence: float = 0.5):
        _download_model()
        options = FaceLandmarkerOptions(
            base_options=mp_python.BaseOptions(model_asset_path=MODEL_PATH),
            running_mode=RunningMode.IMAGE if static_image_mode else RunningMode.VIDEO,
            num_faces=1,
            min_face_detection_confidence=confidence,
            min_face_presence_confidence=confidence,
            min_tracking_confidence=confidence,
            output_face_blendshapes=False,
            output_facial_transformation_matrixes=False,
        )
        self.detector = FaceLandmarker.create_from_options(options)

    def extract(self, image_bgr: np.ndarray) -> FaceData:
        h, w = image_bgr.shape[:2]
        rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        result   = self.detector.detect(mp_image)

        if not result.face_landmarks:
            return FaceData(landmarks_detected=False)

        lm = result.face_landmarks[0]
        ear_l = compute_ear(lm, LEFT_EYE,  w, h)
        ear_r = compute_ear(lm, RIGHT_EYE, w, h)
        mar   = compute_mar(lm, MOUTH,     w, h)

        left_eye_crop  = _crop_region(image_bgr, lm, LEFT_EYE_BOX,  w, h)
        right_eye_crop = _crop_region(image_bgr, lm, RIGHT_EYE_BOX, w, h)
        mouth_crop     = _crop_region(image_bgr, lm, MOUTH_BOX,     w, h)

        annotated = image_bgr.copy()
        for idx in LEFT_EYE + RIGHT_EYE + MOUTH:
            cx = int(lm[idx].x * w)
            cy = int(lm[idx].y * h)
            cv2.circle(annotated, (cx, cy), 2, (0, 200, 120), -1)

        return FaceData(
            landmarks_detected=True,
            ear_left=round(ear_l, 4),
            ear_right=round(ear_r, 4),
            mar=round(mar, 4),
            eye_closed=(ear_l + ear_r) / 2 < EAR_THRESHOLD,
            mouth_open=mar > MAR_THRESHOLD,
            left_eye_crop=left_eye_crop,
            right_eye_crop=right_eye_crop,
            mouth_crop=mouth_crop,
            annotated_image=annotated,
        )

    def release(self):
        self.detector.close()


if __name__ == "__main__":
    extractor = MediaPipeExtractor(static_image_mode=True)
    img = cv2.imread("test_face.jpg")
    if img is not None:
        data = extractor.extract(img)
        if data.landmarks_detected:
            print(f"EAR gauche  : {data.ear_left}")
            print(f"EAR droit   : {data.ear_right}")
            print(f"MAR         : {data.mar}")
            print(f"Yeux fermés : {data.eye_closed}")
            print(f"Bâillement  : {data.mouth_open}")
        else:
            print("Aucun visage détecté.")
    extractor.release()