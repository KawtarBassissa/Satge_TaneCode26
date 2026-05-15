"""
face_validator.py
=================
COUCHE 2 — Validation du visage via MediaPipe.

Avant d'envoyer quoi que ce soit au CNN, on s'assure que :
  1. Un visage est réellement détecté (landmarks MediaPipe)
  2. Le crop extrait est de qualité suffisante (net, bien éclairé, assez grand)
  3. Les zones yeux / bouche sont réellement visibles et exploitables

Sans cette couche, le CNN reçoit n'importe quel crop et prédit une classe
même sur un crop vide ou flou.
"""

from __future__ import annotations

import cv2
import numpy as np
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional, Tuple

try:
    import mediapipe as mp
    from mediapipe.tasks import python as mp_python
    from mediapipe.tasks.python.vision import FaceLandmarker, FaceLandmarkerOptions, RunningMode
except ImportError:
    raise ImportError("Installe MediaPipe : pip install mediapipe")

DEFAULT_MODEL_PATH = Path(__file__).resolve().parent / "face_landmarker.task"


# ── Résultat de la validation visage ─────────────────────────────────────────

@dataclass
class FaceValidationResult:
    """Résultat complet de l'analyse du visage."""
    is_valid: bool

    # Crops extraits (None si non disponible / invalide)
    left_eye_crop:  Optional[np.ndarray] = None
    right_eye_crop: Optional[np.ndarray] = None
    mouth_crop:     Optional[np.ndarray] = None
    face_crop:      Optional[np.ndarray] = None

    # Qualité des crops (0.0–1.0)
    eye_quality:    float = 0.0
    mouth_quality:  float = 0.0

    # Diagnostic
    reject_reason:  Optional[str] = None
    landmarks_count: int = 0
    face_bbox:      Optional[Tuple[int, int, int, int]] = None   # x, y, w, h

    # Métriques de qualité d'image
    blur_score:     float = 0.0
    brightness:     float = 0.0


# ── Validateur MediaPipe ──────────────────────────────────────────────────────

class FaceValidator:
    """
    Valide et extrait les régions d'intérêt du visage.

    Pipeline :
      1. Détection landmarks MediaPipe (468 points)
      2. Extraction des crops yeux + bouche
      3. Score qualité (flou Laplacien + luminosité)
      4. Décision : valide / rejeté
    """

    # Indices des landmarks MediaPipe pour chaque région
    LEFT_EYE_IDXS  = [33, 160, 158, 133, 153, 144]
    RIGHT_EYE_IDXS = [362, 385, 387, 263, 373, 380]
    MOUTH_IDXS     = [61, 185, 40, 39, 37, 0, 267, 269, 270, 409, 291, 375,
                      321, 405, 314, 17, 84, 181, 91, 146]

    def __init__(
        self,
        min_crop_size: int = 24,
        min_blur_score: float = 15.0,
        brightness_min: float = 25.0,
        brightness_max: float = 235.0,
        eye_margin_factor: float = 0.4,
        mouth_margin_factor: float = 0.3,
        static_image_mode: bool = False,
        model_path: Optional[str] = None,
    ):
        self.min_crop_size = min_crop_size
        self.min_blur_score = min_blur_score
        self.brightness_min = brightness_min
        self.brightness_max = brightness_max
        self.eye_margin = eye_margin_factor
        self.mouth_margin = mouth_margin_factor
        self.static_image_mode = static_image_mode
        self._last_timestamp_ms = 0

        if model_path is None:
            model_path = str(DEFAULT_MODEL_PATH)
        self.model_path = model_path

        self._use_tasks_api = (
            hasattr(mp, "tasks")
            and hasattr(mp_python, "BaseOptions")
            and hasattr(FaceLandmarker, "create_from_options")
        )

        if self._use_tasks_api:
            if not Path(self.model_path).exists():
                raise FileNotFoundError(
                    f"MediaPipe model introuvable : {self.model_path}. "
                    "Téléchargez ou placez face_landmarker.task dans le dossier du projet."
                )

            options = FaceLandmarkerOptions(
                base_options=mp_python.BaseOptions(model_asset_path=self.model_path),
                running_mode=RunningMode.IMAGE if static_image_mode else RunningMode.VIDEO,
                num_faces=1,
                min_face_detection_confidence=0.5,
                min_face_presence_confidence=0.5,
                min_tracking_confidence=0.5,
                output_face_blendshapes=False,
                output_facial_transformation_matrixes=False,
            )
            self._face_landmarker = FaceLandmarker.create_from_options(options)
            self._image_format = mp.ImageFormat.SRGB
        else:
            self._mp_face_mesh = mp.solutions.face_mesh
            self._face_mesh = self._mp_face_mesh.FaceMesh(
                static_image_mode=static_image_mode,
                max_num_faces=1,
                refine_landmarks=True,
                min_detection_confidence=0.5,
                min_tracking_confidence=0.5,
            )

    def validate(self, frame: np.ndarray) -> FaceValidationResult:
        """
        Analyse le frame et retourne le résultat de validation.
        C'est le point d'entrée principal — appelle cette méthode
        avant toute prédiction CNN.
        """
        if frame is None or frame.size == 0:
            return FaceValidationResult(False, reject_reason="empty_frame")

        h, w = frame.shape[:2]
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        if self._use_tasks_api:
            mp_image = mp.Image(image_format=self._image_format, data=rgb)
            if self.static_image_mode:
                results = self._face_landmarker.detect(mp_image)
            else:
                timestamp_ms = max(int(time.time() * 1000), self._last_timestamp_ms + 1)
                self._last_timestamp_ms = timestamp_ms
                results = self._face_landmarker.detect_for_video(mp_image, timestamp_ms)

            if not results.face_landmarks:
                return FaceValidationResult(False, reject_reason="no_face_detected")

            landmarks = results.face_landmarks[0]
            pts = np.array([[int(lm.x * w), int(lm.y * h)] for lm in landmarks])
        else:
            results = self._face_mesh.process(rgb)

            if not results.multi_face_landmarks:
                return FaceValidationResult(False, reject_reason="no_face_detected")

            landmarks = results.multi_face_landmarks[0].landmark
            pts = np.array([[int(lm.x * w), int(lm.y * h)] for lm in landmarks])

        # Bounding box du visage complet
        fx, fy = pts[:, 0].min(), pts[:, 1].min()
        fw = pts[:, 0].max() - fx
        fh = pts[:, 1].max() - fy
        face_crop = self._safe_crop(frame, fx, fy, fw, fh, margin=0.1)

        # Qualité globale de l'image dans la zone visage
        if face_crop is not None:
            blur, brightness = self._quality_scores(face_crop)
        else:
            blur, brightness = 0.0, 0.0

        if blur < self.min_blur_score:
            return FaceValidationResult(
                False, reject_reason=f"blurry_face (score={blur:.1f})",
                blur_score=blur, brightness=brightness, landmarks_count=len(pts)
            )

        if not (self.brightness_min <= brightness <= self.brightness_max):
            return FaceValidationResult(
                False,
                reject_reason=f"bad_lighting (brightness={brightness:.1f})",
                blur_score=blur, brightness=brightness, landmarks_count=len(pts)
            )

        # Extraction des crops oeil gauche, oeil droit, bouche
        left_eye  = self._extract_region(frame, pts, self.LEFT_EYE_IDXS,  self.eye_margin)
        right_eye = self._extract_region(frame, pts, self.RIGHT_EYE_IDXS, self.eye_margin)
        mouth     = self._extract_region(frame, pts, self.MOUTH_IDXS,     self.mouth_margin)

        eye_ok   = self._is_crop_usable(left_eye) and self._is_crop_usable(right_eye)
        mouth_ok = self._is_crop_usable(mouth)

        if not eye_ok:
            return FaceValidationResult(
                False, reject_reason="eye_crops_invalid",
                blur_score=blur, brightness=brightness, landmarks_count=len(pts),
                face_bbox=(fx, fy, fw, fh)
            )

        eye_quality   = self._crop_quality_score(left_eye)
        mouth_quality = self._crop_quality_score(mouth) if mouth_ok else 0.0

        return FaceValidationResult(
            is_valid=True,
            left_eye_crop=left_eye,
            right_eye_crop=right_eye,
            mouth_crop=mouth if mouth_ok else None,
            face_crop=face_crop,
            eye_quality=eye_quality,
            mouth_quality=mouth_quality,
            reject_reason=None,
            landmarks_count=len(pts),
            face_bbox=(fx, fy, fw, fh),
            blur_score=blur,
            brightness=brightness,
        )

    # ── Méthodes internes ───────────────────────────────────────────────────

    def _extract_region(
        self, frame: np.ndarray, pts: np.ndarray,
        indices: list, margin: float
    ) -> Optional[np.ndarray]:
        region_pts = pts[indices]
        x, y = region_pts[:, 0].min(), region_pts[:, 1].min()
        w = region_pts[:, 0].max() - x
        h = region_pts[:, 1].max() - y
        return self._safe_crop(frame, x, y, w, h, margin)

    def _safe_crop(
        self, frame: np.ndarray,
        x: int, y: int, w: int, h: int, margin: float
    ) -> Optional[np.ndarray]:
        fh, fw = frame.shape[:2]
        mx, my = int(w * margin), int(h * margin)
        x1 = max(0, x - mx)
        y1 = max(0, y - my)
        x2 = min(fw, x + w + mx)
        y2 = min(fh, y + h + my)
        crop = frame[y1:y2, x1:x2]
        if crop.size == 0:
            return None
        return crop

    def _quality_scores(self, crop: np.ndarray) -> Tuple[float, float]:
        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
        blur = float(cv2.Laplacian(gray, cv2.CV_64F).var())
        brightness = float(gray.mean())
        return blur, brightness

    def _is_crop_usable(self, crop: Optional[np.ndarray]) -> bool:
        if crop is None or crop.size == 0:
            return False
        h, w = crop.shape[:2]
        return h >= self.min_crop_size and w >= self.min_crop_size

    def _crop_quality_score(self, crop: Optional[np.ndarray]) -> float:
        if not self._is_crop_usable(crop):
            return 0.0
        blur, _ = self._quality_scores(crop)
        # Normalisation : score 1.0 à partir de 100 de variance Laplacien
        return float(min(1.0, blur / 100.0))

    def release(self):
        if self._use_tasks_api:
            self._face_landmarker.close()
        else:
            self._face_mesh.close()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.release()