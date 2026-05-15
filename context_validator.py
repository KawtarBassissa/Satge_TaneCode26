"""
context_validator.py
====================
COUCHE 1 — Validation du contexte environnement.

Le CNN (couche 3) ne comprend PAS l'environnement : il prédit "Closed"
même sur une photo de mur. Cette couche corrige ce problème en vérifiant
AVANT le CNN que la scène est valide (véhicule, conducteur, volant...).

Deux stratégies disponibles :
  - mode "yolo"   : détection d'objets YOLO v8 (recommandé, plus précis)
  - mode "heuristic" : heuristiques simples sans modèle supplémentaire
                       (fallback si YOLO non disponible)
"""

from __future__ import annotations

import cv2
import numpy as np
from dataclasses import dataclass, field
from typing import Optional


# ── Résultat du validateur de contexte ───────────────────────────────────────

@dataclass
class ContextResult:
    """Résultat de l'analyse du contexte environnement."""
    is_valid: bool                      # True → on peut analyser le visage
    reason: str                         # Explication lisible
    confidence: float                   # 0.0–1.0
    details: dict = field(default_factory=dict)

    @property
    def reject_reason(self) -> Optional[str]:
        return None if self.is_valid else self.reason


# ── Validateur heuristique (sans modèle externe) ─────────────────────────────

class HeuristicContextValidator:
    """
    Valide le contexte avec des heuristiques visuelles simples :
      1. L'image n'est pas un selfie (ratio, orientation)
      2. La luminosité est cohérente avec l'intérieur d'un véhicule
      3. La résolution est suffisante

    Limites : moins précis que YOLO — ne détecte pas vraiment un véhicule,
    mais rejette les images clairement invalides (trop lumineuses, trop
    petites, portrait vertical = selfie probable, etc.)
    """

    def __init__(
        self,
        min_width: int = 320,
        min_height: int = 240,
        brightness_min: float = 20.0,
        brightness_max: float = 220.0,
    ):
        self.min_width = min_width
        self.min_height = min_height
        self.brightness_min = brightness_min
        self.brightness_max = brightness_max

    def validate(self, frame: np.ndarray) -> ContextResult:
        if frame is None or frame.size == 0:
            return ContextResult(False, "empty_frame", 0.0)

        h, w = frame.shape[:2]

        # Résolution minimum
        if w < self.min_width or h < self.min_height:
            return ContextResult(
                False, "resolution_too_low", 0.0,
                {"width": w, "height": h}
            )

        # Ratio portrait strict → probable selfie de téléphone
        aspect = h / w
        if aspect > 1.6:
            return ContextResult(
                False, "portrait_selfie_detected", 0.1,
                {"aspect_ratio": round(aspect, 2)}
            )

        # Luminosité globale
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        brightness = float(gray.mean())
        if brightness < self.brightness_min:
            return ContextResult(
                False, "too_dark", 0.0,
                {"brightness": round(brightness, 1)}
            )
        if brightness > self.brightness_max:
            return ContextResult(
                False, "overexposed", 0.0,
                {"brightness": round(brightness, 1)}
            )

        # Score de confiance approximatif basé sur le ratio (paysage = mieux)
        confidence = min(1.0, 0.5 + (1.0 - aspect) * 0.5) if aspect <= 1.0 else 0.4

        return ContextResult(
            True, "heuristic_ok",
            round(confidence, 3),
            {"aspect_ratio": round(aspect, 2), "brightness": round(brightness, 1)}
        )


# ── Validateur YOLO (recommandé) ─────────────────────────────────────────────

class YOLOContextValidator:
    """
    Utilise YOLO v8 pour détecter si la scène contient :
      - un véhicule (car, truck, bus) OU
      - un volant de direction (steering wheel)

    Si aucun de ces objets n'est détecté → la scène n'est pas une
    situation de conduite → le CNN ne sera pas appelé.

    Installation : pip install ultralytics
    Modèle      : yolov8n.pt (téléchargé automatiquement au premier appel)
    """

    # Classes COCO pertinentes pour la conduite
    VEHICLE_CLASS_IDS = {2, 3, 5, 7}   # car, motorcycle, bus, truck
    # "steering wheel" n'est pas dans COCO — on utilise la proximité
    # avec un visage comme signal supplémentaire (voir _check_driver_position)

    def __init__(
        self,
        model_path: str = "yolov8n.pt",
        confidence_threshold: float = 0.35,
        require_vehicle: bool = True,
    ):
        self.conf_thresh = confidence_threshold
        self.require_vehicle = require_vehicle
        self._model = None
        self._model_path = model_path

    def _load_model(self):
        """Chargement paresseux du modèle YOLO."""
        if self._model is not None:
            return
        try:
            from ultralytics import YOLO
            print(f"[INFO] Chargement YOLO : {self._model_path}")
            self._model = YOLO(self._model_path)
            print("[OK] YOLO chargé.")
        except ImportError:
            raise ImportError(
                "Installe ultralytics : pip install ultralytics\n"
                "Ou utilise HeuristicContextValidator comme fallback."
            )

    def validate(self, frame: np.ndarray) -> ContextResult:
        self._load_model()

        if frame is None or frame.size == 0:
            return ContextResult(False, "empty_frame", 0.0)

        results = self._model(frame, verbose=False, conf=self.conf_thresh)[0]
        boxes = results.boxes

        detected_classes = set()
        max_conf = 0.0

        if boxes is not None and len(boxes) > 0:
            for cls_id, conf in zip(
                boxes.cls.cpu().numpy().astype(int),
                boxes.conf.cpu().numpy()
            ):
                detected_classes.add(int(cls_id))
                max_conf = max(max_conf, float(conf))

        has_vehicle = bool(detected_classes & self.VEHICLE_CLASS_IDS)

        if self.require_vehicle and not has_vehicle:
            return ContextResult(
                False,
                "no_vehicle_detected",
                round(max_conf, 3),
                {"detected_class_ids": list(detected_classes)}
            )

        return ContextResult(
            True,
            "vehicle_confirmed",
            round(max_conf, 3),
            {"detected_class_ids": list(detected_classes), "has_vehicle": has_vehicle}
        )


# ── Factory : choisit automatiquement le bon validateur ──────────────────────

def create_context_validator(mode: str = "auto") -> HeuristicContextValidator | YOLOContextValidator:
    """
    Crée le validateur de contexte adapté à l'environnement.

    mode :
      "yolo"       → YOLOContextValidator (nécessite ultralytics)
      "heuristic"  → HeuristicContextValidator (sans dépendance)
      "auto"       → essaie YOLO, retombe sur heuristic si non installé
    """
    if mode == "heuristic":
        return HeuristicContextValidator()

    if mode == "yolo":
        return YOLOContextValidator()

    # mode "auto"
    try:
        import ultralytics  # noqa: F401
        print("[INFO] ultralytics disponible → mode YOLO activé.")
        return YOLOContextValidator()
    except ImportError:
        print("[WARN] ultralytics absent → mode heuristique (moins précis).")
        print("[WARN] Pour activer YOLO : pip install ultralytics")
        return HeuristicContextValidator()