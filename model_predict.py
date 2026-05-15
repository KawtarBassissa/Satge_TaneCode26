"""
model_predict.py  (version 2 — architecture 3 couches)
=======================================================
COUCHE 3 — Prédiction CNN sur des crops déjà validés.

Changements majeurs vs version 1 :
  - Le CNN ne voit JAMAIS une image brute : uniquement des crops validés
    par context_validator (couche 1) et face_validator (couche 2).
  - Classe "uncertain" explicite quand la confiance est insuffisante.
  - Filtre temporel intégré : alerte seulement après N frames consécutives.
  - Prédiction yeux = moyenne des deux yeux (plus robuste).
  - Rapport de diagnostic complet sur chaque frame.

Classes :
    0 → Closed   (yeux fermés)
    1 → Open     (yeux ouverts)
    2 → yawn     (bâillement)
    3 → no_yawn  (pas de bâillement)
"""

from __future__ import annotations

import cv2
import numpy as np
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Optional

try:
    from tensorflow.keras.models import load_model
    from tensorflow.keras.applications.mobilenet_v2 import preprocess_input
except ImportError:
    try:
        from keras.models import load_model
        from keras.applications.mobilenet_v2 import preprocess_input
    except ImportError as exc:
        raise ImportError("pip install tensorflow") from exc

from context_validator import create_context_validator, ContextResult
from face_validator import FaceValidator, FaceValidationResult


# ── Configuration ─────────────────────────────────────────────────────────────

MODEL_PATH  = "mobilenet_drowsy.h5"
IMG_SIZE    = (96, 96)
EYE_CLASSES   = ["Closed", "Open"]
MOUTH_CLASSES = ["yawn", "no_yawn"]
ALL_CLASSES   = ["Closed", "Open", "yawn", "no_yawn"]

# Seuil de confiance : en dessous → "uncertain" (le CNN avoue ne pas savoir)
CONFIDENCE_THRESHOLD = 0.70

# Filtre temporel : proportion minimale de frames "drowsy" sur la fenêtre
TEMPORAL_WINDOW    = 15    # frames
TEMPORAL_THRESHOLD = 0.65  # 65% des 15 dernières frames → alerte


# ── Structures de données ────────────────────────────────────────────────────

@dataclass
class PredictionResult:
    """Résultat CNN sur un seul crop."""
    label: str                          # "Closed" | "Open" | "yawn" | "no_yawn" | "uncertain"
    confidence: float
    probabilities: Dict[str, float]
    is_drowsy: bool
    alert_level: str                    # "ok" | "warning" | "danger" | "uncertain" | "invalid"


@dataclass
class FrameAnalysis:
    """
    Rapport complet d'analyse d'une frame.
    Regroupe les résultats des 3 couches + décision finale.
    """
    # Couche 1
    context: ContextResult

    # Couche 2
    face: FaceValidationResult

    # Couche 3 (None si les couches précédentes ont rejeté)
    eye_prediction:   Optional[PredictionResult] = None
    mouth_prediction: Optional[PredictionResult] = None

    # Décision finale
    final_alert: str = "ok"            # "ok" | "warning" | "danger" | "invalid"
    final_label: str = "unknown"
    temporal_drowsy_ratio: float = 0.0

    @property
    def is_rejected(self) -> bool:
        return not self.context.is_valid or not self.face.is_valid

    @property
    def reject_reason(self) -> Optional[str]:
        if not self.context.is_valid:
            return f"context:{self.context.reason}"
        if not self.face.is_valid:
            return f"face:{self.face.reject_reason}"
        return None

    def summary(self) -> str:
        if self.is_rejected:
            return f"[REJECTED] {self.reject_reason}"
        eye_lbl  = self.eye_prediction.label   if self.eye_prediction   else "n/a"
        mouth_lbl = self.mouth_prediction.label if self.mouth_prediction else "n/a"
        return (
            f"[{self.final_alert.upper()}] "
            f"eyes={eye_lbl} mouth={mouth_lbl} "
            f"drowsy_ratio={self.temporal_drowsy_ratio:.0%}"
        )


# ── Filtre temporel ──────────────────────────────────────────────────────────

class TemporalFilter:
    """
    Évite les fausses alertes sur un seul clignement.
    Un clignement normal dure ~150ms (≈ 4-5 frames à 30fps).
    On exige 65% de frames "drowsy" sur 15 frames (~0.5s) pour alerter.
    """

    def __init__(self, window: int = TEMPORAL_WINDOW, threshold: float = TEMPORAL_THRESHOLD):
        self.window    = window
        self.threshold = threshold
        self._history: deque[bool] = deque(maxlen=window)

    def update(self, is_drowsy: bool, is_valid: bool) -> tuple[bool, float]:
        """
        Met à jour l'historique et retourne (alerte_active, ratio).
        Les frames invalides (rejetées) ne sont pas comptées.
        """
        if is_valid:
            self._history.append(is_drowsy)

        if len(self._history) < max(3, self.window // 3):
            return False, 0.0   # Pas assez de données

        ratio = sum(self._history) / len(self._history)
        return ratio >= self.threshold, round(ratio, 3)

    def reset(self):
        self._history.clear()


# ── Prétraitement ─────────────────────────────────────────────────────────────

def preprocess_crop(crop: np.ndarray, target_size: tuple = IMG_SIZE) -> np.ndarray:
    resized = cv2.resize(crop, target_size)
    rgb     = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
    arr     = np.expand_dims(rgb.astype(np.float32), axis=0)
    return preprocess_input(arr)


# ── Prédicteur CNN ────────────────────────────────────────────────────────────

class DrowsinessPredictor:
    """
    Couche 3 : prédit l'état d'un crop d'œil ou de bouche.
    NE DOIT ÊTRE APPELÉ QU'AVEC DES CROPS VALIDÉS.
    """

    def __init__(
        self,
        model_path: str = MODEL_PATH,
        mode: str = "4classes",
        eye_model_path: Optional[str] = None,
        mouth_model_path: Optional[str] = None,
    ):
        self.mode = mode

        if mode == "4classes":
            if not Path(model_path).exists():
                raise FileNotFoundError(f"Modèle introuvable : {model_path}")
            print(f"[INFO] Chargement modèle : {model_path}")
            self.model = load_model(model_path)
            print("[OK] Modèle chargé.")

        elif mode == "2models":
            if not eye_model_path or not mouth_model_path:
                raise ValueError("Fournis eye_model_path et mouth_model_path")
            self.eye_model   = load_model(eye_model_path)
            self.mouth_model = load_model(mouth_model_path)
            print("[OK] Modèles yeux + bouche chargés.")

        else:
            raise ValueError("mode doit être '4classes' ou '2models'")

    def predict_eye(self, crop: np.ndarray) -> PredictionResult:
        """Prédit l'état de l'œil. Crop doit être validé par FaceValidator."""
        if not self._is_usable(crop):
            return self._uncertain("eye_crop_empty")

        if self.mode == "4classes":
            return self._predict_4classes(crop, focus_classes=EYE_CLASSES)
        else:
            x     = preprocess_crop(crop)
            probs = self.eye_model.predict(x, verbose=0)[0]
            return self._build_result(probs, EYE_CLASSES)

    def predict_mouth(self, crop: np.ndarray) -> PredictionResult:
        """Prédit l'état de la bouche. Crop doit être validé par FaceValidator."""
        if not self._is_usable(crop):
            return self._uncertain("mouth_crop_empty")

        if self.mode == "4classes":
            return self._predict_4classes(crop, focus_classes=MOUTH_CLASSES)
        else:
            x     = preprocess_crop(crop)
            probs = self.mouth_model.predict(x, verbose=0)[0]
            return self._build_result(probs, MOUTH_CLASSES)

    def predict_both_eyes(
        self,
        left_crop: np.ndarray,
        right_crop: np.ndarray
    ) -> PredictionResult:
        """
        Moyenne les prédictions des deux yeux pour plus de robustesse.
        Si un seul œil est visible, utilise celui disponible.
        """
        left_ok  = self._is_usable(left_crop)
        right_ok = self._is_usable(right_crop)

        if not left_ok and not right_ok:
            return self._uncertain("both_eyes_empty")

        results = []
        if left_ok:
            results.append(self.predict_eye(left_crop))
        if right_ok:
            results.append(self.predict_eye(right_crop))

        # Si un seul œil dispo
        if len(results) == 1:
            return results[0]

        # Moyenne des probabilités
        labels = EYE_CLASSES
        avg_probs = {}
        for lbl in labels:
            avg_probs[lbl] = sum(r.probabilities.get(lbl, 0.0) for r in results) / len(results)

        best_label = max(avg_probs, key=avg_probs.get)
        best_conf  = avg_probs[best_label]

        if best_conf < CONFIDENCE_THRESHOLD:
            return self._uncertain("low_confidence_eyes", avg_probs)

        is_drowsy = best_label == "Closed"
        return PredictionResult(
            label=best_label,
            confidence=round(best_conf, 4),
            probabilities={k: round(v, 4) for k, v in avg_probs.items()},
            is_drowsy=is_drowsy,
            alert_level="danger" if is_drowsy else "ok",
        )

    # ── Méthodes internes ───────────────────────────────────────────────────

    def _predict_4classes(self, crop: np.ndarray, focus_classes: list) -> PredictionResult:
        x     = preprocess_crop(crop)
        probs = self.model.predict(x, verbose=0)[0]

        # Réduire au sous-ensemble de classes pertinent
        focus_probs = {
            cls: float(probs[ALL_CLASSES.index(cls)])
            for cls in focus_classes
        }
        total = sum(focus_probs.values()) or 1.0
        norm_probs = {k: round(v / total, 4) for k, v in focus_probs.items()}
        return self._build_result_from_dict(norm_probs, focus_classes)

    def _build_result(self, probs: np.ndarray, classes: list) -> PredictionResult:
        prob_dict = {classes[i]: round(float(probs[i]), 4) for i in range(len(classes))}
        return self._build_result_from_dict(prob_dict, classes)

    def _build_result_from_dict(self, prob_dict: dict, classes: list) -> PredictionResult:
        best_label = max(prob_dict, key=prob_dict.get)
        best_conf  = prob_dict[best_label]

        if best_conf < CONFIDENCE_THRESHOLD:
            return self._uncertain("low_confidence", prob_dict)

        drowsy_labels = {"Closed", "yawn"}
        is_drowsy = best_label in drowsy_labels

        alert = "ok"
        if best_label == "Closed":
            alert = "danger"
        elif best_label == "yawn":
            alert = "warning"

        return PredictionResult(
            label=best_label,
            confidence=best_conf,
            probabilities=prob_dict,
            is_drowsy=is_drowsy,
            alert_level=alert,
        )

    def _is_usable(self, crop: Optional[np.ndarray]) -> bool:
        return crop is not None and crop.size > 0 and min(crop.shape[:2]) >= 16

    def _uncertain(self, reason: str = "uncertain", probs: dict = None) -> PredictionResult:
        return PredictionResult(
            label="uncertain",
            confidence=0.0,
            probabilities=probs or {},
            is_drowsy=False,
            alert_level="uncertain",
        )


# ── Pipeline complet ─────────────────────────────────────────────────────────

class DrowsinessAnalyzer:
    """
    Orchestre les 3 couches + filtre temporel.

    Usage :
        analyzer = DrowsinessAnalyzer()
        while True:
            ret, frame = cap.read()
            analysis = analyzer.analyze(frame)
            print(analysis.summary())
    """

    def __init__(
        self,
        model_path: str = MODEL_PATH,
        model_mode: str = "4classes",
        context_mode: str = "auto",
        eye_model_path: Optional[str] = None,
        mouth_model_path: Optional[str] = None,
        temporal_window: int = TEMPORAL_WINDOW,
        temporal_threshold: float = TEMPORAL_THRESHOLD,
    ):
        # Couche 1
        self.context_validator = create_context_validator(mode=context_mode)

        # Couche 2
        self.face_validator = FaceValidator(static_image_mode=False)

        # Couche 3
        self.predictor = DrowsinessPredictor(
            model_path=model_path,
            mode=model_mode,
            eye_model_path=eye_model_path,
            mouth_model_path=mouth_model_path,
        )

        # Filtre temporel
        self.temporal = TemporalFilter(
            window=temporal_window,
            threshold=temporal_threshold,
        )

    def analyze(self, frame: np.ndarray) -> FrameAnalysis:
        """
        Analyse une frame complète.
        Retourne un FrameAnalysis avec le diagnostic complet.
        """
        # ── Couche 1 : contexte ──────────────────────────────────────────
        ctx = self.context_validator.validate(frame)
        if not ctx.is_valid:
            self.temporal.update(False, is_valid=False)
            return FrameAnalysis(
                context=ctx,
                face=FaceValidationResult(False, reject_reason=ctx.reason),
                final_alert="invalid",
                final_label="no_vehicle",
            )

        # ── Couche 2 : visage ────────────────────────────────────────────
        face = self.face_validator.validate(frame)
        if not face.is_valid:
            self.temporal.update(False, is_valid=False)
            return FrameAnalysis(
                context=ctx,
                face=face,
                final_alert="invalid",
                final_label="no_face",
            )

        # ── Couche 3 : prédiction CNN ────────────────────────────────────
        eye_pred   = self.predictor.predict_both_eyes(
            face.left_eye_crop, face.right_eye_crop
        )
        mouth_pred = self.predictor.predict_mouth(face.mouth_crop) \
                     if face.mouth_crop is not None else None

        # Décision de somnolence combinée
        eye_drowsy   = eye_pred.is_drowsy   if eye_pred   else False
        mouth_drowsy = mouth_pred.is_drowsy if mouth_pred else False
        is_drowsy    = eye_drowsy or mouth_drowsy

        # Filtre temporel
        alert_active, ratio = self.temporal.update(is_drowsy, is_valid=True)

        # Niveau d'alerte final
        if not alert_active:
            final_alert = "ok"
        elif eye_drowsy:
            final_alert = "danger"
        else:
            final_alert = "warning"

        # Label final
        if eye_pred and eye_pred.label != "uncertain":
            final_label = eye_pred.label
        elif mouth_pred and mouth_pred.label != "uncertain":
            final_label = mouth_pred.label
        else:
            final_label = "uncertain"

        return FrameAnalysis(
            context=ctx,
            face=face,
            eye_prediction=eye_pred,
            mouth_prediction=mouth_pred,
            final_alert=final_alert,
            final_label=final_label,
            temporal_drowsy_ratio=ratio,
        )

    def release(self):
        self.face_validator.release()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.release()


# ── Test rapide ───────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import sys

    image_path = sys.argv[1] if len(sys.argv) > 1 else "test_face.jpg"
    img = cv2.imread(image_path)

    if img is None:
        print(f"[ERROR] Image introuvable : {image_path}")
        sys.exit(1)

    with DrowsinessAnalyzer(model_path=MODEL_PATH, context_mode="auto") as analyzer:
        result = analyzer.analyze(img)

        print("\n" + "=" * 50)
        print(f"Résultat : {result.summary()}")
        print("=" * 50)

        if result.is_rejected:
            print(f"Rejeté  : {result.reject_reason}")
        else:
            print(f"Contexte : {result.context.reason} ({result.context.confidence:.0%})")
            print(f"Visage   : {result.face.landmarks_count} landmarks, "
                  f"flou={result.face.blur_score:.1f}, "
                  f"luminosité={result.face.brightness:.1f}")
            if result.eye_prediction:
                ep = result.eye_prediction
                print(f"Yeux     : {ep.label} ({ep.confidence:.0%}) → {ep.alert_level}")
            if result.mouth_prediction:
                mp_ = result.mouth_prediction
                print(f"Bouche   : {mp_.label} ({mp_.confidence:.0%}) → {mp_.alert_level}")
            print(f"Alerte   : {result.final_alert.upper()} "
                  f"(ratio somnolence = {result.temporal_drowsy_ratio:.0%})")