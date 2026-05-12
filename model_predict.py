"""
model_predict.py
================
Charge le modèle MobileNetV2 entraîné (fichier .h5 ou .keras),
prétraite les crops fournis par MediaPipe,
et retourne la classe prédite avec sa confiance.

Classes attendues (dans le même ordre que l'entraînement) :
    0 → Closed   (yeux fermés)
    1 → Open     (yeux ouverts)
    2 → yawn     (bâillement)
    3 → no_yawn  (pas de bâillement)
"""

import cv2
import numpy as np
from pathlib import Path
from dataclasses import dataclass
from typing import Optional, Dict

# Import TensorFlow / Keras
try:
    from tensorflow.keras.models import load_model
    from tensorflow.keras.applications.mobilenet_v2 import preprocess_input
except ImportError:
    try:
        from keras.models import load_model
        from keras.applications.mobilenet_v2 import preprocess_input
    except ImportError as exc:
        raise ImportError(
            "Installe TensorFlow ou Keras : pip install tensorflow"
        ) from exc

# ── Configuration ─────────────────────────────────────────────────────────────
MODEL_PATH = "mobilenet_drowsy.h5"   # Chemin vers ton modèle entraîné
# Taille attendue par MobileNetV2 (à adapter si besoin)
IMG_SIZE = (96, 96)
EYE_CLASSES = ["Closed", "Open"]
MOUTH_CLASSES = ["yawn", "no_yawn"]

# Seuil de confiance minimum (en dessous → résultat non fiable)
CONFIDENCE_THRESHOLD = 0.60

# Labels complets si tu utilises un seul modèle 4 classes
ALL_CLASSES = ["Closed", "Open", "yawn", "no_yawn"]


@dataclass
class PredictionResult:
    """Résultat structuré d'une prédiction."""
    label: str
    confidence: float
    probabilities: Dict[str, float]
    is_drowsy: bool
    alert_level: str   # "ok" | "warning" | "danger"


def preprocess_crop(crop: np.ndarray, target_size: tuple = IMG_SIZE) -> np.ndarray:
    """
    Prépare un crop (numpy BGR) pour MobileNetV2 :
    1. Resize vers target_size
    2. Conversion BGR → RGB
    3. preprocess_input (normalisation MobileNetV2 : [-1, 1])
    4. Ajout de la dimension batch
    """
    resized = cv2.resize(crop, target_size)
    rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
    arr = np.expand_dims(rgb.astype(np.float32), axis=0)
    return preprocess_input(arr)


def build_alert_level(label: str, confidence: float) -> str:
    """
    Convertit la prédiction en niveau d'alerte pour le dashboard.
    """
    if label == "Closed" and confidence >= CONFIDENCE_THRESHOLD:
        return "danger"
    if label == "yawn" and confidence >= CONFIDENCE_THRESHOLD:
        return "warning"
    return "ok"


class DrowsinessPredictor:
    """
    Classe principale pour la prédiction.
    Supporte deux modes :
        - mode '4classes' : un seul modèle → [Closed, Open, yawn, no_yawn]
        - mode '2models'  : modèle yeux + modèle bouche séparés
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
                raise FileNotFoundError(
                    f"Modèle introuvable : {model_path}\n"
                    "Entraîne ton modèle sur Colab et télécharge le .h5"
                )
            print(f"[INFO] Chargement du modèle : {model_path}")
            self.model = load_model(model_path)
            print("[OK] Modèle chargé.")

        elif mode == "2models":
            if not eye_model_path or not mouth_model_path:
                raise ValueError(
                    "Fournis eye_model_path et mouth_model_path en mode '2models'")
            self.eye_model = load_model(eye_model_path)
            self.mouth_model = load_model(mouth_model_path)
            print("[OK] Modèles yeux + bouche chargés.")

        else:
            raise ValueError("mode doit être '4classes' ou '2models'")

    # ── Mode 4 classes ─────────────────────────────────────────────────────
    def predict_full(self, crop: np.ndarray) -> PredictionResult:
        """
        Prédit sur un crop quelconque (visage, zone yeux, etc.)
        avec le modèle 4 classes.
        """
        if crop is None or crop.size == 0:
            return self._empty_result()

        x = preprocess_crop(crop)
        probs = self.model.predict(x, verbose=0)[0]

        idx = int(np.argmax(probs))
        label = ALL_CLASSES[idx]
        confidence = float(probs[idx])

        return PredictionResult(
            label=label,
            confidence=round(confidence, 4),
            probabilities={ALL_CLASSES[i]: round(
                float(probs[i]), 4) for i in range(len(ALL_CLASSES))},
            is_drowsy=(label in ["Closed", "yawn"]
                       ) and confidence >= CONFIDENCE_THRESHOLD,
            alert_level=build_alert_level(label, confidence),
        )

    # ── Mode 2 modèles spécialisés ─────────────────────────────────────────
    def predict_eye(self, eye_crop: np.ndarray) -> PredictionResult:
        """Prédit l'état des yeux : Closed / Open."""
        if eye_crop is None or eye_crop.size == 0:
            return self._empty_result("Open")

        x = preprocess_crop(eye_crop)
        probs = self.eye_model.predict(x, verbose=0)[0]
        idx = int(np.argmax(probs))
        label = EYE_CLASSES[idx]
        conf = float(probs[idx])

        return PredictionResult(
            label=label,
            confidence=round(conf, 4),
            probabilities={EYE_CLASSES[i]: round(
                float(probs[i]), 4) for i in range(2)},
            is_drowsy=label == "Closed" and conf >= CONFIDENCE_THRESHOLD,
            alert_level=build_alert_level(label, conf),
        )

    def predict_mouth(self, mouth_crop: np.ndarray) -> PredictionResult:
        """Prédit l'état de la bouche : yawn / no_yawn."""
        if mouth_crop is None or mouth_crop.size == 0:
            return self._empty_result("no_yawn")

        x = preprocess_crop(mouth_crop)
        probs = self.mouth_model.predict(x, verbose=0)[0]
        idx = int(np.argmax(probs))
        label = MOUTH_CLASSES[idx]
        conf = float(probs[idx])

        return PredictionResult(
            label=label,
            confidence=round(conf, 4),
            probabilities={MOUTH_CLASSES[i]: round(
                float(probs[i]), 4) for i in range(2)},
            is_drowsy=label == "yawn" and conf >= CONFIDENCE_THRESHOLD,
            alert_level=build_alert_level(label, conf),
        )

    def _empty_result(self, label: str = "unknown") -> PredictionResult:
        return PredictionResult(
            label=label,
            confidence=0.0,
            probabilities={},
            is_drowsy=False,
            alert_level="ok",
        )


# ── Test rapide ──────────────────────────────────────────────────────────────
if __name__ == "__main__":
    import sys
    from mediapipe_extractor import MediaPipeExtractor

    predictor = DrowsinessPredictor(model_path=MODEL_PATH, mode="4classes")
    extractor = MediaPipeExtractor(static_image_mode=True)

    image_path = sys.argv[1] if len(sys.argv) > 1 else "test_face.jpg"
    img = cv2.imread(image_path)

    if img is None:
        print(f"Image introuvable : {image_path}")
        sys.exit(1)

    face = extractor.extract(img)
    if not face.landmarks_detected:
        print("Aucun visage détecté.")
        sys.exit(0)

    # Prédiction sur le crop de l'œil gauche
    result = predictor.predict_full(face.left_eye_crop)
    print(f"\nLabel      : {result.label}")
    print(f"Confiance  : {result.confidence:.2%}")
    print(f"Alerte     : {result.alert_level}")
    print(f"Probabilités : {result.probabilities}")

    extractor.release()
