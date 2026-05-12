"""
app.py
======
Interface web Flask — reçoit une image (upload ou base64),
la traite avec MediaPipe + MobileNetV2,
et retourne la prédiction en JSON.

Routes disponibles :
    GET  /              → Page HTML de test (upload drag & drop)
    POST /predict       → JSON : {"image": "<base64>"} → résultat
    POST /predict/file  → multipart/form-data (fichier image direct)
    GET  /health        → Status de l'API

Lancer le serveur :
    python app.py
    → http://localhost:5000
"""

import os
import base64
import time
import logging
import cv2
import numpy as np
from flask import Flask, request, jsonify, render_template_string, Response
from flask_cors import CORS

from mediapipe_extractor import MediaPipeExtractor
from model_predict import DrowsinessPredictor, MODEL_PATH

# ── Init Flask ────────────────────────────────────────────────────────────────
app = Flask(__name__)
CORS(app)

# Limite de taille des requêtes : 50 MB (pour les grandes images en base64)
app.config['MAX_CONTENT_LENGTH'] = 50 * 1024 * 1024

# Logger
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# ── Chargement des modèles (une seule fois au démarrage) ─────────────────────
print("[INFO] Initialisation des modèles...")
extractor  = MediaPipeExtractor(static_image_mode=True, confidence=0.5)
predictor  = DrowsinessPredictor(model_path=MODEL_PATH, mode="4classes")
print("[OK] Prêt.")


# ── Utilitaires ───────────────────────────────────────────────────────────────

def decode_base64_image(b64_string: str) -> np.ndarray:
    """
    Convertit une chaîne base64 en image numpy BGR.
    Gère proprement : en-tête data:image/..., espaces, padding manquant.
    """
    # Supprime l'en-tête data:image/jpeg;base64,...
    if "," in b64_string:
        b64_string = b64_string.split(",")[1]

    # Nettoyage : espaces et sauts de ligne corrompent le décodage base64
    b64_string = b64_string.strip().replace(" ", "+").replace("\n", "").replace("\r", "")

    # Padding correct (base64 doit être multiple de 4)
    missing = len(b64_string) % 4
    if missing:
        b64_string += "=" * (4 - missing)

    # Décodage base64 → bytes
    try:
        img_bytes = base64.b64decode(b64_string)
    except Exception as e:
        raise ValueError(f"Échec du décodage base64 : {e}")

    if not img_bytes:
        raise ValueError("Buffer base64 vide après décodage.")

    # Décodage bytes → image OpenCV
    arr = np.frombuffer(img_bytes, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)

    if img is None:
        raise ValueError(
            f"cv2.imdecode a échoué — format non supporté ou données corrompues. "
            f"Taille buffer reçu : {len(arr)} bytes."
        )

    return img


def encode_image_base64(image_bgr: np.ndarray) -> str:
    """Encode une image numpy en base64 JPEG (pour le retour JSON)."""
    _, buffer = cv2.imencode(".jpg", image_bgr, [cv2.IMWRITE_JPEG_QUALITY, 80])
    return base64.b64encode(buffer).decode("utf-8")


def run_pipeline(image_bgr: np.ndarray) -> dict:
    """
    Pipeline complet :
        image -> MediaPipe (EAR/MAR) -> MobileNetV2 -> fusion -> résultat

    Logique de fusion :
      - EAR < 0.25  -> yeux fermés
      - MAR > 0.60  -> bâillement
      - Sinon       -> résultat CNN
    """
    t0 = time.time()

    face_data = extractor.extract(image_bgr)

    if not face_data.landmarks_detected:
        return {
            "success": False,
            "error": "Aucun visage détecté dans l'image.",
            "latency_ms": round((time.time() - t0) * 1000, 1),
        }

    ear_avg = (face_data.ear_left + face_data.ear_right) / 2
    eye_closed_rule = ear_avg < 0.25
    mouth_open_rule = face_data.mar > 0.60

    result = predictor.predict_full(image_bgr)

    if eye_closed_rule and ear_avg < 0.20:
        final_label = "Closed"
        final_conf  = float(min(0.99, 1.0 - ear_avg * 2))
        alert_level = "danger"
    elif mouth_open_rule and face_data.mar > 0.70:
        final_label = "yawn"
        final_conf  = float(min(0.99, face_data.mar))
        alert_level = "warning"
    else:
        final_label = result.label
        final_conf  = result.confidence
        alert_level = result.alert_level

    is_drowsy = final_label in ["Closed", "yawn"]
    latency   = round((time.time() - t0) * 1000, 1)

    response = {
        "success":       True,
        "label":         str(final_label),
        "confidence":    float(final_conf),
        "probabilities": {k: float(v) for k, v in result.probabilities.items()},
        "is_drowsy":     bool(is_drowsy),
        "alert_level":   str(alert_level),
        "ear": {
            "left":   float(face_data.ear_left),
            "right":  float(face_data.ear_right),
            "avg":    float(ear_avg),
            "closed": bool(eye_closed_rule),
        },
        "mar": {
            "value": float(face_data.mar),
            "open":  bool(mouth_open_rule),
        },
        "latency_ms": float(latency),
    }

    if face_data.annotated_image is not None:
        response["annotated_image"] = encode_image_base64(face_data.annotated_image)

    return response


# ── Routes ────────────────────────────────────────────────────────────────────

@app.route("/health")
def health():
    """Vérification que l'API est bien démarrée."""
    return jsonify({"status": "ok", "model": MODEL_PATH})


@app.route("/predict", methods=["POST"])
def predict_base64():
    """
    Reçoit une image en base64 (depuis le front JS ou n8n).

    Body JSON attendu :
        { "image": "data:image/jpeg;base64,/9j/4AAQ..." }
    """
    data = request.get_json(force=True, silent=True)

    if not data or "image" not in data:
        return jsonify({"success": False, "error": "Champ 'image' manquant dans le body JSON."}), 400

    if len(data["image"]) < 50:
        return jsonify({"success": False, "error": "Chaîne base64 trop courte — image corrompue ou vide."}), 400

    try:
        img = decode_base64_image(data["image"])
    except ValueError as e:
        logger.error(f"decode_base64_image : {e}")
        return jsonify({"success": False, "error": str(e)}), 400
    except Exception as e:
        logger.error(f"Erreur inattendue decode_base64_image : {e}")
        return jsonify({"success": False, "error": f"Erreur de décodage : {e}"}), 500

    return jsonify(run_pipeline(img))


@app.route("/predict/file", methods=["POST"])
def predict_file():
    """
    Reçoit un fichier image via multipart/form-data.
    Utile pour tester depuis curl ou Postman.

    Exemple curl :
        curl -X POST http://localhost:5000/predict/file \
             -F "image=@test_face.jpg"
    """
    if "image" not in request.files:
        return jsonify({"success": False, "error": "Fichier 'image' manquant dans la requête."}), 400

    file = request.files["image"]
    file_bytes = file.read()

    if not file_bytes:
        return jsonify({"success": False, "error": "Fichier reçu est vide."}), 400

    arr = np.frombuffer(file_bytes, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)

    if img is None:
        return jsonify({"success": False, "error": "Fichier image invalide ou format non supporté."}), 400

    return jsonify(run_pipeline(img))


# ── Gestion des erreurs globales ──────────────────────────────────────────────

@app.errorhandler(413)
def request_too_large(e):
    return jsonify({"success": False, "error": "Image trop volumineuse. Limite : 50 MB."}), 413

@app.errorhandler(500)
def internal_error(e):
    logger.error(f"Erreur 500 : {e}")
    return jsonify({"success": False, "error": "Erreur interne du serveur."}), 500


# ── Interface professionnelle ─────────────────────────────────────────────────
HTML_PAGE = """
<!DOCTYPE html>
<html lang="fr">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>DrowsyGuard — Détection de somnolence</title>
<link rel="preconnect" href="https://fonts.googleapis.com">
<link href="https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@300;400;500;600;700;800&family=JetBrains+Mono:wght@400;500&display=swap" rel="stylesheet">
<style>
*,*::before,*::after{box-sizing:border-box;margin:0;padding:0}
:root{
  --bg:#F4F6F9;
  --white:#FFFFFF;
  --border:#E2E8F0;
  --border2:#CBD5E1;
  --surface:#F8FAFC;

  --blue:#1A56DB;--blue-light:#EBF2FF;--blue-mid:#BFDBFE;
  --green:#059669;--green-light:#ECFDF5;--green-mid:#A7F3D0;
  --red:#DC2626;--red-light:#FEF2F2;--red-mid:#FECACA;
  --amber:#D97706;--amber-light:#FFFBEB;--amber-mid:#FDE68A;
  --slate:#475569;--slate2:#94A3B8;--slate3:#CBD5E1;

  --text:#0F172A;--text2:#334155;--text3:#64748B;

  --shadow-sm:0 1px 3px rgba(0,0,0,.08),0 1px 2px rgba(0,0,0,.05);
  --shadow:0 4px 6px -1px rgba(0,0,0,.07),0 2px 4px -1px rgba(0,0,0,.05);
  --shadow-lg:0 10px 15px -3px rgba(0,0,0,.08),0 4px 6px -2px rgba(0,0,0,.04);

  --mono:'JetBrains Mono',monospace;
  --sans:'Plus Jakarta Sans',sans-serif;
  --r:8px;--r2:12px;--r3:16px;
}
html{background:var(--bg);color:var(--text);font-family:var(--sans);font-size:14px;line-height:1.6}
body{min-height:100vh;display:flex;flex-direction:column}

/* ── Header ── */
header{
  background:var(--white);border-bottom:1px solid var(--border);
  padding:0 32px;height:60px;
  display:flex;align-items:center;justify-content:space-between;
  box-shadow:var(--shadow-sm);position:relative;z-index:10;
}
.logo{display:flex;align-items:center;gap:10px}
.logo-icon{
  width:34px;height:34px;border-radius:9px;
  background:linear-gradient(135deg,#1A56DB,#3B82F6);
  display:flex;align-items:center;justify-content:center;
  box-shadow:0 2px 8px rgba(26,86,219,.3);
}
.logo-icon svg{width:18px;height:18px;fill:none;stroke:white;stroke-width:2;stroke-linecap:round;stroke-linejoin:round}
.logo-name{font-size:16px;font-weight:800;color:var(--text);letter-spacing:-.4px}
.logo-name span{color:var(--blue)}
.header-right{display:flex;align-items:center;gap:12px}
.badge-model{
  font-family:var(--mono);font-size:10px;color:var(--text3);
  background:var(--surface);border:1px solid var(--border);
  border-radius:6px;padding:4px 10px;letter-spacing:.03em;
}
.badge-live{
  display:flex;align-items:center;gap:6px;
  font-size:12px;font-weight:600;color:var(--green);
  background:var(--green-light);border:1px solid var(--green-mid);
  border-radius:20px;padding:4px 12px;
}
.live-dot{width:6px;height:6px;border-radius:50%;background:var(--green);animation:blink 2s ease-in-out infinite}
@keyframes blink{0%,100%{opacity:1}50%{opacity:.3}}

/* ── Layout ── */
main{flex:1;display:grid;grid-template-columns:380px 1fr;height:calc(100vh - 60px);overflow:hidden}

/* ── Left panel ── */
.left{
  background:var(--white);border-right:1px solid var(--border);
  overflow-y:auto;display:flex;flex-direction:column;
}
.left::-webkit-scrollbar{width:4px}
.left::-webkit-scrollbar-thumb{background:var(--border2);border-radius:2px}

.left-head{
  padding:24px 24px 18px;
  border-bottom:1px solid var(--border);
}
.left-eyebrow{
  font-family:var(--mono);font-size:10px;font-weight:500;
  color:var(--blue);text-transform:uppercase;letter-spacing:.1em;margin-bottom:4px;
}
.left-title{font-size:18px;font-weight:800;color:var(--text);letter-spacing:-.3px}

/* Upload */
.upload-zone-wrap{padding:20px 20px 0}
.dropzone{
  border:2px dashed var(--border2);border-radius:var(--r2);
  padding:28px 20px;text-align:center;cursor:pointer;
  background:var(--surface);transition:all .2s;
}
.dropzone:hover,.dropzone.drag{border-color:var(--blue);background:var(--blue-light)}
.dropzone input{display:none}
.dz-icon{
  width:48px;height:48px;border-radius:12px;margin:0 auto 12px;
  background:var(--white);border:1px solid var(--border);box-shadow:var(--shadow-sm);
  display:flex;align-items:center;justify-content:center;
}
.dz-icon svg{width:22px;height:22px;stroke:var(--blue);stroke-width:1.8;fill:none;stroke-linecap:round;stroke-linejoin:round}
.dz-title{font-size:14px;font-weight:700;color:var(--text);margin-bottom:3px}
.dz-sub{font-size:11px;color:var(--text3)}
.btn-pick{
  margin-top:14px;display:inline-flex;align-items:center;gap:6px;
  background:var(--blue);color:white;font-family:var(--sans);font-weight:600;
  font-size:12px;border:none;border-radius:8px;padding:9px 18px;cursor:pointer;
  box-shadow:0 2px 8px rgba(26,86,219,.25);transition:all .2s;
}
.btn-pick:hover{background:#1344b8;transform:translateY(-1px);box-shadow:0 4px 12px rgba(26,86,219,.3)}
.btn-pick svg{width:13px;height:13px;stroke:white;fill:none;stroke-width:2;stroke-linecap:round;stroke-linejoin:round}

/* Preview */
.preview-box{
  margin:16px 20px 0;border-radius:var(--r2);overflow:hidden;
  border:1px solid var(--border);box-shadow:var(--shadow);display:none;
}
.preview-box img{width:100%;height:190px;object-fit:cover;display:block}
.preview-footer{
  padding:10px 14px;background:var(--white);
  display:flex;align-items:center;justify-content:space-between;
  border-top:1px solid var(--border);
}
.preview-fname{font-family:var(--mono);font-size:10px;color:var(--text3);
  max-width:180px;overflow:hidden;text-overflow:ellipsis;white-space:nowrap}
.preview-tag{
  font-family:var(--mono);font-size:9px;font-weight:500;letter-spacing:.06em;
  color:var(--blue);background:var(--blue-light);border:1px solid var(--blue-mid);
  border-radius:4px;padding:2px 7px;
}

/* Pipeline */
.pipeline-wrap{padding:20px 20px 20px}
.pipe-head{
  display:flex;align-items:center;gap:8px;margin-bottom:14px;
}
.pipe-head-label{font-family:var(--mono);font-size:9px;font-weight:500;
  color:var(--text3);text-transform:uppercase;letter-spacing:.12em}
.pipe-steps{display:flex;flex-direction:column;gap:2px}
.pipe-item{
  display:flex;align-items:center;gap:10px;
  padding:8px 12px;border-radius:var(--r);
  background:var(--surface);border:1px solid var(--border);
  transition:all .25s;
}
.pipe-item.active{background:var(--blue-light);border-color:var(--blue-mid)}
.pipe-item.done{background:var(--green-light);border-color:var(--green-mid)}
.pipe-num{
  width:22px;height:22px;border-radius:50%;flex-shrink:0;
  background:var(--white);border:1.5px solid var(--border2);
  display:flex;align-items:center;justify-content:center;
  font-family:var(--mono);font-size:9px;font-weight:500;color:var(--text3);
  transition:all .25s;
}
.pipe-item.active .pipe-num{background:var(--blue);border-color:var(--blue);color:white}
.pipe-item.done .pipe-num{background:var(--green);border-color:var(--green);color:white;font-size:11px}
.pipe-text{flex:1}
.pipe-name{font-size:12px;font-weight:600;color:var(--text2);line-height:1.3}
.pipe-item.active .pipe-name{color:var(--blue)}
.pipe-item.done .pipe-name{color:var(--green)}
.pipe-desc2{font-size:10px;color:var(--text3)}
.pipe-ms{
  font-family:var(--mono);font-size:10px;font-weight:500;
  color:var(--green);background:var(--green-light);
  border:1px solid var(--green-mid);border-radius:4px;padding:1px 6px;display:none;
}

/* ── Right panel ── */
.right{overflow-y:auto;padding:0}
.right::-webkit-scrollbar{width:4px}
.right::-webkit-scrollbar-thumb{background:var(--border2);border-radius:2px}

/* Empty state */
.empty{
  display:flex;flex-direction:column;align-items:center;justify-content:center;
  height:100%;gap:10px;padding:40px;text-align:center;
}
.empty-illustration{
  display:grid;grid-template-columns:repeat(4,44px);gap:8px;
  margin-bottom:16px;opacity:.25;
}
.empty-cell{height:44px;background:var(--white);border:1px solid var(--border);border-radius:var(--r);box-shadow:var(--shadow-sm)}
.empty-h{font-size:20px;font-weight:800;color:var(--slate);letter-spacing:-.3px}
.empty-p{font-size:12px;color:var(--slate2);max-width:240px;line-height:1.7}

/* Report */
.report{display:none;flex-direction:column;gap:0;animation:fadeUp .35s ease}
@keyframes fadeUp{from{opacity:0;transform:translateY(10px)}to{opacity:1;transform:translateY(0)}}

/* ── Report top bar ── */
.report-topbar{
  background:var(--white);border-bottom:1px solid var(--border);
  padding:20px 28px;display:flex;align-items:flex-start;justify-content:space-between;gap:20px;
  position:sticky;top:0;z-index:5;box-shadow:var(--shadow-sm);
}
.report-left{}
.report-eyebrow{font-family:var(--mono);font-size:10px;color:var(--text3);letter-spacing:.06em;margin-bottom:4px}
.report-h1{font-size:20px;font-weight:800;letter-spacing:-.4px;color:var(--text);margin-bottom:3px}
.report-time{font-size:11px;color:var(--text3)}
.verdict-box{
  display:flex;flex-direction:column;align-items:center;gap:3px;
  border-radius:var(--r2);padding:12px 20px;border:1px solid;flex-shrink:0;min-width:120px;
}
.v-label{font-family:var(--mono);font-size:9px;letter-spacing:.1em;text-transform:uppercase;opacity:.65}
.v-val{font-size:18px;font-weight:800;letter-spacing:-.3px}
.verdict-box.danger{background:var(--red-light);border-color:var(--red-mid);color:var(--red)}
.verdict-box.warning{background:var(--amber-light);border-color:var(--amber-mid);color:var(--amber)}
.verdict-box.ok{background:var(--green-light);border-color:var(--green-mid);color:var(--green)}

/* ── Report body ── */
.report-body{padding:24px 28px;display:flex;flex-direction:column;gap:20px}

/* Alert card */
.alert-card{
  display:flex;align-items:flex-start;gap:14px;
  border-radius:var(--r2);padding:16px 20px;border:1px solid;
}
.alert-card.danger{background:var(--red-light);border-color:var(--red-mid)}
.alert-card.warning{background:var(--amber-light);border-color:var(--amber-mid)}
.alert-card.ok{background:var(--green-light);border-color:var(--green-mid)}
.alert-icon-box{
  width:36px;height:36px;border-radius:10px;flex-shrink:0;
  display:flex;align-items:center;justify-content:center;
}
.alert-card.danger .alert-icon-box{background:rgba(220,38,38,.12)}
.alert-card.warning .alert-icon-box{background:rgba(217,119,6,.12)}
.alert-card.ok .alert-icon-box{background:rgba(5,150,105,.12)}
.alert-icon-box svg{width:18px;height:18px;stroke-width:2;stroke-linecap:round;stroke-linejoin:round;fill:none}
.alert-card.danger .alert-icon-box svg{stroke:var(--red)}
.alert-card.warning .alert-icon-box svg{stroke:var(--amber)}
.alert-card.ok .alert-icon-box svg{stroke:var(--green)}
.alert-content{}
.alert-title2{font-size:14px;font-weight:700;margin-bottom:3px}
.alert-card.danger .alert-title2{color:var(--red)}
.alert-card.warning .alert-title2{color:var(--amber)}
.alert-card.ok .alert-title2{color:var(--green)}
.alert-desc2{font-size:12px;color:var(--text2);line-height:1.65}

/* Section label */
.sec-label{
  display:flex;align-items:center;gap:10px;
  font-family:var(--mono);font-size:9px;font-weight:500;color:var(--text3);
  text-transform:uppercase;letter-spacing:.14em;
}
.sec-label::after{content:'';flex:1;height:1px;background:var(--border)}

/* Grids */
.g2{display:grid;grid-template-columns:1fr 1fr;gap:14px}
.g4{display:grid;grid-template-columns:repeat(4,1fr);gap:10px}
.g3{display:grid;grid-template-columns:1fr 1fr 1fr;gap:14px}

/* Card base */
.card{
  background:var(--white);border:1px solid var(--border);
  border-radius:var(--r2);box-shadow:var(--shadow-sm);overflow:hidden;
}
.card-head{
  padding:12px 16px;border-bottom:1px solid var(--border);
  display:flex;align-items:center;gap:8px;background:var(--surface);
}
.card-icon{
  width:28px;height:28px;border-radius:7px;flex-shrink:0;
  display:flex;align-items:center;justify-content:center;
}
.card-icon svg{width:14px;height:14px;fill:none;stroke-width:2;stroke-linecap:round;stroke-linejoin:round}
.card-head-title{font-size:12px;font-weight:700;color:var(--text2)}
.card-head-sub{font-size:10px;color:var(--text3);margin-left:auto;font-family:var(--mono)}
.card-body{padding:16px}

/* Class cards (CNN output) */
.class-item{
  background:var(--white);border:1px solid var(--border);
  border-radius:var(--r2);padding:14px;box-shadow:var(--shadow-sm);
  transition:border-color .2s;
}
.class-item.winner{border-width:1.5px}
.class-item.winner.danger{border-color:var(--red);background:var(--red-light)}
.class-item.winner.warning{border-color:var(--amber);background:var(--amber-light)}
.class-item.winner.ok{border-color:var(--green);background:var(--green-light)}
.class-item.winner.blue{border-color:var(--blue);background:var(--blue-light)}
.class-top2{display:flex;align-items:center;justify-content:space-between;margin-bottom:10px}
.class-icon2{
  width:30px;height:30px;border-radius:8px;
  display:flex;align-items:center;justify-content:center;border:1px solid var(--border);
  background:var(--surface);
}
.class-icon2 svg{width:15px;height:15px;fill:none;stroke-width:2;stroke-linecap:round;stroke-linejoin:round;stroke:var(--text3)}
.class-item.winner .class-icon2{border-color:currentColor}
.class-pct{font-family:var(--mono);font-size:16px;font-weight:700}
.class-name2{font-size:12px;font-weight:600;color:var(--text2);margin-bottom:8px}
.class-bar2{height:4px;background:var(--border);border-radius:2px;overflow:hidden}
.class-fill2{height:100%;border-radius:2px;transition:width .9s cubic-bezier(.4,0,.2,1)}
.winner-tag{
  margin-top:8px;font-family:var(--mono);font-size:9px;font-weight:500;
  letter-spacing:.08em;text-transform:uppercase;
}

/* Biometric gauges */
.gauge2{
  background:var(--white);border:1px solid var(--border);
  border-radius:var(--r2);padding:16px;box-shadow:var(--shadow-sm);
}
.gauge2-label{font-family:var(--mono);font-size:9px;font-weight:500;
  color:var(--text3);text-transform:uppercase;letter-spacing:.12em;margin-bottom:8px}
.gauge2-val{font-size:28px;font-weight:800;letter-spacing:-.5px;line-height:1;margin-bottom:10px}
.gauge2-track{height:6px;background:var(--border);border-radius:3px;overflow:hidden;margin-bottom:6px}
.gauge2-fill{height:100%;border-radius:3px;transition:width .8s ease}
.gauge2-row{display:flex;justify-content:space-between;font-size:10px}
.gauge2-status{font-weight:600}
.gauge2-thresh{color:var(--text3)}

/* KPI cards */
.kpi{
  background:var(--white);border:1px solid var(--border);
  border-radius:var(--r2);padding:16px;box-shadow:var(--shadow-sm);
  display:flex;flex-direction:column;gap:4px;
}
.kpi-label{font-family:var(--mono);font-size:9px;color:var(--text3);
  text-transform:uppercase;letter-spacing:.12em}
.kpi-val{font-size:26px;font-weight:800;letter-spacing:-.5px;line-height:1.1}
.kpi-unit{font-size:13px;font-weight:400;color:var(--text3);margin-left:2px}
.kpi-desc{font-size:11px;color:var(--text3)}

/* Raw JSON */
.json-block{
  background:var(--surface);border:1px solid var(--border);border-radius:var(--r2);
  padding:16px 18px;font-family:var(--mono);font-size:11px;
  line-height:2;overflow-x:auto;box-shadow:var(--shadow-sm);
}
.jk{color:var(--slate)}
.jv-str{color:var(--blue)}
.jv-num{color:#7C3AED}
.jv-bool-t{color:var(--green)}
.jv-bool-f{color:var(--red)}
.jv-danger{color:var(--red)}
.jv-warning{color:var(--amber)}
.jv-ok{color:var(--green)}

/* Error banner */
.err-banner{
  display:none;margin:16px 20px 0;padding:12px 16px;
  background:var(--red-light);border:1px solid var(--red-mid);
  border-radius:var(--r);font-size:12px;color:var(--red);font-weight:500;
}

/* Loading overlay */
#overlay{
  position:fixed;inset:0;z-index:200;
  background:rgba(255,255,255,.85);backdrop-filter:blur(6px);
  display:none;align-items:center;justify-content:center;flex-direction:column;gap:14px;
}
#overlay.show{display:flex}
.spin{
  width:40px;height:40px;border-radius:50%;
  border:3px solid var(--border2);border-top-color:var(--blue);
  animation:sp .75s linear infinite;
}
@keyframes sp{to{transform:rotate(360deg)}}
.spin-label{font-size:12px;font-weight:600;color:var(--text3)}
</style>
</head>
<body>

<!-- Loading -->
<div id="overlay">
  <div class="spin"></div>
  <div class="spin-label" id="spinLabel">Analyse en cours…</div>
</div>

<!-- Header -->
<header>
  <div class="logo">
    <div class="logo-icon">
      <svg viewBox="0 0 24 24"><path d="M2 12s3-7 10-7 10 7 10 7-3 7-10 7-10-7-10-7z"/><circle cx="12" cy="12" r="3"/></svg>
    </div>
    <div class="logo-name">Drowsy<span>Guard</span></div>
  </div>
  <div class="header-right">
    <span class="badge-model">MobileNetV2 · MediaPipe · 86.1% acc.</span>
    <div class="badge-live"><span class="live-dot"></span>Système actif</div>
  </div>
</header>

<main>
<!-- LEFT -->
<div class="left">
  <div class="left-head">
    <div class="left-eyebrow">Module d'entrée</div>
    <div class="left-title">Analyse d'image</div>
  </div>

  <div class="upload-zone-wrap">
    <div class="dropzone" id="dz"
      onclick="document.getElementById('fi').click()"
      ondragover="doDrag(event,true)" ondragleave="doDrag(event,false)" ondrop="doDrop(event)">
      <div class="dz-icon">
        <svg viewBox="0 0 24 24"><path d="M21 15v4a2 2 0 01-2 2H5a2 2 0 01-2-2v-4"/><polyline points="17 8 12 3 7 8"/><line x1="12" y1="3" x2="12" y2="15"/></svg>
      </div>
      <div class="dz-title">Déposer une image ici</div>
      <div class="dz-sub">JPG · PNG · WEBP — visage de face recommandé</div>
      <button class="btn-pick" onclick="event.stopPropagation();document.getElementById('fi').click()">
        <svg viewBox="0 0 24 24"><path d="M21 15v4a2 2 0 01-2 2H5a2 2 0 01-2-2v-4"/><polyline points="17 8 12 3 7 8"/><line x1="12" y1="3" x2="12" y2="15"/></svg>
        Choisir un fichier
      </button>
      <input type="file" id="fi" accept="image/*" onchange="onFile(this.files[0])">
    </div>
    <div class="err-banner" id="errBanner"></div>
  </div>

  <div class="preview-box" id="prevBox">
    <img id="prevImg" alt="">
    <div class="preview-footer">
      <span class="preview-fname" id="prevName"></span>
      <span class="preview-tag">ANALYSÉ</span>
    </div>
  </div>

  <div class="pipeline-wrap">
    <div class="pipe-head">
      <div class="pipe-head-label">Pipeline d'analyse</div>
    </div>
    <div class="pipe-steps">
      <div class="pipe-item" id="pi1">
        <div class="pipe-num" id="pn1">1</div>
        <div class="pipe-text">
          <div class="pipe-name">Chargement image</div>
          <div class="pipe-desc2">Décodage · redimensionnement 96×96</div>
        </div>
        <div class="pipe-ms" id="pm1"></div>
      </div>
      <div class="pipe-item" id="pi2">
        <div class="pipe-num" id="pn2">2</div>
        <div class="pipe-text">
          <div class="pipe-name">MediaPipe Face Mesh</div>
          <div class="pipe-desc2">468 landmarks · EAR · MAR</div>
        </div>
        <div class="pipe-ms" id="pm2"></div>
      </div>
      <div class="pipe-item" id="pi3">
        <div class="pipe-num" id="pn3">3</div>
        <div class="pipe-text">
          <div class="pipe-name">MobileNetV2 — Inférence</div>
          <div class="pipe-desc2">Classification 4 classes · softmax</div>
        </div>
        <div class="pipe-ms" id="pm3"></div>
      </div>
      <div class="pipe-item" id="pi4">
        <div class="pipe-num" id="pn4">4</div>
        <div class="pipe-text">
          <div class="pipe-name">Fusion &amp; Décision finale</div>
          <div class="pipe-desc2">Règles EAR/MAR + CNN → verdict</div>
        </div>
        <div class="pipe-ms" id="pm4"></div>
      </div>
    </div>
  </div>
</div>

<!-- RIGHT -->
<div class="right" id="right">
  <div class="empty" id="emptyState">
    <div class="empty-illustration">
      <div class="empty-cell"></div><div class="empty-cell"></div>
      <div class="empty-cell"></div><div class="empty-cell"></div>
      <div class="empty-cell"></div><div class="empty-cell"></div>
      <div class="empty-cell"></div><div class="empty-cell"></div>
    </div>
    <div class="empty-h">Aucun rapport généré</div>
    <div class="empty-p">Uploadez une image pour lancer l'analyse et obtenir un rapport structuré de détection de somnolence</div>
  </div>

  <div class="report" id="rpt">
    <!-- Top bar -->
    <div class="report-topbar">
      <div class="report-left">
        <div class="report-eyebrow" id="rId">RAPPORT #0001</div>
        <div class="report-h1" id="rTitle">—</div>
        <div class="report-time" id="rTime">—</div>
      </div>
      <div class="verdict-box" id="vBox">
        <span class="v-label">Verdict</span>
        <span class="v-val" id="vVal">—</span>
      </div>
    </div>

    <!-- Body -->
    <div class="report-body">

      <!-- 1. Alert -->
      <div class="alert-card" id="aCard">
        <div class="alert-icon-box" id="aIcon">
          <svg id="aIconSvg" viewBox="0 0 24 24"></svg>
        </div>
        <div class="alert-content">
          <div class="alert-title2" id="aTitle">—</div>
          <div class="alert-desc2" id="aDesc">—</div>
        </div>
      </div>

      <!-- 2. CNN Classes -->
      <div class="sec-label">Prédiction CNN — Distribution des classes</div>
      <div class="g4" id="classGrid"></div>

      <!-- 3. Biometrics -->
      <div class="sec-label">Métriques biométriques — MediaPipe Face Mesh</div>
      <div class="g2">
        <!-- EAR -->
        <div class="card">
          <div class="card-head">
            <div class="card-icon" style="background:#EBF2FF">
              <svg viewBox="0 0 24 24" style="stroke:#1A56DB"><circle cx="12" cy="12" r="4"/><path d="M2 12s3-7 10-7 10 7 10 7-3 7-10 7-10-7-10-7z"/></svg>
            </div>
            <div class="card-head-title">Eye Aspect Ratio (EAR)</div>
            <div class="card-head-sub">Seuil : &lt; 0.25 → fermés</div>
          </div>
          <div class="card-body">
            <div class="g2" style="gap:10px">
              <div class="gauge2">
                <div class="gauge2-label">Œil gauche</div>
                <div class="gauge2-val" id="earL">—</div>
                <div class="gauge2-track"><div class="gauge2-fill" id="earLF"></div></div>
                <div class="gauge2-row">
                  <span class="gauge2-status" id="earLSt">—</span>
                  <span class="gauge2-thresh">seuil 0.25</span>
                </div>
              </div>
              <div class="gauge2">
                <div class="gauge2-label">Œil droit</div>
                <div class="gauge2-val" id="earR">—</div>
                <div class="gauge2-track"><div class="gauge2-fill" id="earRF"></div></div>
                <div class="gauge2-row">
                  <span class="gauge2-status" id="earRSt">—</span>
                  <span class="gauge2-thresh">seuil 0.25</span>
                </div>
              </div>
            </div>
            <div style="margin-top:10px;padding:10px 12px;background:var(--surface);border:1px solid var(--border);border-radius:var(--r);display:flex;align-items:center;justify-content:space-between">
              <span style="font-size:11px;color:var(--text3)">Moyenne EAR</span>
              <span style="font-family:var(--mono);font-size:13px;font-weight:600" id="earAvg">—</span>
              <span style="font-size:11px;color:var(--text3)">Statut</span>
              <span style="font-size:12px;font-weight:700" id="earStat">—</span>
            </div>
          </div>
        </div>

        <!-- MAR -->
        <div class="card">
          <div class="card-head">
            <div class="card-icon" style="background:#FFFBEB">
              <svg viewBox="0 0 24 24" style="stroke:#D97706"><path d="M8 12s1.5 3 4 3 4-3 4-3"/><circle cx="9" cy="9" r=".5" fill="#D97706"/><circle cx="15" cy="9" r=".5" fill="#D97706"/><path d="M12 2a10 10 0 100 20A10 10 0 0012 2z"/></svg>
            </div>
            <div class="card-head-title">Mouth Aspect Ratio (MAR)</div>
            <div class="card-head-sub">Seuil : &gt; 0.60 → bâillement</div>
          </div>
          <div class="card-body">
            <div class="gauge2">
              <div class="gauge2-label">Ouverture de la bouche</div>
              <div class="gauge2-val" id="marV">—</div>
              <div class="gauge2-track"><div class="gauge2-fill" id="marF"></div></div>
              <div class="gauge2-row">
                <span class="gauge2-status" id="marSt">—</span>
                <span class="gauge2-thresh">seuil 0.60</span>
              </div>
            </div>
            <div style="margin-top:10px;padding:10px 12px;background:var(--surface);border:1px solid var(--border);border-radius:var(--r);display:flex;align-items:center;justify-content:space-between">
              <span style="font-size:11px;color:var(--text3)">Détection bâillement</span>
              <span style="font-size:12px;font-weight:700" id="yawnStat">—</span>
            </div>
            <div style="margin-top:10px;padding:12px;background:var(--surface);border:1px solid var(--border);border-radius:var(--r)">
              <div style="font-size:11px;color:var(--text3);margin-bottom:4px">Formule MAR</div>
              <div style="font-family:var(--mono);font-size:11px;color:var(--text2)">MAR = (|A|+|B|) / (2×|C|)</div>
              <div style="font-size:10px;color:var(--text3);margin-top:2px">A,B = hauteur · C = largeur bouche</div>
            </div>
          </div>
        </div>
      </div>

      <!-- 4. KPIs -->
      <div class="sec-label">Performance du modèle</div>
      <div class="g3">
        <div class="kpi">
          <div class="kpi-label">Confiance globale</div>
          <div><span class="kpi-val" id="kConf">—</span><span class="kpi-unit">%</span></div>
          <div class="kpi-desc" id="kConfDesc">—</div>
        </div>
        <div class="kpi">
          <div class="kpi-label">Latence API</div>
          <div><span class="kpi-val" id="kLat">—</span><span class="kpi-unit">ms</span></div>
          <div class="kpi-desc" id="kLatDesc">—</div>
        </div>
        <div class="kpi">
          <div class="kpi-label">Architecture</div>
          <div style="font-size:15px;font-weight:800;letter-spacing:-.3px;margin:3px 0">MobileNetV2</div>
          <div class="kpi-desc">Transfer Learning · 4 classes · acc. 86.1%</div>
        </div>
      </div>

      <!-- 5. Raw JSON -->
      <div class="sec-label">Données brutes — Réponse API</div>
      <div class="json-block" id="jsonBlock"></div>

    </div>
  </div>
</div>
</main>

<script>
let N=0;
const ALERTS={
  danger:{
    title:`Alerte critique — Somnolence détectée`,
    desc:`Les yeux du conducteur sont fermés. Risque immédiat de perte de contrôle. Déclenchez le signal sonore d'alerte et demandez au conducteur de s'arrêter au plus tôt.`,
    svgPath:`<path d="M10.29 3.86L1.82 18a2 2 0 001.71 3h16.94a2 2 0 001.71-3L13.71 3.86a2 2 0 00-3.42 0z"/><line x1="12" y1="9" x2="12" y2="13"/><line x1="12" y1="17" x2="12.01" y2="17"/>`
  },
  warning:{
    title:`Avertissement — Signe de fatigue`,
    desc:`Un bâillement a été détecté. Cela indique un début de fatigue. Il est conseillé de faire une pause dans les 15 à 20 prochaines minutes.`,
    svgPath:`<circle cx="12" cy="12" r="10"/><line x1="12" y1="8" x2="12" y2="12"/><line x1="12" y1="16" x2="12.01" y2="16"/>`
  },
  ok:{
    title:`État normal — Conducteur alerte`,
    desc:`Aucun signe de somnolence ou de fatigue détecté. Le conducteur semble éveillé et attentif. La surveillance continue est active.`,
    svgPath:`<path d="M22 11.08V12a10 10 0 11-5.93-9.14"/><polyline points="22 4 12 14.01 9 11.01"/>`
  }
};
const CLASSES_CFG={
  Closed:{label:'Yeux fermés',       color:'var(--red)',   fill:'#DC2626',accent:'danger',
    svg:'<path d="M17.94 17.94A10.07 10.07 0 0112 20c-7 0-11-8-11-8a18.45 18.45 0 015.06-5.94M9.9 4.24A9.12 9.12 0 0112 4c7 0 11 8 11 8a18.5 18.5 0 01-2.16 3.19m-6.72-1.07a3 3 0 11-4.24-4.24"/><line x1="1" y1="1" x2="23" y2="23"/>'},
  Open:{label:'Yeux ouverts',        color:'var(--green)', fill:'#059669',accent:'ok',
    svg:'<path d="M1 12s4-8 11-8 11 8 11 8-4 8-11 8-11-8-11-8z"/><circle cx="12" cy="12" r="3"/>'},
  yawn:{label:'Bâillement',          color:'var(--amber)', fill:'#D97706',accent:'warning',
    svg:'<path d="M8 12s1.5 3 4 3 4-3 4-3"/><circle cx="9" cy="9" r=".5" fill="currentColor"/><circle cx="15" cy="9" r=".5" fill="currentColor"/><path d="M12 2a10 10 0 100 20A10 10 0 0012 2z"/>'},
  no_yawn:{label:'Pas de bâillement',color:'var(--blue)',  fill:'#1A56DB',accent:'blue',
    svg:'<path d="M12 2a10 10 0 100 20A10 10 0 0012 2z"/><path d="M8 15s1.5-2 4-2 4 2 4 2"/>'}
};

function showErr(msg){
  const b=document.getElementById('errBanner');
  b.textContent='⚠ '+msg;
  b.style.display='block';
  setTimeout(()=>b.style.display='none',6000);
}

function doDrag(e,on){e.preventDefault();document.getElementById('dz').classList.toggle('drag',on)}
function doDrop(e){e.preventDefault();doDrag(e,false);const f=e.dataTransfer.files[0];if(f&&f.type.startsWith('image/'))onFile(f)}

function setPipe(i,state,ms){
  const item=document.getElementById('pi'+i);
  const num=document.getElementById('pn'+i);
  const pms=document.getElementById('pm'+i);
  item.className='pipe-item'+(state==='active'?' active':state==='done'?' done':'');
  num.textContent=state==='done'?'✓':i;
  if(ms){pms.textContent=ms+'ms';pms.style.display='inline-block'}else{pms.style.display='none'}
}

async function onFile(file){
  // Vérifie la taille (max 20MB côté client)
  if(file.size > 20 * 1024 * 1024){
    showErr('Image trop volumineuse (max 20 MB). Réduisez la taille ou choisissez une autre image.');
    return;
  }

  const reader=new FileReader();
  reader.onload=async e=>{
    const b64=e.target.result;

    // Vérifie que le base64 est bien chargé
    if(!b64 || b64.length < 100){
      showErr('Lecture du fichier échouée. Réessayez.');
      return;
    }

    document.getElementById('prevImg').src=b64;
    document.getElementById('prevName').textContent=file.name;
    document.getElementById('prevBox').style.display='block';
    document.getElementById('errBanner').style.display='none';

    const ov=document.getElementById('overlay');
    const sl=document.getElementById('spinLabel');
    ov.classList.add('show');

    [1,2,3,4].forEach(i=>setPipe(i,'',''));
    const msgs=[`Chargement de l'image…`,`Détection MediaPipe…`,`Inférence MobileNetV2…`,`Génération du rapport…`];
    let si=0;setPipe(1,'active');
    const iv=setInterval(()=>{
      si++;sl.textContent=msgs[Math.min(si,3)];
      if(si>0)setPipe(si,'done');
      if(si<4)setPipe(si+1,'active');
      if(si>=4)clearInterval(iv);
    },420);

    try{
      const resp=await fetch('/predict',{
        method:'POST',
        headers:{'Content-Type':'application/json'},
        body:JSON.stringify({image:b64})
      });

      clearInterval(iv);

      if(!resp.ok){
        const errText=await resp.text();
        ov.classList.remove('show');
        [1,2,3,4].forEach(i=>setPipe(i,'',''));
        showErr('Erreur serveur '+resp.status+' — '+errText.substring(0,120));
        return;
      }

      const data=await resp.json();
      [1,2,3,4].forEach(i=>setPipe(i,'done',i===3?data.latency_ms:null));
      ov.classList.remove('show');

      if(!data.success){
        showErr(data.error||'Erreur inconnue.');
        return;
      }
      render(data,file.name);

    }catch(err){
      clearInterval(iv);
      ov.classList.remove('show');
      [1,2,3,4].forEach(i=>setPipe(i,'',''));
      showErr('Erreur réseau : '+err.message);
    }
  };

  reader.onerror=()=>showErr('Impossible de lire le fichier.');
  reader.readAsDataURL(file);
}

function render(d,fname){
  N++;
  const now=new Date();
  const ts=now.toLocaleDateString('fr-FR',{weekday:'long',day:'2-digit',month:'long',year:'numeric'})+
    ' — '+now.toLocaleTimeString('fr-FR');
  const al=d.alert_level||'ok';

  document.getElementById('rId').textContent='RAPPORT #'+String(N).padStart(4,'0')+' · '+fname;
  document.getElementById('rTitle').textContent=
    d.label==='Closed'?'Somnolence détectée — Yeux fermés':
    d.label==='yawn'?'Fatigue détectée — Bâillement':
    d.label==='Open'?'Conducteur alerte — Yeux ouverts':'État normal — Bouche fermée';
  document.getElementById('rTime').textContent='Généré le '+ts;

  const vb=document.getElementById('vBox');
  vb.className='verdict-box '+al;
  document.getElementById('vVal').textContent=al==='danger'?'DANGER':al==='warning'?'ATTENTION':'NORMAL';

  const ac=ALERTS[al];
  document.getElementById('aCard').className='alert-card '+al;
  document.getElementById('aIconSvg').innerHTML=ac.svgPath;
  document.getElementById('aTitle').textContent=ac.title;
  document.getElementById('aDesc').textContent=ac.desc;

  const probs=d.probabilities||{};
  const cg=document.getElementById('classGrid');
  cg.innerHTML='';
  ['Closed','Open','yawn','no_yawn'].forEach(cls=>{
    const cfg=CLASSES_CFG[cls];
    const pct=Math.round((probs[cls]||0)*100);
    const isWin=d.label===cls;
    cg.innerHTML+=`
    <div class="class-item${isWin?' winner '+cfg.accent:''}">
      <div class="class-top2">
        <div class="class-icon2"><svg viewBox="0 0 24 24" style="stroke:${isWin?cfg.fill:'var(--text3)'}">${cfg.svg}</svg></div>
        <div class="class-pct" style="color:${isWin?cfg.fill:'var(--text3)'}">${pct}%</div>
      </div>
      <div class="class-name2" style="${isWin?'color:'+cfg.fill:''}">${cfg.label}</div>
      <div class="class-bar2"><div class="class-fill2" style="width:${pct}%;background:${isWin?cfg.fill:'var(--border2)'}"></div></div>
      ${isWin?`<div class="winner-tag" style="color:${cfg.fill}">▲ Classe prédite</div>`:''}
    </div>`;
  });

  const eL=d.ear?.left??0,eR=d.ear?.right??0,eA=d.ear?.avg??((eL+eR)/2),eCl=d.ear?.closed;
  const ec=eCl?'var(--red)':'var(--green)';
  document.getElementById('earL').textContent=eL.toFixed(3);
  document.getElementById('earL').style.color=eL<0.25?'var(--red)':'var(--green)';
  document.getElementById('earR').textContent=eR.toFixed(3);
  document.getElementById('earR').style.color=eR<0.25?'var(--red)':'var(--green)';
  document.getElementById('earLF').style.cssText=`width:${Math.min(eL*200,100)}%;background:${eL<0.25?'var(--red)':'var(--green)'}`;
  document.getElementById('earRF').style.cssText=`width:${Math.min(eR*200,100)}%;background:${eR<0.25?'var(--red)':'var(--green)'}`;
  document.getElementById('earLSt').textContent=eL<0.25?'Fermé':'Ouvert';
  document.getElementById('earLSt').style.color=eL<0.25?'var(--red)':'var(--green)';
  document.getElementById('earRSt').textContent=eR<0.25?'Fermé':'Ouvert';
  document.getElementById('earRSt').style.color=eR<0.25?'var(--red)':'var(--green)';
  document.getElementById('earAvg').textContent=eA.toFixed(3);
  document.getElementById('earAvg').style.color=ec;
  document.getElementById('earStat').textContent=eCl?'Yeux fermés':'Yeux ouverts';
  document.getElementById('earStat').style.color=ec;

  const mV=d.mar?.value??0,mO=d.mar?.open;
  const mc=mO?'var(--amber)':'var(--green)';
  document.getElementById('marV').textContent=mV.toFixed(4);
  document.getElementById('marV').style.color=mc;
  document.getElementById('marF').style.cssText=`width:${Math.min(mV*100,100)}%;background:${mc}`;
  document.getElementById('marSt').textContent=mO?'Bâillement détecté':'Normal';
  document.getElementById('marSt').style.color=mc;
  document.getElementById('yawnStat').textContent=mO?'OUI — Bâillement confirmé':'NON — Bouche fermée';
  document.getElementById('yawnStat').style.color=mc;

  const conf=Math.round(d.confidence*100);
  document.getElementById('kConf').textContent=conf;
  document.getElementById('kConf').style.color=conf>=80?'var(--green)':conf>=60?'var(--amber)':'var(--red)';
  document.getElementById('kConfDesc').textContent=conf>=80?'Résultat fiable':conf>=60?'Résultat modéré':'Vérification recommandée';
  const lat=d.latency_ms;
  document.getElementById('kLat').textContent=lat;
  document.getElementById('kLat').style.color=lat<500?'var(--green)':lat<2000?'var(--amber)':'var(--red)';
  document.getElementById('kLatDesc').textContent=lat<500?'Temps réel possible':lat<2000?'Acceptable':'Optimisation requise';

  const jb=document.getElementById('jsonBlock');
  const rows=[];
  const walk=(obj,pre='')=>{
    for(const[k,v]of Object.entries(obj)){
      if(k==='annotated_image')continue;
      if(v&&typeof v==='object'&&!Array.isArray(v)){walk(v,pre+k+'.');}
      else{
        let vs;
        if(typeof v==='boolean')vs=`<span class="${v?'jv-bool-t':'jv-bool-f'}">${v}</span>`;
        else if(typeof v==='number')vs=`<span class="jv-num">${v}</span>`;
        else if(v==='danger')vs=`<span class="jv-danger">"${v}"</span>`;
        else if(v==='warning')vs=`<span class="jv-warning">"${v}"</span>`;
        else if(v==='ok')vs=`<span class="jv-ok">"${v}"</span>`;
        else vs=`<span class="jv-str">"${v}"</span>`;
        rows.push(`<span class="jk">${pre+k}</span> : ${vs}`);
      }
    }
  };
  walk(d);
  jb.innerHTML=rows.join('<br>');

  document.getElementById('emptyState').style.display='none';
  const rpt=document.getElementById('rpt');
  rpt.style.display='flex';
  rpt.style.flexDirection='column';
  document.getElementById('right').scrollTop=0;
}
</script>
</body>
</html>
"""

# APRÈS
from flask import Response

@app.route("/")
def index():
    return Response(HTML_PAGE, mimetype='text/html')


# ── Démarrage ─────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    print(f"\n[INFO] API disponible sur http://localhost:{port}")
    print(f"[INFO] Page de test : http://localhost:{port}/")
    app.run(host="0.0.0.0", port=port, debug=False)