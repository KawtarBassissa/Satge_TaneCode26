"""
app.py  (version 3 — UI redesign + Supabase auth + history)
=============================================================
Améliorations vs version 2 :
  - Interface sombre "cockpit" avec animations CSS avancées
  - Auth Supabase (login/register) — free tier
  - Historique des analyses sauvegardé dans Supabase (Postgres)
  - Webcam live optionnelle (getUserMedia)
  - Mode démo sans backend ML (pour tester l'UI seule)
  - Déploiement : Railway / Render (Dockerfile inclus dans README)

Variables d'environnement (créer un fichier .env) :
    SUPABASE_URL=https://xxxx.supabase.co
    SUPABASE_ANON_KEY=eyJ...
    PORT=5000

Si les variables Supabase sont absentes → l'app tourne en mode local sans auth.

Lancer :
    pip install flask flask-cors python-dotenv supabase
    python app.py → http://localhost:5000
"""

import os
import base64
import time
import logging
import cv2
import numpy as np
from datetime import datetime
from flask import Flask, request, jsonify, render_template_string, session
from flask_cors import CORS

# ── Optionnel : Supabase ──────────────────────────────────────────────────────
try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

SUPABASE_URL = os.environ.get("SUPABASE_URL", "")
SUPABASE_ANON_KEY = os.environ.get("SUPABASE_ANON_KEY", "")
SUPABASE_ENABLED = bool(SUPABASE_URL and SUPABASE_ANON_KEY)

supabase_client = None
if SUPABASE_ENABLED:
    try:
        from supabase import create_client
        supabase_client = create_client(SUPABASE_URL, SUPABASE_ANON_KEY)
        print("[OK] Supabase connecté.")
    except ImportError:
        print("[WARN] Package 'supabase' manquant. Lancez : pip install supabase")
        SUPABASE_ENABLED = False

# ── Optionnel : Pipeline ML ───────────────────────────────────────────────────
ML_ENABLED = False
analyzer = None
MODEL_PATH = ""

try:
    from model_predict import DrowsinessAnalyzer, MODEL_PATH
    print("[INFO] Initialisation du pipeline ML 3 couches...")
    analyzer = DrowsinessAnalyzer(
        model_path=MODEL_PATH,
        model_mode="4classes",
        context_mode="auto",
    )
    ML_ENABLED = True
    print("[OK] Pipeline ML prêt.")
except (ImportError, Exception) as e:
    print(f"[WARN] Pipeline ML non disponible ({e}). Mode démo actif.")

# ── Init Flask ────────────────────────────────────────────────────────────────
app = Flask(__name__)
app.secret_key = os.environ.get("SECRET_KEY", "drowsyguard-dev-secret-2024")
CORS(app)
app.config['MAX_CONTENT_LENGTH'] = 50 * 1024 * 1024

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


# ── Utilitaires image ─────────────────────────────────────────────────────────

def decode_base64_image(b64_string: str) -> np.ndarray:
    if "," in b64_string:
        b64_string = b64_string.split(",")[1]
    b64_string = b64_string.strip().replace(" ", "+").replace("\n", "").replace("\r", "")
    missing = len(b64_string) % 4
    if missing:
        b64_string += "=" * (4 - missing)
    img_bytes = base64.b64decode(b64_string)
    arr = np.frombuffer(img_bytes, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError("cv2.imdecode a échoué.")
    return img


def encode_image_base64(image_bgr: np.ndarray) -> str:
    _, buffer = cv2.imencode(".jpg", image_bgr, [cv2.IMWRITE_JPEG_QUALITY, 80])
    return base64.b64encode(buffer).decode("utf-8")


# ── Mode démo (sans pipeline ML) ─────────────────────────────────────────────

def demo_pipeline(image_bgr: np.ndarray) -> dict:
    """Simule une analyse pour tester l'UI sans le modèle ML."""
    import random
    t0 = time.time()
    time.sleep(0.3)  # Simule latence réseau
    latency = round((time.time() - t0) * 1000, 1)
    label = random.choice(["Open", "Closed", "yawn", "no_yawn"])
    alert = "danger" if label == "Closed" else "warning" if label == "yawn" else "ok"
    probs = {"Closed": 0.05, "Open": 0.05, "yawn": 0.05, "no_yawn": 0.05}
    probs[label] = 0.85
    return {
        "success": True,
        "label": label,
        "confidence": 0.85,
        "probabilities": probs,
        "is_drowsy": alert in ("danger", "warning"),
        "alert_level": alert,
        "latency_ms": latency,
        "demo_mode": True,
        "context": {"valid": True, "reason": "demo_mode", "confidence": 1.0},
        "face": {
            "valid": True, "landmarks_count": 468,
            "blur_score": 42.5, "brightness": 128.0,
            "eye_quality": 0.91, "mouth_quality": 0.87,
        },
        "eyes": {"label": label if label in ("Open", "Closed") else "Open",
                 "confidence": 0.85, "is_closed": label == "Closed"},
        "mouth": {"label": label if label in ("yawn", "no_yawn") else "no_yawn",
                  "confidence": 0.85, "is_yawning": label == "yawn"},
        "temporal": {"drowsy_ratio": 0.72 if alert == "danger" else 0.2},
    }


# ── Pipeline principal ────────────────────────────────────────────────────────

def run_pipeline(image_bgr: np.ndarray) -> dict:
    if not ML_ENABLED:
        return demo_pipeline(image_bgr)

    t0 = time.time()
    analysis = analyzer.analyze(image_bgr)
    latency = round((time.time() - t0) * 1000, 1)

    if analysis.is_rejected:
        reason = analysis.reject_reason or "unknown"
        messages = {
            "context:no_vehicle_detected":      "Aucun véhicule détecté.",
            "context:portrait_selfie_detected": "Mode portrait / selfie détecté.",
            "context:too_dark":                 "Image trop sombre.",
            "context:overexposed":              "Image surexposée.",
            "context:resolution_too_low":       "Résolution insuffisante (min 320×240).",
            "face:no_face_detected":            "Aucun visage détecté.",
            "face:blurry_face":                 "Image trop floue.",
            "face:bad_lighting":                "Éclairage insuffisant.",
            "face:eye_crops_invalid":           "Zones des yeux non exploitables.",
        }
        return {
            "success": False,
            "error": messages.get(reason, f"Image rejetée : {reason}"),
            "reject_reason": reason,
            "latency_ms": latency,
            "context": {
                "valid": analysis.context.is_valid,
                "reason": analysis.context.reason,
                "confidence": analysis.context.confidence,
            },
            "face": {
                "valid": analysis.face.is_valid,
                "reject_reason": analysis.face.reject_reason,
                "blur_score": round(analysis.face.blur_score, 1),
                "brightness": round(analysis.face.brightness, 1),
            },
        }

    ep = analysis.eye_prediction
    mp_ = analysis.mouth_prediction
    label = analysis.final_label
    alert = analysis.final_alert
    confidence = ep.confidence if ep and ep.label != "uncertain" else 0.0
    probs = ep.probabilities if ep else {}
    eye_label = ep.label if ep else "uncertain"
    mouth_label = mp_.label if mp_ else "uncertain"
    mouth_drowsy = mp_.is_drowsy if mp_ else False

    response = {
        "success": True, "label": label,
        "confidence": float(confidence),
        "probabilities": {k: float(v) for k, v in probs.items()},
        "is_drowsy": alert in ("danger", "warning"),
        "alert_level": alert, "latency_ms": latency,
        "context": {"valid": True, "reason": analysis.context.reason,
                    "confidence": round(analysis.context.confidence, 3)},
        "face": {"valid": True, "landmarks_count": analysis.face.landmarks_count,
                 "blur_score": round(analysis.face.blur_score, 1),
                 "brightness": round(analysis.face.brightness, 1),
                 "eye_quality": round(analysis.face.eye_quality, 3),
                 "mouth_quality": round(analysis.face.mouth_quality, 3)},
        "eyes": {"label": eye_label, "confidence": float(ep.confidence) if ep else 0.0,
                 "is_closed": eye_label == "Closed"},
        "mouth": {"label": mouth_label, "confidence": float(mp_.confidence) if mp_ else 0.0,
                  "is_yawning": bool(mouth_drowsy)},
        "temporal": {"drowsy_ratio": round(analysis.temporal_drowsy_ratio, 3)},
    }
    if analysis.face.face_crop is not None:
        response["annotated_image"] = encode_image_base64(analysis.face.face_crop)
    return response


# ── Routes API ────────────────────────────────────────────────────────────────

@app.route("/health")
def health():
    return jsonify({
        "status": "ok",
        "ml_enabled": ML_ENABLED,
        "supabase_enabled": SUPABASE_ENABLED,
        "model": MODEL_PATH if ML_ENABLED else "demo",
        "pipeline": "3-layer" if ML_ENABLED else "demo",
    })


@app.route("/predict", methods=["POST"])
def predict_base64():
    data = request.get_json(force=True, silent=True)
    if not data or "image" not in data:
        return jsonify({"success": False, "error": "Champ 'image' manquant."}), 400
    if len(data["image"]) < 50:
        return jsonify({"success": False, "error": "Base64 trop court."}), 400
    try:
        img = decode_base64_image(data["image"])
    except Exception as e:
        return jsonify({"success": False, "error": str(e)}), 400
    result = run_pipeline(img)

    # Sauvegarde Supabase si connecté
    if SUPABASE_ENABLED and supabase_client and result.get("success"):
        try:
            user_id = data.get("user_id") or session.get("user_id")
            supabase_client.table("analyses").insert({
                "user_id": user_id,
                "alert_level": result.get("alert_level"),
                "label": result.get("label"),
                "confidence": result.get("confidence"),
                "latency_ms": result.get("latency_ms"),
                "is_drowsy": result.get("is_drowsy"),
                "created_at": datetime.utcnow().isoformat(),
            }).execute()
        except Exception as e:
            logger.warning(f"Sauvegarde Supabase échouée : {e}")

    return jsonify(result)


@app.route("/predict/file", methods=["POST"])
def predict_file():
    if "image" not in request.files:
        return jsonify({"success": False, "error": "Fichier 'image' manquant."}), 400
    file_bytes = request.files["image"].read()
    if not file_bytes:
        return jsonify({"success": False, "error": "Fichier vide."}), 400
    arr = np.frombuffer(file_bytes, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is None:
        return jsonify({"success": False, "error": "Format image invalide."}), 400
    return jsonify(run_pipeline(img))


@app.route("/history", methods=["GET"])
def get_history():
    if not SUPABASE_ENABLED or not supabase_client:
        return jsonify({"history": [], "demo": True})
    user_id = request.args.get("user_id") or session.get("user_id")
    if not user_id:
        return jsonify({"history": []})
    try:
        res = supabase_client.table("analyses") \
            .select("*") \
            .eq("user_id", user_id) \
            .order("created_at", desc=True) \
            .limit(50) \
            .execute()
        return jsonify({"history": res.data})
    except Exception as e:
        return jsonify({"history": [], "error": str(e)})


@app.errorhandler(413)
def too_large(e):
    return jsonify({"success": False, "error": "Image trop volumineuse (max 50 MB)."}), 413

@app.errorhandler(500)
def server_error(e):
    logger.error(f"500 : {e}")
    return jsonify({"success": False, "error": "Erreur interne serveur."}), 500


# ════════════════════════════════════════════════════════════════════════════════
# HTML — Interface "Cockpit Noir" redesignée
# ════════════════════════════════════════════════════════════════════════════════
HTML_PAGE = r"""<!DOCTYPE html>
<html lang="fr">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>DrowsyGuard — Système de détection</title>
<link rel="preconnect" href="https://fonts.googleapis.com">
<link href="https://fonts.googleapis.com/css2?family=Space+Mono:wght@400;700&family=Syne:wght@400;600;700;800&family=Inter:wght@300;400;500;600&display=swap" rel="stylesheet">
<style>
*,*::before,*::after{box-sizing:border-box;margin:0;padding:0}
:root{
  --bg:#080B10;--bg2:#0D1117;--bg3:#131B24;--bg4:#1A2433;
  --border:#1F2D3D;--border2:#2A3D52;--border3:#334D66;
  --text:#E2EAF4;--text2:#A8BBCC;--text3:#5A7A94;
  --accent:#00D4FF;--accent2:#0099BB;--accent-glow:rgba(0,212,255,.15);
  --danger:#FF3B3B;--danger-bg:rgba(255,59,59,.08);--danger-border:rgba(255,59,59,.25);
  --warn:#FFB020;--warn-bg:rgba(255,176,32,.08);--warn-border:rgba(255,176,32,.25);
  --ok:#00E676;--ok-bg:rgba(0,230,118,.08);--ok-border:rgba(0,230,118,.25);
  --purple:#9C6FFF;--purple-bg:rgba(156,111,255,.08);--purple-border:rgba(156,111,255,.25);
  --mono:'Space Mono',monospace;--display:'Syne',sans-serif;--body:'Inter',sans-serif;
  --r:6px;--r2:10px;--r3:14px;
}
html{background:var(--bg);color:var(--text);font-family:var(--body);font-size:13px;line-height:1.6}
body{min-height:100vh;display:flex;flex-direction:column;overflow:hidden}

/* Scan line overlay */
body::before{content:'';position:fixed;inset:0;
  background:repeating-linear-gradient(0deg,transparent,transparent 2px,rgba(0,212,255,.015) 2px,rgba(0,212,255,.015) 4px);
  pointer-events:none;z-index:1000;}

/* ── HEADER ─────────────────────────────────────────────────── */
header{
  background:var(--bg2);
  border-bottom:1px solid var(--border);
  padding:0 24px;height:56px;
  display:flex;align-items:center;justify-content:space-between;
  position:relative;z-index:100;
  box-shadow:0 1px 20px rgba(0,0,0,.5);
}
.logo{display:flex;align-items:center;gap:12px}
.logo-mark{
  width:36px;height:36px;border-radius:8px;
  border:1px solid var(--accent2);
  background:linear-gradient(135deg,var(--bg3),var(--bg4));
  display:flex;align-items:center;justify-content:center;
  box-shadow:0 0 16px rgba(0,212,255,.2),inset 0 1px 0 rgba(255,255,255,.05);
}
.logo-mark svg{width:18px;height:18px;stroke:var(--accent);fill:none;stroke-width:1.5}
.logo-text{font-family:var(--display);font-size:17px;font-weight:800;letter-spacing:-.3px}
.logo-text em{color:var(--accent);font-style:normal}
.logo-sub{font-family:var(--mono);font-size:9px;color:var(--text3);letter-spacing:.08em}

.hdr-center{display:flex;align-items:center;gap:8px}
.sys-tag{
  font-family:var(--mono);font-size:9px;letter-spacing:.12em;text-transform:uppercase;
  color:var(--text3);background:var(--bg3);border:1px solid var(--border);
  border-radius:4px;padding:4px 10px;
}
.live-pill{
  display:flex;align-items:center;gap:6px;
  font-family:var(--mono);font-size:10px;font-weight:700;letter-spacing:.08em;
  color:var(--ok);background:var(--ok-bg);border:1px solid var(--ok-border);
  border-radius:20px;padding:5px 14px;
}
.live-dot{width:6px;height:6px;border-radius:50%;background:var(--ok);
  box-shadow:0 0 8px var(--ok);animation:pulse 2s ease-in-out infinite}
@keyframes pulse{0%,100%{opacity:1;transform:scale(1)}50%{opacity:.4;transform:scale(.8)}}

.hdr-right{display:flex;align-items:center;gap:10px}
.btn-auth{
  font-family:var(--mono);font-size:10px;font-weight:700;letter-spacing:.06em;
  color:var(--accent);background:var(--accent-glow);border:1px solid var(--accent2);
  border-radius:6px;padding:7px 16px;cursor:pointer;transition:all .2s;
}
.btn-auth:hover{background:rgba(0,212,255,.25);box-shadow:0 0 16px rgba(0,212,255,.2)}
#userBadge{
  font-family:var(--mono);font-size:10px;color:var(--text2);
  background:var(--bg3);border:1px solid var(--border2);
  border-radius:6px;padding:6px 12px;display:none;
}

/* ── LAYOUT ─────────────────────────────────────────────────── */
main{flex:1;display:grid;grid-template-columns:360px 1fr;height:calc(100vh - 56px);overflow:hidden}

/* ── LEFT PANEL ─────────────────────────────────────────────── */
.panel-left{
  background:var(--bg2);border-right:1px solid var(--border);
  display:flex;flex-direction:column;overflow:hidden;
}
.panel-section{padding:20px;border-bottom:1px solid var(--border)}
.panel-label{
  font-family:var(--mono);font-size:9px;font-weight:700;letter-spacing:.18em;
  text-transform:uppercase;color:var(--text3);margin-bottom:14px;
  display:flex;align-items:center;gap:8px;
}
.panel-label::before{content:'';width:16px;height:1px;background:var(--border2)}

/* Drop zone */
.dropzone{
  border:1px dashed var(--border2);border-radius:var(--r3);
  padding:24px 16px;text-align:center;cursor:pointer;
  background:var(--bg3);
  transition:all .25s;position:relative;overflow:hidden;
}
.dropzone::before{
  content:'';position:absolute;inset:0;
  background:radial-gradient(circle at 50% 100%,rgba(0,212,255,.04) 0%,transparent 70%);
  pointer-events:none;
}
.dropzone:hover,.dropzone.drag{border-color:var(--accent);background:rgba(0,212,255,.04)}
.dropzone:hover::before,.dropzone.drag::before{background:radial-gradient(circle at 50% 100%,rgba(0,212,255,.1) 0%,transparent 70%)}
.dropzone input{display:none}
.dz-icon-wrap{
  width:44px;height:44px;margin:0 auto 12px;border-radius:10px;
  background:var(--bg4);border:1px solid var(--border2);
  display:flex;align-items:center;justify-content:center;
  box-shadow:0 0 24px rgba(0,212,255,.1);
}
.dz-icon-wrap svg{width:20px;height:20px;stroke:var(--accent);fill:none;stroke-width:1.5;stroke-linecap:round;stroke-linejoin:round}
.dz-title{font-family:var(--display);font-size:14px;font-weight:700;margin-bottom:4px}
.dz-hint{font-size:11px;color:var(--text3)}
.btn-file{
  margin-top:14px;display:inline-flex;align-items:center;gap:7px;
  font-family:var(--mono);font-size:10px;font-weight:700;letter-spacing:.08em;
  color:var(--bg);background:var(--accent);border:none;border-radius:6px;
  padding:9px 20px;cursor:pointer;
  box-shadow:0 4px 16px rgba(0,212,255,.3);transition:all .2s;
}
.btn-file:hover{background:#00eeff;transform:translateY(-1px)}
.btn-file svg{width:13px;height:13px;stroke:var(--bg);fill:none;stroke-width:2.5;stroke-linecap:round;stroke-linejoin:round}

/* Webcam button */
.btn-cam{
  width:100%;margin-top:10px;display:flex;align-items:center;justify-content:center;gap:7px;
  font-family:var(--mono);font-size:10px;font-weight:700;letter-spacing:.06em;
  color:var(--text2);background:var(--bg4);border:1px solid var(--border2);
  border-radius:6px;padding:9px;cursor:pointer;transition:all .2s;
}
.btn-cam:hover{border-color:var(--border3);color:var(--text)}
.btn-cam svg{width:14px;height:14px;stroke:currentColor;fill:none;stroke-width:1.8;stroke-linecap:round;stroke-linejoin:round}

/* Preview */
.preview-wrap{
  margin:16px 20px 0;border-radius:var(--r2);overflow:hidden;
  border:1px solid var(--border);display:none;
  box-shadow:0 4px 24px rgba(0,0,0,.4);
}
.preview-wrap img,.preview-wrap video{width:100%;height:180px;object-fit:cover;display:block;background:var(--bg3)}
.prev-footer{
  padding:8px 14px;background:var(--bg3);border-top:1px solid var(--border);
  display:flex;align-items:center;justify-content:space-between;
}
.prev-name{font-family:var(--mono);font-size:9px;color:var(--text3);max-width:200px;
  overflow:hidden;text-overflow:ellipsis;white-space:nowrap}
.prev-status{
  font-family:var(--mono);font-size:9px;font-weight:700;letter-spacing:.08em;
  padding:2px 8px;border-radius:4px;border:1px solid;
}
.prev-status.pending{color:var(--text3);border-color:var(--border2);background:var(--bg4)}
.prev-status.running{color:var(--accent);border-color:var(--accent2);background:var(--accent-glow)}
.prev-status.done{color:var(--ok);border-color:var(--ok-border);background:var(--ok-bg)}
.prev-status.rejected{color:var(--danger);border-color:var(--danger-border);background:var(--danger-bg)}

/* Pipeline */
.pipeline-section{padding:20px;flex:1;overflow-y:auto}
.pipeline-section::-webkit-scrollbar{width:3px}
.pipeline-section::-webkit-scrollbar-thumb{background:var(--border2);border-radius:2px}
.pipe-list{display:flex;flex-direction:column;gap:4px}
.pipe-row{
  display:flex;align-items:center;gap:10px;padding:10px 12px;
  border-radius:var(--r2);background:var(--bg3);border:1px solid var(--border);
  transition:all .3s;
}
.pipe-row.active{border-color:var(--accent2);background:rgba(0,212,255,.05);
  box-shadow:0 0 16px rgba(0,212,255,.08);}
.pipe-row.done{border-color:var(--ok-border);background:var(--ok-bg)}
.pipe-row.rejected{border-color:var(--danger-border);background:var(--danger-bg)}
.pipe-badge{
  width:24px;height:24px;border-radius:50%;flex-shrink:0;
  border:1.5px solid var(--border2);background:var(--bg4);
  display:flex;align-items:center;justify-content:center;
  font-family:var(--mono);font-size:9px;font-weight:700;color:var(--text3);
  transition:all .3s;
}
.pipe-row.active .pipe-badge{border-color:var(--accent);background:var(--accent-glow);color:var(--accent)}
.pipe-row.done .pipe-badge{border-color:var(--ok);background:var(--ok-bg);color:var(--ok)}
.pipe-row.rejected .pipe-badge{border-color:var(--danger);background:var(--danger-bg);color:var(--danger)}
.pipe-info{flex:1}
.pipe-name{font-size:12px;font-weight:600;color:var(--text2)}
.pipe-row.active .pipe-name{color:var(--accent)}
.pipe-row.done .pipe-name{color:var(--ok)}
.pipe-row.rejected .pipe-name{color:var(--danger)}
.pipe-sub{font-size:10px;color:var(--text3)}
.pipe-chip{
  font-family:var(--mono);font-size:9px;font-weight:700;
  padding:2px 7px;border-radius:4px;border:1px solid;display:none;
  color:var(--ok);background:var(--ok-bg);border-color:var(--ok-border);
}

/* Error */
.err-box{
  display:none;margin:12px 20px 0;padding:10px 14px;
  background:var(--danger-bg);border:1px solid var(--danger-border);
  border-radius:var(--r);font-size:11px;color:var(--danger);
  border-left:3px solid var(--danger);
}

/* Demo badge */
#demoBadge{
  margin:12px 20px 0;padding:8px 14px;
  background:var(--warn-bg);border:1px solid var(--warn-border);
  border-radius:var(--r);font-size:11px;color:var(--warn);display:none;
  border-left:3px solid var(--warn);
}

/* ── RIGHT PANEL ─────────────────────────────────────────────── */
.panel-right{overflow-y:auto;background:var(--bg);position:relative}
.panel-right::-webkit-scrollbar{width:4px}
.panel-right::-webkit-scrollbar-thumb{background:var(--border);border-radius:2px}

/* Empty state */
.empty-state{
  position:absolute;inset:0;display:flex;flex-direction:column;
  align-items:center;justify-content:center;gap:12px;padding:40px;text-align:center;
}
.empty-grid{
  display:grid;grid-template-columns:repeat(5,36px);gap:6px;margin-bottom:8px;
  opacity:.12;
}
.empty-cell{height:36px;background:var(--bg3);border:1px solid var(--border);border-radius:var(--r)}
.empty-cell:nth-child(odd){height:28px;margin-top:4px}
.empty-h{font-family:var(--display);font-size:22px;font-weight:800;color:var(--text3);letter-spacing:-.4px}
.empty-p{font-size:12px;color:var(--text3);max-width:260px;line-height:1.8}

/* Report */
.report{display:none;flex-direction:column;animation:fadeIn .4s ease}
@keyframes fadeIn{from{opacity:0;transform:translateY(8px)}to{opacity:1;transform:translateY(0)}}

/* Sticky topbar */
.rpt-topbar{
  background:var(--bg2);border-bottom:1px solid var(--border);
  padding:20px 28px;display:flex;align-items:flex-start;justify-content:space-between;gap:20px;
  position:sticky;top:0;z-index:50;box-shadow:0 4px 24px rgba(0,0,0,.4);
}
.rpt-meta{}
.rpt-id{font-family:var(--mono);font-size:9px;color:var(--text3);letter-spacing:.1em;margin-bottom:5px}
.rpt-title{font-family:var(--display);font-size:20px;font-weight:800;letter-spacing:-.4px;line-height:1.2;margin-bottom:4px}
.rpt-time{font-size:11px;color:var(--text3)}
.verdict{
  display:flex;flex-direction:column;align-items:center;gap:4px;
  border-radius:var(--r2);padding:14px 22px;border:1px solid;flex-shrink:0;
  min-width:110px;text-align:center;
  box-shadow:0 0 24px rgba(0,0,0,.3);
}
.verdict-lbl{font-family:var(--mono);font-size:8px;letter-spacing:.15em;text-transform:uppercase;opacity:.6}
.verdict-val{font-family:var(--display);font-size:20px;font-weight:800;letter-spacing:-.3px}
.verdict.danger{background:var(--danger-bg);border-color:var(--danger-border);color:var(--danger);
  box-shadow:0 0 32px rgba(255,59,59,.12);}
.verdict.warning{background:var(--warn-bg);border-color:var(--warn-border);color:var(--warn);
  box-shadow:0 0 32px rgba(255,176,32,.12);}
.verdict.ok{background:var(--ok-bg);border-color:var(--ok-border);color:var(--ok);
  box-shadow:0 0 32px rgba(0,230,118,.12);}
.verdict.invalid{background:var(--purple-bg);border-color:var(--purple-border);color:var(--purple)}

/* Report body */
.rpt-body{padding:24px 28px;display:flex;flex-direction:column;gap:22px}

/* Section label */
.sec-lbl{
  font-family:var(--mono);font-size:9px;font-weight:700;letter-spacing:.18em;
  text-transform:uppercase;color:var(--text3);
  display:flex;align-items:center;gap:10px;
}
.sec-lbl::after{content:'';flex:1;height:1px;background:var(--border)}

/* Alert banner */
.alert-banner{
  display:flex;align-items:flex-start;gap:14px;padding:16px 20px;
  border-radius:var(--r3);border:1px solid;position:relative;overflow:hidden;
}
.alert-banner::before{
  content:'';position:absolute;top:0;left:0;right:0;height:2px;
}
.alert-banner.danger{background:var(--danger-bg);border-color:var(--danger-border)}
.alert-banner.danger::before{background:var(--danger)}
.alert-banner.warning{background:var(--warn-bg);border-color:var(--warn-border)}
.alert-banner.warning::before{background:var(--warn)}
.alert-banner.ok{background:var(--ok-bg);border-color:var(--ok-border)}
.alert-banner.ok::before{background:var(--ok)}
.alert-banner.invalid{background:var(--purple-bg);border-color:var(--purple-border)}
.alert-banner.invalid::before{background:var(--purple)}
.ab-icon{
  width:38px;height:38px;border-radius:10px;flex-shrink:0;
  display:flex;align-items:center;justify-content:center;border:1px solid;
}
.alert-banner.danger .ab-icon{background:var(--danger-bg);border-color:var(--danger-border)}
.alert-banner.warning .ab-icon{background:var(--warn-bg);border-color:var(--warn-border)}
.alert-banner.ok .ab-icon{background:var(--ok-bg);border-color:var(--ok-border)}
.alert-banner.invalid .ab-icon{background:var(--purple-bg);border-color:var(--purple-border)}
.ab-icon svg{width:18px;height:18px;fill:none;stroke-width:2;stroke-linecap:round;stroke-linejoin:round}
.alert-banner.danger .ab-icon svg{stroke:var(--danger)}
.alert-banner.warning .ab-icon svg{stroke:var(--warn)}
.alert-banner.ok .ab-icon svg{stroke:var(--ok)}
.alert-banner.invalid .ab-icon svg{stroke:var(--purple)}
.ab-title{font-family:var(--display);font-size:14px;font-weight:700;margin-bottom:4px}
.alert-banner.danger .ab-title{color:var(--danger)}
.alert-banner.warning .ab-title{color:var(--warn)}
.alert-banner.ok .ab-title{color:var(--ok)}
.alert-banner.invalid .ab-title{color:var(--purple)}
.ab-desc{font-size:12px;color:var(--text2);line-height:1.7}

/* Layers */
.layers-row{display:grid;grid-template-columns:1fr 1fr 1fr;gap:10px}
.layer-block{
  border-radius:var(--r2);border:1px solid;padding:12px 14px;
  position:relative;overflow:hidden;
}
.layer-block::after{content:'';position:absolute;bottom:0;left:0;right:0;height:2px}
.layer-block.valid{background:var(--ok-bg);border-color:var(--ok-border)}
.layer-block.valid::after{background:var(--ok)}
.layer-block.invalid{background:var(--danger-bg);border-color:var(--danger-border)}
.layer-block.invalid::after{background:var(--danger)}
.layer-block.skipped{background:var(--bg3);border-color:var(--border)}
.layer-num{font-family:var(--mono);font-size:8px;font-weight:700;letter-spacing:.12em;
  text-transform:uppercase;opacity:.55;margin-bottom:4px}
.layer-nm{font-size:12px;font-weight:700;margin-bottom:4px}
.layer-block.valid .layer-nm{color:var(--ok)}
.layer-block.invalid .layer-nm{color:var(--danger)}
.layer-block.skipped .layer-nm{color:var(--text3)}
.layer-detail{font-size:10px;color:var(--text3)}

/* CNN grid */
.cnn-grid{display:grid;grid-template-columns:repeat(4,1fr);gap:10px}
.cnn-card{
  background:var(--bg3);border:1px solid var(--border);border-radius:var(--r2);
  padding:14px;transition:all .3s;
}
.cnn-card.winner{border-width:1.5px}
.cnn-card.danger{border-color:var(--danger);background:var(--danger-bg)}
.cnn-card.ok{border-color:var(--ok);background:var(--ok-bg)}
.cnn-card.warning{border-color:var(--warn);background:var(--warn-bg)}
.cnn-card.blue{border-color:var(--accent2);background:var(--accent-glow)}
.cnn-top{display:flex;align-items:center;justify-content:space-between;margin-bottom:10px}
.cnn-ico{width:28px;height:28px;border-radius:7px;display:flex;align-items:center;
  justify-content:center;background:var(--bg4);border:1px solid var(--border)}
.cnn-ico svg{width:14px;height:14px;fill:none;stroke-width:2;stroke-linecap:round;stroke-linejoin:round}
.cnn-pct{font-family:var(--mono);font-size:18px;font-weight:700}
.cnn-nm{font-size:11px;font-weight:600;color:var(--text2);margin-bottom:8px}
.cnn-bar{height:3px;background:var(--border);border-radius:2px;overflow:hidden}
.cnn-fill{height:100%;border-radius:2px;transition:width 1s cubic-bezier(.4,0,.2,1)}
.cnn-tag{margin-top:8px;font-family:var(--mono);font-size:8px;font-weight:700;letter-spacing:.08em;text-transform:uppercase}

/* Metrics */
.g2{display:grid;grid-template-columns:1fr 1fr;gap:12px}
.g3{display:grid;grid-template-columns:1fr 1fr 1fr;gap:12px}
.g4{display:grid;grid-template-columns:1fr 1fr 1fr 1fr;gap:10px}
.metric{
  background:var(--bg3);border:1px solid var(--border);border-radius:var(--r2);
  padding:16px;
}
.metric-lbl{font-family:var(--mono);font-size:8px;font-weight:700;letter-spacing:.14em;
  text-transform:uppercase;color:var(--text3);margin-bottom:6px}
.metric-val{font-family:var(--display);font-size:26px;font-weight:800;letter-spacing:-.5px;
  line-height:1;margin-bottom:8px}
.metric-track{height:4px;background:var(--border);border-radius:2px;overflow:hidden;margin-bottom:6px}
.metric-fill{height:100%;border-radius:2px;transition:width .8s ease}
.metric-footer{display:flex;justify-content:space-between;font-size:10px}
.kpi{
  background:var(--bg3);border:1px solid var(--border);border-radius:var(--r2);
  padding:16px;display:flex;flex-direction:column;gap:5px;
}
.kpi-lbl{font-family:var(--mono);font-size:8px;font-weight:700;letter-spacing:.14em;
  text-transform:uppercase;color:var(--text3)}
.kpi-val{font-family:var(--display);font-size:26px;font-weight:800;letter-spacing:-.5px;line-height:1.1}
.kpi-unit{font-size:12px;font-weight:400;color:var(--text3);margin-left:2px}
.kpi-desc{font-size:11px;color:var(--text3)}

/* JSON */
.json-wrap{
  background:var(--bg2);border:1px solid var(--border);border-radius:var(--r2);
  overflow:hidden;
}
.json-bar{
  padding:8px 16px;background:var(--bg3);border-bottom:1px solid var(--border);
  display:flex;align-items:center;justify-content:space-between;
}
.json-bar-title{font-family:var(--mono);font-size:9px;font-weight:700;letter-spacing:.1em;
  text-transform:uppercase;color:var(--text3)}
.json-copy{
  font-family:var(--mono);font-size:9px;font-weight:700;color:var(--accent);
  background:none;border:1px solid var(--border2);border-radius:4px;
  padding:3px 10px;cursor:pointer;transition:all .2s;
}
.json-copy:hover{border-color:var(--accent2);background:var(--accent-glow)}
.json-body{padding:14px 18px;font-family:var(--mono);font-size:10px;line-height:1.9;overflow-x:auto;max-height:300px;overflow-y:auto}
.json-body::-webkit-scrollbar{width:3px;height:3px}
.json-body::-webkit-scrollbar-thumb{background:var(--border2)}
.jk{color:var(--text3)}.jvs{color:var(--accent)}.jvn{color:var(--purple)}
.jvt{color:var(--ok)}.jvf{color:var(--danger)}.jvd{color:var(--danger)}.jvw{color:var(--warn)}.jvo{color:var(--ok)}

/* History */
.hist-wrap{display:flex;flex-direction:column;gap:8px;max-height:300px;overflow-y:auto;padding-right:4px}
.hist-wrap::-webkit-scrollbar{width:3px}
.hist-wrap::-webkit-scrollbar-thumb{background:var(--border2)}
.hist-item{
  display:flex;align-items:center;gap:12px;padding:10px 14px;
  background:var(--bg3);border:1px solid var(--border);border-radius:var(--r2);
}
.hist-dot{width:8px;height:8px;border-radius:50%;flex-shrink:0}
.hist-dot.danger{background:var(--danger);box-shadow:0 0 8px var(--danger)}
.hist-dot.warning{background:var(--warn);box-shadow:0 0 8px var(--warn)}
.hist-dot.ok{background:var(--ok);box-shadow:0 0 8px var(--ok)}
.hist-label{font-size:12px;font-weight:600;flex:1}
.hist-time{font-family:var(--mono);font-size:9px;color:var(--text3)}
.hist-conf{font-family:var(--mono);font-size:9px;color:var(--text3)}
.no-hist{font-family:var(--mono);font-size:11px;color:var(--text3);text-align:center;padding:20px;
  background:var(--bg3);border:1px solid var(--border);border-radius:var(--r2);}

/* Auth modal */
.modal-overlay{
  position:fixed;inset:0;z-index:500;
  background:rgba(8,11,16,.9);backdrop-filter:blur(8px);
  display:none;align-items:center;justify-content:center;
}
.modal-overlay.open{display:flex}
.modal{
  background:var(--bg2);border:1px solid var(--border2);border-radius:var(--r3);
  padding:32px;width:100%;max-width:380px;
  box-shadow:0 24px 64px rgba(0,0,0,.6),0 0 48px rgba(0,212,255,.05);
  animation:popIn .3s cubic-bezier(.2,1,.3,1);
}
@keyframes popIn{from{opacity:0;transform:scale(.93)}to{opacity:1;transform:scale(1)}}
.modal-title{font-family:var(--display);font-size:20px;font-weight:800;margin-bottom:4px}
.modal-sub{font-size:12px;color:var(--text3);margin-bottom:24px}
.modal-tabs{display:flex;gap:0;border:1px solid var(--border);border-radius:var(--r);overflow:hidden;margin-bottom:24px}
.modal-tab{
  flex:1;padding:9px;font-family:var(--mono);font-size:10px;font-weight:700;
  letter-spacing:.08em;text-transform:uppercase;cursor:pointer;text-align:center;
  background:var(--bg3);color:var(--text3);border:none;transition:all .2s;
}
.modal-tab.active{background:var(--accent);color:var(--bg)}
.modal-field{display:flex;flex-direction:column;gap:6px;margin-bottom:14px}
.modal-field label{font-family:var(--mono);font-size:9px;font-weight:700;letter-spacing:.1em;
  text-transform:uppercase;color:var(--text3)}
.modal-field input{
  background:var(--bg3);border:1px solid var(--border2);border-radius:var(--r);
  padding:10px 14px;color:var(--text);font-family:var(--body);font-size:13px;
  outline:none;transition:all .2s;
}
.modal-field input:focus{border-color:var(--accent2);box-shadow:0 0 0 3px rgba(0,212,255,.1)}
.modal-field input::placeholder{color:var(--text3)}
.btn-submit{
  width:100%;margin-top:8px;padding:12px;font-family:var(--mono);font-size:11px;font-weight:700;
  letter-spacing:.1em;text-transform:uppercase;background:var(--accent);color:var(--bg);
  border:none;border-radius:var(--r);cursor:pointer;box-shadow:0 4px 20px rgba(0,212,255,.3);
  transition:all .2s;
}
.btn-submit:hover{background:#00eeff;transform:translateY(-1px)}
.modal-err{
  margin-top:10px;padding:8px 12px;background:var(--danger-bg);border:1px solid var(--danger-border);
  border-radius:var(--r);font-size:11px;color:var(--danger);display:none;
}
.btn-close-modal{
  position:absolute;top:0;right:0;width:40px;height:40px;cursor:pointer;
  background:none;border:none;color:var(--text3);font-size:20px;
  display:flex;align-items:center;justify-content:center;border-radius:0 var(--r3) 0 var(--r2);
  transition:all .2s;
}
.btn-close-modal:hover{color:var(--text);background:var(--bg3)}

/* Loading overlay */
#overlay{
  position:fixed;inset:0;z-index:400;
  background:rgba(8,11,16,.85);backdrop-filter:blur(6px);
  display:none;align-items:center;justify-content:center;flex-direction:column;gap:16px;
}
#overlay.show{display:flex}
.loader{position:relative;width:56px;height:56px}
.loader-ring{
  position:absolute;inset:0;border-radius:50%;border:2px solid var(--border);
  border-top-color:var(--accent);animation:spin .75s linear infinite;
}
.loader-ring2{
  position:absolute;inset:8px;border-radius:50%;border:2px solid var(--border);
  border-bottom-color:var(--accent);opacity:.5;animation:spin 1.1s linear infinite reverse;
}
@keyframes spin{to{transform:rotate(360deg)}}
.loader-dot{position:absolute;inset:20px;border-radius:50%;background:var(--accent);opacity:.4;
  animation:pulse 1.5s ease-in-out infinite}
.load-lbl{font-family:var(--mono);font-size:11px;font-weight:700;color:var(--text3);letter-spacing:.1em}
</style>
</head>
<body>

<!-- Loading overlay -->
<div id="overlay">
  <div class="loader">
    <div class="loader-ring"></div>
    <div class="loader-ring2"></div>
    <div class="loader-dot"></div>
  </div>
  <div class="load-lbl" id="loadLbl">ANALYSE EN COURS…</div>
</div>

<!-- Auth modal -->
<div class="modal-overlay" id="authModal">
  <div class="modal" style="position:relative">
    <button class="btn-close-modal" onclick="closeModal()">×</button>
    <div class="modal-title">DrowsyGuard</div>
    <div class="modal-sub">Connectez-vous pour sauvegarder vos analyses</div>
    <div class="modal-tabs">
      <button class="modal-tab active" onclick="switchTab('login')">Connexion</button>
      <button class="modal-tab" onclick="switchTab('register')">Inscription</button>
    </div>
    <div id="loginForm">
      <div class="modal-field"><label>Email</label><input type="email" id="loginEmail" placeholder="vous@exemple.com"></div>
      <div class="modal-field"><label>Mot de passe</label><input type="password" id="loginPwd" placeholder="••••••••"></div>
      <button class="btn-submit" onclick="doLogin()">SE CONNECTER</button>
    </div>
    <div id="registerForm" style="display:none">
      <div class="modal-field"><label>Email</label><input type="email" id="regEmail" placeholder="vous@exemple.com"></div>
      <div class="modal-field"><label>Mot de passe</label><input type="password" id="regPwd" placeholder="8+ caractères"></div>
      <button class="btn-submit" onclick="doRegister()">CRÉER UN COMPTE</button>
    </div>
    <div class="modal-err" id="authErr"></div>
  </div>
</div>

<!-- Header -->
<header>
  <div class="logo">
    <div class="logo-mark">
      <svg viewBox="0 0 24 24"><path d="M2 12s3-7 10-7 10 7 10 7-3 7-10 7-10-7-10-7z"/><circle cx="12" cy="12" r="3"/></svg>
    </div>
    <div>
      <div class="logo-text">Drowsy<em>Guard</em></div>
      <div class="logo-sub">SYSTÈME DE DÉTECTION DE SOMNOLENCE</div>
    </div>
  </div>
  <div class="hdr-center">
    <span class="sys-tag" id="mlTag">MODE DÉMO</span>
    <div class="live-pill"><span class="live-dot"></span>SYSTÈME ACTIF</div>
  </div>
  <div class="hdr-right">
    <div id="userBadge">— CONNECTÉ</div>
    <button class="btn-auth" id="authBtn" onclick="openModal()">SE CONNECTER</button>
    <button class="btn-auth" id="logoutBtn" style="display:none;color:var(--text3)" onclick="doLogout()">DÉCONNEXION</button>
  </div>
</header>

<main>
<!-- LEFT -->
<div class="panel-left">
  <div class="panel-section">
    <div class="panel-label">Entrée image</div>
    <div class="dropzone" id="dz"
      onclick="document.getElementById('fi').click()"
      ondragover="onDrag(event,true)" ondragleave="onDrag(event,false)" ondrop="onDrop(event)">
      <div class="dz-icon-wrap">
        <svg viewBox="0 0 24 24"><path d="M21 15v4a2 2 0 01-2 2H5a2 2 0 01-2-2v-4"/><polyline points="17 8 12 3 7 8"/><line x1="12" y1="3" x2="12" y2="15"/></svg>
      </div>
      <div class="dz-title">Déposer une image</div>
      <div class="dz-hint">JPG · PNG · WEBP — caméra de tableau de bord</div>
      <button class="btn-file" onclick="event.stopPropagation();document.getElementById('fi').click()">
        <svg viewBox="0 0 24 24"><path d="M21 15v4a2 2 0 01-2 2H5a2 2 0 01-2-2v-4"/><polyline points="17 8 12 3 7 8"/><line x1="12" y1="3" x2="12" y2="15"/></svg>
        CHOISIR FICHIER
      </button>
      <input type="file" id="fi" accept="image/*" onchange="onFile(this.files[0])">
    </div>
    <button class="btn-cam" id="camBtn" onclick="toggleWebcam()">
      <svg viewBox="0 0 24 24"><path d="M23 7l-7 5 7 5V7z"/><rect x="1" y="5" width="15" height="14" rx="2" ry="2"/></svg>
      ACTIVER WEBCAM
    </button>
    <div class="err-box" id="errBox"></div>
    <div id="demoBadge">⚠ Mode démo actif — les résultats sont simulés</div>
  </div>

  <div class="preview-wrap" id="prevWrap">
    <img id="prevImg" alt="" style="display:none">
    <video id="prevVid" autoplay muted playsinline style="display:none"></video>
    <div class="prev-footer">
      <span class="prev-name" id="prevName">—</span>
      <span class="prev-status pending" id="prevStatus">EN ATTENTE</span>
    </div>
  </div>

  <div class="pipeline-section">
    <div class="panel-label">Pipeline 3 couches</div>
    <div class="pipe-list">
      <div class="pipe-row" id="pr1">
        <div class="pipe-badge" id="pb1">1</div>
        <div class="pipe-info">
          <div class="pipe-name">Contexte environnement</div>
          <div class="pipe-sub">YOLO / Heuristique · Véhicule</div>
        </div>
        <div class="pipe-chip" id="pc1"></div>
      </div>
      <div class="pipe-row" id="pr2">
        <div class="pipe-badge" id="pb2">2</div>
        <div class="pipe-info">
          <div class="pipe-name">Validation visage</div>
          <div class="pipe-sub">MediaPipe 468 landmarks</div>
        </div>
        <div class="pipe-chip" id="pc2"></div>
      </div>
      <div class="pipe-row" id="pr3">
        <div class="pipe-badge" id="pb3">3</div>
        <div class="pipe-info">
          <div class="pipe-name">CNN MobileNetV2</div>
          <div class="pipe-sub">Yeux + Bouche · 4 classes</div>
        </div>
        <div class="pipe-chip" id="pc3"></div>
      </div>
      <div class="pipe-row" id="pr4">
        <div class="pipe-badge" id="pb4">4</div>
        <div class="pipe-info">
          <div class="pipe-name">Filtre temporel</div>
          <div class="pipe-sub">15 frames · Ratio ≥ 65%</div>
        </div>
        <div class="pipe-chip" id="pc4"></div>
      </div>
    </div>

    <!-- Mini history -->
    <div style="margin-top:20px">
      <div class="panel-label">Historique session</div>
      <div class="hist-wrap" id="histWrap">
        <div class="no-hist" id="noHist">Aucune analyse</div>
      </div>
    </div>
  </div>
</div>

<!-- RIGHT -->
<div class="panel-right" id="panelRight">
  <div class="empty-state" id="emptyState">
    <div class="empty-grid">
      <div class="empty-cell"></div><div class="empty-cell"></div>
      <div class="empty-cell"></div><div class="empty-cell"></div>
      <div class="empty-cell"></div><div class="empty-cell"></div>
      <div class="empty-cell"></div><div class="empty-cell"></div>
      <div class="empty-cell"></div><div class="empty-cell"></div>
    </div>
    <div class="empty-h">Aucune analyse</div>
    <div class="empty-p">Uploadez une image ou activez la webcam pour démarrer l'analyse</div>
  </div>

  <div class="report" id="rpt">
    <div class="rpt-topbar">
      <div class="rpt-meta">
        <div class="rpt-id" id="rId">RAPPORT #0001</div>
        <div class="rpt-title" id="rTitle">—</div>
        <div class="rpt-time" id="rTime">—</div>
      </div>
      <div class="verdict" id="verdBox">
        <span class="verdict-lbl">Verdict</span>
        <span class="verdict-val" id="verdVal">—</span>
      </div>
    </div>

    <div class="rpt-body">
      <div class="alert-banner" id="alertBanner">
        <div class="ab-icon"><svg id="abIcon" viewBox="0 0 24 24"></svg></div>
        <div>
          <div class="ab-title" id="abTitle">—</div>
          <div class="ab-desc" id="abDesc">—</div>
        </div>
      </div>

      <div class="sec-lbl">Validation des 3 couches</div>
      <div class="layers-row" id="layersRow"></div>

      <div id="cnnSec">
        <div class="sec-lbl">Prédiction CNN — Distribution des classes</div>
        <div class="cnn-grid" id="cnnGrid"></div>
      </div>

      <div id="qualSec">
        <div class="sec-lbl">Métriques qualité — Face Validator</div>
        <div class="g2" id="qualGrid"></div>
      </div>

      <div class="sec-lbl">Performance</div>
      <div class="g3">
        <div class="kpi">
          <div class="kpi-lbl">Confiance CNN</div>
          <div><span class="kpi-val" id="kConf">—</span><span class="kpi-unit">%</span></div>
          <div class="kpi-desc" id="kConfDesc">—</div>
        </div>
        <div class="kpi">
          <div class="kpi-lbl">Latence totale</div>
          <div><span class="kpi-val" id="kLat">—</span><span class="kpi-unit">ms</span></div>
          <div class="kpi-desc" id="kLatDesc">—</div>
        </div>
        <div class="kpi">
          <div class="kpi-lbl">Ratio somnolence</div>
          <div><span class="kpi-val" id="kRatio">—</span><span class="kpi-unit">%</span></div>
          <div class="kpi-desc">15 dernières frames</div>
        </div>
      </div>

      <div class="sec-lbl">Données brutes — API</div>
      <div class="json-wrap">
        <div class="json-bar">
          <span class="json-bar-title">Réponse JSON</span>
          <button class="json-copy" onclick="copyJSON()">COPIER</button>
        </div>
        <div class="json-body" id="jsonBody"></div>
      </div>
    </div>
  </div>
</div>
</main>

<script>
// ── State ─────────────────────────────────────────────────────────────────────
let N=0, lastJSON=null, camStream=null, camInterval=null;
let userId=null, authToken=null;
const SUPABASE_URL='{{ SUPABASE_URL }}';
const SUPABASE_KEY='{{ SUPABASE_KEY }}';
const SUPABASE_ON={{ 'true' if SUPABASE_ENABLED else 'false' }};

// ── Init ──────────────────────────────────────────────────────────────────────
window.addEventListener('load',()=>{
  checkSession();
  fetch('/health').then(r=>r.json()).then(d=>{
    document.getElementById('mlTag').textContent=d.ml_enabled?'PIPELINE ML ACTIF':'MODE DÉMO';
    if(!d.ml_enabled) document.getElementById('demoBadge').style.display='block';
  }).catch(()=>{});
});

// ── Auth ──────────────────────────────────────────────────────────────────────
function openModal(){document.getElementById('authModal').classList.add('open')}
function closeModal(){document.getElementById('authModal').classList.remove('open')}
function switchTab(t){
  document.getElementById('loginForm').style.display=t==='login'?'block':'none';
  document.getElementById('registerForm').style.display=t==='register'?'block':'none';
  document.querySelectorAll('.modal-tab').forEach((el,i)=>el.classList.toggle('active',(t==='login'?i===0:i===1)));
  document.getElementById('authErr').style.display='none';
}
function authErr(msg){const e=document.getElementById('authErr');e.textContent=msg;e.style.display='block'}

async function doLogin(){
  if(!SUPABASE_ON){authErr('Supabase non configuré. Mode local.');return;}
  const email=document.getElementById('loginEmail').value;
  const pwd=document.getElementById('loginPwd').value;
  try{
    const r=await fetch(`${SUPABASE_URL}/auth/v1/token?grant_type=password`,{
      method:'POST',headers:{'Content-Type':'application/json','apikey':SUPABASE_KEY},
      body:JSON.stringify({email,password:pwd})
    });
    const d=await r.json();
    if(d.error)return authErr(d.error_description||d.error);
    setUser(d.user?.id,d.access_token,email);closeModal();
  }catch(e){authErr('Erreur réseau')}
}
async function doRegister(){
  if(!SUPABASE_ON){authErr('Supabase non configuré.');return;}
  const email=document.getElementById('regEmail').value;
  const pwd=document.getElementById('regPwd').value;
  try{
    const r=await fetch(`${SUPABASE_URL}/auth/v1/signup`,{
      method:'POST',headers:{'Content-Type':'application/json','apikey':SUPABASE_KEY},
      body:JSON.stringify({email,password:pwd})
    });
    const d=await r.json();
    if(d.error)return authErr(d.error_description||d.error);
    authErr('✓ Vérifiez votre email pour confirmer le compte.');
  }catch(e){authErr('Erreur réseau')}
}
function doLogout(){
  userId=null;authToken=null;
  localStorage.removeItem('dg_uid');localStorage.removeItem('dg_tok');
  document.getElementById('userBadge').style.display='none';
  document.getElementById('authBtn').style.display='flex';
  document.getElementById('logoutBtn').style.display='none';
}
function setUser(uid,tok,email){
  userId=uid;authToken=tok;
  localStorage.setItem('dg_uid',uid||'');localStorage.setItem('dg_tok',tok||'');
  document.getElementById('userBadge').textContent=(email||'').split('@')[0].toUpperCase()+' — CONNECTÉ';
  document.getElementById('userBadge').style.display='block';
  document.getElementById('authBtn').style.display='none';
  document.getElementById('logoutBtn').style.display='flex';
}
function checkSession(){
  const uid=localStorage.getItem('dg_uid');
  const tok=localStorage.getItem('dg_tok');
  if(uid&&tok)setUser(uid,tok,uid.substring(0,8)+'…');
}

// ── Webcam ────────────────────────────────────────────────────────────────────
async function toggleWebcam(){
  if(camStream){
    camStream.getTracks().forEach(t=>t.stop());
    camStream=null;if(camInterval)clearInterval(camInterval);camInterval=null;
    document.getElementById('prevVid').style.display='none';
    document.getElementById('prevVid').srcObject=null;
    document.getElementById('camBtn').textContent='';
    document.getElementById('camBtn').innerHTML='<svg viewBox="0 0 24 24" style="width:14px;height:14px;stroke:currentColor;fill:none;stroke-width:1.8;stroke-linecap:round;stroke-linejoin:round"><path d="M23 7l-7 5 7 5V7z"/><rect x="1" y="5" width="15" height="14" rx="2" ry="2"/></svg> ACTIVER WEBCAM';
    document.getElementById('prevWrap').style.display='none';
    return;
  }
  try{
    camStream=await navigator.mediaDevices.getUserMedia({video:{width:640,height:480},audio:false});
    const vid=document.getElementById('prevVid');
    vid.srcObject=camStream;vid.style.display='block';
    document.getElementById('prevImg').style.display='none';
    document.getElementById('prevWrap').style.display='block';
    document.getElementById('prevName').textContent='Webcam live';
    document.getElementById('camBtn').innerHTML='<svg viewBox="0 0 24 24" style="width:14px;height:14px;stroke:currentColor;fill:none;stroke-width:1.8;stroke-linecap:round;stroke-linejoin:round"><line x1="1" y1="1" x2="23" y2="23"/><path d="M21 21H3a2 2 0 01-2-2V8m3-3h1l2-3h6l2 3h3a2 2 0 012 2v9.34"/><circle cx="12" cy="13" r="3"/></svg> ARRÊTER WEBCAM';
    // Capture frame every 3s
    camInterval=setInterval(()=>captureFrame(),3000);
  }catch(e){showErr('Webcam non accessible : '+e.message)}
}
function captureFrame(){
  const vid=document.getElementById('prevVid');
  const canvas=document.createElement('canvas');
  canvas.width=vid.videoWidth||640;canvas.height=vid.videoHeight||480;
  canvas.getContext('2d').drawImage(vid,0,0);
  sendBase64(canvas.toDataURL('image/jpeg',0.8),'webcam_frame');
}

// ── File drag/drop ────────────────────────────────────────────────────────────
function onDrag(e,on){e.preventDefault();document.getElementById('dz').classList.toggle('drag',on)}
function onDrop(e){e.preventDefault();onDrag(e,false);const f=e.dataTransfer.files[0];if(f?.type.startsWith('image/'))onFile(f)}
function showErr(msg){const b=document.getElementById('errBox');b.textContent='⚠ '+msg;b.style.display='block';setTimeout(()=>b.style.display='none',8000)}

function onFile(file){
  if(file.size>20*1024*1024){showErr('Image trop volumineuse (max 20 MB).');return;}
  const r=new FileReader();
  r.onload=e=>{
    if(camStream){camStream.getTracks().forEach(t=>t.stop());camStream=null;if(camInterval)clearInterval(camInterval)}
    document.getElementById('prevVid').style.display='none';
    const img=document.getElementById('prevImg');img.src=e.target.result;img.style.display='block';
    document.getElementById('prevWrap').style.display='block';
    document.getElementById('prevName').textContent=file.name;
    sendBase64(e.target.result,file.name);
  };
  r.readAsDataURL(file);
}

function setPipe(i,state,ms){
  const pr=document.getElementById('pr'+i);
  const pb=document.getElementById('pb'+i);
  const pc=document.getElementById('pc'+i);
  pr.className='pipe-row'+(state?' '+state:'');
  pb.textContent=state==='done'?'✓':state==='rejected'?'✗':i;
  if(ms!=null){pc.textContent=ms+'ms';pc.style.display='block'}else pc.style.display='none';
}

async function sendBase64(b64,fname){
  setStatus('running');
  document.getElementById('errBox').style.display='none';
  const ov=document.getElementById('overlay');
  const steps=['VÉRIFICATION CONTEXTE…','VALIDATION VISAGE…','INFÉRENCE CNN…','FILTRE TEMPOREL…'];
  ov.classList.add('show');[1,2,3,4].forEach(i=>setPipe(i,'',''));
  let si=0;document.getElementById('loadLbl').textContent=steps[0];setPipe(1,'active');
  const iv=setInterval(()=>{
    si++;document.getElementById('loadLbl').textContent=steps[Math.min(si,3)];
    if(si>0)setPipe(si,'done');if(si<4)setPipe(si+1,'active');if(si>=4)clearInterval(iv);
  },420);
  try{
    const body={image:b64};
    if(userId)body.user_id=userId;
    const resp=await fetch('/predict',{method:'POST',
      headers:{'Content-Type':'application/json'},body:JSON.stringify(body)});
    clearInterval(iv);ov.classList.remove('show');
    if(!resp.ok){showErr('Erreur serveur '+resp.status);setStatus('rejected');[1,2,3,4].forEach(i=>setPipe(i,'',''));return;}
    const d=await resp.json();
    if(!d.success){
      const reason=d.reject_reason||'';
      if(reason.startsWith('context:')){setPipe(1,'rejected');setPipe(2,'');setPipe(3,'');setPipe(4,'');}
      else if(reason.startsWith('face:')){setPipe(1,'done');setPipe(2,'rejected');setPipe(3,'');setPipe(4,'');}
      else[1,2,3,4].forEach(i=>setPipe(i,'',''));
      setStatus('rejected');renderRejected(d,fname);return;
    }
    [1,2,3,4].forEach(i=>setPipe(i,'done'));setPipe(3,'done',d.latency_ms);
    setStatus('done');renderSuccess(d,fname);addHistory(d);
  }catch(err){
    clearInterval(iv);ov.classList.remove('show');
    showErr('Erreur réseau : '+err.message);setStatus('pending');
    [1,2,3,4].forEach(i=>setPipe(i,'',''));
  }
}

function setStatus(s){
  const el=document.getElementById('prevStatus');
  el.className='prev-status '+s;
  el.textContent={pending:'EN ATTENTE',running:'EN COURS…',done:'ANALYSÉ',rejected:'REJETÉ'}[s]||s;
}

// ── History ───────────────────────────────────────────────────────────────────
function addHistory(d){
  const hw=document.getElementById('histWrap');
  document.getElementById('noHist').style.display='none';
  const al=d.alert_level||'ok';
  const now=new Date();
  const label={danger:'Somnolence',warning:'Fatigue',ok:'Alerte'}[al]||al;
  const el=document.createElement('div');el.className='hist-item';
  el.innerHTML=`<div class="hist-dot ${al}"></div>
    <div class="hist-label">${label} — ${Math.round((d.confidence||0)*100)}%</div>
    <div class="hist-time">${now.toLocaleTimeString('fr-FR',{hour:'2-digit',minute:'2-digit'})}</div>`;
  hw.insertBefore(el,hw.firstChild);
  if(hw.children.length>12)hw.removeChild(hw.lastChild);
}

// ── CONFIGS ───────────────────────────────────────────────────────────────────
const ALERTS={
  danger:{title:'Alerte critique — Somnolence détectée',
    desc:'Les yeux du conducteur sont fermés. Risque immédiat. Déclenchez l\'alarme sonore.',
    svg:'<path d="M10.29 3.86L1.82 18a2 2 0 001.71 3h16.94a2 2 0 001.71-3L13.71 3.86a2 2 0 00-3.42 0z"/><line x1="12" y1="9" x2="12" y2="13"/><line x1="12" y1="17" x2="12.01" y2="17"/>'},
  warning:{title:'Avertissement — Signe de fatigue',
    desc:'Bâillement détecté. Fatigue en début. Recommandez une pause sous 20 minutes.',
    svg:'<circle cx="12" cy="12" r="10"/><line x1="12" y1="8" x2="12" y2="12"/><line x1="12" y1="16" x2="12.01" y2="16"/>'},
  ok:{title:'État normal — Conducteur alerte',
    desc:'Aucun signe de somnolence détecté. Yeux ouverts, pas de bâillement.',
    svg:'<path d="M22 11.08V12a10 10 0 11-5.93-9.14"/><polyline points="22 4 12 14.01 9 11.01"/>'},
  invalid:{title:'Image rejetée — Contexte invalide',
    desc:'',
    svg:'<circle cx="12" cy="12" r="10"/><line x1="15" y1="9" x2="9" y2="15"/><line x1="9" y1="9" x2="15" y2="15"/>'}
};
const CLASSES={
  Closed:{label:'Yeux fermés',color:'var(--danger)',accent:'danger',
    svg:'<path d="M17.94 17.94A10.07 10.07 0 0112 20c-7 0-11-8-11-8a18.45 18.45 0 015.06-5.94M9.9 4.24A9.12 9.12 0 0112 4c7 0 11 8 11 8a18.5 18.5 0 01-2.16 3.19m-6.72-1.07a3 3 0 11-4.24-4.24"/><line x1="1" y1="1" x2="23" y2="23"/>'},
  Open:{label:'Yeux ouverts',color:'var(--ok)',accent:'ok',
    svg:'<path d="M1 12s4-8 11-8 11 8 11 8-4 8-11 8-11-8-11-8z"/><circle cx="12" cy="12" r="3"/>'},
  yawn:{label:'Bâillement',color:'var(--warn)',accent:'warning',
    svg:'<path d="M8 12s1.5 3 4 3 4-3 4-3"/><path d="M12 2a10 10 0 100 20A10 10 0 0012 2z"/>'},
  no_yawn:{label:'Pas de bâillement',color:'var(--accent)',accent:'blue',
    svg:'<path d="M12 2a10 10 0 100 20A10 10 0 0012 2z"/><path d="M8 15s1.5-2 4-2 4 2 4 2"/>'}
};

// ── Render ────────────────────────────────────────────────────────────────────
function renderRejected(d,fname){
  N++;const now=new Date();
  document.getElementById('rId').textContent='RAPPORT #'+String(N).padStart(4,'0')+'  ·  '+fname;
  document.getElementById('rTitle').textContent='Image rejetée — Analyse impossible';
  document.getElementById('rTime').textContent='Généré le '+now.toLocaleString('fr-FR');
  const vb=document.getElementById('verdBox');vb.className='verdict invalid';
  document.getElementById('verdVal').textContent='REJET';
  const ab=ALERTS.invalid;
  document.getElementById('alertBanner').className='alert-banner invalid';
  document.getElementById('abIcon').innerHTML=ab.svg;
  document.getElementById('abTitle').textContent=ab.title;
  document.getElementById('abDesc').textContent=d.error||'Image non valide.';
  const reason=d.reject_reason||'';
  const ctx=d.context||{};const face=d.face||{};
  document.getElementById('layersRow').innerHTML=`
    <div class="layer-block ${reason.startsWith('context:')?'invalid':'valid'}">
      <div class="layer-num">COUCHE 1</div><div class="layer-nm">Contexte</div>
      <div class="layer-detail">${ctx.reason||'—'}</div>
    </div>
    <div class="layer-block ${reason.startsWith('face:')?'invalid':reason.startsWith('context:')?'skipped':'valid'}">
      <div class="layer-num">COUCHE 2</div><div class="layer-nm">Visage</div>
      <div class="layer-detail">${face.reject_reason||'—'}</div>
    </div>
    <div class="layer-block skipped">
      <div class="layer-num">COUCHE 3</div><div class="layer-nm">CNN</div>
      <div class="layer-detail">Non exécuté</div>
    </div>`;
  document.getElementById('cnnSec').style.display='none';
  document.getElementById('qualSec').style.display='none';
  document.getElementById('kConf').textContent='—';document.getElementById('kConf').removeAttribute('style');
  document.getElementById('kConfDesc').textContent='—';
  document.getElementById('kLat').textContent=d.latency_ms||'—';
  document.getElementById('kLat').removeAttribute('style');
  document.getElementById('kLatDesc').textContent='—';
  document.getElementById('kRatio').textContent='—';document.getElementById('kRatio').removeAttribute('style');
  lastJSON=d;renderJSON(d);showReport();
}

function renderSuccess(d,fname){
  N++;const now=new Date();const al=d.alert_level||'ok';
  document.getElementById('rId').textContent='RAPPORT #'+String(N).padStart(4,'0')+'  ·  '+fname;
  document.getElementById('rTitle').textContent=
    al==='danger'?'Somnolence détectée — Yeux fermés':
    al==='warning'?'Fatigue détectée — Bâillement':'Conducteur alerte — État normal';
  document.getElementById('rTime').textContent='Généré le '+now.toLocaleString('fr-FR');
  const vb=document.getElementById('verdBox');vb.className='verdict '+al;
  document.getElementById('verdVal').textContent={danger:'DANGER',warning:'ATTENTION',ok:'NORMAL'}[al]||al;
  const ac=ALERTS[al];
  document.getElementById('alertBanner').className='alert-banner '+al;
  document.getElementById('abIcon').innerHTML=ac.svg;
  document.getElementById('abTitle').textContent=ac.title;
  document.getElementById('abDesc').textContent=ac.desc;
  const ctx=d.context||{};const face=d.face||{};const eyes=d.eyes||{};const mouth=d.mouth||{};
  document.getElementById('layersRow').innerHTML=`
    <div class="layer-block valid">
      <div class="layer-num">COUCHE 1</div><div class="layer-nm">Contexte ✓</div>
      <div class="layer-detail">${ctx.reason||'ok'} · ${Math.round((ctx.confidence||0)*100)}%</div>
    </div>
    <div class="layer-block valid">
      <div class="layer-num">COUCHE 2</div><div class="layer-nm">Visage ✓</div>
      <div class="layer-detail">${face.landmarks_count||0} landmarks · flou ${face.blur_score||0}</div>
    </div>
    <div class="layer-block ${al==='ok'?'valid':'invalid'}">
      <div class="layer-num">COUCHE 3</div><div class="layer-nm">CNN · ${d.label||'—'}</div>
      <div class="layer-detail">Yeux: ${eyes.label||'—'} · Bouche: ${mouth.label||'—'}</div>
    </div>`;
  document.getElementById('cnnSec').style.display='block';
  const probs=d.probabilities||{};const cg=document.getElementById('cnnGrid');cg.innerHTML='';
  ['Closed','Open','yawn','no_yawn'].forEach(cls=>{
    const cfg=CLASSES[cls];const pct=Math.round((probs[cls]||0)*100);const isW=d.label===cls;
    cg.innerHTML+=`<div class="cnn-card${isW?' winner '+cfg.accent:''}">
      <div class="cnn-top">
        <div class="cnn-ico"><svg viewBox="0 0 24 24" style="stroke:${isW?cfg.color:'var(--text3)'}">${cfg.svg}</svg></div>
        <div class="cnn-pct" style="color:${isW?cfg.color:'var(--text3)'}">${pct}%</div>
      </div>
      <div class="cnn-nm" style="${isW?'color:'+cfg.color:''}">${cfg.label}</div>
      <div class="cnn-bar"><div class="cnn-fill" style="width:${pct}%;background:${isW?cfg.color:'var(--border2)'}"></div></div>
      ${isW?`<div class="cnn-tag" style="color:${cfg.color}">▲ CLASSE PRÉDITE</div>`:''}
    </div>`;
  });
  document.getElementById('qualSec').style.display='block';
  const eq=face.eye_quality||0;const mq=face.mouth_quality||0;const bs=face.blur_score||0;const br=face.brightness||0;
  const eyeC=eq>0.6?'var(--ok)':eq>0.3?'var(--warn)':'var(--danger)';
  const brC=br>30&&br<230?'var(--ok)':'var(--warn)';
  document.getElementById('qualGrid').innerHTML=`
    <div class="metric">
      <div class="metric-lbl">Qualité crop yeux</div>
      <div class="metric-val" style="color:${eyeC}">${Math.round(eq*100)}%</div>
      <div class="metric-track"><div class="metric-fill" style="width:${Math.round(eq*100)}%;background:${eyeC}"></div></div>
      <div class="metric-footer"><span style="color:${eyeC};font-weight:600">Laplacien : ${bs}</span><span style="color:var(--text3)">min 15.0</span></div>
    </div>
    <div class="metric">
      <div class="metric-lbl">Luminosité</div>
      <div class="metric-val" style="color:${brC}">${Math.round(br)}</div>
      <div class="metric-track"><div class="metric-fill" style="width:${Math.min(br/255*100,100).toFixed(0)}%;background:${brC}"></div></div>
      <div class="metric-footer"><span style="color:var(--text3)">Qualité bouche : ${Math.round(mq*100)}%</span><span style="color:var(--text3)">25–235</span></div>
    </div>`;
  const conf=Math.round((d.confidence||0)*100);const lat=d.latency_ms;const ratio=Math.round((d.temporal?.drowsy_ratio||0)*100);
  const kc=document.getElementById('kConf');kc.textContent=conf;kc.style.color=conf>=70?'var(--ok)':conf>=50?'var(--warn)':'var(--danger)';
  document.getElementById('kConfDesc').textContent=conf>=70?'Seuil validé (≥70%)':conf>=50?'Modéré':'Incertain';
  const kl=document.getElementById('kLat');kl.textContent=lat;kl.style.color=lat<500?'var(--ok)':lat<2000?'var(--warn)':'var(--danger)';
  document.getElementById('kLatDesc').textContent=lat<500?'Temps réel possible':lat<2000?'Acceptable':'Optimisation requise';
  const kr=document.getElementById('kRatio');kr.textContent=ratio;kr.style.color=ratio>=65?'var(--danger)':ratio>=30?'var(--warn)':'var(--ok)';
  lastJSON=d;renderJSON(d);showReport();
}

function renderJSON(d){
  const body=document.getElementById('jsonBody');
  const rows=[];
  const walk=(obj,pre='')=>{
    for(const[k,v]of Object.entries(obj)){
      if(k==='annotated_image')continue;
      if(v&&typeof v==='object'&&!Array.isArray(v)){walk(v,pre+k+'.');}
      else{
        let vs;
        if(typeof v==='boolean')vs=`<span class="${v?'jvt':'jvf'}">${v}</span>`;
        else if(typeof v==='number')vs=`<span class="jvn">${v}</span>`;
        else if(v==='danger')vs=`<span class="jvd">"${v}"</span>`;
        else if(v==='warning')vs=`<span class="jvw">"${v}"</span>`;
        else if(v==='ok')vs=`<span class="jvo">"${v}"</span>`;
        else vs=`<span class="jvs">"${v}"</span>`;
        rows.push(`<span class="jk">${pre+k}</span> <span style="color:var(--border2)">:</span> ${vs}`);
      }
    }
  };
  walk(d);body.innerHTML=rows.join('<br>');
}

function copyJSON(){
  if(!lastJSON)return;
  navigator.clipboard.writeText(JSON.stringify(lastJSON,null,2)).catch(()=>{});
  const btn=document.querySelector('.json-copy');
  btn.textContent='COPIÉ ✓';setTimeout(()=>btn.textContent='COPIER',2000);
}

function showReport(){
  document.getElementById('emptyState').style.display='none';
  const r=document.getElementById('rpt');r.style.display='flex';
  document.getElementById('panelRight').scrollTop=0;
}
</script>
</body>
</html>
"""

# Inject Supabase config into template
HTML_PAGE = HTML_PAGE \
    .replace("{{ SUPABASE_URL }}", SUPABASE_URL) \
    .replace("{{ SUPABASE_KEY }}", SUPABASE_ANON_KEY) \
    .replace("{{ 'true' if SUPABASE_ENABLED else 'false' }}", "true" if SUPABASE_ENABLED else "false")


@app.route("/")
def index():
    return render_template_string(HTML_PAGE)


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    print(f"\n[INFO] DrowsyGuard v3 sur http://localhost:{port}")
    print(f"[INFO] ML pipeline  : {'actif' if ML_ENABLED else 'mode démo'}")
    print(f"[INFO] Supabase     : {'connecté' if SUPABASE_ENABLED else 'désactivé (mode local)'}")
    app.run(host="0.0.0.0", port=port, debug=False)