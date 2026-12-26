"""
Serveur de reconnaissance d'images pour la voiture autonome (projet IoT)

Rôle
----------------------------------------
- Reçoit des images JPEG envoyées par l'Arduino (POST /frame).
- Détecte les objets avec un modèle YOLO, exécuté par OpenCV (module cv2.dnn).
- Déduit une action simple : "go", "slow" ou "stop".
- Expose le flux annoté en MJPEG (GET /stream) pour l'IHM web.

- OpenCV lit un modèle au format ONNX. Il faut donc convertir le modèle .pt en .onnx
  UNE SEULE FOIS (cette commande utilise ultralytics, que tu as déjà installé) :

      yolo export model=yolov8n.pt format=onnx imgsz=320 opset=12

  Cela crée yolov8n.onnx à côté de yolov8n.pt. Pour ton propre modèle entraîné,
  même commande avec ton fichier (best.pt par exemple).
- Le serveur HTTP utilise la bibliothèque standard de Python (http.server).
- Un fichier ONNX ne contient pas les noms de classes (lisibles par OpenCV) :
  le serveur utilise les 80 classes COCO par défaut. Pour ton modèle, crée un fichier
  texte avec un nom de classe par ligne, dans l'ordre de ton data.yaml, et indique-le
  avec NAMES_PATH.

Installation
------------
    pip install opencv-python
(numpy est installé automatiquement avec opencv-python)

Lancement
---------
    python server_cv.py

Variables d'environnement utiles (toutes optionnelles)
------------------------------------------------------
    MODEL_PATH      modèle ONNX (défaut : yolov8n.onnx)
    NAMES_PATH      fichier texte des noms de classes (défaut : classes COCO)
    IMG_SIZE        taille d'entrée : DOIT être égale à imgsz utilisé à l'export (défaut : 320)
    CONF_THRESHOLD  seuil de confiance des détections (défaut : 0.40)
    NMS_THRESHOLD   seuil de suppression des doublons (défaut : 0.45)
    PORT            port du serveur (défaut : 8000)

Sous Windows (cmd) : set CONF_THRESHOLD=0.25 puis python server_cv.py

Compatibilité : modèles YOLOv8 / YOLO11 exportés en ONNX. Si OpenCV refuse de
charger le modèle, mets-le à jour : pip install -U opencv-python
"""

import json
import os
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Optional
from urllib.parse import parse_qs, urlparse

import cv2
import numpy as np

# --------------------------------------------------------------------------
# Configuration
# --------------------------------------------------------------------------
MODEL_PATH = os.getenv("MODEL_PATH", "yolov8n.onnx")
NAMES_PATH = os.getenv("NAMES_PATH", "")
IMG_SIZE = int(os.getenv("IMG_SIZE", "320"))
CONF_THRESHOLD = float(os.getenv("CONF_THRESHOLD", "0.40"))
NMS_THRESHOLD = float(os.getenv("NMS_THRESHOLD", "0.45"))
MAX_BODY_BYTES = 10 * 1024 * 1024  # une image JPEG de caméra est bien plus petite

COCO_NAMES = [
    "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck", "boat",
    "traffic light", "fire hydrant", "stop sign", "parking meter", "bench", "bird", "cat",
    "dog", "horse", "sheep", "cow", "elephant", "bear", "zebra", "giraffe", "backpack",
    "umbrella", "handbag", "tie", "suitcase", "frisbee", "skis", "snowboard", "sports ball",
    "kite", "baseball bat", "baseball glove", "skateboard", "surfboard", "tennis racket",
    "bottle", "wine glass", "cup", "fork", "knife", "spoon", "bowl", "banana", "apple",
    "sandwich", "orange", "broccoli", "carrot", "hot dog", "pizza", "donut", "cake", "chair",
    "couch", "potted plant", "bed", "dining table", "toilet", "tv", "laptop", "mouse",
    "remote", "keyboard", "cell phone", "microwave", "oven", "toaster", "sink",
    "refrigerator", "book", "clock", "vase", "scissors", "teddy bear", "hair drier",
    "toothbrush",
]

# Noms de classes (en minuscules) selon le modèle utilisé.
STOP_SIGN_LABELS = {"stop sign", "stop", "panneau_stop"}
TRAFFIC_LIGHT_LABELS = {"traffic light", "feu"}  # couleur déterminée par analyse HSV
# Pour un modèle entraîné avec une classe par couleur de feu :
COLOR_LABELS = {
    "feu_rouge": "rouge",
    "red_light": "rouge",
    "feu_orange": "orange",
    "orange_light": "orange",
    "feu_vert": "vert",
    "green_light": "vert",
}

# Seuils de décision, en proportion de la surface de l'image (0 à 1).
# La taille apparente d'un objet sert d'estimation de distance : à CALIBRER
# avec des mesures sur la vraie maquette et la vraie caméra.
STOP_SIGN_MIN_AREA = 0.05   # panneau stop assez grand => on s'arrête
LIGHT_MIN_AREA = 0.01       # feu assez grand pour être pris en compte
OBSTACLE_SLOW_AREA = 0.05   # obstacle devant => on ralentit
OBSTACLE_STOP_AREA = 0.15   # obstacle très proche => on s'arrête
CENTER_MIN, CENTER_MAX = 0.25, 0.75  # bande centrale = "devant la voiture"

# Analyse de couleur des feux (HSV OpenCV : H de 0 à 179)
MIN_LIT_PIXELS = 15

PRIORITY = {"go": 0, "slow": 1, "stop": 2}
OVERLAY_COLORS = {"go": (0, 200, 0), "slow": (0, 165, 255), "stop": (0, 0, 255)}

# --------------------------------------------------------------------------
# Modèle et état partagé
# --------------------------------------------------------------------------
net = None          # réseau OpenCV, chargé par load_model()
NAMES: list = []    # noms de classes, chargés par load_model()
infer_lock = threading.Lock()  # un réseau cv2.dnn ne doit pas être appelé en parallèle


class State:
    """Dernier résultat et dernière image annotée, partagés entre les requêtes."""

    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.jpeg: Optional[bytes] = None
        self.result: Optional[dict] = None
        self.frame_id = 0


state = State()


def load_names() -> list:
    if NAMES_PATH:
        with open(NAMES_PATH, encoding="utf-8") as file:
            return [line.strip() for line in file if line.strip()]
    return COCO_NAMES


def letterbox(frame: np.ndarray, size: int) -> tuple:
    """Met l'image au format carré du réseau sans la déformer (bandes grises autour)."""
    h, w = frame.shape[:2]
    scale = min(size / w, size / h)
    new_w, new_h = round(w * scale), round(h * scale)
    resized = cv2.resize(frame, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
    pad_x, pad_y = (size - new_w) // 2, (size - new_h) // 2
    canvas = np.full((size, size, 3), 114, dtype=np.uint8)
    canvas[pad_y:pad_y + new_h, pad_x:pad_x + new_w] = resized
    return canvas, scale, pad_x, pad_y


def run_network(canvas: np.ndarray) -> np.ndarray:
    blob = cv2.dnn.blobFromImage(canvas, 1 / 255.0, (IMG_SIZE, IMG_SIZE), swapRB=True, crop=False)
    with infer_lock:
        net.setInput(blob)
        return net.forward()


def to_predictions(output: np.ndarray) -> np.ndarray:
    """Met la sortie YOLOv8 sous la forme (nombre_de_boîtes, 4 + nombre_de_classes)."""
    preds = np.squeeze(output)
    if preds.ndim != 2:
        raise RuntimeError(f"Sortie du réseau inattendue (forme {output.shape})")
    if preds.shape[0] < preds.shape[1]:
        preds = preds.T
    return preds


def load_model() -> None:
    global net, NAMES
    if not os.path.isfile(MODEL_PATH):
        sys.exit(f"Modèle introuvable : {MODEL_PATH}\n"
                 "Exporte-le d'abord au format ONNX (une seule fois) :\n"
                 f"    yolo export model=yolov8n.pt format=onnx imgsz={IMG_SIZE} opset=12")
    NAMES = load_names()
    print(f"[serveur] Chargement du modèle : {MODEL_PATH}")
    net = cv2.dnn.readNetFromONNX(MODEL_PATH)
    net.setPreferableBackend(cv2.dnn.DNN_BACKEND_OPENCV)
    net.setPreferableTarget(cv2.dnn.DNN_TARGET_CPU)

    # Passe à vide : évite une première requête lente et vérifie la cohérence du modèle
    try:
        preds = to_predictions(run_network(np.zeros((IMG_SIZE, IMG_SIZE, 3), dtype=np.uint8)))
    except cv2.error as error:
        sys.exit(f"Le modèle ne s'exécute pas avec IMG_SIZE={IMG_SIZE} : {error}\n"
                 "IMG_SIZE doit être égal à imgsz utilisé lors de l'export ONNX.")
    n_classes = preds.shape[1] - 4
    if n_classes != len(NAMES):
        sys.exit(f"Le modèle a {n_classes} classes mais {len(NAMES)} noms sont définis.\n"
                 "Vérifie NAMES_PATH (un nom par ligne, dans l'ordre du data.yaml).")


# --------------------------------------------------------------------------
# Analyse d'image
# --------------------------------------------------------------------------
def detect(frame: np.ndarray) -> list:
    """Retourne une liste de (x1, y1, x2, y2, confiance, indice_de_classe) en pixels de l'image."""
    h, w = frame.shape[:2]
    canvas, scale, pad_x, pad_y = letterbox(frame, IMG_SIZE)
    preds = to_predictions(run_network(canvas))

    scores = preds[:, 4:]
    class_ids = scores.argmax(axis=1)
    confidences = scores[np.arange(len(scores)), class_ids]
    keep = confidences >= CONF_THRESHOLD
    preds, class_ids, confidences = preds[keep], class_ids[keep], confidences[keep]
    if len(preds) == 0:
        return []

    # Centre/largeur/hauteur dans le repère du réseau -> coins dans l'image d'origine
    cx, cy, bw, bh = preds[:, 0], preds[:, 1], preds[:, 2], preds[:, 3]
    x1 = (cx - bw / 2 - pad_x) / scale
    y1 = (cy - bh / 2 - pad_y) / scale
    x2 = (cx + bw / 2 - pad_x) / scale
    y2 = (cy + bh / 2 - pad_y) / scale

    results = []
    for cls in np.unique(class_ids):  # suppression des doublons, classe par classe
        idx = np.where(class_ids == cls)[0]
        boxes = [[int(x1[i]), int(y1[i]), int(x2[i] - x1[i]), int(y2[i] - y1[i])] for i in idx]
        kept = cv2.dnn.NMSBoxes(boxes, [float(confidences[i]) for i in idx],
                                CONF_THRESHOLD, NMS_THRESHOLD)
        for k in np.array(kept).flatten():
            i = idx[int(k)]
            results.append((int(max(0, min(w, x1[i]))), int(max(0, min(h, y1[i]))),
                            int(max(0, min(w, x2[i]))), int(max(0, min(h, y2[i]))),
                            float(confidences[i]), int(cls)))
    results.sort(key=lambda r: r[4], reverse=True)
    return results


def classify_light_color(crop_bgr: np.ndarray) -> str:
    """Estime la couleur d'un feu à partir de l'image recadrée sur le feu.

    Compte les pixels vifs et lumineux rouges, orange ou verts.
    Les seuils peuvent demander un réglage selon l'éclairage et les LED utilisées
    (une LED très lumineuse peut apparaître presque blanche au centre).
    """
    if crop_bgr.size == 0:
        return "inconnu"
    hsv = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2HSV)
    h, s, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    lit = (s > 100) & (v > 150)
    counts = {
        "rouge": int((lit & ((h <= 10) | (h >= 170))).sum()),
        "orange": int((lit & (h > 10) & (h <= 35)).sum()),
        "vert": int((lit & (h >= 40) & (h <= 90)).sum()),
    }
    color = max(counts, key=counts.get)
    return color if counts[color] >= MIN_LIT_PIXELS else "inconnu"


def decide(detections: list) -> tuple:
    """Transforme les détections en une action ("go", "slow", "stop") et une raison."""
    action, reason = "go", "voie libre"

    def escalate(new_action: str, new_reason: str) -> None:
        nonlocal action, reason
        if PRIORITY[new_action] > PRIORITY[action]:
            action, reason = new_action, new_reason

    for d in detections:
        label, area = d["label"], d["area_ratio"]
        if label in STOP_SIGN_LABELS:
            if area >= STOP_SIGN_MIN_AREA:
                escalate("stop", f"panneau stop proche ({area:.1%} de l'image)")
            else:
                escalate("slow", "panneau stop détecté au loin")
        elif "color" in d:  # c'est un feu
            if area >= LIGHT_MIN_AREA:
                if d["color"] == "rouge":
                    escalate("stop", "feu rouge")
                elif d["color"] == "orange":
                    escalate("slow", "feu orange")
        else:  # tout le reste est considéré comme un obstacle potentiel
            in_path = CENTER_MIN <= d["center_x"] <= CENTER_MAX
            if in_path and area >= OBSTACLE_STOP_AREA:
                escalate("stop", f"obstacle ({label}) très proche")
            elif in_path and area >= OBSTACLE_SLOW_AREA:
                escalate("slow", f"obstacle ({label}) devant")
    return action, reason


def annotate(frame: np.ndarray, detections: list, action: str) -> Optional[bytes]:
    """Dessine les boîtes et l'action sur l'image, puis la ré-encode en JPEG."""
    out = frame.copy()
    for d in detections:
        x1, y1, x2, y2 = d["box"]
        cv2.rectangle(out, (x1, y1), (x2, y2), (255, 255, 0), 2)
        text = f'{d["label"]} {d["conf"]:.2f}'
        if "color" in d:
            text += f' {d["color"]}'
        cv2.putText(out, text, (x1, max(12, y1 - 4)), cv2.FONT_HERSHEY_SIMPLEX,
                    0.45, (255, 255, 0), 1, cv2.LINE_AA)
    cv2.rectangle(out, (0, 0), (out.shape[1], 22), OVERLAY_COLORS[action], -1)
    cv2.putText(out, action.upper(), (6, 16), cv2.FONT_HERSHEY_SIMPLEX,
                0.6, (255, 255, 255), 2, cv2.LINE_AA)
    ok, buf = cv2.imencode(".jpg", out, [cv2.IMWRITE_JPEG_QUALITY, 80])
    return buf.tobytes() if ok else None


def analyze(frame: np.ndarray) -> dict:
    """Détection + décision sur une image, et mise à jour de l'état partagé."""
    h, w = frame.shape[:2]
    t0 = time.perf_counter()
    raw = detect(frame)
    inference_ms = (time.perf_counter() - t0) * 1000

    detections = []
    for x1, y1, x2, y2, conf, cls in raw:
        if x2 <= x1 or y2 <= y1:
            continue
        label = NAMES[cls].lower() if cls < len(NAMES) else f"classe_{cls}"
        det = {
            "label": label,
            "conf": round(conf, 2),
            "box": [x1, y1, x2, y2],
            "area_ratio": round((x2 - x1) * (y2 - y1) / (w * h), 3),
            "center_x": round((x1 + x2) / 2 / w, 2),
        }
        if label in TRAFFIC_LIGHT_LABELS:
            det["color"] = classify_light_color(frame[y1:y2, x1:x2])
        elif label in COLOR_LABELS:
            det["color"] = COLOR_LABELS[label]
        detections.append(det)

    action, reason = decide(detections)
    result = {
        "action": action,
        "reason": reason,
        "detections": detections,
        "frame_size": [w, h],
        "inference_ms": round(inference_ms, 1),
    }

    jpeg = annotate(frame, detections, action)
    with state.lock:
        state.jpeg = jpeg
        state.result = result
        state.frame_id += 1
    return result


# --------------------------------------------------------------------------
# Serveur HTTP (bibliothèque standard)
# --------------------------------------------------------------------------
class Handler(BaseHTTPRequestHandler):
    server_version = "VisionServeurCV/1.0"

    def log_message(self, format, *args):  # on garde la console propre
        pass

    # --- réponses -----------------------------------------------------------
    def _send(self, status: int, body: bytes, content_type: str) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Access-Control-Allow-Origin", "*")  # pour une IHM servie ailleurs
        self.end_headers()
        self.wfile.write(body)

    def _send_json(self, status: int, payload: dict) -> None:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self._send(status, body, "application/json; charset=utf-8")

    def _send_error_json(self, status: int, detail: str) -> None:
        self._send_json(status, {"detail": detail})

    # --- lecture du corps de la requête --------------------------------------
    def _read_body(self) -> bytes:
        """Lit le corps (avec Content-Length, ou en morceaux si l'Arduino envoie du "chunked")."""
        if self.headers.get("Transfer-Encoding", "").lower() == "chunked":
            body = b""
            while True:
                size = int(self.rfile.readline().strip().split(b";")[0], 16)
                if size == 0:
                    self.rfile.readline()
                    break
                body += self.rfile.read(size)
                self.rfile.readline()
                if len(body) > MAX_BODY_BYTES:
                    raise OverflowError
            return body
        length = int(self.headers.get("Content-Length", 0))
        if length > MAX_BODY_BYTES:
            raise OverflowError
        return self.rfile.read(length)

    # --- routes ---------------------------------------------------------------
    def do_POST(self) -> None:
        parsed = urlparse(self.path)
        if parsed.path != "/frame":
            self._send_error_json(404, "Route inconnue")
            return
        fmt = parse_qs(parsed.query).get("format", ["json"])[0]

        try:
            data = self._read_body()
        except OverflowError:
            self._send_error_json(413, "Image trop volumineuse")
            return
        except ValueError:
            self._send_error_json(400, "Requête mal formée")
            return
        if not data:
            self._send_error_json(400, "Corps de requête vide")
            return

        frame = cv2.imdecode(np.frombuffer(data, dtype=np.uint8), cv2.IMREAD_COLOR)
        if frame is None:
            self._send_error_json(400, "JPEG invalide ou tronqué")
            return

        try:
            result = analyze(frame)
        except Exception as error:  # on répond proprement plutôt que de couper la connexion
            print(f"[frame] ERREUR : {error}")
            self._send_error_json(500, f"Erreur d'analyse : {error}")
            return

        print(f"[frame] {result['action']:<5} | {result['reason']} | "
              f"{len(result['detections'])} objet(s) | {result['inference_ms']} ms")
        if fmt == "text":
            self._send(200, result["action"].encode("utf-8"), "text/plain; charset=utf-8")
        else:
            self._send_json(200, result)

    def do_GET(self) -> None:
        path = urlparse(self.path).path
        if path == "/health":
            self._send_json(200, {"status": "ok", "model": MODEL_PATH, "img_size": IMG_SIZE})
        elif path == "/status":
            with state.lock:
                result = state.result
            self._send_json(200, result or {"action": "go", "reason": "aucune image reçue"})
        elif path == "/latest.jpg":
            with state.lock:
                jpeg = state.jpeg
            if jpeg is None:
                self._send_error_json(404, "Aucune image reçue pour l'instant")
            else:
                self._send(200, jpeg, "image/jpeg")
        elif path == "/stream":
            self._stream()
        else:
            self._send_error_json(404, "Route inconnue")

    def _stream(self) -> None:
        """Flux MJPEG de l'image annotée. À afficher dans l'IHM avec <img src="/stream">."""
        self.send_response(200)
        self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Access-Control-Allow-Origin", "*")
        self.end_headers()
        last_id = -1
        try:
            while True:
                with state.lock:
                    jpeg, frame_id = state.jpeg, state.frame_id
                if jpeg is not None and frame_id != last_id:
                    last_id = frame_id
                    self.wfile.write(b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: "
                                     + str(len(jpeg)).encode() + b"\r\n\r\n" + jpeg + b"\r\n")
                else:
                    time.sleep(0.02)
        except OSError:
            pass  # le navigateur a fermé la page : fin normale du flux


def main() -> None:
    load_model()
    port = int(os.getenv("PORT", "8000"))
    httpd = ThreadingHTTPServer(("0.0.0.0", port), Handler)
    print(f"[serveur] En écoute sur http://0.0.0.0:{port}  (Ctrl+C pour arrêter)")
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("\n[serveur] Arrêt demandé.")
    finally:
        httpd.server_close()


if __name__ == "__main__":
    main()
