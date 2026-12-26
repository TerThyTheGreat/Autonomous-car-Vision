"""
Client de test : simule l'Arduino en envoyant des images JPEG au serveur.

Les images sont réduites et compressées comme le ferait la caméra 2 Mpx,
ce qui permet de tester la chaîne complète sans le matériel.

Installation :
    pip install opencv-python

Exemples :
    # une seule image
    python test_client_cv.py --image photo.jpg

    # plusieurs images, envoyées dans l'ordre
    python test_client_cv.py --image stop.jpg feu_rouge.jpg obstacle.jpg

    # toutes les images d'un dossier (ordre alphabétique)
    python test_client_cv.py --image images_test

    # un motif (utile aussi sous Windows, c'est le script qui le développe)
    python test_client_cv.py --image "images_test\\*.jpg"

    # repasser en boucle sur les images, 10 envois au maximum
    python test_client_cv.py --image images_test --loop --count 10

    # webcam
    python test_client_cv.py --webcam 0 --fps 2
"""

import argparse
import glob
import json
import os
import sys
import time
import urllib.error
import urllib.request
from collections import Counter

import cv2
import numpy as np

IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png", ".bmp")


def post_jpeg(url: str, data: bytes, timeout: float = 5.0) -> tuple:
    """Envoie un JPEG en POST. Retourne (code HTTP, texte de la réponse).

    Lève une OSError (URLError, délai dépassé...) si le serveur est injoignable.
    """
    request = urllib.request.Request(url, data=data, method="POST",
                                     headers={"Content-Type": "image/jpeg"})
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return response.status, response.read().decode("utf-8", errors="replace")
    except urllib.error.HTTPError as error:  # le serveur a répondu avec un code d'erreur
        return error.code, error.read().decode("utf-8", errors="replace")


def read_image(path: str):
    """Lit une image (fonctionne aussi avec des accents dans le chemin, sous Windows)."""
    try:
        data = np.fromfile(path, dtype=np.uint8)
    except OSError:
        return None
    if data.size == 0:
        return None
    return cv2.imdecode(data, cv2.IMREAD_COLOR)


def collect_image_paths(inputs: list) -> list:
    """Transforme fichiers, dossiers et motifs (*.jpg) en une liste de chemins."""
    paths = []
    for item in inputs:
        if os.path.isdir(item):
            for name in sorted(os.listdir(item)):
                if name.lower().endswith(IMAGE_EXTENSIONS):
                    paths.append(os.path.join(item, name))
        else:
            matches = sorted(glob.glob(item))
            paths.extend(matches if matches else [item])
    return paths


def load_images(paths: list) -> list:
    """Charge les images en mémoire ; ignore celles qui ne sont pas lisibles."""
    images = []
    for path in paths:
        frame = read_image(path)
        if frame is None:
            print(f"Image illisible, ignorée : {path}")
            continue
        images.append((os.path.basename(path), frame))
    return images


def frames_from_images(images: list, loop: bool):
    """Parcourt la liste d'images une fois, ou en boucle avec --loop."""
    while True:
        for name, frame in images:
            yield name, frame
        if not loop:
            return


def frames_from_webcam(capture):
    while True:
        ok, frame = capture.read()
        if not ok:
            print("Lecture webcam impossible, arrêt.")
            return
        yield "webcam", frame


def main() -> None:
    parser = argparse.ArgumentParser(description="Simulateur d'envoi d'images vers le serveur")
    parser.add_argument("--url", default="http://127.0.0.1:8000/frame",
                        help="adresse de la route /frame du serveur")
    parser.add_argument("--image", nargs="+",
                        help="une ou plusieurs images, un dossier, ou un motif comme *.jpg")
    parser.add_argument("--webcam", type=int, help="indice de la webcam (0 = première)")
    parser.add_argument("--loop", action="store_true",
                        help="repasser en boucle sur les images au lieu de s'arrêter à la fin")
    parser.add_argument("--width", type=int, default=320)
    parser.add_argument("--height", type=int, default=240)
    parser.add_argument("--quality", type=int, default=40, help="qualité JPEG de 1 à 100")
    parser.add_argument("--fps", type=float, default=2.0, help="images envoyées par seconde")
    parser.add_argument("--count", type=int, default=0,
                        help="nombre maximal d'envois (0 = pas de limite)")
    args = parser.parse_args()

    if args.image is None and args.webcam is None:
        sys.exit("Indique --image <fichier(s) ou dossier> ou --webcam <indice>")
    if args.image is not None and args.webcam is not None:
        sys.exit("Choisis soit --image, soit --webcam, pas les deux")

    capture = None
    if args.webcam is not None:
        capture = cv2.VideoCapture(args.webcam)
        if not capture.isOpened():
            sys.exit(f"Impossible d'ouvrir la webcam {args.webcam}")
        source = frames_from_webcam(capture)
    else:
        images = load_images(collect_image_paths(args.image))
        if not images:
            sys.exit("Aucune image lisible trouvée.")
        print(f"{len(images)} image(s) chargée(s)" + (" (mode boucle)" if args.loop else ""))
        source = frames_from_images(images, args.loop)

    period = 1.0 / args.fps
    sent = 0
    actions = Counter()
    try:
        for name, frame in source:
            if args.count and sent >= args.count:
                break
            t0 = time.perf_counter()

            small = cv2.resize(frame, (args.width, args.height))
            ok, buf = cv2.imencode(".jpg", small, [cv2.IMWRITE_JPEG_QUALITY, args.quality])
            if not ok:
                print(f"Encodage JPEG impossible, image ignorée : {name}")
                continue
            jpeg = buf.tobytes()

            try:
                status, text = post_jpeg(args.url, jpeg)
                round_trip_ms = (time.perf_counter() - t0) * 1000
                print(f"[{sent + 1}] {name} | {len(jpeg)} octets | HTTP {status} | "
                      f"{round_trip_ms:.0f} ms aller-retour | {text[:200]}")
                if status == 200:
                    try:
                        actions[json.loads(text).get("action", "?")] += 1
                    except (ValueError, AttributeError):
                        pass
            except OSError as error:
                print(f"[{sent + 1}] {name} | Erreur réseau : {error}")

            sent += 1
            time.sleep(max(0.0, period - (time.perf_counter() - t0)))
    except KeyboardInterrupt:
        print("\nArrêt demandé.")
    finally:
        if capture is not None:
            capture.release()
        if sent:
            resume = ", ".join(f"{action}={n}" for action, n in sorted(actions.items()))
            print(f"\n{sent} image(s) envoyée(s)" + (f" | décisions : {resume}" if resume else ""))


if __name__ == "__main__":
    main()
