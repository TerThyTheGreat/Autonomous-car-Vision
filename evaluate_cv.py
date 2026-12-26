"""
Évaluation du modèle sur une banque d'images dégradées.
Version OpenCV : plus besoin de la bibliothèque "requests" (on utilise urllib,
fournie avec Python). Fonctionne avec server_cv.py comme avec l'ancien server.py,
car les deux parlent le même protocole HTTP.

Principe
--------
1. Tu ranges tes images dans des sous-dossiers, un par classe attendue.
2. Le script réduit la qualité de chaque image (taille, compression JPEG,
   bruit éventuel) pour imiter la caméra de la voiture.
3. Il envoie chaque image au serveur (route /frame).
4. Il compare ce que le modèle a détecté avec ce qui était attendu, et affiche
   un taux de réussite par classe et par niveau de dégradation.

Organisation de la banque d'images
----------------------------------
    banque_images/
        stop_sign/        <- images où un panneau stop doit être détecté
            01.jpg
            02.jpg
        traffic_light/    <- images où un feu doit être détecté
            ...
        rien/             <- images où RIEN ne doit être détecté (fausses alarmes)
            ...

Le nom du sous-dossier doit correspondre au nom de la classe du modèle
(espaces, tirets et underscores sont équivalents : "stop sign" = "stop_sign").
Les dossiers "rien", "none", "background", "fond", "negatif" et "vide" désignent
les images sans objet attendu. Les images posées directement à la racine ne sont
pas étiquetées : on affiche seulement ce que le modèle y voit.

Si le nom d'un dossier diffère de la classe du modèle, utilise --alias :
    --alias stop=stop_sign feu=traffic_light

Installation
------------
    pip install opencv-python

Exemples (le serveur doit déjà tourner : python server_cv.py)
-------------------------------------------------------------
    python evaluate_cv.py banque_images
    python evaluate_cv.py banque_images --sizes 320x240 640x480 --qualities 60 30
    python evaluate_cv.py banque_images --noise 8 --save-annotated sorties
    python evaluate_cv.py banque_images --alias stop=stop_sign --quiet
"""

import argparse
import csv
import json
import os
import re
import sys
import urllib.error
import urllib.request
from collections import defaultdict

import cv2
import numpy as np

IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png", ".bmp")
NO_OBJECT = "__rien__"
NO_OBJECT_FOLDERS = {"rien", "none", "background", "fond", "negatif", "negative", "vide"}


# --------------------------------------------------------------------------
# Réseau (bibliothèque standard)
# --------------------------------------------------------------------------
def http_get(url: str, timeout: float = 10.0) -> bytes:
    """GET simple. Lève une OSError (dont HTTPError et URLError) en cas de problème."""
    with urllib.request.urlopen(url, timeout=timeout) as response:
        return response.read()


def http_post_jpeg(url: str, data: bytes, timeout: float = 30.0) -> tuple:
    """POST d'un JPEG. Retourne (code HTTP, corps de la réponse en texte)."""
    request = urllib.request.Request(url, data=data, method="POST",
                                     headers={"Content-Type": "image/jpeg"})
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return response.status, response.read().decode("utf-8", errors="replace")
    except urllib.error.HTTPError as error:
        return error.code, error.read().decode("utf-8", errors="replace")


# --------------------------------------------------------------------------
# Outils
# --------------------------------------------------------------------------
def normalize(text: str) -> str:
    """Minuscules, et espaces / tirets / underscores ramenés à un seul "_"."""
    return re.sub(r"[\s\-_]+", "_", text.strip().lower())


def display(expected) -> str:
    if expected is None:
        return "(sans étiquette)"
    if expected == NO_OBJECT:
        return "rien"
    return expected


def parse_size(text: str) -> tuple:
    try:
        width, height = text.lower().split("x")
        return int(width), int(height)
    except ValueError:
        raise argparse.ArgumentTypeError(f"Taille invalide : {text} (format attendu : 320x240)")


def parse_aliases(pairs) -> dict:
    aliases = {}
    for pair in pairs or []:
        if "=" not in pair:
            sys.exit(f"Alias invalide : {pair} (format attendu : dossier=classe)")
        key, value = pair.split("=", 1)
        aliases[normalize(key)] = normalize(value)
    return aliases


def read_image(path: str):
    """Lit une image (fonctionne aussi avec des accents dans le chemin, sous Windows)."""
    try:
        data = np.fromfile(path, dtype=np.uint8)
    except OSError:
        return None
    if data.size == 0:
        return None
    return cv2.imdecode(data, cv2.IMREAD_COLOR)


def collect_dataset(root: str, aliases: dict) -> list:
    """Retourne une liste de (chemin_image, classe_attendue)."""
    items = []
    for name in sorted(os.listdir(root)):
        full = os.path.join(root, name)
        if os.path.isdir(full):
            key = normalize(name)
            expected = NO_OBJECT if key in NO_OBJECT_FOLDERS else aliases.get(key, key)
            for image_name in sorted(os.listdir(full)):
                if image_name.lower().endswith(IMAGE_EXTENSIONS):
                    items.append((os.path.join(full, image_name), expected))
        elif name.lower().endswith(IMAGE_EXTENSIONS):
            items.append((full, None))
    return items


def profile_name(size: tuple, quality: int, noise: float) -> str:
    name = f"{size[0]}x{size[1]}_q{quality}"
    if noise > 0:
        name += f"_bruit{noise:g}"
    return name


# --------------------------------------------------------------------------
# Dégradation des images
# --------------------------------------------------------------------------
def crop_to_aspect(frame: np.ndarray, width: int, height: int) -> np.ndarray:
    """Recadre au centre au format de la caméra, pour ne pas déformer l'image."""
    frame_h, frame_w = frame.shape[:2]
    target = width / height
    if frame_w / frame_h > target:  # image trop large
        new_w = int(frame_h * target)
        x0 = (frame_w - new_w) // 2
        return frame[:, x0:x0 + new_w]
    new_h = int(frame_w / target)
    y0 = (frame_h - new_h) // 2
    return frame[y0:y0 + new_h, :]


def degrade(frame: np.ndarray, size: tuple, quality: int, noise: float,
            rng: np.random.Generator) -> bytes:
    """Recadre, réduit, ajoute du bruit puis compresse en JPEG."""
    width, height = size
    small = cv2.resize(crop_to_aspect(frame, width, height), (width, height),
                       interpolation=cv2.INTER_AREA)
    if noise > 0:
        noisy = small.astype(np.float32) + rng.normal(0, noise, small.shape)
        small = np.clip(noisy, 0, 255).astype(np.uint8)
    ok, buf = cv2.imencode(".jpg", small, [cv2.IMWRITE_JPEG_QUALITY, quality])
    if not ok:
        raise RuntimeError("Encodage JPEG impossible")
    return buf.tobytes()


def save_bytes(base_dir: str, pname: str, expected, image_path: str, data: bytes) -> None:
    folder = os.path.join(base_dir, pname, "" if expected is None else display(expected))
    os.makedirs(folder, exist_ok=True)
    stem = os.path.splitext(os.path.basename(image_path))[0]
    with open(os.path.join(folder, stem + ".jpg"), "wb") as file:
        file.write(data)


# --------------------------------------------------------------------------
# Évaluation
# --------------------------------------------------------------------------
def judge(expected, detected_labels: list):
    """True / False si la détection est conforme à l'attente, None si pas d'étiquette."""
    if expected is None:
        return None
    if expected == NO_OBJECT:
        return len(detected_labels) == 0
    return expected in detected_labels


def describe(detections: list) -> str:
    if not detections:
        return "rien"
    parts = []
    for det in detections:
        text = f'{det["label"]}({det["conf"]:.2f}'
        if "color" in det:
            text += f', {det["color"]}'
        parts.append(text + ")")
    return " + ".join(parts)


def verdict(expected, ok) -> str:
    if ok is None:
        return "--"
    if ok:
        return "OK"
    return "FAUSSE ALARME" if expected == NO_OBJECT else "RATE"


def print_summary(pname: str, records: list) -> tuple:
    """Affiche le résumé d'un profil. Retourne (réussies, total) sur les images étiquetées."""
    errors = sum(1 for r in records if r["error"])
    valid = [r for r in records if not r["error"]]
    by_class = defaultdict(list)
    for record in valid:
        by_class[record["expected"]].append(record)

    print(f"\nRésumé du profil {pname}")
    print(f"{'classe attendue':<24}{'images':>7}{'réussies':>10}{'taux':>7}{'autres détections':>20}")
    good_total = labeled_total = 0
    for expected in sorted(by_class, key=display):
        rows = by_class[expected]
        allowed = {expected} if expected not in (None, NO_OBJECT) else set()
        extra = sum(1 for r in rows if set(r["detected"]) - allowed)
        if expected is None:
            good_text, rate_text = "-", "-"
        else:
            good = sum(1 for r in rows if r["ok"])
            good_total += good
            labeled_total += len(rows)
            good_text, rate_text = str(good), f"{good / len(rows):.0%}"
        print(f"{display(expected):<24}{len(rows):>7}{good_text:>10}{rate_text:>7}{extra:>20}")

    if labeled_total:
        print(f"{'TOTAL étiqueté':<24}{labeled_total:>7}{good_total:>10}{good_total / labeled_total:>7.0%}")
    if errors:
        print(f"{errors} image(s) en erreur (non comptées)")

    failed = [r for r in valid if r["ok"] is False]
    if failed:
        print("Images en échec :")
        for record in failed[:15]:
            print(f"  - {record['image']} | attendu : {display(record['expected'])} "
                  f"| vu : {describe(record['detections'])}")
        if len(failed) > 15:
            print(f"  ... et {len(failed) - 15} autre(s) (voir le CSV)")
    return good_total, labeled_total


def write_csv(path: str, records: list) -> None:
    with open(path, "w", newline="", encoding="utf-8-sig") as file:
        writer = csv.writer(file, delimiter=";")
        writer.writerow(["profil", "image", "attendu", "detecte", "action", "resultat"])
        for r in records:
            writer.writerow([r["profile"], r["image"], display(r["expected"]),
                             "ERREUR" if r["error"] else describe(r["detections"]),
                             r["action"], "ERREUR" if r["error"] else verdict(r["expected"], r["ok"])])


# --------------------------------------------------------------------------
# Programme principal
# --------------------------------------------------------------------------
def main() -> None:
    parser = argparse.ArgumentParser(
        description="Dégrade une banque d'images, les envoie au serveur et évalue les détections")
    parser.add_argument("images", help="dossier de la banque d'images (sous-dossiers = classes)")
    parser.add_argument("--server", default="http://127.0.0.1:8000",
                        help="adresse de base du serveur (défaut : http://127.0.0.1:8000)")
    parser.add_argument("--sizes", nargs="+", type=parse_size, default=[(320, 240)],
                        help="tailles à tester, par exemple 320x240 640x480")
    parser.add_argument("--qualities", nargs="+", type=int, default=[40],
                        help="qualités JPEG à tester (1 à 100), par exemple 60 30")
    parser.add_argument("--noise", type=float, default=0.0,
                        help="écart-type du bruit gaussien ajouté (0 = aucun, essaie 5 à 15)")
    parser.add_argument("--alias", nargs="*",
                        help="correspondances dossier=classe, par exemple stop=stop_sign")
    parser.add_argument("--csv", default="resultats.csv", help="fichier CSV des résultats détaillés")
    parser.add_argument("--save-degraded", metavar="DOSSIER",
                        help="enregistre les images dégradées envoyées au serveur")
    parser.add_argument("--save-annotated", metavar="DOSSIER",
                        help="enregistre les images annotées par le serveur (ce que le modèle voit)")
    parser.add_argument("--quiet", action="store_true", help="n'affiche pas une ligne par image")
    args = parser.parse_args()

    if not os.path.isdir(args.images):
        sys.exit(f"Dossier introuvable : {args.images}")
    items = collect_dataset(args.images, parse_aliases(args.alias))
    if not items:
        sys.exit("Aucune image trouvée (formats : jpg, jpeg, png, bmp).")

    server = args.server.rstrip("/")
    try:
        http_get(f"{server}/health", timeout=3)
    except OSError as error:
        sys.exit(f"Serveur injoignable sur {server} ({error}).\n"
                 f"Lance-le d'abord : python server_cv.py")

    profiles = [(size, quality) for size in args.sizes for quality in args.qualities]
    print(f"{len(items)} image(s) x {len(profiles)} profil(s) de dégradation")

    rng = np.random.default_rng(0)  # bruit reproductible d'un lancement à l'autre
    all_records = []
    comparison = []

    for size, quality in profiles:
        pname = profile_name(size, quality, args.noise)
        print(f"\n=== Profil {pname} ===")
        records = []

        for path, expected in items:
            name = os.path.relpath(path, args.images)
            record = {"profile": pname, "image": name, "expected": expected, "detections": [],
                      "detected": [], "action": "", "ok": None, "error": False}

            frame = read_image(path)
            if frame is None:
                print(f"Image illisible, ignorée : {name}")
                continue

            try:
                jpeg = degrade(frame, size, quality, args.noise, rng)
                status, text = http_post_jpeg(f"{server}/frame", jpeg)
                if status != 200:
                    raise RuntimeError(f"HTTP {status} : {text[:150]}")
                result = json.loads(text)
            except (OSError, RuntimeError, ValueError) as error:
                record["error"] = True
                print(f"ERREUR  {name} : {error}")
                records.append(record)
                continue

            record["detections"] = result.get("detections", [])
            record["detected"] = [normalize(d["label"]) for d in record["detections"]]
            record["action"] = result.get("action", "")
            record["ok"] = judge(expected, record["detected"])
            records.append(record)

            if args.save_degraded:
                save_bytes(args.save_degraded, pname, expected, path, jpeg)
            if args.save_annotated:
                try:
                    annotated = http_get(f"{server}/latest.jpg")
                    save_bytes(args.save_annotated, pname, expected, path, annotated)
                except OSError as error:
                    print(f"Image annotée non récupérée pour {name} : {error}")

            if not args.quiet:
                print(f"{verdict(expected, record['ok']):<14}{name:<40} "
                      f"{describe(record['detections'])}  ->  {record['action']}")

        good, total = print_summary(pname, records)
        comparison.append((pname, good, total))
        all_records.extend(records)

    if len(profiles) > 1 and any(total for _, _, total in comparison):
        print("\nComparaison des profils (images étiquetées)")
        for pname, good, total in comparison:
            if total:
                print(f"  {pname:<24}{good:>4}/{total:<4} ({good / total:.0%})")

    write_csv(args.csv, all_records)
    print(f"\nRésultats détaillés enregistrés dans {args.csv}")


if __name__ == "__main__":
    main()
