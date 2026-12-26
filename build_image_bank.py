"""
Construction de la banque d'images pour evaluate_cv.py

Rôle
----
1. Télécharge des images publiques (Open Images V7, via la bibliothèque FiftyOne)
   pour les classes "Traffic light" et "Stop sign".
2. Les range dans l'organisation attendue par evaluate_cv.py :

       banque_images/
           stop_sign/       <- images où un panneau stop doit être détecté
           traffic_light/   <- images où un feu doit être détecté
           rien/            <- images où RIEN ne doit être détecté (à remplir toi-même)

3. Vérifie la banque : nombre d'images par dossier, images illisibles, noms de
   dossiers inattendus, dossier "rien" vide.

Les images téléchargées commencent par "oi_". Tes propres photos de la maquette
se rangent dans les mêmes dossiers, avec n'importe quel autre nom : le script ne les
touche jamais et ne les compte pas comme images téléchargées.

Installation
------------
    pip install fiftyone opencv-python
(opencv-python est facultatif : il sert seulement à vérifier que les images sont lisibles)

Exemples
--------
    # télécharge jusqu'à 30 images par classe, puis vérifie la banque
    python build_image_bank.py

    # 50 images par classe, en gardant seulement celles où l'objet est assez grand
    python build_image_bank.py --per-class 50 --min-area 0.02

    # plus d'images : on ajoute la partie "train" (très volumineuse : fichier
    # d'annotations énorme, à ne faire qu'en dernier recours)
    python build_image_bank.py --splits validation test train

    # vérifier la banque sans rien télécharger (aucun besoin de FiftyOne)
    python build_image_bank.py --check-only

    # étape suivante : l'évaluation
    python evaluate_cv.py banque_images --sizes 320x240 160x120 --qualities 40 15 --noise 15

Remarques
---------
- Relancer le script ne retélécharge pas ce qui est déjà rangé : il complète seulement
  jusqu'à --per-class images téléchargées par classe.
- Les parties d'Open Images sont essayées dans l'ordre de --splits, jusqu'à avoir assez
  d'images. "validation" est petite (quelques dizaines d'images par classe seulement),
  "test" est environ trois fois plus grande, "train" est immense.
- --min-area est la part minimale de l'image occupée par l'objet (0.01 = 1 %). Les photos
  de vraies routes montrent souvent des feux minuscules : un seuil plus élevé donne des
  images plus proches de ce que verra la caméra de la maquette.
- Open Images ne donne pas la couleur des feux : trie toi-même les images de feux rouges
  si tu veux tester ce cas (ou fais tes propres photos des LED de la maquette).
- Cite la source des images publiques dans ta présentation (voir SOURCES.txt).
"""

import argparse
import os
import shutil
import sys

try:  # facultatif : sert uniquement à vérifier que les images se lisent
    import cv2
    import numpy as np
except ImportError:
    cv2 = None
    np = None

IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png", ".bmp")
PUBLIC_PREFIX = "oi_"          # préfixe des images téléchargées
OVERSAMPLE = 5                 # on charge plus d'images que nécessaire, puis on filtre
NO_OBJECT_DIR = "rien"

# (nom de la classe dans Open Images, nom du dossier attendu par evaluate_cv.py)
CLASSES = [
    ("Traffic light", "traffic_light"),
    ("Stop sign", "stop_sign"),
]
EXPECTED_DIRS = {folder for _, folder in CLASSES} | {NO_OBJECT_DIR}

SOURCES_TEXT = """Images publiques de cette banque (fichiers dont le nom commence par "oi_") :
Open Images V7, https://storage.googleapis.com/openimages/web/index.html
Chargées avec FiftyOne (https://docs.voxel51.com).
Les images appartiennent à leurs auteurs et sont publiées sous les licences indiquées
par Open Images : vérifie-les et cite la source si tu les montres dans une présentation.
"""

NO_OBJECT_NOTE = """Place ici des images où le modèle ne doit RIEN détecter :
piste vide, pièce, décor sans personne, voiture ni panneau.
evaluate_cv.py compte toute détection dans ce dossier comme une fausse alarme.
"""


# --------------------------------------------------------------------------
# Outils
# --------------------------------------------------------------------------
def list_images(folder: str) -> list:
    if not os.path.isdir(folder):
        return []
    return sorted(name for name in os.listdir(folder)
                  if name.lower().endswith(IMAGE_EXTENSIONS))


def is_readable(path: str) -> bool:
    """True si l'image se lit (toujours True si OpenCV n'est pas installé)."""
    if cv2 is None:
        return True
    try:
        data = np.fromfile(path, dtype=np.uint8)
    except OSError:
        return False
    return data.size > 0 and cv2.imdecode(data, cv2.IMREAD_COLOR) is not None


# --------------------------------------------------------------------------
# Téléchargement
# --------------------------------------------------------------------------
def download_class(class_name: str, folder: str, per_class: int, splits: list,
                   min_area: float, seed: int) -> int:
    """Complète le dossier jusqu'à per_class images téléchargées. Retourne leur nombre."""
    import fiftyone as fo
    import fiftyone.zoo as foz

    os.makedirs(folder, exist_ok=True)
    total = sum(1 for name in list_images(folder) if name.startswith(PUBLIC_PREFIX))
    if total >= per_class:
        print(f"[{class_name}] déjà {total} image(s) téléchargée(s), rien à faire.")
        return total

    slug = os.path.basename(os.path.normpath(folder))
    wanted = class_name.lower()
    for split in splits:
        missing = per_class - total
        if missing <= 0:
            break
        print(f"[{class_name}] recherche de {missing} image(s) dans Open Images V7 ({split})...")
        max_samples = per_class * OVERSAMPLE
        # Nom propre à la classe : sinon FiftyOne recharge le jeu de données d'une
        # autre classe qui porte le même nom par défaut.
        dataset = foz.load_zoo_dataset(
            "open-images-v7",
            split=split,
            label_types=["detections"],
            classes=[class_name],
            max_samples=max_samples,
            shuffle=True,
            seed=seed,
            dataset_name=f"banque-{slug}-{split}-{seed}-{max_samples}",
        )

        # Nom du champ qui contient les boîtes (on ne le suppose pas)
        schema = dataset.get_field_schema(embedded_doc_type=fo.Detections)
        if not schema:
            raise RuntimeError("Aucun champ de détections trouvé dans le jeu de données.")
        field = next(iter(schema))

        added = 0
        for sample in dataset:
            if added >= missing:
                break
            detections = sample[field]
            if detections is None:
                continue
            # boîte normalisée [x, y, largeur, hauteur] : largeur * hauteur = part de l'image
            large_enough = [d for d in detections.detections
                            if d.label.lower() == wanted
                            and d.bounding_box[2] * d.bounding_box[3] >= min_area]
            if not large_enough:
                continue

            source = sample.filepath
            stem = getattr(sample, "open_images_id", None) or \
                os.path.splitext(os.path.basename(source))[0]
            stem = "".join(c if c.isalnum() or c in "-_" else "_" for c in str(stem))
            extension = os.path.splitext(source)[1].lower() or ".jpg"
            destination = os.path.join(folder, f"{PUBLIC_PREFIX}{stem}{extension}")
            if os.path.exists(destination):
                continue
            shutil.copy2(source, destination)
            added += 1
        total += added
        print(f"[{class_name}] {added} image(s) ajoutée(s) depuis '{split}' ({total}/{per_class}).")

    if total < per_class:
        print(f"[{class_name}] seulement {total}/{per_class} : baisse --min-area, "
              "ajoute une partie dans --splits, ou complète avec tes propres photos.")
    return total


# --------------------------------------------------------------------------
# Vérification
# --------------------------------------------------------------------------
def check_bank(out_dir: str, minimum: int) -> bool:
    """Affiche l'état de la banque. Retourne True s'il n'y a aucun avertissement."""
    if not os.path.isdir(out_dir):
        print(f"Dossier introuvable : {out_dir}")
        return False

    warnings = []
    print(f"\nBanque d'images : {out_dir}")
    print(f"{'dossier':<20}{'images':>8}{'téléchargées':>14}{'à toi':>8}")

    folders = [name for name in sorted(os.listdir(out_dir))
               if os.path.isdir(os.path.join(out_dir, name))]
    for name in folders:
        path = os.path.join(out_dir, name)
        images = list_images(path)
        public = sum(1 for image in images if image.startswith(PUBLIC_PREFIX))
        print(f"{name:<20}{len(images):>8}{public:>14}{len(images) - public:>8}")

        unreadable = [image for image in images if not is_readable(os.path.join(path, image))]
        if unreadable:
            warnings.append(f"{name} : {len(unreadable)} image(s) illisible(s), par exemple "
                            f"{unreadable[0]}")
        if name not in EXPECTED_DIRS:
            warnings.append(f"{name} : dossier inattendu. Son nom doit correspondre à une classe "
                            "du modèle (sinon utilise --alias dans evaluate_cv.py).")
        elif len(images) < minimum and name != NO_OBJECT_DIR:
            warnings.append(f"{name} : seulement {len(images)} image(s) (vise au moins {minimum}).")

    for expected in sorted(EXPECTED_DIRS):
        if expected not in folders:
            warnings.append(f"{expected} : dossier absent.")
    if NO_OBJECT_DIR in folders and not list_images(os.path.join(out_dir, NO_OBJECT_DIR)):
        warnings.append(f"{NO_OBJECT_DIR} : vide. Ajoute des images sans personne, voiture ni "
                        "panneau (piste vide, pièce...).")

    if warnings:
        print("\nÀ corriger ou à compléter :")
        for warning in warnings:
            print(f"  - {warning}")
    else:
        print("\nBanque prête.")
    return not warnings


# --------------------------------------------------------------------------
# Programme principal
# --------------------------------------------------------------------------
def main() -> None:
    parser = argparse.ArgumentParser(
        description="Télécharge et range une banque d'images pour evaluate_cv.py")
    parser.add_argument("--out", default="banque_images", help="dossier de la banque d'images")
    parser.add_argument("--per-class", type=int, default=30,
                        help="nombre d'images téléchargées par classe (défaut : 30)")
    parser.add_argument("--splits", nargs="+", default=["validation", "test"],
                        choices=["validation", "test", "train"],
                        help="parties d'Open Images essayées dans l'ordre "
                             "(défaut : validation test)")
    parser.add_argument("--min-area", type=float, default=0.01,
                        help="part minimale de l'image occupée par l'objet (défaut : 0.01 = 1 %%)")
    parser.add_argument("--seed", type=int, default=0, help="graine du tirage aléatoire")
    parser.add_argument("--check-only", action="store_true",
                        help="vérifie la banque sans rien télécharger")
    args = parser.parse_args()

    os.makedirs(args.out, exist_ok=True)

    if not args.check_only:
        try:
            import fiftyone  # noqa: F401
        except ImportError:
            sys.exit("FiftyOne n'est pas installé : pip install fiftyone\n"
                     "(ou utilise --check-only pour seulement vérifier la banque)")

        for class_name, folder in CLASSES:
            try:
                download_class(class_name, os.path.join(args.out, folder), args.per_class,
                               args.splits, args.min_area, args.seed)
            except Exception as error:  # réseau coupé, disque plein, version de FiftyOne...
                print(f"[{class_name}] échec du téléchargement : {error}")

        # Dossier des images sans objet, à remplir à la main
        no_object = os.path.join(args.out, NO_OBJECT_DIR)
        os.makedirs(no_object, exist_ok=True)
        note = os.path.join(no_object, "LISEZ_MOI.txt")
        if not os.path.exists(note):
            with open(note, "w", encoding="utf-8") as file:
                file.write(NO_OBJECT_NOTE)

        if any(name.startswith(PUBLIC_PREFIX)
               for _, folder in CLASSES
               for name in list_images(os.path.join(args.out, folder))):
            with open(os.path.join(args.out, "SOURCES.txt"), "w", encoding="utf-8") as file:
                file.write(SOURCES_TEXT)

    ok = check_bank(args.out, minimum=20)
    if ok:
        print(f"\nÉtape suivante : python evaluate_cv.py {args.out} "
              "--sizes 320x240 160x120 --qualities 40 15 --noise 15")


if __name__ == "__main__":
    main()