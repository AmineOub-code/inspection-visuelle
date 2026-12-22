"""Jeu VisA (Amazon, licence CC BY 4.0) : 12 objets, 9 621 images de pièces bonnes et 1 200 de pièces défectueuses.

Le découpage officiel « 1cls » est respecté : l'apprentissage ne contient que des pièces bonnes.
On en retire 20 % pour régler le seuil. Le jeu de test sert à comparer les versions, jamais à régler un seuil.
"""
from __future__ import annotations

import csv
import tarfile
import urllib.request
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

URL = "https://amazon-visual-anomaly.s3.us-west-2.amazonaws.com/VisA_20220922.tar"
OBJETS = ("candle", "capsules", "cashew", "chewinggum", "fryum", "macaroni1",
          "macaroni2", "pcb1", "pcb2", "pcb3", "pcb4", "pipe_fryum")
NOMS = {"candle": "Bougies", "capsules": "Gélules", "cashew": "Noix de cajou", "chewinggum": "Chewing-gum",
        "fryum": "Snack rond", "macaroni1": "Macaroni 1", "macaroni2": "Macaroni 2", "pcb1": "Carte électronique 1",
        "pcb2": "Carte électronique 2", "pcb3": "Carte électronique 3", "pcb4": "Carte électronique 4",
        "pipe_fryum": "Snack tube"}
ORDRE_DEMO = ("pcb4", "pcb1", "pcb2", "pcb3", "capsules", "candle", "cashew", "chewinggum", "pipe_fryum", "fryum", "macaroni1", "macaroni2")
GRAND = 512


@dataclass(frozen=True)
class Photo:
    chemin: Path
    bonne: bool
    masque: Path | None = None


def telecharger(dossier: Path, objet: str) -> Path:
    """Télécharge l'archive en continu et ne garde que l'objet demandé : 1,8 Go lus, 150 Mo écrits."""
    dossier.mkdir(parents=True, exist_ok=True)
    if (dossier / objet).exists() and (dossier / "split_csv" / "1cls.csv").exists():
        return dossier
    with urllib.request.urlopen(URL) as flux, tarfile.open(fileobj=flux, mode="r|*") as archive:
        for membre in archive:
            nom = membre.name.lstrip("./")
            if membre.isfile() and nom.startswith((f"{objet}/", "split_csv/", "LICENSE")):
                archive.extract(membre, dossier, filter="data")
    return dossier


def photos(dossier: Path, objet: str) -> tuple[list[Photo], list[Photo], list[Photo]]:
    """(apprentissage, réglage du seuil, test). Le réglage est pris une image sur cinq, dans l'ordre du fichier."""
    apprentissage, test = [], []
    with open(dossier / "split_csv" / "1cls.csv", encoding="utf-8") as f:
        for ligne in csv.DictReader(f):
            if ligne["object"] != objet:
                continue
            masque = dossier / ligne["mask"] if ligne["mask"] else None
            photo = Photo(dossier / ligne["image"], ligne["label"] == "normal", masque)
            (apprentissage if ligne["split"] == "train" else test).append(photo)
    if not all(p.bonne for p in apprentissage):
        raise ValueError("une pièce défectueuse s'est glissée dans l'apprentissage")
    reglage = apprentissage[::5]
    banque = [p for i, p in enumerate(apprentissage) if i % 5]
    return banque, reglage, test


def lire(chemin: Path) -> np.ndarray:
    """Image RVB 512 x 512. La démo du navigateur part exactement de cette version."""
    image = cv2.imread(str(chemin), cv2.IMREAD_COLOR)
    if image is None:
        raise FileNotFoundError(chemin)
    return cv2.cvtColor(cv2.resize(image, (GRAND, GRAND), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)


def lire_masque(chemin: Path) -> np.ndarray:
    masque = cv2.imread(str(chemin), cv2.IMREAD_GRAYSCALE)
    if masque is None:
        raise FileNotFoundError(chemin)
    return cv2.resize((masque > 0).astype(np.uint8), (GRAND, GRAND), interpolation=cv2.INTER_AREA) > 0


def varier(image: np.ndarray, lumiere: float = 1.0, angle: float = 0.0, flou: float = 0.0, decalage: int = 0) -> np.ndarray:
    """Ce qui bouge dans un atelier : un néon qui faiblit, une pièce posée de travers, un objectif sale.

    Tourner une photo oblige à inventer ses coins. On les remplit en miroir, et `vrais_morceaux` dit où ils sont.
    """
    h, l = image.shape[:2]
    sortie = image
    if angle or decalage:
        sortie = cv2.warpAffine(sortie, deplacement(h, l, angle, decalage), (l, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)
    if flou:
        sortie = cv2.GaussianBlur(sortie, (0, 0), flou)
    if lumiere != 1.0:
        sortie = cv2.convertScaleAbs(sortie, alpha=lumiere, beta=0)
    return sortie


def deplacement(h: int, l: int, angle: float, decalage: int) -> np.ndarray:
    m = cv2.getRotationMatrix2D((l / 2, h / 2), angle, 1.0)
    m[:, 2] += decalage
    return m


def vrais_morceaux(angle: float = 0.0, decalage: int = 0, grille: int = 64, marge: int = 2, **_) -> np.ndarray:
    """Morceaux qui ne contiennent que de vrais pixels, à `marge` morceaux au moins des pixels inventés : (grille, grille) de booléens.

    Sans ce tri, on mesurerait le simulateur et non l'inspection : la note d'une pièce est celle de son morceau
    le plus étrange, et un coin inventé suffit à la faire rejeter.
    """
    if not angle and not decalage:
        return np.ones((grille, grille), bool)
    vrai = cv2.warpAffine(np.ones((GRAND, GRAND), np.uint8), deplacement(GRAND, GRAND, angle, decalage), (GRAND, GRAND), flags=cv2.INTER_NEAREST)
    cote = GRAND // grille
    entiers = vrai.reshape(grille, cote, grille, cote).min(axis=(1, 3))
    return cv2.erode(entiers, np.ones((2 * marge + 1, 2 * marge + 1), np.uint8), borderValue=1) > 0
