"""Une banque de morceaux de pièces bonnes ; un défaut est un morceau qui ne ressemble à aucun d'eux.

Principe de PatchCore (Roth et al., CVPR 2022), réécrit ici avec ONNX Runtime pour que le modèle mesuré
soit exactement celui qui tourne dans le navigateur.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort

from .donnees import GRAND

MOYENNE = np.array([0.485, 0.456, 0.406], np.float32) * 255
ECART = np.array([0.229, 0.224, 0.225], np.float32) * 255


def preparer(image: np.ndarray, cote: int = GRAND) -> np.ndarray:
    """Normalisation ImageNet. En 256, chaque pixel est la moyenne d'un carré 2 x 2."""
    f = image.astype(np.float32)
    if cote != GRAND:
        pas = GRAND // cote
        f = f.reshape(cote, pas, cote, pas, 3).mean(axis=(1, 3))
    return ((f - MOYENNE) / ECART).transpose(2, 0, 1)


class Extracteur:
    """Réseau pré-entraîné, jamais ré-entraîné : une image -> 64 x 64 morceaux (32 x 32 en 256), chacun décrit par un vecteur de norme 1."""

    def __init__(self, chemin: Path, cote: int = GRAND, fils: int = 0):
        self.cote = cote
        options = ort.SessionOptions()
        options.intra_op_num_threads = fils
        self.session = ort.InferenceSession(str(chemin), options, providers=["CPUExecutionProvider"])

    def __call__(self, images: list[np.ndarray]) -> np.ndarray:
        entree = np.stack([preparer(i, self.cote) for i in images])
        return self.session.run(["morceaux"], {"image": entree})[0]


def choisir(morceaux: np.ndarray, taille: int, graine: int = 0) -> np.ndarray:
    """Coreset glouton : prend à chaque fois le morceau le plus mal représenté. Retourne les indices.

    Les distances se calculent sur une projection aléatoire de dimension 64 : même ordre, six fois plus vite.
    """
    if len(morceaux) <= taille:
        return np.arange(len(morceaux))
    hasard = np.random.default_rng(graine)
    projection = hasard.standard_normal((morceaux.shape[1], 64), dtype=np.float32) / 8
    p = morceaux @ projection
    carres = (p * p).sum(1)
    choisis = np.empty(taille, np.int64)
    choisis[0] = hasard.integers(len(p))
    plus_proche = np.full(len(p), np.inf, np.float32)
    for k in range(1, taille):
        c = choisis[k - 1]
        np.minimum(plus_proche, carres + carres[c] - 2 * (p @ p[c]), out=plus_proche)
        choisis[k] = plus_proche.argmax()
    return choisis


def separer(lot: list) -> tuple[list[np.ndarray], list[np.ndarray | None]]:
    """Une photo seule, ou (photo, grille des vrais morceaux) quand elle sort du simulateur."""
    return [x[0] if isinstance(x, tuple) else x for x in lot], [x[1] if isinstance(x, tuple) else None for x in lot]


@dataclass
class Inspecteur:
    banque: np.ndarray            # (n, d), chaque ligne de norme 1
    seuil: float = float("inf")

    @classmethod
    def apprendre(cls, extracteur: Extracteur, images, taille: int = 3000, reserve: int = 120_000, lot: int = 16, graine: int = 0):
        """images : itérable de pièces bonnes. On tire au sort `reserve` morceaux, puis le coreset en garde `taille`."""
        images = list(images)
        hasard = np.random.default_rng(graine)
        par_image = max(1, reserve // max(1, len(images)))
        gardes = []
        for i in range(0, len(images), lot):
            photos, vrais = separer([charge() if callable(charge) else charge for charge in images[i:i + lot]])
            for f, vrai in zip(extracteur(photos), vrais):
                f = f if vrai is None else f[vrai.ravel()]
                gardes.append(f[hasard.choice(len(f), min(len(f), par_image), replace=False)])
        morceaux = np.concatenate(gardes)
        return cls(morceaux[choisir(morceaux, taille, graine)])

    def carte(self, morceaux: np.ndarray) -> np.ndarray:
        """Distance de chaque morceau au plus proche morceau connu : (n, grille, grille)."""
        grille = round(morceaux.shape[1] ** 0.5)
        ressemblance = (morceaux.reshape(-1, morceaux.shape[-1]) @ self.banque.T).max(1)
        distance = np.sqrt(np.clip(2 - 2 * ressemblance, 0, None))
        return distance.reshape(-1, grille, grille)

    @staticmethod
    def note(cartes: np.ndarray) -> np.ndarray:
        """Note de la pièce : son morceau le plus étrange."""
        return cartes.reshape(len(cartes), -1).max(1)

    def regler(self, notes_bonnes: np.ndarray, rejets_acceptes: float = 0.05) -> float:
        """Seuil tel que `rejets_acceptes` des pièces bonnes mises de côté soient envoyées en contrôle humain."""
        self.seuil = float(np.quantile(notes_bonnes, 1 - rejets_acceptes, method="higher"))
        return self.seuil


def agrandir(carte: np.ndarray, cote: int = GRAND) -> np.ndarray:
    """Petite carte -> image lisse, pour l'affichage et la mesure au pixel."""
    return cv2.GaussianBlur(cv2.resize(carte, (cote, cote), interpolation=cv2.INTER_LINEAR), (0, 0), cote / 64)
