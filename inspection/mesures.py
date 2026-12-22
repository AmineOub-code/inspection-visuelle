"""Mesures. Chacune répond à une question qu'un responsable qualité poserait."""
from __future__ import annotations

import numpy as np


def auroc(notes: np.ndarray, defaut: np.ndarray) -> float:
    """Probabilité qu'une pièce défectueuse ait une note plus haute qu'une pièce bonne (égalité = 1/2)."""
    notes, defaut = np.asarray(notes, np.float64).ravel(), np.asarray(defaut, bool).ravel()
    n1, n0 = int(defaut.sum()), int((~defaut).sum())
    if not n1 or not n0:
        return float("nan")
    _, inverse, combien = np.unique(notes, return_inverse=True, return_counts=True)
    rang = (np.cumsum(combien) - (combien - 1) / 2)[inverse]
    return float((rang[defaut].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def au_seuil(notes: np.ndarray, defaut: np.ndarray, seuil: float) -> dict:
    """Ce qui se passe sur la ligne : défauts qui partent chez le client, pièces bonnes renvoyées au contrôle."""
    notes, defaut = np.asarray(notes), np.asarray(defaut, bool)
    alerte = notes > seuil
    return {"defauts": int(defaut.sum()), "defauts_manques": int((defaut & ~alerte).sum()),
            "bonnes": int((~defaut).sum()), "bonnes_rejetees": int((~defaut & alerte).sum())}


def pointe_juste(carte: np.ndarray, masque: np.ndarray, marge: int = 8) -> bool:
    """Le point le plus chaud tombe-t-il sur le vrai défaut, à `marge` pixels près (sur 512) ?"""
    y, x = np.unravel_index(int(carte.argmax()), carte.shape)
    return bool(masque[max(0, y - marge): y + marge + 1, max(0, x - marge): x + marge + 1].any())
