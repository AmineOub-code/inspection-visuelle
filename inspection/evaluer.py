"""Apprend et mesure un objet, puis prépare sa démo.

    python -m inspection.evaluer pcb1 --donnees donnees --modele modele/resnet18.onnx --sortie resultats

Mêmes photos pour toutes les versions : la version simple et la version « atelier » (avec variations simulées) en 512 pixels,
puis des comparaisons, avec le même réseau en 256 pixels et avec un réseau bien plus lourd en 256 et en 512.
"""
from __future__ import annotations

import argparse
import base64
import json
import time
from functools import partial
from pathlib import Path

import cv2
import numpy as np

from . import donnees as d
from .mesures import au_seuil, auroc, pointe_juste
from .modele import Extracteur, Inspecteur, agrandir, separer

ATELIER = {"lumière -20 %": {"lumiere": 0.8}, "lumière +20 %": {"lumiere": 1.2},
           "pièce tournée de 3°": {"angle": 3.0}, "pièce tournée de 8°": {"angle": 8.0}, "image un peu floue": {"flou": 1.5}}


def au_hasard(photo: d.Photo, graine: int) -> tuple[np.ndarray, np.ndarray]:
    """Variation tirée dans une plage plus étroite que celle du test : on ne révise pas avec les réponses."""
    h = np.random.default_rng(graine)
    v = {"lumiere": h.uniform(0.85, 1.15), "angle": h.uniform(-2, 2), "flou": float(h.choice([0.0, 0.8])), "decalage": int(h.integers(-6, 7))}
    return variee(photo, v)


def variee(photo: d.Photo, v: dict) -> tuple[np.ndarray, np.ndarray]:
    """La photo transformée et la grille de ses vrais morceaux : ceux que le simulateur a inventés ne comptent pas."""
    return d.varier(d.lire(photo.chemin), **v), d.vrais_morceaux(**v)


def cartes(extracteur, inspecteurs, charges, lot=4) -> list[np.ndarray]:
    """Une seule lecture de chaque photo pour tous les inspecteurs. Retourne une pile de cartes par inspecteur."""
    piles = [[] for _ in inspecteurs]
    for i in range(0, len(charges), lot):
        images, vrais = separer([c() for c in charges[i:i + lot]])
        morceaux = extracteur(images)
        for pile, insp in zip(piles, inspecteurs):
            c = insp.carte(morceaux)
            for k, vrai in enumerate(vrais):
                if vrai is not None:
                    c[k][~vrai] = 0
            pile.append(c)
    return [np.concatenate(p) for p in piles]


def apprendre(extracteur, banque, reglage, taille: int, atelier: bool) -> Inspecteur:
    simples = [partial(d.lire, p.chemin) for p in banque]
    variees = [partial(au_hasard, p, i) for i, p in enumerate(banque)] if atelier else []
    insp = Inspecteur.apprendre(extracteur, simples + variees, taille=taille, lot=4)
    temoins = [partial(d.lire, p.chemin) for p in reglage]
    temoins += [partial(au_hasard, p, 10_000 + i) for i, p in enumerate(reglage)] if atelier else []
    insp.regler(insp.note(cartes(extracteur, [insp], temoins)[0]))
    return insp


def mesurer(insp, c, test, masques) -> dict:
    defaut = np.array([not p.bonne for p in test])
    notes = insp.note(c)
    grandes = [agrandir(x) for x in c]
    pas = 4   # un pixel sur 16 suffit pour l'AUROC au pixel
    pixel = auroc(np.stack([g[::pas, ::pas] for g in grandes]), np.stack([m[::pas, ::pas] for m in masques]))
    detectes = [i for i in range(len(test)) if defaut[i] and notes[i] > insp.seuil and masques[i].any()]
    return {"auroc_image": auroc(notes, defaut), "auroc_pixel": pixel, "seuil": insp.seuil, **au_seuil(notes, defaut, insp.seuil),
            "defauts_detectes": len(detectes), "defauts_detectes_localises": sum(pointe_juste(grandes[i], masques[i]) for i in detectes),
            "banque": len(insp.banque)}


def chronometrer(extracteur, insp, test) -> float:
    images = [d.lire(p.chemin) for p in test[:15]]
    t = time.perf_counter()
    for image in images:
        insp.carte(extracteur([image]))
    return (time.perf_counter() - t) / len(images) * 1000


def choisir_photos(notes, defaut, graine=0):
    """Photos de la démo : tirées au sort, plus les pires erreurs. Aucune n'est choisie à la main."""
    h = np.random.default_rng(graine)
    bonnes, mauvaises = np.flatnonzero(~defaut), np.flatnonzero(defaut)
    pris = {int(i): "tirée au sort" for i in np.r_[h.choice(bonnes, 3, replace=False), h.choice(mauvaises, 7, replace=False)]}
    pris[int(bonnes[notes[bonnes].argmax()])] = "bonne pièce la plus suspecte"
    for i in mauvaises[np.argsort(notes[mauvaises])[:2]]:
        pris[int(i)] = "défaut le plus discret pour le modèle"
    return pris


def preparer_demo(objet, insp, c, test, dossier: Path):
    defaut, notes = np.array([not p.bonne for p in test]), insp.note(c)
    (dossier / "photos" / objet).mkdir(parents=True, exist_ok=True)
    (dossier / "banques").mkdir(parents=True, exist_ok=True)
    haut = float(np.quantile(c, 0.9999))
    liste = []
    for i, pourquoi in sorted(choisir_photos(notes, defaut).items(), key=lambda x: notes[x[0]]):
        nom = f"{'defaut' if defaut[i] else 'bonne'}_{i:03d}.webp"
        cv2.imwrite(str(dossier / "photos" / objet / nom), cv2.cvtColor(d.lire(test[i].chemin), cv2.COLOR_RGB2BGR), [cv2.IMWRITE_WEBP_QUALITY, 90])
        contours = []
        if test[i].masque:
            m = cv2.dilate(d.lire_masque(test[i].masque).astype(np.uint8), np.ones((9, 9), np.uint8))   # contour dessiné autour du défaut
            trouves, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_TC89_L1)
            contours = [k.reshape(-1, 2).tolist() for k in trouves if len(k) > 2]
        liste.append({"fichier": f"photos/{objet}/{nom}", "defaut": bool(defaut[i]), "note": round(float(notes[i]), 4), "pourquoi": pourquoi,
                      "carte": base64.b64encode(np.clip(c[i] / haut * 255, 0, 255).astype(np.uint8).tobytes()).decode(), "contours": contours})
    echelle = float(np.abs(insp.banque).max()) / 127
    (dossier / "banques" / f"{objet}.bin").write_bytes(np.round(insp.banque / echelle).astype(np.int8).tobytes())
    (dossier / f"{objet}.json").write_text(json.dumps({
        "objet": objet, "nom": d.NOMS[objet], "seuil": insp.seuil, "haut": haut, "echelle": echelle, "banque": list(insp.banque.shape), "grille": c.shape[1],
        "notes_bonnes": [round(float(x), 4) for x in notes[~defaut]], "notes_defauts": [round(float(x), 4) for x in notes[defaut]],
        "photos": liste}, ensure_ascii=False), encoding="utf-8")


def main():
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument("objet", choices=d.OBJETS)
    a.add_argument("--donnees", type=Path, default=Path("donnees"))
    a.add_argument("--modele", type=Path, default=Path("modele/resnet18.onnx"))
    a.add_argument("--grand-modele", type=Path)
    a.add_argument("--sortie", type=Path, default=Path("resultats"))
    a.add_argument("--demo", type=Path, default=Path("demo/donnees"))
    a.add_argument("--taille", type=int, default=3000, help="morceaux gardés dans la banque")
    a.add_argument("--photos", type=int, default=300, help="photos de pièces bonnes utilisées pour apprendre")
    o = a.parse_args()
    dossier = d.telecharger(o.donnees, o.objet)
    banque, reglage, test = d.photos(dossier, o.objet)
    hasard = np.random.default_rng(0)
    banque = [banque[i] for i in np.sort(hasard.permutation(len(banque))[:o.photos])]
    print(f"{o.objet} : {len(banque)} bonnes pour apprendre, {len(reglage)} pour le seuil, {len(test)} pour le test", flush=True)
    masques = [d.lire_masque(p.masque) if p.masque else np.zeros((d.GRAND, d.GRAND), bool) for p in test]
    defaut = np.array([not p.bonne for p in test])
    photos_test = [partial(d.lire, p.chemin) for p in test]
    ancien = o.sortie / f"{o.objet}.json"   # sans --grand-modele, on garde ses mesures précédentes au lieu de les perdre
    garde = {k: v for k, v in json.loads(ancien.read_text(encoding="utf-8")).items() if k.startswith("lourd")} if ancien.exists() else {}
    r = {**garde, "objet": o.objet, "nom": d.NOMS[o.objet], "images": {"apprentissage": len(banque), "reglage": len(reglage), "test": len(test)}}

    def noter(nom, bloc):
        r[nom] = bloc
        print(nom, json.dumps(bloc, ensure_ascii=False), flush=True)

    e = Extracteur(o.modele)
    versions = {"simple": apprendre(e, banque, reglage, o.taille, False), "atelier": apprendre(e, banque, reglage, o.taille, True)}
    propres = cartes(e, versions.values(), photos_test)
    blocs = {n: {**mesurer(insp, c, test, masques), "ms_par_image": chronometrer(e, insp, test), "atelier": {}} for (n, insp), c in zip(versions.items(), propres)}
    for nom, v in ATELIER.items():
        bouge = cartes(e, versions.values(), [partial(variee, p, v) for p in test])
        for (n, insp), c in zip(versions.items(), bouge):
            blocs[n]["atelier"][nom] = {"auroc_image": auroc(insp.note(c), defaut), **au_seuil(insp.note(c), defaut, insp.seuil)}
            if "angle" in v:   # témoin : la pièce droite, jugée sur les mêmes morceaux. L'écart vient alors de la rotation seule.
                droite = np.where(d.vrais_morceaux(**v), propres[list(versions).index(n)], 0)
                blocs[n]["atelier"][nom]["temoin"] = au_seuil(insp.note(droite), defaut, insp.seuil)
    for n, bloc in blocs.items():
        noter(n, bloc)
    preparer_demo(o.objet, versions["atelier"], propres[1], test, o.demo)

    for nom, chemin, cote in (("petit_256", o.modele, 256), ("lourd_256", o.grand_modele, 256), ("lourd_512", o.grand_modele, 512)):
        if chemin:
            x = Extracteur(chemin, cote=cote)
            insp = apprendre(x, banque, reglage, o.taille, False)
            noter(nom, {**mesurer(insp, cartes(x, [insp], photos_test)[0], test, masques), "ms_par_image": chronometrer(x, insp, test)})
    o.sortie.mkdir(parents=True, exist_ok=True)
    (o.sortie / f"{o.objet}.json").write_text(json.dumps(r, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
