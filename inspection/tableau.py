"""Résume resultats/*.json : tableau du README, résumé chiffré, liste des objets de la démo.

    python -m inspection.tableau
"""
from __future__ import annotations

import json
import re
from pathlib import Path

from .donnees import NOMS, OBJETS, ORDRE_DEMO


def lire(dossier=Path("resultats")) -> list[dict]:
    return [json.loads((dossier / f"{o}.json").read_text(encoding="utf-8")) for o in OBJETS if (dossier / f"{o}.json").exists()]


def somme(blocs: list[dict]) -> dict:
    s = {k: sum(b[k] for b in blocs) for k in ("defauts", "defauts_manques", "bonnes", "bonnes_rejetees")}
    s["auroc_image"] = sum(b["auroc_image"] for b in blocs) / len(blocs)
    return s


def resume(r: list[dict]) -> dict:
    sortie = {"objets": len(r), "images": {k: sum(x["images"][k] for x in r) for k in ("apprentissage", "reglage", "test")}}
    for v in ("simple", "atelier", "petit_256", "lourd_256", "lourd_512"):
        blocs = [x[v] for x in r if v in x]
        if not blocs:
            continue
        s = somme(blocs)
        s["auroc_pixel"] = sum(b["auroc_pixel"] for b in blocs) / len(blocs)
        s["defauts_detectes"] = sum(b["defauts_detectes"] for b in blocs)
        s["defauts_detectes_localises"] = sum(b["defauts_detectes_localises"] for b in blocs)
        s["ms_par_image"] = sorted(b["ms_par_image"] for b in blocs)[len(blocs) // 2]
        if "atelier" in blocs[0]:
            s["atelier"] = {nom: somme([b["atelier"][nom] for b in blocs]) for nom in blocs[0]["atelier"]}
        sortie[v] = s
    return sortie


def pc(a: float, b: float) -> str:
    return f"{100 * a / b:.0f} %"


def rotation(r: list[dict], version: str, cartes: bool, cas: str = "pièce tournée de 8°") -> tuple[int, int]:
    """(bonnes pièces rejetées, bonnes pièces) quand la pièce est tournée, pour les cartes électroniques ou pour le reste."""
    s = [x[version]["atelier"][cas] for x in r if x["objet"].startswith("pcb") == cartes]
    return sum(b["bonnes_rejetees"] for b in s), sum(b["bonnes"] for b in s)


def tableaux(r: list[dict]) -> tuple[str, str, str]:
    lignes = ["| Objet | Défauts vus | Bonnes pièces rejetées | Bien localisés | AUROC |", "|---|---:|---:|---:|---:|"]
    for x in sorted(r, key=lambda x: -x["atelier"]["auroc_image"]):
        a = x["atelier"]
        lignes.append(f"| {x['nom']} | {a['defauts'] - a['defauts_manques']} sur {a['defauts']} | {a['bonnes_rejetees']} sur {a['bonnes']} | "
                      f"{a['defauts_detectes_localises']} sur {a['defauts_detectes']} | {a['auroc_image']:.3f} |".replace("0.", "0,"))
    s = resume(r)
    atelier = ["| Ce qui change sur la ligne | Pièces bonnes seules | Avec variations simulées |", "|---|---:|---:|"]
    paires = [("rien", s["simple"], s["atelier"])] + [(n, s["simple"]["atelier"][n], s["atelier"]["atelier"][n]) for n in s["simple"]["atelier"]]
    for nom, a, b in paires:
        atelier.append(f"| {nom} | {pc(a['bonnes_rejetees'], a['bonnes'])} de bonnes rejetées, {pc(a['defauts_manques'], a['defauts'])} de défauts ratés | "
                       f"{pc(b['bonnes_rejetees'], b['bonnes'])} de bonnes rejetées, {pc(b['defauts_manques'], b['defauts'])} de défauts ratés |")
    choix = ["| Version (sans variations) | Défauts repérés | Bonnes pièces rejetées | Temps par photo |", "|---|---:|---:|---:|"]
    for v, nom in (("petit_256", "ResNet-18, photo en 256 pixels"), ("lourd_256", "WideResNet-50, photo en 256 pixels"),
                   ("lourd_512", "WideResNet-50, photo en 512 pixels"), ("simple", "**ResNet-18, photo en 512 pixels**")):
        if v in s:
            b = s[v]
            choix.append(f"| {nom} | {b['defauts'] - b['defauts_manques']} sur 1 200 | {b['bonnes_rejetees']} sur {b['bonnes']} | "
                         + f"{b['ms_par_image'] / 1000:.1f} s |".replace(".", ","))
    return "\n".join(lignes), "\n".join(atelier), "\n".join(choix)


def inserer(texte: str, nom: str, contenu: str) -> str:
    return re.sub(rf"(<!-- {nom} -->\n).*?(<!-- /{nom} -->)", lambda m: f"{m[1]}\n{contenu}\n\n{m[2]}", texte, flags=re.DOTALL)


if __name__ == "__main__":
    r = lire()
    for x in r:
        x["nom"] = NOMS[x["objet"]]
    if len(r) < len(OBJETS) or any("lourd_512" not in x for x in r):
        raise SystemExit("Il manque des mesures : les totaux du README porteraient sur moins de 12 objets. Rien n'a été modifié.")
    Path("resultats/resume.json").write_text(json.dumps(resume(r), ensure_ascii=False, indent=1), encoding="utf-8")
    presents = {x["objet"] for x in r}
    Path("demo/donnees/objets.json").write_text(json.dumps({"objets": [[o, NOMS[o]] for o in ORDRE_DEMO if o in presents], "resume": resume(r)}, ensure_ascii=False), encoding="utf-8")
    objets, atelier, choix = tableaux(r)
    if Path("README.md").exists():
        t = Path("README.md").read_text(encoding="utf-8")
        Path("README.md").write_text(inserer(inserer(inserer(t, "objets", objets), "atelier", atelier), "choix", choix), encoding="utf-8")
    print(objets, atelier, choix, json.dumps(resume(r), ensure_ascii=False, indent=1), sep="\n\n")
