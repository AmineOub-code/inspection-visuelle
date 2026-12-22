import numpy as np
import pytest

from inspection import donnees, mesures, modele


class FauxReseau:
    """Remplace le réseau : chaque morceau est décrit par la couleur moyenne et l'écart de son carré de 16 pixels."""

    def __call__(self, images):
        sortie = []
        for i in images:
            c = i.reshape(32, 16, 32, 16, 3).astype(np.float32)
            f = np.concatenate([c.mean((1, 3)), c.std((1, 3)), np.full((32, 32, 1), 40, np.float32)], -1).reshape(1024, 7)
            sortie.append(f / np.linalg.norm(f, axis=1, keepdims=True))
        return np.stack(sortie)


def piece(graine, raye=False):
    h = np.random.default_rng(graine)
    image = np.full((512, 512, 3), (60, 120, 80), np.uint8)
    image[128:384, 128:384] = (150, 150, 160)
    image = np.clip(image + h.normal(0, 3, image.shape), 0, 255).astype(np.uint8)
    if raye:
        image[200:216, 160:320] = (250, 240, 230)
    return image


def test_une_rayure_jamais_vue_est_trouvee_et_localisee():
    reseau = FauxReseau()
    insp = modele.Inspecteur.apprendre(reseau, [piece(i) for i in range(12)], taille=200)
    insp.regler(insp.note(insp.carte(reseau([piece(100 + i) for i in range(10)]))))
    bonnes = insp.carte(reseau([piece(200 + i) for i in range(5)]))
    rayee = insp.carte(reseau([piece(300, raye=True)]))
    assert insp.note(rayee)[0] > insp.seuil and insp.note(rayee)[0] > insp.note(bonnes).max()
    masque = np.zeros((512, 512), bool)
    masque[200:216, 160:320] = True
    assert mesures.pointe_juste(modele.agrandir(rayee[0]), masque)


def test_les_coins_inventes_par_le_simulateur_ne_comptent_pas():
    h = np.random.default_rng(1)
    image = h.integers(0, 255, (512, 512, 3), dtype=np.uint8)
    vrais = donnees.vrais_morceaux(angle=3)
    assert donnees.vrais_morceaux().all() and 0.85 < vrais.mean() < 0.95
    # noircir tout ce qui sort de la photo ne change aucun morceau gardé
    m = donnees.deplacement(512, 512, 3, 0)
    import cv2
    noire = cv2.warpAffine(image, m, (512, 512), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
    plein = np.kron(vrais, np.ones((8, 8), bool))
    assert np.abs(donnees.varier(image, angle=3)[plein].astype(int) - noire[plein]).max() <= 2   # arrondis d'OpenCV


def test_un_morceau_invente_n_entre_ni_dans_la_banque_ni_dans_la_note():
    from inspection.evaluer import cartes
    reseau, vrais = FauxReseau(), np.ones((32, 32), bool)
    vrais[:4] = False
    abimee = piece(1)
    abimee[:40] = (255, 0, 255)
    insp = modele.Inspecteur.apprendre(reseau, [(abimee, vrais)] + [piece(i) for i in range(2, 8)], taille=200)
    seule, triee = cartes(reseau, [insp], [lambda: abimee, lambda: (abimee, vrais)])[0]
    assert insp.note(np.stack([seule]))[0] > 0.3 and insp.note(np.stack([triee]))[0] < 0.1


def test_le_coreset_garde_le_morceau_rare():
    h = np.random.default_rng(0)
    f = h.normal(0, 0.01, (5000, 32)).astype(np.float32) + np.eye(32, dtype=np.float32)[0]
    f[1234] = np.eye(32, dtype=np.float32)[5]
    f /= np.linalg.norm(f, axis=1, keepdims=True)
    assert 1234 in modele.choisir(f, 20)


def test_le_seuil_respecte_le_taux_de_rejet_demande():
    insp = modele.Inspecteur(np.eye(4, dtype=np.float32))
    notes = np.linspace(0, 1, 101)
    insp.regler(notes, 0.05)
    assert (notes > insp.seuil).mean() <= 0.05


def test_auroc():
    assert mesures.auroc([1, 2, 3, 4], [0, 0, 1, 1]) == 1
    assert mesures.auroc([4, 3, 2, 1], [0, 0, 1, 1]) == 0
    assert mesures.auroc([1, 1, 1, 1], [0, 1, 0, 1]) == 0.5
    assert mesures.auroc([1, 2, 2, 3], [0, 0, 1, 1]) == pytest.approx(0.875)


def test_au_seuil_compte_les_deux_erreurs():
    r = mesures.au_seuil([0.1, 0.9, 0.2, 0.8], [0, 0, 1, 1], 0.5)
    assert r == {"defauts": 2, "defauts_manques": 1, "bonnes": 2, "bonnes_rejetees": 1}


def test_un_defaut_dans_l_apprentissage_est_refuse(tmp_path):
    (tmp_path / "split_csv").mkdir()
    entete = "object,split,label,image,mask\n"
    (tmp_path / "split_csv" / "1cls.csv").write_text(entete + "pcb1,train,anomaly,a.jpg,m.png\n")
    with pytest.raises(ValueError):
        donnees.photos(tmp_path, "pcb1")


def test_le_reglage_et_la_banque_sont_separes(tmp_path):
    (tmp_path / "split_csv").mkdir()
    lignes = [f"pcb1,train,normal,{i}.jpg," for i in range(50)] + ["pcb1,test,anomaly,d.jpg,m.png", "candle,train,normal,x.jpg,"]
    (tmp_path / "split_csv" / "1cls.csv").write_text("object,split,label,image,mask\n" + "\n".join(lignes))
    banque, reglage, test = donnees.photos(tmp_path, "pcb1")
    assert len(banque) == 40 and len(reglage) == 10 and len(test) == 1
    assert not {p.chemin for p in banque} & {p.chemin for p in reglage}


def test_preparer_garde_le_detail_en_512_et_moyenne_en_256():
    image = np.zeros((512, 512, 3), np.uint8)
    image[0, 0] = 255
    assert modele.preparer(image)[0, 0, 0] == pytest.approx((255 - modele.MOYENNE[0]) / modele.ECART[0], rel=1e-5)
    assert modele.preparer(image, 256)[0, 0, 0] == pytest.approx((255 / 4 - modele.MOYENNE[0]) / modele.ECART[0], rel=1e-5)


def test_les_photos_de_la_demo_montrent_les_erreurs():
    from inspection.evaluer import choisir_photos
    notes, defaut = np.linspace(0, 1, 60), np.arange(60) % 2 == 1
    pris = choisir_photos(notes, defaut)
    assert "bonne pièce la plus suspecte" in pris.values() and list(pris.values()).count("défaut le plus discret pour le modèle") == 2
    assert pris[58] == "bonne pièce la plus suspecte" and pris[1].startswith("défaut le plus discret")


def test_le_readme_porte_les_chiffres_mesures():
    from pathlib import Path

    from inspection.tableau import lire, resume, rotation, tableaux
    texte, r = Path("README.md").read_text(encoding="utf-8"), lire()
    assert all(t in texte for t in tableaux(r))
    s = resume(r)
    a = s["atelier"]
    vus = f"{a['defauts'] - a['defauts_manques']} défauts repérés sur {a['defauts']:,}".replace(",", " ")
    assert vus in texte and f"{a['bonnes_rejetees']} bonnes pièces rejetées sur {a['bonnes']}" in texte
    assert f"{a['defauts_detectes_localises']} fois sur {a['defauts_detectes']}" in texte
    flou = [f"{100 * v['atelier']['image un peu floue']['bonnes_rejetees'] / v['bonnes']:.0f} %" for v in (s["simple"], a)]
    assert f"rejeter {flou[0]} des bonnes pièces" in texte and f"on descend à {flou[1]}." in texte
    cartes, autres, apprises = rotation(r, "simple", True), rotation(r, "simple", False), rotation(r, "atelier", True)
    assert f"rejetées {cartes[0]} fois sur {cartes[1]}, les autres objets {autres[0]} fois sur {autres[1]}" in texte
    assert f"({apprises[0]} sur {apprises[1]})" in texte
    trois = s["simple"]["atelier"]["pièce tournée de 3°"]
    assert f"À 3°, la vraie valeur est {100 * trois['bonnes_rejetees'] / trois['bonnes']:.0f} %" in texte
    ratés = [round(100 * v["defauts_manques"] / v["defauts"]) for v in (a, s["simple"])]
    assert f"{ratés[0] - ratés[1]} points de défauts ratés en plus" in texte


def test_chaque_objet_a_ses_mesures_completes():
    """Un objet mesuré avec une ancienne version du simulateur fausserait les totaux sans que rien ne le signale."""
    from inspection.evaluer import ATELIER
    from inspection.tableau import lire
    r = lire()
    assert len(r) == 12
    for x in r:
        assert {"simple", "atelier", "petit_256", "lourd_256", "lourd_512"} <= set(x)
        for v in ("simple", "atelier"):
            assert set(x[v]["atelier"]) == set(ATELIER)
            assert all("temoin" in b for nom, b in x[v]["atelier"].items() if "tournée" in nom), x["objet"]


def test_la_demo_utilise_le_reseau_mesure():
    from pathlib import Path
    for nom in ("resnet18.onnx", "proximite.onnx"):
        assert Path("modele", nom).read_bytes() == Path("demo/modele", nom).read_bytes()
