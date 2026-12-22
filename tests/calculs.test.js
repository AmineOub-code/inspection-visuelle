const test = require("node:test"), assert = require("node:assert");
const fs = require("node:fs"), path = require("node:path");
const C = require("../demo/inspection.js");
const D = path.join(__dirname, "../demo/donnees");

test("préparer sépare les couleurs et normalise", () => {
  const f = C.preparer(new Uint8ClampedArray([255, 0, 0, 255, 0, 255, 0, 255]));
  assert.equal(f.length, 6);
  assert.ok(Math.abs(f[0] - (255 - 0.485 * 255) / (0.229 * 255)) < 1e-5);
  assert.ok(Math.abs(f[3] - (255 - 0.456 * 255) / (0.224 * 255)) < 1e-5);
});
test("erreurs et coût suivent le taux de défauts de l'usine, pas celui du jeu de test", () => {
  const bonnes = [0.1, 0.2, 0.3, 0.9], defauts = [0.2, 0.8];
  assert.deepEqual(C.erreurs(bonnes, defauts, 0.5), { rejetees: 1, manques: 1 });
  assert.ok(Math.abs(C.cout(bonnes, defauts, 0.5, { taux: 1, fuite: 200, controle: 2 }) - (1000 * (0.01 * (0.5 * 200 + 0.5 * 2) + 0.99 * 0.25 * 2))) < 1e-9);
  assert.ok(Math.abs(C.cout(bonnes, defauts, -1, { taux: 1, fuite: 200, controle: 2 }) - 2000) < 1e-9, "tout contrôler à 2 € coûte 2 000 € pour 1 000 pièces");
});
test("le seuil le moins cher est bien le minimum", () => {
  const bonnes = [1, 2, 3, 4], defauts = [3.5, 5, 6], h = { taux: 5, fuite: 100, controle: 1 };
  const s = C.meilleurSeuil(bonnes, defauts, h), c = C.cout(bonnes, defauts, s, h);
  for (const x of [0, 1, 2, 3, 3.5, 4, 5, 6]) assert.ok(c <= C.cout(bonnes, defauts, x, h) + 1e-9);
});
test("les données de la démo sont celles des résultats publiés", () => {
  for (const [objet] of JSON.parse(fs.readFileSync(path.join(D, "objets.json"))).objets) {
    const d = JSON.parse(fs.readFileSync(path.join(D, objet + ".json"))), r = JSON.parse(fs.readFileSync(path.join(__dirname, "../resultats", objet + ".json"))).atelier;
    const e = C.erreurs(d.notes_bonnes, d.notes_defauts, d.seuil);
    assert.equal(d.notes_bonnes.length, r.bonnes); assert.equal(d.notes_defauts.length, r.defauts);
    assert.ok(Math.abs(e.manques - r.defauts_manques) <= 1 && Math.abs(e.rejetees - r.bonnes_rejetees) <= 1, objet);
    for (const p of d.photos) { assert.ok(fs.existsSync(path.join(D, p.fichier))); assert.ok(Math.abs(C.noteDe(C.decoder(p.carte, d.haut)) - Math.min(p.note, d.haut)) < 0.01, p.fichier); }
    assert.equal(fs.statSync(path.join(D, "banques", objet + ".bin")).size, d.banque[0] * d.banque[1]);
  }
});
