// Rejoue toutes les photos de la démo dans Chromium et compare chaque note à celle mesurée en Python.
//   npm install playwright && node outils/verifier_navigateur.mjs
import { createRequire } from "node:module"; import http from "node:http"; import fs from "node:fs"; import path from "node:path"; import { fileURLToPath } from "node:url";
const { chromium } = createRequire(process.env.PLAYWRIGHT || import.meta.url)("playwright");
const D = path.join(path.dirname(fileURLToPath(import.meta.url)), "../demo");
const T = { ".html": "text/html", ".css": "text/css", ".js": "text/javascript", ".mjs": "text/javascript", ".json": "application/json", ".wasm": "application/wasm", ".webp": "image/webp" };
const s = http.createServer((q, r) => fs.readFile(path.join(D, q.url === "/" ? "index.html" : decodeURIComponent(q.url.split("?")[0])), (e, b) => {
  r.writeHead(e ? 404 : 200, { "content-type": T[path.extname(q.url)] || (q.url === "/" ? "text/html" : "application/octet-stream"), "Cross-Origin-Opener-Policy": "same-origin", "Cross-Origin-Embedder-Policy": "require-corp" }); r.end(b); })).listen(0);
await new Promise(ok => s.on("listening", ok));
const n = await chromium.launch(), p = await n.newPage(); await p.goto(`http://127.0.0.1:${s.address().port}/`); await p.waitForFunction(() => window.demo);
const lignes = await p.evaluate(async () => {
  const { modele } = window.demo, sortie = []; await modele.charger();
  for (const [o] of (await (await fetch("donnees/objets.json")).json()).objets) {
    const d = await (await fetch(`donnees/${o}.json`)).json();
    for (const f of d.photos) {
      const i = new Image(); i.src = "donnees/" + f.fichier; await i.decode();
      const c = new OffscreenCanvas(512, 512).getContext("2d"); c.drawImage(i, 0, 0, 512, 512);
      const { note } = await modele.inspecter(c.getImageData(0, 0, 512, 512).data, d);
      sortie.push({ photo: f.fichier, ecart: Math.abs(note - f.note), change: note > d.seuil !== f.note > d.seuil });
    }
  }
  return sortie;
});
const e = lignes.map(l => l.ecart).sort((a, b) => a - b);
console.log(JSON.stringify({ photos: e.length, ecart_median: +e[e.length >> 1].toFixed(4), ecart_max: +e.at(-1).toFixed(4), verdicts_differents: lignes.filter(l => l.change).map(l => l.photo) }, null, 1));
await n.close(); s.close();
