/* Démo « inspection visuelle ».
   Deux parties : des contrôles réels, rejoués depuis les fichiers de mesures ; et le même modèle, exécuté dans le
   navigateur, quand le visiteur abîme lui-même une pièce. Aucune image ne quitte la page. */
(function (racineGlobale) {
  "use strict";
  const COTE = 512;
  const MOYENNE = [0.485 * 255, 0.456 * 255, 0.406 * 255], ECART = [0.229 * 255, 0.224 * 255, 0.225 * 255];

  // ---------------------------------------------------------------- calculs purs (testés par node)
  /** Pixels RVBA entrelacés -> trois plans rouge, vert, bleu normalisés. Identique à modele.py. */
  function preparer(rgba) {
    const n = rgba.length / 4, sortie = new Float32Array(3 * n);
    for (let c = 0; c < 3; c++) for (let i = 0; i < n; i++) sortie[c * n + i] = (rgba[4 * i + c] - MOYENNE[c]) / ECART[c];
    return sortie;
  }
  /** Ressemblance (cosinus) -> distance. */
  const enDistance = s => Float32Array.from(s, v => Math.sqrt(Math.max(0, 2 - 2 * v)));
  const noteDe = carte => carte.reduce((a, b) => (b > a ? b : a), 0);
  function decoder(b64, haut) {
    const s = atob(b64), t = new Float32Array(s.length);
    for (let i = 0; i < s.length; i++) t[i] = s.charCodeAt(i) / 255 * haut;
    return t;
  }
  function erreurs(bonnes, defauts, seuil) {
    return { rejetees: bonnes.filter(n => n > seuil).length, manques: defauts.filter(n => n <= seuil).length };
  }
  /** Coût pour 1 000 pièces, avec le vrai taux de défauts de l'usine et non celui, exagéré, du jeu de test.
      Toute pièce arrêtée passe au contrôle, bonne ou mauvaise : les défauts bien arrêtés coûtent donc aussi un contrôle. */
  function cout(bonnes, defauts, seuil, h) {
    const e = erreurs(bonnes, defauts, seuil), d = h.taux / 100;
    const passe = e.manques / defauts.length;
    return 1000 * (d * (passe * h.fuite + (1 - passe) * h.controle) + (1 - d) * (e.rejetees / bonnes.length) * h.controle);
  }
  function meilleurSeuil(bonnes, defauts, h) {
    let mieux = [Infinity, 0];
    const tri = [...bonnes, ...defauts].sort((a, b) => a - b);
    for (const s of [tri[0] - 1e-3, ...tri]) { const c = cout(bonnes, defauts, s, h); if (c < mieux[0] - 1e-9) mieux = [c, s]; }
    return mieux[1];
  }
  const Calculs = { preparer, enDistance, noteDe, decoder, erreurs, cout, meilleurSeuil };
  if (typeof module !== "undefined") { module.exports = Calculs; return; }

  // ---------------------------------------------------------------- outils d'affichage
  const el = (balise, attributs = {}, ...enfants) => {
    const e = document.createElement(balise);
    for (const [k, v] of Object.entries(attributs)) k.startsWith("on") ? e.addEventListener(k.slice(2), v) : k.startsWith("aria-") ? e.setAttribute(k, String(v)) : v === true ? e.setAttribute(k, "") : v !== false && v != null && e.setAttribute(k, v);
    e.append(...enfants.flat().filter(x => x != null));
    return e;
  };
  const nombre = (x, d = 0) => x.toLocaleString("fr-FR", { minimumFractionDigits: d, maximumFractionDigits: d });
  const script = src => new Promise((ok, non) => { const s = el("script", { src }); s.onload = ok; s.onerror = () => non(new Error(src)); document.head.append(s); });
  const image = src => new Promise((ok, non) => { const i = new Image(); i.onload = () => ok(i); i.onerror = () => non(new Error(src)); i.src = src; });
  async function octets(url, suivre) {
    const r = await fetch(url);
    if (!r.ok) throw new Error(url + " " + r.status);
    if (!r.body) return new Uint8Array(await r.arrayBuffer());
    const lecteur = r.body.getReader(), morceaux = []; let n = 0;
    for (;;) { const { done, value } = await lecteur.read(); if (done) break; morceaux.push(value); n += value.length; suivre && suivre(value.length); }
    const t = new Uint8Array(n); let p = 0; for (const m of morceaux) { t.set(m, p); p += m.length; }
    return t;
  }
  /** De transparent à orange, rouge puis jaune clair : seul ce qui approche ou dépasse le seuil se colore. */
  function peindre(toile, carte, seuil, haut) {
    const n = Math.round(Math.sqrt(carte.length)), petit = el("canvas", { width: n, height: n }), c = petit.getContext("2d"), px = c.createImageData(n, n);
    const bas = seuil * 0.8, max = Math.max(haut, seuil * 1.35);
    for (let i = 0; i < carte.length; i++) {
      const t = Math.min(1, Math.max(0, (carte[i] - bas) / (max - bas)));
      px.data[4 * i] = 255; px.data[4 * i + 1] = t < 0.5 ? 150 - 220 * t : 40 + 380 * (t - 0.5); px.data[4 * i + 2] = t < 0.7 ? 20 : 20 + 500 * (t - 0.7);
      px.data[4 * i + 3] = 235 * Math.pow(t, 0.55);
    }
    c.putImageData(px, 0, 0);
    const g = toile.getContext("2d");
    g.clearRect(0, 0, COTE, COTE); g.imageSmoothingEnabled = true; g.imageSmoothingQuality = "high"; g.filter = "blur(6px)";
    g.drawImage(petit, 0, 0, COTE, COTE); g.filter = "none";
  }

  // ---------------------------------------------------------------- modèle dans le navigateur
  class Modele {
    constructor(base) { this.base = base; this.banques = new Map(); }
    async charger(suivre) {
      if (this.reseau) return;
      const total = 5.6e6 + 1.2e4; let lu = 0;
      const pas = n => { lu += n; suivre && suivre(Math.min(0.98, lu / total)); };
      if (!racineGlobale.ort) await script(this.base + "moteur/ort.wasm.min.js");
      const ort = racineGlobale.ort;
      ort.env.wasm.wasmPaths = new URL(this.base + "moteur/", document.baseURI).href; ort.env.wasm.numThreads = racineGlobale.crossOriginIsolated ? Math.min(4, navigator.hardwareConcurrency || 1) : 1; ort.env.logLevel = "error";
      const [r, p] = await Promise.all([octets(this.base + "modele/resnet18.onnx", pas), octets(this.base + "modele/proximite.onnx", pas)]);
      this.reseau = await ort.InferenceSession.create(r, { executionProviders: ["wasm"] });
      this.proximite = await ort.InferenceSession.create(p, { executionProviders: ["wasm"] });
    }
    async banque(d) {
      if (!this.banques.has(d.objet)) {
        const brut = new Int8Array((await octets(this.base + `donnees/banques/${d.objet}.bin`)).buffer);
        this.banques.set(d.objet, new racineGlobale.ort.Tensor("float32", Float32Array.from(brut, v => v * d.echelle), d.banque));
      }
      return this.banques.get(d.objet);
    }
    async inspecter(rgba, d) {
      const ort = racineGlobale.ort, banque = await this.banque(d), t = performance.now();
      const { morceaux } = await this.reseau.run({ image: new ort.Tensor("float32", preparer(rgba), [1, 3, COTE, COTE]) });
      const { ressemblance } = await this.proximite.run({ morceaux: new ort.Tensor("float32", morceaux.data, [morceaux.dims[1], morceaux.dims[2]]), banque });
      const carte = enDistance(ressemblance.data);
      return { carte, note: noteDe(carte), ms: performance.now() - t };
    }
  }

  // ---------------------------------------------------------------- chiffres mesurés (resultats/resume.json)
  function chiffres(r) {
    const a = r.atelier, vus = a.defauts - a.defauts_manques;
    return el("dl", { class: "iv-chiffres" },
      ...[[`${nombre(vus)} sur ${nombre(a.defauts)}`, `défauts repérés, sur ${r.objets} objets`],
          [`${nombre(100 * a.defauts_detectes_localises / a.defauts_detectes)} %`, "des défauts repérés sont montrés au bon endroit"],
          [`${nombre(100 * a.bonnes_rejetees / a.bonnes)} %`, "de bonnes pièces contrôlées pour rien"]].map(([v, t]) => el("div", {}, el("dt", {}, t), el("dd", {}, v))));
  }
  function usine(r) {
    const lignes = [["Photo normale", r.simple, r.atelier], ...Object.keys(r.simple.atelier).map(k => [k[0].toUpperCase() + k.slice(1), r.simple.atelier[k], r.atelier.atelier[k]])];
    const barre = (b, c) => { const v = 100 * b.bonnes_rejetees / b.bonnes; return el("span", { class: "iv-barre " + c }, el("i", { style: `width:${Math.max(.6, v * .82)}%` }), el("b", {}, `${nombre(v)} %`)); };
    const rate = b => nombre(100 * b.defauts_manques / b.defauts), part = (cas, v) => nombre(100 * v.atelier[cas].bonnes_rejetees / v.atelier[cas].bonnes);
    return el("figure", { class: "iv-usine" }, el("h4", {}, "Ce qui casse ce genre de modèle en usine"),
      el("p", { class: "iv-aide" }, `Part de bonnes pièces rejetées quand l'atelier change un peu. Une image un peu floue en fait rejeter ${part("image un peu floue", r.simple)} % avec la version simple, ${part("image un peu floue", r.atelier)} % quand le modèle a aussi appris sur des photos perturbées.`),
      el("div", { class: "iv-legende" }, el("span", { class: "iv-avant" }, "Appris sur des photos parfaites"), el("span", { class: "iv-apres" }, "Appris aussi sur des photos perturbées")),
      ...lignes.map(([nom, a, b]) => el("div", { class: "iv-ligne" }, el("span", {}, nom), el("div", {}, barre(a, "iv-avant"), barre(b, "iv-apres")))),
      el("figcaption", { class: "iv-aide" }, `Tourner la pièce de 3° ne change presque rien. À 8°, les quatre cartes électroniques donnent presque toutes les fausses alertes, et apprendre sur des photos perturbées ne suffit pas. Le prix à payer : sur une photo normale, cette version rate ${rate(r.atelier)} % des défauts, contre ${rate(r.simple)} %.`));
  }

  // ---------------------------------------------------------------- composant
  async function monter(racine, options = {}) {
    const base = options.base || "", objets = options.objets, modele = new Modele(base), cache = new Map();
    const lire = o => cache.has(o) ? cache.get(o) : cache.set(o, fetch(base + `donnees/${o}.json`).then(r => r.json())).get(o);
    const etat = { d: null, i: 0, seuil: 0, atelier: false, outil: "rayure", chaleur: true, contour: true, h: { taux: 1, fuite: 200, controle: 2 } };

    const photo = el("img", { alt: "", width: COTE, height: COTE, decoding: "async" });
    const dessin = el("canvas", { width: COTE, height: COTE, class: "iv-dessin" }), chaleur = el("canvas", { width: COTE, height: COTE, class: "iv-chaleur" });
    const contour = document.createElementNS("http://www.w3.org/2000/svg", "svg");
    contour.setAttribute("viewBox", `0 0 ${COTE} ${COTE}`); contour.setAttribute("class", "iv-contour"); contour.setAttribute("aria-hidden", "true");
    const balayage = el("div", { class: "iv-balayage", "aria-hidden": "true" }), invite = el("div", { class: "iv-invite", hidden: true }, "Dessinez un défaut sur la pièce");
    const scene = el("div", { class: "iv-scene" }, photo, dessin, chaleur, contour, balayage, invite);
    const onglets = el("div", { class: "iv-onglets", role: "group", "aria-label": "Objet inspecté" });
    const bande = el("div", { class: "iv-bande", role: "group", "aria-label": "Photos du jeu de test" });
    const verdict = el("div", { class: "iv-verdict", "aria-live": "polite" });
    const jauge = el("div", { class: "iv-jauge", "aria-hidden": "true" }, el("i"), el("b"));
    const verite = el("p", { class: "iv-verite" });
    const casChaleur = el("input", { type: "checkbox", checked: true, onchange: e => { etat.chaleur = e.target.checked; chaleur.style.opacity = etat.chaleur ? 1 : 0; } });
    const casContour = el("input", { type: "checkbox", checked: true, onchange: e => { etat.contour = e.target.checked; contour.style.opacity = etat.contour ? 1 : 0; } });
    const bAtelier = el("button", { type: "button", class: "btn primary iv-grand", onclick: ouvrirAtelier }, "Abîmer la pièce moi-même");
    const poids = el("p", { class: "iv-aide" }, "Environ 21 Mo à charger, une seule fois.");
    const outils = el("div", { class: "iv-outils", hidden: true },
      ...[["rayure", "Rayure"], ["tache", "Tache"]].map(([k, t]) => el("button", { type: "button", class: "btn small", "data-outil": k, "aria-pressed": k === "rayure", onclick: () => { etat.outil = k; outils.querySelectorAll("[data-outil]").forEach(b => b.setAttribute("aria-pressed", b.dataset.outil === k)); } }, t)),
      el("button", { type: "button", class: "btn small", onclick: rayerExemple }, "Rayure d'exemple"),
      el("button", { type: "button", class: "btn small", onclick: () => { effacer(); inspecterVif(); } }, "Pièce neuve"),
      el("button", { type: "button", class: "btn small", onclick: fermerAtelier }, "Revenir aux photos"));
    const message = el("p", { class: "iv-message", role: "status" });
    const difference = el("p", { class: "iv-aide", hidden: true }, "Une rayure dessinée est plus facile à voir que beaucoup de vrais défauts : le modèle en laisse passer, regardez les photos « défaut raté ».");
    const nuage = el("canvas", { class: "iv-nuage", width: 1000, height: 190, role: "img" });
    const curseur = el("input", { type: "range", min: 0, max: 1000, class: "iv-curseur", "aria-label": "Seuil d'alerte", oninput: e => { const [a, b] = bornes(); etat.seuil = a + (b - a) * e.target.value / 1000; actualiser(); } });
    const bilan = el("div", { class: "iv-bilan" });
    const champ = (cle, texte, unite, pas) => el("label", { class: "iv-champ" }, texte, el("span", {}, el("input", { type: "number", min: 0, max: cle === "taux" ? 100 : null, step: pas, value: etat.h[cle], inputmode: "decimal", oninput: e => { const v = parseFloat(e.target.value.replace(",", ".")), bon = v >= 0 && (cle !== "taux" || v <= 100); etat.h[cle] = bon ? v : NaN; e.target.setAttribute("aria-invalid", String(!bon)); actualiser(); } }), unite));
    const bMieux = el("button", { type: "button", class: "btn small", onclick: () => { if (Object.values(etat.h).some(Number.isNaN)) return; etat.seuil = meilleurSeuil(etat.d.notes_bonnes, etat.d.notes_defauts, etat.h); caler(); actualiser(); } }, "Seuil le moins cher");
    const bRegle = el("button", { type: "button", class: "btn small", onclick: () => { etat.seuil = etat.d.seuil; caler(); actualiser(); } }, "Seuil réglé sans le jeu de test");

    racine.classList.add("iv");
    racine.replaceChildren(onglets,
      el("div", { class: "iv-grille" },
        el("div", {}, scene, el("div", { class: "iv-calques" }, el("label", {}, casChaleur, " Zones suspectes"), el("label", {}, casContour, " Vrai défaut (annoté à la main)"))),
        el("div", { class: "iv-cote" }, verdict, jauge, verite, bAtelier, poids, outils, difference, message, options.resume && chiffres(options.resume))),
      bande,
      el("div", { class: "iv-seuil" },
        el("h4", {}, "Où placer le seuil ?"),
        el("p", { class: "iv-aide" }, "Chaque point est une photo du jeu de test. À droite du trait, la pièce part en contrôle. Déplacez-le : on ne peut pas réduire une erreur sans augmenter l'autre."),
        nuage, curseur, bilan,
        el("div", { class: "iv-champs" }, champ("taux", "Pièces défectueuses", "%", 0.1), champ("fuite", "Défaut livré au client", "€", 10), champ("controle", "Contrôle d'une pièce", "€", 0.5), bMieux, bRegle),
        el("p", { class: "iv-aide" }, "Les trois valeurs sont des exemples : mettez celles de votre usine. Le seuil le moins cher est choisi sur ces mêmes photos : en vrai, il ferait un peu moins bien.")),
      options.resume && usine(options.resume));

    const bornes = () => { const t = [...etat.d.notes_bonnes, ...etat.d.notes_defauts, etat.d.seuil]; const a = Math.min(...t), b = Math.max(...t), m = (b - a) * 0.04; return [a - m, b + m]; };
    const caler = () => { const [a, b] = bornes(); curseur.value = Math.round((etat.seuil - a) / (b - a) * 1000); };

    // Chaque action du visiteur prend un numéro. Un calcul qui revient avec un vieux numéro est jeté : sinon, le verdict
    // d'une pièce pourrait s'afficher sur une autre.
    let demande = 0;

    // ---- photos rejouées
    async function ouvrir(objet) {
      const moi = ++demande;
      onglets.querySelectorAll("button").forEach(b => b.setAttribute("aria-pressed", b.dataset.objet === objet));
      const d = await lire(objet); if (moi !== demande) return;
      etat.d = d; etat.seuil = d.seuil; caler();
      bande.replaceChildren(...d.photos.map((p, i) => el("button", { type: "button", class: "iv-vignette", "data-i": i, onclick: () => { if (etat.atelier) fermerAtelier(); montrer(i); }, "aria-label": `${p.defaut ? "Pièce défectueuse" : "Pièce bonne"}, ${p.pourquoi}` },
        el("img", { src: base + "donnees/" + p.fichier, alt: "", loading: "lazy", width: 96, height: 96 }), el("span", {}))));
      const depart = d.photos.map((p, i) => [p.defaut && p.note > d.seuil && p.pourquoi === "tirée au sort", i]).filter(x => x[0]);
      if (etat.atelier) await poserPieceNeuve(); else montrer(depart.length ? depart[depart.length >> 1][1] : 0);
      actualiser();
    }
    function montrer(i) {
      demande++;
      const p = etat.d.photos[i]; etat.i = i; etat.carte = decoder(p.carte, etat.d.haut); etat.note = p.note; etat.vif = false;
      photo.src = base + "donnees/" + p.fichier; photo.alt = `${etat.d.nom}, ${p.defaut ? "pièce défectueuse" : "pièce bonne"}`;
      contour.replaceChildren(...p.contours.map(c => { const g = document.createElementNS("http://www.w3.org/2000/svg", "polygon"); g.setAttribute("points", c.map(x => x.join(",")).join(" ")); return g; }));
      dessin.getContext("2d").clearRect(0, 0, COTE, COTE); animer(); actualiser();
    }
    function animer() { scene.classList.remove("iv-anime"); void scene.offsetWidth; scene.classList.add("iv-anime"); }

    // ---- pièce abîmée par le visiteur
    async function poserPieceNeuve() {
      const i = etat.d.photos.findIndex(p => !p.defaut && p.note <= etat.d.seuil); montrer(i < 0 ? 0 : i); contour.replaceChildren(); effacer(); await inspecterVif();
    }
    async function ouvrirAtelier() {
      bAtelier.disabled = true; message.textContent = "Chargement du modèle…";
      try {
        await modele.charger(f => { message.textContent = `Chargement du modèle : ${Math.round(f * 100)} %`; });
        etat.atelier = true; scene.classList.add("iv-actif"); outils.hidden = false; bAtelier.hidden = true; invite.hidden = false; message.textContent = "";
        poids.hidden = true; difference.hidden = false; outils.querySelector("button").focus({ preventScroll: true });
        await poserPieceNeuve();
        const b = scene.getBoundingClientRect();
        if (b.top < 0 || b.bottom > innerHeight) scene.scrollIntoView({ block: "start", behavior: matchMedia("(prefers-reduced-motion:reduce)").matches ? "auto" : "smooth" });
      } catch (e) { if (etat.atelier) fermerAtelier(); message.textContent = "Le modèle n'a pas pu se charger dans ce navigateur. Les photos ci-dessous restent consultables."; console.error(e); }
      bAtelier.disabled = false;
    }
    function fermerAtelier() { etat.atelier = false; scene.classList.remove("iv-actif"); outils.hidden = true; difference.hidden = true; bAtelier.hidden = false; invite.hidden = true; message.textContent = ""; montrer(etat.i); }
    function effacer() { dessin.getContext("2d").clearRect(0, 0, COTE, COTE); }
    /** Même rayure que celle tracée au doigt, pour qui n'utilise pas la souris. */
    function rayerExemple() {
      const garde = etat.outil; etat.outil = "rayure"; invite.hidden = true;
      const P = Array.from({ length: 13 }, (_, k) => [190 + k * 11, 300 - k * 8 + 9 * Math.sin(k / 2)]);
      P.slice(1).forEach((b, k) => trait(P[k], b)); etat.outil = garde; inspecterVif().then(animer);
    }
    let enCours = false, encore = false;
    async function inspecterVif() {
      if (enCours) { encore = true; return; }
      enCours = true;
      const moi = demande, d = etat.d;
      try {
        await photo.decode().catch(() => {});
        const t = el("canvas", { width: COTE, height: COTE }), g = t.getContext("2d", { willReadFrequently: true });
        g.drawImage(photo, 0, 0, COTE, COTE); g.drawImage(dessin, 0, 0);
        scene.classList.add("iv-calcul");
        const r = await modele.inspecter(g.getImageData(0, 0, COTE, COTE).data, d);
        if (moi !== demande || !etat.atelier) return;
        etat.carte = r.carte; etat.note = r.note; etat.vif = r.ms; actualiser();
      } finally { scene.classList.remove("iv-calcul"); enCours = false; if (encore) { encore = false; if (etat.atelier) await inspecterVif(); } }
    }
    let dernier = null;
    const ou = e => { const r = dessin.getBoundingClientRect(); return [(e.clientX - r.left) / r.width * COTE, (e.clientY - r.top) / r.height * COTE]; };
    function trait(a, b) {
      const g = dessin.getContext("2d"); g.lineCap = "round"; g.lineJoin = "round";
      if (etat.outil === "rayure") {
        for (const [c, l, dx] of [["rgba(20,18,16,.55)", 5, 1.6], ["rgba(238,232,220,.95)", 2.6, 0]]) { g.strokeStyle = c; g.lineWidth = l; g.beginPath(); g.moveTo(a[0] + dx, a[1] + dx); g.lineTo(b[0] + dx, b[1] + dx); g.stroke(); }
      } else {
        const d = g.createRadialGradient(b[0], b[1], 2, b[0], b[1], 17); d.addColorStop(0, "rgba(52,30,16,.55)"); d.addColorStop(.7, "rgba(60,34,18,.38)"); d.addColorStop(1, "rgba(60,34,18,0)");
        g.fillStyle = d; g.beginPath(); g.arc(b[0], b[1], 17, 0, 7); g.fill();
      }
    }
    dessin.addEventListener("pointerdown", e => { if (!etat.atelier) return; e.preventDefault(); dessin.setPointerCapture(e.pointerId); dernier = ou(e); invite.hidden = true; chaleur.style.opacity = 0; trait(dernier, dernier); });
    dessin.addEventListener("pointermove", e => { if (!dernier) return; const p = ou(e); trait(dernier, p); dernier = p; });
    const fin = () => { if (!dernier) return; dernier = null; inspecterVif().then(() => { chaleur.style.opacity = etat.chaleur ? 1 : 0; animer(); }); };
    dessin.addEventListener("pointerup", fin); dessin.addEventListener("pointercancel", fin);

    // ---- affichage
    function actualiser() {
      const d = etat.d; if (!d) return;
      const alerte = etat.note > etat.seuil, p = etat.d.photos[etat.i], [a, b] = bornes();
      peindre(chaleur, etat.carte, etat.seuil, d.haut);
      verdict.className = "iv-verdict " + (alerte ? "iv-alerte" : "iv-ok");
      verdict.replaceChildren(el("strong", {}, alerte ? "À contrôler" : "Pièce acceptée"), el("span", {}, alerte ? "Une zone ne ressemble à aucune pièce bonne." : "Tout ressemble à des pièces bonnes déjà vues."));
      const place = x => Math.min(100, Math.max(0, (x - a) / (b - a) * 100));
      jauge.firstChild.style.width = place(etat.note) + "%"; jauge.firstChild.className = alerte ? "iv-alerte" : "iv-ok"; jauge.lastChild.style.left = place(etat.seuil) + "%";
      verite.textContent = etat.vif ? `Calculé dans votre navigateur en ${nombre(etat.vif / 1000, 1)} s. Ce modèle n'a appris que sur des pièces bonnes.`
        : p.defaut ? (alerte ? "En réalité : pièce défectueuse. Bien vu." : "En réalité : pièce défectueuse. Le modèle la laisse passer.") : (alerte ? "En réalité : pièce bonne. Fausse alerte." : "En réalité : pièce bonne. Rien à signaler.");
      verite.className = "iv-verite" + (!etat.vif && p.defaut !== alerte ? " iv-faute" : "");
      bande.querySelectorAll("button").forEach((v, i) => {
        const q = d.photos[i], al = q.note > etat.seuil;
        v.setAttribute("aria-pressed", !etat.atelier && i === etat.i); v.classList.toggle("iv-faute", q.defaut !== al);
        v.lastChild.textContent = q.defaut ? (al ? "défaut vu" : "défaut raté") : (al ? "fausse alerte" : "acceptée");
      });
      dessinerNuage(a, b);
      const e = erreurs(d.notes_bonnes, d.notes_defauts, etat.seuil), c = cout(d.notes_bonnes, d.notes_defauts, etat.seuil, etat.h);
      bilan.replaceChildren(
        el("div", {}, el("b", {}, `${e.manques} sur ${d.notes_defauts.length}`), el("span", {}, "défauts livrés au client")),
        el("div", {}, el("b", {}, `${e.rejetees} sur ${d.notes_bonnes.length}`), el("span", {}, "bonnes pièces contrôlées pour rien")),
        el("div", {}, el("b", {}, Number.isNaN(c) ? "–" : `${nombre(c)} €`), el("span", {}, "de coût pour 1 000 pièces")));
      curseur.setAttribute("aria-valuetext", `${e.manques} défauts livrés, ${e.rejetees} bonnes pièces contrôlées pour rien`);
      nuage.setAttribute("aria-label", `Au seuil choisi : ${e.manques} défauts manqués sur ${d.notes_defauts.length}, ${e.rejetees} fausses alertes sur ${d.notes_bonnes.length}`);
    }
    function dessinerNuage(a, b) {
      const d = etat.d, r = Math.min(2, racineGlobale.devicePixelRatio || 1), L = nuage.clientWidth || 600, H = 150, s = getComputedStyle(racine), couleur = n => s.getPropertyValue(n).trim();
      if (nuage.width !== Math.round(L * r) || nuage.height !== H * r) { nuage.width = Math.round(L * r); nuage.height = H * r; }
      const g = nuage.getContext("2d"); g.setTransform(r, 0, 0, r, 0, 0); g.clearRect(0, 0, L, H);
      const x = v => (v - a) / (b - a) * L, xs = x(etat.seuil);
      g.fillStyle = couleur("--iv-fond-alerte"); g.fillRect(xs, 0, L - xs, H);
      for (const [notes, haut, c, nom] of [[d.notes_defauts, 0, couleur("--iv-mal"), "défauts"], [d.notes_bonnes, H / 2, couleur("--iv-bien"), "pièces bonnes"]]) {
        const piles = new Map(), pas = 7;
        g.fillStyle = c; g.globalAlpha = .85;
        for (const n of [...notes].sort((u, v) => u - v)) { const k = Math.round(x(n) / pas), z = piles.get(k) || 0; piles.set(k, z + 1); g.beginPath(); g.arc(k * pas, haut + H / 2 - 8 - (z * 6) % (H / 2 - 22), 2.7, 0, 7); g.fill(); }
        g.globalAlpha = 1; g.font = "500 12px " + (couleur("--body") || "sans-serif"); g.fillText(nom, 6, haut + 13);
      }
      g.strokeStyle = couleur("--iv-trait"); g.lineWidth = 2; g.beginPath(); g.moveTo(xs, 0); g.lineTo(xs, H); g.stroke();
    }

    onglets.append(...objets.map(([o, nom]) => el("button", { type: "button", class: "iv-onglet", "data-objet": o, onclick: () => ouvrir(o) }, nom)));
    addEventListener("resize", () => etat.d && actualiser());
    await ouvrir(objets[0][0]);
    return { modele, etat, ouvrir, montrer, ouvrirAtelier, inspecterVif };
  }
  racineGlobale.Inspection = { monter, Calculs };
})(typeof window !== "undefined" ? window : globalThis);
