fetch("donnees/objets.json").then(r => r.json()).then(d => Inspection.monter(document.getElementById("inspection"), d))
  .then(d => { window.demo = d; })
  .catch(() => { document.getElementById("inspection").textContent = "La démo n'a pas pu se charger. Rechargez la page."; });
