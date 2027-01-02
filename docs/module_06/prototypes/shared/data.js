// Données SYNTHÉTIQUES communes aux trois prototypes (M06-L00). Générées de façon déterministe (graine fixe) :
// aucune donnée réelle, aucun résultat de modèle Horizon. La « prévision » est une moyenne par jour de semaine sur
// 8 semaines, calculée ici pour l'illustration ; les fourchettes ne sont affichées que lorsqu'elles sont calculables.
(function () {
  "use strict";
  let seed = 20260406;
  const rnd = () => { seed = (seed * 1664525 + 1013904223) % 4294967296; return seed / 4294967296; };
  const DAY = 86400000;
  const REF = Date.UTC(2026, 3, 6);              // lundi 6 avril 2026 : jour de décision fictif
  const HIST = 182, FUT = 28;
  const STORES = [
    { id: "N", name: "Magasin Nord" }, { id: "C", name: "Magasin Centre" }, { id: "G", name: "Magasin Gare" },
  ];
  const CATS = ["Crèmerie", "Épicerie", "Boissons", "Fruits et légumes"];
  const PRODUCTS = [
    ["LAIT-1L", "Lait demi-écrémé 1 L", "Crèmerie", "pièce", 42, 6], ["YAO-NAT", "Yaourt nature x4", "Crèmerie", "pièce", 28, 8],
    ["BEU-250", "Beurre doux 250 g", "Crèmerie", "pièce", 15, 10], ["COMTE", "Comté à la coupe", "Crèmerie", "kg", 6.5, 0],
    ["CAFE-250", "Café moulu 250 g", "Épicerie", "pièce", 11, 12], ["PATES-500", "Pâtes coquillettes 500 g", "Épicerie", "pièce", 19, 20],
    ["RIZ-1K", "Riz long 1 kg", "Épicerie", "pièce", 8, 15], ["HUILE-1L", "Huile de colza 1 L", "Épicerie", "pièce", 5, 12],
    ["EAU-6", "Eau plate 6 x 1,5 L", "Boissons", "pièce", 24, 4], ["JUS-ORA", "Jus d'orange 1 L", "Boissons", "pièce", 13, 6],
    ["SODA-CAN", "Soda canette 33 cl", "Boissons", "pièce", 31, 24], ["BIERE-6", "Bière blonde 6 x 25 cl", "Boissons", "pièce", 7, 4],
    ["POM-GOLD", "Pommes Golden", "Fruits et légumes", "kg", 18, 0], ["BAN", "Bananes", "Fruits et légumes", "kg", 21, 0],
    ["TOM-GRAP", "Tomates grappe", "Fruits et légumes", "kg", 9, 0], ["SALADE", "Salade batavia", "Fruits et légumes", "pièce", 12, 0],
    ["AVOCAT", "Avocat", "Fruits et légumes", "pièce", 3, 0], ["CONF-FR", "Confiture de fraises", "Épicerie", "pièce", 1.4, 6],
  ].map(([id, name, cat, unit, base, pack], i) => ({ id, name, cat, unit, base, pack, i }));
  const WEEK = [1.0, 0.86, 0.9, 0.94, 1.08, 1.32, 1.18];   // lundi → dimanche
  const dateOf = (k) => new Date(REF + k * DAY);            // k < 0 : passé ; k >= 0 : futur
  const series = [];
  for (const s of STORES) {
    for (const p of PRODUCTS) {
      if (rnd() < 0.18) continue;                          // tous les magasins ne vendent pas tout
      const scale = 0.55 + rnd() * 0.9, trend = (rnd() - 0.45) * 0.0016, noise = p.base < 4 ? 0.9 : 0.28;
      const hist = [];
      for (let k = -HIST; k < 0; k++) {
        const wd = (dateOf(k).getUTCDay() + 6) % 7;
        const season = p.cat === "Boissons" ? 1 + 0.18 * Math.sin((k + 40) / 58) : 1;
        let v = p.base * scale * WEEK[wd] * season * (1 + trend * (k + HIST)) * (1 + (rnd() - 0.5) * 2 * noise);
        if (p.base < 4) v = rnd() < 0.55 ? 0 : Math.max(1, Math.round(v * 1.6));
        hist.push(Math.max(0, p.unit === "kg" ? Math.round(v * 10) / 10 : Math.round(v)));
      }
      // prévision illustrative : moyenne des 8 derniers mêmes jours de semaine
      const fc = [];
      for (let k = 0; k < FUT; k++) {
        const vals = []; for (let w = 1; w <= 8; w++) vals.push(hist[HIST + ((k % 7) - 7 * w)] ?? 0);
        fc.push(vals.reduce((a, b) => a + b, 0) / vals.length);
      }
      const intermittent = hist.filter((v) => v === 0).length / HIST > 0.3;
      // écart habituel : erreur relative sur les 8 dernières semaines (prévision naïve rétrospective)
      let err = 0, tot = 0;
      for (let k = HIST - 56; k < HIST; k++) { const ref = hist[k - 7]; err += Math.abs(hist[k] - ref); tot += hist[k]; }
      const wape = tot ? err / tot : null;
      const band = intermittent ? null : fc.map((f) => [Math.max(0, f * (1 - wape * 0.9)), f * (1 + wape * 0.9)]);
      const stockKnown = rnd() > 0.1;
      const daily = fc.slice(0, 7).reduce((a, b) => a + b, 0) / 7;
      const onHand = stockKnown ? Math.round(daily * (rnd() < 0.15 ? 0 : rnd() * 16) * (p.unit === "kg" ? 10 : 1)) / (p.unit === "kg" ? 10 : 1) : null;
      const lead = 2 + Math.floor(rnd() * 4);
      const transit = rnd() < 0.3 ? Math.round(daily * 5) : 0;
      series.push({ key: `${s.id}|${p.id}`, store: s, product: p, hist, fc, band, intermittent, wape, onHand, lead, transit,
        promo: rnd() < 0.08 });
    }
  }
  // Position de stock et niveau, avec les règles affichées par le prototype (illustration, pas le moteur M05).
  for (const x of series) {
    let cover = null;
    if (x.onHand != null) { let left = x.onHand; cover = 0; for (let k = 0; k < x.fc.length; k++) { if (k === x.lead) left += x.transit; if (left - x.fc[k] < 0) break; left -= x.fc[k]; cover++; } }
    x.cover = cover;
    x.situation = x.onHand == null ? "Relevé de stock manquant" : x.onHand === 0 ? "Rupture actuelle"
      : cover < x.lead ? "Rupture avant réception" : cover > 24 ? "Stock élevé" : cover < x.lead + 4 ? "À commander bientôt" : "Couvert";
    x.level = x.onHand == null ? "C" : x.intermittent || x.promo || !x.band ? "B" : "A";
    const need = x.fc.slice(0, x.lead + 7).reduce((a, b) => a + b, 0);
    const raw = x.onHand == null ? null : Math.max(0, need - x.onHand - x.transit);
    const pack = x.product.pack || 1;
    x.qty = raw == null ? null : Math.ceil(raw / pack) * pack;
    x.reason = x.level === "C" ? "Aucun relevé de stock récent : Horizon ne peut pas calculer de quantité."
      : x.intermittent ? "Ventes irrégulières : la quantité dépend d'hypothèses à confirmer."
      : x.promo ? "Promotion annoncée, non prise en compte par la prévision."
      : "Données, étalonnage et contraintes suffisants pour un calcul.";
  }
  const PRIORITY = ["Rupture actuelle", "Rupture avant réception", "Relevé de stock manquant", "À commander bientôt", "Stock élevé", "Couvert"];
  window.HZ = { REF, DAY, HIST, FUT, STORES, CATS, PRODUCTS, series, dateOf, PRIORITY, WEEK,
    synthetic: "Données synthétiques — prototype de conception, aucune donnée ni décision réelle" };
})();
