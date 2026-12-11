// Données : assistant d'import (dépôt → colonnes → options → résultat) et
// santé des données (découpage, quarantaine, périodes non enregistrées).
import { api } from "../api.js";
import { $, $$, date, empty, esc, icon, num, pct, plural, toast } from "../ui.js";

const STEPS = ["Déposer le fichier", "Associer les colonnes", "Options", "Résultat"];
const HELP = {
  date: "Jour de la vente (un ticket ou un total par jour).",
  product_id: "Code article, référence ou famille de produits.",
  quantity: "Unités vendues ; les retours (négatifs) sont acceptés.",
  store_id: "Laissez vide si vous n'avez qu'un seul magasin.",
  price: "Améliore la prévision et permet de simuler des prix.",
  on_promo: "Indicateur 0/1 ou nombre d'articles en promotion.",
  stock: "Si le stock était à 0, la vente du jour est ignorée (rupture).",
};

export async function render(el, c, alive) {
  const s = c.summary;
  if (s.error) throw new Error(s.error);
  if (!s.has_data) {
    if (c.readOnly) { el.innerHTML = `<div class="card">${empty({ ic: "data", title: "Aucune donnée" })}</div>`; return; }
    return wizard(el, c);
  }
  if (c.params.import === "1" && !c.readOnly) return wizard(el, c);
  el.innerHTML = `<div class="card" style="padding:18px"><div class="skel" style="height:120px"></div></div>`;
  const q = await api.quality(c.space).catch((e) => ({ error: e.message }));
  if (!alive()) return;
  health(el, c, q);
}

// ======================================================================
// Santé des données
// ======================================================================
function health(el, c, q) {
  const s = c.summary;
  const st = s.stats || {};
  const plan = s.plan;
  el.innerHTML = `
    <div class="page-head">
      <div><h1>Données</h1><p>${c.readOnly ? "Espace de démonstration (lecture seule) · créez un espace entreprise pour importer vos ventes."
        : `Fichier <b>${esc(s.upload || "—")}</b> · jours sans vente : <b>${s.missing_days === "unknown" ? "inconnus" : "comptés à zéro"}</b> · jours fériés : <b>${s.holidays === "FR" ? "France" : "aucun"}</b>`}</p></div>
      ${c.readOnly ? "" : `<div class="row wrap"><a class="btn" href="${c.href("data", { import: "1" })}">${icon("upload")}Importer un nouvel historique</a>
        <a class="btn primary" href="${c.href("models")}">${icon("play")}Entraîner</a></div>`}
    </div>

    <div class="kpis">
      <div class="card kpi"><div class="label">${icon("calendar")}Période couverte</div>
        <div class="value num" style="font-size:20px">${date(s.data_start)} → ${date(s.data_end)}</div>
        <div class="foot">${st.days ? `${num(st.days, 0)} jours` : ""}${plan?.profile ? ` · profil ${esc(plan.profile)}` : ""}</div></div>
      <div class="card kpi"><div class="label">${icon("box")}Séries magasin × produit</div>
        <div class="value num">${num(s.n_series, 0)}</div>
        <div class="foot">${st.n_stores ? `${plural(st.n_stores, "magasin", "magasins")} · ${plural(st.n_products, "produit", "produits")}` : ""}</div></div>
      <div class="card kpi"><div class="label">${icon("table")}Lignes</div>
        <div class="value num">${st.rows_out ? num(st.rows_out, 0) : "—"}</div>
        <div class="foot">${st.rows_in ? `depuis ${num(st.rows_in, 0)} lignes déposées` : ""}</div></div>
      <div class="card kpi"><div class="label">${icon("info")}Jours à zéro vente</div>
        <div class="value num">${pct(st.zero_share)}</div>
        <div class="foot">${st.stockout_days != null ? `${num(st.stockout_days, 0)} jours de rupture ignorés` : "pas de colonne stock"}</div></div>
    </div>

    ${plan ? timeline(plan) : ""}
    ${s.notes?.length ? `<div class="card" style="margin-bottom:16px"><div class="card-head"><h2>Notes d'import</h2></div>
      <div class="card-body"><ul class="small" style="margin:0;padding-left:18px">${s.notes.map((n) => `<li>${esc(n)}</li>`).join("")}</ul></div></div>` : ""}

    ${q.error ? `<div class="card"><div class="card-body small muted">${icon("info")} Audit qualité indisponible : ${esc(q.error)}</div></div>` : `
    <div class="grid g-2" style="margin-bottom:16px;align-items:start">
      ${unreliableCard(q, c)}
      ${quarantineIntro(q, c)}
    </div>
    ${qualityTable(q, c)}`}`;

  if (q.error) return;
  wireQuality(el, c, q);
}

function timeline(plan) {
  const span = (a) => (new Date(a[1]) - new Date(a[0])) / 864e5 + 1;
  const tr = span(plan.train), va = span(plan.validation), te = span(plan.test);
  const tot = tr + va + te;
  return `<div class="card" style="margin-bottom:16px">
    <div class="card-head"><div><h2>Découpage chronologique</h2><div class="sub">Le modèle apprend sur le passé, est choisi sur la validation, puis jugé une seule fois sur le test — jamais l'inverse.</div></div></div>
    <div class="card-body">
      <div class="timeline">
        <div class="tr" style="flex:${tr / tot}">Apprentissage</div>
        <div class="va" style="flex:${Math.max(va / tot, 0.09)}">Validation</div>
        <div class="te" style="flex:${Math.max(te / tot, 0.09)}">Test</div>
      </div>
      <div class="row between xs muted num" style="margin-top:6px"><span>${date(plan.train[0])}</span><span>${date(plan.validation[0])}</span><span>${date(plan.test[0])}</span><span>${date(plan.test[1])}</span></div>
    </div></div>`;
}

function unreliableCard(q, c) {
  const total = q.collapsed_total || 0, applied = q.unreliable_applied || 0;
  return `<div class="card">
    <div class="card-head"><div><h2>Périodes non enregistrées</h2><div class="sub">Mois où les ventes s'effondrent puis reviennent : panne de caisse, export incomplet…</div></div>
      ${total ? applied ? `<span class="badge good">${icon("good")}Écartées</span>` : `<span class="badge warning">${icon("warning")}À décider</span>` : `<span class="badge good">${icon("good")}Aucune</span>`}</div>
    <div class="card-body">
      ${total ? `<p class="small">${plural(total, "période détectée", "périodes détectées")} touchant ${plural(q.collapsed_series, "série", "séries")}.
        ${applied ? `<b>${num(applied, 0)}</b> sont actuellement ignorées (ni apprises, ni évaluées).` : "Elles sont pour l'instant traitées comme de vraies ventes à zéro."}</p>
        <div class="table-wrap" style="max-height:220px;margin-top:10px"><table class="t"><thead><tr><th>Début</th><th>Fin</th><th class="r">Séries</th></tr></thead>
          <tbody>${q.collapsed_summary.map((r) => `<tr><td>${date(r.start)}</td><td>${date(r.end)}</td><td class="r">${num(r.series, 0)}</td></tr>`).join("")}</tbody></table></div>
        ${q.editable ? `<div class="row" style="margin-top:12px">${applied
          ? `<button class="btn" data-unrel="0">${icon("undo")}Les compter comme des ventes à zéro</button>`
          : `<button class="btn primary" data-unrel="1">${icon("check")}Écarter ces périodes</button>`}</div>` : ""}`
      : `<p class="small muted">Aucune interruption d'enregistrement détectée dans l'historique.</p>`}
    </div></div>`;
}

function quarantineIntro(q, c) {
  const n = q.excluded.length;
  return `<div class="card">
    <div class="card-head"><div><h2>Quarantaine</h2><div class="sub">Séries exclues de l'apprentissage parce que leurs chiffres sont incohérents.</div></div>
      ${n ? `<span class="badge warning">${icon("warning")}${num(n, 0)}</span>` : `<span class="badge good">${icon("good")}Aucune</span>`}</div>
    <div class="card-body small">
      <p>${q.corrupted.length ? `${plural(q.corrupted.length, "série suspecte", "séries suspectes")} : niveau très éloigné des autres magasins ou saut de niveau brutal.` : "Aucune série suspecte détectée."}
      ${q.inactive.length ? ` ${plural(q.inactive.length, "série inactive", "séries inactives")} (plus de ventes récentes).` : ""}</p>
      <p class="muted" style="margin-top:8px">${q.editable ? "Cochez ou décochez dans le tableau ci-dessous, puis enregistrez. Relancez ensuite l'entraînement." : "Lecture seule dans l'espace de démonstration."}</p>
    </div></div>`;
}

function qualityTable(q, c) {
  const ex = new Set(q.excluded);
  const rows = [...q.rows].sort((a, b) => (b.corrupted - a.corrupted) || (ex.has(b.key) - ex.has(a.key)) || (b.inactive - a.inactive) || (b.median - a.median));
  return `<div class="card">
    <div class="toolbar">
      <h2 class="grow">Toutes les séries</h2>
      <div class="search" style="width:260px">${icon("search")}<input class="input" id="qt-q" placeholder="Filtrer…" aria-label="Filtrer les séries"></div>
      <div class="chips" id="qt-f"><button class="chip on" data-f="">Toutes</button><button class="chip" data-f="flag">À vérifier</button><button class="chip" data-f="ex">En quarantaine</button></div>
      ${q.editable ? `<button class="btn primary" id="qt-save" disabled>${icon("check")}Enregistrer</button>` : ""}
    </div>
    <div class="table-wrap" style="max-height:520px"><table class="t" id="qt">
      <thead><tr>${q.editable ? '<th style="width:40px"><span class="sr-only">Quarantaine</span></th>' : ""}<th>Série</th><th>État</th>
        <th class="r">Médiane / jour</th><th class="r">Max</th><th class="r">Jours à zéro</th><th class="r" title="Niveau rapporté aux autres magasins du même produit">vs autres magasins</th>
        <th class="r" title="Niveau des 90 derniers jours / 90 premiers">Évolution</th><th>Période</th></tr></thead>
      <tbody>${rows.map((r) => `<tr data-key="${esc(r.key)}" data-flag="${r.corrupted || r.inactive ? 1 : 0}">
        ${q.editable ? `<td><input type="checkbox" class="qt-x" ${ex.has(r.key) ? "checked" : ""} aria-label="Mettre ${esc(r.key)} en quarantaine"></td>` : ""}
        <td class="strong">${esc(r.key)}</td>
        <td>${r.corrupted ? `<span class="badge critical">${icon("critical")}Suspecte</span>` : r.inactive ? `<span class="badge info">${icon("clock")}Inactive</span>` : `<span class="badge good">${icon("good")}Normale</span>`}
          ${ex.has(r.key) ? ` <span class="badge warning">${icon("shield")}Quarantaine</span>` : ""}</td>
        <td class="r">${num(r.median)}</td><td class="r">${num(r.max)}</td><td class="r">${pct(r.zero_share, 0)}</td>
        <td class="r">${r.level_vs_peers == null ? "—" : "×" + num(r.level_vs_peers, 1)}</td>
        <td class="r">${r.growth_ratio == null ? "—" : "×" + num(r.growth_ratio, 1)}</td>
        <td class="xs muted nowrap">${r.start ? `${date(r.start)} → ${date(r.end)}` : ""}</td></tr>`).join("")}</tbody></table></div>
  </div>`;
}

function wireQuality(el, c, q) {
  let filter = "";
  const apply = () => {
    const w = ($("#qt-q", el)?.value || "").toLowerCase();
    $$("#qt tbody tr", el).forEach((tr) => {
      const x = tr.querySelector(".qt-x");
      const ok = tr.dataset.key.toLowerCase().includes(w) && (!filter || (filter === "flag" ? tr.dataset.flag === "1" : x ? x.checked : q.excluded.includes(tr.dataset.key)));
      tr.classList.toggle("hidden", !ok);
    });
  };
  $("#qt-q", el)?.addEventListener("input", apply);
  $("#qt-f", el)?.addEventListener("click", (e) => {
    const b = e.target.closest("[data-f]");
    if (!b) return;
    filter = b.dataset.f;
    $$("#qt-f .chip", el).forEach((x) => x.classList.toggle("on", x === b));
    apply();
  });
  const save = $("#qt-save", el);
  const current = () => $$(".qt-x", el).filter((x) => x.checked).map((x) => x.closest("tr").dataset.key);
  const initial = JSON.stringify([...q.excluded].sort());
  el.addEventListener("change", (e) => {
    if (e.target.classList.contains("qt-x") && save) save.disabled = JSON.stringify(current().sort()) === initial;
  });
  save?.addEventListener("click", async () => {
    save.disabled = true;
    try {
      const keys = current();
      await api.setExclusions(c.space, keys);
      toast("Quarantaine enregistrée", `${plural(keys.length, "série exclue", "séries exclues")}. Relancez l'entraînement pour en tenir compte.`, 6000);
      await c.reloadSummary();
      await c.refresh();
    } catch (err) { toast("Enregistrement impossible", err.message); save.disabled = false; }
  });
  $$("[data-unrel]", el).forEach((b) => b.addEventListener("click", async () => {
    b.disabled = true;
    try {
      const r = await api.setUnreliable(c.space, b.dataset.unrel === "1");
      toast(r.applied ? "Périodes écartées" : "Périodes réintégrées", "Relancez l'entraînement pour en tenir compte.", 6000);
      await c.reloadSummary();
      await c.refresh();
    } catch (err) { toast("Action impossible", err.message); b.disabled = false; }
  }));
}

// ======================================================================
// Assistant d'import
// ======================================================================
function wizard(el, c) {
  const w = { step: 0, up: null, mapping: {}, missing_days: "zero", holidays: "FR", result: null };
  const s = c.summary;

  const stepper = () => `<div class="stepper" aria-label="Étapes">${STEPS.map((x, i) =>
    `<div class="step ${i === w.step ? "on" : i < w.step ? "done" : ""}" ${i === w.step ? 'aria-current="step"' : ""}><span class="n">${i < w.step ? icon("check") : i + 1}</span><span class="lbl">${x}</span></div>`).join("")}</div>`;

  const frame = (body) => {
    el.innerHTML = `<div class="page-head"><div><h1>${s.has_data ? "Importer un nouvel historique" : "Importer l'historique des ventes"}</h1>
      <p>Export de caisse ou de l'ERP en CSV · une ligne par vente ou par total journalier · ${s.has_data ? "remplace les données actuelles de l'espace" : "idéalement 2 ans ou plus"}</p></div>
      ${s.has_data ? `<a class="btn ghost" href="${c.href("data")}">${icon("x")}Annuler</a>` : ""}</div>
      ${stepper()}<div id="wz"></div>`;
    $("#wz", el).innerHTML = body;
    return $("#wz", el);
  };

  const step0 = () => {
    const box = frame(`<div class="card"><div class="card-body">
      <label class="drop" id="drop" tabindex="0">
        <input type="file" id="file" accept=".csv,.txt,text/csv" class="sr-only">
        <div class="ill space-avatar" style="width:52px;height:52px;border-radius:14px">${icon("upload", "xl")}</div>
        <h2>Glissez votre fichier CSV ici</h2>
        <p class="muted">ou <span style="color:var(--accent);font-weight:600">parcourez vos fichiers</span> · séparateur virgule, point-virgule ou tabulation · jusqu'à 1 Go</p>
      </label>
      <div id="up-prog" class="hidden" style="margin-top:16px"><div class="row between small"><span id="up-name"></span><span id="up-pct" class="num"></span></div>
        <div class="progress" style="margin-top:6px"><span id="up-bar" style="width:0"></span></div></div>
      <div class="grid g-3" style="margin-top:20px">
        ${[["Colonnes obligatoires", "Date, produit, quantité vendue."], ["Colonnes utiles", "Magasin, prix, promotion, stock de fin de journée."],
          ["Vos données restent ici", "Elles sont stockées dans l'espace de l'entreprise, sur cette machine, jamais ailleurs."]]
          .map(([t, d]) => `<div class="small"><div class="strong">${t}</div><div class="muted">${d}</div></div>`).join("")}
      </div></div></div>`);
    const drop = $("#drop", box), inp = $("#file", box);
    const go = async (file) => {
      if (!file) return;
      $("#up-prog", box).classList.remove("hidden");
      $("#up-name", box).textContent = `${file.name} · ${(file.size / 1e6).toLocaleString("fr-FR", { maximumFractionDigits: 1 })} Mo`;
      drop.style.pointerEvents = "none";
      try {
        w.up = await api.upload(c.space, file, (f) => {
          $("#up-bar", box).style.width = `${Math.round(f * 100)}%`;
          $("#up-pct", box).textContent = f < 1 ? `${Math.round(f * 100)} %` : "Lecture…";
        });
        w.mapping = { ...w.up.mapping };
        w.step = 1; step1();
      } catch (e) {
        toast("Dépôt impossible", e.message, 7000);
        drop.style.pointerEvents = "";
        $("#up-prog", box).classList.add("hidden");
      }
    };
    inp.addEventListener("change", () => go(inp.files[0]));
    drop.addEventListener("keydown", (e) => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); inp.click(); } });
    ["dragenter", "dragover"].forEach((t) => drop.addEventListener(t, (e) => { e.preventDefault(); drop.classList.add("over"); }));
    ["dragleave", "drop"].forEach((t) => drop.addEventListener(t, (e) => { e.preventDefault(); drop.classList.remove("over"); }));
    drop.addEventListener("drop", (e) => go(e.dataTransfer.files[0]));
  };

  const step1 = () => {
    const u = w.up;
    const box = frame(`<div class="card" style="margin-bottom:16px">
        <div class="card-head"><div><h2>Associez vos colonnes</h2><div class="sub">${esc(u.filename)} · ${num(u.rows, 0)} lignes · ${u.columns.length} colonnes · nous avons pré-rempli ce que nous avons reconnu</div></div></div>
        <div class="card-body"><div class="map-grid">
          ${u.fields.map((f) => `<label class="field">${esc(f.label.replace(" (facultatif)", ""))}${f.required ? '<span class="req" aria-hidden="true">*</span>' : '<span class="hint">facultatif</span>'}
            <select class="select" data-field="${f.key}" ${f.required ? "required" : ""}>
              <option value="">${f.required ? "— choisir —" : "— aucune —"}</option>
              ${u.columns.map((col) => `<option ${w.mapping[f.key] === col ? "selected" : ""}>${esc(col)}</option>`).join("")}
            </select><span class="hint">${HELP[f.key] || ""}</span></label>`).join("")}
        </div><div id="map-err" class="small" style="color:var(--critical-ink);margin-top:10px"></div></div>
      </div>
      <div class="card" style="margin-bottom:16px"><div class="card-head"><div><h2>Aperçu</h2><div class="sub">8 premières lignes · colonnes associées surlignées</div></div></div>
        <div class="card-body flush"><div class="table-wrap" id="pv"></div></div></div>
      <div class="row between"><button class="btn" id="back">${icon("left")}Changer de fichier</button>
        <button class="btn primary" id="next">Continuer${icon("right")}</button></div>`);
    const pv = () => {
      const used = new Map(Object.entries(w.mapping).filter(([, v]) => v).map(([k, v]) => [v, k]));
      const lbl = Object.fromEntries(u.fields.map((f) => [f.key, f.label.replace(" (facultatif)", "")]));
      $("#pv", box).innerHTML = `<table class="t"><thead><tr>${u.columns.map((col) => `<th style="${used.has(col) ? "color:var(--accent)" : ""}">${esc(col)}${used.has(col) ? `<div class="xs" style="font-weight:500">→ ${esc(lbl[used.get(col)])}</div>` : ""}</th>`).join("")}</tr></thead>
        <tbody>${u.preview.map((r) => `<tr>${u.columns.map((col) => `<td class="nowrap" style="${used.has(col) ? "background:var(--accent-soft)" : "color:var(--ink-3)"}">${esc(r[col])}</td>`).join("")}</tr>`).join("")}</tbody></table>`;
    };
    pv();
    $$("[data-field]", box).forEach((sel) => sel.addEventListener("change", () => { w.mapping[sel.dataset.field] = sel.value || null; pv(); }));
    $("#back", box).addEventListener("click", () => { w.step = 0; step0(); });
    $("#next", box).addEventListener("click", () => {
      const miss = u.fields.filter((f) => f.required && !w.mapping[f.key]).map((f) => f.label);
      const vals = Object.values(w.mapping).filter(Boolean);
      const dup = vals.filter((v, i) => vals.indexOf(v) !== i);
      if (miss.length) { $("#map-err", box).textContent = `Champ(s) obligatoire(s) manquant(s) : ${miss.join(", ")}.`; return; }
      if (dup.length) { $("#map-err", box).textContent = `La colonne « ${dup[0]} » est associée à plusieurs champs.`; return; }
      w.step = 2; step2();
    });
  };

  const step2 = () => {
    const box = frame(`<div class="grid g-2" style="margin-bottom:16px;align-items:start">
      <div class="card"><div class="card-head"><div><h2>Jours absents du fichier</h2><div class="sub">Un couple magasin × produit n'apparaît pas certains jours. Que s'est-il passé ?</div></div></div>
        <div class="card-body stack tight">
          <label class="choice"><input type="radio" name="md" value="zero" ${w.missing_days === "zero" ? "checked" : ""}><div><div class="strong">Aucune vente ce jour-là</div>
            <div class="small muted">Cas habituel d'un export de tickets : pas de ligne = rien de vendu. Compté comme 0.</div></div></label>
          <label class="choice"><input type="radio" name="md" value="unknown" ${w.missing_days === "unknown" ? "checked" : ""}><div><div class="strong">Information inconnue</div>
            <div class="small muted">Export partiel, magasin fermé, rupture non tracée… Ces jours sont ignorés plutôt que comptés à 0.</div></div></label>
        </div></div>
      <div class="card"><div class="card-head"><div><h2>Calendrier</h2><div class="sub">Les jours fériés modifient la fréquentation.</div></div></div>
        <div class="card-body stack tight">
          <label class="choice"><input type="radio" name="hol" value="FR" ${w.holidays === "FR" ? "checked" : ""}><div><div class="strong">Jours fériés français</div>
            <div class="small muted">Pris en compte comme facteur explicatif.</div></div></label>
          <label class="choice"><input type="radio" name="hol" value="none" ${w.holidays === "none" ? "checked" : ""}><div><div class="strong">Aucun</div>
            <div class="small muted">Magasins hors de France, ou calendrier non pertinent.</div></div></label>
        </div></div>
      </div>
      <div class="row between"><button class="btn" id="back">${icon("left")}Retour aux colonnes</button>
        <button class="btn primary" id="next">${icon("check")}Importer et analyser</button></div>`);
    $$("input[name=md]", box).forEach((r) => r.addEventListener("change", () => { w.missing_days = r.value; }));
    $$("input[name=hol]", box).forEach((r) => r.addEventListener("change", () => { w.holidays = r.value; }));
    $("#back", box).addEventListener("click", () => { w.step = 1; step1(); });
    $("#next", box).addEventListener("click", async () => {
      box.innerHTML = `<div class="card"><div class="empty"><div class="spinner" style="width:32px;height:32px;color:var(--accent)"></div>
        <h2>Import et contrôle qualité en cours</h2><p>Agrégation par jour, vérification des dates, détection des séries incohérentes et des périodes non enregistrées.
        ${w.up.rows > 1e6 ? "Pour un fichier de cette taille, comptez environ une minute." : ""}</p>
        <div class="progress indet" style="width:260px"><span></span></div></div></div>`;
      try {
        w.result = await api.importData(c.space, { upload_id: w.up.upload_id, mapping: w.mapping, missing_days: w.missing_days, holidays: w.holidays });
        await c.reloadSummary();
        w.step = 3; step3();
      } catch (e) {
        toast("Import refusé", e.message, 9000);
        w.step = 2; step2();
        const err = document.createElement("div");
        err.className = "banner critical";
        err.innerHTML = `${icon("critical", "lg")}<div><b>Import refusé</b><div class="small">${esc(e.message)}</div></div>`;
        $("#wz", el).prepend(err);
      }
    });
  };

  const step3 = () => {
    const r = w.result, st = r.stats;
    frame(`<div class="banner accent">${icon("good", "lg")}<div><b>Historique importé : ${num(st.n_series, 0)} séries du ${date(st.start)} au ${date(st.end)}.</b>
        <div class="small">${num(st.rows_in, 0)} lignes lues → ${num(st.rows_out, 0)} jours × séries · profil ${esc(r.plan.profile)}</div></div></div>
      ${timeline(r.plan)}
      <div class="grid g-3" style="margin-bottom:16px">
        <div class="card kpi"><div class="label">${icon("critical")}Séries suspectes</div><div class="value num">${num(r.corrupted.length, 0)}</div>
          <div class="foot">${r.corrupted.length ? "proposées en quarantaine" : "aucune"}</div></div>
        <div class="card kpi"><div class="label">${icon("clock")}Séries inactives</div><div class="value num">${num(r.inactive.length, 0)}</div>
          <div class="foot">plus de ventes récentes</div></div>
        <div class="card kpi"><div class="label">${icon("warning")}Périodes non enregistrées</div><div class="value num">${num(r.collapsed, 0)}</div>
          <div class="foot">${r.collapsed ? "à valider dans Données" : "aucune"}</div></div>
      </div>
      ${r.notes?.length ? `<div class="card" style="margin-bottom:16px"><div class="card-head"><h2>Ce que nous avons fait</h2></div>
        <div class="card-body"><ul class="small" style="margin:0;padding-left:18px">${r.notes.map((n) => `<li>${esc(n)}</li>`).join("")}</ul></div></div>` : ""}
      <div class="row between wrap"><a class="btn" href="${c.href("data")}">${icon("data")}Vérifier la santé des données</a>
        <button class="btn primary" id="train">${icon("play")}Lancer l'entraînement</button></div>`);
    $("#train", el).addEventListener("click", async (e) => {
      e.currentTarget.disabled = true;
      try {
        await api.train(c.space);
        toast("Entraînement lancé", "Il tourne en tâche de fond ; vous serez prévenu à la fin.");
        await c.reloadSummary();
        c.go("models");
      } catch (err) { toast("Lancement impossible", err.message); e.currentTarget.disabled = false; }
    });
  };

  step0();
}
