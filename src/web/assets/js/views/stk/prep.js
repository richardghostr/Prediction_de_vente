// M06-L05 : préparation des données de stock et imports (déplacés vers « Données et modèles », D-M06-52). Repris de
// M05-L09/L10 sans changement de règle ; ajout : retour à la référence d'origine après une saisie (P-14).
import { api } from "../../api.js";
import { $, $$, empty, esc, icon, num, skeleton, storeName, toast, toastError } from "../../ui.js";
import { plur, TABLE_LABEL } from "./common.js";
import { parseRef } from "../../stock_queue.js";
import { choiceLabel, fieldHelp, fieldLabel, groupFields } from "../../inv_fields.js";

// ---------------------------------------------------------------- préparation des données
export async function preparation(body, c, alive, s) {
  body.innerHTML = skeleton(2);
  const [d, cfg, sch] = await Promise.all([api.inv.readiness(c.space), api.inv.settings(c.space).catch((e) => ({ error: e })), api.inv.schema(c.space)]);
  if (!alive()) return;
  const set = cfg.settings || {};
  const days = ["lundi", "mardi", "mercredi", "jeudi", "vendredi", "samedi", "dimanche"];
  body.innerHTML = `
    <div class="grid g-2">
      <div class="card"><div class="card-head"><div><h2>Ce qui permet le calcul</h2><div class="sub">${esc(d.note)}</div></div></div>
        <div class="card-body"><ul class="list">${d.checks.map((k) => `<li class="list-item">${icon(k.ok ? "good" : "warning")} <span>${esc(k.text)}</span></li>`).join("")}</ul>
        ${d.reasons.length ? `<h3>Pourquoi certains calculs sont indisponibles</h3>${d.reasons.map((x) => `<div class="alert ${x.level === "C" ? "serious" : "warning"}"><div>
          <div class="t">${esc(x.text)} · <span class="num">${num(x.count, 0)}</span> produit${x.count >= 2 ? "s" : ""}</div>
          ${x.missing ? `<div class="small">Information manquante : ${esc(x.missing)}</div>` : ""}
          <div class="small">${x.user_fixable ? `Action : ${esc(x.next_action)}${x.form ? ` · <button class="btn ghost sm" data-form="${esc(x.form)}">Formulaire</button>` : ""}` : `Limite du moteur ou de l'historique : ${esc(x.next_action || "aucune action de votre part ne la lève")}`}</div></div></div>`).join("")}`
          : d.computed ? '<p class="small">Aucun motif d\'indisponibilité dans le dernier calcul.</p>' : '<p class="small muted">Les motifs apparaissent après un premier calcul.</p>'}</div></div>
      <div class="card"><div class="card-head"><div><h2>Réglages de commande</h2><div class="sub">${esc(cfg.description?.text || s.settings?.text || "")}</div></div></div>
        <div class="card-body">${c.canWrite ? `<form id="stk-settings" class="stack">
          <label class="small">Révision des commandes<select class="select" name="review">
            <option value="periodique" ${set.review !== "continue" ? "selected" : ""}>Une fois par semaine</option>
            <option value="continue" ${set.review === "continue" ? "selected" : ""}>Dès que nécessaire (continue)</option></select></label>
          <label class="small">Jour de commande<select class="select" name="review_weekday">${days.map((x, i) => `<option value="${i}" ${set.review_weekday === i ? "selected" : ""}>${x}</option>`).join("")}</select></label>
          <label class="small">En cas de rupture<select class="select" name="stock_mode">
            <option value="ventes_perdues" ${set.stock_mode !== "commandes_en_attente" ? "selected" : ""}>la vente est perdue</option>
            <option value="commandes_en_attente" ${set.stock_mode === "commandes_en_attente" ? "selected" : ""}>le client attend (commande en attente)</option></select></label>
          <label class="small">Réentraîner le modèle tous les… (jours, facultatif)<input class="input" name="refit_every_days" type="number" min="7" max="365" value="${set.refit_every_days ?? ""}"></label>
          <p class="xs muted">Niveau de service visé : ${num(cfg.qualified_level ?? 0.9, 2)} (seul niveau qualifié, non modifiable).</p>
          <div><button class="btn primary sm" type="submit">${icon("check")}Enregistrer</button></div></form>`
          : '<p class="small muted">Consultation seule : seuls les analystes et administrateurs modifient les réglages.</p>'}
          ${cfg.history?.length ? `<details><summary>Historique (${num(cfg.history.length, 0)})</summary><ul class="xs">${cfg.history.slice().reverse().map((h) => `<li>${esc(h.at || h.updated_at || "")} · ${esc(h.by || h.author || "")} · révision ${esc(h.revision ?? "")}</li>`).join("")}</ul></details>` : ""}
        </div></div>
    </div>
    <div class="card" style="margin-top:16px" id="stk-entry-card"><div class="card-head"><div><h2>Saisie manuelle</h2><div class="sub">Une saisie est une information nouvelle, datée et attribuée ; elle n'efface jamais l'historique.</div></div></div>
      <div class="card-body">${c.canWrite ? entryForm(sch, c.params.form, parseRef(c.params.from)) : '<p class="small muted">Consultation seule.</p>'}</div></div>`;
  $$("[data-form]", body).forEach((b) => b.addEventListener("click", () => c.go("stocks", { tab: "preparation", form: b.dataset.form, ...(c.params.from ? { from: c.params.from } : {}) })));
  if (c.params.form) $("#stk-entry-card", body)?.scrollIntoView({ block: "start" });
  const sf = $("#stk-settings", body);
  if (sf) {
    sf.addEventListener("submit", async (e) => {
      e.preventDefault();
      const f = Object.fromEntries(new FormData(sf).entries());
      const payload = { review: f.review, stock_mode: f.stock_mode, review_weekday: f.review === "periodique" ? Number(f.review_weekday) : null,
        review_period_days: f.review === "periodique" ? 7 : null, refit_every_days: f.refit_every_days ? Number(f.refit_every_days) : null };
      try { await api.inv.saveSettings(c.space, payload); toast("Réglages enregistrés", "Les recommandations existantes sont désormais signalées périmées.", 4200, "good"); c.refresh ? c.refresh() : null; }
      catch (err) { toastError(err, "enregistrer les réglages"); }
    });
  }
  wireEntry(body, c, sch);
}

// P-14 : `from` = référence d'où vient l'utilisateur (magasin|produit) ; magasin et produit sont pré-remplis et un
// lien ramène à sa fiche après l'enregistrement (la file et ses filtres sont dans l'historique du navigateur).
function entryForm(sch, selected, from) {
  const tables = sch.manual_tables.filter((t) => sch.tables[t]);
  const t = tables.includes(selected) ? selected : tables[0];
  const fields = sch.tables[t].fields.filter((f) => !["organization_id", "known_at", "source"].includes(f.name));
  return `<form id="stk-entry" class="stack">
    <label class="small">Type d'information<select class="select" name="__table">${tables.map((x) => `<option value="${x}" ${x === t ? "selected" : ""}>${esc(TABLE_LABEL[x] || sch.tables[x].label)}</option>`).join("")}</select></label>
    ${groupFields(fields).map((g) => `<fieldset class="inv-group"><legend>${esc(g.label)}</legend>
    <div class="map-grid" style="grid-template-columns:repeat(auto-fit,minmax(200px,1fr));gap:8px">
    ${g.fields.map((f) => { const id = `inv-${esc(f.name)}`; return `<div class="inv-field"><label class="small" for="${id}">${esc(fieldLabel(f.name))}${f.required ? ' <span class="req" aria-hidden="true">*</span><span class="sr-only"> (obligatoire)</span>' : ""}</label>
      ${f.choices ? `<select class="select" id="${id}" name="${esc(f.name)}" ${f.required ? "required" : ""} aria-describedby="${id}-h"><option value="">${f.required ? "Choisir…" : "Non renseigné"}</option>${f.choices.map((ch) => `<option value="${esc(ch)}">${esc(choiceLabel(f.name, ch))}</option>`).join("")}</select>`
        : `<input class="input" id="${id}" name="${esc(f.name)}" ${f.type === "date" ? 'type="date"' : f.type === "decimal" ? 'inputmode="decimal"' : ""} ${f.required ? "required" : ""} aria-describedby="${id}-h" value="${esc(from && f.name === "store_id" ? from.store : from && f.name === "product_id" ? from.product : "")}">`}
      <span class="xs muted" id="${id}-h">${esc(fieldHelp(f.name, f.description || ""))}</span></div>`; }).join("")}
    </div></fieldset>`).join("")}
    <p class="xs muted"><span class="req" aria-hidden="true">*</span> obligatoire. Les codes techniques restent visibles en mode Expert dans l'aperçu d'un fichier.</p>
    <label class="small">Motif (facultatif)<input class="input" name="__reason" maxlength="300"></label>
    <p class="xs muted">Une case vide reste inconnue : elle n'est jamais enregistrée comme 0.</p>
    <div><button class="btn primary sm" type="submit">${icon("check")}Enregistrer la saisie</button> <span class="small" id="stk-entry-out" role="status" aria-live="polite"></span></div></form>
    ${from ? `<p class="small">Saisie pour <b>${esc(from.product)}</b> · ${esc(storeName(from.store))}. <a href="#" data-back-ref>Revenir à sa fiche sans enregistrer</a></p>` : ""}`;
}

// M06-L09 (L09-A C) : suggestions de magasins et de produits DE CET ESPACE (recherches serveur bornées, droits de
// lecture vérifiés) ; la valeur reste saisie librement et envoyée telle quelle (casse, zéros initiaux, Unicode).
// Une suggestion n'identifie rien d'office : c'est une aide à la frappe, la validation reste celle de M05.
export function suggest(f, c) {
  const pairs = [["store_id", "inv-sugg-store"], ["product_id", "inv-sugg-product"]];
  for (const [name, id] of pairs) {
    const inp = f.elements[name];
    if (!inp || inp.tagName !== "INPUT") continue;
    const dl = document.createElement("datalist");
    dl.id = id;
    f.append(dl);
    inp.setAttribute("list", id);
    inp.setAttribute("autocomplete", "off");
    inp.setAttribute("spellcheck", "false");
    let t = 0, seq = 0;
    inp.addEventListener("input", () => {
      clearTimeout(t);
      const q = inp.value.trim(), my = ++seq;
      t = setTimeout(async () => {
        let vals = [];
        try {
          if (name === "store_id") vals = (await api.storeSearch(c.space, q, 20)).stores || [];
          else {
            const store = f.elements.store_id?.value.trim() || undefined;
            const r = await api.inv.items(c.space, { q: q || undefined, store, size: 20 });
            vals = [...new Set((r.rows || []).map((x) => String(x.product_id)))];
          }
        } catch { vals = []; }              // suggestions facultatives : la saisie manuelle reste possible
        if (my !== seq) return;             // réponse tardive : ignorée
        dl.replaceChildren(...vals.slice(0, 20).map((v) => { const o = document.createElement("option"); o.value = v; return o; }));
      }, 200);
    });
  }
}

function wireEntry(body, c, sch) {
  const f = $("#stk-entry", body);
  if (!f) return;
  f.__table.addEventListener("change", () => c.go("stocks", { tab: "preparation", form: f.__table.value, ...(c.params.from ? { from: c.params.from } : {}) }));
  // retour EXACT à la file d'origine (filtres, tri, page, référence) mémorisé par la fiche ; à défaut, la fiche seule
  const back = () => {
    let ret = null;
    try { ret = JSON.parse(sessionStorage.getItem("horizon.stkReturn") || "null"); } catch { /* */ }
    if (ret && ret.from === c.params.from && typeof ret.hash === "string" && ret.hash.startsWith("#/")) location.hash = ret.hash;
    else c.go("stocks", { tab: "produits", p: c.params.from });
  };
  $("[data-back-ref]", body)?.addEventListener("click", (e) => { e.preventDefault(); back(); });
  suggest(f, c);
  f.addEventListener("submit", async (e) => {
    e.preventDefault();
    const values = {};
    for (const [k, v] of new FormData(f).entries()) if (!k.startsWith("__") && v !== "") values[k] = v;
    const out = $("#stk-entry-out", body);
    try {
      const r = await api.inv.entry(c.space, { table: f.__table.value, values, reason: f.__reason.value || null });
      out.innerHTML = `<span class="badge good">${r.status === "deja_importe" ? "Déjà connue" : "Enregistrée"}</span> ${issues(r)}
        ${c.params.from ? ` <a href="#" data-back-after>Revenir à la fiche</a> <span class="xs muted">(les recommandations affichées restent celles du dernier calcul ; elles sont signalées périmées)</span>` : ""}`;
      $("[data-back-after]", out)?.addEventListener("click", (ev) => { ev.preventDefault(); back(); });
    } catch (err) {
      out.innerHTML = `<span class="badge serious">Refusée</span> ${esc(err.message)}`;
    }
  });
}

const issues = (r) => (r.issues || []).map((i) => `<div class="xs">${esc(i.message)}${i.count ? ` (${num(i.count, 0)})` : ""}</div>`).join("");

// ---------------------------------------------------------------- imports
export async function imports(body, c, alive) {
  body.innerHTML = skeleton(2);
  const [d, sch] = await Promise.all([api.inv.imports(c.space), api.inv.schema(c.space)]);
  if (!alive()) return;
  body.innerHTML = `
    <div class="card"><div class="card-head"><div><h2>Importer un fichier de stock</h2><div class="sub">CSV ou Excel · une table par fichier · rien n'est publié avant votre confirmation · un fichier de ventes ne devient jamais un inventaire</div></div></div>
      <div class="card-body">${c.canWrite ? `<form id="stk-up" class="row wrap" style="gap:8px;align-items:end">
        <label class="small">Ce fichier contient<select class="select" name="kind" required>${Object.entries(sch.tables).map(([k, t]) => `<option value="${k}" ${k === c.params.kind ? "selected" : ""}>${esc(TABLE_LABEL[k] || t.label)}</option>`).join("")}</select></label>
        <label class="small">Fichier<input class="input" type="file" name="file" accept=".csv,.txt,.tsv,.xlsx,.xlsm" required></label>
        <button class="btn primary sm" type="submit">${icon("upload")}Aperçu</button></form><div id="stk-prev"></div>`
        : '<p class="small muted">Consultation seule : l\'import est réservé aux analystes et administrateurs.</p>'}</div></div>
    <div class="card" style="margin-top:16px"><div class="card-head"><div><h2>Historique</h2><div class="sub">Contrat ${esc(d.contract)} · chaque lot est immuable ; un réimport identique ne crée aucun doublon</div></div></div>
      ${d.journal.length ? `<div class="table-wrap"><table class="t"><caption class="sr-only">Historique des imports de stock</caption><thead><tr><th>Date</th><th>Action</th><th>Table</th><th>Par</th><th>Résultat</th><th class="r">Lignes</th></tr></thead>
        <tbody>${d.journal.map((j) => `<tr><td class="xs">${esc(j.at)}</td><td>${esc(j.action)}</td><td>${esc(TABLE_LABEL[j.table] || j.table)}</td><td class="xs">${esc(j.by || "")}</td>
          <td>${esc(j.status || "")}</td><td class="r">${j.accepted == null ? "" : num(j.accepted, 0)}</td></tr>`).join("")}</tbody></table></div>`
        : `<div class="card-body">${empty({ ic: "upload", title: "Aucun import", text: "Aucune donnée de stock n'a encore été importée ni saisie." })}</div>`}</div>`;
  const f = $("#stk-up", body);
  if (!f) return;
  f.addEventListener("submit", async (e) => {
    e.preventDefault();
    const out = $("#stk-prev", body);
    out.innerHTML = skeleton(1);
    try {
      const p = await api.inv.preview(c.space, f.kind.value, f.file.files[0]);
      out.innerHTML = previewHtml(p, c.expert);
      wirePublish(out, c, p);
    } catch (err) {
      out.innerHTML = `<div class="banner warning">${icon("warning")}<div>${esc(err.message)}</div></div>`;
    }
  });
}

function previewHtml(p, expert = false) {
  const prop = Object.fromEntries((p.proposal || []).map((x) => [x.field, x]));
  return `<div style="margin-top:12px"><p class="small"><b>${esc(p.label)}</b> · ${plur(p.rows, "ligne")} lue${p.rows >= 2 ? "s" : ""} · ${p.notes.map(esc).join(" ")}</p>
    <form id="stk-pub" class="stack">
    <div class="table-wrap"><table class="t"><caption class="sr-only">Correspondance des champs du fichier</caption><thead><tr><th>Champ</th><th>Colonne du fichier</th><th>Ou valeur pour toutes les lignes</th><th>Proposition</th></tr></thead>
    <tbody>${p.fields.filter((f) => f.name !== "known_at").map((f) => `<tr><td>${esc(fieldLabel(f.name))}${f.required ? ' <span class="req" aria-hidden="true">*</span><span class="sr-only"> (obligatoire)</span>' : ""}<div class="xs muted">${esc(fieldHelp(f.name, f.description || ""))}</div>${expert ? `<div class="xs mono muted">${esc(f.name)}</div>` : ""}</td>
      <td><select class="select" name="m:${esc(f.name)}"><option value="">—</option>${p.columns.map((col) => `<option ${prop[f.name]?.column === col ? "selected" : ""}>${esc(col)}</option>`).join("")}</select></td>
      <td><input class="input" name="k:${esc(f.name)}" ${f.choices?.length ? `list="stk-ch-${esc(f.name)}"` : ""}>${f.choices?.length ? `<datalist id="stk-ch-${esc(f.name)}">${f.choices.map((x) => `<option value="${esc(x)}">${esc(choiceLabel(f.name, x))}</option>`).join("")}</datalist>` : ""}</td>
      <td class="xs">${prop[f.name] ? `${esc(prop[f.name].level)}${prop[f.name].reason ? ` · ${esc(prop[f.name].reason)}` : ""}` : ""}</td></tr>`).join("")}</tbody></table></div>
    <label class="small">Date de connaissance (si le fichier n'a pas de colonne qui la donne)<select class="select" name="m:known_at"><option value="">—</option>${p.columns.map((col) => `<option ${prop.known_at?.column === col ? "selected" : ""}>${esc(col)}</option>`).join("")}</select>
      <input class="input" name="known_at" type="datetime-local"></label>
    <p class="xs muted">La date de connaissance n'est jamais devinée : elle sert à ne jamais réécrire une décision passée.</p>
    <details><summary>Aperçu des 5 premières lignes</summary><div class="table-wrap"><table class="t"><caption class="sr-only">Aperçu des 5 premières lignes</caption><thead><tr>${p.columns.map((x) => `<th>${esc(x)}</th>`).join("")}</tr></thead>
      <tbody>${p.sample.map((r) => `<tr>${p.columns.map((x) => `<td class="xs">${esc(r[x])}</td>`).join("")}</tr>`).join("")}</tbody></table></div></details>
    <div><button class="btn primary sm" type="submit">${icon("check")}Valider et publier</button></div></form><div id="stk-pub-out" role="status" aria-live="polite"></div></div>`;
}

function wirePublish(out, c, p) {
  const f = $("#stk-pub", out);
  f.addEventListener("submit", async (e) => {
    e.preventDefault();
    const mapping = {}, constants = {};
    let knownAt = null;
    for (const [k, v] of new FormData(f).entries()) {
      if (k.startsWith("m:") && v) mapping[v] = k.slice(2);
      else if (k.startsWith("k:") && v) constants[k.slice(2)] = v;
      else if (k === "known_at" && v) knownAt = v;
    }
    const res = $("#stk-pub-out", out);
    try {
      const r = await api.inv.publish(c.space, { upload_id: p.upload_id, mapping, constants, known_at: knownAt });
      res.innerHTML = `<div class="banner ${r.status === "importe" ? "info" : "warning"}">${icon(r.status === "importe" ? "good" : "info")}<div>
        <b>${r.status === "importe" ? `${plur(r.accepted, "ligne")} publiée${r.accepted >= 2 ? "s" : ""}` : "Déjà importé à l'identique : rien n'a changé"}</b>${r.rejected ? ` · ${plur(r.rejected, "ligne")} rejetée${r.rejected >= 2 ? "s" : ""}` : ""}${issues(r)}</div></div>`;
      f.querySelector("button[type=submit]").disabled = true;
    } catch (err) {
      res.innerHTML = `<div class="banner warning">${icon("warning")}<div><b>Rien n'a été publié.</b> ${esc(err.message)}</div></div>`;
    }
  });
}

