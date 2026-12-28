// « Compléter votre fichier » (page Prévisions) : l'entreprise dépose sa liste de produits (CSV,
// Excel, ZIP) avec une colonne de quantités vide, et récupère le même fichier rempli avec nos
// prévisions. Le fichier déposé n'est pas modifié ; une remarque explique chaque ligne non remplie.
import { api } from "../api.js";
import { $, date, esc, icon, num, plural, toastError } from "../ui.js";

const ACCEPT = ".csv,.txt,.tsv,.zip,.xlsx,.xlsm";
const HORIZONS = [7, 14, 28];

export const fillSlot = () => `<div id="fill-card" style="margin-bottom:16px"></div>`;

export function wireFill(el, c) {
  const box = $("#fill-card", el);
  if (!box) return;
  const editable = c.summary?.kind === "workspace";
  box.innerHTML = `<details class="card" ${c.params?.fill ? "open" : ""}>
    <summary class="card-head" style="cursor:pointer"><div><h2>${icon("upload")} Compléter votre fichier</h2>
      <div class="sub">Déposez votre liste de produits avec une colonne de quantités vide : nous la remplissons avec nos prévisions.</div></div></summary>
    <div class="card-body">
      ${editable ? `
      <div class="row wrap" style="gap:10px;align-items:center;margin-bottom:10px">
        <label class="small" for="fill-h">Pour les lignes sans date :</label>
        <select class="select" id="fill-h">${HORIZONS.map((h) => `<option value="${h}" ${h === (c.horizon || 7) ? "selected" : ""}>${h} prochains jours</option>`).join("")}</select>
        <a class="btn ghost sm" id="fill-tpl" href="${api.fillTemplateUrl(c.space, c.horizon || 7)}" download>${icon("download")}Télécharger un modèle</a>
      </div>
      <label class="drop" id="fill-drop" tabindex="0" style="padding:18px">
        <input type="file" id="fill-file" accept="${ACCEPT}" multiple class="sr-only">
        <div class="strong">${icon("upload")} Déposez votre fichier ici, ou <span style="color:var(--accent)">choisissez-le</span></div>
        <p class="xs muted" style="margin-top:4px">CSV ou Excel, plusieurs fichiers possibles. Une ligne par produit (code ou nom, comme dans vos ventes),
          avec si vous voulez le magasin (vide = tous) et une date ou une période (« du » / « au »). La colonne à remplir est reconnue à son nom
          (« Quantité prévue », « Prévision »…) ; sinon nous en ajoutons une. Une colonne de commande (« Qté à commander », « Besoin »…) n'est jamais remplie : une prévision de ventes n'est pas une quantité à commander ; nous ajoutons alors une colonne « Prévision de ventes ». Vos autres colonnes, votre mise en forme et vos
          valeurs déjà saisies ne sont jamais modifiées.</p>
      </label>
      <div id="fill-result" style="margin-top:12px"></div>` : `<p class="small muted">Créez l'espace de votre entreprise pour compléter vos propres fichiers.</p>`}
    </div></details>`;
  if (!editable) return;
  const input = $("#fill-file", box), drop = $("#fill-drop", box), sel = $("#fill-h", box), out = $("#fill-result", box);
  sel.addEventListener("change", () => { $("#fill-tpl", box).href = api.fillTemplateUrl(c.space, +sel.value); });
  const send = async (files) => {
    if (!files.length) return;
    drop.classList.add("busy");
    const label = drop.querySelector(".strong").innerHTML;
    drop.querySelector(".strong").innerHTML = `<span class="spinner"></span> Calcul des prévisions pour votre fichier…`;
    try {
      const r = await api.uploadFill(c.space, files.map((f) => ({ file: f, path: f.name })), +sel.value);
      out.innerHTML = report(r, c);
    } catch (e) {
      toastError(e, "compléter ce fichier");
    } finally {
      drop.classList.remove("busy");
      drop.querySelector(".strong").innerHTML = label;
      input.value = "";
    }
  };
  input.addEventListener("change", () => send([...input.files]));
  drop.addEventListener("dragover", (e) => { e.preventDefault(); drop.classList.add("over"); });
  drop.addEventListener("dragleave", () => drop.classList.remove("over"));
  drop.addEventListener("drop", (e) => { e.preventDefault(); drop.classList.remove("over"); send([...e.dataTransfer.files]); });
}

const qty = (v) => num(v, v % 1 ? 1 : 0);

function report(r, c) {
  const done = r.files.filter((f) => !f.problem);
  const filled = done.reduce((s, f) => s + (f.filled || 0), 0);
  const lines = r.files.map((f) => {
    if (f.problem) return `<li><span class="ic warning">${icon("warning")}</span> <b>${esc(f.name)}</b> : ${esc(f.problem)}</li>`;
    const bits = [
      `${plural(f.filled, "ligne remplie", "lignes remplies")} sur ${num(f.rows, 0)}`,
      f.period ? `du ${date(f.period[0])} au ${date(f.period[1])}` : "",
      f.created ? `colonne « ${esc(f.columns.fill)} » ajoutée` : `colonne « ${esc(f.columns.fill)} » remplie`,
      f.kept ? `${plural(f.kept, "valeur déjà saisie gardée", "valeurs déjà saisies gardées")}` : "",
      f.unknown_products ? `${plural(f.unknown_products, "produit inconnu", "produits inconnus")} de vos ventes (${f.examples_unknown.map(esc).join(", ")}${f.unknown_products > f.examples_unknown.length ? "…" : ""})` : "",
      f.unknown_stores ? `${plural(f.unknown_stores, "magasin inconnu", "magasins inconnus")}` : "",
      f.not_forecast > f.unknown_products + f.unknown_stores ? `${plural(f.not_forecast - f.unknown_products - f.unknown_stores, "autre ligne laissée vide", "autres lignes laissées vides")} (voir « Remarque prévision »)` : "",
    ].filter(Boolean);
    const exp = f.expected ? `<div class="xs muted" style="margin-top:3px">Votre colonne « ${esc(f.expected.column)} » : ${qty(f.expected.theirs)} au total sur ${plural(f.expected.rows, "ligne", "lignes")} ; nos prévisions : ${qty(f.expected.ours)} (${f.expected.theirs ? (f.expected.ours >= f.expected.theirs ? "+" : "−") + num(Math.abs(f.expected.ours / f.expected.theirs - 1) * 100, 0) + " %" : "—"}).</div>` : "";
    const cols = c.expert ? `<div class="xs muted mono" style="margin-top:3px">${Object.entries(f.columns).map(([k, v]) => `${k} = ${esc(v)}`).join(" · ")}</div>` : "";
    const warn = f.warning ? `<div class="xs" style="margin-top:3px" data-testid="fill-refused"><span class="ic warning">${icon("warning")}</span> ${esc(f.warning)}</div>` : "";
    return `<li><span class="ic ${f.filled ? "good" : "warning"}">${icon(f.filled ? "good" : "warning")}</span> <b>${esc(f.name)}</b> : ${bits.join(" ; ")}.${warn}${exp}${cols}</li>`;
  }).join("");
  const notes = (r.notes || []).map((n) => `<li><span class="ic info">${icon("info")}</span> ${esc(n)}</li>`).join("");
  return `<div class="alert ${filled ? "good" : "warning"}"><span class="ic">${icon(filled ? "good" : "warning")}</span><div>
      <div class="t">${filled ? `${plural(filled, "ligne complétée", "lignes complétées")}` : "Aucune ligne n'a pu être complétée"}</div>
      <div class="d">Ventes connues jusqu'au ${date(r.data_end)} ; lignes sans date : les ${r.horizon} jours suivants. Une colonne « Remarque prévision » explique chaque ligne laissée vide.</div></div></div>
    ${done.some((f) => f.max_day > r.evaluated_horizon) ? `<div class="alert warning" style="margin-top:8px"><span class="ic">${icon("warning")}</span><div><div class="t">Non évalué au-delà de ${r.evaluated_horizon} jours</div>
      <div class="d">Certaines lignes vont jusqu'à ${Math.max(...done.map((f) => f.max_day || 0))} jours après vos dernières ventes ; l'erreur n'a été mesurée que jusqu'à ${r.evaluated_horizon} jours.</div></div></div>` : ""}
    <ul class="small" style="list-style:none;padding:0;margin:10px 0">${lines}${notes}</ul>
    ${r.outputs?.length ? `<a class="btn primary" href="${api.fillDownloadUrl(c.space, r.id)}" download>${icon("download")}Télécharger ${r.outputs.length > 1 ? `les ${r.outputs.length} fichiers (ZIP)` : esc(r.outputs[0])}</a>` : ""}`;
}
