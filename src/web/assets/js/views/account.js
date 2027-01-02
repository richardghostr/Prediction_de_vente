// M06-L09 : Mon compte (tout utilisateur connecté). Profil, préférences, mot de passe et session, droits par rôle.
// Le contenu vient du serveur (`GET /api/account`, `GET /api/account/permissions`) : rien n'est déduit de la
// session du navigateur ni d'un bouton. Les préférences sont celles que l'interface gère déjà, dans ce navigateur ;
// aucune donnée commerciale ni aucun secret n'y est écrit. Le mot de passe n'est jamais conservé.
import { api } from "../api.js";
import { PREF_SCOPE, adminError, allowedFor, groupMatrix, passwordProblem, roleName } from "../admin_logic.js";
import { $, dateTime, esc, icon, isExpert, singleKeys, skeleton, store, toast } from "../ui.js";
import { ACCOUNT_ITEMS } from "../nav.js";

const TABS = ACCOUNT_ITEMS;

function subnav(c, tab) {
  return `<nav class="adm-tabs" aria-label="Rubriques de mon compte">${TABS.map((t) =>
    `<a href="${c.href("account", t.params)}" ${t.params.tab === tab ? 'aria-current="page" class="on"' : ""}>${esc(t.label)}</a>`).join("")}</nav>`;
}

export async function render(el, c, alive) {
  const tab = TABS.some((t) => t.params.tab === c.params.tab) ? c.params.tab : "profil";
  el.innerHTML = `<header class="page-head"><div><h1>Mon compte</h1><p>Vos informations, vos préférences et vos droits. Ces pages ne concernent que vous.</p></div></header>
    ${subnav(c, tab)}<div id="acc-body">${skeleton(2)}</div>`;
  const body = $("#acc-body", el);
  if (tab === "preferences") return preferences(body, c);
  let acc;
  try { acc = await api.account(); } catch (e) {
    if (!alive() || e?.aborted) return;
    body.innerHTML = `<div class="card"><div class="card-body small" role="alert">${icon("critical")} ${esc(adminError(e))}</div></div>`;
    return;
  }
  if (!alive()) return;
  if (tab === "securite") return security(body, c, acc);
  if (tab === "droits") return rights(body, c, acc, alive);
  return profile(body, c, acc);
}

// ---------------------------------------------------------------------------------------------- profil
function profile(body, c, acc) {
  const u = acc.user;
  const spacesLine = (m) => `${m.spaces} espace${m.spaces > 1 ? "s" : ""} accessible${m.spaces > 1 ? "s" : ""}`;
  body.innerHTML = `
    <section class="card" aria-labelledby="pf-h"><div class="card-head"><div><h2 id="pf-h">Identité</h2>
      <div class="sub">Informations enregistrées par le serveur. Elles ne se modifient pas depuis l'interface dans cette version.</div></div></div>
      <div class="card-body"><dl class="dl">
        <dt>Nom affiché</dt><dd>${esc(u.display_name)}</dd>
        <dt>Adresse électronique</dt><dd class="adm-break">${esc(u.email)}</dd>
        <dt>Compte</dt><dd>${u.status === "active" ? "actif" : "désactivé"}${u.created_at ? ` · créé le ${esc(dateTime(u.created_at))}` : ""}</dd>
        ${u.is_platform_admin ? `<dt>Plateforme</dt><dd>Administrateur de la plateforme : vous pouvez créer des organisations et consulter l'espace de démonstration.</dd>` : ""}
      </dl></div></section>
    <section class="card" style="margin-top:16px" aria-labelledby="org-h"><div class="card-head"><div><h2 id="org-h">Organisations et rôles</h2>
      <div class="sub">Votre rôle est fixé par organisation et vaut pour tous ses espaces.</div></div></div>
      ${acc.memberships.length ? `<div class="table-wrap"><table class="t t-stack"><caption class="sr-only">Vos organisations, vos rôles et vos espaces</caption>
        <thead><tr><th scope="col">Organisation</th><th scope="col">Votre rôle</th><th scope="col">Espaces</th></tr></thead>
        <tbody>${acc.memberships.map((m) => `<tr>
          <th scope="row" data-label="Organisation" class="adm-break">${esc(m.organization_name)}${m.organization_id === c.org?.id ? ' <span class="badge accent">active</span>' : ""}</th>
          <td data-label="Votre rôle">${esc(roleName(m.role))}</td><td data-label="Espaces">${esc(spacesLine(m))}</td></tr>`).join("")}</tbody></table></div>`
        : `<div class="card-body small muted">Vous n'appartenez à aucune organisation pour le moment : demandez une invitation à un administrateur.</div>`}
      <div class="card-body xs muted">L'organisation active est celle de l'espace ouvert. Pour en changer, choisissez un espace d'une autre organisation dans le sélecteur d'espace.</div></section>`;
}

const currentOrg = (c) => c.org?.name || null;

// ---------------------------------------------------------------------------------------------- préférences
function themeNow() {
  try { const t = localStorage.getItem("horizon.theme"); return t === "light" || t === "dark" ? t : "system"; } catch { return "system"; }
}

function preferences(body, c) {
  const reduced = matchMedia("(prefers-reduced-motion: reduce)").matches;
  const th = themeNow();
  const radio = (name, value, label, on) => `<label class="check-row"><input type="radio" name="${name}" value="${value}" ${on ? "checked" : ""}><span>${esc(label)}</span></label>`;
  body.innerHTML = `
    <p class="banner accent small" role="note">${icon("info")}<span>${esc(PREF_SCOPE.browser)} Elles ne contiennent aucune donnée commerciale et ne suivent pas votre compte sur un autre appareil.</span></p>
    <form id="prefs" class="stack" style="gap:16px">
      <fieldset class="card adm-fs"><legend><h2>Apparence</h2></legend><div class="card-body stack tight">
        ${radio("theme", "light", "Thème clair", th === "light")}${radio("theme", "dark", "Thème sombre", th === "dark")}
        ${radio("theme", "system", "Suivre le réglage du système", th === "system")}</div></fieldset>
      <fieldset class="card adm-fs"><legend><h2>Niveau de détail</h2></legend><div class="card-body stack tight">
        ${radio("mode", "simple", "Mode simple : vocabulaire courant, détails techniques repliés", !isExpert())}
        ${radio("mode", "expert", "Mode expert : mêmes pages, colonnes, codes et métriques en plus", isExpert())}</div></fieldset>
      <fieldset class="card adm-fs"><legend><h2>Clavier</h2></legend><div class="card-body stack tight">
        <label class="check-row"><input type="checkbox" name="keys" ${singleKeys.enabled() ? "checked" : ""}><span>Raccourcis à une touche (1 à 4, /, ?, T, H, J, K)<span class="xs muted"> — Ctrl K et Échap restent toujours actifs</span></span></label></div></fieldset>
      <section class="card" aria-labelledby="mv-h"><div class="card-head"><div><h2 id="mv-h">Animations</h2><div class="sub">${esc(PREF_SCOPE.system)}</div></div></div>
        <div class="card-body small">${reduced ? "Votre système demande de réduire les animations : Horizon les réduit." : "Votre système ne demande pas de réduire les animations. Pour les réduire, activez l'option d'accessibilité de votre système."}</div></section>
    </form>
    <p class="small" role="status" aria-live="polite" id="prefs-state"></p>
    <section class="card" style="margin-top:16px" aria-labelledby="kept-h"><div class="card-head"><div><h2 id="kept-h">Ce que ce navigateur retient</h2></div></div>
      <div class="card-body small"><ul>
        <li>Les préférences ci-dessus, le dernier espace ouvert et l'horizon de prévision affiché.</li>
        <li>Les magasins récemment choisis, pour cet onglet seulement ; ils sont effacés à la déconnexion.</li>
        <li>Jamais votre mot de passe, vos ventes, vos prévisions ni vos stocks.</li></ul>
        <p class="xs muted">Les paramètres d'un espace (jours de fermeture, cycle de commande) et ceux d'une organisation (membres, rôles) sont enregistrés sur le serveur : voir Administration.</p>
        <button type="button" class="btn sm" id="prefs-reset">${icon("undo")}Revenir aux réglages par défaut</button></div></section>`;
  const f = $("#prefs", body), out = $("#prefs-state", body);
  f.addEventListener("change", (e) => {
    const t = e.target;
    if (t.name === "theme") {
      try { if (t.value === "system") localStorage.removeItem("horizon.theme"); else localStorage.setItem("horizon.theme", t.value); } catch { /* */ }
      if (t.value === "system") delete document.documentElement.dataset.theme; else document.documentElement.dataset.theme = t.value;
      window.dispatchEvent(new Event("horizon-prefs"));
      out.textContent = t.value === "system" ? "Thème : réglage du système." : `Thème ${t.value === "dark" ? "sombre" : "clair"} appliqué.`;
    } else if (t.name === "mode") {
      store.set("mode", t.value);
      window.dispatchEvent(new Event("horizon-prefs"));
      out.textContent = t.value === "expert" ? "Mode expert activé." : "Mode simple activé.";
    } else if (t.name === "keys") {
      singleKeys.set(t.checked);
      out.textContent = t.checked ? "Raccourcis à une touche activés." : "Raccourcis à une touche désactivés.";
    }
  });
  $("#prefs-reset", body).addEventListener("click", () => {
    try { ["horizon.theme", "horizon.mode", "horizon.single_keys", "horizon.horizon"].forEach((k) => localStorage.removeItem(k)); } catch { /* */ }
    delete document.documentElement.dataset.theme;
    window.dispatchEvent(new Event("horizon-prefs"));
    toast("Réglages par défaut rétablis", "Thème du système, mode simple, raccourcis à une touche actifs.", 5000, "good");
    c.refresh();
  });
}

// ---------------------------------------------------------------------------------------------- mot de passe et session
function security(body, c, acc) {
  const s = acc.session || {};
  body.innerHTML = `
    <section class="card" aria-labelledby="pw-h"><div class="card-head"><div><h2 id="pw-h">Changer mon mot de passe</h2>
      <div class="sub">Votre mot de passe actuel est demandé. Après le changement, vos sessions sur d'autres appareils ou navigateurs sont fermées ; celle-ci reste ouverte.</div></div></div>
      <form id="pw" class="card-body stack" style="gap:12px;max-width:420px" autocomplete="on" novalidate>
        <input type="text" name="username" autocomplete="username" value="${esc(acc.user.email)}" hidden readonly>
        <label class="field">Mot de passe actuel<input class="input" type="password" name="current" autocomplete="current-password" required maxlength="512"></label>
        <label class="field">Nouveau mot de passe<span class="hint">12 à 128 caractères. Une phrase de plusieurs mots est plus sûre et plus facile à retenir.</span>
          <input class="input" type="password" name="next" autocomplete="new-password" required minlength="12" maxlength="128" aria-describedby="pw-err"></label>
        <label class="field">Confirmer le nouveau mot de passe<input class="input" type="password" name="confirm" autocomplete="new-password" required minlength="12" maxlength="128"></label>
        <p class="small" id="pw-err" role="alert" aria-live="assertive"></p>
        <div><button class="btn primary" type="submit">${icon("shield")}Changer le mot de passe</button></div></form></section>
    <section class="card" style="margin-top:16px" aria-labelledby="se-h"><div class="card-head"><div><h2 id="se-h">Session en cours</h2></div></div>
      <div class="card-body"><dl class="dl">
        <dt>Ouverte le</dt><dd>${esc(dateTime(s.started_at))}</dd>
        <dt>Fin au plus tard</dt><dd>${esc(dateTime(s.expires_at))} (${s.absolute_hours} h après la connexion)</dd>
        <dt>Inactivité</dt><dd>fermée après ${s.idle_minutes} minutes sans activité</dd></dl>
        <div class="row wrap" style="gap:8px;margin-top:12px"><button class="btn" type="button" data-action="logout">${icon("logout")}Me déconnecter</button></div>
        <p class="xs muted" style="margin-top:8px">La déconnexion ferme cette session et retire les données affichées dans les autres onglets de ce navigateur.</p></div></section>
    <section class="card" style="margin-top:16px" aria-labelledby="na-h"><div class="card-head"><div><h2 id="na-h">Non disponible dans cette version</h2></div></div>
      <div class="card-body small"><ul>
        <li><b>Mot de passe oublié</b> : aucune récupération en libre-service. L'exploitant de la plateforme peut réinitialiser un mot de passe depuis la console du serveur.</li>
        <li><b>Liste de vos sessions</b> et déconnexion appareil par appareil : non proposées. Changer votre mot de passe ferme toutes vos autres sessions.</li>
        <li><b>Modifier votre nom ou votre adresse</b> : non proposé ; demandez à l'exploitant de la plateforme.</li></ul></div></section>`;
  const f = $("#pw", body), err = $("#pw-err", body);
  const clear = () => { f.current.value = ""; f.next.value = ""; f.confirm.value = ""; };
  f.addEventListener("submit", async (e) => {
    e.preventDefault();
    const problem = passwordProblem(f.next.value, f.confirm.value, f.current.value);
    err.textContent = problem || "";
    f.next.setAttribute("aria-invalid", String(!!problem));
    if (problem || !f.current.value) { if (!f.current.value) err.textContent = "Saisissez votre mot de passe actuel."; return; }
    const btn = $("button[type=submit]", f);
    btn.disabled = true;
    try {
      await api.changePassword({ current_password: f.current.value, new_password: f.next.value });
      clear();
      err.textContent = "";
      toast("Mot de passe changé", "Vos sessions ouvertes sur d'autres appareils ou navigateurs ont été fermées. Celle-ci reste ouverte.", 7000, "good");
    } catch (ex) {
      f.current.value = "";
      err.textContent = adminError(ex);
    } finally { btn.disabled = false; }
  });
}

// ---------------------------------------------------------------------------------------------- droits
async function rights(body, c, acc, alive) {
  let m;
  try { m = await api.permissions(); } catch (e) {
    if (!alive() || e?.aborted) return;
    body.innerHTML = `<div class="card"><div class="card-body small" role="alert">${esc(adminError(e))}</div></div>`; return;
  }
  if (!alive()) return;
  const groups = groupMatrix(m);
  const mine = m.mine || [];
  const cur = mine.find((x) => x.organization_id === c.org?.id) || mine[0];
  body.innerHTML = `
    ${cur ? `<section class="card" aria-labelledby="my-h"><div class="card-head"><div><h2 id="my-h">Votre rôle : ${esc(roleName(cur.role))}</h2>
      <div class="sub adm-break">Dans l'organisation « ${esc(cur.organization_name)} »${mine.length > 1 ? ` ; ${mine.length - 1} autre${mine.length > 2 ? "s" : ""} organisation${mine.length > 2 ? "s" : ""} avec leur propre rôle` : ""}.</div></div></div>
      <div class="card-body small"><p>Vous pouvez : ${esc(allowedFor(m, cur.role).join(" ; ") || "consulter")}.</p></div></section>` : ""}
    <section class="card" style="margin-top:16px" aria-labelledby="mx-h"><div class="card-head"><div><h2 id="mx-h">Ce que permet chaque rôle</h2>
      <div class="sub">Tableau publié par le serveur à partir des règles qu'il applique : il ne peut pas diverger de ses réponses.</div></div></div>
      <div class="table-wrap"><table class="t adm-matrix"><caption class="sr-only">Fonctions autorisées par rôle</caption>
        <thead><tr><th scope="col">Fonction</th>${m.roles.map((r) => `<th scope="col" class="c${cur?.role === r.id ? " mine" : ""}">${esc(r.label)}${cur?.role === r.id ? '<span class="sr-only"> (votre rôle)</span>' : ""}</th>`).join("")}</tr></thead>
        ${groups.map((g) => `<tbody><tr class="grp"><th scope="colgroup" colspan="${m.roles.length + 1}">${esc(g.group)}</th></tr>
          ${g.rows.map((r) => `<tr><th scope="row" class="small">${esc(r.label)}${r.note ? `<div class="xs muted">${esc(r.note)}</div>` : ""}</th>
            ${m.roles.map((ro) => r.kind === "role" ? `<td class="c">${r.cells[ro.id] ? `${icon("check")}<span class="sr-only">autorisé</span>` : '<span aria-hidden="true">—</span><span class="sr-only">non autorisé</span>'}</td>`
              : `<td class="c xs muted">${r.kind === "platform" ? "plateforme" : "automatique"}</td>`).join("")}</tr>`).join("")}</tbody>`).join("")}
      </table></div>
      <div class="card-body xs muted"><ul>${m.notes.map((n) => `<li>${esc(n)}</li>`).join("")}</ul></div></section>`;
}
