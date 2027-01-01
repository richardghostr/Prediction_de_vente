// M06-L09 : Administration (administrateurs d'organisation). Organisation, membres et accès, espaces, calendriers et
// paramètres, activité. Les lectures passent par `/api/admin/...` (lecture seule) ; les écritures restent celles de
// M02 (invitation, rôle, retrait, création d'organisation), de M03 (création d'espace) et de M04/M05 (calendrier,
// cycle de commande). Le serveur vérifie chaque appel : un bouton masqué ou désactivé n'est jamais une protection.
import { api } from "../api.js";
import {
  CALENDAR_EFFECTS, ROLE_ORDER, activeAdmins, adminError, calendarEntryFromForm, filterMembers, invitationDeadline, invitationStatus,
  mailSegments, removalSummary, revocationSummary,
  roleChangeSummary, roleName, spaceState
} from "../admin_logic.js";
import { ADMIN_ITEMS } from "../nav.js";
import { $, $$, closeLayer, date, dateTime, esc, icon, num, openModal, skeleton, toast } from "../ui.js";

/** UX-85 : adresse affichée en entier, coupée seulement aux points naturels (voir `mailSegments`). */
const mail = (email) => mailSegments(email).map(esc).join("<wbr>");

const TABS = ADMIN_ITEMS;
const WEEKDAYS = ["lundi", "mardi", "mercredi", "jeudi", "vendredi", "samedi", "dimanche"];

function subnav(c, tab, org) {
  return `<nav class="adm-tabs" aria-label="Rubriques de l'administration">${TABS.map((t) =>
    `<a href="${c.href("admin", { ...t.params, ...(org ? { org } : {}) })}" ${t.params.tab === tab ? 'aria-current="page" class="on"' : ""}>${esc(t.label)}</a>`).join("")}</nav>`;
}

const failCard = (e) => `<div class="card"><div class="card-body small" role="alert">${icon("critical")} ${esc(adminError(e))}</div></div>`;

export async function render(el, c, alive) {
  const tab = TABS.some((t) => t.params.tab === c.params.tab) ? c.params.tab : "organisation";
  el.innerHTML = skeleton(2);
  let orgs;
  try { orgs = (await api.organizations()).organizations || []; } catch (e) {
    if (!alive() || e?.aborted) return;
    el.innerHTML = failCard(e); return;
  }
  if (!alive()) return;
  if (!orgs.length) {
    el.innerHTML = `<header class="page-head"><div><h1>Administration</h1></div></header>
      <div class="card"><div class="card-body"><p>L'administration est réservée aux administrateurs d'une organisation. Votre rôle ne le permet pas.</p>
      <p class="small"><a href="${c.href("account", { tab: "droits" })}">Voir ce que permet votre rôle</a></p></div></div>`;
    return;
  }
  const org = orgs.find((o) => o.organization_id === c.params.org) || orgs.find((o) => o.organization_id === c.org?.id) || orgs[0];
  const o = { id: org.organization_id, name: org.organization_name };
  el.innerHTML = `<header class="page-head"><div><h1>Administration</h1>
      <p class="adm-break">Vous administrez l'organisation <b>${esc(o.name)}</b>. Chaque action ci-dessous s'applique à elle seule.</p></div>
      ${orgs.length > 1 ? `<label class="field adm-org">Organisation administrée<select class="select" id="adm-org">${orgs.map((x) =>
        `<option value="${esc(x.organization_id)}" ${x.organization_id === o.id ? "selected" : ""}>${esc(x.organization_name)}</option>`).join("")}</select></label>` : ""}</header>
    ${subnav(c, tab, orgs.length > 1 ? o.id : null)}<div id="adm-body" aria-live="polite">${skeleton(2)}</div>`;
  // changement d'organisation : nouvelle adresse, nouveau rendu (lectures précédentes annulées par la coque)
  $("#adm-org", el)?.addEventListener("change", (e) => c.setParams({ org: e.target.value }));
  const body = $("#adm-body", el);
  const run = { organisation, membres, espaces, parametres, activite }[tab];
  return run(body, c, o, alive, orgs);
}

// ---------------------------------------------------------------------------------------------- organisation
async function organisation(body, c, o, alive) {
  let d;
  try { d = await api.adminOverview(o.id); } catch (e) { if (alive() && !e?.aborted) body.innerHTML = failCard(e); return; }
  if (!alive()) return;
  const br = d.members.by_role;
  const platform = !!window.horizonSession?.is_platform_admin;
  body.innerHTML = `
    <section class="card" aria-labelledby="og-h"><div class="card-head"><div><h2 id="og-h" class="adm-break">${esc(d.organization.name)}</h2>
      <div class="sub">Organisation ${d.organization.status === "active" ? "active" : "désactivée"}${d.organization.created_at ? `, créée le ${esc(dateTime(d.organization.created_at))}` : ""}.</div></div></div>
      <div class="card-body"><dl class="dl">
        <dt>Votre rôle</dt><dd>${d.my_role === "platform_admin" ? "Administrateur de la plateforme (sans appartenance)" : esc(roleName(d.my_role))}</dd>
        <dt>Membres</dt><dd>${num(d.members.total, 0)} : ${ROLE_ORDER.map((r) => `${num(br[r] || 0, 0)} ${roleName(r).toLowerCase()}${(br[r] || 0) > 1 ? "s" : ""}`).join(", ")}${d.members.disabled ? ` ; ${num(d.members.disabled, 0)} compte${d.members.disabled > 1 ? "s" : ""} désactivé${d.members.disabled > 1 ? "s" : ""}` : ""}</dd>
        <dt>Administrateurs actifs</dt><dd>${num(d.members.active_admins, 0)}</dd>
        <dt>Invitations</dt><dd>${num(d.invitations.pending, 0)} en attente, ${num(d.invitations.expired, 0)} expirée${d.invitations.expired > 1 ? "s" : ""}, ${num(d.invitations.revoked || 0, 0)} révoquée${d.invitations.revoked > 1 ? "s" : ""}</dd>
        <dt>Espaces</dt><dd>${num(d.spaces.total, 0)}</dd></dl>
        <div class="row wrap" style="gap:8px;margin-top:12px">
          <a class="btn" href="${c.href("admin", { tab: "membres", org: o.id })}">${icon("user")}Gérer les membres</a>
          <a class="btn" href="${c.href("admin", { tab: "espaces", org: o.id })}">${icon("data")}Voir les espaces</a></div></div></section>
    <section class="card" style="margin-top:16px" aria-labelledby="ru-h"><div class="card-head"><div><h2 id="ru-h">Règles appliquées par le serveur</h2></div></div>
      <div class="card-body small"><ul>${d.rules.map((r) => `<li>${esc(r)}</li>`).join("")}</ul>
        <p class="xs muted">Le nom d'une organisation ne se modifie pas depuis l'interface dans cette version.</p></div></section>
    ${platform ? `<section class="card" style="margin-top:16px" aria-labelledby="no-h"><div class="card-head"><div><h2 id="no-h">Nouvelle organisation</h2>
      <div class="sub">Réservé à l'administrateur de la plateforme. L'organisation est créée vide : invitez ensuite son premier administrateur.</div></div></div>
      <form id="new-org" class="card-body row wrap" style="gap:8px;align-items:end">
        <label class="field" style="flex:1;min-width:220px">Nom de l'organisation<input class="input" name="name" required maxlength="120" autocomplete="off"></label>
        <button class="btn" type="submit">${icon("plus")}Créer l'organisation</button></form></section>` : ""}`;
  const f = $("#new-org", body);
  f?.addEventListener("submit", async (e) => {
    e.preventDefault();
    const btn = $("button", f);
    btn.disabled = true;
    try {
      const r = await api.createOrganization(f.name.value.trim());
      toast("Organisation créée", `« ${r.name} » est créée, sans membre. Invitez son premier administrateur.`, 7000, "good");
      c.setParams({ org: r.id, tab: "membres" });
    } catch (ex) { btn.disabled = false; toast("Création refusée", adminError(ex), 8000, "critical"); }
  });
}

// ---------------------------------------------------------------------------------------------- membres et accès
async function membres(body, c, o, alive) {
  const inv = { q: "", pendPage: 1, histStatus: "history", histPage: 1, histOpen: false, hist: null };
  const load = () => Promise.all([api.members(o.id), api.adminInvitations(o.id, { status: "pending" }), api.permissions(), api.adminOverview(o.id)]);
  let members, invitations, matrix, overview;
  try { [{ members }, invitations, matrix, overview] = await load(); } catch (e) { if (alive() && !e?.aborted) body.innerHTML = failCard(e); return; }
  if (!alive()) return;
  const selfId = window.horizonSession?.id;
  const filters = { q: "", role: "", status: "" };
  body.innerHTML = `
    <section class="card" aria-labelledby="mb-h"><div class="card-head"><div><h2 id="mb-h">Membres</h2>
      <div class="sub">Une appartenance donne un rôle dans l'organisation et l'accès à tous ses espaces. Le compte d'une personne est distinct de son appartenance.</div></div></div>
      <div class="card-body row wrap adm-filters" style="gap:8px;align-items:end">
        <label class="field">Rechercher<input class="input" type="search" id="mb-q" autocomplete="off" placeholder="Nom ou adresse"></label>
        <label class="field">Rôle<select class="select" id="mb-role"><option value="">Tous</option>${ROLE_ORDER.map((r) => `<option value="${r}">${esc(roleName(r))}</option>`).join("")}</select></label>
        <label class="field">Compte<select class="select" id="mb-status"><option value="">Tous</option><option value="active">Actif</option><option value="disabled">Désactivé</option></select></label>
        <span class="small muted" id="mb-count" role="status" aria-live="polite"></span></div>
      <div class="table-wrap"><table class="t t-stack adm-stack"><caption class="sr-only">Membres de l'organisation ${esc(o.name)}</caption>
        <thead><tr><th scope="col">Nom</th><th scope="col">Adresse</th><th scope="col">Rôle</th><th scope="col">Compte</th><th scope="col">Membre depuis</th><th scope="col"><span class="sr-only">Actions</span></th></tr></thead>
        <tbody id="mb-rows"></tbody></table></div></section>
    <section class="card" style="margin-top:16px" aria-labelledby="iv-h"><div class="card-head"><div><h2 id="iv-h">Inviter un membre</h2>
      <div class="sub">Horizon crée un lien d'invitation à usage unique, valable 72 heures. Aucun message n'est envoyé : transmettez le lien vous-même, par un canal sûr.</div></div></div>
      <form id="iv-f" class="card-body stack" style="gap:12px;max-width:560px" novalidate>
        <div class="row wrap" style="gap:8px;align-items:end">
          <label class="field" style="flex:1;min-width:220px">Adresse électronique<input class="input" name="email" type="email" required maxlength="254" autocomplete="off" spellcheck="false"></label>
          <label class="field">Rôle<select class="select" name="role">${ROLE_ORDER.slice().reverse().map((r) => `<option value="${r}">${esc(roleName(r))}</option>`).join("")}</select></label></div>
        <p class="small" id="iv-recap"></p>
        <div><button class="btn primary" type="submit">${icon("plus")}Créer l'invitation</button></div>
        <div id="iv-out" hidden></div></form></section>
    <section class="card" style="margin-top:16px" aria-labelledby="il-h"><div class="card-head"><div><h2 id="il-h">Invitations</h2>
      <div class="sub">${esc(invitations.note)}</div></div></div>
      <div class="card-body row wrap adm-filters" style="gap:8px;align-items:end">
        <label class="field">Rechercher une adresse<input class="input" type="search" id="iv-q" autocomplete="off" spellcheck="false" maxlength="120"></label>
        <span class="small muted" id="iv-count" role="status" aria-live="polite"></span></div>
      <h3 class="card-body adm-subhead" id="ip-h" tabindex="-1" style="padding-bottom:0">En attente</h3>
      <div id="iv-list" aria-labelledby="ip-h"></div>
      <details class="sy-det adm-history" id="iv-hist"><summary><span id="ih-sum">Historique des invitations</span></summary>
        <div class="card-body row wrap" style="gap:8px;align-items:end;padding-top:0">
          <label class="field">Statut<select class="select" id="ih-st"><option value="history">Tous</option><option value="accepted">Acceptées</option><option value="expired">Expirées</option><option value="revoked">Révoquées</option></select></label></div>
        <div id="ih-list"></div></details></section>`;

  const rows = $("#mb-rows", body), count = $("#mb-count", body);
  const draw = () => {
    const list = filterMembers(members, filters);
    count.textContent = `${list.length} membre${list.length > 1 ? "s" : ""} sur ${members.length}`;
    const lastAdmin = activeAdmins(members) <= 1;
    rows.innerHTML = list.map((m) => `<tr data-id="${esc(m.id)}">
      <th scope="row" data-label="Nom" class="adm-name">${esc(m.display_name)}${m.id === selfId ? ' <span class="badge accent">vous</span>' : ""}</th>
      <td data-label="Adresse" class="small adm-mail">${mail(m.email)}</td>
      <td data-label="Rôle">${esc(roleName(m.role))}${lastAdmin && m.role === "org_admin" && m.status === "active"
        ? `<div class="xs muted adm-note">Dernier administrateur actif : son rôle ne peut pas être abaissé ni son accès retiré tant qu'un autre administrateur n'est pas nommé.</div>` : ""}</td>
      <td data-label="Compte">${m.status === "active" ? "actif" : '<span class="badge">désactivé</span>'}</td>
      <td data-label="Membre depuis" class="small">${m.created_at ? esc(date(new Date(m.created_at * 1000))) : "—"}</td>
      <td class="adm-actions"><button type="button" class="btn sm" data-role-of="${esc(m.id)}">Modifier le rôle<span class="sr-only"> de ${esc(m.display_name)}</span></button>
        <button type="button" class="btn sm ghost" data-remove-of="${esc(m.id)}">Retirer l'accès<span class="sr-only"> de ${esc(m.display_name)}</span></button></td></tr>`).join("")
      || `<tr><td colspan="6" class="small muted">Aucun membre ne correspond à ces filtres.</td></tr>`;
  };
  const invRow = (i) => { const st = invitationStatus(i.status); return `<tr data-inv="${esc(i.id)}"><th scope="row" data-label="Adresse" class="small adm-mail">${mail(i.email)}</th>
        <td data-label="Rôle">${esc(roleName(i.role))}</td><td data-label="Statut"><span class="badge ${st.tone === "neutral" ? "" : st.tone}">${esc(st.label)}</span></td>
        <td data-label="Créée le" class="small">${esc(dateTime(i.created_at))}${i.created_by ? `<span class="xs muted"> par ${esc(i.created_by)}</span>` : ""}</td>
        <td data-label="Échéance" class="small">${esc(invitationDeadline(i, dateTime))}</td>
        <td class="adm-actions">${i.revocable ? `<button type="button" class="btn sm ghost" data-revoke="${esc(i.id)}">Révoquer l'invitation<span class="sr-only"> de ${esc(i.email)}</span></button>` : ""}</td></tr>`; };
  const invTable = (d, caption, key) => {
    const pages = Math.max(1, Math.ceil(d.total / d.size));
    return d.invitations.length ? `<div class="table-wrap"><table class="t t-stack adm-stack"><caption class="sr-only">${esc(caption)}</caption>
      <thead><tr><th scope="col">Adresse</th><th scope="col">Rôle</th><th scope="col">Statut</th><th scope="col">Créée le</th><th scope="col">Échéance</th><th scope="col"><span class="sr-only">Actions</span></th></tr></thead>
      <tbody>${d.invitations.map(invRow).join("")}</tbody></table></div>
      ${pages > 1 ? `<div class="card-body row" style="gap:8px;align-items:center"><button type="button" class="btn sm" data-page="${key}:${d.page - 1}" ${d.page > 1 ? "" : "disabled"}>Page précédente</button>
        <span class="small">Page ${d.page} sur ${pages}</span><button type="button" class="btn sm" data-page="${key}:${d.page + 1}" ${d.page < pages ? "" : "disabled"}>Page suivante</button></div>` : ""}`
      : `<div class="card-body small muted">${inv.q ? "Aucune invitation ne correspond à cette recherche." : key === "p" ? "Aucune invitation en attente." : "Aucune invitation dans l'historique."}</div>`;
  };
  const drawInvitations = () => {
    const c0 = invitations.counts || {};
    $("#iv-list", body).innerHTML = invTable(invitations, "Invitations en attente", "p");
    const hist = (c0.accepted || 0) + (c0.expired || 0) + (c0.revoked || 0);
    $("#ih-sum", body).textContent = `Historique des invitations : ${num(c0.accepted || 0, 0)} acceptée${c0.accepted > 1 ? "s" : ""}, ${num(c0.expired || 0, 0)} expirée${c0.expired > 1 ? "s" : ""}, ${num(c0.revoked || 0, 0)} révoquée${c0.revoked > 1 ? "s" : ""}`;
    $("#iv-count", body).textContent = `${num(invitations.total, 0)} en attente${inv.q ? " correspondant à la recherche" : ""} ; ${num(hist, 0)} dans l'historique`;
    if (inv.hist) $("#ih-list", body).innerHTML = invTable(inv.hist, "Historique des invitations", "h");
  };
  const loadInvitations = async () => {
    const [p, h] = await Promise.all([
      api.adminInvitations(o.id, { status: "pending", q: inv.q, page: inv.pendPage }),
      inv.histOpen ? api.adminInvitations(o.id, { status: inv.histStatus, q: inv.q, page: inv.histPage }) : null]);
    invitations = p; if (h) inv.hist = h;
  };
  const reloadInvitations = async () => {
    try { await loadInvitations(); } catch (e) { if (!e?.aborted) toast("Invitations non relues", adminError(e), 8000, "critical"); return; }
    if (alive()) drawInvitations();
  };
  let ivT = 0;
  $("#iv-q", body).addEventListener("input", (e) => { clearTimeout(ivT); ivT = setTimeout(() => { inv.q = e.target.value.trim(); inv.pendPage = 1; inv.histPage = 1; reloadInvitations(); }, 250); });
  $("#ih-st", body).addEventListener("change", (e) => { inv.histStatus = e.target.value; inv.histPage = 1; reloadInvitations(); });
  $("#iv-hist", body).addEventListener("toggle", (e) => { inv.histOpen = e.target.open; if (inv.histOpen && !inv.hist) reloadInvitations(); });
  body.addEventListener("click", (e) => {
    const pg = e.target.closest("[data-page]");
    if (pg && !pg.disabled) {
      const [k, n] = pg.dataset.page.split(":");
      // le rendu remplace les boutons : le focus revient sur le bouton de même sens, sinon sur l'autre (jamais sur body)
      const dir = Number(n) > (k === "p" ? inv.pendPage : inv.histPage) ? "next" : "prev";
      if (k === "p") inv.pendPage = Math.max(1, Number(n)); else inv.histPage = Math.max(1, Number(n));
      reloadInvitations().then(() => {
        const btns = $$(`[data-page^="${k}:"]`, body);
        (btns.find((b) => !b.disabled && (dir === "prev" ? b === btns[0] : b === btns[1])) || btns.find((b) => !b.disabled))?.focus();
      });
      return;
    }
    const rv = e.target.closest("[data-revoke]");
    if (!rv) return;
    const i = [...(invitations.invitations || []), ...(inv.hist?.invitations || [])].find((x) => x.id === rv.dataset.revoke);
    if (i) revokeDialog({ o, i, refresh: reloadInvitations });
  });
  draw(); drawInvitations();
  $("#mb-q", body).addEventListener("input", (e) => { filters.q = e.target.value; draw(); });
  $("#mb-role", body).addEventListener("change", (e) => { filters.role = e.target.value; draw(); });
  $("#mb-status", body).addEventListener("change", (e) => { filters.status = e.target.value; draw(); });

  const refresh = async () => {
    try { [{ members }] = await Promise.all([api.members(o.id), loadInvitations()]); }
    catch (e) { if (!e?.aborted) toast("Liste non relue", adminError(e), 8000, "critical"); return; }
    if (alive()) { draw(); drawInvitations(); }
  };
  rows.addEventListener("click", (e) => {
    const rb = e.target.closest("[data-role-of]"), xb = e.target.closest("[data-remove-of]");
    const m = members.find((x) => x.id === (rb?.dataset.roleOf || xb?.dataset.removeOf));
    if (!m) return;
    if (rb) roleDialog({ c, o, m, members, matrix, selfId, refresh });
    else removeDialog({ o, m, members, spaces: overview.spaces.total, selfId, refresh });
  });

  // invitation
  const f = $("#iv-f", body), recap = $("#iv-recap", body), out = $("#iv-out", body);
  const updRecap = () => { recap.textContent = f.email.value.trim()
    ? `${f.email.value.trim()} recevra le rôle ${roleName(f.role.value)} dans l'organisation « ${o.name} » après avoir accepté l'invitation.` : ""; };
  f.addEventListener("input", updRecap); f.addEventListener("change", updRecap);
  f.addEventListener("submit", async (e) => {
    e.preventDefault();
    const btn = $("button[type=submit]", f);
    if (!f.email.value.trim() || !f.email.checkValidity()) { recap.textContent = "Saisissez une adresse électronique valide."; f.email.focus(); return; }
    btn.disabled = true; out.hidden = true;
    try {
      const created = await api.inviteMember(o.id, { email: f.email.value.trim(), role: f.role.value });
      const url = new URL(location.href); url.hash = `invite=${encodeURIComponent(created.invitation_token)}`;
      out.hidden = false;
      out.innerHTML = `<div class="alert info"><span class="ic">${icon("info")}</span><div><div class="t">Invitation créée : lien affiché une seule fois</div>
        <div class="d">Horizon n'a envoyé aucun message. Copiez ce lien et transmettez-le uniquement à ${esc(f.email.value.trim())}. Il expire le ${esc(dateTime(new Date(created.expires_at * 1000)))}.</div>
        <div class="invite-link-row" style="margin-top:8px"><input class="input mono" id="iv-url" readonly aria-label="Lien d'invitation" value="${esc(url.href)}">
        <button class="btn sm" type="button" id="iv-copy">Copier le lien</button></div></div></div>`;
      $("#iv-copy", out).addEventListener("click", async () => {
        const input = $("#iv-url", out);
        try { await navigator.clipboard.writeText(input.value); toast("Lien copié", "Transmettez-le uniquement au destinataire.", 4000, "good"); }
        catch { input.focus(); input.select(); toast("Lien sélectionné", "Copiez-le puis transmettez-le au destinataire.", 5000); }
      });
      f.reset(); updRecap();
      await refresh();
    } catch (ex) { recap.textContent = adminError(ex); }
    finally { btn.disabled = false; }
  });
}

function recapHtml(s) {
  return `${s.lines.map((l) => `<p class="adm-break"><b>${esc(l)}</b></p>`).join("")}
    <ul class="small">${s.consequences.map((x) => `<li>${esc(x)}</li>`).join("")}</ul>
    ${s.blocked ? `<p class="banner warning small" role="alert">${icon("warning")}<span>${esc(s.blocked)}</span></p>` : ""}`;
}

/** Relit les membres juste avant l'envoi : si le membre a changé entre-temps, rien n'est envoyé (le serveur
 *  ne versionne pas les appartenances ; cette relecture évite d'écraser une modification faite ailleurs). */
async function unchanged(o, m) {
  const { members } = await api.members(o.id);
  const now = members.find((x) => x.id === m.id);
  return now && now.role === m.role && now.status === m.status ? members : null;
}

function roleDialog({ o, m, members, matrix, selfId, refresh }) {
  const options = ROLE_ORDER.filter((r) => r !== m.role);
  const p = openModal(`<form id="rl-f">
    <div class="modal-head"><h2>Modifier le rôle de ${esc(m.display_name)}</h2><p class="muted small adm-break">Organisation « ${esc(o.name)} » · rôle actuel : ${esc(roleName(m.role))}</p></div>
    <div class="modal-body"><label class="field">Nouveau rôle<select class="select" name="role">${options.map((r) => `<option value="${r}">${esc(roleName(r))}</option>`).join("")}</select></label>
      <div id="rl-recap" style="margin-top:12px" aria-live="polite"></div></div>
    <div class="modal-foot"><button type="button" class="btn" data-close>Annuler</button><button class="btn primary" type="submit">Appliquer</button></div></form>`);
  const f = $("#rl-f", p), rec = $("#rl-recap", p), btn = $("button[type=submit]", f);
  const upd = () => {
    const s = roleChangeSummary({ member: m, to: f.role.value, organization: o.name, members, matrix, selfId });
    rec.innerHTML = recapHtml(s);
    btn.disabled = !!s.blocked;
    btn.textContent = `Passer au rôle ${roleName(f.role.value)}`;
    return s;
  };
  upd(); f.role.addEventListener("change", upd);
  setTimeout(() => f.role.focus(), 50);
  f.addEventListener("submit", async (e) => {
    e.preventDefault();
    const s = upd();
    if (s.blocked || btn.disabled) return;
    btn.disabled = true;
    try {
      if (!(await unchanged(o, m))) {
        rec.innerHTML = `<p class="banner warning small" role="alert">${icon("warning")}<span>Ce membre a été modifié ou retiré entre-temps. Rien n'a été envoyé ; la liste est relue.</span></p>`;
        await refresh(); return;
      }
      await api.changeMemberRole(o.id, m.id, f.role.value);
      closeLayer();
      toast("Rôle modifié", `${m.display_name} est désormais ${roleName(f.role.value).toLowerCase()} dans « ${o.name} ». Ses sessions ont été fermées.`, 7000, "good");
      if (s.self) { setTimeout(() => location.reload(), 1200); return; }   // vos propres sessions sont fermées par le serveur
      await refresh();
    } catch (ex) {
      rec.insertAdjacentHTML("beforeend", `<p class="banner critical small" role="alert">${icon("critical")}<span>${esc(adminError(ex))}</span></p>`);
      btn.disabled = false;
      if (ex?.status === 404 || ex?.status === 403) await refresh();
    }
  });
}

function revokeDialog({ o, i, refresh }) {
  const s = revocationSummary({ invitation: i, organization: o.name });
  const p = openModal(`<div class="modal-head"><h2>Révoquer l'invitation de ${mail(i.email)} ?</h2><p class="muted small adm-break">Organisation « ${esc(o.name)} » · expire le ${esc(dateTime(i.expires_at))}</p></div>
    <div class="modal-body" id="rv-body">${recapHtml(s)}</div>
    <div class="modal-foot"><button type="button" class="btn" data-close>Annuler</button>
      <button class="btn danger" type="button" id="rv-go" ${s.blocked ? "disabled" : ""}>${icon("x")}Révoquer l'invitation</button></div>`);
  const btn = $("#rv-go", p), b = $("#rv-body", p);
  setTimeout(() => $("[data-close]", p)?.focus(), 50);          // action sensible : le focus va sur « Annuler »
  btn.addEventListener("click", async () => {
    if (btn.disabled) return;
    btn.disabled = true;                                       // double clic : un seul envoi
    try {
      await api.revokeInvitation(o.id, i.id);
      closeLayer();
      toast("Invitation révoquée", `Le lien destiné à ${i.email} ne fonctionne plus. Aucun accès existant n'a été modifié.`, 7000, "good");
      await refresh();
      document.getElementById("ip-h")?.focus();                 // la ligne révoquée a quitté la liste : focus sur la section
    } catch (ex) {
      b.insertAdjacentHTML("beforeend", `<p class="banner ${ex?.status === 409 ? "warning" : "critical"} small" role="alert">${icon(ex?.status === 409 ? "warning" : "critical")}<span>${esc(adminError(ex))}</span></p>`);
      if (ex?.status === 409 || ex?.status === 404 || ex?.status === 403) await refresh();   // état relu ; bouton laissé inactif
      else btn.disabled = false;
    }
  });
}

function removeDialog({ o, m, members, spaces, selfId, refresh }) {
  const s = removalSummary({ member: m, organization: o.name, members, spaces, selfId });
  const p = openModal(`<div class="modal-head"><h2>Retirer l'accès de ${esc(m.display_name)} ?</h2><p class="muted small adm-break">Organisation « ${esc(o.name)} » · rôle actuel : ${esc(roleName(m.role))}</p></div>
    <div class="modal-body" id="rm-body">${recapHtml(s)}</div>
    <div class="modal-foot"><button type="button" class="btn" data-close>Annuler</button>
      <button class="btn danger" type="button" id="rm-go" ${s.blocked ? "disabled" : ""}>${icon("x")}Retirer l'accès de ${esc(m.display_name)}</button></div>`);
  const btn = $("#rm-go", p), b = $("#rm-body", p);
  setTimeout(() => $("[data-close]", p)?.focus(), 50);          // action sensible : le focus va sur « Annuler »
  btn.addEventListener("click", async () => {
    if (btn.disabled) return;
    btn.disabled = true;
    try {
      if (!(await unchanged(o, m))) {
        b.insertAdjacentHTML("beforeend", `<p class="banner warning small" role="alert">${icon("warning")}<span>Ce membre a été modifié ou retiré entre-temps. Rien n'a été envoyé ; la liste est relue.</span></p>`);
        await refresh(); return;
      }
      await api.removeMember(o.id, m.id);
      closeLayer();
      toast("Accès retiré", `${m.display_name} n'a plus accès à « ${o.name} ». Ses sessions ont été fermées.`, 7000, "good");
      if (s.self) { setTimeout(() => location.reload(), 1200); return; }
      await refresh();
    } catch (ex) {
      b.insertAdjacentHTML("beforeend", `<p class="banner critical small" role="alert">${icon("critical")}<span>${esc(adminError(ex))}</span></p>`);
      btn.disabled = false;
    }
  });
}

// ---------------------------------------------------------------------------------------------- espaces
const MODEL_LABEL = { no_model: "aucun", aligned: "en service, à jour", different: "en service, version précédente", unknown: "en service (version non suivie)", unreadable: "illisible" };

async function espaces(body, c, o, alive) {
  const page = Math.max(1, Number(c.params.page) || 1);
  let d;
  try { d = await api.adminSpaces(o.id, page); } catch (e) { if (alive() && !e?.aborted) body.innerHTML = failCard(e); return; }
  if (!alive()) return;
  const pages = Math.max(1, Math.ceil(d.total / d.size));
  const known = { has: (id) => c.knowsSpace(id) };     // liste de la coquille : aucune relecture de /api/spaces
  body.innerHTML = `
    <section class="card" aria-labelledby="sp-h"><div class="card-head"><div><h2 id="sp-h">Espaces de l'organisation</h2>
      <div class="sub">${num(d.total, 0)} espace${d.total > 1 ? "s" : ""}. Tous les membres de l'organisation y accèdent selon leur rôle. État lu sans aucun calcul.</div></div></div>
      ${d.rows.length ? `<div class="table-wrap"><table class="t t-stack"><caption class="sr-only">Espaces de l'organisation ${esc(o.name)}</caption>
        <thead><tr><th scope="col">Espace</th><th scope="col">État</th><th scope="col">Dernières données publiées</th><th scope="col">Modèle</th><th scope="col">Stocks</th><th scope="col"><span class="sr-only">Actions</span></th></tr></thead>
        <tbody>${d.rows.map((s) => `<tr><th scope="row" data-label="Espace" class="adm-break">${esc(s.name || "—")}</th>
          <td data-label="État" class="small">${esc(spaceState(s.state))}</td>
          <td data-label="Dernières données" class="small">${s.last_published_at ? `${esc(date(s.last_published_at))}${s.age_days != null ? ` (il y a ${num(s.age_days, 0)} j)` : ""}` : "—"}</td>
          <td data-label="Modèle" class="small">${esc(MODEL_LABEL[s.model] || "—")}</td>
          <td data-label="Stocks" class="small">${s.inventory_batches ? `${num(s.inventory_batches, 0)} lot${s.inventory_batches > 1 ? "s" : ""}` : s.inventory_batches === 0 ? "aucun lot" : "—"}</td>
          <td class="adm-actions small">${known.has(s.id) ? `<a href="${c.href("dashboard", {}, s.id)}">Ouvrir<span class="sr-only"> ${esc(s.name)}</span></a>` : ""}
            ${s.has_data && known.has(s.id) ? ` · <a href="${c.href("admin", { tab: "parametres", org: o.id, ws: s.id })}">Paramètres<span class="sr-only"> de ${esc(s.name)}</span></a>` : ""}</td></tr>`).join("")}</tbody></table></div>
        ${pages > 1 ? `<div class="card-body row" style="gap:8px">${page > 1 ? `<a class="btn sm" href="${c.href("admin", { tab: "espaces", org: o.id, page: page - 1 })}">Page précédente</a>` : ""}
          <span class="small muted">Page ${page} sur ${pages}</span>${page < pages ? `<a class="btn sm" href="${c.href("admin", { tab: "espaces", org: o.id, page: page + 1 })}">Page suivante</a>` : ""}</div>` : ""}`
      : `<div class="card-body small muted">Aucun espace dans cette organisation : créez le premier ci-dessous.</div>`}</section>
    <section class="card" style="margin-top:16px" aria-labelledby="ns-h"><div class="card-head"><div><h2 id="ns-h">Nouvel espace</h2>
      <div class="sub">L'espace est rattaché à « ${esc(o.name)} » et reste vide jusqu'au premier import de ventes.</div></div></div>
      <form id="ns-f" class="card-body row wrap" style="gap:8px;align-items:end">
        <label class="field" style="flex:1;min-width:220px">Nom de l'entreprise ou du site<input class="input" name="name" required maxlength="80" autocomplete="off"></label>
        <button class="btn primary" type="submit">${icon("plus")}Créer l'espace</button></form></section>
    <p class="small muted" style="margin-top:12px">Renommer un espace n'est pas proposé dans cette version. La suppression définitive se fait depuis le menu de l'espace concerné, après saisie de son nom.</p>`;
  const f = $("#ns-f", body);
  f.addEventListener("submit", async (e) => {
    e.preventDefault();
    const btn = $("button", f), name = f.name.value.trim();
    if (!name) { f.name.focus(); return; }
    btn.disabled = true;
    try {
      const r = await api.createSpace(name, o.id);
      toast("Espace créé", `« ${r.name} » est prêt : importez son historique de ventes.`, 6000, "good");
      window.dispatchEvent(new CustomEvent("horizon-spaces-changed", { detail: { refresh: true } }));
    } catch (ex) { btn.disabled = false; toast("Création refusée", adminError(ex), 8000, "critical"); }
  });
}

// ---------------------------------------------------------------------------------------------- paramètres
async function parametres(body, c, o, alive) {
  let list;
  try { list = (await api.adminSpaces(o.id, 1, 50)).rows.filter((s) => s.has_data); } catch (e) { if (alive() && !e?.aborted) body.innerHTML = failCard(e); return; }
  if (!alive()) return;
  if (!list.length) { body.innerHTML = `<div class="card"><div class="card-body small">Aucun espace de cette organisation n'a encore de ventes importées : le calendrier et le cycle de commande se règlent une fois les ventes importées.</div></div>`; return; }
  const ws = list.find((s) => s.id === c.params.ws) || list.find((s) => s.id === c.space) || list[0];
  body.innerHTML = `
    <div class="row wrap" style="gap:8px;align-items:end;margin-bottom:12px">
      ${list.length > 1 ? `<label class="field adm-org">Espace<select class="select" id="pm-ws">${list.map((s) => `<option value="${esc(s.id)}" ${s.id === ws.id ? "selected" : ""}>${esc(s.name)}</option>`).join("")}</select></label>`
        : `<p class="small">Espace : <b>${esc(ws.name)}</b></p>`}
      <p class="xs muted" style="margin:0">Ces paramètres appartiennent à l'espace : ils s'appliquent à tous ses membres.</p></div>
    <div id="pm-cal">${skeleton(1)}</div><div id="pm-inv" style="margin-top:16px">${skeleton(1)}</div>
    <section class="card" style="margin-top:16px" aria-labelledby="pa-h"><div class="card-head"><div><h2 id="pa-h">Autres paramètres</h2></div></div>
      <div class="card-body small"><ul>
        <li><b>Livraisons</b> : les délais et jours de livraison des fournisseurs sont des données d'inventaire (délais fournisseur, calendriers), à <a href="${c.href("data", { tab: "importer" }, ws.id)}">importer ou saisir</a>. Ils sont distincts des jours d'ouverture ci-dessus.</li>
        <li><b>Règle des longues absences de vente</b> : non modifiable depuis l'interface dans cette version (décision M04 conservée).</li>
        <li><b>Dates</b> : jours calendaires de l'espace, sans conversion de fuseau horaire.</li></ul></div></section>`;
  $("#pm-ws", body)?.addEventListener("change", (e) => c.setParams({ ws: e.target.value }));
  calendarSection($("#pm-cal", body), c, ws, alive);
  inventorySection($("#pm-inv", body), c, ws, alive);
}

const todayIso = () => new Date().toISOString().slice(0, 10);

function entryText(e, cols) {
  const where = cols.filter((k) => e[k] != null).map((k) => `${k === "store_id" ? "magasin" : esc(k)} ${esc(e[k])}`).join(", ") || "tous les magasins";
  const what = e.kind === "weekly_closed" ? `Fermé chaque ${e.weekdays.map((d) => WEEKDAYS[d]).join(", ")}`
    : e.kind === "closed" ? `Fermeture du ${date(e.start)} au ${date(e.end)}` : `Ouverture exceptionnelle du ${date(e.start)} au ${date(e.end)}`;
  return `${what} · ${where} · connue depuis le ${date(e.known_since)}`;
}

async function calendarSection(slot, c, ws, alive) {
  let v;
  try { v = await api.calendar(ws.id); } catch (e) { if (alive() && !e?.aborted) slot.innerHTML = failCard(e); return; }
  if (!alive()) return;
  const entries = v.calendar?.entries || [];
  const cols = v.scope_columns || [];
  const storeKey = cols.includes("store_id") ? "store_id" : null;
  const edit = v.editable && ws.state !== "processing";
  slot.innerHTML = `<section class="card" aria-labelledby="cl-h"><div class="card-head"><div><h2 id="cl-h">Calendrier d'ouverture</h2>
      <div class="sub">Jours habituels de fermeture, fermetures et ouvertures exceptionnelles. Horizon ne déduit jamais une fermeture de l'absence de ventes.</div></div></div>
    <div class="card-body">
      ${entries.length ? `<ul class="small adm-cal">${entries.map((e, i) => `<li>${entryText(e, cols)}${edit ? ` <button type="button" class="btn sm ghost" data-cal-rm="${i}">Retirer<span class="sr-only"> : ${esc(entryText(e, cols))}</span></button>` : ""}</li>`).join("")}</ul>`
        : `<p class="small muted">Aucune fermeture déclarée : tous les jours sont prévus comme des jours ouverts.</p>`}
      ${v.proposals?.length ? `<p class="small">${v.proposals.length} proposition${v.proposals.length > 1 ? "s" : ""} de fermeture à confirmer (jours sans vente répétés) : <a href="${c.href("data", {}, ws.id)}">les examiner</a>.</p>` : ""}
      <details class="adm-effects"><summary class="small strong">Ce que change une modification</summary><ul class="small">${CALENDAR_EFFECTS.map((x) => `<li>${esc(x)}</li>`).join("")}</ul></details>
      ${edit ? `<form id="cl-f" class="adm-cal-form" novalidate><h3 class="h-sm">Déclarer</h3>
        <div class="row wrap" style="gap:8px;align-items:end">
          <label class="field">Type<select class="select" name="kind"><option value="weekly_closed">Fermeture chaque semaine</option><option value="closed">Fermeture exceptionnelle</option><option value="open">Ouverture exceptionnelle</option></select></label>
          ${storeKey ? `<label class="field">Magasin<span class="hint">vide = tous</span><input class="input" name="store" maxlength="200" autocomplete="off" spellcheck="false" list="cl-stores"></label><datalist id="cl-stores"></datalist>` : ""}
          <label class="field">Connue depuis<input class="input" type="date" name="known_since" value="${todayIso()}" max="${todayIso()}"></label></div>
        <fieldset class="adm-days" data-for="weekly_closed"><legend class="small strong">Jours fermés</legend>${WEEKDAYS.map((d, i) => `<label class="check-row"><input type="checkbox" name="wd" value="${i}"><span>${d}</span></label>`).join("")}</fieldset>
        <div class="row wrap" data-for="range" style="gap:8px" hidden>
          <label class="field">Du<input class="input" type="date" name="start"></label><label class="field">Au<input class="input" type="date" name="end"></label></div>
        <p class="small" id="cl-err" role="alert"></p>
        <button class="btn" type="submit">${icon("check")}Enregistrer cette déclaration</button></form>`
        : `<p class="small muted">${ws.state === "processing" ? "Modification indisponible pendant un entraînement." : "Modification non autorisée pour cet espace."}</p>`}
    </div></section>`;
  const save = async (next, btn, done) => {
    btn.disabled = true;
    try {
      await api.setCalendar(ws.id, next.length ? { version: 1, entries: next } : null);
      toast("Calendrier enregistré", done, 7000, "good");
      if (alive()) calendarSection(slot, c, ws, alive);
    } catch (ex) {
      btn.disabled = false;
      const msg = ex?.status === 409 ? "Un entraînement ou une autre opération utilise cet espace : réessayez plus tard."
        : ex?.status === 422 ? `Déclaration refusée par le serveur : ${String(ex?.message || "").slice(0, 200)}` : adminError(ex);
      toast("Calendrier non enregistré", msg, 9000, "critical");
    }
  };
  $$("[data-cal-rm]", slot).forEach((b) => b.addEventListener("click", () => {
    const i = Number(b.dataset.calRm);
    save(entries.filter((_, k) => k !== i), b, "Déclaration retirée. Elle ne s'applique plus aux prochaines prévisions ; les prévisions émises restent inchangées.");
  }));
  const f = $("#cl-f", slot);
  if (!f) return;
  const sync = () => {
    const weekly = f.kind.value === "weekly_closed";
    $("[data-for=weekly_closed]", f).hidden = !weekly;
    $("[data-for=range]", f).hidden = weekly;
  };
  f.kind.addEventListener("change", sync); sync();
  if (storeKey && f.store) {
    // suggestions des magasins de CET espace seulement (recherche serveur bornée) ; la saisie reste libre
    let t = 0;
    f.store.addEventListener("input", () => {
      clearTimeout(t);
      const q = f.store.value.trim();
      t = setTimeout(async () => {
        try {
          const r = await api.storeSearch(ws.id, q, 20);
          if (f.store.value.trim() === q) $("#cl-stores", slot).innerHTML = (r.stores || []).map((s) => `<option value="${esc(s)}"></option>`).join("");
        } catch { /* suggestions facultatives */ }
      }, 200);
    });
  }
  f.addEventListener("submit", (e) => {
    e.preventDefault();
    const r = calendarEntryFromForm({ kind: f.kind.value, weekdays: $$("input[name=wd]:checked", f).map((x) => x.value),
      start: f.start.value, end: f.end.value, store: storeKey ? f.store.value.trim() : "", storeKey: storeKey || "store_id",
      known_since: f.known_since.value, today: todayIso() });
    $("#cl-err", f).textContent = r.error || "";
    if (r.error) return;
    save([...entries, r.entry], $("button[type=submit]", f), "Les jours déclarés seront prévus en conséquence dans les prochaines prévisions ; l'historique et les prévisions émises ne changent pas. Aucun recalcul n'a été lancé.");
  });
}

async function inventorySection(slot, c, ws, alive) {
  let s;
  try { s = await api.inv.settings(ws.id); } catch (e) { if (alive() && !e?.aborted) slot.innerHTML = failCard(e); return; }
  if (!alive()) return;
  const d = s.description || {};
  slot.innerHTML = `<section class="card" aria-labelledby="iv2-h"><div class="card-head"><div><h2 id="iv2-h">Cycle de commande des stocks</h2>
      <div class="sub">Réglage de l'espace utilisé par les recommandations d'approvisionnement.</div></div>
      <a class="btn" href="${c.href("stocks", { tab: "preparation" }, ws.id)}">${icon("box")}Modifier dans Approvisionner</a></div>
    <div class="card-body small"><p>${d.declared ? "" : `${icon("warning")} `}${esc(d.text || "Réglages illisibles.")}</p>
      <p class="xs muted">Une modification marque les recommandations existantes comme périmées ; elles ne sont recalculées qu'à votre demande.</p></div></section>`;
}

// ---------------------------------------------------------------------------------------------- activité
async function activite(body, c, o, alive) {
  let d;
  try { d = await api.adminActivity(o.id, 100); } catch (e) { if (alive() && !e?.aborted) body.innerHTML = failCard(e); return; }
  if (!alive()) return;
  const FAM = { membres: /Invitation|Rôle|Accès|Organisation/, espaces: /Espace|Calendrier|Jours de fermeture|Réglages/, donnees: /Version|Entraînement/ };
  body.innerHTML = `<section class="card" aria-labelledby="ac-h"><div class="card-head"><div><h2 id="ac-h">Activité administrative</h2>
      <div class="sub">Derniers événements enregistrés par le serveur pour « ${esc(o.name)} ».</div></div>
      <label class="field">Afficher<select class="select" id="ac-fam"><option value="">Toutes les actions</option><option value="membres">Membres, rôles et invitations</option>
        <option value="espaces">Espaces et paramètres</option><option value="donnees">Données et entraînements</option></select></label></div>
    <div id="ac-rows"></div>
    <div class="card-body xs muted"><p>${esc(d.note)}</p>${d.other_operations ? `<p>${num(d.other_operations, 0)} autre${d.other_operations > 1 ? "s" : ""} opération${d.other_operations > 1 ? "s" : ""} enregistrée${d.other_operations > 1 ? "s" : ""} (imports, calculs…) non détaillée${d.other_operations > 1 ? "s" : ""} ici.</p>` : ""}</div></section>`;
  const draw = (fam) => {
    const ev = fam ? d.events.filter((e) => FAM[fam].test(e.action)) : d.events;
    $("#ac-rows", body).innerHTML = ev.length ? `<p class="small muted" role="status" style="padding:0 18px">${num(ev.length, 0)} événement${ev.length > 1 ? "s" : ""}</p><div class="table-wrap"><table class="t t-stack"><caption class="sr-only">Activité administrative de l'organisation</caption>
      <thead><tr><th scope="col">Date</th><th scope="col">Action</th><th scope="col">Auteur</th><th scope="col">Cible</th><th scope="col">Résultat</th></tr></thead>
      <tbody>${ev.map((e) => `<tr><td data-label="Date" class="small nowrap">${esc(dateTime(e.at))}</td><th scope="row" data-label="Action">${esc(e.action)}${e.role ? ` <span class="small muted">(${esc(e.role)})</span>` : ""}</th>
        <td data-label="Auteur" class="small">${esc(e.actor)}</td><td data-label="Cible" class="small adm-break">${esc(e.target || "—")}</td>
        <td data-label="Résultat"><span class="badge ${e.result === "réussi" ? "good" : e.result === "refusé" ? "warning" : "serious"}">${esc(e.result)}</span></td></tr>`).join("")}</tbody></table></div>`
      : `<div class="card-body small muted">Aucun événement ${fam ? "de ce type " : ""}enregistré pour cette organisation.</div>`;
  };
  draw("");
  $("#ac-fam", body).addEventListener("change", (e) => draw(e.target.value));
}
