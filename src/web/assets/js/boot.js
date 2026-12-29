import { brandMark } from "./ui.js";
import { announce } from "./session.js";

const root = document.querySelector("#app");
const csrfCookie = () => document.cookie.split(";").map((part) => part.trim())
  .find((part) => part.startsWith("horizon_csrf="))?.slice("horizon_csrf=".length) || "";

function inviteToken() {
  const match = location.hash.match(/^#invite=([^&]+)/);
  return match ? decodeURIComponent(match[1]) : null;
}

// M06-L03 (L03-D) : écran d'accès dans l'identité Pilotage. Aucune donnée ni statistique affichée avant connexion ;
// mécanisme d'authentification inchangé (mêmes routes, mêmes champs, mêmes attributs pour les gestionnaires de mots
// de passe). ECharts n'est pas chargé ici (UX-29).
const darkNow = () => document.documentElement.dataset.theme === "dark"
  || (!document.documentElement.dataset.theme && matchMedia("(prefers-color-scheme: dark)").matches);

function passwordField(label, name, autocomplete, extra = "") {
  return `<div class="auth-field"><label for="f-${name}">${label}</label>
      <span class="auth-pass"><input id="f-${name}" name="${name}" type="password" autocomplete="${autocomplete}" required maxlength="128" ${extra}
        aria-describedby="f-${name}-caps${name === "password" && autocomplete === "new-password" ? " f-hint" : ""}">
        <button type="button" class="auth-reveal" data-reveal="f-${name}" aria-controls="f-${name}" aria-pressed="false">Afficher</button></span>
      <span class="auth-caps" id="f-${name}-caps" aria-live="polite"></span></div>`;
}

function renderForm(mode, error = "", hasSession = false, notice = "") {
  const invitation = mode === "invite";
  const title = invitation ? "Rejoindre une organisation" : "Connexion";
  document.title = `${title} · Horizon`;
  root.innerHTML = `
    <main class="auth-screen">
      <aside class="auth-aside" aria-label="Horizon">
        <div class="brand">${brandMark()}<span>Horizon</span></div>
        <div class="auth-aside-body">
          <p class="auth-scope">Prévision des ventes et aide à la décision d’approvisionnement, par organisation et par espace.</p>
          <p>Chaque personne ne voit que les espaces que son administrateur lui a ouverts.</p>
        </div>
        <p class="auth-aside-foot">Les sessions sont privées et expirent automatiquement.</p>
      </aside>
      <div class="auth-main">
      <div class="auth-tools"><button type="button" class="auth-theme" data-auth-theme aria-pressed="${darkNow()}">${darkNow() ? "Mode clair" : "Mode sombre"}</button></div>
      <section class="auth-panel" aria-labelledby="auth-title">
        <div class="auth-brand" aria-hidden="true">${brandMark()}<span>Horizon</span></div>
        <h1 id="auth-title">${title}</h1>
        <p class="auth-description">${invitation
          ? hasSession ? "Confirmez votre nom affiché pour rejoindre l’organisation."
            : "Créez votre compte avec l’invitation sécurisée reçue de l’administrateur."
          : "Connectez-vous avec l’adresse e-mail de votre compte Horizon."} Tous les champs sont obligatoires.</p>
        ${notice ? `<p class="auth-notice" id="auth-notice" role="status"></p>` : ""}
        <p class="auth-error" id="auth-error" role="alert">${error ? "Une erreur est survenue." : ""}</p>
        <form id="auth-form" novalidate method="post" action="#">
          ${invitation ? `
            <div class="auth-field"><label for="f-display_name">Nom affiché</label>
              <input id="f-display_name" name="display_name" autocomplete="name" required maxlength="120"></div>
            ${hasSession ? "" : `${passwordField("Nouveau mot de passe", "password", "new-password", 'minlength="12"')}
              <span class="auth-hint" id="f-hint">12 à 128 caractères. Utilisez une phrase de passe unique.</span>`}` : `
            <div class="auth-field"><label for="f-email">Adresse e-mail</label>
              <input id="f-email" name="email" type="email" autocomplete="username" inputmode="email" required maxlength="254" spellcheck="false"></div>
            ${passwordField("Mot de passe", "password", "current-password")}`}
          <button class="btn primary auth-submit" type="submit">${invitation ? "Accepter l’invitation" : "Se connecter"}</button>
        </form>
        ${invitation ? '<button class="auth-switch" id="auth-switch" type="button">J’ai déjà un compte</button>' : ""}
        <p class="auth-note">En cas d’oubli du mot de passe, adressez-vous à l’administrateur de votre organisation.</p>
      </section>
      </div>
    </main>`;
  root.querySelectorAll("[data-reveal]").forEach((b) => b.addEventListener("click", () => {
    const input = root.querySelector(`#${b.dataset.reveal}`);
    const show = input.type === "password";
    input.type = show ? "text" : "password";
    b.textContent = show ? "Masquer" : "Afficher";
    b.setAttribute("aria-pressed", String(show));
    input.focus();
  }));
  root.querySelectorAll('input[type="password"]').forEach((input) => {
    const caps = root.querySelector(`#${input.id}-caps`);
    const upd = (e) => { if (e.getModifierState) caps.textContent = e.getModifierState("CapsLock") ? "Verrouillage des majuscules activé." : ""; };
    input.addEventListener("keydown", upd); input.addEventListener("keyup", upd);
    input.addEventListener("blur", () => { caps.textContent = ""; });
  });
  root.querySelector("[data-auth-theme]")?.addEventListener("click", (e) => {
    const next = darkNow() ? "light" : "dark";
    document.documentElement.dataset.theme = next;
    try { localStorage.setItem("horizon.theme", next); } catch { /* stockage indisponible */ }
    e.currentTarget.textContent = next === "dark" ? "Mode clair" : "Mode sombre";
    e.currentTarget.setAttribute("aria-pressed", String(next === "dark"));
  });
  const errorNode = root.querySelector("#auth-error");
  // champ en erreur : `aria-invalid` + message d'erreur ajouté à sa description (lu avec le champ)
  const markInvalid = (inputs) => root.querySelectorAll("#auth-form input").forEach((i) => {
    const bad = inputs.includes(i);
    const ids = (i.getAttribute("aria-describedby") || "").split(/\s+/).filter((x) => x && x !== "auth-error");
    if (bad) { i.setAttribute("aria-invalid", "true"); ids.unshift("auth-error"); } else i.removeAttribute("aria-invalid");
    if (ids.length) i.setAttribute("aria-describedby", ids.join(" ")); else i.removeAttribute("aria-describedby");
  });
  if (error) errorNode.textContent = error;
  if (notice) root.querySelector("#auth-notice").textContent = notice;
  root.querySelector("#auth-form input")?.focus({ preventScroll: true });

  root.querySelector("#auth-switch")?.addEventListener("click", () => {
    renderForm("login");
  });

  root.querySelector("#auth-form").addEventListener("submit", async (event) => {
    event.preventDefault();
    const form = event.currentTarget;
    const button = form.querySelector("button[type=submit]");
    const data = new FormData(form);
    // validation locale avant tout envoi : champ vide = message clair, sans appel au serveur
    const missing = [...form.querySelectorAll("input[required]")].find((i) => !i.value.trim());
    if (missing) {
      errorNode.textContent = `Renseignez le champ « ${form.querySelector(`label[for="${missing.id}"]`)?.textContent || "obligatoire"} ».`;
      markInvalid([missing]);
      missing.focus();
      return;
    }
    markInvalid([]);
    button.disabled = true;
    button.setAttribute("aria-busy", "true");
    errorNode.textContent = "";
    try {
      const path = invitation ? "/api/auth/invitations/accept" : "/api/auth/login";
      const payload = invitation
        ? { token: inviteToken(), display_name: data.get("display_name"), ...(hasSession ? {} : { password: data.get("password") }) }
        : { email: data.get("email"), password: data.get("password") };
      const response = await fetch(path, {
        method: "POST",
        headers: { "Content-Type": "application/json", ...(csrfCookie() ? { "X-CSRF-Token": csrfCookie() } : {}) },
        credentials: "same-origin",
        cache: "no-store",
        body: JSON.stringify(payload),
      });
      const result = await response.json().catch(() => ({}));
      if (!response.ok) {
        if (invitation && response.status === 401) {
          throw new Error("Connectez-vous avec l’adresse invitée pour reprendre votre invitation.");
        }
        if (!invitation && response.status === 429) {
          const retryAfter = Number(response.headers.get("Retry-After"));
          if (Number.isFinite(retryAfter) && retryAfter > 0) {
            const delay = retryAfter >= 60 ? `${Math.ceil(retryAfter / 60)} min` : `${retryAfter} s`;
            throw new Error(`Trop de tentatives de connexion. Réessayez dans ${delay}.`);
          }
        }
        // M06-L03 : message en français quel que soit le texte technique du serveur (mécanisme inchangé)
        if (!invitation && response.status === 401) throw Object.assign(new Error("Adresse e-mail ou mot de passe incorrect."), { fields: true });
        if (response.status >= 500) throw new Error("Le service de connexion est momentanément indisponible. Réessayez dans un instant.");
        const detail = typeof result.detail === "string" && /[àâçéèêëîïôûùœ]|\b(le|la|les|de|du|des|votre|vous)\b/i.test(result.detail) ? result.detail : "";
        throw new Error(detail || "Connexion impossible. Vérifiez vos informations puis réessayez.");
      }
      if (invitation) history.replaceState(null, "", `${location.pathname}${location.search}`);
      window.horizonSession = result.user;
      announce("login");
      if (!invitation && inviteToken()) {
        renderForm("invite", "", true);
        return;
      }
      await import("./app.js");
    } catch (cause) {
      errorNode.textContent = cause instanceof Error ? cause.message : "Connexion impossible.";
      button.disabled = false;
      button.removeAttribute("aria-busy");
      // M06-L04 : seule une erreur d'identifiants marque les champs ; une panne ou un délai n'accuse pas la saisie
      if (cause?.fields) {
        markInvalid([...form.querySelectorAll("input[required]")]);
        form.querySelector('input[name="password"]')?.select?.();
      } else button.focus();
    }
  });
}

async function start() {
  try {
    const response = await fetch("/api/auth/me", { credentials: "same-origin", cache: "no-store" });
    if (response.ok) {
      const result = await response.json();
      window.horizonSession = result.user;
      if (inviteToken()) {
        renderForm("invite", "", true);
        return;
      }
      await import("./app.js");
      return;
    }
    if (response.status !== 401) throw new Error("Le service d’identité est temporairement indisponible.");
    renderForm(inviteToken() ? "invite" : "login", "", false, sessionEndedNotice());
  } catch (cause) {
    renderForm("login", cause instanceof Error ? cause.message : "Le serveur est inaccessible.");
  }
}

// M06-L01 (UX-02, UX-07) : une session close pendant la consultation (expiration, déconnexion ailleurs, ou droits
// modifiés par un administrateur — le serveur ferme alors toutes les sessions de la personne) est expliquée sur
// l'écran de connexion au lieu d'un retour muet. Le drapeau ne contient aucune donnée.
const ENDED = "horizon-session-ended";
// M06-L03 (UX-32) : le motif (jamais une donnée) choisit le message ; la page est vidée AVANT le rechargement.
const ENDED_TEXT = {
  expired: "Votre session a pris fin : elle a expiré, ou vos droits ont été modifiés par un administrateur. "
    + "Reconnectez-vous pour continuer avec vos droits actuels ; rien n’a été modifié par l’action interrompue.",
  "logout-elsewhere": "Vous avez été déconnecté depuis un autre onglet de ce navigateur. Les données affichées ont été retirées.",
  changed: "Une autre personne s’est connectée dans ce navigateur : les données de la session précédente ont été retirées de cet onglet.",
};
function sessionEndedNotice() {
  let reason = "";
  try { reason = sessionStorage.getItem(ENDED) || ""; sessionStorage.removeItem(ENDED); } catch { /* stockage indisponible */ }
  return ENDED_TEXT[reason] || (reason ? ENDED_TEXT.expired : "");
}
window.addEventListener("horizon-auth-expired", (e) => {
  const reason = e.detail?.reason in ENDED_TEXT ? e.detail.reason : "expired";
  try { sessionStorage.setItem(ENDED, reason); } catch { /* stockage indisponible */ }
  window.horizonSession = null;
  root.replaceChildren();
  document.getElementById("toasts")?.replaceChildren();
  location.reload();
});
start();
