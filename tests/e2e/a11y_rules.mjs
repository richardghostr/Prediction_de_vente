// Règles d'accessibilité et de mise en page évaluées DANS la page (M06-L04, V-A11Y-01, V-RESP-01).
// Sans dépendance : la fonction `pageAudit` est sérialisée puis exécutée par CDP. Les noms accessibles et les rôles
// sont lus séparément dans l'arbre d'accessibilité calculé par le navigateur (a11y_m06_l04.mjs), pas devinés ici.
// Chaque constat : { rule, detail, where } ; `where` = sélecteur court et extrait de texte, jamais de donnée sensible.

/* eslint-disable no-undef */
export function pageAudit(opts = {}) {
  const out = [];
  const vw = document.documentElement.clientWidth;
  const where = (el) => {
    if (!el || el.nodeType !== 1) return "";
    const id = el.id ? `#${el.id}` : "";
    const cls = typeof el.className === "string" && el.className.trim() ? `.${el.className.trim().split(/\s+/).slice(0, 2).join(".")}` : "";
    const txt = (el.getAttribute("aria-label") || el.textContent || "").replace(/\s+/g, " ").trim().slice(0, 40);
    return `${el.tagName.toLowerCase()}${id}${cls}${txt ? ` « ${txt} »` : ""}`;
  };
  const add = (rule, detail, el) => out.push({ rule, detail: String(detail), where: where(el) });

  // ---------- visibilité
  const hiddenByAncestor = (el) => {
    for (let n = el; n && n.nodeType === 1; n = n.parentElement) {
      const cs = getComputedStyle(n);
      if (cs.display === "none" || cs.visibility === "hidden" || cs.contentVisibility === "hidden" || Number(cs.opacity) === 0) return true;
      if (n.tagName === "DETAILS" && !n.open && n !== el && !el.closest("summary")) {
        // contenu d'un <details> fermé (le résumé reste visible)
        const sum = n.querySelector(":scope > summary");
        if (!sum || !sum.contains(el)) return true;
      }
      if (n.hasAttribute("hidden") || n.getAttribute("aria-hidden") === "true" && n !== document.body) return true;
    }
    return false;
  };
  const srOnly = (el) => {
    for (let n = el; n && n.nodeType === 1; n = n.parentElement) {
      const r = n.getBoundingClientRect();
      if (n.classList?.contains("sr-only") || (r.width <= 1 && r.height <= 1)) return true;
    }
    return false;
  };
  const visible = (el) => {
    if (hiddenByAncestor(el) || srOnly(el)) return false;
    const r = el.getBoundingClientRect();
    return r.width > 0 && r.height > 0;
  };

  // ---------- couleurs
  const parse = (c) => {
    const m = String(c).match(/rgba?\(([^)]+)\)/);
    if (!m) return null;
    const p = m[1].split(/[\s,/]+/).filter(Boolean).map(Number);
    return { r: p[0], g: p[1], b: p[2], a: p.length > 3 ? p[3] : 1 };
  };
  const over = (top, under) => ({ r: top.r * top.a + under.r * (1 - top.a), g: top.g * top.a + under.g * (1 - top.a),
    b: top.b * top.a + under.b * (1 - top.a), a: 1 });
  const lum = (c) => {
    const f = (v) => { v /= 255; return v <= 0.03928 ? v / 12.92 : ((v + 0.055) / 1.055) ** 2.4; };
    return 0.2126 * f(c.r) + 0.7152 * f(c.g) + 0.0722 * f(c.b);
  };
  const ratio = (a, b) => { const x = lum(a), y = lum(b); return (Math.max(x, y) + 0.05) / (Math.min(x, y) + 0.05); };
  /** Fonds possibles sous un élément : couches composées ; un dégradé donne une couleur par arrêt (pire cas retenu). */
  const backgrounds = (el) => {
    const layers = [];
    for (let n = el; n && n.nodeType === 1; n = n.parentElement) {
      const cs = getComputedStyle(n);
      if (cs.backgroundImage && cs.backgroundImage.includes("gradient")) {
        const stops = [...cs.backgroundImage.matchAll(/rgba?\([^)]+\)/g)].map((m) => parse(m[0])).filter(Boolean);
        if (stops.length) return stops.map((st) => layers.reduceRight((acc, l) => over(l, acc), { ...st, a: 1 }));
      }
      const bg = parse(cs.backgroundColor);
      if (bg && bg.a > 0) { layers.push(bg); if (bg.a >= 0.999) break; }
    }
    const base = { r: 255, g: 255, b: 255, a: 1 };
    return [layers.reduceRight((acc, l) => over(l, acc), base)];
  };
  const opacityOf = (el) => { let o = 1; for (let n = el; n && n.nodeType === 1; n = n.parentElement) o *= Number(getComputedStyle(n).opacity); return o; };

  // ---------- 1. structure du document
  if (!opts.fixture) {
    if (document.documentElement.lang !== "fr") add("langue", `lang="${document.documentElement.lang}"`, document.documentElement);
    if (!document.title.trim()) add("titre-page", "titre de page vide", document.documentElement);
    const h1 = [...document.querySelectorAll("h1")].filter(visible);
    if (h1.length !== 1) add("titres", `${h1.length} titre(s) h1 visibles`, h1[1] || document.body);
    if (!document.querySelector("main")) add("regions", "aucune région principale <main>", document.body);
  }
  let prev = 0;
  for (const h of [...document.querySelectorAll("h1,h2,h3,h4,h5,h6")].filter((h) => !hiddenByAncestor(h))) {
    const lv = Number(h.tagName[1]);
    if (prev && lv > prev + 1) add("titres", `niveau sauté : h${prev} puis h${lv}`, h);
    prev = lv;
  }

  // ---------- 2. débordement horizontal (page) et éléments fautifs hors d'un cadre défilant
  const sw = document.documentElement.scrollWidth;
  if (sw > vw + 1) {
    const culprits = [];
    for (const el of document.body.querySelectorAll("*")) {
      const r = el.getBoundingClientRect();
      if (r.width === 0 || r.right <= vw + 1 || hiddenByAncestor(el)) continue;
      let inScroller = false;
      for (let n = el.parentElement; n && n !== document.body; n = n.parentElement) {
        const ox = getComputedStyle(n).overflowX;
        if ((ox === "auto" || ox === "scroll" || ox === "hidden" || ox === "clip") && n.getBoundingClientRect().right <= vw + 1) { inScroller = true; break; }
      }
      if (!inScroller) culprits.push(el);
    }
    const leaf = culprits.filter((el) => !culprits.some((o) => o !== el && el.contains(o)));
    add("debordement", `page ${sw} px pour ${vw} px${leaf.length ? ` ; ${leaf.slice(0, 3).map(where).join(" | ")}` : ""}`, leaf[0] || document.body);
  }

  // ---------- 3. contraste du texte (HTML) et des libellés de graphiques (SVG)
  const textEls = new Set();
  const walker = document.createTreeWalker(document.body, NodeFilter.SHOW_TEXT);
  for (let t = walker.nextNode(); t; t = walker.nextNode()) {
    if (t.textContent.trim() && t.parentElement) textEls.add(t.parentElement);
  }
  let checked = 0;
  for (const el of textEls) {
    if (["SCRIPT", "STYLE", "NOSCRIPT", "TITLE", "OPTION"].includes(el.tagName) || !visible(el)) continue;
    if (el.closest("[disabled], [aria-disabled='true'], .btn:disabled")) continue;    // composants inactifs : exemptés (1.4.3)
    const cs = getComputedStyle(el);
    const inSvg = el instanceof SVGElement;
    let fg = parse(inSvg ? (cs.fill && cs.fill !== "none" ? cs.fill : cs.color) : cs.color);
    if (!fg) continue;
    const alpha = fg.a * opacityOf(el) * (inSvg ? Number(cs.fillOpacity || 1) : 1);
    const size = parseFloat(cs.fontSize), bold = Number(cs.fontWeight) >= 700;
    const large = size >= 24 || (size >= 18.66 && bold);
    const need = large ? 3 : 4.5;
    const bgs = backgrounds(inSvg ? el.closest("svg").parentElement : el);
    const worst = Math.min(...bgs.map((bg) => ratio(over({ ...fg, a: alpha }, bg), bg)));
    checked++;
    if (worst + 1e-6 < need) add("contraste", `${worst.toFixed(2)}:1 < ${need}:1 (${cs.fontSize}${bold ? " gras" : ""})`, el);
  }

  // ---------- 4. cibles interactives (24 × 24 px minimum ; exceptions : lien dans une phrase, champ natif masqué)
  const interactive = [...document.querySelectorAll("a[href], button, input:not([type=hidden]), select, textarea, summary, [role=button], [role=tab], [role=menuitem], [tabindex]:not([tabindex='-1'])")]
    .filter((el) => visible(el) && !el.classList.contains("skip-link"));
  const inline = (el) => {
    if (el.tagName !== "A") return false;
    const block = el.parentElement;
    if (!block) return false;
    const txt = [...block.childNodes].filter((n) => n !== el).map((n) => n.textContent || "").join("").replace(/\s+/g, " ").trim();
    return txt.length > 12 && getComputedStyle(el).display.startsWith("inline");
  };
  // exception d'espacement (WCAG 2.2, critère 2.5.8) : un cercle de 24 px centré sur la petite cible ne touche aucune
  // autre cible, ni le cercle d'une autre petite cible
  const rects = interactive.map((el) => ({ el, r: el.getBoundingClientRect() }));
  const small = (r) => r.width < 24 || r.height < 24;
  const centre = (r) => [r.left + r.width / 2, r.top + r.height / 2];
  const distRect = ([x, y], r) => Math.hypot(Math.max(r.left - x, 0, x - r.right), Math.max(r.top - y, 0, y - r.bottom));
  const spaced = (el, r) => {
    const c = centre(r);
    return rects.every((o) => o.el === el || o.el.contains(el) || el.contains(o.el)
      || (small(o.r) ? Math.hypot(c[0] - centre(o.r)[0], c[1] - centre(o.r)[1]) >= 24 : distRect(c, o.r) >= 12));
  };
  for (const { el, r } of rects) {
    if (small(r) && !inline(el) && !spaced(el, r)) add("cible", `${Math.round(r.width)} × ${Math.round(r.height)} px, trop près d'une autre cible`, el);
    if (opts.mobile && el.matches(".btn.primary, .auth-submit") && r.height < 40) add("cible-mobile", `${Math.round(r.height)} px de haut (< 40 px) pour une commande principale`, el);
  }

  // ---------- 5. graphiques : nom accessible et alternative tabulaire dans le même bloc
  for (const ch of document.querySelectorAll(".chart")) {
    if (hiddenByAncestor(ch) && !ch.closest("details")) continue;
    const label = ch.getAttribute("aria-label") || "";
    if (ch.getAttribute("role") !== "img" || label.trim().length < 12) add("graphique-nom", "rôle img et nom explicite requis", ch);
    // le bloc du graphique seulement : un tableau ailleurs dans la page n'en est pas l'alternative
    let box = ch.closest("section, .card, details, .modal, .drawer, [data-chart-block]") || ch.parentElement;
    if (box && box.matches("body, main, #view, #app")) box = null;
    const alt = box && (box.querySelector("table") || [...box.querySelectorAll("button")].some((b) => /tableau/i.test(b.textContent)));
    if (!alt && !ch.hasAttribute("data-alt")) add("graphique-alternative", "aucune alternative tabulaire dans le bloc", ch);
  }

  // ---------- 6. tableaux : intitulé et en-têtes
  for (const tb of document.querySelectorAll("table")) {
    if (hiddenByAncestor(tb) && !tb.closest("details, .hidden")) continue;
    const named = tb.querySelector("caption")?.textContent.trim() || tb.getAttribute("aria-label") || tb.getAttribute("aria-labelledby");
    if (!named) add("tableau-nom", "ni caption ni aria-label", tb);
    if (!tb.querySelector("th")) add("tableau-entetes", "aucun en-tête de colonne", tb);
  }

  // ---------- 7. texte tronqué sans accès au texte complet (avertissement)
  for (const el of document.querySelectorAll("*")) {
    const cs = getComputedStyle(el);
    if (cs.textOverflow !== "ellipsis" || el.scrollWidth <= el.clientWidth + 1 || !visible(el)) continue;
    if (!el.title && !el.closest("[title]") && !el.getAttribute("aria-label")) add("tronque", "texte coupé sans infobulle ni nom complet", el);
  }

  // ---------- 8. espacement du texte (WCAG 1.4.12) : avec `opts.spacing`, la page porte déjà les espacements augmentés
  // (interligne 1,5, paragraphes 2 em, lettres 0,12 em, mots 0,16 em) ; aucun texte ne doit alors être rogné par une boîte
  // à hauteur ou largeur fixe (overflow hidden / clip). Un cadre défilant (auto, scroll) reste lisible : non signalé.
  if (opts.spacing) {
    for (const el of document.body.querySelectorAll("*")) {
      if (el instanceof SVGElement || el.closest("svg, .chart, canvas") || !visible(el)) continue;
      const cs = getComputedStyle(el);
      const clipY = cs.overflowY === "hidden" || cs.overflowY === "clip", clipX = cs.overflowX === "hidden" || cs.overflowX === "clip";
      if (!clipY && !clipX) continue;
      if (!(el.textContent || "").trim()) continue;
      if (cs.textOverflow === "ellipsis" && (el.title || el.closest("[title]") || el.getAttribute("aria-label"))) continue;   // règle « tronque »
      const cutY = clipY && el.scrollHeight > el.clientHeight + 2, cutX = clipX && cs.textOverflow !== "ellipsis" && el.scrollWidth > el.clientWidth + 2;
      if (cutY || cutX) add("espacement-texte", `texte rogné avec l'espacement augmenté (${cutY ? `hauteur ${el.scrollHeight} > ${el.clientHeight}` : `largeur ${el.scrollWidth} > ${el.clientWidth}`})`, el);
    }
  }

  return { findings: out, checked: { text: checked, interactive: interactive.length } };
}

/** Feuille de style de l'essai 1.4.12 (valeurs du critère), injectée avant `pageAudit({ spacing: true })`. */
export const SPACING_CSS = "* { line-height: 1.5 !important; letter-spacing: 0.12em !important; word-spacing: 0.16em !important; } p { margin-bottom: 2em !important; }";

/** Sérialisation pour CDP : `(${pageAuditSource})(opts)`. */
export const pageAuditSource = pageAudit.toString();
